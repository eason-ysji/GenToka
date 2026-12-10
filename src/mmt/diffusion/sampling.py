"""
Sampling helpers for conditional diffusion over output embeddings.

The reverse state is sid-keyed, matching the model interface rather than
one concatenated latent tensor. Each output can have a different codec
width; the shared timestep conditions joint attention before the
coefficientwise DDIM update. Native decoding occurs after the diffusion
normalization has been inverted, outside this module.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any

import torch

from mmt.diffusion.normalization import DiffusionOutputNormalizer
from mmt.diffusion.schedule import DiffusionSchedule
from mmt.train.loop_utils import move_batch_to_device
from mmt.utils.amp_utils import get_amp_config


def _batch_size_from_outputs(outputs: Mapping[int, torch.Tensor]) -> int:
    first = next(iter(outputs.values()))
    return int(first.shape[0])


def _make_timesteps(
    num_timesteps: int,
    sample_steps: int | None,
    device: torch.device,
    *,
    start_t: int | None = None,
) -> list[int]:
    """
    Choose a descending integer sequence from the requested start index to
    zero by rounding an evenly spaced grid, removing adjacent duplicates
    and ensuring zero is included. Requesting one step can therefore still
    produce two indices when the start is nonzero.
    """
    steps = int(sample_steps or num_timesteps)
    last_t = int(num_timesteps) - 1
    if start_t is not None:
        last_t = max(0, min(last_t, int(start_t)))
    steps = max(1, min(last_t + 1, steps))
    # Choose a descending subset of the training schedule. Always include
    # index 0 even when a request for a single step would otherwise omit it.
    values = torch.linspace(last_t, 0, steps=steps, device=device).round().long()
    out: list[int] = []
    for item in values.tolist():
        t = int(item)
        if not out or out[-1] != t:
            out.append(t)
    if out[-1] != 0:
        out.append(0)
    return out


@torch.no_grad()
def sample_output_embeddings(
    *,
    model: torch.nn.Module,
    batch: Mapping[str, Any],
    schedule: DiffusionSchedule,
    device: torch.device,
    sample_steps: int | None = None,
    eta: float = 0.0,
    objective: str = "eps",
    start_t: int | None = None,
    x0_clip: float | None = None,
    output_normalizer: DiffusionOutputNormalizer | None = None,
    amp_enabled: bool = True,
) -> dict[int, torch.Tensor]:
    """
    Generate output embeddings by jointly denoising all requested signals.

    Starts from independent Gaussian coefficient tensors, using output_emb only
    for signal IDs and dimensions. The denoiser consumes the conditioning tokens
    and output availability masks, not the clean output values. DDIM with eta=0
    is deterministic given the initial noise; eta>0 adds reverse-step noise.
    start_t changes the starting schedule index but does not warm-start from
    the ground truth: initialization is still Gaussian.
    If supplied, the output normalizer is inverted exactly once after sampling,
    so returned vectors are codec coefficients ready for decoding into
    standardized native signals (not yet physical units). The model is left
    in evaluation mode.

    Parameters
    ----------
    model : nn.Module
        Joint conditional denoiser with signature model(batch, noisy_outputs,
        diffusion_t), returning sid-keyed target estimates.
    batch : Mapping
        MMTCollate fields: packed context and output masks; output_emb[sid]
        provides shape (B,D_sid) only.
    schedule : DiffusionSchedule
        Same cumulative forward schedule as training.
    sample_steps, start_t : int or None
        Number of requested reverse indices and optional highest index.
    eta : float
        Nonnegative DDIM noise scale, with zero deterministic conditional on
        the initial Gaussian draw.
    objective : str
        Model parameterization (eps, x0 or v), matching training.
    x0_clip : float or None
        Optional symmetric bound on predicted x0 in diffusion space.
    output_normalizer : DiffusionOutputNormalizer or None
        Frozen training transform, inverted at the clean endpoint.
    amp_enabled : bool
        Enable CUDA autocast for model forward only.

    Returns
    -------
    dict[int, Tensor]
        Float32 codec vectors (B,D_sid) for every requested output; unavailable
        rows still have values, so consumers must preserve output_mask. The
        returned vectors are not native arrays or physical measurements.
    """

    batch_dev = move_batch_to_device(dict(batch), device)
    output_emb = batch_dev["output_emb"]
    batch_size = _batch_size_from_outputs(output_emb)
    _, amp_enabled, amp_dtype = get_amp_config(model=model, enable=amp_enabled)
    schedule = schedule.to(device)
    objective = str(objective).lower()
    if objective not in {"eps", "x0", "v"}:
        raise ValueError("Diffusion objective must be one of: eps, x0, v.")

    # Use target tensors only for output shape; the reverse trajectory begins from independent Gaussian noise.
    current = {
        int(sid): torch.randn(tuple(x.shape), device=device, dtype=torch.float32)
        for sid, x in output_emb.items()
    }
    timesteps = _make_timesteps(schedule.num_timesteps, sample_steps, device, start_t=start_t)
    eta = float(max(0.0, eta))
    clip_value = None if x0_clip is None else float(x0_clip)
    if clip_value is not None and clip_value <= 0.0:
        clip_value = None

    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled)
        if device.type == "cuda"
        else nullcontext()
    )

    model.eval()
    # All output signals share one timestep per sample and are denoised jointly with the context.
    for idx, t_value in enumerate(timesteps):
        t = torch.full((batch_size,), int(t_value), device=device, dtype=torch.long)
        prev_t = timesteps[idx + 1] if (idx + 1) < len(timesteps) else -1

        with autocast_ctx:
            model_pred = model(batch_dev, noisy_outputs=current, diffusion_t=t)

        # Advance each signal in coefficient space using the model's prediction parameterization.
        next_current: dict[int, torch.Tensor] = {}
        for sid, x_t in current.items():
            x_t = x_t.to(device=device, dtype=torch.float32)
            x0_pred, eps = schedule.prediction_to_x0_eps(
                objective=objective,
                prediction=model_pred[int(sid)],
                x_t=x_t,
                t_value=t_value,
            )
            if clip_value is not None:
                x0_pred = x0_pred.clamp(min=-clip_value, max=clip_value)

            if prev_t < 0:
                # The virtual step -1 represents the clean endpoint; it is
                # not an index into the stored training schedule.
                next_current[int(sid)] = x0_pred
                continue

            alpha_t = schedule.alpha_bars[t_value].to(device=device, dtype=torch.float32).clamp_min(1e-12)
            alpha_prev = schedule.alpha_bars[prev_t].to(device=device, dtype=torch.float32).clamp_min(1e-12)
            # Positive eta adds stochastic noise; eta=0 is the deterministic DDIM update for a fixed initial draw.
            if eta > 0.0:
                sigma = eta * torch.sqrt(
                    ((1.0 - alpha_prev) / (1.0 - alpha_t)).clamp_min(0.0)
                    * (1.0 - (alpha_t / alpha_prev)).clamp_min(0.0)
                )
                direction_scale = torch.sqrt((1.0 - alpha_prev - sigma.square()).clamp_min(0.0))
                next_current[int(sid)] = (
                    torch.sqrt(alpha_prev) * x0_pred
                    + direction_scale * eps
                    + sigma * torch.randn_like(x_t)
                )
            else:
                next_current[int(sid)] = torch.sqrt(alpha_prev) * x0_pred + torch.sqrt(1.0 - alpha_prev) * eps

        current = next_current

    # Undo diffusion-space normalization before returning predictions to the native decoder.
    if output_normalizer is not None:
        return output_normalizer.denormalize_outputs(current)
    return current
