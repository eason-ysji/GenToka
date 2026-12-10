"""
Training and sampled validation for the GenToka diffusion model.

The loss is computed on noisy output coefficient vectors, while the input
and actuator chunks remain clean conditioning tokens. The training objective
and sampled native-space metric are distinct: only the former requires
gradients through the denoiser.

Training separates three coordinate systems:
    standardized native truth -> output codec coefficients
    -> optional frozen diffusion-space normalization -> noisy states
The forward process and objective live in DiffusionSchedule. The
denoiser sees clean packed context, noisy outputs and a noise timestep
per sample. Denoising loss never needs to reconstruct native arrays.
Sampled validation instead follows the entire reverse process and native
decoder, yielding a metric distinct from objective-space MSE.
"""

from __future__ import annotations

import logging
import math
import os
import time
from contextlib import nullcontext
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mmt.checkpoints import (
    resolve_checkpoint_every_epochs,
    resume_from_latest,
    save_best,
    save_epoch_checkpoint,
    save_latest,
    save_rank_rng_state,
)
from mmt.diffusion.normalization import (
    DiffusionOutputNormalizer,
    compute_output_normalizer,
    normalizer_path_for_run,
)
from mmt.diffusion.schedule import DiffusionSchedule
from mmt.train.loop_utils import _MAX_GRAD_NORM, _maybe_log_batch_timing
from mmt.train.scheduler import apply_stage_freeze_policy, build_optimizer_and_scheduler
from mmt.utils.amp_utils import get_amp_config
from mmt.utils.distributed import (
    barrier,
    get_rank,
    get_world_size,
    is_distributed,
    is_rank0,
    reduce_sum_count,
    unwrap_model,
    wrap_ddp_if_needed,
)

logger = logging.getLogger("mmt.DiffusionTrain")


def _validate_resume_checkpoint_contract(
    *,
    meta: Mapping[str, Any],
    diffusion_cfg: Mapping[str, Any],
    stages: list[Mapping[str, Any]],
    val_metric_name: str,
) -> tuple[int, int]:
    """Validate metadata before accepting a latest checkpoint as a continuation point."""

    # Check the diffusion and validation settings before continuing checkpoint lineage.
    for key, default in (
        ("num_timesteps", 1000),
        ("beta_schedule", "cosine"),
        ("objective", "eps"),
        ("output_space", "dct"),
    ):
        if key not in meta:
            if key == "output_space" and str(diffusion_cfg.get(key, default)).strip().lower() == "dct":
                logger.warning(
                    "Legacy resume checkpoint omits output_space; accepting the loader-validated DCT default."
                )
                continue
            raise ValueError(f"Resume checkpoint metadata is missing required diffusion key {key!r}.")
        configured = diffusion_cfg.get(key, default)
        resumed = meta[key]
        if key == "num_timesteps":
            matches = int(configured) == int(resumed)
        else:
            matches = str(configured).strip().lower() == str(resumed).strip().lower()
        if not matches:
            raise ValueError(
                f"Resume diffusion contract mismatch for {key}: config={configured!r}, checkpoint={resumed!r}."
            )

    resumed_val_metric = str(meta.get("val_metric", ""))
    if resumed_val_metric != val_metric_name:
        raise ValueError(
            "Resume validation contract mismatch: "
            f"config resolves val_metric={val_metric_name!r}, checkpoint={resumed_val_metric!r}."
        )

    checkpoint_world_size = meta.get("world_size")
    current_world_size = get_world_size()
    if checkpoint_world_size is None:
        if current_world_size > 1:
            logger.warning(
                "Legacy checkpoint metadata has no world_size; DDP rank-specific RNG cannot be proven exact."
            )
    elif int(checkpoint_world_size) != current_world_size:
        raise ValueError(
            "Resume DDP contract mismatch: "
            f"checkpoint world_size={int(checkpoint_world_size)}, current world_size={current_world_size}."
        )

    required_stage_keys = ("stage_index", "stage_name", "epoch_in_stage")
    missing_stage_keys = [key for key in required_stage_keys if key not in meta]
    if missing_stage_keys:
        raise ValueError(f"Resume checkpoint metadata is missing stage keys: {missing_stage_keys}.")
    stage_idx = int(meta["stage_index"])
    if stage_idx < 0 or stage_idx >= len(stages):
        raise ValueError(f"Resume checkpoint stage_index={stage_idx} is outside configured stages [0, {len(stages)}).")
    configured_stage_name = str(stages[stage_idx].get("name", ""))
    resumed_stage_name = str(meta["stage_name"])
    if configured_stage_name != resumed_stage_name:
        raise ValueError(
            "Resume stage contract mismatch: "
            f"config stage[{stage_idx}]={configured_stage_name!r}, checkpoint={resumed_stage_name!r}."
        )
    epoch_in_stage = int(meta["epoch_in_stage"])
    configured_epochs = int(stages[stage_idx]["epochs"])
    if epoch_in_stage < 0 or epoch_in_stage > configured_epochs:
        raise ValueError(
            f"Resume checkpoint epoch_in_stage={epoch_in_stage} is outside configured stage length "
            f"0..{configured_epochs}."
        )
    return stage_idx, epoch_in_stage


def _reduce_numpy_mask(mask: np.ndarray) -> np.ndarray:
    keep = np.asarray(mask, dtype=bool)
    if keep.ndim > 1:
        keep = keep.reshape(keep.shape[0], -1).any(axis=1)
    return np.asarray(keep, dtype=bool)


def _batch_size_from_batch(batch: Mapping[str, Any]) -> int:
    output_emb = batch.get("output_emb")
    if isinstance(output_emb, Mapping) and output_emb:
        first = next(iter(output_emb.values()))
        if isinstance(first, torch.Tensor):
            return int(first.shape[0])
    shot_id = batch.get("shot_id")
    if isinstance(shot_id, torch.Tensor):
        return int(shot_id.shape[0])
    if isinstance(shot_id, (list, tuple)):
        return len(shot_id)
    raise ValueError("Cannot infer batch size from validation batch.")


def _slice_batch(batch: Mapping[str, Any], n: int) -> dict[str, Any]:
    """
    Keep the first n batch windows for bounded sampled validation. Dense
    metadata/output fields are sliced on their batch axis, but packed
    embeddings require filtering by flat scatter index with the same token
    stride L. Preserve ID mappings and aligned shot/window coordinates.
    """
    n = int(n)
    pos = batch.get("pos")
    original_batch_size: int | None = None
    seq_len: int | None = None
    if isinstance(pos, torch.Tensor) and pos.ndim >= 2:
        original_batch_size = int(pos.shape[0])
        seq_len = int(pos.shape[1])

    # Packed context slots are flat batch-by-sequence indices, so truncation must filter values and indices together.
    def _slice_emb_index(value: Mapping[Any, Any]) -> dict[Any, Any]:
        if seq_len is None:
            return {k: v for k, v in value.items()}
        limit = n * seq_len
        out: dict[Any, Any] = {}
        for key, idx in value.items():
            if isinstance(idx, torch.Tensor):
                out[key] = idx[idx < limit]
            else:
                out[key] = idx
        return out

    def _slice_emb_values(value: Mapping[Any, Any], emb_index: Mapping[Any, Any]) -> dict[Any, Any]:
        if seq_len is None:
            return {k: v for k, v in value.items()}
        limit = n * seq_len
        out: dict[Any, Any] = {}
        for key, values in value.items():
            idx = emb_index.get(key)
            if not isinstance(values, torch.Tensor) or not isinstance(idx, torch.Tensor):
                out[key] = values
                continue
            keep = idx < limit
            out[key] = values[keep] if values.ndim > 0 and int(values.shape[0]) == int(idx.shape[0]) else values
        return out

    def _slice(value: Any) -> Any:
        if (
            isinstance(value, torch.Tensor)
            and value.ndim > 0
            and original_batch_size is not None
            and int(value.shape[0]) == original_batch_size
        ):
            return value[:n]
        if isinstance(value, dict):
            return {k: _slice(v) for k, v in value.items()}
        if isinstance(value, list) and len(value) >= int(n):
            return value[:n]
        if isinstance(value, tuple) and len(value) >= int(n):
            return value[:n]
        return value

    sliced: dict[str, Any] = {}
    original_emb_index = batch.get("emb_index")
    for key, value in batch.items():
        if key == "emb_index" and isinstance(value, Mapping):
            sliced[key] = _slice_emb_index(value)
        elif key == "emb" and isinstance(value, Mapping) and isinstance(original_emb_index, Mapping):
            sliced[key] = _slice_emb_values(value, original_emb_index)
        else:
            sliced[key] = _slice(value)
    return sliced


def _snapshot_rng_state(device: torch.device) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    return cpu_state, cuda_states


def _restore_rng_state(device: torch.device, state: tuple[torch.Tensor, list[torch.Tensor] | None]) -> None:
    cpu_state, cuda_states = state
    torch.random.set_rng_state(cpu_state)
    if device.type == "cuda" and cuda_states is not None:
        torch.cuda.set_rng_state_all(cuda_states)


def _tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    tensor = tensor.detach().cpu()
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.float()
    return tensor.numpy()


def _scalar_std_for_nrmse(std: Any) -> float:
    arr = np.asarray(std, dtype=np.float64)
    if arr.size == 0:
        return 1.0
    return max(float(np.nanmean(np.abs(arr))), 1e-12)


def _shot_ids_from_batch(batch: Mapping[str, Any], *, batch_size: int) -> np.ndarray:
    shot_id = batch.get("shot_id")
    if isinstance(shot_id, torch.Tensor):
        out = shot_id.detach().cpu().numpy()
    elif isinstance(shot_id, (list, tuple, np.ndarray)):
        out = np.asarray(shot_id)
    else:
        raise KeyError("Sampled native NRMSE validation requires `batch['shot_id']` for benchmark-aligned aggregation.")

    out = np.asarray(out).reshape(-1)
    if out.shape[0] != int(batch_size):
        raise ValueError(f"`batch['shot_id']` length {out.shape[0]} does not match batch size {int(batch_size)}.")
    return out


def _gather_sampled_metric_rows(local_rows: list[tuple[int, str, float]]) -> list[tuple[int, str, float]]:
    if not is_distributed():
        return local_rows

    gathered: list[Any] = [None for _ in range(get_world_size())]
    dist.all_gather_object(gathered, local_rows)
    rows: list[tuple[int, str, float]] = []
    for item in gathered:
        if item:
            rows.extend((int(shot), str(name), float(mse)) for shot, name, mse in item)
    return rows


def _aggregate_sampled_native_nrmse(
    rows: list[tuple[int, str, float]],
    *,
    stats: Mapping[str, Mapping[str, Any]],
) -> float:
    """Average window MSE within each (shot, signal), then take its normalized RMSE.

    Shot-level values average the available signal errors equally, and the
    final task value averages shots equally, not individual windows.
    """

    if not rows:
        return float("inf")

    # Group window errors by shot and signal before averaging equally across shots.
    mse_sum_by_shot_signal: dict[tuple[int, str], float] = {}
    count_by_shot_signal: dict[tuple[int, str], int] = {}
    for shot_id, name, mse in rows:
        key = (int(shot_id), str(name))
        mse_sum_by_shot_signal[key] = mse_sum_by_shot_signal.get(key, 0.0) + float(mse)
        count_by_shot_signal[key] = count_by_shot_signal.get(key, 0) + 1

    nrmse_by_shot: dict[int, list[float]] = {}
    for (shot_id, name), mse_sum in mse_sum_by_shot_signal.items():
        count = max(1, count_by_shot_signal[(shot_id, name)])
        stat = stats.get(name, {})
        std = _scalar_std_for_nrmse(stat.get("std", 1.0))
        shot_rmse = float(np.sqrt(max(float(mse_sum) / count, 0.0)))
        nrmse_by_shot.setdefault(int(shot_id), []).append(shot_rmse / std)

    shot_values = [float(np.mean(values)) for values in nrmse_by_shot.values() if values]
    if not shot_values:
        return float("inf")
    return float(np.mean(shot_values))


def _apply_stats_for_sampled_validation(arr: np.ndarray, stat: Mapping[str, Any]) -> np.ndarray:
    from mmt.eval.decode import apply_stats

    mean = stat["mean"]
    std = stat["std"]
    try:
        return apply_stats(arr=arr, mean=mean, std=std)
    except ValueError:
        mean_arr = np.asarray(mean, dtype=np.float64)
        mean_scalar = float(np.nanmean(mean_arr)) if mean_arr.size else 0.0
        return apply_stats(arr=arr, mean=mean_scalar, std=_scalar_std_for_nrmse(std))


def _decode_embeddings_to_native(
    *,
    emb_std: Mapping[str, np.ndarray],
    stats: Mapping[str, Mapping[str, Any]],
    codecs: Mapping[str, Any],
    native_shapes: Mapping[str, Any],
    output_space: str = "dct",
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    space = str(output_space or "dct").strip().lower()
    for name, arr in emb_std.items():
        if name not in stats or name not in native_shapes:
            continue
        arr = np.asarray(arr)
        if arr.ndim != 2:
            raise ValueError(f"Expected encoded validation embeddings for {name!r} to have shape (B, D), got {arr.shape}.")
        shape = tuple(native_shapes[name])
        if space == "native":
            expected = int(np.prod(shape)) if shape else int(arr.shape[1])
            if int(arr.shape[1]) != expected:
                raise ValueError(
                    f"Native output embedding for {name!r} has dim {arr.shape[1]}, expected {expected} for shape {shape}."
                )
            decoded = arr.reshape((arr.shape[0],) + shape)
        else:
            if name not in codecs:
                continue
            codec = codecs[name]
            decoded = np.stack([codec.decode(z=arr[b], original_shape=shape) for b in range(arr.shape[0])], axis=0)
        out[name] = _apply_stats_for_sampled_validation(arr=decoded, stat=stats[name])
    return out


def _move_batch_to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.to(device)
        elif isinstance(value, dict):
            out[key] = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in value.items()}
        else:
            out[key] = value
    return out


def _reduce_batch_mask(mask: torch.Tensor, *, batch_size: int, device: torch.device) -> torch.Tensor:
    keep = mask.to(device=device, dtype=torch.bool)
    if keep.ndim > 1:
        keep = keep.view(keep.shape[0], -1).any(dim=1)
    if keep.shape != (batch_size,):
        raise ValueError(f"Output mask must reduce to shape ({batch_size},), got {tuple(keep.shape)}.")
    return keep


def _diffusion_loss(
    *,
    model: torch.nn.Module,
    batch: Mapping[str, Any],
    schedule: DiffusionSchedule,
    objective: str,
    output_normalizer: DiffusionOutputNormalizer | None,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
) -> torch.Tensor:
    """
    Train on one random diffusion timestep per window, shared across signals.

    Noise is sampled independently for every output coefficient. MSE is first
    averaged over a signal's coefficients, then its available batch rows, and
    finally over signals with any available target. Missing/dropped outputs
    are masked rather than learned as zeros. The resulting loss weights each
    represented signal equally within the batch regardless of vector length.

    Inputs are the device-resident MMTCollate tensors, schedule, objective
    and optional frozen output normalizer. For each sid, clean x0 and
    random noise have shape (B,D_sid); schedule.target and model prediction
    have the same shape. Per-row squared error is reduced over coefficients,
    then only rows with True output availability are averaged. An all-missing
    batch returns a differentiable scalar zero on device. Autocast wraps
    the model, while noising and objective loss use float32.
    """
    output_emb: Mapping[int, torch.Tensor] = batch["output_emb"]
    output_mask: Mapping[int, torch.Tensor] = batch["output_mask"]

    first_output = next(iter(output_emb.values()))
    batch_size = int(first_output.shape[0])
    # Use the same randomly chosen timestep for every output signal within one sample.
    t = schedule.sample_timesteps(batch_size=batch_size, device=device)

    raw_outputs = {int(sid): x0.to(device=device, dtype=torch.float32) for sid, x0 in output_emb.items()}
    normalized_outputs = (
        output_normalizer.normalize_outputs(raw_outputs) if output_normalizer is not None else raw_outputs
    )

    # Sample independent Gaussian noise for each signal and construct its objective target.
    noisy_outputs: dict[int, torch.Tensor] = {}
    noise_targets: dict[int, torch.Tensor] = {}
    for sid, x0 in normalized_outputs.items():
        noise = torch.randn_like(x0)
        noisy_outputs[int(sid)] = schedule.q_sample(x0=x0, t=t, noise=noise)
        noise_targets[int(sid)] = schedule.target(objective=objective, x0=x0, t=t, noise=noise)

    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled)
        if device.type == "cuda"
        else nullcontext()
    )
    with autocast_ctx:
        preds = model(batch, noisy_outputs=noisy_outputs, diffusion_t=t)

    # Average over coefficients, retain available examples via the output mask, then average across available signals.
    losses = []
    for sid, pred in preds.items():
        target = noise_targets[int(sid)]
        pred_f32 = pred.float()
        mask = _reduce_batch_mask(output_mask[int(sid)], batch_size=batch_size, device=pred.device)
        per = F.mse_loss(pred_f32, target, reduction="none").mean(dim=1)
        if bool(mask.any()):
            losses.append(per[mask].mean())

    if not losses:
        return torch.zeros((), device=device, requires_grad=True)

    return torch.stack(losses).mean()


def _sampled_native_nrmse_validation(
    *,
    model: torch.nn.Module,
    loader: DataLoader,
    schedule: DiffusionSchedule,
    objective: str,
    output_normalizer: DiffusionOutputNormalizer | None,
    device: torch.device,
    amp_enabled: bool,
    native_eval: Mapping[str, Any],
    max_windows: int,
    sample_steps: int,
    seed: int,
    output_space: str = "dct",
) -> float:
    """
    Estimate native-space validation error on a bounded window subset.

    Uses fixed per-rank RNG seeds and deterministic DDIM updates, then restores
    the training RNG state and mode. Both reference and sampled coefficients
    are decoded and converted to physical units before metric aggregation.

    Sample output embeddings with the configured reverse-step count and seed,
    decode and destandardize to native units, and compare to retained native
    truth using output masks. The bounded subset limits evaluation cost;
    DDP aggregates sufficient metric statistics across participating ranks.
    This metric evaluates reconstruction under sampling, not a teacher-forced
    prediction of epsilon/velocity at the training timestep.
    """

    # Local import avoids making the diffusion package import sampling helpers at module load time.
    from mmt.diffusion.sampling import sample_output_embeddings

    stats = native_eval.get("stats") or {}
    codecs = native_eval.get("codecs") or {}
    id_to_name = native_eval.get("id_to_name") or {}
    native_shapes = native_eval.get("native_shapes") or {}
    if (
        not isinstance(stats, Mapping)
        or not isinstance(codecs, Mapping)
        or not isinstance(id_to_name, Mapping)
        or not isinstance(native_shapes, Mapping)
    ):
        raise TypeError("native_eval must contain mapping values for stats, codecs, id_to_name, and native_shapes.")

    world_size = max(1, get_world_size())
    per_rank_budget = int(math.ceil(max(1, int(max_windows)) / world_size))
    dataset = getattr(loader, "dataset", None)
    if dataset is not None and bool(getattr(dataset, "ddp_pre_sharded", False)):
        local_max_windows = min(len(dataset), per_rank_budget)
    else:
        local_max_windows = per_rank_budget
    local_seen = 0
    local_rows: list[tuple[int, str, float]] = []

    # Sampling validation uses a fixed rank-specific seed without perturbing the training RNG stream.
    rng_state = _snapshot_rng_state(device)
    torch.manual_seed(int(seed) + get_rank())
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed) + get_rank())

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch_raw in loader:
                if local_seen >= local_max_windows:
                    break
                batch_size = _batch_size_from_batch(batch_raw)
                remaining = local_max_windows - local_seen
                if batch_size > remaining:
                    batch_raw = _slice_batch(batch_raw, remaining)
                    batch_size = remaining
                shot_ids = _shot_ids_from_batch(batch_raw, batch_size=batch_size)

                pred_id = sample_output_embeddings(
                    model=model,
                    batch=batch_raw,
                    schedule=schedule,
                    device=device,
                    sample_steps=int(sample_steps),
                    eta=0.0,
                    objective=objective,
                    start_t=None,
                    x0_clip=None,
                    output_normalizer=output_normalizer,
                    amp_enabled=amp_enabled,
                )
                true_emb_id = batch_raw["output_emb"]
                mask_id = batch_raw["output_mask"]
                y_true_std = {
                    id_to_name[int(sid)]: _tensor_to_numpy(tensor)
                    for sid, tensor in true_emb_id.items()
                    if int(sid) in id_to_name
                }
                y_pred_std = {
                    id_to_name[int(sid)]: _tensor_to_numpy(tensor)
                    for sid, tensor in pred_id.items()
                    if int(sid) in id_to_name
                }
                y_mask = {
                    id_to_name[int(sid)]: _tensor_to_numpy(tensor).astype(bool)
                    for sid, tensor in mask_id.items()
                    if int(sid) in id_to_name
                }
                y_true = _decode_embeddings_to_native(
                    emb_std=y_true_std,
                    stats=stats,
                    codecs=codecs,
                    native_shapes=native_shapes,
                    output_space=output_space,
                )
                y_pred = _decode_embeddings_to_native(
                    emb_std=y_pred_std,
                    stats=stats,
                    codecs=codecs,
                    native_shapes=native_shapes,
                    output_space=output_space,
                )
                local_seen += int(batch_size)

                for name in stats.keys():
                    if name not in y_true or name not in y_pred or name not in y_mask:
                        continue
                    mask = _reduce_numpy_mask(y_mask[name])
                    if not bool(mask.any()):
                        continue
                    idx = np.nonzero(mask)[0]
                    yt = np.asarray(y_true[name][idx]).reshape(len(idx), -1)
                    yp = np.asarray(y_pred[name][idx]).reshape(len(idx), -1)
                    mse = np.mean((yp - yt) ** 2, axis=1)
                    for shot_id, mse_value in zip(shot_ids[idx], mse):
                        local_rows.append((int(shot_id), str(name), float(mse_value)))
    finally:
        if was_training:
            model.train(True)
        _restore_rng_state(device, rng_state)

    # Gather individual shot/signal errors so the final metric is not biased by a rank's local shot mix.
    rows = _gather_sampled_metric_rows(local_rows)
    return _aggregate_sampled_native_nrmse(rows, stats=stats)

def train_diffusion(
    *,
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    run_dir: str,
    train_cfg: Mapping[str, Any],
    loader_cfg: Mapping[str, Any],
    diffusion_cfg: Mapping[str, Any],
    validation_contract: Mapping[str, Any] | None = None,
    native_eval: Mapping[str, Any] | None = None,
    phase: str = "finetune",
) -> dict[str, Any]:
    """
    Run the configured training stages and persist model and resume state.

    On a fresh run, fit or load the configured coefficient normalizer and save
    it alongside the run's checkpoints. Resume instead reuses those saved
    statistics and checks the diffusion and validation contracts. Validation
    selects best weights using sampled native NRMSE when enabled, or denoising
    loss otherwise; latest is the full continuation state.

    Inputs are an initialized (possibly DDP-wrapped) denoiser and window-level
    train/validation loaders. The merged train_cfg defines stage lengths,
    freeze and LR settings; loader_cfg determines epoch length for streaming
    data; diffusion_cfg defines target parameterization, noise schedule,
    sampling validation and normalization. The run directory owns normalizer
    and checkpoint artifacts; native_eval supplies codecs/statistics for the
    sampled native metric.

    Initialization establishes schedule, AMP/scaler and the frozen training
    normalizer. On resume, checkpoint metadata and state must match the
    current schedule, objective and stage contract; optimizer/scheduler state
    is reconstructed before restoration. Each stage applies its own trainable
    block and step budget. Epoch execution uses random diffusion timesteps;
    sampled validation is optionally run at configured intervals. The chosen
    validation metric governs best-so-far and early-stop bookkeeping. Latest
    resume snapshots include the stage/epoch cursor and training state; model-
    only best/epoch snapshots support inference.
    """
    os.makedirs(run_dir, exist_ok=True)
    base_model = unwrap_model(model)

    stages = train_cfg["stages"]
    resume_flag = bool(train_cfg.get("resume", False))
    allow_legacy_ddp_rng_resume = bool(train_cfg.get("allow_legacy_ddp_rng_resume", False))
    allow_legacy_state_manifest = bool(train_cfg.get("allow_legacy_state_manifest", False))
    resolved_validation_contract = None if validation_contract is None else dict(validation_contract)
    early_patience = int(train_cfg["early_stop"]["patience"])
    early_delta = float(train_cfg["early_stop"].get("delta", 0.0))
    amp_enabled_cfg = bool(train_cfg.get("amp", {}).get("enable", True))
    use_adamw = bool(train_cfg["optimizer"]["use_adamw"])

    bpe = loader_cfg.get("batches_per_epoch")
    if bpe is not None:
        train_batches_per_epoch = int(bpe)
    else:
        try:
            train_batches_per_epoch = len(train_loader)
        except TypeError:
            raise ValueError("Streaming diffusion training requires loader.batches_per_epoch.")
    val_batches_per_epoch = loader_cfg.get("val_batches_per_epoch", None)
    if val_batches_per_epoch is not None:
        val_batches_per_epoch = int(val_batches_per_epoch)

    try:
        train_loader_len = len(train_loader)
    except TypeError:
        train_loader_len = None
    try:
        val_loader_len = len(val_loader)
    except TypeError:
        val_loader_len = None
    if train_loader_len == 0:
        raise ValueError(
            "Training DataLoader is empty. Check embedding source, shot split, and window cache materialization."
        )
    if val_loader_len == 0:
        raise ValueError(
            "Validation DataLoader is empty. Common cause: per-rank val batch exceeds the val "
            "shard size under drop_last=True (e.g. global batch 4096 with 3000 sampled val windows). "
            "Check embedding source, shot split, and window cache materialization."
        )

    # Initialize the training noise schedule and precision once for use by all stages.
    device, amp_enabled, amp_dtype = get_amp_config(model=base_model, enable=amp_enabled_cfg)
    schedule = DiffusionSchedule(
        num_timesteps=int(diffusion_cfg.get("num_timesteps", 1000)),
        schedule=str(diffusion_cfg.get("beta_schedule", "cosine")),
        device=device,
    )
    objective = str(diffusion_cfg.get("objective", "eps")).lower()
    if objective not in {"eps", "x0", "v"}:
        raise ValueError("diffusion.objective must be one of: eps, x0, v.")
    validation_cfg = diffusion_cfg.get("validation", {})
    if not isinstance(validation_cfg, Mapping):
        validation_cfg = {}
    sampled_val_enabled = bool(validation_cfg.get("sampled_nrmse", True)) and native_eval is not None
    sampled_val_max_windows = int(validation_cfg.get("sampled_nrmse_windows", 3000))
    sampled_val_sample_steps = int(validation_cfg.get("sampled_nrmse_sample_steps", 2))
    sampled_val_seed = int(validation_cfg.get("sampled_nrmse_seed", 314159))
    val_every_epochs = max(1, int(validation_cfg.get("every_epochs", 1)))
    output_space = str(diffusion_cfg.get("output_space", "dct") or "dct").strip().lower()
    if output_space not in {"dct", "native"}:
        raise ValueError(f"diffusion.output_space must be 'dct' or 'native', got {output_space!r}.")
    val_metric_name = "sampled_native_nrmse" if sampled_val_enabled else "diffusion_loss"
    checkpoint_every_epochs = resolve_checkpoint_every_epochs(train_cfg, phase=phase)
    save_latest_every_epochs = max(1, int(train_cfg.get("save_latest_every_epochs", 1)))
    use_scaler = (device.type == "cuda") and amp_enabled and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_scaler)

    # Load frozen diffusion-target statistics on resume/source reuse; otherwise compute them from training only.
    normalization_cfg = diffusion_cfg.get("output_normalization", {})
    if not isinstance(normalization_cfg, Mapping):
        normalization_cfg = {}
    normalization_mode = str(normalization_cfg.get("mode", "none")).lower()
    output_normalizer: DiffusionOutputNormalizer | None = None
    if normalization_mode not in {"", "none", "off", "false", "0"}:
        output_specs = getattr(base_model, "output_specs", None)
        if output_specs is None:
            raise ValueError("Diffusion output normalization requires model.output_specs.")
        normalizer_path = normalizer_path_for_run(run_dir)
        # Tiny smoke subsets need not contain an observation for every paper target.
        # For those runs the entrypoint supplies the matching frozen training statistics.
        frozen_source = normalization_cfg.get("source_path")
        if resume_flag or frozen_source:
            source = normalizer_path if resume_flag else frozen_source
            if resume_flag and not normalizer_path.is_file():
                raise FileNotFoundError(f"Missing saved output normalizer for resume: {normalizer_path}")
            output_normalizer = DiffusionOutputNormalizer.load(
                source,
                output_specs=output_specs,
                expected_output_space=output_space,
                expected_mode=normalization_mode,
                expected_std_floor=float(normalization_cfg.get("std_floor", 1e-6)),
                expected_metadata=normalization_cfg,
            )
            if is_rank0():
                logger.info("Loaded diffusion output normalizer from %s", source)
        else:
            output_normalizer = compute_output_normalizer(
                loader=train_loader,
                output_specs=output_specs,
                device=device,
                mode=normalization_mode,
                std_floor=float(normalization_cfg.get("std_floor", 1e-6)),
                log_interval=int(normalization_cfg.get("log_interval", 50000)),
                output_space=output_space,
            )
        if not resume_flag:
            if is_rank0():
                output_normalizer.save(normalizer_path)
            barrier()

    total_params = sum(p.numel() for p in base_model.parameters())
    if is_rank0():
        logger.info("Diffusion train setup: params=%d, batches/epoch=%d", total_params, train_batches_per_epoch)
        if is_distributed():
            logger.info("Diffusion DDP: rank=%d/%d", get_rank(), get_world_size())
        logger.info(
            "Diffusion: timesteps=%d schedule=%s objective=%s val_metric=%s",
            schedule.num_timesteps,
            schedule.schedule,
            objective,
            val_metric_name,
        )
        if output_normalizer is not None:
            logger.info("Diffusion output normalization: %s", output_normalizer.metadata())
        if sampled_val_enabled:
            logger.info(
                "Sampled validation: windows=%d sample_steps=%d seed=%d every=%d epoch(s)",
                sampled_val_max_windows,
                sampled_val_sample_steps,
                sampled_val_seed,
                val_every_epochs,
            )
        else:
            logger.info("Validation: every %d epoch(s)", val_every_epochs)
        logger.info("Epoch checkpoints: every %d epoch(s)", checkpoint_every_epochs)
        logger.info("save_latest: every %d epoch(s)", save_latest_every_epochs)
        logger.info("Stages:")
        for stage in stages:
            logger.info("  - %s", stage["name"])
            logger.info("      epochs      : %s", stage["epochs"])
            logger.info("      freeze      : %r", stage["freeze"])
            logger.info("      lr          : %r", stage["optimizer"]["lr"])
            logger.info("      wd          : %r", stage["optimizer"]["wd"])
            logger.info("      grad_acc    : %d", stage["scheduler"]["grad_accum_steps"])
            logger.info("      lr_schedule : linear warmup + cosine decay to 0")
            bb_warmup_epochs = int(stage["scheduler"].get("backbone_warmup_epochs", 0))
            if bb_warmup_epochs > 0:
                logger.info("      backbone_warmup_epochs : %d", bb_warmup_epochs)

    best_val = float("inf")
    bad_epochs = 0
    global_step = 0
    start_stage_idx = 0
    start_epoch_in_stage = 1
    resume_lineage_exact = True
    last_resume_rng_mode = "fresh"
    last_resume_rng_fork_seed: int | None = None

    # Restore stage position and validate metadata before rebuilding its optimizer and scheduler.
    # 1. Restore model and cursor metadata, then check the run contract before
    # entering the requested continuation stage.
    if resume_flag:
        _start_epoch_global, best_val, meta = resume_from_latest(
            run_dir=run_dir,
            model=base_model,
            optimizer=None,
            scheduler=None,
            scaler=None,
            map_location=str(device),
            rng_rank=(get_rank() if is_distributed() else None),
            allow_legacy_ddp_rng_resume=allow_legacy_ddp_rng_resume,
            allow_legacy_state_manifest=allow_legacy_state_manifest,
        )
        start_stage_idx, last_epoch_in_stage = _validate_resume_checkpoint_contract(
            meta=meta,
            diffusion_cfg=diffusion_cfg,
            stages=stages,
            val_metric_name=val_metric_name,
        )
        resumed_validation_contract = meta.get("validation_contract")
        if resumed_validation_contract is None:
            logger.warning(
                "Legacy checkpoint has no validation_contract; preserving the caller's existing snapshot selection."
            )
        elif not isinstance(resumed_validation_contract, Mapping):
            raise TypeError("Resume checkpoint validation_contract must be a mapping when present.")
        elif resolved_validation_contract is None:
            raise ValueError(
                "Resume checkpoint contains validation_contract but the caller did not provide the current contract."
            )
        elif dict(resumed_validation_contract) != resolved_validation_contract:
            raise ValueError(
                "Resume validation/cache-selection contract differs from checkpoint metadata: "
                f"current={resolved_validation_contract!r}, checkpoint={dict(resumed_validation_contract)!r}."
            )
        resumed_normalization = meta.get("output_normalization")
        if output_normalizer is not None:
            if not isinstance(resumed_normalization, Mapping):
                raise ValueError(
                    "Resume checkpoint metadata must contain output_normalization for an enabled normalizer."
                )
            output_normalizer.validate_metadata(resumed_normalization)
        elif isinstance(resumed_normalization, Mapping):
            resumed_mode = str(resumed_normalization.get("mode", "none") or "none").strip().lower()
            if resumed_mode not in {"", "none", "off", "false", "0"}:
                raise ValueError(
                    "Resume normalization contract mismatch: config disables normalization but checkpoint uses "
                    f"mode={resumed_mode!r}."
                )
        elif resumed_normalization is not None:
            raise TypeError("Resume checkpoint output_normalization must be a mapping or null.")
        bad_epochs = int(meta.get("bad_epochs", 0))
        global_step = int(meta.get("global_step", 0))
        start_epoch_in_stage = max(1, last_epoch_in_stage + 1)
        rank_rng_exact = bool(meta.get("_resume_rank_rng_exact", False))
        state_manifest_exact = bool(meta.get("_resume_state_manifest_exact", False))
        resume_lineage_exact = (
            bool(meta.get("resume_lineage_exact", True))
            and rank_rng_exact
            and state_manifest_exact
        )
        last_resume_rng_mode = str(meta.get("_resume_rng_mode", "unknown"))
        fork_seed_raw = meta.get("_resume_rng_fork_seed")
        last_resume_rng_fork_seed = None if fork_seed_raw is None else int(fork_seed_raw)
        if is_rank0():
            logger.info(
                "[resume] Fail-closed loaded latest diffusion checkpoint: stage_idx=%d, next_epoch_in_stage=%d, "
                "global_step=%d, best_val=%.6f, rank_rng_exact=%s, state_manifest_exact=%s",
                start_stage_idx,
                start_epoch_in_stage,
                global_step,
                best_val,
                rank_rng_exact,
                state_manifest_exact,
            )
            if not rank_rng_exact:
                logger.warning(
                    "[resume] Legacy DDP RNG opt-in is active: continuation is deterministic per rank but "
                    "not bitwise-exact (mode=%s, rank0_fork_seed=%s).",
                    last_resume_rng_mode,
                    last_resume_rng_fork_seed,
                )
            if not state_manifest_exact:
                logger.warning(
                    "[resume] Legacy state-manifest opt-in is active: component generation integrity could not be "
                    "verified before load; continuation lineage is marked non-exact."
                )

    history: dict[str, Any] = {"stages": {}}
    total_epochs_run = 0

    # Stages independently control trainable model blocks, optimizer rates, and warmup duration.
    for stage_idx, stage in enumerate(stages):
        if stage_idx < start_stage_idx:
            total_epochs_run += int(stage["epochs"])
            continue

        name = stage["name"]
        epochs = int(stage["epochs"])
        history["stages"].setdefault(name, [])

        freeze_cfg = stage["freeze"]
        lr_cfg = stage["optimizer"]["lr"]
        wd_cfg = stage["optimizer"]["wd"]
        grad_accum_steps = int(stage["scheduler"]["grad_accum_steps"])
        steps_per_epoch = math.ceil(train_batches_per_epoch / max(1, grad_accum_steps))
        total_steps = steps_per_epoch * epochs
        warmup_frac = float(stage["scheduler"].get("warmup_steps_fraction", 0.0))
        warmup_steps = int(round(max(0.0, min(1.0, warmup_frac)) * total_steps))
        backbone_warmup_epochs = int(stage["scheduler"].get("backbone_warmup_epochs", 0))
        lr_backbone = float(lr_cfg["backbone"])
        backbone_warmup_steps = (
            backbone_warmup_epochs * steps_per_epoch
            if backbone_warmup_epochs > 0 and lr_backbone > 0.0
            else 0
        )

        # 2. Establish the stage trainable set and optimizer groups before restoring
        # state or wrapping the model in DDP.
        apply_stage_freeze_policy(
            model=base_model,
            freeze_token_encoder=bool(freeze_cfg["token_encoder"]),
            freeze_backbone=bool(freeze_cfg["backbone"]),
            freeze_modality_heads=bool(freeze_cfg["modality_heads"]),
            freeze_output_adapters=bool(freeze_cfg["output_adapters"]),
        )
        optimizer, scheduler = build_optimizer_and_scheduler(
            model=base_model,
            lr_token_encoder=float(lr_cfg["token_encoder"]),
            wd_token_encoder=float(wd_cfg["token_encoder"]),
            lr_backbone=lr_backbone,
            wd_backbone=float(wd_cfg["backbone"]),
            lr_modality_heads=float(lr_cfg["modality_heads"]),
            wd_modality_heads=float(wd_cfg["modality_heads"]),
            lr_output_adapters=float(lr_cfg["output_adapters"]),
            wd_output_adapters=float(wd_cfg["output_adapters"]),
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            use_adamw=use_adamw,
            backbone_warmup_steps=backbone_warmup_steps,
        )

        # 3. Restore continuation states only for the resumed stage; a declared
        # fresh-stage transition keeps the newly initialized optimizer.
        if resume_flag and stage_idx == start_stage_idx:
            # Stage-advance rewinds keep optimizer/scheduler/scaler files on disk so the
            # strict resume file check passes, but mark fresh_stage_optimizer to rebuild
            # them under the current stage LR schedule (e.g. new backbone LR for ft_full).
            fresh_stage_optimizer = bool(meta.get("fresh_stage_optimizer", False))
            if fresh_stage_optimizer:
                if is_rank0():
                    logger.info(
                        "[resume] fresh_stage_optimizer=1: keeping newly built optimizer/scheduler/scaler "
                        "for diffusion stage %s (lr_backbone=%g).",
                        name,
                        lr_backbone,
                    )
            else:
                _, _, _ = resume_from_latest(
                    run_dir=run_dir,
                    model=base_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    map_location=str(device),
                    load_model=False,
                    rng_rank=(get_rank() if is_distributed() else None),
                    allow_legacy_ddp_rng_resume=allow_legacy_ddp_rng_resume,
                    allow_legacy_state_manifest=allow_legacy_state_manifest,
                )
                if is_rank0():
                    logger.info("[resume] Restored optimizer/scheduler/scaler for diffusion stage %s.", name)

        # Rewrap after the stage freeze policy so DDP observes the active set of parameters.
        forward_model = wrap_ddp_if_needed(base_model, device)

        # 4. Execute the remaining epochs of this stage using its own step budget
        # and the shared schedule/normalizer.
        for epoch_in_stage in range(start_epoch_in_stage if stage_idx == start_stage_idx else 1, epochs + 1):
            epoch_global = total_epochs_run + epoch_in_stage
            _set_loader_epoch(train_loader, epoch_global)
            train_loss, global_step = _run_diffusion_epoch(
                model=forward_model,
                loader=train_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                schedule=schedule,
                objective=objective,
                output_normalizer=output_normalizer,
                device=device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                grad_accum_steps=grad_accum_steps,
                train=True,
                global_step=global_step,
                max_batches=train_batches_per_epoch,
                epoch_global=epoch_global,
            )
            val_diffusion_loss: float | None = None
            val_sampled_nrmse: float | None = None
            final_epoch = stage_idx == len(stages) - 1 and epoch_in_stage == epochs
            run_validation = final_epoch or (epoch_global % val_every_epochs) == 0
            # Run sampled native-space NRMSE or diffusion loss according to the validation contract.
            if run_validation:
                if sampled_val_enabled:
                    _set_loader_epoch(val_loader, 0)
                    val_sampled_nrmse = _sampled_native_nrmse_validation(
                        model=forward_model,
                        loader=val_loader,
                        schedule=schedule,
                        objective=objective,
                        output_normalizer=output_normalizer,
                        device=device,
                        amp_enabled=amp_enabled,
                        native_eval=native_eval or {},
                        max_windows=sampled_val_max_windows,
                        sample_steps=sampled_val_sample_steps,
                        seed=sampled_val_seed,
                        output_space=output_space,
                    )
                else:
                    _set_loader_epoch(val_loader, epoch_global)
                    val_diffusion_loss, _ = _run_diffusion_epoch(
                        model=forward_model,
                        loader=val_loader,
                        optimizer=None,
                        scheduler=None,
                        scaler=None,
                        schedule=schedule,
                        objective=objective,
                        output_normalizer=output_normalizer,
                        device=device,
                        amp_enabled=amp_enabled,
                        amp_dtype=amp_dtype,
                        grad_accum_steps=1,
                        train=False,
                        global_step=global_step,
                        max_batches=val_batches_per_epoch,
                    )
                val_loss = float(val_sampled_nrmse if val_sampled_nrmse is not None else val_diffusion_loss)
            else:
                val_loss = float(best_val)

            val_loss_for_history = val_loss if run_validation else None
            # Only a measured validation epoch can improve the best metric or increase the patience counter.
            improved = run_validation and ((val_loss + early_delta) < best_val)
            diffusion_meta = {
                "objective": objective,
                "num_timesteps": int(schedule.num_timesteps),
                "beta_schedule": str(schedule.schedule),
                "val_metric": val_metric_name,
                "val_diffusion_loss": None if val_diffusion_loss is None else float(val_diffusion_loss),
                "val_sampled_nrmse": None if val_sampled_nrmse is None else float(val_sampled_nrmse),
                "val_sampled_nrmse_windows": int(sampled_val_max_windows),
                "val_sampled_nrmse_sample_steps": int(sampled_val_sample_steps),
                "output_normalization": None if output_normalizer is None else output_normalizer.metadata(),
                "output_space": output_space,
                "world_size": get_world_size(),
                "resume_lineage_exact": bool(resume_lineage_exact),
                "last_resume_rng_mode": last_resume_rng_mode,
            }
            if last_resume_rng_fork_seed is not None:
                diffusion_meta["last_resume_rank0_rng_fork_seed"] = int(last_resume_rng_fork_seed)
            if resolved_validation_contract is not None:
                diffusion_meta["validation_contract"] = resolved_validation_contract

            if improved:
                best_val = val_loss
                bad_epochs = 0
                if is_rank0():
                    save_best(
                        run_dir=run_dir,
                        model=base_model,
                        epoch=epoch_global,
                        best_val=best_val,
                        extra_meta={
                            **diffusion_meta,
                            "stage_index": stage_idx,
                            "stage_name": name,
                            "epoch_in_stage": epoch_in_stage,
                        },
                    )
            elif run_validation:
                bad_epochs += 1

            stopping_early = 0 < early_patience <= bad_epochs
            save_latest_this_epoch = final_epoch or stopping_early or (epoch_global % save_latest_every_epochs) == 0
            rng_generation = (
                f"epoch_{epoch_global:06d}_step_{global_step:012d}"
                if save_latest_this_epoch and is_distributed()
                else None
            )
            # Every rank must publish its RNG snapshot before rank zero can assemble the complete latest checkpoint.
            if save_latest_this_epoch and is_distributed():
                assert rng_generation is not None
                save_rank_rng_state(
                    run_dir=run_dir,
                    rank=get_rank(),
                    epoch=epoch_global,
                    global_step=global_step,
                    generation=rng_generation,
                )
                barrier()
            if is_rank0():
                if checkpoint_every_epochs > 0 and (epoch_global % checkpoint_every_epochs) == 0:
                    save_epoch_checkpoint(
                        run_dir=run_dir,
                        model=base_model,
                        epoch=epoch_global,
                        metric=val_loss,
                        extra_meta={
                            **diffusion_meta,
                            "stage_index": stage_idx,
                            "stage_name": name,
                            "epoch_in_stage": epoch_in_stage,
                            "global_step": global_step,
                            "train_loss": float(train_loss),
                        },
                    )
                # The latest checkpoint retains the optimizer and schedule for strict continuation of the same stage.
                if save_latest_this_epoch:
                    save_latest(
                        run_dir=run_dir,
                        model=base_model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        epoch=epoch_global,
                        global_step=global_step,
                        best_val_so_far=best_val,
                        bad_epochs=bad_epochs,
                        extra_meta={
                            **diffusion_meta,
                            "stage_index": stage_idx,
                            "stage_name": name,
                            "epoch_in_stage": epoch_in_stage,
                            **({"rng_generation": rng_generation} if rng_generation is not None else {}),
                        },
                        require_complete_state=True,
                    )

                if run_validation:
                    logger.info(
                        "Diffusion Stage %s | Epoch %d/%d (global=%d) | step=%d | "
                        "train=%.6f, val=%.6f (%s), best=%.6f | no_improve=%d/%d",
                        name,
                        epoch_in_stage,
                        epochs,
                        epoch_global,
                        global_step,
                        train_loss,
                        val_loss,
                        val_metric_name,
                        best_val,
                        bad_epochs,
                        early_patience,
                    )
                else:
                    logger.info(
                        "Diffusion Stage %s | Epoch %d/%d (global=%d) | step=%d | "
                        "train=%.6f, val=skipped, best=%.6f | no_improve=%d/%d",
                        name,
                        epoch_in_stage,
                        epochs,
                        epoch_global,
                        global_step,
                        train_loss,
                        best_val,
                        bad_epochs,
                        early_patience,
                    )
            barrier()
            history["stages"][name].append(
                {
                    "epoch_global": epoch_global,
                    "epoch_in_stage": epoch_in_stage,
                    "train_loss": train_loss,
                    "val_loss": val_loss_for_history,
                    "val_metric": val_metric_name,
                    "val_diffusion_loss": val_diffusion_loss,
                    "val_sampled_nrmse": val_sampled_nrmse,
                    "best_val": best_val,
                    "global_step": global_step,
                    "bad_epochs": bad_epochs,
                    "improved": improved,
                }
            )

            if stopping_early:
                total_epochs_run += epoch_in_stage
                history["best_val"] = best_val
                history["epochs_run"] = total_epochs_run
                history["global_step"] = global_step
                return history

        total_epochs_run += epochs
        start_epoch_in_stage = 1
        del forward_model

    history["best_val"] = best_val
    history["epochs_run"] = total_epochs_run
    history["global_step"] = global_step
    return history


def _set_loader_epoch(loader: DataLoader, epoch: int) -> None:
    sampler = getattr(loader, "sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(int(epoch))


def _run_diffusion_epoch(
    *,
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: torch.amp.GradScaler | None,
    schedule: DiffusionSchedule,
    objective: str,
    output_normalizer: DiffusionOutputNormalizer | None,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
    grad_accum_steps: int,
    train: bool,
    global_step: int,
    max_batches: int | None,
    epoch_global: int | None = None,
) -> tuple[float, int]:
    """
    Execute one denoising-loss epoch and return mean loss and cumulative global step.

    Only training runs backpropagate and update optimizer/scheduler state.
    global_step advances on actual optimizer steps, not on every microbatch.

    Uses the loader's MMTCollate contract, moves each batch to the model
    device, then calls _diffusion_loss. Training runs optimizer/scaler and
    scheduler steps (with configured accumulation); validation runs without
    gradient updates. Return the mean objective-space loss and cumulative optimizer
    step cursor for the outer stage/global-step bookkeeping. Batch timing
    breaks loader wait, transfer, forward and optimization into seconds.
    """
    if train and optimizer is None:
        raise ValueError("optimizer must be provided when train=True.")

    model.train(train)
    if train:
        optimizer.zero_grad(set_to_none=True)

    loss_sum = 0.0
    loss_count = 0
    t_before_next = time.perf_counter()
    # Evaluation uses the same noise loss with gradients disabled; training accumulates optimizer gradients across batches.
    with torch.set_grad_enabled(train):
        for batch_idx, batch_raw in enumerate(loader):
            if (max_batches is not None) and (batch_idx >= max_batches):
                break

            t_after_next = time.perf_counter()
            t0 = time.perf_counter()
            batch = _move_batch_to_device(batch_raw, device)
            t1 = time.perf_counter()
            loss = _diffusion_loss(
                model=model,
                batch=batch,
                schedule=schedule,
                objective=objective,
                output_normalizer=output_normalizer,
                device=device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )
            t2 = time.perf_counter()
            # Synchronize the finite-loss decision so one rank cannot proceed into backward alone.
            finite_flag = torch.tensor(
                int(bool(torch.isfinite(loss.detach()).item())),
                device=device,
                dtype=torch.int32,
            )
            if is_distributed():
                dist.all_reduce(finite_flag, op=dist.ReduceOp.MIN)
            if int(finite_flag.item()) == 0:
                raise RuntimeError(f"Non-finite diffusion loss detected (batch={batch_idx}, train={train}).")

            t3, t4 = 0.0, 0.0
            if train:
                # Scale each minibatch contribution by the accumulation factor before backward.
                loss_for_backward = loss / max(1, grad_accum_steps)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss_for_backward).backward()
                else:
                    loss_for_backward.backward()
                t3 = time.perf_counter()

                should_step = ((batch_idx + 1) % grad_accum_steps == 0) or (
                    (max_batches is not None) and ((batch_idx + 1) >= max_batches)
                )
                if should_step:
                    assert optimizer is not None
                    did_step = True
                    # Unscale fp16 gradients before clipping; check whether GradScaler actually performed the update.
                    if scaler is not None and scaler.is_enabled():
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), _MAX_GRAD_NORM)
                        prev_scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        did_step = scaler.get_scale() >= prev_scale
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), _MAX_GRAD_NORM)
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    # Tie scheduler progress and global_step to successful updates, not attempted ones.
                    if did_step and scheduler is not None:
                        scheduler.step()
                    if did_step:
                        global_step += 1
                t4 = time.perf_counter()

            loss_sum += float(loss.detach().cpu())
            loss_count += 1

            _maybe_log_batch_timing(
                batch_idx=batch_idx,
                epoch_global=epoch_global,
                train=train,
                dt_dataloader=(t_after_next - t_before_next),
                dt_move=(t1 - t0),
                dt_forward=(t2 - t1),
                dt_backward=(t3 - t2) if train else None,
                dt_opt=(t4 - t3) if train else None,
            )
            t_before_next = time.perf_counter()

    # Combine scalar totals across ranks before computing the epoch mean.
    loss_sum, loss_count = reduce_sum_count(loss_sum, loss_count, device=device)
    return float(loss_sum / max(1, loss_count)), global_step
