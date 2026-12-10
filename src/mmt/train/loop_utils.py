"""
Batch transfer and timing helpers shared by diffusion training and evaluation.

The helpers share the same MMTCollate field layout between training and
evaluation. Transfer changes the tensors' devices, not their semantic
normalization or token ordering. Timing is measured in seconds per batch,
with limited INFO logging in the first epoch and DEBUG for full traces.
"""

from __future__ import annotations

import logging
from collections.abc import MutableMapping
from typing import Any, Hashable

import torch
from torch import Tensor



# ----------------------------------------------------------------------------------------------------------------------

logger = logging.getLogger("mmt.Train")

# Maximum gradient norm for clipping
_MAX_GRAD_NORM = 1.0

# How many batch-level timing lines to show at INFO during the *first* global epoch.
# If DEBUG logging is enabled, we will log timing for every batch at DEBUG.
_LOG_FIRST_EPOCH_BATCHES_INFO = 5


# ----------------------------------------------------------------------------------------------------------------------
def _maybe_log_batch_timing(
    *,
    batch_idx: int,
    epoch_global: int | None,
    train: bool,
    dt_dataloader: float,
    dt_move: float,
    dt_forward: float,
    dt_backward: float | None,
    dt_opt: float | None,
) -> None:
    """Log per-batch timing without spamming INFO logs."""

    if logger.isEnabledFor(logging.DEBUG):
        level = logging.DEBUG
    else:
        eg = 1 if (epoch_global is None) else int(epoch_global)
        if (eg <= 1) and (batch_idx < _LOG_FIRST_EPOCH_BATCHES_INFO):
            level = logging.INFO
        else:
            return

    phase = "TRAIN" if train else "VAL"
    parts: list[str] = [
        f"time dataloader={dt_dataloader:.4f}s",
        f"move={dt_move:.4f}s",
        f"forward={dt_forward:.4f}s",
    ]
    if train:
        if dt_backward is not None:
            parts.append(f"backward={dt_backward:.4f}s")
        if dt_opt is not None:
            parts.append(f"opt={dt_opt:.4f}s")

    logger.log(level, "[TIMING %s] batch %d: %s", phase, batch_idx, "  ".join(parts))


# ======================================================================================================================
# Batch → device helpers
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def move_batch_to_device(  # NOSONAR - Ignore cognitive complexity
    batch: MutableMapping[str, Any], device: torch.device
) -> MutableMapping[str, Any]:
    """
    Move all tensor components of the collated batch to the given device.

    Notes
    -----
    • On MPS we force synchronous copies (non_blocking=False). This avoids rare metadata corruption observed with
    num_workers=0.
    • On CUDA we use non_blocking=True only when the source tensor is CPU pinned memory (otherwise it provides no
    benefit).

    Returns
    -------
    MutableMapping[str, Any]
        Specified `batch` moved to specified `device`.

    Raises
    ------
    TypeError
        If `batch["emb"]` is not a valid mapping (dict[int, Tensor]).
        If `batch["emb_index"]` is not a valid mapping (dict[int, Tensor]).
        If `batch["output_emb"]` is not a Tensor or list[Tensor].

    Packed dictionaries (emb, emb_index) remain keyed
    by numeric signal ID, and dense metadata remains (B,L). Output vectors
    and availability mappings are transferred without concatenating signals
    or changing their shapes. Metadata identifiers such as shot/window lists
    remain host-side objects. This function updates the mutable batch mapping
    and returns it for direct use by the denoiser. Optional packed native
    context is not transferred by this helper; the release model reads DCT
    context only. A CPU device request returns the input mapping directly.
    """

    # ..................................................................................................................
    def _to(tens: Tensor) -> Tensor:
        """Tensor dtype and/or device conversion for input tensor."""

        if tens.device == device:
            return tens

        if device.type == "mps":
            return tens.to(device, non_blocking=False)

        if device.type == "cuda":
            # non_blocking only helps for CPU->CUDA when source is pinned
            nb = (tens.device.type == "cpu") and tens.is_pinned()
            return tens.to(device, non_blocking=nb)

        # Fallback (e.g., xpu / other)
        return tens.to(device, non_blocking=False)

    # ..................................................................................................................

    if device.type == "cpu":
        return batch

    # Core token tensors
    for key in [
        "pos",
        "id",
        "mod",
        "role",
        "padding_mask",
        "input_mask",
        "actuator_mask",
    ]:
        val = batch.get(key, None)
        if isinstance(val, Tensor):
            batch[key] = _to(tens=val)

    # Packed embeddings (by signal_id): dict[int, Tensor] + dict[int, LongTensor]
    # The encoder consumes packed coefficient tensors and their scatter indices; both need to follow the model to its device.
    emb = batch.get("emb", None)
    if isinstance(emb, dict):
        batch["emb"] = {k: _to(tens=v) for k, v in emb.items() if isinstance(v, Tensor)}
    elif emb is not None:
        raise TypeError(f"`batch['emb']` must be a dict[int, Tensor] (packed), got {type(emb)}.")

    emb_index = batch.get("emb_index", None)
    if isinstance(emb_index, dict):
        batch["emb_index"] = {k: _to(tens=v) for k, v in emb_index.items() if isinstance(v, Tensor)}
    elif emb_index is not None:
        raise TypeError(f"`batch['emb_index']` must be a dict[int, Tensor], got {type(emb_index)}.")

    # Outputs: coeff-space embeddings
    output_emb = batch.get("output_emb", None)
    if isinstance(output_emb, dict):
        new_oe: dict[Hashable, Tensor] = {}
        for k, v in output_emb.items():
            if isinstance(v, Tensor):
                new_oe[k] = _to(tens=v)
            elif isinstance(v, list):
                if not v:
                    continue
                stacked = torch.stack(
                    [t if isinstance(t, Tensor) else torch.as_tensor(t) for t in v],
                    dim=0,
                )
                new_oe[k] = _to(tens=stacked)
            else:
                raise TypeError(f"`batch['output_emb'][{k!r}]` must be Tensor or list[Tensor], got {type(v)}.")
        batch["output_emb"] = new_oe

    # Output masks
    output_mask = batch.get("output_mask", None)
    if isinstance(output_mask, dict):
        batch["output_mask"] = {k: _to(tens=v) for k, v in output_mask.items()}

    # Optional: native output
    output_native = batch.get("output_native", None)
    if isinstance(output_native, dict):
        batch["output_native"] = {k: _to(tens=v) for k, v in output_native.items()}

    return batch


# ======================================================================================================================
# LR helpers
# ======================================================================================================================
