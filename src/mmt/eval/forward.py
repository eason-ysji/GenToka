"""
Run a forward pass for evaluation and return outputs in native physical units.

This helper:
- samples output coefficients with the diffusion model for a single batch,
- inverts diffusion output normalization, if enabled, to recover codec coefficients,
- converts ID-keyed outputs to name-keyed arrays,
- decodes predictions via signal-specific codecs,
- de-standardizes both predictions and ground truth,
- returns per-window metadata (shot_id, window_index).

It is used by evaluation and trace-saving routines and assumes window-level batches produced by TokaMarkDataset +
collate.
"""

from collections.abc import Mapping, MutableMapping
from typing import Any
import numpy as np

import torch

from mmt.diffusion import DiffusionSchedule, sample_output_embeddings
from mmt.diffusion.normalization import DiffusionOutputNormalizer
from mmt.train.loop_utils import move_batch_to_device
from .decode import decode_and_destandardize, apply_stats


# ======================================================================================================================
# Forward + decode + destandardize
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def diffusion_forward_decode_native(
    batch: MutableMapping[str, Any],
    model: torch.nn.Module,
    device: torch.device,
    stats: Mapping[str, Mapping[str, float]],
    codecs: Mapping[str, Any],
    id_to_name: Mapping[int, str],
    schedule: DiffusionSchedule,
    sample_steps: int | None = None,
    eta: float = 0.0,
    objective: str = "eps",
    start_t: int | None = None,
    x0_clip: float | None = None,
    output_normalizer: DiffusionOutputNormalizer | None = None,
    amp_enabled: bool = True,
    output_space: str = "dct",
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    np.ndarray,
    np.ndarray,
]:
    """
    Return (native truth, native prediction, availability masks, shot IDs, window IDs).

    Signal mappings are keyed by name. Native arrays have shape (B, ...) and
    masks remain aligned with the batch so callers can omit unavailable rows.

    The batch must retain output_native from preprocessing/collation and
    include shot_id, window_index and output_mask. id_to_name converts
    registry-local IDs to physical names for codecs and native statistics.
    The schedule and sampling controls must match the trained objective and
    normalization artifact; sample_output_embeddings generates coefficient
    vectors without reading target values. Inverse DCT and native scaling
    then restore each signal's own shape and units.

    Returns
    -------
    (native_truth, native_prediction, masks, shot_ids, window_indices)
        The first two are dict[str, ndarray] with shape (B, *native_shape),
        aligned with bool availability arrays and one shot/window identity
        per row. Consumers must use masks in metrics rather than treating
        padded or dropped rows as observations.
    """

    def _tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
        t = t.detach().cpu()
        if t.dtype == torch.bfloat16:
            t = t.float()
        return t.numpy()

    batch = move_batch_to_device(batch=batch, device=device)

    if "shot_id" not in batch:
        raise KeyError("`batch` is missing 'shot_id' field required for evaluation.")
    if "window_index" not in batch:
        raise KeyError("`batch` is missing 'window_index' field required for evaluation.")

    # Preserve the shot/window coordinates so decoded predictions can be matched to the original discharge.
    shot_ids = np.asarray(batch["shot_id"])
    window_indices = np.asarray(batch["window_index"])

    if len(window_indices) != len(shot_ids):
        raise ValueError(
            f"`batch['window_index']` length {len(window_indices)} does not match `batch['shot_id']` length "
            f"{len(shot_ids)} in evaluation batch."
        )

    y_true_id = batch["output_native"]
    y_mask_id = batch["output_mask"]

    # Generate coefficient-space predictions from noise, conditioned only on the retained context.
    y_pred_std_id = sample_output_embeddings(
        model=model,
        batch=batch,
        schedule=schedule,
        device=device,
        sample_steps=sample_steps,
        eta=eta,
        objective=objective,
        start_t=start_t,
        x0_clip=x0_clip,
        output_normalizer=output_normalizer,
        amp_enabled=amp_enabled,
    )

    # Use physical signal names rather than registry-local IDs to align predictions, statistics and codecs.
    y_true_t = {id_to_name[sid]: tens for sid, tens in y_true_id.items() if sid in id_to_name}
    y_mask_t = {id_to_name[sid]: tens for sid, tens in y_mask_id.items() if sid in id_to_name}
    y_pred_std_t = {id_to_name[sid]: tens for sid, tens in y_pred_std_id.items() if sid in id_to_name}

    y_true_std = {k: _tensor_to_numpy(v) for k, v in y_true_t.items()}
    y_mask = {k: v.detach().cpu().bool().numpy() for k, v in y_mask_t.items()}
    y_pred_std = {k: _tensor_to_numpy(v) for k, v in y_pred_std_t.items()}

    # Decode predicted coefficients and undo native scaling before producing metric-ready arrays.
    y_pred_native = decode_and_destandardize(
        y_pred_std=y_pred_std,
        y_true_std=y_true_std,
        stats=stats,
        codecs=codecs,
        output_space=output_space,
    )

    y_true_native: dict[str, np.ndarray] = {}
    for name, arr in y_true_std.items():
        if name not in stats:
            y_true_native[name] = arr
            continue
        y_true_native[name] = apply_stats(arr=arr, mean=stats[name]["mean"], std=stats[name]["std"])

    return y_true_native, y_pred_native, y_mask, shot_ids, window_indices
