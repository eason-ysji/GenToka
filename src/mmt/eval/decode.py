"""
Decoding and de-standardization utilities for MMT evaluation.

This module converts sampled codec coefficients (after inverting the diffusion
output normalizer, if enabled) into native physical units by:

1) decoding coefficients using signal-specific codecs,
2) inverting the standardization (mean / std).

All functions operate on NumPy arrays (CPU) and are intended for evaluation and trace saving, not training.
"""

from collections.abc import Mapping
from typing import Any
import numpy as np
import logging


# ----------------------------------------------------------------------------------------------------------------------

logger = logging.getLogger("mmt.Eval")


# ======================================================================================================================
# De-standardize
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def apply_stats(arr: np.ndarray, mean: float | np.ndarray, std: float | np.ndarray) -> np.ndarray:
    """
    Undo standardization:  x = x_std * std + mean.

    Supports different stats formats:
      - Scalar mean/std
      - Per-channel: mean/std shape (C,) for arr shaped (B, C, ...)
      - Spatial/video: mean/std shape (H, W) for arr shaped (B, H, W, T)
      - Exact match: mean/std shape == arr.shape[1:]

    Parameters
    ----------
    arr : np.ndarray
        Input array to be destandardized.
    mean : float | np.ndarray
        Mean value for destandardization.
    std : float | np.ndarray
        STD value for destandardization

    Returns
    -------
    np.ndarray
        Destandardized input array.

    The input is a native-layout array, typically with a leading batch axis
    and time last. Scalar stats broadcast globally; array stats are expanded
    over compatible axes according to the shapes below. This inverse
    standardization is performed after codec decoding, not on flattened
    DCT coefficient vectors.
    """

    # ..................................................................................................................
    def _broadcast(stat: np.ndarray) -> np.ndarray:
        """
        Broadcast (reshape) passed statistics.

        Parameters
        ----------
        stat : np.ndarray
            Statistics to be broadcast.

        Returns
        -------
        np.ndarray
            Broadcast (reshaped) statistics.

        Raises
        ------
        ValueError
            If incompatibilities between `arr.shape={arr.shape}` and `stat.shape={stat.shape}`) are detected.

        """

        stat = np.asarray(stat)

        # Exact match (no batch)
        if stat.shape == arr.shape[1:]:
            return stat.reshape((1,) + stat.shape)

        # Video/map stats: (H, W) -> (1, H, W, 1) for arr (B, H, W, T)
        if (arr.ndim >= 4) and (stat.shape == arr.shape[1:-1]):
            return stat.reshape((1,) + stat.shape + (1,))

        # Per-channel stats: (C,) -> (1, C, 1, 1, ...)
        if (arr.ndim >= 2) and (stat.ndim == 1) and (stat.shape[0] == arr.shape[1]):
            shape = [1] * arr.ndim
            shape[1] = stat.shape[0]
            return stat.reshape(shape)

        raise ValueError(f"Incompatible stats shape: `arr.shape={arr.shape}`, `stat.shape={stat.shape}`.")

    # ..................................................................................................................

    mean_arr: np.ndarray = np.asarray(mean)
    std_arr: np.ndarray = np.asarray(std)

    # Scalar stats (or effectively scalar)
    if mean_arr.ndim == 0 or mean_arr.size == 1:
        return arr * std_arr + mean_arr

    mean_b = _broadcast(stat=mean_arr)
    std_b = _broadcast(stat=std_arr) if (std_arr.ndim > 0) and (std_arr.size > 1) else std_arr

    return arr * std_b + mean_b


# ======================================================================================================================
# Decode first, then destandardize
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def decode_and_destandardize(
    y_pred_std: Mapping[str, np.ndarray],
    y_true_std: Mapping[str, np.ndarray],
    stats: Mapping[str, Mapping[str, float]],
    codecs: Mapping[str, Any],
    *,
    output_space: str = "dct",
) -> dict[str, np.ndarray]:
    """
    Decode model outputs from coefficient space and destandardize them in native physical space.

    All inputs are NumPy arrays on CPU:

      - y_pred_std[name] : (B, D)  standardized coefficients (dct) or flattened native (native)
      - y_true_std[name] : (B, ...) standardized native values (only used here to infer the original native shape per
        sample)

    Parameters
    ----------
    y_pred_std : Mapping[str, np.ndarray]
        Mapping with encoded/standardized predicted signal values keyed by signal name.
    y_true_std : Mapping[str, np.ndarray]
        Mapping with standardized native references keyed by signal name.
    stats, codecs : Mapping
        Output decoding / de-standardization inputs (native-space evaluation).
    output_space : str
        ``dct`` (default): codec.decode then destandardize. ``native``: reshape flat preds to true native shape
        then destandardize (no codec).

    Returns
    -------
    y_native : dict[name, np.ndarray]
        Decoded and destandardized predictions in native units.

    Raises
    ------
    ValueError
        If `y_pred_std` has an item with incompatible shape.

    Predictions and native truth are physical-name keyed. For each predicted
    (B,D_sid) coefficient matrix, the truth supplies its target native shape
    (B,...); decode sample rows to that shape using the matching signal
    codec, then apply native mean and std. Missing rows are handled outside
    this function by the availability mask returned from eval.forward.
    No additional diffusion-space affine inversion is performed here.
    """

    y_native: dict[str, np.ndarray] = {}
    space = str(output_space or "dct").strip().lower()

    for name, pred_std in y_pred_std.items():
        if (name not in stats) or (name not in y_true_std):
            continue
        if space != "native" and name not in codecs:
            continue

        if pred_std.ndim != 2:
            raise ValueError(f"`y_pred_std[{name!r}]` expected shape (B, D), got {pred_std.shape}.")

        true_arr = y_true_std[name]
        B = pred_std.shape[0]
        original_shape = true_arr.shape[1:]  # (...,)

        if space == "native":
            expected = int(np.prod(original_shape)) if original_shape else int(pred_std.shape[1])
            if int(pred_std.shape[1]) != expected:
                raise ValueError(
                    f"`y_pred_std[{name!r}]` dim {pred_std.shape[1]} != expected native flat dim {expected}."
                )
            decoded = pred_std.reshape((B,) + tuple(original_shape))
        else:
            codec = codecs[name]
            # Decode each sample separately
            # Each vector must be scattered and inverted against its original signal-specific tensor shape.
            decoded = np.stack(
                [codec.decode(z=pred_std[b], original_shape=original_shape) for b in range(B)],
                axis=0,
            )  # (B, ...)

        y_native[name] = apply_stats(arr=decoded, mean=stats[name]["mean"], std=stats[name]["std"])

    return y_native
