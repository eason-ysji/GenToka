"""
Shot-level alignment helpers for Task 6's shared Ip-anchored grid.

This wrapper is applied before the ordinary TokaMark window builder. It leaves record timestamps
and geometry unchanged and masks sample values rather than cropping arrays; adding an earlier-
starting diagnostic therefore does not define a different temporal origin for the diagnostic
ablations.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


class AnchorAlignedShotDataset:
    """Mask pre-anchor samples so TokaMark uses one grid for 9/5/1 inputs.

    Upstream TokaMark chooses a window origin from the earliest finite input.
    That would make adding an earlier-starting diagnostic shift every Task 6
    cut time.  This lightweight shot wrapper makes the declared Ip anchor the
    earliest finite input without changing the shared TokaMark window builder.
    """

    def __init__(self, base_dataset: Any, *, anchor_signal: str) -> None:
        self.base_dataset = base_dataset
        self.anchor_signal = str(anchor_signal)
        self.shots_list = base_dataset.shots_list

    def __len__(self) -> int:
        return len(self.base_dataset)

    def get_shot_id(self, index: int) -> Any:
        getter = getattr(self.base_dataset, "get_shot_id", None)
        return getter(index) if callable(getter) else self.shots_list[index]

    @staticmethod
    def _finite_time_mask(record: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """
        Return times (T,), values (..., T), and a per-time Boolean support mask, or None for
        malformed or empty records. A time is supported when both its timestamp and at least one
        value at that time are finite.
        """
        if not isinstance(record, Mapping):
            return None
        times = np.asarray(record.get("time", ()), dtype=np.float64)
        values = np.asarray(record.get("values", ()))
        if times.ndim != 1 or values.ndim == 0 or values.shape[-1] != times.size or times.size == 0:
            return None
        finite_values = (
            np.isfinite(values)
            if values.ndim == 1
            else np.any(np.isfinite(values), axis=tuple(range(values.ndim - 1)))
        )
        return times, values, np.isfinite(times) & finite_values

    def __getitem__(self, index: int) -> dict[str, Any]:
        """
        Retrieve a shot from the base dataset; if Ip has no usable sample, mark the numeric records
        missing so another diagnostic cannot take its place. Otherwise copy just the records
        needing a mask, making values before the first finite anchor (within the stated tolerance)
        NaN along the final axis.
        """
        sample = self.base_dataset[index]
        if not isinstance(sample, Mapping):
            raise TypeError("Task 6 base dataset must return a mapping per shot.")
        output = dict(sample)
        anchor_parts = self._finite_time_mask(output.get(self.anchor_signal))
        if anchor_parts is None or not np.any(anchor_parts[2]):
            # No anchor means no Task 6 window. Empty every record so another
            # diagnostic cannot silently become the time reference.
            for name, record in output.items():
                if not isinstance(record, Mapping):
                    continue
                values = np.asarray(record.get("values", ()))
                if values.size and np.issubdtype(values.dtype, np.number):
                    copied = values.astype(np.float64, copy=True)
                    copied[...] = np.nan
                    output[name] = {**record, "values": copied}
            return output

        anchor_times, _, anchor_valid = anchor_parts
        # Use the first finite anchor timestamp as the common origin for all diagnostic variants.
        anchor_start = float(anchor_times[anchor_valid][0])
        for name, record in output.items():
            parts = self._finite_time_mask(record)
            if parts is None:
                continue
            # Mask samples before that origin on a copy so the wrapped shot dataset remains unchanged.
            times, values, _ = parts
            pre_anchor = (~np.isfinite(times)) | (times < anchor_start - 1e-12)
            if not np.any(pre_anchor):
                continue
            if not np.issubdtype(values.dtype, np.floating):
                copied = values.astype(np.float64)
            else:
                copied = values.copy()
            copied[..., pre_anchor] = np.nan
            output[name] = {**record, "values": copied}
        return output


__all__ = ["AnchorAlignedShotDataset"]
