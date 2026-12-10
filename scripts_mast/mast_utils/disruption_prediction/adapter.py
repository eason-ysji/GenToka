"""
Pre-chunk supervised adapter for the Task 6 Soft-TTD target.

The physical task fetches Ip to establish window timestamps; it is not the learned output. After
windowing but before chunking, this adapter converts the authoritative shot label and cut time into
the single Soft-TTD regression target expected by the supervised stack. The original input and
actuator context remain intact.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from .contract import DisruptionTaskContract, OUTPUT_CANONICAL_NAME
from .data_protocol import DisruptionShotLabel
from .metrics import soft_ttd_target


class DisruptionSupervisedAdapter:
    """
    Replace the physical fetch anchor output with one derived risk scalar.

    The label mapping is keyed by physical shot ID. An optional structured training-window table
    supplies (shot ID, window index) keys. Filtering is limited to shots represented in that table,
    so the validation and test window trajectories remain dense. A valid result contains one output
    sample at t_cut (seconds) and retains label/audit fields; None means that the window should not
    proceed to chunking.
    """

    def __init__(
        self,
        *,
        contract: DisruptionTaskContract,
        labels: Mapping[int, DisruptionShotLabel],
        train_window_selection: np.ndarray | None = None,
    ) -> None:
        self.contract = contract
        self.labels = dict(labels)
        if train_window_selection is None:
            self._selected_train_keys: frozenset[tuple[int, int]] = frozenset()
            self._selected_train_shots: frozenset[int] = frozenset()
        else:
            selected_keys = frozenset(
                (
                    int(row["shot_id"]),
                    int(row["window_index"]),
                )
                for row in train_window_selection
            )
            self._selected_train_keys = selected_keys
            self._selected_train_shots = frozenset(
                shot_id for shot_id, _ in selected_keys
            )

    def __call__(self, window: dict[str, Any] | None) -> dict[str, Any] | None:
        """
        Validate the identity of the incoming raw window and obtain its authoritative shot label.
        On a disruptive shot, only strictly positive time remaining is meaningful; normal shots
        have the contract's fixed normal risk and NaN TTD. Replace the output mapping in place with
        one float32 value and one float64 timestamp (shape (1,) each). The scalar risk is
        dimensionless; event time and TTD are in seconds.
        """
        if window is None:
            return None
        raw_shot_id = window.get("shot_id")
        raw_window_index = window.get("window_index")
        raw_t_cut = window.get("t_cut")
        if (
            isinstance(raw_shot_id, bool)
            or raw_shot_id is None
            or raw_window_index is None
            or raw_t_cut is None
        ):
            raise ValueError(
                "Task 6 window requires shot_id, window_index, and finite t_cut."
            )
        shot_id = int(raw_shot_id)
        window_index = int(raw_window_index)
        t_cut = float(raw_t_cut)
        if shot_id <= 0 or window_index < 0 or not math.isfinite(t_cut):
            raise ValueError(
                "Task 6 window requires a positive shot_id, non-negative "
                "window_index, and finite t_cut."
            )
        label = self.labels.get(shot_id)
        if label is None or label.status != "valid" or label.is_disruptive is None:
            raise ValueError(f"Task 6 window references an ineligible shot {shot_id}.")

        # Only shots covered by the frozen training selection are filtered by their window keys.
        if (
            shot_id in self._selected_train_shots
            and (shot_id, window_index) not in self._selected_train_keys
        ):
            return None

        if label.is_disruptive:
            # Compute time to disruption in seconds at the causal cut, rejecting windows at or after the event.
            if label.t_disruption_s is None:
                raise ValueError(f"Task 6 disruptive shot {shot_id} is missing its event time.")
            ttd_s = float(label.t_disruption_s - t_cut)
            if not math.isfinite(ttd_s) or ttd_s <= 0.0:
                return None
            value = float(
                soft_ttd_target(
                    ttd_s,
                    safe_s=self.contract.target.safe_s,
                    urgent_s=self.contract.target.urgent_s,
                    midpoint_s=self.contract.target.midpoint_s,
                    scale_s=self.contract.target.scale_s,
                )
            )
        else:
            # A finite candidate time in the source CSV is intentionally ignored.
            ttd_s = math.nan
            value = self.contract.target.non_disruptive_value

        # Replace the fetch anchor with one synthetic scalar; retain event metadata for evaluator cross-checks.
        window["output"] = {
            OUTPUT_CANONICAL_NAME: {
                "time": np.asarray([t_cut], dtype=np.float64),
                "values": np.asarray([value], dtype=np.float32),
            }
        }
        window["soft_ttd_y"] = float(value)
        window["ttd_s"] = float(ttd_s)
        window["is_disruptive"] = bool(label.is_disruptive)
        window["t_disruption_s"] = (
            float(label.t_disruption_s) if label.t_disruption_s is not None else math.nan
        )
        return window


__all__ = ["DisruptionSupervisedAdapter"]
