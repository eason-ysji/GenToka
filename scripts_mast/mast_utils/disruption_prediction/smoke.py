"""
Small, deterministic Task 6 smoke-cohort eligibility predicate.

Select tiny subsets from the already frozen Task 6 splits for structural pipeline checks. When a
local Zarr root is available, require anchor and actuator arrays to exist; this is not a guarantee
that a shot has all finite context samples. Selection never invents labels or crosses split
boundaries.
"""

from __future__ import annotations

import os
import random
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .contract import contract_from_task_definition
from .data_protocol import load_disruption_data_protocol


def build_disruption_smoke_shot_filter(
    cfg_mmt: Any,
    cfg_task: Mapping[str, Any],
) -> Callable[[int], bool]:
    """Require a valid label and all structurally required smoke arrays.

    The physical Ip anchor is always required.  Task-specific actuator context
    is also required so a smoke run cannot fail merely because its tiny,
    randomly selected cohort happens to contain a shot without the newly
    introduced context array.  Inputs remain governed by the normal valid
    window policy, matching formal training.
    """

    contract = contract_from_task_definition(cfg_task)
    protocol = load_disruption_data_protocol(contract)
    # Filter from label-eligible shots before checking structural presence of required arrays.
    eligible = set(protocol.eligible_labels)
    override = os.environ.get("GENTOKA_LOCAL_ZARR_PATH", "").strip()
    configured = str(cfg_mmt.data.get("local_path") or "").strip()
    root = Path(override or configured).expanduser() if (override or configured) else None
    required_refs = tuple(
        dict.fromkeys((contract.anchor, *contract.actuators))
    )

    def _eligible(shot_id: int) -> bool:
        value = int(shot_id)
        if value not in eligible:
            return False
        if root is None or not root.is_dir():
            return True
        shot_root = root / f"{value}.zarr"
        for ref in required_refs:
            array = shot_root / ref.source / ref.signal
            if not ((array / ".zarray").is_file() or (array / "zarr.json").is_file()):
                return False
        return True

    return _eligible


def resolve_disruption_smoke_shots(
    cfg_mmt: Any,
    cfg_task: Mapping[str, Any],
    *,
    n_train: int = 2,
) -> tuple[list[int], list[int], list[int]]:
    """
    Return a tiny class-complete subset from each frozen Task 6 split.

    Use the runtime seed to shuffle eligible normal and disruptive shots separately. Request two
    validation and two test shots, one of each class, and the specified train count (the single-
    shot train case uses a disruptive shot). Fail if a required class or requested count cannot be
    met.
    """

    contract = contract_from_task_definition(cfg_task)
    protocol = load_disruption_data_protocol(contract)
    structurally_eligible = build_disruption_smoke_shot_filter(cfg_mmt, cfg_task)
    rng = random.Random(int(cfg_mmt.seed))

    def _class_complete(split: str, count: int) -> list[int]:
        pool = [shot for shot in protocol.derived_splits[split] if structurally_eligible(shot)]
        positives = [shot for shot in pool if protocol.eligible_labels[shot].is_disruptive is True]
        negatives = [shot for shot in pool if protocol.eligible_labels[shot].is_disruptive is False]
        rng.shuffle(positives)
        rng.shuffle(negatives)
        # Shuffle each class separately so small validation and test subsets contain both normal and disruptive shots.
        if not positives or not negatives:
            raise RuntimeError(f"Task 6 smoke split {split!r} lacks one disruptive and one normal anchored shot.")
        if count <= 0:
            return []
        if count == 1:
            return [positives[0]]
        selected = [positives.pop(), negatives.pop()]
        remainder = positives + negatives
        rng.shuffle(remainder)
        selected.extend(remainder[: count - len(selected)])
        if len(selected) != count:
            raise RuntimeError(
                f"Task 6 smoke split {split!r} has only {len(selected)}/{count} eligible shots."
            )
        return selected

    train = _class_complete("train", int(n_train))
    val = _class_complete("val", 2)
    test = _class_complete("test", 2)
    return train, val, test


__all__ = ["build_disruption_smoke_shot_filter", "resolve_disruption_smoke_shots"]
