"""
Fixed stratified validation window selection for diffusion cache caps.

The fixed validation subset is identified by physical (shot_id, window_index)
pairs, not an arbitrary SQLite row number. Selection is deterministic for
a given seed/budget and source grouping; the parent cache can be reused
for subset construction without re-running the raw-window transform chain.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


DEFAULT_STRATIFIED_VAL_SELECTION_SEED = 314159


def stratified_selection_spec(
    *,
    budget: int,
    seed: int = DEFAULT_STRATIFIED_VAL_SELECTION_SEED,
) -> dict[str, Any]:
    """Return a canonical window-selection spec for persistent-cache keys."""

    return {
        "mode": "stratified_per_shot",
        "budget": int(budget),
        "seed": int(seed),
        "per_shot": "ceil",
    }


def select_stratified_per_shot_windows(
    windows_by_shot: Mapping[int, Sequence[int]],
    *,
    budget: int,
    seed: int = DEFAULT_STRATIFIED_VAL_SELECTION_SEED,
) -> list[tuple[int, int]]:
    """
    Pick up to ``budget`` windows with uniform per-shot coverage.

    Each shot contributes up to ``ceil(budget / n_shots)`` windows chosen with a fixed RNG.
    When the per-shot cap overshoots ``budget``, deterministically subsample back to ``budget``.

    Input groups each shot's eligible window indices. Returns a collection
    of physical window keys, subject to the global budget. A local seeded RNG
    provides reproducibility independent of the process-wide random state;
    the subset keys can be resolved back to parent cache rows for copying.
    """

    budget_i = max(0, int(budget))
    if budget_i == 0 or not windows_by_shot:
        return []

    # Give every shot a comparable provisional quota using a local seeded RNG.
    shot_ids = sorted(int(sid) for sid in windows_by_shot)
    n_shots = len(shot_ids)
    per_shot_cap = int(math.ceil(budget_i / n_shots))
    rng = random.Random(int(seed))

    selected: list[tuple[int, int]] = []
    for shot_id in shot_ids:
        window_indices = sorted(int(wi) for wi in windows_by_shot[shot_id])
        if not window_indices:
            continue
        if len(window_indices) <= per_shot_cap:
            picks = window_indices
        else:
            picks = sorted(rng.sample(window_indices, per_shot_cap))
        selected.extend((shot_id, wi) for wi in picks)

    if len(selected) <= budget_i:
        return selected

    # Resolve the ceiling-induced overshoot with a deterministic draw from the selected set.
    selected.sort()
    return sorted(rng.sample(selected, budget_i))


def scan_indexed_cache_windows_by_shot(
    dataset: Any,
    *,
    log_interval: int = 50_000,
    prefix: str = "",
    logger: Any | None = None,
) -> tuple[dict[int, list[int]], dict[tuple[int, int], int]]:
    """Scan an indexed emb cache and group window indices by shot."""

    windows_by_shot: dict[int, list[int]] = defaultdict(list)
    key_to_idx: dict[tuple[int, int], int] = {}
    n_windows = len(dataset)
    # Maintain both the shot grouping and the physical-key-to-storage-row lookup for subset copying.
    for idx in range(n_windows):
        window = dataset[idx]
        shot_id = int(window["shot_id"])
        window_index = int(window["window_index"])
        key = (shot_id, window_index)
        if key in key_to_idx:
            raise ValueError(
                f"{prefix}Duplicate indexed cache window key {key} at idx={idx} and idx={key_to_idx[key]}."
            )
        key_to_idx[key] = idx
        windows_by_shot[shot_id].append(window_index)
        if logger is not None and log_interval > 0 and (idx + 1) % log_interval == 0:
            logger.info("%sScanned %d/%d indexed cache windows for selection", prefix, idx + 1, n_windows)

    return {shot_id: sorted(indices) for shot_id, indices in windows_by_shot.items()}, key_to_idx
