"""
Centralized imports from the benchmark package (tokamark).

Purpose
-------
This module is intentionally strict: it FAILS FAST at import time if:
- the benchmark package is not installed / importable, OR
- the benchmark refactored and moved/renamed required symbols.

GenToka uses the TokaMark API in the bundled dependency.

Recommended usage
-----------------
Instead of importing benchmark symbols directly in run_*.py, do:

    from scripts_mast.mast_utils.benchmark_imports import (
        initialize_MAST_dataset,
        initialize_TokaMark_dataset,
        TokaMarkDataset,
        get_train_test_val_shots,
        get_task_metadata,
        benchmark_get_task_config,
        WindowMetricsAccumulator,
        compute_metrics,
        compute_summary_metrics
    )

Notes
-----
- The benchmark provides window-level iterables via `initialize_TokaMark_dataset` and `TokaMarkDataset`.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


# ----------------------------------------------------------------------------------------------------------------------
# 1) Make the "package not importable" error explicit and readable.

try:
    import tokamark  # noqa: F401
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "Benchmark package 'tokamark' is not importable. Run: python -m pip install -e third_party/tokamark"
    ) from e


# ----------------------------------------------------------------------------------------------------------------------
# 2) Import the TokaMark symbols required by GenToka.

try:
    from tokamark.data import initialize_MAST_dataset as _benchmark_initialize_MAST_dataset
    from tokamark.data import initialize_TokaMark_dataset
    from tokamark.tools.TokaMark_dataset import TokaMarkDataset
    from tokamark.data_split import get_train_test_val_shots
    from tokamark.tasks import get_signals_metadata as _benchmark_get_signals_metadata
    from tokamark.tasks import get_task_metadata
    from tokamark.tasks import get_task_config as benchmark_get_task_config
    import tokamark.evaluator as _benchmark_evaluator
    from tokamark.evaluator import (
        WindowMetricsAccumulator,
        compute_metrics as _benchmark_compute_metrics,
        compute_summary_metrics,
    )
except ImportError as e:
    raise ImportError(
        "Failed to import required symbols from benchmark package 'tokamark'.\n"
        "Install the bundled dependency: python -m pip install -e third_party/tokamark\n"
        f"Original error: {type(e).__name__}: {e}"
    ) from e


def get_signals_metadata(
    file_path: str | None = None,
    *,
    stats_override_path: str | Path | None = None,
):
    """
    Return benchmark/local metadata with an optional frozen stats overlay.

    The upstream metadata is augmented with the local registry (which cannot
    shadow existing benchmark entries), then the optional normalization override
    is applied. The resulting canonical-name mapping is used by both physical
    fetch/model metadata and native scoring; the override only changes the
    fitted normalization fields.
    """

    from .local_signal_registry import merge_local_signal_metadata

    benchmark = (
        _benchmark_get_signals_metadata()
        if file_path is None
        else _benchmark_get_signals_metadata(file_path=file_path)
    )
    merged = merge_local_signal_metadata(benchmark)
    # Apply task-specific fitted statistics after registering any local-only signals.
    if stats_override_path is not None:
        from .task5_data_protocol import (
            load_signal_stats_override,
            merge_signal_stats_metadata,
        )

        override = load_signal_stats_override(stats_override_path)
        merged = merge_signal_stats_metadata(merged, override)
    return merged


def initialize_MAST_dataset(*args, **kwargs):  # noqa: N802 - upstream API name
    """
    Initialize MAST, apply an optional Task-5 outlier overlay, then attach axes.

    The returned upstream dataset may be decorated, not rebuilt. The optional
    overlay is removed from its argument list and applied to the base outlier
    mapping only after the base authority is verified. The component wrapper
    then uses config_task's physical fetch definitions, ensuring local-only
    signals carry verified named axes before semantic selection.
    """

    from .local_signal_registry import wrap_mast_dataset_with_local_signal_registry

    # Pop adapter-only options before forwarding the remaining arguments to the upstream initializer.
    # The overlay is a GenToka adapter option rather than an argument
    # recognized by the vendored MAST initializer.
    overlay_path = kwargs.pop("outlier_metadata_overlay_file", None)
    dataset = _benchmark_initialize_MAST_dataset(*args, **kwargs)
    if overlay_path is not None:
        from .task5_data_protocol import (
            load_task_outlier_overlay,
            merge_outlier_overlay,
        )

        if not bool(kwargs.get("remove_outliers", True)):
            raise ValueError("An outlier overlay requires remove_outliers=true.")
        base_raw = kwargs.get("outlier_metadata_file")
        if not isinstance(base_raw, str) or not base_raw.strip():
            raise ValueError(
                "An outlier overlay requires an explicit outlier_metadata_file authority."
            )
        base_path = Path(base_raw).resolve()
        overlay = load_task_outlier_overlay(overlay_path)
        from mmt.utils.paths import REPO_ROOT
        expected_base_path = (REPO_ROOT / Path(overlay.base_manifest["path"])).resolve()
        if base_path != expected_base_path:
            raise ValueError(
                "Outlier overlay base path disagrees with runtime outlier_metadata_file: "
                f"overlay={expected_base_path}, runtime={base_path}."
            )
        import hashlib

        actual_base_sha = hashlib.sha256(base_path.read_bytes()).hexdigest()
        if actual_base_sha != overlay.base_manifest["sha256"]:
            raise ValueError(
                "Outlier overlay base SHA mismatch: "
                f"expected={overlay.base_manifest['sha256']}, actual={actual_base_sha}."
            )
        # Apply additions to the active outlier map only after verifying its base authority.
        current = getattr(dataset, "dict_outlier_metadata", None)
        if not isinstance(current, Mapping):
            raise TypeError("MAST dataset did not expose its active outlier mapping.")
        dataset.dict_outlier_metadata = merge_outlier_overlay(current, overlay)
        dataset.task_outlier_overlay_path = str(Path(overlay_path).resolve())
        dataset.task_outlier_overlay_sha256 = overlay.sha256
    # The wrapper needs the actual fetch specification to select only the local signals used by this task.
    config_task = kwargs.get("config_task")
    if config_task is None and args:
        config_task = args[0]
    if config_task is None:
        raise TypeError("initialize_MAST_dataset requires config_task.")
    return wrap_mast_dataset_with_local_signal_registry(dataset, config_task)


def compute_metrics(
    *args: Any,
    signals_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    **kwargs: Any,
):
    """
    Run benchmark aggregation with the resolved local signal registry.

    Upstream TokaMark owns the aggregation hierarchy, but its evaluator reads
    the upstream-only signal metadata internally.  Task 5 may use registered
    local raw signals (currently the gas-valve command), so the integration
    layer supplies the same merged metadata used to construct and decode the
    dataset.  The override is scoped to this synchronous aggregation call and
    leaves the benchmark package unchanged on disk.

    The benchmark implementation resolves its own signal statistics via a module
    getter. Bind that getter temporarily to the augmented metadata (including
    requested overrides) so denominators and feature names are interpreted
    consistently with the current data pipeline. Restore its original getter in
    finally to avoid changing later evaluation invocations.
    """

    if signals_metadata is None:
        return _benchmark_compute_metrics(*args, **kwargs)

    merged = get_signals_metadata()
    for name, metadata in signals_metadata.items():
        if not isinstance(metadata, Mapping):
            raise TypeError(f"signals_metadata[{name!r}] must be a mapping.")
        resolved = dict(metadata)
        scale = np.asarray(resolved.get("std"), dtype=np.float64)
        if scale.size > 1:
            mean = np.asarray(resolved.get("mean"), dtype=np.float64)
            if mean.shape != scale.shape or not np.all(np.isfinite(mean)):
                raise ValueError(
                    f"signals_metadata[{name!r}] vector mean/std must have identical finite shapes."
                )
            if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
                raise ValueError(
                    f"signals_metadata[{name!r}] vector std must be finite and positive."
                )
            # TokaMark's task aggregation expects one normalization scale per
            # feature.  Window errors flatten all equally sampled semantic
            # components, so use the corresponding pooled population scale.
            pooled_mean = float(np.mean(mean))
            pooled_variance = float(np.mean(scale * scale + mean * mean) - pooled_mean**2)
            if not np.isfinite(pooled_variance) or pooled_variance <= 0:
                raise ValueError(
                    f"signals_metadata[{name!r}] has an invalid pooled variance."
                )
            resolved["mean"] = pooled_mean
            resolved["std"] = float(np.sqrt(pooled_variance))
        merged[str(name)] = resolved

    # Temporarily bind upstream aggregation to the resolved normalization metadata, then restore its default getter.
    original_getter = _benchmark_evaluator.get_signals_metadata
    _benchmark_evaluator.get_signals_metadata = lambda: merged
    try:
        return _benchmark_compute_metrics(*args, **kwargs)
    finally:
        _benchmark_evaluator.get_signals_metadata = original_getter


# ----------------------------------------------------------------------------------------------------------------------

__all__ = [
    "initialize_MAST_dataset",
    "initialize_TokaMark_dataset",
    "TokaMarkDataset",
    "get_train_test_val_shots",
    "get_task_metadata",
    "get_signals_metadata",
    "benchmark_get_task_config",
    "WindowMetricsAccumulator",
    "compute_metrics",
    "compute_summary_metrics",
]
