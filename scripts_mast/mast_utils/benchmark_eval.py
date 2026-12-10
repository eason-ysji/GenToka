"""scripts_mast.mast_utils.benchmark_eval

Benchmark-aligned evaluation utilities.

This module lives in the *scripts_mast* integration layer on purpose:

- The core library `mmt/` stays dataset / benchmark agnostic.
- The MAST benchmark repository is the source of truth for the *official* evaluation aggregation, via its evaluator
  helpers:
  window -> signal-within-shot -> task-within-shot -> task -> group
  with equal-weight means/stds across shots (for signals/tasks), and group summaries computed as mean(task means) and
  mean(task stds).

What this module provides
-------------------------
One *single-pass* evaluation loop that can produce:

- Task metrics:
    - per-window: `windows_metrics.csv` (optional)
    - per-shot:   `shots_metrics.csv` (optional)
    - per-task:   `task_metrics.csv` (optional)
    - per-timestamp: `timestamps_metrics.csv` (optional)

  written under:

    `<eval_run_dir>/metrics/<task>/`

- Optional traces diagnostics:
    - qualitative traces (NPZ)

  written under:

    `<eval_run_dir>/traces/`

The loop uses the supplied diffusion decoding function so decoding and de-standardization remain in `mmt/`.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Optional, cast
import numpy as np

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from mmt.utils.distributed import get_rank, is_distributed, is_rank0

from .benchmark_imports import WindowMetricsAccumulator, compute_metrics
from .trace_export import save_traces
from .native_component_metrics import (
    NATIVE_COMPONENT_METRICS_FILE,
    NativeComponentMetricsAccumulator,
    resolve_task5_v2_component_specs,
    write_native_component_metrics_csv,
)


# ----------------------------------------------------------------------------------------------------------------------

logger = logging.getLogger("mmt.Eval")

_LOG_INTERVAL = 50000
TIMESTAMPS_METRICS_FILE = "timestamps_metrics.csv"


# ----------------------------------------------------------------------------------------------------------------------
def _reduce_mask(mask: np.ndarray) -> np.ndarray:
    """
    Reduce a possibly high-rank mask to shape (B,) via OR over extra dims.

    Parameters
    ----------
    mask : np.ndarray
        Input mask to be reduced.

    Returns
    -------
    np.ndarray
        Reduced mask.

    """

    if mask.ndim == 1:
        return np.asarray(mask, dtype=bool)

    reduced = mask.reshape(mask.shape[0], -1).any(axis=1)

    return np.asarray(reduced, dtype=bool)


# ----------------------------------------------------------------------------------------------------------------------
def evaluate_benchmark_and_diagnostics(  # NOSONAR - Ignore cognitive complexity
    *,
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    stats: Mapping[str, Mapping[str, float]],
    codecs: Mapping[int, Any],
    id_to_name: Mapping[int, str],
    run_dir: Path,
    task_name: str,
    amp_enabled: bool,
    compute_metrics_cfg: Optional[Mapping[str, Any]] = None,
    traces_cfg: Optional[Mapping[str, Any]] = None,
    task_metadata: Optional[Mapping[str, Any]] = None,
    forward_decode_fn: Callable[
        ...,
        tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray],
    ],
    forward_decode_kwargs: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """
    Run evaluation once and write configured outputs.

    Parameters
    ----------
    model : torch.nn.Module
        Standard evaluation model input.
    dataloader : DataLoader
        Standard evaluation dataloader input.
    device : torch.device
        Standard evaluation device input.
    stats, codecs, id_to_name : Mapping
        Output decoding / de-standardization inputs (native-space evaluation).
    run_dir : Path
        Eval run directory (`runs/<train_run>/<eval_id>/`).
    task_name : str
        Benchmark task name (e.g., `task_2-1`) used for output folder naming.
    amp_enabled : bool
        Whether to enable AMP in the forward pass.
    compute_metrics_cfg : Optional[Mapping[str, Any]]
        Supports keys:
          - per_task: bool (benchmark aggregation -> task_metrics.csv)
          - per_shot: bool (benchmark aggregation -> shots_metrics.csv)
          - per_window: bool (keep windows_metrics.csv)
          - per_timestamp: bool (MMT-native per-timestamp CSV)
    traces_cfg : Optional[Mapping[str, Any]]
        Trace export configuration (see trace_export.py).
    task_metadata : Optional[Mapping[str, Any]]
        Resolved role metadata.  Active Task 5 v2 outputs use this as the
        authoritative component layout for an additional native-unit CSV.

    Returns
    -------
    dict[str, Any]
        Small summary of what was written (paths, and benchmark task metrics if available).

    Decoded batch contract
    ----------------------
    forward_decode_fn returns y_true, y_pred and y_mask keyed by physical
    output name, plus shot_ids and window_indices aligned along the leading B
    axis. The truth/pred arrays are in native space with time last. All enabled
    sinks consume this single decode; no second stochastic diffusion sampling
    pass is needed for traces or per-component metrics.

    Aggregation boundaries
    ----------------------
    Benchmark metrics reduce the validity mask to one flag per window and
    flatten each selected signal to (N_valid, -1), following the upstream
    feature-level convention. Task5-v2 component metrics use the stricter
    pointwise mask instead. Timestamp rows flatten spatial/component axes
    but preserve the trailing time axis. Trace collection retains native
    shape, optionally selecting requested time indices. Trace shot selection
    is deterministic by smallest shot IDs unless a fixed set is specified;
    per-rank partial collections are merged after the loop.
    """

    cfg = compute_metrics_cfg or {}
    cfg_traces = traces_cfg or {}
    decode_kwargs = dict(forward_decode_kwargs or {})

    per_task = bool(cfg.get("per_task", False))
    per_shot = bool(cfg.get("per_shot", False))
    per_window = bool(cfg.get("per_window", False))
    per_timestamp = bool(cfg.get("per_timestamp", False))

    # Resolve semantic component definitions once so native scoring and benchmark aggregation share a single evaluation pass.
    component_specs = resolve_task5_v2_component_specs(
        task_metadata,
        output_names=tuple(stats),
    )
    component_accumulator = (
        NativeComponentMetricsAccumulator(component_specs) if component_specs else None
    )

    run_dir = Path(run_dir)

    # ..................................................................................................................
    # Output directories
    # ..................................................................................................................

    metrics_root_dir = run_dir / "metrics"
    metrics_task_dir = metrics_root_dir / task_name
    traces_dir = run_dir / "traces"

    need_benchmark_metrics = bool(per_task or per_shot or per_window)
    need_metrics_task_dir = bool(
        need_benchmark_metrics or per_timestamp or component_accumulator is not None
    )
    if need_metrics_task_dir:
        metrics_task_dir.mkdir(parents=True, exist_ok=True)
    if cfg_traces.get("enable", False):
        traces_dir.mkdir(parents=True, exist_ok=True)

    # Allocate the window-level accumulator only when benchmark-style metrics are requested.
    accumulator = WindowMetricsAccumulator(task=task_name) if need_benchmark_metrics else None

    # ..................................................................................................................
    # Per-timestamp CSV writer (MMT-native diagnostic)
    # ..................................................................................................................

    f_ts = None
    wr_ts = None
    if per_timestamp:
        csv_name = TIMESTAMPS_METRICS_FILE
        if is_distributed():
            csv_name = f"timestamps_metrics.rank{get_rank()}.csv"
        csv_ts = metrics_task_dir / csv_name
        f_ts = csv_ts.open(mode="w", newline="")
        wr_ts = csv.writer(f_ts)
        wr_ts.writerow(["shot_id", "window_index", "time_id", "feature_name", "RMSE", "MSE", "MAE"])

    # ..................................................................................................................
    # Traces collector (MMT-native diagnostic)
    # ..................................................................................................................

    do_traces = bool(cfg_traces.get("enable", False))
    n_max = int(cfg_traces.get("n_max", 10))
    signals_filter: list[str] | None = cfg_traces.get("signals")
    time_indexes = cfg_traces.get("times_indexes")
    requested_shots = cfg_traces.get("shot_ids")
    requested_shots = None if requested_shots is None else set(map(int, requested_shots))

    selected_shots: set[int] = set()
    collected: dict[int, dict[str, list]] = {}

    # ..................................................................................................................
    # Main evaluation loop (single pass)
    # ..................................................................................................................

    n_windows = 0
    next_log_at = _LOG_INTERVAL

    # Decode each batch once and reuse the results for all enabled metric and trace sinks.
    with torch.no_grad():
        for batch in dataloader:
            y_true, y_pred, y_mask, shot_ids, window_indices = forward_decode_fn(
                batch=batch,
                model=model,
                device=device,
                stats=stats,
                codecs=codecs,
                id_to_name=id_to_name,
                amp_enabled=amp_enabled,
                **decode_kwargs,
            )

            B = len(shot_ids)
            n_windows += B

            if component_accumulator is not None:
                component_accumulator.add_batch(
                    y_true=y_true,
                    y_pred=y_pred,
                    y_mask=y_mask,
                    shot_ids=shot_ids,
                    window_indices=window_indices,
                )

            # Log sparsely to avoid spam on large evaluations
            if n_windows >= next_log_at:
                logger.info("Evaluated %d windows so far", next_log_at)
                next_log_at += _LOG_INTERVAL

            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            # Benchmark per-window metrics (buffered in memory)
            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            if need_benchmark_metrics:
                for out_name in stats.keys():
                    if (out_name not in y_true) or (out_name not in y_pred):
                        continue
                    if out_name not in y_mask:
                        continue

                    # The benchmark treats each window/signal as one feature.
                    # This gate selects whole windows. The component
                    # accumulator above retains pointwise validity.
                    mask_b = _reduce_mask(mask=y_mask[out_name])
                    if not mask_b.any():
                        continue

                    idx = np.nonzero(mask_b)[0]
                    # The benchmark accumulator accepts one vector-valued feature per
                    # window, not separate scores for each physical component.
                    y_t = y_true[out_name][idx].reshape(len(idx), -1)
                    y_p = y_pred[out_name][idx].reshape(len(idx), -1)

                    if accumulator is not None:
                        accumulator.add_batch(
                            y_target=y_t,
                            y_pred=y_p,
                            shot_ids=shot_ids[idx],
                            window_indices=window_indices[idx],
                            feature_name=out_name,
                        )

            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            # Per-timestamp metrics CSV
            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

            if wr_ts is not None:
                for out_name in stats.keys():
                    if (out_name not in y_true) or (out_name not in y_pred):
                        continue
                    if out_name not in y_mask:
                        continue

                    mask_b = _reduce_mask(mask=y_mask[out_name])
                    if not mask_b.any():
                        continue

                    idx = np.nonzero(mask_b)[0]
                    for b in idx:
                        diff = y_pred[out_name][b] - y_true[out_name][b]
                        # Collapse only the non-time dimensions, so each diagnostic row
                        # corresponds to a single time index within the native window.
                        diff2 = diff.reshape(-1, diff.shape[-1])
                        mse_t = np.mean(diff2 * diff2, axis=0)
                        rmse_t = np.sqrt(mse_t)
                        mae_t = np.mean(np.abs(diff2), axis=0)

                        for t in range(mse_t.shape[0]):
                            wr_ts.writerow(
                                [
                                    int(shot_ids[b]),
                                    int(window_indices[b]),
                                    int(t),
                                    out_name,
                                    float(rmse_t[t]),
                                    float(mse_t[t]),
                                    float(mae_t[t]),
                                ]
                            )

            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            # Traces collection
            # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

            if do_traces:
                for b in range(B):
                    sid = int(shot_ids[b])

                    if requested_shots is not None:
                        if sid not in requested_shots:
                            continue
                    elif sid not in selected_shots:
                        # Keep the lowest n_max shot IDs locally. Their union
                        # contains the global lowest n_max regardless of rank
                        # ordering, unlike independent first-seen selection.
                        if n_max <= 0:
                            continue
                        if len(selected_shots) >= n_max:
                            largest = max(selected_shots)
                            if sid >= largest:
                                continue
                            selected_shots.remove(largest)
                            collected.pop(largest, None)
                        selected_shots.add(sid)

                    collected.setdefault(sid, {})

                    # Decide which outputs to trace
                    out_names = signals_filter if signals_filter is not None else list(y_pred.keys())

                    for out_name in out_names:
                        if (out_name not in y_true) or (out_name not in y_pred):
                            continue
                        if out_name not in y_mask:
                            continue

                        mask_b = _reduce_mask(mask=y_mask[out_name])
                        if not bool(mask_b[b]):
                            continue

                        true_arr = y_true[out_name][b]
                        pred_arr = y_pred[out_name][b]

                        # Optional time subsampling inside each window
                        if time_indexes is not None:
                            true_arr = true_arr[..., time_indexes]
                            pred_arr = pred_arr[..., time_indexes]

                        collected[sid].setdefault(out_name, []).append((int(window_indices[b]), true_arr, pred_arr))

    # Close the rank-local timestamp writer before synchronizing the final diagnostics.
    if f_ts is not None:
        f_ts.close()

    if is_distributed():
        total = torch.tensor(n_windows, device=device, dtype=torch.int64)
        dist.all_reduce(total)
        n_windows = int(total.item())
    if is_rank0():
        logger.info("Evaluated %d total windows", n_windows)

    # ..................................................................................................................
    # Save traces
    # ..................................................................................................................

    if do_traces:
        save_traces(collected, traces_dir, n_max=n_max, shot_ids=requested_shots)

    # ..................................................................................................................
    # Task aggregation
    # ..................................................................................................................

    result: dict[str, Any] = {
        "metrics_task_dir": str(metrics_task_dir),
        "metrics_root_dir": str(metrics_root_dir),
        "task": task_name,
    }

    if component_accumulator is not None:
        if is_distributed():
            # Merge window error sums before computing equal-shot or pooled
            # metrics: a shot can have windows on multiple ranks.
            gathered_components: list[Any] = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(gathered_components, component_accumulator)
            if is_rank0():
                merged_components = NativeComponentMetricsAccumulator(component_specs)
                for rank_accumulator in gathered_components:
                    if not isinstance(rank_accumulator, NativeComponentMetricsAccumulator):
                        raise TypeError("Distributed native component gather returned an invalid accumulator.")
                    merged_components.merge(rank_accumulator)
                component_accumulator = merged_components
        if is_rank0():
            component_rows = component_accumulator.rows(task_name=task_name)
            component_path = write_native_component_metrics_csv(
                metrics_task_dir / NATIVE_COMPONENT_METRICS_FILE,
                component_rows,
            )
            result["native_component_metrics_path"] = str(component_path)
            result["native_component_metric_rows"] = len(component_rows)
            logger.info(
                "Wrote %d native Task 5 component metric rows: %s",
                len(component_rows),
                component_path,
            )

    if need_benchmark_metrics:
        assert accumulator is not None
        if is_distributed():
            # Every rank participates, including ranks with no accepted windows.
            local_df = None if accumulator.is_empty() else accumulator.to_dataframe()
            gathered: list[Any] = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(gathered, local_df)
            if not is_rank0():
                return result
            accumulator = WindowMetricsAccumulator(task=task_name)
            accumulator._chunks = [df for df in gathered if df is not None and not df.empty]  # noqa: SLF001
        if accumulator.is_empty():
            logger.warning("No benchmark windows were collected for task %s", task_name)
            return result

        df = cast(
            Any,
            compute_metrics(
                task=task_name,
                output_dir=str(metrics_root_dir),
                window_metrics_accumulator=accumulator,
                save_windows_metrics=per_window,
                save_shot_metrics=per_shot,
                save_task_metrics=per_task,
                signals_metadata=stats,
            ),
        )

        # Return a small, JSON-friendly summary for logging.
        if per_task and (task_name in df.index):
            result["task_metrics"] = {k: float(v) for k, v in df.loc[task_name].to_dict().items()}

    return result
