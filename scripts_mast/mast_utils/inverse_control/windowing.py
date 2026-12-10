"""Semantic, model-independent window construction for inverse control.

All intervals are sliced on an expected physical time grid relative to
``t_cut``.  Missing or out-of-shot samples are padded with NaN and marked in
``observed_mask``.  Source indices are never clipped to an endpoint.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .schema import BindingSpec, InverseTaskContract, SEMANTIC_SLOTS, SignalRef, TimeInterval
from .timing import interval_for as canonical_interval_for


@dataclass
class WindowedSignal:
    """
    One binding sliced onto its declared half-open interval.

    One binding on the complete requested grid, with values shaped (...,T), observed element mask
    and actual matched source indices/timestamps. Source support can be partial; all requested
    locations remain represented, with NaN and -1 identifying unmatched source positions.
    """

    binding_id: str
    slot: str
    signal: SignalRef
    group: str
    values: np.ndarray
    times: np.ndarray
    relative_times: np.ndarray
    observed_mask: np.ndarray
    source_indices: np.ndarray
    source_times: np.ndarray
    metadata: dict[str, Any]

    @property
    def observed_fraction(self) -> float:
        if self.observed_mask.size == 0:
            return 0.0
        return float(np.count_nonzero(self.observed_mask) / self.observed_mask.size)


@dataclass
class InverseControlExample:
    """Four-slot semantic example produced before any model adapter."""

    shot_id: str | int | None
    t_cut: float
    task_id: str
    task_revision: str
    contract_hash: str
    slots: dict[str, dict[str, WindowedSignal]]

    def binding(self, binding_id: str) -> WindowedSignal:
        for slot in SEMANTIC_SLOTS:
            item = self.slots[slot].get(binding_id)
            if item is not None:
                return item
        raise KeyError(f"Unknown window binding {binding_id!r}.")


def _lookup_signal(mapping: Mapping[Any, Any], signal: SignalRef) -> Any | None:
    """Resolve canonical, tuple-keyed, or nested source/signal mappings."""

    if signal.canonical_name in mapping:
        return mapping[signal.canonical_name]
    tuple_key = (signal.source, signal.name)
    if tuple_key in mapping:
        return mapping[tuple_key]
    source_group = mapping.get(signal.source)
    if isinstance(source_group, Mapping) and signal.name in source_group:
        return source_group[signal.name]
    return None


def _record_arrays(record: Any, *, signal: SignalRef) -> tuple[np.ndarray, np.ndarray, Mapping[str, Any]]:
    if not isinstance(record, Mapping):
        raise TypeError(f"Signal record for {signal.canonical_name!r} must be a mapping.")
    if "time" not in record or "values" not in record:
        raise KeyError(f"Signal record for {signal.canonical_name!r} must contain 'time' and 'values'.")
    times = np.asarray(record["time"], dtype=np.float64)
    values = np.asarray(record["values"])
    metadata = record.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        raise TypeError(f"Signal record metadata for {signal.canonical_name!r} must be a mapping.")
    return times, values, metadata


def _validate_series(times: np.ndarray, values: np.ndarray, *, signal_name: str) -> None:
    if times.ndim != 1:
        raise ValueError(f"Signal {signal_name!r} time must be rank-1, got shape={times.shape}.")
    if values.ndim == 0:
        raise ValueError(f"Signal {signal_name!r} values must have a trailing time axis.")
    if values.shape[-1] != times.size:
        raise ValueError(
            f"Signal {signal_name!r} values/time mismatch: values.shape[-1]={values.shape[-1]}, times={times.size}."
        )
    if times.size:
        if not np.all(np.isfinite(times)):
            raise ValueError(f"Signal {signal_name!r} contains non-finite timestamps.")
        if times.size > 1 and not np.all(np.diff(times) > 0):
            raise ValueError(f"Signal {signal_name!r} timestamps must be strictly increasing.")


def _resolve_dt(metadata: Mapping[str, Any], times: np.ndarray, *, signal_name: str) -> float:
    value = metadata.get("dt")
    if value is not None:
        dt = float(value)
    elif times.size >= 2:
        dt = float(np.median(np.diff(times)))
    else:
        raise KeyError(f"Signal {signal_name!r} requires metadata['dt'] when fewer than two timestamps are present.")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError(f"Signal {signal_name!r} has invalid dt={dt!r}.")
    return dt


def _num_steps(interval: TimeInterval, dt: float, *, signal_name: str) -> int:
    exact = interval.duration_s / dt
    rounded = int(round(exact))
    tolerance = max(1e-8, abs(exact) * 1e-8)
    if rounded <= 0 or abs(exact - rounded) > tolerance:
        raise ValueError(
            f"Window duration {interval.duration_s} s for {signal_name!r} is not an integer multiple of dt={dt}; "
            f"samples={exact}."
        )
    return rounded


def _nearest_source_indices(
    source_times: np.ndarray,
    expected_times: np.ndarray,
    *,
    tolerance_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return source indices and matched times; absent points remain ``-1``/NaN.

    For each desired timestamp, examine neighboring source timestamps and accept a nearest
    candidate only within the tolerance and valid time bounds. Disallow reuse of one source
    observation at multiple requested positions. Unmatched positions retain -1 and NaN.
    """

    indices = np.full(expected_times.shape, -1, dtype=np.int64)
    matched_times = np.full(expected_times.shape, np.nan, dtype=np.float64)
    if source_times.size == 0 or expected_times.size == 0:
        return indices, matched_times

    # Find the closest source sample on either side of each requested time.
    right = np.searchsorted(source_times, expected_times, side="left")
    right_candidate = np.minimum(right, source_times.size - 1)
    left_candidate = np.maximum(right - 1, 0)
    right_distance = np.abs(source_times[right_candidate] - expected_times)
    left_distance = np.abs(source_times[left_candidate] - expected_times)
    choose_right = right_distance < left_distance
    candidates = np.where(choose_right, right_candidate, left_candidate)
    distances = np.abs(source_times[candidates] - expected_times)
    valid = distances <= tolerance_s
    indices[valid] = candidates[valid]
    matched_times[valid] = source_times[candidates[valid]]

    # Reject duplicate source assignments rather than manufacturing additional observations.
    valid_indices = indices[indices >= 0]
    if valid_indices.size != np.unique(valid_indices).size:
        raise ValueError("Multiple expected samples resolved to the same source index; check dt/alignment metadata.")
    return indices, matched_times


def copy_binding_metadata(
    metadata: Mapping[str, Any],
    *,
    binding: BindingSpec,
    interval: TimeInterval,
    dt: float,
    num_steps: int,
) -> dict[str, Any]:
    """Deep-copy source metadata and attach binding-local window semantics."""

    out = copy.deepcopy(dict(metadata))
    out.update(
        {
            "binding_id": binding.binding_id,
            "semantic_slot": binding.slot,
            "canonical_signal": binding.signal.canonical_name,
            "dt": dt,
            "relative_start_s": interval.start_s,
            "relative_end_s": interval.end_s,
            "length_in_seconds": interval.duration_s,
            "length_in_time_stamps": num_steps,
        }
    )
    return out


def slice_signal_window(
    *,
    binding: BindingSpec,
    interval: TimeInterval,
    t_cut: float,
    times: np.ndarray,
    values: np.ndarray,
    metadata: Mapping[str, Any],
    tolerance_s: float | None = None,
) -> WindowedSignal:
    """
    Slice one binding without clipping out-of-range source indices.

    Validate monotonically increasing source clock and value/time shape; resolve dt and exact step
    count from the half-open interval. Construct requested times relative to t_cut, allocate the
    full output with missing values, copy only real matched samples, and compute observed mask from
    finite values. Return source evidence and deep-copied binding-local metadata.
    """

    if not math.isfinite(t_cut):
        raise ValueError(f"t_cut must be finite, got {t_cut!r}.")
    times = np.asarray(times, dtype=np.float64)
    values = np.asarray(values)
    _validate_series(times, values, signal_name=binding.signal.canonical_name)
    dt = _resolve_dt(metadata, times, signal_name=binding.signal.canonical_name)
    num_steps = _num_steps(interval, dt, signal_name=binding.signal.canonical_name)

    relative_times = interval.start_s + np.arange(num_steps, dtype=np.float64) * dt
    expected_times = float(t_cut) + relative_times
    effective_tolerance = tolerance_s if tolerance_s is not None else max(1e-9, dt * 1e-4)
    source_indices, matched_times = _nearest_source_indices(
        times,
        expected_times,
        tolerance_s=float(effective_tolerance),
    )

    # Keep the full requested shape even when sampling support is incomplete.
    output_shape = values.shape[:-1] + (num_steps,)
    output_dtype = np.result_type(values.dtype, np.float32)
    selected_values = np.full(output_shape, np.nan, dtype=output_dtype)
    valid_time = source_indices >= 0
    if np.any(valid_time):
        selected_values[..., valid_time] = values[..., source_indices[valid_time]]
    observed_mask = np.isfinite(selected_values)

    return WindowedSignal(
        binding_id=binding.binding_id,
        slot=binding.slot,
        signal=binding.signal,
        group=binding.group,
        values=selected_values,
        times=expected_times,
        relative_times=relative_times,
        observed_mask=observed_mask,
        source_indices=source_indices,
        source_times=matched_times,
        metadata=copy_binding_metadata(
            metadata,
            binding=binding,
            interval=interval,
            dt=dt,
            num_steps=num_steps,
        ),
    )


def _missing_values(metadata: Mapping[str, Any]) -> np.ndarray:
    dt = metadata.get("dt")
    if dt is None:
        raise KeyError("Missing signals require metadata['dt'] to construct a padded window.")
    values_shape = tuple(int(item) for item in metadata.get("values_shape", ()))
    # TokaMark represents scalar time-series metadata as values_shape=(1,),
    # while the actual native sample is rank-1.
    prefix = () if values_shape in ((), (1,)) else values_shape
    return np.empty(prefix + (0,), dtype=np.float32)


def build_inverse_control_example(
    *,
    contract: InverseTaskContract,
    sample: Mapping[Any, Any],
    t_cut: float,
    signal_metadata: Mapping[Any, Any] | None = None,
    shot_id: str | int | None = None,
) -> InverseControlExample:
    """
    Build all candidate bindings for one ``t_cut``.

    Policy selection is intentionally separate (see :mod:`availability`) so a
    policy-independent semantic cache can be shared by full, coil-only, and
    future partial-control views.

    At one t_cut, build every contract binding from the raw shot record and catalog metadata,
    including absent signals as missing arrays. Return the four-slot physical window object and
    semantic identity, independent of which model policy will consume it. Availability and output-
    generation choices happen in a separate stage.
    """

    slots: dict[str, dict[str, WindowedSignal]] = {slot: {} for slot in SEMANTIC_SLOTS}
    metadata_catalog = signal_metadata or {}

    # Materialize all semantic slots before applying policy-specific masking.
    for binding in contract.bindings:
        record = _lookup_signal(sample, binding.signal)
        catalog_metadata = _lookup_signal(metadata_catalog, binding.signal)
        if catalog_metadata is not None and not isinstance(catalog_metadata, Mapping):
            raise TypeError(f"Metadata for {binding.signal.canonical_name!r} must be a mapping.")

        if record is None:
            if catalog_metadata is None:
                raise KeyError(
                    f"Signal {binding.signal.canonical_name!r} is absent from the sample and metadata catalog."
                )
            times = np.empty((0,), dtype=np.float64)
            values = _missing_values(catalog_metadata)
            metadata = catalog_metadata
        else:
            times, values, record_metadata = _record_arrays(record, signal=binding.signal)
            metadata = catalog_metadata if catalog_metadata is not None else record_metadata
            if not metadata:
                metadata = record_metadata

        window = slice_signal_window(
            binding=binding,
            interval=canonical_interval_for(binding, slot_windows=dict(contract.windows)),
            t_cut=t_cut,
            times=times,
            values=values,
            metadata=metadata,
            tolerance_s=contract.sampling.tolerance_s,
        )
        slots[binding.slot][binding.binding_id] = window

    # Imported lazily to keep the cache layer dependent on schema, not vice versa.
    from .cache_contract import task_contract_hash

    return InverseControlExample(
        shot_id=shot_id,
        t_cut=float(t_cut),
        task_id=contract.task_id,
        task_revision=contract.revision,
        contract_hash=task_contract_hash(contract),
        slots=slots,
    )
