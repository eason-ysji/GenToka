"""
Shared shot-to-supervised-window iterable for all Task 5 v2 instances.

V2 materialization begins with the shot-level raw-reader output, qualifies each record against
catalog and time-grid authority, and uses one contract-driven iterable for each Task 5 instance.
Cut identities are snapped to the manifest's origin/stride ticks. Semantic examples and policy
masks are passed to the strict reference adapter only after materialization.
"""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Callable, Generator, Mapping
from typing import Any, Literal

import numpy as np
from torch.utils.data import IterableDataset, get_worker_info

from .reference_adapter_v2 import ReferenceSupervisedAdapterV2
from .schema_v2 import BindingSpecV2, InverseTaskContractV2
from .semantic_window_v2 import (
    TimeGridAuthorityV2,
    build_inverse_control_example_v2,
    resolve_policy_v2,
)


logger = logging.getLogger("mmt.InverseControlDatasetV2")


def _lookup(sample: Mapping[Any, Any], binding: BindingSpecV2) -> Any | None:
    name = binding.signal.canonical_name
    if name in sample:
        return sample[name]
    pair = (binding.signal.source, binding.signal.name)
    if pair in sample:
        return sample[pair]
    nested = sample.get(binding.signal.source)
    if isinstance(nested, Mapping):
        return nested.get(binding.signal.name)
    return None


def _record_bounds(record: Any) -> tuple[float, float] | None:
    if not isinstance(record, Mapping):
        return None
    times = np.asarray(record.get("time", ()), dtype=np.float64)
    values = np.asarray(record.get("values", ()))
    if times.ndim != 1 or values.ndim == 0 or values.shape[-1] != times.size:
        return None
    valid = np.isfinite(times)
    if values.ndim == 1:
        valid &= np.isfinite(values)
    else:
        valid &= np.any(np.isfinite(values), axis=tuple(range(values.ndim - 1)))
    if not np.any(valid):
        return None
    selected = times[valid]
    return float(selected[0]), float(selected[-1])


def candidate_cut_times_v2(
    *,
    contract: InverseTaskContractV2,
    time_grid: TimeGridAuthorityV2,
    sample: Mapping[Any, Any],
    policy_id: str,
    mode: Literal["train", "inference"],
) -> np.ndarray:
    """
    Return anchors whose required history/goal/target intervals are present.

    Use required history/goal/control support and each binding's effective interval to constrain
    feasible cuts. The raw earliest timestamp is not a normative origin: intersect the constraints
    and enumerate cuts on the integer-tick cadence specified by the time-grid authority. Return the
    cuts in seconds.
    """

    if mode not in ("train", "inference"):
        raise ValueError(f"Unsupported Task 5 v2 mode {mode!r}.")
    time_grid.validate_contract(contract)
    policy = contract.policy(policy_id)
    lower: list[float] = []
    upper: list[float] = []
    optional_history_lower: list[float] = []
    optional_history_upper: list[float] = []

    for binding in contract.bindings:
        required = False
        if binding.slot in ("state_history", "control_history"):
            required = binding.group in policy.selection.required_context_groups
        elif binding.slot == "goal":
            required = binding.group in policy.goal.required_groups
        elif binding.slot == "control_target":
            required = binding.group in policy.control.known_future_groups or (
                mode == "train"
                and binding.group in policy.control.required_groups
            )
        bounds = _record_bounds(_lookup(sample, binding))
        if bounds is None:
            if required:
                return np.empty((0,), dtype=np.float64)
            continue
        if binding.slot not in ("state_history", "control_history") and not required:
            continue
        interval = binding.timing.effective_interval
        dt = time_grid.sample_period_for(binding)
        first, last = bounds
        binding_lower = first - interval.start_s
        binding_upper = last - interval.end_s + dt
        if binding.slot in ("state_history", "control_history") and not required:
            optional_history_lower.append(binding_lower)
            optional_history_upper.append(binding_upper)
        else:
            lower.append(binding_lower)
            upper.append(binding_upper)

    if optional_history_lower:
        lower.append(min(optional_history_lower))
        upper.append(max(optional_history_upper))
    if not lower or not upper:
        return np.empty((0,), dtype=np.float64)
    # Intersect the shot-level time support before snapping anchors to the canonical grid.
    start = max(lower)
    stop = min(upper)
    if not (math.isfinite(start) and math.isfinite(stop)) or stop < start - 1e-12:
        return np.empty((0,), dtype=np.float64)

    # Raw MAST time origins are not generally located on an integer canonical
    # tick (for example 0.0903997659...).  Candidate anchors are nevertheless
    # normative identities and must follow the manifest's origin/stride grid,
    # rather than inheriting the first source timestamp's floating offset.
    tick_hz = int(contract.time.tick_hz)
    origin_tick = int(round(float(time_grid.candidate_origin_s) * tick_hz))
    stride_tick = int(round(float(time_grid.candidate_stride_s) * tick_hz))
    if stride_tick <= 0:
        raise ValueError("Task 5 v2 candidate stride must resolve to positive ticks.")
    lower_tick = int(math.ceil(start * tick_hz - 1e-7))
    upper_tick = int(math.floor(stop * tick_hz + 1e-7))
    first_index = -((-(lower_tick - origin_tick)) // stride_tick)
    last_index = (upper_tick - origin_tick) // stride_tick
    if last_index < first_index:
        return np.empty((0,), dtype=np.float64)
    indices = np.arange(first_index, last_index + 1, dtype=np.int64)
    ticks = origin_tick + indices * stride_tick
    return ticks.astype(np.float64) / float(tick_hz)


def _semantic_values(values: np.ndarray, binding: BindingSpecV2) -> np.ndarray:
    values = np.asarray(values)
    if binding.axis_semantics == "scalar":
        if values.ndim == 2 and values.shape[0] == 1:
            return values[0]
        if values.ndim == 1:
            return values
        raise ValueError(
            f"Scalar binding {binding.binding_id!r} source shape must be (time,) or (1,time), got {values.shape}."
        )
    if values.ndim < 2:
        raise ValueError(
            f"Non-scalar binding {binding.binding_id!r} requires semantic axes plus time."
        )
    return values.reshape((-1, values.shape[-1]))


def _regrid_pretransformed_record(
    *,
    times: np.ndarray,
    values: np.ndarray,
    declared_dt: float,
    binding: BindingSpecV2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Apply a declared nearest regrid when a semantic transform changes dt."""

    if times.size < 2:
        return times, values, None
    actual_dt = float(np.median(np.diff(times)))
    if math.isclose(actual_dt, declared_dt, rel_tol=0.0, abs_tol=1e-12):
        return times, values, None
    if binding.semantic_transform_ref is None:
        raise ValueError(
            f"Raw Task 5 signal {binding.signal.canonical_name!r} dt={actual_dt!r} "
            f"does not match declared dt={declared_dt!r} and has no semantic transform."
        )
    # This path is reserved for declared pre-transformed records that need a different sample period.
    count = int(math.floor((float(times[-1]) - float(times[0])) / declared_dt + 1e-9)) + 1
    target_times = float(times[0]) + np.arange(count, dtype=np.float64) * declared_dt
    right = np.searchsorted(times, target_times, side="left")
    right = np.clip(right, 0, times.size - 1)
    left = np.clip(right - 1, 0, times.size - 1)
    choose_left = np.abs(times[left] - target_times) <= np.abs(times[right] - target_times)
    indices = np.where(choose_left, left, right)
    return target_times, np.asarray(values[..., indices]), np.asarray(indices, dtype=np.int64)


def _semantic_mask(
    value: Any,
    *,
    binding: BindingSpecV2,
    expected_shape: tuple[int, ...],
    name: str,
) -> np.ndarray:
    """Map a raw mask through the same scalar/semantic-axis view as values."""

    mask = _semantic_values(np.asarray(value, dtype=bool), binding)
    if tuple(mask.shape) != expected_shape:
        raise ValueError(
            f"Raw Task 5 signal {binding.signal.canonical_name!r} {name} "
            f"shape={tuple(mask.shape)}; expected={expected_shape}."
        )
    return np.asarray(mask, dtype=bool)


def prepare_v2_sample(
    *,
    contract: InverseTaskContractV2,
    sample: Mapping[Any, Any],
    signal_catalog: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Attach explicit native identity and finite-data masks to one raw shot.

    Input is a mapping of raw records (values with time on the last axis). Preserve empty or fully
    absent records as unavailable. Reconcile native component/axis identity and metadata, align
    explicit masks with any declared regrid, and derive present/quality masks without filling
    missing samples. Partially invalid clocks are malformed, not permission to interpolate across a
    gap.
    """

    prepared: dict[str, Any] = {}
    seen: set[str] = set()
    for binding in contract.bindings:
        name = binding.signal.canonical_name
        if name in seen:
            continue
        seen.add(name)
        record = _lookup(sample, binding)
        if record is None:
            continue
        if not isinstance(record, Mapping):
            raise TypeError(f"Raw Task 5 signal {name!r} must be a mapping.")
        catalog = signal_catalog.get(name)
        if not isinstance(catalog, Mapping):
            raise KeyError(f"Task 5 v2 signal catalog is missing {name!r}.")
        times = np.asarray(record.get("time", ()), dtype=np.float64)
        raw_values = np.asarray(record.get("values", ()))
        # The benchmark reader represents unavailable/outlier signals as an
        # explicit empty record.  Preserve that as "binding absent" so policy
        # requiredness decides whether the shot has candidates; an empty
        # physical-component signal is not a malformed semantic tensor.
        if times.size == 0 or raw_values.size == 0:
            continue
        values = _semantic_values(raw_values, binding)
        if times.ndim != 1 or values.shape[-1] != times.size:
            raise ValueError(
                f"Raw Task 5 signal {name!r} time/value shapes disagree: {times.shape}, {values.shape}."
            )
        finite_times = np.isfinite(times)
        # Upstream may represent an unavailable/outlier signal as a non-empty
        # record whose entire time axis is NaN.  It carries no physical time
        # support and is therefore equivalent to the empty-record sentinel
        # handled above.  Partially invalid clocks remain malformed: silently
        # dropping or interpolating them could bridge an unknown time gap.
        if not np.any(finite_times):
            continue
        if not np.all(finite_times):
            raise ValueError(
                f"Raw Task 5 signal {name!r} contains partially non-finite timestamps."
            )
        source_shape = tuple(values.shape)
        existing_presence = record.get("presence_mask")
        presence = (
            None
            if existing_presence is None
            else _semantic_mask(
                existing_presence,
                binding=binding,
                expected_shape=source_shape,
                name="presence_mask",
            )
        )
        existing_quality = record.get("quality_mask")
        source_quality = (
            None
            if existing_quality is None
            else _semantic_mask(
                existing_quality,
                binding=binding,
                expected_shape=source_shape,
                name="quality_mask",
            )
        )
        # Apply exactly the same source indices to values and validity masks when the time grid changes.
        times, values, regrid_indices = _regrid_pretransformed_record(
            times=times,
            values=values,
            declared_dt=float(catalog["dt"]),
            binding=binding,
        )
        if regrid_indices is not None:
            if presence is not None:
                presence = presence[..., regrid_indices]
            if source_quality is not None:
                source_quality = source_quality[..., regrid_indices]
        # Validate the component names before any per-binding semantic axis selection.
        expected_shape = tuple(catalog.get("values_shape", ()))
        semantic_shape = values.shape[:-1] or (1,)
        record_metadata = record.get("metadata")
        if record_metadata is not None and not isinstance(record_metadata, Mapping):
            raise TypeError(f"Raw Task 5 signal {name!r} metadata must be a mapping.")
        source_metadata = dict(record_metadata or {})
        if binding.axis_semantics == "physical_component":
            source_ids_raw = source_metadata.get(
                "source_component_ids", source_metadata.get("component_ids", catalog.get("component_ids"))
            )
            if isinstance(source_ids_raw, (str, bytes)) or not isinstance(source_ids_raw, (list, tuple)):
                raise ValueError(
                    f"Raw Task 5 physical-component signal {name!r} requires explicit source_component_ids."
                )
            source_ids = tuple(source_ids_raw)
            if len(source_ids) != semantic_shape[0] or len(set(source_ids)) != len(source_ids):
                raise ValueError(
                    f"Raw Task 5 signal {name!r} source component axis disagrees with raw shape "
                    f"{semantic_shape}: {source_ids!r}."
                )
            registration_sha = catalog.get("local_signal_registration_sha256")
            if registration_sha is not None:
                if source_metadata.get("source_component_registration_sha256") != registration_sha:
                    raise ValueError(
                        f"Raw Task 5 signal {name!r} lacks the registered source-component SHA authority."
                    )
                if source_metadata.get("source_component_axis_id") != catalog.get("source_component_axis_id"):
                    raise ValueError(
                        f"Raw Task 5 signal {name!r} source component axis authority disagrees with metadata."
                    )
                if source_metadata.get("local_component_registration_status") != "accepted_exact_named_cohort":
                    raise ValueError(
                        f"Raw Task 5 signal {name!r} was not accepted by the named cohort registration."
                    )
        elif semantic_shape != expected_shape:
            raise ValueError(
                f"Raw Task 5 signal {name!r} semantic shape={semantic_shape}; expected={expected_shape}."
            )
        # Presence describes finite available samples; the quality mask can only narrow that support.
        finite = np.isfinite(values)
        if presence is not None:
            finite &= presence
        quality = np.array(finite, copy=True)
        if source_quality is not None:
            quality &= source_quality
        if binding.axis_semantics == "scalar":
            finite = finite.reshape(-1)
            quality = quality.reshape(-1)
        prepared_metadata = copy.deepcopy(dict(catalog))
        for field in (
            "source_component_ids",
            "raw_component_ids",
            "source_component_axis_id",
            "source_component_registration_sha256",
            "local_component_registration_status",
        ):
            if field in source_metadata:
                prepared_metadata[field] = copy.deepcopy(source_metadata[field])
        if binding.axis_semantics == "physical_component":
            prepared_metadata["source_component_ids"] = list(source_ids)
        prepared[name] = {
            "time": np.array(times, copy=True),
            "values": np.array(values, copy=True),
            "presence_mask": np.array(finite, dtype=bool, copy=True),
            "quality_mask": np.array(quality, dtype=bool, copy=True),
            "metadata": prepared_metadata,
        }
    return prepared


class InverseControlV2IterableDataset(IterableDataset):
    """
    One common v2 materializer/adapter path for every Task 5 instance.

    A single shot-to-window path: prepare raw records -> candidate grid -> build semantic example
    -> resolve v2 policy -> adapter. Worker partitioning operates at shot iteration, not
    inside the representation codec. The adapter must be bound to the same normalized contract and
    policy as the dataset before iteration begins.
    """

    def __init__(
        self,
        *,
        base_dataset: Any,
        contract: InverseTaskContractV2,
        time_grid: TimeGridAuthorityV2,
        signal_catalog: Mapping[str, Any],
        policy_id: str,
        adapter: ReferenceSupervisedAdapterV2,
        mode: Literal["train", "inference"] = "train",
        custom_transform: Callable[[dict[str, Any]], Any] | None = None,
        shuffle_windows: bool = False,
        seed: int = 0,
        skip_shot_on_load_failure: bool = True,
    ) -> None:
        super().__init__()
        if mode not in ("train", "inference"):
            raise ValueError(f"Unsupported Task 5 v2 mode {mode!r}.")
        contract.policy(policy_id)
        time_grid.validate_contract(contract)
        # Verify the adapter is bound to the same task and policy before starting worker iteration.
        if adapter.contract.sha256() != contract.sha256() or adapter.policy_id != policy_id:
            raise ValueError("Task 5 v2 dataset and adapter contract/policy disagree.")
        self.base = base_dataset
        self.contract = contract
        self.time_grid = time_grid
        self.signal_catalog = signal_catalog
        self.policy_id = policy_id
        self.adapter = adapter
        self.mode = mode
        self.custom_transform = custom_transform
        self.shuffle_windows = bool(shuffle_windows)
        self.seed = int(seed)
        self.skip_shot_on_load_failure = bool(skip_shot_on_load_failure)

    def get_shot_id(self, index: int) -> int:
        getter = getattr(self.base, "get_shot_id", None)
        value = getter(index) if callable(getter) else getattr(self.base, "shots_list", range(len(self.base)))[index]
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"Task 5 v2 requires integer shot IDs, got {value!r}.")
        return int(value)

    def __iter__(self) -> Generator[Any, None, None]:
        worker = get_worker_info()
        if worker is None:
            start, stop = 0, len(self.base)
        else:
            per_worker = int(math.ceil(len(self.base) / worker.num_workers))
            start = worker.id * per_worker
            stop = min(start + per_worker, len(self.base))
        indices = list(range(start, stop))
        if self.shuffle_windows:
            rng = np.random.default_rng(self.seed + (0 if worker is None else worker.id))
            rng.shuffle(indices)
        for shot_index in indices:
            yield from self._iterate_shots(shot_index, shot_index + 1)

    def iter_selected_windows(self, shot_index: int, window_indices):
        """Materialize known candidate indices from one shot's v2 cut grid."""
        yield from self._iterate_shots(shot_index, shot_index + 1, window_indices=window_indices)

    def _iterate_shots(self, start: int, end: int, window_indices=None) -> Generator[Any, None, None]:
        """
        Generate candidates from each assigned shot, construct windows on canonical timing,
        evaluate the structured policy, and yield only accepted examples with their authoritative
        identity and masks. Unavailable candidates do not become synthetic training labels.
        """
        for shot_index in range(start, end):
            try:
                raw_sample = self.base[shot_index]
            except Exception as exc:  # noqa: BLE001 - corrupt-shot isolation is opt-in.
                if not self.skip_shot_on_load_failure:
                    raise
                logger.warning("Skipping Task 5 v2 shot %s after load failure: %s", self.get_shot_id(shot_index), exc)
                continue
            if not isinstance(raw_sample, Mapping):
                raise TypeError(f"Task 5 v2 shot must be a mapping, got {type(raw_sample).__name__}.")
            sample = prepare_v2_sample(
                contract=self.contract,
                sample=raw_sample,
                signal_catalog=self.signal_catalog,
            )
            cuts = candidate_cut_times_v2(
                contract=self.contract,
                time_grid=self.time_grid,
                sample=sample,
                policy_id=self.policy_id,
                mode=self.mode,
            )
            shot_id = self.get_shot_id(shot_index)
            # Keep original window indices when selecting only a subset of candidate anchors.
            indexed_cuts = (enumerate(cuts) if window_indices is None else
                            ((int(i), cuts[int(i)]) for i in window_indices))
            for window_index, t_cut in indexed_cuts:
                example = build_inverse_control_example_v2(
                    contract=self.contract,
                    time_grid_authority=self.time_grid,
                    sample=sample,
                    signal_metadata=self.signal_catalog,
                    t_cut=float(t_cut),
                    shot_id=shot_id,
                )
                # Materialize the complete semantic example first; only accepted views reach the adapter.
                resolution = resolve_policy_v2(
                    contract=self.contract,
                    example=example,
                    policy_id=self.policy_id,
                    mode=self.mode,
                )
                if not resolution.accepted:
                    continue
                adapted = self.adapter(
                    example,
                    resolution,
                    window_index=window_index,
                )
                adapted["inverse_control"]["source"] = {
                    "shot_id": shot_id,
                    "window_index": int(window_index),
                    "t_cut": float(t_cut),
                }
                result = (
                    self.custom_transform(adapted)
                    if self.custom_transform is not None
                    else adapted
                )
                if result is not None:
                    yield result


__all__ = [
    "InverseControlV2IterableDataset",
    "candidate_cut_times_v2",
    "prepare_v2_sample",
]
