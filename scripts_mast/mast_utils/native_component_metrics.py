"""Single-pass native component metrics for active Task 5 v2 evaluations.

The benchmark evaluator intentionally flattens a complete signal into one
feature row.  Active inverse-control tasks instead need a small complementary
view that keeps every generated actuator component separate.  This module is
limited to that integration concern: it consumes arrays that have already been
decoded into native units and uses the output-role metadata as the sole
authority for component identity and shape.

No component names or task-specific positions are encoded here.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


TASK5_V2_SCHEMA = "gentoka.inverse_control/v2"
NATIVE_COMPONENT_METRICS_FILE = "native_component_metrics.csv"


def _string_sequence(value: Any, *, path: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{path} must be a sequence of non-empty strings.")
    if any(not isinstance(item, str) for item in value):
        raise TypeError(f"{path} must contain strings only.")
    items = tuple(item.strip() for item in value)
    if not items or any(not item for item in items):
        raise ValueError(f"{path} must contain non-empty strings.")
    if len(set(items)) != len(items):
        raise ValueError(f"{path} must contain unique ordered identities.")
    return items


def _positive_shape(value: Any, *, path: str) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{path} must be a sequence of positive integers.")
    shape: list[int] = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)) or int(item) <= 0:
            raise ValueError(f"{path}[{index}] must be a positive integer.")
        shape.append(int(item))
    if not shape:
        raise ValueError(f"{path} must declare the semantic component axis.")
    return tuple(shape)


@dataclass(frozen=True)
class NativeComponentSignalSpec:
    """
    Authoritative component layout for one generated actuator signal.

    One generated output binding with semantic axis (C,), time_points T
    and explicit component IDs in tensor order. native_unit labels the
    decoded physical values, and component_scales stores C training-fitted
    standard deviations in those units. Task revision, policy and contract
    hash pin the semantics independently of the metric formula.
    """

    signal: str
    binding_id: str
    component_ids: tuple[str, ...]
    semantic_shape: tuple[int, ...]
    time_points: int
    native_unit: str
    task_id: str
    task_revision: str
    contract_sha256: str
    policy_id: str
    component_scales: tuple[float, ...]
    scale_mode: str
    scale_authority_sha256: str


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _component_scales(
    metadata: Mapping[str, Any],
    *,
    signal: str,
    component_ids: tuple[str, ...],
) -> tuple[tuple[float, ...], str, str]:
    # Expand scalar normalization to all semantic components, or use explicit component scales when supplied.
    """
    Expand a shared scalar std to C entries or gather named statistics
    vector entries by component ID (not numeric position). Reject missing
    identities and zero/nonfinite denominators. Return the ordered C scales,
    their mode string and the stats authority digest; when metadata lacks
    a valid authority digest, hash the canonical resolved denominator contract.
    """
    raw = np.asarray(metadata.get("std"), dtype=np.float64)
    if raw.size == 1:
        value = float(raw.reshape(-1)[0])
        scales = tuple(value for _ in component_ids)
        mode = "shared_role_scalar_std"
    else:
        stats_ids = _string_sequence(
            metadata.get("stats_component_ids"),
            path=f"output.{signal}.stats_component_ids",
        )
        flattened = raw.reshape(-1)
        if len(stats_ids) != flattened.size:
            raise ValueError(f"output.{signal} std and stats_component_ids have different sizes.")
        # Statistics may use a broader or differently ordered source axis.
        # Resolve each denominator using the semantic component ID.
        scale_by_id = dict(zip(stats_ids, flattened, strict=True))
        missing = [component_id for component_id in component_ids if component_id not in scale_by_id]
        if missing:
            raise ValueError(f"output.{signal} std metadata lacks components {missing!r}.")
        scales = tuple(float(scale_by_id[component_id]) for component_id in component_ids)
        mode = "named_component_role_std"
    if any(not math.isfinite(value) or value <= 0 for value in scales):
        raise ValueError(f"output.{signal} component std values must be finite and positive.")

    # Keep the fitted statistics authority attached to the resulting scoring specification.
    authority = metadata.get("normalization_authority") or metadata.get("stats_authority")
    authority_sha = ""
    if isinstance(authority, Mapping):
        authority_sha = str(authority.get("sha256", "")).strip().lower()
    if len(authority_sha) != 64 or any(character not in "0123456789abcdef" for character in authority_sha):
        authority_sha = _canonical_sha256(
            {
                "schema": "gentoka.eval.role_component_std/v1",
                "signal": signal,
                "component_ids": list(component_ids),
                "component_scales": list(scales),
                "scale_mode": mode,
            }
        )
    return scales, mode, authority_sha


def resolve_task5_v2_component_specs(
    task_metadata: Mapping[str, Any] | None,
    *,
    output_names: Sequence[str] | None = None,
) -> tuple[NativeComponentSignalSpec, ...]:
    """
    Resolve active Task 5 v2 output components without positional inference.

    Non-v2 tasks return an empty tuple.  For v2 tasks every selected output
    must expose one explicitly named physical-component axis in its role
    metadata.  The current supervised representation is ``[B, C, T]``; the
    semantic shape and ``C`` identities are validated here before any values
    are accumulated.

    This compiles metric geometry, not predictions. Each active signal maps
    to exactly one generated binding whose role/name agree with metadata,
    and metadata.length_in_time_stamps specifies T. The scale is resolved
    from output-role normalization metadata. Optional output_names narrows
    the active set but may not reference an unknown output.
    """

    # Component metrics are defined only for the versioned Task 5 v2 semantic outputs.
    if not isinstance(task_metadata, Mapping):
        return ()
    inverse = task_metadata.get("inverse_control")
    if not isinstance(inverse, Mapping) or inverse.get("schema") != TASK5_V2_SCHEMA:
        return ()
    output = task_metadata.get("output")
    if not isinstance(output, Mapping) or not output:
        raise ValueError("Active Task 5 v2 metadata must contain generated output-role signals.")

    selected = None if output_names is None else {str(name) for name in output_names}
    unknown = set() if selected is None else selected.difference(str(name) for name in output)
    if unknown:
        raise KeyError(f"Requested output signals are absent from Task 5 role metadata: {sorted(unknown)!r}.")

    binding_catalog = inverse.get("bindings")
    if not isinstance(binding_catalog, Mapping):
        raise TypeError("Active Task 5 v2 inverse_control.bindings must be a mapping.")
    task_id = str(inverse.get("task_id", "")).strip()
    task_revision = str(inverse.get("task_revision", "")).strip()
    policy_id = str(inverse.get("policy_id", "")).strip()
    contract_sha256 = str(inverse.get("contract_sha256", "")).strip().lower()
    if not task_id or not task_revision or not policy_id:
        raise ValueError("Active Task 5 v2 metadata must identify task_id, task_revision and policy_id.")
    if len(contract_sha256) != 64 or any(character not in "0123456789abcdef" for character in contract_sha256):
        raise ValueError("Active Task 5 v2 component evaluation requires contract_sha256.")

    # Resolve output bindings and tensor layout into one ordered specification per signal.
    specs: list[NativeComponentSignalSpec] = []
    for signal_raw, metadata_raw in output.items():
        signal = str(signal_raw)
        if selected is not None and signal not in selected:
            continue
        if not isinstance(metadata_raw, Mapping):
            raise TypeError(f"Task 5 output role metadata for {signal!r} must be a mapping.")
        component_ids = _string_sequence(
            metadata_raw.get("component_ids"),
            path=f"output.{signal}.component_ids",
        )
        semantic_shape = _positive_shape(
            metadata_raw.get("values_shape"),
            path=f"output.{signal}.values_shape",
        )
        if semantic_shape != (len(component_ids),):
            raise ValueError(
                f"output.{signal} must declare exactly one semantic component axis whose "
                "size matches component_ids."
            )
        binding_ids = _string_sequence(
            metadata_raw.get("inverse_binding_ids"),
            path=f"output.{signal}.inverse_binding_ids",
        )
        if len(binding_ids) != 1:
            raise ValueError(
                f"output.{signal} must map to exactly one generated binding for component metrics."
            )
        binding_id = binding_ids[0]
        binding = binding_catalog.get(binding_id)
        if not isinstance(binding, Mapping):
            raise KeyError(f"Task 5 output binding {binding_id!r} is absent from inverse_control.bindings.")
        if binding.get("role") != "output" or binding.get("signal") != signal:
            raise ValueError(
                f"Task 5 binding {binding_id!r} disagrees with output role signal {signal!r}."
            )
        time_points_raw = metadata_raw.get("length_in_time_stamps")
        if (
            isinstance(time_points_raw, bool)
            or not isinstance(time_points_raw, (int, np.integer))
            or int(time_points_raw) <= 0
        ):
            raise ValueError(f"output.{signal}.length_in_time_stamps must be a positive integer.")
        native_unit = str(metadata_raw.get("native_units", "")).strip()
        if not native_unit:
            raise ValueError(f"output.{signal}.native_units must be a non-empty string.")
        component_scales, scale_mode, scale_authority_sha256 = _component_scales(
            metadata_raw,
            signal=signal,
            component_ids=component_ids,
        )
        specs.append(
            NativeComponentSignalSpec(
                signal=signal,
                binding_id=binding_id,
                component_ids=component_ids,
                semantic_shape=semantic_shape,
                time_points=int(time_points_raw),
                native_unit=native_unit,
                task_id=task_id,
                task_revision=task_revision,
                contract_sha256=contract_sha256,
                policy_id=policy_id,
                component_scales=component_scales,
                scale_mode=scale_mode,
                scale_authority_sha256=scale_authority_sha256,
            )
        )
    return tuple(specs)


@dataclass(frozen=True)
class _WindowComponentError:
    signal: str
    component_id: str
    shot_id: int
    window_index: int
    absolute_error_sum: float
    squared_error_sum: float
    scored_points: int
    score_mask_sha256: str

    @property
    def mae(self) -> float:
        return self.absolute_error_sum / self.scored_points

    @property
    def rmse(self) -> float:
        return math.sqrt(self.squared_error_sum / self.scored_points)


def _same_window_record(left: _WindowComponentError, right: _WindowComponentError) -> bool:
    """Allow harmless DDP duplicate roundoff while rejecting identity drift."""

    return (
        left.signal == right.signal
        and left.component_id == right.component_id
        and left.shot_id == right.shot_id
        and left.window_index == right.window_index
        and left.scored_points == right.scored_points
        and left.score_mask_sha256 == right.score_mask_sha256
        and math.isclose(left.absolute_error_sum, right.absolute_error_sum, rel_tol=1e-9, abs_tol=1e-9)
        and math.isclose(left.squared_error_sum, right.squared_error_sum, rel_tol=1e-9, abs_tol=1e-9)
    )


def _broadcast_valid_mask(mask: Any, *, value_shape: tuple[int, ...], path: str) -> np.ndarray:
    """
    Convert to a boolean mask broadcastable to the native value geometry.
    Accept time-only masks by inserting component axes when ordinary
    broadcasting fails; incompatible shapes are rejected.
    """
    array = np.asarray(mask, dtype=bool)
    if not value_shape or array.ndim == 0 or array.shape[0] != value_shape[0]:
        raise ValueError(f"{path} must have batch dimension {value_shape[0]}.")
    # Try a time-only mask expanded along trailing component axes when direct broadcasting needs help.
    candidates = [array]
    if array.ndim < len(value_shape):
        candidates.append(array.reshape(array.shape + (1,) * (len(value_shape) - array.ndim)))
    for candidate in candidates:
        try:
            return np.asarray(np.broadcast_to(candidate, value_shape), dtype=bool)
        except ValueError:
            continue
    raise ValueError(f"{path} shape {array.shape!r} cannot broadcast to decoded shape {value_shape!r}.")


def component_mask_sha256(mask: np.ndarray) -> str:
    """Hash one component-time mask using the shared baseline/model contract."""

    # Hash both mask length and packed contents so trailing invalid points remain distinguishable.
    array = np.asarray(mask, dtype=bool).reshape(-1, order="C")
    packed = np.packbits(array, bitorder="little").tobytes()
    return hashlib.sha256(f"{array.size}\0".encode("ascii") + packed).hexdigest()


def ordered_window_key_sha256(keys: Sequence[tuple[int, int]] | set[tuple[int, int]]) -> str:
    """Hash sorted unique ``(shot_id, window_index)`` identities."""

    # Canonicalize the evaluated window cohort independently of rank order.
    normalized = tuple(sorted((int(shot), int(window)) for shot, window in keys))
    if len(set(normalized)) != len(normalized):
        raise ValueError("Window-key cohort contains duplicates.")
    payload = "".join(f"{shot_id}:{window_index}\n" for shot_id, window_index in normalized)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def scored_mask_sha256(items: Sequence[tuple[tuple[int, int], str]]) -> str:
    """Hash sorted window identities together with component-time mask hashes."""

    normalized = tuple(sorted(((int(key[0]), int(key[1])), str(digest)) for key, digest in items))
    if len({key for key, _ in normalized}) != len(normalized):
        raise ValueError("Scored-mask cohort contains duplicate window keys.")
    payload = "".join(
        f"{shot_id}:{window_index}:{digest}\n"
        for (shot_id, window_index), digest in normalized
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class NativeComponentMetricsAccumulator:
    """
    Deduplicating single-pass accumulator for native component errors.

    Retain sufficient statistics for (signal, component_id, shot_id,
    window_index), not the decoded tensors. Each record holds absolute and
    squared error sums, valid point count, and the digest of the exact
    component-time score mask. Also maintain an evaluated window cohort
    before applying any mask. Duplicate keys from distributed padding must
    agree; merging with another rank must preserve the full metric spec.
    """

    def __init__(self, specs: Sequence[NativeComponentSignalSpec]) -> None:
        resolved = tuple(specs)
        if len({spec.signal for spec in resolved}) != len(resolved):
            raise ValueError("Native component signal specs must have unique signal names.")
        self.specs = resolved
        self._records: dict[tuple[str, str, int, int], _WindowComponentError] = {}
        self._evaluated_windows: set[tuple[int, int]] = set()

    def add_batch(
        self,
        *,
        y_true: Mapping[str, np.ndarray],
        y_pred: Mapping[str, np.ndarray],
        y_mask: Mapping[str, np.ndarray],
        shot_ids: np.ndarray,
        window_indices: np.ndarray,
    ) -> None:
        """
        Inputs are native truth/prediction dictionaries of shape [B,C,T]
        for every registered output, plus broadcastable validity masks and
        B shot/window identities. Mask out nonfinite target/prediction pairs.
        Store per-component sums only where at least one time point is scored.
        Use float64 reductions to limit accumulation roundoff.
        """
        shots = np.asarray(shot_ids).reshape(-1)
        windows = np.asarray(window_indices).reshape(-1)
        if shots.shape != windows.shape:
            raise ValueError("shot_ids and window_indices must have identical one-dimensional shapes.")
        batch_size = int(shots.size)
        # Record the evaluated cohort before point masking, so coverage is
        # still meaningful for components with no valid points.
        self._evaluated_windows.update(
            (int(shots[index]), int(windows[index])) for index in range(batch_size)
        )
        # Accumulate each semantic component independently rather than flattening across physical meanings.
        for spec in self.specs:
            for collection_name, collection in (
                ("y_true", y_true),
                ("y_pred", y_pred),
                ("y_mask", y_mask),
            ):
                if spec.signal not in collection:
                    raise KeyError(f"{collection_name} lacks active Task 5 output {spec.signal!r}.")
            target = np.asarray(y_true[spec.signal], dtype=np.float64)
            prediction = np.asarray(y_pred[spec.signal], dtype=np.float64)
            expected_shape = (batch_size, *spec.semantic_shape, spec.time_points)
            if target.shape != expected_shape or prediction.shape != expected_shape:
                raise ValueError(
                    f"Decoded Task 5 output {spec.signal!r} must have metadata-declared shape "
                    f"{expected_shape!r}; got target={target.shape!r}, prediction={prediction.shape!r}."
                )
            valid = _broadcast_valid_mask(
                y_mask[spec.signal],
                value_shape=expected_shape,
                path=f"y_mask[{spec.signal!r}]",
            ).copy()
            # Score only finite target/prediction pairs within the broadcast validity mask.
            valid &= np.isfinite(target) & np.isfinite(prediction)
            error = prediction - target
            for batch_index in range(batch_size):
                for component_index, component_id in enumerate(spec.component_ids):
                    # Keep the T axis intact so the scored-mask hash can prove which exact
                    # time points contributed, beyond just a count of valid points.
                    selector = valid[batch_index, component_index, :]
                    points = int(np.count_nonzero(selector))
                    if points == 0:
                        continue
                    selected_error = error[batch_index, component_index, selector]
                    record = _WindowComponentError(
                        signal=spec.signal,
                        component_id=component_id,
                        shot_id=int(shots[batch_index]),
                        window_index=int(windows[batch_index]),
                        absolute_error_sum=float(np.sum(np.abs(selected_error), dtype=np.float64)),
                        squared_error_sum=float(np.sum(np.square(selected_error), dtype=np.float64)),
                        scored_points=points,
                        score_mask_sha256=component_mask_sha256(selector),
                    )
                    key = (spec.signal, component_id, record.shot_id, record.window_index)
                    # Deduplicate by semantic component and window identity
                    # across batches and ranks.
                    previous = self._records.get(key)
                    if previous is not None and not _same_window_record(previous, record):
                        raise ValueError(f"Conflicting duplicate native component window identity: {key!r}.")
                    self._records[key] = record

    def merge(self, other: "NativeComponentMetricsAccumulator") -> None:
        # Require exactly matching metric contracts before merging rank-local sufficient statistics.
        """
        Union the evaluated cohort and scored component/window records from
        another rank. Require equal specs and compatible duplicate statistics;
        duplicate rows are replaced rather than double-counted.
        """
        if self.specs != other.specs:
            raise ValueError("Cannot merge native component accumulators with different role metadata.")
        self._evaluated_windows.update(other._evaluated_windows)
        for key, record in other._records.items():
            previous = self._records.get(key)
            if previous is not None and not _same_window_record(previous, record):
                raise ValueError(f"Conflicting duplicate native component window identity: {key!r}.")
            self._records[key] = record

    def rows(self, *, task_name: str) -> list[dict[str, Any]]:
        """
        Emit six rows per component: three metrics (MAE, RMSE, fixed-role-std NRMSE)
        and two aggregation conventions. Equal-shot first pools points within
        each shot then averages the shot values equally (population spread);
        micro-point pools all valid points across the cohort. NRMSE divides
        by the fitted component std and is dimensionless. Distinguish evaluated
        coverage from actually scored window/mask hashes; components without
        scored points have not_applicable values instead of fabricated zero error.
        """
        output: list[dict[str, Any]] = []
        # Compute cohort provenance separately from per-component scoring coverage.
        cohort_digest = ordered_window_key_sha256(self._evaluated_windows)
        evaluated_shots = len({shot_id for shot_id, _ in self._evaluated_windows})
        evaluated_windows = len(self._evaluated_windows)
        for spec in self.specs:
            for component_index, component_id in enumerate(spec.component_ids):
                records = sorted(
                    (
                        record
                        for record in self._records.values()
                        if record.signal == spec.signal and record.component_id == component_id
                    ),
                    key=lambda item: (item.shot_id, item.window_index),
                )
                by_shot: dict[int, list[_WindowComponentError]] = defaultdict(list)
                for record in records:
                    by_shot[record.shot_id].append(record)
                counts = {
                    "shots": len(by_shot),
                    "windows": len(records),
                    "scored_points": sum(record.scored_points for record in records),
                    "sum_abs_error": sum(record.absolute_error_sum for record in records),
                    "sum_squared_error": sum(record.squared_error_sum for record in records),
                }
                # Record scored keys and mask digests separately from the broader evaluated cohort.
                scored_keys = {(record.shot_id, record.window_index) for record in records}
                scored_window_digest = ordered_window_key_sha256(scored_keys)
                scored_mask_digest = scored_mask_sha256(
                    [
                        ((record.shot_id, record.window_index), record.score_mask_sha256)
                        for record in records
                    ]
                )
                # Pool point errors within each shot before taking RMSE's
                # square root. Equal-shot metrics average these shot values.
                # Micro metrics pool all points across all shots.
                # NRMSE uses the fixed output-role std.
                scale = spec.component_scales[component_index]
                for metric_id in ("native_mae/v1", "native_rmse/v1", "nrmse_role_std/v1"):
                    shot_values: list[float] = []
                    for _, shot_records in sorted(by_shot.items()):
                        shot_points = sum(record.scored_points for record in shot_records)
                        if metric_id == "native_mae/v1":
                            shot_value = sum(record.absolute_error_sum for record in shot_records) / shot_points
                        else:
                            shot_value = math.sqrt(
                                sum(record.squared_error_sum for record in shot_records) / shot_points
                            )
                            if metric_id == "nrmse_role_std/v1":
                                shot_value /= scale
                        shot_values.append(float(shot_value))
                    # Equal-shot weighting gives every shot one vote regardless of window
                    # count or missingness; the separately reported micro metric weights points.
                    equal_shot = None if not shot_values else float(np.mean(shot_values, dtype=np.float64))
                    spread = None if not shot_values else float(np.std(shot_values, dtype=np.float64, ddof=0))
                    if not records:
                        micro = None
                    elif metric_id == "native_mae/v1":
                        micro = float(
                            sum(record.absolute_error_sum for record in records) / counts["scored_points"]
                        )
                    else:
                        micro = float(
                            math.sqrt(
                                sum(record.squared_error_sum for record in records) / counts["scored_points"]
                            )
                        )
                        if metric_id == "nrmse_role_std/v1":
                            micro /= scale
                    common = {
                        "task": task_name,
                        "task_id": spec.task_id,
                        "task_revision": spec.task_revision,
                        "contract_sha256": spec.contract_sha256,
                        "policy_id": spec.policy_id,
                        "binding_id": spec.binding_id,
                        "signal": spec.signal,
                        "component_id": component_id,
                        "native_unit": "1" if metric_id == "nrmse_role_std/v1" else spec.native_unit,
                        "target_native_unit": spec.native_unit,
                        "metric_id": metric_id,
                        "formula_version": "v1",
                        "denominator_value": scale if metric_id == "nrmse_role_std/v1" else None,
                        "denominator_mode": spec.scale_mode if metric_id == "nrmse_role_std/v1" else None,
                        "denominator_sha256": (
                            spec.scale_authority_sha256 if metric_id == "nrmse_role_std/v1" else None
                        ),
                        "evaluated_shots": evaluated_shots,
                        "evaluated_windows": evaluated_windows,
                        "cohort_window_keys_sha256": cohort_digest,
                        "scored_window_keys_sha256": scored_window_digest,
                        "scored_mask_sha256": scored_mask_digest,
                        **counts,
                    }
                    output.append(
                        {
                            **common,
                            "aggregation_id": "cohort_component_equal_shot/v1",
                            "value": equal_shot,
                            "spread_across_shots": spread,
                            "applicability_status": "applicable" if equal_shot is not None else "not_applicable",
                        }
                    )
                    output.append(
                        {
                            **common,
                            "aggregation_id": "cohort_component_micro_point/v1",
                            "value": micro,
                            "spread_across_shots": None,
                            "applicability_status": "applicable" if micro is not None else "not_applicable",
                        }
                    )
        return output


_CSV_FIELDS = (
    "task",
    "task_id",
    "task_revision",
    "contract_sha256",
    "policy_id",
    "binding_id",
    "signal",
    "component_id",
    "native_unit",
    "target_native_unit",
    "metric_id",
    "formula_version",
    "denominator_value",
    "denominator_mode",
    "denominator_sha256",
    "aggregation_id",
    "value",
    "spread_across_shots",
    "evaluated_shots",
    "evaluated_windows",
    "shots",
    "windows",
    "scored_points",
    "sum_abs_error",
    "sum_squared_error",
    "cohort_window_keys_sha256",
    "scored_window_keys_sha256",
    "scored_mask_sha256",
    "applicability_status",
)


def write_native_component_metrics_csv(
    path: str | Path,
    rows: Sequence[Mapping[str, Any]],
) -> Path:
    """Atomically write deterministic component rows to CSV."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    # Write the complete component metric table before publishing it at the final CSV path.
    with temporary.open(mode="w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_CSV_FIELDS, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in _CSV_FIELDS})
    temporary.replace(destination)
    return destination


__all__ = [
    "NATIVE_COMPONENT_METRICS_FILE",
    "TASK5_V2_SCHEMA",
    "NativeComponentMetricsAccumulator",
    "NativeComponentSignalSpec",
    "component_mask_sha256",
    "ordered_window_key_sha256",
    "resolve_task5_v2_component_specs",
    "scored_mask_sha256",
    "write_native_component_metrics_csv",
]
