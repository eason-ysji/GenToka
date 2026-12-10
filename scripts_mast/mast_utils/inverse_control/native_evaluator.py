"""Generic native-unit evaluation for inverse-control prediction bundles.

This module is intentionally independent of every model, Task 5 instance and
storage backend.  The evaluator consumes already-decoded ``PredictionBundle``
objects and a canonical semantic-truth bundle for the *same* frozen cohort.
It never infers a signal, component, unit, time grid or mask from an array
position.

The deterministic persistence helper is similarly declarative.  It receives a
target layout that contains no future truth values and an explicit
target-to-history binding/component map.  Consequently it cannot accidentally
read the first future target point as its persistence value.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np

from .evaluation_artifacts import (
    PredictionBinding,
    PredictionBundle,
    PredictionProducer,
    PolicyAxesRef,
    TaskContractRef,
    WindowCohortManifest,
)


SEMANTIC_TRUTH_BUNDLE_SCHEMA = "gentoka.inverse_control.semantic_truth_bundle/v1"
TARGET_LAYOUT_SCHEMA = "gentoka.inverse_control.target_layout/v1"
HISTORY_BUNDLE_SCHEMA = "gentoka.inverse_control.history_bundle/v1"
BASELINE_SPEC_SCHEMA = "gentoka.inverse_control.baseline_spec/v1"
EVALUATION_RESULT_SCHEMA = "gentoka.inverse_control.evaluation_result/v1"

_CONTROL_KINDS = frozenset(("request", "command", "voltage", "delivered_measurement", "response_proxy"))
_EVIDENCE_STATUSES = frozenset(("confirmed", "supported", "candidate", "unknown"))
_INTERVENABILITY_CLAIMS = frozenset(
    ("verified_command", "command_like_candidate", "observational_only", "none")
)
_GOAL_SEMANTICS = frozenset(("paired_observed", "requested_reference", "counterfactual", "history_only"))
_SCALAR_COMPONENT_ID = "__scalar__"


def _nonempty(value: Any, *, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty string.")
    return value.strip()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    descriptor = _canonical_json({"dtype": array.dtype.str, "shape": list(array.shape)}).encode("utf-8")
    return hashlib.sha256(descriptor + b"\0" + memoryview(array).cast("B")).hexdigest()


def _sha256(value: Any, *, path: str) -> str:
    item = _nonempty(value, path=path).lower()
    if len(item) != 64 or any(char not in "0123456789abcdef" for char in item):
        raise ValueError(f"{path} must be a lowercase SHA256 hex digest.")
    return item


def _component_ids(component_ids: Sequence[str], values: np.ndarray, *, path: str) -> tuple[str, ...]:
    components = tuple(_nonempty(item, path=f"{path}.component_ids") for item in component_ids)
    if len(set(components)) != len(components):
        raise ValueError(f"{path}.component_ids must be unique and ordered.")
    if values.ndim < 2:
        raise ValueError(f"{path}.values must have logical shape [N, *semantic_axes, T].")
    semantic_shape = values.shape[1:-1]
    if components:
        if len(semantic_shape) != 1 or semantic_shape[0] != len(components):
            raise ValueError(f"{path}.component_ids must exactly name the single component axis.")
    elif semantic_shape not in ((), (1,)):
        raise ValueError(f"{path} non-scalar semantic axes require explicit component_ids.")
    return components


def _logical_component_ids(component_ids: tuple[str, ...]) -> tuple[str, ...]:
    return component_ids or (_SCALAR_COMPONENT_ID,)


def _component_view(array: np.ndarray, component_index: int) -> np.ndarray:
    if array.ndim == 2:
        if component_index != 0:
            raise IndexError(component_index)
        return array
    return array[:, component_index, :]


def _time_rows(relative_time_ticks: np.ndarray, num_windows: int) -> np.ndarray:
    if relative_time_ticks.ndim == 1:
        return np.repeat(relative_time_ticks[np.newaxis, :], num_windows, axis=0)
    return relative_time_ticks


def _validated_times(
    value: Any,
    *,
    num_windows: int,
    num_times: int,
    path: str,
    side: Literal["future", "history"],
) -> np.ndarray:
    ticks = np.asarray(value)
    if not np.issubdtype(ticks.dtype, np.integer):
        raise TypeError(f"{path} must use an integer dtype.")
    if ticks.ndim == 1:
        if ticks.shape != (num_times,):
            raise ValueError(f"{path} must have shape [T].")
        rows = ticks[np.newaxis, :]
    elif ticks.ndim == 2:
        if ticks.shape != (num_windows, num_times):
            raise ValueError(f"{path} must have shape [N,T].")
        rows = ticks
    else:
        raise ValueError(f"{path} must have shape [T] or [N,T].")
    if num_times > 1 and np.any(np.diff(rows, axis=-1) <= 0):
        raise ValueError(f"{path} must be strictly increasing within every window.")
    if side == "future" and np.any(rows < 0):
        raise ValueError(f"{path} for a control target must not contain history ticks.")
    if side == "history" and np.any(rows >= 0):
        raise ValueError(f"{path} must be t_cut-exclusive (all ticks < 0).")
    return np.array(ticks, copy=True)


def _bool_array(value: Any, *, shape: tuple[int, ...], path: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.bool_:
        raise TypeError(f"{path} must have boolean dtype.")
    if array.shape != shape:
        raise ValueError(f"{path} shape {array.shape!r} does not equal value shape {shape!r}.")
    return np.array(array, dtype=bool, copy=True)


def _optional_transform_sha(value: str | None, *, path: str) -> str | None:
    return None if value is None else _sha256(value, path=path)


@dataclass(frozen=True)
class ControlSemantics:
    """
    Scientific interpretation copied from the target binding contract.

    The scientific meaning and evidence bounds of a target binding, copied from the task contract.
    Retaining this metadata prevents a good native prediction error from being promoted to
    unsupported command or feasibility claims.
    """

    control_kind: str
    evidence_status: str
    intervenability_claim: str

    def __post_init__(self) -> None:
        for path, value, choices in (
            ("control_kind", self.control_kind, _CONTROL_KINDS),
            ("evidence_status", self.evidence_status, _EVIDENCE_STATUSES),
            ("intervenability_claim", self.intervenability_claim, _INTERVENABILITY_CLAIMS),
        ):
            item = _nonempty(value, path=path)
            if item not in choices:
                raise ValueError(f"{path} must be one of {sorted(choices)!r}, got {item!r}.")
            object.__setattr__(self, path, item)
        observational = self.control_kind in ("delivered_measurement", "response_proxy")
        if observational and self.intervenability_claim not in ("observational_only", "none"):
            raise ValueError("Observational target kinds cannot claim command intervenability.")
        if self.intervenability_claim == "verified_command":
            if self.evidence_status not in ("confirmed", "supported"):
                raise ValueError("verified_command requires confirmed or supported evidence.")
            if self.control_kind not in ("request", "command", "voltage"):
                raise ValueError("verified_command is incompatible with this control_kind.")

    def to_dict(self) -> dict[str, str]:
        return {
            "control_kind": self.control_kind,
            "evidence_status": self.evidence_status,
            "intervenability_claim": self.intervenability_claim,
        }


@dataclass(frozen=True)
class SemanticTruthBinding:
    """
    Canonical future-action truth and authoritative element masks.

    Canonical target values in native units. Shape is (N,T) or (N,1,T) for a scalar signal or (N,C,T) for
    named components. Independent policy, presence, quality and applicability masks carry the same
    shape; ordered time ticks identify the sample positions. The authoritative truth mask is not
    inferred from a model prediction.
    """

    binding_id: str
    canonical_signal: str
    native_unit: str
    component_ids: tuple[str, ...]
    relative_time_ticks: np.ndarray
    values: np.ndarray
    generation_mask: np.ndarray
    applicability_mask: np.ndarray
    supervision_mask: np.ndarray
    observed_mask: np.ndarray
    quality_mask: np.ndarray
    control_semantics: ControlSemantics
    semantic_transform_sha256: str | None = None
    value_space: Literal["native_absolute"] = "native_absolute"

    def __post_init__(self) -> None:
        object.__setattr__(self, "binding_id", _nonempty(self.binding_id, path="binding_id"))
        object.__setattr__(self, "canonical_signal", _nonempty(self.canonical_signal, path="canonical_signal"))
        object.__setattr__(self, "native_unit", _nonempty(self.native_unit, path="native_unit"))
        if self.value_space != "native_absolute":
            raise ValueError("Semantic truth must be in native_absolute value space.")
        values = np.asarray(self.values)
        if not np.issubdtype(values.dtype, np.number):
            raise TypeError("Semantic truth values must be numeric.")
        components = _component_ids(self.component_ids, values, path=self.binding_id)
        times = _validated_times(
            self.relative_time_ticks,
            num_windows=values.shape[0],
            num_times=values.shape[-1],
            path=f"{self.binding_id}.relative_time_ticks",
            side="future",
        )
        generation = _bool_array(self.generation_mask, shape=values.shape, path="generation_mask")
        applicability = _bool_array(self.applicability_mask, shape=values.shape, path="applicability_mask")
        supervision = _bool_array(self.supervision_mask, shape=values.shape, path="supervision_mask")
        observed = _bool_array(self.observed_mask, shape=values.shape, path="observed_mask")
        quality = _bool_array(self.quality_mask, shape=values.shape, path="quality_mask")
        if np.any(supervision & ~(observed & quality & generation)):
            raise ValueError("supervision_mask must be a subset of observed & quality & generation.")
        object.__setattr__(self, "component_ids", components)
        object.__setattr__(self, "relative_time_ticks", times)
        object.__setattr__(self, "values", np.array(values, copy=True))
        object.__setattr__(self, "generation_mask", generation)
        object.__setattr__(self, "applicability_mask", applicability)
        object.__setattr__(self, "supervision_mask", supervision)
        object.__setattr__(self, "observed_mask", observed)
        object.__setattr__(self, "quality_mask", quality)
        object.__setattr__(
            self,
            "semantic_transform_sha256",
            _optional_transform_sha(self.semantic_transform_sha256, path="semantic_transform_sha256"),
        )

    @property
    def num_windows(self) -> int:
        return int(self.values.shape[0])

    @property
    def target_mask(self) -> np.ndarray:
        return (
            self.generation_mask
            & self.applicability_mask
            & self.supervision_mask
            & self.observed_mask
            & self.quality_mask
            & np.isfinite(self.values)
        )

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "binding_id": self.binding_id,
            "canonical_signal": self.canonical_signal,
            "native_unit": self.native_unit,
            "component_ids": list(self.component_ids),
            "value_space": self.value_space,
            "relative_time_ticks_sha256": _array_sha256(self.relative_time_ticks),
            "values_sha256": _array_sha256(self.values),
            "generation_mask_sha256": _array_sha256(self.generation_mask),
            "applicability_mask_sha256": _array_sha256(self.applicability_mask),
            "supervision_mask_sha256": _array_sha256(self.supervision_mask),
            "observed_mask_sha256": _array_sha256(self.observed_mask),
            "quality_mask_sha256": _array_sha256(self.quality_mask),
            "semantic_transform_sha256": self.semantic_transform_sha256,
            "control_semantics": self.control_semantics.to_dict(),
            "shape": list(self.values.shape),
        }


@dataclass(frozen=True)
class SemanticTruthBundle:
    """Truth authority tied to one exact task, policy and cohort manifest."""

    truth_id: str
    task_ref: TaskContractRef
    cohort: WindowCohortManifest
    policy_id: str
    policy_axes: PolicyAxesRef
    bindings: tuple[SemanticTruthBinding, ...]
    goal_semantics_by_binding: tuple[tuple[str, str], ...]
    schema: str = SEMANTIC_TRUTH_BUNDLE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != SEMANTIC_TRUTH_BUNDLE_SCHEMA:
            raise ValueError(f"Unsupported semantic truth schema {self.schema!r}.")
        object.__setattr__(self, "truth_id", _nonempty(self.truth_id, path="truth_id"))
        object.__setattr__(self, "policy_id", _nonempty(self.policy_id, path="policy_id"))
        if self.task_ref != self.cohort.task_ref:
            raise ValueError("Semantic truth and cohort refer to different task contracts.")
        bindings = tuple(sorted(self.bindings, key=lambda item: item.binding_id))
        binding_ids = [item.binding_id for item in bindings]
        if not bindings or len(set(binding_ids)) != len(binding_ids):
            raise ValueError("SemanticTruthBundle requires unique non-empty target bindings.")
        for binding in bindings:
            if binding.num_windows != self.cohort.accepted_windows:
                raise ValueError(
                    f"Truth binding {binding.binding_id!r} N={binding.num_windows} does not match "
                    f"cohort N={self.cohort.accepted_windows}."
                )
        goals = tuple(sorted((_nonempty(key, path="goal_binding_id"), str(value)) for key, value in self.goal_semantics_by_binding))
        if len({key for key, _ in goals}) != len(goals):
            raise ValueError("goal_semantics_by_binding contains duplicate binding IDs.")
        for key, value in goals:
            if value not in _GOAL_SEMANTICS:
                raise ValueError(f"Unsupported goal semantics for {key!r}: {value!r}.")
        object.__setattr__(self, "bindings", bindings)
        object.__setattr__(self, "goal_semantics_by_binding", goals)

    def binding(self, binding_id: str) -> SemanticTruthBinding:
        for item in self.bindings:
            if item.binding_id == binding_id:
                return item
        raise KeyError(f"Unknown truth binding {binding_id!r}.")

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "truth_id": self.truth_id,
            "task_ref": self.task_ref.to_dict(),
            "cohort_ref": {
                "manifest_sha256": self.cohort.sha256(),
                "ordered_key_sha256": self.cohort.ordered_key_sha256,
            },
            "policy_id": self.policy_id,
            "policy_axes": self.policy_axes.to_dict(),
            "goal_semantics_by_binding": dict(self.goal_semantics_by_binding),
            "bindings": {item.binding_id: item.metadata_dict() for item in self.bindings},
        }

    def sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.metadata_dict()).encode("utf-8")).hexdigest()

    def target_layout(self, *, layout_id: str | None = None) -> "TargetLayoutBundle":
        return TargetLayoutBundle(
            layout_id=layout_id or f"{self.truth_id}.layout",
            task_ref=self.task_ref,
            cohort=self.cohort,
            policy_id=self.policy_id,
            policy_axes=self.policy_axes,
            bindings=tuple(TargetBindingLayout.from_truth(item) for item in self.bindings),
        )


@dataclass(frozen=True)
class TargetBindingLayout:
    """
    Future target metadata and masks with no future truth values.

    Expose the exact requested output shape, time ticks, masks and native metadata without future
    target values. This truth-free interface allows deterministic history-only baselines to produce
    comparable prediction bundles.
    """

    binding_id: str
    canonical_signal: str
    native_unit: str
    component_ids: tuple[str, ...]
    relative_time_ticks: np.ndarray
    generation_mask: np.ndarray
    quality_mask: np.ndarray
    applicability_mask: np.ndarray
    semantic_transform_sha256: str | None = None

    @classmethod
    def from_truth(cls, truth: SemanticTruthBinding) -> "TargetBindingLayout":
        return cls(
            binding_id=truth.binding_id,
            canonical_signal=truth.canonical_signal,
            native_unit=truth.native_unit,
            component_ids=truth.component_ids,
            relative_time_ticks=truth.relative_time_ticks,
            generation_mask=truth.generation_mask,
            quality_mask=truth.quality_mask,
            applicability_mask=truth.applicability_mask,
            semantic_transform_sha256=truth.semantic_transform_sha256,
        )

    def __post_init__(self) -> None:
        object.__setattr__(self, "binding_id", _nonempty(self.binding_id, path="binding_id"))
        object.__setattr__(self, "canonical_signal", _nonempty(self.canonical_signal, path="canonical_signal"))
        object.__setattr__(self, "native_unit", _nonempty(self.native_unit, path="native_unit"))
        generation = np.asarray(self.generation_mask)
        components = _component_ids(self.component_ids, generation, path=self.binding_id)
        if generation.dtype != np.bool_:
            raise TypeError("Target generation_mask must have boolean dtype.")
        times = _validated_times(
            self.relative_time_ticks,
            num_windows=generation.shape[0],
            num_times=generation.shape[-1],
            path=f"{self.binding_id}.relative_time_ticks",
            side="future",
        )
        quality = _bool_array(self.quality_mask, shape=generation.shape, path="quality_mask")
        applicability = _bool_array(self.applicability_mask, shape=generation.shape, path="applicability_mask")
        object.__setattr__(self, "component_ids", components)
        object.__setattr__(self, "relative_time_ticks", times)
        object.__setattr__(self, "generation_mask", np.array(generation, dtype=bool, copy=True))
        object.__setattr__(self, "quality_mask", quality)
        object.__setattr__(self, "applicability_mask", applicability)
        object.__setattr__(
            self,
            "semantic_transform_sha256",
            _optional_transform_sha(self.semantic_transform_sha256, path="semantic_transform_sha256"),
        )

    @property
    def num_windows(self) -> int:
        return int(self.generation_mask.shape[0])


@dataclass(frozen=True)
class TargetLayoutBundle:
    layout_id: str
    task_ref: TaskContractRef
    cohort: WindowCohortManifest
    policy_id: str
    policy_axes: PolicyAxesRef
    bindings: tuple[TargetBindingLayout, ...]
    schema: str = TARGET_LAYOUT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != TARGET_LAYOUT_SCHEMA:
            raise ValueError(f"Unsupported target layout schema {self.schema!r}.")
        object.__setattr__(self, "layout_id", _nonempty(self.layout_id, path="layout_id"))
        object.__setattr__(self, "policy_id", _nonempty(self.policy_id, path="policy_id"))
        if self.task_ref != self.cohort.task_ref:
            raise ValueError("Target layout and cohort refer to different task contracts.")
        bindings = tuple(sorted(self.bindings, key=lambda item: item.binding_id))
        ids = [item.binding_id for item in bindings]
        if not bindings or len(set(ids)) != len(ids):
            raise ValueError("TargetLayoutBundle requires unique non-empty bindings.")
        if any(item.num_windows != self.cohort.accepted_windows for item in bindings):
            raise ValueError("Every target layout binding must match the cohort window count.")
        object.__setattr__(self, "bindings", bindings)

    def binding(self, binding_id: str) -> TargetBindingLayout:
        for item in self.bindings:
            if item.binding_id == binding_id:
                return item
        raise KeyError(f"Unknown target layout binding {binding_id!r}.")


@dataclass(frozen=True)
class HistoryBinding:
    """
    Historical native values and masks tied to the same ordered cohort, with explicit component
    identity and t_cut-exclusive time coordinates. Persistence can use only valid observed history.
    """
    binding_id: str
    canonical_signal: str
    native_unit: str
    component_ids: tuple[str, ...]
    relative_time_ticks: np.ndarray
    values: np.ndarray
    observed_mask: np.ndarray
    quality_mask: np.ndarray
    semantic_transform_sha256: str | None = None
    value_space: Literal["native_absolute"] = "native_absolute"

    def __post_init__(self) -> None:
        object.__setattr__(self, "binding_id", _nonempty(self.binding_id, path="binding_id"))
        object.__setattr__(self, "canonical_signal", _nonempty(self.canonical_signal, path="canonical_signal"))
        object.__setattr__(self, "native_unit", _nonempty(self.native_unit, path="native_unit"))
        if self.value_space != "native_absolute":
            raise ValueError("Persistence history must be in native_absolute value space.")
        values = np.asarray(self.values)
        if not np.issubdtype(values.dtype, np.number):
            raise TypeError("History values must be numeric.")
        components = _component_ids(self.component_ids, values, path=self.binding_id)
        times = _validated_times(
            self.relative_time_ticks,
            num_windows=values.shape[0],
            num_times=values.shape[-1],
            path=f"{self.binding_id}.relative_time_ticks",
            side="history",
        )
        observed = _bool_array(self.observed_mask, shape=values.shape, path="observed_mask")
        quality = _bool_array(self.quality_mask, shape=values.shape, path="quality_mask")
        object.__setattr__(self, "component_ids", components)
        object.__setattr__(self, "relative_time_ticks", times)
        object.__setattr__(self, "values", np.array(values, copy=True))
        object.__setattr__(self, "observed_mask", observed)
        object.__setattr__(self, "quality_mask", quality)
        object.__setattr__(
            self,
            "semantic_transform_sha256",
            _optional_transform_sha(self.semantic_transform_sha256, path="semantic_transform_sha256"),
        )

    @property
    def num_windows(self) -> int:
        return int(self.values.shape[0])

    @property
    def valid_mask(self) -> np.ndarray:
        return self.observed_mask & self.quality_mask & np.isfinite(self.values)


@dataclass(frozen=True)
class HistoryBundle:
    history_id: str
    task_ref: TaskContractRef
    cohort: WindowCohortManifest
    bindings: tuple[HistoryBinding, ...]
    schema: str = HISTORY_BUNDLE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != HISTORY_BUNDLE_SCHEMA:
            raise ValueError(f"Unsupported history bundle schema {self.schema!r}.")
        object.__setattr__(self, "history_id", _nonempty(self.history_id, path="history_id"))
        if self.task_ref != self.cohort.task_ref:
            raise ValueError("History bundle and cohort refer to different task contracts.")
        bindings = tuple(sorted(self.bindings, key=lambda item: item.binding_id))
        ids = [item.binding_id for item in bindings]
        if not bindings or len(set(ids)) != len(ids):
            raise ValueError("HistoryBundle requires unique non-empty bindings.")
        if any(item.num_windows != self.cohort.accepted_windows for item in bindings):
            raise ValueError("Every history binding must match the cohort window count.")
        object.__setattr__(self, "bindings", bindings)

    def binding(self, binding_id: str) -> HistoryBinding:
        for item in self.bindings:
            if item.binding_id == binding_id:
                return item
        raise KeyError(f"Unknown history binding {binding_id!r}.")


@dataclass(frozen=True)
class PersistenceBindingMap:
    target_binding_id: str
    source_history_binding_id: str
    component_map: tuple[tuple[str, str], ...]
    time_operator: Literal["repeat_last_valid_to_target_grid"] = "repeat_last_valid_to_target_grid"
    maximum_history_lag_tick: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "target_binding_id", _nonempty(self.target_binding_id, path="target_binding_id"))
        object.__setattr__(
            self,
            "source_history_binding_id",
            _nonempty(self.source_history_binding_id, path="source_history_binding_id"),
        )
        if self.time_operator != "repeat_last_valid_to_target_grid":
            raise ValueError(f"Unsupported persistence time operator {self.time_operator!r}.")
        pairs = tuple(
            (
                _nonempty(target, path="component_map.target"),
                _nonempty(source, path="component_map.source"),
            )
            for target, source in self.component_map
        )
        if not pairs:
            raise ValueError("Persistence component_map must not be empty.")
        if len({target for target, _ in pairs}) != len(pairs):
            raise ValueError("Persistence component_map contains duplicate target components.")
        if len({source for _, source in pairs}) != len(pairs):
            raise ValueError("Persistence component_map must be one-to-one; duplicate sources are forbidden.")
        object.__setattr__(self, "component_map", tuple(sorted(pairs)))
        lag = self.maximum_history_lag_tick
        if lag is not None and (isinstance(lag, bool) or not isinstance(lag, int) or lag < 0):
            raise ValueError("maximum_history_lag_tick must be a non-negative integer or null.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_binding_id": self.target_binding_id,
            "source_history_binding_id": self.source_history_binding_id,
            "component_map": {target: source for target, source in self.component_map},
            "time_operator": self.time_operator,
            "maximum_history_lag_tick": self.maximum_history_lag_tick,
        }


@dataclass(frozen=True)
class PersistenceBaselineSpec:
    baseline_id: str
    bindings: tuple[PersistenceBindingMap, ...]
    kind: Literal["last_valid_history_hold"] = "last_valid_history_hold"
    missing_source: Literal["mark_prediction_invalid"] = "mark_prediction_invalid"
    schema: str = BASELINE_SPEC_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != BASELINE_SPEC_SCHEMA:
            raise ValueError(f"Unsupported baseline schema {self.schema!r}.")
        if self.kind != "last_valid_history_hold":
            raise ValueError(f"Unsupported persistence baseline kind {self.kind!r}.")
        if self.missing_source != "mark_prediction_invalid":
            raise ValueError("Persistence missing_source must be mark_prediction_invalid.")
        object.__setattr__(self, "baseline_id", _nonempty(self.baseline_id, path="baseline_id"))
        bindings = tuple(sorted(self.bindings, key=lambda item: item.target_binding_id))
        ids = [item.target_binding_id for item in bindings]
        if not bindings or len(set(ids)) != len(ids):
            raise ValueError("PersistenceBaselineSpec requires unique target binding maps.")
        object.__setattr__(self, "bindings", bindings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "baseline_id": self.baseline_id,
            "kind": self.kind,
            "bindings": {item.target_binding_id: item.to_dict() for item in self.bindings},
            "missing_source": self.missing_source,
        }

    def sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_dict()).encode("utf-8")).hexdigest()


def _require_same_cohort(
    left: WindowCohortManifest,
    right: WindowCohortManifest,
    *,
    left_name: str,
    right_name: str,
) -> None:
    if left.task_ref != right.task_ref:
        raise ValueError(f"{left_name} and {right_name} task contract refs do not match.")
    if left.sha256() != right.sha256():
        raise ValueError(f"{left_name} and {right_name} cohort manifest SHA values do not match.")
    if left.ordered_key_sha256 != right.ordered_key_sha256:
        raise ValueError(f"{left_name} and {right_name} ordered cohort identities do not match.")


def validate_persistence_baseline(
    spec: PersistenceBaselineSpec,
    target_layout: TargetLayoutBundle,
    history: HistoryBundle,
) -> None:
    """Validate all declarative baseline mappings without inspecting truth."""

    if target_layout.task_ref != history.task_ref:
        raise ValueError("Persistence target layout and history use different task contracts.")
    _require_same_cohort(target_layout.cohort, history.cohort, left_name="target layout", right_name="history")
    mapping_ids = {item.target_binding_id for item in spec.bindings}
    target_ids = {item.binding_id for item in target_layout.bindings}
    if mapping_ids != target_ids:
        raise ValueError(
            "Persistence target binding maps must exactly cover the target layout: "
            f"mapped={sorted(mapping_ids)!r}, target={sorted(target_ids)!r}."
        )
    for mapping in spec.bindings:
        target = target_layout.binding(mapping.target_binding_id)
        try:
            source = history.binding(mapping.source_history_binding_id)
        except KeyError as exc:
            raise ValueError(
                f"Persistence source history binding {mapping.source_history_binding_id!r} is not declared."
            ) from exc
        if target.native_unit != source.native_unit:
            raise ValueError(
                f"Persistence unit mismatch for {target.binding_id!r}: "
                f"target={target.native_unit!r}, history={source.native_unit!r}."
            )
        if target.semantic_transform_sha256 != source.semantic_transform_sha256:
            raise ValueError(f"Persistence semantic transform mismatch for {target.binding_id!r}.")
        target_components = set(_logical_component_ids(target.component_ids))
        source_components = set(_logical_component_ids(source.component_ids))
        mapped_targets = {target_id for target_id, _ in mapping.component_map}
        mapped_sources = {source_id for _, source_id in mapping.component_map}
        if mapped_targets != target_components:
            raise ValueError(
                f"Persistence component map for {target.binding_id!r} must exactly cover target components: "
                f"mapped={sorted(mapped_targets)!r}, target={sorted(target_components)!r}."
            )
        if not mapped_sources.issubset(source_components):
            raise ValueError(
                f"Persistence component map for {target.binding_id!r} references unknown history components: "
                f"{sorted(mapped_sources.difference(source_components))!r}."
            )


def build_persistence_bundle(
    spec: PersistenceBaselineSpec,
    target_layout: TargetLayoutBundle,
    history: HistoryBundle,
    *,
    bundle_id: str | None = None,
) -> PredictionBundle:
    """
    Construct last-valid-history hold predictions without future truth input.

    Validate declared target-to-history routes, then find the last usable historical element per
    requested component/window and hold it over the target grid. Propagate unavailable history into
    prediction validity. The target layout supplies generation geometry, but no future truth is an
    operand.
    """

    validate_persistence_baseline(spec, target_layout, history)
    predictions: list[PredictionBinding] = []
    # Construct predictions from the history bundle and target layout only, with no target truth operand.
    for mapping in spec.bindings:
        target = target_layout.binding(mapping.target_binding_id)
        source = history.binding(mapping.source_history_binding_id)
        target_shape = target.generation_mask.shape
        values = np.full(target_shape, np.nan, dtype=np.float64)
        valid = np.zeros(target_shape, dtype=bool)
        source_times = _time_rows(source.relative_time_ticks, source.num_windows)
        target_component_ids = _logical_component_ids(target.component_ids)
        source_component_ids = _logical_component_ids(source.component_ids)
        target_index = {component: index for index, component in enumerate(target_component_ids)}
        source_index = {component: index for index, component in enumerate(source_component_ids)}
        for target_component, source_component in mapping.component_map:
            target_component_index = target_index[target_component]
            source_component_index = source_index[source_component]
            source_values = _component_view(source.values, source_component_index)
            source_valid = _component_view(source.valid_mask, source_component_index)
            target_values = _component_view(values, target_component_index)
            target_valid = _component_view(valid, target_component_index)
            target_generation = _component_view(target.generation_mask, target_component_index)
            # Select the latest valid timestamp independently for each component and window.
            for window_index in range(source.num_windows):
                valid_indices = np.flatnonzero(source_valid[window_index])
                if valid_indices.size == 0:
                    continue
                ticks = source_times[window_index, valid_indices]
                latest_index = int(valid_indices[int(np.argmax(ticks))])
                latest_tick = int(source_times[window_index, latest_index])
                lag = -latest_tick
                if mapping.maximum_history_lag_tick is not None and lag > mapping.maximum_history_lag_tick:
                    continue
                generated = target_generation[window_index]
                target_values[window_index, generated] = source_values[window_index, latest_index]
                target_valid[window_index, generated] = True
        predictions.append(
            PredictionBinding(
                binding_id=target.binding_id,
                canonical_signal=target.canonical_signal,
                native_unit=target.native_unit,
                component_ids=target.component_ids,
                relative_time_ticks=target.relative_time_ticks,
                point_prediction=values,
                prediction_valid_mask=valid,
                generation_mask=target.generation_mask,
                quality_mask=target.quality_mask,
                applicability_mask=target.applicability_mask,
                semantic_transform_sha256=target.semantic_transform_sha256,
            )
        )
    return PredictionBundle(
        bundle_id=bundle_id or spec.baseline_id,
        task_ref=target_layout.task_ref,
        cohort=target_layout.cohort,
        policy_id=target_layout.policy_id,
        policy_axes=target_layout.policy_axes,
        producer=PredictionProducer(kind="deterministic_baseline", producer_id=spec.baseline_id),
        bindings=tuple(predictions),
    )


@dataclass(frozen=True)
class MetricRow:
    evaluator_kind: str
    system_id: str
    binding_id: str
    canonical_signal: str
    component_id: str
    native_unit: str
    control_semantics: ControlSemantics
    metric_id: str
    formula_version: str
    aggregation_id: str
    shots: int
    windows: int
    generated_points: int
    target_points: int
    scored_points: int
    excluded_counts: tuple[tuple[str, int], ...]
    value: float | None
    spread: float | None
    applicability_status: Literal["applicable", "not_applicable", "invalid"]
    applicability_reason: str
    cohort_manifest_sha256: str
    common_mask_sha256: str
    stratum_id: str = "all"
    phase_id: str = "all"
    window_identity: tuple[int, int] | None = None
    shot_id: int | None = None
    denominator_ref: str | None = None

    def __post_init__(self) -> None:
        if self.value is not None and not math.isfinite(float(self.value)):
            raise ValueError("Metric row value must be finite or null.")
        if self.spread is not None and not math.isfinite(float(self.spread)):
            raise ValueError("Metric row spread must be finite or null.")
        if self.applicability_status == "applicable" and self.value is None:
            raise ValueError("Applicable metric rows require a finite value.")
        if self.applicability_status != "applicable" and self.value is not None:
            raise ValueError("Non-applicable/invalid metric rows must use a null value.")
        if min(self.shots, self.windows, self.generated_points, self.target_points, self.scored_points) < 0:
            raise ValueError("Metric row counts must be non-negative.")
        if self.scored_points > self.target_points or self.target_points > self.generated_points:
            raise ValueError("Metric row coverage counts must satisfy scored <= target <= generated.")
        object.__setattr__(self, "cohort_manifest_sha256", _sha256(self.cohort_manifest_sha256, path="cohort_manifest_sha256"))
        object.__setattr__(self, "common_mask_sha256", _sha256(self.common_mask_sha256, path="common_mask_sha256"))
        exclusions = tuple(sorted((_nonempty(key, path="excluded_reason"), int(count)) for key, count in self.excluded_counts))
        if any(count < 0 for _, count in exclusions):
            raise ValueError("Metric exclusion counts must be non-negative.")
        object.__setattr__(self, "excluded_counts", exclusions)

    @property
    def coverage_fraction(self) -> float | None:
        return None if self.target_points == 0 else self.scored_points / self.target_points

    def to_dict(self) -> dict[str, Any]:
        applicability: dict[str, Any] = {
            "status": self.applicability_status,
            "reason_code": self.applicability_reason,
        }
        result: dict[str, Any] = {
            "evaluator_kind": self.evaluator_kind,
            "system_id": self.system_id,
            "binding_id": self.binding_id,
            "canonical_signal": self.canonical_signal,
            "component_id": self.component_id,
            "native_unit": self.native_unit,
            **self.control_semantics.to_dict(),
            "stratum_id": self.stratum_id,
            "phase_id": self.phase_id,
            "metric_id": self.metric_id,
            "formula_version": self.formula_version,
            "denominator_ref": self.denominator_ref,
            "aggregation_id": self.aggregation_id,
            "shots": self.shots,
            "windows": self.windows,
            "generated_points": self.generated_points,
            "target_points": self.target_points,
            "scored_points": self.scored_points,
            "coverage_fraction": self.coverage_fraction,
            "excluded_counts": dict(self.excluded_counts),
            "value": self.value,
            "spread": self.spread,
            "applicability": applicability,
            "cohort_manifest_sha256": self.cohort_manifest_sha256,
            "common_mask_sha256": self.common_mask_sha256,
        }
        if self.window_identity is not None:
            result["window_identity"] = {
                "shot_id": self.window_identity[0],
                "t_cut_tick": self.window_identity[1],
            }
        if self.shot_id is not None:
            result["shot_id"] = self.shot_id
        return result


@dataclass(frozen=True)
class NativeEvaluationResult:
    result_id: str
    created_utc: str
    task_ref: TaskContractRef
    cohort_manifest_sha256: str
    cohort_ordered_key_sha256: str
    truth_sha256: str
    prediction_bundle_sha256: str
    prediction_bundle_id: str
    policy_id: str
    policy_axes: PolicyAxesRef
    coverage_ladder: Mapping[str, Any]
    claims: Mapping[str, Any]
    metric_rows: tuple[MetricRow, ...]
    schema: str = EVALUATION_RESULT_SCHEMA

    def rows(
        self,
        *,
        binding_id: str | None = None,
        component_id: str | None = None,
        metric_id: str | None = None,
        aggregation_id: str | None = None,
    ) -> tuple[MetricRow, ...]:
        return tuple(
            row
            for row in self.metric_rows
            if (binding_id is None or row.binding_id == binding_id)
            and (component_id is None or row.component_id == component_id)
            and (metric_id is None or row.metric_id == metric_id)
            and (aggregation_id is None or row.aggregation_id == aggregation_id)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "result_id": self.result_id,
            "created_utc": self.created_utc,
            "task_ref": self.task_ref.to_dict(),
            "evaluation_profile_ref": None,
            "cohort_ref": {
                "manifest_sha256": self.cohort_manifest_sha256,
                "ordered_key_sha256": self.cohort_ordered_key_sha256,
            },
            "prediction_bundle_refs": [
                {"bundle_id": self.prediction_bundle_id, "sha256": self.prediction_bundle_sha256}
            ],
            "semantic_truth_ref": {"sha256": self.truth_sha256},
            "policy_ref": {"policy_id": self.policy_id, "structured_axes": self.policy_axes.to_dict()},
            "coverage_ladder": self.coverage_ladder,
            "applicability": {"status": "applicable", "reason_code": "contract_valid"},
            "claims": self.claims,
            "metric_registry": {
                "native_mae/v1": {"formula": "sum(mask*abs(prediction-truth))/sum(mask)"},
                "native_rmse/v1": {"formula": "sqrt(sum(mask*(prediction-truth)^2)/sum(mask))"},
            },
            "metric_rows": [row.to_dict() for row in self.metric_rows],
            "alignment_audits": {
                "task_contract_match": True,
                "cohort_manifest_match": True,
                "ordered_window_identity_match": True,
                "binding_unit_component_time_mask_match": True,
            },
            "provenance": {"implementation": "native_evaluator/v1"},
        }

    def sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_dict()).encode("utf-8")).hexdigest()


def _assert_prediction_truth_alignment(prediction: PredictionBundle, truth: SemanticTruthBundle) -> None:
    if prediction.task_ref != truth.task_ref:
        raise ValueError("Prediction and truth task contract refs do not match.")
    _require_same_cohort(prediction.cohort, truth.cohort, left_name="prediction", right_name="truth")
    if prediction.policy_id != truth.policy_id or prediction.policy_axes != truth.policy_axes:
        raise ValueError("Prediction and truth policy ID/structured axes do not match.")
    prediction_ids = {item.binding_id for item in prediction.bindings}
    truth_ids = {item.binding_id for item in truth.bindings}
    if prediction_ids != truth_ids:
        raise ValueError(
            "Prediction bindings must exactly equal canonical truth bindings: "
            f"prediction={sorted(prediction_ids)!r}, truth={sorted(truth_ids)!r}."
        )
    for predicted in prediction.bindings:
        canonical = truth.binding(predicted.binding_id)
        if predicted.canonical_signal != canonical.canonical_signal:
            raise ValueError(f"Canonical signal mismatch for binding {predicted.binding_id!r}.")
        if predicted.native_unit != canonical.native_unit:
            raise ValueError(f"Native unit mismatch for binding {predicted.binding_id!r}.")
        if predicted.value_space != canonical.value_space:
            raise ValueError(f"Value-space mismatch for binding {predicted.binding_id!r}.")
        if predicted.component_ids != canonical.component_ids:
            raise ValueError(f"Component identity/order mismatch for binding {predicted.binding_id!r}.")
        if predicted.semantic_transform_sha256 != canonical.semantic_transform_sha256:
            raise ValueError(f"Semantic transform mismatch for binding {predicted.binding_id!r}.")
        if predicted.point_prediction.shape != canonical.values.shape:
            raise ValueError(f"Prediction/truth shape mismatch for binding {predicted.binding_id!r}.")
        if not np.array_equal(predicted.relative_time_ticks, canonical.relative_time_ticks):
            raise ValueError(f"Relative time grid mismatch for binding {predicted.binding_id!r}.")
        for name, predicted_mask, canonical_mask in (
            ("generation", predicted.generation_mask, canonical.generation_mask),
            ("quality", predicted.quality_mask, canonical.quality_mask),
            ("applicability", predicted.applicability_mask, canonical.applicability_mask),
        ):
            if not np.array_equal(predicted_mask, canonical_mask):
                raise ValueError(f"{name} mask witness mismatch for binding {predicted.binding_id!r}.")


def _exclusion_counts(binding: SemanticTruthBinding, predicted: PredictionBinding, selector: np.ndarray) -> dict[str, int]:
    # Count exclusions in policy-to-prediction order so a missing point is not double counted.
    generation = binding.generation_mask & selector
    applicability_excluded = generation & ~binding.applicability_mask
    after_applicability = generation & binding.applicability_mask
    observed_excluded = after_applicability & ~binding.observed_mask
    after_observed = after_applicability & binding.observed_mask
    quality_excluded = after_observed & ~binding.quality_mask
    after_quality = after_observed & binding.quality_mask
    supervision_excluded = after_quality & ~binding.supervision_mask
    after_supervision = after_quality & binding.supervision_mask
    truth_nonfinite = after_supervision & ~np.isfinite(binding.values)
    target = after_supervision & np.isfinite(binding.values)
    prediction_invalid = target & ~(predicted.prediction_valid_mask & np.isfinite(predicted.point_prediction))
    return {
        "applicability": int(np.count_nonzero(applicability_excluded)),
        "supervision": int(np.count_nonzero(supervision_excluded)),
        "observed": int(np.count_nonzero(observed_excluded)),
        "quality": int(np.count_nonzero(quality_excluded)),
        "truth_nonfinite": int(np.count_nonzero(truth_nonfinite)),
        "prediction_invalid": int(np.count_nonzero(prediction_invalid)),
    }


def _metric_value(metric_id: str, error: np.ndarray) -> float:
    if metric_id == "native_mae/v1":
        return float(np.mean(np.abs(error), dtype=np.float64))
    if metric_id == "native_rmse/v1":
        return float(np.sqrt(np.mean(np.square(error, dtype=np.float64), dtype=np.float64)))
    raise ValueError(f"Unsupported native metric {metric_id!r}.")


def _make_row(
    *,
    prediction: PredictionBundle,
    truth: SemanticTruthBundle,
    binding: SemanticTruthBinding,
    component_id: str,
    metric_id: str,
    aggregation_id: str,
    selector: np.ndarray,
    metric_values: Sequence[float] | None = None,
    direct_error: np.ndarray | None = None,
    spread: float | None = None,
    window_identity: tuple[int, int] | None = None,
    shot_id: int | None = None,
) -> MetricRow:
    """
    Compute a native metric row for a selected component and population using paired usable errors
    only. Report the generation, truth and prediction coverage separately from the scored count so
    a model with missing predictions cannot appear to have evaluated the whole cohort.
    """
    predicted = prediction.binding(binding.binding_id)
    # Separate generated requests, assessable truth, and valid predictions when reporting coverage.
    target_mask = binding.target_mask & selector
    score_mask = target_mask & predicted.prediction_valid_mask & np.isfinite(predicted.point_prediction)
    generated_points = int(np.count_nonzero(binding.generation_mask & selector))
    target_points = int(np.count_nonzero(target_mask))
    scored_points = int(np.count_nonzero(score_mask))
    if metric_values is not None:
        value = float(np.mean(np.asarray(metric_values, dtype=np.float64))) if metric_values else None
    elif direct_error is not None and scored_points:
        value = _metric_value(metric_id, direct_error[score_mask])
    else:
        value = None
    applicable = value is not None
    entries = truth.cohort.entries
    window_selected = np.any(score_mask.reshape(score_mask.shape[0], -1), axis=1)
    selected_shots = {entries[index].shot_id for index in np.flatnonzero(window_selected)}
    return MetricRow(
        evaluator_kind="native_action_imitation",
        system_id=prediction.producer.producer_id,
        binding_id=binding.binding_id,
        canonical_signal=binding.canonical_signal,
        component_id=component_id,
        native_unit=binding.native_unit,
        control_semantics=binding.control_semantics,
        metric_id=metric_id,
        formula_version="v1",
        aggregation_id=aggregation_id,
        shots=len(selected_shots),
        windows=int(np.count_nonzero(window_selected)),
        generated_points=generated_points,
        target_points=target_points,
        scored_points=scored_points,
        excluded_counts=tuple(_exclusion_counts(binding, predicted, selector).items()),
        value=value,
        spread=spread,
        applicability_status="applicable" if applicable else "not_applicable",
        applicability_reason="contract_valid" if applicable else "no_valid_points",
        cohort_manifest_sha256=truth.cohort.sha256(),
        common_mask_sha256=_array_sha256(score_mask),
        window_identity=window_identity,
        shot_id=shot_id,
    )


def aggregate_native_component_rows(rows: Sequence[MetricRow]) -> float | None:
    """Return a native macro mean, rejecting every cross-binding raw aggregate."""

    items = tuple(rows)
    if not items:
        return None
    binding_ids = {row.binding_id for row in items}
    if len(binding_ids) != 1:
        raise ValueError(
            "Native-unit component metrics cannot be aggregated across bindings; "
            "use an explicitly defined dimensionless metric and weight contract instead."
        )
    units = {row.native_unit for row in items}
    metrics = {row.metric_id for row in items}
    systems = {row.system_id for row in items}
    cohorts = {row.cohort_manifest_sha256 for row in items}
    signals = {row.canonical_signal for row in items}
    semantics = {row.control_semantics for row in items}
    aggregations = {row.aggregation_id for row in items}
    component_ids = [row.component_id for row in items]
    if len(units) != 1 or len(metrics) != 1 or len(systems) != 1 or len(cohorts) != 1:
        raise ValueError("Native component rows differ in unit, metric, system or cohort.")
    if len(signals) != 1 or len(semantics) != 1:
        raise ValueError("Native component rows differ in signal identity or control semantics.")
    if aggregations != {"cohort_component_equal_shot/v1"}:
        raise ValueError("Native macro aggregation accepts only cohort_component_equal_shot/v1 rows.")
    if len(set(component_ids)) != len(component_ids) or "__binding_macro__" in component_ids:
        raise ValueError("Native macro aggregation requires unique, non-macro component rows.")
    values = [float(row.value) for row in items if row.applicability_status == "applicable" and row.value is not None]
    return None if not values else float(np.mean(np.asarray(values, dtype=np.float64)))


def _component_metric_rows(
    prediction: PredictionBundle,
    truth: SemanticTruthBundle,
    binding: SemanticTruthBinding,
    component_id: str,
    component_index: int,
    metric_id: str,
) -> list[MetricRow]:
    """
    Form component metrics on individual windows, summarize within each shot, then aggregate shots
    equally. This preserves shot-level weighting rather than allowing dense-window shots to
    dominate by sample count.
    """
    predicted = prediction.binding(binding.binding_id)
    binding_selector = np.zeros(binding.values.shape, dtype=bool)
    _component_view(binding_selector, component_index)[:] = True
    error = predicted.point_prediction - binding.values
    target_mask = binding.target_mask & binding_selector
    score_mask = target_mask & predicted.prediction_valid_mask & np.isfinite(predicted.point_prediction)
    rows: list[MetricRow] = []
    window_values: dict[int, float] = {}
    for window_index, identity in enumerate(truth.cohort.entries):
        selector = np.zeros(binding.values.shape, dtype=bool)
        _component_view(selector, component_index)[window_index, :] = True
        window_score = score_mask & selector
        if np.any(window_score):
            window_values[window_index] = _metric_value(metric_id, error[window_score])
        rows.append(
            _make_row(
                prediction=prediction,
                truth=truth,
                binding=binding,
                component_id=component_id,
                metric_id=metric_id,
                aggregation_id="window_component/v1",
                selector=selector,
                direct_error=error,
                window_identity=(identity.shot_id, identity.t_cut_tick),
            )
        )

    # Aggregate window-level metrics within each shot before producing equal-shot cohort summaries.
    windows_by_shot: dict[int, list[int]] = defaultdict(list)
    for index, identity in enumerate(truth.cohort.entries):
        windows_by_shot[identity.shot_id].append(index)
    shot_values: list[float] = []
    for shot_id in sorted(windows_by_shot):
        indices = windows_by_shot[shot_id]
        selector = np.zeros(binding.values.shape, dtype=bool)
        component = _component_view(selector, component_index)
        component[indices, :] = True
        values = [window_values[index] for index in indices if index in window_values]
        if values:
            shot_values.append(float(np.mean(np.asarray(values, dtype=np.float64))))
        rows.append(
            _make_row(
                prediction=prediction,
                truth=truth,
                binding=binding,
                component_id=component_id,
                metric_id=metric_id,
                aggregation_id="shot_component/v1",
                selector=selector,
                metric_values=values,
                shot_id=shot_id,
            )
        )

    rows.append(
        _make_row(
            prediction=prediction,
            truth=truth,
            binding=binding,
            component_id=component_id,
            metric_id=metric_id,
            aggregation_id="cohort_component_equal_shot/v1",
            selector=binding_selector,
            metric_values=shot_values,
            spread=float(np.std(np.asarray(shot_values, dtype=np.float64), ddof=0)) if shot_values else None,
        )
    )
    rows.append(
        _make_row(
            prediction=prediction,
            truth=truth,
            binding=binding,
            component_id=component_id,
            metric_id=metric_id,
            aggregation_id="cohort_component_micro_point/v1",
            selector=binding_selector,
            direct_error=error,
        )
    )
    return rows


def _macro_row(
    prediction: PredictionBundle,
    truth: SemanticTruthBundle,
    binding: SemanticTruthBinding,
    metric_id: str,
    component_rows: Sequence[MetricRow],
) -> MetricRow:
    equal_shot_rows = tuple(
        row
        for row in component_rows
        if row.metric_id == metric_id and row.aggregation_id == "cohort_component_equal_shot/v1"
    )
    value = aggregate_native_component_rows(equal_shot_rows)
    predicted = prediction.binding(binding.binding_id)
    score_mask = binding.target_mask & predicted.prediction_valid_mask & np.isfinite(predicted.point_prediction)
    window_selected = np.any(score_mask.reshape(score_mask.shape[0], -1), axis=1)
    shots = {truth.cohort.entries[index].shot_id for index in np.flatnonzero(window_selected)}
    exclusions = _exclusion_counts(binding, predicted, np.ones(binding.values.shape, dtype=bool))
    return MetricRow(
        evaluator_kind="native_action_imitation",
        system_id=prediction.producer.producer_id,
        binding_id=binding.binding_id,
        canonical_signal=binding.canonical_signal,
        component_id="__binding_macro__",
        native_unit=binding.native_unit,
        control_semantics=binding.control_semantics,
        metric_id=metric_id,
        formula_version="v1",
        aggregation_id="cohort_binding_macro_component/v1",
        shots=len(shots),
        windows=int(np.count_nonzero(window_selected)),
        generated_points=int(np.count_nonzero(binding.generation_mask)),
        target_points=int(np.count_nonzero(binding.target_mask)),
        scored_points=int(np.count_nonzero(score_mask)),
        excluded_counts=tuple(exclusions.items()),
        value=value,
        spread=None,
        applicability_status="applicable" if value is not None else "not_applicable",
        applicability_reason="contract_valid" if value is not None else "no_valid_points",
        cohort_manifest_sha256=truth.cohort.sha256(),
        common_mask_sha256=_array_sha256(score_mask),
    )


def _coverage_ladder(prediction: PredictionBundle, truth: SemanticTruthBundle) -> dict[str, Any]:
    """
    Track availability from requested generated elements through truth and valid prediction
    support, independently of error magnitude. The output makes exclusions visible by stage.
    """
    shot_count = len({item.shot_id for item in truth.cohort.entries})
    exported: dict[str, Any] = {}
    scored: dict[str, Any] = {}
    for binding in truth.bindings:
        predicted = prediction.binding(binding.binding_id)
        components_exported: dict[str, Any] = {}
        components_scored: dict[str, Any] = {}
        for index, component_id in enumerate(_logical_component_ids(binding.component_ids)):
            generated = _component_view(binding.generation_mask, index)
            prediction_valid = _component_view(predicted.prediction_valid_mask, index) & generated
            target = _component_view(binding.target_mask, index)
            score = target & _component_view(predicted.prediction_valid_mask, index) & np.isfinite(
                _component_view(predicted.point_prediction, index)
            )
            components_exported[component_id] = {
                "generated_elements": int(np.count_nonzero(generated)),
                "prediction_valid_elements": int(np.count_nonzero(prediction_valid)),
                "windows": int(np.count_nonzero(np.any(prediction_valid, axis=1))),
            }
            components_scored[component_id] = {
                "target_elements": int(np.count_nonzero(target)),
                "scored_elements": int(np.count_nonzero(score)),
                "windows": int(np.count_nonzero(np.any(score, axis=1))),
                "coverage_fraction": (
                    None if not np.any(target) else float(np.count_nonzero(score) / np.count_nonzero(target))
                ),
            }
        exported[binding.binding_id] = components_exported
        scored[binding.binding_id] = components_scored
    base = {"status": "produced", "shots": shot_count, "windows": truth.cohort.accepted_windows}
    return {
        "L0_split_authority": {"status": "referenced", "split": truth.cohort.split},
        "L1_candidate_structural": {
            "status": "produced",
            "windows": truth.cohort.candidates_considered,
        },
        "L2_materialized_accepted": dict(base),
        "L3_inference_processed": dict(base),
        "L4_prediction_exported": {**base, "bindings": exported},
        "L5_metric_scored": {**base, "bindings": scored},
        "L6_proxy_or_variant_scored": {"status": "not_produced"},
    }


def _claims(truth: SemanticTruthBundle) -> dict[str, Any]:
    return {
        "evaluation_mode": "offline_observational",
        "action_metric_is_behavior_imitation": True,
        "goal_semantics_by_binding": dict(truth.goal_semantics_by_binding),
        "control_semantics_by_binding": {
            binding.binding_id: binding.control_semantics.to_dict() for binding in truth.bindings
        },
        "causal_effect_estimate": False,
        "counterfactual_reachability_validated": False,
        "closed_loop_validated": False,
        "hardware_safety_validated": False,
        "deployment_applicable": False,
        "empirical_ranges_are_hardware_limits": False,
        "frozen_forward_is_plant_simulator": False,
    }


def evaluate_native_actions(
    prediction: PredictionBundle,
    truth: SemanticTruthBundle,
    *,
    result_id: str,
    created_utc: str | None = None,
) -> NativeEvaluationResult:
    """
    Evaluate generic native MAE/RMSE without task/signal/shape hardcodes.

    Require prediction/truth alignment by exact task, ordered cohort, binding ID, native unit,
    component and timing metadata. Compute component-level native MAE/RMSE on allowed paired
    elements and produce the declared macro/coverage summaries. Different bindings with different
    native units are not combined into one raw score. Return an in-memory NativeEvaluationResult
    rather than writing files.
    """

    # Native action evaluation consumes aligned semantic values, not normalized model-space errors.
    _assert_prediction_truth_alignment(prediction, truth)
    # 1) Compute rows in the canonical binding/component namespace, not model adapter order.
    rows: list[MetricRow] = []
    for binding in truth.bindings:
        binding_rows: list[MetricRow] = []
        for component_index, component_id in enumerate(_logical_component_ids(binding.component_ids)):
            for metric_id in ("native_mae/v1", "native_rmse/v1"):
                binding_rows.extend(
                    _component_metric_rows(
                        prediction,
                        truth,
                        binding,
                        component_id,
                        component_index,
                        metric_id,
                    )
                )
        rows.extend(binding_rows)
        rows.extend(
            _macro_row(prediction, truth, binding, metric_id, binding_rows)
            for metric_id in ("native_mae/v1", "native_rmse/v1")
        )
    # 2) Assemble the evaluator result with task, cohort, producer and coverage provenance.
    timestamp = created_utc or datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return NativeEvaluationResult(
        result_id=_nonempty(result_id, path="result_id"),
        created_utc=_nonempty(timestamp, path="created_utc"),
        task_ref=truth.task_ref,
        cohort_manifest_sha256=truth.cohort.sha256(),
        cohort_ordered_key_sha256=truth.cohort.ordered_key_sha256,
        truth_sha256=truth.sha256(),
        prediction_bundle_sha256=prediction.sha256(),
        prediction_bundle_id=prediction.bundle_id,
        policy_id=truth.policy_id,
        policy_axes=truth.policy_axes,
        coverage_ladder=_coverage_ladder(prediction, truth),
        claims=_claims(truth),
        metric_rows=tuple(rows),
    )


# A definition-level guard: future truth cannot be injected into the baseline
# builder by keyword under a misleading API revision.
if "truth" in inspect.signature(build_persistence_bundle).parameters:  # pragma: no cover
    raise RuntimeError("Persistence builder API must not accept future truth.")


__all__ = [
    "BASELINE_SPEC_SCHEMA",
    "EVALUATION_RESULT_SCHEMA",
    "HISTORY_BUNDLE_SCHEMA",
    "SEMANTIC_TRUTH_BUNDLE_SCHEMA",
    "TARGET_LAYOUT_SCHEMA",
    "ControlSemantics",
    "HistoryBinding",
    "HistoryBundle",
    "MetricRow",
    "NativeEvaluationResult",
    "PersistenceBaselineSpec",
    "PersistenceBindingMap",
    "SemanticTruthBinding",
    "SemanticTruthBundle",
    "TargetBindingLayout",
    "TargetLayoutBundle",
    "aggregate_native_component_rows",
    "build_persistence_bundle",
    "evaluate_native_actions",
    "validate_persistence_baseline",
]
