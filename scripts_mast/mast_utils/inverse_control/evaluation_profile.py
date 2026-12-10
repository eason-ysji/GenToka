"""Strict, model-independent evaluation profile and metric primitives.

This module owns definition-level evaluation semantics.  It deliberately has
no dependency on a model, checkpoint, trainer, or Task-5 instance.  All array
inputs are already in canonical native value space and are identified by
binding/component/unit/time metadata rather than positional conventions.

The public loaders are fail closed: every mapping level has an explicit field
set, every external authority carries a SHA256, and normalization denominators
can never be inferred from the comparison cohort.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .evaluation_artifacts import (
    PredictionBinding,
    PredictionBundle,
    PredictionProducer,
    TaskContractRef,
    WindowCohortManifest,
)
from .native_evaluator import SemanticTruthBundle, TargetLayoutBundle


EVALUATION_PROFILE_SCHEMA = "gentoka.inverse_control.evaluation_profile/v1"
FIXED_SCALE_ARTIFACT_SCHEMA = "gentoka.inverse_control.fixed_scale_artifact/v1"
EMPIRICAL_RANGE_ARTIFACT_SCHEMA = "gentoka.inverse_control.empirical_range_artifact/v1"
TRAIN_MEAN_ARTIFACT_SCHEMA = "gentoka.inverse_control.train_mean_artifact/v1"

_MASK_FACTORS = (
    "generation",
    "supervision",
    "observed",
    "quality",
    "applicability",
    "prediction_valid",
)
_SHA256_LENGTH = 64


def _nonempty(value: Any, *, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty string.")
    return value.strip()


def _sha256(value: Any, *, path: str) -> str:
    item = _nonempty(value, path=path).lower()
    if len(item) != _SHA256_LENGTH or any(char not in "0123456789abcdef" for char in item):
        raise ValueError(f"{path} must be a lowercase SHA256 hex digest.")
    return item


def _mapping(value: Any, *, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping, got {type(value).__name__}.")
    return value


def _sequence(value: Any, *, path: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{path} must be a sequence.")
    return value


def _strict_fields(
    data: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str] = frozenset(),
    path: str,
) -> None:
    missing = sorted(required.difference(data))
    unknown = sorted(set(data).difference(required | optional))
    if missing or unknown:
        raise ValueError(f"{path} fields mismatch: missing={missing!r}, unknown={unknown!r}.")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    descriptor = _canonical_json({"dtype": array.dtype.str, "shape": list(array.shape)}).encode("utf-8")
    return hashlib.sha256(descriptor + b"\0" + memoryview(array).cast("B")).hexdigest()


def _task_ref_from_dict(value: Any, *, path: str) -> TaskContractRef:
    data = _mapping(value, path=path)
    _strict_fields(
        data,
        required={"task_id", "revision", "contract_sha256"},
        path=path,
    )
    return TaskContractRef(
        task_id=data["task_id"],
        revision=data["revision"],
        contract_sha256=data["contract_sha256"],
    )


@dataclass(frozen=True)
class EvaluationMetricSpec:
    metric_id: str
    formula_version: str
    denominator_ref: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "metric_id", _nonempty(self.metric_id, path="metric.metric_id"))
        object.__setattr__(
            self,
            "formula_version",
            _nonempty(self.formula_version, path="metric.formula_version"),
        )
        if self.denominator_ref is not None:
            object.__setattr__(
                self,
                "denominator_ref",
                _nonempty(self.denominator_ref, path="metric.denominator_ref"),
            )

    @classmethod
    def from_dict(cls, value: Any, *, path: str) -> "EvaluationMetricSpec":
        data = _mapping(value, path=path)
        _strict_fields(
            data,
            required={"metric_id", "formula_version"},
            optional={"denominator_ref"},
            path=path,
        )
        return cls(
            metric_id=data["metric_id"],
            formula_version=data["formula_version"],
            denominator_ref=data.get("denominator_ref"),
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "metric_id": self.metric_id,
            "formula_version": self.formula_version,
        }
        if self.denominator_ref is not None:
            result["denominator_ref"] = self.denominator_ref
        return result


@dataclass(frozen=True)
class EvaluationAggregationSpec:
    aggregation_id: str
    weighting: Literal["micro_point", "equal_window", "equal_shot", "macro_component"]
    primary: bool

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "aggregation_id",
            _nonempty(self.aggregation_id, path="aggregation.aggregation_id"),
        )
        if self.weighting not in ("micro_point", "equal_window", "equal_shot", "macro_component"):
            raise ValueError(f"Unsupported aggregation weighting {self.weighting!r}.")
        if not isinstance(self.primary, bool):
            raise TypeError("aggregation.primary must be boolean.")

    @classmethod
    def from_dict(cls, value: Any, *, path: str) -> "EvaluationAggregationSpec":
        data = _mapping(value, path=path)
        _strict_fields(data, required={"aggregation_id", "weighting", "primary"}, path=path)
        return cls(
            aggregation_id=data["aggregation_id"],
            weighting=data["weighting"],
            primary=data["primary"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "aggregation_id": self.aggregation_id,
            "weighting": self.weighting,
            "primary": self.primary,
        }


@dataclass(frozen=True)
class MetricMaskSpec:
    mask_id: str
    factors: tuple[str, ...]
    require_finite_truth: bool = True
    require_finite_prediction: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "mask_id", _nonempty(self.mask_id, path="mask.mask_id"))
        factors = tuple(_nonempty(item, path="mask.factors") for item in self.factors)
        if len(set(factors)) != len(factors):
            raise ValueError("mask.factors must not contain duplicates.")
        if set(factors) != set(_MASK_FACTORS):
            raise ValueError(
                "mask.factors must explicitly contain exactly generation, supervision, observed, "
                "quality, applicability and prediction_valid."
            )
        # Canonical order makes list reordering hash-stable without weakening semantics.
        object.__setattr__(self, "factors", _MASK_FACTORS)
        if not isinstance(self.require_finite_truth, bool) or not isinstance(
            self.require_finite_prediction, bool
        ):
            raise TypeError("mask finite-value requirements must be boolean.")
        if not self.require_finite_truth or not self.require_finite_prediction:
            raise ValueError("v1 native metrics require finite truth and finite prediction.")

    @classmethod
    def from_dict(cls, value: Any, *, path: str = "mask") -> "MetricMaskSpec":
        data = _mapping(value, path=path)
        _strict_fields(
            data,
            required={"mask_id", "factors", "require_finite_truth", "require_finite_prediction"},
            path=path,
        )
        return cls(
            mask_id=data["mask_id"],
            factors=tuple(_sequence(data["factors"], path=f"{path}.factors")),
            require_finite_truth=data["require_finite_truth"],
            require_finite_prediction=data["require_finite_prediction"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mask_id": self.mask_id,
            "factors": list(self.factors),
            "require_finite_truth": self.require_finite_truth,
            "require_finite_prediction": self.require_finite_prediction,
        }


@dataclass(frozen=True)
class DenominatorReference:
    ref_id: str
    kind: Literal["train_std", "empirical_q01_q99"]
    artifact_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "ref_id", _nonempty(self.ref_id, path="denominator_ref.ref_id"))
        if self.kind not in ("train_std", "empirical_q01_q99"):
            raise ValueError(f"Unsupported denominator reference kind {self.kind!r}.")
        object.__setattr__(
            self,
            "artifact_sha256",
            _sha256(self.artifact_sha256, path="denominator_ref.artifact_sha256"),
        )

    @classmethod
    def from_dict(cls, value: Any, *, path: str) -> "DenominatorReference":
        data = _mapping(value, path=path)
        _strict_fields(data, required={"ref_id", "kind", "artifact_sha256"}, path=path)
        return cls(ref_id=data["ref_id"], kind=data["kind"], artifact_sha256=data["artifact_sha256"])

    def to_dict(self) -> dict[str, str]:
        return {"ref_id": self.ref_id, "kind": self.kind, "artifact_sha256": self.artifact_sha256}


@dataclass(frozen=True)
class EvaluationDiagnosticSpec:
    diagnostic_id: str
    enabled: bool

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "diagnostic_id",
            _nonempty(self.diagnostic_id, path="diagnostic.diagnostic_id"),
        )
        if not isinstance(self.enabled, bool):
            raise TypeError("diagnostic.enabled must be boolean.")

    @classmethod
    def from_dict(cls, value: Any, *, path: str) -> "EvaluationDiagnosticSpec":
        data = _mapping(value, path=path)
        _strict_fields(data, required={"diagnostic_id", "enabled"}, path=path)
        return cls(diagnostic_id=data["diagnostic_id"], enabled=data["enabled"])

    def to_dict(self) -> dict[str, Any]:
        return {"diagnostic_id": self.diagnostic_id, "enabled": self.enabled}


@dataclass(frozen=True)
class StratumSelector:
    """A frozen selector whose source can only be canonical truth or context."""

    stratum_id: str
    source_kind: Literal["truth", "context"]
    source_binding_id: str
    component_id: str
    feature: Literal["window_mean", "window_max_abs", "last_valid"]
    operator: Literal["lt", "le", "gt", "ge", "between_closed"]
    thresholds: tuple[float, ...]
    native_unit: str
    threshold_authority_sha256: str

    def __post_init__(self) -> None:
        for field in ("stratum_id", "source_binding_id", "component_id", "native_unit"):
            object.__setattr__(self, field, _nonempty(getattr(self, field), path=f"stratum.{field}"))
        if self.source_kind not in ("truth", "context"):
            raise ValueError("stratum.source_kind must be truth or context; prediction is forbidden.")
        if self.feature not in ("window_mean", "window_max_abs", "last_valid"):
            raise ValueError(f"Unsupported stratum feature {self.feature!r}.")
        if self.operator not in ("lt", "le", "gt", "ge", "between_closed"):
            raise ValueError(f"Unsupported stratum operator {self.operator!r}.")
        thresholds = tuple(float(item) for item in self.thresholds)
        expected = 2 if self.operator == "between_closed" else 1
        if len(thresholds) != expected or not all(math.isfinite(item) for item in thresholds):
            raise ValueError(f"stratum.thresholds requires {expected} finite value(s).")
        if self.operator == "between_closed" and thresholds[0] > thresholds[1]:
            raise ValueError("between_closed lower threshold must not exceed upper threshold.")
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(
            self,
            "threshold_authority_sha256",
            _sha256(self.threshold_authority_sha256, path="stratum.threshold_authority_sha256"),
        )

    @classmethod
    def from_dict(cls, value: Any, *, path: str) -> "StratumSelector":
        data = _mapping(value, path=path)
        _strict_fields(
            data,
            required={
                "stratum_id",
                "source_kind",
                "source_binding_id",
                "component_id",
                "feature",
                "operator",
                "thresholds",
                "native_unit",
                "threshold_authority_sha256",
            },
            path=path,
        )
        return cls(
            stratum_id=data["stratum_id"],
            source_kind=data["source_kind"],
            source_binding_id=data["source_binding_id"],
            component_id=data["component_id"],
            feature=data["feature"],
            operator=data["operator"],
            thresholds=tuple(_sequence(data["thresholds"], path=f"{path}.thresholds")),
            native_unit=data["native_unit"],
            threshold_authority_sha256=data["threshold_authority_sha256"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "stratum_id": self.stratum_id,
            "source_kind": self.source_kind,
            "source_binding_id": self.source_binding_id,
            "component_id": self.component_id,
            "feature": self.feature,
            "operator": self.operator,
            "thresholds": list(self.thresholds),
            "native_unit": self.native_unit,
            "threshold_authority_sha256": self.threshold_authority_sha256,
        }


@dataclass(frozen=True)
class EvaluationProfile:
    """
    Frozen metric and aggregation policy, with explicit mask predicates, denominator authority,
    diagnostics and strata. The profile declares how already decoded native tensors are scored; it
    never changes the task's generation policy or invents missing labels.
    """
    profile_id: str
    revision: str
    task_ref: TaskContractRef
    metrics: tuple[EvaluationMetricSpec, ...]
    aggregations: tuple[EvaluationAggregationSpec, ...]
    mask: MetricMaskSpec
    denominator_refs: tuple[DenominatorReference, ...] = ()
    diagnostics: tuple[EvaluationDiagnosticSpec, ...] = ()
    strata: tuple[StratumSelector, ...] = ()
    schema: str = EVALUATION_PROFILE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != EVALUATION_PROFILE_SCHEMA:
            raise ValueError(f"Unsupported evaluation profile schema {self.schema!r}.")
        object.__setattr__(self, "profile_id", _nonempty(self.profile_id, path="profile_id"))
        object.__setattr__(self, "revision", _nonempty(self.revision, path="revision"))
        for field, key in (
            ("metrics", "metric_id"),
            ("aggregations", "aggregation_id"),
            ("denominator_refs", "ref_id"),
            ("diagnostics", "diagnostic_id"),
            ("strata", "stratum_id"),
        ):
            items = tuple(sorted(getattr(self, field), key=lambda item: getattr(item, key)))
            ids = [getattr(item, key) for item in items]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Evaluation profile contains duplicate {field} identifiers.")
            if field in ("metrics", "aggregations") and not items:
                raise ValueError(f"Evaluation profile requires at least one {field} entry.")
            object.__setattr__(self, field, items)
        refs = {item.ref_id: item for item in self.denominator_refs}
        primary_aggregations = [item.aggregation_id for item in self.aggregations if item.primary]
        if len(primary_aggregations) != 1:
            raise ValueError(
                "Evaluation profile must declare exactly one primary aggregation; "
                f"found {primary_aggregations!r}."
            )
        for metric in self.metrics:
            if metric.denominator_ref is not None and metric.denominator_ref not in refs:
                raise ValueError(
                    f"Metric {metric.metric_id!r} references unknown denominator {metric.denominator_ref!r}."
                )
            if metric.metric_id == "nrmse_train_std/v1":
                if metric.denominator_ref is None or refs[metric.denominator_ref].kind != "train_std":
                    raise ValueError("nrmse_train_std/v1 requires a train_std denominator reference.")
            if metric.metric_id == "nrmse_empirical_q01_q99/v1":
                if metric.denominator_ref is None or refs[metric.denominator_ref].kind != "empirical_q01_q99":
                    raise ValueError(
                        "nrmse_empirical_q01_q99/v1 requires an empirical_q01_q99 denominator reference."
                    )

    @classmethod
    def from_dict(cls, value: Any) -> "EvaluationProfile":
        data = _mapping(value, path="evaluation_profile")
        _strict_fields(
            data,
            required={"schema", "profile_id", "revision", "task_ref", "metrics", "aggregations", "mask"},
            optional={"denominator_refs", "diagnostics", "strata"},
            path="evaluation_profile",
        )
        metrics = _sequence(data["metrics"], path="evaluation_profile.metrics")
        aggregations = _sequence(data["aggregations"], path="evaluation_profile.aggregations")
        refs = _sequence(data.get("denominator_refs", ()), path="evaluation_profile.denominator_refs")
        diagnostics = _sequence(data.get("diagnostics", ()), path="evaluation_profile.diagnostics")
        strata = _sequence(data.get("strata", ()), path="evaluation_profile.strata")
        return cls(
            schema=data["schema"],
            profile_id=data["profile_id"],
            revision=data["revision"],
            task_ref=_task_ref_from_dict(data["task_ref"], path="evaluation_profile.task_ref"),
            metrics=tuple(
                EvaluationMetricSpec.from_dict(item, path=f"evaluation_profile.metrics[{index}]")
                for index, item in enumerate(metrics)
            ),
            aggregations=tuple(
                EvaluationAggregationSpec.from_dict(item, path=f"evaluation_profile.aggregations[{index}]")
                for index, item in enumerate(aggregations)
            ),
            mask=MetricMaskSpec.from_dict(data["mask"]),
            denominator_refs=tuple(
                DenominatorReference.from_dict(item, path=f"evaluation_profile.denominator_refs[{index}]")
                for index, item in enumerate(refs)
            ),
            diagnostics=tuple(
                EvaluationDiagnosticSpec.from_dict(item, path=f"evaluation_profile.diagnostics[{index}]")
                for index, item in enumerate(diagnostics)
            ),
            strata=tuple(
                StratumSelector.from_dict(item, path=f"evaluation_profile.strata[{index}]")
                for index, item in enumerate(strata)
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "profile_id": self.profile_id,
            "revision": self.revision,
            "task_ref": self.task_ref.to_dict(),
            "metrics": [item.to_dict() for item in self.metrics],
            "aggregations": [item.to_dict() for item in self.aggregations],
            "mask": self.mask.to_dict(),
            "denominator_refs": [item.to_dict() for item in self.denominator_refs],
            "diagnostics": [item.to_dict() for item in self.diagnostics],
            "strata": [item.to_dict() for item in self.strata],
        }

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def load_evaluation_profile(source: Mapping[str, Any] | str | Path) -> EvaluationProfile:
    """Load a strict JSON/YAML profile or validate an in-memory mapping."""

    if isinstance(source, Mapping):
        payload = source
    else:
        path = Path(source)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            payload = json.loads(text)
        elif path.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise RuntimeError("PyYAML is required to read an evaluation YAML profile.") from exc
            payload = yaml.safe_load(text)
        else:
            raise ValueError("Evaluation profiles must use .json, .yaml or .yml.")
    return EvaluationProfile.from_dict(payload)


@dataclass(frozen=True)
class ResolvedMetricMask:
    mask: np.ndarray
    exclusion_counts: tuple[tuple[str, int], ...]
    raw_failure_counts: tuple[tuple[str, int], ...]
    total_points: int

    def __post_init__(self) -> None:
        mask = np.asarray(self.mask)
        if mask.dtype != np.bool_:
            raise TypeError("ResolvedMetricMask.mask must be boolean.")
        object.__setattr__(self, "mask", np.array(mask, dtype=bool, copy=True))
        if self.total_points != mask.size:
            raise ValueError("ResolvedMetricMask.total_points does not match mask size.")
        exclusions = tuple(self.exclusion_counts)
        if sum(count for _, count in exclusions) + int(np.count_nonzero(mask)) != self.total_points:
            raise ValueError("Exclusive exclusions plus scored points must equal total points.")

    @property
    def scored_points(self) -> int:
        return int(np.count_nonzero(self.mask))

    @property
    def sha256(self) -> str:
        return _array_sha256(self.mask)


def _validated_bool_mask(value: Any, *, shape: tuple[int, ...] | None, path: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.bool_:
        raise TypeError(f"{path} must have boolean dtype.")
    if shape is not None and array.shape != shape:
        raise ValueError(f"{path} shape {array.shape!r} does not equal {shape!r}.")
    return np.array(array, dtype=bool, copy=False)


def resolve_metric_mask(
    *,
    generation_mask: Any,
    supervision_mask: Any,
    observed_mask: Any,
    quality_mask: Any,
    applicability_mask: Any,
    prediction_valid_mask: Any,
    truth_values: Any,
    prediction_values: Any,
    stratum_mask: Any | None = None,
) -> ResolvedMetricMask:
    """
    Resolve the explicit six-factor score-mask intersection.

    ``exclusion_counts`` is an exclusive first-failure partition in the exact
    order named by the contract; it therefore closes arithmetically.
    ``raw_failure_counts`` retains per-factor marginal failures for audit.

    Each supplied Boolean array has exactly the same element shape, and all six predicates must be
    true for scoring, alongside finite truth/prediction and an optional stratum. Keep raw and
    first-failure exclusion counts separately: overlapping failures
    may occur, but the exclusive ledger partitions all elements. Return a resolved mask with its
    coverage evidence.
    """

    # Keep each mask as its own predicate for the evaluation coverage ledger.
    generation = _validated_bool_mask(generation_mask, shape=None, path="generation_mask")
    shape = generation.shape
    factors = (
        ("generation", generation),
        ("supervision", _validated_bool_mask(supervision_mask, shape=shape, path="supervision_mask")),
        ("observed", _validated_bool_mask(observed_mask, shape=shape, path="observed_mask")),
        ("quality", _validated_bool_mask(quality_mask, shape=shape, path="quality_mask")),
        ("applicability", _validated_bool_mask(applicability_mask, shape=shape, path="applicability_mask")),
        (
            "prediction_valid",
            _validated_bool_mask(prediction_valid_mask, shape=shape, path="prediction_valid_mask"),
        ),
    )
    truth = np.asarray(truth_values)
    prediction = np.asarray(prediction_values)
    if truth.shape != shape or prediction.shape != shape:
        raise ValueError("truth_values and prediction_values must exactly match all mask shapes.")
    if not np.issubdtype(truth.dtype, np.number) or not np.issubdtype(prediction.dtype, np.number):
        raise TypeError("truth_values and prediction_values must be numeric.")

    supervision = factors[1][1]
    observed = factors[2][1]
    quality = factors[3][1]
    prediction_valid = factors[5][1]
    if np.any(supervision & ~(generation & observed & quality)):
        raise ValueError("supervision_mask must be a subset of generation & observed & quality.")
    if np.any(prediction_valid & ~generation):
        raise ValueError("prediction_valid_mask must be a subset of generation_mask.")

    predicates: list[tuple[str, np.ndarray]] = list(factors)
    predicates.extend((
        ("truth_finite", np.isfinite(truth)),
        ("prediction_finite", np.isfinite(prediction)),
    ))
    if stratum_mask is not None:
        stratum = np.asarray(stratum_mask)
        if stratum.dtype != np.bool_:
            raise TypeError("stratum_mask must have boolean dtype.")
        if stratum.shape == (shape[0],):
            stratum = stratum.reshape((shape[0],) + (1,) * (len(shape) - 1))
            stratum = np.broadcast_to(stratum, shape)
        elif stratum.shape != shape:
            raise ValueError("stratum_mask must have shape [N] or the exact element-mask shape.")
        predicates.append(("stratum", stratum))

    # Count the raw failing predicates and their exclusive contributions separately.
    remaining = np.ones(shape, dtype=bool)
    exclusive: list[tuple[str, int]] = []
    raw: list[tuple[str, int]] = []
    for name, predicate in predicates:
        raw.append((name, int(np.count_nonzero(~predicate))))
        rejected = remaining & ~predicate
        exclusive.append((name, int(np.count_nonzero(rejected))))
        remaining &= predicate
    return ResolvedMetricMask(
        mask=remaining,
        exclusion_counts=tuple(exclusive),
        raw_failure_counts=tuple(raw),
        total_points=remaining.size,
    )


@dataclass(frozen=True)
class ScalarMetricResult:
    metric_id: str
    value: float | None
    scored_points: int
    applicability_status: Literal["applicable", "not_applicable"]
    reason_code: str
    native_unit: str
    denominator_ref: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "metric_id", _nonempty(self.metric_id, path="metric_id"))
        object.__setattr__(self, "native_unit", _nonempty(self.native_unit, path="native_unit"))
        if self.scored_points < 0:
            raise ValueError("scored_points must be non-negative.")
        if self.applicability_status == "applicable":
            if self.value is None or not math.isfinite(float(self.value)) or self.scored_points == 0:
                raise ValueError("Applicable scalar metrics require finite value and positive coverage.")
        elif self.applicability_status == "not_applicable":
            if self.value is not None:
                raise ValueError("Not-applicable scalar metrics must have null value.")
        else:
            raise ValueError(f"Unsupported applicability status {self.applicability_status!r}.")
        if self.denominator_ref is not None:
            object.__setattr__(
                self,
                "denominator_ref",
                _sha256(self.denominator_ref, path="denominator_ref"),
            )


def evaluate_masked_rmse(
    prediction: Any,
    truth: Any,
    mask: Any,
    *,
    native_unit: str,
    metric_id: str = "native_rmse/v1",
) -> ScalarMetricResult:
    """
    Compute root mean squared error only for paired usable elements. The score is in the binding's
    native unit, with valid element count and an unavailable result if no pairs contribute.
    """
    predicted = np.asarray(prediction)
    actual = np.asarray(truth)
    selected = _validated_bool_mask(mask, shape=predicted.shape, path="mask")
    if actual.shape != predicted.shape:
        raise ValueError("prediction and truth shapes must match.")
    selected &= np.isfinite(predicted) & np.isfinite(actual)
    points = int(np.count_nonzero(selected))
    if points == 0:
        return ScalarMetricResult(metric_id, None, 0, "not_applicable", "no_valid_points", native_unit)
    error = predicted[selected].astype(np.float64) - actual[selected].astype(np.float64)
    value = float(np.sqrt(np.mean(np.square(error))))
    return ScalarMetricResult(metric_id, value, points, "applicable", "contract_valid", native_unit)


@dataclass(frozen=True)
class FixedScaleArtifact:
    """
    Frozen training-scale reference indexed by native binding/component identity and unit. The
    denominator is independent of the evaluation prediction and truth sample distribution.
    """
    artifact_id: str
    task_ref: TaskContractRef
    source_split: Literal["train"]
    source_artifact_sha256: str
    binding_id: str
    canonical_signal: str
    native_unit: str
    component_scales: tuple[tuple[str, float], ...]
    scale_kind: Literal["train_std"] = "train_std"
    schema: str = FIXED_SCALE_ARTIFACT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != FIXED_SCALE_ARTIFACT_SCHEMA or self.scale_kind != "train_std":
            raise ValueError("Unsupported fixed-scale artifact schema or scale kind.")
        if self.source_split != "train":
            raise ValueError("train_std scale artifacts must be derived from a train split authority.")
        for field in ("artifact_id", "binding_id", "canonical_signal", "native_unit"):
            object.__setattr__(self, field, _nonempty(getattr(self, field), path=field))
        object.__setattr__(
            self,
            "source_artifact_sha256",
            _sha256(self.source_artifact_sha256, path="source_artifact_sha256"),
        )
        scales = tuple(sorted((_nonempty(key, path="component_id"), float(value)) for key, value in self.component_scales))
        if not scales or len({key for key, _ in scales}) != len(scales):
            raise ValueError("component_scales must contain unique named components.")
        if any(not math.isfinite(value) or value <= 0 for _, value in scales):
            raise ValueError("Every fixed scale must be finite and strictly positive.")
        object.__setattr__(self, "component_scales", scales)

    @classmethod
    def from_dict(cls, value: Any) -> "FixedScaleArtifact":
        data = _mapping(value, path="fixed_scale_artifact")
        _strict_fields(
            data,
            required={
                "schema",
                "artifact_id",
                "task_ref",
                "source_split",
                "source_artifact_sha256",
                "binding_id",
                "canonical_signal",
                "native_unit",
                "component_scales",
                "scale_kind",
            },
            path="fixed_scale_artifact",
        )
        scales = _mapping(data["component_scales"], path="fixed_scale_artifact.component_scales")
        return cls(
            schema=data["schema"],
            artifact_id=data["artifact_id"],
            task_ref=_task_ref_from_dict(data["task_ref"], path="fixed_scale_artifact.task_ref"),
            source_split=data["source_split"],
            source_artifact_sha256=data["source_artifact_sha256"],
            binding_id=data["binding_id"],
            canonical_signal=data["canonical_signal"],
            native_unit=data["native_unit"],
            component_scales=tuple(scales.items()),
            scale_kind=data["scale_kind"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "artifact_id": self.artifact_id,
            "task_ref": self.task_ref.to_dict(),
            "source_split": self.source_split,
            "source_artifact_sha256": self.source_artifact_sha256,
            "binding_id": self.binding_id,
            "canonical_signal": self.canonical_signal,
            "native_unit": self.native_unit,
            "component_scales": dict(self.component_scales),
            "scale_kind": self.scale_kind,
        }

    def sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_dict()).encode("utf-8")).hexdigest()

    def denominator(
        self,
        *,
        task_ref: TaskContractRef,
        binding_id: str,
        canonical_signal: str,
        component_id: str,
        native_unit: str,
    ) -> float:
        _validate_denominator_identity(
            self,
            task_ref=task_ref,
            binding_id=binding_id,
            canonical_signal=canonical_signal,
            native_unit=native_unit,
        )
        values = dict(self.component_scales)
        if component_id not in values:
            raise ValueError(f"Fixed-scale artifact has no component {component_id!r}.")
        return values[component_id]


@dataclass(frozen=True)
class EmpiricalRangeArtifact:
    """
    Artifact containing native empirical range denominators. Denominators remain tied to
    binding/component/unit and source provenance; malformed or degenerate reference statistics must
    not silently become a replacement scale.
    """
    artifact_id: str
    task_ref: TaskContractRef
    source_split: str
    source_artifact_sha256: str
    binding_id: str
    canonical_signal: str
    native_unit: str
    component_ranges: tuple[tuple[str, float, float], ...]
    reference_kind: Literal["empirical_q01_q99"] = "empirical_q01_q99"
    schema: str = EMPIRICAL_RANGE_ARTIFACT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != EMPIRICAL_RANGE_ARTIFACT_SCHEMA or self.reference_kind != "empirical_q01_q99":
            raise ValueError("Unsupported empirical-range artifact schema or reference kind.")
        for field in ("artifact_id", "source_split", "binding_id", "canonical_signal", "native_unit"):
            object.__setattr__(self, field, _nonempty(getattr(self, field), path=field))
        object.__setattr__(
            self,
            "source_artifact_sha256",
            _sha256(self.source_artifact_sha256, path="source_artifact_sha256"),
        )
        ranges = tuple(
            sorted(
                (_nonempty(key, path="component_id"), float(low), float(high))
                for key, low, high in self.component_ranges
            )
        )
        if not ranges or len({key for key, _, _ in ranges}) != len(ranges):
            raise ValueError("component_ranges must contain unique named components.")
        if any(not math.isfinite(low) or not math.isfinite(high) or high <= low for _, low, high in ranges):
            raise ValueError("Every empirical q01/q99 range must be finite with q99 > q01.")
        object.__setattr__(self, "component_ranges", ranges)

    @classmethod
    def from_dict(cls, value: Any) -> "EmpiricalRangeArtifact":
        data = _mapping(value, path="empirical_range_artifact")
        _strict_fields(
            data,
            required={
                "schema",
                "artifact_id",
                "task_ref",
                "source_split",
                "source_artifact_sha256",
                "binding_id",
                "canonical_signal",
                "native_unit",
                "component_ranges",
                "reference_kind",
            },
            path="empirical_range_artifact",
        )
        range_map = _mapping(data["component_ranges"], path="empirical_range_artifact.component_ranges")
        ranges: list[tuple[str, float, float]] = []
        for component, value_item in range_map.items():
            item = _mapping(value_item, path=f"empirical_range_artifact.component_ranges.{component}")
            _strict_fields(item, required={"q01", "q99"}, path=f"component_ranges.{component}")
            ranges.append((component, item["q01"], item["q99"]))
        return cls(
            schema=data["schema"],
            artifact_id=data["artifact_id"],
            task_ref=_task_ref_from_dict(data["task_ref"], path="empirical_range_artifact.task_ref"),
            source_split=data["source_split"],
            source_artifact_sha256=data["source_artifact_sha256"],
            binding_id=data["binding_id"],
            canonical_signal=data["canonical_signal"],
            native_unit=data["native_unit"],
            component_ranges=tuple(ranges),
            reference_kind=data["reference_kind"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "artifact_id": self.artifact_id,
            "task_ref": self.task_ref.to_dict(),
            "source_split": self.source_split,
            "source_artifact_sha256": self.source_artifact_sha256,
            "binding_id": self.binding_id,
            "canonical_signal": self.canonical_signal,
            "native_unit": self.native_unit,
            "component_ranges": {
                component: {"q01": low, "q99": high}
                for component, low, high in self.component_ranges
            },
            "reference_kind": self.reference_kind,
        }

    def sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_dict()).encode("utf-8")).hexdigest()

    def denominator(
        self,
        *,
        task_ref: TaskContractRef,
        binding_id: str,
        canonical_signal: str,
        component_id: str,
        native_unit: str,
    ) -> float:
        _validate_denominator_identity(
            self,
            task_ref=task_ref,
            binding_id=binding_id,
            canonical_signal=canonical_signal,
            native_unit=native_unit,
        )
        values = {component: high - low for component, low, high in self.component_ranges}
        if component_id not in values:
            raise ValueError(f"Empirical-range artifact has no component {component_id!r}.")
        return values[component_id]


def _validate_denominator_identity(
    artifact: FixedScaleArtifact | EmpiricalRangeArtifact,
    *,
    task_ref: TaskContractRef,
    binding_id: str,
    canonical_signal: str,
    native_unit: str,
) -> None:
    if artifact.task_ref != task_ref:
        raise ValueError("Denominator artifact task contract does not match metric task contract.")
    if artifact.binding_id != binding_id or artifact.canonical_signal != canonical_signal:
        raise ValueError("Denominator artifact binding/signal identity does not match the metric row.")
    if artifact.native_unit != native_unit:
        raise ValueError(
            f"Denominator artifact unit {artifact.native_unit!r} does not match metric unit {native_unit!r}."
        )


def _evaluate_nrmse(
    prediction: Any,
    truth: Any,
    mask: Any,
    *,
    denominator: float,
    denominator_sha256: str,
    metric_id: str,
) -> ScalarMetricResult:
    """
    Evaluate native paired RMSE first; use the separately validated positive reference denominator
    to make a dimensionless error. Keep score availability and mask counts visible when no pairs or
    invalid denominator prevent a score.
    """
    if not math.isfinite(float(denominator)) or denominator <= 0:
        raise ValueError("NRMSE denominator must be finite and strictly positive.")
    predicted = np.asarray(prediction)
    actual = np.asarray(truth)
    selected = _validated_bool_mask(mask, shape=predicted.shape, path="mask")
    if actual.shape != predicted.shape:
        raise ValueError("prediction and truth shapes must match.")
    # Invalid paired values do not enter the numerator or the number of scored points.
    selected &= np.isfinite(predicted) & np.isfinite(actual)
    points = int(np.count_nonzero(selected))
    if points == 0:
        return ScalarMetricResult(
            metric_id,
            None,
            0,
            "not_applicable",
            "no_valid_points",
            "1",
            denominator_sha256,
        )
    normalized_error = (predicted[selected].astype(np.float64) - actual[selected].astype(np.float64)) / denominator
    value = float(np.sqrt(np.mean(np.square(normalized_error))))
    return ScalarMetricResult(
        metric_id,
        value,
        points,
        "applicable",
        "contract_valid",
        "1",
        denominator_sha256,
    )


def nrmse_train_std(
    prediction: Any,
    truth: Any,
    mask: Any,
    *,
    artifact: FixedScaleArtifact,
    task_ref: TaskContractRef,
    binding_id: str,
    canonical_signal: str,
    component_id: str,
    native_unit: str,
) -> ScalarMetricResult:
    denominator = artifact.denominator(
        task_ref=task_ref,
        binding_id=binding_id,
        canonical_signal=canonical_signal,
        component_id=component_id,
        native_unit=native_unit,
    )
    return _evaluate_nrmse(
        prediction,
        truth,
        mask,
        denominator=denominator,
        denominator_sha256=artifact.sha256(),
        metric_id="nrmse_train_std/v1",
    )


def nrmse_empirical_q01_q99(
    prediction: Any,
    truth: Any,
    mask: Any,
    *,
    artifact: EmpiricalRangeArtifact,
    task_ref: TaskContractRef,
    binding_id: str,
    canonical_signal: str,
    component_id: str,
    native_unit: str,
) -> ScalarMetricResult:
    denominator = artifact.denominator(
        task_ref=task_ref,
        binding_id=binding_id,
        canonical_signal=canonical_signal,
        component_id=component_id,
        native_unit=native_unit,
    )
    return _evaluate_nrmse(
        prediction,
        truth,
        mask,
        denominator=denominator,
        denominator_sha256=artifact.sha256(),
        metric_id="nrmse_empirical_q01_q99/v1",
    )


@dataclass(frozen=True)
class SlewMetricResult:
    prediction_mean_abs_per_s: float | None
    truth_mean_abs_per_s: float | None
    slew_mae_per_s: float | None
    slew_rmse_per_s: float | None
    valid_pairs: int
    slew_unit: str
    applicability_status: Literal["applicable", "not_applicable"]
    reason_code: str


def _time_rows(value: Any, *, num_windows: int, num_times: int, path: str) -> np.ndarray:
    ticks = np.asarray(value)
    if not np.issubdtype(ticks.dtype, np.integer):
        raise TypeError(f"{path} must use an integer dtype.")
    if ticks.ndim == 1 and ticks.shape == (num_times,):
        rows = np.broadcast_to(ticks, (num_windows, num_times))
    elif ticks.ndim == 2 and ticks.shape == (num_windows, num_times):
        rows = ticks
    else:
        raise ValueError(f"{path} must have shape [T] or [N,T].")
    if num_times > 1 and np.any(np.diff(rows, axis=-1) <= 0):
        raise ValueError(f"{path} must be strictly increasing.")
    return np.asarray(rows, dtype=np.int64)


def evaluate_irregular_slew(
    prediction: Any,
    truth: Any,
    mask: Any,
    relative_time_ticks: Any,
    *,
    tick_hz: int,
    native_unit: str,
) -> SlewMetricResult:
    """
    Use adjacent valid samples only and divide their native value difference by the actual time
    difference in seconds per row. Irregular sampling does not justify using one nominal dt for
    every pair; missing endpoints break the derivative support.
    """
    predicted = np.asarray(prediction, dtype=np.float64)
    actual = np.asarray(truth, dtype=np.float64)
    selected = _validated_bool_mask(mask, shape=predicted.shape, path="mask")
    if actual.shape != predicted.shape or predicted.ndim < 2:
        raise ValueError("prediction/truth must share logical shape [N,*semantic_axes,T].")
    if isinstance(tick_hz, bool) or not isinstance(tick_hz, int) or tick_hz <= 0:
        raise ValueError("tick_hz must be a positive integer.")
    rows = _time_rows(
        relative_time_ticks,
        num_windows=predicted.shape[0],
        num_times=predicted.shape[-1],
        path="relative_time_ticks",
    )
    dt = np.diff(rows, axis=-1).astype(np.float64) / tick_hz
    dt_shape = (predicted.shape[0],) + (1,) * (predicted.ndim - 2) + (predicted.shape[-1] - 1,)
    dt = dt.reshape(dt_shape)
    pair_mask = selected[..., :-1] & selected[..., 1:]
    pair_mask &= np.isfinite(predicted[..., :-1]) & np.isfinite(predicted[..., 1:])
    pair_mask &= np.isfinite(actual[..., :-1]) & np.isfinite(actual[..., 1:])
    points = int(np.count_nonzero(pair_mask))
    unit = f"{_nonempty(native_unit, path='native_unit')}/s"
    if points == 0:
        return SlewMetricResult(None, None, None, None, 0, unit, "not_applicable", "no_valid_adjacent_pairs")
    # Divide by adjacent time differences in seconds, not by a nominal uniform sample period.
    predicted_slew = np.diff(predicted, axis=-1) / dt
    truth_slew = np.diff(actual, axis=-1) / dt
    error = predicted_slew - truth_slew
    return SlewMetricResult(
        prediction_mean_abs_per_s=float(np.mean(np.abs(predicted_slew[pair_mask]))),
        truth_mean_abs_per_s=float(np.mean(np.abs(truth_slew[pair_mask]))),
        slew_mae_per_s=float(np.mean(np.abs(error[pair_mask]))),
        slew_rmse_per_s=float(np.sqrt(np.mean(np.square(error[pair_mask])))),
        valid_pairs=points,
        slew_unit=unit,
        applicability_status="applicable",
        reason_code="contract_valid",
    )


@dataclass(frozen=True)
class BoundaryMetricResult:
    prediction_jump_mean_abs: float | None
    truth_jump_mean_abs: float | None
    jump_error_mae: float | None
    jump_error_rmse: float | None
    eligible_points: int
    native_unit: str
    applicability_status: Literal["applicable", "not_applicable"]
    reason_code: str


def evaluate_boundary_jump(
    prediction: Any,
    truth: Any,
    target_mask: Any,
    target_relative_time_ticks: Any,
    *,
    history_values: Any | None,
    history_valid_mask: Any | None,
    history_relative_time_ticks: Any | None,
    native_unit: str,
    history_native_unit: str | None,
) -> BoundaryMetricResult:
    """
    Evaluate t_cut continuity for one already-matched component.

    Match the first future location and the latest eligible historical sample on the same
    component. Report a missing comparison when either side has no usable boundary sample instead
    of substituting a later target.
    """

    predicted = np.asarray(prediction, dtype=np.float64)
    actual = np.asarray(truth, dtype=np.float64)
    selected = _validated_bool_mask(target_mask, shape=predicted.shape, path="target_mask")
    unit = _nonempty(native_unit, path="native_unit")
    if actual.shape != predicted.shape or predicted.ndim != 2:
        raise ValueError("Boundary arrays must share shape [N,T] for one matched component.")
    target_ticks = _time_rows(
        target_relative_time_ticks,
        num_windows=predicted.shape[0],
        num_times=predicted.shape[1],
        path="target_relative_time_ticks",
    )
    if np.any(target_ticks[:, 0] != 0):
        return BoundaryMetricResult(None, None, None, None, 0, unit, "not_applicable", "target_not_at_t_cut")
    if history_values is None or history_valid_mask is None or history_relative_time_ticks is None:
        return BoundaryMetricResult(None, None, None, None, 0, unit, "not_applicable", "matched_history_unavailable")
    if history_native_unit != unit:
        raise ValueError("Matched history and target native units do not agree.")
    history = np.asarray(history_values, dtype=np.float64)
    history_valid = _validated_bool_mask(history_valid_mask, shape=history.shape, path="history_valid_mask")
    if history.ndim != 2 or history.shape[0] != predicted.shape[0]:
        raise ValueError("history_values must have shape [N,H].")
    history_ticks = _time_rows(
        history_relative_time_ticks,
        num_windows=history.shape[0],
        num_times=history.shape[1],
        path="history_relative_time_ticks",
    )
    if np.any(history_ticks >= 0):
        raise ValueError("Boundary history must be t_cut-exclusive (all ticks < 0).")
    first_valid = selected[:, 0] & np.isfinite(predicted[:, 0]) & np.isfinite(actual[:, 0])
    latest_values = np.zeros(predicted.shape[0], dtype=np.float64)
    has_history = np.zeros(predicted.shape[0], dtype=bool)
    valid_history = history_valid & np.isfinite(history)
    for window_index in range(predicted.shape[0]):
        indices = np.flatnonzero(valid_history[window_index])
        if indices.size:
            latest_index = int(indices[np.argmax(history_ticks[window_index, indices])])
            latest_values[window_index] = history[window_index, latest_index]
            has_history[window_index] = True
    # Compare the first target location, when valid, against the latest eligible historical value.
    eligible = first_valid & has_history
    points = int(np.count_nonzero(eligible))
    if points == 0:
        return BoundaryMetricResult(None, None, None, None, 0, unit, "not_applicable", "no_boundary_eligible_points")
    predicted_jump = predicted[eligible, 0] - latest_values[eligible]
    truth_jump = actual[eligible, 0] - latest_values[eligible]
    error = predicted_jump - truth_jump
    return BoundaryMetricResult(
        prediction_jump_mean_abs=float(np.mean(np.abs(predicted_jump))),
        truth_jump_mean_abs=float(np.mean(np.abs(truth_jump))),
        jump_error_mae=float(np.mean(np.abs(error))),
        jump_error_rmse=float(np.sqrt(np.mean(np.square(error)))),
        eligible_points=points,
        native_unit=unit,
        applicability_status="applicable",
        reason_code="contract_valid",
    )


@dataclass(frozen=True)
class StratificationSource:
    binding_id: str
    canonical_signal: str
    native_unit: str
    component_ids: tuple[str, ...]
    values: np.ndarray
    valid_mask: np.ndarray

    def __post_init__(self) -> None:
        for field in ("binding_id", "canonical_signal", "native_unit"):
            object.__setattr__(self, field, _nonempty(getattr(self, field), path=field))
        values = np.asarray(self.values)
        if not np.issubdtype(values.dtype, np.number) or values.ndim not in (2, 3):
            raise ValueError("Stratification values must have shape [N,T] or [N,C,T].")
        valid = _validated_bool_mask(self.valid_mask, shape=values.shape, path="valid_mask")
        components = tuple(_nonempty(item, path="component_ids") for item in self.component_ids)
        if values.ndim == 3 and len(components) != values.shape[1]:
            raise ValueError("Stratification component_ids do not match the component axis.")
        if values.ndim == 2 and components:
            raise ValueError("Scalar stratification sources must use an empty component_ids tuple.")
        if len(set(components)) != len(components):
            raise ValueError("Stratification component_ids must be unique.")
        object.__setattr__(self, "values", np.array(values, copy=True))
        object.__setattr__(self, "valid_mask", valid)
        object.__setattr__(self, "component_ids", components)

    @property
    def num_windows(self) -> int:
        return int(self.values.shape[0])


@dataclass(frozen=True)
class StratumSelection:
    stratum_id: str
    window_mask: np.ndarray
    source_available_mask: np.ndarray
    unavailable_windows: int


def resolve_stratum_selector(
    selector: StratumSelector,
    *,
    truth_sources: Mapping[str, StratificationSource],
    context_sources: Mapping[str, StratificationSource],
) -> StratumSelection:
    """
    Resolve a stratum without accepting prediction data at the API boundary.

    Construct the window selection directly from canonical truth/context and valid masks; no
    prediction operand is accepted. A window with no valid native source samples is unavailable for
    this stratum rather than forced into a default bin.
    """

    sources = truth_sources if selector.source_kind == "truth" else context_sources
    if selector.source_binding_id not in sources:
        raise ValueError(
            f"Stratum source {selector.source_binding_id!r} is absent from canonical {selector.source_kind}."
        )
    source = sources[selector.source_binding_id]
    if source.binding_id != selector.source_binding_id:
        raise ValueError("Stratum source mapping key does not match source binding identity.")
    if source.native_unit != selector.native_unit:
        raise ValueError("Stratum threshold and source native units do not agree.")
    if source.component_ids:
        if selector.component_id not in source.component_ids:
            raise ValueError(f"Unknown stratum component {selector.component_id!r}.")
        component_index = source.component_ids.index(selector.component_id)
        values = source.values[:, component_index, :]
        valid = source.valid_mask[:, component_index, :]
    else:
        if selector.component_id != "__scalar__":
            raise ValueError("Scalar stratum sources require component_id='__scalar__'.")
        values = source.values
        valid = source.valid_mask
    valid = valid & np.isfinite(values)
    # Windows with no valid source samples are unavailable rather than members of an arbitrary stratum.
    available = np.any(valid, axis=-1)
    feature_value = np.zeros(source.num_windows, dtype=np.float64)
    for window_index in np.flatnonzero(available):
        row = values[window_index, valid[window_index]].astype(np.float64)
        if selector.feature == "window_mean":
            feature_value[window_index] = np.mean(row)
        elif selector.feature == "window_max_abs":
            feature_value[window_index] = np.max(np.abs(row))
        else:
            feature_value[window_index] = row[-1]
    threshold = selector.thresholds[0]
    if selector.operator == "lt":
        selected = feature_value < threshold
    elif selector.operator == "le":
        selected = feature_value <= threshold
    elif selector.operator == "gt":
        selected = feature_value > threshold
    elif selector.operator == "ge":
        selected = feature_value >= threshold
    else:
        selected = (feature_value >= selector.thresholds[0]) & (feature_value <= selector.thresholds[1])
    selected &= available
    return StratumSelection(
        stratum_id=selector.stratum_id,
        window_mask=np.asarray(selected, dtype=bool),
        source_available_mask=np.asarray(available, dtype=bool),
        unavailable_windows=int(np.count_nonzero(~available)),
    )


@dataclass(frozen=True)
class TrainMeanBinding:
    binding_id: str
    canonical_signal: str
    native_unit: str
    component_ids: tuple[str, ...]
    relative_time_ticks: np.ndarray
    mean_values: np.ndarray
    valid_counts: np.ndarray
    semantic_transform_sha256: str | None = None

    def __post_init__(self) -> None:
        for field in ("binding_id", "canonical_signal", "native_unit"):
            object.__setattr__(self, field, _nonempty(getattr(self, field), path=field))
        means = np.asarray(self.mean_values)
        counts = np.asarray(self.valid_counts)
        ticks = np.asarray(self.relative_time_ticks)
        if not np.issubdtype(means.dtype, np.number) or not np.all(np.isfinite(means)):
            raise ValueError("Train-mean values must be finite numeric values.")
        if not np.issubdtype(counts.dtype, np.integer) or counts.shape != means.shape or np.any(counts < 0):
            raise ValueError("Train-mean valid_counts must be non-negative integers with mean shape.")
        if not np.issubdtype(ticks.dtype, np.integer) or ticks.ndim != 1 or ticks.shape[0] != means.shape[-1]:
            raise ValueError("Train-mean relative_time_ticks must be an integer [T] grid.")
        if ticks.size > 1 and np.any(np.diff(ticks) <= 0):
            raise ValueError("Train-mean relative_time_ticks must be strictly increasing.")
        components = tuple(_nonempty(item, path="component_ids") for item in self.component_ids)
        semantic_shape = means.shape[:-1]
        if components:
            if semantic_shape != (len(components),):
                raise ValueError("Train-mean component_ids must exactly name the component axis.")
        elif semantic_shape not in ((), (1,)):
            raise ValueError("Non-scalar train means require explicit component_ids.")
        if len(set(components)) != len(components):
            raise ValueError("Train-mean component_ids must be unique.")
        object.__setattr__(self, "component_ids", components)
        object.__setattr__(self, "relative_time_ticks", np.array(ticks, dtype=np.int64, copy=True))
        object.__setattr__(self, "mean_values", np.array(means, dtype=np.float64, copy=True))
        object.__setattr__(self, "valid_counts", np.array(counts, dtype=np.int64, copy=True))
        if self.semantic_transform_sha256 is not None:
            object.__setattr__(
                self,
                "semantic_transform_sha256",
                _sha256(self.semantic_transform_sha256, path="semantic_transform_sha256"),
            )

    @classmethod
    def from_dict(cls, value: Any, *, path: str) -> "TrainMeanBinding":
        data = _mapping(value, path=path)
        _strict_fields(
            data,
            required={
                "binding_id",
                "canonical_signal",
                "native_unit",
                "component_ids",
                "relative_time_ticks",
                "mean_values",
                "valid_counts",
                "semantic_transform_sha256",
            },
            path=path,
        )
        return cls(
            binding_id=data["binding_id"],
            canonical_signal=data["canonical_signal"],
            native_unit=data["native_unit"],
            component_ids=tuple(_sequence(data["component_ids"], path=f"{path}.component_ids")),
            relative_time_ticks=np.asarray(data["relative_time_ticks"], dtype=np.int64),
            mean_values=np.asarray(data["mean_values"], dtype=np.float64),
            valid_counts=np.asarray(data["valid_counts"]),
            semantic_transform_sha256=data["semantic_transform_sha256"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "binding_id": self.binding_id,
            "canonical_signal": self.canonical_signal,
            "native_unit": self.native_unit,
            "component_ids": list(self.component_ids),
            "relative_time_ticks": self.relative_time_ticks.tolist(),
            "mean_values": self.mean_values.tolist(),
            "valid_counts": self.valid_counts.tolist(),
            "semantic_transform_sha256": self.semantic_transform_sha256,
        }

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "binding_id": self.binding_id,
            "canonical_signal": self.canonical_signal,
            "native_unit": self.native_unit,
            "component_ids": list(self.component_ids),
            "relative_time_ticks_sha256": _array_sha256(self.relative_time_ticks),
            "mean_values_sha256": _array_sha256(self.mean_values),
            "valid_counts_sha256": _array_sha256(self.valid_counts),
            "semantic_transform_sha256": self.semantic_transform_sha256,
            "shape": list(self.mean_values.shape),
        }


@dataclass(frozen=True)
class TrainMeanArtifact:
    artifact_id: str
    task_ref: TaskContractRef
    source_cohort: WindowCohortManifest
    source_cohort_sha256: str
    builder_version: str
    bindings: tuple[TrainMeanBinding, ...]
    schema: str = TRAIN_MEAN_ARTIFACT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != TRAIN_MEAN_ARTIFACT_SCHEMA:
            raise ValueError(f"Unsupported train-mean artifact schema {self.schema!r}.")
        object.__setattr__(self, "artifact_id", _nonempty(self.artifact_id, path="artifact_id"))
        object.__setattr__(self, "builder_version", _nonempty(self.builder_version, path="builder_version"))
        object.__setattr__(
            self,
            "source_cohort_sha256",
            _sha256(self.source_cohort_sha256, path="source_cohort_sha256"),
        )
        if self.task_ref != self.source_cohort.task_ref:
            raise ValueError("Train-mean artifact and source cohort task refs do not match.")
        if self.source_cohort.split != "train" or self.source_cohort.mode != "train":
            raise ValueError("Train-mean artifacts only accept a train split/mode authority.")
        if self.source_cohort.sha256() != self.source_cohort_sha256:
            raise ValueError("Train-mean source cohort SHA does not match the supplied authority.")
        bindings = tuple(sorted(self.bindings, key=lambda item: item.binding_id))
        if not bindings or len({item.binding_id for item in bindings}) != len(bindings):
            raise ValueError("Train-mean artifact requires unique non-empty bindings.")
        object.__setattr__(self, "bindings", bindings)

    @classmethod
    def from_dict(
        cls,
        value: Any,
        *,
        source_cohort: WindowCohortManifest,
    ) -> "TrainMeanArtifact":
        data = _mapping(value, path="train_mean_artifact")
        _strict_fields(
            data,
            required={
                "schema",
                "artifact_id",
                "task_ref",
                "source_cohort_ref",
                "builder_version",
                "bindings",
            },
            path="train_mean_artifact",
        )
        cohort_ref = _mapping(data["source_cohort_ref"], path="train_mean_artifact.source_cohort_ref")
        _strict_fields(
            cohort_ref,
            required={"split", "mode", "manifest_sha256", "source_manifest_sha256", "ordered_key_sha256"},
            path="train_mean_artifact.source_cohort_ref",
        )
        if cohort_ref["split"] != source_cohort.split or cohort_ref["mode"] != source_cohort.mode:
            raise ValueError("Train-mean serialized split/mode does not match supplied cohort authority.")
        if cohort_ref["source_manifest_sha256"] != source_cohort.source_manifest_sha256:
            raise ValueError("Train-mean source split authority SHA does not match supplied cohort.")
        if cohort_ref["ordered_key_sha256"] != source_cohort.ordered_key_sha256:
            raise ValueError("Train-mean source cohort identities do not match supplied cohort.")
        items = _sequence(data["bindings"], path="train_mean_artifact.bindings")
        return cls(
            schema=data["schema"],
            artifact_id=data["artifact_id"],
            task_ref=_task_ref_from_dict(data["task_ref"], path="train_mean_artifact.task_ref"),
            source_cohort=source_cohort,
            source_cohort_sha256=cohort_ref["manifest_sha256"],
            builder_version=data["builder_version"],
            bindings=tuple(
                TrainMeanBinding.from_dict(item, path=f"train_mean_artifact.bindings[{index}]")
                for index, item in enumerate(items)
            ),
        )

    def binding(self, binding_id: str) -> TrainMeanBinding:
        for item in self.bindings:
            if item.binding_id == binding_id:
                return item
        raise KeyError(f"Unknown train-mean binding {binding_id!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "artifact_id": self.artifact_id,
            "task_ref": self.task_ref.to_dict(),
            "source_cohort_ref": {
                "split": self.source_cohort.split,
                "mode": self.source_cohort.mode,
                "manifest_sha256": self.source_cohort_sha256,
                "source_manifest_sha256": self.source_cohort.source_manifest_sha256,
                "ordered_key_sha256": self.source_cohort.ordered_key_sha256,
            },
            "builder_version": self.builder_version,
            "bindings": [item.to_dict() for item in self.bindings],
        }

    def metadata_dict(self) -> dict[str, Any]:
        payload = self.to_dict()
        payload["bindings"] = [item.metadata_dict() for item in self.bindings]
        return payload

    def sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.metadata_dict()).encode("utf-8")).hexdigest()


def build_train_mean_artifact(
    train_truth: SemanticTruthBundle,
    *,
    artifact_id: str,
    builder_version: str = "canonical_masked_mean/v1",
) -> TrainMeanArtifact:
    """
    Estimate a frozen trajectory mean from a verified train truth cohort.

    Accumulate means on the verified training cohort by binding and canonical relative time grid
    using available truth only. Preserve counts and timing/component metadata so the result can be
    replayed without evaluation truth.
    """

    # Construct the train-mean reference exclusively from the training truth cohort.
    if train_truth.cohort.split != "train" or train_truth.cohort.mode != "train":
        raise ValueError("Train-mean estimation refuses non-train truth cohorts.")
    bindings: list[TrainMeanBinding] = []
    for binding in train_truth.bindings:
        times = np.asarray(binding.relative_time_ticks)
        if times.ndim == 2:
            if not np.all(times == times[0]):
                raise ValueError(f"Train-mean binding {binding.binding_id!r} has a non-shared time grid.")
            times = times[0]
        valid = binding.target_mask
        counts = np.sum(valid, axis=0, dtype=np.int64)
        sums = np.sum(np.where(valid, binding.values, 0.0), axis=0, dtype=np.float64)
        means = np.zeros_like(sums, dtype=np.float64)
        np.divide(sums, counts, out=means, where=counts > 0)
        bindings.append(
            TrainMeanBinding(
                binding_id=binding.binding_id,
                canonical_signal=binding.canonical_signal,
                native_unit=binding.native_unit,
                component_ids=binding.component_ids,
                relative_time_ticks=times,
                mean_values=means,
                valid_counts=counts,
                semantic_transform_sha256=binding.semantic_transform_sha256,
            )
        )
    return TrainMeanArtifact(
        artifact_id=artifact_id,
        task_ref=train_truth.task_ref,
        source_cohort=train_truth.cohort,
        source_cohort_sha256=train_truth.cohort.sha256(),
        builder_version=builder_version,
        bindings=tuple(bindings),
    )


def _shared_target_ticks(value: np.ndarray, *, binding_id: str) -> np.ndarray:
    ticks = np.asarray(value)
    if ticks.ndim == 1:
        return ticks
    if not np.all(ticks == ticks[0]):
        raise ValueError(f"Target binding {binding_id!r} has a non-shared time grid.")
    return ticks[0]


def build_train_mean_bundle(
    artifact: TrainMeanArtifact,
    target_layout: TargetLayoutBundle,
    *,
    bundle_id: str = "train_mean_trajectory/v1",
) -> PredictionBundle:
    """
    Broadcast a frozen train-only mean onto an evaluation target layout.

    Join the frozen training trajectory mean to evaluation target layout by semantic binding,
    component, unit and time identity. Broadcast to cohort rows and retain validity/generation
    masks; there is no evaluation truth parameter from which to learn a baseline.
    """

    # Re-run mutable external authority checks at consumption time.
    if artifact.source_cohort.split != "train" or artifact.source_cohort.mode != "train":
        raise ValueError("Train-mean baseline source is not a train split authority.")
    if artifact.source_cohort.sha256() != artifact.source_cohort_sha256:
        raise ValueError("Train-mean source cohort SHA changed after artifact construction.")
    if artifact.task_ref != target_layout.task_ref:
        raise ValueError("Train-mean artifact and target layout task refs do not match.")
    artifact_ids = {item.binding_id for item in artifact.bindings}
    target_ids = {item.binding_id for item in target_layout.bindings}
    if artifact_ids != target_ids:
        raise ValueError("Train-mean artifact and target layout binding sets must match exactly.")
    # Join learned means to target layouts by semantic binding identity.
    predictions: list[PredictionBinding] = []
    for target in target_layout.bindings:
        mean = artifact.binding(target.binding_id)
        if mean.canonical_signal != target.canonical_signal:
            raise ValueError(f"Train-mean signal mismatch for {target.binding_id!r}.")
        if mean.native_unit != target.native_unit:
            raise ValueError(f"Train-mean unit mismatch for {target.binding_id!r}.")
        if mean.component_ids != target.component_ids:
            raise ValueError(f"Train-mean component mismatch for {target.binding_id!r}.")
        if mean.semantic_transform_sha256 != target.semantic_transform_sha256:
            raise ValueError(f"Train-mean semantic-transform mismatch for {target.binding_id!r}.")
        target_ticks = _shared_target_ticks(target.relative_time_ticks, binding_id=target.binding_id)
        if not np.array_equal(mean.relative_time_ticks, target_ticks):
            raise ValueError(f"Train-mean time-grid mismatch for {target.binding_id!r}.")
        expected_shape = target.generation_mask.shape[1:]
        if mean.mean_values.shape != expected_shape or mean.valid_counts.shape != expected_shape:
            raise ValueError(f"Train-mean semantic shape mismatch for {target.binding_id!r}.")
        values = np.broadcast_to(mean.mean_values, target.generation_mask.shape).copy()
        authority_valid = np.broadcast_to(mean.valid_counts > 0, target.generation_mask.shape)
        valid = target.generation_mask & authority_valid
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
        bundle_id=_nonempty(bundle_id, path="bundle_id"),
        task_ref=target_layout.task_ref,
        cohort=target_layout.cohort,
        policy_id=target_layout.policy_id,
        policy_axes=target_layout.policy_axes,
        producer=PredictionProducer(
            kind="deterministic_baseline",
            producer_id=f"train_mean_trajectory/v1:{artifact.sha256()}",
        ),
        bindings=tuple(predictions),
    )


__all__ = [
    "EMPIRICAL_RANGE_ARTIFACT_SCHEMA",
    "EVALUATION_PROFILE_SCHEMA",
    "FIXED_SCALE_ARTIFACT_SCHEMA",
    "TRAIN_MEAN_ARTIFACT_SCHEMA",
    "BoundaryMetricResult",
    "DenominatorReference",
    "EmpiricalRangeArtifact",
    "EvaluationAggregationSpec",
    "EvaluationDiagnosticSpec",
    "EvaluationMetricSpec",
    "EvaluationProfile",
    "FixedScaleArtifact",
    "MetricMaskSpec",
    "ResolvedMetricMask",
    "ScalarMetricResult",
    "SlewMetricResult",
    "StratificationSource",
    "StratumSelection",
    "StratumSelector",
    "TrainMeanArtifact",
    "TrainMeanBinding",
    "build_train_mean_artifact",
    "build_train_mean_bundle",
    "evaluate_boundary_jump",
    "evaluate_irregular_slew",
    "evaluate_masked_rmse",
    "load_evaluation_profile",
    "nrmse_empirical_q01_q99",
    "nrmse_train_std",
    "resolve_metric_mask",
    "resolve_stratum_selector",
]
