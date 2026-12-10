"""Strict evaluation-mapping authorities for model-independent Task 5 evaluation.

This module deliberately does not import a model, checkpoint, training loop or
forward executor.  It turns the versioned ``evaluation_mappings/v1`` artifact
into validated, typed routing authority which can be consumed by the native
evaluator and by a future frozen-forward adapter.

There are two hashes at every file boundary:

``exact_bytes_sha256``
    Hash of the bytes that were read.  This detects whitespace, encoding and
    serialization changes and is the digest used by an artifact index.

``content_sha256``
    Hash of strict JSON canonicalized with sorted keys and finite values.  This
    identifies the parsed normative content independently of field order.

Both expected digests are mandatory.  A path is only a locator and is never an
authority.  JSON duplicate keys, non-finite numbers and unknown normative
fields fail closed.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from .evaluation_artifacts import TaskContractRef
from .native_evaluator import (
    HistoryBundle,
    PersistenceBaselineSpec,
    PersistenceBindingMap,
    TargetLayoutBundle,
    validate_persistence_baseline,
)
from .schema_v2 import BindingSpecV2, InverseTaskContractV2


EVALUATION_MAPPINGS_SCHEMA = "gentoka.inverse_control.evaluation_mappings/v1"
EMPIRICAL_FEASIBILITY_SCHEMA = (
    "gentoka.inverse_control.empirical_feasibility_reference/v1"
)
LEGACY_IMPORT_SCHEMA = "gentoka.inverse_control.legacy_evaluation_import/v1"

_SHA256_LENGTH = 64
_SCALAR_COMPONENT = "__scalar__"
_HISTORY_SELECTION = (
    "latest_t_cut_exclusive_observed_and_quality_valid_element"
)
_REJECT_EVALUATION = "reject_evaluation"


class EvaluationMappingError(ValueError):
    """A mapping or its use violates frozen evaluation semantics."""


def _nonempty(value: Any, *, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvaluationMappingError(f"{path} must be a non-empty string.")
    if value != value.strip():
        raise EvaluationMappingError(f"{path} must already be stripped.")
    return value


def _sha256(value: Any, *, path: str) -> str:
    item = _nonempty(value, path=path).lower()
    if len(item) != _SHA256_LENGTH or any(char not in "0123456789abcdef" for char in item):
        raise EvaluationMappingError(
            f"{path} must be a lowercase SHA256 hexadecimal digest."
        )
    return item


def _mapping(value: Any, *, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping, got {type(value).__name__}.")
    if any(not isinstance(key, str) for key in value):
        raise TypeError(f"{path} keys must be strings.")
    return value


def _sequence(value: Any, *, path: str, nonempty: bool = False) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{path} must be a sequence.")
    if nonempty and not value:
        raise EvaluationMappingError(f"{path} must not be empty.")
    return value


def _strict_fields(
    value: Any,
    *,
    required: set[str],
    optional: set[str] = frozenset(),
    path: str,
) -> Mapping[str, Any]:
    data = _mapping(value, path=path)
    missing = sorted(required.difference(data))
    unknown = sorted(set(data).difference(required | set(optional)))
    if missing or unknown:
        raise EvaluationMappingError(
            f"{path} fields mismatch: missing={missing!r}, unknown={unknown!r}."
        )
    return data


def _strict_bool(value: Any, *, path: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{path} must be a boolean.")
    return value


def _strict_int(value: Any, *, path: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{path} must be an integer.")
    if value < minimum:
        raise EvaluationMappingError(f"{path} must be >= {minimum}.")
    return value


def _finite_float(value: Any, *, path: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{path} must be a finite number, got bool.")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{path} must be a finite number.") from exc
    if not math.isfinite(result):
        raise EvaluationMappingError(f"{path} must be finite.")
    return 0.0 if result == 0.0 else result


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_content_sha256(value: Any) -> str:
    """Return the finite canonical-JSON content digest."""

    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EvaluationMappingError(f"JSON contains duplicate key {key!r}.")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise EvaluationMappingError(f"JSON contains forbidden non-finite value {value!r}.")


@dataclass(frozen=True)
class LoadedJsonAuthority:
    value: Mapping[str, Any]
    exact_bytes_sha256: str
    content_sha256: str


def _load_hashed_json(
    path: str | Path,
    *,
    expected_exact_bytes_sha256: str,
    expected_content_sha256: str,
) -> LoadedJsonAuthority:
    expected_bytes = _sha256(
        expected_exact_bytes_sha256, path="expected_exact_bytes_sha256"
    )
    expected_content = _sha256(
        expected_content_sha256, path="expected_content_sha256"
    )
    # The on-disk bytes and parsed canonical JSON each have separate integrity authorities.
    raw = Path(path).read_bytes()
    bytes_digest = hashlib.sha256(raw).hexdigest()
    if bytes_digest != expected_bytes:
        raise EvaluationMappingError(
            "Evaluation authority exact-bytes SHA mismatch: "
            f"expected={expected_bytes}, actual={bytes_digest}."
        )
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise EvaluationMappingError("Evaluation authority must be strict UTF-8 JSON.") from exc
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError as exc:
        raise EvaluationMappingError(f"Invalid evaluation authority JSON: {exc}.") from exc
    data = _mapping(value, path="authority")
    content_digest = canonical_content_sha256(data)
    if content_digest != expected_content:
        raise EvaluationMappingError(
            "Evaluation authority canonical-content SHA mismatch: "
            f"expected={expected_content}, actual={content_digest}."
        )
    return LoadedJsonAuthority(
        value=data,
        exact_bytes_sha256=bytes_digest,
        content_sha256=content_digest,
    )


def _task_ref(value: Any, *, path: str) -> TaskContractRef:
    data = _strict_fields(
        value,
        required={"task_id", "revision", "contract_sha256"},
        path=path,
    )
    return TaskContractRef(
        task_id=_nonempty(data["task_id"], path=f"{path}.task_id"),
        revision=_nonempty(data["revision"], path=f"{path}.revision"),
        contract_sha256=_sha256(
            data["contract_sha256"], path=f"{path}.contract_sha256"
        ),
    )


def _string_map(value: Any, *, path: str, nonempty: bool = True) -> tuple[tuple[str, str], ...]:
    data = _mapping(value, path=path)
    if nonempty and not data:
        raise EvaluationMappingError(f"{path} must not be empty.")
    result = tuple(
        (
            _nonempty(key, path=f"{path}.key"),
            _nonempty(item, path=f"{path}.{key}"),
        )
        for key, item in sorted(data.items())
    )
    if len({target for target, _ in result}) != len(result):
        raise EvaluationMappingError(f"{path} contains duplicate target components.")
    if len({source for _, source in result}) != len(result):
        raise EvaluationMappingError(f"{path} must be one-to-one.")
    return result


@dataclass(frozen=True)
class PersistenceMappingAuthority:
    """
    Declarative target-to-history identity mapping, including component relationships and evidence,
    independent of target truth values. Convert only validated mappings to the native evaluator's
    persistence baseline specification.
    """
    baseline_id: str
    target_binding_id: str
    history_binding_id: str
    component_map: tuple[tuple[str, str], ...]
    native_unit: str
    claim_boundary: str | None = None

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "PersistenceMappingAuthority":
        data = _strict_fields(
            value,
            required={
                "baseline_id",
                "target_binding_id",
                "history_binding_id",
                "component_map",
                "native_units",
                "history_selection",
                "future_truth_access",
            },
            optional={"claim_boundary"},
            path=path,
        )
        selection = _nonempty(
            data["history_selection"], path=f"{path}.history_selection"
        )
        if selection != _HISTORY_SELECTION:
            raise EvaluationMappingError(
                f"{path}.history_selection must be {_HISTORY_SELECTION!r}."
            )
        if _strict_bool(
            data["future_truth_access"], path=f"{path}.future_truth_access"
        ):
            raise EvaluationMappingError(
                f"{path}.future_truth_access must be false; persistence cannot read future truth."
            )
        claim = data.get("claim_boundary")
        return cls(
            baseline_id=_nonempty(data["baseline_id"], path=f"{path}.baseline_id"),
            target_binding_id=_nonempty(
                data["target_binding_id"], path=f"{path}.target_binding_id"
            ),
            history_binding_id=_nonempty(
                data["history_binding_id"], path=f"{path}.history_binding_id"
            ),
            component_map=_string_map(
                data["component_map"], path=f"{path}.component_map"
            ),
            native_unit=_nonempty(data["native_units"], path=f"{path}.native_units"),
            claim_boundary=None
            if claim is None
            else _nonempty(claim, path=f"{path}.claim_boundary"),
        )

    def to_native_spec(self) -> PersistenceBaselineSpec:
        """Convert this authority to the existing no-future-truth native spec."""

        return PersistenceBaselineSpec(
            baseline_id=self.baseline_id,
            bindings=(
                PersistenceBindingMap(
                    target_binding_id=self.target_binding_id,
                    source_history_binding_id=self.history_binding_id,
                    component_map=self.component_map,
                ),
            ),
        )


@dataclass(frozen=True)
class ForwardTaskRef:
    task_id: str
    config_sha256: str
    revision: str | None = None

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "ForwardTaskRef":
        data = _strict_fields(
            value,
            required={"task_id", "config_sha256"},
            optional={"revision"},
            path=path,
        )
        revision = data.get("revision")
        return cls(
            task_id=_nonempty(data["task_id"], path=f"{path}.task_id"),
            config_sha256=_sha256(
                data["config_sha256"], path=f"{path}.config_sha256"
            ),
            revision=None
            if revision is None
            else _nonempty(revision, path=f"{path}.revision"),
        )


ComponentIdentity = Literal["exact_named_identity", "scalar_identity", "explicit_map"]
ForwardSourceKind = Literal["inverse_action", "known_future"]


@dataclass(frozen=True)
class ForwardInputRoute:
    """
    One route into a frozen parent forward task. The route identifies source disposition and
    destination input interface; component mapping must either use explicit names or declared
    identity. This is metadata validation, not model execution.
    """
    source_kind: ForwardSourceKind
    inverse_binding_id: str
    forward_signal: str
    native_unit: str
    component_identity: ComponentIdentity
    component_map: tuple[tuple[str, str], ...] = ()
    applicability: str | None = None

    @classmethod
    def from_mapping(
        cls,
        value: Any,
        *,
        source_kind: ForwardSourceKind,
        path: str,
    ) -> "ForwardInputRoute":
        data = _strict_fields(
            value,
            required={"inverse_binding_id", "forward_signal", "native_units"},
            optional={"component_identity", "component_map", "applicability"},
            path=path,
        )
        identity_raw = data.get("component_identity")
        # Choose either explicit component remapping or identity, never both.
        map_raw = data.get("component_map")
        if (identity_raw is None) == (map_raw is None):
            raise EvaluationMappingError(
                f"{path} requires exactly one of component_identity or component_map."
            )
        if map_raw is not None:
            identity: ComponentIdentity = "explicit_map"
            component_map = _string_map(map_raw, path=f"{path}.component_map")
        else:
            identity_value = _nonempty(
                identity_raw, path=f"{path}.component_identity"
            )
            if identity_value not in ("exact_named_identity", "scalar_identity"):
                raise EvaluationMappingError(
                    f"{path}.component_identity is unsupported: {identity_value!r}."
                )
            identity = cast(ComponentIdentity, identity_value)
            component_map = ()
        applicability = data.get("applicability")
        return cls(
            source_kind=source_kind,
            inverse_binding_id=_nonempty(
                data["inverse_binding_id"], path=f"{path}.inverse_binding_id"
            ),
            forward_signal=_nonempty(
                data["forward_signal"], path=f"{path}.forward_signal"
            ),
            native_unit=_nonempty(data["native_units"], path=f"{path}.native_units"),
            component_identity=identity,
            component_map=component_map,
            applicability=None
            if applicability is None
            else _nonempty(applicability, path=f"{path}.applicability"),
        )

    def resolved_component_map(
        self, source_components: Sequence[str]
    ) -> tuple[tuple[str, str], ...]:
        components = tuple(source_components)
        if self.component_identity == "explicit_map":
            return self.component_map
        if self.component_identity == "scalar_identity":
            if components != (_SCALAR_COMPONENT,):
                raise EvaluationMappingError(
                    f"Route {self.forward_signal!r} declares scalar_identity but source is {components!r}."
                )
            return ((_SCALAR_COMPONENT, _SCALAR_COMPONENT),)
        if not components:
            raise EvaluationMappingError(
                f"Route {self.forward_signal!r} exact_named_identity has no named components."
            )
        return tuple((item, item) for item in components)


@dataclass(frozen=True)
class ForwardOutputRoute:
    """
    Declare the correspondence from a parent forward output to the inverse task goal, including
    value and temporal identity. No forward predictions are inspected at mapping load time.
    """
    forward_signal: str
    goal_binding_id: str
    native_unit: str
    component_selector: tuple[str, ...] | None
    component_map: tuple[tuple[str, str], ...] | None
    semantic_transform_sha256: str | None
    goal_operator: str | None
    time_operator: Literal["exact_target_grid"]

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "ForwardOutputRoute":
        data = _strict_fields(
            value,
            required={"forward_signal", "goal_binding_id", "native_units"},
            optional={
                "component_selector",
                "component_map",
                "semantic_transform_sha256",
                "goal_operator",
                "time_operator",
            },
            path=path,
        )
        selector_raw = data.get("component_selector")
        map_raw = data.get("component_map")
        if selector_raw is not None and map_raw is not None:
            raise EvaluationMappingError(
                f"{path} cannot declare both component_selector and component_map."
            )
        selector: tuple[str, ...] | None = None
        if selector_raw is not None:
            selector = tuple(
                _nonempty(item, path=f"{path}.component_selector[{idx}]")
                for idx, item in enumerate(
                    _sequence(selector_raw, path=f"{path}.component_selector")
                )
            )
            if len(set(selector)) != len(selector):
                raise EvaluationMappingError(
                    f"{path}.component_selector contains duplicates."
                )
        component_map = (
            None
            if map_raw is None
            else _string_map(map_raw, path=f"{path}.component_map")
        )
        transform_raw = data.get("semantic_transform_sha256")
        operator_raw = data.get("goal_operator")
        time_operator = data.get("time_operator", "exact_target_grid")
        if time_operator != "exact_target_grid":
            raise EvaluationMappingError(
                f"{path}.time_operator must be 'exact_target_grid' in v1."
            )
        return cls(
            forward_signal=_nonempty(
                data["forward_signal"], path=f"{path}.forward_signal"
            ),
            goal_binding_id=_nonempty(
                data["goal_binding_id"], path=f"{path}.goal_binding_id"
            ),
            native_unit=_nonempty(data["native_units"], path=f"{path}.native_units"),
            component_selector=selector,
            component_map=component_map,
            semantic_transform_sha256=None
            if transform_raw is None
            else _sha256(
                transform_raw, path=f"{path}.semantic_transform_sha256"
            ),
            goal_operator=None
            if operator_raw is None
            else _nonempty(operator_raw, path=f"{path}.goal_operator"),
            time_operator="exact_target_grid",
        )


@dataclass(frozen=True)
class ForwardMappingAuthority:
    """
    Group routes for a named parent task. Disallow duplicate destination inputs and validate the
    output route inventory before any runtime assembly is accepted.
    """
    forward_task: ForwardTaskRef
    input_routes: tuple[ForwardInputRoute, ...]
    output_routes: tuple[ForwardOutputRoute, ...]

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "ForwardMappingAuthority":
        data = _strict_fields(
            value,
            required={
                "forward_task",
                "inverse_action_to_forward_input",
                "forward_output_to_goal",
            },
            optional={"known_future_to_forward_input"},
            path=path,
        )
        inverse_routes = tuple(
            ForwardInputRoute.from_mapping(
                item,
                source_kind="inverse_action",
                path=f"{path}.inverse_action_to_forward_input[{idx}]",
            )
            for idx, item in enumerate(
                _sequence(
                    data["inverse_action_to_forward_input"],
                    path=f"{path}.inverse_action_to_forward_input",
                    nonempty=True,
                )
            )
        )
        known_routes = tuple(
            ForwardInputRoute.from_mapping(
                item,
                source_kind="known_future",
                path=f"{path}.known_future_to_forward_input[{idx}]",
            )
            for idx, item in enumerate(
                _sequence(
                    data.get("known_future_to_forward_input", ()),
                    path=f"{path}.known_future_to_forward_input",
                )
            )
        )
        # Each forward input receives only one route, including inputs supplied as known future conditions.
        routes = inverse_routes + known_routes
        route_signals = [item.forward_signal for item in routes]
        if len(set(route_signals)) != len(route_signals):
            raise EvaluationMappingError(
                f"{path} gives a forward future input more than one declared source."
            )
        output_routes = tuple(
            ForwardOutputRoute.from_mapping(
                item, path=f"{path}.forward_output_to_goal[{idx}]"
            )
            for idx, item in enumerate(
                _sequence(
                    data["forward_output_to_goal"],
                    path=f"{path}.forward_output_to_goal",
                    nonempty=True,
                )
            )
        )
        output_signals = [item.forward_signal for item in output_routes]
        goal_ids = [item.goal_binding_id for item in output_routes]
        if len(set(output_signals)) != len(output_signals):
            raise EvaluationMappingError(
                f"{path} maps one forward output signal more than once."
            )
        if len(set(goal_ids)) != len(goal_ids):
            raise EvaluationMappingError(
                f"{path} maps one inverse goal binding more than once."
            )
        return cls(
            forward_task=ForwardTaskRef.from_mapping(
                data["forward_task"], path=f"{path}.forward_task"
            ),
            input_routes=tuple(sorted(routes, key=lambda item: item.forward_signal)),
            output_routes=tuple(
                sorted(output_routes, key=lambda item: item.forward_signal)
            ),
        )


@dataclass(frozen=True)
class EvaluationClaims:
    frozen_forward_is_plant_simulator: Literal[False]
    causal_effect_estimate: Literal[False]
    closed_loop_validated: Literal[False]
    hardware_safety_validated: Literal[False]

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "EvaluationClaims":
        fields = {
            "frozen_forward_is_plant_simulator",
            "causal_effect_estimate",
            "closed_loop_validated",
            "hardware_safety_validated",
        }
        data = _strict_fields(value, required=fields, path=path)
        for field in sorted(fields):
            if _strict_bool(data[field], path=f"{path}.{field}"):
                raise EvaluationMappingError(
                    f"{path}.{field} must remain false for offline mapping authority."
                )
        return cls(False, False, False, False)

    def to_dict(self) -> dict[str, bool]:
        return {
            "frozen_forward_is_plant_simulator": False,
            "causal_effect_estimate": False,
            "closed_loop_validated": False,
            "hardware_safety_validated": False,
        }


@dataclass(frozen=True)
class EvaluationMappingsAuthority:
    """
    Doubly pinned artifact tying mapping routes and evaluation claims to a particular task
    contract. The file byte digest checks repository identity while the canonical content digest
    checks normalized mapping semantics.
    """
    artifact_id: str
    artifact_revision: str
    task_ref: TaskContractRef
    persistence_baselines: tuple[PersistenceMappingAuthority, ...]
    forward_mappings: tuple[ForwardMappingAuthority, ...]
    claims: EvaluationClaims
    exact_bytes_sha256: str
    content_sha256: str
    normative: Literal[True] = True
    schema: str = EVALUATION_MAPPINGS_SCHEMA

    @classmethod
    def from_mapping(
        cls,
        value: Any,
        *,
        exact_bytes_sha256: str,
        content_sha256: str,
    ) -> "EvaluationMappingsAuthority":
        fields = {
            "schema",
            "artifact_id",
            "artifact_revision",
            "normative",
            "task",
            "persistence_baselines",
            "forward_proxy_mappings",
            "claims",
            "missing_or_mismatched_mapping_behavior",
        }
        data = _strict_fields(value, required=fields, path="evaluation_mappings")
        schema = _nonempty(data["schema"], path="evaluation_mappings.schema")
        if schema != EVALUATION_MAPPINGS_SCHEMA:
            raise EvaluationMappingError(
                f"Unsupported evaluation mappings schema {schema!r}."
            )
        if _strict_bool(data["normative"], path="evaluation_mappings.normative") is not True:
            raise EvaluationMappingError("evaluation_mappings.normative must be true.")
        behavior = _nonempty(
            data["missing_or_mismatched_mapping_behavior"],
            path="evaluation_mappings.missing_or_mismatched_mapping_behavior",
        )
        if behavior != _REJECT_EVALUATION:
            raise EvaluationMappingError(
                "evaluation_mappings missing/mismatched behavior must reject evaluation."
            )
        baselines = tuple(
            PersistenceMappingAuthority.from_mapping(
                item, path=f"evaluation_mappings.persistence_baselines[{idx}]"
            )
            for idx, item in enumerate(
                _sequence(
                    data["persistence_baselines"],
                    path="evaluation_mappings.persistence_baselines",
                    nonempty=True,
                )
            )
        )
        baseline_ids = [item.baseline_id for item in baselines]
        if len(set(baseline_ids)) != len(baseline_ids):
            raise EvaluationMappingError("Persistence baseline IDs must be unique.")
        forward = tuple(
            ForwardMappingAuthority.from_mapping(
                item, path=f"evaluation_mappings.forward_proxy_mappings[{idx}]"
            )
            for idx, item in enumerate(
                _sequence(
                    data["forward_proxy_mappings"],
                    path="evaluation_mappings.forward_proxy_mappings",
                    nonempty=True,
                )
            )
        )
        forward_ids = [item.forward_task.task_id for item in forward]
        if len(set(forward_ids)) != len(forward_ids):
            raise EvaluationMappingError("Forward task mappings must be unique by task_id.")
        return cls(
            artifact_id=_nonempty(
                data["artifact_id"], path="evaluation_mappings.artifact_id"
            ),
            artifact_revision=_nonempty(
                data["artifact_revision"],
                path="evaluation_mappings.artifact_revision",
            ),
            task_ref=_task_ref(data["task"], path="evaluation_mappings.task"),
            persistence_baselines=tuple(
                sorted(baselines, key=lambda item: item.baseline_id)
            ),
            forward_mappings=tuple(
                sorted(forward, key=lambda item: item.forward_task.task_id)
            ),
            claims=EvaluationClaims.from_mapping(
                data["claims"], path="evaluation_mappings.claims"
            ),
            exact_bytes_sha256=_sha256(
                exact_bytes_sha256, path="exact_bytes_sha256"
            ),
            content_sha256=_sha256(content_sha256, path="content_sha256"),
        )

    def persistence(self, baseline_id: str) -> PersistenceMappingAuthority:
        for item in self.persistence_baselines:
            if item.baseline_id == baseline_id:
                return item
        raise KeyError(f"Unknown persistence baseline {baseline_id!r}.")

    def forward(self, forward_task_id: str) -> ForwardMappingAuthority:
        for item in self.forward_mappings:
            if item.forward_task.task_id == forward_task_id:
                return item
        raise KeyError(f"Unknown forward task mapping {forward_task_id!r}.")


def load_evaluation_mappings(
    path: str | Path,
    *,
    expected_exact_bytes_sha256: str,
    expected_content_sha256: str,
    expected_task_ref: TaskContractRef,
) -> EvaluationMappingsAuthority:
    """Load a doubly pinned v1 authority and verify all task identity fields."""

    loaded = _load_hashed_json(
        path,
        expected_exact_bytes_sha256=expected_exact_bytes_sha256,
        expected_content_sha256=expected_content_sha256,
    )
    authority = EvaluationMappingsAuthority.from_mapping(
        loaded.value,
        exact_bytes_sha256=loaded.exact_bytes_sha256,
        content_sha256=loaded.content_sha256,
    )
    if authority.task_ref != expected_task_ref:
        raise EvaluationMappingError(
            "Evaluation mapping task identity mismatch: "
            f"artifact={authority.task_ref.to_dict()!r}, "
            f"expected={expected_task_ref.to_dict()!r}."
        )
    if authority.artifact_revision != expected_task_ref.revision:
        raise EvaluationMappingError(
            "Evaluation mapping artifact_revision must equal the task revision."
        )
    return authority


def _contract_task_ref(contract: InverseTaskContractV2) -> TaskContractRef:
    return TaskContractRef(
        task_id=contract.task_id,
        revision=contract.revision,
        contract_sha256=contract.sha256(),
    )


def _contract_components(binding: BindingSpecV2) -> tuple[str, ...]:
    if binding.axis_semantics == "scalar":
        return (_SCALAR_COMPONENT,)
    if binding.axis_semantics == "physical_component":
        assert binding.component_selector is not None
        return binding.component_selector.components
    assert binding.axis_selector is not None
    return tuple(
        f"{binding.axis_selector.axis}:{index}"
        for index in range(binding.axis_selector.start, binding.axis_selector.stop)
    )


def _binding_transform_sha(binding: BindingSpecV2) -> str | None:
    return (
        None
        if binding.semantic_transform_ref is None
        else binding.semantic_transform_ref.sha256
    )


def validate_mapping_authority_against_contract(
    authority: EvaluationMappingsAuthority,
    contract: InverseTaskContractV2,
) -> None:
    """
    Validate binding/parent semantics which require the normalized contract.

    Cross-check typed routes against the normalized inverse contract, including target/history
    compatibility, native units, component identity and declared parent provenance. A syntactically
    valid routing file is not sufficient evidence that it matches the task.
    """

    expected_ref = _contract_task_ref(contract)
    if authority.task_ref != expected_ref:
        raise EvaluationMappingError(
            "Mapping authority and normalized contract task references do not match."
        )
    # Confirm that persistence routes actually reference compatible target/history bindings in the task.
    for baseline in authority.persistence_baselines:
        try:
            target = contract.binding(baseline.target_binding_id)
            history = contract.binding(baseline.history_binding_id)
        except KeyError as exc:
            raise EvaluationMappingError(
                f"Persistence baseline {baseline.baseline_id!r} references an unknown binding."
            ) from exc
        if target.slot != "control_target" or history.slot != "control_history":
            raise EvaluationMappingError(
                f"Persistence baseline {baseline.baseline_id!r} must map control_target to control_history."
            )
        if target.signal.canonical_name != history.signal.canonical_name:
            raise EvaluationMappingError(
                f"Persistence baseline {baseline.baseline_id!r} signal mismatch."
            )
        if (
            target.value_space.native_units != baseline.native_unit
            or history.value_space.native_units != baseline.native_unit
        ):
            raise EvaluationMappingError(
                f"Persistence baseline {baseline.baseline_id!r} native unit mismatch."
            )
        if target.value_space.representation != history.value_space.representation:
            raise EvaluationMappingError(
                f"Persistence baseline {baseline.baseline_id!r} value representation mismatch."
            )
        target_components = set(_contract_components(target))
        history_components = set(_contract_components(history))
        mapped_targets = {target_id for target_id, _ in baseline.component_map}
        mapped_sources = {source_id for _, source_id in baseline.component_map}
        if mapped_targets != target_components or not mapped_sources.issubset(
            history_components
        ):
            raise EvaluationMappingError(
                f"Persistence baseline {baseline.baseline_id!r} component authority mismatch."
            )
        if _binding_transform_sha(target) != _binding_transform_sha(history):
            raise EvaluationMappingError(
                f"Persistence baseline {baseline.baseline_id!r} transform mismatch."
            )
    # Forward mappings must correspond to declared parent task authorities, not arbitrary matching signal names.
    parents = {item.task_id: item for item in contract.task.parent_tasks}
    for mapping in authority.forward_mappings:
        parent = parents.get(mapping.forward_task.task_id)
        if parent is None or parent.config_sha256 != mapping.forward_task.config_sha256:
            raise EvaluationMappingError(
                f"Forward mapping parent {mapping.forward_task.task_id!r} is not frozen by the task contract."
            )
        for route in mapping.input_routes:
            try:
                binding = contract.binding(route.inverse_binding_id)
            except KeyError as exc:
                raise EvaluationMappingError(
                    f"Forward input route references unknown binding {route.inverse_binding_id!r}."
                ) from exc
            if binding.slot != "control_target":
                raise EvaluationMappingError(
                    f"Forward input source {binding.binding_id!r} must be a control_target."
                )
            if binding.value_space.native_units != route.native_unit:
                raise EvaluationMappingError(
                    f"Forward input route {route.forward_signal!r} unit mismatch."
                )
            binding_components = _contract_components(binding)
            resolved_map = route.resolved_component_map(binding_components)
            mapped_inverse_components = {source for _, source in resolved_map}
            if mapped_inverse_components != set(binding_components):
                raise EvaluationMappingError(
                    f"Forward input route {route.forward_signal!r} does not cover every inverse source component."
                )
        for route in mapping.output_routes:
            try:
                goal = contract.binding(route.goal_binding_id)
            except KeyError as exc:
                raise EvaluationMappingError(
                    f"Forward output route references unknown goal {route.goal_binding_id!r}."
                ) from exc
            if goal.slot != "goal":
                raise EvaluationMappingError(
                    f"Forward output destination {goal.binding_id!r} must be a goal."
                )
            if goal.value_space.native_units != route.native_unit:
                raise EvaluationMappingError(
                    f"Forward output route {route.forward_signal!r} unit mismatch."
                )
            if _binding_transform_sha(goal) != route.semantic_transform_sha256:
                raise EvaluationMappingError(
                    f"Forward output route {route.forward_signal!r} semantic transform mismatch."
                )
            goal_components = _contract_components(goal)
            if route.component_selector is not None:
                expected = (
                    (_SCALAR_COMPONENT,)
                    if route.component_selector == ()
                    else route.component_selector
                )
                if tuple(expected) != goal_components:
                    raise EvaluationMappingError(
                        f"Forward output route {route.forward_signal!r} component selector mismatch."
                    )
            if route.component_map is not None:
                mapped_goal = {goal_id for _, goal_id in route.component_map}
                if mapped_goal != set(goal_components):
                    raise EvaluationMappingError(
                        f"Forward output route {route.forward_signal!r} component map does not cover the goal."
                    )
            if route.goal_operator is not None:
                assert goal.goal_operator is not None
                if route.goal_operator != goal.goal_operator.kind:
                    raise EvaluationMappingError(
                        f"Forward output route {route.forward_signal!r} goal operator mismatch."
                    )


def load_forward_mapping(
    path: str | Path,
    *,
    expected_exact_bytes_sha256: str,
    expected_content_sha256: str,
    expected_task_ref: TaskContractRef,
    forward_task_id: str,
    contract: InverseTaskContractV2,
) -> ForwardMappingAuthority:
    """Load one strict forward mapping from a pinned evaluation authority.

    This convenience boundary makes it impossible for a forward adapter to
    select a route from an unverified parsed dictionary.  It still performs no
    checkpoint loading or forward execution.
    """

    authority = load_evaluation_mappings(
        path,
        expected_exact_bytes_sha256=expected_exact_bytes_sha256,
        expected_content_sha256=expected_content_sha256,
        expected_task_ref=expected_task_ref,
    )
    validate_mapping_authority_against_contract(authority, contract)
    try:
        return authority.forward(forward_task_id)
    except KeyError as exc:
        raise EvaluationMappingError(
            f"Evaluation authority has no forward mapping for {forward_task_id!r}."
        ) from exc


def authorized_persistence_spec(
    authority: EvaluationMappingsAuthority,
    *,
    baseline_id: str,
    contract: InverseTaskContractV2,
    target_layout: TargetLayoutBundle,
    history: HistoryBundle,
) -> PersistenceBaselineSpec:
    """Create and validate a native persistence spec from mapping authority.

    The inputs are layout and t_cut-exclusive history only.  No semantic truth
    bundle or future target values are accepted by this API.
    """

    validate_mapping_authority_against_contract(authority, contract)
    entry = authority.persistence(baseline_id)
    expected_task_ref = _contract_task_ref(contract)
    if target_layout.task_ref != expected_task_ref or history.task_ref != expected_task_ref:
        raise EvaluationMappingError(
            "Persistence runtime bundles do not use the mapping's task contract."
        )
    target_contract = contract.binding(entry.target_binding_id)
    history_contract = contract.binding(entry.history_binding_id)
    try:
        target = target_layout.binding(entry.target_binding_id)
        source = history.binding(entry.history_binding_id)
    except KeyError as exc:
        raise EvaluationMappingError(
            "Persistence runtime bundle is missing an authority-declared binding."
        ) from exc
    expected_target_components = _contract_components(target_contract)
    expected_history_components = _contract_components(history_contract)
    actual_target_components = target.component_ids or (_SCALAR_COMPONENT,)
    actual_history_components = source.component_ids or (_SCALAR_COMPONENT,)
    for description, actual, expected in (
        ("target components", actual_target_components, expected_target_components),
        ("history components", actual_history_components, expected_history_components),
    ):
        if tuple(actual) != tuple(expected):
            raise EvaluationMappingError(
                f"Persistence runtime {description} disagree with the task contract."
            )
    for description, actual, expected in (
        ("target signal", target.canonical_signal, target_contract.signal.canonical_name),
        ("history signal", source.canonical_signal, history_contract.signal.canonical_name),
        ("target unit", target.native_unit, entry.native_unit),
        ("history unit", source.native_unit, entry.native_unit),
    ):
        if actual != expected:
            raise EvaluationMappingError(
                f"Persistence runtime {description} mismatch: actual={actual!r}, expected={expected!r}."
            )
    if target.semantic_transform_sha256 != _binding_transform_sha(target_contract):
        raise EvaluationMappingError("Persistence target transform authority mismatch.")
    if source.semantic_transform_sha256 != _binding_transform_sha(history_contract):
        raise EvaluationMappingError("Persistence history transform authority mismatch.")
    spec = entry.to_native_spec()
    validate_persistence_baseline(spec, target_layout, history)
    return spec


def _time_ticks(value: Any, *, path: str) -> tuple[int, ...]:
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or not np.issubdtype(value.dtype, np.integer):
            raise EvaluationMappingError(f"{path} must be a one-dimensional integer grid.")
        items = tuple(int(item) for item in value.tolist())
    else:
        items = tuple(
            _strict_int(item, path=f"{path}[{idx}]", minimum=-(2**63))
            for idx, item in enumerate(_sequence(value, path=path, nonempty=True))
        )
    if not items or any(right <= left for left, right in zip(items, items[1:])):
        raise EvaluationMappingError(f"{path} must be non-empty and strictly increasing.")
    return items


@dataclass(frozen=True)
class InverseBindingInterface:
    """Runtime tensor semantics copied from one normalized inverse binding."""

    binding_id: str
    slot: str
    group: str
    canonical_signal: str
    native_unit: str
    component_ids: tuple[str, ...]
    relative_time_ticks: tuple[int, ...]
    semantic_transform_sha256: str | None
    value_representation: str
    goal_operator: str | None

    @classmethod
    def from_contract(
        cls,
        contract: InverseTaskContractV2,
        binding_id: str,
        *,
        relative_time_ticks: Sequence[int] | np.ndarray,
    ) -> "InverseBindingInterface":
        binding = contract.binding(binding_id)
        ticks = _time_ticks(
            relative_time_ticks, path=f"{binding_id}.relative_time_ticks"
        )
        # Use the resolved half-open interval and integer ticks to validate the interface's temporal support.
        interval = binding.timing.effective_interval
        start_tick = round(interval.start_s * contract.time.tick_hz)
        end_tick = round(interval.end_s * contract.time.tick_hz)
        if ticks[0] < start_tick or ticks[-1] >= end_tick:
            raise EvaluationMappingError(
                f"{binding_id} runtime time grid lies outside its canonical half-open interval."
            )
        if binding.slot in ("state_history", "control_history") and ticks[-1] >= 0:
            raise EvaluationMappingError(f"{binding_id} history grid must be t_cut-exclusive.")
        if binding.slot in ("goal", "control_target") and ticks[0] < 0:
            raise EvaluationMappingError(f"{binding_id} future grid must not contain history.")
        return cls(
            binding_id=binding.binding_id,
            slot=binding.slot,
            group=binding.group,
            canonical_signal=binding.signal.canonical_name,
            native_unit=binding.value_space.native_units,
            component_ids=_contract_components(binding),
            relative_time_ticks=ticks,
            semantic_transform_sha256=_binding_transform_sha(binding),
            value_representation=binding.value_space.representation,
            goal_operator=None
            if binding.goal_operator is None
            else binding.goal_operator.kind,
        )


@dataclass(frozen=True)
class ForwardTensorInterface:
    """Forward-side future input or output interface; it contains no values."""

    forward_signal: str
    native_unit: str
    component_ids: tuple[str, ...]
    relative_time_ticks: tuple[int, ...]
    semantic_transform_sha256: str | None = None
    value_representation: Literal["absolute"] = "absolute"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "forward_signal", _nonempty(self.forward_signal, path="forward_signal")
        )
        object.__setattr__(
            self, "native_unit", _nonempty(self.native_unit, path="native_unit")
        )
        components = tuple(
            _nonempty(item, path="component_ids") for item in self.component_ids
        )
        if not components or len(set(components)) != len(components):
            raise EvaluationMappingError(
                "ForwardTensorInterface requires unique explicit logical components."
            )
        object.__setattr__(self, "component_ids", components)
        object.__setattr__(
            self,
            "relative_time_ticks",
            _time_ticks(self.relative_time_ticks, path="relative_time_ticks"),
        )
        if self.semantic_transform_sha256 is not None:
            object.__setattr__(
                self,
                "semantic_transform_sha256",
                _sha256(
                    self.semantic_transform_sha256,
                    path="semantic_transform_sha256",
                ),
            )
        if self.value_representation != "absolute":
            raise EvaluationMappingError(
                "Forward assembly v1 requires absolute native value representation."
            )


@dataclass(frozen=True)
class ForwardInputAssembly:
    interface: ForwardTensorInterface
    source_kind: ForwardSourceKind
    inverse_source: InverseBindingInterface


@dataclass(frozen=True)
class ForwardOutputAssembly:
    interface: ForwardTensorInterface
    inverse_goal: InverseBindingInterface


@dataclass(frozen=True)
class ForwardAssemblyValidation:
    forward_task_id: str
    policy_id: str
    input_sources: tuple[tuple[str, str, str], ...]
    output_goals: tuple[tuple[str, str], ...]
    claims: EvaluationClaims


def _assert_interface_matches_contract(
    descriptor: InverseBindingInterface,
    contract: InverseTaskContractV2,
) -> None:
    expected = InverseBindingInterface.from_contract(
        contract,
        descriptor.binding_id,
        relative_time_ticks=descriptor.relative_time_ticks,
    )
    if descriptor != expected:
        raise EvaluationMappingError(
            f"Runtime inverse binding interface {descriptor.binding_id!r} disagrees with the contract."
        )


def validate_forward_assembly(
    authority: EvaluationMappingsAuthority,
    *,
    forward_task_id: str,
    contract: InverseTaskContractV2,
    policy_id: str,
    future_inputs: Sequence[ForwardInputAssembly],
    outputs: Sequence[ForwardOutputAssembly],
) -> ForwardAssemblyValidation:
    """
    Purely validate a frozen-forward assembly; never execute the model.

    Every active future forward input must match exactly one authority route.
    The route list and active policy jointly distinguish generated inverse
    actions from known-future inputs.  Goal labels are output comparison
    descriptors only and cannot enter ``future_inputs``.

    Compare runtime tensor interfaces and declared routes against both task identities before any
    forward execution. Component names, units, transformed value authority and relative time ticks
    must agree. Each active future forward input must have exactly one authorized source and mapped
    outputs must cover the required goal space; the return is a validation result, not predictions.
    """

    # Validate route definitions against the inverse contract before inspecting the assembled forward tensors.
    validate_mapping_authority_against_contract(authority, contract)
    mapping = authority.forward(forward_task_id)
    policy = contract.policy(policy_id)
    generated_groups = set(policy.control.generated_groups)
    known_groups = set(policy.control.known_future_groups)
    if generated_groups & known_groups:
        raise EvaluationMappingError(
            "Active policy generated and known-future groups must be disjoint."
        )
    eligible_routes: dict[str, ForwardInputRoute] = {}
    for route in mapping.input_routes:
        binding = contract.binding(route.inverse_binding_id)
        if binding.group in generated_groups:
            expected_kind: ForwardSourceKind = "inverse_action"
        elif binding.group in known_groups:
            expected_kind = "known_future"
        else:
            continue
        if route.source_kind != expected_kind:
            raise EvaluationMappingError(
                f"Forward route {route.forward_signal!r} declares {route.source_kind!r} "
                f"but active policy requires {expected_kind!r}."
            )
        eligible_routes[route.forward_signal] = route
    actual_inputs = tuple(future_inputs)
    actual_signals = [item.interface.forward_signal for item in actual_inputs]
    if len(set(actual_signals)) != len(actual_signals):
        raise EvaluationMappingError(
            "A forward future input has more than one assembled source."
        )
    if set(actual_signals) != set(eligible_routes):
        raise EvaluationMappingError(
            "Every active future forward input must have exactly one declared source: "
            f"assembled={sorted(actual_signals)!r}, routes={sorted(eligible_routes)!r}."
        )
    input_audit: list[tuple[str, str, str]] = []
    for assembly in actual_inputs:
        route = eligible_routes[assembly.interface.forward_signal]
        source = assembly.inverse_source
        _assert_interface_matches_contract(source, contract)
        if source.slot != "control_target":
            raise EvaluationMappingError("Forward future inputs must originate from control_target bindings.")
        if assembly.source_kind != route.source_kind:
            raise EvaluationMappingError(
                f"Forward input {route.forward_signal!r} source kind mismatch."
            )
        if source.binding_id != route.inverse_binding_id:
            raise EvaluationMappingError(
                f"Forward input {route.forward_signal!r} inverse binding mismatch."
            )
        if assembly.interface.native_unit != route.native_unit or source.native_unit != route.native_unit:
            raise EvaluationMappingError(
                f"Forward input {route.forward_signal!r} unit mismatch."
            )
        if assembly.interface.relative_time_ticks != source.relative_time_ticks:
            raise EvaluationMappingError(
                f"Forward input {route.forward_signal!r} time-grid mismatch."
            )
        if assembly.interface.semantic_transform_sha256 != source.semantic_transform_sha256:
            raise EvaluationMappingError(
                f"Forward input {route.forward_signal!r} transform mismatch."
            )
        if assembly.interface.value_representation != source.value_representation:
            raise EvaluationMappingError(
                f"Forward input {route.forward_signal!r} value-space mismatch."
            )
        component_map = route.resolved_component_map(source.component_ids)
        mapped_forward = tuple(target for target, _ in component_map)
        mapped_inverse = tuple(source_id for _, source_id in component_map)
        if set(mapped_forward) != set(assembly.interface.component_ids):
            raise EvaluationMappingError(
                f"Forward input {route.forward_signal!r} component map does not cover the forward interface."
            )
        if set(mapped_inverse) != set(source.component_ids):
            raise EvaluationMappingError(
                f"Forward input {route.forward_signal!r} component map does not cover the inverse source."
            )
        input_audit.append(
            (route.forward_signal, route.source_kind, source.binding_id)
        )
    active_goal_groups = set(policy.goal.enabled_groups)
    eligible_outputs = {
        item.forward_signal: item
        for item in mapping.output_routes
        if contract.binding(item.goal_binding_id).group in active_goal_groups
    }
    # Require exact output coverage rather than scoring a convenient subset of mapped goals.
    actual_outputs = tuple(outputs)
    actual_output_signals = [item.interface.forward_signal for item in actual_outputs]
    if len(set(actual_output_signals)) != len(actual_output_signals):
        raise EvaluationMappingError("A forward output signal is assembled more than once.")
    if set(actual_output_signals) != set(eligible_outputs):
        raise EvaluationMappingError(
            "Forward output assembly must exactly cover mapping-supported active goals: "
            f"assembled={sorted(actual_output_signals)!r}, routes={sorted(eligible_outputs)!r}."
        )
    output_audit: list[tuple[str, str]] = []
    for assembly in actual_outputs:
        route = eligible_outputs[assembly.interface.forward_signal]
        goal = assembly.inverse_goal
        _assert_interface_matches_contract(goal, contract)
        if goal.slot != "goal" or goal.binding_id != route.goal_binding_id:
            raise EvaluationMappingError(
                f"Forward output {route.forward_signal!r} goal binding mismatch."
            )
        if goal.native_unit != route.native_unit or assembly.interface.native_unit != route.native_unit:
            raise EvaluationMappingError(
                f"Forward output {route.forward_signal!r} unit mismatch."
            )
        if assembly.interface.relative_time_ticks != goal.relative_time_ticks:
            raise EvaluationMappingError(
                f"Forward output {route.forward_signal!r} time-grid mismatch."
            )
        if (
            assembly.interface.semantic_transform_sha256
            != goal.semantic_transform_sha256
            or route.semantic_transform_sha256 != goal.semantic_transform_sha256
        ):
            raise EvaluationMappingError(
                f"Forward output {route.forward_signal!r} transform mismatch."
            )
        if assembly.interface.value_representation != goal.value_representation:
            raise EvaluationMappingError(
                f"Forward output {route.forward_signal!r} value-space mismatch."
            )
        goal_components = goal.component_ids
        if route.component_map is not None:
            mapped_forward = tuple(source for source, _ in route.component_map)
            mapped_goal = tuple(target for _, target in route.component_map)
            if set(mapped_forward) != set(assembly.interface.component_ids) or set(mapped_goal) != set(
                goal_components
            ):
                raise EvaluationMappingError(
                    f"Forward output {route.forward_signal!r} component map mismatch."
                )
        else:
            expected_goal_components = (
                (_SCALAR_COMPONENT,)
                if route.component_selector == ()
                else route.component_selector
            )
            if expected_goal_components is None:
                expected_goal_components = goal_components
            if (
                tuple(expected_goal_components) != goal_components
                or assembly.interface.component_ids != goal_components
            ):
                raise EvaluationMappingError(
                    f"Forward output {route.forward_signal!r} component identity mismatch."
                )
        if route.goal_operator is not None and route.goal_operator != goal.goal_operator:
            raise EvaluationMappingError(
                f"Forward output {route.forward_signal!r} goal operator mismatch."
            )
        output_audit.append((route.forward_signal, goal.binding_id))
    return ForwardAssemblyValidation(
        forward_task_id=forward_task_id,
        policy_id=policy_id,
        input_sources=tuple(sorted(input_audit)),
        output_goals=tuple(sorted(output_audit)),
        claims=authority.claims,
    )


@dataclass(frozen=True)
class EmpiricalRange:
    minimum: float
    q01: float
    q99: float
    maximum: float

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "EmpiricalRange":
        data = _strict_fields(
            value, required={"min", "q01", "q99", "max"}, path=path
        )
        values = (
            _finite_float(data["min"], path=f"{path}.min"),
            _finite_float(data["q01"], path=f"{path}.q01"),
            _finite_float(data["q99"], path=f"{path}.q99"),
            _finite_float(data["max"], path=f"{path}.max"),
        )
        if tuple(sorted(values)) != values:
            raise EvaluationMappingError(
                f"{path} must satisfy min <= q01 <= q99 <= max."
            )
        return cls(*values)


@dataclass(frozen=True)
class EmpiricalComponentReference:
    component_id: str
    value: EmpiricalRange
    slew_per_s: EmpiricalRange
    valid_points: int
    valid_slew_pairs: int


@dataclass(frozen=True)
class EmpiricalBindingReference:
    binding_id: str
    canonical_signal: str
    native_unit: str
    semantic_transform_sha256: str | None
    tick_hz: int
    sample_period_ticks: int
    interval_convention: Literal["left_closed_right_open"]
    components: tuple[EmpiricalComponentReference, ...]

    def component(self, component_id: str) -> EmpiricalComponentReference | None:
        for item in self.components:
            if item.component_id == component_id:
                return item
        return None


@dataclass(frozen=True)
class EmpiricalFeasibilityReference:
    reference_id: str
    task_ref: TaskContractRef
    cohort_manifest_sha256: str
    source_split: Literal["train", "audit_sample"]
    semantic_transform_sha256: str | None
    quantile_algorithm: str
    quantile_algorithm_version: str
    source_artifact_sha256: str
    bindings: tuple[EmpiricalBindingReference, ...]
    exact_bytes_sha256: str
    content_sha256: str
    reference_kind: Literal["observational_empirical_distribution"] = (
        "observational_empirical_distribution"
    )
    hardware_limit: Literal[False] = False
    safety_limit: Literal[False] = False
    causal_feasibility_certificate: Literal[False] = False
    schema: str = EMPIRICAL_FEASIBILITY_SCHEMA

    def binding(self, binding_id: str) -> EmpiricalBindingReference | None:
        for item in self.bindings:
            if item.binding_id == binding_id:
                return item
        return None


def _parse_empirical_reference(
    value: Any,
    *,
    exact_bytes_sha256: str,
    content_sha256: str,
) -> EmpiricalFeasibilityReference:
    """
    Validate source and binding/component identities and finite empirical range statistics with
    their provenance. Observational bounds are optional descriptive diagnostics, not hardware
    limits or proof of physical feasibility.
    """
    fields = {
        "schema",
        "reference_id",
        "reference_kind",
        "task_ref",
        "cohort_ref",
        "source_split",
        "semantic_transform_sha256",
        "quantile_algorithm",
        "source_artifact_sha256",
        "hardware_limit",
        "safety_limit",
        "causal_feasibility_certificate",
        "bindings",
    }
    data = _strict_fields(value, required=fields, path="empirical_reference")
    if data["schema"] != EMPIRICAL_FEASIBILITY_SCHEMA:
        raise EvaluationMappingError("Unsupported empirical feasibility schema.")
    if data["reference_kind"] != "observational_empirical_distribution":
        raise EvaluationMappingError(
            "Empirical reference kind must be observational_empirical_distribution."
        )
    # Observational distributions cannot establish engineering limits or causal feasibility.
    for field in ("hardware_limit", "safety_limit", "causal_feasibility_certificate"):
        if _strict_bool(data[field], path=f"empirical_reference.{field}"):
            raise EvaluationMappingError(
                f"empirical_reference.{field} must remain false."
            )
    cohort = _strict_fields(
        data["cohort_ref"],
        required={"manifest_sha256"},
        path="empirical_reference.cohort_ref",
    )
    quantile = _strict_fields(
        data["quantile_algorithm"],
        required={"algorithm", "version"},
        path="empirical_reference.quantile_algorithm",
    )
    split = _nonempty(data["source_split"], path="empirical_reference.source_split")
    if split not in ("train", "audit_sample"):
        raise EvaluationMappingError(
            "empirical_reference.source_split must be train or audit_sample."
        )
    top_transform_raw = data["semantic_transform_sha256"]
    top_transform = (
        None
        if top_transform_raw is None
        else _sha256(
            top_transform_raw,
            path="empirical_reference.semantic_transform_sha256",
        )
    )
    binding_map = _mapping(data["bindings"], path="empirical_reference.bindings")
    if not binding_map:
        raise EvaluationMappingError("empirical_reference.bindings must not be empty.")
    parsed_bindings: list[EmpiricalBindingReference] = []
    for binding_id, raw_binding in sorted(binding_map.items()):
        path = f"empirical_reference.bindings.{binding_id}"
        binding = _strict_fields(
            raw_binding,
            required={
                "canonical_signal",
                "native_unit",
                "semantic_transform_sha256",
                "time_grid_contract",
                "components",
            },
            path=path,
        )
        grid = _strict_fields(
            binding["time_grid_contract"],
            required={"tick_hz", "sample_period_ticks", "interval_convention"},
            path=f"{path}.time_grid_contract",
        )
        convention = _nonempty(
            grid["interval_convention"],
            path=f"{path}.time_grid_contract.interval_convention",
        )
        if convention != "left_closed_right_open":
            raise EvaluationMappingError(
                f"{path}.time_grid_contract.interval_convention is unsupported."
            )
        transform_raw = binding["semantic_transform_sha256"]
        transform = (
            None
            if transform_raw is None
            else _sha256(transform_raw, path=f"{path}.semantic_transform_sha256")
        )
        if top_transform is not None and transform != top_transform:
            raise EvaluationMappingError(
                f"{path} transform disagrees with the top-level transform authority."
            )
        components_map = _mapping(binding["components"], path=f"{path}.components")
        if not components_map:
            raise EvaluationMappingError(f"{path}.components must not be empty.")
        parsed_components: list[EmpiricalComponentReference] = []
        for component_id, raw_component in sorted(components_map.items()):
            component_path = f"{path}.components.{component_id}"
            component = _strict_fields(
                raw_component,
                required={
                    "value",
                    "slew_per_s",
                    "valid_points",
                    "valid_slew_pairs",
                },
                path=component_path,
            )
            parsed_components.append(
                EmpiricalComponentReference(
                    component_id=_nonempty(
                        component_id, path=f"{component_path}.component_id"
                    ),
                    value=EmpiricalRange.from_mapping(
                        component["value"], path=f"{component_path}.value"
                    ),
                    slew_per_s=EmpiricalRange.from_mapping(
                        component["slew_per_s"],
                        path=f"{component_path}.slew_per_s",
                    ),
                    valid_points=_strict_int(
                        component["valid_points"],
                        path=f"{component_path}.valid_points",
                        minimum=1,
                    ),
                    valid_slew_pairs=_strict_int(
                        component["valid_slew_pairs"],
                        path=f"{component_path}.valid_slew_pairs",
                        minimum=1,
                    ),
                )
            )
        parsed_bindings.append(
            EmpiricalBindingReference(
                binding_id=_nonempty(binding_id, path=f"{path}.binding_id"),
                canonical_signal=_nonempty(
                    binding["canonical_signal"], path=f"{path}.canonical_signal"
                ),
                native_unit=_nonempty(
                    binding["native_unit"], path=f"{path}.native_unit"
                ),
                semantic_transform_sha256=transform,
                tick_hz=_strict_int(
                    grid["tick_hz"], path=f"{path}.time_grid_contract.tick_hz", minimum=1
                ),
                sample_period_ticks=_strict_int(
                    grid["sample_period_ticks"],
                    path=f"{path}.time_grid_contract.sample_period_ticks",
                    minimum=1,
                ),
                interval_convention="left_closed_right_open",
                components=tuple(parsed_components),
            )
        )
    return EmpiricalFeasibilityReference(
        reference_id=_nonempty(
            data["reference_id"], path="empirical_reference.reference_id"
        ),
        task_ref=_task_ref(data["task_ref"], path="empirical_reference.task_ref"),
        cohort_manifest_sha256=_sha256(
            cohort["manifest_sha256"],
            path="empirical_reference.cohort_ref.manifest_sha256",
        ),
        source_split=cast(Literal["train", "audit_sample"], split),
        semantic_transform_sha256=top_transform,
        quantile_algorithm=_nonempty(
            quantile["algorithm"],
            path="empirical_reference.quantile_algorithm.algorithm",
        ),
        quantile_algorithm_version=_nonempty(
            quantile["version"],
            path="empirical_reference.quantile_algorithm.version",
        ),
        source_artifact_sha256=_sha256(
            data["source_artifact_sha256"],
            path="empirical_reference.source_artifact_sha256",
        ),
        bindings=tuple(parsed_bindings),
        exact_bytes_sha256=exact_bytes_sha256,
        content_sha256=content_sha256,
    )


def load_empirical_feasibility_reference(
    path: str | Path,
    *,
    expected_exact_bytes_sha256: str,
    expected_content_sha256: str,
    expected_task_ref: TaskContractRef,
) -> EmpiricalFeasibilityReference:
    loaded = _load_hashed_json(
        path,
        expected_exact_bytes_sha256=expected_exact_bytes_sha256,
        expected_content_sha256=expected_content_sha256,
    )
    reference = _parse_empirical_reference(
        loaded.value,
        exact_bytes_sha256=loaded.exact_bytes_sha256,
        content_sha256=loaded.content_sha256,
    )
    if reference.task_ref != expected_task_ref:
        raise EvaluationMappingError("Empirical reference task identity mismatch.")
    return reference


def load_optional_empirical_feasibility_reference(
    path: str | Path | None,
    *,
    expected_exact_bytes_sha256: str | None = None,
    expected_content_sha256: str | None = None,
    expected_task_ref: TaskContractRef,
) -> EmpiricalFeasibilityReference | None:
    """Return ``None`` only for an absent optional artifact; invalid files fail."""

    if path is None or not Path(path).exists():
        return None
    if expected_exact_bytes_sha256 is None or expected_content_sha256 is None:
        raise EvaluationMappingError(
            "A present empirical reference requires both exact-bytes and content SHA authority."
        )
    return load_empirical_feasibility_reference(
        path,
        expected_exact_bytes_sha256=expected_exact_bytes_sha256,
        expected_content_sha256=expected_content_sha256,
        expected_task_ref=expected_task_ref,
    )


@dataclass(frozen=True)
class EmpiricalReferenceResolution:
    status: Literal["applicable", "not_applicable"]
    reason_code: str
    component: EmpiricalComponentReference | None
    hardware_limit: Literal[False] = False
    safety_limit: Literal[False] = False


def resolve_empirical_component(
    reference: EmpiricalFeasibilityReference | None,
    *,
    binding: InverseBindingInterface,
    component_id: str,
    tick_hz: int,
    sample_period_ticks: int,
) -> EmpiricalReferenceResolution:
    """
    Resolve one optional diagnostic without affecting core metric validity.

    Resolve optional empirical evidence by explicit binding/component identity. Distinguish
    unavailable diagnostics from malformed authority, without excluding valid native core metrics.
    """

    if reference is None:
        return EmpiricalReferenceResolution(
            "not_applicable", "empirical_reference_missing", None
        )
    binding_ref = reference.binding(binding.binding_id)
    if binding_ref is None:
        return EmpiricalReferenceResolution(
            "not_applicable", "binding_reference_missing", None
        )
    component_ref = binding_ref.component(component_id)
    if component_ref is None:
        return EmpiricalReferenceResolution(
            "not_applicable", "component_reference_missing", None
        )
    if (
        binding_ref.canonical_signal != binding.canonical_signal
        or binding_ref.native_unit != binding.native_unit
        or binding_ref.semantic_transform_sha256
        != binding.semantic_transform_sha256
        or binding_ref.tick_hz != tick_hz
        or binding_ref.sample_period_ticks != sample_period_ticks
    ):
        raise EvaluationMappingError(
            "Empirical binding/component reference semantics mismatch."
        )
    return EmpiricalReferenceResolution("applicable", "ok", component_ref)


_LEGACY_REQUIRED_PATHS = (
    "task_ref.task_id",
    "task_ref.revision",
    "task_ref.contract_sha256",
    "cohort_ref.manifest_sha256",
    "rows[].binding_id",
    "rows[].canonical_signal",
    "rows[].component_id",
    "rows[].native_unit",
    "rows[].semantic_transform_sha256",
)


@dataclass(frozen=True)
class LegacyEvaluationImport:
    source_schema: str
    source_content_sha256: str
    comparability: Literal["comparable", "not_comparable"]
    missing_authority_fields: tuple[str, ...]
    read_only: Literal[True] = True
    canonical_writer_eligible: Literal[False] = False
    schema: str = LEGACY_IMPORT_SCHEMA

    def to_read_only_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "source_schema": self.source_schema,
            "source_content_sha256": self.source_content_sha256,
            "comparability": self.comparability,
            "missing_authority_fields": list(self.missing_authority_fields),
            "read_only": True,
            "canonical_writer_eligible": False,
        }


def _legacy_string_authority(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _legacy_sha_authority(value: Any, *, nullable: bool = False) -> bool:
    if nullable and value is None:
        return True
    return (
        isinstance(value, str)
        and len(value) == _SHA256_LENGTH
        and all(char in "0123456789abcdef" for char in value)
    )


def _path_present(payload: Mapping[str, Any], path: str) -> bool:
    if path.startswith("rows[]."):
        rows = payload.get("rows")
        field = path.split(".", 1)[1]
        structurally_present = (
            isinstance(rows, Sequence)
            and not isinstance(rows, (str, bytes, bytearray))
            and bool(rows)
            and all(isinstance(row, Mapping) and field in row for row in rows)
        )
        if not structurally_present:
            return False
        assert isinstance(rows, Sequence)
        values = [cast(Mapping[str, Any], row)[field] for row in rows]
        if field == "semantic_transform_sha256":
            return all(_legacy_sha_authority(item, nullable=True) for item in values)
        return all(_legacy_string_authority(item) for item in values)
    current: Any = payload
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return False
        current = current[part]
    if path.endswith("sha256"):
        return _legacy_sha_authority(current)
    return _legacy_string_authority(current)


def import_legacy_evaluation_read_only(value: Any) -> LegacyEvaluationImport:
    """
    Audit a legacy payload without ever promoting it to a canonical writer.

    Audit historical evaluation metadata for the authorities needed by the current protocol. Report
    what is present or missing but do not rewrite a legacy artifact as a canonical evaluation
    artifact.
    """

    payload = _mapping(value, path="legacy_artifact")
    source_schema = payload.get("schema", "unversioned_legacy")
    source_schema = _nonempty(source_schema, path="legacy_artifact.schema")
    if source_schema in {
        EVALUATION_MAPPINGS_SCHEMA,
        EMPIRICAL_FEASIBILITY_SCHEMA,
        "gentoka.inverse_control.evaluation_result/v1",
    }:
        raise EvaluationMappingError(
            "Canonical inverse-control artifacts must use their strict native loader, not legacy import."
        )
    missing = tuple(path for path in _LEGACY_REQUIRED_PATHS if not _path_present(payload, path))
    return LegacyEvaluationImport(
        source_schema=source_schema,
        source_content_sha256=canonical_content_sha256(payload),
        comparability="not_comparable" if missing else "comparable",
        missing_authority_fields=missing,
    )


def require_canonical_writer_input(value: Any) -> None:
    """Minimal writer boundary preventing a legacy import from impersonating v2."""

    serialized_legacy = (
        isinstance(value, Mapping)
        and value.get("schema") == LEGACY_IMPORT_SCHEMA
    )
    if isinstance(value, LegacyEvaluationImport) or serialized_legacy:
        raise EvaluationMappingError(
            "Legacy imports are read-only and cannot be written as canonical evaluation artifacts."
        )


__all__ = [
    "EMPIRICAL_FEASIBILITY_SCHEMA",
    "EVALUATION_MAPPINGS_SCHEMA",
    "LEGACY_IMPORT_SCHEMA",
    "EmpiricalBindingReference",
    "EmpiricalComponentReference",
    "EmpiricalFeasibilityReference",
    "EmpiricalReferenceResolution",
    "EvaluationClaims",
    "EvaluationMappingError",
    "EvaluationMappingsAuthority",
    "ForwardAssemblyValidation",
    "ForwardInputAssembly",
    "ForwardInputRoute",
    "ForwardMappingAuthority",
    "ForwardOutputAssembly",
    "ForwardOutputRoute",
    "ForwardTaskRef",
    "ForwardTensorInterface",
    "InverseBindingInterface",
    "LegacyEvaluationImport",
    "PersistenceMappingAuthority",
    "authorized_persistence_spec",
    "canonical_content_sha256",
    "import_legacy_evaluation_read_only",
    "load_empirical_feasibility_reference",
    "load_evaluation_mappings",
    "load_forward_mapping",
    "load_optional_empirical_feasibility_reference",
    "require_canonical_writer_input",
    "resolve_empirical_component",
    "validate_forward_assembly",
    "validate_mapping_authority_against_contract",
]
