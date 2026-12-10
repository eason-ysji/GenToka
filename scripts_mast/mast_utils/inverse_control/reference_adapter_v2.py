"""Fail-closed reference supervised adapter for inverse-control v2 contracts.

This module is a conformance boundary, not a model implementation.  It wraps
the existing supervised adapter only after validating the v2 semantic contract,
runtime window identities, masks, value spaces and exact tensor shapes.  The
legacy v1 adapter remains unchanged and can still be called directly.

The reference adapter deliberately declares that the current supervised loss
does not support component- or time-partial supervision.  Inference may still
generate a partial semantic target: the resulting generation mask is preserved
through native decode and therefore policy-disabled elements cannot be scored.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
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
from .schema_v2 import (
    NORMALIZED_SCHEMA_V2,
    BindingSpecV2,
    InverseTaskContractV2,
)
from .supervised_adapter import InverseControlSupervisedAdapter


ADAPTER_CAPABILITY_SCHEMA = "gentoka.inverse_control.adapter_capability/v1"
ADAPTER_EXECUTION_SCHEMA = "gentoka.inverse_control.adapter_execution/v1"
NATIVE_DECODE_SCHEMA = "gentoka.inverse_control.native_decode/v1"

_SHA256_HEX = frozenset("0123456789abcdef")
_SEMANTIC_SLOTS = ("state_history", "control_history", "goal", "control_target")


class AdapterConformanceError(ValueError):
    """Raised when a v2 contract or runtime payload exceeds adapter capability."""


def _nonempty(value: Any, *, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AdapterConformanceError(f"{path} must be a non-empty string.")
    if value != value.strip():
        raise AdapterConformanceError(f"{path} must already be stripped.")
    return value


def _sha256(value: Any, *, path: str) -> str:
    item = _nonempty(value, path=path)
    if len(item) != 64 or any(char not in _SHA256_HEX for char in item):
        raise AdapterConformanceError(f"{path} must be a lowercase SHA256 digest.")
    return item


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _payload_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    descriptor = _canonical_json({"dtype": array.dtype.str, "shape": list(array.shape)}).encode("utf-8")
    return hashlib.sha256(descriptor + b"\0" + memoryview(array).cast("B")).hexdigest()


def _bool_array(value: Any, *, shape: tuple[int, ...], path: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.bool_:
        raise AdapterConformanceError(f"{path} must have boolean dtype; implicit mask coercion is forbidden.")
    if tuple(array.shape) != shape:
        raise AdapterConformanceError(
            f"{path} shape={tuple(array.shape)} does not match declared semantic shape={shape}."
        )
    return np.array(array, dtype=bool, copy=True)


def _strict_shape(value: Sequence[int], *, path: str, allow_empty: bool = True) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{path} must be a sequence of positive integers.")
    result: list[int] = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise AdapterConformanceError(f"{path}[{index}] must be a positive integer.")
        result.append(item)
    if not allow_empty and not result:
        raise AdapterConformanceError(f"{path} must not be empty.")
    return tuple(result)


@dataclass(frozen=True)
class AdapterCapabilityDescriptorV2:
    """
    Machine-readable capabilities of one model adapter implementation.

    Machine-readable declaration of supported semantic layouts, masks and value conversion
    behavior. Static validation checks that every active binding is representable rather than
    letting the legacy codec silently reshape or ignore unsupported supervision.
    """

    adapter_id: str
    adapter_version: str
    supported_contract_schemas: tuple[str, ...]
    slot_model_roles: tuple[tuple[str, tuple[str, ...]], ...]
    supported_axis_semantics: tuple[str, ...]
    supported_value_representations: tuple[str, ...]
    semantic_transform_handling: Literal["pre_materialized_with_sha"]
    supported_normalizations: tuple[str, ...]
    target_shape_authority: Literal["explicit_binding_plan"]
    supports_partial_component_supervision: bool
    supports_partial_time_supervision: bool
    supports_partial_component_generation: bool
    supports_partial_time_generation: bool
    generated_target_conditioning: Literal[False]
    native_decode_required: Literal[True]
    schema: str = ADAPTER_CAPABILITY_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != ADAPTER_CAPABILITY_SCHEMA:
            raise AdapterConformanceError(f"Unsupported capability schema {self.schema!r}.")
        object.__setattr__(self, "adapter_id", _nonempty(self.adapter_id, path="adapter_id"))
        object.__setattr__(self, "adapter_version", _nonempty(self.adapter_version, path="adapter_version"))
        schemas = tuple(_nonempty(item, path="supported_contract_schemas") for item in self.supported_contract_schemas)
        if not schemas or len(set(schemas)) != len(schemas):
            raise AdapterConformanceError("supported_contract_schemas must be unique and non-empty.")
        object.__setattr__(self, "supported_contract_schemas", schemas)

        role_entries: list[tuple[str, tuple[str, ...]]] = []
        for slot, roles_raw in self.slot_model_roles:
            slot = _nonempty(slot, path="slot_model_roles.slot")
            roles = tuple(_nonempty(item, path=f"slot_model_roles[{slot}]") for item in roles_raw)
            if slot not in _SEMANTIC_SLOTS or not roles or len(set(roles)) != len(roles):
                raise AdapterConformanceError(f"Invalid role declaration for semantic slot {slot!r}.")
            if any(item not in ("input", "actuator", "output") for item in roles):
                raise AdapterConformanceError(f"Unsupported model role in slot_model_roles[{slot!r}].")
            role_entries.append((slot, roles))
        if {slot for slot, _ in role_entries} != set(_SEMANTIC_SLOTS):
            raise AdapterConformanceError("slot_model_roles must declare every semantic slot exactly once.")
        if len({slot for slot, _ in role_entries}) != len(role_entries):
            raise AdapterConformanceError("slot_model_roles contains duplicate semantic slots.")
        object.__setattr__(self, "slot_model_roles", tuple(sorted(role_entries)))

        axes = tuple(sorted(_nonempty(item, path="supported_axis_semantics") for item in self.supported_axis_semantics))
        if not axes or len(set(axes)) != len(axes):
            raise AdapterConformanceError("supported_axis_semantics must be unique and non-empty.")
        object.__setattr__(self, "supported_axis_semantics", axes)
        representations = tuple(
            sorted(_nonempty(item, path="supported_value_representations") for item in self.supported_value_representations)
        )
        if not representations or len(set(representations)) != len(representations):
            raise AdapterConformanceError("supported_value_representations must be unique and non-empty.")
        object.__setattr__(self, "supported_value_representations", representations)
        normalizations = tuple(
            sorted(_nonempty(item, path="supported_normalizations") for item in self.supported_normalizations)
        )
        if not normalizations or len(set(normalizations)) != len(normalizations):
            raise AdapterConformanceError("supported_normalizations must be unique and non-empty.")
        object.__setattr__(self, "supported_normalizations", normalizations)
        for path, value in (
            ("supports_partial_component_supervision", self.supports_partial_component_supervision),
            ("supports_partial_time_supervision", self.supports_partial_time_supervision),
            ("supports_partial_component_generation", self.supports_partial_component_generation),
            ("supports_partial_time_generation", self.supports_partial_time_generation),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"{path} must be boolean.")
        if self.semantic_transform_handling != "pre_materialized_with_sha":
            raise AdapterConformanceError("Reference adapter only supports pre-materialized semantic transforms.")
        if self.target_shape_authority != "explicit_binding_plan":
            raise AdapterConformanceError("Reference adapter requires explicit_binding_plan shape authority.")
        if self.generated_target_conditioning is not False:
            raise AdapterConformanceError("Generated target conditioning must be false.")
        if self.native_decode_required is not True:
            raise AdapterConformanceError("native_decode_required must be true.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "adapter_id": self.adapter_id,
            "adapter_version": self.adapter_version,
            "supported_contract_schemas": list(self.supported_contract_schemas),
            "slot_model_roles": {slot: list(roles) for slot, roles in self.slot_model_roles},
            "supported_axis_semantics": list(self.supported_axis_semantics),
            "supported_value_representations": list(self.supported_value_representations),
            "semantic_transform_handling": self.semantic_transform_handling,
            "supported_normalizations": list(self.supported_normalizations),
            "target_shape_authority": self.target_shape_authority,
            "supports_partial_component_supervision": self.supports_partial_component_supervision,
            "supports_partial_time_supervision": self.supports_partial_time_supervision,
            "supports_partial_component_generation": self.supports_partial_component_generation,
            "supports_partial_time_generation": self.supports_partial_time_generation,
            "generated_target_conditioning": self.generated_target_conditioning,
            "native_decode_required": self.native_decode_required,
        }

    def sha256(self) -> str:
        return _payload_sha256(self.to_dict())


REFERENCE_SUPERVISED_CAPABILITIES_V2 = AdapterCapabilityDescriptorV2(
    adapter_id="gentoka.reference_supervised_inverse",
    adapter_version="2.0.0",
    supported_contract_schemas=(NORMALIZED_SCHEMA_V2,),
    slot_model_roles=(
        ("state_history", ("input",)),
        ("control_history", ("actuator",)),
        ("goal", ("actuator",)),
        ("control_target", ("actuator", "output")),
    ),
    supported_axis_semantics=("scalar", "physical_component", "transform_coordinate"),
    supported_value_representations=("absolute",),
    semantic_transform_handling="pre_materialized_with_sha",
    supported_normalizations=("affine_per_semantic_element", "identity"),
    target_shape_authority="explicit_binding_plan",
    supports_partial_component_supervision=False,
    supports_partial_time_supervision=False,
    supports_partial_component_generation=True,
    supports_partial_time_generation=True,
    generated_target_conditioning=False,
    native_decode_required=True,
)


@dataclass(frozen=True)
class AffineNormalizationV2:
    """Explicit reversible normalization over semantic axes, shared over time."""

    artifact_id: str
    artifact_version: str
    artifact_sha256: str
    mean_native: np.ndarray
    scale_native: np.ndarray
    kind: Literal["affine_per_semantic_element"] = "affine_per_semantic_element"

    def __post_init__(self) -> None:
        object.__setattr__(self, "artifact_id", _nonempty(self.artifact_id, path="normalization.artifact_id"))
        object.__setattr__(
            self, "artifact_version", _nonempty(self.artifact_version, path="normalization.artifact_version")
        )
        object.__setattr__(
            self, "artifact_sha256", _sha256(self.artifact_sha256, path="normalization.artifact_sha256")
        )
        if self.kind != "affine_per_semantic_element":
            raise AdapterConformanceError(f"Unsupported normalization kind {self.kind!r}.")
        mean = np.asarray(self.mean_native, dtype=np.float64)
        scale = np.asarray(self.scale_native, dtype=np.float64)
        if mean.shape != scale.shape:
            raise AdapterConformanceError("Normalization mean and scale must have identical exact shapes.")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise AdapterConformanceError("Normalization mean/scale must be finite and scale must be positive.")
        object.__setattr__(self, "mean_native", np.array(mean, copy=True))
        object.__setattr__(self, "scale_native", np.array(scale, copy=True))

    def validate_semantic_shape(self, shape: tuple[int, ...], *, binding_id: str) -> None:
        if tuple(self.mean_native.shape) != shape:
            raise AdapterConformanceError(
                f"Normalization for {binding_id!r} has semantic shape={self.mean_native.shape}; expected={shape}."
            )

    def encode(self, values_native: np.ndarray, *, semantic_shape: tuple[int, ...]) -> np.ndarray:
        self.validate_semantic_shape(semantic_shape, binding_id="encode")
        return (values_native - self.mean_native[..., np.newaxis]) / self.scale_native[..., np.newaxis]

    def decode_batched(self, values_model: np.ndarray, *, semantic_shape: tuple[int, ...]) -> np.ndarray:
        self.validate_semantic_shape(semantic_shape, binding_id="decode")
        broadcast_shape = (1,) + semantic_shape + (1,)
        mean = self.mean_native.reshape(broadcast_shape)
        scale = self.scale_native.reshape(broadcast_shape)
        return values_model * scale + mean

    def artifact_dict(self) -> dict[str, str]:
        return {
            "artifact_id": self.artifact_id,
            "version": self.artifact_version,
            "sha256": self.artifact_sha256,
        }

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "artifact": self.artifact_dict(),
            "semantic_shape": list(self.mean_native.shape),
            "mean_native_sha256": _array_sha256(self.mean_native),
            "scale_native_sha256": _array_sha256(self.scale_native),
        }


@dataclass(frozen=True)
class BindingAdapterPlanV2:
    """
    Explicit identity/shape bridge for one semantic binding.

    ``semantic_shape`` excludes time.  ``relative_time_ticks`` and
    ``component_ids`` are mandatory even for scalar bindings (where component
    ids are the empty tuple), so neither adaptation nor decode may infer them
    from an array position.

    Plan the model/native correspondence for one binding using named semantic components, non-time
    shape and ordered relative ticks. Affine normalization applies across the semantic axes and is
    shared over the final time axis. Stable binding ID, not a model signal name, identifies
    decoding inputs.
    """

    binding_id: str
    model_name: str
    semantic_shape: tuple[int, ...]
    component_ids: tuple[str, ...]
    relative_time_ticks: np.ndarray
    semantic_transform_sha256: str | None = None
    normalization: AffineNormalizationV2 | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "binding_id", _nonempty(self.binding_id, path="binding_plan.binding_id"))
        object.__setattr__(self, "model_name", _nonempty(self.model_name, path="binding_plan.model_name"))
        semantic_shape = _strict_shape(self.semantic_shape, path="binding_plan.semantic_shape")
        object.__setattr__(self, "semantic_shape", semantic_shape)
        components = tuple(_nonempty(item, path="binding_plan.component_ids") for item in self.component_ids)
        if len(set(components)) != len(components):
            raise AdapterConformanceError("binding_plan.component_ids must be ordered and unique.")
        object.__setattr__(self, "component_ids", components)
        ticks = np.asarray(self.relative_time_ticks)
        if ticks.ndim != 1 or ticks.size == 0 or not np.issubdtype(ticks.dtype, np.integer):
            raise AdapterConformanceError("binding_plan.relative_time_ticks must be a non-empty integer vector.")
        if ticks.size > 1 and not np.all(np.diff(ticks.astype(np.int64)) > 0):
            raise AdapterConformanceError("binding_plan.relative_time_ticks must be strictly increasing.")
        object.__setattr__(self, "relative_time_ticks", np.array(ticks, dtype=np.int64, copy=True))
        if self.semantic_transform_sha256 is not None:
            object.__setattr__(
                self,
                "semantic_transform_sha256",
                _sha256(self.semantic_transform_sha256, path="binding_plan.semantic_transform_sha256"),
            )
        if self.normalization is not None:
            self.normalization.validate_semantic_shape(semantic_shape, binding_id=self.binding_id)

    @property
    def expected_shape(self) -> tuple[int, ...]:
        return self.semantic_shape + (int(self.relative_time_ticks.size),)

    @property
    def model_value_space(self) -> str:
        return "native_absolute" if self.normalization is None else "affine_normalized_absolute"

    def encode_native(self, values: np.ndarray) -> np.ndarray:
        array = np.asarray(values)
        if tuple(array.shape) != self.expected_shape:
            raise AdapterConformanceError(
                f"Binding {self.binding_id!r} values shape={array.shape}; expected exact shape={self.expected_shape}."
            )
        if self.normalization is None:
            return np.array(array, copy=True)
        return np.asarray(self.normalization.encode(array, semantic_shape=self.semantic_shape))

    def decode_batched(self, values: Any, *, num_windows: int) -> np.ndarray:
        array = np.asarray(values)
        expected = (num_windows,) + self.expected_shape
        if tuple(array.shape) != expected:
            raise AdapterConformanceError(
                f"Decoded binding {self.binding_id!r} model shape={array.shape}; expected exact shape={expected}. "
                "Reshape, squeeze and broadcast guesses are forbidden."
            )
        if self.normalization is None:
            return np.array(array, copy=True)
        return np.asarray(self.normalization.decode_batched(array, semantic_shape=self.semantic_shape))

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "binding_id": self.binding_id,
            "model_name": self.model_name,
            "semantic_shape": list(self.semantic_shape),
            "expected_shape": list(self.expected_shape),
            "component_ids": list(self.component_ids),
            "relative_time_ticks": self.relative_time_ticks.tolist(),
            "relative_time_ticks_sha256": _array_sha256(self.relative_time_ticks),
            "semantic_transform_sha256": self.semantic_transform_sha256,
            "model_value_space": self.model_value_space,
            "normalization": None if self.normalization is None else self.normalization.metadata_dict(),
        }

    def sha256(self) -> str:
        return _payload_sha256(self.metadata_dict())


def _binding_components(binding: BindingSpecV2, plan: BindingAdapterPlanV2) -> None:
    if binding.axis_semantics == "scalar":
        if plan.semantic_shape or plan.component_ids:
            raise AdapterConformanceError(
                f"Scalar binding {binding.binding_id!r} requires semantic_shape=() and component_ids=()."
            )
        return
    if binding.axis_semantics == "physical_component":
        selector = binding.component_selector
        assert selector is not None
        expected_components = tuple(selector.components)
        if plan.semantic_shape != (len(expected_components),) or plan.component_ids != expected_components:
            raise AdapterConformanceError(
                f"Physical binding {binding.binding_id!r} plan must exactly preserve ordered components "
                f"{expected_components!r}; got shape={plan.semantic_shape}, ids={plan.component_ids!r}."
            )
        return
    selector = binding.axis_selector
    assert selector is not None
    expected_count = selector.stop - selector.start
    if plan.semantic_shape != (expected_count,) or len(plan.component_ids) != expected_count:
        raise AdapterConformanceError(
            f"Transform-coordinate binding {binding.binding_id!r} requires {expected_count} explicit ordered "
            "axis IDs and an exact one-dimensional semantic shape."
        )


def _validate_plan_for_binding(
    *,
    contract: InverseTaskContractV2,
    binding: BindingSpecV2,
    plan: BindingAdapterPlanV2,
    capabilities: AdapterCapabilityDescriptorV2,
) -> None:
    if binding.axis_semantics not in capabilities.supported_axis_semantics:
        raise AdapterConformanceError(
            f"Binding {binding.binding_id!r} axis_semantics={binding.axis_semantics!r} is unsupported."
        )
    if binding.value_space.representation not in capabilities.supported_value_representations:
        raise AdapterConformanceError(
            f"Binding {binding.binding_id!r} value representation "
            f"{binding.value_space.representation!r} is unsupported."
        )
    _binding_components(binding, plan)

    transform_sha = None if binding.semantic_transform_ref is None else binding.semantic_transform_ref.sha256
    if plan.semantic_transform_sha256 != transform_sha:
        raise AdapterConformanceError(
            f"Binding {binding.binding_id!r} semantic-transform SHA does not match its explicit adapter plan."
        )

    normalization_kind = "identity" if plan.normalization is None else plan.normalization.kind
    if normalization_kind not in capabilities.supported_normalizations:
        raise AdapterConformanceError(
            f"Binding {binding.binding_id!r} normalization {normalization_kind!r} is unsupported."
        )
    contract_normalization = binding.normalization_ref
    if contract_normalization is not None:
        if plan.normalization is None:
            raise AdapterConformanceError(
                f"Binding {binding.binding_id!r} declares normalization_ref but its adapter plan is identity."
            )
        expected = contract_normalization.artifact.to_dict()
        if plan.normalization.artifact_dict() != expected:
            raise AdapterConformanceError(
                f"Binding {binding.binding_id!r} normalization artifact does not match the contract reference."
            )

    ticks = plan.relative_time_ticks
    tick_hz = contract.time.tick_hz
    effective = binding.timing.effective_interval
    exact_start = effective.start_s * tick_hz
    exact_end = effective.end_s * tick_hz
    start_tick = int(round(exact_start))
    end_tick = int(round(exact_end))
    if not math.isclose(exact_start, start_tick, rel_tol=0.0, abs_tol=1e-6):
        raise AdapterConformanceError(
            f"Binding {binding.binding_id!r} start time is not representable on contract tick_hz={tick_hz}."
        )
    if not math.isclose(exact_end, end_tick, rel_tol=0.0, abs_tol=1e-6):
        raise AdapterConformanceError(
            f"Binding {binding.binding_id!r} end time is not representable on contract tick_hz={tick_hz}."
        )
    if int(ticks[0]) != start_tick or np.any(ticks < start_tick) or np.any(ticks >= end_tick):
        raise AdapterConformanceError(
            f"Binding {binding.binding_id!r} explicit relative ticks must start at and remain inside its "
            "half-open effective interval."
        )


def validate_reference_adapter_contract_v2(
    *,
    contract: InverseTaskContractV2,
    policy_id: str,
    binding_plans: Mapping[str, BindingAdapterPlanV2],
    capabilities: AdapterCapabilityDescriptorV2 = REFERENCE_SUPERVISED_CAPABILITIES_V2,
) -> None:
    """Validate all static v2 semantics before a runtime example is touched."""

    if not isinstance(contract, InverseTaskContractV2):
        raise TypeError("Reference v2 adapter requires an InverseTaskContractV2 instance.")
    if contract.schema not in capabilities.supported_contract_schemas:
        raise AdapterConformanceError(
            f"Contract schema {contract.schema!r} is unsupported by adapter {capabilities.adapter_id!r}."
        )
    contract.validate()
    contract.policy(policy_id)
    if not isinstance(binding_plans, Mapping):
        raise TypeError("binding_plans must be a mapping keyed by binding_id.")
    expected_ids = {binding.binding_id for binding in contract.bindings}
    actual_ids = set(binding_plans)
    if actual_ids != expected_ids:
        raise AdapterConformanceError(
            f"binding_plans must exactly cover contract bindings; missing={sorted(expected_ids - actual_ids)!r}, "
            f"extra={sorted(actual_ids - expected_ids)!r}."
        )
    for binding in contract.bindings:
        plan = binding_plans[binding.binding_id]
        if not isinstance(plan, BindingAdapterPlanV2):
            raise TypeError(f"binding_plans[{binding.binding_id!r}] must be BindingAdapterPlanV2.")
        if plan.binding_id != binding.binding_id:
            raise AdapterConformanceError(
                f"binding_plans key {binding.binding_id!r} disagrees with plan.binding_id={plan.binding_id!r}."
            )
        _validate_plan_for_binding(
            contract=contract,
            binding=binding,
            plan=plan,
            capabilities=capabilities,
        )


def _quality_mask(window: Any, *, shape: tuple[int, ...], binding_id: str) -> np.ndarray:
    value = getattr(window, "quality_mask", None)
    if value is None:
        metadata = getattr(window, "metadata", None)
        if isinstance(metadata, Mapping):
            value = metadata.get("quality_mask")
    if value is None:
        raise AdapterConformanceError(
            f"Binding {binding_id!r} requires an explicit quality_mask separate from observed_mask."
        )
    return _bool_array(value, shape=shape, path=f"{binding_id}.quality_mask")


def _resolution_masks(resolution: Any, binding_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    masks = getattr(resolution, "masks", None)
    if not isinstance(masks, Mapping) or binding_id not in masks:
        raise AdapterConformanceError(f"Policy resolution has no exact mask entry for {binding_id!r}.")
    item = masks[binding_id]
    return (
        np.asarray(getattr(item, "condition_mask")),
        np.asarray(getattr(item, "supervision_mask")),
        np.asarray(getattr(item, "generation_mask")),
    )


def _partial_supervision_axes(
    *, generation: np.ndarray, supervision: np.ndarray, semantic_shape: tuple[int, ...]
) -> tuple[bool, bool]:
    """Return whether supervision is partial over component and/or time axes."""

    if not np.any(generation):
        return False, False
    effective = supervision & generation
    rows = effective.reshape((-1, effective.shape[-1]))
    generated_rows = generation.reshape((-1, generation.shape[-1]))
    generated_components = np.any(generated_rows, axis=-1)
    supervised_components = np.any(rows, axis=-1)
    component_partial = bool(
        semantic_shape
        and rows.shape[0] > 1
        and (
            np.any(generated_components & ~supervised_components)
            or (np.any(generated_components) and np.any(~generated_components))
        )
    )
    within_component_hole = np.any(
        generated_components[:, np.newaxis]
        & supervised_components[:, np.newaxis]
        & generated_rows
        & ~rows
    )
    scalar_or_all_missing = rows.shape[0] == 1 and np.any(generated_rows & ~rows)
    time_partial = bool(within_component_hole or scalar_or_all_missing)
    return component_partial, time_partial


def _runtime_ticks(relative_times: Any, *, tick_hz: int, binding_id: str) -> np.ndarray:
    times = np.asarray(relative_times, dtype=np.float64)
    if times.ndim != 1 or not np.all(np.isfinite(times)):
        raise AdapterConformanceError(f"Binding {binding_id!r} relative_times must be a finite rank-one vector.")
    exact = times * tick_hz
    ticks = np.rint(exact).astype(np.int64)
    if not np.allclose(exact, ticks, rtol=0.0, atol=1e-6):
        raise AdapterConformanceError(
            f"Binding {binding_id!r} runtime times are not representable on contract tick_hz={tick_hz}."
        )
    return ticks


def _metadata_identity(
    *, binding: BindingSpecV2, plan: BindingAdapterPlanV2, window: Any
) -> Mapping[str, Any]:
    metadata = getattr(window, "metadata", None)
    if not isinstance(metadata, Mapping):
        raise AdapterConformanceError(f"Binding {binding.binding_id!r} runtime metadata must be a mapping.")
    required = {"native_units", "value_representation", "component_ids", "semantic_transform_sha256", "dt"}
    missing = sorted(required.difference(metadata))
    if missing:
        raise AdapterConformanceError(
            f"Binding {binding.binding_id!r} metadata is missing explicit semantic fields {missing!r}."
        )
    if metadata["native_units"] != binding.value_space.native_units:
        raise AdapterConformanceError(f"Binding {binding.binding_id!r} runtime native units do not match contract.")
    if metadata["value_representation"] != binding.value_space.representation:
        raise AdapterConformanceError(
            f"Binding {binding.binding_id!r} runtime value representation does not match contract."
        )
    component_ids = tuple(metadata["component_ids"])
    if component_ids != plan.component_ids:
        raise AdapterConformanceError(
            f"Binding {binding.binding_id!r} runtime component/axis IDs do not match explicit adapter plan."
        )
    if metadata["semantic_transform_sha256"] != plan.semantic_transform_sha256:
        raise AdapterConformanceError(
            f"Binding {binding.binding_id!r} runtime semantic-transform SHA does not match explicit plan."
        )
    dt = float(metadata["dt"])
    if not math.isfinite(dt) or dt <= 0:
        raise AdapterConformanceError(f"Binding {binding.binding_id!r} metadata.dt must be finite and positive.")
    return metadata


def _clone_with_model_values(window: Any, values: np.ndarray, metadata: Mapping[str, Any]) -> Any:
    # Use a structural envelope instead of mutating/copying a concrete window
    # dataclass.  This keeps the boundary compatible with frozen v2
    # materializer records while exposing only fields consumed by the legacy
    # supervised adapter.
    return SimpleNamespace(
        binding_id=getattr(window, "binding_id"),
        slot=getattr(window, "slot"),
        signal=getattr(window, "signal"),
        group=getattr(window, "group"),
        values=np.array(values, copy=True),
        observed_mask=np.array(getattr(window, "observed_mask"), dtype=bool, copy=True),
        relative_times=np.array(getattr(window, "relative_times"), dtype=np.float64, copy=True),
        metadata=copy.deepcopy(dict(metadata)),
    )


@dataclass(frozen=True)
class _PreparedExampleV2:
    example: Any
    canonical_values: tuple[tuple[str, np.ndarray], ...]
    quality_masks: tuple[tuple[str, np.ndarray], ...]

    def canonical_value(self, binding_id: str) -> np.ndarray:
        return dict(self.canonical_values)[binding_id]

    def quality_mask(self, binding_id: str) -> np.ndarray:
        return dict(self.quality_masks)[binding_id]


def _prepare_runtime_example(
    *,
    contract: InverseTaskContractV2,
    policy_id: str,
    binding_plans: Mapping[str, BindingAdapterPlanV2],
    capabilities: AdapterCapabilityDescriptorV2,
    example: Any,
    resolution: Any,
) -> _PreparedExampleV2:
    """
    Validate exact runtime slot coverage, binding identity, metadata, masks, native shape and time
    grid against the static plans. Check condition/supervision/generation separation and adapter
    capabilities; construct a model-value envelope without mutating the semantic example. Keep
    native values separate for evaluation and decoding provenance.
    """
    # 1) Check the envelope-level identity and acceptance before trusting its contents.
    if getattr(example, "task_id", None) != contract.task_id:
        raise AdapterConformanceError("Runtime example task_id does not match the v2 contract.")
    if getattr(example, "task_revision", None) != contract.revision:
        raise AdapterConformanceError("Runtime example task_revision does not match the v2 contract.")
    if getattr(example, "contract_hash", None) != contract.sha256():
        raise AdapterConformanceError("Runtime example contract_hash does not match the normalized v2 contract.")
    if not bool(getattr(resolution, "accepted", False)):
        raise AdapterConformanceError("Rejected policy resolutions cannot be adapted.")
    resolution_policy = getattr(resolution, "policy_id", getattr(resolution, "policy_name", None))
    if resolution_policy != policy_id:
        raise AdapterConformanceError("Runtime policy resolution does not match the configured opaque policy_id.")
    mode = getattr(resolution, "mode", None)
    if mode not in ("train", "inference"):
        raise AdapterConformanceError("Runtime policy mode must be 'train' or 'inference'.")

    # The structural slot and mask maps must cover the same binding IDs as the contract.
    slots = getattr(example, "slots", None)
    if not isinstance(slots, Mapping) or set(slots) != set(_SEMANTIC_SLOTS):
        raise AdapterConformanceError("Runtime example must contain exactly the four semantic slots.")
    expected_by_slot = {
        slot: {binding.binding_id for binding in contract.bindings if binding.slot == slot}
        for slot in _SEMANTIC_SLOTS
    }
    for slot in _SEMANTIC_SLOTS:
        group = slots[slot]
        if not isinstance(group, Mapping) or set(group) != expected_by_slot[slot]:
            raise AdapterConformanceError(
                f"Runtime slot {slot!r} must exactly cover contract bindings; "
                f"expected={sorted(expected_by_slot[slot])!r}, actual={sorted(group) if isinstance(group, Mapping) else None!r}."
            )
    mask_mapping = getattr(resolution, "masks", None)
    if not isinstance(mask_mapping, Mapping) or set(mask_mapping) != {item.binding_id for item in contract.bindings}:
        raise AdapterConformanceError("Policy resolution masks must exactly cover all contract bindings.")

    policy = contract.policy(policy_id)
    prepared_slots: dict[str, dict[str, Any]] = {slot: {} for slot in _SEMANTIC_SLOTS}
    canonical_values: list[tuple[str, np.ndarray]] = []
    quality_masks: list[tuple[str, np.ndarray]] = []

    # 2) Validate every declared binding, including disabled ones, rather than checking
    # only the arrays that happen to become model inputs.
    for binding in contract.bindings:
        plan = binding_plans[binding.binding_id]
        window = slots[binding.slot][binding.binding_id]
        for path, actual, expected in (
            ("binding_id", getattr(window, "binding_id", None), binding.binding_id),
            ("slot", getattr(window, "slot", None), binding.slot),
            ("group", getattr(window, "group", None), binding.group),
        ):
            if actual != expected:
                raise AdapterConformanceError(
                    f"Binding {binding.binding_id!r} runtime {path}={actual!r}; expected={expected!r}."
                )
        signal = getattr(window, "signal", None)
        if getattr(signal, "canonical_name", None) != binding.signal.canonical_name:
            raise AdapterConformanceError(f"Binding {binding.binding_id!r} runtime signal identity is inconsistent.")

        values = np.asarray(getattr(window, "values", None))
        if tuple(values.shape) != plan.expected_shape:
            raise AdapterConformanceError(
                f"Binding {binding.binding_id!r} runtime shape={values.shape}; explicit plan={plan.expected_shape}. "
                "Target shape guessing is forbidden."
            )
        observed = _bool_array(
            getattr(window, "observed_mask", None),
            shape=plan.expected_shape,
            path=f"{binding.binding_id}.observed_mask",
        )
        quality = _quality_mask(window, shape=plan.expected_shape, binding_id=binding.binding_id)
        condition_raw, supervision_raw, generation_raw = _resolution_masks(resolution, binding.binding_id)
        condition = _bool_array(condition_raw, shape=plan.expected_shape, path=f"{binding.binding_id}.condition_mask")
        supervision = _bool_array(
            supervision_raw, shape=plan.expected_shape, path=f"{binding.binding_id}.supervision_mask"
        )
        generation = _bool_array(
            generation_raw, shape=plan.expected_shape, path=f"{binding.binding_id}.generation_mask"
        )
        # 3) Establish the element support algebra. Conditions are valid observations,
        # supervision must also be requested, and conditions and generation are disjoint.
        valid_semantic = observed & quality
        if np.any(valid_semantic & ~np.isfinite(values)):
            raise AdapterConformanceError(
                f"Binding {binding.binding_id!r} contains NaN/Inf on observed & quality-valid elements."
            )
        if np.any(condition & ~valid_semantic):
            raise AdapterConformanceError(
                f"Binding {binding.binding_id!r} condition_mask exceeds observed & quality."
            )
        if np.any(supervision & ~(valid_semantic & generation)):
            raise AdapterConformanceError(
                f"Binding {binding.binding_id!r} supervision_mask exceeds observed & quality & generation."
            )
        if np.any(condition & generation):
            raise AdapterConformanceError(
                f"Binding {binding.binding_id!r} has condition/generation leakage."
            )

        # History and goals can condition the model; generated future actions follow the output-only path.
        if binding.slot in ("state_history", "control_history"):
            if np.any(supervision) or np.any(generation):
                raise AdapterConformanceError(f"History binding {binding.binding_id!r} cannot be a target.")
        elif binding.slot == "goal":
            enabled = binding.group in policy.goal.enabled_groups
            if np.any(supervision) or np.any(generation) or (not enabled and np.any(condition)):
                raise AdapterConformanceError(f"Goal binding {binding.binding_id!r} violates structured policy axes.")
        else:
            generated = binding.group in policy.control.generated_groups
            known = binding.group in policy.control.known_future_groups
            if generated:
                if np.any(condition) or not np.any(generation):
                    raise AdapterConformanceError(
                        f"Generated future action {binding.binding_id!r} must be output-only and non-empty."
                    )
                if mode == "train":
                    component_partial, time_partial = _partial_supervision_axes(
                        generation=generation,
                        supervision=supervision,
                        semantic_shape=plan.semantic_shape,
                    )
                    if component_partial and not capabilities.supports_partial_component_supervision:
                        raise AdapterConformanceError(
                            f"Generated target {binding.binding_id!r} has unsupported partial component supervision."
                        )
                    if time_partial and not capabilities.supports_partial_time_supervision:
                        raise AdapterConformanceError(
                            f"Generated target {binding.binding_id!r} has unsupported partial time supervision."
                        )
                    if not np.array_equal(supervision, generation):
                        raise AdapterConformanceError(
                            f"Generated target {binding.binding_id!r} training supervision must exactly match generation."
                        )
                elif np.any(supervision):
                    raise AdapterConformanceError("Inference resolutions must not carry supervision labels.")
                flat_generation = generation.reshape((-1, generation.shape[-1]))
                component_generation_partial = plan.semantic_shape and not np.all(flat_generation)
                time_generation_partial = bool(np.any(np.any(flat_generation, axis=0) & ~np.all(flat_generation, axis=0)))
                if component_generation_partial and not capabilities.supports_partial_component_generation:
                    raise AdapterConformanceError(
                        f"Generated target {binding.binding_id!r} has unsupported partial component generation."
                    )
                if time_generation_partial and not capabilities.supports_partial_time_generation:
                    raise AdapterConformanceError(
                        f"Generated target {binding.binding_id!r} has unsupported partial time generation."
                    )
            elif known:
                if np.any(generation) or np.any(supervision):
                    raise AdapterConformanceError(
                        f"Known-future action {binding.binding_id!r} cannot be generated or supervised."
                    )
            elif np.any(condition) or np.any(generation) or np.any(supervision):
                raise AdapterConformanceError(
                    f"Policy-disabled future action {binding.binding_id!r} must have all masks disabled."
                )

        # 4) Match physical identity and exact time grid before applying the plan normalization.
        metadata = _metadata_identity(binding=binding, plan=plan, window=window)
        ticks = _runtime_ticks(
            getattr(window, "relative_times", None),
            tick_hz=contract.time.tick_hz,
            binding_id=binding.binding_id,
        )
        if not np.array_equal(ticks, plan.relative_time_ticks):
            raise AdapterConformanceError(
                f"Binding {binding.binding_id!r} runtime time grid does not match explicit adapter plan."
            )
        # Pass encoded values to the model-facing envelope while retaining native values for evaluation.
        model_values = plan.encode_native(values)
        model_metadata = copy.deepcopy(dict(metadata))
        model_metadata.update(
            {
                "model_name": plan.model_name,
                "values_shape": plan.semantic_shape if plan.semantic_shape else (1,),
                "adapter_model_value_space": plan.model_value_space,
                "adapter_normalization_sha256": None
                if plan.normalization is None
                else plan.normalization.artifact_sha256,
                "adapter_binding_plan_sha256": plan.sha256(),
            }
        )
        prepared_slots[binding.slot][binding.binding_id] = _clone_with_model_values(
            window, model_values, model_metadata
        )
        canonical_values.append((binding.binding_id, np.array(values, copy=True)))
        quality_masks.append((binding.binding_id, quality))

    # 5) Supply a separate model-space example while retaining native values and masks.
    prepared_example = copy.copy(example)
    prepared_example.slots = prepared_slots
    return _PreparedExampleV2(
        example=prepared_example,
        canonical_values=tuple(canonical_values),
        quality_masks=tuple(quality_masks),
    )


@dataclass(frozen=True)
class NativeDecodeRecordV2:
    binding_id: str
    model_name: str
    model_batch_shape: tuple[int, ...]
    native_batch_shape: tuple[int, ...]
    native_unit: str
    component_ids: tuple[str, ...]
    relative_time_ticks_sha256: str
    semantic_transform_sha256: str | None
    model_value_space: str
    normalization_artifact_sha256: str | None
    adapter_capability_sha256: str
    binding_plan_sha256: str
    schema: str = NATIVE_DECODE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != NATIVE_DECODE_SCHEMA:
            raise AdapterConformanceError(f"Unsupported native decode schema {self.schema!r}.")
        _nonempty(self.binding_id, path="decode.binding_id")
        _nonempty(self.model_name, path="decode.model_name")
        _strict_shape(self.model_batch_shape, path="decode.model_batch_shape", allow_empty=False)
        _strict_shape(self.native_batch_shape, path="decode.native_batch_shape", allow_empty=False)
        _nonempty(self.native_unit, path="decode.native_unit")
        _sha256(self.relative_time_ticks_sha256, path="decode.relative_time_ticks_sha256")
        if self.semantic_transform_sha256 is not None:
            _sha256(self.semantic_transform_sha256, path="decode.semantic_transform_sha256")
        if self.normalization_artifact_sha256 is not None:
            _sha256(self.normalization_artifact_sha256, path="decode.normalization_artifact_sha256")
        _sha256(self.adapter_capability_sha256, path="decode.adapter_capability_sha256")
        _sha256(self.binding_plan_sha256, path="decode.binding_plan_sha256")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "binding_id": self.binding_id,
            "model_name": self.model_name,
            "model_batch_shape": list(self.model_batch_shape),
            "native_batch_shape": list(self.native_batch_shape),
            "native_unit": self.native_unit,
            "native_value_space": "native_absolute",
            "component_ids": list(self.component_ids),
            "relative_time_ticks_sha256": self.relative_time_ticks_sha256,
            "semantic_transform_sha256": self.semantic_transform_sha256,
            "model_value_space": self.model_value_space,
            "normalization_artifact_sha256": self.normalization_artifact_sha256,
            "adapter_capability_sha256": self.adapter_capability_sha256,
            "binding_plan_sha256": self.binding_plan_sha256,
        }


@dataclass(frozen=True)
class DecodedPredictionBundleV2:
    """Evaluator-ready bundle plus complete, hashable native-decode provenance."""

    prediction_bundle: PredictionBundle
    decode_records: tuple[NativeDecodeRecordV2, ...]
    adapter_capability: AdapterCapabilityDescriptorV2

    def __post_init__(self) -> None:
        records = tuple(sorted(self.decode_records, key=lambda item: item.binding_id))
        if {item.binding_id for item in records} != {
            item.binding_id for item in self.prediction_bundle.bindings
        }:
            raise AdapterConformanceError("Native decode records must exactly cover PredictionBundle bindings.")
        if any(item.adapter_capability_sha256 != self.adapter_capability.sha256() for item in records):
            raise AdapterConformanceError("Native decode record capability SHA mismatch.")
        object.__setattr__(self, "decode_records", records)

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "schema": ADAPTER_EXECUTION_SCHEMA,
            "prediction_bundle_sha256": self.prediction_bundle.sha256(),
            "adapter_capability": self.adapter_capability.to_dict(),
            "adapter_capability_sha256": self.adapter_capability.sha256(),
            "native_decode": {item.binding_id: item.to_dict() for item in self.decode_records},
        }

    def sha256(self) -> str:
        return _payload_sha256(self.metadata_dict())


class ReferenceSupervisedAdapterV2:
    """
    Strict v2 wrapper around :class:`InverseControlSupervisedAdapter`.

    The strict v2 wrapper validates plans and policy before calling the existing supervised
    adapter. On each example it validates runtime identity, axes, exact shape and mask support,
    then converts native values into model space and hands off the structural envelope. The inverse
    decode operation uses the same plans in reverse to create evaluator-ready bundles.
    """

    def __init__(
        self,
        *,
        contract: InverseTaskContractV2,
        policy_id: str,
        binding_plans: Mapping[str, BindingAdapterPlanV2],
        chunk_length_sec: float,
        stride_sec: float | None = None,
        capabilities: AdapterCapabilityDescriptorV2 = REFERENCE_SUPERVISED_CAPABILITIES_V2,
    ) -> None:
        validate_reference_adapter_contract_v2(
            contract=contract,
            policy_id=policy_id,
            binding_plans=binding_plans,
            capabilities=capabilities,
        )
        self.contract = contract
        self.policy_id = policy_id
        self.binding_plans = dict(binding_plans)
        self.capabilities = capabilities
        self._legacy_adapter = InverseControlSupervisedAdapter(
            chunk_length_sec=chunk_length_sec,
            stride_sec=stride_sec,
        )

    def __call__(self, example: Any, resolution: Any, *, window_index: int | str = 0) -> dict[str, Any]:
        """
        Accept one structural semantic example/resolution pair, verify conformance and normalize
        values before compiling model chunks and target arrays with the legacy adapter. Pass only
        policy-authorized conditions; target truth remains isolated in output bindings.
        """
        prepared = _prepare_runtime_example(
            contract=self.contract,
            policy_id=self.policy_id,
            binding_plans=self.binding_plans,
            capabilities=self.capabilities,
            example=example,
            resolution=resolution,
        )
        window = self._legacy_adapter(prepared.example, resolution, window_index=window_index)

        generated_binding_ids = {
            binding.binding_id
            for binding in self.contract.bindings
            if binding.slot == "control_target"
            and binding.group in self.contract.policy(self.policy_id).control.generated_groups
        }
        conditioned_binding_ids = {
            details["binding_id"]
            for chunks in window["chunks"].values()
            for chunk in chunks
            for details in chunk["signal_bindings"].values()
        }
        leaked = sorted(generated_binding_ids.intersection(conditioned_binding_ids))
        if leaked:
            raise AdapterConformanceError(f"Generated future actions leaked into model conditions: {leaked!r}.")

        for binding in self.contract.bindings:
            binding_id = binding.binding_id
            plan = self.binding_plans[binding_id]
            audit = window["inverse_control"]["bindings"][binding_id]
            audit.update(
                {
                    "quality_mask": prepared.quality_mask(binding_id),
                    "native_units": binding.value_space.native_units,
                    "canonical_value_space": binding.value_space.representation,
                    "component_ids": plan.component_ids,
                    "relative_time_ticks": plan.relative_time_ticks.copy(),
                    "semantic_transform_sha256": plan.semantic_transform_sha256,
                    "adapter_binding_plan_sha256": plan.sha256(),
                    "adapter_model_value_space": plan.model_value_space,
                }
            )
            if binding.slot != "control_target" or audit["model_role"] != "output":
                continue
            # Store both model-target and native-target versions without conflating their value spaces.
            output = window["output"][plan.model_name]
            output["model_target"] = None if output["values"] is None else np.array(output["values"], copy=True)
            output["native_target"] = prepared.canonical_value(binding_id)
            output["quality_mask"] = prepared.quality_mask(binding_id)
            output["component_ids"] = plan.component_ids
            output["relative_time_ticks"] = plan.relative_time_ticks.copy()
            output["native_units"] = binding.value_space.native_units
            output["canonical_value_space"] = "native_absolute"
            output["adapter_model_value_space"] = plan.model_value_space
            output["adapter_binding_plan_sha256"] = plan.sha256()

        policy = self.contract.policy(self.policy_id)
        window["inverse_control"]["v2_conformance"] = {
            "schema": ADAPTER_EXECUTION_SCHEMA,
            "task_ref": {
                "task_id": self.contract.task_id,
                "revision": self.contract.revision,
                "contract_sha256": self.contract.sha256(),
            },
            "policy_id": self.policy_id,
            "policy_axes": policy.axes.to_dict(),
            "adapter_capability_sha256": self.capabilities.sha256(),
            "binding_plan_sha256": {
                binding_id: self.binding_plans[binding_id].sha256()
                for binding_id in sorted(self.binding_plans)
            },
        }
        return window

    def decode_prediction_bundle(
        self,
        *,
        adapted_windows: Sequence[Mapping[str, Any]],
        model_outputs: Mapping[str, Any],
        prediction_valid_masks: Mapping[str, Any],
        applicability_masks: Mapping[str, Any],
        cohort: WindowCohortManifest,
        producer: PredictionProducer,
        bundle_id: str,
    ) -> DecodedPredictionBundleV2:
        """
        Decode exact model-space tensors into an evaluator-ready native bundle.

        Inputs are keyed by semantic ``binding_id`` rather than model signal
        name.  Every shape and every score-relevant mask is mandatory; the
        decoder never reshapes, broadcasts or supplies an implicit all-true
        mask.

        Require exact generated binding key coverage plus aligned cohort and layout. Validate
        prediction shape and requested/valid masks; apply the plan's inverse affine mapping to
        recover native values. Known future controls are not prediction outputs. Return a native
        PredictionBundle with per-binding decode evidence and content provenance, not a model-space
        metric.
        """

        windows = tuple(adapted_windows)
        if len(windows) != cohort.accepted_windows:
            raise AdapterConformanceError(
                f"adapted_windows N={len(windows)} does not match cohort N={cohort.accepted_windows}."
            )
        expected_task_ref = TaskContractRef(
            task_id=self.contract.task_id,
            revision=self.contract.revision,
            contract_sha256=self.contract.sha256(),
        )
        if cohort.task_ref != expected_task_ref:
            raise AdapterConformanceError("Cohort task reference does not match this adapter contract.")
        generated_bindings = tuple(
            binding
            for binding in self.contract.bindings
            if binding.slot == "control_target"
            and binding.group in self.contract.policy(self.policy_id).control.generated_groups
        )
        expected_ids = {item.binding_id for item in generated_bindings}
        # Only generated bindings are valid decode inputs; known future signals remain conditions.
        for name, mapping in (
            ("model_outputs", model_outputs),
            ("prediction_valid_masks", prediction_valid_masks),
            ("applicability_masks", applicability_masks),
        ):
            if not isinstance(mapping, Mapping) or set(mapping) != expected_ids:
                raise AdapterConformanceError(
                    f"{name} must exactly cover generated binding IDs; expected={sorted(expected_ids)!r}."
                )

        prediction_bindings: list[PredictionBinding] = []
        records: list[NativeDecodeRecordV2] = []
        capability_sha = self.capabilities.sha256()
        for binding in generated_bindings:
            binding_id = binding.binding_id
            plan = self.binding_plans[binding_id]
            expected_batch_shape = (len(windows),) + plan.expected_shape
            valid = _bool_array(
                prediction_valid_masks[binding_id],
                shape=expected_batch_shape,
                path=f"prediction_valid_masks[{binding_id!r}]",
            )
            applicability = _bool_array(
                applicability_masks[binding_id],
                shape=expected_batch_shape,
                path=f"applicability_masks[{binding_id!r}]",
            )
            native = plan.decode_batched(model_outputs[binding_id], num_windows=len(windows))

            generation_rows: list[np.ndarray] = []
            # Recover generation and quality masks from the checked adaptation audit rather than fabricating them.
            quality_rows: list[np.ndarray] = []
            for index, window in enumerate(windows):
                try:
                    conformance = window["inverse_control"]["v2_conformance"]
                    audit = window["inverse_control"]["bindings"][binding_id]
                except (KeyError, TypeError) as exc:
                    raise AdapterConformanceError(
                        f"adapted_windows[{index}] lacks v2 adapter conformance metadata."
                    ) from exc
                if (
                    conformance.get("task_ref") != expected_task_ref.to_dict()
                    or conformance.get("policy_id") != self.policy_id
                    or conformance.get("adapter_capability_sha256") != capability_sha
                    or conformance.get("binding_plan_sha256", {}).get(binding_id) != plan.sha256()
                ):
                    raise AdapterConformanceError(
                        f"adapted_windows[{index}] task/policy/adapter identity mismatch."
                    )
                generation_rows.append(
                    _bool_array(
                        audit["generation_mask"],
                        shape=plan.expected_shape,
                        path=f"adapted_windows[{index}].{binding_id}.generation_mask",
                    )
                )
                quality_rows.append(
                    _bool_array(
                        audit["quality_mask"],
                        shape=plan.expected_shape,
                        path=f"adapted_windows[{index}].{binding_id}.quality_mask",
                    )
                )
            generation = np.stack(generation_rows, axis=0)
            quality = np.stack(quality_rows, axis=0)
            if np.any(valid & ~generation):
                raise AdapterConformanceError(
                    f"Prediction validity for {binding_id!r} includes policy-disabled elements."
                )
            if not np.all(np.isfinite(native[valid])):
                raise AdapterConformanceError(
                    f"Native decode for {binding_id!r} produced NaN/Inf on prediction-valid elements."
                )

            prediction_bindings.append(
                PredictionBinding(
                    binding_id=binding_id,
                    canonical_signal=binding.signal.canonical_name,
                    native_unit=binding.value_space.native_units,
                    component_ids=plan.component_ids,
                    relative_time_ticks=plan.relative_time_ticks,
                    point_prediction=native,
                    prediction_valid_mask=valid,
                    generation_mask=generation,
                    quality_mask=quality,
                    applicability_mask=applicability,
                    semantic_transform_sha256=plan.semantic_transform_sha256,
                )
            )
            records.append(
                NativeDecodeRecordV2(
                    binding_id=binding_id,
                    model_name=plan.model_name,
                    model_batch_shape=expected_batch_shape,
                    native_batch_shape=tuple(native.shape),
                    native_unit=binding.value_space.native_units,
                    component_ids=plan.component_ids,
                    relative_time_ticks_sha256=_array_sha256(plan.relative_time_ticks),
                    semantic_transform_sha256=plan.semantic_transform_sha256,
                    model_value_space=plan.model_value_space,
                    normalization_artifact_sha256=None
                    if plan.normalization is None
                    else plan.normalization.artifact_sha256,
                    adapter_capability_sha256=capability_sha,
                    binding_plan_sha256=plan.sha256(),
                )
            )

        policy = self.contract.policy(self.policy_id)
        bundle = PredictionBundle(
            bundle_id=bundle_id,
            task_ref=expected_task_ref,
            cohort=cohort,
            policy_id=self.policy_id,
            policy_axes=PolicyAxesRef(
                goal=policy.axes.goal,
                target=policy.axes.target,
                selection=policy.axes.selection,
            ),
            producer=producer,
            bindings=tuple(prediction_bindings),
        )
        return DecodedPredictionBundleV2(
            prediction_bundle=bundle,
            decode_records=tuple(records),
            adapter_capability=self.capabilities,
        )


__all__ = [
    "ADAPTER_CAPABILITY_SCHEMA",
    "ADAPTER_EXECUTION_SCHEMA",
    "NATIVE_DECODE_SCHEMA",
    "AdapterCapabilityDescriptorV2",
    "AdapterConformanceError",
    "AffineNormalizationV2",
    "BindingAdapterPlanV2",
    "DecodedPredictionBundleV2",
    "NativeDecodeRecordV2",
    "REFERENCE_SUPERVISED_CAPABILITIES_V2",
    "ReferenceSupervisedAdapterV2",
    "validate_reference_adapter_contract_v2",
]
