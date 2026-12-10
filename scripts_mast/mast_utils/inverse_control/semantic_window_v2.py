"""Model-independent semantic window materialization for Task 5 v2.

The normalized :class:`~.schema_v2.InverseTaskContractV2` is the only source
of binding, timing and policy semantics in this module.  Model names,
normalization, codecs and loss behavior deliberately do not appear here.

Input signal records are mappings with ``time``, ``values`` and ``metadata``.
The time axis is always last.  A present record must additionally expose an
explicit boolean ``presence_mask`` and either an explicit boolean
``quality_mask`` qualified by the binding quality-rule SHA, or a caller-owned
quality callback.  This is intentionally stricter than the historical v1
builder: a finite value is not silently treated as both present and good.

Physical-component records carry ordered ``metadata.component_ids``.  Exact
contract names are selected and reordered; aliases are accepted only through
an explicit one-to-one raw-name -> canonical-name mapping.  Transform-space
records must already carry the contract transform SHA, axis identity and axis
order, unless an explicit binding callback materializes them first.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .schema_v2 import (
    SEMANTIC_SLOTS_V2,
    AvailabilityRequirementV2,
    BindingSpecV2,
    InverseTaskContractV2,
)
from .timing import interval_for as canonical_interval_for
from .windowing import (
    _nearest_source_indices,
    _num_steps,
    _resolve_dt,
    _validate_series,
)

SEMANTIC_WINDOW_SCHEMA_V2 = "gentoka.inverse_control.semantic_window/v2"
SEMANTIC_EXAMPLE_SCHEMA_V2 = "gentoka.inverse_control.semantic_example/v2"
POLICY_RESOLUTION_SCHEMA_V2 = "gentoka.inverse_control.policy_resolution/v2"
TIME_GRID_AUTHORITY_SCHEMA_V2 = "gentoka.inverse_control.time_grid/v1"
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1

SemanticTransformCallbackV2 = Callable[..., Mapping[str, Any]]
QualityCallbackV2 = Callable[..., np.ndarray]


class SemanticMaterializationError(ValueError):
    """Raised when raw data cannot be mapped to the exact v2 semantics."""


def _finite_positive(value: Any, *, path: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{path} must be a finite positive number.")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{path} must be a finite positive number.") from exc
    if not math.isfinite(result) or result <= 0:
        raise SemanticMaterializationError(f"{path} must be a finite positive number.")
    return result


def _nonempty(value: Any, *, path: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise SemanticMaterializationError(
            f"{path} must be a stripped non-empty string."
        )
    return value


def _sha256(value: Any, *, path: str) -> str:
    digest = _nonempty(value, path=path)
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise SemanticMaterializationError(f"{path} must be a lowercase SHA256 digest.")
    return digest


@dataclass(frozen=True)
class TimeGridAuthorityV2:
    """
    Qualified sampling authority resolved from a content-addressed manifest.

    The manifest format is independent of a particular Task 5 instance.  A
    binding override takes precedence over a canonical-signal declaration,
    which in turn takes precedence over the manifest default.  The resulting
    period is always checked against raw metadata; it is never inferred from
    array length or hard-coded by this builder.

    Interpret a pinned time-grid manifest, with integer ticks and a qualified sampling authority
    for each binding. The manifest digest ties the sample grid to a particular task contract.
    Materialization and adapter plans must agree on these exact canonical ticks even if source
    timestamps contain floating-point offsets.
    """

    artifact_id: str
    artifact_version: str
    artifact_sha256: str
    tick_hz: int
    candidate_origin_s: float
    candidate_stride_s: float
    default_sample_period_s: float
    default_tolerance_s: float
    signal_sample_periods: tuple[tuple[str, float], ...]
    binding_overrides: tuple[tuple[str, tuple[float, float]], ...]
    alignment: str
    boundary: str
    schema: str = TIME_GRID_AUTHORITY_SCHEMA_V2

    @classmethod
    def from_json_bytes(cls, value: bytes | bytearray) -> "TimeGridAuthorityV2":
        """Parse manifest bytes and bind the authority to their exact SHA."""

        if not isinstance(value, (bytes, bytearray)):
            raise TypeError("time-grid manifest bytes must be bytes or bytearray.")
        payload = bytes(value)
        try:
            decoded = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SemanticMaterializationError(
                "time-grid manifest bytes are not valid JSON."
            ) from exc
        if not isinstance(decoded, Mapping):
            raise SemanticMaterializationError(
                "time-grid manifest JSON root must be a mapping."
            )
        return cls.from_manifest(
            decoded,
            artifact_sha256=hashlib.sha256(payload).hexdigest(),
        )

    @classmethod
    def from_manifest(
        cls,
        value: Mapping[str, Any],
        *,
        artifact_sha256: str,
    ) -> "TimeGridAuthorityV2":
        """
        Parse and validate manifest identity, tick/cadence declarations and per-binding timing
        support. Expose a typed timing authority used both for candidate cut construction and
        relative-grid materialization, rather than re-inferring at every shot.
        """
        if not isinstance(value, Mapping):
            raise TypeError("time-grid manifest must be a mapping.")
        schema = _nonempty(value.get("schema"), path="time_grid.schema")
        if schema != TIME_GRID_AUTHORITY_SCHEMA_V2:
            raise SemanticMaterializationError(
                f"Unsupported time-grid schema {schema!r}; expected {TIME_GRID_AUTHORITY_SCHEMA_V2!r}."
            )
        canonical_tick = value.get("canonical_tick")
        sampling = value.get("sampling")
        candidate = value.get("candidate_cut_grid")
        groups = value.get("signal_sample_periods")
        if not all(
            isinstance(item, Mapping)
            for item in (canonical_tick, sampling, candidate, groups)
        ):
            raise SemanticMaterializationError(
                "time-grid manifest requires canonical_tick, candidate_cut_grid, sampling and signal_sample_periods mappings."
            )
        assert isinstance(canonical_tick, Mapping)
        assert isinstance(sampling, Mapping)
        assert isinstance(candidate, Mapping)
        assert isinstance(groups, Mapping)
        tick_hz_raw = canonical_tick.get("tick_hz")
        if (
            isinstance(tick_hz_raw, bool)
            or not isinstance(tick_hz_raw, int)
            or tick_hz_raw <= 0
        ):
            raise SemanticMaterializationError(
                "time_grid.canonical_tick.tick_hz must be a positive integer."
            )
        tick_hz = tick_hz_raw
        candidate_stride = _finite_positive(
            candidate.get("stride_s"), path="time_grid.candidate_cut_grid.stride_s"
        )
        candidate_origin_raw = candidate.get("origin_s")
        if isinstance(candidate_origin_raw, bool):
            raise TypeError("time_grid.candidate_cut_grid.origin_s must be a finite number.")
        try:
            candidate_origin = float(candidate_origin_raw)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "time_grid.candidate_cut_grid.origin_s must be a finite number."
            ) from exc
        if not math.isfinite(candidate_origin):
            raise SemanticMaterializationError(
                "time_grid.candidate_cut_grid.origin_s must be finite."
            )
        _tick(
            candidate_origin,
            tick_hz=tick_hz,
            path="time_grid.candidate_cut_grid.origin_s",
        )
        candidate_ticks = candidate.get("stride_ticks")
        if candidate_ticks is not None and candidate_ticks != _tick(
            candidate_stride,
            tick_hz=tick_hz,
            path="time_grid.candidate_cut_grid.stride_s",
        ):
            raise SemanticMaterializationError(
                "time_grid.candidate_cut_grid.stride_ticks disagrees with stride_s."
            )

        signal_periods: dict[str, float] = {}
        for group_id, group_raw in groups.items():
            if not isinstance(group_id, str) or not isinstance(group_raw, Mapping):
                raise SemanticMaterializationError(
                    "time_grid.signal_sample_periods entries must be mappings."
                )
            dt = _finite_positive(
                group_raw.get("dt_s"),
                path=f"time_grid.signal_sample_periods.{group_id}.dt_s",
            )
            dt_ticks = group_raw.get("dt_ticks")
            if dt_ticks is not None and dt_ticks != _tick(
                dt,
                tick_hz=tick_hz,
                path=f"time_grid.signal_sample_periods.{group_id}.dt_s",
            ):
                raise SemanticMaterializationError(
                    f"time_grid.signal_sample_periods.{group_id}.dt_ticks disagrees with dt_s."
                )
            signals = group_raw.get("signals", ())
            if isinstance(signals, (str, bytes)) or not isinstance(signals, Sequence):
                raise SemanticMaterializationError(
                    f"time_grid.signal_sample_periods.{group_id}.signals must be a sequence."
                )
            for signal_raw in signals:
                signal = _nonempty(
                    signal_raw,
                    path=f"time_grid.signal_sample_periods.{group_id}.signals",
                )
                previous = signal_periods.setdefault(signal, dt)
                if not math.isclose(previous, dt, rel_tol=0.0, abs_tol=1e-15):
                    raise SemanticMaterializationError(
                        f"Canonical signal {signal!r} has conflicting declared sample periods."
                    )

        overrides_raw = sampling.get("binding_overrides", {})
        if not isinstance(overrides_raw, Mapping):
            raise SemanticMaterializationError(
                "time_grid.sampling.binding_overrides must be a mapping."
            )
        overrides: list[tuple[str, tuple[float, float]]] = []
        for binding_id_raw, override_raw in overrides_raw.items():
            binding_id = _nonempty(
                binding_id_raw, path="time_grid.sampling.binding_overrides key"
            )
            if not isinstance(override_raw, Mapping):
                raise SemanticMaterializationError(
                    f"time_grid.sampling.binding_overrides.{binding_id} must be a mapping."
                )
            overrides.append(
                (
                    binding_id,
                    (
                        _finite_positive(
                            override_raw.get("source_dt_s"),
                            path=f"time_grid.sampling.binding_overrides.{binding_id}.source_dt_s",
                        ),
                        _finite_positive(
                            override_raw.get("tolerance_s"),
                            path=f"time_grid.sampling.binding_overrides.{binding_id}.tolerance_s",
                        ),
                    ),
                )
            )

        return cls(
            artifact_id=_nonempty(
                value.get("artifact_id"), path="time_grid.artifact_id"
            ),
            artifact_version=_nonempty(
                value.get("artifact_revision"), path="time_grid.artifact_revision"
            ),
            artifact_sha256=_sha256(artifact_sha256, path="time_grid.artifact_sha256"),
            tick_hz=tick_hz,
            candidate_origin_s=candidate_origin,
            candidate_stride_s=candidate_stride,
            default_sample_period_s=_finite_positive(
                sampling.get("default_source_dt_s"),
                path="time_grid.sampling.default_source_dt_s",
            ),
            default_tolerance_s=_finite_positive(
                sampling.get("default_tolerance_s"),
                path="time_grid.sampling.default_tolerance_s",
            ),
            signal_sample_periods=tuple(sorted(signal_periods.items())),
            binding_overrides=tuple(sorted(overrides)),
            alignment=_nonempty(
                sampling.get("alignment"), path="time_grid.sampling.alignment"
            ),
            boundary=_nonempty(
                sampling.get("boundary"), path="time_grid.sampling.boundary"
            ),
            schema=schema,
        )

    def sample_period_for(self, binding: BindingSpecV2) -> float:
        override = dict(self.binding_overrides).get(binding.binding_id)
        if override is not None:
            return override[0]
        return dict(self.signal_sample_periods).get(
            binding.signal.canonical_name, self.default_sample_period_s
        )

    def tolerance_for(self, binding: BindingSpecV2) -> float:
        override = dict(self.binding_overrides).get(binding.binding_id)
        return self.default_tolerance_s if override is None else override[1]

    def validate_contract(self, contract: InverseTaskContractV2) -> None:
        ref = contract.time.time_grid_ref
        actual_ref = (self.artifact_id, self.artifact_version, self.artifact_sha256)
        expected_ref = (ref.artifact_id, ref.version, ref.sha256)
        if actual_ref != expected_ref:
            raise SemanticMaterializationError(
                f"Time-grid authority {actual_ref!r} does not match contract reference {expected_ref!r}."
            )
        if self.tick_hz != contract.time.tick_hz:
            raise SemanticMaterializationError(
                "Time-grid tick_hz does not match the contract."
            )
        if not math.isclose(
            self.candidate_stride_s,
            contract.time.candidate_stride_s,
            rel_tol=0.0,
            abs_tol=1e-15,
        ):
            raise SemanticMaterializationError(
                "Time-grid candidate stride does not match the contract."
            )
        for binding in contract.bindings:
            declared_tolerance = self.tolerance_for(binding)
            contract_tolerance = binding.timing.sampling.tolerance_s
            if contract_tolerance is None or not math.isclose(
                declared_tolerance, contract_tolerance, rel_tol=0.0, abs_tol=1e-15
            ):
                raise SemanticMaterializationError(
                    f"Time-grid tolerance for {binding.binding_id!r} does not match its normalized binding."
                )
            if self.alignment != binding.timing.sampling.alignment:
                raise SemanticMaterializationError(
                    f"Time-grid alignment for {binding.binding_id!r} does not match its normalized binding."
                )
            if self.boundary != binding.timing.sampling.boundary:
                raise SemanticMaterializationError(
                    f"Time-grid boundary for {binding.binding_id!r} does not match its normalized binding."
                )


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _payload_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    descriptor = _canonical_json(
        {"dtype": array.dtype.str, "shape": list(array.shape)}
    ).encode("utf-8")
    return hashlib.sha256(descriptor + b"\0" + memoryview(array).cast("B")).hexdigest()


def _strict_bool_array(value: Any, *, shape: tuple[int, ...], path: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.bool_:
        raise SemanticMaterializationError(
            f"{path} must have boolean dtype; implicit coercion is forbidden."
        )
    if tuple(array.shape) != shape:
        raise SemanticMaterializationError(
            f"{path} shape={tuple(array.shape)} does not match values shape={shape}."
        )
    return np.array(array, dtype=bool, copy=True)


def _lookup_signal(mapping: Mapping[Any, Any], binding: BindingSpecV2) -> Any | None:
    signal = binding.signal
    if signal.canonical_name in mapping:
        return mapping[signal.canonical_name]
    tuple_key = (signal.source, signal.name)
    if tuple_key in mapping:
        return mapping[tuple_key]
    source_group = mapping.get(signal.source)
    if isinstance(source_group, Mapping) and signal.name in source_group:
        return source_group[signal.name]
    return None


def _record_parts(
    record: Any,
    *,
    binding: BindingSpecV2,
) -> tuple[np.ndarray, np.ndarray, Mapping[str, Any]]:
    if not isinstance(record, Mapping):
        raise TypeError(
            f"Signal record for {binding.signal.canonical_name!r} must be a mapping."
        )
    missing = {"time", "values", "metadata"}.difference(record)
    if missing:
        raise SemanticMaterializationError(
            f"Signal record for {binding.signal.canonical_name!r} is missing fields {sorted(missing)!r}."
        )
    times = np.asarray(record["time"], dtype=np.float64)
    values = np.asarray(record["values"])
    if values.dtype.kind not in "biufc":
        raise TypeError(
            f"Signal {binding.signal.canonical_name!r} values must be numeric."
        )
    metadata = record["metadata"]
    if not isinstance(metadata, Mapping):
        raise TypeError(
            f"Signal metadata for {binding.signal.canonical_name!r} must be a mapping."
        )
    _validate_series(times, values, signal_name=binding.signal.canonical_name)
    return times, values, metadata


def _metadata_mask(
    record: Mapping[str, Any], metadata: Mapping[str, Any], name: str
) -> Any | None:
    if name in record:
        return record[name]
    return metadata.get(name)


def _component_alias_map(
    component_aliases: Mapping[str, Mapping[str, str]] | None,
    binding: BindingSpecV2,
) -> Mapping[str, str]:
    if component_aliases is None:
        return {}
    value = component_aliases.get(binding.binding_id)
    if value is None:
        value = component_aliases.get(binding.signal.canonical_name, {})
    if not isinstance(value, Mapping):
        raise TypeError(
            f"Component aliases for {binding.binding_id!r} must be a mapping."
        )
    aliases: dict[str, str] = {}
    for raw, canonical in value.items():
        if (
            not isinstance(raw, str)
            or not raw
            or not isinstance(canonical, str)
            or not canonical
        ):
            raise SemanticMaterializationError(
                f"Component aliases for {binding.binding_id!r} must map non-empty strings to non-empty strings."
            )
        aliases[raw] = canonical
    return aliases


def _ordered_component_indices(
    *,
    binding: BindingSpecV2,
    source_component_ids: Sequence[Any],
    component_aliases: Mapping[str, Mapping[str, str]] | None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    selector = binding.component_selector
    assert selector is not None
    source_ids: list[str] = []
    for index, value in enumerate(source_component_ids):
        if not isinstance(value, str) or not value:
            raise SemanticMaterializationError(
                f"{binding.binding_id}.metadata.component_ids[{index}] must be a non-empty string."
            )
        source_ids.append(value)
    if len(set(source_ids)) != len(source_ids):
        raise SemanticMaterializationError(
            f"{binding.binding_id} source component IDs are duplicated; component identity is ambiguous."
        )

    aliases = _component_alias_map(component_aliases, binding)
    canonical_ids: list[str] = []
    # Resolve component aliases before indexing so selection never depends on accidental source positions.
    for raw in source_ids:
        mapped = aliases.get(raw, raw)
        if raw in selector.components and mapped != raw:
            raise SemanticMaterializationError(
                f"{binding.binding_id} alias map attempts to rename exact canonical component {raw!r}."
            )
        canonical_ids.append(mapped)
    duplicates = sorted(
        {item for item in canonical_ids if canonical_ids.count(item) > 1}
    )
    if duplicates:
        raise SemanticMaterializationError(
            f"{binding.binding_id} aliases collapse multiple source components onto {duplicates!r}."
        )

    index_by_id = {
        component_id: index for index, component_id in enumerate(canonical_ids)
    }
    missing = [
        component_id
        for component_id in selector.components
        if component_id not in index_by_id
    ]
    if missing:
        raise SemanticMaterializationError(
            f"{binding.binding_id} is missing exact selected components {missing!r}; aliases are never guessed."
        )
    return (
        np.asarray([index_by_id[item] for item in selector.components], dtype=np.int64),
        tuple(selector.components),
    )


def _select_semantic_axis(
    *,
    binding: BindingSpecV2,
    values: np.ndarray,
    presence: np.ndarray,
    quality: np.ndarray,
    metadata: Mapping[str, Any],
    component_aliases: Mapping[str, Mapping[str, str]] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    """
    Resolve named source components (including declared aliases) to the binding's ordered semantic
    axis. Apply identical selection to values and all aligned masks. The catalog identifies
    expected semantic components; present source arrays may include an explicitly registered
    superset, not arbitrary positional matches.
    """
    if binding.axis_semantics == "scalar":
        if values.ndim != 1:
            raise SemanticMaterializationError(
                f"Scalar binding {binding.binding_id!r} requires values shape=(time,), got {values.shape}."
            )
        source_ids = tuple(metadata.get("component_ids", ()))
        if source_ids:
            raise SemanticMaterializationError(
                f"Scalar binding {binding.binding_id!r} cannot carry component IDs {source_ids!r}."
            )
        return values, presence, quality, ()

    if values.ndim != 2:
        raise SemanticMaterializationError(
            f"Binding {binding.binding_id!r} requires exactly one semantic axis plus time, got {values.shape}."
        )
    # Present raw records may carry an explicitly registered source superset
    # (for example G1..G12) while catalog component_ids remains the contract's
    # selected semantic axis (for example six fuelling groups).  Selection is
    # always by these source names; catalog identity remains independently
    # checked during metadata merge.
    source_ids_raw = metadata.get("source_component_ids", metadata.get("component_ids"))
    if isinstance(source_ids_raw, (str, bytes)) or not isinstance(
        source_ids_raw, Sequence
    ):
        raise SemanticMaterializationError(
            f"Binding {binding.binding_id!r} requires ordered metadata.component_ids."
        )
    source_ids = tuple(source_ids_raw)
    if len(source_ids) != values.shape[0]:
        raise SemanticMaterializationError(
            f"{binding.binding_id} component count={len(source_ids)} disagrees with values shape={values.shape}."
        )

    if binding.axis_semantics == "physical_component":
        selector = binding.component_selector
        assert selector is not None
        catalog_sha = metadata.get("component_catalog_sha256")
        if catalog_sha != selector.catalog_ref.sha256:
            raise SemanticMaterializationError(
                f"{binding.binding_id} requires component_catalog_sha256 matching the contract."
            )
        evidence_sha = metadata.get("component_evidence_sha256")
        if evidence_sha != selector.evidence_ref.sha256:
            raise SemanticMaterializationError(
                f"{binding.binding_id} requires component_evidence_sha256 matching the contract."
            )
        indices, output_ids = _ordered_component_indices(
            binding=binding,
            source_component_ids=source_ids,
            component_aliases=component_aliases,
        )
    else:
        selector = binding.axis_selector
        assert selector is not None
        if metadata.get("axis_id") != selector.axis:
            raise SemanticMaterializationError(
                f"{binding.binding_id} transform axis_id must equal {selector.axis!r}."
            )
        if metadata.get("axis_order") != selector.order:
            raise SemanticMaterializationError(
                f"{binding.binding_id} transform axis_order must equal {selector.order!r}."
            )
        if selector.stop > len(source_ids):
            raise SemanticMaterializationError(
                f"{binding.binding_id} transform selector [{selector.start}:{selector.stop}] exceeds "
                f"source axis length={len(source_ids)}."
            )
        selected_ids = source_ids[selector.start : selector.stop]
        if any(not isinstance(item, str) or not item for item in selected_ids):
            raise SemanticMaterializationError(
                f"{binding.binding_id} transform coordinate IDs must be non-empty strings."
            )
        if len(set(selected_ids)) != len(selected_ids):
            raise SemanticMaterializationError(
                f"{binding.binding_id} transform coordinate IDs must be unique and ordered."
            )
        indices = np.arange(selector.start, selector.stop, dtype=np.int64)
        output_ids = tuple(selected_ids)

    return (
        np.asarray(values[indices, :]),
        np.asarray(presence[indices, :], dtype=bool),
        np.asarray(quality[indices, :], dtype=bool),
        output_ids,
    )


def _validate_value_authority(
    binding: BindingSpecV2, metadata: Mapping[str, Any]
) -> None:
    if metadata.get("native_units") != binding.value_space.native_units:
        raise SemanticMaterializationError(
            f"{binding.binding_id} source native_units={metadata.get('native_units')!r} does not match "
            f"contract {binding.value_space.native_units!r}."
        )
    representation = metadata.get(
        "value_representation", binding.value_space.representation
    )
    if representation != binding.value_space.representation:
        raise SemanticMaterializationError(
            f"{binding.binding_id} source value representation does not match the contract."
        )
    expected_transform = (
        None
        if binding.semantic_transform_ref is None
        else binding.semantic_transform_ref.sha256
    )
    actual_transform = metadata.get("semantic_transform_sha256")
    if actual_transform != expected_transform:
        raise SemanticMaterializationError(
            f"{binding.binding_id} semantic-transform SHA={actual_transform!r}; expected={expected_transform!r}."
        )


def _tick(value: float, *, tick_hz: int, path: str) -> int:
    exact = float(value) * tick_hz
    rounded = int(round(exact))
    if not math.isclose(exact, rounded, rel_tol=0.0, abs_tol=1e-6):
        raise SemanticMaterializationError(
            f"{path}={value!r} is not exactly representable on tick_hz={tick_hz}."
        )
    return rounded


@dataclass
class SemanticWindowV2:
    """
    One native-value binding on its canonical relative time grid.

    One native window of shape (...,T) with ordered canonical relative grid, actual matched source
    metadata and independent elementwise presence and quality support. Applicability is handled
    at the evaluation-layout boundary. Missing locations retain their requested axis positions rather than being clipped or discarded.
    """

    binding_id: str
    slot: str
    signal: Any
    group: str
    values: np.ndarray
    times: np.ndarray
    relative_times: np.ndarray
    observed_mask: np.ndarray
    quality_mask: np.ndarray
    source_indices: np.ndarray
    source_times: np.ndarray
    metadata: dict[str, Any]
    schema: str = SEMANTIC_WINDOW_SCHEMA_V2

    @property
    def valid_mask(self) -> np.ndarray:
        return self.observed_mask & self.quality_mask

    @property
    def observed_fraction(self) -> float:
        if not self.observed_mask.size:
            return 0.0
        return float(np.count_nonzero(self.observed_mask) / self.observed_mask.size)

    @property
    def valid_fraction(self) -> float:
        if not self.observed_mask.size:
            return 0.0
        return float(np.count_nonzero(self.valid_mask) / self.observed_mask.size)

    def content_sha256(self) -> str:
        return _payload_sha256(
            {
                "schema": self.schema,
                "binding_id": self.binding_id,
                "slot": self.slot,
                "group": self.group,
                "canonical_signal": self.signal.canonical_name,
                "values_sha256": _array_sha256(self.values),
                "relative_times_sha256": _array_sha256(self.relative_times),
                "observed_mask_sha256": _array_sha256(self.observed_mask),
                "quality_mask_sha256": _array_sha256(self.quality_mask),
                "native_units": self.metadata["native_units"],
                "value_representation": self.metadata["value_representation"],
                "component_ids": list(self.metadata["component_ids"]),
                "component_catalog_sha256": self.metadata["component_catalog_sha256"],
                "component_evidence_sha256": self.metadata["component_evidence_sha256"],
                "semantic_transform_sha256": self.metadata["semantic_transform_sha256"],
                "quality_rule_sha256": self.metadata["quality_rule_sha256"],
                "time_grid_artifact_id": self.metadata["time_grid_artifact_id"],
                "time_grid_version": self.metadata["time_grid_version"],
                "time_grid_sha256": self.metadata["time_grid_sha256"],
                "declared_sample_period_s": self.metadata["declared_sample_period_s"],
                "dt": self.metadata["dt"],
            }
        )


@dataclass
class InverseControlExampleV2:
    """
    Exact four-slot native semantic example consumed by v2 adapters.

    Bundle all four semantic slots at a shot/cut identity. Hash the normalized task and window
    identity independently of the element contents: an unchanged cut may still have changed native
    values or masks. The example is constructed before model-specific normalization or encoding.
    """

    shot_id: int
    t_cut: float
    t_cut_tick: int
    task_id: str
    task_revision: str
    contract_hash: str
    time_grid_artifact_id: str
    time_grid_version: str
    time_grid_sha256: str
    slots: dict[str, dict[str, SemanticWindowV2]]
    window_identity_sha256: str
    semantic_content_sha256: str
    schema: str = SEMANTIC_EXAMPLE_SCHEMA_V2

    def __post_init__(self) -> None:
        for path, value in (
            ("shot_id", self.shot_id),
            ("t_cut_tick", self.t_cut_tick),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"InverseControlExampleV2.{path} must be an integer.")
            if value < _INT64_MIN or value > _INT64_MAX:
                raise SemanticMaterializationError(
                    f"InverseControlExampleV2.{path} must fit signed int64."
                )
        if self.shot_id < 0:
            raise SemanticMaterializationError(
                "InverseControlExampleV2.shot_id must be non-negative."
            )

    def binding(self, binding_id: str) -> SemanticWindowV2:
        for slot in SEMANTIC_SLOTS_V2:
            item = self.slots[slot].get(binding_id)
            if item is not None:
                return item
        raise KeyError(f"Unknown v2 window binding {binding_id!r}.")

    def recompute_window_identity_sha256(self) -> str:
        return _payload_sha256(
            {
                "task_id": self.task_id,
                "task_revision": self.task_revision,
                "contract_sha256": self.contract_hash,
                "time_grid_artifact_id": self.time_grid_artifact_id,
                "time_grid_version": self.time_grid_version,
                "time_grid_sha256": self.time_grid_sha256,
                "shot_id": self.shot_id,
                "t_cut_tick": self.t_cut_tick,
            }
        )

    def recompute_semantic_content_sha256(self) -> str:
        return _payload_sha256(
            {
                "schema": self.schema,
                "window_identity_sha256": self.window_identity_sha256,
                "slots": {
                    slot: {
                        binding_id: self.slots[slot][binding_id].content_sha256()
                        for binding_id in sorted(self.slots[slot])
                    }
                    for slot in SEMANTIC_SLOTS_V2
                },
            }
        )

    def verify_content_hash(self) -> None:
        if self.recompute_window_identity_sha256() != self.window_identity_sha256:
            raise SemanticMaterializationError(
                "Semantic example window identity changed after materialization."
            )
        actual = self.recompute_semantic_content_sha256()
        if actual != self.semantic_content_sha256:
            raise SemanticMaterializationError(
                "Semantic example arrays or identity metadata changed after materialization."
            )


def _missing_record(
    *, binding: BindingSpecV2, metadata: Mapping[str, Any]
) -> dict[str, Any]:
    component_ids = tuple(metadata.get("component_ids", ()))
    if binding.axis_semantics == "scalar":
        shape = (0,)
    else:
        if not component_ids:
            raise SemanticMaterializationError(
                f"Missing signal {binding.signal.canonical_name!r} requires metadata.component_ids."
            )
        shape = (len(component_ids), 0)
    return {
        "time": np.empty((0,), dtype=np.float64),
        "values": np.empty(shape, dtype=np.float32),
        "presence_mask": np.zeros(shape, dtype=bool),
        "quality_mask": np.zeros(shape, dtype=bool),
        "metadata": copy.deepcopy(dict(metadata)),
    }


def materialize_semantic_window_v2(
    *,
    contract: InverseTaskContractV2,
    time_grid_authority: TimeGridAuthorityV2,
    binding: BindingSpecV2,
    sample: Mapping[Any, Any],
    t_cut: float,
    signal_metadata: Mapping[Any, Any] | None = None,
    component_aliases: Mapping[str, Mapping[str, str]] | None = None,
    semantic_transform_callbacks: (
        Mapping[str, SemanticTransformCallbackV2] | None
    ) = None,
    quality_callbacks: Mapping[str, QualityCallbackV2] | None = None,
) -> SemanticWindowV2:
    """
    Materialize one binding with exact timing, axis and mask semantics.

    Pipeline: resolve declared interval and sampling authority; qualify raw record and catalog
    metadata (or synthesize an explicitly absent record); select semantic axes and validate native
    value authority; construct the half-open relative time grid including delay; match source
    samples by nearest-neighbor rules; carry independent element masks and source provenance.
    Values outside support remain absent on the requested time grid. Returned values stay in native
    units and time is last.
    """

    if not isinstance(contract, InverseTaskContractV2):
        raise TypeError(
            "materialize_semantic_window_v2 requires an InverseTaskContractV2."
        )
    if not isinstance(time_grid_authority, TimeGridAuthorityV2):
        raise TypeError(
            "materialize_semantic_window_v2 requires a TimeGridAuthorityV2."
        )
    time_grid_authority.validate_contract(contract)
    if contract.binding(binding.binding_id) != binding:
        raise SemanticMaterializationError(
            f"Binding {binding.binding_id!r} is not the normalized binding owned by this contract."
        )
    if not math.isfinite(float(t_cut)):
        raise SemanticMaterializationError("t_cut must be finite.")

    # 1) Obtain the physical record, or an explicitly missing record with catalog-qualified shape.
    record = _lookup_signal(sample, binding)
    catalog_metadata = _lookup_signal(signal_metadata or {}, binding)
    if catalog_metadata is not None and not isinstance(catalog_metadata, Mapping):
        raise TypeError(
            f"Metadata catalog entry for {binding.signal.canonical_name!r} must be a mapping."
        )
    record_is_missing = record is None
    if record_is_missing:
        if catalog_metadata is None:
            raise SemanticMaterializationError(
                f"Signal {binding.signal.canonical_name!r} is absent and has no shape/time metadata."
            )
        record = _missing_record(binding=binding, metadata=catalog_metadata)

    # 2) A semantic transform defines native values, not model normalization. Its declared SHA
    # will be checked for both callback and pre-materialized record paths.
    transform_callback = (semantic_transform_callbacks or {}).get(binding.binding_id)
    if transform_callback is not None:
        if binding.semantic_transform_ref is None:
            raise SemanticMaterializationError(
                f"{binding.binding_id} cannot run a semantic transform without a contract transform reference."
            )
        transformed = transform_callback(binding=binding, record=record, sample=sample)
        if not isinstance(transformed, Mapping):
            raise TypeError(
                f"Semantic transform callback for {binding.binding_id!r} must return a mapping."
            )
        record = transformed
    elif binding.semantic_transform_ref is not None:
        # SHA validation below is the fail-closed pre-materialized path.
        pass

    assert isinstance(record, Mapping)
    times, values, record_metadata = _record_parts(record, binding=binding)
    metadata = record_metadata if catalog_metadata is None else catalog_metadata
    if not record_is_missing and catalog_metadata is not None:
        # The catalog is shape authority for missing records.  For present
        # records, semantic identity fields may not disagree with record data.
        for key in (
            "dt",
            "native_units",
            "value_representation",
            "component_ids",
            "component_catalog_sha256",
            "component_evidence_sha256",
            "semantic_transform_sha256",
            "axis_id",
            "axis_order",
            "quality_rule_sha256",
        ):
            if key in catalog_metadata and key in record_metadata:
                left = catalog_metadata[key]
                right = record_metadata[key]
                if isinstance(left, Sequence) and not isinstance(left, (str, bytes)):
                    equal = tuple(left) == tuple(right)
                else:
                    equal = left == right
                if not equal:
                    raise SemanticMaterializationError(
                        f"{binding.binding_id} record and catalog metadata disagree on {key!r}."
                    )
        merged = copy.deepcopy(dict(catalog_metadata))
        merged.update(copy.deepcopy(dict(record_metadata)))
        metadata = merged

    # 3) Resolve and verify the physical unit/representation and sampling period against authority.
    _validate_value_authority(binding, metadata)
    if "dt" not in metadata:
        raise SemanticMaterializationError(
            f"{binding.binding_id} requires explicit metadata.dt qualified by the time-grid authority."
        )
    dt = _resolve_dt(metadata, times, signal_name=binding.signal.canonical_name)
    _tick(dt, tick_hz=contract.time.tick_hz, path=f"{binding.binding_id}.dt")
    declared_dt = time_grid_authority.sample_period_for(binding)
    if not math.isclose(dt, declared_dt, rel_tol=0.0, abs_tol=1e-15):
        raise SemanticMaterializationError(
            f"{binding.binding_id} record dt={dt!r} does not match time-grid declared sample period "
            f"{declared_dt!r}."
        )

    # 4) Validate source-domain element masks before index selection; presence cannot be
    # inferred from a quality mask that may express an independent physical rule.
    presence_raw = _metadata_mask(record, metadata, "presence_mask")
    if presence_raw is None:
        raise SemanticMaterializationError(
            f"{binding.binding_id} requires an explicit presence_mask separate from quality."
        )
    presence = _strict_bool_array(
        presence_raw,
        shape=tuple(values.shape),
        path=f"{binding.binding_id}.presence_mask",
    )

    # The quality rule has its own declared authority, distinct from physical sample presence.
    quality_callback = (quality_callbacks or {}).get(binding.binding_id)
    expected_quality_sha = (
        binding.quality_rule_ref.sha256
    )  # required by the strict schema
    if metadata.get("quality_rule_sha256") != expected_quality_sha:
        raise SemanticMaterializationError(
            f"{binding.binding_id} quality-rule SHA does not match the contract."
        )
    if quality_callback is None:
        quality_raw = _metadata_mask(record, metadata, "quality_mask")
        if quality_raw is None:
            raise SemanticMaterializationError(
                f"{binding.binding_id} requires an explicit quality_mask or quality callback."
            )
    else:
        quality_raw = quality_callback(
            binding=binding,
            values=np.array(values, copy=True),
            presence_mask=np.array(presence, copy=True),
            metadata=copy.deepcopy(dict(metadata)),
            sample=sample,
        )
    quality = _strict_bool_array(
        quality_raw,
        shape=tuple(values.shape),
        path=f"{binding.binding_id}.quality_mask",
    )

    # 5) Select the ordered semantic axes before allocating the fixed-length time grid.
    values, presence, quality, component_ids = _select_semantic_axis(
        binding=binding,
        values=values,
        presence=presence,
        quality=quality,
        metadata=metadata,
        component_aliases=component_aliases,
    )

    # Construct the requested half-open grid in relative seconds and retain integer tick identities.
    interval = canonical_interval_for(binding)
    num_steps = _num_steps(interval, dt, signal_name=binding.signal.canonical_name)
    relative_times = interval.start_s + np.arange(num_steps, dtype=np.float64) * dt
    relative_ticks = np.asarray(
        [
            _tick(
                item,
                tick_hz=contract.time.tick_hz,
                path=f"{binding.binding_id}.relative_time",
            )
            for item in relative_times
        ],
        dtype=np.int64,
    )
    if relative_ticks.size > 1 and not np.all(np.diff(relative_ticks) > 0):
        raise SemanticMaterializationError(
            f"{binding.binding_id} relative time ticks are not strictly increasing."
        )
    expected_times = float(t_cut) + relative_times
    tolerance = binding.timing.sampling.tolerance_s
    effective_tolerance = (
        max(1e-9, dt * 1e-4) if tolerance is None else float(tolerance)
    )
    source_indices, source_times = _nearest_source_indices(
        times,
        expected_times,
        tolerance_s=effective_tolerance,
    )

    # 6) Gather onto the requested shape, preserving unmatched times as explicit missing values.
    output_shape = values.shape[:-1] + (num_steps,)
    output_values = np.full(
        output_shape, np.nan, dtype=np.result_type(values.dtype, np.float32)
    )
    observed = np.zeros(output_shape, dtype=bool)
    output_quality = np.zeros(output_shape, dtype=bool)
    # Copy only matched source samples; unmatched positions retain missing masks and values.
    aligned = source_indices >= 0
    if np.any(aligned):
        source_selection = source_indices[aligned]
        output_values[..., aligned] = values[..., source_selection]
        observed[..., aligned] = presence[..., source_selection]
        output_quality[..., aligned] = quality[..., source_selection]
    valid = observed & output_quality
    if np.any(valid & ~np.isfinite(output_values)):
        raise SemanticMaterializationError(
            f"{binding.binding_id} has non-finite values on observed & quality-valid elements."
        )

    # 7) Attach binding-local source and authority evidence for downstream policy/adapter checks.
    output_metadata = copy.deepcopy(dict(metadata))
    output_metadata.update(
        {
            "binding_id": binding.binding_id,
            "semantic_slot": binding.slot,
            "canonical_signal": binding.signal.canonical_name,
            "native_units": binding.value_space.native_units,
            "value_representation": binding.value_space.representation,
            "component_ids": component_ids,
            "component_catalog_sha256": (
                None
                if binding.component_selector is None
                else binding.component_selector.catalog_ref.sha256
            ),
            "component_evidence_sha256": (
                None
                if binding.component_selector is None
                else binding.component_selector.evidence_ref.sha256
            ),
            "semantic_transform_sha256": (
                None
                if binding.semantic_transform_ref is None
                else binding.semantic_transform_ref.sha256
            ),
            "quality_rule_sha256": binding.quality_rule_ref.sha256,
            "time_grid_artifact_id": time_grid_authority.artifact_id,
            "time_grid_version": time_grid_authority.artifact_version,
            "time_grid_sha256": time_grid_authority.artifact_sha256,
            "declared_sample_period_s": declared_dt,
            "dt": dt,
            "relative_start_s": interval.start_s,
            "relative_end_s": interval.end_s,
            "relative_time_ticks": relative_ticks,
            "quality_mask": np.array(output_quality, copy=True),
            "presence_mask": np.array(observed, copy=True),
        }
    )
    return SemanticWindowV2(
        binding_id=binding.binding_id,
        slot=binding.slot,
        signal=binding.signal,
        group=binding.group,
        values=output_values,
        times=expected_times,
        relative_times=relative_times,
        observed_mask=observed,
        quality_mask=output_quality,
        source_indices=source_indices,
        source_times=source_times,
        metadata=output_metadata,
    )


def build_inverse_control_example_v2(
    *,
    contract: InverseTaskContractV2,
    time_grid_authority: TimeGridAuthorityV2,
    sample: Mapping[Any, Any],
    t_cut: float,
    signal_metadata: Mapping[Any, Any] | None = None,
    shot_id: int = 0,
    component_aliases: Mapping[str, Mapping[str, str]] | None = None,
    semantic_transform_callbacks: (
        Mapping[str, SemanticTransformCallbackV2] | None
    ) = None,
    quality_callbacks: Mapping[str, QualityCallbackV2] | None = None,
) -> InverseControlExampleV2:
    """
    Build all normalized bindings and freeze four-slot identity/content hashes.

    ``shot_id=0`` is reserved for anonymous synthetic conformance fixtures.
    Dataset materializers must pass the source's non-negative integer shot ID,
    matching :class:`WindowIdentity` exactly; string/``None`` identities are
    rejected rather than hashed into a second incompatible identity space.

    Iterate all normalized bindings, materializing each at the same canonical t_cut while
    respecting binding-specific intervals. Group the windows by semantic slot and freeze identity
    and native-content digests; policy-local condition and target masks are not installed here.
    """

    if not isinstance(contract, InverseTaskContractV2):
        raise TypeError(
            "build_inverse_control_example_v2 requires an InverseTaskContractV2."
        )
    if not isinstance(time_grid_authority, TimeGridAuthorityV2):
        raise TypeError(
            "build_inverse_control_example_v2 requires a TimeGridAuthorityV2."
        )
    contract.validate()
    time_grid_authority.validate_contract(contract)
    if isinstance(shot_id, bool) or not isinstance(shot_id, int):
        raise TypeError("shot_id must be a non-negative integer.")
    if shot_id < 0 or shot_id > _INT64_MAX:
        raise SemanticMaterializationError(
            "shot_id must be a non-negative signed-int64 value."
        )
    t_cut_tick = _tick(float(t_cut), tick_hz=contract.time.tick_hz, path="t_cut")
    slots: dict[str, dict[str, SemanticWindowV2]] = {
        slot: {} for slot in SEMANTIC_SLOTS_V2
    }
    for binding in contract.bindings:
        window = materialize_semantic_window_v2(
            contract=contract,
            time_grid_authority=time_grid_authority,
            binding=binding,
            sample=sample,
            t_cut=float(t_cut),
            signal_metadata=signal_metadata,
            component_aliases=component_aliases,
            semantic_transform_callbacks=semantic_transform_callbacks,
            quality_callbacks=quality_callbacks,
        )
        slots[binding.slot][binding.binding_id] = window

    expected_by_slot = {
        slot: {
            binding.binding_id for binding in contract.bindings if binding.slot == slot
        }
        for slot in SEMANTIC_SLOTS_V2
    }
    if any(set(slots[slot]) != expected_by_slot[slot] for slot in SEMANTIC_SLOTS_V2):
        raise AssertionError(
            "Internal v2 materializer error: four-slot binding coverage is incomplete."
        )

    example = InverseControlExampleV2(
        shot_id=shot_id,
        t_cut=float(t_cut),
        t_cut_tick=t_cut_tick,
        task_id=contract.task_id,
        task_revision=contract.revision,
        contract_hash=contract.sha256(),
        time_grid_artifact_id=time_grid_authority.artifact_id,
        time_grid_version=time_grid_authority.artifact_version,
        time_grid_sha256=contract.time.time_grid_ref.sha256,
        slots=slots,
        window_identity_sha256="",
        semantic_content_sha256="",
    )
    # Hash identity and semantic content separately so the same anchor may be audited against its actual values.
    example.window_identity_sha256 = example.recompute_window_identity_sha256()
    example.semantic_content_sha256 = example.recompute_semantic_content_sha256()
    return example


@dataclass(frozen=True)
class BindingPolicyMasksV2:
    """Per-element condition, supervision and generation decisions."""

    condition_mask: np.ndarray
    supervision_mask: np.ndarray
    generation_mask: np.ndarray

    def __post_init__(self) -> None:
        arrays = []
        for path, value in (
            ("condition_mask", self.condition_mask),
            ("supervision_mask", self.supervision_mask),
            ("generation_mask", self.generation_mask),
        ):
            array = np.asarray(value)
            if array.dtype != np.bool_:
                raise SemanticMaterializationError(f"{path} must have boolean dtype.")
            arrays.append(np.array(array, dtype=bool, copy=True))
        if not (arrays[0].shape == arrays[1].shape == arrays[2].shape):
            raise SemanticMaterializationError(
                "Policy masks must share one exact component-time shape."
            )
        if np.any(arrays[0] & arrays[2]):
            raise SemanticMaterializationError(
                "condition and generation masks must be disjoint."
            )
        if np.any(arrays[1] & ~arrays[2]):
            raise SemanticMaterializationError(
                "supervision must be a subset of generation."
            )
        object.__setattr__(self, "condition_mask", arrays[0])
        object.__setattr__(self, "supervision_mask", arrays[1])
        object.__setattr__(self, "generation_mask", arrays[2])


@dataclass(frozen=True)
class PolicyResolutionV2:
    policy_id: str
    mode: Literal["train", "inference"]
    accepted: bool
    masks: dict[str, BindingPolicyMasksV2]
    missing_required_bindings: tuple[str, ...]
    failed_requirements: tuple[str, ...]
    skipped_requirements: tuple[str, ...]
    schema: str = POLICY_RESOLUTION_SCHEMA_V2

    @property
    def policy_name(self) -> str:
        """Compatibility alias; callers must not parse semantics from it."""

        return self.policy_id

    def require_accepted(self) -> "PolicyResolutionV2":
        if not self.accepted:
            raise SemanticMaterializationError(
                f"Example does not satisfy policy {self.policy_id!r}; "
                f"missing={self.missing_required_bindings!r}, failed={self.failed_requirements!r}."
            )
        return self


def _available(window: SemanticWindowV2, minimum_fraction: float) -> bool:
    return window.valid_fraction + 1e-12 >= minimum_fraction


def _policy_relevant_requirement_bindings(
    *,
    contract: InverseTaskContractV2,
    policy: Any,
    requirement: AvailabilityRequirementV2,
    mode: Literal["train", "inference"],
) -> tuple[BindingSpecV2, ...]:
    """Resolve a selected availability gate independently of resolved content.

    A selection axis freezes the receiver cohort used to compare multiple
    goal/target resolutions.  Consequently, a goal requirement explicitly
    referenced by ``policy.selection`` remains active even when that policy's
    resolved goal axis is history-only.  Filtering it through
    ``policy.goal.enabled_groups`` would make two policies with the same
    selection-axis identity silently select different cohorts.

    At inference time only ground-truth requirements for generated future
    controls are relaxed.  Known-future control requirements remain active.
    """

    candidates = tuple(
        binding
        for binding in contract.bindings
        if binding.slot == requirement.slot and binding.group in requirement.groups
    )
    if requirement.slot == "control_target" and mode == "inference":
        relevant_groups = set(policy.control.known_future_groups)
        candidates = tuple(item for item in candidates if item.group in relevant_groups)
    return candidates


def resolve_policy_v2(
    *,
    contract: InverseTaskContractV2,
    example: InverseControlExampleV2,
    policy_id: str,
    mode: Literal["train", "inference"] = "train",
) -> PolicyResolutionV2:
    """
    Resolve structured v2 axes without inspecting or parsing ``policy_id``.

    Offline/train mode enforces selected availability requirements across all
    four slots.  Inference still enforces observed context and goal inputs, but
    skips ground-truth requirements for generated future targets.  Generation
    is allocated from the contract shape and therefore never depends on target
    observation.

    Use structured policy axis contents, not policy-ID spelling, to distinguish visible
    history/goal/known controls from generated controls. Construct condition, supervision and
    generation masks on the binding value shape, then evaluate the selected availability
    requirements. Inference does not assume truth observations exist for requested future generated
    actions.
    """

    if mode not in ("train", "inference"):
        raise SemanticMaterializationError(
            f"mode must be 'train' or 'inference', got {mode!r}."
        )
    if not isinstance(contract, InverseTaskContractV2):
        raise TypeError("resolve_policy_v2 requires an InverseTaskContractV2.")
    if not isinstance(example, InverseControlExampleV2):
        raise TypeError("resolve_policy_v2 requires an InverseControlExampleV2.")
    if (
        example.task_id != contract.task_id
        or example.task_revision != contract.revision
        or example.contract_hash != contract.sha256()
        or example.time_grid_artifact_id != contract.time.time_grid_ref.artifact_id
        or example.time_grid_version != contract.time.time_grid_ref.version
        or example.time_grid_sha256 != contract.time.time_grid_ref.sha256
    ):
        raise SemanticMaterializationError(
            "Example identity does not match the normalized v2 contract."
        )
    expected_slots = set(SEMANTIC_SLOTS_V2)
    if set(example.slots) != expected_slots:
        raise SemanticMaterializationError(
            "Example must contain exactly the four semantic slots."
        )
    expected_by_slot = {
        slot: {
            binding.binding_id for binding in contract.bindings if binding.slot == slot
        }
        for slot in SEMANTIC_SLOTS_V2
    }
    for slot in SEMANTIC_SLOTS_V2:
        if set(example.slots[slot]) != expected_by_slot[slot]:
            raise SemanticMaterializationError(
                f"Example slot {slot!r} must exactly cover normalized contract bindings."
            )
    example.verify_content_hash()
    # 1) Look up the structured axes directly; policy_id has no parseable syntax.
    policy = contract.policy(policy_id)

    masks: dict[str, BindingPolicyMasksV2] = {}
    missing: list[str] = []
    # Assign role masks per binding before evaluating the policy's aggregate availability gates.
    for binding in contract.bindings:
        try:
            window = example.slots[binding.slot][binding.binding_id]
        except KeyError as exc:
            raise SemanticMaterializationError(
                f"Example is missing binding {binding.binding_id!r} from slot {binding.slot!r}."
            ) from exc
        valid = window.valid_mask
        condition = np.zeros(valid.shape, dtype=bool)
        supervision = np.zeros(valid.shape, dtype=bool)
        generation = np.zeros(valid.shape, dtype=bool)

        if binding.slot in ("state_history", "control_history"):
            # Optional history (for example P3) may condition where valid, but
            # does not become required unless its group is explicitly selected.
            condition = np.array(valid, copy=True)
            if (
                binding.group in policy.selection.required_context_groups
                and not _available(window, 1.0)
            ):
                missing.append(binding.binding_id)
        elif binding.slot == "goal":
            if binding.group in policy.goal.enabled_groups:
                condition = np.array(valid, copy=True)
            if binding.group in policy.goal.required_groups and not _available(
                window, 1.0
            ):
                missing.append(binding.binding_id)
        else:
            if binding.group in policy.control.generated_groups:
                generation = np.ones(valid.shape, dtype=bool)
                if mode == "train":
                    supervision = generation & valid
                    if (
                        binding.group in policy.control.required_groups
                        and not _available(window, 1.0)
                    ):
                        missing.append(binding.binding_id)
            elif binding.group in policy.control.known_future_groups:
                # Known-future exogenous controls are policy conditions, never
                # generated actions.  A generated future action is never put on
                # this path because schema validation makes the groups disjoint.
                condition = np.array(valid, copy=True)
                if not _available(window, 1.0):
                    missing.append(binding.binding_id)

        masks[binding.binding_id] = BindingPolicyMasksV2(
            condition_mask=condition,
            supervision_mask=supervision,
            generation_mask=generation,
        )

    # 2) Evaluate the selection axis independently from the conditions/targets just assigned.
    requirement_by_id = {
        requirement.requirement_id: requirement
        for requirement in contract.availability_requirements
    }
    failed: list[str] = []
    skipped: list[str] = []
    for requirement_id in policy.selection.availability_requirement_ids:
        requirement = requirement_by_id[requirement_id]
        all_candidates = tuple(
            binding
            for binding in contract.bindings
            if binding.slot == requirement.slot and binding.group in requirement.groups
        )
        candidates = _policy_relevant_requirement_bindings(
            contract=contract,
            policy=policy,
            requirement=requirement,
            mode=mode,
        )
        if not candidates:
            # Inference intentionally skips a generated-target truth gate.  A
            # selected requirement that is irrelevant for another reason is
            # also recorded rather than silently reinterpreted.
            skipped.append(requirement_id)
            continue
        available = tuple(
            binding
            for binding in candidates
            if _available(
                example.binding(binding.binding_id), requirement.min_observed_fraction
            )
        )
        met = len(available) == len(candidates)
        if requirement.mode == "min_count":
            met = len(available) >= int(requirement.min_count or 0)
        if not met:
            failed.append(requirement_id)
            available_ids = {binding.binding_id for binding in available}
            missing.extend(
                binding.binding_id
                for binding in candidates
                if binding.binding_id not in available_ids
            )
        elif mode == "inference" and len(candidates) < len(all_candidates):
            # Mixed known/generated target requirements are partially skipped;
            # make that relaxation auditable.
            skipped.append(requirement_id)

    return PolicyResolutionV2(
        policy_id=policy.policy_id,
        mode=mode,
        accepted=not missing and not failed,
        masks=masks,
        missing_required_bindings=tuple(sorted(set(missing))),
        failed_requirements=tuple(sorted(set(failed))),
        skipped_requirements=tuple(sorted(set(skipped))),
    )


__all__ = [
    "POLICY_RESOLUTION_SCHEMA_V2",
    "SEMANTIC_EXAMPLE_SCHEMA_V2",
    "SEMANTIC_WINDOW_SCHEMA_V2",
    "TIME_GRID_AUTHORITY_SCHEMA_V2",
    "BindingPolicyMasksV2",
    "InverseControlExampleV2",
    "PolicyResolutionV2",
    "QualityCallbackV2",
    "SemanticMaterializationError",
    "SemanticTransformCallbackV2",
    "SemanticWindowV2",
    "TimeGridAuthorityV2",
    "build_inverse_control_example_v2",
    "materialize_semantic_window_v2",
    "resolve_policy_v2",
]
