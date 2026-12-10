"""Strict, model-independent Task 5 schema core (v2).

This module is intentionally isolated from the v1 runtime loader.  It provides
only pure parsing, validation and canonicalization primitives for the Task 5
definition work.  In particular, importing this module cannot change how an
existing v1 task, dataset, adapter or evaluator is resolved.

Two representations are explicit:

``gentoka.inverse_control.task_definition/v2``
    Authoring representation.  Bindings are grouped by semantic slot and may
    inherit slot/group timing defaults.

``gentoka.inverse_control/v2``
    Normalized representation.  Bindings are flat and every binding carries a
    fully resolved timing contract.  Policy IDs are opaque; their goal, target
    and selection axes are carried as structured fields and are never parsed
    from the ID.

All mappings fail closed on unknown fields.  The normalized ``to_dict`` output
is therefore suitable for content hashing: every accepted normative field is
represented and no accepted field is silently discarded.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from .timing import CanonicalInterval, interval_for as canonical_interval_for


AUTHORING_SCHEMA_V2 = "gentoka.inverse_control.task_definition/v2"
NORMALIZED_SCHEMA_V2 = "gentoka.inverse_control/v2"

SEMANTIC_SLOTS_V2 = ("state_history", "control_history", "goal", "control_target")
HISTORY_SLOTS_V2 = frozenset(("state_history", "control_history"))
FUTURE_SLOTS_V2 = frozenset(("goal", "control_target"))

SemanticSlotV2 = Literal["state_history", "control_history", "goal", "control_target"]
GoalSemanticKind = Literal["paired_observed", "requested_reference", "counterfactual"]
GoalOperatorKind = Literal["trajectory", "terminal", "increment"]
ControlKind = Literal["request", "command", "voltage", "delivered_measurement", "response_proxy"]
EvidenceStatus = Literal["confirmed", "supported", "candidate", "unknown"]
IntervenabilityClaim = Literal[
    "verified_command", "command_like_candidate", "observational_only", "none"
]
AxisSemantics = Literal["scalar", "physical_component", "transform_coordinate"]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REVISION_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")


class TaskDefinitionV2Error(ValueError):
    """Raised when a Task 5 v2 definition violates its normative contract."""


def _mapping(value: Any, *, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping, got {type(value).__name__}.")
    for key in value:
        if not isinstance(key, str):
            raise TypeError(f"{path} keys must be strings, got {type(key).__name__}.")
    return value


def _reject_unknown(data: Mapping[str, Any], allowed: set[str], *, path: str) -> None:
    unknown = sorted(set(data).difference(allowed))
    if unknown:
        raise TaskDefinitionV2Error(f"{path} contains unknown fields: {unknown!r}.")


def _require_fields(data: Mapping[str, Any], required: set[str], *, path: str) -> None:
    missing = sorted(required.difference(data))
    if missing:
        raise TaskDefinitionV2Error(f"{path} is missing required fields: {missing!r}.")


def _strict_mapping(
    value: Any,
    *,
    path: str,
    allowed: set[str],
    required: set[str] | None = None,
) -> Mapping[str, Any]:
    data = _mapping(value, path=path)
    _reject_unknown(data, allowed, path=path)
    _require_fields(data, allowed if required is None else required, path=path)
    return data


def _nonempty_string(value: Any, *, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TaskDefinitionV2Error(f"{path} must be a non-empty string.")
    if value != value.strip():
        raise TaskDefinitionV2Error(f"{path} must already be stripped.")
    return value


def _optional_string(value: Any, *, path: str) -> str | None:
    if value is None:
        return None
    return _nonempty_string(value, path=path)


def _enum(value: Any, choices: tuple[str, ...], *, path: str) -> str:
    item = _nonempty_string(value, path=path)
    if item not in choices:
        raise TaskDefinitionV2Error(f"{path} must be one of {choices!r}, got {item!r}.")
    return item


def _finite_float(value: Any, *, path: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{path} must be a finite number, got bool.")
    try:
        item = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{path} must be a finite number.") from exc
    if not math.isfinite(item):
        raise TaskDefinitionV2Error(f"{path} must be finite.")
    return 0.0 if item == 0.0 else item


def _strict_int(value: Any, *, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{path} must be an integer.")
    return value


def _strict_bool(value: Any, *, path: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{path} must be a boolean.")
    return value


def _sequence(value: Any, *, path: str, nonempty: bool = False) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{path} must be a sequence.")
    if nonempty and not value:
        raise TaskDefinitionV2Error(f"{path} must not be empty.")
    return value


def _string_tuple(
    value: Any,
    *,
    path: str,
    nonempty: bool = False,
    sort: bool = True,
) -> tuple[str, ...]:
    values = _sequence(value, path=path, nonempty=nonempty)
    parsed = tuple(_nonempty_string(item, path=f"{path}[{idx}]") for idx, item in enumerate(values))
    if len(set(parsed)) != len(parsed):
        raise TaskDefinitionV2Error(f"{path} contains duplicate entries: {parsed!r}.")
    return tuple(sorted(parsed)) if sort else parsed


@dataclass(frozen=True)
class ArtifactRefV2:
    """Immutable, content-addressed reference used by normative semantics."""

    artifact_id: str
    version: str
    sha256: str

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "ArtifactRefV2":
        fields = {"artifact_id", "version", "sha256"}
        data = _strict_mapping(value, path=path, allowed=fields)
        digest = _nonempty_string(data["sha256"], path=f"{path}.sha256")
        if not _SHA256_RE.fullmatch(digest):
            raise TaskDefinitionV2Error(f"{path}.sha256 must be 64 lowercase hexadecimal characters.")
        return cls(
            artifact_id=_nonempty_string(data["artifact_id"], path=f"{path}.artifact_id"),
            version=_nonempty_string(data["version"], path=f"{path}.version"),
            sha256=digest,
        )

    def to_dict(self) -> dict[str, str]:
        return {"artifact_id": self.artifact_id, "version": self.version, "sha256": self.sha256}


def _optional_artifact(value: Any, *, path: str) -> ArtifactRefV2 | None:
    if value is None:
        return None
    return ArtifactRefV2.from_mapping(value, path=path)


@dataclass(frozen=True)
class ParentTaskRefV2:
    """Structured parent-task provenance; bare task names are not accepted."""

    task_id: str
    revision: str | None
    config_sha256: str | None

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "ParentTaskRefV2":
        fields = {"task_id", "revision", "config_sha256"}
        data = _strict_mapping(value, path=path, allowed=fields)
        revision = _optional_string(data["revision"], path=f"{path}.revision")
        digest = _optional_string(data["config_sha256"], path=f"{path}.config_sha256")
        if revision is None and digest is None:
            raise TaskDefinitionV2Error(f"{path} requires revision and/or config_sha256.")
        if revision is not None and not _REVISION_RE.fullmatch(revision):
            raise TaskDefinitionV2Error(f"{path}.revision must use MAJOR.MINOR.PATCH form.")
        if digest is not None and not _SHA256_RE.fullmatch(digest):
            raise TaskDefinitionV2Error(f"{path}.config_sha256 must be 64 lowercase hexadecimal characters.")
        return cls(
            task_id=_nonempty_string(data["task_id"], path=f"{path}.task_id"),
            revision=revision,
            config_sha256=digest,
        )

    def to_dict(self) -> dict[str, str | None]:
        return {
            "task_id": self.task_id,
            "revision": self.revision,
            "config_sha256": self.config_sha256,
        }


@dataclass(frozen=True)
class TaskIdentityV2:
    task_id: str
    revision: str
    family: Literal["inverse_control"]
    parent_tasks: tuple[ParentTaskRefV2, ...]

    @classmethod
    def from_mapping(cls, value: Any, *, path: str = "task") -> "TaskIdentityV2":
        fields = {"id", "revision", "family", "parent_tasks"}
        data = _strict_mapping(value, path=path, allowed=fields)
        revision = _nonempty_string(data["revision"], path=f"{path}.revision")
        if not _REVISION_RE.fullmatch(revision):
            raise TaskDefinitionV2Error(f"{path}.revision must use MAJOR.MINOR.PATCH form.")
        family = _enum(data["family"], ("inverse_control",), path=f"{path}.family")
        parent_values = _sequence(data["parent_tasks"], path=f"{path}.parent_tasks", nonempty=True)
        parents = tuple(
            ParentTaskRefV2.from_mapping(item, path=f"{path}.parent_tasks[{idx}]")
            for idx, item in enumerate(parent_values)
        )
        parent_keys = [(item.task_id, item.revision, item.config_sha256) for item in parents]
        if len(set(parent_keys)) != len(parent_keys):
            raise TaskDefinitionV2Error(f"{path}.parent_tasks contains duplicate structured references.")
        return cls(
            task_id=_nonempty_string(data["id"], path=f"{path}.id"),
            revision=revision,
            family=cast(Literal["inverse_control"], family),
            parent_tasks=tuple(
                sorted(
                    parents,
                    key=lambda item: (item.task_id, item.revision or "", item.config_sha256 or ""),
                )
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.task_id,
            "revision": self.revision,
            "family": self.family,
            "parent_tasks": [item.to_dict() for item in self.parent_tasks],
        }


@dataclass(frozen=True)
class SignalRefV2:
    source: str
    name: str

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "SignalRefV2":
        fields = {"source", "name"}
        data = _strict_mapping(value, path=path, allowed=fields)
        return cls(
            source=_nonempty_string(data["source"], path=f"{path}.source"),
            name=_nonempty_string(data["name"], path=f"{path}.name"),
        )

    @property
    def canonical_name(self) -> str:
        return f"{self.source}-{self.name}"

    def to_dict(self) -> dict[str, str]:
        return {"source": self.source, "name": self.name}


@dataclass(frozen=True)
class TimeIntervalV2:
    """Half-open interval relative to the named time anchor."""

    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        if not self.start_s < self.end_s:
            raise TaskDefinitionV2Error(
                f"Time interval must satisfy start_s < end_s, got {self.start_s} >= {self.end_s}."
            )

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "TimeIntervalV2":
        fields = {"start_s", "end_s"}
        data = _strict_mapping(value, path=path, allowed=fields)
        return cls(
            start_s=_finite_float(data["start_s"], path=f"{path}.start_s"),
            end_s=_finite_float(data["end_s"], path=f"{path}.end_s"),
        )

    def shifted(self, delay_s: float) -> "TimeIntervalV2":
        return TimeIntervalV2(self.start_s + delay_s, self.end_s + delay_s)

    def to_dict(self) -> dict[str, float]:
        return {"start_s": self.start_s, "end_s": self.end_s}


@dataclass(frozen=True)
class SamplingSpecV2:
    alignment: Literal["nearest"]
    tolerance_s: float | None
    boundary: Literal["pad_missing"]

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "SamplingSpecV2":
        fields = {"alignment", "tolerance_s", "boundary"}
        data = _strict_mapping(value, path=path, allowed=fields)
        alignment = _enum(data["alignment"], ("nearest",), path=f"{path}.alignment")
        boundary = _enum(data["boundary"], ("pad_missing",), path=f"{path}.boundary")
        tolerance = data["tolerance_s"]
        parsed_tolerance = None if tolerance is None else _finite_float(tolerance, path=f"{path}.tolerance_s")
        if parsed_tolerance is not None and parsed_tolerance <= 0:
            raise TaskDefinitionV2Error(f"{path}.tolerance_s must be positive when provided.")
        return cls(
            alignment=cast(Literal["nearest"], alignment),
            tolerance_s=parsed_tolerance,
            boundary=cast(Literal["pad_missing"], boundary),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "alignment": self.alignment,
            "tolerance_s": self.tolerance_s,
            "boundary": self.boundary,
        }


@dataclass(frozen=True)
class TimingOverrideV2:
    window: TimeIntervalV2 | None
    delay_s: float | None
    sampling: SamplingSpecV2 | None

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "TimingOverrideV2":
        fields = {"window", "delay_s", "sampling"}
        data = _strict_mapping(value, path=path, allowed=fields, required=set())
        if not data:
            raise TaskDefinitionV2Error(f"{path} must override at least one timing field.")
        delay_raw = data.get("delay_s")
        delay = None if delay_raw is None else _finite_float(delay_raw, path=f"{path}.delay_s")
        if delay is not None and delay < 0:
            raise TaskDefinitionV2Error(f"{path}.delay_s must be non-negative.")
        return cls(
            window=None
            if data.get("window") is None
            else TimeIntervalV2.from_mapping(data["window"], path=f"{path}.window"),
            delay_s=delay,
            sampling=None
            if data.get("sampling") is None
            else SamplingSpecV2.from_mapping(data["sampling"], path=f"{path}.sampling"),
        )


@dataclass(frozen=True)
class ResolvedTimingV2:
    window: TimeIntervalV2
    delay_s: float
    sampling: SamplingSpecV2

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "ResolvedTimingV2":
        fields = {"window", "delay_s", "sampling"}
        data = _strict_mapping(value, path=path, allowed=fields)
        delay = _finite_float(data["delay_s"], path=f"{path}.delay_s")
        if delay < 0:
            raise TaskDefinitionV2Error(f"{path}.delay_s must be non-negative.")
        return cls(
            window=TimeIntervalV2.from_mapping(data["window"], path=f"{path}.window"),
            delay_s=delay,
            sampling=SamplingSpecV2.from_mapping(data["sampling"], path=f"{path}.sampling"),
        )

    @property
    def effective_interval(self) -> CanonicalInterval:
        """Return the sampled interval after applying the explicit delay."""

        return canonical_interval_for({"timing": self.to_dict()})

    def to_dict(self) -> dict[str, Any]:
        return {
            "window": self.window.to_dict(),
            "delay_s": self.delay_s,
            "sampling": self.sampling.to_dict(),
        }


@dataclass(frozen=True)
class TimeFrameV2:
    anchor: Literal["t_cut"]
    interval_convention: Literal["left_closed_right_open"]
    tick_hz: int
    candidate_stride_s: float
    time_grid_ref: ArtifactRefV2

    @classmethod
    def from_mapping(cls, value: Any, *, path: str = "time") -> "TimeFrameV2":
        fields = {"anchor", "interval_convention", "tick_hz", "candidate_stride_s", "time_grid_ref"}
        data = _strict_mapping(value, path=path, allowed=fields)
        anchor = _enum(data["anchor"], ("t_cut",), path=f"{path}.anchor")
        convention = _enum(
            data["interval_convention"],
            ("left_closed_right_open",),
            path=f"{path}.interval_convention",
        )
        tick_hz = _strict_int(data["tick_hz"], path=f"{path}.tick_hz")
        if tick_hz <= 0:
            raise TaskDefinitionV2Error(f"{path}.tick_hz must be positive.")
        candidate_stride_s = _finite_float(
            data["candidate_stride_s"], path=f"{path}.candidate_stride_s"
        )
        if candidate_stride_s <= 0:
            raise TaskDefinitionV2Error(f"{path}.candidate_stride_s must be positive.")
        return cls(
            anchor=cast(Literal["t_cut"], anchor),
            interval_convention=cast(Literal["left_closed_right_open"], convention),
            tick_hz=tick_hz,
            candidate_stride_s=candidate_stride_s,
            time_grid_ref=ArtifactRefV2.from_mapping(data["time_grid_ref"], path=f"{path}.time_grid_ref"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor": self.anchor,
            "interval_convention": self.interval_convention,
            "tick_hz": self.tick_hz,
            "candidate_stride_s": self.candidate_stride_s,
            "time_grid_ref": self.time_grid_ref.to_dict(),
        }


@dataclass(frozen=True)
class AuthoringTimeV2:
    """
    Resolve the authoring-level default and optional per-binding timing overrides into explicit
    sampling and interval values. The physical interval is relative to the declared anchor; time
    values remain seconds until qualified by the time-grid authority.
    """
    frame: TimeFrameV2
    windows: tuple[tuple[SemanticSlotV2, TimeIntervalV2], ...]
    sampling: SamplingSpecV2
    group_overrides: tuple[tuple[str, TimingOverrideV2], ...]

    @classmethod
    def from_mapping(cls, value: Any, *, path: str = "time") -> "AuthoringTimeV2":
        fields = {
            "anchor",
            "interval_convention",
            "tick_hz",
            "candidate_stride_s",
            "time_grid_ref",
            "windows",
            "sampling",
            "group_overrides",
        }
        data = _strict_mapping(value, path=path, allowed=fields)
        frame = TimeFrameV2.from_mapping(
            {
                "anchor": data["anchor"],
                "interval_convention": data["interval_convention"],
                "tick_hz": data["tick_hz"],
                "candidate_stride_s": data["candidate_stride_s"],
                "time_grid_ref": data["time_grid_ref"],
            },
            path=path,
        )
        windows_raw = _mapping(data["windows"], path=f"{path}.windows")
        if set(windows_raw) != set(SEMANTIC_SLOTS_V2):
            missing = sorted(set(SEMANTIC_SLOTS_V2).difference(windows_raw))
            extra = sorted(set(windows_raw).difference(SEMANTIC_SLOTS_V2))
            raise TaskDefinitionV2Error(
                f"{path}.windows must define exactly {SEMANTIC_SLOTS_V2!r}; missing={missing!r}, extra={extra!r}."
            )
        windows = tuple(
            (
                cast(SemanticSlotV2, slot),
                TimeIntervalV2.from_mapping(windows_raw[slot], path=f"{path}.windows.{slot}"),
            )
            for slot in SEMANTIC_SLOTS_V2
        )
        group_raw = _mapping(data["group_overrides"], path=f"{path}.group_overrides")
        group_overrides = tuple(
            (
                _nonempty_string(group, path=f"{path}.group_overrides key"),
                TimingOverrideV2.from_mapping(item, path=f"{path}.group_overrides.{group}"),
            )
            for group, item in sorted(group_raw.items())
        )
        return cls(
            frame=frame,
            windows=windows,
            sampling=SamplingSpecV2.from_mapping(data["sampling"], path=f"{path}.sampling"),
            group_overrides=group_overrides,
        )

    def resolve(self, *, slot: SemanticSlotV2, group: str, binding: TimingOverrideV2 | None) -> ResolvedTimingV2:
        group_override = dict(self.group_overrides).get(group)
        window = dict(self.windows)[slot]
        delay_s = 0.0
        sampling = self.sampling
        for override in (group_override, binding):
            if override is None:
                continue
            if override.window is not None:
                window = override.window
            if override.delay_s is not None:
                delay_s = override.delay_s
            if override.sampling is not None:
                sampling = override.sampling
        return ResolvedTimingV2(window=window, delay_s=delay_s, sampling=sampling)


@dataclass(frozen=True)
class MaskContractV2:
    """
    Fixed component/time-element mask algebra for Task 5 v2.

    Declares the allowed component/time-element mask algebra as normative physical semantics.
    Presence and quality describe observations, whereas applicability and policy describe whether
    elements are eligible/requested. Neither a codec nor a loss may silently replace these masks
    with positional assumptions.
    """

    granularity: Literal["component_time"]
    observed_mask_source: Literal["presence_and_alignment"]
    quality_mask_source: Literal["binding_quality_rule"]
    presence_alignment_separate: Literal[True]
    condition_requires: tuple[str, ...]
    supervision_requires: tuple[str, ...]
    condition_generation_disjoint: Literal[True]
    inference_generation_requires_observed: Literal[False]

    @classmethod
    def from_mapping(cls, value: Any, *, path: str = "masks") -> "MaskContractV2":
        fields = {
            "granularity",
            "observed_mask_source",
            "quality_mask_source",
            "presence_alignment_separate",
            "condition_requires",
            "supervision_requires",
            "condition_generation_disjoint",
            "inference_generation_requires_observed",
        }
        data = _strict_mapping(value, path=path, allowed=fields)
        granularity = _enum(data["granularity"], ("component_time",), path=f"{path}.granularity")
        observed_source = _enum(
            data["observed_mask_source"],
            ("presence_and_alignment",),
            path=f"{path}.observed_mask_source",
        )
        quality_source = _enum(
            data["quality_mask_source"],
            ("binding_quality_rule",),
            path=f"{path}.quality_mask_source",
        )
        presence_separate = _strict_bool(
            data["presence_alignment_separate"], path=f"{path}.presence_alignment_separate"
        )
        if not presence_separate:
            raise TaskDefinitionV2Error(f"{path}.presence_alignment_separate must be true.")
        condition_requires = _string_tuple(data["condition_requires"], path=f"{path}.condition_requires")
        if condition_requires != ("observed", "quality"):
            raise TaskDefinitionV2Error(
                f"{path}.condition_requires must contain exactly ['observed', 'quality']."
            )
        supervision_requires = _string_tuple(
            data["supervision_requires"], path=f"{path}.supervision_requires"
        )
        if supervision_requires != ("generation", "observed", "quality"):
            raise TaskDefinitionV2Error(
                f"{path}.supervision_requires must contain exactly ['observed', 'quality', 'generation']."
            )
        disjoint = _strict_bool(
            data["condition_generation_disjoint"], path=f"{path}.condition_generation_disjoint"
        )
        if not disjoint:
            raise TaskDefinitionV2Error(f"{path}.condition_generation_disjoint must be true.")
        inference_requires_observed = _strict_bool(
            data["inference_generation_requires_observed"],
            path=f"{path}.inference_generation_requires_observed",
        )
        if inference_requires_observed:
            raise TaskDefinitionV2Error(f"{path}.inference_generation_requires_observed must be false.")
        return cls(
            granularity=cast(Literal["component_time"], granularity),
            observed_mask_source=cast(Literal["presence_and_alignment"], observed_source),
            quality_mask_source=cast(Literal["binding_quality_rule"], quality_source),
            presence_alignment_separate=cast(Literal[True], presence_separate),
            condition_requires=condition_requires,
            supervision_requires=supervision_requires,
            condition_generation_disjoint=cast(Literal[True], disjoint),
            inference_generation_requires_observed=cast(Literal[False], inference_requires_observed),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "granularity": self.granularity,
            "observed_mask_source": self.observed_mask_source,
            "quality_mask_source": self.quality_mask_source,
            "presence_alignment_separate": self.presence_alignment_separate,
            "condition_requires": list(self.condition_requires),
            "supervision_requires": list(self.supervision_requires),
            "condition_generation_disjoint": self.condition_generation_disjoint,
            "inference_generation_requires_observed": self.inference_generation_requires_observed,
        }


@dataclass(frozen=True)
class ValueSpaceV2:
    native_units: str
    representation: Literal["absolute", "delta"]

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "ValueSpaceV2":
        fields = {"native_units", "representation"}
        data = _strict_mapping(value, path=path, allowed=fields)
        representation = _enum(
            data["representation"], ("absolute", "delta"), path=f"{path}.representation"
        )
        return cls(
            native_units=_nonempty_string(data["native_units"], path=f"{path}.native_units"),
            representation=cast(Literal["absolute", "delta"], representation),
        )

    def to_dict(self) -> dict[str, str]:
        return {"native_units": self.native_units, "representation": self.representation}


@dataclass(frozen=True)
class NormalizationRefV2:
    """Adapter-scoped normalization provenance; it cannot redefine native values."""

    scope: Literal["adapter"]
    artifact: ArtifactRefV2

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "NormalizationRefV2":
        fields = {"scope", "artifact"}
        data = _strict_mapping(value, path=path, allowed=fields)
        scope = _enum(data["scope"], ("adapter",), path=f"{path}.scope")
        return cls(
            scope=cast(Literal["adapter"], scope),
            artifact=ArtifactRefV2.from_mapping(data["artifact"], path=f"{path}.artifact"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"scope": self.scope, "artifact": self.artifact.to_dict()}


def _optional_normalization(value: Any, *, path: str) -> NormalizationRefV2 | None:
    if value is None:
        return None
    return NormalizationRefV2.from_mapping(value, path=path)


@dataclass(frozen=True)
class ComponentSelectorV2:
    """Ordered, named physical components with catalog and evidence authority."""

    axis: str
    components: tuple[str, ...]
    catalog_ref: ArtifactRefV2
    evidence_ref: ArtifactRefV2

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "ComponentSelectorV2":
        fields = {"axis", "components", "catalog_ref", "evidence_ref"}
        data = _strict_mapping(value, path=path, allowed=fields)
        return cls(
            axis=_nonempty_string(data["axis"], path=f"{path}.axis"),
            components=_string_tuple(
                data["components"], path=f"{path}.components", nonempty=True, sort=False
            ),
            catalog_ref=ArtifactRefV2.from_mapping(data["catalog_ref"], path=f"{path}.catalog_ref"),
            evidence_ref=ArtifactRefV2.from_mapping(data["evidence_ref"], path=f"{path}.evidence_ref"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "components": list(self.components),
            "catalog_ref": self.catalog_ref.to_dict(),
            "evidence_ref": self.evidence_ref.to_dict(),
        }


@dataclass(frozen=True)
class AxisSelectorV2:
    """Index selection over a versioned transform-space axis."""

    axis: str
    start: int
    stop: int
    order: Literal["transform_manifest"]

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "AxisSelectorV2":
        fields = {"axis", "start", "stop", "order"}
        data = _strict_mapping(value, path=path, allowed=fields)
        start = _strict_int(data["start"], path=f"{path}.start")
        stop = _strict_int(data["stop"], path=f"{path}.stop")
        if start < 0 or stop <= start:
            raise TaskDefinitionV2Error(f"{path} requires 0 <= start < stop.")
        order = _enum(data["order"], ("transform_manifest",), path=f"{path}.order")
        return cls(
            axis=_nonempty_string(data["axis"], path=f"{path}.axis"),
            start=start,
            stop=stop,
            order=cast(Literal["transform_manifest"], order),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"axis": self.axis, "start": self.start, "stop": self.stop, "order": self.order}


@dataclass(frozen=True)
class GoalOperatorV2:
    kind: GoalOperatorKind
    reference_binding_id: str | None

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "GoalOperatorV2":
        fields = {"kind", "reference_binding_id"}
        data = _strict_mapping(value, path=path, allowed=fields)
        kind = _enum(data["kind"], ("trajectory", "terminal", "increment"), path=f"{path}.kind")
        reference = _optional_string(data["reference_binding_id"], path=f"{path}.reference_binding_id")
        if kind == "increment" and reference is None:
            raise TaskDefinitionV2Error(f"{path}.reference_binding_id is required for increment goals.")
        if kind != "increment" and reference is not None:
            raise TaskDefinitionV2Error(
                f"{path}.reference_binding_id is only valid for increment goals."
            )
        return cls(kind=cast(GoalOperatorKind, kind), reference_binding_id=reference)

    def to_dict(self) -> dict[str, str | None]:
        return {"kind": self.kind, "reference_binding_id": self.reference_binding_id}


@dataclass(frozen=True)
class ReachabilitySpecV2:
    scope: Literal["paired_observed_support", "registered_domain", "unverified"]
    out_of_domain: Literal["reject", "mark_out_of_domain"]
    domain_ref: ArtifactRefV2 | None

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "ReachabilitySpecV2":
        fields = {"scope", "out_of_domain", "domain_ref"}
        data = _strict_mapping(value, path=path, allowed=fields)
        scope = _enum(
            data["scope"],
            ("paired_observed_support", "registered_domain", "unverified"),
            path=f"{path}.scope",
        )
        out_of_domain = _enum(
            data["out_of_domain"], ("reject", "mark_out_of_domain"), path=f"{path}.out_of_domain"
        )
        domain_ref = _optional_artifact(data["domain_ref"], path=f"{path}.domain_ref")
        if scope in ("paired_observed_support", "registered_domain") and domain_ref is None:
            raise TaskDefinitionV2Error(f"{path}.domain_ref is required for scope={scope!r}.")
        if scope == "unverified" and domain_ref is not None:
            raise TaskDefinitionV2Error(f"{path}.domain_ref must be null for unverified reachability.")
        return cls(
            scope=cast(Literal["paired_observed_support", "registered_domain", "unverified"], scope),
            out_of_domain=cast(Literal["reject", "mark_out_of_domain"], out_of_domain),
            domain_ref=domain_ref,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "out_of_domain": self.out_of_domain,
            "domain_ref": None if self.domain_ref is None else self.domain_ref.to_dict(),
        }


@dataclass(frozen=True)
class ControlSemanticsV2:
    control_kind: ControlKind
    evidence_status: EvidenceStatus
    intervenability_claim: IntervenabilityClaim
    evidence_ref: ArtifactRefV2 | None

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "ControlSemanticsV2":
        fields = {"control_kind", "evidence_status", "intervenability_claim", "evidence_ref"}
        data = _strict_mapping(value, path=path, allowed=fields)
        control_kind = _enum(
            data["control_kind"],
            ("request", "command", "voltage", "delivered_measurement", "response_proxy"),
            path=f"{path}.control_kind",
        )
        evidence_status = _enum(
            data["evidence_status"],
            ("confirmed", "supported", "candidate", "unknown"),
            path=f"{path}.evidence_status",
        )
        claim = _enum(
            data["intervenability_claim"],
            ("verified_command", "command_like_candidate", "observational_only", "none"),
            path=f"{path}.intervenability_claim",
        )
        evidence_ref = _optional_artifact(data["evidence_ref"], path=f"{path}.evidence_ref")
        # Evidence and control kind constrain which claims may accompany a measured control signal.
        if evidence_status == "unknown" and evidence_ref is not None:
            raise TaskDefinitionV2Error(f"{path}.evidence_ref must be null when evidence_status='unknown'.")
        if evidence_status != "unknown" and evidence_ref is None:
            raise TaskDefinitionV2Error(f"{path}.evidence_ref is required when evidence_status={evidence_status!r}.")
        observational = control_kind in ("delivered_measurement", "response_proxy")
        if observational and claim not in ("observational_only", "none"):
            raise TaskDefinitionV2Error(
                f"{path} cannot claim intervenability for observational control_kind={control_kind!r}."
            )
        if claim == "verified_command" and evidence_status not in ("confirmed", "supported"):
            raise TaskDefinitionV2Error(
                f"{path}.intervenability_claim='verified_command' requires confirmed/supported evidence."
            )
        if claim == "verified_command" and control_kind not in ("request", "command", "voltage"):
            raise TaskDefinitionV2Error(
                f"{path}.intervenability_claim='verified_command' is incompatible with {control_kind!r}."
            )
        return cls(
            control_kind=cast(ControlKind, control_kind),
            evidence_status=cast(EvidenceStatus, evidence_status),
            intervenability_claim=cast(IntervenabilityClaim, claim),
            evidence_ref=evidence_ref,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "control_kind": self.control_kind,
            "evidence_status": self.evidence_status,
            "intervenability_claim": self.intervenability_claim,
            "evidence_ref": None if self.evidence_ref is None else self.evidence_ref.to_dict(),
        }


@dataclass(frozen=True)
class BindingSpecV2:
    """
    Canonical definition for one unique semantic binding: raw source identity, slot/group, resolved
    timing, native value space and optional normalization and named component/axis authority.
    Quality, goal and control semantics are validated according to slot. The effective delayed
    interval must remain on its intended side of t_cut.
    """
    binding_id: str
    slot: SemanticSlotV2
    signal: SignalRefV2
    group: str
    timing: ResolvedTimingV2
    goal_semantics: GoalSemanticKind | None
    control_semantics: ControlSemanticsV2 | None
    goal_operator: GoalOperatorV2 | None
    reachability: ReachabilitySpecV2 | None
    axis_semantics: AxisSemantics
    component_selector: ComponentSelectorV2 | None
    axis_selector: AxisSelectorV2 | None
    value_space: ValueSpaceV2
    semantic_transform_ref: ArtifactRefV2 | None
    normalization_ref: NormalizationRefV2 | None
    quality_rule_ref: ArtifactRefV2 | None

    _BASE_FIELDS = {
        "binding_id",
        "signal",
        "group",
        "goal_semantics",
        "control_semantics",
        "goal_operator",
        "reachability",
        "axis_semantics",
        "component_selector",
        "axis_selector",
        "value_space",
        "semantic_transform_ref",
        "normalization_ref",
        "quality_rule_ref",
    }

    @classmethod
    def from_authoring_mapping(
        cls,
        value: Any,
        *,
        slot: SemanticSlotV2,
        timing: ResolvedTimingV2,
        path: str,
    ) -> "BindingSpecV2":
        data = _strict_mapping(
            value,
            path=path,
            allowed=cls._BASE_FIELDS | {"timing"},
            required=cls._BASE_FIELDS,
        )
        return cls._from_fields(data, slot=slot, timing=timing, path=path)

    @classmethod
    def from_normalized_mapping(cls, value: Any, *, path: str) -> "BindingSpecV2":
        fields = cls._BASE_FIELDS | {"slot", "timing"}
        data = _strict_mapping(value, path=path, allowed=fields)
        slot_raw = _enum(data["slot"], SEMANTIC_SLOTS_V2, path=f"{path}.slot")
        timing = ResolvedTimingV2.from_mapping(data["timing"], path=f"{path}.timing")
        return cls._from_fields(data, slot=cast(SemanticSlotV2, slot_raw), timing=timing, path=path)

    @classmethod
    def _from_fields(
        cls,
        data: Mapping[str, Any],
        *,
        slot: SemanticSlotV2,
        timing: ResolvedTimingV2,
        path: str,
    ) -> "BindingSpecV2":
        goal_semantics_raw = data["goal_semantics"]
        goal_semantics = None
        if goal_semantics_raw is not None:
            goal_semantics = cast(
                GoalSemanticKind,
                _enum(
                    goal_semantics_raw,
                    ("paired_observed", "requested_reference", "counterfactual"),
                    path=f"{path}.goal_semantics",
                ),
            )
        control_semantics = None
        if data["control_semantics"] is not None:
            control_semantics = ControlSemanticsV2.from_mapping(
                data["control_semantics"], path=f"{path}.control_semantics"
            )
        goal_operator = None
        if data["goal_operator"] is not None:
            goal_operator = GoalOperatorV2.from_mapping(data["goal_operator"], path=f"{path}.goal_operator")
        reachability = None
        if data["reachability"] is not None:
            reachability = ReachabilitySpecV2.from_mapping(data["reachability"], path=f"{path}.reachability")
        axis_semantics = cast(
            AxisSemantics,
            _enum(
                data["axis_semantics"],
                ("scalar", "physical_component", "transform_coordinate"),
                path=f"{path}.axis_semantics",
            ),
        )
        component_selector = None
        if data["component_selector"] is not None:
            component_selector = ComponentSelectorV2.from_mapping(
                data["component_selector"], path=f"{path}.component_selector"
            )
        axis_selector = None
        if data["axis_selector"] is not None:
            axis_selector = AxisSelectorV2.from_mapping(data["axis_selector"], path=f"{path}.axis_selector")
        semantic_transform = _optional_artifact(
            data["semantic_transform_ref"], path=f"{path}.semantic_transform_ref"
        )
        binding = cls(
            binding_id=_nonempty_string(data["binding_id"], path=f"{path}.binding_id"),
            slot=slot,
            signal=SignalRefV2.from_mapping(data["signal"], path=f"{path}.signal"),
            group=_nonempty_string(data["group"], path=f"{path}.group"),
            timing=timing,
            goal_semantics=goal_semantics,
            control_semantics=control_semantics,
            goal_operator=goal_operator,
            reachability=reachability,
            axis_semantics=axis_semantics,
            component_selector=component_selector,
            axis_selector=axis_selector,
            value_space=ValueSpaceV2.from_mapping(data["value_space"], path=f"{path}.value_space"),
            semantic_transform_ref=semantic_transform,
            normalization_ref=_optional_normalization(
                data["normalization_ref"], path=f"{path}.normalization_ref"
            ),
            quality_rule_ref=_optional_artifact(data["quality_rule_ref"], path=f"{path}.quality_rule_ref"),
        )
        binding._validate_semantics(path=path)
        return binding

    def _validate_semantics(self, *, path: str) -> None:
        # Physical quality, goal, and control semantics must be declared consistently with each slot.
        """
        Check slot-dependent semantic fields, native axis selectors, policy-relevant evidence and
        resolved delayed interval. Time validation applies to the effective interval rather than
        just the unshifted authoring bounds.
        """
        if self.quality_rule_ref is None:
            raise TaskDefinitionV2Error(
                f"{path}.quality_rule_ref is required so quality remains separate from presence/alignment."
            )
        is_goal = self.slot == "goal"
        is_control = self.slot in ("control_history", "control_target")
        if is_goal != (self.goal_semantics is not None):
            raise TaskDefinitionV2Error(f"{path}.goal_semantics must be set exactly for goal bindings.")
        if is_goal != (self.goal_operator is not None):
            raise TaskDefinitionV2Error(f"{path}.goal_operator must be set exactly for goal bindings.")
        if is_goal != (self.reachability is not None):
            raise TaskDefinitionV2Error(f"{path}.reachability must be set exactly for goal bindings.")
        if is_control != (self.control_semantics is not None):
            raise TaskDefinitionV2Error(
                f"{path}.control_semantics must be set exactly for control_history/control_target bindings."
            )
        if self.goal_semantics == "paired_observed" and self.reachability is not None:
            if self.reachability.scope != "paired_observed_support":
                raise TaskDefinitionV2Error(
                    f"{path}.goal_semantics='paired_observed' requires paired_observed_support reachability."
                )
        if self.goal_semantics in ("requested_reference", "counterfactual") and self.reachability is not None:
            if self.reachability.scope == "paired_observed_support":
                raise TaskDefinitionV2Error(
                    f"{path}.{self.goal_semantics} cannot claim paired_observed_support reachability."
                )

        if self.axis_semantics == "scalar":
            if self.component_selector is not None or self.axis_selector is not None:
                raise TaskDefinitionV2Error(f"{path} scalar bindings cannot define component/axis selectors.")
        elif self.axis_semantics == "physical_component":
            if self.component_selector is None or self.axis_selector is not None:
                raise TaskDefinitionV2Error(
                    f"{path} physical_component bindings require only component_selector."
                )
        elif self.axis_semantics == "transform_coordinate":
            if self.axis_selector is None or self.component_selector is not None:
                raise TaskDefinitionV2Error(
                    f"{path} transform_coordinate bindings require only axis_selector."
                )
            if self.semantic_transform_ref is None:
                raise TaskDefinitionV2Error(
                    f"{path} transform_coordinate bindings require semantic_transform_ref."
                )
        if self.slot == "control_target" and self.value_space.representation != "absolute":
            raise TaskDefinitionV2Error(
                f"{path} control_target canonical value_space must use representation='absolute'."
            )

        # Check the effective delayed interval against the cut-time boundary.
        effective = self.timing.effective_interval
        eps = 1e-12
        if self.slot in HISTORY_SLOTS_V2 and effective.end_s > eps:
            raise TaskDefinitionV2Error(
                f"{path} history effective interval must end at or before t_cut, got {effective!r}."
            )
        if self.slot in FUTURE_SLOTS_V2 and effective.start_s < -eps:
            raise TaskDefinitionV2Error(
                f"{path} future effective interval must start at or after t_cut, got {effective!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "binding_id": self.binding_id,
            "slot": self.slot,
            "signal": self.signal.to_dict(),
            "group": self.group,
            "timing": self.timing.to_dict(),
            "goal_semantics": self.goal_semantics,
            "control_semantics": None if self.control_semantics is None else self.control_semantics.to_dict(),
            "goal_operator": None if self.goal_operator is None else self.goal_operator.to_dict(),
            "reachability": None if self.reachability is None else self.reachability.to_dict(),
            "axis_semantics": self.axis_semantics,
            "component_selector": None if self.component_selector is None else self.component_selector.to_dict(),
            "axis_selector": None if self.axis_selector is None else self.axis_selector.to_dict(),
            "value_space": self.value_space.to_dict(),
            "semantic_transform_ref": None
            if self.semantic_transform_ref is None
            else self.semantic_transform_ref.to_dict(),
            "normalization_ref": None if self.normalization_ref is None else self.normalization_ref.to_dict(),
            "quality_rule_ref": None if self.quality_rule_ref is None else self.quality_rule_ref.to_dict(),
        }


@dataclass(frozen=True)
class AvailabilityRequirementV2:
    """Slot-scoped materialization gate used by a structured selection policy.

    Future-slot requirements are meaningful for offline train/evaluation
    cohorts, where goal conditions and target supervision must be present.
    Inference materializers must apply only requirements selected by their
    inference policy/profile and must never require an unobserved generated
    target merely to allocate its generation mask.
    """

    requirement_id: str
    slot: SemanticSlotV2
    groups: tuple[str, ...]
    mode: Literal["all", "min_count"]
    min_count: int | None
    min_observed_fraction: float

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "AvailabilityRequirementV2":
        fields = {
            "requirement_id",
            "slot",
            "groups",
            "mode",
            "min_count",
            "min_observed_fraction",
        }
        data = _strict_mapping(value, path=path, allowed=fields)
        slot = _enum(
            data["slot"],
            SEMANTIC_SLOTS_V2,
            path=f"{path}.slot",
        )
        mode = _enum(data["mode"], ("all", "min_count"), path=f"{path}.mode")
        min_count_raw = data["min_count"]
        min_count = None if min_count_raw is None else _strict_int(min_count_raw, path=f"{path}.min_count")
        if mode == "all" and min_count is not None:
            raise TaskDefinitionV2Error(f"{path}.min_count must be null when mode='all'.")
        if mode == "min_count" and (min_count is None or min_count <= 0):
            raise TaskDefinitionV2Error(f"{path}.min_count must be positive when mode='min_count'.")
        observed_fraction = _finite_float(
            data["min_observed_fraction"], path=f"{path}.min_observed_fraction"
        )
        if not 0 < observed_fraction <= 1:
            raise TaskDefinitionV2Error(f"{path}.min_observed_fraction must be in (0, 1].")
        return cls(
            requirement_id=_nonempty_string(data["requirement_id"], path=f"{path}.requirement_id"),
            slot=cast(SemanticSlotV2, slot),
            groups=_string_tuple(data["groups"], path=f"{path}.groups", nonempty=True),
            mode=cast(Literal["all", "min_count"], mode),
            min_count=min_count,
            min_observed_fraction=observed_fraction,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "requirement_id": self.requirement_id,
            "slot": self.slot,
            "groups": list(self.groups),
            "mode": self.mode,
            "min_count": self.min_count,
            "min_observed_fraction": self.min_observed_fraction,
        }


@dataclass(frozen=True)
class PolicyAxesV2:
    goal: str
    target: str
    selection: str

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "PolicyAxesV2":
        fields = {"goal", "target", "selection"}
        data = _strict_mapping(value, path=path, allowed=fields)
        return cls(
            goal=_nonempty_string(data["goal"], path=f"{path}.goal"),
            target=_nonempty_string(data["target"], path=f"{path}.target"),
            selection=_nonempty_string(data["selection"], path=f"{path}.selection"),
        )

    def to_dict(self) -> dict[str, str]:
        return {"goal": self.goal, "target": self.target, "selection": self.selection}


@dataclass(frozen=True)
class GoalPolicyV2:
    enabled_groups: tuple[str, ...]
    required_groups: tuple[str, ...]

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "GoalPolicyV2":
        fields = {"enabled_groups", "required_groups"}
        data = _strict_mapping(value, path=path, allowed=fields)
        enabled = _string_tuple(data["enabled_groups"], path=f"{path}.enabled_groups")
        required = _string_tuple(data["required_groups"], path=f"{path}.required_groups")
        if not set(required).issubset(enabled):
            raise TaskDefinitionV2Error(f"{path}.required_groups must be a subset of enabled_groups.")
        return cls(enabled_groups=enabled, required_groups=required)

    def to_dict(self) -> dict[str, list[str]]:
        return {"enabled_groups": list(self.enabled_groups), "required_groups": list(self.required_groups)}


@dataclass(frozen=True)
class ControlPolicyV2:
    """Future-control disposition for one target axis.

    ``known_future_groups`` are explicitly supplied exogenous quantities, not
    ground-truth values for any generated group.  Their required disjointness
    from ``generated_groups`` is the policy-level form of the condition /
    generation mask invariant.
    """

    generated_groups: tuple[str, ...]
    required_groups: tuple[str, ...]
    known_future_groups: tuple[str, ...]

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "ControlPolicyV2":
        fields = {"generated_groups", "required_groups", "known_future_groups"}
        data = _strict_mapping(value, path=path, allowed=fields)
        generated = _string_tuple(
            data["generated_groups"], path=f"{path}.generated_groups", nonempty=True
        )
        required = _string_tuple(data["required_groups"], path=f"{path}.required_groups")
        known_future = _string_tuple(
            data["known_future_groups"], path=f"{path}.known_future_groups"
        )
        if not set(required).issubset(generated):
            raise TaskDefinitionV2Error(f"{path}.required_groups must be a subset of generated_groups.")
        overlap = sorted(set(generated).intersection(known_future))
        if overlap:
            raise TaskDefinitionV2Error(
                f"{path} groups cannot be both generated and known-future: {overlap!r}."
            )
        return cls(
            generated_groups=generated,
            required_groups=required,
            known_future_groups=known_future,
        )

    @property
    def known_groups(self) -> tuple[str, ...]:
        """Compatibility-neutral shorthand for schema authors and resolvers."""

        return self.known_future_groups

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "generated_groups": list(self.generated_groups),
            "required_groups": list(self.required_groups),
            "known_future_groups": list(self.known_future_groups),
        }


@dataclass(frozen=True)
class SelectionPolicyV2:
    required_context_groups: tuple[str, ...]
    availability_requirement_ids: tuple[str, ...]

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "SelectionPolicyV2":
        fields = {"required_context_groups", "availability_requirement_ids"}
        data = _strict_mapping(value, path=path, allowed=fields)
        return cls(
            required_context_groups=_string_tuple(
                data["required_context_groups"], path=f"{path}.required_context_groups"
            ),
            availability_requirement_ids=_string_tuple(
                data["availability_requirement_ids"],
                path=f"{path}.availability_requirement_ids",
            ),
        )

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "required_context_groups": list(self.required_context_groups),
            "availability_requirement_ids": list(self.availability_requirement_ids),
        }


@dataclass(frozen=True)
class PolicySpecV2:
    """One resolved policy with opaque identity and structured semantic axes."""

    policy_id: str
    axes: PolicyAxesV2
    goal: GoalPolicyV2
    control: ControlPolicyV2
    selection: SelectionPolicyV2

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "PolicySpecV2":
        fields = {"policy_id", "axes", "goal", "control", "selection"}
        data = _strict_mapping(value, path=path, allowed=fields)
        return cls(
            policy_id=_nonempty_string(data["policy_id"], path=f"{path}.policy_id"),
            axes=PolicyAxesV2.from_mapping(data["axes"], path=f"{path}.axes"),
            goal=GoalPolicyV2.from_mapping(data["goal"], path=f"{path}.goal"),
            control=ControlPolicyV2.from_mapping(data["control"], path=f"{path}.control"),
            selection=SelectionPolicyV2.from_mapping(data["selection"], path=f"{path}.selection"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "axes": self.axes.to_dict(),
            "goal": self.goal.to_dict(),
            "control": self.control.to_dict(),
            "selection": self.selection.to_dict(),
        }


@dataclass(frozen=True)
class InverseTaskContractV2:
    """
    The normalized v2 task authority binds identity, physical bindings, timing and structured
    goal/control/selection axes. Policy IDs are opaque lookup keys. Repeated axis identities must
    carry identical payloads, and selector resolution is explicitly slot-scoped. The normalized
    contract is independent of model representation or checkpoint.
    """
    schema: Literal["gentoka.inverse_control/v2"]
    task: TaskIdentityV2
    time: TimeFrameV2
    masks: MaskContractV2
    bindings: tuple[BindingSpecV2, ...]
    availability_requirements: tuple[AvailabilityRequirementV2, ...]
    policies: tuple[PolicySpecV2, ...]

    def validate(self) -> None:
        """
        Validate cross-references after individual record parsing. Enforce unique binding/policy
        identity, consistent authority for repeated structured axes and group selectors within
        their respective slots. This step rejects semantic ambiguity before any dataset record is
        materialized.
        """
        binding_ids = [item.binding_id for item in self.bindings]
        if len(set(binding_ids)) != len(binding_ids):
            raise TaskDefinitionV2Error("bindings.binding_id values must be unique.")
        semantic_uses: list[str] = []
        for item in self.bindings:
            payload = item.to_dict()
            # ``binding_id`` is the reference identity and ``group`` is a policy
            # selector.  Neither should make an otherwise duplicate physical
            # semantic use distinct.  Component/axis selector, operator, timing,
            # transforms and value/evidence semantics remain in the key.
            payload.pop("binding_id")
            payload.pop("group")
            semantic_uses.append(
                json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
            )
        if len(set(semantic_uses)) != len(semantic_uses):
            raise TaskDefinitionV2Error(
                "Bindings may reuse a signal within one slot only when selector/operator/timing semantics differ."
            )
        populated_slots = {item.slot for item in self.bindings}
        missing_slots = sorted(set(SEMANTIC_SLOTS_V2).difference(populated_slots))
        if missing_slots:
            raise TaskDefinitionV2Error(
                f"Every semantic slot requires at least one binding; missing={missing_slots!r}."
            )

        binding_by_id = {item.binding_id: item for item in self.bindings}
        for item in self.bindings:
            operator = item.goal_operator
            if operator is None or operator.kind != "increment":
                continue
            reference = binding_by_id.get(cast(str, operator.reference_binding_id))
            if reference is None:
                raise TaskDefinitionV2Error(
                    f"Goal binding {item.binding_id!r} references unknown binding "
                    f"{operator.reference_binding_id!r}."
                )
            if reference.slot != "state_history":
                raise TaskDefinitionV2Error(
                    f"Increment goal {item.binding_id!r} must reference a state_history binding."
                )
            if reference.signal != item.signal:
                raise TaskDefinitionV2Error(
                    f"Increment goal {item.binding_id!r} and reference {reference.binding_id!r} "
                    "must use the same physical signal."
                )

        policy_ids = [item.policy_id for item in self.policies]
        if len(set(policy_ids)) != len(policy_ids):
            raise TaskDefinitionV2Error("policies.policy_id values must be unique.")
        structured_axes = [(item.axes.goal, item.axes.target, item.axes.selection) for item in self.policies]
        if len(set(structured_axes)) != len(structured_axes):
            raise TaskDefinitionV2Error("Each structured goal/target/selection axis combination must be unique.")

        # Axis values are semantic authority identifiers, not presentation
        # labels.  Reusing one identifier with a different payload would make
        # downstream cohort/goal/target meaning depend on which policy happened
        # to carry it.  Freeze that invariant at compile time.
        axis_payloads = (
            ("goal", lambda item: item.axes.goal, lambda item: item.goal.to_dict()),
            (
                "target",
                lambda item: item.axes.target,
                lambda item: item.control.to_dict(),
            ),
            (
                "selection",
                lambda item: item.axes.selection,
                lambda item: item.selection.to_dict(),
            ),
        )
        for axis_kind, identity_of, payload_of in axis_payloads:
            authority_by_identity: dict[str, str] = {}
            for policy in self.policies:
                identity = identity_of(policy)
                payload = json.dumps(
                    payload_of(policy),
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                previous = authority_by_identity.setdefault(identity, payload)
                if previous != payload:
                    raise TaskDefinitionV2Error(
                        f"Policies reuse {axis_kind} axis identity {identity!r} "
                        "with different semantic payloads."
                    )

        # Resolve selectors within each slot so identical group names across slots do not change policy scope.
        groups_by_slot = {
            slot: {item.group for item in self.bindings if item.slot == slot} for slot in SEMANTIC_SLOTS_V2
        }
        history_groups = groups_by_slot["state_history"].union(groups_by_slot["control_history"])
        requirement_ids = [item.requirement_id for item in self.availability_requirements]
        if len(set(requirement_ids)) != len(requirement_ids):
            raise TaskDefinitionV2Error("availability.requirement_id values must be unique.")
        available_requirement_ids = set(requirement_ids)
        for requirement in self.availability_requirements:
            self._validate_groups(
                requirement.groups,
                groups_by_slot[requirement.slot],
                f"availability requirement {requirement.requirement_id!r} groups",
            )
            selected_count = sum(
                item.slot == requirement.slot and item.group in requirement.groups for item in self.bindings
            )
            if requirement.mode == "min_count" and cast(int, requirement.min_count) > selected_count:
                raise TaskDefinitionV2Error(
                    f"availability requirement {requirement.requirement_id!r} min_count="
                    f"{requirement.min_count} exceeds selected binding count={selected_count}."
                )
        for policy in self.policies:
            self._validate_groups(
                policy.goal.enabled_groups,
                groups_by_slot["goal"],
                f"policy {policy.policy_id!r} goal.enabled_groups",
            )
            self._validate_groups(
                policy.control.generated_groups,
                groups_by_slot["control_target"],
                f"policy {policy.policy_id!r} control.generated_groups",
            )
            self._validate_groups(
                policy.control.known_future_groups,
                groups_by_slot["control_target"],
                f"policy {policy.policy_id!r} control.known_future_groups",
            )
            self._validate_groups(
                policy.selection.required_context_groups,
                history_groups,
                f"policy {policy.policy_id!r} selection.required_context_groups",
            )
            unknown_requirements = sorted(
                set(policy.selection.availability_requirement_ids).difference(available_requirement_ids)
            )
            if unknown_requirements:
                raise TaskDefinitionV2Error(
                    f"policy {policy.policy_id!r} references unknown availability requirements: "
                    f"{unknown_requirements!r}."
                )

    @staticmethod
    def _validate_groups(selected: Sequence[str], available: set[str], description: str) -> None:
        unknown = sorted(set(selected).difference(available))
        if unknown:
            raise TaskDefinitionV2Error(f"{description} contains unknown slot-scoped groups: {unknown!r}.")

    @property
    def task_id(self) -> str:
        return self.task.task_id

    @property
    def revision(self) -> str:
        return self.task.revision

    def binding(self, binding_id: str) -> BindingSpecV2:
        for item in self.bindings:
            if item.binding_id == binding_id:
                return item
        raise KeyError(f"Unknown v2 binding_id {binding_id!r}.")

    def interval_for(self, binding: BindingSpecV2 | str) -> CanonicalInterval:
        """Resolve one binding through the canonical v2 timing implementation."""

        item = self.binding(binding) if isinstance(binding, str) else binding
        registered = self.binding(item.binding_id)
        if registered != item:
            raise ValueError(
                f"Binding {item.binding_id!r} does not match this task contract's normalized binding."
            )
        return canonical_interval_for(item)

    def policy(self, policy_id: str) -> PolicySpecV2:
        for item in self.policies:
            if item.policy_id == policy_id:
                return item
        raise KeyError(f"Unknown v2 policy_id {policy_id!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "task": self.task.to_dict(),
            "time": self.time.to_dict(),
            "masks": self.masks.to_dict(),
            "bindings": [item.to_dict() for item in sorted(self.bindings, key=lambda item: item.binding_id)],
            "availability": {
                "requirements": [
                    item.to_dict()
                    for item in sorted(
                        self.availability_requirements,
                        key=lambda item: item.requirement_id,
                    )
                ]
            },
            "policies": [item.to_dict() for item in sorted(self.policies, key=lambda item: item.policy_id)],
        }

    def canonical_json(self) -> str:
        return json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def _parse_policy_sequence(value: Any, *, path: str) -> tuple[PolicySpecV2, ...]:
    items = _sequence(value, path=path, nonempty=True)
    return tuple(PolicySpecV2.from_mapping(item, path=f"{path}[{idx}]") for idx, item in enumerate(items))


def _parse_availability(value: Any, *, path: str) -> tuple[AvailabilityRequirementV2, ...]:
    data = _strict_mapping(value, path=path, allowed={"requirements"})
    items = _sequence(data["requirements"], path=f"{path}.requirements", nonempty=True)
    return tuple(
        AvailabilityRequirementV2.from_mapping(item, path=f"{path}.requirements[{idx}]")
        for idx, item in enumerate(items)
    )


def _binding_authoring_timing(value: Any, *, path: str) -> TimingOverrideV2 | None:
    data = _mapping(value, path=path)
    if "timing" not in data or data["timing"] is None:
        return None
    return TimingOverrideV2.from_mapping(data["timing"], path=f"{path}.timing")


def compile_task_definition_v2(value: Mapping[str, Any]) -> InverseTaskContractV2:
    """
    Compile strict grouped authoring data into a normalized v2 contract.

    The function performs no file I/O and does not dispatch through the v1
    loader.  Equivalent resolved semantics produce identical normalized output
    even when authoring binding/policy order differs.

    Read authoring-specific grouped slots and timing defaults; resolve per-binding timing and
    structured policies to explicit normalized records; then perform cross-reference validation.
    Canonicalize order of unordered entities before hashing. No files or raw arrays are needed;
    only the declared authoring mapping and its authority references are returned as a typed
    contract.
    """

    fields = {"schema", "task", "time", "masks", "bindings", "availability", "policies"}
    data = _strict_mapping(value, path="task_definition", allowed=fields)
    schema = _nonempty_string(data["schema"], path="task_definition.schema")
    if schema != AUTHORING_SCHEMA_V2:
        raise TaskDefinitionV2Error(
            f"Unsupported authoring schema {schema!r}; expected {AUTHORING_SCHEMA_V2!r}."
        )
    task = TaskIdentityV2.from_mapping(data["task"])
    time = AuthoringTimeV2.from_mapping(data["time"])
    masks = MaskContractV2.from_mapping(data["masks"])

    bindings_raw = _mapping(data["bindings"], path="bindings")
    if set(bindings_raw) != set(SEMANTIC_SLOTS_V2):
        missing = sorted(set(SEMANTIC_SLOTS_V2).difference(bindings_raw))
        extra = sorted(set(bindings_raw).difference(SEMANTIC_SLOTS_V2))
        raise TaskDefinitionV2Error(
            f"bindings must define exactly {SEMANTIC_SLOTS_V2!r}; missing={missing!r}, extra={extra!r}."
        )
    bindings: list[BindingSpecV2] = []
    used_groups: set[str] = set()
    for slot_raw in SEMANTIC_SLOTS_V2:
        slot = cast(SemanticSlotV2, slot_raw)
        items = _sequence(bindings_raw[slot], path=f"bindings.{slot}", nonempty=True)
        for idx, item in enumerate(items):
            path = f"bindings.{slot}[{idx}]"
            # Resolve binding timing from authoring defaults and overrides before constructing the immutable binding.
            binding_data = _mapping(item, path=path)
            group = _nonempty_string(binding_data.get("group"), path=f"{path}.group")
            used_groups.add(group)
            timing_override = _binding_authoring_timing(binding_data, path=path)
            timing = time.resolve(slot=slot, group=group, binding=timing_override)
            bindings.append(
                BindingSpecV2.from_authoring_mapping(item, slot=slot, timing=timing, path=path)
            )
    unused_timing_groups = sorted(set(dict(time.group_overrides)).difference(used_groups))
    if unused_timing_groups:
        raise TaskDefinitionV2Error(
            f"time.group_overrides contains groups with no bindings: {unused_timing_groups!r}."
        )

    # Sort semantically unordered entities so authoring list order does not alter the normalized contract.
    contract = InverseTaskContractV2(
        schema=cast(Literal["gentoka.inverse_control/v2"], NORMALIZED_SCHEMA_V2),
        task=task,
        time=time.frame,
        masks=masks,
        bindings=tuple(sorted(bindings, key=lambda item: item.binding_id)),
        availability_requirements=tuple(
            sorted(
                _parse_availability(data["availability"], path="availability"),
                key=lambda item: item.requirement_id,
            )
        ),
        policies=tuple(
            sorted(
                _parse_policy_sequence(data["policies"], path="policies"),
                key=lambda item: item.policy_id,
            )
        ),
    )
    contract.validate()
    return contract


def contract_v2_from_task_definition(value: Mapping[str, Any]) -> InverseTaskContractV2:
    """Compile the ``inverse_control`` block of a benchmark-style task YAML.

    Outer fetch-compatibility fields are intentionally outside the v2
    normative schema.  Task identity is still checked at this boundary so a
    versioned registry entry cannot point at a contract for another task.
    """

    outer = _mapping(value, path="task_definition")
    inverse = _mapping(outer.get("inverse_control"), path="task_definition.inverse_control")
    contract = compile_task_definition_v2(inverse)
    task_name = _nonempty_string(outer.get("task_name"), path="task_definition.task_name")
    if task_name != contract.task_id:
        raise TaskDefinitionV2Error(
            f"task_definition.task_name={task_name!r} disagrees with v2 task.id={contract.task_id!r}."
        )
    task_type = _nonempty_string(outer.get("task_type"), path="task_definition.task_type")
    if task_type != "inverse_control":
        raise TaskDefinitionV2Error(
            f"task_definition.task_type must be 'inverse_control', got {task_type!r}."
        )
    return contract


def load_normalized_contract_v2(value: Mapping[str, Any]) -> InverseTaskContractV2:
    """
    Strictly parse an already-normalized v2 mapping without v1 fallback.

    Validate a normalized v2 mapping directly. Required fields and exact schema are enforced
    instead of supplying authoring defaults or trying a legacy parser. The resulting contract
    should hash equivalently to the corresponding compiled authoring definition.
    """

    fields = {"schema", "task", "time", "masks", "bindings", "availability", "policies"}
    data = _strict_mapping(value, path="contract", allowed=fields)
    schema = _nonempty_string(data["schema"], path="contract.schema")
    if schema != NORMALIZED_SCHEMA_V2:
        raise TaskDefinitionV2Error(
            f"Unsupported normalized schema {schema!r}; expected {NORMALIZED_SCHEMA_V2!r}."
        )
    binding_values = _sequence(data["bindings"], path="contract.bindings", nonempty=True)
    contract = InverseTaskContractV2(
        schema=cast(Literal["gentoka.inverse_control/v2"], NORMALIZED_SCHEMA_V2),
        task=TaskIdentityV2.from_mapping(data["task"], path="contract.task"),
        time=TimeFrameV2.from_mapping(data["time"], path="contract.time"),
        masks=MaskContractV2.from_mapping(data["masks"], path="contract.masks"),
        bindings=tuple(
            sorted(
                (
                    BindingSpecV2.from_normalized_mapping(item, path=f"contract.bindings[{idx}]")
                    for idx, item in enumerate(binding_values)
                ),
                key=lambda item: item.binding_id,
            )
        ),
        availability_requirements=tuple(
            sorted(
                _parse_availability(data["availability"], path="contract.availability"),
                key=lambda item: item.requirement_id,
            )
        ),
        policies=tuple(
            sorted(_parse_policy_sequence(data["policies"], path="contract.policies"), key=lambda item: item.policy_id)
        ),
    )
    contract.validate()
    return contract


def normalize_task_definition_v2(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return the deterministic normalized mapping for an authoring definition."""

    return compile_task_definition_v2(value).to_dict()


def contract_sha256_v2(value: Mapping[str, Any] | InverseTaskContractV2) -> str:
    """Hash a strict normalized v2 contract (or a normalized mapping)."""

    contract = value if isinstance(value, InverseTaskContractV2) else load_normalized_contract_v2(value)
    return contract.sha256()


__all__ = [
    "AUTHORING_SCHEMA_V2",
    "NORMALIZED_SCHEMA_V2",
    "SEMANTIC_SLOTS_V2",
    "ArtifactRefV2",
    "AvailabilityRequirementV2",
    "AxisSelectorV2",
    "BindingSpecV2",
    "ComponentSelectorV2",
    "ControlSemanticsV2",
    "GoalOperatorV2",
    "InverseTaskContractV2",
    "MaskContractV2",
    "NormalizationRefV2",
    "ParentTaskRefV2",
    "PolicySpecV2",
    "ReachabilitySpecV2",
    "ResolvedTimingV2",
    "TaskDefinitionV2Error",
    "TimeFrameV2",
    "ValueSpaceV2",
    "compile_task_definition_v2",
    "contract_v2_from_task_definition",
    "contract_sha256_v2",
    "load_normalized_contract_v2",
    "normalize_task_definition_v2",
]
