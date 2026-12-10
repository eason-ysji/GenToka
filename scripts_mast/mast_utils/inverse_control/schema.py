"""Model-independent task contract for inverse-control datasets.

The schema in this module deliberately stops at physical task semantics.  It
does not mention MMT roles, codecs, losses, or samplers.  A model adapter may
map the four semantic slots to any model-specific batch representation.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast


INVERSE_CONTROL_SCHEMA = "gentoka.inverse_control/v1"
SEMANTIC_SLOTS = ("state_history", "control_history", "goal", "control_target")
HISTORY_SLOTS = frozenset(("state_history", "control_history"))
FUTURE_SLOTS = frozenset(("goal", "control_target"))

SemanticSlot = Literal["state_history", "control_history", "goal", "control_target"]


def _require_mapping(value: Any, *, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping, got {type(value).__name__}.")
    return value


def _require_nonempty_string(value: Any, *, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty string.")
    return value.strip()


def _string_tuple(value: Any, *, path: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise TypeError(f"{path} must be a sequence of strings.")
    out = tuple(_require_nonempty_string(item, path=f"{path}[{idx}]") for idx, item in enumerate(value))
    if len(set(out)) != len(out):
        raise ValueError(f"{path} contains duplicate entries: {out!r}.")
    return tuple(sorted(out))


@dataclass(frozen=True)
class TimeInterval:
    """Half-open interval expressed in seconds relative to ``t_cut``."""

    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.start_s) and math.isfinite(self.end_s)):
            raise ValueError("Time-interval boundaries must be finite.")
        if not self.start_s < self.end_s:
            raise ValueError(f"Time interval must satisfy start_s < end_s, got {self.start_s} >= {self.end_s}.")

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "TimeInterval":
        data = _require_mapping(value, path=path)
        try:
            start_s = float(data["start_s"])
            end_s = float(data["end_s"])
        except KeyError as exc:
            raise KeyError(f"{path} is missing required key {exc.args[0]!r}.") from exc
        return cls(start_s=start_s, end_s=end_s)

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def to_dict(self) -> dict[str, float]:
        return {"start_s": self.start_s, "end_s": self.end_s}


@dataclass(frozen=True)
class SignalRef:
    """Dataset-level physical signal reference."""

    source: str
    name: str

    def __post_init__(self) -> None:
        _require_nonempty_string(self.source, path="signal.source")
        _require_nonempty_string(self.name, path="signal.name")

    @classmethod
    def from_value(cls, value: Any, *, path: str) -> "SignalRef":
        if isinstance(value, Mapping):
            return cls(
                source=_require_nonempty_string(value.get("source"), path=f"{path}.source"),
                name=_require_nonempty_string(value.get("name"), path=f"{path}.name"),
            )
        if isinstance(value, str) or not isinstance(value, Sequence) or len(value) != 2:
            raise TypeError(f"{path} must be [source, signal] or a mapping with source/name.")
        return cls(
            source=_require_nonempty_string(value[0], path=f"{path}[0]"),
            name=_require_nonempty_string(value[1], path=f"{path}[1]"),
        )

    @property
    def canonical_name(self) -> str:
        return f"{self.source}-{self.name}"

    def to_list(self) -> list[str]:
        return [self.source, self.name]


@dataclass(frozen=True)
class BindingSpec:
    """
    One semantic use of a physical signal within an inverse task.

    A single semantic use of a physical signal, identified independently of any model role. The
    interval is in seconds relative to t_cut; slot, group and requiredness govern later policy
    resolution rather than the raw signal reader.
    """

    binding_id: str
    slot: SemanticSlot
    signal: SignalRef
    group: str
    window: TimeInterval | None = None

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "BindingSpec":
        data = _require_mapping(value, path=path)
        binding_id = _require_nonempty_string(data.get("binding_id"), path=f"{path}.binding_id")
        slot = _require_nonempty_string(data.get("slot"), path=f"{path}.slot")
        if slot not in SEMANTIC_SLOTS:
            raise ValueError(f"{path}.slot must be one of {SEMANTIC_SLOTS}, got {slot!r}.")
        signal = SignalRef.from_value(data.get("signal"), path=f"{path}.signal")
        group = _require_nonempty_string(data.get("group"), path=f"{path}.group")
        window = None
        if data.get("window") is not None:
            window = TimeInterval.from_mapping(data["window"], path=f"{path}.window")
        return cls(
            binding_id=binding_id,
            slot=cast(SemanticSlot, slot),
            signal=signal,
            group=group,
            window=window,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "binding_id": self.binding_id,
            "slot": self.slot,
            "signal": self.signal.to_list(),
            "group": self.group,
        }
        if self.window is not None:
            out["window"] = self.window.to_dict()
        return out


@dataclass(frozen=True)
class SamplingSpec:
    """Dataset alignment behavior that is part of the physical data contract."""

    alignment: Literal["nearest"] = "nearest"
    tolerance_s: float | None = None
    boundary: Literal["pad_missing"] = "pad_missing"
    candidate_stride_s: float | None = None

    def __post_init__(self) -> None:
        if self.alignment != "nearest":
            raise ValueError("inverse-control/v1 currently supports only sampling.alignment='nearest'.")
        if self.boundary != "pad_missing":
            raise ValueError("inverse-control/v1 requires sampling.boundary='pad_missing'; clipping is forbidden.")
        if self.tolerance_s is not None and (not math.isfinite(self.tolerance_s) or self.tolerance_s <= 0):
            raise ValueError("sampling.tolerance_s must be finite and positive when provided.")
        if self.candidate_stride_s is not None and (
            not math.isfinite(self.candidate_stride_s) or self.candidate_stride_s <= 0
        ):
            raise ValueError("sampling.candidate_stride_s must be finite and positive when provided.")

    @classmethod
    def from_mapping(cls, value: Any) -> "SamplingSpec":
        if value is None:
            return cls()
        data = _require_mapping(value, path="sampling")
        tolerance = data.get("tolerance_s")
        candidate_stride = data.get("candidate_stride_s")
        return cls(
            alignment=str(data.get("alignment", "nearest")),  # type: ignore[arg-type]
            tolerance_s=None if tolerance is None else float(tolerance),
            boundary=str(data.get("boundary", "pad_missing")),  # type: ignore[arg-type]
            candidate_stride_s=None if candidate_stride is None else float(candidate_stride),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "alignment": self.alignment,
            "tolerance_s": self.tolerance_s,
            "boundary": self.boundary,
            "candidate_stride_s": self.candidate_stride_s,
        }


@dataclass(frozen=True)
class AvailabilityRequirementSpec:
    """A slot-scoped minimum-availability rule shared by task policies."""

    requirement_id: str
    slot: SemanticSlot
    groups: tuple[str, ...]
    mode: Literal["all", "min_count"] = "all"
    min_count: int | None = None
    min_observed_fraction: float = 1.0

    def __post_init__(self) -> None:
        _require_nonempty_string(self.requirement_id, path="availability.requirement_id")
        if self.slot not in SEMANTIC_SLOTS:
            raise ValueError(f"Availability requirement slot must be one of {SEMANTIC_SLOTS}, got {self.slot!r}.")
        if not self.groups:
            raise ValueError("Availability requirement groups cannot be empty.")
        if self.mode not in ("all", "min_count"):
            raise ValueError("Availability requirement mode must be 'all' or 'min_count'.")
        if self.mode == "all" and self.min_count is not None:
            raise ValueError("Availability requirement mode='all' cannot define min_count.")
        if self.mode == "min_count" and (self.min_count is None or self.min_count <= 0):
            raise ValueError("Availability requirement mode='min_count' requires min_count > 0.")
        if not math.isfinite(self.min_observed_fraction) or not 0 < self.min_observed_fraction <= 1:
            raise ValueError("Availability min_observed_fraction must be in (0, 1].")

    @classmethod
    def from_mapping(cls, value: Any, *, path: str) -> "AvailabilityRequirementSpec":
        data = _require_mapping(value, path=path)
        slot = _require_nonempty_string(data.get("slot"), path=f"{path}.slot")
        mode = str(data.get("mode", "all"))
        min_count = data.get("min_count")
        return cls(
            requirement_id=_require_nonempty_string(
                data.get("requirement_id"), path=f"{path}.requirement_id"
            ),
            slot=cast(SemanticSlot, slot),
            groups=_string_tuple(data.get("groups"), path=f"{path}.groups"),
            mode=cast(Literal["all", "min_count"], mode),
            min_count=None if min_count is None else int(min_count),
            min_observed_fraction=float(data.get("min_observed_fraction", 1.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "requirement_id": self.requirement_id,
            "slot": self.slot,
            "groups": list(self.groups),
            "mode": self.mode,
            "min_observed_fraction": self.min_observed_fraction,
        }
        if self.min_count is not None:
            out["min_count"] = self.min_count
        return out


@dataclass(frozen=True)
class PolicySpec:
    """
    Resolved goal/control policy without model-specific role names.

    Group selectors are slot-scoped: goal selectors apply only to ``goal``
    bindings, control selectors only to ``control_target`` bindings, and
    context selectors only to the two history slots.

    Separate goal inclusion and future-control disposition from historical context. Later
    availability resolution applies these slot-scoped selectors without changing the sampled
    physical windows.
    """

    name: str
    enabled_goal_groups: tuple[str, ...]
    required_goal_groups: tuple[str, ...]
    generated_control_groups: tuple[str, ...]
    required_control_groups: tuple[str, ...]
    known_control_groups: tuple[str, ...] = ()
    required_context_groups: tuple[str, ...] = ()
    optional_missing_policy: Literal["mask"] = "mask"
    min_observed_fraction: float = 1.0

    def __post_init__(self) -> None:
        _require_nonempty_string(self.name, path="policy.name")
        if not set(self.required_goal_groups).issubset(self.enabled_goal_groups):
            raise ValueError("required_goal_groups must be a subset of enabled_goal_groups.")
        if not set(self.required_control_groups).issubset(self.generated_control_groups):
            raise ValueError("required_control_groups must be a subset of generated_control_groups.")
        overlap = set(self.generated_control_groups).intersection(self.known_control_groups)
        if overlap:
            raise ValueError(f"Control groups cannot be both generated and known: {sorted(overlap)!r}.")
        if not self.generated_control_groups:
            raise ValueError("A policy must generate at least one future-control group.")
        if self.optional_missing_policy != "mask":
            raise ValueError("inverse-control/v1 supports only optional_missing_policy='mask'.")
        if not math.isfinite(self.min_observed_fraction) or not 0 < self.min_observed_fraction <= 1:
            raise ValueError("policy.min_observed_fraction must be in (0, 1].")

    @classmethod
    def from_mapping(cls, name: str, value: Any, *, path: str) -> "PolicySpec":
        data = _require_mapping(value, path=path)
        return cls(
            name=name,
            enabled_goal_groups=_string_tuple(data.get("enabled_goal_groups"), path=f"{path}.enabled_goal_groups"),
            required_goal_groups=_string_tuple(
                data.get("required_goal_groups"), path=f"{path}.required_goal_groups"
            ),
            generated_control_groups=_string_tuple(
                data.get("generated_control_groups"), path=f"{path}.generated_control_groups"
            ),
            required_control_groups=_string_tuple(
                data.get("required_control_groups", data.get("generated_control_groups")),
                path=f"{path}.required_control_groups",
            ),
            known_control_groups=_string_tuple(
                data.get("known_control_groups"), path=f"{path}.known_control_groups"
            ),
            required_context_groups=_string_tuple(
                data.get("required_context_groups"), path=f"{path}.required_context_groups"
            ),
            optional_missing_policy=str(data.get("optional_missing_policy", "mask")),  # type: ignore[arg-type]
            min_observed_fraction=float(data.get("min_observed_fraction", 1.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled_goal_groups": list(self.enabled_goal_groups),
            "required_goal_groups": list(self.required_goal_groups),
            "generated_control_groups": list(self.generated_control_groups),
            "required_control_groups": list(self.required_control_groups),
            "known_control_groups": list(self.known_control_groups),
            "required_context_groups": list(self.required_context_groups),
            "optional_missing_policy": self.optional_missing_policy,
            "min_observed_fraction": self.min_observed_fraction,
        }


@dataclass(frozen=True)
class InverseTaskContract:
    """
    Validated, model-independent inverse-control task definition.

    Immutable v1 physical task semantics. Bindings reference the four distinct slots; policy names
    identify allowed goal/control configurations and availability requirements. This object is
    normalized and validated before candidate sampling or model role construction.
    """

    schema: str
    task_id: str
    revision: str
    family: str
    provenance: dict[str, Any]
    windows: tuple[tuple[SemanticSlot, TimeInterval], ...]
    bindings: tuple[BindingSpec, ...]
    policies: tuple[PolicySpec, ...]
    availability_requirements: tuple[AvailabilityRequirementSpec, ...]
    sampling: SamplingSpec

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "InverseTaskContract":
        data = _require_mapping(value, path="contract")
        schema = _require_nonempty_string(data.get("schema"), path="schema")
        if schema != INVERSE_CONTROL_SCHEMA:
            raise ValueError(f"Unsupported inverse-control schema {schema!r}; expected {INVERSE_CONTROL_SCHEMA!r}.")

        task = _require_mapping(data.get("task"), path="task")
        task_id = _require_nonempty_string(task.get("id"), path="task.id")
        revision = _require_nonempty_string(task.get("revision"), path="task.revision")
        family = _require_nonempty_string(task.get("family", "inverse_control"), path="task.family")
        if family != "inverse_control":
            raise ValueError(f"task.family must be 'inverse_control', got {family!r}.")
        provenance_raw = task.get("provenance") or {}
        provenance = copy.deepcopy(dict(_require_mapping(provenance_raw, path="task.provenance")))

        time_cfg = _require_mapping(data.get("time"), path="time")
        if time_cfg.get("anchor", "t_cut") != "t_cut":
            raise ValueError("inverse-control/v1 requires time.anchor='t_cut'.")
        if time_cfg.get("interval_convention", "left_closed_right_open") != "left_closed_right_open":
            raise ValueError("inverse-control/v1 requires half-open [start, end) intervals.")
        windows_cfg = _require_mapping(time_cfg.get("windows"), path="time.windows")
        if set(windows_cfg) != set(SEMANTIC_SLOTS):
            missing = sorted(set(SEMANTIC_SLOTS).difference(windows_cfg))
            extra = sorted(set(windows_cfg).difference(SEMANTIC_SLOTS))
            raise ValueError(f"time.windows must define exactly {SEMANTIC_SLOTS}; missing={missing}, extra={extra}.")
        windows = tuple(
            (slot, TimeInterval.from_mapping(windows_cfg[slot], path=f"time.windows.{slot}"))
            for slot in SEMANTIC_SLOTS
        )

        bindings_raw = data.get("bindings")
        if isinstance(bindings_raw, str) or not isinstance(bindings_raw, Sequence) or not bindings_raw:
            raise ValueError("bindings must be a non-empty sequence.")
        bindings = tuple(
            BindingSpec.from_mapping(item, path=f"bindings[{idx}]") for idx, item in enumerate(bindings_raw)
        )

        policies_cfg = _require_mapping(data.get("policies"), path="policies")
        if not policies_cfg:
            raise ValueError("policies must define at least one named policy.")
        policies = tuple(
            PolicySpec.from_mapping(str(name), item, path=f"policies.{name}")
            for name, item in policies_cfg.items()
        )

        availability_cfg = _require_mapping(data.get("availability") or {}, path="availability")
        requirements_raw = availability_cfg.get("requirements") or []
        if isinstance(requirements_raw, str) or not isinstance(requirements_raw, Sequence):
            raise TypeError("availability.requirements must be a sequence.")
        availability_requirements = tuple(
            AvailabilityRequirementSpec.from_mapping(item, path=f"availability.requirements[{idx}]")
            for idx, item in enumerate(requirements_raw)
        )

        contract = cls(
            schema=schema,
            task_id=task_id,
            revision=revision,
            family=family,
            provenance=provenance,
            windows=windows,
            bindings=bindings,
            policies=policies,
            availability_requirements=availability_requirements,
            sampling=SamplingSpec.from_mapping(data.get("sampling")),
        )
        contract.validate()
        return contract

    def validate(self) -> None:
        """
        Validate binding identities and slot-relative intervals, policy selector references and
        required group counts. This cross-reference step ensures later availability resolution
        never has to guess which group or slot a policy refers to.
        """
        binding_ids = [binding.binding_id for binding in self.bindings]
        if len(set(binding_ids)) != len(binding_ids):
            raise ValueError("binding_id values must be unique.")
        duplicate_uses: set[tuple[str, str]] = set()
        seen_uses: set[tuple[str, str]] = set()
        for binding in self.bindings:
            use = (binding.slot, binding.signal.canonical_name)
            if use in seen_uses:
                duplicate_uses.add(use)
            seen_uses.add(use)
            self._validate_slot_interval(slot=binding.slot, interval=self.interval_for(binding))
        if duplicate_uses:
            raise ValueError(f"A physical signal may appear only once per semantic slot: {sorted(duplicate_uses)!r}.")

        populated_slots = {binding.slot for binding in self.bindings}
        missing_slots = sorted(set(SEMANTIC_SLOTS).difference(populated_slots))
        if missing_slots:
            raise ValueError(f"Every semantic slot needs at least one binding; missing={missing_slots}.")

        policy_names = [policy.name for policy in self.policies]
        if len(set(policy_names)) != len(policy_names):
            raise ValueError("Policy names must be unique.")

        groups_by_slot = {
            slot: {binding.group for binding in self.bindings if binding.slot == slot} for slot in SEMANTIC_SLOTS
        }
        requirement_ids = [item.requirement_id for item in self.availability_requirements]
        if len(set(requirement_ids)) != len(requirement_ids):
            raise ValueError("Availability requirement IDs must be unique.")
        for requirement in self.availability_requirements:
            self._validate_group_subset(
                requirement.groups,
                groups_by_slot[requirement.slot],
                f"availability requirement {requirement.requirement_id!r} groups",
            )
            selected_count = sum(
                binding.slot == requirement.slot and binding.group in requirement.groups for binding in self.bindings
            )
            if requirement.mode == "min_count" and requirement.min_count is not None:
                if requirement.min_count > selected_count:
                    raise ValueError(
                        f"Availability requirement {requirement.requirement_id!r} min_count={requirement.min_count} "
                        f"exceeds selected binding count={selected_count}."
                    )
        history_groups = groups_by_slot["state_history"].union(groups_by_slot["control_history"])
        for policy in self.policies:
            self._validate_group_subset(
                policy.enabled_goal_groups, groups_by_slot["goal"], f"policy {policy.name!r} enabled_goal_groups"
            )
            self._validate_group_subset(
                policy.generated_control_groups,
                groups_by_slot["control_target"],
                f"policy {policy.name!r} generated_control_groups",
            )
            self._validate_group_subset(
                policy.known_control_groups,
                groups_by_slot["control_target"],
                f"policy {policy.name!r} known_control_groups",
            )
            self._validate_group_subset(
                policy.required_context_groups,
                history_groups,
                f"policy {policy.name!r} required_context_groups",
            )

    @staticmethod
    def _validate_group_subset(selected: Sequence[str], available: set[str], description: str) -> None:
        unknown = sorted(set(selected).difference(available))
        if unknown:
            raise ValueError(f"{description} contains unknown slot-scoped groups: {unknown!r}.")

    @staticmethod
    def _validate_slot_interval(*, slot: str, interval: TimeInterval) -> None:
        eps = 1e-12
        if slot in HISTORY_SLOTS and interval.end_s > eps:
            raise ValueError(f"History binding/window must end at or before t_cut, got {interval!r}.")
        if slot in FUTURE_SLOTS and interval.start_s < -eps:
            raise ValueError(f"Future binding/window must start at or after t_cut, got {interval!r}.")

    def interval_for(self, binding: BindingSpec) -> TimeInterval:
        if binding.window is not None:
            return binding.window
        return dict(self.windows)[binding.slot]

    def binding(self, binding_id: str) -> BindingSpec:
        for binding in self.bindings:
            if binding.binding_id == binding_id:
                return binding
        raise KeyError(f"Unknown binding_id {binding_id!r}.")

    def policy(self, name: str) -> PolicySpec:
        for policy in self.policies:
            if policy.name == name:
                return policy
        raise KeyError(f"Unknown inverse-control policy {name!r}.")

    def bindings_for_slot(self, slot: SemanticSlot) -> tuple[BindingSpec, ...]:
        return tuple(binding for binding in self.bindings if binding.slot == slot)

    def to_dict(self, *, include_policies: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema": self.schema,
            "task": {
                "id": self.task_id,
                "revision": self.revision,
                "family": self.family,
                "provenance": copy.deepcopy(self.provenance),
            },
            "time": {
                "anchor": "t_cut",
                "interval_convention": "left_closed_right_open",
                "windows": {slot: interval.to_dict() for slot, interval in self.windows},
            },
            "sampling": self.sampling.to_dict(),
            "bindings": [binding.to_dict() for binding in sorted(self.bindings, key=lambda item: item.binding_id)],
        }
        if include_policies:
            out["policies"] = {
                policy.name: policy.to_dict() for policy in sorted(self.policies, key=lambda item: item.name)
            }
            out["availability"] = {
                "requirements": [
                    requirement.to_dict()
                    for requirement in sorted(
                        self.availability_requirements, key=lambda item: item.requirement_id
                    )
                ]
            }
        return out

    def semantic_data_dict(self) -> dict[str, Any]:
        """Return fields that determine policy-independent physical windows."""

        return self.to_dict(include_policies=False)


def load_inverse_task_contract(value: Mapping[str, Any]) -> InverseTaskContract:
    """Validate and normalize a mapping into an :class:`InverseTaskContract`."""

    return InverseTaskContract.from_mapping(value)


def contract_from_task_definition(cfg_task: Mapping[str, Any]) -> InverseTaskContract:
    """
    Compile an author-friendly Task-5 YAML into the canonical contract.

    Task definition YAMLs keep bindings grouped by semantic slot and keep goal
    and target policy axes independent.  The canonical runtime contract uses a
    flat binding list and resolved ``<goal>/<target>`` policy names.  This
    compiler is the only boundary that needs to know both representations.

    Accept the legacy grouped authoring form or a canonical contract. Flatten bindings with their
    semantic slots, compile concrete policy choices and convert history group-count constraints to
    explicit availability requirements. Return validated normalized semantics suitable for hashing
    independently of MMT or diffusion settings.
    """

    outer = _require_mapping(cfg_task, path="task_definition")
    inverse_raw = outer.get("inverse_control")
    if inverse_raw is None:
        # Also accept a canonical contract directly for tests and tooling.
        return load_inverse_task_contract(outer)
    inverse = _require_mapping(inverse_raw, path="inverse_control")
    if "task" in inverse and isinstance(inverse.get("bindings"), Sequence):
        return load_inverse_task_contract(inverse)

    task_id = _require_nonempty_string(outer.get("task_name"), path="task_name")
    revision = _require_nonempty_string(inverse.get("revision"), path="inverse_control.revision")
    parent_tasks = list(
        _string_tuple(inverse.get("parent_tasks"), path="inverse_control.parent_tasks")
    )

    time_author = _require_mapping(inverse.get("time"), path="inverse_control.time")
    windows = copy.deepcopy(dict(_require_mapping(time_author.get("windows"), path="inverse_control.time.windows")))

    bindings_author = _require_mapping(inverse.get("bindings"), path="inverse_control.bindings")
    # Flatten grouped authoring bindings into a canonical list while preserving the semantic slot.
    flat_bindings: list[dict[str, Any]] = []
    for slot in SEMANTIC_SLOTS:
        items = bindings_author.get(slot)
        if isinstance(items, str) or not isinstance(items, Sequence) or not items:
            raise ValueError(f"inverse_control.bindings.{slot} must be a non-empty sequence.")
        for idx, item in enumerate(items):
            binding = copy.deepcopy(dict(_require_mapping(item, path=f"inverse_control.bindings.{slot}[{idx}]")))
            declared_slot = binding.get("slot")
            if declared_slot is not None and declared_slot != slot:
                raise ValueError(
                    f"inverse_control.bindings.{slot}[{idx}].slot={declared_slot!r} conflicts with its section."
                )
            binding["slot"] = slot
            flat_bindings.append(binding)

    policy_axes = _require_mapping(inverse.get("policies"), path="inverse_control.policies")
    goal_policies = _require_mapping(policy_axes.get("goal"), path="inverse_control.policies.goal")
    target_policies = _require_mapping(policy_axes.get("target"), path="inverse_control.policies.target")
    if not goal_policies or not target_policies:
        raise ValueError("inverse_control policies must define at least one goal and one target policy.")

    validity = _require_mapping(inverse.get("validity") or {}, path="inverse_control.validity")
    optional_missing_policy = str(validity.get("optional_missing_policy", "mask"))
    if validity.get("required_missing_policy", "drop_window") != "drop_window":
        raise ValueError("inverse-control/v1 supports only validity.required_missing_policy='drop_window'.")
    resolved_policies: dict[str, dict[str, Any]] = {}
    for goal_name, goal_value in goal_policies.items():
        # Expand the legacy goal and target axes into named concrete policies.
        goal_cfg = _require_mapping(goal_value, path=f"inverse_control.policies.goal.{goal_name}")
        enabled_goal_groups = set(goal_cfg.get("enabled_groups") or [])
        required_goal_groups = set(goal_cfg.get("required_groups") or [])
        optional_goal_groups = set(goal_cfg.get("optional_groups") or [])
        if not optional_goal_groups.issubset(enabled_goal_groups):
            raise ValueError(f"Goal policy {goal_name!r} optional_groups must be enabled.")
        if optional_goal_groups.intersection(required_goal_groups):
            raise ValueError(f"Goal policy {goal_name!r} groups cannot be both required and optional.")
        for target_name, target_value in target_policies.items():
            target_cfg = _require_mapping(target_value, path=f"inverse_control.policies.target.{target_name}")
            generated_groups = target_cfg.get("generated_groups") or []
            known_groups = target_cfg.get("known_groups", target_cfg.get("conditioned_groups")) or []
            excluded_policy = target_cfg.get("excluded_future_control_policy", "absent")
            if excluded_policy != "absent":
                raise ValueError(
                    "inverse-control/v1 author format supports only excluded_future_control_policy='absent'; "
                    "use known_groups for provided future controls."
                )
            resolved_name = f"{goal_name}/{target_name}"
            resolved_policies[resolved_name] = {
                "enabled_goal_groups": sorted(enabled_goal_groups),
                "required_goal_groups": sorted(required_goal_groups),
                "generated_control_groups": list(generated_groups),
                "required_control_groups": list(target_cfg.get("required_groups", generated_groups) or []),
                "known_control_groups": list(known_groups),
                "required_context_groups": [],
                "optional_missing_policy": optional_missing_policy,
                "min_observed_fraction": float(validity.get("min_observed_fraction", 1.0)),
            }

    # Compile history minimum-count rules into explicit availability requirements.
    availability_requirements: list[dict[str, Any]] = []
    condition_validity = _require_mapping(validity.get("condition") or {}, path="inverse_control.validity.condition")
    groups_by_slot: dict[str, list[str]] = {}
    for slot in SEMANTIC_SLOTS:
        groups_by_slot[slot] = sorted(
            {
                str(binding["group"])
                for binding in flat_bindings
                if binding.get("slot") == slot and binding.get("group") is not None
            }
        )
    for slot, slot_value in condition_validity.items():
        if slot not in HISTORY_SLOTS:
            raise ValueError(f"inverse_control.validity.condition has unsupported history slot {slot!r}.")
        slot_cfg = _require_mapping(slot_value, path=f"inverse_control.validity.condition.{slot}")
        minimum = int(slot_cfg.get("minimum_valid_bindings", 0))
        if minimum > 0:
            availability_requirements.append(
                {
                    "requirement_id": f"{slot}.minimum_valid_bindings",
                    "slot": slot,
                    "groups": groups_by_slot[slot],
                    "mode": "min_count",
                    "min_count": minimum,
                    "min_observed_fraction": float(slot_cfg.get("min_observed_fraction", 1.0)),
                }
            )

    sampling_author = copy.deepcopy(
        dict(_require_mapping(inverse.get("sampling") or {}, path="inverse_control.sampling"))
    )
    sampling_author.setdefault("alignment", "nearest")
    sampling_author.setdefault("boundary", validity.get("boundary_policy", "pad_missing"))
    if "candidate_stride_s" not in sampling_author and time_author.get("candidate_stride_s") is not None:
        sampling_author["candidate_stride_s"] = time_author["candidate_stride_s"]

    canonical = {
        "schema": inverse.get("schema"),
        "task": {
            "id": task_id,
            "revision": revision,
            "family": "inverse_control",
            "provenance": {"parent_tasks": parent_tasks},
        },
        "time": {
            "anchor": time_author.get("anchor", "t_cut"),
            "interval_convention": time_author.get("interval_convention", "left_closed_right_open"),
            "windows": windows,
        },
        "sampling": sampling_author,
        "bindings": flat_bindings,
        "policies": resolved_policies,
        "availability": {"requirements": availability_requirements},
    }
    return load_inverse_task_contract(canonical)
