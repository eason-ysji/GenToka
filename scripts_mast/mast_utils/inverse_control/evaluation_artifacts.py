"""Model-independent Task 5 evaluation identities and prediction payloads.

The classes here are deliberately in-memory cores.  Storage adapters may
externalize cohort entries and prediction arrays, but they must preserve these
validated identities, shapes, masks and hashes.  No model implementation is
imported or referenced by this module.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, Literal

import numpy as np


WINDOW_COHORT_SCHEMA = "gentoka.inverse_control.window_cohort_manifest/v1"
PREDICTION_BUNDLE_SCHEMA = "gentoka.inverse_control.prediction_bundle/v1"
_SHA256_LENGTH = 64
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


def _nonempty(value: Any, *, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty string.")
    return value.strip()


def _sha256(value: Any, *, path: str) -> str:
    item = _nonempty(value, path=path)
    if len(item) != _SHA256_LENGTH or any(char not in "0123456789abcdef" for char in item):
        raise ValueError(f"{path} must be a lowercase SHA256 hex digest.")
    return item


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _mapping(value: Any, *, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping, got {type(value).__name__}.")
    return value


def _strict_fields(data: Mapping[str, Any], *, fields: set[str], path: str) -> None:
    missing = sorted(fields.difference(data))
    unknown = sorted(set(data).difference(fields))
    if missing or unknown:
        raise ValueError(f"{path} fields mismatch: missing={missing!r}, unknown={unknown!r}.")


def _reject_duplicate_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r} in cohort manifest.")
        result[key] = value
    return result


@dataclass(frozen=True, order=True)
class WindowIdentity:
    """
    Stable identity independent of policy-local row numbering.

    Identifies one shot and canonical cut independently of any policy-specific enumeration. The
    ordered window sequence identifies the array row order; membership-only comparison uses a
    separately sorted hash.
    """

    shot_id: int
    t_cut_tick: int

    def __post_init__(self) -> None:
        for path, value in (("shot_id", self.shot_id), ("t_cut_tick", self.t_cut_tick)):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"WindowIdentity.{path} must be an integer.")
            integer = int(value)
            if integer < _INT64_MIN or integer > _INT64_MAX:
                raise ValueError(f"WindowIdentity.{path} must fit signed int64.")
            object.__setattr__(self, path, integer)
        if self.shot_id < 0:
            raise ValueError("WindowIdentity.shot_id must be non-negative.")

    @classmethod
    def from_value(cls, value: Any, *, path: str = "window_identity") -> "WindowIdentity":
        if isinstance(value, Mapping):
            data = _mapping(value, path=path)
            _strict_fields(data, fields={"shot_id", "t_cut_tick"}, path=path)
            return cls(shot_id=data["shot_id"], t_cut_tick=data["t_cut_tick"])
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
            raise TypeError(f"{path} must be [shot_id, t_cut_tick] or a mapping.")
        return cls(shot_id=value[0], t_cut_tick=value[1])

    def to_dict(self) -> dict[str, int]:
        return {"shot_id": self.shot_id, "t_cut_tick": self.t_cut_tick}


def _identity_bytes(entries: Sequence[WindowIdentity]) -> bytes:
    payload = bytearray(struct.pack(">Q", len(entries)))
    for item in entries:
        payload.extend(struct.pack(">qq", item.shot_id, item.t_cut_tick))
    return bytes(payload)


def window_identity_hashes(entries: Sequence[WindowIdentity]) -> tuple[str, str]:
    """Return order-sensitive and set-sensitive hashes over integer tuples."""

    ordered = tuple(entries)
    if len(set(ordered)) != len(ordered):
        raise ValueError("Window cohort contains duplicate (shot_id, t_cut_tick) identities.")
    # Ordered hashes ensure tensor alignment; sorted hashes allow membership-only comparisons.
    ordered_sha = hashlib.sha256(_identity_bytes(ordered)).hexdigest()
    set_sha = hashlib.sha256(_identity_bytes(tuple(sorted(ordered)))).hexdigest()
    return ordered_sha, set_sha


@dataclass(frozen=True)
class TaskContractRef:
    task_id: str
    revision: str
    contract_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_id", _nonempty(self.task_id, path="task_ref.task_id"))
        object.__setattr__(self, "revision", _nonempty(self.revision, path="task_ref.revision"))
        object.__setattr__(
            self,
            "contract_sha256",
            _sha256(self.contract_sha256, path="task_ref.contract_sha256"),
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "task_id": self.task_id,
            "revision": self.revision,
            "contract_sha256": self.contract_sha256,
        }


@dataclass(frozen=True)
class PolicyAxesRef:
    goal: str
    target: str
    selection: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "goal", _nonempty(self.goal, path="policy_axes.goal"))
        object.__setattr__(self, "target", _nonempty(self.target, path="policy_axes.target"))
        object.__setattr__(self, "selection", _nonempty(self.selection, path="policy_axes.selection"))

    def to_dict(self) -> dict[str, str]:
        return {"goal": self.goal, "target": self.target, "selection": self.selection}


@dataclass(frozen=True)
class CohortCreationProvenance:
    """Content authority for the implementation that created a cohort."""

    tool: str
    version: str
    implementation_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "tool", _nonempty(self.tool, path="created_by.tool"))
        object.__setattr__(self, "version", _nonempty(self.version, path="created_by.version"))
        object.__setattr__(
            self,
            "implementation_sha256",
            _sha256(self.implementation_sha256, path="created_by.implementation_sha256"),
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "tool": self.tool,
            "version": self.version,
            "implementation_sha256": self.implementation_sha256,
        }

    @classmethod
    def from_value(cls, value: Any, *, path: str = "created_by") -> "CohortCreationProvenance":
        data = _mapping(value, path=path)
        _strict_fields(data, fields={"tool", "version", "implementation_sha256"}, path=path)
        return cls(
            tool=data["tool"],
            version=data["version"],
            implementation_sha256=data["implementation_sha256"],
        )


@dataclass(frozen=True)
class WindowCohortManifest:
    """
    Validated cohort authority with stable window identities.

    Defines the allowed evaluation population and its exact order. Keep task/policy/selection
    identity, split authority and creation provenance alongside window IDs; acceptance and
    exclusion counts must explain the candidate population. Derived hashes are recomputed when
    reading persisted data rather than trusted.
    """

    cohort_id: str
    task_ref: TaskContractRef
    split: str
    source_manifest_sha256: str
    split_manifest_sha256: str
    selection_policy_id: str
    selection_contract_sha256: str
    time_grid_sha256: str
    quality_rule_sha256: tuple[str, ...]
    semantic_transform_sha256: tuple[str, ...]
    created_by: CohortCreationProvenance
    mode: Literal["train", "eval", "inference"]
    algorithm: Literal["all_accepted", "deterministic_subset", "intersection"]
    algorithm_version: str
    tick_hz: int
    entries: tuple[WindowIdentity, ...]
    shots_considered: int
    candidates_considered: int
    rejection_counts: tuple[tuple[str, int], ...] = ()
    seed: int | None = None
    cap: int | None = None
    parent_manifest_sha256: tuple[str, ...] = ()
    schema: str = WINDOW_COHORT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != WINDOW_COHORT_SCHEMA:
            raise ValueError(f"Unsupported cohort schema {self.schema!r}.")
        if not isinstance(self.task_ref, TaskContractRef):
            raise TypeError("task_ref must be TaskContractRef.")
        object.__setattr__(self, "cohort_id", _nonempty(self.cohort_id, path="cohort_id"))
        object.__setattr__(self, "split", _nonempty(self.split, path="split"))
        object.__setattr__(
            self,
            "source_manifest_sha256",
            _sha256(self.source_manifest_sha256, path="source_manifest_sha256"),
        )
        object.__setattr__(
            self,
            "split_manifest_sha256",
            _sha256(self.split_manifest_sha256, path="split_manifest_sha256"),
        )
        object.__setattr__(
            self,
            "selection_policy_id",
            _nonempty(self.selection_policy_id, path="selection_policy_id"),
        )
        object.__setattr__(
            self,
            "selection_contract_sha256",
            _sha256(self.selection_contract_sha256, path="selection_contract_sha256"),
        )
        object.__setattr__(
            self,
            "time_grid_sha256",
            _sha256(self.time_grid_sha256, path="time_grid_sha256"),
        )
        object.__setattr__(
            self,
            "algorithm_version",
            _nonempty(self.algorithm_version, path="algorithm_version"),
        )
        if self.mode not in ("train", "eval", "inference"):
            raise ValueError(f"Unsupported cohort mode {self.mode!r}.")
        if self.algorithm not in ("all_accepted", "deterministic_subset", "intersection"):
            raise ValueError(f"Unsupported cohort algorithm {self.algorithm!r}.")
        if isinstance(self.tick_hz, bool) or not isinstance(self.tick_hz, Integral) or self.tick_hz <= 0:
            raise ValueError("tick_hz must be a positive integer.")
        if self.tick_hz > _INT64_MAX:
            raise ValueError("tick_hz must fit signed int64.")
        object.__setattr__(self, "tick_hz", int(self.tick_hz))
        entries = tuple(self.entries)
        if any(not isinstance(item, WindowIdentity) for item in entries):
            raise TypeError("entries must contain only WindowIdentity values.")
        # Validate window identities before deriving any accepted-count or hash metadata.
        window_identity_hashes(entries)
        object.__setattr__(self, "entries", entries)
        if (
            isinstance(self.shots_considered, bool)
            or not isinstance(self.shots_considered, Integral)
            or self.shots_considered < 0
        ):
            raise ValueError("shots_considered must be a non-negative integer.")
        object.__setattr__(self, "shots_considered", int(self.shots_considered))
        accepted_shots = len({item.shot_id for item in entries})
        if accepted_shots > self.shots_considered:
            raise ValueError("accepted unique shots cannot exceed shots_considered.")
        if (
            isinstance(self.candidates_considered, bool)
            or not isinstance(self.candidates_considered, Integral)
            or self.candidates_considered < 0
        ):
            raise ValueError("candidates_considered must be a non-negative integer.")
        object.__setattr__(self, "candidates_considered", int(self.candidates_considered))
        if self.candidates_considered < len(entries):
            raise ValueError("candidates_considered cannot be smaller than accepted entries.")
        if self.seed is not None and (isinstance(self.seed, bool) or not isinstance(self.seed, Integral)):
            raise TypeError("seed must be an integer or null.")
        if self.seed is not None:
            object.__setattr__(self, "seed", int(self.seed))
        if self.cap is not None and (
            isinstance(self.cap, bool) or not isinstance(self.cap, Integral) or self.cap <= 0
        ):
            raise ValueError("cap must be a positive integer or null.")
        if self.cap is not None:
            object.__setattr__(self, "cap", int(self.cap))
        rejection_items: list[tuple[str, int]] = []
        for key, count in self.rejection_counts:
            reason = _nonempty(key, path="rejection_counts.reason")
            if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
                raise ValueError("rejection_counts values must be non-negative integers.")
            rejection_items.append((reason, int(count)))
        rejection = tuple(sorted(rejection_items))
        if len({key for key, _ in rejection}) != len(rejection):
            raise ValueError("rejection_counts contains duplicate reasons.")
        # Account for every candidate as either accepted or rejected; otherwise cohort coverage is ambiguous.
        rejected = sum(count for _, count in rejection)
        if len(entries) + rejected != self.candidates_considered:
            raise ValueError(
                "accepted_windows + rejection_counts must equal candidates_considered: "
                f"{len(entries)} + {rejected} != {self.candidates_considered}."
            )
        object.__setattr__(self, "rejection_counts", rejection)
        parents = tuple(_sha256(item, path="parent_manifest_sha256") for item in self.parent_manifest_sha256)
        if len(set(parents)) != len(parents):
            raise ValueError("parent_manifest_sha256 must not contain duplicate authorities.")
        object.__setattr__(self, "parent_manifest_sha256", parents)
        quality = tuple(sorted(_sha256(item, path="quality_rule_sha256") for item in self.quality_rule_sha256))
        if not quality:
            raise ValueError("quality_rule_sha256 requires at least one quality authority.")
        if len(set(quality)) != len(quality):
            raise ValueError("quality_rule_sha256 must not contain duplicate authorities.")
        object.__setattr__(self, "quality_rule_sha256", quality)
        transforms = tuple(
            sorted(_sha256(item, path="semantic_transform_sha256") for item in self.semantic_transform_sha256)
        )
        if len(set(transforms)) != len(transforms):
            raise ValueError("semantic_transform_sha256 must not contain duplicate authorities.")
        object.__setattr__(self, "semantic_transform_sha256", transforms)
        if not isinstance(self.created_by, CohortCreationProvenance):
            raise TypeError("created_by must be CohortCreationProvenance.")
        if self.algorithm == "intersection" and len(self.parent_manifest_sha256) < 2:
            raise ValueError("intersection cohorts require at least two parent manifest SHA values.")

    @property
    def accepted_windows(self) -> int:
        return len(self.entries)

    @property
    def ordered_key_sha256(self) -> str:
        return window_identity_hashes(self.entries)[0]

    @property
    def set_key_sha256(self) -> str:
        return window_identity_hashes(self.entries)[1]

    @property
    def accepted_shot_ids_sha256(self) -> str:
        shot_ids = tuple(sorted({item.shot_id for item in self.entries}))
        payload = bytearray(struct.pack(">Q", len(shot_ids)))
        for shot_id in shot_ids:
            payload.extend(struct.pack(">q", shot_id))
        return hashlib.sha256(bytes(payload)).hexdigest()

    @property
    def resolved_shot_ids_sha256(self) -> str:
        """Compatibility alias; this hashes accepted contributors, not the full split."""

        return self.accepted_shot_ids_sha256

    def _content_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "cohort_id": self.cohort_id,
            "task_ref": self.task_ref.to_dict(),
            "split": self.split,
            "source_manifest_sha256": self.source_manifest_sha256,
            "split_manifest_sha256": self.split_manifest_sha256,
            "selection_policy_id": self.selection_policy_id,
            "selection_contract_sha256": self.selection_contract_sha256,
            "time_grid_sha256": self.time_grid_sha256,
            "quality_rule_sha256": list(self.quality_rule_sha256),
            "mode": self.mode,
            "algorithm": self.algorithm,
            "algorithm_version": self.algorithm_version,
            "seed": self.seed,
            "cap": self.cap,
            "tick_hz": self.tick_hz,
            "ordered_key_sha256": self.ordered_key_sha256,
            "set_key_sha256": self.set_key_sha256,
            "accepted_shot_ids_sha256": self.accepted_shot_ids_sha256,
            "entries": [item.to_dict() for item in self.entries],
            "counts": {
                "shots_considered": self.shots_considered,
                "candidates_considered": self.candidates_considered,
                "accepted_windows": self.accepted_windows,
                "rejected_windows": self.candidates_considered - self.accepted_windows,
                "rejection_counts": dict(self.rejection_counts),
            },
            "parent_manifest_sha256": list(self.parent_manifest_sha256),
            "semantic_transform_sha256": list(self.semantic_transform_sha256),
            "created_by": self.created_by.to_dict(),
        }

    def sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self._content_dict()).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Return the persisted manifest, including its self-verifying content SHA."""

        payload = self._content_dict()
        payload["manifest_sha256"] = self.sha256()
        return payload

    @classmethod
    def from_dict(cls, value: Any) -> "WindowCohortManifest":
        """
        Load a persisted v1 manifest and reject any non-canonical/tampered field.

        Reconstruct a manifest from canonical serialized fields, validating each window identity
        and all redundant counts and digests. This allows the storage adapter to supply JSON
        without permitting it to change row alignment or cohort membership.
        """

        data = _mapping(value, path="window_cohort_manifest")
        _strict_fields(
            data,
            fields={
                "schema",
                "cohort_id",
                "task_ref",
                "split",
                "source_manifest_sha256",
                "split_manifest_sha256",
                "selection_policy_id",
                "selection_contract_sha256",
                "time_grid_sha256",
                "quality_rule_sha256",
                "semantic_transform_sha256",
                "mode",
                "algorithm",
                "algorithm_version",
                "seed",
                "cap",
                "tick_hz",
                "ordered_key_sha256",
                "set_key_sha256",
                "accepted_shot_ids_sha256",
                "entries",
                "counts",
                "parent_manifest_sha256",
                "created_by",
                "manifest_sha256",
            },
            path="window_cohort_manifest",
        )

        task_data = _mapping(data["task_ref"], path="task_ref")
        _strict_fields(
            task_data,
            fields={"task_id", "revision", "contract_sha256"},
            path="task_ref",
        )
        task_ref = TaskContractRef(
            task_id=task_data["task_id"],
            revision=task_data["revision"],
            contract_sha256=task_data["contract_sha256"],
        )

        entries_raw = data["entries"]
        if isinstance(entries_raw, (str, bytes)) or not isinstance(entries_raw, Sequence):
            raise TypeError("entries must be an ordered sequence of window identities.")
        entries = tuple(
            WindowIdentity.from_value(item, path=f"entries[{index}]")
            for index, item in enumerate(entries_raw)
        )

        counts = _mapping(data["counts"], path="counts")
        _strict_fields(
            counts,
            fields={
                "shots_considered",
                "candidates_considered",
                "accepted_windows",
                "rejected_windows",
                "rejection_counts",
            },
            path="counts",
        )
        rejection_raw = _mapping(counts["rejection_counts"], path="counts.rejection_counts")

        for path, item in (
            ("tick_hz", data["tick_hz"]),
            ("counts.shots_considered", counts["shots_considered"]),
            ("counts.candidates_considered", counts["candidates_considered"]),
            ("counts.accepted_windows", counts["accepted_windows"]),
            ("counts.rejected_windows", counts["rejected_windows"]),
        ):
            if type(item) is not int or item < 0:
                raise TypeError(f"{path} must be a canonical non-negative JSON integer.")
        if data["seed"] is not None and type(data["seed"]) is not int:
            raise TypeError("seed must be a canonical JSON integer or null.")
        if data["cap"] is not None and type(data["cap"]) is not int:
            raise TypeError("cap must be a canonical JSON integer or null.")

        def _digest_sequence(raw: Any, *, path: str) -> tuple[str, ...]:
            if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
                raise TypeError(f"{path} must be a sequence of SHA256 values.")
            return tuple(raw)

        manifest = cls(
            schema=data["schema"],
            cohort_id=data["cohort_id"],
            task_ref=task_ref,
            split=data["split"],
            source_manifest_sha256=data["source_manifest_sha256"],
            split_manifest_sha256=data["split_manifest_sha256"],
            selection_policy_id=data["selection_policy_id"],
            selection_contract_sha256=data["selection_contract_sha256"],
            time_grid_sha256=data["time_grid_sha256"],
            quality_rule_sha256=_digest_sequence(
                data["quality_rule_sha256"], path="quality_rule_sha256"
            ),
            semantic_transform_sha256=_digest_sequence(
                data["semantic_transform_sha256"], path="semantic_transform_sha256"
            ),
            created_by=CohortCreationProvenance.from_value(data["created_by"]),
            mode=data["mode"],
            algorithm=data["algorithm"],
            algorithm_version=data["algorithm_version"],
            seed=data["seed"],
            cap=data["cap"],
            tick_hz=data["tick_hz"],
            entries=entries,
            shots_considered=counts["shots_considered"],
            candidates_considered=counts["candidates_considered"],
            rejection_counts=tuple(rejection_raw.items()),
            parent_manifest_sha256=_digest_sequence(
                data["parent_manifest_sha256"], path="parent_manifest_sha256"
            ),
        )

        # Recompute derived counts and hashes rather than trusting serialized copies.
        derived = {
            "ordered_key_sha256": manifest.ordered_key_sha256,
            "set_key_sha256": manifest.set_key_sha256,
            "accepted_shot_ids_sha256": manifest.accepted_shot_ids_sha256,
            "accepted_windows": manifest.accepted_windows,
            "rejected_windows": manifest.candidates_considered - manifest.accepted_windows,
        }
        supplied = {
            "ordered_key_sha256": _sha256(data["ordered_key_sha256"], path="ordered_key_sha256"),
            "set_key_sha256": _sha256(data["set_key_sha256"], path="set_key_sha256"),
            "accepted_shot_ids_sha256": _sha256(
                data["accepted_shot_ids_sha256"], path="accepted_shot_ids_sha256"
            ),
            "accepted_windows": counts["accepted_windows"],
            "rejected_windows": counts["rejected_windows"],
        }
        for field, expected in derived.items():
            if supplied[field] != expected:
                raise ValueError(
                    f"window_cohort_manifest.{field} does not match canonical derived value."
                )

        supplied_content = dict(data)
        supplied_content.pop("manifest_sha256")
        if supplied_content != manifest._content_dict():
            raise ValueError("window_cohort_manifest content is not in canonical persisted form.")

        declared_manifest_sha = _sha256(data["manifest_sha256"], path="manifest_sha256")
        if declared_manifest_sha != manifest.sha256():
            raise ValueError("window_cohort_manifest.manifest_sha256 does not match canonical content.")
        return manifest


def load_window_cohort_manifest(
    source: str | Path | Mapping[str, Any],
    *,
    expected_sha256: str | None = None,
) -> WindowCohortManifest:
    """Load a cohort manifest from a JSON path or mapping with optional external pin."""

    if isinstance(source, Mapping):
        payload: Any = source
    elif isinstance(source, (str, Path)):
        path = Path(source)
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_json_object,
        )
    else:
        raise TypeError("source must be a JSON path or mapping.")
    manifest = WindowCohortManifest.from_dict(payload)
    if expected_sha256 is not None:
        expected = _sha256(expected_sha256, path="expected_sha256")
        if manifest.sha256() != expected:
            raise ValueError("Loaded cohort manifest does not match expected_sha256.")
    return manifest


def intersect_cohort_manifests(
    left: WindowCohortManifest,
    right: WindowCohortManifest,
    *,
    cohort_id: str,
    selection_policy_id: str,
    selection_contract_sha256: str,
    created_by: CohortCreationProvenance,
) -> WindowCohortManifest:
    """
    Build an explicit intersection ordered by the left parent.

    Require compatible parent cohort authority and retain the left parent's order for common
    identities. Record the derivation explicitly so an intersection cannot be confused with either
    full parent evaluation population.
    """

    if left.task_ref != right.task_ref:
        raise ValueError("Cannot intersect cohorts from different task contracts.")
    if left.mode != right.mode:
        raise ValueError("Cannot intersect cohorts from different modes.")
    if left.tick_hz != right.tick_hz:
        raise ValueError("Cannot intersect cohorts with different tick_hz values.")
    if left.time_grid_sha256 != right.time_grid_sha256:
        raise ValueError("Cannot intersect cohorts with different time-grid authorities.")
    if (
        left.split != right.split
        or left.source_manifest_sha256 != right.source_manifest_sha256
        or left.split_manifest_sha256 != right.split_manifest_sha256
    ):
        raise ValueError("Cannot intersect cohorts with different split authorities.")
    if left.quality_rule_sha256 != right.quality_rule_sha256:
        raise ValueError("Cannot intersect cohorts with different quality-rule authorities.")
    if left.semantic_transform_sha256 != right.semantic_transform_sha256:
        raise ValueError("Cannot intersect cohorts with different semantic-transform authorities.")
    # Retain the left cohort order so aligned tensors remain indexable after intersection.
    right_set = set(right.entries)
    entries = tuple(item for item in left.entries if item in right_set)
    excluded = left.accepted_windows - len(entries)
    return WindowCohortManifest(
        cohort_id=cohort_id,
        task_ref=left.task_ref,
        split=left.split,
        source_manifest_sha256=left.source_manifest_sha256,
        split_manifest_sha256=left.split_manifest_sha256,
        selection_policy_id=selection_policy_id,
        selection_contract_sha256=selection_contract_sha256,
        time_grid_sha256=left.time_grid_sha256,
        quality_rule_sha256=left.quality_rule_sha256,
        semantic_transform_sha256=left.semantic_transform_sha256,
        created_by=created_by,
        mode=left.mode,
        algorithm="intersection",
        algorithm_version="window_identity_intersection/v1",
        tick_hz=left.tick_hz,
        entries=entries,
        shots_considered=left.shots_considered,
        candidates_considered=left.accepted_windows,
        rejection_counts=(() if excluded == 0 else (("not_in_right_parent", excluded),)),
        parent_manifest_sha256=(left.sha256(), right.sha256()),
    )


@dataclass(frozen=True)
class PredictionProducer:
    kind: Literal["model", "deterministic_baseline", "fixture"]
    producer_id: str
    checkpoint_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("model", "deterministic_baseline", "fixture"):
            raise ValueError(f"Unsupported prediction producer kind {self.kind!r}.")
        object.__setattr__(self, "producer_id", _nonempty(self.producer_id, path="producer_id"))
        if self.kind == "model" and self.checkpoint_sha256 is None:
            raise ValueError("Model prediction producers require checkpoint_sha256.")
        if self.checkpoint_sha256 is not None:
            object.__setattr__(
                self,
                "checkpoint_sha256",
                _sha256(self.checkpoint_sha256, path="checkpoint_sha256"),
            )

    def to_dict(self) -> dict[str, str | None]:
        return {
            "kind": self.kind,
            "producer_id": self.producer_id,
            "checkpoint_sha256": self.checkpoint_sha256,
        }


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    descriptor = _canonical_json({"dtype": array.dtype.str, "shape": list(array.shape)}).encode("utf-8")
    return hashlib.sha256(descriptor + b"\0" + memoryview(array).cast("B")).hexdigest()


@dataclass(frozen=True)
class PredictionBinding:
    """
    One native-valued future binding with cohort row axis first and time last (and named components
    when present). Separate generation, applicability, quality and prediction validity masks have
    the same shape as values. Masked-out elements need not have finite predictions; valid requested
    predictions do. Relative grid ticks and unit travel with the values.
    """
    binding_id: str
    canonical_signal: str
    native_unit: str
    component_ids: tuple[str, ...]
    relative_time_ticks: np.ndarray
    point_prediction: np.ndarray
    prediction_valid_mask: np.ndarray
    generation_mask: np.ndarray
    quality_mask: np.ndarray
    applicability_mask: np.ndarray
    semantic_transform_sha256: str | None = None
    value_space: Literal["native_absolute"] = "native_absolute"

    def __post_init__(self) -> None:
        object.__setattr__(self, "binding_id", _nonempty(self.binding_id, path="binding_id"))
        object.__setattr__(self, "canonical_signal", _nonempty(self.canonical_signal, path="canonical_signal"))
        object.__setattr__(self, "native_unit", _nonempty(self.native_unit, path="native_unit"))
        components = tuple(_nonempty(item, path="component_ids") for item in self.component_ids)
        if len(set(components)) != len(components):
            raise ValueError("component_ids must be unique and ordered.")
        object.__setattr__(self, "component_ids", components)
        if self.value_space != "native_absolute":
            raise ValueError("PredictionBundle bindings must be decoded to native_absolute value space.")

        # A native prediction carries its own validity separately from generation, quality, and applicability.
        values = np.asarray(self.point_prediction)
        valid = np.asarray(self.prediction_valid_mask)
        generation = np.asarray(self.generation_mask)
        quality = np.asarray(self.quality_mask)
        applicability = np.asarray(self.applicability_mask)
        times = np.asarray(self.relative_time_ticks)
        if values.ndim < 2:
            raise ValueError("point_prediction must have logical shape [N, *semantic_axes, T].")
        if any(mask.dtype != np.bool_ for mask in (valid, generation, quality, applicability)):
            raise TypeError("All prediction/generation/quality/applicability masks must have boolean dtype.")
        if any(mask.shape != values.shape for mask in (valid, generation, quality, applicability)):
            raise ValueError("Prediction values and all element masks must have identical shapes.")
        if times.ndim == 1:
            if times.shape[0] != values.shape[-1]:
                raise ValueError("Shared relative_time_ticks must match prediction T.")
        elif times.ndim == 2:
            if times.shape != (values.shape[0], values.shape[-1]):
                raise ValueError("Per-window relative_time_ticks must have shape [N,T].")
        else:
            raise ValueError("relative_time_ticks must have shape [T] or [N,T].")
        if not np.issubdtype(times.dtype, np.integer):
            raise TypeError("relative_time_ticks must use an integer dtype.")
        semantic_shape = values.shape[1:-1]
        if components:
            if len(semantic_shape) != 1 or semantic_shape[0] != len(components):
                raise ValueError("component_ids must exactly name the single component axis.")
        elif semantic_shape not in ((), (1,)):
            raise ValueError("Non-scalar semantic axes require explicit component_ids.")
        # Only generated, valid elements are required to contain finite predictions.
        effective_valid = valid & generation
        if not np.all(np.isfinite(values[effective_valid])):
            raise ValueError("Point predictions contain NaN/Inf on valid generated elements.")
        if np.any(valid & ~generation):
            raise ValueError("prediction_valid_mask cannot mark policy-disabled elements valid.")
        object.__setattr__(self, "relative_time_ticks", np.array(times, copy=True))
        object.__setattr__(self, "point_prediction", np.array(values, copy=True))
        object.__setattr__(self, "prediction_valid_mask", np.array(valid, dtype=bool, copy=True))
        object.__setattr__(self, "generation_mask", np.array(generation, dtype=bool, copy=True))
        object.__setattr__(self, "quality_mask", np.array(quality, dtype=bool, copy=True))
        object.__setattr__(self, "applicability_mask", np.array(applicability, dtype=bool, copy=True))
        if self.semantic_transform_sha256 is not None:
            object.__setattr__(
                self,
                "semantic_transform_sha256",
                _sha256(self.semantic_transform_sha256, path="semantic_transform_sha256"),
            )

    @property
    def num_windows(self) -> int:
        return int(self.point_prediction.shape[0])

    @property
    def scoring_mask(self) -> np.ndarray:
        return (
            self.prediction_valid_mask
            & self.generation_mask
            & self.quality_mask
            & self.applicability_mask
        )

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "binding_id": self.binding_id,
            "canonical_signal": self.canonical_signal,
            "native_unit": self.native_unit,
            "value_space": self.value_space,
            "component_ids": list(self.component_ids),
            "relative_time_ticks_sha256": _array_sha256(self.relative_time_ticks),
            "point_prediction_sha256": _array_sha256(self.point_prediction),
            "prediction_valid_mask_sha256": _array_sha256(self.prediction_valid_mask),
            "generation_mask_sha256": _array_sha256(self.generation_mask),
            "quality_mask_sha256": _array_sha256(self.quality_mask),
            "applicability_mask_sha256": _array_sha256(self.applicability_mask),
            "scoring_mask_sha256": _array_sha256(self.scoring_mask),
            "shape": list(self.point_prediction.shape),
            "semantic_transform_sha256": self.semantic_transform_sha256,
        }


@dataclass(frozen=True)
class PredictionBundle:
    """
    Evaluator-facing set of predictions for the exact task, policy and ordered cohort. Each native
    binding is uniquely identified, and the producer authority and array-derived fingerprints
    distinguish model prediction bundles from baseline bundles.
    """
    bundle_id: str
    task_ref: TaskContractRef
    cohort: WindowCohortManifest
    policy_id: str
    policy_axes: PolicyAxesRef
    producer: PredictionProducer
    bindings: tuple[PredictionBinding, ...]
    schema: str = PREDICTION_BUNDLE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != PREDICTION_BUNDLE_SCHEMA:
            raise ValueError(f"Unsupported prediction bundle schema {self.schema!r}.")
        object.__setattr__(self, "bundle_id", _nonempty(self.bundle_id, path="bundle_id"))
        object.__setattr__(self, "policy_id", _nonempty(self.policy_id, path="policy_id"))
        if self.task_ref != self.cohort.task_ref:
            raise ValueError("Prediction bundle and cohort refer to different task contracts.")
        bindings = tuple(sorted(self.bindings, key=lambda item: item.binding_id))
        ids = [item.binding_id for item in bindings]
        if not bindings or len(set(ids)) != len(ids):
            raise ValueError("PredictionBundle requires unique non-empty binding IDs.")
        for item in bindings:
            if item.num_windows != self.cohort.accepted_windows:
                raise ValueError(
                    f"Prediction binding {item.binding_id!r} N={item.num_windows} does not match "
                    f"cohort N={self.cohort.accepted_windows}."
                )
        object.__setattr__(self, "bindings", bindings)

    def binding(self, binding_id: str) -> PredictionBinding:
        for item in self.bindings:
            if item.binding_id == binding_id:
                return item
        raise KeyError(f"Unknown prediction binding {binding_id!r}.")

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "bundle_id": self.bundle_id,
            "task_ref": self.task_ref.to_dict(),
            "cohort_ref": {
                "manifest_sha256": self.cohort.sha256(),
                "ordered_key_sha256": self.cohort.ordered_key_sha256,
            },
            "producer": self.producer.to_dict(),
            "policy_id": self.policy_id,
            "policy_axes": self.policy_axes.to_dict(),
            "prediction_kind": "point",
            "bindings": {item.binding_id: item.metadata_dict() for item in self.bindings},
        }

    def sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.metadata_dict()).encode("utf-8")).hexdigest()


__all__ = [
    "PREDICTION_BUNDLE_SCHEMA",
    "WINDOW_COHORT_SCHEMA",
    "CohortCreationProvenance",
    "PredictionBinding",
    "PredictionBundle",
    "PredictionProducer",
    "PolicyAxesRef",
    "TaskContractRef",
    "WindowCohortManifest",
    "WindowIdentity",
    "intersect_cohort_manifests",
    "load_window_cohort_manifest",
    "window_identity_hashes",
]
