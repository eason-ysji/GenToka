"""
Fail-closed source-contract resolution for inverse-control evaluation.

Evaluation must replay the source run rather than reinterpret a mutable default task YAML. This
module loads both the persisted normalized contract artifact and the merged source configuration,
resolves the exact task revision from the registry, and compares physical, policy and model-adapter
authorities before adopting any of them into the evaluation configuration.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from .cache_contract import canonical_json, task_contract_hash
from .contract_loader import contract_from_versioned_task_definition
from .goal_variant import parse_goal_variant, validate_goal_variant_for_policy
from .provenance import TASK_DEFINITION_REF_FIELD, build_inverse_adapter_contract
from .schema import INVERSE_CONTROL_SCHEMA, InverseTaskContract, load_inverse_task_contract
from .schema_v2 import (
    NORMALIZED_SCHEMA_V2,
    InverseTaskContractV2,
    load_normalized_contract_v2,
)
from .selection import resolve_selection_policy_name


INVERSE_CONTRACT_FIELDS = (
    "normalized_contract",
    "contract_sha256",
    "resolved_policy",
    "selection_policy",
    "adapter_contract",
    "goal_variant",
)


class InverseEvalContractError(ValueError):
    """Raised when source-run inverse semantics cannot be proven safe for eval."""


def _load_task_definition(*, task_key: str, revision: str | None = None) -> dict[str, Any]:
    """Import the outer task loader lazily to keep this package model-independent.

    Some contract-only tools load ``inverse_control`` as a standalone package
    without importing the surrounding ``mast_utils`` facade.  Evaluation is
    the only path that needs the outer registry, so importing it here avoids
    breaking those tools.
    """

    from ..task_definition import load_task_definition

    return load_task_definition(task_key=task_key, revision=revision)


def _require_mapping(value: Any, *, description: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise InverseEvalContractError(f"{description} must be a mapping.")
    return value


def _require_fields(value: Mapping[str, Any], *, description: str) -> None:
    missing = [field for field in INVERSE_CONTRACT_FIELDS if field not in value]
    if missing:
        raise InverseEvalContractError(f"{description} is missing required fields {missing!r}.")


def _load_source_snapshot(source_run_dir: Path) -> tuple[Mapping[str, Any], Path]:
    snapshot_path = source_run_dir / f"{source_run_dir.name}.yaml"
    if not snapshot_path.is_file():
        raise FileNotFoundError(f"Inverse eval source training snapshot not found: {snapshot_path}")
    snapshot = yaml.safe_load(snapshot_path.read_text(encoding="utf-8"))
    return _require_mapping(snapshot, description=f"Source training snapshot {snapshot_path}"), snapshot_path


def _load_contract_artifact(source_run_dir: Path) -> tuple[Mapping[str, Any], Path]:
    artifact_path = source_run_dir / "inverse_contract.json"
    if not artifact_path.is_file():
        raise FileNotFoundError(
            "Inverse eval requires the source run's independent inverse_contract.json artifact; "
            f"not found: {artifact_path}"
        )
    try:
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InverseEvalContractError(f"Malformed inverse contract artifact {artifact_path}: {exc}") from exc
    return _require_mapping(artifact, description=f"Inverse contract artifact {artifact_path}"), artifact_path


def _assert_canonical_equal(left: Any, right: Any, *, description: str) -> None:
    if canonical_json(left) != canonical_json(right):
        raise InverseEvalContractError(f"{description} mismatch.")


def _load_source_normalized_contract(value: Mapping[str, Any]) -> Any:
    """Strictly dispatch a recorded normalized contract by its schema ID.

    In particular, v2 is never offered to the historical v1 parser.  This
    preserves v1 replay while making unknown fields and future schemas fail
    closed at the evaluation boundary.
    """

    schema = value.get("schema")
    try:
        if schema == INVERSE_CONTROL_SCHEMA:
            return load_inverse_task_contract(value)
        if schema == NORMALIZED_SCHEMA_V2:
            return load_normalized_contract_v2(value)
    except (KeyError, TypeError, ValueError) as exc:
        version = "v2" if schema == NORMALIZED_SCHEMA_V2 else "v1"
        raise InverseEvalContractError(
            f"Invalid source {version} normalized_contract: {exc}"
        ) from exc
    raise InverseEvalContractError(
        "Unsupported source normalized_contract schema "
        f"{schema!r}; expected {INVERSE_CONTROL_SCHEMA!r} or {NORMALIZED_SCHEMA_V2!r}."
    )


def _split_task_reference(value: Any, *, description: str) -> tuple[str, str | None]:
    """Parse ``task_id`` or ``task_id@revision`` without accepting empty axes."""

    reference = str(value or "").strip()
    if not reference:
        raise InverseEvalContractError(f"{description} must be a non-empty task reference.")
    if "@" not in reference:
        return reference, None
    task_id, revision = (part.strip() for part in reference.rsplit("@", maxsplit=1))
    if not task_id or not revision:
        raise InverseEvalContractError(
            f"Malformed {description} {reference!r}; expected '<task_id>@<revision>'."
        )
    return task_id, revision


def _task_definition_identity(cfg_task: Mapping[str, Any]) -> tuple[str, str]:
    """Read identity from either the v1 authoring or v2 authoring shape."""

    task_id = str(cfg_task.get("task_name") or "").strip()
    if not task_id:
        raise InverseEvalContractError("Current task definition is missing task_name.")
    inverse = _require_mapping(
        cfg_task.get("inverse_control"),
        description="Current inverse task definition inverse_control block",
    )
    legacy_revision = str(inverse.get("revision") or "").strip()
    nested_task = inverse.get("task")
    nested_revision = ""
    if nested_task is not None:
        nested = _require_mapping(
            nested_task,
            description="Current inverse task definition inverse_control.task block",
        )
        nested_task_id = str(nested.get("id") or "").strip()
        nested_revision = str(nested.get("revision") or "").strip()
        if nested_task_id and nested_task_id != task_id:
            raise InverseEvalContractError(
                "Current task definition has conflicting task identities: "
                f"task_name={task_id!r}, inverse_control.task.id={nested_task_id!r}."
            )
    if legacy_revision and nested_revision and legacy_revision != nested_revision:
        raise InverseEvalContractError(
            "Current task definition has conflicting revisions: "
            f"inverse_control.revision={legacy_revision!r}, "
            f"inverse_control.task.revision={nested_revision!r}."
        )
    revision = nested_revision or legacy_revision
    if not revision:
        raise InverseEvalContractError("Current inverse task definition does not declare a revision.")
    return task_id, revision


def _validate_optional_task_definition_ref(
    *,
    source_inverse: Mapping[str, Any],
    source_artifact: Mapping[str, Any],
    task_id: str,
    revision: str,
    contract_sha256: str,
    require_explicit: bool,
) -> tuple[str, str, str]:
    """Validate the source task reference and return its exact replay identity.

    Historical v1 artifacts predate this field and remain replayable from
    their normalized contract.  Every v2 run is new enough to have the
    explicit reference, so accepting its absence would defeat exact-revision
    replay.
    """

    # Older persisted runs can omit the explicit reference, but the two recorded authorities must agree.
    snapshot_has_ref = TASK_DEFINITION_REF_FIELD in source_inverse
    artifact_has_ref = TASK_DEFINITION_REF_FIELD in source_artifact
    if snapshot_has_ref != artifact_has_ref:
        raise InverseEvalContractError(
            "Source snapshot/artifact task_definition_ref presence mismatch."
        )
    if not snapshot_has_ref:
        if require_explicit:
            raise InverseEvalContractError(
                "Source v2 evaluation requires task_definition_ref in both the "
                "training snapshot and inverse_contract.json."
            )
        return task_id, revision, "derived_from_legacy_normalized_contract"

    snapshot_ref = _require_mapping(
        source_inverse[TASK_DEFINITION_REF_FIELD],
        description="Source snapshot task_definition_ref",
    )
    artifact_ref = _require_mapping(
        source_artifact[TASK_DEFINITION_REF_FIELD],
        description="Source artifact task_definition_ref",
    )
    _assert_canonical_equal(
        snapshot_ref,
        artifact_ref,
        description="Source snapshot/artifact task_definition_ref",
    )
    expected_fields = {"task_id", "revision", "contract_sha256"}
    actual_fields = set(snapshot_ref)
    if actual_fields != expected_fields:
        raise InverseEvalContractError(
            "Source task_definition_ref must contain exactly "
            f"{sorted(expected_fields)!r}, got {sorted(actual_fields)!r}."
        )
    expected = {
        "task_id": task_id,
        "revision": revision,
        "contract_sha256": contract_sha256,
    }
    _assert_canonical_equal(
        snapshot_ref,
        expected,
        description="Source task_definition_ref/normalized contract",
    )
    return task_id, revision, "explicit"


def _resolve_source_revision_task_definition(
    *,
    cfg_mmt: Any,
    cfg_task: Mapping[str, Any],
    source_snapshot: Mapping[str, Any],
    source_inverse: Mapping[str, Any],
    source_artifact: Mapping[str, Any],
    source_contract: Any,
    recorded_hash: str,
) -> tuple[dict[str, Any], str, str]:
    """
    Resolve and verify the exact registry revision frozen by the source.

    The current unversioned task definition is only an entrypoint hint.  If
    its revision has advanced, evaluation routes to the source revision.  An
    explicitly requested eval revision, a source declaration, or an
    in-memory task definition that is not the registered unversioned default
    may never disagree silently.

    Resolve the pinned task ID and revision from the normalized source artifact. Permit the
    unversioned registry entry to advance only when it is the actual registry default, then load
    the historical revision and compile it back to the source contract. Reject explicit
    contradictory task references.
    """

    requested_task_id, embedded_requested_revision = _split_task_reference(
        cfg_mmt.raw.get("task"),
        description="eval task",
    )
    configured_revision_raw = cfg_mmt.raw.get("task_revision")
    configured_revision = None
    if configured_revision_raw is not None:
        configured_revision = str(configured_revision_raw).strip()
        if not configured_revision:
            raise InverseEvalContractError(
                "Eval task_revision must be a non-empty string when provided."
            )
    if (
        embedded_requested_revision is not None
        and configured_revision is not None
        and embedded_requested_revision != configured_revision
    ):
        raise InverseEvalContractError(
            "Eval task revision declarations conflict: "
            f"task={embedded_requested_revision!r}, task_revision={configured_revision!r}."
        )
    explicit_requested_revision = embedded_requested_revision or configured_revision

    source_task_id, embedded_source_revision = _split_task_reference(
        source_snapshot.get("task"),
        description="source training task",
    )
    source_declared_revision_raw = source_snapshot.get("task_revision")
    source_declared_revision = None
    if source_declared_revision_raw is not None:
        source_declared_revision = str(source_declared_revision_raw).strip()
        if not source_declared_revision:
            raise InverseEvalContractError(
                "Source training task_revision must be a non-empty string when provided."
            )
    if (
        embedded_source_revision is not None
        and source_declared_revision is not None
        and embedded_source_revision != source_declared_revision
    ):
        raise InverseEvalContractError(
            "Source training task revision declarations conflict: "
            f"task={embedded_source_revision!r}, task_revision={source_declared_revision!r}."
        )
    explicit_source_revision = embedded_source_revision or source_declared_revision

    # The normalized contract is the source of the revision used for replay.
    contract_task_id = str(source_contract.task_id).strip()
    contract_revision = str(source_contract.revision).strip()
    (
        referenced_task_id,
        referenced_revision,
        task_ref_status,
    ) = _validate_optional_task_definition_ref(
        source_inverse=source_inverse,
        source_artifact=source_artifact,
        task_id=contract_task_id,
        revision=contract_revision,
        contract_sha256=recorded_hash,
        require_explicit=isinstance(source_contract, InverseTaskContractV2),
    )
    if (
        requested_task_id != source_task_id
        or requested_task_id != contract_task_id
        or requested_task_id != referenced_task_id
    ):
        raise InverseEvalContractError(
            "Eval/source/reference/contract task identities disagree: "
            f"eval={requested_task_id!r}, source={source_task_id!r}, "
            f"reference={referenced_task_id!r}, contract={contract_task_id!r}."
        )
    if referenced_revision != contract_revision:
        raise InverseEvalContractError(
            "Source task_definition_ref revision does not match the normalized contract: "
            f"reference={referenced_revision!r}, contract={contract_revision!r}."
        )
    if explicit_requested_revision is not None and explicit_requested_revision != referenced_revision:
        raise InverseEvalContractError(
            "Explicit eval task revision does not match the source contract: "
            f"eval={explicit_requested_revision!r}, source={referenced_revision!r}."
        )
    if explicit_source_revision is not None and explicit_source_revision != referenced_revision:
        raise InverseEvalContractError(
            "Source training task revision does not match task_definition_ref: "
            f"declared={explicit_source_revision!r}, reference={referenced_revision!r}."
        )

    current_task_id, current_revision = _task_definition_identity(cfg_task)
    if current_task_id != requested_task_id:
        raise InverseEvalContractError(
            f"Current task definition identity {current_task_id!r} does not match eval task "
            f"{requested_task_id!r}."
        )
    if current_revision == referenced_revision:
        try:
            current_contract = contract_from_versioned_task_definition(
                cfg_task,
                expected_revision=referenced_revision,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise InverseEvalContractError(
                f"Current source-revision task definition is invalid: {exc}"
            ) from exc
        if task_contract_hash(current_contract) != recorded_hash:
            raise InverseEvalContractError(
                "Current task definition at the source revision does not match the source normalized contract."
            )
        _assert_canonical_equal(
            current_contract.to_dict(),
            source_contract.to_dict(),
            description="Current/source normalized inverse contract",
        )
    else:
        # A revision mismatch is allowed only for the actual unversioned
        # registry default.  This prevents arbitrary caller-supplied task
        # mappings from being silently ignored while allowing the default to
        # advance from v1 to v2.
        try:
            unversioned_default = _load_task_definition(task_key=requested_task_id)
        except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
            raise InverseEvalContractError(
                f"Cannot verify the current unversioned task definition: {exc}"
            ) from exc
        if canonical_json(unversioned_default) != canonical_json(cfg_task):
            raise InverseEvalContractError(
                "Current task definition revision conflicts with the source revision and is not the "
                "registered unversioned default."
            )

    try:
        resolved_task = _load_task_definition(
            task_key=referenced_task_id,
            revision=referenced_revision,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        raise InverseEvalContractError(
            "Unable to resolve the source run's versioned task definition "
            f"{referenced_task_id}@{referenced_revision}: {exc}"
        ) from exc
    try:
        resolved_contract = contract_from_versioned_task_definition(
            resolved_task,
            expected_revision=referenced_revision,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise InverseEvalContractError(
            f"Resolved source-revision task definition is not a valid strict inverse contract: {exc}"
        ) from exc
    # The repository definition must compile to the exact snapshot used for training.
    resolved_hash = task_contract_hash(resolved_contract)
    if resolved_hash != recorded_hash:
        raise InverseEvalContractError(
            "Resolved source-revision task definition hash mismatch: "
            f"source={recorded_hash!r}, resolved={resolved_hash!r}."
        )
    _assert_canonical_equal(
        resolved_contract.to_dict(),
        source_contract.to_dict(),
        description="Resolved source-revision/source normalized inverse contract",
    )
    return (
        copy.deepcopy(resolved_task),
        f"{referenced_task_id}@{referenced_revision}",
        task_ref_status,
    )


def _parse_resolved_policy(value: Any) -> tuple[str, str, str]:
    resolved = str(value).strip()
    if resolved.count("/") != 1:
        raise InverseEvalContractError(
            f"Source resolved_policy must be '<goal>/<target>', got {resolved!r}."
        )
    goal_policy, target_policy = (part.strip() for part in resolved.split("/", maxsplit=1))
    if not goal_policy or not target_policy:
        raise InverseEvalContractError(
            f"Source resolved_policy must contain non-empty goal and target axes, got {resolved!r}."
        )
    return goal_policy, target_policy, f"{goal_policy}/{target_policy}"


def adopt_and_validate_inverse_eval_contract(
    *,
    cfg_mmt: Any,
    cfg_task: Mapping[str, Any],
    source_run_dir: Path,
) -> dict[str, Any] | None:
    """
    Adopt source inverse semantics only after artifact/snapshot/runtime agreement.

    Non-inverse task definitions are left untouched.  For inverse tasks, both
    the training YAML and ``inverse_contract.json`` are mandatory.  The
    function validates them against each other, the current task definition,
    and the runtime adapter implied by inherited preprocessing before mutating
    ``cfg_mmt``.

    For inverse runs, use the saved physical contract as the replay authority. Verify
    snapshot/artifact canonical equivalence, task revision and selected policy; v2 policy IDs
    remain opaque. Compare adapter-level representation separately. Only after every check succeeds
    adopt the exact source revision and semantics into the caller's config. Failures leave the
    input untouched.
    """

    is_inverse_task = (
        cfg_task.get("task_type") == "inverse_control"
        or cfg_task.get("inverse_control") is not None
    )
    if not is_inverse_task:
        return None

    source_run_dir = Path(source_run_dir).resolve()
    source_snapshot, snapshot_path = _load_source_snapshot(source_run_dir)
    source_artifact, artifact_path = _load_contract_artifact(source_run_dir)

    source_inverse = _require_mapping(
        source_snapshot.get("inverse_control"),
        description=f"Source training snapshot inverse_control block in {snapshot_path}",
    )
    _require_fields(source_inverse, description="Source training inverse_control snapshot")
    _require_fields(source_artifact, description="Source inverse_contract.json artifact")

    # Compare the source run's redundant snapshots before adopting either one.
    for field in INVERSE_CONTRACT_FIELDS:
        _assert_canonical_equal(
            source_inverse[field],
            source_artifact[field],
            description=f"Source snapshot/artifact field {field!r}",
        )

    normalized_source = _require_mapping(
        source_inverse["normalized_contract"],
        description="Source normalized_contract",
    )
    source_contract = _load_source_normalized_contract(normalized_source)
    calculated_hash = (
        source_contract.sha256()
        if isinstance(source_contract, InverseTaskContractV2)
        else task_contract_hash(source_contract)
    )
    recorded_hash = str(source_inverse["contract_sha256"]).strip()
    if recorded_hash != calculated_hash:
        raise InverseEvalContractError(
            "Source normalized_contract hash mismatch: "
            f"recorded={recorded_hash!r}, calculated={calculated_hash!r}."
        )

    (
        resolved_task_definition,
        resolved_task_reference,
        source_task_ref_status,
    ) = _resolve_source_revision_task_definition(
        cfg_mmt=cfg_mmt,
        cfg_task=cfg_task,
        source_snapshot=source_snapshot,
        source_inverse=source_inverse,
        source_artifact=source_artifact,
        source_contract=source_contract,
        recorded_hash=recorded_hash,
    )

    policy_fields: dict[str, str]
    stale_policy_fields: tuple[str, ...]
    if isinstance(source_contract, InverseTaskContractV2):
        # policy_id is an opaque primary key.  Do not split it, infer axes from
        # its spelling, or route it through the legacy goal/target resolver.
        resolved_policy_raw = source_inverse["resolved_policy"]
        if not isinstance(resolved_policy_raw, str) or not resolved_policy_raw.strip():
            raise InverseEvalContractError(
                "Source v2 resolved_policy must be a non-empty opaque policy_id."
            )
        resolved_policy = resolved_policy_raw.strip()
        if resolved_policy != resolved_policy_raw:
            raise InverseEvalContractError("Source v2 policy_id is not canonical.")
        try:
            source_contract.policy(resolved_policy)
        except (KeyError, TypeError, ValueError) as exc:
            raise InverseEvalContractError(f"Invalid source v2 policy_id: {exc}") from exc
        selection_policy = source_inverse["selection_policy"]
        if selection_policy != resolved_policy:
            raise InverseEvalContractError(
                "Source v2 selection_policy must equal its opaque policy_id."
            )
        snapshot_policy_id = source_inverse.get("policy_id")
        if snapshot_policy_id != resolved_policy:
            raise InverseEvalContractError(
                "Source training snapshot policy_id disagrees with resolved_policy."
            )
        _assert_canonical_equal(
            source_inverse["goal_variant"],
            {"kind": "real"},
            description="Canonical source v2 goal_variant",
        )
        policy_fields = {"policy_id": resolved_policy}
        stale_policy_fields = ("goal_policy", "target_policy")
    elif isinstance(source_contract, InverseTaskContract):
        goal_policy, target_policy, resolved_policy = _parse_resolved_policy(
            source_inverse["resolved_policy"]
        )
        source_contract.policy(resolved_policy)
        try:
            selection_policy = resolve_selection_policy_name(
                contract=source_contract,
                resolved_policy_name=resolved_policy,
                selection_policy_name=source_inverse["selection_policy"],
                mode="train",
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise InverseEvalContractError(f"Invalid source selection_policy: {exc}") from exc
        if selection_policy != source_inverse["selection_policy"]:
            raise InverseEvalContractError("Source selection_policy is not canonical.")
        goal_variant = parse_goal_variant(source_inverse["goal_variant"])
        _assert_canonical_equal(
            goal_variant.to_dict(),
            source_inverse["goal_variant"],
            description="Canonical source goal_variant",
        )
        validate_goal_variant_for_policy(
            variant=goal_variant,
            contract=source_contract,
            policy_name=resolved_policy,
        )
        if str(source_inverse.get("goal_policy", "")).strip() != goal_policy:
            raise InverseEvalContractError(
                "Source training snapshot goal_policy disagrees with resolved_policy."
            )
        if str(source_inverse.get("target_policy", "")).strip() != target_policy:
            raise InverseEvalContractError(
                "Source training snapshot target_policy disagrees with resolved_policy."
            )
        policy_fields = {
            "goal_policy": goal_policy,
            "target_policy": target_policy,
        }
        stale_policy_fields = ("policy_id",)
    else:  # pragma: no cover - strict normalized dispatcher is exhaustive.
        raise TypeError(f"Unsupported inverse contract type {type(source_contract).__name__}.")

    # Verify model-facing representation compatibility separately from task and policy compatibility.
    source_adapter = _require_mapping(
        source_inverse["adapter_contract"],
        description="Source adapter_contract",
    )
    runtime_adapter = build_inverse_adapter_contract(cfg_mmt)
    _assert_canonical_equal(
        runtime_adapter,
        source_adapter,
        description="Runtime/source inverse adapter contract",
    )

    current_inverse = cfg_mmt.raw.get("inverse_control")
    if current_inverse is not None and not isinstance(current_inverse, dict):
        raise InverseEvalContractError("Eval inverse_control config must be a mutable mapping.")
    if current_inverse is None:
        current_inverse = {}
        cfg_mmt.raw["inverse_control"] = current_inverse
    adopted = {
        **policy_fields,
        TASK_DEFINITION_REF_FIELD: {
            "task_id": source_contract.task_id,
            "revision": source_contract.revision,
            "contract_sha256": recorded_hash,
        },
        **{
            field: copy.deepcopy(source_inverse[field])
            for field in INVERSE_CONTRACT_FIELDS
        },
    }
    for field in stale_policy_fields:
        current_inverse.pop(field, None)
    current_inverse.update(adopted)
    # Persist the replayed source revision in the final eval snapshot.  This
    # assignment occurs only after every source, registry and adapter check has
    # passed, so failed validation leaves the caller untouched.
    cfg_mmt.raw["task_revision"] = source_contract.revision
    return {
        **copy.deepcopy(adopted),
        "resolved_task_definition": resolved_task_definition,
        "resolved_task_reference": resolved_task_reference,
        "source_task_definition_ref_status": source_task_ref_status,
        "contract_schema": source_contract.schema,
        "source_snapshot_path": str(snapshot_path),
        "source_artifact_path": str(artifact_path),
        "source_inverse_pilot": (
            isinstance(source_snapshot.get("runtime"), Mapping)
            and source_snapshot["runtime"].get("inverse_pilot") is True
        ),
        "source_explicit_shots_test": copy.deepcopy(
            source_snapshot.get("data", {}).get("explicit_shots_test")
            if isinstance(source_snapshot.get("data"), Mapping)
            else None
        ),
    }


__all__ = [
    "INVERSE_CONTRACT_FIELDS",
    "InverseEvalContractError",
    "adopt_and_validate_inverse_eval_contract",
]
