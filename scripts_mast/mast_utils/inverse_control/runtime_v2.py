"""Model-independent runtime helpers for strict Task 5 v2 experiments.

The physical inverse-task contract is shared by supervised and diffusion
models.  These helpers keep the diffusion entrypoints fail-closed without
introducing any model or optimizer policy into the task definition.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable

from .contract_loader import contract_from_versioned_task_definition
from .metadata_v2 import policy_signal_pairs_v2
from .schema_v2 import InverseTaskContractV2


def optional_nonempty_string(value: Any, *, field: str) -> str | None:
    """Normalize an optional semantic identifier and reject silent blanks."""

    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string when provided, got {type(value).__name__}.")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field} must be a non-empty string when provided.")
    return normalized


def resolve_v2_task_revision(cfg_mmt: Any, requested: str | None, *, resume: bool = False) -> str | None:
    """
    Resolve a versioned task definition before any data/model construction.

    Resolve the requested or persisted revision before task construction. Resume must agree with
    the frozen revision rather than reinterpret a current default.
    """

    configured = optional_nonempty_string(
        cfg_mmt.raw.get("task_revision"),
        field="task_revision config",
    )
    requested = optional_nonempty_string(requested, field="--task-revision")
    if resume and requested is not None and requested != configured:
        raise ValueError("Resume --task-revision does not match the immutable run snapshot.")
    resolved = configured if resume or requested is None else requested
    if resolved is not None:
        cfg_mmt.raw["task_revision"] = resolved
    return resolved


def apply_v2_inverse_axes(
    cfg_mmt: Any,
    cfg_task: Mapping[str, Any],
    *,
    policy_id: str | None,
    goal_variant: str | None,
    resume: bool = False,
) -> bool:
    """
    Resolve the opaque v2 policy selector and aligned-real goal variant.

    Returns ``True`` for an inverse-control task and ``False`` otherwise.
    Legacy v1 contracts are deliberately rejected here: the current Task 5
    definitions are strict v2 and silently adapting a legacy contract would
    make the model comparison ambiguous.

    Read a v2 task's opaque policy ID and explicit goal variant from the applicable CLI/runtime
    configuration; resolve them against the normalized contract and update the config only after
    validation. Do not infer goal/control axes from policy-ID spelling or dispatch old v1 contracts
    through v2 semantics.
    """

    is_inverse = (
        cfg_task.get("task_type") == "inverse_control"
        or cfg_task.get("inverse_control") is not None
    )
    # Parse v2 CLI axes explicitly, without passing opaque IDs through the legacy goal/target axis parser.
    requested_policy = optional_nonempty_string(policy_id, field="--policy-id")
    requested_variant = optional_nonempty_string(goal_variant, field="--goal-variant")
    if not is_inverse:
        if requested_policy is not None or requested_variant is not None:
            raise ValueError("Inverse policy/variant flags require an inverse-control task.")
        return False

    revision = optional_nonempty_string(
        cfg_mmt.raw.get("task_revision"),
        field="task_revision config",
    )
    if revision is None:
        raise ValueError("Task 5 v2 requires an explicit task_revision.")
    contract = contract_from_versioned_task_definition(
        cfg_task,
        expected_revision=revision,
    )
    if not isinstance(contract, InverseTaskContractV2):
        raise TypeError("Diffusion Task 5 experiments require a strict inverse-control v2 contract.")

    inverse_cfg = cfg_mmt.raw.setdefault("inverse_control", {})
    if not isinstance(inverse_cfg, dict):
        raise TypeError("Top-level inverse_control config must be a mutable mapping.")
    configured_policy = optional_nonempty_string(
        inverse_cfg.get("policy_id"),
        field="inverse_control.policy_id",
    )
    if resume and requested_policy is not None and requested_policy != configured_policy:
        raise ValueError("Resume --policy-id does not match the immutable run snapshot.")
    resolved_policy = configured_policy if resume or requested_policy is None else requested_policy
    if resolved_policy is None:
        raise ValueError("Task 5 v2 requires inverse_control.policy_id or --policy-id.")
    # Resolve the policy against this precise contract before updating the configuration.
    contract.policy(resolved_policy)

    saved_variant = inverse_cfg.get("goal_variant")
    if isinstance(saved_variant, Mapping):
        saved_variant = saved_variant.get("kind")
    resolved_variant = requested_variant or (
        None if saved_variant is None else str(saved_variant).strip().lower()
    ) or "real"
    if resolved_variant.lower() != "real":
        raise ValueError("Task 5 v2 supports only aligned real goals.")
    inverse_cfg["policy_id"] = resolved_policy
    return True


def build_v2_inverse_smoke_shot_filter(
    cfg_mmt: Any,
    cfg_task: Mapping[str, Any],
) -> Callable[[int], bool] | None:
    """
    Return a cheap structural eligibility filter for Task 5 smoke runs.

    Build a cheap structural eligibility predicate from the policy's effective raw fetch inventory
    and the configured local data authority. This predicate is a smoke test prerequisite, not a
    substitute for per-window observed masks and materialization checks.
    """

    is_inverse = (
        cfg_task.get("task_type") == "inverse_control"
        or cfg_task.get("inverse_control") is not None
    )
    if not is_inverse:
        return None
    revision = optional_nonempty_string(
        cfg_mmt.raw.get("task_revision"),
        field="task_revision config",
    )
    contract = contract_from_versioned_task_definition(
        cfg_task,
        expected_revision=revision,
    )
    if not isinstance(contract, InverseTaskContractV2):
        raise TypeError("Task 5 smoke selection requires a strict v2 contract.")
    inverse_cfg = cfg_mmt.raw.get("inverse_control")
    if not isinstance(inverse_cfg, Mapping):
        raise TypeError("Task 5 smoke selection requires inverse_control config.")
    policy_id = optional_nonempty_string(
        inverse_cfg.get("policy_id"),
        field="inverse_control.policy_id",
    )
    if policy_id is None:
        raise ValueError("Task 5 smoke selection requires inverse_control.policy_id.")
    # Smoke eligibility uses the same selected raw signal pairs as the v2 policy.
    selected = policy_signal_pairs_v2(contract, policy_id)

    override = os.environ.get("GENTOKA_LOCAL_ZARR_PATH", "").strip()
    local_raw = override or str(cfg_mmt.data.get("local_path") or "").strip()
    local_root = Path(local_raw).expanduser() if local_raw else Path("/__missing_gentoka_zarr__")
    if not local_root.is_dir():
        return None

    def _eligible(shot_id: int) -> bool:
        shot_root = local_root / f"{int(shot_id)}.zarr"
        arrays_present = all(
            (shot_root / source / signal / ".zarray").is_file()
            or (shot_root / source / signal / "zarr.json").is_file()
            for source, signal in selected
        )
        if not arrays_present:
            return False
        from mast_utils.local_signal_registry import local_registered_axes_match_zarr

        return local_registered_axes_match_zarr(shot_root, selected)

    return _eligible


__all__ = [
    "apply_v2_inverse_axes",
    "build_v2_inverse_smoke_shot_filter",
    "optional_nonempty_string",
    "resolve_v2_task_revision",
]
