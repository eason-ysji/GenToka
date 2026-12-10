"""
Policy-aware structural shot selection for inverse-control smoke runs.

Construct a structural eligibility callback for a few inverse-control shots before full data
loading. Required raw arrays are derived from the contract policy, and local Zarr metadata checks
respect the effective configured path. Runtime semantic window availability remains the
responsibility of the dataset.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable

from .contract_loader import contract_from_versioned_task_definition
from .metadata_v2 import policy_signal_pairs_v2
from .schema import InverseTaskContract
from .schema_v2 import InverseTaskContractV2


def build_inverse_smoke_shot_filter(
    cfg_mmt: Any,
    cfg_task: Mapping[str, Any],
    *,
    policy_name: str | None = None,
    policy_id: str | None = None,
) -> Callable[[int], bool] | None:
    """
    Resolve the effective local data root and the raw signal pairs required by the active policy.
    Return a predicate over shot IDs that checks registered array metadata in either Zarr format
    when local data are available. Structural presence is not a guarantee of finite values or
    acceptable window masks.
    """
    inverse_cfg = cfg_mmt.raw.get("inverse_control")
    if not isinstance(inverse_cfg, Mapping):
        return None
    contract = contract_from_versioned_task_definition(cfg_task)
    if isinstance(contract, InverseTaskContractV2):
        resolved_policy_id = str(policy_id or inverse_cfg.get("policy_id", "")).strip()
        if not resolved_policy_id:
            raise ValueError("Task 5 v2 smoke selection requires inverse_control.policy_id.")
        contract.policy(resolved_policy_id)
        selected = list(policy_signal_pairs_v2(contract, resolved_policy_id))
    elif isinstance(contract, InverseTaskContract):
        resolved_policy_name = policy_name or (
            f"{inverse_cfg.get('goal_policy', '')}/{inverse_cfg.get('target_policy', '')}"
        )
        policy = contract.policy(resolved_policy_name)
        target_groups = set(policy.generated_control_groups).union(policy.known_control_groups)
        slot_priority = {"control_target": 0, "goal": 1, "control_history": 2, "state_history": 3}
        ordered_bindings = sorted(
            contract.bindings,
            key=lambda binding: (
                slot_priority[binding.slot],
                0 if binding.signal.name == "power_nbi" else 1,
                binding.signal.canonical_name,
            ),
        )
        selected = []
        seen: set[tuple[str, str]] = set()
        for binding in ordered_bindings:
            include = binding.slot in ("state_history", "control_history")
            include = include or (binding.slot == "goal" and binding.group in policy.enabled_goal_groups)
            include = include or (binding.slot == "control_target" and binding.group in target_groups)
            pair = (binding.signal.source, binding.signal.name)
            if include and pair not in seen:
                selected.append(pair)
                seen.add(pair)
    else:  # pragma: no cover - the closed dispatcher makes this defensive only.
        raise TypeError(f"Unsupported inverse smoke contract type: {type(contract).__name__}.")

    # Respect the local data override used by the actual reader, if configured.
    override = os.environ.get("GENTOKA_LOCAL_ZARR_PATH", "").strip()
    local_raw = override or str(cfg_mmt.data.get("local_path") or "").strip()
    local_root = Path(local_raw).expanduser() if local_raw else Path("/__missing_gentoka_zarr__")
    if not local_root.is_dir():
        return None

    def _eligible(shot_id: int) -> bool:
        shot_root = local_root / f"{int(shot_id)}.zarr"
        # Accept both Zarr array metadata formats; registered component axes are checked after existence.
        arrays_present = all(
            (shot_root / source / signal / ".zarray").is_file()
            or (shot_root / source / signal / "zarr.json").is_file()
            for source, signal in selected
        )
        if not arrays_present:
            return False
        from ..local_signal_registry import local_registered_axes_match_zarr

        return local_registered_axes_match_zarr(shot_root, selected)

    return _eligible


__all__ = ["build_inverse_smoke_shot_filter"]
