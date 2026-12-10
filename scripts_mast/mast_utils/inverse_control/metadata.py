"""
Compile inverse semantics into role-scoped metadata for supervised MMT.

V1 bridge between physical binding slots and the existing supervised MMT registry. Fetch pairs
describe actual raw signals; role-scoped metadata describes separate semantic uses (history, goal,
known or generated control). The target horizon is represented at output-window granularity while
context remains chunk-level.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from .schema import HISTORY_SLOTS, InverseTaskContract


def policy_signal_pairs(
    contract: InverseTaskContract,
    policy_name: str,
) -> tuple[tuple[str, str], ...]:
    """
    Return the deduplicated physical arrays needed by one policy.

    History is always made available to the adapter. Only enabled goals and
    generated/known future controls are fetched; disabled goal-catalog entries
    remain represented by padded semantic bindings and therefore need no I/O.

    Deduplicate by physical (source, name) rather than semantic binding ID, since one raw signal
    may serve both historical and future roles. Disabled goals and omitted controls do not create
    additional fetch requirements.
    """

    policy = contract.policy(policy_name)
    selected: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    future_control_groups = set(policy.generated_control_groups).union(policy.known_control_groups)
    for binding in contract.bindings:
        include = binding.slot in HISTORY_SLOTS
        include = include or (binding.slot == "goal" and binding.group in policy.enabled_goal_groups)
        include = include or (binding.slot == "control_target" and binding.group in future_control_groups)
        pair = (binding.signal.source, binding.signal.name)
        if include and pair not in seen:
            selected.append(pair)
            seen.add(pair)
    return tuple(selected)


def build_policy_fetch_task_definition(
    *,
    cfg_task: Mapping[str, Any],
    contract: InverseTaskContract,
    policy_name: str,
) -> dict[str, Any]:
    """Return a fetch-only task copy containing just policy-active arrays."""

    out = copy.deepcopy(dict(cfg_task))
    pairs = [list(pair) for pair in policy_signal_pairs(contract, policy_name)]
    out["sources_and_signals"] = {
        "input_name": pairs,
        "actuator_name": [],
        "output_name": [],
    }
    out["data_fetch"] = {"signals": copy.deepcopy(pairs)}
    return out


def _binding_role(contract: InverseTaskContract, policy_name: str, binding_id: str) -> str | None:
    policy = contract.policy(policy_name)
    binding = contract.binding(binding_id)
    if binding.slot == "state_history":
        return "input"
    if binding.slot == "control_history":
        return "actuator"
    if binding.slot == "goal" and binding.group in policy.enabled_goal_groups:
        return "actuator"
    if binding.slot == "control_target":
        if binding.group in policy.generated_control_groups:
            return "output"
        if binding.group in policy.known_control_groups:
            return "actuator"
    return None


def build_inverse_task_metadata(
    *,
    contract: InverseTaskContract,
    policy_name: str,
    signals_metadata: Mapping[str, Any],
    candidate_stride_s: float,
) -> dict[str, Any]:
    """
    Return a deep-copied MMT metadata view plus semantic binding metadata.

    The returned ``input``/``actuator``/``output`` mappings are a model adapter
    view only.  ``signal_catalog`` retains metadata for every physical binding
    so optional goals can be padded and masked without mutating the benchmark's
    shared stats dictionary.

    For each active binding, copy canonical source metadata into the selected model role, attach
    binding-local interval and identity information, and resolve output shape from the future
    horizon. Return metadata and semantic binding information without mutating source definitions
    or conflating the physical fetch inventory with the output inventory.
    """

    # Translate semantic groups into the model-facing role catalog for this specific policy.
    policy = contract.policy(policy_name)
    if float(candidate_stride_s) <= 0:
        raise ValueError("candidate_stride_s must be positive.")
    out: dict[str, Any] = {
        "stride_in_secs": float(candidate_stride_s),
        "input": {},
        "actuator": {},
        "output": {},
        "signal_catalog": {},
        "inverse_control": {
            "schema": contract.schema,
            "task_id": contract.task_id,
            "task_revision": contract.revision,
            "policy_name": policy.name,
            "bindings": {},
        },
    }

    # Use the binding's interval to distinguish its target horizon from chunk-level condition metadata.
    for binding in contract.bindings:
        name = binding.signal.canonical_name
        source_meta = signals_metadata.get(name)
        if not isinstance(source_meta, Mapping):
            raise KeyError(f"Inverse task signal {name!r} is missing from benchmark signal metadata.")
        catalog_meta = copy.deepcopy(dict(source_meta))
        out["signal_catalog"].setdefault(name, catalog_meta)

        role = _binding_role(contract, policy_name, binding.binding_id)
        interval = contract.interval_for(binding)
        binding_record = {
            "slot": binding.slot,
            "group": binding.group,
            "signal": name,
            "role": role,
            "relative_start_s": interval.start_s,
            "relative_end_s": interval.end_s,
        }
        out["inverse_control"]["bindings"][binding.binding_id] = binding_record
        if role is None:
            continue

        meta = copy.deepcopy(dict(source_meta))
        dt = float(meta["dt"])
        meta.update(
            {
                "length_in_seconds": interval.duration_s,
                "length_in_time_stamps": int(round(interval.duration_s / dt)),
                "stride_in_time_stamps": int(round(float(candidate_stride_s) / dt)),
                "inverse_binding_ids": [],
            }
        )
        previous = out[role].get(name)
        if previous is None:
            out[role][name] = meta
            previous = meta
        previous["inverse_binding_ids"].append(binding.binding_id)
        # Output SignalSpec shape is window-level and must reflect the target
        # horizon.  Context shapes are chunk-level and use only dt/values_shape.
        if role == "output":
            previous["length_in_seconds"] = interval.duration_s
            previous["length_in_time_stamps"] = int(round(interval.duration_s / dt))

    if not out["input"]:
        raise ValueError("A supervised inverse adapter requires at least one state-history input.")
    if not out["output"]:
        raise ValueError("A supervised inverse adapter requires at least one generated control target.")
    return out


def inverse_signals_by_role(dict_metadata: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Infer MMT modalities from an inverse role-scoped metadata view."""

    from mmt.data import infer_modality

    result: dict[str, dict[str, str]] = {}
    for role in ("input", "actuator", "output"):
        role_meta = dict_metadata.get(role)
        if not isinstance(role_meta, Mapping):
            raise TypeError(f"Inverse metadata role {role!r} must be a mapping.")
        result[role] = {
            str(name): infer_modality(tuple(meta.get("values_shape", ())))
            for name, meta in role_meta.items()
            if isinstance(meta, Mapping)
        }
    return result


__all__ = [
    "build_inverse_task_metadata",
    "build_policy_fetch_task_definition",
    "inverse_signals_by_role",
    "policy_signal_pairs",
]
