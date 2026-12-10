"""
Cohort-selection policy validation for inverse-control experiments.

A runtime policy and a receiver cohort selection policy serve different purposes. Sharing a
stricter receiver population lets ablations change which goals/actions are modeled without changing
which physical windows enter the comparison.
"""

from __future__ import annotations

from typing import Literal

from .schema import InverseTaskContract, PolicySpec


def _future_required(policy: PolicySpec, *, mode: Literal["train", "inference"]) -> set[str]:
    required = set(policy.known_control_groups)
    if mode == "train":
        required.update(policy.required_control_groups)
    return required


def resolve_selection_policy_name(
    *,
    contract: InverseTaskContract,
    resolved_policy_name: str,
    selection_policy_name: str | None,
    mode: Literal["train", "inference"] = "train",
) -> str:
    """
    Resolve and validate the policy that fixes the receiver-window cohort.

    The selection policy may be stricter than the model's resolved policy, but
    never looser.  This guarantees that every selected example can be resolved
    under the model policy without policy-dependent window dropping.

    Resolve explicit or default selection policy and prove that its required future groups and
    observation-fraction constraints are at least as strong as the runtime policy for the given
    mode. Return the canonical policy name only after these checks.
    """

    if mode not in ("train", "inference"):
        raise ValueError(f"mode must be 'train' or 'inference', got {mode!r}.")
    resolved_name = str(resolved_policy_name).strip()
    if not resolved_name:
        raise ValueError("resolved inverse policy name must be non-empty.")
    resolved = contract.policy(resolved_name)
    if selection_policy_name is None:
        selected_name = resolved.name
    elif not isinstance(selection_policy_name, str) or not selection_policy_name.strip():
        raise ValueError("inverse_control.selection_policy must be a non-empty policy name when provided.")
    else:
        selected_name = selection_policy_name.strip()
    selected = contract.policy(selected_name)

    # A shared selection cohort must satisfy at least the requirements of the runtime policy.
    coverage_checks = {
        "enabled_goal_groups": (
            set(selected.enabled_goal_groups),
            set(resolved.enabled_goal_groups),
        ),
        "required_goal_groups": (
            set(selected.required_goal_groups),
            set(resolved.required_goal_groups),
        ),
        "future_control_groups": (
            set(selected.generated_control_groups).union(selected.known_control_groups),
            set(resolved.generated_control_groups).union(resolved.known_control_groups),
        ),
        "required_future_control_groups": (
            _future_required(selected, mode=mode),
            _future_required(resolved, mode=mode),
        ),
        "required_context_groups": (
            set(selected.required_context_groups),
            set(resolved.required_context_groups),
        ),
    }
    deficits = {
        field: sorted(required.difference(available))
        for field, (available, required) in coverage_checks.items()
        if not required.issubset(available)
    }
    # Apply the same superset rule to the minimum observed fraction.
    if selected.min_observed_fraction + 1e-12 < resolved.min_observed_fraction:
        deficits["min_observed_fraction"] = [
            f"selection={selected.min_observed_fraction}",
            f"resolved={resolved.min_observed_fraction}",
        ]
    if deficits:
        raise ValueError(
            f"selection_policy {selected.name!r} is looser than resolved_policy {resolved.name!r}; "
            f"uncovered requirements={deficits!r}."
        )
    return selected.name


__all__ = ["resolve_selection_policy_name"]
