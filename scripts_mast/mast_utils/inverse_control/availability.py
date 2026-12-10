"""
Policy resolution and required/optional availability for inverse tasks.

Separate policy-independent semantic samples from model-visible conditions and future action
labels. A policy is applied only after a window contains the full candidate bindings, so differing
goal/control policies may share the same underlying sampled arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .schema import HISTORY_SLOTS, InverseTaskContract, PolicySpec
from .windowing import InverseControlExample, WindowedSignal


@dataclass(frozen=True)
class BindingPolicyMasks:
    """
    Resolved model-independent masks for one semantic binding.

    All mask arrays follow the corresponding WindowedSignal value shape (time last). The condition
    and supervision masks describe usable data for the model; the generation mask describes
    requested future outputs independently of whether ground truth is observed.
    """

    condition_mask: np.ndarray
    supervision_mask: np.ndarray
    generation_mask: np.ndarray

    def __post_init__(self) -> None:
        if not (
            self.condition_mask.shape == self.supervision_mask.shape == self.generation_mask.shape
        ):
            raise ValueError("condition/supervision/generation masks must have the same shape.")
        if np.any(self.condition_mask & self.generation_mask):
            raise ValueError("A future-control element cannot be both conditioned and generated.")
        if np.any(self.supervision_mask & ~self.generation_mask):
            raise ValueError("supervision_mask must be a subset of generation_mask for a resolved training policy.")


@dataclass(frozen=True)
class PolicyResolution:
    """Availability decision and masks for a policy-specific view."""

    policy_name: str
    mode: Literal["train", "inference"]
    accepted: bool
    masks: dict[str, BindingPolicyMasks]
    missing_required_bindings: tuple[str, ...]
    failed_requirements: tuple[str, ...]

    def require_accepted(self) -> "PolicyResolution":
        if not self.accepted:
            raise ValueError(
                f"Inverse-control example does not satisfy policy {self.policy_name!r}; "
                f"missing={self.missing_required_bindings!r}."
            )
        return self


def _binding_available(window: WindowedSignal, *, minimum_fraction: float) -> bool:
    return window.observed_fraction + 1e-12 >= minimum_fraction


def _empty_masks(window: WindowedSignal) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shape = window.observed_mask.shape
    return (
        np.zeros(shape, dtype=bool),
        np.zeros(shape, dtype=bool),
        np.zeros(shape, dtype=bool),
    )


def resolve_policy(
    *,
    contract: InverseTaskContract,
    example: InverseControlExample,
    policy_name: str,
    mode: Literal["train", "inference"] = "train",
) -> PolicyResolution:
    """
    Resolve one contract policy against an example's observed values.

    Policy selectors are slot-scoped.  Historical values are always potential
    context, enabled goals are context, generated controls are labels/requests,
    and known future controls are context.  Unselected controls are ignored.

    Resolve condition, supervision and generation element masks, then enforce required per-binding
    and minimum-availability rules. Train and inference differ in whether an action target needs
    observed truth. Return an accepted/rejected decision and all binding-local masks rather than
    deleting missing array positions.
    """

    if mode not in ("train", "inference"):
        raise ValueError(f"mode must be 'train' or 'inference', got {mode!r}.")
    policy = contract.policy(policy_name)
    masks: dict[str, BindingPolicyMasks] = {}
    missing: list[str] = []

    # Construct condition and supervision only from observed elements. Generation is the
    # requested output layout, so it must not be reduced merely because an observed target is
    # missing.
    # Start from all-false masks, then assign each binding a role under the selected policy.
    for binding in contract.bindings:
        window = example.binding(binding.binding_id)
        condition, supervision, generation = _empty_masks(window)
        is_available = _binding_available(window, minimum_fraction=policy.min_observed_fraction)

        if binding.slot in HISTORY_SLOTS:
            condition = window.observed_mask.copy()
            if binding.group in policy.required_context_groups and not is_available:
                missing.append(binding.binding_id)

        elif binding.slot == "goal":
            if binding.group in policy.enabled_goal_groups:
                condition = window.observed_mask.copy()
            if binding.group in policy.required_goal_groups and not is_available:
                missing.append(binding.binding_id)

        elif binding.slot == "control_target":
            if binding.group in policy.generated_control_groups:
                # Request the entire generated window even when only some elements have recorded training truth.
                generation = np.ones(window.observed_mask.shape, dtype=bool)
                if mode == "train":
                    supervision = window.observed_mask.copy()
                if (
                    mode == "train"
                    and binding.group in policy.required_control_groups
                    and not is_available
                ):
                    missing.append(binding.binding_id)
            elif binding.group in policy.known_control_groups:
                condition = window.observed_mask.copy()
                if not is_available:
                    missing.append(binding.binding_id)

        masks[binding.binding_id] = BindingPolicyMasks(
            condition_mask=condition,
            supervision_mask=supervision,
            generation_mask=generation,
        )

    # Apply aggregate availability gates in addition to the per-binding requiredness checks.
    failed_requirements: list[str] = []
    for requirement in contract.availability_requirements:
        candidates = [
            example.binding(binding.binding_id)
            for binding in contract.bindings
            if binding.slot == requirement.slot and binding.group in requirement.groups
        ]
        available = [
            window
            for window in candidates
            if _binding_available(window, minimum_fraction=requirement.min_observed_fraction)
        ]
        requirement_met = len(available) == len(candidates)
        if requirement.mode == "min_count":
            requirement_met = len(available) >= int(requirement.min_count or 0)
        if not requirement_met:
            failed_requirements.append(requirement.requirement_id)
            available_ids = {window.binding_id for window in available}
            missing.extend(window.binding_id for window in candidates if window.binding_id not in available_ids)

    return PolicyResolution(
        policy_name=policy.name,
        mode=mode,
        accepted=not missing,
        masks=masks,
        missing_required_bindings=tuple(sorted(set(missing))),
        failed_requirements=tuple(sorted(failed_requirements)),
    )
