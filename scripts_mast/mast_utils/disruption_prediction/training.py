"""
Fail-closed runtime injection for Task 6 training objectives.

Bridge the versioned Task 6 objective into the generic supervised loss configuration. The optional
relative sample-weight map is keyed by the exact derived output; tasks without that policy leave
the generic objective unchanged. This module supplies configuration only, not the loss reduction
implementation.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .contract import OUTPUT_CANONICAL_NAME, contract_from_task_definition


TARGET_WEIGHT_KIND = "linear_target"
TARGET_WEIGHT_NORMALIZATION = "sum_weights"


def expected_disruption_target_weights(
    cfg_task: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Resolve the exact runtime loss mapping declared by a Task 6 contract."""

    contract = contract_from_task_definition(cfg_task)
    # An absent revision-specific weighting policy leaves the generic MSE objective unchanged.
    policy = contract.training_loss_policy
    if policy is None:
        return {}
    return {
        OUTPUT_CANONICAL_NAME: {
            "kind": TARGET_WEIGHT_KIND,
            "alpha": policy.alpha,
            "normalization": TARGET_WEIGHT_NORMALIZATION,
        }
    }


def _loss_config(cfg_mmt: Any) -> dict[str, Any]:
    raw = getattr(cfg_mmt, "raw", None)
    if not isinstance(raw, dict):
        raise TypeError("Task 6 runtime objective requires cfg_mmt.raw to be a dictionary.")
    train = raw.setdefault("train", {})
    if not isinstance(train, dict):
        raise TypeError("Task 6 runtime train config must be a dictionary.")
    loss = train.setdefault("loss", {})
    if not isinstance(loss, dict):
        raise TypeError("Task 6 runtime train.loss config must be a dictionary.")
    return loss


def apply_disruption_training_objective(
    cfg_mmt: Any,
    cfg_task: Mapping[str, Any],
) -> dict[str, dict[str, Any]] | None:
    """
    Inject the contract-owned target weights into a fresh Task 6 run.

    For a new Task 6 run, write the contract-defined mapping under train.loss.target_weights,
    rejecting conflicting preexisting overrides. Non-Task-6 configurations are untouched.
    """

    if cfg_task.get("task_type") != "disruption_prediction":
        return None
    expected = expected_disruption_target_weights(cfg_task)
    # Reject caller overrides that would silently change the revision's training objective.
    loss = _loss_config(cfg_mmt)
    existing = loss.get("target_weights")
    if existing not in (None, {}) and existing != expected:
        raise ValueError(
            "Task 6 train.loss.target_weights conflicts with the versioned task contract."
        )
    loss["target_weights"] = expected
    return expected


def validate_disruption_training_objective(
    cfg_mmt: Any,
    cfg_task: Mapping[str, Any],
) -> dict[str, dict[str, Any]] | None:
    """
    Require an immutable resumed Task 6 run to retain its exact objective.

    For a resumed Task 6 run, require the persisted runtime mapping to equal the same expected
    target weights exactly rather than injecting a new objective.
    """

    if cfg_task.get("task_type") != "disruption_prediction":
        return None
    expected = expected_disruption_target_weights(cfg_task)
    # Resume checks the saved weighting map instead of re-injecting it into the run.
    actual = _loss_config(cfg_mmt).get("target_weights")
    if actual != expected:
        raise ValueError(
            "Task 6 resume train.loss.target_weights disagrees with the "
            "versioned task contract."
        )
    return expected


__all__ = [
    "TARGET_WEIGHT_KIND",
    "TARGET_WEIGHT_NORMALIZATION",
    "apply_disruption_training_objective",
    "expected_disruption_target_weights",
    "validate_disruption_training_objective",
]
