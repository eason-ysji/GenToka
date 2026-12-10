"""
Fail-closed experiment contract for inverse-control goal variants.

Experiment-level authority for the goal input perturbation, separate from the physical task and
resolved control policy. The identity variant preserves receiver goals; the shuffled variant has
its own versioned algorithm and seed so donor selection can be reproduced and encoded cache
identity changes accordingly.
"""

from __future__ import annotations

import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from .schema import InverseTaskContract


GOAL_VARIANT_SCHEMA = "gentoka.inverse_control.goal_variant/v1"
REAL_GOAL_ALGORITHM = "identity_v1"
SHUFFLED_GOAL_ALGORITHM = "cross_shot_cyclic_v1"

GoalVariantKind = Literal["real", "deterministic_shuffled"]


@dataclass(frozen=True)
class GoalVariantSpec:
    """Canonical goal-variant definition saved in caches and run artifacts."""

    kind: GoalVariantKind
    algorithm: str
    seed: int | None = None
    schema: str = GOAL_VARIANT_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "kind": self.kind,
            "algorithm": self.algorithm,
            "seed": self.seed,
        }


def parse_goal_variant(value: Mapping[str, Any] | GoalVariantSpec | None) -> GoalVariantSpec:
    """
    Normalize an explicit variant mapping; missing or ambiguous input is rejected.

    Validate the mapping's declared kind, algorithm and seed combination; missing values are not
    guessed. Return canonical immutable metadata suitable for cache keys and run artifacts.
    """

    if isinstance(value, GoalVariantSpec):
        value = value.to_dict()
    if not isinstance(value, Mapping):
        raise TypeError(
            "inverse_control.goal_variant must be an explicit mapping such as "
            "{'kind': 'real'} or {'kind': 'deterministic_shuffled', 'seed': 42}."
        )
    unknown = sorted(set(value).difference({"schema", "kind", "algorithm", "seed"}))
    if unknown:
        raise ValueError(f"inverse_control.goal_variant contains unknown fields: {unknown!r}.")
    schema = value.get("schema", GOAL_VARIANT_SCHEMA)
    if schema != GOAL_VARIANT_SCHEMA:
        raise ValueError(
            f"Unsupported goal-variant schema {schema!r}; expected {GOAL_VARIANT_SCHEMA!r}."
        )
    kind = value.get("kind")
    if kind not in {"real", "deterministic_shuffled"}:
        raise ValueError(
            "inverse_control.goal_variant.kind must be exactly 'real' or "
            f"'deterministic_shuffled', got {kind!r}."
        )
    # Bind each variant kind to one algorithm version so caches and experiments describe the same perturbation.
    expected_algorithm = REAL_GOAL_ALGORITHM if kind == "real" else SHUFFLED_GOAL_ALGORITHM
    algorithm = value.get("algorithm", expected_algorithm)
    if algorithm != expected_algorithm:
        raise ValueError(
            f"goal variant kind={kind!r} requires algorithm={expected_algorithm!r}, got {algorithm!r}."
        )

    # The identity baseline has no random seed; only the shuffled variant owns one.
    raw_seed = value.get("seed")
    if kind == "real":
        if raw_seed is not None:
            raise ValueError("The real goal variant must not define a seed.")
        seed = None
    else:
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, numbers.Integral):
            raise TypeError("The deterministic_shuffled goal variant requires an explicit integer seed.")
        seed = int(raw_seed)
        if seed < 0 or seed > (2**63 - 1):
            raise ValueError("goal_variant.seed must be in [0, 2**63 - 1].")

    return GoalVariantSpec(
        kind=kind,  # type: ignore[arg-type]
        algorithm=str(algorithm),
        seed=seed,
    )


def validate_goal_variant_for_policy(
    *,
    variant: GoalVariantSpec,
    contract: InverseTaskContract,
    policy_name: str,
) -> None:
    """
    Reject shuffled variants that have no enabled future-goal condition.

    A shuffled-goal experiment only makes sense for policies with actual enabled goal conditions.
    Check the slot-scoped policy before constructing a dataset so a no-op shuffle is never
    mislabeled as an ablation.
    """

    policy = contract.policy(policy_name)
    if variant.kind != "deterministic_shuffled":
        return
    enabled = tuple(
        binding
        for binding in contract.bindings_for_slot("goal")
        if binding.group in policy.enabled_goal_groups
    )
    if not enabled:
        raise ValueError(
            f"Goal variant deterministic_shuffled is undefined for policy {policy_name!r}: "
            "the policy has no enabled future-goal bindings."
        )


__all__ = [
    "GOAL_VARIANT_SCHEMA",
    "GoalVariantSpec",
    "REAL_GOAL_ALGORITHM",
    "SHUFFLED_GOAL_ALGORITHM",
    "parse_goal_variant",
    "validate_goal_variant_for_policy",
]
