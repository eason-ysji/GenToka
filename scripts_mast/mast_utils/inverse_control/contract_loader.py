"""
Strict schema dispatcher for versioned inverse-control task definitions.

Entry point for tasks with explicit versioned inverse semantics. V1, v2 authoring, and v2
normalized representations are distinct schema IDs; old runs remain replayable without treating v2
data as v1 YAML. The return value is one validated physical contract, independent of model
configuration.
"""

from __future__ import annotations

from collections.abc import Mapping

from .schema import INVERSE_CONTROL_SCHEMA, InverseTaskContract, contract_from_task_definition
from .schema_v2 import (
    AUTHORING_SCHEMA_V2,
    NORMALIZED_SCHEMA_V2,
    InverseTaskContractV2,
    contract_v2_from_task_definition,
    load_normalized_contract_v2,
)


InverseTaskContractAny = InverseTaskContract | InverseTaskContractV2


def contract_from_versioned_task_definition(
    value: Mapping[str, object],
    *,
    expected_revision: str | None = None,
) -> InverseTaskContractAny:
    """
    Compile v1 or v2 without fallback or unknown-schema guessing.

    The historical v1 reader remains unchanged.  Authoring v2 is compiled to
    its normalized form, while an already-normalized v2 payload is accepted
    only as the direct ``inverse_control`` mapping.  Unknown schema IDs fail
    closed so adding a future schema cannot silently enter a legacy parser.

    Use the declared task type and nested schema discriminator to select the appropriate validator.
    Authoring v2 is compiled; normalized v2 is loaded directly and checked against the enclosing
    task identity. Unsupported or mismatched schemas fail before data or model construction.
    """

    if not isinstance(value, Mapping):
        raise TypeError("Task definition must be a mapping.")
    inverse = value.get("inverse_control")
    if not isinstance(inverse, Mapping):
        raise KeyError("Task definition is missing an inverse_control mapping.")
    # Dispatch on the declared schema, not on field names shared by the two generations.
    schema = inverse.get("schema")
    if schema == INVERSE_CONTROL_SCHEMA:
        contract: InverseTaskContractAny = contract_from_task_definition(value)
    elif schema == AUTHORING_SCHEMA_V2:
        contract = contract_v2_from_task_definition(value)
    elif schema == NORMALIZED_SCHEMA_V2:
        contract = load_normalized_contract_v2(inverse)
        # A normalized payload already has a task identity; verify the enclosing YAML agrees.
        task_name = value.get("task_name")
        task_type = value.get("task_type")
        if task_name != contract.task_id:
            raise ValueError(
                f"Outer task_name={task_name!r} disagrees with normalized task.id={contract.task_id!r}."
            )
        if task_type != "inverse_control":
            raise ValueError("Normalized inverse task requires task_type='inverse_control'.")
    else:
        raise ValueError(
            f"Unsupported inverse-control schema {schema!r}; expected one of "
            f"{(INVERSE_CONTROL_SCHEMA, AUTHORING_SCHEMA_V2, NORMALIZED_SCHEMA_V2)!r}."
        )
    if expected_revision is not None and contract.revision != expected_revision:
        raise ValueError(
            f"Inverse task revision {contract.revision!r} does not match expected {expected_revision!r}."
        )
    return contract


__all__ = ["InverseTaskContractAny", "contract_from_versioned_task_definition"]
