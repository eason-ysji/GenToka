"""
Auditable run artifacts for inverse-control contracts and warm-starts.

Persist the two levels of inverse semantics needed for replay: normalized physical task/policy and
model-facing adapter contract. Warm-start records additionally pin transfer decisions, source
hashes and loaded model state. The run snapshot and independent artifact provide redundant evidence
for later evaluation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import torch

from .cache_contract import task_contract_hash
from .goal_variant import parse_goal_variant, validate_goal_variant_for_policy
from .contract_loader import contract_from_versioned_task_definition
from .schema import InverseTaskContract
from .schema_v2 import InverseTaskContractV2
from .selection import resolve_selection_policy_name
from .supervised_adapter import SUPERVISED_ADAPTER_SCHEMA


TASK_DEFINITION_REF_FIELD = "task_definition_ref"


def _json_write(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _model_state_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode("utf-8"))
        if not isinstance(value, torch.Tensor):
            digest.update(repr(value).encode("utf-8"))
            continue
        tensor = value.detach().cpu().contiguous()
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def build_inverse_adapter_contract(cfg_mmt: Any) -> dict[str, Any]:
    """
    Return the supervised-adapter contract implied by the runtime config.

    Derive the adapter identity and representation-related settings from the actual runtime
    configuration. This is a second compatibility authority, separate from the physical inverse-
    control task.
    """

    preprocess_cfg = cfg_mmt.raw.get("preprocess")
    if not isinstance(preprocess_cfg, Mapping):
        raise TypeError("Inverse runtime config must contain a preprocess mapping.")
    chunk_cfg = preprocess_cfg.get("chunk")
    if not isinstance(chunk_cfg, Mapping):
        raise TypeError("Inverse runtime config must contain a preprocess.chunk mapping.")
    if chunk_cfg.get("chunk_length") is None:
        raise KeyError("Inverse runtime config is missing preprocess.chunk.chunk_length.")
    return {
        "schema": SUPERVISED_ADAPTER_SCHEMA,
        "slot_mapping": {
            "state_history": "input",
            "control_history": "actuator",
            "goal": "actuator",
            "generated_control_target": "output",
            "known_control_target": "actuator",
        },
        "chunk_length_s": float(chunk_cfg["chunk_length"]),
        "chunk_stride_s": (
            None if chunk_cfg.get("stride") is None else float(chunk_cfg["stride"])
        ),
        "generated_future_control_conditioning": "forbidden",
    }


def attach_inverse_contract_snapshot(cfg_mmt: Any, cfg_task: Mapping[str, Any]) -> dict[str, Any] | None:
    """
    Attach the normalized physical and adapter contracts before YAML snapshotting.

    Resolve the versioned task and selected policy and write the normalized snapshot and adapter
    authority into runtime config before YAML persistence. New runs retain explicit task revision
    references so historical runs remain replayable when the default advances.
    """

    if cfg_task.get("task_type") != "inverse_control" and cfg_task.get("inverse_control") is None:
        return None
    inverse_cfg = cfg_mmt.raw.get("inverse_control")
    if not isinstance(inverse_cfg, dict):
        raise TypeError("Inverse run config must contain a mutable inverse_control mapping.")
    contract = contract_from_versioned_task_definition(cfg_task)
    if isinstance(contract, InverseTaskContractV2):
        policy_name = str(inverse_cfg.get("policy_id", "")).strip()
        if not policy_name:
            raise ValueError("Task 5 v2 provenance requires inverse_control.policy_id.")
        contract.policy(policy_name)
        selection_policy = policy_name
        goal_variant_dict = {"kind": "real"}
    elif isinstance(contract, InverseTaskContract):
        goal_policy = str(inverse_cfg.get("goal_policy", "")).strip()
        target_policy = str(inverse_cfg.get("target_policy", "")).strip()
        policy_name = f"{goal_policy}/{target_policy}"
        contract.policy(policy_name)
        selection_policy = resolve_selection_policy_name(
            contract=contract,
            resolved_policy_name=policy_name,
            selection_policy_name=inverse_cfg.get("selection_policy"),
            mode="train",
        )
        goal_variant = parse_goal_variant(inverse_cfg.get("goal_variant"))
        validate_goal_variant_for_policy(
            variant=goal_variant,
            contract=contract,
            policy_name=policy_name,
        )
        goal_variant_dict = goal_variant.to_dict()
    else:  # pragma: no cover - dispatcher union is intentionally exhaustive.
        raise TypeError(f"Unsupported inverse contract type {type(contract).__name__}.")
    # The task definition digest anchors the normalized run snapshot.
    contract_sha256 = task_contract_hash(contract)
    snapshot = {
        "normalized_contract": contract.to_dict(),
        "contract_sha256": contract_sha256,
        # This reference is additive so historical v1 artifacts without it
        # remain readable.  New runs persist it in both the YAML snapshot and
        # the independent JSON artifact, allowing evaluation to resolve the
        # exact versioned task definition even after the unversioned default
        # advances.
        TASK_DEFINITION_REF_FIELD: {
            "task_id": contract.task_id,
            "revision": contract.revision,
            "contract_sha256": contract_sha256,
        },
        "resolved_policy": policy_name,
        "selection_policy": selection_policy,
        "goal_variant": goal_variant_dict,
        "adapter_contract": build_inverse_adapter_contract(cfg_mmt),
    }
    # Store the resolved contract with runtime configuration so evaluation can replay it.
    inverse_cfg.update(snapshot)
    return snapshot


def write_inverse_contract_artifact(*, run_dir: Path, inverse_cfg: Mapping[str, Any]) -> Path:
    """Persist the normalized contract independently of the merged YAML snapshot."""

    required = (
        "normalized_contract",
        "contract_sha256",
        "resolved_policy",
        "selection_policy",
        "goal_variant",
        "adapter_contract",
    )
    missing = [key for key in required if key not in inverse_cfg]
    if missing:
        raise KeyError(f"Inverse snapshot is missing fields {missing!r}.")
    fields = list(required)
    if TASK_DEFINITION_REF_FIELD in inverse_cfg:
        fields.append(TASK_DEFINITION_REF_FIELD)
    return _json_write(
        run_dir / "inverse_contract.json",
        {key: inverse_cfg[key] for key in fields},
    )


def write_inverse_transfer_artifact(
    *,
    run_dir: Path,
    manifest: Any,
    warmstart_report: Mapping[str, Any],
    model: torch.nn.Module,
) -> Path:
    """
    Persist the exact transfer manifest, decisions, source hashes, and loaded-state checksum.

    Write the warm-start transfer manifest and exact decision/source evidence together with a
    digest of model state after loading. The artifact captures actual transfer behavior, not only
    requested source paths.
    """

    checkpoint_dir = Path(str(warmstart_report.get("checkpoint_dir", "")))
    checkpoint_hashes = {
        path.name: _sha256_file(path)
        for path in sorted(checkpoint_dir.glob("*.pt"))
        if path.is_file()
    }
    payload = {
        "schema": "gentoka.inverse_control.transfer_report/v1",
        "manifest": asdict(manifest),
        "source_checkpoint_dir": str(checkpoint_dir),
        "source_checkpoint_sha256": checkpoint_hashes,
        "decisions": dict(warmstart_report),
        "target_model_state_sha256_after_load": _model_state_sha256(model),
    }
    return _json_write(run_dir / "inverse_transfer_report.json", payload)


__all__ = [
    "TASK_DEFINITION_REF_FIELD",
    "attach_inverse_contract_snapshot",
    "build_inverse_adapter_contract",
    "write_inverse_contract_artifact",
    "write_inverse_transfer_artifact",
]
