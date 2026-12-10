"""
Run-level provenance and replay validation for Task 6.

Freeze the resolved Task 6 task, external authorities and runtime choices in the source run.
Evaluation and resume compare the persisted artifact, source configuration and newly resolved
contract before loaders are created so an unchanged task name cannot mask a changed revision or
data policy.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from .contract import contract_from_task_definition
from .data_protocol import load_disruption_data_protocol


RUN_CONTRACT_SCHEMA = "gentoka.disruption_prediction.run_contract/v1"
RUN_CONTRACT_FIELD = "disruption_prediction"


def build_disruption_run_contract(cfg_task: Mapping[str, Any]) -> dict[str, Any] | None:
    """
    Construct the reproducible run-level authority from the current task and data protocol; record
    resolved splits and the applicable selected-window and objective policies. The result is a
    JSON-compatible mapping suitable for persistence and exact replay validation.
    """
    if cfg_task.get("task_type") != "disruption_prediction":
        return None
    contract = contract_from_task_definition(cfg_task)
    protocol = load_disruption_data_protocol(contract)
    derived = protocol.payload["derived_split"]
    # Capture task, target, evaluation, and data authorities in one reproducible run snapshot.
    snapshot = {
        "schema": RUN_CONTRACT_SCHEMA,
        "task_id": contract.task_id,
        "task_revision": contract.revision,
        "variant": contract.variant,
        "contract_sha256": contract.contract_sha256,
        "data_protocol": {
            "path": str(protocol.path),
            "sha256": protocol.sha256,
        },
        "labels": {
            "path": str(protocol.label_path),
            "sha256": protocol.label_sha256,
            "negative_time_policy": "ignore_and_normalize_to_null",
            "secondary_disruption": "excluded_explicitly_not_deleted",
        },
        "split": {
            "parent_path": str(protocol.parent_split_path),
            "parent_sha256": protocol.parent_split_sha256,
            "resolved_sha256": derived["ordered_resolved_shot_ids_sha256"],
            "counts": derived["counts"],
        },
        "signal_stats": {
            "path": str(protocol.stats_path),
            "sha256": protocol.stats_sha256,
        },
        "outlier_metadata": {
            "path": str(protocol.outlier_metadata_path),
            "sha256": protocol.outlier_metadata_sha256,
        },
        "window_grid": {
            "path": str(protocol.window_grid_path),
            "sha256": protocol.window_grid_sha256,
            "source_zarr_root": protocol.payload["window_grid_authority"][
                "source_zarr_root"
            ],
            "counts": protocol.payload["window_grid_authority"]["counts"],
        },
        "time": {
            "history_s": contract.history_s,
            "cadence_s": contract.cadence_s,
            "interval": "[t_cut-history_s,t_cut)",
            "anchor_signal": contract.anchor.canonical_name,
        },
        "target": {
            "kind": "soft_ttd",
            "output_signal": contract.output.canonical_name,
            "safe_s": contract.target.safe_s,
            "urgent_s": contract.target.urgent_s,
            "midpoint_s": contract.target.midpoint_s,
            "scale_s": contract.target.scale_s,
            "non_disruptive_value": contract.target.non_disruptive_value,
        },
        "evaluation": {
            "label_threshold": contract.evaluation.label_threshold,
            "target_shot_fpr": contract.evaluation.target_shot_fpr,
            "warning_min_s": contract.evaluation.warning_min_s,
            "warning_max_s": contract.evaluation.warning_max_s,
            "score_comparator": "ge",
        },
    }
    if protocol.train_window_selection_path is not None:
        selection_ref = protocol.payload.get("train_window_selection_authority")
        if not isinstance(selection_ref, Mapping):
            raise TypeError(
                "Task 6 selected training windows are missing authority metadata."
            )
        snapshot["train_window_selection"] = {
            "policy": selection_ref["policy"],
            "path": str(protocol.train_window_selection_path),
            "sha256": protocol.train_window_selection_sha256,
            "counts": selection_ref["counts"],
            "parent_window_keys_sha256": selection_ref[
                "parent_window_keys_sha256"
            ],
            "selected_window_keys_sha256": selection_ref[
                "selected_window_keys_sha256"
            ],
        }
    if contract.actuators:
        snapshot["actuator_context"] = {
            "signals": [
                ref.canonical_name for ref in contract.actuators
            ],
            "role": "causal_observed_command_like_history",
        }
    if contract.training_loss_policy is not None:
        snapshot["training_loss"] = {
            "kind": "target_weighted_mse",
            "sample_weight": "linear_soft_ttd",
            "formula": f"1+{contract.training_loss_policy.alpha:g}*y",
            "alpha": contract.training_loss_policy.alpha,
            "normalization": contract.training_loss_policy.normalization,
            "train_only": contract.training_loss_policy.train_only,
        }
    return snapshot


def attach_disruption_contract_snapshot(cfg_mmt: Any, cfg_task: Mapping[str, Any]) -> dict[str, Any] | None:
    snapshot = build_disruption_run_contract(cfg_task)
    if snapshot is None:
        return None
    cfg_mmt.raw[RUN_CONTRACT_FIELD] = snapshot
    return snapshot


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def write_disruption_contract_artifact(*, run_dir: Path, cfg_mmt: Any) -> Path:
    payload = cfg_mmt.raw.get(RUN_CONTRACT_FIELD)
    if not isinstance(payload, Mapping) or payload.get("schema") != RUN_CONTRACT_SCHEMA:
        raise ValueError("Task 6 run config is missing its resolved disruption contract snapshot.")
    return _write_json_atomic(Path(run_dir) / "disruption_contract.json", payload)


def _validate_persisted_disruption_contract(
    *,
    cfg_mmt: Any,
    cfg_task: Mapping[str, Any],
    source_run_dir: Path,
    operation: str,
    require_runtime_snapshot: bool,
) -> dict[str, Any] | None:
    """
    Require run YAML, artifact, runtime config, and current authorities to agree.

    Read the frozen run YAML and dedicated contract artifact, compare the saved representations,
    then rebuild expected runtime semantics from current verified authority. Refuse replay when any
    of these representations disagree.
    """

    expected = build_disruption_run_contract(cfg_task)
    if expected is None:
        return None
    source_run_dir = Path(source_run_dir).resolve()
    artifact_path = source_run_dir / "disruption_contract.json"
    snapshot_path = source_run_dir / f"{source_run_dir.name}.yaml"
    if not artifact_path.is_file() or not snapshot_path.is_file():
        raise FileNotFoundError(
            f"Task 6 {operation} requires disruption_contract.json and the run YAML snapshot."
        )
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    snapshot = yaml.safe_load(snapshot_path.read_text(encoding="utf-8")) or {}
    source_snapshot = snapshot.get(RUN_CONTRACT_FIELD) if isinstance(snapshot, Mapping) else None
    # Require independently persisted metadata and the current task-derived snapshot to agree before reuse.
    if artifact != expected or source_snapshot != expected:
        raise ValueError(
            f"Task 6 {operation} run snapshot/artifact/current contract mismatch."
        )
    runtime_snapshot = cfg_mmt.raw.get(RUN_CONTRACT_FIELD)
    if (require_runtime_snapshot and runtime_snapshot is None) or (
        runtime_snapshot is not None and runtime_snapshot != expected
    ):
        raise ValueError(
            f"Task 6 {operation} runtime config disagrees with the current frozen contract."
        )
    cfg_mmt.raw[RUN_CONTRACT_FIELD] = expected
    return expected


def validate_disruption_eval_contract(
    *,
    cfg_mmt: Any,
    cfg_task: Mapping[str, Any],
    source_run_dir: Path,
) -> dict[str, Any] | None:
    """Validate the immutable Task 6 source contract before evaluation."""

    return _validate_persisted_disruption_contract(
        cfg_mmt=cfg_mmt,
        cfg_task=cfg_task,
        source_run_dir=source_run_dir,
        operation="evaluation",
        require_runtime_snapshot=False,
    )


def validate_disruption_resume_contract(
    *,
    cfg_mmt: Any,
    cfg_task: Mapping[str, Any],
    run_dir: Path,
) -> dict[str, Any] | None:
    """Validate the immutable Task 6 contract before continuing a run."""

    return _validate_persisted_disruption_contract(
        cfg_mmt=cfg_mmt,
        cfg_task=cfg_task,
        source_run_dir=run_dir,
        operation="resume",
        require_runtime_snapshot=True,
    )


__all__ = [
    "RUN_CONTRACT_FIELD",
    "RUN_CONTRACT_SCHEMA",
    "attach_disruption_contract_snapshot",
    "build_disruption_run_contract",
    "validate_disruption_eval_contract",
    "validate_disruption_resume_contract",
    "write_disruption_contract_artifact",
]
