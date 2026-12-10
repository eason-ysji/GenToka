"""
Final path computation and config snapshot persistence.

This module handles the final stage of config loading:
1. Compute all output paths (run_dir, eval_dir, etc.) based on phase
2. Inject computed paths into config
3. Persist merged config snapshot to disk for reproducibility
"""

from __future__ import annotations

import yaml
import logging
import os
from collections.abc import Mapping, MutableMapping
from typing import Any, Literal
from pathlib import Path

from mmt.utils.paths import REPO_ROOT


# ----------------------------------------------------------------------------------------------------------------------

logger = logging.getLogger("mmt.ConfigLoader")


# ----------------------------------------------------------------------------------------------------------------------
def compute_paths(
    merged: Mapping[str, Any],
    *,
    configs_root: Path,
    task_dir: Path,
) -> dict[str, str]:
    """
    Compute output paths for pretrain, finetune, and eval phases.

    Parameters
    ----------
    merged : Mapping[str, Any]
        Merged config dictionary.
    configs_root : str | Path
        Path to the root directory for configuration files.
    task_dir : Path
        Path to the task directory.

    Returns
    -------
    dict[str, str]
        Dictionary with phase-dependent computed paths.

    Raises
    ------
    ValueError
        Unsupported value for `merged['phase']`.
        Value for `merged['model_source']` must define a 'run_id' or 'model_path' key with valid value.
    TypeError
        Value for `merged['model_source'] must be a dictionary when `merged['phase'] is 'eval'.
    KeyError
        If "phase" key not in `merged`.
        If "run_id" key not in `merged` when `merged["phase"]` is either "pretrain" or "finetune".

    Training paths are rooted at REPO_ROOT/runs/<run_id>; the run root is
    created if necessary. Evaluation paths are rooted under the selected
    model directory's eval subdirectory and also identify model_run_dir.
    The returned strings are inserted into merged["paths"] and passed to
    runtime logging, codec resolution and checkpoint lookup.
    """

    global_runs_root = REPO_ROOT / "runs"

    if "phase" not in merged:
        raise KeyError("Missing required key 'phase' in `merged`.")

    phase = merged["phase"]
    if phase not in ["pretrain", "finetune", "eval"]:
        raise ValueError(f"Unsupported value '{phase}' for `merged['phase']`.")

    task = merged.get("task", "unknown_task")

    # Fresh training gets its own run root; evaluation writes below the
    # source run. Source checkpoint directories are normalized by inheritance.
    if phase in ["pretrain", "finetune"]:
        if "run_id" not in merged:
            raise KeyError(f"Missing key 'run_id' in `merged` when `merged['phase']` is '{phase}'.")

        run_id = merged["run_id"]
        run_dir = global_runs_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        return {
            "repo_root": str(REPO_ROOT),
            "configs_root": str(configs_root),
            "task": str(task),
            "phase": str(phase),
            "run_id": str(run_id),
            "run_dir": str(run_dir),
            "task_config_dir": str(task_dir),
        }

    else:  # -> I.e., phase is "eval"
        model_source = merged.get("model_source", {})
        if not isinstance(model_source, dict):
            raise TypeError("Value for `merged['model_source'] must be a dictionary when `merged['phase'] is 'eval'.")

        model_id: str | None = model_source.get("run_id")
        model_path: str | None = model_source.get("model_path")

        if model_path:
            model_dir = Path(model_path)
        elif model_id:
            model_dir = global_runs_root / model_id
        else:
            raise ValueError(
                "Value for `merged['model_source']` must define a 'run_id' or 'model_path' key with valid value."
            )

        eval_id = "eval"
        eval_dir = model_dir / eval_id

        return {
            "repo_root": str(REPO_ROOT),
            "configs_root": str(configs_root),
            "task": str(task),
            "phase": "eval",
            "eval_id": str(eval_id),
            "run_dir": str(eval_dir),
            "model_run_dir": str(model_dir),
            "task_config_dir": str(task_dir),
        }


# ----------------------------------------------------------------------------------------------------------------------
def finalize_and_save_config(
    merged: MutableMapping[str, Any],
    *,
    phase: Literal["pretrain", "finetune", "eval"],
    configs_root_path: Path,
    tasks_overrides_dir: Path,
) -> None:
    """
    Finalize IDs/paths and write the merged config snapshot to disk.

    Parameters
    ----------
    merged : MutableMapping[str, Any]
        Merged config dictionary (modified in-place).
    phase : Literal["pretrain", "finetune", "eval"]
        Phase name, either "pretrain", "finetune", or "eval".
    configs_root_path : Path
        Path to the root directory for configuration files.
    tasks_overrides_dir : Path
        Path to the task overrides directory.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If `phase` not in ["pretrain", "finetune", "eval"].

    This is the final fresh-config write after YAML merges, CLI and source
    architecture inheritance. Snapshot naming is phase-specific; the
    training run YAML is the authority for later warmstart/eval/resume.
    Only the designated process writes before the distributed process group
    is initialized. Publishing via a temporary file and rename prevents
    concurrent readers from accepting a partial YAML document.
    """

    # Write the resolved paths back into the configuration consumed by the entry script.
    merged["paths"] = compute_paths(merged=merged, configs_root=configs_root_path, task_dir=tasks_overrides_dir)

    # Place the snapshot beside the artifacts it describes, using the run ID for source discovery.
    if phase in ["pretrain", "finetune"]:
        merged["run_id"] = merged["paths"]["run_id"]
        out_dir = Path(merged["paths"]["run_dir"])
        config_name = f"{merged['run_id']}.yaml"

    elif phase == "eval":
        merged["eval_id"] = merged["paths"]["eval_id"]
        out_dir = Path(merged["paths"]["run_dir"])
        config_name = f"{merged['eval_id']}.yaml"

    else:
        raise ValueError(f"Value for `phase` must be in ['pretrain', 'finetune', 'eval'], got {phase!r}.")

    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = out_dir / config_name
    # All torchrun processes resolve the same configuration before init_process_group.
    # Never let multiple ranks truncate/write one snapshot, or overwrite a completed run.
    if phase != "eval" and (out_dir / "checkpoints").exists() and any((out_dir / "checkpoints").iterdir()):
        raise FileExistsError(f"Run already has checkpoints: {out_dir}. Use --resume or a new run ID/tag.")
    if int(os.environ.get("RANK", "0")) == 0:
        # Publish a complete snapshot atomically so readers cannot see a partially serialized YAML file.
        temp_path = config_path.with_suffix(".yaml.tmp")
        with temp_path.open(mode="w", encoding="utf-8") as f:
            yaml.safe_dump(merged, f, sort_keys=False)
        temp_path.replace(config_path)

    logger.info("Saved config snapshot: %s", config_path)
