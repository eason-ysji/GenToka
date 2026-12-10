"""
Top-level config loader orchestration for scripts_mast.

Pipeline:
1. Merge base YAML configs
2. Inject CLI model/run overrides
3. Apply phase semantics and optional source inheritance
4. Finalize paths and persist the config snapshot (fresh runs only)

Resume is fail-closed: it loads the existing immutable snapshot and latest
checkpoint metadata before any path creation or snapshot write.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml

from mmt.checkpoints import validate_latest_state_manifest
from mmt.utils.config.schema import ExperimentConfig
from mmt.utils.paths import REPO_ROOT

from .cli_overrides import inject_cli_model_overrides
from ..diffusion_resume import build_diffusion_validation_contract
from .finalize import finalize_and_save_config
from .inheritance import apply_finetune_model_semantics, inherit_from_source_model
from .merge import load_and_merge_base_configs, resolve_from_repo_root


# ----------------------------------------------------------------------------------------------------------------------

logger = logging.getLogger("mmt.ConfigLoader")


_DIFFUSION_RESUME_META_KEYS = (
    "num_timesteps",
    "beta_schedule",
    "objective",
)


def _normalization_contract(value: Any) -> tuple[str, float | None]:
    """
    Reduce output-normalization settings to an effective (mode, std_floor)
    contract. Disabled modes have no effective floor so equivalent legacy
    spellings compare equal.
    """
    if not isinstance(value, Mapping):
        return "none", None
    mode = str(value.get("mode", "none") or "none").strip().lower()
    if mode in {"", "off", "false", "0"}:
        mode = "none"
    elif mode == "per_coefficient":
        mode = "standardize"
    elif mode in {"per_signal", "per_signal_scalar"}:
        mode = "signal_scalar"
    std_floor = None if mode == "none" else float(value.get("std_floor", 1e-6))
    return mode, std_floor


def validate_resume_diffusion_contract(
    snapshot: Mapping[str, Any],
    checkpoint_meta: Mapping[str, Any],
    *,
    source: str = "checkpoints/latest/meta.json",
) -> None:
    """
    Require the saved run snapshot and latest checkpoint to describe one diffusion process.

    Compare number of timesteps, objective and beta schedule against
    checkpoint metadata. DCT is the only implicit historical output space;
    native must be declared in both authorities. Normalization mode/floor
    must agree. New checkpoints also bind the validation/cache-selection
    contract (window budget, seed, cadence, payload dtype and related
    settings); absent legacy validation metadata does not trigger new
    selection rules.
    """

    diffusion = snapshot.get("diffusion")
    if not isinstance(diffusion, Mapping):
        raise ValueError("Resume config snapshot is missing the required 'diffusion' mapping.")

    # Compare the diffusion process parameters against the actual checkpoint metadata, not fresh defaults.
    for key in _DIFFUSION_RESUME_META_KEYS:
        if key not in diffusion:
            raise ValueError(f"Resume config snapshot is missing required diffusion.{key}.")
        if key not in checkpoint_meta:
            raise ValueError(f"Resume checkpoint metadata {source} is missing required key {key!r}.")
        config_value = diffusion[key]
        checkpoint_value = checkpoint_meta[key]
        if key == "num_timesteps":
            matches = int(config_value) == int(checkpoint_value)
        else:
            matches = str(config_value).strip().lower() == str(checkpoint_value).strip().lower()
        if not matches:
            raise ValueError(
                "Resume diffusion contract mismatch for "
                f"{key}: snapshot={config_value!r}, checkpoint={checkpoint_value!r}."
            )

    snapshot_has_output_space = "output_space" in diffusion
    checkpoint_has_output_space = "output_space" in checkpoint_meta
    snapshot_space = (
        str(diffusion["output_space"]).strip().lower() if snapshot_has_output_space else None
    )
    checkpoint_space = (
        str(checkpoint_meta["output_space"]).strip().lower() if checkpoint_has_output_space else None
    )
    for source_name, space in (("snapshot", snapshot_space), ("checkpoint", checkpoint_space)):
        if space is not None and space not in {"dct", "native"}:
            raise ValueError(f"Resume {source_name} has invalid output_space={space!r}.")

    if snapshot_space is None or checkpoint_space is None:
        explicit_space = snapshot_space if snapshot_space is not None else checkpoint_space
        if explicit_space == "native":
            raise ValueError(
                "Native output_space must be explicit in both the run snapshot and checkpoint metadata; "
                f"snapshot={snapshot_space!r}, checkpoint={checkpoint_space!r}."
            )
        # Before output_space existed, DCT was the only target. This also closes the
        # first legacy-resume cycle where new meta records dct but the immutable old
        # snapshot intentionally remains without the field.
        logger.warning(
            "Legacy resume output_space is absent from %s; safely interpreting the contract as dct "
            "(snapshot=%r, checkpoint=%r).",
            "both authorities" if explicit_space is None else ("snapshot" if snapshot_space is None else "checkpoint"),
            snapshot_space,
            checkpoint_space,
        )
    elif snapshot_space != checkpoint_space:
        raise ValueError(
            "Resume diffusion contract mismatch for output_space: "
            f"snapshot={snapshot_space!r}, checkpoint={checkpoint_space!r}."
        )

    # Normalization changes the interpretation of model outputs and must match on continuation.
    config_norm = _normalization_contract(diffusion.get("output_normalization"))
    checkpoint_norm = _normalization_contract(checkpoint_meta.get("output_normalization"))
    if config_norm != checkpoint_norm:
        raise ValueError(
            "Resume diffusion contract mismatch for output_normalization: "
            f"snapshot={config_norm!r}, checkpoint={checkpoint_norm!r}."
        )

    # Validation sampling and representation settings are also part of the saved resume contract.
    checkpoint_validation = checkpoint_meta.get("validation_contract")
    if checkpoint_validation is None:
        logger.warning(
            "Legacy checkpoint metadata has no validation_contract; resume will preserve the existing snapshot "
            "validation/cache selection exactly and will not synthesize stratified selection."
        )
    elif not isinstance(checkpoint_validation, Mapping):
        raise TypeError("Resume checkpoint validation_contract must be a mapping when present.")
    else:
        snapshot_validation = build_diffusion_validation_contract(snapshot)
        checkpoint_validation_dict = dict(checkpoint_validation)
        if checkpoint_validation_dict != snapshot_validation:
            differing_keys = sorted(
                key
                for key in set(snapshot_validation) | set(checkpoint_validation_dict)
                if snapshot_validation.get(key) != checkpoint_validation_dict.get(key)
            )
            raise ValueError(
                "Resume validation/cache-selection contract mismatch for keys "
                f"{differing_keys}: snapshot={snapshot_validation!r}, checkpoint={checkpoint_validation_dict!r}."
            )


def _load_resume_snapshot(
    *,
    requested: Mapping[str, Any],
    phase: Literal["pretrain", "finetune"],
    allow_legacy_ddp_rng_resume: bool = False,
    allow_legacy_state_manifest: bool = False,
) -> dict[str, Any]:
    """
    Load an existing run snapshot without creating or modifying anything in the run directory.

    Use REPO_ROOT/runs/<run_id>/<run_id>.yaml and checkpoints/latest/meta.json.
    Verify phase, task, run ID and normalized paths.run_dir before restoring
    anything. Check the latest-state manifest and diffusion compatibility,
    then required state-file presence (weight parts, optimizer, scheduler,
    scaler, RNG). The saved DDP world size must agree with WORLD_SIZE; a
    ranked RNG generation directory is required for multi-rank checkpoints
    that declare it. Explicit legacy opt-ins are narrow compatibility paths.

    The returned in-memory snapshot marks train.resume and clears
    model_source so same-run restoration cannot be mistaken for warm-start
    weight transfer. Nothing is written to the existing run directory.
    """

    run_id = str(requested.get("run_id") or "").strip()
    if not run_id:
        raise ValueError(f"Resume phase={phase!r} requires a non-empty run_id.")
    run_dir = (REPO_ROOT / "runs" / run_id).resolve()
    snapshot_path = run_dir / f"{run_id}.yaml"
    if not snapshot_path.is_file():
        raise FileNotFoundError(f"Resume requires the existing run config snapshot: {snapshot_path}")

    with snapshot_path.open(mode="r", encoding="utf-8") as f:
        snapshot = yaml.safe_load(f) or {}
    if not isinstance(snapshot, dict):
        raise TypeError(f"Resume config snapshot must contain a mapping: {snapshot_path}")

    # Prevent a directory name from silently selecting a different task, phase or initialization regime.
    expected_identity = {
        "phase": phase,
        "task": requested.get("task"),
        "run_id": run_id,
    }
    for key, expected in expected_identity.items():
        actual = snapshot.get(key)
        if str(actual) != str(expected):
            raise ValueError(
                f"Resume config identity mismatch for {key}: requested={expected!r}, snapshot={actual!r} "
                f"({snapshot_path})."
            )

    snapshot_run_dir = Path(str((snapshot.get("paths") or {}).get("run_dir", run_dir))).resolve()
    if snapshot_run_dir != run_dir:
        raise ValueError(
            f"Resume config paths.run_dir mismatch: expected {run_dir}, snapshot contains {snapshot_run_dir}."
        )

    # Resume is a continuation of latest, not a warm-start from best.
    meta_path = run_dir / "checkpoints" / "latest" / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Resume requires latest checkpoint metadata: {meta_path}")
    try:
        with meta_path.open(mode="r", encoding="utf-8") as f:
            checkpoint_meta = json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Failed to parse resume checkpoint metadata: {meta_path}") from exc
    if not isinstance(checkpoint_meta, dict):
        raise TypeError(f"Resume checkpoint metadata must contain a mapping: {meta_path}")
    validate_latest_state_manifest(
        checkpoint_dir=meta_path.parent,
        meta=checkpoint_meta,
        allow_legacy_missing=allow_legacy_state_manifest,
        verify_hashes=False,
    )
    snapshot_diffusion = snapshot.get("diffusion")
    checkpoint_has_diffusion_contract = any(key in checkpoint_meta for key in _DIFFUSION_RESUME_META_KEYS)
    if isinstance(snapshot_diffusion, Mapping):
        validate_resume_diffusion_contract(snapshot, checkpoint_meta, source=str(meta_path))
    elif snapshot_diffusion is not None:
        raise TypeError("Resume config snapshot diffusion field must be a mapping when present.")
    elif checkpoint_has_diffusion_contract:
        raise ValueError(
            "Resume checkpoint contains a diffusion contract but the immutable run snapshot is supervised."
        )
    required_checkpoint_files = (
        "token_encoder.pt",
        "backbone.pt",
        "modality_heads.pt",
        "output_adapters.pt",
        "optimizer.pt",
        "scheduler.pt",
        "scaler.pt",
        "rng.pt",
    )
    # Rank-specific RNG restoration assumes the same distributed world size as the saved checkpoint.
    current_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    recorded_world_size = checkpoint_meta.get("world_size")
    legacy_ddp_rng = recorded_world_size is None and current_world_size > 1
    if legacy_ddp_rng and not allow_legacy_ddp_rng_resume:
        raise ValueError(
            "Legacy DDP checkpoint has no world_size/per-rank RNG contract. Exact resume is impossible; "
            "use a checkpoint written by the updated trainer or explicitly opt in to non-bit-exact legacy resume."
        )
    if legacy_ddp_rng:
        logger.warning(
            "Explicitly allowing non-bit-exact legacy DDP RNG resume at WORLD_SIZE=%d; each rank will use a "
            "deterministic fork of shared rng.pt.",
            current_world_size,
        )
    checkpoint_world_size = int(
        recorded_world_size if recorded_world_size is not None else current_world_size
    )
    if checkpoint_world_size <= 0:
        raise ValueError(f"Resume checkpoint metadata has invalid world_size={checkpoint_world_size}.")
    if recorded_world_size is not None and checkpoint_world_size != current_world_size:
        raise ValueError(
            "Resume DDP contract mismatch before initialization: "
            f"checkpoint world_size={checkpoint_world_size}, current WORLD_SIZE={current_world_size}."
        )
    ranked_rng_files: tuple[str, ...] = ()
    if recorded_world_size is not None and checkpoint_world_size > 1:
        rng_generation = str(checkpoint_meta.get("rng_generation") or "").strip()
        if not rng_generation:
            raise ValueError(
                "DDP checkpoint records world_size but is missing required rng_generation."
            )
        if rng_generation in {".", ".."} or Path(rng_generation).name != rng_generation:
            raise ValueError(f"Resume checkpoint has unsafe rng_generation={rng_generation!r}.")
        ranked_rng_files = tuple(
            str(Path("rng") / rng_generation / f"rng.rank{rank}.pt")
            for rank in range(checkpoint_world_size)
        )
    # Check all state files before allowing the trainer to begin restoring them.
    missing_checkpoint_files = [
        name
        for name in (*required_checkpoint_files, *ranked_rng_files)
        if not (meta_path.parent / name).is_file()
    ]
    if missing_checkpoint_files:
        raise FileNotFoundError(
            f"Strict resume checkpoint is incomplete at {meta_path.parent}; missing {missing_checkpoint_files}."
        )
    if isinstance(snapshot_diffusion, Mapping):
        snapshot["diffusion"].setdefault("output_space", "dct")

    train_cfg = snapshot.get("train")
    if not isinstance(train_cfg, dict):
        raise TypeError("Resume config snapshot is missing the required 'train' mapping.")
    train_cfg["resume"] = True
    train_cfg["allow_legacy_ddp_rng_resume"] = bool(allow_legacy_ddp_rng_resume)
    train_cfg["allow_legacy_state_manifest"] = bool(allow_legacy_state_manifest)
    # Same-run resume continues from checkpoints/latest; warm-start model_source must not remain set.
    # A resume restores optimizer/scheduler/RNG state alongside weights;
    # the warmstart source must not be consulted by later entrypoint hooks.
    snapshot["model_source"] = None
    logger.info("Loaded immutable resume config snapshot: %s", snapshot_path)
    return snapshot


# ----------------------------------------------------------------------------------------------------------------------
def load_experiment_config(
    *,
    task: str,
    phase: Literal["pretrain", "finetune", "eval"],
    configs_root: str | Path = "scripts_mast/configs",
    embeddings_profile: str = "dct3d",
    model: str | None = None,
    run_id: str | None = None,
    tag: str | None = None,
    finetune_init: Literal["warmstart", "scratch"] | None = None,
    resume: bool = False,
    allow_legacy_ddp_rng_resume: bool = False,
    allow_legacy_state_manifest: bool = False,
) -> ExperimentConfig:
    """
    Load, merge, and persist experiment config for a task+phase run.

    Merge pipeline:
    1. Base YAML merge (common + task overrides + embeddings profile)
    2. CLI injection (`--model`, `--run-id`, `--tag`, `--init`)
    3. Phase semantics:
      - finetune scratch: build `model` from `model_scratch` + shared overrides
      - finetune warmstart: inherit source model, keep current preprocess config
      - eval: inherit from source run config
    4. Path finalization and config snapshot write

    Parameters
    ----------
    task : str
        Task identifier.
    phase : Literal["pretrain", "finetune", "eval"]
        Phase name, either "pretrain", "finetune", or "eval".
    configs_root : str | Path
        Path to the root directory for configuration files. It could be either a relative or absolute path.
        Optional. Default: "scripts_mast/configs".
    embeddings_profile : str
        Path to YAML file with embeddings profile.
        Optional. Default: "dct3d".
    model : str | None
        Source model for finetune/warmstart and eval only, ignored for pretrain.
        Optional. Default: None.
    run_id : str | None
        Explicit run identifier, or None for auto-generation.
        Optional. Default: None
    tag : str | None
        Optional experiment tag.
        Optional. Default: None
    finetune_init : Literal["warmstart", "scratch"] | None
        Finetune initialization mode, either "warmstart" or "scratch", required if `phase` is "finetune".
        Optional. Default: None.
    resume : bool
        Load and validate the existing run snapshot/checkpoint metadata without
        writing a new snapshot. Supported for pretrain and finetune only.
        Optional. Default: False.
    allow_legacy_ddp_rng_resume : bool
        Explicitly permit non-bit-exact DDP continuation from a legacy checkpoint
        that only contains shared ``rng.pt``. Ignored for fresh runs.
        Optional. Default: False.
    allow_legacy_state_manifest : bool
        Explicitly permit a legacy latest checkpoint without SHA256 component
        metadata. Independent of the DDP RNG legacy opt-in.
        Optional. Default: False.

    Returns
    -------
    ExperimentConfig
        Resulting experiment configuration object.

    Raises
    ------
    ValueError
        If `phase` not in Literal["pretrain", "finetune", "eval"].
        If `embeddings_profile` is an empty string.
        If `task` is passed and `merged["task"]` defines an override task.
        If unexpected value in `merged["cli"]["init"]`.

    Configuration precedence
    ------------------------
    Load common embeddings and phase recipes, apply task override and
    training embedding profile, normalize repository-relative data paths,
    and inject CLI identity. For fresh fine-tuning, materialize scratch
    architecture or inherit a warm-start source; evaluation reconstructs
    source model and codec settings. Finalize paths and persist a fresh
    snapshot only after these merges.

    Resume branch
    -------------
    For a requested continuation, recipe/CLI resolution is used only to
    identify the old run. Return the existing snapshot through
    _load_resume_snapshot before the fresh-model inheritance and save
    steps. Current recipe defaults cannot alter saved data, model or
    validation configuration merely by changing released YAML files.
    """

    if phase not in ["pretrain", "finetune", "eval"]:
        raise ValueError(f"Unsupported `phase` {phase}.")

    emb_profile = str(embeddings_profile).strip()
    if not emb_profile:
        raise ValueError("`embeddings_profile` must be a non-empty string.")

    # Resolve the convention-based task directory before merging YAML layers.
    configs_root_path = resolve_from_repo_root(str(configs_root))
    tasks_overrides_dir = configs_root_path / "tasks_overrides" / task

    merged = load_and_merge_base_configs(
        task=task,
        phase=phase,
        embeddings_profile=emb_profile,
        configs_root_path=configs_root_path,
        tasks_overrides_dir=tasks_overrides_dir,
    )

    # Repository configuration paths are anchored to the release, not the
    # caller's working directory. Explicit CLI --local-path is applied later.
    for key in ("local_path", "split_file_path", "data_splits_file_path"):
        value = (merged.get("data") or {}).get(key)
        if value and not Path(str(value)).is_absolute():
            merged["data"][key] = str((REPO_ROOT / str(value)).resolve())

    task_in_yaml = merged.get("task")
    if (task_in_yaml is not None) and (str(task_in_yaml) != str(task)):
        raise ValueError(
            f"Task mismatch: requested `task` {task!r} but `merged['task']` defines an override task={task_in_yaml!r}."
        )

    merged["task"] = task
    merged["phase"] = phase
    merged["embeddings_profile"] = emb_profile

    inject_cli_model_overrides(
        merged=merged,
        phase=phase,
        task=task,
        model=model,
        run_id=run_id,
        tag=tag,
        finetune_init=finetune_init,
    )

    # CLI injection above identifies the run. For continuation, the saved
    # configuration and checkpoint metadata, not today's YAML defaults,
    # define the model, data and validation settings.
    if resume:
        if phase not in {"pretrain", "finetune"}:
            raise ValueError(f"Resume config loading is only supported for training phases, got phase={phase!r}.")
        return ExperimentConfig(
            raw=_load_resume_snapshot(
                requested=merged,
                phase=phase,
                allow_legacy_ddp_rng_resume=allow_legacy_ddp_rng_resume,
                allow_legacy_state_manifest=allow_legacy_state_manifest,
            )
        )

    # Fresh fine-tuning applies its model semantics only after CLI source selection.
    if phase == "finetune":
        init_mode: str = str((merged.get("cli") or {}).get("init", "warmstart")).lower()
        if init_mode not in ["warmstart", "scratch"]:
            raise ValueError(f"Unexpected finetune init_mode {init_mode!r} in `merged['cli']['init']`.")
        apply_finetune_model_semantics(merged=merged, init_mode=init_mode)
        if init_mode == "warmstart":
            inherit_from_source_model(merged=merged, phase=phase)
        else:
            logger.warning("Finetune init=scratch: skipping warm-start inheritance from source model.")

    elif phase == "eval":
        inherit_from_source_model(merged=merged, phase=phase)

    else:  # -> I.e., phase is "pretrain"
        pass  # Nothing to do for pretrain.

    # Persist the finalized fresh config once all inheritance and overrides have been applied.
    finalize_and_save_config(
        merged=merged,
        phase=phase,
        configs_root_path=configs_root_path,
        tasks_overrides_dir=tasks_overrides_dir,
    )

    return ExperimentConfig(raw=merged)
