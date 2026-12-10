"""
Checkpoint management API for the Multi-Modal Transformer (MMT).

This module provides the public entry points for saving, loading, resuming, and warm-starting model checkpoints. It
orchestrates lower-level utilities from sibling modules (io, rng, blocks, warmstart) and defines the supported
checkpointing workflows.

Supported workflows
-------------------
1) Strict resume of the same run
   - Restores model weights, optimizer, scheduler, scaler, RNG state, and training metadata from checkpoints/latest.
   - Used when resuming interrupted training.

2) Warm-start / partial loading
   - Loads only compatible subsets of model parameters from a previous run (key + shape match), leaving others
     initialized.
   - Intended for pretraining → finetuning or cross-task initialization.
   - Implemented via load_parts_from_run_dir(...).

3) Load weights for evaluation
   - Loads model weights strictly from the requested checkpoint (default latest
     in load_checkpoint_weights), without optimizer or RNG state.

Checkpoint layout
-----------------
run_dir/
  checkpoints/
    latest/   # full training resume state
    best/     # best-performing model weights only

Model requirements
------------------
Models used with this API must expose explicit get_*_state_dict() and load_*_state_dict(state, strict) methods for each
checkpoint block (token encoder, backbone, modality heads, output adapters).
GenToka stores the signal-specific output projections and denoising heads in
the output adapters block; the modality-head state slot is empty for this model.

The checkpoint directory exposes three distinct lifecycle operations.
best and epochs/epoch_XXXX are model-only evaluation snapshots; latest
is the same-run continuation point that also carries optimizer,
scheduler, scaler, RNG and progress metadata. For transfer to a
different task, use warmstart.load_parts_from_run_dir instead of
resuming a training cursor. The model blocks are token_encoder,
backbone, modality_heads (empty in GenToka) and output_adapters.
"""

from __future__ import annotations

import hashlib
import json
from json import JSONDecodeError
import logging
import os
import time
from typing import Optional, Any, cast
from collections.abc import Callable, Mapping

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.amp.grad_scaler import GradScaler

from .blocks import save_model_quadruplet, load_model_quadruplet
from .io import atomic_save, atomic_json_save, torch_load_full, resolve_checkpoint_dir
from .rng import capture_rng_state, fork_rng_for_rank, restore_rng_state


# ----------------------------------------------------------------------------------------------------------------------

META_FILENAME = "meta.json"

CHECKPOINT_EVERY_EPOCHS_BY_PHASE = {
    "pretrain": 10,
    "finetune": 5,
}

logger = logging.getLogger("mmt.Checkpoints")

_STATE_MANIFEST_VALIDATION_CACHE: dict[tuple[str, str, bool], bool] = {}

_DIFFUSION_LATEST_REQUIRED_FILES = (
    "token_encoder.pt",
    "backbone.pt",
    "modality_heads.pt",
    "output_adapters.pt",
    "optimizer.pt",
    "scheduler.pt",
    "scaler.pt",
    "rng.pt",
)


def _sha256_and_size(path: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _safe_manifest_path(checkpoint_dir: str, relative_path: str) -> str:
    relative_path = str(relative_path)
    if not relative_path or os.path.isabs(relative_path):
        raise ValueError(f"Invalid checkpoint manifest path: {relative_path!r}.")
    normalized = os.path.normpath(relative_path)
    if normalized == ".." or normalized.startswith(f"..{os.sep}"):
        raise ValueError(f"Checkpoint manifest path escapes latest directory: {relative_path!r}.")
    return os.path.join(checkpoint_dir, normalized)


def validate_latest_state_manifest(
    *,
    checkpoint_dir: str | os.PathLike[str],
    meta: Mapping[str, Any],
    allow_legacy_missing: bool = False,
    verify_hashes: bool = True,
) -> bool:
    """
    Verify every published latest component before any state is deserialized.

    Read the generation's required file set, declared lengths and SHA256
    hashes from meta.json and verify the published components before any
    torch.load. This establishes that independently replaced files belong
    to the expected publication. Legacy checkpoints can be accepted only
    under the explicit compatibility policy, without manifest-backed
    mixed-generation integrity.
    """

    checkpoint_dir_str = os.fspath(checkpoint_dir)
    manifest = meta.get("state_manifest")
    if manifest is None:
        if allow_legacy_missing:
            logger.warning(
                "Explicitly allowing legacy checkpoint without state_manifest; component generation integrity "
                "cannot be proven before load: %s",
                checkpoint_dir_str,
            )
            return False
        raise ValueError(
            "Legacy latest checkpoint has no state_manifest. Refusing to load potentially mixed-generation state "
            "without the explicit legacy resume opt-in."
        )
    if not isinstance(manifest, Mapping) or int(manifest.get("version", 0)) != 1:
        raise ValueError("Invalid or unsupported latest checkpoint state_manifest.")
    files = manifest.get("files")
    required_files = manifest.get("required_files")
    if not isinstance(files, Mapping) or not isinstance(required_files, list) or not required_files:
        raise ValueError("Latest checkpoint state_manifest requires non-empty files and required_files.")
    if set(str(name) for name in required_files) != set(str(name) for name in files):
        raise ValueError("Latest checkpoint state_manifest files/required_files do not match exactly.")

    # Verify every listed component against the generation manifest before applying any state to the model.
    for relative_path in sorted(str(name) for name in required_files):
        entry = files.get(relative_path)
        if not isinstance(entry, Mapping):
            raise ValueError(f"Missing state_manifest entry for {relative_path!r}.")
        path = _safe_manifest_path(checkpoint_dir_str, relative_path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint state_manifest component is missing: {path}.")
        actual_size = int(os.path.getsize(path))
        expected_size = int(entry.get("size", -1))
        if actual_size != expected_size:
            raise ValueError(
                f"Checkpoint state_manifest mismatch for {relative_path}: "
                f"expected size={expected_size}, actual size={actual_size}."
            )
        if verify_hashes:
            actual_sha256, _actual_size = _sha256_and_size(path)
            expected_sha256 = str(entry.get("sha256", "")).lower()
            if actual_sha256 != expected_sha256:
                raise ValueError(
                    f"Checkpoint state_manifest SHA256 mismatch for {relative_path}: "
                    f"expected={expected_sha256}, actual={actual_sha256}."
                )
    return True


def _state_manifest_cache_key(
    *,
    checkpoint_dir: str,
    meta: Mapping[str, Any],
    allow_legacy_missing: bool,
) -> tuple[str, str, bool]:
    # Reuse verification only for the same checkpoint identity and legacy policy.
    manifest_payload = json.dumps(meta.get("state_manifest"), sort_keys=True, separators=(",", ":"))
    identity = hashlib.sha256(
        f"{meta.get('saved_at')!r}|{manifest_payload}".encode("utf-8")
    ).hexdigest()
    return os.path.realpath(checkpoint_dir), identity, bool(allow_legacy_missing)

# ----------------------------------------------------------------------------------------------------------------------
def resolve_checkpoint_every_epochs(train_cfg: Mapping[str, Any], *, phase: str) -> int:
    """Return epoch checkpoint interval; pretrain defaults to 10, finetune to 5."""
    if "checkpoint_every_epochs" in train_cfg:
        return int(train_cfg["checkpoint_every_epochs"])
    return int(CHECKPOINT_EVERY_EPOCHS_BY_PHASE.get(str(phase).lower(), 5))


# ======================================================================================================================
# Public API: save BEST / save LATEST / resume / load BEST
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def save_best(
    run_dir: str,
    model: nn.Module,
    *,
    epoch: int,
    best_val: float,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> None:
    """
    Save a strict best snapshot:
      run_dir/checkpoints/best/
        backbone.pt
        modality_heads.pt
        output_adapters.pt
        meta.json

    Parameters
    ----------
    run_dir : str
        Run directory for best model checkpoint to be saved.
    model : nn.Module
        Best model checkpoint to be saved.
    epoch : int
        Epoch number.
    best_val : float
        Best value.
    extra_meta : Optional[Mapping[str, Any]]
        Additional metadata as mapping (dict).
        Optional. Default: None.

    Returns
    -------
    None

    The caller chooses when a validation improvement warrants a best
    snapshot. Save the model quadruplet and associated metric/epoch metadata;
    optimizer and RNG continuation state belong to latest, not best.
    """

    best_dir = os.path.join(run_dir, "checkpoints", "best")
    os.makedirs(best_dir, exist_ok=True)

    # Best checkpoints carry weights and metric metadata, not optimizer or RNG state.
    save_model_quadruplet(model=model, subdir=best_dir)

    meta = {
        "epoch_best": int(epoch),
        "best_val": float(best_val),
        "saved_at": time.time(),
    }
    if extra_meta:
        meta.update(extra_meta)

    atomic_json_save(obj=meta, path=os.path.join(best_dir, META_FILENAME))


# ----------------------------------------------------------------------------------------------------------------------
def save_epoch_checkpoint(
    run_dir: str,
    model: nn.Module,
    *,
    epoch: int,
    metric: float,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> None:
    """
    Save a model-only epoch snapshot:
      run_dir/checkpoints/epochs/epoch_XXXX/
        token_encoder.pt
        backbone.pt
        modality_heads.pt
        output_adapters.pt
        meta.json

    These checkpoints are intended for analysis/evaluation at fixed epoch intervals,
    not for strict optimizer-state resume.
    """

    epoch_dir = os.path.join(run_dir, "checkpoints", "epochs", f"epoch_{int(epoch):04d}")
    os.makedirs(epoch_dir, exist_ok=True)

    # Periodic snapshots are for historical weight evaluation rather than full-state resume.
    save_model_quadruplet(model=model, subdir=epoch_dir)

    meta = {
        "epoch": int(epoch),
        "metric": float(metric),
        "saved_at": time.time(),
        "resume_state": False,
    }
    if extra_meta:
        meta.update(extra_meta)

    atomic_json_save(obj=meta, path=os.path.join(epoch_dir, META_FILENAME))


# ----------------------------------------------------------------------------------------------------------------------
def save_latest(
    run_dir: str,
    model: nn.Module,
    *,
    optimizer: Optimizer | None,
    scheduler: LRScheduler | None,
    scaler: GradScaler | None,
    epoch: int,
    global_step: int,
    best_val_so_far: float,
    bad_epochs: int,
    extra_meta: Mapping[str, Any] | None = None,
    require_complete_state: bool = False,
) -> None:
    """
    Save a strict "resume point":
      run_dir/checkpoints/latest/
        backbone.pt
        modality_heads.pt
        output_adapters.pt
        optimizer.pt
        scheduler.pt
        scaler.pt
        rng.pt
        meta.json

    Parameters
    ----------
    run_dir : str
        Run directory for latest model checkpoint to be saved.
    model : nn.Module
        Latest model checkpoint to be saved.
    optimizer : Optimizer | None
        Optional optimizer to be saved.
    scheduler : LRScheduler | None
        Optional scheduler to be saved.
    scaler : GradScaler | None,
        Optional scaler to be saved.
    epoch : int
        Epoch number.
    global_step : int
        Global step.
    best_val_so_far : float
        Best achieved loss value.
    bad_epochs : int
        Number of bad epochs.
    extra_meta : Mapping[str, Any] | None
        Optional mapping (dict) with extra metadata.
        Optional. Default: None.

    Returns
    -------
    None

    Publication sequence
    --------------------
    Validate required optimizer/scheduler/scaler and per-rank RNG artifacts
    before replacing any existing component in strict mode. Write all four
    model blocks (including token_encoder.pt) and current training state;
    remove obsolete optional state files. Capture the process RNG state and
    hash the exact required file set, including the rank-specific RNG files
    for a distributed generation. Publish meta.json last as the generation
    manifest. This lets resume detect missing or mixed-generation files
    even though components are replaced individually.
    epoch and global_step are training progress counters; best_val_so_far
    and bad_epochs preserve the metric/early-stop state.
    """

    lat = os.path.join(run_dir, "checkpoints", "latest")
    os.makedirs(name=lat, exist_ok=True)

    meta = {
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_val_so_far": float(best_val_so_far),
        "bad_epochs": int(bad_epochs),
        "saved_at": time.time(),
    }
    if extra_meta:
        meta.update(extra_meta)

    # Validate strict-publish inputs before mutating any existing latest components.
    # Otherwise a failed require_complete_state call can delete optimizer/scheduler/scaler
    # and leave a previously resume-ready latest unusable.
    if require_complete_state:
        missing_inputs: list[str] = []
        if optimizer is None:
            missing_inputs.append("optimizer")
        if scheduler is None or not hasattr(scheduler, "state_dict"):
            missing_inputs.append("scheduler")
        if scaler is None or not hasattr(scaler, "state_dict"):
            missing_inputs.append("scaler")
        if missing_inputs:
            raise ValueError(
                f"Cannot publish strict latest checkpoint; missing required state inputs: {missing_inputs}."
            )
        checkpoint_world_size = int(meta.get("world_size", 1))
        if checkpoint_world_size > 1:
            rng_generation = str(meta.get("rng_generation") or "").strip()
            if not rng_generation:
                raise ValueError("Cannot publish DDP latest checkpoint without rng_generation.")
            for rank in range(checkpoint_world_size):
                relative_path = str(os.path.join("rng", rng_generation, f"rng.rank{rank}.pt"))
                if not os.path.isfile(os.path.join(lat, relative_path)):
                    raise FileNotFoundError(
                        f"Cannot publish DDP latest checkpoint; missing rank RNG component: {relative_path}."
                    )

    # Replace model and training components first, removing obsolete optional state files.
    save_model_quadruplet(model=model, subdir=lat)

    if optimizer is not None:
        atomic_save(obj=optimizer.state_dict(), path=os.path.join(lat, "optimizer.pt"))
    elif os.path.isfile(os.path.join(lat, "optimizer.pt")):
        os.remove(os.path.join(lat, "optimizer.pt"))
    if (scheduler is not None) and hasattr(scheduler, "state_dict"):
        atomic_save(obj=scheduler.state_dict(), path=os.path.join(lat, "scheduler.pt"))
    elif os.path.isfile(os.path.join(lat, "scheduler.pt")):
        os.remove(os.path.join(lat, "scheduler.pt"))
    if (scaler is not None) and hasattr(scaler, "state_dict"):
        atomic_save(obj=scaler.state_dict(), path=os.path.join(lat, "scaler.pt"))
    elif os.path.isfile(os.path.join(lat, "scaler.pt")):
        os.remove(os.path.join(lat, "scaler.pt"))

    atomic_save(obj=capture_rng_state(), path=os.path.join(lat, "rng.pt"))

    component_paths = [
        name for name in _DIFFUSION_LATEST_REQUIRED_FILES if os.path.isfile(os.path.join(lat, name))
    ]
    if require_complete_state:
        missing = [
            name for name in _DIFFUSION_LATEST_REQUIRED_FILES if not os.path.isfile(os.path.join(lat, name))
        ]
        if missing:
            raise FileNotFoundError(f"Cannot publish strict latest checkpoint; missing state components: {missing}.")

    checkpoint_world_size = int(meta.get("world_size", 1))
    if checkpoint_world_size > 1:
        rng_generation = str(meta.get("rng_generation") or "").strip()
        if not rng_generation:
            raise ValueError("Cannot publish DDP latest checkpoint without rng_generation.")
        for rank in range(checkpoint_world_size):
            relative_path = str(os.path.join("rng", rng_generation, f"rng.rank{rank}.pt"))
            if not os.path.isfile(os.path.join(lat, relative_path)):
                raise FileNotFoundError(
                    f"Cannot publish DDP latest checkpoint; missing rank RNG component: {relative_path}."
                )
            component_paths.append(relative_path)

    # Hash the files that constitute this generation; metadata is the final publication marker.
    manifest_files: dict[str, dict[str, Any]] = {}
    for relative_path in sorted(component_paths):
        sha256, size = _sha256_and_size(os.path.join(lat, relative_path))
        manifest_files[relative_path] = {"sha256": sha256, "size": int(size)}
    meta["state_manifest"] = {
        "version": 1,
        "required_files": sorted(component_paths),
        "files": manifest_files,
    }

    atomic_json_save(obj=meta, path=os.path.join(lat, META_FILENAME))


def save_rank_rng_state(
    run_dir: str,
    *,
    rank: int,
    epoch: int,
    global_step: int,
    generation: str,
) -> str:
    """Persist the calling DDP rank's RNG state alongside ``checkpoints/latest``."""

    rank = int(rank)
    if rank < 0:
        raise ValueError(f"rank must be >= 0, got {rank}.")
    generation = str(generation).strip()
    if not generation or generation in {".", ".."} or os.path.basename(generation) != generation:
        raise ValueError(f"generation must be one safe path component, got {generation!r}.")
    # Each rank writes an independent RNG file under the shared generation identifier.
    path = os.path.join(run_dir, "checkpoints", "latest", "rng", generation, f"rng.rank{rank}.pt")
    atomic_save(
        obj={
            "rank": rank,
            "epoch": int(epoch),
            "global_step": int(global_step),
            "generation": generation,
            "rng_state": capture_rng_state(),
        },
        path=path,
    )
    return path


# ----------------------------------------------------------------------------------------------------------------------
def resume_from_latest(
    run_dir: str,
    model: nn.Module,
    *,
    optimizer: Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    scaler: GradScaler | None = None,
    map_location: Callable | torch.device | str | dict[str, str] | None = "cpu",
    load_model: bool = True,
    rng_rank: int | None = None,
    allow_legacy_ddp_rng_resume: bool = False,
    allow_legacy_state_manifest: bool = True,
    skip_rng: bool = False,
):
    """
    Strict resume of the *same* run.

    The train loop decides whether resume is allowed (train.resume = true).

    Restores:
      - model quadruplet (token encoder, backbone, heads, adapters) [if load_model=True]
      - optimizer / scheduler / scaler states
      - RNG state (unless skip_rng or meta.fresh_stage_optimizer)
      - meta.json (epoch, best_val_so_far, etc.)

    Parameters
    ----------

    run_dir : str
        Target run directory.
    model : nn.Module
        Model to be resumed from latest.
    optimizer : Optimizer | None
        Optional optimizer to be loaded.
        Optional. Default: None.
    scheduler : LRScheduler | None
        Optional scheduler to be loaded.
        Optional. Default: None.
    scaler : GradScaler | None,
        Optional scaler to be loaded.
        Optional. Default: None.
    map_location : Callable | torch.device | str | dict[str, str] | None
        Same as `map_location` parameter of `torch.load()`.
        Optional. Default: "cpu".
    load_model : bool
        If False, skip loading model weights (useful when model was already loaded and only optimizer/scheduler/scaler
        state needs to be restored).
        Optional. Default: True.
    rng_rank : int | None
        DDP rank whose ``rng.rank<N>.pt`` state must be restored. Legacy checkpoints
        without a per-rank RNG/world-size contract are rejected because exact DDP
        continuation cannot be reconstructed from one shared RNG state.
        Optional. Default: None.
    allow_legacy_ddp_rng_resume : bool
        Explicitly allow a non-bit-exact legacy DDP continuation. The shared RNG
        checkpoint is deterministically forked by rank and marked in returned metadata.
        Optional. Default: False.
    allow_legacy_state_manifest : bool
        Explicitly allow a legacy latest checkpoint that predates component hashes.
        Existing files are still loaded strictly, but mixed-generation integrity cannot
        be established before deserialization. This defaults to True for backward
        compatibility with checkpoint callers that explicitly support old formats; GenToka resume
        passes its fail-closed policy explicitly. Optional. Default: True.
    skip_rng : bool
        Skip restoring RNG state. Also auto-enabled when meta contains
        ``fresh_stage_optimizer=true`` (stage-advance rewind into a new LR schedule).
        Optional. Default: False.

    Raises
    ------
    FileNotFoundError
        If no 'latest' checkpoint found under `run_dir`/checkpoints.
        If no metadata file 'meta.json' found under `run_dir`/checkpoints/latest.
    ValueError
        If failed to parse resume metadata 'meta.json' found under `run_dir`/checkpoints/latest.
        If loaded metadata from `run_dir`/checkpoints/latest/meta.json is not a dictionary.

    Notes
    -----
    This function expects run_dir/checkpoints/latest/meta.json to be valid JSON. If it is missing or corrupted, resume
    fails explicitly.

    Resume assumes the caller already constructed the same model architecture
    and compatible optimizer/scheduler layout. Before restoring model or
    training state, validate the file manifest. Load the requested model and
    optimizer-related components, then RNG according to rank/generation
    and fresh-stage policy. The returned metadata provides the caller's
    epoch/global-step cursor and best-metric state. Unlike warm-start, this
    operation is not intended to transfer overlapping signals into a new
    task with a different registry.
    """

    # ..................................................................................................................
    def _maybe_load(
        obj: nn.Module
        | torch.optim.Optimizer
        | torch.optim.lr_scheduler.LRScheduler
        | torch.cuda.amp.GradScaler
        | None,
        filename: str,
    ) -> None:
        """
        If possible, load the passed object's state dict.

        Parameters
        ----------
        obj : nn.Module | Optimizer | LRScheduler | GradScaler | None
            Optional object with a `load_state_dict` method.
        filename : str
            Target filename.

        Returns
        -------
        None

        """

        if obj is None:
            return
        p = os.path.join(lat, filename)
        if not os.path.isfile(p):
            raise FileNotFoundError(
                f"Strict resume requires {filename!r} because a corresponding stateful object was provided: {p}."
            )
        state = torch_load_full(path=p, map_location=map_location)
        obj.load_state_dict(state_dict=state)

    # ..................................................................................................................

    lat = os.path.join(run_dir, "checkpoints", "latest")
    if not os.path.isdir(lat):
        raise FileNotFoundError(f"No 'latest' checkpoint found: {lat}.")

    # Load metadata FIRST so that a corrupted meta.json cannot leave the model partially resumed while the caller falls
    # back to "start from scratch".
    meta_path = os.path.join(lat, META_FILENAME)
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing resume metadata file: {meta_path}.")

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"Failed to parse resume metadata (expected JSON): {meta_path}.") from e

    if not isinstance(meta, dict):
        raise ValueError(f"Invalid resume metadata (expected a dict): {meta_path}.")
    # Model and optimizer restores share the cached manifest validation for this checkpoint generation.
    manifest_cache_key = _state_manifest_cache_key(
        checkpoint_dir=lat,
        meta=meta,
        allow_legacy_missing=allow_legacy_state_manifest,
    )
    if manifest_cache_key in _STATE_MANIFEST_VALIDATION_CACHE:
        manifest_exact = _STATE_MANIFEST_VALIDATION_CACHE[manifest_cache_key]
    else:
        manifest_exact = validate_latest_state_manifest(
            checkpoint_dir=lat,
            meta=meta,
            allow_legacy_missing=allow_legacy_state_manifest,
            verify_hashes=True,
        )
        _STATE_MANIFEST_VALIDATION_CACHE[manifest_cache_key] = bool(manifest_exact)
    meta["_resume_state_manifest_exact"] = bool(manifest_exact)

    # Now restore the model + training state.
    if load_model:
        load_model_quadruplet(
            model=model,
            subdir=lat,
            map_location=map_location,
            strict_token=True,
            strict_backbone=True,
            strict_heads=True,
            strict_adapters=True,
        )

    _maybe_load(obj=optimizer, filename="optimizer.pt")
    _maybe_load(obj=scheduler, filename="scheduler.pt")
    _maybe_load(obj=scaler, filename="scaler.pt")

    # A deliberate stage transition can rebuild optimizer and RNG state rather than continue the old stage.
    skip_rng_effective = bool(skip_rng) or bool(meta.get("fresh_stage_optimizer", False))
    rng_file = os.path.join(lat, "rng.pt")
    rank_rng_exact = rng_rank is None
    rng_payload: Any | None = None
    rng_mode = "single_shared_exact"
    legacy_rng_fork = False
    legacy_fork_seed: int | None = None

    if skip_rng_effective:
        # Stage-advance rewinds keep rng.pt only to satisfy the resume file-presence check.
        rank_rng_exact = False
        rng_mode = "fresh_stage"
        if not os.path.isfile(rng_file):
            raise FileNotFoundError(f"Strict resume requires RNG state placeholder: {rng_file}.")
    else:
        if rng_rank is not None:
            checkpoint_world_size = meta.get("world_size")
            if checkpoint_world_size is None:
                if not allow_legacy_ddp_rng_resume:
                    raise ValueError(
                        "Legacy DDP checkpoint has no world_size/per-rank RNG contract. Exact DDP resume is impossible. "
                        "Re-run with the explicit legacy DDP RNG opt-in only if non-bit-exact continuation is acceptable."
                    )
                legacy_rng_fork = True
                rank_rng_exact = False
                rng_mode = "legacy_deterministic_fork"
            else:
                checkpoint_world_size = int(checkpoint_world_size)
                if int(rng_rank) < 0 or int(rng_rank) >= checkpoint_world_size:
                    raise ValueError(
                        f"Requested rng_rank={int(rng_rank)} is outside checkpoint world_size={checkpoint_world_size}."
                    )
                generation = str(meta.get("rng_generation") or "").strip()
                if not generation:
                    raise ValueError(
                        "DDP checkpoint records world_size but is missing rng_generation; exact resume is impossible."
                    )
                if generation in {".", ".."} or os.path.basename(generation) != generation:
                    raise ValueError(f"Checkpoint rng_generation is not a safe path component: {generation!r}.")
                ranked_rng_file = os.path.join(lat, "rng", generation, f"rng.rank{int(rng_rank)}.pt")
                if not os.path.isfile(ranked_rng_file):
                    raise FileNotFoundError(
                        f"DDP checkpoint declares world_size={checkpoint_world_size}, rng_generation={generation!r} "
                        f"but is missing per-rank RNG state: {ranked_rng_file}."
                    )
                rng_file = ranked_rng_file
                rank_rng_exact = True
                rng_mode = "rank_exact"
        if not os.path.isfile(rng_file):
            raise FileNotFoundError(f"Strict resume requires RNG state: {rng_file}.")
        # RNG tensors are host state even when model/optimizer tensors resume
        # directly onto CUDA.  Mapping torch_cpu to the training device makes
        # torch.set_rng_state reject an otherwise valid checkpoint.
        rng_payload = torch_load_full(path=rng_file, map_location="cpu")
        if rng_rank is not None and not legacy_rng_fork:
            if not isinstance(rng_payload, Mapping) or "rng_state" not in rng_payload:
                raise ValueError(f"Invalid per-rank RNG checkpoint payload: {rng_file}.")
            expected_rng_meta = {
                "rank": int(rng_rank),
                "epoch": int(meta.get("epoch", -1)),
                "global_step": int(meta.get("global_step", -1)),
                "generation": str(meta.get("rng_generation") or ""),
            }
            for key, expected in expected_rng_meta.items():
                actual_raw = rng_payload.get(key, -1)
                actual = str(actual_raw) if key == "generation" else int(actual_raw)
                if actual != expected:
                    raise ValueError(
                        f"Per-rank RNG checkpoint mismatch for {key}: rng file={actual}, meta.json={expected} "
                        f"({rng_file})."
                    )
            rng_payload = rng_payload["rng_state"]
        restore_rng_state(
            state=rng_payload,
            strict=True,
        )
        if legacy_rng_fork:
            with open(rng_file, "rb") as f:
                legacy_fork_seed = fork_rng_for_rank(
                    checkpoint_bytes=f.read(),
                    rank=int(rng_rank),
                )
    meta["_resume_rank_rng_exact"] = bool(rank_rng_exact)
    meta["_resume_rng_file"] = os.path.basename(rng_file)
    meta["_resume_rng_mode"] = rng_mode
    if legacy_fork_seed is not None:
        meta["_resume_rng_fork_seed"] = int(legacy_fork_seed)

    start_epoch = int(meta.get("epoch", 0)) + 1
    best_val = float(meta.get("best_val_so_far", float("inf")))

    return start_epoch, best_val, meta


# ----------------------------------------------------------------------------------------------------------------------
def load_checkpoint_weights(
    run_dir: str,
    model: nn.Module,
    *,
    prefer: str = "latest",
    map_location: Callable | torch.device | str | dict[str, str] | None = "cpu",
) -> tuple[int, float, dict[Any, Any]]:
    """
    Load model weights for evaluation from ``checkpoints/best`` or ``checkpoints/latest``.

    Parameters
    ----------
    prefer : str
        ``best`` or ``latest``. The requested checkpoint is required.
    """

    ckpt = resolve_checkpoint_dir(run_dir, prefer=prefer)
    if ckpt is None:
        raise FileNotFoundError(f"Missing {prefer} checkpoint under {run_dir}/checkpoints.")

    ckpt = cast(str, ckpt)
    load_model_quadruplet(
        model=model,
        subdir=ckpt,
        map_location=map_location,
        strict_token=True,
        strict_backbone=True,
        strict_heads=True,
        strict_adapters=True,
    )

    meta_path = os.path.join(ckpt, META_FILENAME)
    meta = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)
        except (OSError, JSONDecodeError):
            meta = {}

    epoch_best = int(meta.get("epoch_best", meta.get("epoch", -1)))
    best_val = float(meta.get("best_val", meta.get("best_val_so_far", meta.get("metric", float("inf")))))

    return epoch_best, best_val, meta


# ----------------------------------------------------------------------------------------------------------------------
def load_best_weights(
    run_dir: str,
    model: nn.Module,
    *,
    map_location: Callable | torch.device | str | dict[str, str] | None = "cpu",
) -> tuple[int, float, dict[Any, Any]]:
    """
    Load the best checkpoint for evaluation.

    Parameters
    ----------
    run_dir : str
        Run directory for best weights to be loaded.
    model : nn.Module
        Target model.
    map_location : Callable | torch.device | str | dict[str, str] | None
        Same as `map_location` parameter of `torch.load()`.
        Optional. Default: "cpu".

    Returns
    -------
    tuple[int, float, dict[Any, Any]]
        Tuple (epoch_best, best_val, meta) from checkpoints/best.
        The best checkpoint must exist; latest is not used as a fallback.

    """

    return load_checkpoint_weights(
        run_dir=run_dir,
        model=model,
        prefer="best",
        map_location=map_location,
    )
