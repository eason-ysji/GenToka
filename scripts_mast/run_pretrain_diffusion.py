"""Pretrain GenToka on diagnostic and actuator signals from MAST discharges.

The task definition chooses the signals and the common time window for inputs
and targets. The codec for each signal determines the coefficient dimensions
used by both the window loader and the model. Training saves the signal
encoder and backbone that downstream tasks can use for initialization.

From a discharge to an optimizer step
-------------------------------------
1. Load the shot split and the task's input, actuator and output signal names.
   In the default task the input and target windows cover the same 50 ms.
2. Resolve the per-role signal registry and codecs. A context signal can
   contribute several 5 ms chunks. An output supplies one coefficient vector
   for its target window. The registry fixes the width for each signal ID.
3. Build the loaders and model from that same registry. Within a batch of B
   windows, an available output with width K has a target tensor of shape
   (B, K) and a row mask identifying the windows that contain that signal.
4. Pass loaders and model to train_diffusion. The training loop applies the
   fitted output scales, draws diffusion timesteps and forms the noisy targets.
   Sampled validation uses the codecs and physical statistics assembled here.

Run artifacts
-------------
The run directory holds the resolved YAML, ordered coefficient indices and
checkpoints. A subsequent fine-tuning run needs the saved architecture and
signal definitions to associate the pretrained weights with its own signals.
"""

from __future__ import annotations

import argparse
from paper_recipe import apply_paper_recipe
import logging
import os
from pathlib import Path
from typing import Any

from mmt.diffusion import train_diffusion
from mmt.data.embeddings.codec_utils import infer_hw_from_values_shape
from mmt.models.latte_backbone import resolve_latte_token_backbone_config
from mmt.utils.distributed import barrier, cleanup_distributed, is_rank0
from mmt.utils import sdpa_math_only_ctx, validate_config
from mmt.utils.paths import REPO_ROOT

from mast_utils import (
    apply_val_cache_limit_for_sampled_validation,
    build_diffusion_model,
    build_mast_datasets,
    build_signals_by_role_from_task_definition,
    build_window_data,
    extract_signal_stats,
    init_run_context,
    load_embeddings_overrides,
    load_experiment_config,
    load_task_definition,
    resolve_pretrain_embeddings,
)
from mast_utils.embedding_resolution import (
    save_config_snapshot,
    stage_task_used_dct3d_artifacts_from_source,
)
from mast_utils.local_zarr_shots import ensure_local_zarr_symlink_view, resolve_smoke_shot_subset
from mast_utils.diffusion_resume import build_diffusion_validation_contract, validate_diffusion_resume_cli

DEFAULT_PRETRAIN_EPOCHS = 250


def _apply_smoke_shot_subset(cfg: Any, *, n_train: int = 2, n_val: int = 1, n_test: int = 1) -> None:
    """Select a reproducible set of discharge IDs for the overfitting check.

    The shot resolver returns train, validation and test lists. Store those lists
    in the effective data configuration so a later reader uses exactly these
    discharges. For local data, the symlink view exposes the selected Zarr stores
    under the run's view name. The underlying measurements stay in their data root.
    """

    cfg_data = cfg.raw.setdefault("data", {})
    resolved = resolve_smoke_shot_subset(
        cfg_data,
        experiment_seed=int(cfg.seed),
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
    )
    if resolved is None:
        return

    train, val, test = resolved
    cfg_data["discover_shots_from_local_zarr"] = False
    cfg_data["explicit_shots_train"] = train
    cfg_data["explicit_shots_val"] = val
    cfg_data["explicit_shots_test"] = test

    local_path = cfg_data.get("local_path")
    if local_path:
        view = ensure_local_zarr_symlink_view(
            str(local_path),
            train + val + test,
            view_name=f"{cfg.run_id}_pretrain",
        )
        cfg_data["local_path"] = str(view)


def _optional_int(value: str) -> int | None:
    text = str(value).strip().lower()
    if text in {"none", "null", "-1"}:
        return None
    return int(text)


def _resolve_run_dir(path_like: str) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path.resolve()

    candidates = [
        (REPO_ROOT / path).resolve(),
        (REPO_ROOT / "runs" / path).resolve(),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]


def _first_stage(cfg_train: dict[str, Any]) -> dict[str, Any]:
    stages = cfg_train.get("stages")
    if not isinstance(stages, list) or not stages:
        raise ValueError("Expected train.stages to be a non-empty list.")
    return stages[0]


def _output_native_shapes(
    output_specs,
    dict_task_metadata: dict[str, Any],
    codecs,
    *,
    output_space: str = "dct",
) -> dict[str, tuple[int, ...]]:
    """Return the reconstruction shape for each output, keyed by signal name.

    Model routing uses integer signal IDs. The validation decoder looks up a
    signal by name and needs its full grid to interpret a flat vector. A DCT
    codec supplies that grid directly even when only a subset of coefficients
    was retained. The metadata fallback obtains the spatial axes from
    values_shape and the sample count from window duration / sample period
    (both in seconds). The batch axis is handled separately by the decoder.
    """

    shapes: dict[str, tuple[int, ...]] = {}
    output_meta = dict_task_metadata.get("output", {})
    space = str(output_space or "dct").strip().lower()
    for spec in output_specs:
        if space == "native":
            native_shape = tuple(int(v) for v in (getattr(spec, "native_shape", ()) or ()))
            if native_shape:
                shapes[spec.name] = native_shape
                continue
        codec = codecs.get(spec.signal_id)
        coeff_shape = getattr(codec, "coeff_shape", None) if codec is not None else None
        if coeff_shape is not None:
            shapes[spec.name] = tuple(int(x) for x in coeff_shape)
            continue

        meta = output_meta.get(spec.name, {})
        values_shape = tuple(meta.get("values_shape", ()))
        dt = float(meta["dt"])
        length_sec = float(meta["length_in_seconds"])
        n_samples = max(1, int(round(length_sec / dt)))
        h_native, w_native = infer_hw_from_values_shape(values_shape=values_shape)
        shapes[spec.name] = (int(h_native), int(w_native), int(n_samples))
    return shapes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run diffusion pretraining for a GenToka task.")
    parser.add_argument("--task", type=str, default="pretrain_inputs_actuators_to_inputs_outputs")
    parser.add_argument("--profile", choices=("standard", "paper-large"), default=None, help="Training recipe (default: standard).")
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=None, help="Materialize window cache before training/eval (default: off).")
    parser.add_argument("--emb-profile", type=str, default="dct3d")
    parser.add_argument("--run-id", type=str, default=None, help="Name of the output directory under runs/.")
    parser.add_argument("--local-path", type=str, default=None, help="Directory containing one Zarr store per shot.")
    parser.add_argument("--split-manifest-path", type=str, default=None)
    parser.add_argument(
        "--embedding-source-run",
        type=str,
        default=None,
        help="Reuse DCT3D embedding artifacts from this existing run and skip pretrain DCT tuning.",
    )

    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--tune-codecs", action="store_true", help="Fit DCT ranks on the training set. The default uses the packaged coefficient indices.")
    parser.add_argument("--cache-workers", type=int, default=None)
    parser.add_argument("--cache-train-max", type=_optional_int, default=None)
    parser.add_argument("--cache-val-max", type=_optional_int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--warmup-steps-fraction", type=float, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--allow-legacy-ddp-rng-resume",
        action="store_true",
        help="Allow deterministic per-rank reseeding when a checkpoint lacks per-rank RNG states.",
    )
    parser.add_argument(
        "--allow-legacy-state-manifest",
        action="store_true",
        help="Allow resuming from a checkpoint without component SHA256 hashes.",
    )

    parser.add_argument("--token-lr", type=float, default=None)
    parser.add_argument("--backbone-lr", type=float, default=None)
    parser.add_argument("--output-lr", type=float, default=None)
    parser.add_argument("--modality-heads-lr", type=float, default=None)


    parser.add_argument(
        "--overfit-smoke",
        action="store_true",
        help=(
            "Train on a small set of shots and windows with "
            "dropout disabled for an overfitting check."
        ),
    )
    return parser.parse_args()


def apply_overrides(cfg: Any, args: argparse.Namespace) -> None:
    """Apply runtime choices to the new run's resolved configuration in place.

    main() first applies the batch/LR profile. Explicit CLI values then determine
    the local data source, cache budget and optimizer settings. Batch size counts
    windows globally across devices. The train/val limits count windows in each
    split. The overfitting mode narrows the shot set and disables signal dropout
    so repeated passes can see the same observations.
    """
    raw = cfg.raw
    if args.local_path is not None:
        raw["data"]["local"] = True
        raw["data"]["local_path"] = str(Path(args.local_path).expanduser().resolve())
    if args.split_manifest_path is not None:
        raw["data"].setdefault("local_zarr_split", {})
        raw["data"]["local_zarr_split"]["split_manifest_path"] = str(Path(args.split_manifest_path).expanduser().resolve())

    cache_cfg = raw["data"].setdefault("cache", {})
    cache_cfg["enable"] = bool(args.cache)
    cache_cfg.setdefault("persistent", {}).update(enable=bool(args.cache), write="sync" if args.cache else "none")
    if args.cache_workers is not None:
        cache_cfg["num_workers"] = int(args.cache_workers)
    if (args.cache_train_max is not None) or (args.cache_val_max is not None):
        cache_cfg.setdefault("max_windows", {})
        if args.cache_train_max is not None:
            cache_cfg["max_windows"]["train"] = args.cache_train_max
        if args.cache_val_max is not None:
            cache_cfg["max_windows"]["val"] = args.cache_val_max

    if args.overfit_smoke:
        raw.setdefault("runtime", {})["smoke"] = True
        raw["loader"]["num_workers"] = 0
        _apply_smoke_shot_subset(cfg, n_train=16, n_val=2, n_test=1)
        cache_cfg.setdefault("max_windows", {})
        cache_cfg["max_windows"]["train"] = int(args.cache_train_max or 128)
        cache_cfg["max_windows"]["val"] = int(args.cache_val_max or 32)
        if args.cache_workers is None:
            cache_cfg["num_workers"] = 4
        # Repeated visits to these shots should expose the same conditioning
        # signals. Disable random removal of whole signals and input chunks.
        collate_cfg = raw.setdefault("collate", {})
        collate_cfg["p_drop_inputs"] = 0.0
        collate_cfg["p_drop_inputs_chunks"] = 0.0
        collate_cfg["p_drop_actuators"] = 0.0
        collate_cfg["p_drop_outputs"] = 0.0
        if args.batch_size is None:
            raw["loader"]["batch_size"] = 16

    if args.batch_size is not None:
        raw["loader"]["batch_size"] = int(args.batch_size)
    if args.patience is not None:
        raw["train"]["early_stop"]["patience"] = int(args.patience)
    else:
        # Diffusion pretraining is intended to run the full cosine schedule by default.
        raw["train"]["early_stop"]["patience"] = 0
    if args.resume:
        raw["train"]["resume"] = True

    stage = _first_stage(raw["train"])
    if args.epochs is not None:
        stage["epochs"] = int(args.epochs)
    elif args.overfit_smoke:
        stage["epochs"] = 500
    if args.grad_accum_steps is not None:
        stage["scheduler"]["grad_accum_steps"] = int(args.grad_accum_steps)
    if args.warmup_steps_fraction is not None:
        stage["scheduler"]["warmup_steps_fraction"] = float(args.warmup_steps_fraction)
    elif args.overfit_smoke:
        stage["scheduler"]["warmup_steps_fraction"] = 0.0
        stage_wd = stage["optimizer"]["wd"]
        for key in stage_wd:
            stage_wd[key] = 0.0

    lr_cfg = stage["optimizer"]["lr"]
    if args.token_lr is not None:
        lr_cfg["token_encoder"] = float(args.token_lr)
    if args.backbone_lr is not None:
        lr_cfg["backbone"] = float(args.backbone_lr)
    if args.output_lr is not None:
        lr_cfg["output_adapters"] = float(args.output_lr)
    if args.modality_heads_lr is not None:
        lr_cfg["modality_heads"] = float(args.modality_heads_lr)

    # Architecture, diffusion schedule and validation cadence come from common/pretrain.yaml.
    raw["model"]["backbone"] = resolve_latte_token_backbone_config(raw["model"]["backbone"])
    if args.overfit_smoke:
        raw["diffusion"]["validation"]["sampled_nrmse"] = False
        raw["diffusion"]["validation"]["sampled_nrmse_windows"] = 32
        raw["diffusion"]["validation"]["sampled_nrmse_sample_steps"] = 2

    raw["train"]["save_latest_every_epochs"] = 5
    val_every_epochs = os.environ.get("GENTOKA_DIFFUSION_VAL_EVERY_EPOCHS")
    if val_every_epochs is not None and str(val_every_epochs).strip():
        raw["diffusion"]["validation"]["every_epochs"] = max(1, int(val_every_epochs))
    save_latest_every = os.environ.get("GENTOKA_DIFFUSION_SAVE_LATEST_EVERY_EPOCHS")
    if save_latest_every is not None and str(save_latest_every).strip():
        raw["train"]["save_latest_every_epochs"] = max(1, int(save_latest_every))
    checkpoint_every = os.environ.get("GENTOKA_TRAIN_CHECKPOINT_EVERY_EPOCHS")
    if checkpoint_every is not None and str(checkpoint_every).strip():
        raw["train"]["checkpoint_every_epochs"] = max(1, int(checkpoint_every))


def inherit_pretrain_embeddings_from_source(
    *,
    cfg_mmt: Any,
    source_run: str,
    run_dir: Path,
    signals_by_role: dict[str, Any],
) -> None:
    """Stage the task's codec definitions and ordered indices in its run directory.

    Each rank reads the staged files to construct the same signal registry.
    The learned projection and backbone weights are initialized separately.
    """
    source_run_dir = _resolve_run_dir(source_run)
    source_yaml = source_run_dir / "embeddings" / "dct3d.yaml"
    if not source_yaml.is_file():
        source_yaml = source_run_dir / "dct3d.yaml"
    if not source_yaml.is_file():
        raise FileNotFoundError(f"Cannot reuse embeddings: missing {source_yaml}")

    if is_rank0():
        staged = stage_task_used_dct3d_artifacts_from_source(
            source_run_dir=source_run_dir,
            run_dir=run_dir,
            signals_by_role=signals_by_role,
        )
        if not staged:
            raise FileNotFoundError(f"Cannot reuse embeddings: missing {source_run_dir / 'embeddings'}")

    # Workers need the complete set of indices before resolving codecs or hashing them for the cache.
    barrier()

    inherited_overrides = load_embeddings_overrides(run_dir=run_dir)
    cfg_mmt.raw.setdefault("embeddings", {})
    cfg_mmt.raw["embeddings"]["per_signal_overrides"] = inherited_overrides
    tune_cfg = cfg_mmt.raw["embeddings"].setdefault("tune_embeddings", {})
    roles_cfg = tune_cfg.setdefault("roles", {})
    for role in ("input", "actuator", "output"):
        roles_cfg[role] = False
    cfg_mmt.raw["embeddings"]["source_run_dir"] = str(source_run_dir)

    if is_rank0():
        save_config_snapshot(cfg_mmt=cfg_mmt, run_dir=run_dir, logger_inst=logging.getLogger("mmt.EmbeddingResolution"))
    barrier()


def main() -> None:
    """Assemble the pretraining run and hand its train/val loaders to the optimizer.

    A fresh run resolves its codecs before saving the effective configuration.
    A resumed run loads its snapshot, validates requested overrides and reuses
    its coefficient selection. The validation contract is passed to the training
    loop so the checkpoint can identify the sampling settings used for its metric.
    """
    args = parse_args()
    if args.run_id is None:
        args.run_id = "gentoka-pretrain" + ("-paper-large" if args.profile == "paper-large" else "")
    if args.tune_codecs and (args.resume or args.embedding_source_run is not None):
        raise ValueError("--tune-codecs cannot be combined with --resume or --embedding-source-run.")
    if args.allow_legacy_ddp_rng_resume and not args.resume:
        raise ValueError("--allow-legacy-ddp-rng-resume requires --resume.")
    if args.allow_legacy_state_manifest and not args.resume:
        raise ValueError("--allow-legacy-state-manifest requires --resume.")
    cfg_mmt = load_experiment_config(
        task=args.task,
        phase="pretrain",
        embeddings_profile=args.emb_profile,
        run_id=args.run_id,
        resume=args.resume,
        allow_legacy_ddp_rng_resume=args.allow_legacy_ddp_rng_resume,
        allow_legacy_state_manifest=args.allow_legacy_state_manifest,
    )
    # A resumed model's projection weights already refer to specific coefficient indices.
    if args.resume:
        validate_diffusion_resume_cli(cfg_mmt, args, phase="pretrain")
        roles_cfg = cfg_mmt.raw.setdefault("embeddings", {}).setdefault("tune_embeddings", {}).setdefault("roles", {})
        for role in ("input", "actuator", "output"):
            roles_cfg[role] = False
    else:
        cfg_mmt.raw["paper_recipe"] = apply_paper_recipe(cfg_mmt, phase="pretrain", task=args.task, profile=args.profile or "standard")
        apply_overrides(cfg=cfg_mmt, args=args)
    validate_config(cfg=cfg_mmt)

    run_path = Path(cfg_mmt.paths["run_dir"])
    if not args.resume and (run_path / "checkpoints").exists() and any((run_path / "checkpoints").iterdir()):
        raise FileExistsError(f"Run already has checkpoints: {run_path}. Use --resume or a new run ID/tag.")
    device, _ = init_run_context(cfg_mmt, phase="pretrain")

    # The task specifies the measured signals and time intervals. The experiment
    # config supplies the shot split, storage location and training settings.
    cfg_task = load_task_definition(task_key=args.task)
    dict_task_metadata, mast_dataset_train, mast_dataset_val, _mast_test = build_mast_datasets(
        cfg_task=cfg_task,
        cfg_data=cfg_mmt.data,
        phase="pretrain",
        experiment_seed=cfg_mmt.seed,
    )
    signals_by_role = build_signals_by_role_from_task_definition(
        cfg_task=cfg_task,
        dict_metadata=dict_task_metadata,
    )
    run_dir = Path(cfg_mmt.paths["run_dir"])
    # These files define the coordinates of each signal vector, before any weights are learned.
    source = args.embedding_source_run or str(REPO_ROOT / "paper_assets/codecs/pretrain/GenToka")
    if not args.resume and not args.tune_codecs:
        if args.overfit_smoke and args.embedding_source_run is None and args.task == "pretrain_inputs_actuators_to_inputs_outputs":
            norm_source = Path(source) / "diffusion_output_normalizer.pt"
            if norm_source.is_file():
                cfg_mmt.raw["diffusion"]["output_normalization"]["source_path"] = str(norm_source)
        inherit_pretrain_embeddings_from_source(
            cfg_mmt=cfg_mmt,
            source_run=source,
            run_dir=run_dir,
            signals_by_role=signals_by_role,
        )
    signal_specs, codecs = resolve_pretrain_embeddings(
        cfg_mmt=cfg_mmt,
        signals_by_role=signals_by_role,
        dict_task_metadata=dict_task_metadata,
        run_dir=run_dir,
        cfg_task=cfg_task,
    )
    signal_stats = extract_signal_stats(dict_metadata=dict_task_metadata)
    output_specs = signal_specs.specs_for_role("output")
    output_space = str((cfg_mmt.raw.get("diffusion") or {}).get("output_space", "dct") or "dct")
    # Training compares diffusion targets in coefficient space. Sampled validation
    # decodes predictions into signal coordinates before computing NRMSE.
    native_eval = {
        "stats": {spec.name: signal_stats[spec.name] for spec in output_specs if spec.name in signal_stats},
        "codecs": {spec.name: codecs[spec.signal_id] for spec in output_specs if spec.signal_id in codecs},
        "id_to_name": {spec.signal_id: spec.name for spec in output_specs},
        "native_shapes": _output_native_shapes(
            output_specs, dict_task_metadata, codecs, output_space=output_space
        ),
    }

    logging.getLogger("mmt").info("")
    # A fresh run can bound the number of decoded validation windows here.
    # On resume, that count already belongs to the saved validation protocol.
    val_windows = os.environ.get("GENTOKA_DIFFUSION_VAL_SAMPLE_WINDOWS")
    if val_windows is not None and not args.resume:
        cfg_mmt.raw.setdefault("diffusion", {}).setdefault("validation", {})["sampled_nrmse_windows"] = int(
            val_windows
        )
    if not args.resume:
        apply_val_cache_limit_for_sampled_validation(cfg_mmt, explicit_val_max=args.cache_val_max)
        if is_rank0():
            save_config_snapshot(
                cfg_mmt=cfg_mmt,
                run_dir=run_dir,
                logger_inst=logging.getLogger("mmt.ConfigLoader"),
            )
        barrier()
    # Record the effective window selection alongside checkpoints so validation
    # on resume uses the same cohort that produced the recorded metric.
    validation_contract = build_diffusion_validation_contract(cfg_mmt.raw)
    window_data = build_window_data(
        cfg_mmt=cfg_mmt,
        mast_datasets={"train": mast_dataset_train, "val": mast_dataset_val},
        dict_task_metadata=dict_task_metadata,
        cfg_task=cfg_task,
        signal_specs=signal_specs,
        codecs=codecs,
        phase="pretrain",
    )

    logging.getLogger("mmt.DiffusionTrain").info("")
    model = build_diffusion_model(cfg_mmt=cfg_mmt, signal_specs=signal_specs, device=device)
    try:
        with sdpa_math_only_ctx():
            train_diffusion(
                model=model,
                train_loader=window_data["train"]["loader"],
                val_loader=window_data["val"]["loader"],
                run_dir=cfg_mmt.paths["run_dir"],
                train_cfg=cfg_mmt.train,
                loader_cfg=cfg_mmt.loader,
                diffusion_cfg=cfg_mmt.diffusion,
                validation_contract=validation_contract,
                native_eval=native_eval,
                phase="pretrain",
            )
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
