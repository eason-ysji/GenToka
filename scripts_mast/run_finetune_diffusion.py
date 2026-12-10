"""Fit the conditional diffusion model to the inputs and outputs of one MAST task.

Initialization
--------------
Scratch constructs the model from the task configuration. A GenToka warm start
uses the source architecture and loads compatible pretrained parts. Both resolve
the downstream signal registry and codecs before constructing the model. This
order matters when, for example, a downstream task adds an output signal whose
coefficient vector has a different width from any pretrained output.

Two kinds of saved state
------------------------
The task definition specifies what is observed and what is generated. The run
snapshot records the resolved configuration and per-signal representation.
The checkpoint holds learned weights and the state needed to continue training.
On resume, the weight source is the downstream run itself.

Training flow
-------------
main() resolves the split and task-specific policy, opens the shot readers,
then resolves signal IDs and coefficient indices. build_window_data supplies
train and validation batches keyed by those IDs. train_diffusion applies the
stage freeze flags and learning rates. In the standard two-stage run the first
stage trains the signal interfaces with the backbone frozen. The second trains
the backbone and output adapters with the context token encoder frozen.
"""

from __future__ import annotations

import argparse
from paper_recipe import apply_paper_recipe
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from mmt.diffusion import train_diffusion
from mmt.data import build_codecs, build_signal_specs
from mmt.data.embeddings.codec_utils import infer_hw_from_values_shape
from mmt.utils.distributed import barrier, cleanup_distributed, is_distributed, is_rank0
from mmt.utils import sdpa_math_only_ctx, validate_config
from mmt.utils.paths import REPO_ROOT

from mast_utils import (
    apply_cache_limits,
    apply_val_cache_limit_for_sampled_validation,
    apply_finetune_validation_defaults,
    apply_local_data_overrides,
    build_diffusion_model,
    build_mast_datasets,
    build_signals_by_role_from_task_definition,
    build_window_data,
    ensure_diffusion_config,
    extract_signal_stats,
    force_diffusion_backbone_config,
    inherit_diffusion_config_from_source,
    init_run_context,
    load_experiment_config,
    load_task_definition,
    resolve_finetune_embeddings,
    resolve_resume_finetune_embeddings,
    warmstart_diffusion_model,
)
from mast_utils.diffusion_resume import build_diffusion_validation_contract, validate_diffusion_resume_cli
from mast_utils.embedding_resolution import save_config_snapshot
from mast_utils.inverse_control.provenance import (
    attach_inverse_contract_snapshot,
    write_inverse_contract_artifact,
)
from mast_utils.inverse_control.run_provenance import (
    validate_inverse_finetune_source_split,
    write_inverse_run_provenance,
)
from mast_utils.inverse_control.runtime_v2 import (
    apply_v2_inverse_axes,
    build_v2_inverse_smoke_shot_filter,
    resolve_v2_task_revision,
)
from mast_utils.local_zarr_shots import resolve_smoke_shot_subset


def _optional_int(value: str) -> int | None:
    text = str(value).strip().lower()
    if text in {"none", "null", "-1"}:
        return None
    return int(text)


def _set_all_stage_epochs(cfg_train: dict[str, Any], epochs: int) -> None:
    for stage in cfg_train.get("stages", []):
        stage["epochs"] = int(epochs)


def _multiply_stage_epochs(cfg_train: dict[str, Any], multiplier: float) -> None:
    for stage in cfg_train.get("stages", []):
        stage["epochs"] = max(1, int(round(int(stage["epochs"]) * float(multiplier))))


def _apply_val_sample_windows(cfg_mmt, windows: int) -> None:
    validation_cfg = cfg_mmt.raw.setdefault("diffusion", {}).setdefault("validation", {})
    validation_cfg["sampled_nrmse_windows"] = int(windows)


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


def _output_native_shapes(
    output_specs,
    dict_task_metadata: dict[str, Any],
    codecs,
    *,
    output_space: str = "dct",
) -> dict[str, tuple[int, ...]]:
    """Map an output name to the grid used to score its decoded window.

    An identity-coded output, such as the disruption risk scalar, carries its
    own native shape. For a DCT output, coeff_shape gives the full transform
    grid into which the retained coefficients are scattered. If that shape is
    unavailable, infer the spatial dimensions and the number of samples from
    the task's diagnostic metadata. Shapes in the result exclude the batch axis.
    """
    shapes: dict[str, tuple[int, ...]] = {}
    output_meta = dict_task_metadata.get("output", {})
    space = str(output_space or "dct").strip().lower()
    for spec in output_specs:
        if getattr(spec, "encoder_name", None) == "identity":
            identity_shape = tuple(int(v) for v in (getattr(spec, "native_shape", ()) or ()))
            if not identity_shape:
                raise ValueError(f"Identity output {spec.name!r} is missing its native_shape.")
            shapes[spec.name] = identity_shape
            continue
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


def _load_resolved_embeddings_from_run_snapshot(
    *,
    cfg_mmt,
    signals_by_role,
    dict_task_metadata: dict[str, Any],
    run_dir: Path,
) -> tuple:
    """Rebuild this worker's signal registry and codecs from the shared run snapshot.

    Rank zero resolves or tunes the embedding configuration and writes it to disk.
    After the barrier, each other rank adopts that configuration and reads the
    ordered coefficient indices from the run's embeddings directory. The returned
    registry supplies the numeric IDs used by both collation and model routing.
    """
    cfg_path = run_dir / f"{run_dir.name}.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Resolved finetune config snapshot not found: {cfg_path}")

    with cfg_path.open(encoding="utf-8") as f:
        resolved_cfg = yaml.safe_load(f) or {}
    if not isinstance(resolved_cfg, dict):
        raise TypeError(f"Resolved finetune config snapshot must contain a mapping: {cfg_path}")

    cfg_mmt.raw.clear()
    cfg_mmt.raw.update(resolved_cfg)
    signal_specs = build_signal_specs(
        embeddings_cfg=cfg_mmt.embeddings,
        signals_by_role=signals_by_role,
        dict_metadata=dict_task_metadata,
        chunk_length_sec=cfg_mmt.preprocess["chunk"]["chunk_length"],
    )
    codecs = build_codecs(signal_specs=signal_specs, config_dir=run_dir / "embeddings")
    return signal_specs, codecs


def _apply_smoke_shot_subset(
    cfg_mmt,
    cfg_task,
    *,
    n_train: int = 2,
    n_val: int = 1,
    n_test: int = 1,
) -> None:
    """Choose small shot lists that still satisfy the selected task.

    Inverse-control tasks filter candidate shots by their data requirements.
    Disruption prediction chooses class-covering shots for validation. Save
    explicit split lists so the downstream loaders can reproduce this subset.
    The per-split window budget is applied separately in _apply_smoke_overrides.
    """
    cfg_data = cfg_mmt.raw.setdefault("data", {})
    if cfg_task.get("task_type") == "disruption_prediction":
        from mast_utils.disruption_prediction.smoke import resolve_disruption_smoke_shots

        resolved = resolve_disruption_smoke_shots(cfg_mmt, cfg_task, n_train=n_train)
        n_val = 2
    else:
        shot_filter = build_v2_inverse_smoke_shot_filter(cfg_mmt, cfg_task)
        resolved = resolve_smoke_shot_subset(
            cfg_data,
            experiment_seed=int(cfg_mmt.seed),
            n_train=n_train,
            n_val=n_val,
            n_test=n_test,
            shot_filter=shot_filter,
        )
    if resolved is None:
        return
    train, val, test = resolved
    if len(train) < n_train or len(val) < n_val:
        raise RuntimeError(
            "Diffusion smoke split lacks structurally eligible shots: "
            f"train={len(train)}/{n_train}, val={len(val)}/{n_val}."
        )

    cfg_data["discover_shots_from_local_zarr"] = False
    cfg_data["frozen_split_allow_subset"] = True
    cfg_data["explicit_shots_train"] = train
    cfg_data["explicit_shots_val"] = val
    cfg_data["explicit_shots_test"] = test


def _apply_smoke_overrides(cfg_mmt, cfg_task) -> None:
    """Run one epoch per stage on a small sample through the normal training path.

    Ordinary tasks cap the number of accepted windows. Group 6 keeps the window
    sequences of the selected shots intact so validation sees the expected cuts.
    A batch size of four and a single loader process limit startup costs.
    """
    cfg_mmt.raw.setdefault("runtime", {})["smoke"] = True
    _apply_smoke_shot_subset(cfg_mmt, cfg_task)
    # Limit fitting work while preserving the task-specific codec configuration.
    cfg_tune = cfg_mmt.raw.setdefault("embeddings", {}).setdefault("tune_embeddings", {})
    cfg_tune["n_shots"] = 2
    cfg_tune["max_windows"] = 32
    if cfg_task.get("task_type") == "disruption_prediction":
        cache_cfg = cfg_mmt.raw.setdefault("data", {}).setdefault("cache", {})
        cache_cfg["num_workers"] = 0
        cache_cfg["max_windows"] = {"train": None, "val": None}
        # A previously configured stratified validation budget would still
        # truncate the class-complete smoke shots even with an unbounded max.
        cache_cfg.pop("window_selection", None)
    else:
        apply_cache_limits(cfg_mmt, train_max=8, val_max=8, cache_workers=0)
        _apply_val_sample_windows(cfg_mmt, 8)
        apply_val_cache_limit_for_sampled_validation(cfg_mmt, explicit_val_max=8)
    cfg_mmt.raw.setdefault("loader", {})["batch_size"] = 4
    cfg_mmt.raw.setdefault("loader", {})["num_workers"] = 0
    _set_all_stage_epochs(cfg_mmt.raw.setdefault("train", {}), 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run diffusion finetuning for a given task.")
    parser.add_argument("--task", type=str, required=True, help="Downstream task ID, e.g. task_1-1.")
    parser.add_argument("--profile", choices=("standard", "paper-large"), default=None, help="Training recipe (default: standard).")
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=None, help="Materialize window cache before training/eval (default: off).")
    parser.add_argument("--init", type=str, default="warmstart", choices=("warmstart", "scratch"))
    parser.add_argument("--model", type=str, default=None, help="Name of the pretrained run under runs/ for warm-start initialization.")
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--emb-profile", type=str, default="dct3d")
    parser.add_argument("--cuda-device", type=int, default=None, metavar="N")
    parser.add_argument(
        "--task-revision",
        type=str,
        default=None,
        help="Group 5 task definition version.",
    )
    parser.add_argument(
        "--policy-id",
        type=str,
        default=None,
        help="Identifier of the Group 5 inverse-control policy.",
    )
    parser.add_argument(
        "--goal-variant",
        choices=("real",),
        default=None,
        help="Use the measured plasma response aligned to the control window.",
    )

    parser.add_argument("--local-path", type=str, default=None, help="Directory containing one Zarr store per shot.")
    parser.add_argument("--split-manifest-path", type=str, default=None)
    parser.add_argument(
        "--embedding-source-run",
        type=str,
        default=None,
        help="Reuse DCT3D embedding artifacts from this run while keeping --model as the weight warm-start source.",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Set every finetune stage to this epoch count.")
    parser.add_argument(
        "--epoch-multiplier",
        type=float,
        default=None,
        help="Multiply each configured stage epoch count.",
    )
    parser.add_argument("--batches-per-epoch", type=int, default=None)
    parser.add_argument("--val-batches", type=int, default=None)
    parser.add_argument("--tune-codecs", action="store_true", help="Fit DCT ranks on the training set. The default uses the packaged coefficient indices.")
    parser.add_argument("--cache-workers", type=int, default=None)
    parser.add_argument("--cache-train-max", type=_optional_int, default=None)
    parser.add_argument("--cache-val-max", type=_optional_int, default=None)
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
    parser.add_argument("--smoke", action="store_true")

    return parser.parse_args()


def main() -> None:
    """Coordinate configuration, data preparation, weight transfer and optimization.

    The run ID derives from the task, initialization and tag. Keep it consistent
    on resume. For a new run, task-specific split/label information and resolved
    codecs are recorded before train_diffusion starts. These records are read by
    the evaluation entrypoint together with the chosen model checkpoint.
    """
    args = parse_args()
    if args.tune_codecs and (args.resume or args.embedding_source_run is not None):
        raise ValueError("--tune-codecs cannot be combined with --resume or --embedding-source-run.")
    if args.allow_legacy_ddp_rng_resume and not args.resume:
        raise ValueError("--allow-legacy-ddp-rng-resume requires --resume.")
    if args.allow_legacy_state_manifest and not args.resume:
        raise ValueError("--allow-legacy-state-manifest requires --resume.")
    tag = args.tag or ("diffusion_smoke" if args.smoke else ("diffusion-paper-large" if args.profile == "paper-large" else "diffusion"))
    if args.model is None:
        args.model = "gentoka-pretrain" + ("-paper-large" if args.profile == "paper-large" else "")
    # Scratch builds from the downstream model config. A warm start also needs
    # the pretraining run to recover the architecture and initialize matching weights.
    model_arg = None if args.init == "scratch" else args.model

    cfg_mmt = load_experiment_config(
        task=args.task,
        phase="finetune",
        embeddings_profile=args.emb_profile,
        model=model_arg,
        tag=tag,
        finetune_init=args.init,
        resume=args.resume,
        allow_legacy_ddp_rng_resume=args.allow_legacy_ddp_rng_resume,
        allow_legacy_state_manifest=args.allow_legacy_state_manifest,
    )
    task_revision = resolve_v2_task_revision(
        cfg_mmt,
        args.task_revision,
        resume=args.resume,
    )
    cfg_task = load_task_definition(task_key=args.task, revision=task_revision)
    apply_v2_inverse_axes(
        cfg_mmt,
        cfg_task,
        policy_id=args.policy_id,
        goal_variant=args.goal_variant,
        resume=args.resume,
    )
    if args.resume:
        validate_diffusion_resume_cli(cfg_mmt, args, phase="finetune")
    else:
        cfg_mmt.raw["paper_recipe"] = apply_paper_recipe(cfg_mmt, phase="finetune", task=args.task, profile=args.profile or "standard")
        cache_cfg = cfg_mmt.raw.setdefault("data", {}).setdefault("cache", {})
        cache_cfg["enable"] = bool(args.cache)
        cache_cfg.setdefault("persistent", {}).update(enable=bool(args.cache), write="sync" if args.cache else "none")
        apply_local_data_overrides(
            cfg_mmt,
            local_path=args.local_path,
            split_manifest_path=args.split_manifest_path,
        )
        inherit_diffusion_config_from_source(cfg_mmt)
        force_diffusion_backbone_config(cfg_mmt)
        ensure_diffusion_config(cfg_mmt)
        # Codec indices determine input/output coordinates for this downstream task.
        # Both initializations need them, including Scratch with random model weights.
        if not args.tune_codecs:
            cfg_emb = cfg_mmt.raw.setdefault("embeddings", {})
            asset_variant = "Scratch" if args.init == "scratch" else "GenToka"
            source = args.embedding_source_run or str(REPO_ROOT / "paper_assets/codecs" / asset_variant / args.task)
            cfg_emb["mode"] = "source"
            cfg_emb["source_run_dir"] = str(_resolve_run_dir(source))
            if args.smoke and args.embedding_source_run is None:
                norm_source = Path(source) / "diffusion_output_normalizer.pt"
                if norm_source.is_file():
                    cfg_mmt.raw["diffusion"]["output_normalization"]["source_path"] = str(norm_source)
            roles_cfg = cfg_emb.setdefault("tune_embeddings", {}).setdefault("roles", {})
            for role in ("input", "actuator", "output"):
                roles_cfg[role] = False
        apply_cache_limits(
            cfg_mmt,
            train_max=args.cache_train_max,
            val_max=args.cache_val_max,
            cache_workers=args.cache_workers,
        )
        if args.batch_size is not None:
            cfg_mmt.raw["loader"]["batch_size"] = int(args.batch_size)
        if args.batches_per_epoch is not None:
            cfg_mmt.raw["loader"]["batches_per_epoch"] = int(args.batches_per_epoch)
        if args.val_batches is not None:
            cfg_mmt.raw["loader"]["val_batches_per_epoch"] = int(args.val_batches)
        if args.epochs is not None:
            _set_all_stage_epochs(cfg_mmt.raw["train"], int(args.epochs))
        if args.epoch_multiplier is not None:
            if args.epochs is not None:
                raise ValueError("--epochs and --epoch-multiplier are mutually exclusive.")
            _multiply_stage_epochs(cfg_mmt.raw["train"], float(args.epoch_multiplier))
        val_windows = os.environ.get("GENTOKA_DIFFUSION_VAL_SAMPLE_WINDOWS")
        if val_windows is not None:
            _apply_val_sample_windows(cfg_mmt, int(val_windows))
        apply_val_cache_limit_for_sampled_validation(cfg_mmt, explicit_val_max=args.cache_val_max)
        val_every_epochs = os.environ.get("GENTOKA_DIFFUSION_VAL_EVERY_EPOCHS")
        if val_every_epochs is not None and str(val_every_epochs).strip():
            cfg_mmt.raw.setdefault("diffusion", {}).setdefault("validation", {})["every_epochs"] = max(
                1, int(val_every_epochs)
            )
        else:
            apply_finetune_validation_defaults(cfg_mmt)
        if args.smoke:
            _apply_smoke_overrides(cfg_mmt, cfg_task)

    validate_config(cfg=cfg_mmt)
    if args.resume and cfg_task.get("task_type") == "disruption_prediction":
        from mast_utils.disruption_prediction.provenance import (
            validate_disruption_resume_contract,
        )

        validate_disruption_resume_contract(
            cfg_mmt=cfg_mmt,
            cfg_task=cfg_task,
            run_dir=Path(cfg_mmt.paths["run_dir"]),
        )
    if args.cuda_device is not None:
        cfg_mmt.raw["cuda_device"] = int(args.cuda_device)

    if cfg_mmt.raw.get("data", {}).get("frozen_split_protocol") is not None:
        validate_inverse_finetune_source_split(cfg_mmt=cfg_mmt)

    # Record the task's signal roles and data protocol before building the shot readers.
    # Evaluation checks these records against the training run.
    device, _ = init_run_context(cfg_mmt=cfg_mmt, phase="finetune")
    if cfg_task.get("task_type") == "inverse_control" or cfg_task.get("inverse_control") is not None:
        if not args.resume:
            attach_inverse_contract_snapshot(cfg_mmt, cfg_task)
    elif cfg_task.get("task_type") == "disruption_prediction":
        from mast_utils.disruption_prediction.provenance import attach_disruption_contract_snapshot

        if not args.resume:
            attach_disruption_contract_snapshot(cfg_mmt, cfg_task)
    dict_task_metadata, mast_dataset_train, mast_dataset_val, _mast_test = build_mast_datasets(
        cfg_task=cfg_task,
        cfg_data=cfg_mmt.data,
        phase="finetune",
        experiment_seed=int(cfg_mmt.seed),
        inverse_control_cfg=cfg_mmt.raw.get("inverse_control"),
    )
    signals_by_role = build_signals_by_role_from_task_definition(
        cfg_task=cfg_task,
        dict_metadata=dict_task_metadata,
    )

    run_dir = Path(cfg_mmt.paths["run_dir"])

    resolve_embeddings = resolve_resume_finetune_embeddings if args.resume else resolve_finetune_embeddings

    # Rank zero resolves and records one set of codecs. Each other rank reads
    # that snapshot so the signal IDs and coefficient order agree across workers.
    if is_distributed():
        if is_rank0():
            signal_specs, codecs = resolve_embeddings(
                cfg_mmt=cfg_mmt,
                signals_by_role=signals_by_role,
                dict_task_metadata=dict_task_metadata,
                run_dir=run_dir,
                cfg_task=cfg_task,
            )
        barrier()
        if not is_rank0():
            signal_specs, codecs = _load_resolved_embeddings_from_run_snapshot(
                cfg_mmt=cfg_mmt,
                signals_by_role=signals_by_role,
                dict_task_metadata=dict_task_metadata,
                run_dir=run_dir,
            )
        barrier()
    else:
        signal_specs, codecs = resolve_embeddings(
            cfg_mmt=cfg_mmt,
            signals_by_role=signals_by_role,
            dict_task_metadata=dict_task_metadata,
            run_dir=run_dir,
            cfg_task=cfg_task,
        )
    if isinstance(cfg_mmt.raw.get("inverse_control"), Mapping) and is_rank0():
        write_inverse_contract_artifact(
            run_dir=run_dir,
            inverse_cfg=cfg_mmt.raw["inverse_control"],
        )
        if not args.resume:
            write_inverse_run_provenance(
                cfg_mmt=cfg_mmt,
                run_dir=run_dir,
                signal_specs=signal_specs,
            )
    if cfg_task.get("task_type") == "disruption_prediction" and is_rank0():
        from mast_utils.disruption_prediction.provenance import write_disruption_contract_artifact

        write_disruption_contract_artifact(run_dir=run_dir, cfg_mmt=cfg_mmt)
    if args.resume:
        cfg_mmt.raw.setdefault("train", {})["resume"] = True
        cfg_mmt.raw["train"]["allow_legacy_ddp_rng_resume"] = bool(args.allow_legacy_ddp_rng_resume)
        cfg_mmt.raw["train"]["allow_legacy_state_manifest"] = bool(args.allow_legacy_state_manifest)
        cfg_mmt.raw["model_source"] = None
    else:
        if is_rank0():
            save_config_snapshot(
                cfg_mmt=cfg_mmt,
                run_dir=run_dir,
                logger_inst=logging.getLogger("mmt.ConfigLoader"),
            )
        barrier()
    validation_contract = build_diffusion_validation_contract(cfg_mmt.raw)
    signal_stats = extract_signal_stats(dict_metadata=dict_task_metadata)
    output_specs = signal_specs.specs_for_role("output")
    # The model emits vectors keyed by numeric signal ID. Validation needs the
    # matching codec to reconstruct the native array and the signal's statistics
    # to interpret its scale. Join those tables through the task's output names.
    native_eval = {
        "stats": {spec.name: signal_stats[spec.name] for spec in output_specs if spec.name in signal_stats},
        "codecs": {spec.name: codecs[spec.signal_id] for spec in output_specs if spec.signal_id in codecs},
        "id_to_name": {spec.signal_id: spec.name for spec in output_specs},
        "native_shapes": _output_native_shapes(
            output_specs,
            dict_task_metadata,
            codecs,
            output_space=str((cfg_mmt.raw.get("diffusion") or {}).get("output_space", "dct") or "dct"),
        ),
    }

    logging.getLogger("mmt").info("")
    window_data = build_window_data(
        cfg_mmt=cfg_mmt,
        mast_datasets={"train": mast_dataset_train, "val": mast_dataset_val},
        dict_task_metadata=dict_task_metadata,
        cfg_task=cfg_task,
        signal_specs=signal_specs,
        codecs=codecs,
        phase="finetune",
    )

    logging.getLogger("mmt").info("")
    model = build_diffusion_model(cfg_mmt=cfg_mmt, signal_specs=signal_specs, device=device)
    # Warm-start transfers selected weights once. On resume the training loop
    # restores this downstream run's weights, optimizer and position in the stage.
    if args.init == "warmstart" and not args.resume:
        warmstart_diffusion_model(model=model, cfg_mmt=cfg_mmt, device=device)

    logging.getLogger("mmt.DiffusionTrain").info("")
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
                phase="finetune",
            )
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
