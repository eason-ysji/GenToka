"""Evaluate a fine-tuned checkpoint using its signal codecs and output scales.

Groups 1–5 decode signal predictions on the test set and aggregate errors by
discharge. Group 6 decodes one risk score per window and reports validation
and test metrics separately. Both paths share the same diffusion sampler.

What a checkpoint must agree with
---------------------------------
The training snapshot supplies the model structure and signal codecs. The chosen
checkpoint also records its diffusion objective, schedule and output-space
metadata. These values determine how to convert a model prediction at a given
timestep into the next DDIM state. The fitted output normalizer belongs to the
training run and is loaded before predictions are decoded.

Where a prediction becomes a metric
-----------------------------------
diffusion_forward_decode_native returns native-space targets and predictions
keyed by signal name, together with availability masks, shot IDs and window
indices. Groups 1–5 use these IDs to accumulate errors within each discharge.
Group 5 also resolves the physical actuator components. Group 6 checks each
predicted scalar against its place on the shot's frozen time grid and pools
windows separately for validation and test.

Artifacts are written under the fine-tuned run's eval/metrics directory. The
evaluation batch size and cache mode control how the windows reach the model.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping
from pathlib import Path

from paper_recipe import get_recipe

from mmt.checkpoints import load_checkpoint_weights
from mmt.checkpoints.api import META_FILENAME
from mmt.checkpoints.io import resolve_checkpoint_dir
from mmt.diffusion import DiffusionSchedule
from mmt.diffusion.normalization import canonical_output_normalization_mode, load_output_normalizer_for_run
from mmt.eval.forward import diffusion_forward_decode_native
from mmt.utils import sdpa_math_only_ctx, validate_config
from mmt.utils.distributed import cleanup_distributed, is_rank0

from mast_utils import (
    apply_cache_limits,
    apply_local_data_overrides,
    build_diffusion_model,
    build_mast_datasets,
    build_signals_by_role_from_task_definition,
    build_window_data,
    ensure_diffusion_config,
    evaluate_benchmark_and_diagnostics,
    extract_signal_stats,
    force_diffusion_backbone_config,
    inherit_diffusion_config_from_source,
    init_run_context,
    load_experiment_config,
    load_task_definition,
    resolve_eval_embeddings,
)
from mast_utils.inverse_control.eval_contract import adopt_and_validate_inverse_eval_contract
from mast_utils.inverse_control.run_provenance import validate_inverse_eval_data_protocol
from mast_utils.inverse_control.runtime_v2 import (
    build_v2_inverse_smoke_shot_filter,
    resolve_v2_task_revision,
)
from mast_utils.local_zarr_shots import resolve_smoke_shot_subset


def _optional_int(value: str) -> int | None:
    text = str(value).strip().lower()
    if text in {"none", "null", "-1"}:
        return None
    return int(text)


def _apply_smoke_shot_subset(cfg_mmt, cfg_task, *, n_test: int = 1) -> None:
    """Restrict evaluation to an explicit, task-eligible set of shot IDs.

    Ordinary tasks request n_test test discharges. The disruption selector
    builds separate validation and test cohorts, including the classes needed
    for a risk evaluation. Setting frozen_split_allow_subset declares which
    shots may be omitted when the evaluator checks the frozen data protocol.
    """
    cfg_data = cfg_mmt.raw.setdefault("data", {})
    if cfg_task.get("task_type") == "disruption_prediction":
        from mast_utils.disruption_prediction.smoke import resolve_disruption_smoke_shots

        resolved = resolve_disruption_smoke_shots(cfg_mmt, cfg_task, n_train=1)
    else:
        shot_filter = build_v2_inverse_smoke_shot_filter(cfg_mmt, cfg_task)
        resolved = resolve_smoke_shot_subset(
            cfg_data,
            experiment_seed=int(cfg_mmt.seed),
            n_train=1,
            n_val=1,
            n_test=n_test,
            shot_filter=shot_filter,
        )
    if resolved is None or len(resolved[2]) < n_test:
        raise RuntimeError("Diffusion eval smoke could not find a structurally eligible test shot.")
    train, val, test = resolved

    cfg_data["discover_shots_from_local_zarr"] = False
    cfg_data["frozen_split_allow_subset"] = True
    cfg_data["explicit_shots_train"] = train
    cfg_data["explicit_shots_val"] = val
    cfg_data["explicit_shots_test"] = test


def _disruption_expected_eval_shots(cfg_data: Mapping[str, object]) -> dict[str, list[int]] | None:
    """Return the validation and test shot lists expected by the risk evaluator.

    None selects the full frozen cohort. In subset mode both splits must be
    specified. The evaluator uses the IDs to verify that every selected shot
    contributes its complete window trajectory.
    """

    if not bool(cfg_data.get("frozen_split_allow_subset", False)):
        return None
    expected: dict[str, list[int]] = {}
    for split_name in ("val", "test"):
        raw_shots = cfg_data.get(f"explicit_shots_{split_name}")
        if not isinstance(raw_shots, (list, tuple)) or not raw_shots:
            raise RuntimeError(
                "Task 6 subset evaluation requires non-empty explicit_shots_val and "
                "explicit_shots_test."
            )
        expected[split_name] = [int(shot_id) for shot_id in raw_shots]
    return expected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run diffusion evaluation for a given task.")
    parser.add_argument("--task", type=str, required=True, help="Downstream task ID, e.g. task_1-1.")
    parser.add_argument("--profile", choices=("standard", "paper-large"), default=None, help="Use standard evaluation batching or the paper-large task batch size.")
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=None, help="Materialize window cache before training/eval (default: off).")
    parser.add_argument("--model", type=str, required=True, help="Name of the fine-tuned run under runs/.")
    parser.add_argument("--cuda-device", type=int, default=None, metavar="N")
    parser.add_argument(
        "--task-revision",
        type=str,
        default=None,
        help="Explicit Task 5 revision; must match the source training contract.",
    )
    parser.add_argument("--local-path", type=str, default=None, help="Directory containing one Zarr store per shot.")
    parser.add_argument("--split-manifest-path", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--cache-workers", type=int, default=None)
    parser.add_argument("--eval-max-windows", type=_optional_int, default=None)
    parser.add_argument("--smoke", action="store_true")

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="latest",
        choices=["best", "latest"],
        help="Which finetune checkpoint to evaluate (default: latest).",
    )
    return parser.parse_args()


def _apply_checkpoint_diffusion_meta(cfg_mmt, checkpoint_meta: dict) -> None:
    """Validate and apply the numerical assumptions needed to sample this checkpoint.

    Parameters
    ----------
    cfg_mmt
        Effective evaluation configuration. Its diffusion section is updated in place.
    checkpoint_meta
        Metadata stored with the selected weights. The supported objective is
        velocity prediction with 1,000 cosine-schedule timesteps in coefficient
        space. DDIM can traverse that schedule in two sampling steps.

    The metadata specifies the output normalization mode. If the weights omit
    normalization metadata while the configuration requests normalization, the
    mapping back to signal coefficients cannot be verified and evaluation stops.
    """

    logger = logging.getLogger("mmt.Eval")
    cfg_diffusion = cfg_mmt.raw.setdefault("diffusion", {})

    for field, expected in (("objective", "v"), ("beta_schedule", "cosine"), ("num_timesteps", 1000)):
        if checkpoint_meta.get(field) != expected:
            raise ValueError(f"Incompatible checkpoint {field}: expected {expected!r}.")
        cfg_diffusion[field] = expected

    current_norm = cfg_diffusion.get("output_normalization")
    current_norm_mode = canonical_output_normalization_mode(
        current_norm.get("mode", "none") if isinstance(current_norm, dict) else "none"
    )
    if "output_normalization" not in checkpoint_meta:
        if current_norm_mode != "none":
            raise ValueError(
                "Checkpoint metadata omits output_normalization while the eval config enables it; "
                "refusing to use an unverified normalizer contract."
            )
    else:
        ckpt_output_norm = checkpoint_meta["output_normalization"]
        if ckpt_output_norm is None:
            if current_norm_mode != "none":
                raise ValueError(
                    "Checkpoint disables output normalization but the eval config enables it."
                )
        elif not isinstance(ckpt_output_norm, dict):
            raise TypeError("Checkpoint output_normalization must be a mapping or null.")
        else:
            cfg_diffusion["output_normalization"] = dict(ckpt_output_norm)

    space = checkpoint_meta.get("output_space", "dct")
    if space != "dct":
        raise ValueError(f"GenToka requires DCT output coefficients, got {space!r}.")
    cfg_diffusion["output_space"] = space


def _load_selected_checkpoint_meta(train_run_dir: Path, *, prefer: str) -> dict:
    """Load selected checkpoint metadata before data/model construction, fail closed."""

    ckpt_dir = resolve_checkpoint_dir(str(train_run_dir), prefer=prefer)
    if ckpt_dir is None:
        raise FileNotFoundError(f"No {prefer!r} checkpoint found under {train_run_dir / 'checkpoints'}.")
    meta_path = Path(ckpt_dir) / META_FILENAME
    if not meta_path.is_file():
        raise FileNotFoundError(f"Diffusion evaluation requires checkpoint metadata: {meta_path}.")
    try:
        with meta_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Failed to parse diffusion checkpoint metadata: {meta_path}.") from exc
    if not isinstance(metadata, dict):
        raise TypeError(f"Diffusion checkpoint metadata must be a mapping: {meta_path}.")
    return metadata


def main() -> None:
    """Load one downstream checkpoint and evaluate it with the task's scoring rules.

    Resolve the task and inspect checkpoint metadata first. Build loaders from
    the training run's signal definitions and ordered codec indices, then load
    the model weights and output scales. Signal IDs used inside a batch are
    mapped back to names for decoding. This is also where the risk evaluator
    receives the separate validation loader required for Group 6.
    """
    args = parse_args()
    cfg_mmt = load_experiment_config(
        task=args.task,
        phase="eval",
        model=args.model,
    )
    configured_revision = resolve_v2_task_revision(cfg_mmt, args.task_revision)
    cfg_task = load_task_definition(task_key=args.task, revision=configured_revision)
    train_run_dir = Path(cfg_mmt.model_source["run_dir"])
    # Inverse-control runs record the signal bindings and policy used to define
    # their targets. Resolve that definition before interpreting the model outputs.
    source_contract_report = adopt_and_validate_inverse_eval_contract(
        cfg_mmt=cfg_mmt,
        cfg_task=cfg_task,
        source_run_dir=train_run_dir,
    )
    if source_contract_report is not None:
        resolved_task_definition = source_contract_report.get("resolved_task_definition")
        if not isinstance(resolved_task_definition, dict):
            raise RuntimeError("Validated inverse source did not provide its versioned task definition.")
        cfg_task = resolved_task_definition
    disruption_task = cfg_task.get("task_type") == "disruption_prediction"
    if disruption_task:
        from mast_utils.disruption_prediction.provenance import validate_disruption_eval_contract

        validate_disruption_eval_contract(
            cfg_mmt=cfg_mmt,
            cfg_task=cfg_task,
            source_run_dir=train_run_dir,
        )
    apply_local_data_overrides(
        cfg_mmt,
        local_path=args.local_path,
        split_manifest_path=args.split_manifest_path,
    )
    inherit_diffusion_config_from_source(cfg_mmt)
    force_diffusion_backbone_config(cfg_mmt)
    ensure_diffusion_config(cfg_mmt)
    if disruption_task and args.eval_max_windows is not None:
        raise ValueError(
            "Task 6 does not allow --eval-max-windows because val/test shot trajectories "
            "must match the complete frozen window grid."
        )
    if args.profile == "paper-large":
        cfg_mmt.raw["loader"]["batch_size"] = get_recipe("finetune", args.task, args.profile)["batch_size"]
    cache_cfg = cfg_mmt.raw.setdefault("data", {}).setdefault("cache", {})
    cache_cfg["enable"] = bool(args.cache)
    cache_cfg.setdefault("persistent", {}).update(enable=bool(args.cache), write="sync" if args.cache else "none")
    cache_workers = args.cache_workers
    if args.eval_max_windows is not None and cache_workers is None:
        cache_workers = 0
    apply_cache_limits(
        cfg_mmt,
        test_max=args.eval_max_windows,
        cache_workers=cache_workers,
    )
    if args.smoke:
        _apply_smoke_shot_subset(cfg_mmt, cfg_task)
        if disruption_task:
            # A small disruption run reduces the number of shots. Each selected
            # shot still contributes its full window grid in both splits.
            apply_cache_limits(cfg_mmt, cache_workers=0)
            cache_cfg = cfg_mmt.raw.setdefault("data", {}).setdefault("cache", {})
            max_windows = cache_cfg.get("max_windows")
            if not isinstance(max_windows, dict):
                max_windows = {}
                cache_cfg["max_windows"] = max_windows
            max_windows["val"] = None
            max_windows["test"] = None
        else:
            apply_cache_limits(cfg_mmt, test_max=8, cache_workers=0)
        cfg_mmt.raw["loader"]["batch_size"] = 4
        cfg_mmt.raw["loader"]["num_workers"] = 0
    if args.batch_size is not None:
        cfg_mmt.raw["loader"]["batch_size"] = int(args.batch_size)
    if disruption_task:
        from mast_utils.disruption_prediction import validate_disruption_eval_data_config

        validate_disruption_eval_data_config(cfg_mmt.raw["data"])

    # Resolve the immutable target-space/schedule contract before validation,
    # embedding resolution, cache lookup, or model construction.
    selected_checkpoint_meta = _load_selected_checkpoint_meta(train_run_dir, prefer=args.checkpoint)
    _apply_checkpoint_diffusion_meta(cfg_mmt, selected_checkpoint_meta)

    validate_config(cfg=cfg_mmt)
    if cfg_mmt.raw.get("data", {}).get("frozen_split_protocol") is not None:
        validate_inverse_eval_data_protocol(
            cfg_mmt=cfg_mmt,
            source_run_dir=train_run_dir,
        )
    if args.cuda_device is not None:
        cfg_mmt.raw["cuda_device"] = int(args.cuda_device)

    device, _ = init_run_context(cfg_mmt=cfg_mmt, phase="eval")
    cfg_data = cfg_mmt.data
    cfg_eval = cfg_mmt.eval
    amp_enabled = bool(cfg_eval.get("amp", {}).get("enable", True))

    dict_task_metadata, _mast_train, mast_dataset_val, mast_dataset_test = build_mast_datasets(
        cfg_task=cfg_task,
        cfg_data=cfg_data,
        phase="eval",
        experiment_seed=int(cfg_mmt.seed),
        inverse_control_cfg=cfg_mmt.raw.get("inverse_control"),
    )
    signal_stats = extract_signal_stats(dict_metadata=dict_task_metadata)
    signals_by_role = build_signals_by_role_from_task_definition(
        cfg_task=cfg_task,
        dict_metadata=dict_task_metadata,
    )

    signal_specs, codecs = resolve_eval_embeddings(
        cfg_mmt=cfg_mmt,
        signals_by_role=signals_by_role,
        dict_task_metadata=dict_task_metadata,
        train_run_dir=train_run_dir,
    )

    logging.getLogger("mmt").info("")
    # The disruption evaluator reports both splits with the same fixed threshold.
    mast_datasets = {"test": mast_dataset_test}
    if disruption_task:
        if mast_dataset_val is None:
            raise RuntimeError("Task 6 evaluation requires a validation dataset to report validation metrics.")
        mast_datasets = {"val": mast_dataset_val, "test": mast_dataset_test}

    window_data = build_window_data(
        cfg_mmt=cfg_mmt,
        mast_datasets=mast_datasets,
        dict_task_metadata=dict_task_metadata,
        cfg_task=cfg_task,
        signal_specs=signal_specs,
        codecs=codecs,
        phase="eval",
    )
    eval_loader = window_data["test"]["loader"]
    disruption_val_loader = window_data["val"]["loader"] if disruption_task else None

    logging.getLogger("mmt").info("")
    model = build_diffusion_model(cfg_mmt=cfg_mmt, signal_specs=signal_specs, device=device)
    epoch_best, best_val, _metadata = load_checkpoint_weights(
        run_dir=str(train_run_dir),
        model=model,
        prefer=args.checkpoint,
        map_location=str(device),
    )
    # Check the sampling settings on the weights actually loaded before decoding.
    _apply_checkpoint_diffusion_meta(cfg_mmt, _metadata)
    # Undo the training run's fitted coefficient scaling before decoding signal values.
    output_normalizer = load_output_normalizer_for_run(
        run_dir=train_run_dir,
        diffusion_cfg=cfg_mmt.diffusion,
        output_specs=signal_specs.specs_for_role("output"),
    )

    logger = logging.getLogger("mmt.Eval")
    logger.info(
        "Loaded diffusion checkpoint from %s/checkpoints/%s (epoch=%s, best validation so far=%s)",
        train_run_dir,
        args.checkpoint,
        epoch_best,
        best_val,
    )
    logger.info(
        "Diffusion eval sampling: train_timesteps=%s objective=%s sample_steps=%s eta=%.3f start_t=%s x0_clip=%s",
        cfg_mmt.diffusion["num_timesteps"],
        str(cfg_mmt.diffusion.get("objective", "eps")),
        2,
        0.0,
        None,
        None,
    )

    cfg_drop = cfg_eval.get("drop", {}) or {}
    drop_outputs = cfg_drop.get("outputs", []) or []
    # Restrict the decoding and reporting tables together: a selected signal
    # keeps the same ID-to-name mapping and codec that it had during training.
    drop_outputs_set = set(drop_outputs or [])
    output_specs = [spec for spec in signal_specs.specs_for_role("output") if spec.name not in drop_outputs_set]
    id_to_name = {spec.signal_id: spec.name for spec in output_specs}
    output_codecs = {spec.name: codecs[spec.signal_id] for spec in output_specs if spec.signal_id in codecs}
    output_stats = {spec.name: signal_stats[spec.name] for spec in output_specs if spec.name in signal_stats}

    component_task_metadata = dict_task_metadata
    inverse_role_metadata = dict_task_metadata.get("inverse_control")
    runtime_inverse = cfg_mmt.raw.get("inverse_control")
    if isinstance(inverse_role_metadata, Mapping) and isinstance(runtime_inverse, Mapping):
        task_definition_ref = runtime_inverse.get("task_definition_ref")
        if isinstance(task_definition_ref, Mapping):
            # Include the training contract's fingerprint with the named control
            # components so the metrics can identify the exact target definition.
            component_task_metadata = {
                **dict_task_metadata,
                "inverse_control": {
                    **inverse_role_metadata,
                    "contract_sha256": task_definition_ref.get("contract_sha256"),
                },
            }

    cfg_compute_metrics = cfg_eval.get("compute_metrics", {})
    cfg_traces = cfg_eval.get("traces", {})
    do_eval = bool(
        disruption_task
        or cfg_compute_metrics.get("per_task", False)
        or cfg_compute_metrics.get("per_shot", False)
        or cfg_compute_metrics.get("per_window", False)
        or cfg_compute_metrics.get("per_timestamp", False)
        or cfg_traces.get("enable", False)
        or (
            isinstance(dict_task_metadata.get("inverse_control"), Mapping)
            and dict_task_metadata["inverse_control"].get("schema")
            == "gentoka.inverse_control/v2"
        )
    )

    try:
        if do_eval:
            schedule = DiffusionSchedule(
                num_timesteps=int(cfg_mmt.diffusion["num_timesteps"]),
                schedule=str(cfg_mmt.diffusion["beta_schedule"]),
                device=device,
            )
            # Both evaluator paths start with the same sampler. They differ in how
            # they aggregate its decoded outputs across windows, signals and shots.
            forward_decode_kwargs = {
                "schedule": schedule,
                "sample_steps": 2,
                "eta": 0.0,
                "objective": str(cfg_mmt.diffusion.get("objective", "eps")),
                "start_t": None,
                "x0_clip": None,
                "output_normalizer": output_normalizer,
                "output_space": str(cfg_mmt.diffusion.get("output_space", "dct") or "dct"),
            }
            with sdpa_math_only_ctx():
                if disruption_task:
                    from mast_utils.disruption_prediction import (
                        contract_from_task_definition,
                        load_disruption_data_protocol,
                    )
                    from mast_utils.disruption_prediction.evaluator import (
                        evaluate_disruption_prediction,
                    )

                    if disruption_val_loader is None:
                        raise RuntimeError("Task 6 validation loader was not constructed.")
                    disruption_contract = contract_from_task_definition(cfg_task)
                    disruption_protocol = load_disruption_data_protocol(disruption_contract)
                    result = evaluate_disruption_prediction(
                        model=model,
                        val_loader=disruption_val_loader,
                        test_loader=eval_loader,
                        device=device,
                        stats=output_stats,
                        codecs=output_codecs,
                        id_to_name=id_to_name,
                        contract=disruption_contract,
                        protocol=disruption_protocol,
                        run_dir=Path(cfg_mmt.paths["run_dir"]),
                        amp_enabled=amp_enabled,
                        forward_decode_fn=diffusion_forward_decode_native,
                        forward_decode_kwargs=forward_decode_kwargs,
                        expected_shot_ids=_disruption_expected_eval_shots(cfg_data),
                    )
                else:
                    result = evaluate_benchmark_and_diagnostics(
                        model=model,
                        dataloader=eval_loader,
                        device=device,
                        stats=output_stats,
                        codecs=output_codecs,
                        id_to_name=id_to_name,
                        run_dir=cfg_mmt.paths["run_dir"],
                        task_name=str(cfg_task.get("task_name") or args.task),
                        amp_enabled=amp_enabled,
                        compute_metrics_cfg=cfg_compute_metrics,
                        traces_cfg=cfg_traces,
                        task_metadata=component_task_metadata,
                        forward_decode_fn=diffusion_forward_decode_native,
                        forward_decode_kwargs=forward_decode_kwargs,
                    )
            if is_rank0():
                if disruption_task:
                    logger.info("Task 6 disruption metrics: %s", result.get("metrics_path"))
                elif "task_metrics" in result:
                    logger.info("Benchmark task metrics: %s", result["task_metrics"])
                if not disruption_task:
                    logger.info("Task metrics dir: %s", result.get("metrics_task_dir"))
        elif is_rank0():
            logger.info("[eval] metrics/traces disabled; skipping evaluation.")

        if is_rank0():
            logger.info("Done.")
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
