"""Fail-closed configuration checks for diffusion resume entrypoints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mmt.utils.config.schema import ExperimentConfig
from mmt.utils.paths import REPO_ROOT


def _canonical_cache_dtype(value: Any, *, field: str) -> str:
    """Return the effective cache dtype as a stable contract string."""

    dtype = "float32" if value is None else str(value).strip().lower()
    if dtype not in {"float16", "float32"}:
        raise ValueError(f"{field} must be 'float16', 'float32', or null; got {value!r}.")
    return dtype


def build_diffusion_validation_contract(raw: Mapping[str, Any]) -> dict[str, Any]:
    """
    Canonical validation/cache-selection state persisted in latest checkpoint metadata.

    Resume compares these effective values to the immutable run snapshot. It
    must not create a different validation cohort or change payload precision
    simply because current entrypoint defaults differ from the original run.

    The dictionary stores effective values rather than raw YAML presence:
    null dtype resolves to float32, output_native_dtype falls back to the
    embedding cache's precision, and absent validation fields receive
    legacy-compatible defaults. Val window cap, stratified selection,
    per-epoch batch budget, diffusion sampling steps/seed and cadence all bind
    the validation curve to its saved configuration.
    """

    diffusion_cfg = raw.get("diffusion") or {}
    validation_cfg = diffusion_cfg.get("validation") if isinstance(diffusion_cfg, Mapping) else {}
    if not isinstance(validation_cfg, Mapping):
        validation_cfg = {}
    data_cfg = raw.get("data") or {}
    cache_cfg = data_cfg.get("cache") if isinstance(data_cfg, Mapping) else {}
    if not isinstance(cache_cfg, Mapping):
        cache_cfg = {}
    max_windows = cache_cfg.get("max_windows")
    if not isinstance(max_windows, Mapping):
        max_windows = {}
    selection = cache_cfg.get("window_selection")
    if selection is not None and not isinstance(selection, Mapping):
        raise TypeError("data.cache.window_selection must be a mapping or null.")
    loader_cfg = raw.get("loader") or {}
    if not isinstance(loader_cfg, Mapping):
        loader_cfg = {}
    # Cache precision is part of the validation representation and affects reproducibility of resumed curves.
    cache_dtype = _canonical_cache_dtype(cache_cfg.get("dtype"), field="data.cache.dtype")
    output_native_dtype = _canonical_cache_dtype(
        cache_cfg.get("output_native_dtype", cache_dtype),
        field="data.cache.output_native_dtype",
    )

    return {
        "version": 2,
        "sampled_nrmse": bool(validation_cfg.get("sampled_nrmse", True)),
        "sampled_nrmse_windows": int(validation_cfg.get("sampled_nrmse_windows", 3000)),
        "sampled_nrmse_sample_steps": int(validation_cfg.get("sampled_nrmse_sample_steps", 2)),
        "sampled_nrmse_seed": int(validation_cfg.get("sampled_nrmse_seed", 314159)),
        "every_epochs": max(1, int(validation_cfg.get("every_epochs", 1))),
        "cache_enabled": bool(cache_cfg.get("enable", False)),
        "cache_dtype": cache_dtype,
        "output_native_dtype": output_native_dtype,
        "val_cache_max_windows": (
            None if max_windows.get("val") is None else int(max_windows["val"])
        ),
        "window_selection": None if selection is None else dict(selection),
        "val_batches_per_epoch": (
            None
            if loader_cfg.get("val_batches_per_epoch") is None
            else int(loader_cfg["val_batches_per_epoch"])
        ),
    }


def _normalization_mode(value: Any) -> str:
    # Normalize legacy spellings so equivalent output-normalization modes compare equal.
    """
    Normalize the saved normalization configuration to its effective mode
    string so legacy spellings compare by meaning rather than notation.
    """
    if not isinstance(value, Mapping):
        return "none"
    mode = str(value.get("mode", "none") or "none").strip().lower()
    if mode in {"", "off", "false", "0"}:
        return "none"
    if mode == "per_coefficient":
        return "standardize"
    if mode in {"per_signal", "per_signal_scalar"}:
        return "signal_scalar"
    return mode


def _resolve_run_dir(path_like: str) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path.resolve()
    candidates = ((REPO_ROOT / path).resolve(), (REPO_ROOT / "runs" / path).resolve())
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]


def _assert_equal(name: str, requested: Any, saved: Any, *, normalize_string: bool = False) -> None:
    # An omitted CLI option means 'use the snapshot'; only explicit requests are checked.
    """
    Compare an explicitly requested CLI option with its saved value.
    None is the sentinel for no requested override; string normalization is
    optional for case-insensitive config fields. A disagreement is fatal.
    """
    if requested is None:
        return
    if normalize_string:
        matches = str(requested).strip().lower() == str(saved).strip().lower()
    elif isinstance(requested, float) or isinstance(saved, float):
        matches = float(requested) == float(saved)
    else:
        matches = requested == saved
    if not matches:
        raise ValueError(
            f"Resume CLI conflict for {name}: requested={requested!r}, saved run snapshot={saved!r}. "
            "Resume cannot change the existing run contract."
        )


def _saved_encoder_mode(raw: Mapping[str, Any]) -> str:
    # Derive the encoder CLI shorthand from the saved structured native-branch configuration.
    model_cfg = raw.get("model") or {}
    ctx_cfg = model_cfg.get("diffusion_context_encoder") if isinstance(model_cfg, Mapping) else {}
    native_cfg = ctx_cfg.get("native_branch") if isinstance(ctx_cfg, Mapping) else {}
    enabled = bool(native_cfg.get("enabled", False)) if isinstance(native_cfg, Mapping) else False
    native_only = bool(native_cfg.get("native_only", False)) if isinstance(native_cfg, Mapping) else False
    if not enabled:
        return "dct_base"
    return "nn" if native_only else "dct_nn"


def _first_stage(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    stages = (raw.get("train") or {}).get("stages")
    if not isinstance(stages, Sequence) or not stages or not isinstance(stages[0], Mapping):
        raise ValueError("Resume config snapshot must define a non-empty train.stages list.")
    return stages[0]


def validate_diffusion_resume_cli(
    cfg_mmt: ExperimentConfig,
    args: Any,
    *,
    phase: str,
) -> None:
    """
    Reject explicit CLI values that would mutate the checkpoint/config contract.

    Called after a resume snapshot is loaded. Compare only explicitly supplied
    options; omission means continue the saved contract. This includes diffusion
    schedule and normalization mode, model preset/context/fusion, validation
    and loader settings, local root/split manifest, cache budgets, stage epochs
    and optimizer settings, and codec-source identity. These checks prevent a
    same-run resume from becoming a differently configured transfer run.
    The arguments and snapshot are not rewritten by the validator.
    """

    raw = cfg_mmt.raw
    diffusion = raw.get("diffusion") or {}
    if not isinstance(diffusion, Mapping):
        raise TypeError("Resume config snapshot diffusion value must be a mapping.")

    # Reject changes to the saved diffusion process before validating optional CLI tuning knobs.
    checks = (
        ("--diffusion-steps", getattr(args, "diffusion_steps", None), diffusion.get("num_timesteps"), False),
        ("--beta-schedule", getattr(args, "beta_schedule", None), diffusion.get("beta_schedule"), True),
        ("--diffusion-objective", getattr(args, "diffusion_objective", None), diffusion.get("objective"), True),
        ("--output-space", getattr(args, "output_space", None), diffusion.get("output_space"), True),
    )
    for name, requested, saved, normalize_string in checks:
        _assert_equal(name, requested, saved, normalize_string=normalize_string)

    requested_norm = getattr(args, "output_normalization", None)
    if requested_norm is not None:
        _assert_equal(
            "--output-normalization",
            _normalization_mode({"mode": requested_norm}),
            _normalization_mode(diffusion.get("output_normalization")),
        )
    requested_floor = getattr(args, "output_normalization_std_floor", None)
    saved_norm_cfg = diffusion.get("output_normalization")
    if requested_floor is not None and not isinstance(saved_norm_cfg, Mapping):
        raise ValueError(
            "Resume CLI conflict for --output-normalization-std-floor: the saved run has no normalization config."
        )
    if requested_floor is not None:
        _assert_equal(
            "--output-normalization-std-floor",
            float(requested_floor),
            float(saved_norm_cfg.get("std_floor", 1e-6)),
        )

    # Architecture and fusion options must reconstruct the existing model weights.
    model_cfg = raw.get("model") or {}
    backbone_cfg = model_cfg.get("backbone") if isinstance(model_cfg, Mapping) else {}
    if not isinstance(backbone_cfg, Mapping):
        raise TypeError("Resume config snapshot model.backbone value must be a mapping.")
    _assert_equal("--latte-preset", getattr(args, "latte_preset", None), backbone_cfg.get("preset"))
    _assert_equal(
        "--token-attention",
        getattr(args, "token_attention", None),
        backbone_cfg.get("token_attention", "full"),
        normalize_string=True,
    )
    _assert_equal("--encoder-mode", getattr(args, "encoder_mode", None), _saved_encoder_mode(raw))

    ctx_cfg = model_cfg.get("diffusion_context_encoder") if isinstance(model_cfg, Mapping) else {}
    native_cfg = ctx_cfg.get("native_branch") if isinstance(ctx_cfg, Mapping) else {}
    saved_fusion = native_cfg.get("fusion") if isinstance(native_cfg, Mapping) else None
    _assert_equal("--fusion", getattr(args, "fusion", None), saved_fusion, normalize_string=True)
    _assert_equal(
        "--keep-native-chunks",
        getattr(args, "keep_native_chunks", None),
        bool((raw.get("data") or {}).get("keep_native_chunks", False)),
    )

    # Smoke transformations and epoch multipliers must not reinterpret an existing training run.
    if bool(getattr(args, "smoke", False)) or bool(getattr(args, "overfit_smoke", False)):
        raise ValueError("Resume cannot be combined with a smoke/overfit-smoke mode.")
    if getattr(args, "epoch_multiplier", None) is not None:
        raise ValueError("Resume cannot change the saved stage schedule with --epoch-multiplier.")

    loader_cfg = raw.get("loader") or {}
    _assert_equal("--batch-size", getattr(args, "batch_size", None), loader_cfg.get("batch_size"))
    _assert_equal(
        "--batches-per-epoch",
        getattr(args, "batches_per_epoch", None),
        loader_cfg.get("batches_per_epoch"),
    )
    _assert_equal(
        "--val-batches",
        getattr(args, "val_batches", None),
        loader_cfg.get("val_batches_per_epoch"),
    )

    # Do not allow a resume CLI override to substitute a different source path or split manifest.
    data_cfg = raw.get("data") or {}
    requested_local_path = getattr(args, "local_path", None)
    if requested_local_path is not None:
        _assert_equal(
            "--local-path",
            Path(str(requested_local_path)).resolve(),
            Path(str(data_cfg.get("local_path"))).resolve(),
        )
    requested_manifest = getattr(args, "split_manifest_path", None)
    if requested_manifest is not None:
        saved_manifest = (data_cfg.get("local_zarr_split") or {}).get("split_manifest_path")
        _assert_equal(
            "--split-manifest-path",
            Path(str(requested_manifest)).resolve(),
            Path(str(saved_manifest)).resolve(),
        )
    # Cache limits affect which windows are seen, even when model architecture remains unchanged.
    cache_cfg = data_cfg.get("cache") or {}
    _assert_equal("--cache", getattr(args, "cache", None), bool(cache_cfg.get("enable", False)))
    _assert_equal("--profile", getattr(args, "profile", None), raw.get("paper_recipe", {}).get("profile", "standard"))
    _assert_equal("--cache-workers", getattr(args, "cache_workers", None), cache_cfg.get("num_workers"))
    max_windows_cfg = cache_cfg.get("max_windows") or {}
    _assert_equal("--cache-train-max", getattr(args, "cache_train_max", None), max_windows_cfg.get("train"))
    _assert_equal("--cache-val-max", getattr(args, "cache_val_max", None), max_windows_cfg.get("val"))

    # Check stage-specific CLI options against the saved training schedule.
    stages = (raw.get("train") or {}).get("stages") or []
    requested_epochs = getattr(args, "epochs", None)
    if requested_epochs is not None:
        for index, stage in enumerate(stages):
            _assert_equal(f"--epochs (stage {index})", int(requested_epochs), int(stage["epochs"]))

    if phase == "pretrain":
        stage = _first_stage(raw)
        scheduler_cfg = stage.get("scheduler") or {}
        lr_cfg = (stage.get("optimizer") or {}).get("lr") or {}
        _assert_equal(
            "--grad-accum-steps",
            getattr(args, "grad_accum_steps", None),
            scheduler_cfg.get("grad_accum_steps"),
        )
        _assert_equal(
            "--warmup-steps-fraction",
            getattr(args, "warmup_steps_fraction", None),
            scheduler_cfg.get("warmup_steps_fraction"),
        )
        for arg_name, config_name in (
            ("token_lr", "token_encoder"),
            ("backbone_lr", "backbone"),
            ("output_lr", "output_adapters"),
            ("modality_heads_lr", "modality_heads"),
        ):
            _assert_equal(f"--{arg_name.replace('_', '-')}", getattr(args, arg_name, None), lr_cfg.get(config_name))
        _assert_equal(
            "--patience",
            getattr(args, "patience", None),
            ((raw.get("train") or {}).get("early_stop") or {}).get("patience"),
        )

    # A distinct codec source would change the latent representation of the checkpoint.
    requested_source = getattr(args, "embedding_source_run", None)
    if requested_source is not None:
        saved_source = (raw.get("embeddings") or {}).get("source_run_dir")
        if saved_source is None:
            raise ValueError(
                "Resume CLI conflict for --embedding-source-run: the saved run did not record an embedding source."
            )
        _assert_equal(
            "--embedding-source-run",
            _resolve_run_dir(str(requested_source)),
            _resolve_run_dir(str(saved_source)),
        )
