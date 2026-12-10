"""Shared model, diffusion and data-config helpers for the run entrypoints.

Fresh runs resolve the backbone and the diffusion contract before codecs
and window loaders are built. Warm-start transfers compatible model blocks;
strict continuation instead restores the same-run training state.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from mmt.checkpoints import load_parts_from_run_dir
from mmt.data.signal_spec import SignalSpecRegistry
from mmt.models import DiffusionMultiModalTransformer
from mmt.models.latte_backbone import resolve_latte_token_backbone_config
from mmt.data.val_window_selection import (
    DEFAULT_STRATIFIED_VAL_SELECTION_SEED,
    stratified_selection_spec,
)
from mmt.utils.config.schema import ExperimentConfig


logger = logging.getLogger("mmt.DiffusionEntry")

# Sampled native NRMSE windows used during diffusion train/ft validation.
# Use a bounded sample for epoch-to-epoch monitoring.
DEFAULT_DIFFUSION_SAMPLED_VAL_WINDOWS = 3000


def diffusion_context_encoder_cfg(cfg_mmt: ExperimentConfig) -> dict[str, Any]:
    """Return diffusion context encoder config from the merged experiment config."""

    model_cfg = cfg_mmt.model or {}
    ctx_cfg = model_cfg.get("diffusion_context_encoder") or {}
    if not isinstance(ctx_cfg, dict):
        return {}
    return dict(ctx_cfg)


def force_diffusion_backbone_config(
    cfg_mmt: ExperimentConfig,
    *,
    token_attention: str | None = None,
) -> None:
    """
    Resolve the Latte backbone with diffusion timestep conditioning.

    Mutates model.backbone in place. Resolving presets first expands the
    architecture dimensions before pinning type=latte_token,
    conditioning=timestep, and the requested/default full token attention.
    Existing block/init/attention settings survive via setdefault.
    """

    # Materialize the selected preset before enforcing timestep conditioning for diffusion.
    backbone_cfg = resolve_latte_token_backbone_config(cfg_mmt.raw["model"]["backbone"])
    backbone_cfg["token_attention"] = str(token_attention or "full")
    backbone_cfg["conditioning"] = "timestep"
    backbone_cfg["type"] = "latte_token"
    backbone_cfg.setdefault("block_style", "adaln")
    backbone_cfg.setdefault("init_mode", "zero")
    backbone_cfg.setdefault("attention_mode", "math")
    cfg_mmt.raw["model"]["backbone"] = backbone_cfg


def resolve_diffusion_output_space(cfg_or_mapping: ExperimentConfig | Mapping[str, Any] | None) -> str:
    """Return ``dct`` (default) or ``native`` from diffusion config."""

    if cfg_or_mapping is None:
        return "dct"
    if isinstance(cfg_or_mapping, ExperimentConfig):
        raw = cfg_or_mapping.raw
    else:
        raw = cfg_or_mapping
    diffusion_cfg = raw.get("diffusion") if isinstance(raw, Mapping) else None
    if not isinstance(diffusion_cfg, Mapping):
        return "dct"
    # Legacy snapshots without an explicit representation are interpreted as DCT outputs.
    space = str(diffusion_cfg.get("output_space", "dct") or "dct").strip().lower()
    if space not in {"dct", "native"}:
        raise ValueError(f"diffusion.output_space must be 'dct' or 'native', got {space!r}.")
    return space


def ensure_diffusion_config(cfg_mmt: ExperimentConfig) -> None:
    """
    Verify the model-facing schedule for every released task.

    For released checkpoints the diffusion process is fixed at 1000 timesteps,
    cosine beta schedule, v objective and DCT targets. Missing keys are filled
    in place, but an explicitly different value is rejected rather than
    silently replaced.
    """
    # Fill missing defaults without replacing values supplied by YAML or source inheritance.
    diffusion = cfg_mmt.raw.setdefault("diffusion", {})
    for key, value in (("num_timesteps", 1000), ("beta_schedule", "cosine"), ("objective", "v"), ("output_space", "dct")):
        if diffusion.setdefault(key, value) != value:
            raise ValueError(f"GenToka requires diffusion.{key}={value!r}.")


def apply_finetune_validation_defaults(cfg_mmt: ExperimentConfig) -> None:
    """Finetune validates every epoch; do not inherit pretrain's sparser val schedule."""

    cfg_mmt.raw.setdefault("diffusion", {}).setdefault("validation", {})["every_epochs"] = 1


def inherit_diffusion_config_from_source(cfg_mmt: ExperimentConfig) -> None:
    """
    Copy diffusion schedule metadata from the source run config when present.

    Uses model_source.run_dir/<directory-name>.yaml as the authority.
    Fresh finetune inherits only the four numerical/representation keys
    and context-encoder configuration, leaving target-specific normalization
    and validation settings local to the new run. Other phases copy the full
    diffusion config. Source keep_native_chunks is also inherited so required
    context data reaches the reconstructed architecture.
    """

    model_source = cfg_mmt.raw.get("model_source") or {}
    if not isinstance(model_source, Mapping):
        return
    run_dir_raw = model_source.get("run_dir")
    if run_dir_raw is None:
        return

    run_dir = Path(str(run_dir_raw))
    cfg_path = run_dir / f"{run_dir.name}.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Required source run configuration is missing: {cfg_path}")

    with cfg_path.open(encoding="utf-8") as f:
        src_cfg = yaml.safe_load(f) or {}
    diffusion_cfg = src_cfg.get("diffusion")
    if not isinstance(diffusion_cfg, Mapping) or not diffusion_cfg:
        raise ValueError(f"Source run configuration does not describe a diffusion model: {cfg_path}")
    if cfg_mmt.raw.get("phase") == "finetune":
        # The source fixes the diffusion forward-process/model contract.
        # Fine-tuning has a different target set, training-fitted stats
        # and validation cadence. Never copy source fitted artifacts or
        # smoke validation settings into a new downstream run.
        current = cfg_mmt.raw.setdefault("diffusion", {})
        for key in ("num_timesteps", "beta_schedule", "objective", "output_space"):
            if key in diffusion_cfg:
                current[key] = diffusion_cfg[key]
    else:
        cfg_mmt.raw["diffusion"] = dict(diffusion_cfg)

    model_cfg = src_cfg.get("model") or {}
    if isinstance(model_cfg, Mapping):
        ctx_cfg = model_cfg.get("diffusion_context_encoder")
        if isinstance(ctx_cfg, Mapping):
            cfg_mmt.raw.setdefault("model", {})["diffusion_context_encoder"] = dict(ctx_cfg)

    data_cfg = src_cfg.get("data") or {}
    if isinstance(data_cfg, Mapping) and "keep_native_chunks" in data_cfg:
        cfg_mmt.raw.setdefault("data", {})["keep_native_chunks"] = bool(data_cfg["keep_native_chunks"])


def build_diffusion_model(
    *,
    cfg_mmt: ExperimentConfig,
    signal_specs: SignalSpecRegistry,
    device,
) -> DiffusionMultiModalTransformer:
    """
    Construct the isolated diffusion model from the resolved config.

    The passed registry supplies per-role embedding dimensions and native
    shapes for the encoder and target adapters. Backbone d_model, n_layers,
    n_heads, dim_ff and dropout are resolved from the config. Reserve one extra
    position beyond trim_chunks.max_chunks and use output_token_pos=1. The
    returned object is already moved to device; no checkpoint is loaded here.
    """

    # Instantiate the diffusion wrapper from the same resolved signal layout used by the data pipeline.
    cfg_backbone = cfg_mmt.model["backbone"]
    ctx_cfg = diffusion_context_encoder_cfg(cfg_mmt)
    native_branch_cfg = ctx_cfg.get("native_branch") or {}
    output_space = resolve_diffusion_output_space(cfg_mmt)
    model = DiffusionMultiModalTransformer(
        signal_specs=signal_specs,
        d_model=cfg_backbone["d_model"],
        n_layers=cfg_backbone["n_layers"],
        n_heads=cfg_backbone["n_heads"],
        dim_ff=cfg_backbone["dim_ff"],
        dropout=cfg_backbone["dropout"],
        max_positions=cfg_mmt.preprocess["trim_chunks"]["max_chunks"] + 1,
        backbone_attention_mode=cfg_backbone.get("attention_mode", "math"),
        backbone_token_attention=cfg_backbone.get("token_attention", "full"),
        output_token_pos=1,
        native_branch_cfg=native_branch_cfg if isinstance(native_branch_cfg, Mapping) else {},
        output_space=output_space,
    ).to(device)
    return model


def warmstart_diffusion_model(
    *,
    model: DiffusionMultiModalTransformer,
    cfg_mmt: ExperimentConfig,
    device,
) -> None:
    """
    Overlap-load compatible diffusion blocks from the configured source run.

    Absent model_source/run_dir is a no-op. By default the token encoder and
    backbone are loaded through the compatible-parts API; modality heads are
    always excluded. Output adapters default on for DCT and off for native,
    since their feature dimensions differ. This is transfer initialization,
    not optimizer/epoch continuation.
    """

    model_source_cfg = cfg_mmt.raw.get("model_source") or {}
    if not isinstance(model_source_cfg, Mapping):
        return
    run_init = model_source_cfg.get("run_dir")
    if run_init is None:
        return

    # Transfer compatible shared parts by default while leaving task-specific prediction heads fresh.
    load_parts = dict(model_source_cfg.get("load_parts") or {})
    load_parts.setdefault("token_encoder", True)
    load_parts.setdefault("backbone", True)
    load_parts["modality_heads"] = False
    # Native vs DCT output heads are shape-incompatible; skip unless explicitly requested.
    if resolve_diffusion_output_space(cfg_mmt) == "native":
        load_parts.setdefault("output_adapters", False)
    else:
        load_parts.setdefault("output_adapters", True)
    checkpoint_preference = str(model_source_cfg.get("checkpoint", "latest")).strip().lower()
    logger.info(
        "Warm-start diffusion model from %s (checkpoint=%s) with load_parts=%s",
        run_init,
        checkpoint_preference,
        load_parts,
    )
    load_parts_from_run_dir(
        model=model,
        run_dir=str(run_init),
        load_parts=load_parts,
        map_location=str(device),
        checkpoint_preference=checkpoint_preference,
    )


def apply_cache_limits(
    cfg_mmt: ExperimentConfig,
    *,
    train_max: int | None = None,
    val_max: int | None = None,
    test_max: int | None = None,
    cache_workers: int | None = None,
) -> None:
    """Set window budgets and cache-build worker counts for bounded runs.

    Window budgets also apply to the on-demand index when caching is disabled.
    """

    # Record cache limits in the config so the window pipeline uses the CLI-selected budget.
    cache_cfg = cfg_mmt.raw.setdefault("data", {}).setdefault("cache", {})
    if cache_workers is not None:
        cache_cfg["num_workers"] = int(cache_workers)
    if any(v is not None for v in (train_max, val_max, test_max)):
        cache_cfg.setdefault("max_windows", {})
        if train_max is not None:
            cache_cfg["max_windows"]["train"] = train_max
        if val_max is not None:
            cache_cfg["max_windows"]["val"] = val_max
        if test_max is not None:
            cache_cfg["max_windows"]["test"] = test_max


# ----------------------------------------------------------------------------------------------------------------------
def apply_val_cache_limit_for_sampled_validation(
    cfg_mmt: ExperimentConfig,
    *,
    explicit_val_max: int | None = None,
) -> int | None:
    """
    Cap val cache to a fixed stratified subset for sampled native NRMSE validation.

    When ``sampled_nrmse`` is enabled, val persistent cache uses a deterministic
    per-shot stratified selection (``ceil(budget / n_val_shots)`` per shot, capped
    at ``budget``). The subset emb cache is extracted from the full parent emb cache
    when present; native sidecar is built only for the selected windows.

    The explicit val limit wins; otherwise sampled_nrmse controls whether
    to construct the subset and sampled_nrmse_windows supplies its budget.
    The seed selects reproducible window identities across epochs; storing
    both the selection specification and max_windows.val enables the cache
    builder and on-demand path to consume equivalent selection settings.
    Returns the chosen budget, or None when disabled.
    """

    if explicit_val_max is not None:
        budget = int(explicit_val_max)
    else:
        diffusion_cfg = cfg_mmt.raw.get("diffusion") or {}
        validation_cfg = diffusion_cfg.get("validation") or {}
        if not isinstance(validation_cfg, Mapping):
            return None
        if not bool(validation_cfg.get("sampled_nrmse", True)):
            return None
        budget = int(validation_cfg.get("sampled_nrmse_windows", DEFAULT_DIFFUSION_SAMPLED_VAL_WINDOWS))
        if budget <= 0:
            return None

    # Use a stratified validation sample rather than keeping only the first windows encountered.
    cache_cfg = cfg_mmt.raw.setdefault("data", {}).setdefault("cache", {})

    diffusion_cfg = cfg_mmt.raw.get("diffusion") or {}
    validation_cfg = diffusion_cfg.get("validation") or {}
    selection_seed = DEFAULT_STRATIFIED_VAL_SELECTION_SEED
    if isinstance(validation_cfg, Mapping):
        selection_seed = int(validation_cfg.get("sampled_nrmse_seed", DEFAULT_STRATIFIED_VAL_SELECTION_SEED))

    selection = stratified_selection_spec(budget=budget, seed=selection_seed)
    cache_cfg["window_selection"] = selection

    max_windows_cfg = cache_cfg.setdefault("max_windows", {})
    current = max_windows_cfg.get("val")
    max_windows_cfg["val"] = budget
    logger.info(
        "Val cache stratified selection enabled: budget=%d seed=%d (max_windows.val was %s)",
        budget,
        selection_seed,
        "unbounded" if current is None else int(current),
    )
    return budget


def apply_local_data_overrides(
    cfg_mmt: ExperimentConfig,
    *,
    local_path: str | None = None,
    split_manifest_path: str | None = None,
) -> None:
    """Apply optional local data CLI overrides."""

    # Record the explicit local root before dataset/split resolution occurs.
    if local_path is not None:
        cfg_mmt.raw["data"]["local"] = True
        cfg_mmt.raw["data"]["local_path"] = str(Path(local_path).expanduser().resolve())
    if split_manifest_path is not None:
        cfg_mmt.raw["data"].setdefault("local_zarr_split", {})
        cfg_mmt.raw["data"]["local_zarr_split"]["split_manifest_path"] = str(Path(split_manifest_path).expanduser().resolve())
