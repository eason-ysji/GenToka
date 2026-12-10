"""
Embedding resolution orchestration for pretrain, finetune, and eval phases.

This module owns the phase-level embedding decisions:
- pretrain: optionally tune and snapshot DCT3D overrides
- finetune: choose source/config mode, validate inherited roles, trigger retunes
- eval: load the training run's resolved embedding artifacts

It converts the merged experiment config plus task signal definitions into the final embedding artifacts and
codec-ready signal specs used by each run phase.

A signal spec records the role, modality, native shape and encoded dimensions;
its codec performs the corresponding numerical transform. Rank-mode DCT3D
needs both the YAML override and the coefficient-index array. Rebuild specs
after staging or tuning so the model and collator use the same dimensions as
the finalized codecs. These artifacts are independent of checkpoint weights.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any
import yaml

from mmt.data import build_signal_specs, build_codecs
from mmt.data.signal_spec import SignalSpecRegistry
from mmt.utils.config.schema import ExperimentConfig
from mmt.utils.paths import REPO_ROOT
from mmt.utils.distributed import barrier, is_distributed, is_rank0

from .tune_dct3d import (
    run_dct3d_tuning,
    load_embeddings_overrides,
)


# ----------------------------------------------------------------------------------------------------------------------

logger = logging.getLogger("mmt.EmbeddingResolution")


def _resolve_run_dir(path_like: str) -> Path:
    """
    Resolve absolute paths directly; otherwise prefer a repository-relative
    directory before treating the value as a run ID under runs/. The second
    candidate is returned even if absent so the caller can report the expected path.
    """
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


# ======================================================================================================================
# Config Snapshot Helper
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def save_config_snapshot(
    cfg_mmt: ExperimentConfig,
    run_dir: Path,
    logger_inst: logging.Logger | None = None,
) -> Path:
    """
    Save config snapshot to run_dir/{run_id}.yaml.

    This helper unifies the config snapshot saving pattern used in both  pretrain and finetune phases after embedding
    resolution.

    Parameters
    ----------
    cfg_mmt : ExperimentConfig
        Merged experiment config (ExperimentConfig object).
    run_dir : Path
        Run directory where config snapshot will be saved.
    logger_inst : logging.Logger
        Logger for logging the save location.
        Optional. Default: None.

    Returns
    -------
    Path
        Path to the saved config file.

    The persisted global configuration now includes the role/name overrides
    and relative coefficient paths used by codec construction. Subsequent
    resume/eval reconstruct the same feature dimensions from this snapshot.
    """

    # Replace the initial recipe snapshot with the resolved embedding settings after fitting.
    config_snapshot_path = run_dir / f"{cfg_mmt.run_id}.yaml"
    with config_snapshot_path.open(mode="w", encoding="utf-8") as f:
        yaml.safe_dump(cfg_mmt.raw, f, sort_keys=False)

    if logger_inst is not None:
        logger_inst.info("Saved config snapshot → %s", config_snapshot_path)

    return config_snapshot_path


# ======================================================================================================================
# Other supporting methods
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def stage_task_used_dct3d_artifacts_from_source(  # NOSONAR - Ignore cognitive complexity
    source_run_dir: Path,
    run_dir: Path,
    signals_by_role: Mapping[str, Any],
    current_signal_specs: SignalSpecRegistry | None = None,
) -> bool:
    """
    Stage only task-used DCT3D artifacts from a source run.

    The destination finetune run receives only the source artifacts required for the current task. This includes
    task-used signals that may later be re-tuned, since their files and YAML entries are overwritten in-place by
    the tuning step.

    Parameters
    ----------
    source_run_dir : Path
        Source training run directory.
    run_dir : Path
        Destination finetune run directory.
    signals_by_role : Mapping[str, Any]
        Task-used signals keyed by role. Each role value may be either a mapping of signal name -> modality or an
        iterable of signal names.
    current_signal_specs : SignalSpecRegistry | None
        Current run signal specs before source overrides are merged. If provided, source DCT artifacts are staged only
        for signals that are still configured as DCT3D in the current run.

    Returns
    -------
    bool
        True if the source DCT3D YAML exists (including a standalone codec
        artifact directory); False if no such YAML exists.

    The source can be either a full run directory with embeddings/ or a
    standalone directory containing dct3d.yaml. The copied rank-index arrays
    preserve their original relative filenames, so encoder_kwargs continue
    to resolve beneath the destination embeddings directory. Missing index
    files are not synthesized here: final codec construction validates
    what is required. Staging does not copy model parameters.
    """

    src_emb = source_run_dir / "embeddings"
    if not src_emb.exists():
        src_emb = source_run_dir
    if not (src_emb / "dct3d.yaml").is_file():
        return False

    # Do not try to copy coefficient files onto themselves when the source
    # and destination are already the same run.
    if source_run_dir.resolve() == run_dir.resolve():
        return True

    with (src_emb / "dct3d.yaml").open(encoding="utf-8") as f:
        src_overrides = (yaml.safe_load(f) or {}).get("embeddings", {}).get("per_signal_overrides", {})
    filtered_overrides: dict = {}
    dst_emb = run_dir / "embeddings"

    # Stage only artifacts referenced by this task's roles, rather than copying unrelated source codecs.
    for role, role_signals in signals_by_role.items():
        role_overrides = src_overrides.get(role)
        if not isinstance(role_overrides, dict):
            continue

        if isinstance(role_signals, dict):
            signal_names = role_signals.keys()
        else:
            signal_names = role_signals

        for sig_name in signal_names:
            if sig_name not in role_overrides:
                continue

            if current_signal_specs is not None:
                current_spec = current_signal_specs.get(role, sig_name)
                if (current_spec is None) or (current_spec.encoder_name != "dct3d"):
                    continue

            sig_override = role_overrides[sig_name]
            # Preserve the complete codec configuration, not only the coefficient
            # count: two sets with equal K can encode different frequencies.
            filtered_overrides.setdefault(role, {})[sig_name] = sig_override

            if not isinstance(sig_override, dict):
                continue

            encoder_kwargs = sig_override.get("encoder_kwargs")
            if not isinstance(encoder_kwargs, dict):
                continue

            # The YAML names the coefficient-index artifact relative to embeddings/.
            # The destination preserves this path even if the role is later refitted.
            coeff_indices_path = encoder_kwargs.get("coeff_indices_path")
            if not isinstance(coeff_indices_path, str):
                continue

            src_indices = src_emb / coeff_indices_path
            if not src_indices.exists():
                continue

            dst_indices = dst_emb / coeff_indices_path
            dst_indices.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src=src_indices, dst=dst_indices)

    # Publish the filtered override map next to the coefficient index files used by the downstream run.
    dst_emb.mkdir(parents=True, exist_ok=True)
    dct3d_yaml_path = dst_emb / "dct3d.yaml"
    with dct3d_yaml_path.open(mode="w", encoding="utf-8") as f:
        yaml.safe_dump(
            {"embeddings": {"per_signal_overrides": filtered_overrides}},
            f,
            sort_keys=False,
            default_flow_style=False,
        )

    logger.info(
        "Staged task-used DCT3D artifacts from %s -> %s",
        src_emb,
        dst_emb,
    )

    return True


# ----------------------------------------------------------------------------------------------------------------------
def resolve_pretrain_embeddings(
    cfg_mmt: ExperimentConfig,
    signals_by_role: Mapping[str, Any],
    dict_task_metadata: Mapping[str, Any],
    run_dir: Path,
    cfg_task: Mapping[str, Any],
) -> tuple[SignalSpecRegistry, dict]:
    """
    Resolve embeddings for pretrain phase with optional tuning.

    This function handles the pretrain embedding workflow:
    1. Check if any roles need tuning
    2. If yes: build initial signal_specs, run tuning, merge overrides, save config
    3. Build final signal_specs with tuned config
    4. Build codecs from embeddings_dir
    5. Return (signal_specs, codecs)

    Parameters
    ----------
    cfg_mmt : ExperimentConfig
        Merged experiment config.
    signals_by_role : Mapping[str, Any]
        Dict mapping role -> list of signal names.
    dict_task_metadata : Mapping[str, Any]
        Task metadata from get_task_metadata().
    run_dir : Path
        Training run directory.
    cfg_task : Mapping[str, Any]
        Benchmark task definition (dictionary from load_task_definition()).

    Returns
    -------
    tuple[SignalSpecRegistry, dict]
        (signal_specs, codecs) ready for model construction.

    The initial spec describes native chunk geometry from chunk_length in seconds
    and the metadata for each role. Fitting produces role/name-specific index
    sets; each final embedding_dim is the retained coefficient count (or the
    configured dimension for an untuned codec). The returned codecs are keyed
    by numeric signal ID, exactly matching the registry used by the transforms.
    Under DDP, the write occurs on rank zero before a barrier.
    """

    # Determine the codec-fitting scope by role before constructing the tuned signal dimensions.
    cfg_tune_emb = cfg_mmt.embeddings.get("tune_embeddings", {})
    roles_cfg = cfg_tune_emb.get("roles", {})
    roles_to_tune = [r for r in ("input", "actuator", "output") if roles_cfg.get(r, True)]

    if roles_to_tune:
        if not is_distributed() or is_rank0():
            # Step 1: build initial signal_specs with default (spatial) config for tuning
            signal_specs = build_signal_specs(
                embeddings_cfg=cfg_mmt.embeddings,
                signals_by_role=signals_by_role,
                dict_metadata=dict_task_metadata,
                chunk_length_sec=cfg_mmt.preprocess["chunk"]["chunk_length"],
                log_summary=False,
            )

            # Step 2: tune DCT3D coefficients and save indices to run_dir/embeddings/
            logger.info("")
            per_signal_overrides = run_dct3d_tuning(
                cfg_mmt=cfg_mmt,
                signal_specs=signal_specs,
                cfg_task=cfg_task,
                dict_task_metadata=dict_task_metadata,
                run_dir=run_dir,
                roles=roles_to_tune,
            )

            # Step 3: update in-memory config with rank-mode overrides
            cfg_mmt.raw["embeddings"].setdefault("per_signal_overrides", {})
            for role, sigs in per_signal_overrides.items():
                cfg_mmt.raw["embeddings"]["per_signal_overrides"].setdefault(role, {})
                cfg_mmt.raw["embeddings"]["per_signal_overrides"][role].update(sigs)

            # Step 4: save config snapshot to capture tuned per_signal_overrides
            save_config_snapshot(cfg_mmt=cfg_mmt, run_dir=run_dir, logger_inst=logger)

        # Exactly one rank writes tuned indices; the others reload the same
        # artifact overrides before constructing their local codecs.
        if is_distributed():
            barrier()
            if not is_rank0():
                inherited_overrides = load_embeddings_overrides(run_dir=run_dir)
                cfg_mmt.raw["embeddings"].setdefault("per_signal_overrides", {})
                # The writer published the complete override YAML; waiting ranks must
                # load the resolved artifacts instead of independently fitting indices.
                cfg_mmt.raw["embeddings"]["per_signal_overrides"] = inherited_overrides

    # Step 5: (re)build signal_specs with tuned config (rank-mode dims)
    logger.info("")
    signal_specs = build_signal_specs(
        embeddings_cfg=cfg_mmt.embeddings,
        signals_by_role=signals_by_role,
        dict_metadata=dict_task_metadata,
        chunk_length_sec=cfg_mmt.preprocess["chunk"]["chunk_length"],
    )

    # Step 6: build codecs — indices live in run_dir/embeddings/
    embeddings_dir = run_dir / "embeddings"

    codecs = build_codecs(signal_specs=signal_specs, config_dir=embeddings_dir)

    return signal_specs, codecs


# ----------------------------------------------------------------------------------------------------------------------
def _validate_inherited_embeddings_strict(  # NOSONAR - Ignore cognitive complexity
    per_signal_overrides: Mapping[str, Any],
    signals_by_role: Mapping[str, Any],
    roles_to_inherit: list[str],
    signal_specs: SignalSpecRegistry,
) -> None:
    """
    Strict validation: check signal-level DCT3D parameters for inherited roles.

    For each inherited role:
    1. Role must exist in overrides
    2. For each signal in that role with encoder_name='dct3d':
       - Signal must exist in overrides[role]
       - Must have 'encoder_name': 'dct3d'
       - Must have 'encoder_kwargs' with required keys:
         * selection_mode='rank'
         * coeff_indices_path
         * coeff_shape
         * num_coeffs

    Parameters
    ----------
    per_signal_overrides : Mapping[str, Any]
        Loaded overrides from source run's dct3d.yaml.
    signals_by_role : Mapping[str, Any]
        Dict mapping role -> list of signal names for current task.
    roles_to_inherit : list[str]
        List of roles that should be inherited (not re-tuned).
    signal_specs : SignalSpecRegistry
        Signal spec registry (built with default config before inheritance).

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If validation fails with detailed message about missing/invalid entries.
    TypeError
        If validation fails with detailed message about invalid types.

    The role/name key is important: a physical signal that appears as input
    and output may use different dimensions or coefficient sets. Validation
    is structural here; it does not inspect the actual index file or guarantee
    that coefficient shape agrees with native geometry. The codec builder
    subsequently resolves and loads those files.
    """

    for role in roles_to_inherit:
        role_signals = signals_by_role.get(role, [])
        if not role_signals:
            # Nothing to inherit/validate for this role in the current task.
            continue

        # Identity/native signals do not have rank-mode artifacts to inherit.
        # In particular, Task 6's derived scalar output is deliberately new
        # and must not require a fictitious source DCT entry.
        # Strict inheritance applies to codecs requiring fitted DCT3D artifacts.
        # Identity and other configured encoder types do not use this contract.
        dct_signal_names = [
            sig_name
            for sig_name in role_signals
            if (
                (signal_specs.get(role, sig_name) is not None)
                and signal_specs.get(role, sig_name).encoder_name == "dct3d"
            )
        ]
        if not dct_signal_names:
            continue

        # Check role exists
        if role not in per_signal_overrides:
            raise ValueError(
                f"embeddings.mode=source: inherited role '{role}' has no entries in source embeddings/dct3d.yaml. "
                f"Source model may not have used DCT3D rank-mode tuning for this role. "
                f"Switch to embeddings.mode=config to use current config defaults instead, or set "
                f"tune_embeddings.roles.{role}=true to re-tune from scratch."
            )

        role_overrides = per_signal_overrides[role]

        # Check each DCT3D signal in this role
        for sig_name in dct_signal_names:
            spec = signal_specs.get(role, sig_name)
            assert spec is not None and spec.encoder_name == "dct3d"

            # Signal must exist in overrides
            if sig_name not in role_overrides:
                raise ValueError(
                    f"embeddings.mode=source: inherited role '{role}' is missing signal "
                    f"'{sig_name}' in source embeddings/dct3d.yaml. Expected all DCT3D signals "
                    f"for inherited roles to have rank-mode overrides. Available signals in "
                    f"source: {list(role_overrides.keys())}."
                )

            sig_override = role_overrides[sig_name]

            # Validate structure
            if not isinstance(sig_override, dict):
                raise TypeError(
                    f"embeddings.mode=source: invalid override for {role}:{sig_name}. "
                    f"Expected dict, got {type(sig_override).__name__}"
                )

            # Check encoder_name
            if sig_override.get("encoder_name") != "dct3d":
                raise TypeError(
                    f"embeddings.mode=source: {role}:{sig_name} has encoder_name='{sig_override.get('encoder_name')}', "
                    f"expected 'dct3d'."
                )

            # Check encoder_kwargs
            kwargs = sig_override.get("encoder_kwargs")
            if not isinstance(kwargs, dict):
                raise TypeError(
                    f"embeddings.mode=source: {role}:{sig_name} missing or invalid 'encoder_kwargs' (expected dict)."
                )

            # Check required kwargs fields
            required_fields = [
                "selection_mode",
                "coeff_indices_path",
                "coeff_shape",
                "num_coeffs",
            ]
            missing = [f for f in required_fields if f not in kwargs]
            if missing:
                raise ValueError(
                    f"embeddings.mode=source: {role}:{sig_name} encoder_kwargs missing required fields: {missing}."
                )

            # Check selection_mode is 'rank'
            # A spatial/default override with a matching signal name is not a fitted
            # rank selection; strict source mode requires its saved index definition.
            if kwargs["selection_mode"] != "rank":
                raise ValueError(
                    f"embeddings.mode=source: {role}:{sig_name} has selection_mode='{kwargs['selection_mode']}', "
                    f"expected 'rank' for inherited embeddings."
                )

    logger.info(
        "Strict validation passed: all DCT3D signals for inherited roles %s have valid rank-mode overrides",
        roles_to_inherit,
    )


# ----------------------------------------------------------------------------------------------------------------------
def resolve_finetune_embeddings(  # NOSONAR - Ignore cognitive complexity
    cfg_mmt: ExperimentConfig,
    signals_by_role: Mapping[str, Any],
    dict_task_metadata: Mapping[str, Any],
    run_dir: Path,
    cfg_task: Mapping[str, Any],
) -> tuple[SignalSpecRegistry, dict]:
    """
    Resolve embeddings for finetune phase with mode/tune/inherit logic.

    This function handles the complex finetune embedding workflow:
    - mode=source: stage task-used source DCT3D artifacts, inherit/retune per
      role with strict validation
    - mode=config: use config defaults directly (no source artifacts)

    Parameters
    ----------
    cfg_mmt : ExperimentConfig
        Merged experiment config.
    signals_by_role : Mapping[str, Any]
        Dict mapping role -> list of signal names.
    dict_task_metadata : Mapping[str, Any]
        Task metadata from get_task_metadata().
    run_dir : Path
        Finetune run directory.
    cfg_task : Mapping[str, Any]
        Benchmark task definition (dictionary from load_task_definition()).

    Returns
    -------
    tuple[SignalSpecRegistry, dict]
        (signal_specs, codecs) ready for model construction.

    Raises
    ------
    ValueError
        If mode is invalid, or if mode=config with roles_to_tune, or if  strict validation fails for inherited
        embeddings.
    FileNotFoundError
        If mode=source, a source run is configured, source embeddings do not exist, and roles need inheriting.

    The codec source is chosen independently from the source checkpoint;
    embeddings.source_run_dir overrides model_source.run_dir when present.
    Inherited artifacts are selected using the current task's codec choices,
    so new identity outputs can coexist with inherited DCT3D inputs. If a
    role is retuned its newly fitted entries take precedence in the role/name
    override map. If no source is specified, unselected roles retain current
    defaults. The caller obtains a rebuilt registry plus an integer-ID keyed
    codec mapping only after all writes/merges complete.
    """

    cfg_emb = cfg_mmt.embeddings
    cfg_tune_emb = cfg_emb.get("tune_embeddings", {})
    roles_cfg = cfg_tune_emb.get("roles", {})
    emb_mode = cfg_emb.get("mode", "source")

    # Validate mode
    # Choose codec provenance before any writes. Config-only mode cannot
    # retune a source codec, since it explicitly opts out of artifact inheritance.
    if emb_mode not in ["source", "config"]:
        raise ValueError(f"embeddings.mode must be 'source' or 'config', got '{emb_mode}'")

    roles_to_tune = [r for r in ["input", "actuator", "output"] if roles_cfg.get(r, False)]

    # Validate mode=config does not have roles_to_tune
    if (emb_mode == "config") and roles_to_tune:
        raise ValueError(
            f"embeddings.mode=config does not support re-tuning roles (got tune_embeddings.roles={roles_to_tune}). "
            "Set all roles to false or switch to mode=source."
        )

    # Source mode may inherit existing rank indices and optionally refit only selected roles.
    if emb_mode == "source":
        # Roles not selected for tuning require the source specification when one
        # is configured, so a source mismatch is caught before model construction.
        roles_to_inherit = [r for r in ["input", "actuator", "output"] if r not in roles_to_tune]
        logger.info("")
        logger.info(
            "Embeddings mode=source | retune=%s | inherit=%s",
            roles_to_tune or "none",
            roles_to_inherit or "none",
        )

        source_run_dir = None
        # A codec artifact directory may be shared independently of the backbone
        # checkpoint; this explicit setting wins even in scratch fine-tuning.
        embedding_source_raw = cfg_emb.get("source_run_dir")
        # Explicit codec sources may be artifact-only directories, distinct
        # from the run whose model weights initialize finetuning.
        if embedding_source_raw:
            source_run_dir = _resolve_run_dir(str(embedding_source_raw))
            logger.info("Using explicit embedding source run: %s", source_run_dir)
        else:
            # Step 1: Optional source inheritance path
            model_source_cfg = cfg_mmt.raw.get("model_source")
            if isinstance(model_source_cfg, dict):
                run_dir_src = model_source_cfg.get("run_dir")
                if run_dir_src:
                    source_run_dir = Path(str(run_dir_src))

        if source_run_dir is not None:
            src_emb = source_run_dir / "embeddings"
            signal_specs_for_inheritance = build_signal_specs(
                embeddings_cfg=cfg_mmt.embeddings,
                signals_by_role=signals_by_role,
                dict_metadata=dict_task_metadata,
                chunk_length_sec=cfg_mmt.preprocess["chunk"]["chunk_length"],
                log_summary=False,
            )
            source_embeddings_available = stage_task_used_dct3d_artifacts_from_source(
                source_run_dir=source_run_dir,
                run_dir=run_dir,
                signals_by_role=signals_by_role,
                current_signal_specs=signal_specs_for_inheritance,
            )

            if (not source_embeddings_available) and roles_to_inherit:
                raise FileNotFoundError(
                    f"embeddings.mode=source requires source embeddings at {src_emb} for inherited roles "
                    f"{roles_to_inherit}. Ensure the source model was trained with DCT3D rank-mode tuning, or set all "
                    f"tune_embeddings.roles to true to re-tune from scratch, or switch to embeddings.mode=config."
                )

            # Step 2: Load inherited overrides and perform strict validation
            per_signal_overrides = load_embeddings_overrides(run_dir=run_dir)

            if roles_to_inherit:
                # Strict validation: check signal-level parameters
                _validate_inherited_embeddings_strict(
                    per_signal_overrides=per_signal_overrides,
                    signals_by_role=signals_by_role,
                    roles_to_inherit=roles_to_inherit,
                    signal_specs=signal_specs_for_inheritance,
                )

            # Step 3: Merge inherited overrides into config
            if per_signal_overrides:
                cfg_mmt.raw["embeddings"].setdefault("per_signal_overrides", {})
                for role, sigs in per_signal_overrides.items():
                    cfg_mmt.raw["embeddings"]["per_signal_overrides"].setdefault(role, {})
                    cfg_mmt.raw["embeddings"]["per_signal_overrides"][role].update(sigs)
        elif roles_to_inherit:
            logger.info(
                "Embeddings mode=source without source model: inherited roles %s will use current config defaults.",
                roles_to_inherit,
            )

        # Step 4: Re-tune selected roles (overwrites their files in run_dir/embeddings/)
        if roles_to_tune:
            signal_specs = build_signal_specs(
                embeddings_cfg=cfg_mmt.embeddings,
                signals_by_role=signals_by_role,
                dict_metadata=dict_task_metadata,
                chunk_length_sec=cfg_mmt.preprocess["chunk"]["chunk_length"],
                log_summary=False,
            )
            logger.info("Re-tuning DCT3D embeddings for roles: %s", roles_to_tune)
            new_overrides = run_dct3d_tuning(
                cfg_mmt=cfg_mmt,
                signal_specs=signal_specs,
                cfg_task=cfg_task,
                dict_task_metadata=dict_task_metadata,
                run_dir=run_dir,
                roles=roles_to_tune,
            )
            cfg_mmt.raw["embeddings"].setdefault("per_signal_overrides", {})
            for role, sigs in new_overrides.items():
                cfg_mmt.raw["embeddings"]["per_signal_overrides"].setdefault(role, {})
                cfg_mmt.raw["embeddings"]["per_signal_overrides"][role].update(sigs)

        # Step 5: Save config snapshot to capture final per_signal_overrides
        save_config_snapshot(cfg_mmt=cfg_mmt, run_dir=run_dir, logger_inst=logger)

    else:  # -> I.e., emb_mode is "config"
        logger.info("")
        logger.info("Embeddings mode=config: using emb_profile config directly (no source artifacts)")
        save_config_snapshot(cfg_mmt=cfg_mmt, run_dir=run_dir, logger_inst=logger)

    # Step 6: (Re)build signal_specs with final config
    logger.info("")
    signal_specs = build_signal_specs(
        embeddings_cfg=cfg_mmt.embeddings,
        signals_by_role=signals_by_role,
        dict_metadata=dict_task_metadata,
        chunk_length_sec=cfg_mmt.preprocess["chunk"]["chunk_length"],
    )

    # Step 7: Build codecs — indices live in run_dir/embeddings/
    embeddings_dir = run_dir / "embeddings"
    codecs = build_codecs(signal_specs=signal_specs, config_dir=embeddings_dir)

    return signal_specs, codecs


# ----------------------------------------------------------------------------------------------------------------------
def _find_missing_dct3d_signals(
    per_signal_overrides: Mapping[str, Any],
    signals_by_role: Mapping[str, Any],
    signal_specs: SignalSpecRegistry,
) -> list[tuple[str, str]]:
    """
    List (role, name) pairs which use DCT3D but lack a saved override.
    Resume logs these as default-only codecs rather than assuming that every
    DCT signal in the original run was tuned.
    """
    missing: list[tuple[str, str]] = []
    for role, role_signals in signals_by_role.items():
        if isinstance(role_signals, Mapping):
            sig_names = list(role_signals.keys())
        else:
            sig_names = list(role_signals)

        for sig_name in sig_names:
            spec = signal_specs.get(role, sig_name)
            if (spec is None) or (spec.encoder_name != "dct3d"):
                continue
            role_overrides = per_signal_overrides.get(role, {})
            if sig_name not in role_overrides:
                missing.append((role, sig_name))
    return missing


# ----------------------------------------------------------------------------------------------------------------------
def _validate_rank_overrides_present(
    per_signal_overrides: Mapping[str, Any],
    signal_specs: SignalSpecRegistry,
) -> None:
    """
    Validate rank-mode overrides that are already persisted in the run directory.

    Check only current DCT3D signals in the persisted map. Rank mode requires
    the path to its index array, its full coefficient shape, and retained
    count; spatial/default entries do not require these fields.
    """

    for role, role_overrides in per_signal_overrides.items():
        if not isinstance(role_overrides, Mapping):
            raise TypeError(
                f"Resume embeddings: invalid overrides for role={role!r}. Expected mapping, got "
                f"{type(role_overrides).__name__}."
            )
        for sig_name, sig_override in role_overrides.items():
            spec = signal_specs.get(role, sig_name)
            if (spec is None) or (spec.encoder_name != "dct3d"):
                continue
            if not isinstance(sig_override, dict):
                raise TypeError(
                    f"Resume embeddings: invalid override for {role}:{sig_name}. "
                    f"Expected dict, got {type(sig_override).__name__}"
                )
            kwargs = sig_override.get("encoder_kwargs")
            if not isinstance(kwargs, Mapping):
                raise TypeError(
                    f"Resume embeddings: missing encoder_kwargs for {role}:{sig_name}."
                )
            if kwargs.get("selection_mode") != "rank":
                continue
            for key in ("coeff_indices_path", "coeff_shape", "num_coeffs"):
                if key not in kwargs:
                    raise ValueError(
                        f"Resume embeddings: rank override for {role}:{sig_name} missing {key!r}."
                    )


# ----------------------------------------------------------------------------------------------------------------------
def resolve_resume_finetune_embeddings(  # NOSONAR - Ignore cognitive complexity
    cfg_mmt: ExperimentConfig,
    signals_by_role: Mapping[str, Any],
    dict_task_metadata: Mapping[str, Any],
    run_dir: Path,
    cfg_task: Mapping[str, Any],
) -> tuple[SignalSpecRegistry, dict]:
    """
    Load finetune embeddings from an existing run and resume training.

    Resume must preserve the exact embedding artifacts used when the checkpoint was
    written. Signals without rank-mode overrides keep their configured defaults, which
    matches the original finetune path when only a subset of roles/signals was tuned.

    Resume disables tuning for every role and merges already saved overrides
    into the current snapshot before recomputing spec dimensions. DCT3D
    entries without rank artifacts may legitimately be configured defaults,
    but a missing/empty override map is rejected in this resume path.
    """

    del cfg_task  # Resume never re-tunes; kept for API symmetry with finetune resolver.

    logger.info("")
    logger.info("Embeddings resume mode: using existing artifacts in %s", run_dir)

    roles_cfg = cfg_mmt.embeddings.setdefault("tune_embeddings", {}).setdefault("roles", {})
    for role in ("input", "actuator", "output"):
        # Even if the original fresh recipe requested tuning, continuation
        # reconstructs the existing latent representation rather than fitting.
        roles_cfg[role] = False

    # Resume must load the staged index choices rather than fitting again on the present dataset.
    per_signal_overrides = load_embeddings_overrides(run_dir=run_dir)
    if not per_signal_overrides:
        raise FileNotFoundError(
            f"Resume requires existing rank-mode artifacts at {run_dir / 'embeddings' / 'dct3d.yaml'}."
        )

    signal_specs_for_check = build_signal_specs(
        embeddings_cfg=cfg_mmt.embeddings,
        signals_by_role=signals_by_role,
        dict_metadata=dict_task_metadata,
        chunk_length_sec=cfg_mmt.preprocess["chunk"]["chunk_length"],
        log_summary=False,
    )
    # Do not conflate a spatial-mode/default DCT3D codec with a missing rank
    # artifact: the saved configuration determines whether indices are required.
    default_only = _find_missing_dct3d_signals(
        per_signal_overrides=per_signal_overrides,
        signals_by_role=signals_by_role,
        signal_specs=signal_specs_for_check,
    )
    if default_only:
        logger.info(
            "Resume: %d DCT3D signal(s) use config defaults (no rank override): %s",
            len(default_only),
            [f"{role}:{name}" for role, name in default_only],
        )

    _validate_rank_overrides_present(
        per_signal_overrides=per_signal_overrides,
        signal_specs=signal_specs_for_check,
    )

    # Apply the saved overrides before deriving the dimensions expected by checkpoint weights.
    cfg_mmt.raw["embeddings"].setdefault("per_signal_overrides", {})
    for role, sigs in per_signal_overrides.items():
        cfg_mmt.raw["embeddings"]["per_signal_overrides"].setdefault(role, {})
        cfg_mmt.raw["embeddings"]["per_signal_overrides"][role].update(sigs)

    logger.info("")
    signal_specs = build_signal_specs(
        embeddings_cfg=cfg_mmt.embeddings,
        signals_by_role=signals_by_role,
        dict_metadata=dict_task_metadata,
        chunk_length_sec=cfg_mmt.preprocess["chunk"]["chunk_length"],
    )

    embeddings_dir = run_dir / "embeddings"
    codecs = build_codecs(signal_specs=signal_specs, config_dir=embeddings_dir)

    return signal_specs, codecs


# ----------------------------------------------------------------------------------------------------------------------
def load_resolved_embeddings_from_run_snapshot(
    *,
    cfg_mmt: ExperimentConfig,
    signals_by_role: Mapping[str, Any],
    dict_task_metadata: Mapping[str, Any],
    run_dir: Path,
) -> tuple[SignalSpecRegistry, dict]:
    """
    Reload resolved embeddings on non-rank0 DDP workers after rank0 wrote the run snapshot.

    Expects ``run_dir/<run_id>.yaml`` and ``run_dir/embeddings/`` to exist.

    The entire cfg_mmt.raw mapping is refreshed in place (not only embeddings)
    so secondary workers share resolved run settings and build local codecs
    using the exact same artifact directory. Missing or non-mapping snapshots
    are errors.
    """

    cfg_path = run_dir / f"{cfg_mmt.run_id}.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Resolved finetune config snapshot not found: {cfg_path}")

    with cfg_path.open(encoding="utf-8") as f:
        resolved_cfg = yaml.safe_load(f) or {}
    if not isinstance(resolved_cfg, dict):
        raise TypeError(f"Resolved finetune config snapshot must contain a mapping: {cfg_path}")

    # Refresh the config object in place so all callers use the same resolved snapshot.
    # Replacing rather than selectively updating raw ensures stale rank-local
    # settings cannot leak into the resolved final configuration.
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


# ----------------------------------------------------------------------------------------------------------------------
def resolve_eval_embeddings(
    cfg_mmt: ExperimentConfig,
    signals_by_role: Mapping[str, Any],
    dict_task_metadata: Mapping[str, Any],
    train_run_dir: Path,
) -> tuple:
    """
    Resolve embeddings for eval phase from training run.

    This function loads the embeddings configuration from the training run
    and builds signal_specs + codecs for evaluation.

    Parameters
    ----------
    cfg_mmt : ExperimentConfig
        Merged experiment config.
    signals_by_role : Mapping[str, Any]
        Dict mapping role -> list of signal names.
    dict_task_metadata : Mapping[str, Any]
        Task metadata from get_task_metadata().
    train_run_dir : Path
        Training run directory to load embeddings from.

    Returns
    -------
    tuple
        (signal_specs, codecs) ready for model construction.

    Evaluation never fits from the test cohort. In source mode it merges
    saved DCT3D overrides into the inherited config; config mode uses the
    source's configured codecs without consulting a rank YAML. Specs and
    codecs are rebuilt together before the evaluation model is created.
    """

    # Load per-signal rank-mode overrides from training run unless the source
    # explicitly used config-mode embeddings.
    emb_mode = cfg_mmt.embeddings.get("mode", "source")
    # The source snapshot representation governs eval; do not refit on the
    # test set or accidentally merge rank artifacts into config-only codecs.
    per_signal_overrides = {} if emb_mode == "config" else load_embeddings_overrides(train_run_dir)

    if emb_mode == "config":
        logger.info("Eval embeddings mode=config: using source config defaults without rank-mode artifacts.")
    elif not per_signal_overrides:
        logger.warning(
            "No rank-mode embeddings found in %s. "
            "Signal specs will use config defaults — verify this matches training.",
            train_run_dir / "embeddings",
        )

    # Merge overrides into config
    if per_signal_overrides:
        cfg_mmt.raw["embeddings"].setdefault("per_signal_overrides", {})
        for role, sigs in per_signal_overrides.items():
            cfg_mmt.raw["embeddings"]["per_signal_overrides"].setdefault(role, {})
            cfg_mmt.raw["embeddings"]["per_signal_overrides"][role].update(sigs)

    # Build signal_specs with loaded config
    logger.info("")
    signal_specs = build_signal_specs(
        embeddings_cfg=cfg_mmt.embeddings,
        signals_by_role=signals_by_role,
        dict_metadata=dict_task_metadata,
        chunk_length_sec=cfg_mmt.preprocess["chunk"]["chunk_length"],
    )

    # Build codecs — indices live in training run's embeddings folder
    embeddings_dir = train_run_dir / "embeddings"
    codecs = build_codecs(signal_specs=signal_specs, config_dir=embeddings_dir)

    return signal_specs, codecs
