"""
DCT3D embedding tuning orchestration for MAST.

This module is intentionally orchestration-first:

- dataset construction and streaming for a small tuning subset,
- transform wiring (`TuneRankedDCT3DTransform`) with role-specific objective config (thresholds, guardrails, budgets),
- persistence of run-local artifacts (`dct3d_indices/*.npy`, `dct3d.yaml`),
- loading helpers for downstream finetune/eval inheritance.

The transform owns selection policy and signal-level metadata computation.
This module consumes that output and writes stable runtime artifacts. The
selection uses the training split only; evaluation never fits a new basis.
The index arrays are paired with their coefficient-grid shape in the YAML,
allowing the same retained coefficients to be decoded at inference.

Main entrypoints
----------------
- `run_dct3d_tuning(...)`
  Runs tuning and writes:
  - `runs/<run_id>/embeddings/dct3d_indices/<role>_<signal>.npy`
  - `runs/<run_id>/embeddings/dct3d.yaml`
- `load_embeddings_overrides(...)`
  Reads `dct3d.yaml` and returns `embeddings.per_signal_overrides`.

Persisted rank metadata
-----------------------
Each tuned signal in `dct3d.yaml` stores rank-mode kwargs and tuning metadata:
- `coeff_shape`, `num_coeffs`, `explained_energy`
- `dim_distribution.{unique_h,unique_w,unique_t}`
- `tuning_info.{target,k_target,guardrail_min_k,k_after_guardrails,k_final, n_windows,max_budget,flags,tuned_in_run_id}`
"""

from __future__ import annotations

import logging
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
import os
import numpy as np
import yaml

from mmt.data import (
    ChunkWindowsTransform,
    SelectValidWindowsTransform,
    TrimChunksTransform,
    TuneRankedDCT3DTransform,
    ComposeTransforms,
)
from mmt.data.signal_spec import SignalSpecRegistry
from mmt.utils.config.schema import ExperimentConfig
from mmt.utils.paths import REPO_ROOT

from .benchmark_imports import (
    initialize_MAST_dataset,
    initialize_TokaMark_dataset,
    get_train_test_val_shots,
)
from .local_zarr_shots import get_train_val_test_shot_lists, split_kwargs_from_data_cfg


# ----------------------------------------------------------------------------------------------------------------------

logger = logging.getLogger("mmt.TuneRankedDCT3D")


# ----------------------------------------------------------------------------------------------------------------------
def run_dct3d_tuning(  # NOSONAR - Ignore cognitive complexity
    cfg_mmt: ExperimentConfig,
    signal_specs: SignalSpecRegistry,
    cfg_task: Mapping[str, Any],
    dict_task_metadata: Mapping[str, Any],
    run_dir: Path,
    roles: Sequence[str] = ("input", "actuator", "output"),
) -> dict[str, Any]:
    """
    Tune DCT3D rank-mode embeddings and save results to the run folder.

    Builds a small MAST dataset subsample, streams windows through TuneRankedDCT3DTransform to accumulate
    per-coefficient energies E[c_i²], then selects top-K coefficients meeting the explained-variance threshold for each
    signal.

    Outputs written to `run_dir/embeddings/`:
      - `dct3d_indices/<role>_<signal_name>.npy`   — selected coefficient indices
      - `dct3d.yaml`                               — per-signal rank-mode overrides

    Parameters
    ----------
    cfg_mmt : ExperimentConfig
        Merged experiment config. Reads `embeddings.tune_embeddings` for tuning params, and `preprocess` for
        chunk/window settings.
    signal_specs : SignalSpecRegistry
        Signal spec registry (built from default spatial embeddings config).
    cfg_task : Mapping[str, Any]
        Benchmark task definition (dictionary from load_task_definition()).
    dict_task_metadata : Mapping[str, Any]
        Task metadata dictionary (dictionary loaded from get_task_metadata()).
    run_dir : Path
        Training run directory. Results saved to `run_dir/embeddings/`.
    roles : Sequence[str]
        Roles to tune.
        Optional. Default: ("input", "actuator", "output").

    Returns
    -------
    dict[str, Any]
        Per-signal overrides to merge into `cfg_mmt.raw["embeddings"]["per_signal_overrides"]`.
        Structure: `{role: {signal_name: {encoder_name, encoder_kwargs}}}`.

    Raises
    ------
    ValueError
        If window iterable returned None.

    Fitting pipeline
    ----------------
    Use only a bounded subset of training shots from the same resolved data
    authority as the main pipeline. The tuning stage replaces normal embedding
    with energy accumulation on windows accepted by the same task-aware
    validity filters. Roles outside the requested set are not refitted.
    For inverse tasks, the semantic adapter ensures coefficient geometry
    reflects supervised roles, not merely raw fetch channels. Ordinary
    MAST/TokaMark tasks use the generic chunk/trim transform chain.

    Artifacts
    ---------
    select_best returns role -> signal records with full coeff_shape, the
    selected coefficient indices, num_coeffs and explained_energy. The
    objective budget and optional guardrails may change the final K relative
    to the target-energy K. Write the indices to embeddings/dct3d_indices/
    and a rank-mode encoder override to embeddings/dct3d.yaml. Preserve
    untouched inherited entries when saving a partial retune. The return
    value contains the newly fitted overrides for the caller's in-memory merge.
    """

    cfg_data = cfg_mmt.data
    cfg_prep = cfg_mmt.preprocess
    cfg_tune = cfg_mmt.embeddings.get("tune_embeddings", {})
    cfg_objective = cfg_tune.get("objective", {})

    n_shots = cfg_tune.get("n_shots", 100)
    max_windows = cfg_tune.get("max_windows", 15000)
    local_flag = cfg_data.get("local", True)
    local_path = cfg_data.get("local_path", None)
    # Honor the same runtime local-data root as dataset construction, except for isolated smoke views.
    local_override = os.environ.get("GENTOKA_LOCAL_ZARR_PATH", "").strip()
    if local_flag and local_override and not cfg_data.get("local_path_is_smoke_view", False):
        if not Path(local_override).is_dir():
            raise NotADirectoryError(f"GENTOKA_LOCAL_ZARR_PATH is not a directory: {local_override}")
        logger.warning("DCT tuning uses explicit GENTOKA_LOCAL_ZARR_PATH=%s", local_override)
        local_path = local_override
        if isinstance(cfg_data, dict):
            cfg_data["local_path"] = local_override
    elif local_flag and local_path and not Path(str(local_path)).is_dir():
        raise NotADirectoryError(f"Configured local_path is not a directory: {local_path}")
    max_budget_cfg = cfg_objective.get("max_budget", {})
    budget_summary = (
        {r: max_budget_cfg.get(r) for r in roles} if isinstance(max_budget_cfg, Mapping) else max_budget_cfg
    )
    guardrails_cfg = cfg_tune.get("guardrails") or {}
    guardrails_state = "enabled" if guardrails_cfg.get("enable") else "disabled"

    split_file_path = cfg_data.get("split_file_path") or cfg_data.get("data_splits_file_path")
    logger.info(
        "n_shots=%d | max_windows=%d | roles=%s | budgets=%s | guardrails=%s | split_file=%s",
        n_shots,
        max_windows,
        ",".join(roles),
        budget_summary,
        guardrails_state,
        split_file_path or "<tokamark default>",
    )

    # ..................................................................................................................
    # Dataset: subsample training shots for tuning
    # ..................................................................................................................
    # Must mirror build_mast_datasets shot resolution (explicit / CSV / local Zarr + manifest).
    if cfg_data.get("discover_shots_from_local_zarr"):
        _pool_full, _, _ = get_train_val_test_shot_lists(cfg_data, experiment_seed=int(cfg_mmt.seed))
        _rnd = random.Random(int(cfg_mmt.seed))
        _pool = list(_pool_full)
        _rnd.shuffle(_pool)
        train_shots = _pool[: min(int(n_shots), len(_pool))]
    else:
        _ex_tr = cfg_data.get("explicit_shots_train")
        if _ex_tr is not None:
            _pool = [int(x) for x in _ex_tr]
            _rnd = random.Random(int(cfg_mmt.seed))
            _rnd.shuffle(_pool)
            train_shots = _pool[: min(int(n_shots), len(_pool))]
        else:
            train_shots, _, _ = get_train_test_val_shots(
                max_index=n_shots,
                shuffle=True,
                seed=cfg_mmt.seed,
                **split_kwargs_from_data_cfg(cfg_data),
            )

    store_settings = {"base_local_zarr_path": local_path} if (local_flag and local_path) else None

    # Select the task's physical fetch view separately from the model-facing codec roles.
    cfg_fetch_task = cfg_task
    inverse_metadata = dict_task_metadata.get("inverse_control")
    inverse_task = isinstance(inverse_metadata, Mapping)
    inverse_v2_task = bool(
        inverse_task
        and inverse_metadata.get("schema") == "gentoka.inverse_control/v2"
    )
    if inverse_v2_task:
        from .inverse_control.contract_loader import contract_from_versioned_task_definition
        from .inverse_control.metadata_v2 import build_policy_fetch_task_definition_v2
        from .inverse_control.schema_v2 import InverseTaskContractV2

        inverse_cfg = cfg_mmt.raw.get("inverse_control") or {}
        inverse_policy_id_v2 = str(inverse_cfg.get("policy_id", "")).strip()
        if not inverse_policy_id_v2:
            raise ValueError("Task 5 v2 DCT tuning requires inverse_control.policy_id.")
        inverse_contract_v2 = contract_from_versioned_task_definition(cfg_task)
        if not isinstance(inverse_contract_v2, InverseTaskContractV2):
            raise TypeError("Task 5 v2 DCT tuning resolved a non-v2 contract.")
        inverse_contract_v2.policy(inverse_policy_id_v2)
        cfg_fetch_task = build_policy_fetch_task_definition_v2(
            cfg_task=cfg_task,
            contract=inverse_contract_v2,
            policy_id=inverse_policy_id_v2,
        )
    elif inverse_task:
        from .inverse_control import contract_from_task_definition, resolve_selection_policy_name
        from .inverse_control.metadata import build_policy_fetch_task_definition

        inverse_cfg = cfg_mmt.raw.get("inverse_control") or {}
        goal_policy = str(inverse_cfg.get("goal_policy", "")).strip()
        target_policy = str(inverse_cfg.get("target_policy", "")).strip()
        inverse_contract = contract_from_task_definition(cfg_task)
        inverse_policy_name = f"{goal_policy}/{target_policy}"
        inverse_contract.policy(inverse_policy_name)
        inverse_selection_policy = resolve_selection_policy_name(
            contract=inverse_contract,
            resolved_policy_name=inverse_policy_name,
            selection_policy_name=inverse_cfg.get("selection_policy"),
            mode="train",
        )
        cfg_fetch_task = build_policy_fetch_task_definition(
            cfg_task=cfg_task,
            contract=inverse_contract,
            policy_name=inverse_selection_policy,
        )

    mast_dataset = initialize_MAST_dataset(
        config_task=cfg_fetch_task,
        shots_list=train_shots,
        local_flag=local_flag,
        use_std_scaling=not inverse_v2_task,
        use_nan_filling=not inverse_v2_task,
        return_incomplete_shots=True,
        store_manager_settings=store_settings,
        verbose=False,
    )

    # ..................................................................................................................
    # Transform pipeline
    # ..................................................................................................................

    cfg_chunks = cfg_prep["chunk"]
    cfg_trim = cfg_prep["trim_chunks"]
    cfg_valid_win = cfg_prep["valid_windows"]

    # Accumulate coefficient information only from windows accepted by the task validity pipeline.
    tune_transform = TuneRankedDCT3DTransform(
        signal_specs=signal_specs,
        thresholds=cfg_objective.get("thresholds", {}),
        max_budget=max_budget_cfg,
        roles=roles,
        guardrails=guardrails_cfg,
    )

    # Apply the same window validity parameters before accumulating DCT
    # coefficient energies. Invalid contexts must not enter fitted statistics.
    select_transform = SelectValidWindowsTransform(
        min_valid_inputs_actuators=cfg_valid_win["min_valid_inputs_actuators"],
        min_valid_chunks=cfg_valid_win["min_valid_chunks"],
        min_valid_outputs=cfg_valid_win["min_valid_outputs"],
        window_stride_sec=cfg_valid_win["window_stride_sec"],
    )
    if inverse_v2_task:
        from .inverse_control.dataset_v2 import InverseControlV2IterableDataset
        from .inverse_control.metadata_v2 import (
            build_binding_plans_v2,
            load_time_grid_authority_v2,
        )
        from .inverse_control.reference_adapter_v2 import ReferenceSupervisedAdapterV2

        signal_catalog = dict_task_metadata.get("signal_catalog")
        if not isinstance(signal_catalog, Mapping):
            raise TypeError("Task 5 v2 DCT tuning metadata is missing signal_catalog.")
        inverse_time_grid_v2, _ = load_time_grid_authority_v2(
            contract=inverse_contract_v2,
            configs_root=REPO_ROOT / "scripts_mast/configs",
        )
        inverse_binding_plans_v2 = build_binding_plans_v2(
            contract=inverse_contract_v2,
            time_grid=inverse_time_grid_v2,
            signals_metadata=signal_catalog,
        )
        inverse_adapter_v2 = ReferenceSupervisedAdapterV2(
            contract=inverse_contract_v2,
            policy_id=inverse_policy_id_v2,
            binding_plans=inverse_binding_plans_v2,
            chunk_length_sec=float(cfg_chunks["chunk_length"]),
            stride_sec=cfg_chunks.get("stride"),
        )
        # The v2 iterable emits the existing supervised representation itself;
        # tuning therefore consumes it directly and never invokes the legacy
        # inverse adapter.
        # The v2 iterable already returns chunked, selected semantic slots.
        # Generic trimming would alter the frozen supervised position layout.
        transform_pipeline = ComposeTransforms([select_transform, tune_transform])
        ds_windows = InverseControlV2IterableDataset(
            base_dataset=mast_dataset,
            contract=inverse_contract_v2,
            time_grid=inverse_time_grid_v2,
            signal_catalog=signal_catalog,
            policy_id=inverse_policy_id_v2,
            adapter=inverse_adapter_v2,
            mode="train",
            custom_transform=transform_pipeline,
            shuffle_windows=False,
            seed=int(cfg_mmt.seed),
            skip_shot_on_load_failure=bool(cfg_data.get("skip_shot_on_load_failure", True)),
        )
    elif inverse_task:
        from .inverse_control import contract_from_task_definition, resolve_selection_policy_name
        from .inverse_control.dataset import InverseControlIterableDataset
        from .inverse_control.supervised_adapter import InverseControlSupervisedAdapter

        transform_pipeline = ComposeTransforms(
            [
                InverseControlSupervisedAdapter(
                    chunk_length_sec=float(cfg_chunks["chunk_length"]),
                    stride_sec=cfg_chunks.get("stride"),
                ),
                select_transform,
                tune_transform,
            ]
        )
        inverse_cfg = cfg_mmt.raw.get("inverse_control") or {}
        goal_policy = str(inverse_cfg.get("goal_policy", "")).strip()
        target_policy = str(inverse_cfg.get("target_policy", "")).strip()
        contract = contract_from_task_definition(cfg_task)
        policy_name = f"{goal_policy}/{target_policy}"
        contract.policy(policy_name)
        selection_policy_name = resolve_selection_policy_name(
            contract=contract,
            resolved_policy_name=policy_name,
            selection_policy_name=inverse_cfg.get("selection_policy"),
            mode="train",
        )
        signal_catalog = dict_task_metadata.get("signal_catalog")
        if not isinstance(signal_catalog, Mapping):
            raise TypeError("Inverse DCT tuning metadata is missing signal_catalog.")
        ds_windows = InverseControlIterableDataset(
            base_dataset=mast_dataset,
            contract=contract,
            signal_metadata=signal_catalog,
            policy_name=policy_name,
            goal_variant=inverse_cfg.get("goal_variant"),
            selection_policy_name=selection_policy_name,
            mode="train",
            candidate_stride_s=float(contract.sampling.candidate_stride_s or 0.001),
            custom_transform=transform_pipeline,
            shuffle_windows=False,
            seed=int(cfg_mmt.seed),
            skip_shot_on_load_failure=bool(cfg_data.get("skip_shot_on_load_failure", True)),
        )
    else:
        transform_pipeline = ComposeTransforms(
            [
                ChunkWindowsTransform(
                    dict_metadata=dict_task_metadata,
                    chunk_length_sec=cfg_chunks["chunk_length"],
                    stride_sec=cfg_chunks.get("stride"),
                ),
                select_transform,
                TrimChunksTransform(
                    max_chunks=cfg_trim["max_chunks"],
                    max_chunks_by_role=cfg_trim.get("max_chunks_by_role"),
                ),
                tune_transform,
            ]
        )

        ds_windows = initialize_TokaMark_dataset(
            dataset=mast_dataset,
            task_metadata=dict_task_metadata,
            config_metadata=cfg_task,
            custom_transform=transform_pipeline,
            test_mode=False,
            shuffle_windows=False,
            shuffle_buffer_size=512,
            verbose=False,
            skip_shot_on_load_failure=bool(cfg_data.get("skip_shot_on_load_failure", True)),
        )

    if ds_windows is None:
        raise ValueError("Window iterable returned None — cannot run DCT3D tuning without data.")

    # ..................................................................................................................
    # Stream windows to accumulate energies
    # ..................................................................................................................

    # The iterator carries no cache of model-ready windows in this path;
    # only its accumulated coefficient statistics survive the scan.
    n_windows_total = 0
    # Iterating the transformed stream updates the tuning statistics without retaining the full dataset.
    for _ in ds_windows:
        n_windows_total += 1
        if (max_windows is not None) and (n_windows_total >= max_windows):
            break

    logger.info("Tuning: processed %d windows", n_windows_total)

    # ..................................................................................................................
    # Select best and log
    # ..................................................................................................................

    # Select compact coefficient sets from accumulated energies only after
    # the accepted-window scan; this retains statistics rather than examples.
    best = tune_transform.select_best()
    summary = tune_transform.summarize_selection(best=best)
    for role, by_sig in best.items():
        for name, info in by_sig.items():
            logger.debug(
                "[%s:%s] shape=%s K_target=%s K_final=%d expl_energy=%.4f flags={guardrail_up:%s,budget_cap:%s}",
                role,
                name,
                info["coeff_shape"],
                info.get("k_target", "-"),
                info["num_coeffs"],
                info["explained_energy"],
                bool(info.get("guardrail_increased_k", False)),
                bool(info.get("budget_capped", False)),
            )
    logger.info(
        "DCT3D tuning summary: signals=%d guardrail_up=%d budget_capped=%d",
        summary["signals"],
        summary["guardrail_up"],
        summary["budget_capped"],
    )

    # ..................................................................................................................
    # Save indices and config
    # ..................................................................................................................

    emb_dir = run_dir / "embeddings"
    indices_dir = emb_dir / "dct3d_indices"
    indices_dir.mkdir(parents=True, exist_ok=True)

    per_signal_overrides: dict = {}

    # Save selected coefficient indices per role/signal; the YAML records their corresponding dimensions.
    for role, by_sig in best.items():
        for name, info in by_sig.items():
            spec = signal_specs.get(role, name)
            if (spec is None) or (spec.encoder_name != "dct3d"):
                continue

            # The saved coefficient array and its full coefficient shape specify
            # which entries a rank-mode codec extracts and reinserts on decoding.
            coeff_indices = info["coeff_indices"]
            filename = f"{role}_{name}.npy"
            np.save(indices_dir / filename, coeff_indices)

            per_signal_overrides.setdefault(role, {})[name] = {
                "encoder_name": "dct3d",
                "encoder_kwargs": {
                    "selection_mode": "rank",
                    "coeff_indices_path": f"dct3d_indices/{filename}",
                    "coeff_shape": list(info["coeff_shape"]),
                    "num_coeffs": int(info["num_coeffs"]),
                    "explained_energy": float(info["explained_energy"]),
                    "dim_distribution": dict(info.get("dim_distribution", {})),
                    "tuning_info": {
                        "target_energy": float(info["target_energy"]),
                        "k_target": int(info.get("k_target") or info["num_coeffs"]),
                        "guardrail_min_k": int(info.get("guardrail_min_k", 0)),
                        "k_after_guardrails": int(info.get("k_after_guardrails") or info["num_coeffs"]),
                        "k_final": int(info["num_coeffs"]),
                        "n_windows": int(info["n_windows"]),
                        "max_budget": None if info.get("max_budget") is None else int(info["max_budget"]),
                        "flags": list(info.get("flags", [])),
                        "tuned_in_run_id": str(run_dir.name),
                    },
                },
            }

    # Merge with any existing overrides (e.g., inherited roles from source) so that a partial retune does not drop roles
    # that were not re-tuned this run.

    dct3d_yaml_path = emb_dir / "dct3d.yaml"
    if dct3d_yaml_path.exists():
        with dct3d_yaml_path.open(encoding="utf-8") as f:
            existing = yaml.safe_load(f) or {}
        existing_overrides = existing.get("embeddings", {}).get("per_signal_overrides", {})
        for role, sigs in per_signal_overrides.items():
            existing_overrides.setdefault(role, {}).update(sigs)
        merged_overrides = existing_overrides
    else:
        merged_overrides = per_signal_overrides

    with dct3d_yaml_path.open(mode="w", encoding="utf-8") as f:
        yaml.safe_dump(
            data={"embeddings": {"per_signal_overrides": merged_overrides}},
            stream=f,
            sort_keys=False,
            default_flow_style=False,
        )

    logger.info("Saved tuned overrides → %s", dct3d_yaml_path)
    logger.info("Saved coefficient indices → %s", indices_dir)

    return per_signal_overrides


# ----------------------------------------------------------------------------------------------------------------------
def load_embeddings_overrides(run_dir: Path) -> dict[str, Any]:
    """
    Load per-signal rank-mode overrides from a run's embeddings folder.

    Parameters
    ----------
    run_dir:
        Training run directory. Reads `run_dir/embeddings/dct3d.yaml`.

    Returns
    -------
    dict
        `{role: {signal_name: {encoder_name, encoder_kwargs}}}`.
        Returns `{}` if the file does not exist (e.g., run used spatial encoding and no tuning was performed).

    Return the role/name override map only, leaving filename resolution to
    build_codecs. An absent YAML means no saved overrides; some codec recipes
    do not use rank-mode artifacts at all.
    """

    # A run without a fitted coefficient manifest can still use configuration-only codecs.
    dct3d_yaml = run_dir / "embeddings" / "dct3d.yaml"
    if not dct3d_yaml.exists():
        return {}

    with dct3d_yaml.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    return data.get("embeddings", {}).get("per_signal_overrides", {})
