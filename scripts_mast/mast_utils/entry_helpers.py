"""
Entry script orchestration helpers for run_pretrain_diffusion.py, run_finetune_diffusion.py, run_eval_diffusion.py.

The three phase entrypoints use the same runtime initializer, shot dataset
construction and window loader interface. Task/version-specific supervision
and caching behavior are resolved here before numerical model training.

Key helpers:
------------
init_run_context()                   — Device, seed, logging setup
build_mast_datasets()                — Task metadata + MAST dataset initialization
build_window_data()                  — Window iterables/datasets + dataloaders

Design notes:
-------------
- These helpers are intentionally high-level orchestration functions
- Low-level primitives (transforms, collate, etc.) remain in pipeline_ops.py
- Embedding resolution logic lives in embedding_resolution.py / tune_dct3d.py
- Model construction and warm-start logic lives in diffusion_entry.py

Data boundary
-------------
A MAST dataset is indexed by shot (one discharge). The returned metadata
is the model-facing view organized by input, actuator, and output role;
for tasks with derived supervision it is distinct from the fetch task
used to read the physical Zarr arrays. Window streams are then built on
top of these shots, retaining identities (shot_id, window_index) through
validity filtering, embedding, cache materialization, and loading.

Cached versus on-demand paths share the same window producers. Persistent
caching stores an identifying SHA-256 alongside the DCT payload and may
join independently materialized native payloads. Without caching, only
valid window identities are indexed upfront. Neither path changes the
model's role-local SignalSpec or collate contract.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from collections.abc import Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any, Literal, Union

import numpy as np
import torch

from mmt.data.signal_spec import SignalSpecRegistry
from mmt.utils.config.schema import ExperimentConfig
from mmt.utils import set_seed, setup_logging
from mmt.utils.distributed import (
    get_rank,
    get_world_size,
    init_distributed,
    is_distributed,
    is_rank0,
)
from mmt.utils.paths import REPO_ROOT
from mmt.data import initialize_mmt_dataloader
from mmt.data.datasets import (
    configure_cache_preload_policy,
    ensure_all_persistent_split_caches_on_disk,
    load_persistent_split_cache,
    prewarm_persistent_split_cache_files,
)


from .benchmark_imports import (
    initialize_MAST_dataset,
    initialize_TokaMark_dataset,
    get_signals_metadata,
    get_task_metadata,
    get_train_test_val_shots,
)
from .local_zarr_shots import get_train_val_test_shot_lists, split_kwargs_from_data_cfg

from .on_demand_windows import OnDemandWindowDataset, make_on_demand_loader
from mmt.data import ComposeTransforms, EmbedChunksTransform

from .pipeline_ops import (
    setup_device_and_mp,
    build_default_transform,
    build_disruption_supervised_transform,
    build_inverse_supervised_transform,
    make_collate_fn,
)


def _eval_lazy_native_for_task4(*, phase: str, task: str, keep_native_chunks: bool) -> bool:
    """Task-4 eval skips native sidecar; native_chunks are hydrated per shot from zarr at eval time."""

    return phase == "eval" and str(task).startswith("task_4-") and bool(keep_native_chunks)


def _apply_task4_eval_lazy_native_policy(
    persistent_cache: dict[str, Any] | None,
    *,
    enabled: bool,
) -> bool:
    """Keep task-4 eval context-native data transient even when an on-disk sidecar exists.

    The reusable DCT base and output-native overlay remain persistent.  Only context-native chunks are hydrated from
    Zarr through the bounded per-worker shot cache, so a pre-existing context-native sidecar can neither be selected
    nor added to the shared page-cache prewarm budget.
    """

    if not enabled:
        return False
    # Disable only the persistent context-native lane; the base embedding cache remains available.
    if persistent_cache is not None:
        persistent_cache["keep_native_chunks"] = False
        persistent_cache["lazy_native_chunks"] = True
    return True


# ======================================================================================================================
# Runtime Context Initialization
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def _configure_eval_runtime_env() -> None:
    """Eval is single-pass: stream windows from disk, discard after use; maximize loader prefetch."""

    os.environ["GENTOKA_PHASE"] = "eval"
    # Evaluation can use unequal exact shards because it does not perform synchronized training updates.
    os.environ.setdefault("GENTOKA_DDP_EVAL_EXACT_SHARD", "1")
    preload_opt_in = os.environ.get("GENTOKA_DDP_EVAL_PRELOAD_SHARD", "0").strip().lower()
    if preload_opt_in in {"1", "true", "yes", "on"}:
        os.environ["GENTOKA_DDP_INDEXED_PRELOAD_SHARD"] = "1"
    else:
        os.environ["GENTOKA_DDP_INDEXED_PRELOAD_SHARD"] = "0"
    os.environ.setdefault("GENTOKA_LOADER_PREFETCH_FACTOR", "2")
    os.environ.setdefault("GENTOKA_SQLITE_CACHE_KIB", "32768")


# ----------------------------------------------------------------------------------------------------------------------
def init_run_context(
    cfg_mmt: ExperimentConfig,
    phase: Literal["pretrain", "finetune", "eval"],
) -> tuple[torch.device, logging.Logger]:
    """
    Initialize runtime context: device, seed, logging.

    This helper consolidates the device/seed/logging setup that is duplicated across all three entry scripts (pretrain,
    finetune, eval).

    Parameters
    ----------
    cfg_mmt : ExperimentConfig
        Merged experiment config.
    phase : Literal["pretrain", "finetune", "eval"]
        Phase name, either "pretrain", "finetune", or "eval", for logging purposes.

    Returns
    -------
    tuple[torch.device, logging.Logger]
        (device, logger) ready for use.

    """

    if phase == "eval":
        _configure_eval_runtime_env()

    # Device + multiprocessing setup
    device = setup_device_and_mp(cfg_mmt=cfg_mmt)
    init_distributed(device)

    # Seed for reproducibility
    set_seed(seed=int(cfg_mmt.seed) + get_rank(), deterministic=True, warn_only=True)

    # Logging setup
    debug_mode = cfg_mmt.runtime["debug_logging"]
    log_filename = f"{cfg_mmt.run_id}.log" if (phase != "eval") else f"{cfg_mmt.eval_id}.log"
    if is_distributed() and not is_rank0():
        stem, suffix = os.path.splitext(log_filename)
        log_filename = f"{stem}.rank{get_rank()}{suffix}"

    logger = setup_logging(
        run_dir=cfg_mmt.paths["run_dir"],
        logger_name="mmt",
        filename=log_filename,
        console=is_rank0(),
    )
    logger.setLevel("DEBUG" if debug_mode else "INFO")

    # Log context
    logging.getLogger("mmt.Task").info("task=%s | phase=%s | device=%s", cfg_mmt.task, cfg_mmt.phase, device)
    if is_distributed():
        logging.getLogger("mmt.Task").info(
            "distributed=true | rank=%d | world_size=%d",
            get_rank(),
            get_world_size(),
        )
    if phase == "eval" and is_rank0():
        logging.getLogger("mmt.Task").info(
            "eval streaming: preload_shard=%s exact_shard=%s loader_workers=%s prefetch=%s",
            os.environ.get("GENTOKA_DDP_INDEXED_PRELOAD_SHARD", "unset"),
            os.environ.get("GENTOKA_DDP_EVAL_EXACT_SHARD", "unset"),
            os.environ.get("GENTOKA_LOADER_NUM_WORKERS", "unset"),
            os.environ.get("GENTOKA_LOADER_PREFETCH_FACTOR", "unset"),
        )

    return device, logger


# ======================================================================================================================
# MAST Dataset Initialization
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def _task_data_artifact_path(cfg_data: Mapping[str, Any], key: str) -> Path | None:
    """
    Resolve one configured authority file; absent optional settings return None.
    Relative paths are anchored at REPO_ROOT rather than the caller's current
    working directory. A configured but missing file is an error, not a fallback.
    """
    raw = cfg_data.get(key)
    if raw is None:
        return None
    if not isinstance(raw, (str, Path)) or not str(raw).strip():
        raise ValueError(f"data.{key} must be a non-empty path when provided.")
    path = Path(str(raw))
    path = path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Configured data authority is absent: data.{key}={path}")
    return path


def _resolved_signals_metadata(cfg_data: Mapping[str, Any]) -> Mapping[str, Any]:
    # A fitted statistics override is usable only with the cohort artifacts from which it was derived.
    """
    Return the signal metadata used to construct model specs and standardize windows.

    Task 5 may pin an independently fitted statistics authority. Its cohort
    records the split manifest, split protocol, base outlier file, and overlay,
    each paired with a SHA-256. Compare both resolved paths and contents to
    runtime config before making the statistics available to downstream code.
    This prevents a model from normalizing with statistics from a different
    shot cohort even when the requested signal names are unchanged.
    """
    stats_override = _task_data_artifact_path(cfg_data, "signal_stats_override_path")
    if stats_override is not None:
        from .task5_data_protocol import load_signal_stats_override

        authority = load_signal_stats_override(stats_override)
        cohort = authority.cohort
        configured = {
            "split_manifest_path": (cfg_data.get("local_zarr_split") or {}).get(
                "split_manifest_path"
            ),
            "split_protocol_path": (cfg_data.get("frozen_split_protocol") or {}).get("path"),
            "base_outlier_manifest_path": cfg_data.get("outlier_metadata_file"),
            "outlier_overlay_path": cfg_data.get("outlier_metadata_overlay_file"),
        }
        # Validate both the path authority and file bytes for each paired cohort dependency.
        for cohort_key, configured_raw in configured.items():
            cohort_raw = cohort.get(cohort_key)
            sha_key = cohort_key.removesuffix("_path") + "_sha256"
            expected_sha = str(cohort.get(sha_key) or "")
            if cohort_raw is None or configured_raw is None:
                raise ValueError(
                    f"Signal stats cohort/config is missing paired authority {cohort_key!r}."
                )
            cohort_path = _task_data_artifact_path(
                {"artifact": cohort_raw}, "artifact"
            )
            configured_path = _task_data_artifact_path(
                {"artifact": configured_raw}, "artifact"
            )
            assert cohort_path is not None and configured_path is not None
            if cohort_path != configured_path:
                raise ValueError(
                    f"Signal stats cohort {cohort_key} disagrees with runtime data config: "
                    f"stats={cohort_path}, runtime={configured_path}."
                )
            actual_sha = hashlib.sha256(cohort_path.read_bytes()).hexdigest()
            if expected_sha != actual_sha:
                raise ValueError(
                    f"Signal stats cohort {cohort_key} SHA mismatch: "
                    f"expected={expected_sha}, actual={actual_sha}."
                )
    return get_signals_metadata(stats_override_path=stats_override)


def _mast_outlier_kwargs(cfg_data: Mapping[str, Any]) -> dict[str, Any]:
    """
    Translate optional data authority paths to upstream MAST keyword arguments.
    An overlay is additive to a base outlier manifest, so an overlay alone is
    rejected. Values passed downstream are absolute path strings.
    """
    base = _task_data_artifact_path(cfg_data, "outlier_metadata_file")
    overlay = _task_data_artifact_path(cfg_data, "outlier_metadata_overlay_file")
    if overlay is not None and base is None:
        raise ValueError(
            "data.outlier_metadata_overlay_file requires an explicit data.outlier_metadata_file."
        )
    output: dict[str, Any] = {}
    if base is not None:
        output["outlier_metadata_file"] = str(base)
    if overlay is not None:
        output["outlier_metadata_overlay_file"] = str(overlay)
    return output


# ----------------------------------------------------------------------------------------------------------------------
def build_mast_datasets(
    cfg_task: Mapping[str, Any],
    cfg_data: Mapping[str, Any],
    phase: Literal["pretrain", "finetune", "eval"],
    *,
    experiment_seed: int = 42,
    inverse_control_cfg: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], Union[Any, None], Union[Any, None], Union[Any, None]]:
    """
    Build task metadata and MAST datasets for train/val/test.

    This helper consolidates the task metadata + MAST dataset initialization that is duplicated across all three entry
    scripts.

    Parameters
    ----------
    cfg_task : Mapping[str, Any]
        Benchmark task definition (dictionary from load_task_definition()).
    cfg_data : Mapping[str, Any]
        Data config section from cfg_mmt.data.
    phase : Literal["pretrain", "finetune", "eval"]
        Phase name, either "pretrain", "finetune", or "eval".
    experiment_seed : int
        Fallback when ``data.local_zarr_split.generation_seed`` is null and a new shot manifest is generated.
        Ignored once ``split_manifest_path`` exists.

    Returns
    -------
    tuple[dict[str, Any], Union[Any, None], Union[Any, None], Union[Any, None]]
        (dict_task_metadata, mast_train, mast_val, mast_test)
        For eval: (metadata, None, None, mast_test), except Task 6, which also
        returns ``mast_val`` to report validation metrics at the fixed score threshold.
        For pretrain/finetune: (metadata, mast_train, mast_val, None)

    Task-specific metadata
    ----------------------
    Ordinary tasks use upstream role definitions directly; Task 6 reads its
    pinned label/grid protocol, builds a physical fetch view and then a
    derived-supervision view for model construction. Task 5 v2 instead
    compiles its selected policy against a frozen time grid and loads raw
    physical signals without upstream standardization or NaN filling;
    the reference adapter owns those operations. Legacy inverse tasks
    compile goal/target and selection policies separately.

    Shot membership and source storage
    ----------------------------------
    The local-root environment override is applied before split discovery
    (except an already chosen smoke view). The split helper's historical
    return order is train, test, val; this function exposes train, val, test.
    For Task 6, the final cohort is further checked against its protocol.
    Missing/incomplete signal payloads are permitted at shot loading time
    and are handled by downstream task/window validity rules.
    """

    # Task metadata.  Inverse tasks use the semantic compiler and never invoke
    # the legacy actuator segmenter (which includes future controls).
    cfg_fetch_task = cfg_task
    inverse_v2_task = False
    disruption_task = cfg_task.get("task_type") == "disruption_prediction"
    disruption_protocol = None
    if disruption_task:
        from .disruption_prediction import (
            build_disruption_task_metadata,
            build_fetch_task_definition,
            contract_from_task_definition,
            load_disruption_data_protocol,
        )

        disruption_contract = contract_from_task_definition(cfg_task)
        disruption_protocol = load_disruption_data_protocol(disruption_contract)
        split_cfg = cfg_data.get("local_zarr_split")
        if not isinstance(split_cfg, Mapping):
            raise TypeError("Task 6 data.local_zarr_split must be a mapping.")
        configured_parent = _task_data_artifact_path(
            {"parent_split": split_cfg.get("split_manifest_path")},
            "parent_split",
        )
        configured_outliers = _task_data_artifact_path(
            cfg_data,
            "outlier_metadata_file",
        )
        window_grid_ref = disruption_protocol.payload.get("window_grid_authority")
        if not isinstance(window_grid_ref, Mapping):
            raise TypeError("Task 6 protocol is missing its window_grid_authority mapping.")
        source_root_raw = window_grid_ref.get("source_zarr_root")
        if not isinstance(source_root_raw, str) or not source_root_raw.strip():
            raise ValueError("Task 6 window-grid authority has no source_zarr_root.")
        window_grid_source_root = _resolve_repo_path(source_root_raw)
        if configured_parent != disruption_protocol.parent_split_path:
            raise ValueError(
                "Task 6 runtime split manifest disagrees with its pinned parent authority: "
                f"runtime={configured_parent}, protocol={disruption_protocol.parent_split_path}."
            )
        if configured_outliers != disruption_protocol.outlier_metadata_path:
            raise ValueError(
                "Task 6 runtime outlier metadata disagrees with its pinned authority: "
                f"runtime={configured_outliers}, protocol={disruption_protocol.outlier_metadata_path}."
            )
        # ``get_task_metadata`` in the upstream benchmark reads its package
        # default statistics file internally. Bind that implicit dependency to
        # the same authority pinned by Task 6 before using the helper, and load
        # the model-facing view from that explicit file as well.
        from tokamark.tools.path import DEFAULT_SIGNALS_STATS_FILE

        benchmark_stats_path = Path(DEFAULT_SIGNALS_STATS_FILE).resolve()
        if benchmark_stats_path != disruption_protocol.stats_path:
            raise ValueError(
                "Task 6 benchmark signal-statistics default disagrees with its pinned authority: "
                f"benchmark={benchmark_stats_path}, protocol={disruption_protocol.stats_path}."
            )
        if cfg_data.get("signal_stats_override_path") is not None:
            raise ValueError(
                "Task 6 does not permit an unpinned signal_stats_override_path."
            )
        signals_metadata = get_signals_metadata(file_path=str(disruption_protocol.stats_path))
        # Fetch physical signals separately from the model-facing metadata with derived labels.
        cfg_fetch_task = build_fetch_task_definition(disruption_contract)
        fetch_metadata = dict(get_task_metadata(config_task=cfg_fetch_task, verbose=False))
        dict_task_metadata = build_disruption_task_metadata(
            contract=disruption_contract,
            protocol=disruption_protocol,
            signals_metadata=signals_metadata,
            fetch_task=cfg_fetch_task,
            fetch_metadata=fetch_metadata,
        )
    elif cfg_task.get("task_type") == "inverse_control" or cfg_task.get("inverse_control") is not None:
        if not isinstance(inverse_control_cfg, Mapping):
            raise ValueError("Inverse task dataset construction requires inverse_control run config.")
        inverse_definition = cfg_task.get("inverse_control")
        inverse_schema = (
            inverse_definition.get("schema")
            if isinstance(inverse_definition, Mapping)
            else None
        )
        if inverse_schema == "gentoka.inverse_control.task_definition/v2":
            from .inverse_control.contract_loader import (
                contract_from_versioned_task_definition,
            )
            from .inverse_control.metadata_v2 import (
                build_inverse_task_metadata_v2,
                build_policy_fetch_task_definition_v2,
                load_time_grid_authority_v2,
            )
            from .inverse_control.schema_v2 import InverseTaskContractV2

            # The v2 policy binds the model roles to a specific saved time-grid authority.
            contract = contract_from_versioned_task_definition(cfg_task)
            if not isinstance(contract, InverseTaskContractV2):
                raise TypeError("Task 5 v2 dispatcher returned a non-v2 contract.")
            policy_id = str(inverse_control_cfg.get("policy_id", "")).strip()
            if not policy_id:
                raise ValueError("Task 5 v2 runs require inverse_control.policy_id.")
            contract.policy(policy_id)
            time_grid, time_grid_path = load_time_grid_authority_v2(
                contract=contract,
                configs_root=REPO_ROOT / "scripts_mast/configs",
            )
            signals_metadata = _resolved_signals_metadata(cfg_data)
            dict_task_metadata = build_inverse_task_metadata_v2(
                contract=contract,
                policy_id=policy_id,
                signals_metadata=signals_metadata,
                time_grid=time_grid,
            )
            dict_task_metadata["inverse_control"].update(
                {
                    "time_grid_manifest_path": str(time_grid_path),
                    "time_grid_sha256": time_grid.artifact_sha256,
                }
            )
            cfg_fetch_task = build_policy_fetch_task_definition_v2(
                cfg_task=cfg_task,
                contract=contract,
                policy_id=policy_id,
            )
            # Unlike the standard MAST path, v2 uses the raw physical fetch view.
            # Its reference adapter then performs component selection and scaling.
            inverse_v2_task = True
        else:
            from .inverse_control import (
                contract_from_task_definition,
                parse_goal_variant,
                resolve_selection_policy_name,
                validate_goal_variant_for_policy,
            )
            from .inverse_control.metadata import (
                build_inverse_task_metadata,
                build_policy_fetch_task_definition,
            )

            goal_policy = str(inverse_control_cfg.get("goal_policy", "")).strip()
            target_policy = str(inverse_control_cfg.get("target_policy", "")).strip()
            if not goal_policy or not target_policy:
                raise ValueError("inverse_control.goal_policy and target_policy must be non-empty.")
            contract = contract_from_task_definition(cfg_task)
            policy_name = f"{goal_policy}/{target_policy}"
            selection_policy_name = resolve_selection_policy_name(
                contract=contract,
                resolved_policy_name=policy_name,
                selection_policy_name=inverse_control_cfg.get("selection_policy"),
                mode="train",
            )
            goal_variant = parse_goal_variant(inverse_control_cfg.get("goal_variant"))
            validate_goal_variant_for_policy(
                variant=goal_variant,
                contract=contract,
                policy_name=policy_name,
            )
            candidate_stride = contract.sampling.candidate_stride_s or 0.001
            dict_task_metadata = build_inverse_task_metadata(
                contract=contract,
                policy_name=policy_name,
                signals_metadata=_resolved_signals_metadata(cfg_data),
                candidate_stride_s=candidate_stride,
            )
            dict_task_metadata["inverse_control"]["goal_variant"] = goal_variant.to_dict()
            dict_task_metadata["inverse_control"]["selection_policy"] = selection_policy_name
            cfg_fetch_task = build_policy_fetch_task_definition(
                cfg_task=cfg_task,
                contract=contract,
                policy_name=selection_policy_name,
            )
    else:
        # Ordinary forward tasks can use upstream metadata directly.
        dict_task_metadata = dict(get_task_metadata(config_task=cfg_task, verbose=False))

    # Resolve the authoritative local root before split discovery.  Otherwise
    # a missing manifest would be generated by scanning the stale YAML path
    # even though all subsequent shot reads use GENTOKA_LOCAL_ZARR_PATH.
    # The resolved storage root must precede membership resolution: both local
    # Zarr scanning and subsequent shot fetches depend on this same path.
    local_flag = cfg_data.get("local", True)
    local_path = cfg_data.get("local_path", None)
    local_override = os.environ.get("GENTOKA_LOCAL_ZARR_PATH", "").strip()
    if local_flag and local_override and not cfg_data.get("local_path_is_smoke_view", False):
        if not Path(local_override).is_dir():
            raise NotADirectoryError(f"GENTOKA_LOCAL_ZARR_PATH is not a directory: {local_override}")
        if str(local_path or "") != local_override:
            logging.getLogger("mmt.Data").warning(
                "Using explicit GENTOKA_LOCAL_ZARR_PATH override: %s -> %s",
                local_path,
                local_override,
            )
        local_path = local_override
        if isinstance(cfg_data, MutableMapping):
            cfg_data["local_path"] = local_override
    elif local_flag and local_path and not Path(str(local_path)).is_dir():
        raise NotADirectoryError(f"Configured local_path is not a directory: {local_path}")
    if disruption_task and not bool(cfg_data.get("local_path_is_smoke_view", False)):
        resolved_runtime_root = (
            Path(str(local_path)).expanduser().resolve() if local_path is not None else None
        )
        if resolved_runtime_root != window_grid_source_root:
            logging.getLogger("mmt.Data").info(
                "Task 6 relocated Zarr root (frozen grid and shot/window keys still validated): "
                f"runtime={resolved_runtime_root}, protocol={window_grid_source_root}."
            )

    # Shot splits — priority:
    # 1) discover_shots_from_local_zarr + split_manifest `.npy` (see mast_utils/local_zarr_shots.py).
    # 2) explicit_shots_train / val / test.
    # 3) CSV get_train_test_val_shots (+ subset_of_shots caps).
    if cfg_data.get("discover_shots_from_local_zarr"):
        train_shots, test_shots, val_shots = get_train_val_test_shot_lists(
            cfg_data, experiment_seed=int(experiment_seed)
        )
    else:
        _ex_tr = cfg_data.get("explicit_shots_train")
        if _ex_tr is not None:
            train_shots = [int(x) for x in _ex_tr]
            _ex_va = cfg_data.get("explicit_shots_val")
            val_shots = [int(x) for x in _ex_va] if _ex_va is not None else []
            _ex_te = cfg_data.get("explicit_shots_test")
            test_shots = [int(x) for x in _ex_te] if _ex_te is not None else []
        else:
            train_shots, test_shots, val_shots = get_train_test_val_shots(**split_kwargs_from_data_cfg(cfg_data))

    # For disruption prediction, resolve published split membership after the generic split lookup.
    if disruption_task:
        assert disruption_protocol is not None
        from .disruption_prediction import resolve_runtime_splits

        train_shots, val_shots, test_shots = resolve_runtime_splits(
            disruption_protocol,
            train=train_shots,
            val=val_shots,
            test=test_shots,
            allow_subset=bool(cfg_data.get("frozen_split_allow_subset", False)),
        )

    data_logger = logging.getLogger("mmt.Data")
    split_file_path = cfg_data.get("split_file_path") or cfg_data.get("data_splits_file_path")
    data_logger.info(
        "Shot split selected: train=%d, val=%d, test=%d | subset_of_shots=%s | split_file=%s",
        len(train_shots),
        len(val_shots),
        len(test_shots),
        cfg_data.get("subset_of_shots"),
        split_file_path or "<tokamark default>",
    )
    if local_flag and local_path:
        try:
            local_zarr_count = sum(1 for p in Path(str(local_path)).glob("*.zarr") if p.is_dir())
            data_logger.info("Local zarr directories: %d | path=%s", local_zarr_count, local_path)
        except OSError as exc:
            data_logger.warning("Could not count local zarr directories under %s: %s", local_path, exc)

    # Build store_manager_settings only when running locally and a path is provided.
    # Local MAST reads use the resolved store location rather than the upstream default.
    store_settings = {"base_local_zarr_path": local_path} if (local_flag and local_path) else None
    outlier_kwargs = _mast_outlier_kwargs(cfg_data)

    # Initialize datasets based on phase
    if phase == "eval":
        mast_val = None
        if disruption_task:
            # Task 6 reports metrics on both splits at the fixed operating point.
            mast_val = initialize_MAST_dataset(
                config_task=cfg_fetch_task,
                shots_list=val_shots,
                local_flag=local_flag,
                use_std_scaling=True,
                use_nan_filling=True,
                return_incomplete_shots=True,
                store_manager_settings=store_settings,
                verbose=False,
                **outlier_kwargs,
            )
        mast_test = initialize_MAST_dataset(
            config_task=cfg_fetch_task,
            shots_list=test_shots,
            local_flag=local_flag,
            use_std_scaling=not inverse_v2_task,
            use_nan_filling=not inverse_v2_task,
            return_incomplete_shots=True,
            store_manager_settings=store_settings,
            verbose=False,
            **outlier_kwargs,
        )
        return dict_task_metadata, None, mast_val, mast_test

    else:  # -> I.e., phase is "pretrain" or "finetune"
        mast_train = initialize_MAST_dataset(
            config_task=cfg_fetch_task,
            shots_list=train_shots,
            local_flag=local_flag,
            use_std_scaling=not inverse_v2_task,
            use_nan_filling=not inverse_v2_task,
            return_incomplete_shots=True,
            store_manager_settings=store_settings,
            verbose=False,
            **outlier_kwargs,
        )

        mast_val = initialize_MAST_dataset(
            config_task=cfg_fetch_task,
            shots_list=val_shots,
            local_flag=local_flag,
            use_std_scaling=not inverse_v2_task,
            use_nan_filling=not inverse_v2_task,
            return_incomplete_shots=True,
            store_manager_settings=store_settings,
            verbose=False,
            **outlier_kwargs,
        )

        return dict_task_metadata, mast_train, mast_val, None


# ======================================================================================================================
# Window Data Construction
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def _json_stable(obj: Any) -> Any:  # NOSONAR - small recursive normalizer
    """
    Convert common Python/numpy objects into deterministic JSON-compatible values.

    The normalization is for hashing, not storage or restoration. Array values
    are replaced with a digest of their dtype, shape and contiguous bytes,
    preserving representation as well as numerical values. Non-finite floats
    are tagged so the final JSON can be serialized with allow_nan=False.
    """

    if isinstance(obj, Mapping):
        return {str(k): _json_stable(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_json_stable(v) for v in obj]
    if isinstance(obj, set):
        return sorted(_json_stable(v) for v in obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        h = hashlib.sha256()
        h.update(str(obj.dtype).encode("utf-8"))
        h.update(str(tuple(obj.shape)).encode("utf-8"))
        h.update(np.ascontiguousarray(obj).tobytes())
        return {"__ndarray__": h.hexdigest(), "dtype": str(obj.dtype), "shape": list(obj.shape)}
    if isinstance(obj, np.generic):
        return _json_stable(obj.item())
    if isinstance(obj, float) and (not math.isfinite(obj)):
        return {"__float__": str(obj)}

    return obj


# ----------------------------------------------------------------------------------------------------------------------
def _hash_file(path: Path) -> str | None:
    """Return a sha256 hash for a file, or None if the file is absent."""

    if not path.is_file():
        return None

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def _task_data_protocol_hashes(data_cfg: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Hash configured files that can change inverse windows without changing shot IDs."""

    raw_paths = {
        "outlier_metadata_file": data_cfg.get("outlier_metadata_file"),
        "outlier_metadata_overlay_file": data_cfg.get("outlier_metadata_overlay_file"),
        "signal_stats_override_path": data_cfg.get("signal_stats_override_path"),
        "frozen_split_protocol": (data_cfg.get("frozen_split_protocol") or {}).get("path"),
    }
    output: dict[str, dict[str, str]] = {}
    for name, raw in raw_paths.items():
        if raw is None:
            continue
        path = _resolve_repo_path(raw)
        digest = _hash_file(path)
        if digest is None:
            raise FileNotFoundError(f"Configured Task-5 data authority is absent: {path}")
        output[name] = {"path": str(path), "sha256": digest}
    return output


# ----------------------------------------------------------------------------------------------------------------------
def _resolve_repo_path(path_like: Any) -> Path:
    """Resolve a path relative to the GenToka repository root unless it is already absolute."""

    path = Path(str(path_like))
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


# ----------------------------------------------------------------------------------------------------------------------
def _resolve_model_source_embeddings_dir_for_cache_key(model_source: Any) -> Path | None:
    """Locate the embeddings for the selected evaluation run."""

    if not isinstance(model_source, Mapping):
        return None

    candidates: list[Path] = []
    raw_run_dir = model_source.get("run_dir")
    if raw_run_dir:
        run_dir = Path(str(raw_run_dir))
        if run_dir.is_absolute():
            candidates.append(run_dir)
        else:
            candidates.append((REPO_ROOT / run_dir).resolve())
            candidates.append((REPO_ROOT / "runs" / run_dir).resolve())

    run_id = model_source.get("run_id")
    if run_id and not raw_run_dir:
        candidates.append((REPO_ROOT / "runs" / str(run_id)).resolve())

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        embeddings_dir = candidate / "embeddings"
        if embeddings_dir.is_dir():
            return embeddings_dir
    return None


# ----------------------------------------------------------------------------------------------------------------------
def _canonicalize_embeddings_for_cache_key(obj: Any) -> Any:  # NOSONAR - small recursive normalizer
    """
    Keep only embedding settings that affect materialized windows.

    DCT tuning diagnostics/provenance (for example ``tuned_in_run_id``) are intentionally excluded from the persistent
    cache key. Rank-mode coefficient index *content* is hashed separately by role/signal in
    ``_embedding_artifact_hashes``; the file path is therefore excluded so equivalent copied artifacts reuse the same
    window cache.
    """

    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for key, value in obj.items():
            key_str = str(key)
            # Ranked index file bytes are hashed separately; fitting diagnostics do not affect token content.
            if key_str in {
                "tune_embeddings",
                "tuning_info",
                "tuned_in_run_id",
                "explained_energy",
                "dim_distribution",
                "coeff_indices_path",
                "source_run_dir",
            }:
                continue
            out[key_str] = _canonicalize_embeddings_for_cache_key(value)
        return out
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_embeddings_for_cache_key(v) for v in obj]
    return obj


# ----------------------------------------------------------------------------------------------------------------------
def _embedding_artifact_hashes(
    cfg_mmt: ExperimentConfig,
    *,
    phase: Literal["pretrain", "finetune", "eval"],
    include_paths_in_keys: bool = False,
) -> dict:
    """
    Hash DCT coefficient artifact files referenced by the resolved embedding config.

    Input overrides are nested as role -> signal -> encoder_kwargs. Each
    coeff_indices_path is relative to the run's embeddings directory; evaluation
    uses the selected training source rather than the evaluation output directory.
    Canonical keys identify the role and name, independent of file relocation.
    Legacy keys also carry the relative filename for compatibility.
    """

    if phase == "eval":
        model_source = cfg_mmt.raw.get("model_source") or {}
        embeddings_dir = _resolve_model_source_embeddings_dir_for_cache_key(model_source)
    else:
        embeddings_dir = Path(str(cfg_mmt.paths["run_dir"])) / "embeddings"

    if embeddings_dir is None:
        return {}

    out: dict[str, Any] = {}
    overrides = (cfg_mmt.raw.get("embeddings") or {}).get("per_signal_overrides") or {}
    if not isinstance(overrides, Mapping):
        return out

    # Include the actual ranked index contents, not just the configured codec names.
    for role, sigs in overrides.items():
        if not isinstance(sigs, Mapping):
            continue
        for name, override in sigs.items():
            if not isinstance(override, Mapping):
                continue
            kwargs = override.get("encoder_kwargs")
            if not isinstance(kwargs, Mapping):
                continue
            rel = kwargs.get("coeff_indices_path")
            if not isinstance(rel, str):
                continue
            path = embeddings_dir / rel
            key = f"{role}:{name}:{rel}" if include_paths_in_keys else f"{role}:{name}"
            out[key] = _hash_file(path)

    return out


# ======================================================================================================================
# EMB CACHE KEY STABILITY CONTRACT
# ======================================================================================================================
# The persistent emb cache key MUST only change when the materialized token/embedding *content* would change.
#
# DO bind (meaningful):
#   - task / cfg_task / task_metadata, preprocess, resolved shot_ids, embeddings config, embedding_artifact_hashes
#   - cache dtype / max_windows / stratified window_selection
#   - token-pipeline source file hashes listed in _TOKEN_PIPELINE_SOURCE_FILES_FOR_EMB_KEY
#
# DO NOT bind (settings unrelated to token contents):
#   - transform_mode (not used by build_default_transform)
#   - keep_native_chunks (native payloads live in a separate sidecar file)
#   - phase / split_name when shot_ids already pin the window set (canonical_dct)
#   - model_source.run_dir / tuned_in_run_id / coeff_indices_path strings (use artifact content hashes)
#   - storage/indexing code (datasets.py, sqlite layout, preload policy)
#
# Cached windows are valid only when their complete producer and data contracts match.
# ======================================================================================================================

_TOKEN_PIPELINE_SOURCE_FILES_FOR_EMB_KEY: tuple[str, ...] = (
    "src/mmt/data/transforms/chunk_windows.py",
    "src/mmt/data/transforms/select_valid_windows.py",
    "src/mmt/data/transforms/trim_chunks.py",
    "src/mmt/data/transforms/embed_chunks.py",
    "src/mmt/data/transforms/build_tokens.py",
    "src/mmt/data/transforms/finalize_window.py",
)

_INVERSE_V2_SOURCE_FILES_FOR_EMB_KEY: tuple[str, ...] = (
    "scripts_mast/mast_utils/inverse_control/schema_v2.py",
    "scripts_mast/mast_utils/inverse_control/semantic_window_v2.py",
    "scripts_mast/mast_utils/inverse_control/dataset_v2.py",
    "scripts_mast/mast_utils/inverse_control/metadata_v2.py",
    "scripts_mast/mast_utils/inverse_control/reference_adapter_v2.py",
    "scripts_mast/mast_utils/inverse_control/supervised_adapter.py",
    "scripts_mast/mast_utils/local_signal_registry.py",
    "scripts_mast/mast_utils/benchmark_imports.py",
    "scripts_mast/mast_utils/pipeline_ops.py",
)

_DISRUPTION_SOURCE_FILES_FOR_EMB_KEY: tuple[str, ...] = (
    "scripts_mast/mast_utils/disruption_prediction/contract.py",
    "scripts_mast/mast_utils/disruption_prediction/data_protocol.py",
    "scripts_mast/mast_utils/disruption_prediction/metadata.py",
    "scripts_mast/mast_utils/disruption_prediction/adapter.py",
    "scripts_mast/mast_utils/disruption_prediction/dataset.py",
    "scripts_mast/mast_utils/disruption_prediction/metrics.py",
    "scripts_mast/mast_utils/pipeline_ops.py",
)


# ----------------------------------------------------------------------------------------------------------------------
def _emb_cache_key_source_file_hashes(*, include_embed_chunks: bool = True) -> dict[str, str | None]:
    """Hash token-pipeline sources that affect materialized emb windows."""

    # Include only producer files; storage and loader changes should not change a canonical DCT token key.
    rel_paths = list(_TOKEN_PIPELINE_SOURCE_FILES_FOR_EMB_KEY)
    if not include_embed_chunks:
        rel_paths = [p for p in rel_paths if not p.endswith("/embed_chunks.py")]
    files = {rel: _hash_file(REPO_ROOT / rel) for rel in rel_paths}

    tokamark_root = REPO_ROOT / "third_party" / "tokamark"
    for rel in [
        "src/tokamark/tools/TokaMark_dataset.py",
        "src/tokamark/tasks.py",
    ]:
        files[f"tokamark/{rel}"] = _hash_file(tokamark_root / rel)

    missing = [name for name, digest in files.items() if digest is None]
    if missing:
        raise FileNotFoundError(f"Missing token-pipeline sources: {missing}")
    return files


# ----------------------------------------------------------------------------------------------------------------------
def _hash_emb_cache_payload(payload: Mapping[str, Any]) -> str:
    """Hash a normalized emb-cache key payload."""

    stable_payload = _json_stable(payload)
    key_blob = json.dumps(stable_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(key_blob).hexdigest()


def _build_output_native_cache_contract(
    signal_specs: SignalSpecRegistry,
    *,
    dtype: str = "float32",
) -> dict[str, Any]:
    """Describe the standardized raw-output payload stored in the output-native sidecar.

    The full contract (and its hash) travels with each sidecar.  It deliberately does not enter the DCT base-cache
    key: this is what lets native-output diffusion reuse an existing context/DCT cache safely.
    """

    signals: list[dict[str, Any]] = []
    # Record the native output shape and representation per signal ID for the sidecar contract.
    for spec in sorted(signal_specs.specs_for_role("output"), key=lambda item: int(item.signal_id)):
        native_shape = [int(v) for v in (spec.native_shape or ())]
        native_dim = int(spec.native_dim or math.prod(native_shape))
        if not native_shape or native_dim <= 0 or math.prod(native_shape) != native_dim:
            raise ValueError(
                f"Invalid native output shape for {spec.canonical_key}: "
                f"native_shape={tuple(native_shape)!r}, native_dim={native_dim}."
            )
        signals.append(
            {
                "sid": int(spec.signal_id),
                "name": str(spec.name),
                "modality": str(spec.modality),
                "native_shape": native_shape,
                "native_dim": native_dim,
            }
        )
    if not signals:
        raise ValueError("output_space=native requires at least one output SignalSpec.")

    cache_dtype = str(dtype or "float32").strip().lower()
    if cache_dtype not in {"float16", "float32"}:
        raise ValueError(f"Output-native cache dtype must be float16 or float32, got {dtype!r}.")
    producer_paths = {
        "src/mmt/data/transforms/chunk_windows.py": REPO_ROOT / "src/mmt/data/transforms/chunk_windows.py",
        "src/mmt/data/transforms/select_valid_windows.py": (
            REPO_ROOT / "src/mmt/data/transforms/select_valid_windows.py"
        ),
        "src/mmt/data/transforms/trim_chunks.py": REPO_ROOT / "src/mmt/data/transforms/trim_chunks.py",
        "src/mmt/data/transforms/embed_chunks.py": REPO_ROOT / "src/mmt/data/transforms/embed_chunks.py",
        "tokamark/src/tokamark/tools/MAST_composite_transform.py": (
            REPO_ROOT / "third_party/tokamark/src/tokamark/tools/MAST_composite_transform.py"
        ),
        "tokamark/src/tokamark/tools/transforms/stdscale_transform.py": (
            REPO_ROOT / "third_party/tokamark/src/tokamark/tools/transforms/stdscale_transform.py"
        ),
    }
    # Fingerprint each producer so sidecar data cannot survive a change to its materialization path.
    producer_files = {name: _hash_file(path) for name, path in producer_paths.items()}
    missing_producers = [name for name, digest in producer_files.items() if not digest]
    if missing_producers:
        raise FileNotFoundError(
            "Cannot build a reproducible output-native cache contract; missing producer files: "
            f"{missing_producers}."
        )

    contract: dict[str, Any] = {
        "version": 2,
        "value_space": "mast_standardized_native",
        "dtype": cache_dtype,
        "producer_files": producer_files,
        "signals": signals,
    }
    contract["hash"] = _hash_emb_cache_payload(contract)
    return contract


# ----------------------------------------------------------------------------------------------------------------------
def _source_file_hashes(*, include_storage_loader: bool = False) -> dict[str, str | None]:
    """Hash source files whose logic affects materialized tokenized windows."""

    files = _emb_cache_key_source_file_hashes(include_embed_chunks=True)
    if include_storage_loader:
        files = dict(files)
        files["src/mmt/data/datasets.py"] = _hash_file(REPO_ROOT / "src/mmt/data/datasets.py")
    return files


# ----------------------------------------------------------------------------------------------------------------------
def _resolved_split_shots_for_cache_key(
    data_cfg: Mapping[str, Any],
    *,
    split_name: str,
    experiment_seed: int,
    max_windows: int | None,
) -> list[int]:
    """Resolve the actual split shot IDs that define the cache contents."""

    train_shots, test_shots, val_shots = get_train_val_test_shot_lists(
        data_cfg,
        experiment_seed=int(experiment_seed),
    )
    by_split = {
        "train": train_shots,
        "val": val_shots,
        "test": test_shots,
    }
    if split_name not in by_split:
        raise ValueError(f"Unsupported split_name={split_name!r}; expected one of {sorted(by_split)!r}.")

    # When a window cap can truncate the stream, shot order is part of its identity.
    shot_ids = [int(x) for x in by_split[split_name]]
    if max_windows is None:
        return sorted(shot_ids)
    return shot_ids


# ----------------------------------------------------------------------------------------------------------------------
def _build_persistent_cache_settings(
    cfg_mmt: ExperimentConfig,
    *,
    cfg_task: Mapping[str, Any],
    dict_task_metadata: Mapping[str, Any],
    phase: Literal["pretrain", "finetune", "eval"],
    split_name: str,
    keep_output_native: bool,
    keep_native_chunks: bool = False,
    max_windows: int | None,
    shuffle_shots: bool,
    cache_key_mode: Literal["canonical_dct", "canonical_dct_v2", "legacy_raw"] = "canonical_dct",
    window_selection: Mapping[str, Any] | None = None,
    output_native_contract: Mapping[str, Any] | None = None,
    disruption_train_selection_mode: Literal["protocol", "full_grid_audit"] = "protocol",
    _attach_parent_key: bool = True,
) -> dict[str, Any] | None:
    """
    Build a conservative persistent-cache key and runtime settings for one split.

    Inputs and output
    -----------------
    Receives the resolved task definition, model metadata, experiment config,
    split name and optional window-selection/cap and native-output contract.
    Returns None when disk persistence is disabled, otherwise a settings map
    with the base cache key, directory, read/write policy, metadata and
    optional sidecar/selection authorities. The key is a deterministic digest
    of the materialized window contract rather than a run/checkpoint identifier.

    Key versions
    ------------
    canonical_dct v3 hashes the actual split shot IDs, preserving shot order
    only when a cap can truncate the stream. canonical_dct_v2 retains the
    older split discovery recipe; legacy_raw v1 also binds operational
    settings and artifact path strings. Task-specific supervision adds policy,
    time-grid, labels and protocol identities as appropriate. A sampled val
    cache carries its full-validation parent key when available; the native
    target sidecar has independent contract identity. Runtime read/write
    policy does not alter the canonical payload key.
    """

    cfg_cache = cfg_mmt.data.get("cache") or {}
    cfg_persist = cfg_cache.get("persistent") or {}
    if not bool(cfg_persist.get("enable", False)):
        return None

    data_cfg = cfg_mmt.data
    # Hash the file itself for compatibility modes where the split-discovery
    # recipe, not the final shot ID list, represents data identity.
    split_manifest_hash = None
    split_manifest = (data_cfg.get("local_zarr_split") or {}).get("split_manifest_path")
    if split_manifest:
        split_manifest_hash = _hash_file(_resolve_repo_path(split_manifest))

    # The canonical modes remove execution-only settings from the materialized DCT payload key.
    if cache_key_mode in {"canonical_dct", "canonical_dct_v2"}:
        # Version differentiates the schema of the hash inputs, not the on-disk
        # array format. The current version binds the resolved shot cohort.
        key_version = 3 if cache_key_mode == "canonical_dct" else 2
        task_data_protocol_files = _task_data_protocol_hashes(data_cfg)
        embeddings_for_key = _canonicalize_embeddings_for_cache_key(cfg_mmt.raw.get("embeddings"))
        embedding_artifact_hashes = _embedding_artifact_hashes(
            cfg_mmt=cfg_mmt,
            phase=phase,
            include_paths_in_keys=False,
        )
        if cache_key_mode == "canonical_dct":
            split_shot_ids = _resolved_split_shots_for_cache_key(
                data_cfg,
                split_name=split_name,
                experiment_seed=int(cfg_mmt.seed),
                max_windows=max_windows,
            )
            if cfg_task.get("task_type") == "disruption_prediction":
                from .disruption_prediction import (
                    contract_from_task_definition,
                    load_disruption_data_protocol,
                    resolve_runtime_splits,
                )

                disruption_contract = contract_from_task_definition(cfg_task)
                disruption_protocol = load_disruption_data_protocol(disruption_contract)
                raw_train, raw_test, raw_val = get_train_val_test_shot_lists(
                    data_cfg,
                    experiment_seed=int(cfg_mmt.seed),
                )
                resolved_train, resolved_val, resolved_test = resolve_runtime_splits(
                    disruption_protocol,
                    train=raw_train,
                    val=raw_val,
                    test=raw_test,
                    allow_subset=bool(data_cfg.get("frozen_split_allow_subset", False)),
                )
                split_shot_ids = {
                    "train": resolved_train,
                    "val": resolved_val,
                    "test": resolved_test,
                }[split_name]
                if max_windows is None:
                    split_shot_ids = sorted(split_shot_ids)
            data_for_key = {
                "local": data_cfg.get("local"),
                "local_path": data_cfg.get("local_path"),
                "shot_ids": split_shot_ids,
                "shot_order": "ordered" if max_windows is not None else "sorted",
                "keep_output_native": bool(keep_output_native),
                "skip_shot_on_load_failure": data_cfg.get("skip_shot_on_load_failure", True),
            }
        else:
            # The older canonical schema retained split-discovery settings rather than the resolved shot cohort.
            data_for_key = {
                "local": data_cfg.get("local"),
                "local_path": data_cfg.get("local_path"),
                "discover_shots_from_local_zarr": data_cfg.get("discover_shots_from_local_zarr"),
                "local_zarr_split": data_cfg.get("local_zarr_split"),
                "split_manifest_hash": split_manifest_hash,
                "explicit_shots_train": data_cfg.get("explicit_shots_train"),
                "explicit_shots_val": data_cfg.get("explicit_shots_val"),
                "explicit_shots_test": data_cfg.get("explicit_shots_test"),
                "subset_of_shots": data_cfg.get("subset_of_shots"),
                "subset_of_shots_train": data_cfg.get("subset_of_shots_train"),
                "subset_of_shots_val": data_cfg.get("subset_of_shots_val"),
                "subset_of_shots_test": data_cfg.get("subset_of_shots_test"),
                "keep_output_native": bool(keep_output_native),
                "skip_shot_on_load_failure": data_cfg.get("skip_shot_on_load_failure", True),
            }
        # Preserve the pre-Task5 cache identity for ordinary forward tasks.
        # Only a non-empty inverse data protocol is allowed to evolve the key.
        if task_data_protocol_files:
            data_for_key["task_data_protocol_files"] = task_data_protocol_files
        if cfg_task.get("task_type") == "disruption_prediction":
            data_for_key["task6_train_selection_mode"] = disruption_train_selection_mode
        cache_for_key = {
            "dtype": cfg_cache.get("dtype"),
            "max_windows": max_windows,
        }
        if window_selection is not None:
            cache_for_key["window_selection"] = dict(window_selection)
    elif cache_key_mode == "legacy_raw":
        key_version = 1
        embeddings_for_key = cfg_mmt.raw.get("embeddings")
        embedding_artifact_hashes = _embedding_artifact_hashes(
            cfg_mmt=cfg_mmt,
            phase=phase,
            include_paths_in_keys=True,
        )
        cache_for_key = {
            "dtype": cfg_cache.get("dtype"),
            "max_windows": max_windows,
            "shuffle_shots": bool(shuffle_shots),
            "seed": cfg_mmt.seed,
            "num_workers": cfg_cache.get("num_workers", 0),
            "prefetch_factor": cfg_cache.get("prefetch_factor", 1),
        }
        data_for_key = {
            "local": data_cfg.get("local"),
            "local_path": data_cfg.get("local_path"),
            "discover_shots_from_local_zarr": data_cfg.get("discover_shots_from_local_zarr"),
            "local_zarr_split": data_cfg.get("local_zarr_split"),
            "split_manifest_hash": split_manifest_hash,
            "explicit_shots_train": data_cfg.get("explicit_shots_train"),
            "explicit_shots_val": data_cfg.get("explicit_shots_val"),
            "explicit_shots_test": data_cfg.get("explicit_shots_test"),
            "subset_of_shots": data_cfg.get("subset_of_shots"),
            "subset_of_shots_train": data_cfg.get("subset_of_shots_train"),
            "subset_of_shots_val": data_cfg.get("subset_of_shots_val"),
            "subset_of_shots_test": data_cfg.get("subset_of_shots_test"),
            "keep_output_native": bool(keep_output_native),
            "skip_shot_on_load_failure": data_cfg.get("skip_shot_on_load_failure", True),
        }
    else:
        raise ValueError(f"Unsupported cache_key_mode={cache_key_mode!r}.")

    # Combine task, data, preprocessing and fitted codec dependencies into one materialization identity.
    payload = {
        "version": key_version,
        "task": cfg_mmt.task,
        "cfg_task": cfg_task,
        "task_metadata": dict_task_metadata,
        "data": data_for_key,
        "preprocess": {
            "chunk": cfg_mmt.preprocess.get("chunk"),
            "trim_chunks": cfg_mmt.preprocess.get("trim_chunks"),
            "valid_windows": cfg_mmt.preprocess.get("valid_windows"),
        },
        "embeddings": embeddings_for_key,
        "embedding_artifact_hashes": embedding_artifact_hashes,
        "cache": cache_for_key,
        "source_files": _emb_cache_key_source_file_hashes(include_embed_chunks=True),
    }
    # Task-specific supervision contributes its own contract identity to the otherwise shared cache key.
    if cfg_task.get("task_type") == "inverse_control" or cfg_task.get("inverse_control") is not None:
        inverse_run_cfg = cfg_mmt.raw.get("inverse_control")
        if not isinstance(inverse_run_cfg, Mapping):
            raise TypeError("Inverse persistent cache construction requires inverse_control run config.")
        inverse_metadata = dict_task_metadata.get("inverse_control")
        if not isinstance(inverse_metadata, Mapping):
            raise TypeError("Inverse persistent cache construction requires inverse_control task metadata.")
        inverse_is_v2 = inverse_metadata.get("schema") == "gentoka.inverse_control/v2"
        if inverse_is_v2:
            policy_id = str(inverse_run_cfg.get("policy_id", "")).strip()
            if not policy_id or policy_id != inverse_metadata.get("policy_id"):
                raise ValueError(
                    "Task 5 v2 cache requires one matching inverse_control.policy_id."
                )
            # Key the policy together with its task revision and authoritative time grid;
            # changing the policy changes which physical slots produce model tokens.
            payload["inverse_policy_id"] = policy_id
            payload["inverse_task_revision"] = inverse_metadata.get("task_revision")
            payload["inverse_time_grid_sha256"] = inverse_metadata.get(
                "time_grid_sha256"
            )
        else:
            from .inverse_control.goal_variant import parse_goal_variant

            goal_variant = parse_goal_variant(inverse_run_cfg.get("goal_variant"))
            selection_policy = inverse_metadata.get("selection_policy")
            if not isinstance(selection_policy, str) or not selection_policy.strip():
                raise ValueError("Inverse task metadata is missing a resolved selection_policy.")
            configured_selection = inverse_run_cfg.get("selection_policy")
            if configured_selection is not None and str(configured_selection).strip() != selection_policy:
                raise ValueError(
                    "Inverse run selection_policy disagrees with the resolved task metadata: "
                    f"config={configured_selection!r}, metadata={selection_policy!r}."
                )
            # Historical v1 diagnostics keep goal variant and selection in the key.
            payload["inverse_goal_variant"] = goal_variant.to_dict()
            payload["inverse_selection_policy"] = selection_policy
        inverse_sources = dict(payload["source_files"])
        inverse_paths = (
            _INVERSE_V2_SOURCE_FILES_FOR_EMB_KEY
            if inverse_is_v2
            else (
                "scripts_mast/mast_utils/inverse_control/schema.py",
                "scripts_mast/mast_utils/inverse_control/windowing.py",
                "scripts_mast/mast_utils/inverse_control/availability.py",
                "scripts_mast/mast_utils/inverse_control/dataset.py",
                "scripts_mast/mast_utils/inverse_control/goal_variant.py",
                "scripts_mast/mast_utils/inverse_control/selection.py",
                "scripts_mast/mast_utils/inverse_control/metadata.py",
                "scripts_mast/mast_utils/inverse_control/supervised_adapter.py",
                "scripts_mast/mast_utils/pipeline_ops.py",
            )
        )
        for rel in inverse_paths:
            inverse_sources[rel] = _hash_file(REPO_ROOT / rel)
        payload["source_files"] = inverse_sources
    if cfg_task.get("task_type") == "disruption_prediction":
        disruption_metadata = dict_task_metadata.get("disruption_prediction")
        if not isinstance(disruption_metadata, Mapping):
            raise TypeError("Task 6 persistent cache requires disruption_prediction metadata.")
        disruption_sources = dict(payload["source_files"])
        for rel in _DISRUPTION_SOURCE_FILES_FOR_EMB_KEY:
            disruption_sources[rel] = _hash_file(REPO_ROOT / rel)
        payload["source_files"] = disruption_sources
        payload["disruption_contract_sha256"] = disruption_metadata.get("contract_sha256")
        payload["disruption_data_protocol_sha256"] = disruption_metadata.get("data_protocol_sha256")
        payload["disruption_label_sha256"] = disruption_metadata.get("label_sha256")
        payload["disruption_split_sha256"] = disruption_metadata.get("resolved_split_sha256")
    # Preserve the historical phase/split identity for legacy cache modes.
    if cache_key_mode != "canonical_dct":
        payload["phase"] = phase
        payload["split_name"] = split_name
        if cache_key_mode != "canonical_dct_v2":
            payload["source_files"] = _source_file_hashes(include_storage_loader=True)
    stable_payload = payload
    key = _hash_emb_cache_payload(stable_payload)

    cache_dir = _resolve_repo_path(cfg_persist.get("cache_dir", "runs/window_cache"))
    # The runtime target representation may differ from the reusable base
    # payload; the native-output contract is deliberately attached separately.
    runtime_output_space = str((cfg_mmt.raw.get("diffusion") or {}).get("output_space", "dct") or "dct").lower()
    metadata = {
        "task": str(cfg_mmt.task),
        "phase": str(phase),
        "split_name": str(split_name),
        "key": key,
        "key_version": key_version,
        "key_mode": cache_key_mode,
        # Persistent base windows always contain DCT output_emb.  A native runtime overlays output_emb from a
        # separately keyed sidecar, so the base remains reusable by both paths.
        "output_space": "dct",
        "runtime_output_space": runtime_output_space,
    }
    if "inverse_goal_variant" in payload:
        metadata["inverse_goal_variant"] = payload["inverse_goal_variant"]
        metadata["inverse_selection_policy"] = payload["inverse_selection_policy"]
    if "inverse_policy_id" in payload:
        metadata["inverse_policy_id"] = payload["inverse_policy_id"]
        metadata["inverse_task_revision"] = payload["inverse_task_revision"]

    write_mode = os.environ.get("GENTOKA_PERSISTENT_CACHE_WRITE", cfg_persist.get("write", "none"))

    # Keep operational read/write policy separate from the computed immutable cache identity.
    settings: dict[str, Any] = {
        "enable": True,
        "key": key,
        "cache_dir": str(cache_dir),
        "read": bool(cfg_persist.get("read", True)),
        "write": str(write_mode),
        "nice": int(cfg_persist.get("nice", 10)),
        "metadata": metadata,
        "keep_native_chunks": bool(keep_native_chunks),
        "max_windows": max_windows,
    }
    if cfg_task.get("task_type") == "disruption_prediction":
        disruption_metadata = dict_task_metadata.get("disruption_prediction")
        if not isinstance(disruption_metadata, Mapping):
            raise TypeError(
                "Task 6 persistent cache requires disruption metadata."
            )
        train_selection = disruption_metadata.get("train_window_selection")
        runtime_shot_ids = data_for_key.get("shot_ids")
        if (
            isinstance(train_selection, Mapping)
            and isinstance(runtime_shot_ids, Sequence)
            and not isinstance(runtime_shot_ids, (str, bytes))
            and max_windows is None
            and window_selection is None
        ):
            # A complete Task 6 split can be checked against the frozen keys at load time.
            # Do not install this strict full-grid authority for diagnostic subsets/caps.
            authority: dict[str, Any] = {
                "mode": (
                    "explicit_train_selection"
                    if (
                        split_name == "train"
                        and disruption_train_selection_mode == "protocol"
                    )
                    else "dense_grid"
                ),
                "split_name": split_name,
                "runtime_shot_ids": [int(value) for value in runtime_shot_ids],
                "grid_path": disruption_metadata["window_grid_path"],
                "grid_sha256": disruption_metadata["window_grid_sha256"],
                "cadence_s": disruption_metadata["cadence_s"],
            }
            if (
                split_name == "train"
                and disruption_train_selection_mode == "protocol"
            ):
                authority.update(
                    {
                        "selection_path": train_selection["path"],
                        "selection_sha256": train_selection["sha256"],
                        "selected_window_keys_sha256": train_selection[
                            "selected_window_keys_sha256"
                        ],
                    }
                )
            settings["window_key_authority"] = authority
            metadata["window_key_authority"] = {
                key: value
                for key, value in authority.items()
                if key != "runtime_shot_ids"
            }
    # Attach the independently versioned native-output sidecar to the reusable base cache.
    if output_native_contract is not None:
        settings["output_native_sidecar"] = True
        settings["output_native_contract"] = dict(output_native_contract)
    if window_selection is not None:
        settings["window_selection"] = dict(window_selection)
        # A sampled validation cache may be derived from the full validation cache under the parent key.
        if _attach_parent_key and split_name == "val":
            parent_settings = _build_persistent_cache_settings(
                cfg_mmt=cfg_mmt,
                cfg_task=cfg_task,
                dict_task_metadata=dict_task_metadata,
                phase=phase,
                split_name=split_name,
                keep_output_native=keep_output_native,
                keep_native_chunks=keep_native_chunks,
                max_windows=None,
                shuffle_shots=shuffle_shots,
                cache_key_mode=cache_key_mode,
                window_selection=None,
                output_native_contract=output_native_contract,
                disruption_train_selection_mode=disruption_train_selection_mode,
                _attach_parent_key=False,
            )
            if parent_settings is not None:
                settings["parent_key"] = str(parent_settings["key"])
    return settings


# ----------------------------------------------------------------------------------------------------------------------
def build_window_data(  # NOSONAR - Ignore cognitive complexity
    cfg_mmt: ExperimentConfig,
    mast_datasets: Mapping[str, Any],
    dict_task_metadata: Mapping[str, Any],
    cfg_task: Mapping[str, Any],
    signal_specs: SignalSpecRegistry,
    codecs: Mapping[int, Any],
    phase: Literal["pretrain", "finetune", "eval"],
    disruption_train_selection_mode: Literal["protocol", "full_grid_audit"] = "protocol",
) -> dict[str, dict[str, Any]]:
    """
    Build window iterables, datasets, and dataloaders.

    This helper consolidates the window data construction pipeline that is duplicated across all three entry scripts.
    It handles:
    - Transform pipeline construction
    - Window iterable creation
    - Optional caching to RAM
    - Collate function creation
    - DataLoader construction

    Parameters
    ----------
    cfg_mmt : ExperimentConfig
        Merged experiment config.
    mast_datasets : Mapping[str, Any]
        Dict with keys like 'train', 'val', 'test' mapping to MAST datasets.
        Example: {"train": mast_train, "val": mast_val}
    dict_task_metadata : Mapping[str, Any]
        Task metadata from get_task_metadata().
    cfg_task : Mapping[str, Any]
        Benchmark task definition.
    signal_specs : SignalSpecRegistry
        Signal spec registry.
    codecs : Mapping[int, Any]
        Codec mapping (signal_id -> codec).
    phase : Literal["pretrain", "finetune", "eval"]
        Phase name, either "pretrain", "finetune", or "eval".

    Returns
    -------
    dict[str, dict[str, Any]]
        Nested dict structure:
        {
            "train": {"iterable": ..., "dataset": ..., "loader": ...},
            "val": {"iterable": ..., "dataset": ..., "loader": ...},
            # or for eval:
            "test": {"iterable": ..., "dataset": ..., "loader": ...},
        }

    Producer and consumer contracts
    -------------------------------
    The codecs map integer signal IDs to encoders for the specs of this task.
    For each split, "iterable" reads shots and yields window records, "dataset"
    provides loader-ready windows, and "loader" batches the result via MMTCollate.
    The embedding/token fields are defined by the shared mmt transforms rather
    than by the upstream task-specific stream. Native targets are standardized
    in physical array shape, while DCT outputs carry retained coefficients.

    Execution branches
    ------------------
    With disk caching the base is DCT even for a native-output model; auxiliary
    streams supply native context or target overlays and use the same split
    and ordering. Task-4 evaluation instead reads context-native chunks lazily.
    If caching is disabled, split the transform chain just before embedding:
    index valid identities first, then encode only the windows requested by
    the sampler during loading.

    Train collate applies configured dropout whereas val/test avoid random
    dropout; evaluation may request deterministic forced drop ablations.
    With distributed training, per-rank batch sizes and drop_last are aligned
    to keep synchronized reductions at the same iteration count. Exact
    evaluation shards need not have identical lengths.
    """

    cfg_data = cfg_mmt.data
    cfg_cache = cfg_data["cache"]
    cfg_loader = cfg_mmt.loader
    # Preloading is an execution policy for eval. It does not create a new
    # embedding representation or resolve any split membership.
    configure_cache_preload_policy(cfg_cache if phase == "eval" else {})

    # Eval config has no collate block; default to empty mapping.
    cfg_collate = cfg_mmt.raw.get("collate", {})
    keep_output_native = cfg_data.get("keep_output_native", False)
    # This flag is separate from keep_output_native (evaluation diagnostics).
    # It supplies standardized context chunks to a native context encoder.
    keep_native_chunks = cfg_data.get("keep_native_chunks", False)
    diffusion_output_space = str((cfg_mmt.raw.get("diffusion") or {}).get("output_space", "dct") or "dct").lower()
    if diffusion_output_space not in {"dct", "native"}:
        raise ValueError(f"Unsupported diffusion.output_space={diffusion_output_space!r}.")
    debug_mode = cfg_mmt.runtime["debug_logging"]
    task_id = str(cfg_mmt.task)
    lazy_native_eval = _eval_lazy_native_for_task4(
        phase=phase,
        task=task_id,
        keep_native_chunks=keep_native_chunks,
    )
    persistent_keep_native = keep_native_chunks and not lazy_native_eval
    # Determine which task-specific stream will produce the shared model window format.
    inverse_task = isinstance(dict_task_metadata.get("inverse_control"), Mapping)
    disruption_task = isinstance(dict_task_metadata.get("disruption_prediction"), Mapping)
    inverse_metadata = dict_task_metadata.get("inverse_control") if inverse_task else {}
    inverse_v2_task = bool(
        isinstance(inverse_metadata, Mapping)
        and inverse_metadata.get("schema") == "gentoka.inverse_control/v2"
    )
    inverse_contract = None
    inverse_policy_name = None
    inverse_candidate_stride = None
    inverse_goal_variant = None
    inverse_selection_policy = None
    inverse_contract_v2 = None
    inverse_policy_id_v2 = None
    inverse_time_grid_v2 = None
    inverse_adapter_v2 = None
    if inverse_task:
        inverse_cfg = cfg_mmt.raw.get("inverse_control") or {}
        if not isinstance(inverse_cfg, Mapping):
            raise TypeError("Top-level inverse_control experiment config must be a mapping.")
        if inverse_v2_task:
            from .inverse_control.contract_loader import (
                contract_from_versioned_task_definition,
            )
            from .inverse_control.metadata_v2 import (
                build_binding_plans_v2,
                load_time_grid_authority_v2,
            )
            from .inverse_control.reference_adapter_v2 import (
                ReferenceSupervisedAdapterV2,
            )
            from .inverse_control.schema_v2 import InverseTaskContractV2

            inverse_contract_v2 = contract_from_versioned_task_definition(cfg_task)
            if not isinstance(inverse_contract_v2, InverseTaskContractV2):
                raise TypeError("Task 5 v2 runtime resolved a non-v2 contract.")
            inverse_policy_id_v2 = str(inverse_cfg.get("policy_id", "")).strip()
            if not inverse_policy_id_v2:
                raise ValueError("Task 5 v2 window construction requires policy_id.")
            inverse_contract_v2.policy(inverse_policy_id_v2)
            inverse_time_grid_v2, _ = load_time_grid_authority_v2(
                contract=inverse_contract_v2,
                configs_root=REPO_ROOT / "scripts_mast/configs",
            )
            binding_plans_v2 = build_binding_plans_v2(
                contract=inverse_contract_v2,
                time_grid=inverse_time_grid_v2,
                signals_metadata=_resolved_signals_metadata(cfg_data),
            )
            inverse_adapter_v2 = ReferenceSupervisedAdapterV2(
                contract=inverse_contract_v2,
                policy_id=inverse_policy_id_v2,
                binding_plans=binding_plans_v2,
                chunk_length_sec=float(cfg_mmt.preprocess["chunk"]["chunk_length"]),
                stride_sec=cfg_mmt.preprocess["chunk"].get("stride"),
            )
        else:
            from .inverse_control import (
                contract_from_task_definition,
                parse_goal_variant,
                resolve_selection_policy_name,
                validate_goal_variant_for_policy,
            )

            goal_policy = str(inverse_cfg.get("goal_policy", "")).strip()
            target_policy = str(inverse_cfg.get("target_policy", "")).strip()
            if not goal_policy or not target_policy:
                raise ValueError("Inverse window construction requires goal_policy and target_policy.")
            inverse_policy_name = f"{goal_policy}/{target_policy}"
            inverse_contract = contract_from_task_definition(cfg_task)
            inverse_contract.policy(inverse_policy_name)
            inverse_selection_policy = resolve_selection_policy_name(
                contract=inverse_contract,
                resolved_policy_name=inverse_policy_name,
                selection_policy_name=inverse_cfg.get("selection_policy"),
                mode="train",
            )
            inverse_goal_variant = parse_goal_variant(inverse_cfg.get("goal_variant"))
            validate_goal_variant_for_policy(
                variant=inverse_goal_variant,
                contract=inverse_contract,
                policy_name=inverse_policy_name,
            )
            inverse_candidate_stride = inverse_contract.sampling.candidate_stride_s or float(
                dict_task_metadata["stride_in_secs"]
            )

    # A persistent native-output run reuses the ordinary DCT window cache as its base and overlays only output_emb
    # from an output-native sidecar.  Without persistent caching, retain the direct native transform.
    enable_cache = cfg_cache.get("enable", False)
    if enable_cache:
        # Use the requested worker budget instead of auto-spawning every host CPU
        # on rank zero (particularly important for cold-cache smoke/DDP).
        os.environ.setdefault("GENTOKA_DDP_RANK0_CACHE_WORKERS", str(cfg_cache.get("num_workers", 0)))
    # Sidecar reuse requires both cache switches. A no-cache run uses the
    # normal direct embedding transform in the selected output space.
    persistent_enabled = bool((cfg_cache.get("persistent") or {}).get("enable", False))
    # DCT payload and native payloads are separate cache lanes when persistence is enabled.
    use_output_native_sidecar = diffusion_output_space == "native" and bool(enable_cache) and persistent_enabled
    use_context_native_sidecar = bool(keep_native_chunks) and bool(enable_cache) and persistent_enabled
    output_native_contract = (
        _build_output_native_cache_contract(
            signal_specs,
            dtype=str(cfg_cache.get("output_native_dtype", cfg_cache.get("dtype") or "float32")),
        )
        if use_output_native_sidecar
        else None
    )

    # Build transform pipeline (shared across all splits)
    if inverse_task:
        transform_builder = build_inverse_supervised_transform
    elif disruption_task:
        transform_builder = build_disruption_supervised_transform
    else:
        transform_builder = build_default_transform
    transform_kwargs: dict[str, Any] = {
        "cfg_mmt": cfg_mmt,
        "signal_specs": signal_specs,
        "codecs": codecs,
        "keep_output_native": keep_output_native,
        "keep_native_chunks": bool(keep_native_chunks) and not use_context_native_sidecar,
        "output_space": "dct" if use_output_native_sidecar else diffusion_output_space,
    }
    if not inverse_task:
        transform_kwargs["dict_metadata"] = dict_task_metadata
        if disruption_task:
            transform_kwargs["cfg_task"] = cfg_task
            transform_kwargs["train_window_selection_mode"] = (
                disruption_train_selection_mode
            )
    else:
        transform_kwargs["pre_adapted_v2"] = inverse_v2_task
    # The normal producer must reflect the selected task semantics even when
    # its output is the reusable DCT base rather than the runtime target space.
    mmt_transform = transform_builder(**transform_kwargs)
    if not enable_cache:
        # Metadata indexing needs the same validity/selection transforms, but
        # never computes embeddings or keeps windows. The tail is applied
        # only by the on-demand dataset when the loader requests a window.
        embed_idx = next(i for i, t in enumerate(mmt_transform.transforms)
                         if isinstance(t, EmbedChunksTransform))
        # The indexed path must scan the identical accepted-window subsequence but
        # stop before numerical encoding. Preserve the tail for per-item reads.
        validation_transform = ComposeTransforms(mmt_transform.transforms[:embed_idx])
        embedding_transform = ComposeTransforms(mmt_transform.transforms[embed_idx:])
    else:
        validation_transform = embedding_transform = None
    # The context-native lane avoids recomputing context DCT coefficients or output embeddings.
    # Context-native payloads have a separate producer so their presence cannot
    # force the base stream to retain a large native history tensor for every window.
    native_sidecar_transform = None
    if use_context_native_sidecar:
        native_kwargs: dict[str, Any] = dict(
            cfg_mmt=cfg_mmt,
            signal_specs=signal_specs,
            codecs=codecs,
            keep_output_native=keep_output_native,
            keep_native_chunks=True,
            skip_context_dct=True,
            skip_output_embed=True,
            output_space="dct",
        )
        if not inverse_task:
            native_kwargs["dict_metadata"] = dict_task_metadata
            if disruption_task:
                native_kwargs["cfg_task"] = cfg_task
                native_kwargs["train_window_selection_mode"] = (
                    disruption_train_selection_mode
                )
        else:
            native_kwargs["pre_adapted_v2"] = inverse_v2_task
        native_sidecar_transform = transform_builder(**native_kwargs)

    # The output-native lane materializes targets independently of the context sidecar.
    # Native diffusion requires flattened standardized targets instead of DCT
    # coefficients in the model output, without invalidating the base cache.
    output_native_sidecar_transform = None
    if use_output_native_sidecar:
        output_native_kwargs: dict[str, Any] = dict(
            cfg_mmt=cfg_mmt,
            signal_specs=signal_specs,
            codecs=codecs,
            keep_output_native=False,
            keep_native_chunks=False,
            skip_context_dct=True,
            skip_output_embed=False,
            output_space="native",
        )
        if not inverse_task:
            output_native_kwargs["dict_metadata"] = dict_task_metadata
            if disruption_task:
                output_native_kwargs["cfg_task"] = cfg_task
                output_native_kwargs["train_window_selection_mode"] = (
                    disruption_train_selection_mode
                )
        else:
            output_native_kwargs["pre_adapted_v2"] = inverse_v2_task
        output_native_sidecar_transform = transform_builder(**output_native_kwargs)

    def _initialize_window_stream(
        mast_dataset: Any,
        custom_transform: Any,
        *,
        verbose: bool,
        shuffle_windows: bool,
    ) -> Any:
        # Choose stream type from the supervision contract; all branches must eventually emit model windows.
        """
        Create a shot-to-window stream using the given transform.

        Task 6 aligns the physical inputs to its anchor and postpones validity
        until derived labels are produced; v2 inverse streams pre-adapt windows
        with time-grid semantics; v1 inverse streams retain explicit goal variant
        and selection controls. All branches expose retrospective windows with
        labels for train/eval, not deployment inference.
        """
        if disruption_task:
            from .disruption_prediction.metadata import FETCH_METADATA_KEY, FETCH_TASK_KEY
            from .disruption_prediction.dataset import AnchorAlignedShotDataset

            fetch_metadata = dict_task_metadata.get(FETCH_METADATA_KEY)
            fetch_task = dict_task_metadata.get(FETCH_TASK_KEY)
            disruption_metadata = dict_task_metadata.get(
                "disruption_prediction"
            )
            if not isinstance(fetch_metadata, Mapping) or not isinstance(fetch_task, Mapping):
                raise TypeError("Task 6 metadata is missing its internal physical fetch view.")
            if not isinstance(disruption_metadata, Mapping):
                raise TypeError("Task 6 runtime metadata is missing.")
            fail_closed = (
                disruption_metadata.get("train_window_selection") is not None
            )
            return initialize_TokaMark_dataset(
                dataset=AnchorAlignedShotDataset(
                    mast_dataset,
                    anchor_signal=str(dict_task_metadata["disruption_prediction"]["anchor_signal"]),
                ),
                task_metadata=fetch_metadata,
                config_metadata=fetch_task,
                custom_transform=custom_transform,
                # Task 6 applies one shared post-adapter validity transform in
                # both training and evaluation.  Upstream test_mode would
                # pre-filter on the temporary physical Ip output before it is
                # replaced by Soft-TTD, creating split-dependent candidates.
                test_mode=False,
                shuffle_windows=shuffle_windows,
                shuffle_buffer_size=512,
                verbose=verbose,
                skip_shot_on_load_failure=(
                    False
                    if fail_closed
                    else bool(cfg_data.get("skip_shot_on_load_failure", True))
                ),
            )
        if not inverse_task:
            return initialize_TokaMark_dataset(
                dataset=mast_dataset,
                task_metadata=dict_task_metadata,
                config_metadata=cfg_task,
                custom_transform=custom_transform,
                test_mode=(phase == "eval"),
                shuffle_windows=shuffle_windows,
                shuffle_buffer_size=512,
                verbose=verbose,
                skip_shot_on_load_failure=bool(cfg_data.get("skip_shot_on_load_failure", True)),
            )
        if inverse_v2_task:
            from .inverse_control.dataset_v2 import InverseControlV2IterableDataset

            assert inverse_contract_v2 is not None
            assert inverse_policy_id_v2 is not None
            assert inverse_time_grid_v2 is not None
            assert inverse_adapter_v2 is not None
            signal_catalog = dict_task_metadata.get("signal_catalog")
            if not isinstance(signal_catalog, Mapping):
                raise TypeError("Task 5 v2 metadata is missing signal_catalog.")
            return InverseControlV2IterableDataset(
                base_dataset=mast_dataset,
                contract=inverse_contract_v2,
                time_grid=inverse_time_grid_v2,
                signal_catalog=signal_catalog,
                policy_id=inverse_policy_id_v2,
                adapter=inverse_adapter_v2,
                mode="train",
                custom_transform=custom_transform,
                shuffle_windows=shuffle_windows,
                seed=int(cfg_mmt.seed),
                skip_shot_on_load_failure=bool(
                    cfg_data.get("skip_shot_on_load_failure", True)
                ),
            )

        from .inverse_control.dataset import InverseControlIterableDataset

        assert inverse_contract is not None
        assert inverse_policy_name is not None
        assert inverse_candidate_stride is not None
        assert inverse_goal_variant is not None
        assert inverse_selection_policy is not None
        signal_catalog = dict_task_metadata.get("signal_catalog")
        if not isinstance(signal_catalog, Mapping):
            raise TypeError("Inverse task metadata is missing signal_catalog.")
        return InverseControlIterableDataset(
            base_dataset=mast_dataset,
            contract=inverse_contract,
            signal_metadata=signal_catalog,
            policy_name=inverse_policy_name,
            goal_variant=inverse_goal_variant,
            selection_policy_name=inverse_selection_policy,
            mode="train",  # retrospective train/eval both require labels; deployment uses inference explicitly.
            candidate_stride_s=float(inverse_candidate_stride),
            custom_transform=custom_transform,
            shuffle_windows=shuffle_windows,
            shuffle_buffer_size=512,
            seed=int(cfg_mmt.seed),
            skip_shot_on_load_failure=bool(cfg_data.get("skip_shot_on_load_failure", True)),
        )

    # Caching config
    result = {}
    cache_build_jobs: list[dict[str, Any]] = []
    split_payloads: list[dict[str, Any]] = []

    # Collect the streams and cache specifications for all splits before opening any loaders.
    for split_name, mast_dataset in mast_datasets.items():
        if mast_dataset is None:
            continue

        # Determine shuffle behavior
        is_train = split_name == "train"
        shuffle_at_iterable_level = False

        # Create window iterable
        window_iterable = _initialize_window_stream(
            mast_dataset,
            mmt_transform if enable_cache else validation_transform,
            verbose=(split_name == "train"),
            shuffle_windows=shuffle_at_iterable_level,
        )

        if window_iterable is None:
            continue

        # Optional debug: test iteration
        if debug_mode and (split_name == "train"):
            logger = logging.getLogger("mmt.WindowData")
            logger.info("Debug mode: testing window iteration...")
            for i, _ in enumerate(window_iterable):
                if i >= 2:
                    break
            logger.info("Debug iteration successful")

        payload: dict[str, Any] = {
            "split_name": split_name,
            "is_train": is_train,
            "window_iterable": window_iterable,
            "enable_cache": enable_cache,
        }

        if enable_cache:
            max_windows_cfg = cfg_cache.get("max_windows") or {}
            max_windows_split = max_windows_cfg.get(split_name, None)
            # By convention stratified window selection is only consumed for val;
            # training uses its own sampler and optional max_windows bound.
            window_selection = None
            if split_name == "val":
                raw_selection = cfg_cache.get("window_selection")
                if isinstance(raw_selection, Mapping):
                    window_selection = dict(raw_selection)
            persistent_cache = _build_persistent_cache_settings(
                cfg_mmt=cfg_mmt,
                cfg_task=cfg_task,
                dict_task_metadata=dict_task_metadata,
                phase=phase,
                split_name=split_name,
                keep_output_native=keep_output_native,
                keep_native_chunks=persistent_keep_native,
                max_windows=max_windows_split,
                shuffle_shots=(is_train and cfg_loader["shuffle_train"]),
                window_selection=window_selection,
                output_native_contract=output_native_contract,
                disruption_train_selection_mode=disruption_train_selection_mode,
            )
            split_lazy_native_eval = _apply_task4_eval_lazy_native_policy(
                persistent_cache,
                enabled=lazy_native_eval,
            )
            if split_lazy_native_eval:
                logging.getLogger("mmt.WindowData").info(
                    "%sTask-4 eval: streaming context-native chunks from Zarr (shot_lru=%s); "
                    "on-disk context-native sidecars are ignored",
                    split_name,
                    os.environ.get("GENTOKA_LAZY_NATIVE_SHOT_CACHE_SIZE", "8"),
                )
            # The sidecar streams use the same source split and window ordering as the base stream.
            native_sidecar_stream = None
            if keep_native_chunks and native_sidecar_transform is not None:
                native_sidecar_stream = _initialize_window_stream(
                    mast_dataset,
                    native_sidecar_transform,
                    verbose=False,
                    shuffle_windows=shuffle_at_iterable_level,
                )
            output_native_sidecar_stream = None
            if output_native_sidecar_transform is not None:
                output_native_sidecar_stream = _initialize_window_stream(
                    mast_dataset,
                    output_native_sidecar_transform,
                    verbose=False,
                    shuffle_windows=shuffle_at_iterable_level,
                )
            payload.update(
                {
                    "persistent_cache": persistent_cache,
                    "native_sidecar_stream": native_sidecar_stream,
                    "output_native_sidecar_stream": output_native_sidecar_stream,
                    "max_windows_split": max_windows_split,
                    "lazy_native_eval": split_lazy_native_eval,
                }
            )
            cache_build_jobs.append(
                {
                    "split_name": split_name,
                    "streaming_dataset": window_iterable,
                    "native_sidecar_streaming_dataset": native_sidecar_stream,
                    "output_native_sidecar_streaming_dataset": output_native_sidecar_stream,
                    "max_windows": max_windows_split,
                    "num_workers_cache": cfg_cache.get("num_workers", 0),
                    "shuffle_shots": is_train and cfg_loader["shuffle_train"],
                    "seed": cfg_mmt.seed,
                    "dtype": cfg_cache.get("dtype", None),
                    "prefetch_factor_cache": cfg_cache.get("prefetch_factor", 1),
                    "persistent_cache": persistent_cache,
                }
            )

        # Delay opening all split loaders until shared disk construction and page-cache
        # prewarming have been scheduled for the complete set of required cache lanes.
        split_payloads.append(payload)

    # Materialize and prewarm persistent caches together before opening split datasets.
    if cache_build_jobs:
        logging.getLogger("mmt.WindowData").info(
            "Ensuring persistent window caches on disk for splits: %s",
            [job["split_name"] for job in cache_build_jobs],
        )
        ensure_all_persistent_split_caches_on_disk(cache_build_jobs)
        prewarm_persistent_split_cache_files(cache_build_jobs)

    for payload in split_payloads:
        split_name = payload["split_name"]
        is_train = payload["is_train"]
        window_iterable = payload["window_iterable"]

        if payload["enable_cache"]:
            logging.getLogger("mmt.WindowData").info("Loading persistent window cache into RAM: %s", split_name)
            window_dataset = load_persistent_split_cache(
                persistent_cache=payload["persistent_cache"],
                split_name=split_name,
                lazy_native_stream=(
                    payload.get("native_sidecar_stream") if payload.get("lazy_native_eval") else None
                ),
            )
        else:
            # With caching disabled, index window identities and defer token materialization to item access.
            max_windows = (cfg_cache.get("max_windows") or {}).get(split_name)
            selection = cfg_cache.get("window_selection") if split_name == "val" else None
            # Build a map-style dataset so the sampler can use the same window-level
            # shuffle and distributed partitioning semantics as cached windows.
            window_dataset = OnDemandWindowDataset(
                window_iterable, embedding_transform, split=split_name,
                selection=selection, max_windows=max_windows,
                disruption_metadata=dict_task_metadata.get("disruption_prediction") if disruption_task else None,
                seed=int(cfg_mmt.seed), dtype=cfg_cache.get("dtype"),
            )

        # Collate function
        # Only training receives stochastic dropout probabilities from cfg_collate.
        if split_name == "train":
            collate_fn = make_collate_fn(
                signal_specs=signal_specs,
                base_cfg=cfg_collate,
                keep_output_native=keep_output_native,
            )
        else:
            # For val/test: no dropout, keep all signals.
            # For eval: may have forced drops from cfg_mmt.eval.drop.
            drop_cfg = {}
            if phase == "eval":
                cfg_drop = cfg_mmt.eval.get("drop", {}) or {}
                drop_cfg = {
                    "drop_inputs": cfg_drop.get("inputs", []),
                    "drop_actuators": cfg_drop.get("actuators", []),
                    "drop_outputs": cfg_drop.get("outputs", []),
                }

            collate_fn = make_collate_fn(
                signal_specs=signal_specs,
                keep_output_native=keep_output_native,
                **drop_cfg,
            )

        # DataLoader
        batch_size = int(cfg_loader["batch_size"])
        # By default YAML batch_size is global, not per-rank. Floor division also
        # handles nondivisible values (with a warning) and never selects zero.
        if is_distributed() and os.environ.get("GENTOKA_DDP_KEEP_PER_RANK_BATCH", "0") != "1":
            world_size = get_world_size()
            if batch_size % world_size != 0 and is_rank0():
                logging.getLogger("mmt.WindowData").warning(
                    "Global batch_size=%d is not divisible by world_size=%d; using per-rank batch_size=%d.",
                    batch_size,
                    world_size,
                    max(1, batch_size // world_size),
                )
            batch_size = max(1, batch_size // world_size)

        drop_last = bool(cfg_loader["drop_last"])
        # DDP indexed shards are rarely perfectly divisible by world_size * batch_size.
        # drop_last keeps every rank on the same train/val iteration count so epoch-end
        # collectives (e.g. reduce_sum_count) do not deadlock (strategy 2).
        if is_distributed() and phase in ("finetune", "pretrain"):
            if not drop_last and is_rank0():
                logging.getLogger("mmt.WindowData").warning(
                    "DDP %s split=%s: forcing loader.drop_last=True (config had false) "
                    "to align per-rank DataLoader lengths.",
                    phase,
                    split_name,
                )
            drop_last = True

        # A sampled validation set (or small smoke split) can contain
        # fewer examples than the nominal batch. For non-pre-sharded
        # datasets determine shard length before choosing the batch size.
        try:
            split_len = len(window_dataset)
        except TypeError:
            split_len = None
        if split_len is not None and is_distributed() and phase in ("pretrain", "finetune"):
            if not bool(getattr(window_dataset, "ddp_pre_sharded", False)):
                split_len //= get_world_size()
        if split_len is not None and drop_last:
            if split_len <= 0:
                raise ValueError(f"{split_name} has fewer windows than distributed ranks.")
            if split_len < batch_size:
                if is_rank0():
                    logging.getLogger("mmt.WindowData").warning(
                        "%s split=%s: capping per-rank batch_size %d -> %d",
                        phase, split_name, batch_size, split_len,
                    )
                batch_size = split_len

        loader_kwargs = dict(
            collate_fn=collate_fn, batch_size=batch_size,
            num_workers=int(os.environ.get("GENTOKA_LOADER_NUM_WORKERS", cfg_loader["num_workers"])),
            shuffle=is_train and cfg_loader["shuffle_train"],
            drop_last=drop_last, seed=cfg_mmt.seed,
        )
        # Select the correct loader for lazy identity-indexed windows versus materialized caches.
        if not payload["enable_cache"]:
            dataloader = make_on_demand_loader(
                window_dataset, exact=(phase == "eval"), **loader_kwargs
            )
        else:
            dataloader = initialize_mmt_dataloader(
                dataset=window_dataset, **loader_kwargs
            )

        result[split_name] = {
            "iterable": window_iterable,
            "dataset": window_dataset,
            "loader": dataloader,
        }

    return result
