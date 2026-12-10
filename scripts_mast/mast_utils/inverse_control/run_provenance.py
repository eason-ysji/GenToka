"""
Self-contained data, split, codec, and builder provenance for inverse runs.

Record the complete encoded dataset construction authority separately from the task contract: exact
implementation files, resolved shot IDs, split files, exclusion/statistics metadata, effective
signal registry and representation assets. These records allow future evaluation and warm-start
checks to detect data changes even when task YAML is unchanged.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from mmt.utils.paths import REPO_ROOT


RUN_PROVENANCE_SCHEMA = "gentoka.inverse_control.run_provenance/v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _repo_path(path_like: Any) -> Path:
    path = Path(str(path_like))
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def _source_hashes() -> dict[str, str]:
    paths = (
        "scripts_mast/mast_utils/inverse_control/schema.py",
        "scripts_mast/mast_utils/inverse_control/selection.py",
        "scripts_mast/mast_utils/inverse_control/goal_variant.py",
        "scripts_mast/mast_utils/inverse_control/windowing.py",
        "scripts_mast/mast_utils/inverse_control/availability.py",
        "scripts_mast/mast_utils/inverse_control/dataset.py",
        "scripts_mast/mast_utils/inverse_control/metadata.py",
        "scripts_mast/mast_utils/inverse_control/supervised_adapter.py",
        "scripts_mast/mast_utils/inverse_control/cache_contract.py",
        "scripts_mast/mast_utils/inverse_control/schema_v2.py",
        "scripts_mast/mast_utils/inverse_control/semantic_window_v2.py",
        "scripts_mast/mast_utils/inverse_control/dataset_v2.py",
        "scripts_mast/mast_utils/inverse_control/metadata_v2.py",
        "scripts_mast/mast_utils/inverse_control/reference_adapter_v2.py",
        "scripts_mast/mast_utils/inverse_control/run_provenance.py",
        "scripts_mast/mast_utils/benchmark_imports.py",
        "scripts_mast/mast_utils/local_signal_registry.py",
        "scripts_mast/mast_utils/task5_data_protocol.py",
        "scripts_mast/mast_utils/local_zarr_shots.py",
        "scripts_mast/mast_utils/pipeline_ops.py",
        "scripts_mast/mast_utils/entry_helpers.py",
        "scripts_mast/run_finetune_diffusion.py",
    )
    benchmark_paths = (
        "third_party/tokamark/src/tokamark/tools/TokaMark_dataset.py",
        "third_party/tokamark/src/tokamark/tools/MAST_composite_transform.py",
        "third_party/tokamark/src/tokamark/tools/transforms/stdscale_transform.py",
    )
    # Record exact implementation and benchmark source bytes alongside data and adapter authorities.
    resolved = {name: REPO_ROOT / name for name in (*paths, *benchmark_paths)}
    missing = [name for name, path in resolved.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Inverse run provenance is missing builder sources: {missing!r}.")
    return {name: _sha256_file(path) for name, path in sorted(resolved.items())}


def _canonical_selection_policy(inverse_cfg: Mapping[str, Any]) -> str:
    raw = inverse_cfg["selection_policy"]
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("inverse_control.selection_policy must be a non-empty canonical policy name.")
    canonical = raw.strip()
    if canonical != raw:
        raise ValueError(
            "inverse_control.selection_policy is not canonical: "
            f"stored={raw!r}, canonical={canonical!r}."
        )

    normalized_contract = inverse_cfg.get("normalized_contract")
    if normalized_contract is not None:
        if not isinstance(normalized_contract, Mapping):
            raise TypeError("inverse_control.normalized_contract must be a mapping when provided.")
        if normalized_contract.get("schema") == "gentoka.inverse_control/v2":
            from .schema_v2 import load_normalized_contract_v2

            contract_v2 = load_normalized_contract_v2(normalized_contract)
            contract_v2.policy(canonical)
            resolved = str(inverse_cfg["resolved_policy"])
        else:
            from .schema import InverseTaskContract
            from .selection import resolve_selection_policy_name

            contract = InverseTaskContract.from_mapping(normalized_contract)
            resolved = resolve_selection_policy_name(
                contract=contract,
                resolved_policy_name=str(inverse_cfg["resolved_policy"]),
                selection_policy_name=canonical,
                mode="train",
            )
        if resolved != canonical:
            raise ValueError(
                "inverse_control.selection_policy is not canonical: "
                f"stored={canonical!r}, resolved={resolved!r}."
            )
    return canonical


def _resolved_splits(data_cfg: Mapping[str, Any], *, seed: int) -> dict[str, list[int]]:
    from mast_utils.local_zarr_shots import get_train_val_test_shot_lists

    train, test, val = get_train_val_test_shot_lists(data_cfg, experiment_seed=int(seed))
    return {
        "train": [int(item) for item in train],
        "val": [int(item) for item in val],
        "test": [int(item) for item in test],
    }


def _embedding_hashes(run_dir: Path) -> dict[str, str]:
    embeddings_dir = run_dir / "embeddings"
    if not embeddings_dir.is_dir():
        raise FileNotFoundError(f"Inverse run has no resolved embeddings directory: {embeddings_dir}")
    files = {
        str(path.relative_to(embeddings_dir)): _sha256_file(path)
        for path in sorted(embeddings_dir.rglob("*"))
        if path.is_file()
    }
    if not files:
        raise FileNotFoundError(f"Inverse run has no resolved codec artifacts: {embeddings_dir}")
    return files


def _signal_specs_payload(signal_specs: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for role in ("input", "actuator", "output"):
        for spec in sorted(signal_specs.specs_for_role(role), key=lambda item: int(item.signal_id)):
            out.append(
                {
                    "sid": int(spec.signal_id),
                    "role": role,
                    "name": str(spec.name),
                    "canonical_key": str(spec.canonical_key),
                    "modality": str(spec.modality),
                    "encoder_name": str(spec.encoder_name),
                    "native_shape": [int(item) for item in (spec.native_shape or ())],
                    "encoded_dim": int(spec.embedding_dim),
                }
            )
    return out


def _local_signal_registry_payload(
    signal_specs: Any,
    data_cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Pin local raw-signal and statistics authorities used by this run."""

    from mast_utils.local_signal_registry import (
        DEFAULT_REGISTRY_PATH,
        load_local_signal_registry,
    )

    registry = load_local_signal_registry()
    used_names = {
        str(spec.name)
        for role in ("input", "actuator", "output")
        for spec in signal_specs.specs_for_role(role)
    }
    metadata = registry.metadata()
    # When an override is active, record the effective signal statistics used by this run.
    effective_stats = None
    if data_cfg is not None and data_cfg.get("signal_stats_override_path") is not None:
        from mast_utils.task5_data_protocol import load_signal_stats_override

        effective_stats = load_signal_stats_override(
            _repo_path(data_cfg["signal_stats_override_path"])
        )
    used: dict[str, Any] = {}
    for registration in registry.registrations:
        name = registration.canonical_name
        if name not in used_names:
            continue
        item = metadata[name]
        effective_normalization = item.get("normalization_authority")
        if effective_stats is not None and name in effective_stats.signals:
            effective_normalization = {
                "artifact_id": effective_stats.artifact_id,
                "version": effective_stats.artifact_revision,
                "sha256": effective_stats.sha256,
            }
        used[name] = {
            "registration_sha256": registration.registry_sha256,
            "base_stats_authority": item.get("stats_authority"),
            "normalization_authority": effective_normalization,
            "accepted_component_ids": list(registration.accepted_component_ids),
        }
    if not used:
        return None
    return {
        "registry_path": str(Path(DEFAULT_REGISTRY_PATH).resolve()),
        "registry_sha256": _sha256_file(Path(DEFAULT_REGISTRY_PATH).resolve()),
        "used_signals": used,
    }


def _task_data_authorities(data_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Pin the optional split, exclusion and normalization files used by Task 5."""

    output: dict[str, Any] = {}
    plain = {
        "outlier_metadata": data_cfg.get("outlier_metadata_file"),
    }
    for name, raw in plain.items():
        if raw is None:
            continue
        path = _repo_path(raw)
        if not path.is_file():
            raise FileNotFoundError(f"Configured {name} authority is absent: {path}")
        output[name] = {"path": str(path), "sha256": _sha256_file(path)}

    overlay_raw = data_cfg.get("outlier_metadata_overlay_file")
    if overlay_raw is not None:
        from mast_utils.task5_data_protocol import load_task_outlier_overlay

        path = _repo_path(overlay_raw)
        overlay = load_task_outlier_overlay(path)
        output["outlier_overlay"] = {
            "path": str(path),
            "sha256": overlay.sha256,
            "artifact_id": overlay.artifact_id,
            "artifact_revision": overlay.artifact_revision,
            "base_manifest": overlay.base_manifest,
        }

    stats_raw = data_cfg.get("signal_stats_override_path")
    if stats_raw is not None:
        from mast_utils.task5_data_protocol import load_signal_stats_override

        path = _repo_path(stats_raw)
        stats = load_signal_stats_override(path)
        output["signal_stats_override"] = {
            "path": str(path),
            "sha256": stats.sha256,
            "artifact_id": stats.artifact_id,
            "artifact_revision": stats.artifact_revision,
            "cohort": stats.cohort,
            "signals": sorted(stats.signals),
        }

    frozen_raw = data_cfg.get("frozen_split_protocol")
    if frozen_raw is not None:
        if not isinstance(frozen_raw, Mapping):
            raise TypeError("data.frozen_split_protocol must be a mapping.")
        path_raw = frozen_raw.get("path")
        if path_raw is None:
            raise KeyError("data.frozen_split_protocol.path is required.")
        path = _repo_path(path_raw)
        if not path.is_file():
            raise FileNotFoundError(f"Frozen split protocol is absent: {path}")
        output["frozen_split_protocol"] = {
            "path": str(path),
            "sha256": _sha256_file(path),
        }
    return output


def build_inverse_run_provenance(
    *,
    cfg_mmt: Any,
    run_dir: Path,
    signal_specs: Any,
    stats_metadata_path: Path | None = None,
) -> dict[str, Any]:
    """
    Build a manifest sufficient to independently audit the encoded dataset contract.

    Combine resolved physical policy/selection, data split and preprocessing authorities with
    effective SignalSpecs and optional encoding artifacts. Persist hashes for actual local files
    and ordered shot membership rather than relying on mutable path names.
    """

    inverse_cfg = cfg_mmt.raw.get("inverse_control")
    if not isinstance(inverse_cfg, Mapping):
        raise TypeError("Inverse run provenance requires inverse_control config.")
    required = ("contract_sha256", "resolved_policy", "selection_policy", "adapter_contract")
    missing = [key for key in required if key not in inverse_cfg]
    if missing:
        raise KeyError(f"Inverse run provenance is missing contract fields: {missing!r}.")

    data_cfg = cfg_mmt.raw.get("data")
    if not isinstance(data_cfg, Mapping):
        raise TypeError("Inverse run provenance requires data config.")
    splits = _resolved_splits(data_cfg, seed=int(cfg_mmt.seed))
    split_cfg = data_cfg.get("local_zarr_split") or {}
    manifest_raw = split_cfg.get("split_manifest_path") or split_cfg.get("manifest_path")
    manifest_path = _repo_path(manifest_raw) if manifest_raw else None
    if manifest_path is not None and not manifest_path.is_file():
        raise FileNotFoundError(f"Configured split manifest is absent: {manifest_path}")

    if stats_metadata_path is None:
        from tokamark.tools.path import DEFAULT_SIGNALS_STATS_FILE

        stats_metadata_path = Path(DEFAULT_SIGNALS_STATS_FILE).resolve()
    if not stats_metadata_path.is_file():
        raise FileNotFoundError(f"Signal statistics metadata is absent: {stats_metadata_path}")

    codec_files = _embedding_hashes(run_dir)
    specs = _signal_specs_payload(signal_specs)
    selection_policy = _canonical_selection_policy(inverse_cfg)
    # Persist resolved identities rather than relying on mutable paths or configuration aliases alone.
    return {
        "schema": RUN_PROVENANCE_SCHEMA,
        "task": str(cfg_mmt.task),
        "run_id": str(cfg_mmt.run_id),
        "seed": int(cfg_mmt.seed),
        "inverse": {
            "resolved_policy": inverse_cfg["resolved_policy"],
            "selection_policy": selection_policy,
            "goal_variant": inverse_cfg.get("goal_variant", {"kind": "real"}),
            "contract_sha256": inverse_cfg["contract_sha256"],
            "adapter_contract": inverse_cfg["adapter_contract"],
        },
        "data": {
            "local_path": str(Path(str(data_cfg.get("local_path"))).resolve()),
            "split_manifest_path": None if manifest_path is None else str(manifest_path),
            "split_manifest_sha256": None if manifest_path is None else _sha256_file(manifest_path),
            "resolved_shot_ids": splits,
            "resolved_shot_ids_sha256": _json_hash(splits),
            "split_counts": {name: len(ids) for name, ids in splits.items()},
            "stats_metadata_path": str(stats_metadata_path),
            "stats_metadata_sha256": _sha256_file(stats_metadata_path),
            "task_data_authorities": _task_data_authorities(data_cfg),
        },
        "representation": {
            "embedding_files_sha256": codec_files,
            "embedding_files_sha256_digest": _json_hash(codec_files),
            "signal_specs": specs,
            "signal_specs_sha256": _json_hash(specs),
            "local_signal_registry": _local_signal_registry_payload(signal_specs, data_cfg),
        },
        "builder_source_sha256": _source_hashes(),
    }


def write_inverse_run_provenance(
    *,
    cfg_mmt: Any,
    run_dir: Path,
    signal_specs: Any,
    stats_metadata_path: Path | None = None,
) -> Path:
    payload = build_inverse_run_provenance(
        cfg_mmt=cfg_mmt,
        run_dir=run_dir,
        signal_specs=signal_specs,
        stats_metadata_path=stats_metadata_path,
    )
    path = run_dir / "inverse_run_provenance.json"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return path


def validate_inverse_finetune_source_split(*, cfg_mmt: Any) -> None:
    """
    Check a warm-start source uses the same frozen shot identities as Task 5.

    Resolve the warm-start source run's shot split and compare with the current one, including
    subset behavior. Refuse to claim the frozen split protocol if either shot membership or order
    has changed.
    """

    model_source = cfg_mmt.raw.get("model_source")
    if model_source is None:
        return
    if not isinstance(model_source, Mapping):
        raise TypeError("model_source must be a mapping when configured.")
    run_dir_raw = model_source.get("run_dir")
    run_id = str(model_source.get("run_id") or "").strip()
    if run_dir_raw is None or not run_id:
        raise ValueError("Task-5 warm-start source requires model_source.run_dir and run_id.")
    snapshot_path = Path(str(run_dir_raw)).resolve() / f"{run_id}.yaml"
    if not snapshot_path.is_file():
        raise FileNotFoundError(f"Warm-start source snapshot is absent: {snapshot_path}")
    snapshot = yaml.safe_load(snapshot_path.read_text(encoding="utf-8")) or {}
    source_data = snapshot.get("data") if isinstance(snapshot, Mapping) else None
    if not isinstance(source_data, Mapping):
        raise TypeError("Warm-start source snapshot lacks data config.")
    current_data = cfg_mmt.raw.get("data")
    if not isinstance(current_data, Mapping):
        raise TypeError("Task-5 fine-tuning lacks data config.")
    # Compare the resolved source and current splits, including any explicit subset protocol.
    source_splits = _resolved_splits(source_data, seed=int(snapshot.get("seed", cfg_mmt.seed)))
    current_splits = _resolved_splits(current_data, seed=int(cfg_mmt.seed))
    if bool(current_data.get("frozen_split_allow_subset", False)):
        for name in ("train", "val", "test"):
            if any(item not in set(source_splits[name]) for item in current_splits[name]):
                raise ValueError(
                    f"Derived Task-5 split {name!r} is not a subset of warm-start pretraining."
                )
    elif current_splits != source_splits:
        raise ValueError(
            "Task-5 frozen split does not exactly align with warm-start pretraining."
        )


def validate_inverse_eval_data_protocol(*, cfg_mmt: Any, source_run_dir: Path) -> None:
    """
    Require evaluation to replay the source fine-tune data authorities.

    Compare the current resolved data authorities against those frozen in the source inverse run
    before evaluation, ensuring that reusing its task definition also reuses the
    split/exclusion/statistics evidence.
    """

    source_path = source_run_dir / "inverse_run_provenance.json"
    if not source_path.is_file():
        raise FileNotFoundError(
            f"Inverse evaluation requires source data provenance: {source_path}"
        )
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if not isinstance(source, Mapping) or source.get("schema") != RUN_PROVENANCE_SCHEMA:
        raise ValueError(f"Unsupported source inverse run provenance: {source_path}")
    source_data = source.get("data")
    if not isinstance(source_data, Mapping):
        raise TypeError("Source inverse run provenance lacks data mapping.")
    current_cfg = cfg_mmt.raw.get("data")
    if not isinstance(current_cfg, Mapping):
        raise TypeError("Inverse evaluation requires data config.")

    current_authorities = _task_data_authorities(current_cfg)
    # Evaluation must retain the source's frozen data authorities as well as its task definition.
    source_authorities = source_data.get("task_data_authorities")
    if source_authorities != current_authorities:
        raise ValueError(
            "Evaluation Task-5 data authorities differ from source fine-tuning: "
            f"source={source_authorities!r}, current={current_authorities!r}."
        )

    current_splits = _resolved_splits(current_cfg, seed=int(cfg_mmt.seed))
    source_splits = source_data.get("resolved_shot_ids")
    if not isinstance(source_splits, Mapping):
        raise TypeError("Source inverse run provenance lacks resolved_shot_ids.")
    normalized_source = {
        name: [int(item) for item in source_splits.get(name, ())]
        for name in ("train", "val", "test")
    }
    if bool(current_cfg.get("frozen_split_allow_subset", False)):
        for name in ("train", "val", "test"):
            if any(item not in set(normalized_source[name]) for item in current_splits[name]):
                raise ValueError(
                    f"Derived evaluation split {name!r} is not a subset of source fine-tuning."
                )
    elif current_splits != normalized_source:
        raise ValueError(
            "Evaluation split does not exactly replay source fine-tuning provenance."
        )


__all__ = [
    "RUN_PROVENANCE_SCHEMA",
    "build_inverse_run_provenance",
    "validate_inverse_finetune_source_split",
    "validate_inverse_eval_data_protocol",
    "write_inverse_run_provenance",
]
