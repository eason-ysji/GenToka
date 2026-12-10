"""
YAML loading and deep-merge utilities for experiment config assembly.

This module provides the core config merging logic used to assemble experiment configurations from multiple YAML files.
It handles:
- Path resolution (relative to repo root or absolute)
- YAML file loading with safe defaults
- Deep dictionary merging with special handling for train.stages lists
- Convention-based config file discovery and loading

The merge strategy preserves nested structure while allowing overrides at any level, with special logic for merging
training stage lists by stage name.
"""

from __future__ import annotations

import copy
import yaml
from collections.abc import Mapping
from typing import Any, Literal
from pathlib import Path

from mmt.utils.paths import REPO_ROOT



# ----------------------------------------------------------------------------------------------------------------------
def resolve_from_repo_root(rel_or_abs: str) -> Path:
    """
    Resolve a path relative to repo root unless already absolute.

    Parameters
    ----------
    rel_or_abs : str
        Input path to be resolved.

    Returns
    -------
    Path
        Resolved path.

    """

    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


# ----------------------------------------------------------------------------------------------------------------------
def load_yaml(path: Path) -> dict[str, Any]:
    """
    Load a YAML file as dict. Empty files result in {}.

    Parameters
    ----------
    path : Path
        Path to target YAML file to be loaded as dictionary.

    Returns
    -------
    dict[str, Any]
        Dictionary with contents loaded from target YAML file.

    """

    with path.open(mode="r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ----------------------------------------------------------------------------------------------------------------------
def merge_stage_lists(base: list[Any], override: list[Any]) -> list[Any]:
    """
    Merge `train.stages` lists by stage name for partial overrides.

    Preserve the base stage order, merge matching stages field by field, and
    append new stages in override order. Unnamed lists are replaced in full.

    Parameters
    ----------
    base : list[Any]
        Base list.
    override : list[Any]
        Override list.

    Returns
    -------
    list[Any]
        Resulting merged list.

    When both lists contain named stage dictionaries, merge matching names
    recursively and retain the original schedule order, appending new stage
    names afterward. This enables a task to specialize one optimizer stage
    without restating the full training plan. Unnamed/other lists use replacement
    semantics instead of positional matching.
    """

    # Only named stages support partial list overrides; other lists retain replacement semantics.
    if not (
        all(isinstance(x, dict) and "name" in x for x in base)
        and all(isinstance(x, dict) and "name" in x for x in override)
    ):
        return copy.deepcopy(override)

    override_map: dict[str, dict[str, Any]] = {}
    override_order: list[str] = []
    for stage in override:
        name = str(stage.get("name"))
        override_map[name] = stage
        override_order.append(name)

    base_names: set[str] = set()
    merged_list: list[Any] = []
    # Keep base order because the trainer executes these stages sequentially.
    for stage in base:
        name = str(stage.get("name"))
        base_names.add(name)
        if name in override_map:
            merged_list.append(deep_merge(base=stage, override=override_map[name]))
        else:
            merged_list.append(copy.deepcopy(stage))

    for name in override_order:
        if name not in base_names:
            merged_list.append(copy.deepcopy(override_map[name]))

    return merged_list


# ----------------------------------------------------------------------------------------------------------------------
def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """
    Deep-merge nested mappings; override wins at each level.

    Parameters
    ----------
    base : Mapping[str, Any]
        Base mapping
    override : Mapping[str, Any]
        Override mapping.

    Returns
    -------
    dict[str, Any]
        Resulting deep-merged mapping.

    Return a new recursive configuration mapping: nested dictionaries merge,
    matching named stage lists receive schedule-aware treatment, and
    ordinary scalar/list overrides replace the earlier value. Earlier
    layers remain usable as defaults for other phases.
    """

    out = dict(copy.deepcopy(base))  # -> The dict() wrapping is to set the return type as dict.
    # Ordinary nested mappings merge recursively, while stage schedules merge by stage name.
    for key, val in override.items():
        if (key in out and isinstance(out[key], dict)) and isinstance(val, dict):
            out[key] = deep_merge(base=out[key], override=val)
        elif key in out and key == "stages" and isinstance(out[key], list) and isinstance(val, list):
            out[key] = merge_stage_lists(base=out[key], override=val)
        else:
            out[key] = copy.deepcopy(val)

    return out


# ----------------------------------------------------------------------------------------------------------------------
def load_and_merge_base_configs(
    *,
    task: str,
    phase: Literal["pretrain", "finetune", "eval"],
    embeddings_profile: str,
    configs_root_path: Path,
    tasks_overrides_dir: Path,
) -> dict[str, Any]:
    """
    Load and merge common/task configs using the standard hierarchy.

    Parameters
    ----------
    task : str
        Task identifier.
    phase : Literal["pretrain", "finetune", "eval"]
        Phase name, either "pretrain", "finetune", or "eval".
    embeddings_profile : str
        Path to YAML file with embeddings profile.
    configs_root_path : Path
        Path to the root directory for configuration files.
    tasks_overrides_dir : Path
        Path to the task overrides directory.

    Returns
    -------
    dict[str, Any]
        Resulting merged mapping from loaded common/task configs mappings.

    Raises
    ------
    FileNotFoundError
        If required config file is not found.
        If required task-level embedding overrides for profile is missing.

    Read common/embeddings.yaml then common/<phase>.yaml, followed by
    optional tasks_overrides/<task>/<phase>_overrides.yaml. Training selects
    the embedding profile from the task directory first, otherwise the
    common profile directory; a missing requested profile is fatal.
    Evaluation omits profile resolution because the source snapshot is
    the embedding authority. Later CLI and phase-specific inheritance
    are the caller's responsibility.
    """

    common_dir = configs_root_path / "common"

    embeddings_path = common_dir / "embeddings.yaml"
    phase_common_path = common_dir / f"{phase}.yaml"
    for path in [embeddings_path, phase_common_path]:
        if not path.is_file():
            raise FileNotFoundError(f"Required config file not found at path {path}.")

    merged: dict[str, Any] = {}
    # Load shared codec defaults before phase defaults so the latter can specialize them.
    merged = deep_merge(base=merged, override=load_yaml(path=embeddings_path))
    merged = deep_merge(base=merged, override=load_yaml(path=phase_common_path))

    # Task-level overrides are optional and specialize an otherwise complete common recipe.
    phase_overrides_path = tasks_overrides_dir / f"{phase}_overrides.yaml"
    if phase_overrides_path.is_file():
        # Task-specific settings refine the common phase recipe rather than
        # requiring a complete duplicate configuration.
        merged = deep_merge(base=merged, override=load_yaml(path=phase_overrides_path))

    # Evaluation reconstructs embeddings from the training snapshot rather
    # than from a profile whose defaults may have changed since training.
    if phase in ["pretrain", "finetune"]:
        task_embeddings_overrides_path = tasks_overrides_dir / "embeddings_overrides" / f"{embeddings_profile}.yaml"
        common_embeddings_profile_path = common_dir / "embedding_profiles" / f"{embeddings_profile}.yaml"

        if task_embeddings_overrides_path.is_file():
            embeddings_overrides_path = task_embeddings_overrides_path
        elif common_embeddings_profile_path.is_file():
            embeddings_overrides_path = common_embeddings_profile_path
        else:
            raise FileNotFoundError(
                f"Missing embedding profile={embeddings_profile!r} for task={task!r}.\n"
                "Expected one of:\n"
                f"  {task_embeddings_overrides_path}\n"
                f"  {common_embeddings_profile_path}"
            )

        merged = deep_merge(base=merged, override=load_yaml(path=embeddings_overrides_path))

    return merged
