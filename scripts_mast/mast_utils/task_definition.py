"""
Benchmark/local task definition resolution (scripts_mast).

This module resolves the *benchmark-style task definition* (signals, segmenter, etc.) by task name:

1) Prefer benchmark by name via the benchmark API:
      benchmark_get_task_config(task_key)

2) If the benchmark does not know that task (KeyError), load a local definition via an explicit registry map:
      LOCAL_TASK_DEFS_MAP[task_key] -> YAML path under scripts_mast/configs/

The returned dict must contain:
- task_name: str   (declared by the task definition, not inferred from folder name)

Versioned local definitions are opt-in.  Unversioned resolution preserves the
legacy registry behavior so a new revision cannot silently invalidate a
historical run.
"""

from __future__ import annotations

import yaml
from pathlib import Path
from typing import Any

from mmt.utils.paths import REPO_ROOT

from .benchmark_imports import benchmark_get_task_config


# ----------------------------------------------------------------------------------------------------------------------
# Map: local task key -> YAML path relative to configs_root
# Keep this explicit (symmetric to the benchmark's own tasks_configs_map).

LOCAL_TASK_DEFS_MAP: dict[str, str] = {
    "pretrain_inputs_actuators_to_inputs_outputs": "local_tasks_def/pretrain_inputs_actuators_to_inputs_outputs.yaml",
}

# Only the exact revisions used for the released paper experiments are included.
LOCAL_TASK_REVISIONS_MAP: dict[str, dict[str, str]] = {
    "task_5-1": {"0.5.0": "local_tasks_def/task_5-1/0.5.0.yaml"},
    "task_5-2": {"0.4.0": "local_tasks_def/task_5-2/0.4.0.yaml"},
    "task_5-3": {"0.2.0": "local_tasks_def/task_5-3/0.2.0.yaml"},
    "task_6-1": {"0.2.0": "local_tasks_def/task_6-1/0.2.0.yaml"},
    "task_6-2": {"0.2.0": "local_tasks_def/task_6-2/0.2.0.yaml"},
    "task_6-3": {"0.2.0": "local_tasks_def/task_6-3/0.2.0.yaml"},
}


def _split_task_reference(task_key: str) -> tuple[str, str | None]:
    """Split optional ``task_id@revision`` syntax without changing task identity."""

    if "@" not in task_key:
        return task_key, None
    # Parse from the right so a versioned reference selects an explicit local revision.
    task_id, revision = task_key.rsplit("@", maxsplit=1)
    task_id = task_id.strip()
    revision = revision.strip()
    if not task_id or not revision:
        raise ValueError(f"Malformed versioned task reference {task_key!r}; expected '<task_id>@<revision>'.")
    return task_id, revision


def available_task_revisions(task_key: str) -> tuple[str, ...]:
    """Return explicitly registered local revisions for ``task_key``."""

    task_id, embedded_revision = _split_task_reference(task_key.strip())
    revisions = LOCAL_TASK_REVISIONS_MAP.get(task_id, {})
    if embedded_revision is not None:
        return (embedded_revision,) if embedded_revision in revisions else ()
    return tuple(sorted(revisions))


# ----------------------------------------------------------------------------------------------------------------------
def _resolve_configs_root(configs_root: str | Path) -> Path:
    """
    Resolve path to the root directory for configuration files.

    Parameters
    ----------
    configs_root : str | Path
        Path to the root directory for configuration files.

    Returns
    -------
    Path
        Resolved `configs_root`.

    """

    p = Path(configs_root)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


# ----------------------------------------------------------------------------------------------------------------------
def _load_yaml(path: Path) -> dict[str, Any]:
    """
    Load data in YAML file as dictionary.

    Parameters
    ----------
    path : Path
        Path to target YAML file.

    Returns
    -------
    dict[str, Any]
        Loaded data in target YAML file as dictionary.

    Raises
    ------
    TypeError
        If loading of target `path` does not result in a dictionary.

    """

    with path.open(mode="r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Task definition YAML must be a mapping (dict), got {type(data).__name__} at {path}.")
    return data


def _declared_inverse_revision(inverse: dict[str, Any]) -> str:
    """
    Return the revision declared by either the frozen v1 or authoring-v2 shape.

    The legacy layout uses inverse_control.revision; v2 may declare revision
    under inverse_control.task. If both locations are present they must agree
    rather than creating ambiguous task identity.
    """

    # Check old and new schema locations for consistent task identity.
    legacy_revision = str(inverse.get("revision") or "").strip()
    task_identity = inverse.get("task")
    nested_revision = ""
    if isinstance(task_identity, dict):
        nested_revision = str(task_identity.get("revision") or "").strip()
    if legacy_revision and nested_revision and legacy_revision != nested_revision:
        raise ValueError(
            "Inverse task definition declares conflicting revisions: "
            f"inverse_control.revision={legacy_revision!r}, "
            f"inverse_control.task.revision={nested_revision!r}."
        )
    return nested_revision or legacy_revision


def _declared_versioned_revision(task_def: dict[str, Any], *, task_key: str) -> str:
    """Return the semantic revision for a supported versioned local task."""

    task_type = str(task_def.get("task_type") or "").strip()
    if task_type == "inverse_control" or isinstance(task_def.get("inverse_control"), dict):
        inverse = task_def.get("inverse_control")
        if not isinstance(inverse, dict):
            raise ValueError(f"Versioned inverse task {task_key!r} is missing inverse_control.")
        return _declared_inverse_revision(inverse)
    if task_type == "disruption_prediction":
        disruption = task_def.get("disruption_prediction")
        if not isinstance(disruption, dict):
            raise ValueError(
                f"Versioned disruption-prediction task {task_key!r} is missing disruption_prediction."
            )
        identity = disruption.get("task")
        if not isinstance(identity, dict):
            raise ValueError(
                f"Versioned disruption-prediction task {task_key!r} is missing disruption_prediction.task."
            )
        declared_id = str(identity.get("id") or "").strip()
        if declared_id != task_key:
            raise ValueError(
                f"Versioned disruption-prediction task identity mismatch: {declared_id!r} != {task_key!r}."
            )
        return str(identity.get("revision") or "").strip()
    raise ValueError(
        f"Versioned local task {task_key!r} has unsupported task_type={task_type!r}."
    )


# ----------------------------------------------------------------------------------------------------------------------
def load_task_definition(
    task_key: str,
    *,
    revision: str | None = None,
    configs_root: str | Path = "scripts_mast/configs",
    local_map: dict[str, str] | None = None,
    local_revisions_map: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """
    Load the benchmark-style task definition for a given task key.

    Parameters
    ----------
    task_key : str
        Task key.
    revision : str | None
        Explicit local task revision.  ``task_key@revision`` is accepted as a
        convenience, but the loaded definition retains the unversioned
        ``task_name`` identity.  Versioned resolution never falls back to an
        unversioned or benchmark definition.  Optional. Default: None.
    configs_root : str | Path
        Path to the root directory for configuration files, only used within the local fallback pipeline (i.e., when
        configuration cannot be obtained from TokaMark). It is locally resolved in case it is not an absolute path.
        Optional. Default: "scripts_mast/configs".
    local_map : dict[str, str] | None
        Local mapping, used if configuration mapping cannot be obtained from TokaMark.
        Optional. Default: None.
    local_revisions_map : dict[str, dict[str, str]] | None
        Explicit version registry used by tests or local extensions. Optional.

    Returns
    -------
    dict[str, Any]
        Dictionary with task definition.

    Raises
    ------
    KeyError
        If `task_key` cannot be found in the loaded configuration mapping.
        If loaded task definition for `task_key` does not include the required key 'task_name'.
    FileNotFoundError
        If path for task definition configuration is not found within the local fallback pipeline (i.e., when
        configuration cannot be obtained from TokaMark).

    A task name identifies the benchmark-facing task; an optional @revision
    or separate revision selects a frozen local definition, not a separate task
    name. Resolve relative configs_root beneath the repository root. Explicit
    versioned references consult the local revision map; verify the loaded
    task_name and schema-declared revision before returning its dictionary.
    This dictionary is consumed by metadata compilers; signal lists alone
    are not sufficient to recover inverse/disruption supervision semantics.
    """

    if not isinstance(task_key, str) or not task_key.strip():
        raise ValueError("`task_key` must be a non-empty string")

    # An embedded revision and an explicit argument must identify the same task definition.
    base_task_key, embedded_revision = _split_task_reference(task_key.strip())
    requested_revision = None if revision is None else str(revision).strip()
    if requested_revision == "":
        raise ValueError("`revision` must be a non-empty string when provided.")
    if embedded_revision is not None and requested_revision is not None and embedded_revision != requested_revision:
        raise ValueError(
            f"Conflicting task revisions: task_key requests {embedded_revision!r}, "
            f"revision requests {requested_revision!r}."
        )
    requested_revision = embedded_revision or requested_revision

    # Versioned experiments use the released local revision map rather than a mutable upstream default.
    if requested_revision is not None:
        versions = local_revisions_map if local_revisions_map is not None else LOCAL_TASK_REVISIONS_MAP
        by_revision = versions.get(base_task_key)
        if by_revision is None or requested_revision not in by_revision:
            known = ", ".join(sorted((by_revision or {}).keys())) or "<none>"
            raise KeyError(
                f"Unknown revision {requested_revision!r} for local task {base_task_key!r}. "
                f"Known revisions: {known}"
            )
        root = _resolve_configs_root(configs_root=configs_root)
        rel = by_revision[requested_revision]
        path = (root / rel).resolve()
        if not path.is_file():
            raise FileNotFoundError(
                "Versioned local task definition file not found.\n"
                f"  task_key:  {base_task_key}\n"
                f"  revision:  {requested_revision}\n"
                f"  mapped_to: {rel}\n"
                f"  resolved:  {path}\n"
            )
        task_def = _load_yaml(path=path)
    else:
        # 1) Benchmark task definition
        try:
            task_def = benchmark_get_task_config(task_name=base_task_key)

            if not isinstance(task_def, dict):  # Guard against unexpected benchmark API changes.
                raise TypeError(  # noqa - Ignore unreachable code warning
                    f"`benchmark_get_task_config('{base_task_key}')` returned "
                    f"{type(task_def).__name__}, expected dict."
                )

        except KeyError:
            # 2) Local fallback
            mp = local_map if (local_map is not None) else LOCAL_TASK_DEFS_MAP
            rel = mp.get(base_task_key)
            if rel is None:
                known = ", ".join(sorted(mp.keys())) or "<none>"
                raise KeyError(
                    f"Unknown task {base_task_key!r}. Not found in benchmark and not registered locally. "
                    f"Known local tasks: {known}"
                )
            root = _resolve_configs_root(configs_root=configs_root)
            path = (root / rel).resolve()
            if not path.is_file():
                raise FileNotFoundError(
                    "Local task definition file not found.\n"
                    f"  task_key:  {base_task_key}\n"
                    f"  mapped_to: {rel}\n"
                    f"  resolved:  {path}\n"
                )
            task_def = _load_yaml(path=path)

    # Validate the loaded task identity before handing it to metadata construction.
    task_name = task_def.get("task_name")
    if (not isinstance(task_name, str)) or (not task_name.strip()):
        raise KeyError(
            f"Loaded task definition for {base_task_key!r} is missing required key 'task_name'. "
            "Add `task_name: <name>` to the benchmark/local task definition YAML file."
        )

    if requested_revision is not None:
        if task_name.strip() != base_task_key:
            raise ValueError(
                f"Versioned task definition identity mismatch: requested task {base_task_key!r}, "
                f"YAML declares {task_name!r}."
            )
        declared_revision = _declared_versioned_revision(task_def, task_key=base_task_key)
        if declared_revision != requested_revision:
            raise ValueError(
                f"Versioned task definition revision mismatch: requested {requested_revision!r}, "
                f"YAML declares {declared_revision!r}."
            )

    return task_def
