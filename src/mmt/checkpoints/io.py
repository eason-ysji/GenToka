"""
Low-level checkpoint I/O utilities.

This module provides atomic save/load helpers used by the checkpointing system to safely write and read model state,
metadata, and auxiliary files. It contains no model-specific logic and is shared across checkpoint workflows (save,
resume, warm-start).

The higher-level API uses these helpers to replace individual artifacts
without exposing a partially written file. Atomic save is a per-file
property; latest's final metadata manifest provides generation integrity
across the separately saved model and training components.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping, Callable
from typing import Any, Optional, IO

import torch


# ======================================================================================================================
# Low-level atomic save/load
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def atomic_save(obj: Mapping[str, Any], path: str) -> None:
    """
    Save input state object (mapping/dict) at target path.

    Parameters
    ----------
    obj : Any
        Input state object (mapping/dict) to be saved ar target path `path`.
    path : str
        Target path to save input object `obj`.

    Returns
    -------
    None

    """

    os.makedirs(name=os.path.dirname(path), exist_ok=True)
    final_ext = os.path.splitext(path)[1] or ".pt"

    # Write temporary files next to the destination so the final rename stays on the same filesystem.
    with tempfile.NamedTemporaryFile(
        suffix=final_ext + ".tmp",
        dir=os.path.dirname(path),
        delete=False,
    ) as f:
        tmp = f.name
        torch.save(obj, tmp)

    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------------------------------
def atomic_json_save(obj: Mapping[str, Any], path: str) -> None:
    """
    Save input object (mapping/dict) at target path in ".json.tmp" format.

    Parameters
    ----------
    obj : Mapping[str, Any]
        Input object (mapping/dict) to be saved ar target path `path`.
    path : str
        Target path to save input object `obj`.

    Returns
    -------
    None

    """

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json.tmp", dir=os.path.dirname(path), delete=False) as f:
        tmp = f.name
        json.dump(obj, f)
    # Publish metadata only after serialization has completed.
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------------------------------
def torch_load(
    path: str | os.PathLike[str] | IO[bytes],
    map_location: Callable | torch.device | str | dict[str, str] | None = "cpu",
) -> Any:
    """
    Load an object (saved with "torch.save") from target path. Proxy for "torch.load(...)".

    Parameters
    ----------
    path : str | os.PathLike[str] | IO[bytes]
        Target path of the torch object to be loaded.
    map_location : Callable | torch.device | str | dict[str, str] | None
        Same as `map_location` parameter of `torch.load()`.
        Optional. Default: "cpu".

    Returns
    -------
    Any
        Loaded object.

    Use the tensor-state loading path for model blocks from trusted run
    artifacts. map_location selects the destination device independently
    of the device on which the parameters were originally saved.
    """

    return torch.load(f=path, map_location=map_location)


# ----------------------------------------------------------------------------------------------------------------------
def torch_load_full(
    path: str | os.PathLike[str] | IO[bytes],
    map_location: Callable | torch.device | str | dict[str, str] | None = "cpu",
) -> Any:
    """
    Load an object (saved with "torch.save") from target path. Proxy for "torch.load(...)" with `weights_only=False`.
    If

    Parameters
    ----------
    path : str | os.PathLike[str] | IO[bytes]
        Target path of the torch object to be loaded.
    map_location : Callable | torch.device | str | dict[str, str] | None
        Same as `map_location` parameter of `torch.load()`.
        Optional. Default: "cpu".

    Returns
    -------
    Any
        Loaded object.

    Used for trusted training state that may include Python/NumPy RNG
    objects not covered by the weights-only loader. Unlike a model-state
    read, full deserialization is not restricted to tensor mappings.
    """

    # Optimizer and RNG payloads can contain non-tensor Python objects, unlike model weight dictionaries.
    return torch.load(f=path, map_location=map_location, weights_only=False)


# ----------------------------------------------------------------------------------------------------------------------
def resolve_checkpoint_dir(run_dir: str, *, prefer: str = "latest") -> Optional[str]:
    """Resolve exactly the requested checkpoint in a run."""
    selection = str(prefer).strip().lower()
    if selection not in {"best", "latest"}:
        raise ValueError(f"Expected 'latest' or 'best', got {prefer!r}.")
    path = os.path.join(run_dir, "checkpoints", selection)
    return path if os.path.isdir(path) else None
