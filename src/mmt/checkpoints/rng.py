"""
Random number generator (RNG) state utilities.

This module provides helpers to capture and restore RNG states for Python, NumPy, and PyTorch (CPU and CUDA when
available), enabling reproducible checkpoint save, resume, and warm-start workflows.
"""

from __future__ import annotations

import hashlib
import random
import time
from collections.abc import Mapping
from typing import Any
import numpy as np

import torch


# ======================================================================================================================
# Random number generation (RNG)
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def capture_rng_state() -> dict[str, Any]:
    """
    Capture Python, NumPy, and Torch RNG states (incl. CUDA if available).

    Returns
    -------
    dict[str, Any]
        Dictionary with captured random states.

    The captured mapping contains independent Python, NumPy and torch CPU
    streams plus CUDA RNG state when present. The diffusion train loop needs
    all streams because collation dropout, shuffling and noise may draw
    from different libraries. For DDP, the API saves a distinct state for
    each rank under the same generation.
    """

    # Capture host RNG families as well as the per-device CUDA streams.
    state: dict[str, Any] = {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "time": time.time(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()

    return state


# ----------------------------------------------------------------------------------------------------------------------
def restore_rng_state(state: Mapping[str, Any], *, strict: bool = False) -> None:
    """
    Restore RNG states. With ``strict=True``, required/malformed state is a hard failure.

    Parameters
    ----------
    state : Mapping[str, Any]
        Mapping (dict) with states in ["py", "np", "torch_cpu", "torch_cuda"] to be restored.
    strict : bool
        Require all RNG families available in the current process and propagate any
        restore failure. Default False preserves the legacy best-effort behavior.

    Returns
    -------
    None

    Restoration changes the calling process's random streams, not the model
    weights. Strict resume requires the expected stream families and
    CUDA state when applicable. A malformed or missing stream is a failure
    in strict mode rather than silently reseeding the run.
    """

    if not isinstance(state, Mapping):
        if strict:
            raise TypeError(f"RNG checkpoint state must be a mapping, got {type(state).__name__}.")
        return

    # Strict resume checks the RNG families required by the current device configuration.
    required = ["py", "np", "torch_cpu"]
    if torch.cuda.is_available():
        required.append("torch_cuda")
    missing = [key for key in required if key not in state]
    if strict and missing:
        raise KeyError(f"RNG checkpoint state is missing required keys: {missing}.")

    try:
        if "py" in state:
            random.setstate(state["py"])
    except (TypeError, ValueError) as exc:
        if strict:
            raise RuntimeError("Failed to restore Python RNG state.") from exc

    try:
        if "np" in state:
            np.random.set_state(state["np"])
    except (TypeError, ValueError) as exc:
        if strict:
            raise RuntimeError("Failed to restore NumPy RNG state.") from exc

    try:
        if "torch_cpu" in state:
            torch.set_rng_state(state["torch_cpu"])
    except (RuntimeError, TypeError, ValueError) as exc:
        if strict:
            raise RuntimeError("Failed to restore Torch CPU RNG state.") from exc

    try:
        if "torch_cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["torch_cuda"])
    except (RuntimeError, TypeError, ValueError) as exc:
        if strict:
            raise RuntimeError("Failed to restore Torch CUDA RNG state.") from exc


def fork_rng_for_rank(*, checkpoint_bytes: bytes, rank: int) -> int:
    """
    Deterministically fork all RNG families for an explicitly allowed legacy DDP resume.

    The bytes of the legacy checkpoint and rank number define a deterministic
    rank-specific seed. This is only an explicitly allowed compatibility
    fallback: it does not reproduce the original per-rank trajectories.
    """

    rank = int(rank)
    if rank < 0:
        raise ValueError(f"rank must be >= 0, got {rank}.")
    # Include the rank in the digest so ranks do not all resume from the same legacy RNG stream.
    digest = hashlib.sha256()
    digest.update(checkpoint_bytes)
    digest.update(b"gentoka-legacy-ddp-rng-fork-v1")
    digest.update(rank.to_bytes(8, byteorder="little", signed=False))
    seed = int.from_bytes(digest.digest()[:8], byteorder="little", signed=False) % (2**63 - 1)
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed
