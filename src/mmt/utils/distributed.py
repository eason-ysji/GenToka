"""
Small DDP helpers shared by diffusion training entrypoints.

All helpers degrade to rank 0/world size 1 when no multi-process group
is active. The entrypoint initializes the process group before wrapping
the model, while loaders/cache code use rank/world-size information for
sharding. Metric reduction combines sums with counts to support unequal
validation shard sizes.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def distributed_env_enabled() -> bool:
    """Return true when launched by torchrun with more than one process."""

    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def init_distributed(device: torch.device) -> None:
    """
    Initialize torch.distributed once when running under torchrun.

    The caller selects its local device; env:// reads torchrun rendezvous metadata. GENTOKA_DDP_TIMEOUT_SEC is expressed in seconds.
    """

    if not distributed_env_enabled() or dist.is_initialized():
        return
    # NCCL communicates directly between CUDA devices; Gloo supports the CPU path.
    backend = "nccl" if device.type == "cuda" else "gloo"
    timeout_sec = int(os.environ.get("GENTOKA_DDP_TIMEOUT_SEC", str(4 * 3600)))
    dist.init_process_group(
        backend=backend,
        init_method="env://",
        timeout=timedelta(seconds=max(60, timeout_sec)),
    )


def is_distributed() -> bool:
    """Test for an initialized process group with more than one participating rank."""
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def get_rank() -> int:
    """Return the current global distributed rank, or zero in single-process mode."""
    return dist.get_rank() if is_distributed() else 0


def get_world_size() -> int:
    """Return the active global process count, defaulting to one."""
    return dist.get_world_size() if is_distributed() else 1


def is_rank0() -> bool:
    """Identify the primary writer rank for shared logs and checkpoint files."""
    return get_rank() == 0


def barrier() -> None:
    """Synchronize all active ranks when distributed; single-process calls do nothing."""
    if is_distributed():
        if torch.cuda.is_available():
            # Synchronize on the local CUDA device to avoid an ambiguous default device.
            dist.barrier(device_ids=[torch.cuda.current_device()])
        else:
            dist.barrier()


def cleanup_distributed() -> None:
    """Destroy a live process group when entrypoint work has finished."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Access the underlying module for checkpoint block and registry APIs when wrapped in DistributedDataParallel."""
    return model.module if isinstance(model, DistributedDataParallel) else model


def wrap_ddp_if_needed(model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    """
    Wrap a model for DDP. Keeps single-process runs unchanged.

    Use the selected local accelerator device for DDP construction, with a CPU-compatible path; do not wrap in single-process runs.
    """

    if not is_distributed():
        return model
    if isinstance(model, DistributedDataParallel):
        return model
    # Signal-specific branches may leave parameters unused on an individual rank.
    find_unused = str(os.environ.get("GENTOKA_DDP_FIND_UNUSED", "1")).lower() not in {
        "0",
        "false",
        "no",
        "off",
    }
    kwargs: dict[str, Any] = {"find_unused_parameters": find_unused}
    if device.type == "cuda":
        index = device.index
        if index is None:
            index = torch.cuda.current_device()
        kwargs.update(device_ids=[index], output_device=index)
    return DistributedDataParallel(model, **kwargs)


def reduce_sum_count(loss_sum: float, count: int, device: torch.device) -> tuple[float, int]:
    """
    Reduce a local scalar sum/count pair across ranks.

    Return the global scalar total and global number of observations; callers divide after reduction.
    """

    # Reduce totals and counts separately instead of averaging rank means with unequal sample counts.
    tensor = torch.tensor([float(loss_sum), float(count)], device=device, dtype=torch.float64)
    if is_distributed():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor[0].item()), int(tensor[1].item())


def rank_prefixed_metadata(extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build metadata including current rank/world size and any caller-supplied additional fields."""
    out = {"rank": get_rank(), "world_size": get_world_size()}
    if extra:
        out.update(dict(extra))
    return out
