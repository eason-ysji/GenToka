"""
General utilities for MMT.

This package provides common utilities for logging, seeding, AMP operations, and configuration validation.

Key modules
-----------
- seed.py      : random seed management for reproducibility
- logger.py    : logging setup and configuration
- amp_utils.py : automatic mixed precision utilities
- config/      : configuration validation and schema utilities

Run entrypoints use seed, distributed, logging and AMP helpers before invoking the data/model pipelines.
"""

# Keep the runtime helpers available to both training and evaluation entrypoints.
from .seed import set_seed
from .logger import setup_logging
from .amp_utils import sdpa_math_only_ctx
from .config import validate_config
from .distributed import (
    barrier,
    cleanup_distributed,
    distributed_env_enabled,
    get_rank,
    get_world_size,
    init_distributed,
    is_distributed,
    is_rank0,
    unwrap_model,
    wrap_ddp_if_needed,
)


# ----------------------------------------------------------------------------------------------------------------------

__all__ = [
    "set_seed",
    "setup_logging",
    "sdpa_math_only_ctx",
    "validate_config",
    "barrier",
    "cleanup_distributed",
    "distributed_env_enabled",
    "get_rank",
    "get_world_size",
    "init_distributed",
    "is_distributed",
    "is_rank0",
    "unwrap_model",
    "wrap_ddp_if_needed",
]
