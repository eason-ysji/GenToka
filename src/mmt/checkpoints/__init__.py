"""
Checkpointing utilities for MMT.

This package provides public APIs for saving, loading, resuming, and warm-starting model checkpoints.

Key modules
-----------
- api.py        : high-level checkpoint save/load/resume operations
- warmstart.py  : warm-start utilities for loading partial checkpoints
- blocks.py     : internal checkpoint block management
- io.py         : low-level checkpoint I/O operations
- rng.py        : RNG state management for reproducibility

Training uses save_latest/resume_from_latest for same-run continuation; evaluation uses model snapshot loading and task transfer uses warm-start.
"""

# The high-level API owns checkpoint selection and resume, while warm-start plans partial parameter reuse.
from .api import (
    resolve_checkpoint_every_epochs,
    save_best,
    save_epoch_checkpoint,
    save_latest,
    save_rank_rng_state,
    validate_latest_state_manifest,
    resume_from_latest,
    load_best_weights,
    load_checkpoint_weights,
)

from .warmstart import (
    TokenEncoderTransferManifest,
    TokenEncoderTransferPlan,
    load_parts_from_run_dir,
    plan_token_encoder_transfer,
)


# ----------------------------------------------------------------------------------------------------------------------

__all__ = [
    "resolve_checkpoint_every_epochs",
    "save_best",
    "save_epoch_checkpoint",
    "save_latest",
    "save_rank_rng_state",
    "validate_latest_state_manifest",
    "resume_from_latest",
    "load_best_weights",
    "load_checkpoint_weights",
    "TokenEncoderTransferManifest",
    "TokenEncoderTransferPlan",
    "load_parts_from_run_dir",
    "plan_token_encoder_transfer",
]
