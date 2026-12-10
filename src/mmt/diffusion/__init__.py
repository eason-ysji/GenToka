"""
Diffusion utilities for GenToka.

DiffusionSchedule defines the forward marginal and objective; sample_output_embeddings repeatedly invokes the conditional denoiser to produce codec vectors.
"""

# Expose the forward noise process, reverse sampler, and training loop through one import surface.
from .schedule import DiffusionSchedule
from .sampling import sample_output_embeddings
from .training import train_diffusion

__all__ = ["DiffusionSchedule", "sample_output_embeddings", "train_diffusion"]
