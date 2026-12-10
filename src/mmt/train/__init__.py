"""
Shared optimization and training utilities for GenToka.

The staged diffusion loop uses scheduler for block-specific optimizers and loop_utils for batch transfer and timing.
"""
# Shared batching and optimizer helpers are used by the diffusion training loop.
