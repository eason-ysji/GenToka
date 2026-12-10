"""
GenToka core library (Python package: mmt).

This package provides the dataset-agnostic core functionality for training and evaluating the conditional diffusion transformer.

Key subpackages
---------------
- data/        : datasets, transforms, embeddings, and data loading utilities
- models/      : transformer architecture and modality-specific components
- diffusion/   : diffusion training, schedule, normalization, and sampling
- train/       : optimization and shared training utilities
- eval/        : evaluation and inference utilities
- checkpoints/ : checkpoint saving, loading, and warm-start functionality
- utils/       : logging, seeding, AMP utilities, and configuration validation

The model is exposed through mmt.models; mmt.diffusion supplies schedule, training and sampling, while mmt.data constructs the packed context batches.
"""
# Concrete training and evaluation entrypoints live outside this package; subpackages share the core implementation.
