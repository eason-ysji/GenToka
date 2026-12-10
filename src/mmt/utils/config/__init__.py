"""
Configuration validation utilities for MMT.

This package provides configuration schema validation and utilities for ensuring experiment configurations are valid.

Key modules
-----------
- validator.py : configuration validation functions
- schema.py    : configuration schema definitions

Validate the merged experiment configuration before constructing the training or evaluation pipeline; ExperimentConfig provides its lightweight mapping view.
"""

# Entrypoints use the validator after assembling their phase configuration.
from .validator import validate_config


# ----------------------------------------------------------------------------------------------------------------------

__all__ = ["validate_config"]
