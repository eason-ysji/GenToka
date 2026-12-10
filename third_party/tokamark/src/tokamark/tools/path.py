"""Resolve resources for benchmark windows and metric normalization.

TASKS_CONFIGS_DIR contains the per-task role and timing definitions.
DEFAULT_SIGNALS_STATS_FILE supplies the per-signal statistics and
DEFAULT_TOKAMARK_DATA_SPLITS_FILE supplies discharge membership. These
resources ship with the Python package. Raw shot stores have their own root.

Docstring reference: https://numpydoc.readthedocs.io/en/latest/format.html
Python style reference: https://google.github.io/styleguide/pyguide.html
"""

import os
from pathlib import Path


# ======================================================================================================================
# Default directories

PROJECT_ROOT_DIR = Path(__file__).parent.parent.parent.parent  # Dynamically find the repo root (no hardcoding!)
PACKAGE_ROOT_DIR = Path(__file__).parent.parent  # Dynamically find the repo root (no hardcoding!)

# Resolve task definitions and signal statistics from the installed TokaMark package.
TASKS_CONFIGS_DIR = os.path.join(PACKAGE_ROOT_DIR, "tasks_configs")
PACKAGE_METADATA_DIR = os.path.join(PACKAGE_ROOT_DIR, "metadata")
DEFAULT_SIGNALS_STATS_FILE = os.path.join(PACKAGE_METADATA_DIR, "dict_signals_stats.yaml")

DEFAULT_TOKAMARK_DATA_SPLITS_FILE = os.path.join(PACKAGE_METADATA_DIR, "TokaMark_data_splits.csv")


# ======================================================================================================================
if __name__ == "__main__":
    # One can print to verify when developing

    print()
    print("Repo root dir:", PROJECT_ROOT_DIR)
    print("Package root dir:", PACKAGE_ROOT_DIR)
    print("Tasks configs dir:", TASKS_CONFIGS_DIR)
    print("Metadata dir:", PACKAGE_METADATA_DIR)
