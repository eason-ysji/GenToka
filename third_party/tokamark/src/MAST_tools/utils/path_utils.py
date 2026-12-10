"""Resolve the metadata files used when constructing a MAST shot reader.

The availability table describes which diagnostics exist in a discharge.
The outlier map supplies exclusions for specific shot/signal pairs. Both
are package resources located relative to this file and can be resolved
independently of the working directory or the raw Zarr data root.

Docstring reference: https://numpydoc.readthedocs.io/en/latest/format.html
Python style reference: https://google.github.io/styleguide/pyguide.html
"""

import os
from pathlib import Path

# ======================================================================================================================
# Default directories

PROJECT_ROOT_DIR = Path(__file__).parent.parent.parent.parent  # Dynamically find the repo root (no hardcoding!)
PACKAGE_ROOT_DIR = Path(__file__).parent.parent  # Dynamically find the repo root (no hardcoding!)

# Shot availability and outlier rules are package resources shared by the storage and signal readers.
PACKAGE_METADATA_DIR = os.path.join(PACKAGE_ROOT_DIR, "metadata")

# ======================================================================================================================
# Default file paths

DEFAULT_SIGNAL_AVAILABILITY_FILE = os.path.join(PACKAGE_METADATA_DIR, "signal_availability.csv")
DEFAULT_SOURCES_WITH_SIGNALS_FILE = os.path.join(PACKAGE_METADATA_DIR, "dict_sources_with_signals.yaml")
DEFAULT_OUTLIER_METADATA_FILE = os.path.join(PACKAGE_METADATA_DIR, "dict_outlier_metadata.yaml")


# ======================================================================================================================
if __name__ == "__main__":
    # One can print to verify when developing

    print()
    print("Repo root:", PROJECT_ROOT_DIR)
    print("Package root dir:", PACKAGE_ROOT_DIR)
    print("Package metadata dir:", PACKAGE_METADATA_DIR)
