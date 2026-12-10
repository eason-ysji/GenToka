"""
Path utilities for the GenToka source checkout.

This module provides small helpers to locate important filesystem roots
without hard-coding absolute paths. Run repository scripts using an editable installation.

Assumed layout (relative to this file):

    repo_root/
      src/
        mmt/
          utils/
            paths.py   <-- this file

REPO_ROOT is resolved relative to the installed mmt source file, so
configuration and artifact path resolution does not depend on the shell's
current directory. Entry scripts import this constant when locating
checkout-relative resources.
"""

from pathlib import Path

# Resolve from the installed source file so launching from another working directory follows the same root.
REPO_ROOT = Path(__file__).resolve().parents[3]
