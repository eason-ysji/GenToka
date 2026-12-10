"""
Schema definition for experiment configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


# ======================================================================================================================
@dataclass
class ExperimentConfig:
    """
    Dynamic experiment configuration object.

    - The full merged dictionary is stored in `cfg.raw`.
    - Every top-level key in `raw` is available as an attribute: cfg.model, cfg.train, cfg.paths, ...

    This is a lightweight view of the merged YAML mapping rather than a typed
    nested schema. Attribute and dictionary-style lookup use the same underlying
    object; to_dict exposes it by reference, allowing the validator's normalized
    defaults and inherited fields to be visible to subsequent pipeline setup.
    """

    raw: dict[str, Any]

    # ------------------------------------------------------------------------------------------------------------------
    def __getattr__(self, key: str) -> Any:
        """Read top-level phase/config keys as attributes, raising AttributeError when absent."""
        # Attribute access follows the same merged mapping as the dictionary-style interface.
        if key in self.raw:
            return self.raw[key]
        raise AttributeError(f"'ExperimentConfig' has no attribute '{key}'.")

    # ------------------------------------------------------------------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        """Return underlying raw dict value by key (None for unexisting keys)."""
        return self.raw.get(key, default)

    # ------------------------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Return the underlying raw dict (by reference)."""
        return self.raw

    # ------------------------------------------------------------------------------------------------------------------
