"""Canonical, model-independent interval resolution for inverse-control bindings.

The normalized v2 contract stores a fully resolved ``timing`` object on every
binding.  This module is the single place that turns that object into the
physical half-open sampling interval, including the declared delay.  A small
v1/raw-mapping compatibility path is retained so coverage audits and the v1
window builder can use the same precedence rule without changing historical
task behavior.

The module intentionally has no package imports.  Read-only audit tools may
load it without importing the model/training-facing ``mast_utils`` package.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CanonicalInterval:
    """A validated half-open interval in seconds relative to ``t_cut``."""

    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.start_s) and math.isfinite(self.end_s)):
            raise ValueError("Canonical interval boundaries must be finite.")
        if not self.start_s < self.end_s:
            raise ValueError(
                "Canonical interval must satisfy start_s < end_s, "
                f"got {self.start_s} >= {self.end_s}."
            )

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def shifted(self, delay_s: float) -> "CanonicalInterval":
        return CanonicalInterval(self.start_s + delay_s, self.end_s + delay_s)

    def to_dict(self) -> dict[str, float]:
        return {"start_s": self.start_s, "end_s": self.end_s}


def _field(value: Any, name: str, *, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _coerce_interval(value: Any, *, path: str) -> CanonicalInterval:
    if value is None:
        raise KeyError(f"{path} is required.")
    start = _field(value, "start_s")
    end = _field(value, "end_s")
    if start is None or end is None:
        raise KeyError(f"{path} must define start_s and end_s.")
    try:
        return CanonicalInterval(start_s=float(start), end_s=float(end))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path} contains invalid interval boundaries.") from exc


def interval_for(
    binding: Any,
    *,
    slot_windows: Mapping[str, Any] | None = None,
) -> CanonicalInterval:
    """
    Return the binding's effective half-open sampling interval.

    Resolution modes are deliberately narrow:

    * normalized v2 ``BindingSpecV2`` (or its normalized mapping): consume its
      fully resolved ``timing.window`` and apply ``timing.delay_s``;
    * historical v1 ``BindingSpec``/raw mapping: use a binding-local ``window``
      when present, otherwise the supplied slot default, with zero delay.

    Authoring-v2 group/default inheritance must be compiled by
    ``compile_task_definition_v2`` first.  This prevents an audit or runtime
    from independently reimplementing override precedence.

    Take a normalized v2 binding or supported legacy mapping and return its canonical relative
    interval. V2 timing is already resolved; apply its nonnegative delay once using the stated
    convention. V1 window bounds have zero delay. This shared boundary keeps candidate enumeration
    and materialization aligned in seconds.
    """

    # Normalized v2 timing is already resolved; legacy bindings fall back to their slot window.
    timing = _field(binding, "timing")
    if timing is not None:
        window = _field(timing, "window")
        delay_raw = _field(timing, "delay_s", default=0.0)
        path = "binding.timing.window"
    else:
        window = _field(binding, "window")
        if window is None:
            slot = _field(binding, "slot")
            if not isinstance(slot, str) or not slot:
                raise KeyError("A binding without timing/window must define its semantic slot.")
            if slot_windows is None or slot not in slot_windows:
                raise KeyError(f"No default interval is available for binding slot {slot!r}.")
            window = slot_windows[slot]
        # v1 has no delay field.  Keeping it fixed at zero preserves its
        # historical contract instead of accidentally accepting v2 authoring
        # fragments as if they had already been compiled.
        delay_raw = 0.0
        path = "binding.window"

    try:
        delay_s = float(delay_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("binding.timing.delay_s must be a finite non-negative number.") from exc
    if not math.isfinite(delay_s) or delay_s < 0:
        raise ValueError("binding.timing.delay_s must be a finite non-negative number.")
    # Apply the nonnegative delay once to both endpoints of the relative half-open interval.
    return _coerce_interval(window, path=path).shifted(delay_s)


__all__ = ["CanonicalInterval", "interval_for"]
