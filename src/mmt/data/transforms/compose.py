"""
Lightweight transform composer for the MMT data pipeline.

ComposeTransforms chains a sequence of shot/window transforms into a single callable, stopping early if any transform
returns None (drop semantics).
"""

from __future__ import annotations

from typing import Any, Iterable
from collections.abc import Callable
import logging
import time


# ----------------------------------------------------------------------------------------------------------------------
logger = logging.getLogger("mmt.TransformProfile")


# ======================================================================================================================
class ComposeTransforms:
    """
    Compose a sequence of MMT data transforms into a single callable.

    Each transform is applied in order:

        x_out = t_n(... t_2(t_1(x)) ...)

    If any transform returns `None`, the entire pipeline stops early and `None` is returned. This matches the semantics
    of the MMT pipeline, where a shot or window may be discarded at intermediate steps (e.g., invalid windows after
    filtering).

    Typical usage:

        model_specific_transform = ComposeTransforms([
            ChunkWindowsTransform(...),
            SelectValidWindowsTransform(...),
            TrimChunksTransform(...),
            EmbedChunksTransform(...),
            BuildTokensTransform(...)
        ])

    Attributes
    ----------
    self.transforms: list[Callable[[Any], Any]]
        List of transforms to be iteratively applied on a given object.

    Methods
    -------
    __call__(x)
        Call method for the class instances to behave like a function.

    Notes
    -----
    - Transforms may operate on shots or windows; Compose makes no assumptions about intermediate types.
    - The class is intentionally lightweight, similar to `torchvision.transforms.Compose`, but tailored for MMT.

    The caller constructs the ordered transform chain; each callable receives
    the previous stage's return value. A stage's None result ends processing
    for that window (a validity rejection, not an empty token sequence).
    Optional timing is stage-local, allowing cache materialization to identify
    whether window validation or codec work dominates preprocessing.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        transforms: Iterable[Callable[[Any], Any]],
        *,
        profile: bool = False,
        profile_name: str = "ComposeTransforms",
        profile_log_every: int = 0,
    ) -> None:
        """
        Initialize class attributes.

        Parameters
        ----------
        transforms : Iterable[Callable[[Any], Any]]
            Input sequence of transforms.
        profile : bool
            If True, collect per-transform wall-time statistics. Disabled by default to preserve the lightweight path.
        profile_name : str
            Name included in profile logs.
        profile_log_every : int
            Log an aggregate profile summary every N calls. Values <= 0 disable periodic logging.

        Returns
        -------
        # None  # REMARK: Commented out to avoid type checking mistakes, as this is a callable class.

        """

        self.transforms: list[Callable[[Any], Any]] = list(transforms)
        self.profile = bool(profile)
        self.profile_name = str(profile_name)
        self.profile_log_every = max(0, int(profile_log_every))
        self._profile_calls = 0
        self._profile_drops = 0
        self._profile_times = [0.0 for _ in self.transforms]
        self._profile_counts = [0 for _ in self.transforms]
        self._profile_names = [t.__class__.__name__ for t in self.transforms]

    # ------------------------------------------------------------------------------------------------------------------
    def __call__(self, x: Any) -> Any:
        """
        Call method for the class instances to behave like a function.

        Parameters
        ----------
        x : Any
            Object on which the composed transform is applied.

        Returns
        -------
        Any
            Composed transform applied to `x`.

        Apply the configured callables in order and return the final object.
        With profiling enabled, measure wall-clock seconds only for stages that
        are reached; rejected windows do not contribute fake downstream timings.
        """

        # A rejected window returns None and never reaches later transforms.
        if not self.profile:
            for t in self.transforms:
                x = t(x)
                if x is None:
                    return None

            return x

        # Measure each stage only for windows that actually reach it, including the stage that drops them.
        self._profile_calls += 1
        for idx, t in enumerate(self.transforms):
            t0 = time.perf_counter()
            x = t(x)
            self._profile_times[idx] += time.perf_counter() - t0
            self._profile_counts[idx] += 1
            if x is None:
                self._profile_drops += 1
                self._maybe_log_profile()
                return None

        self._maybe_log_profile()
        return x

    # ------------------------------------------------------------------------------------------------------------------
    def _maybe_log_profile(self) -> None:
        """Log aggregate timing summary when configured."""

        if self.profile_log_every <= 0:
            return
        if self._profile_calls % self.profile_log_every != 0:
            return

        total = sum(self._profile_times)
        if total <= 0:
            return

        parts = []
        for name, count, elapsed in zip(self._profile_names, self._profile_counts, self._profile_times):
            avg_ms = (elapsed / max(count, 1)) * 1000.0
            pct = (elapsed / total) * 100.0
            parts.append(f"{name}: {elapsed:.2f}s/{count} calls/{avg_ms:.2f}ms avg/{pct:.1f}%")

        logger.info(
            "%s | calls=%d drops=%d | %s",
            self.profile_name,
            self._profile_calls,
            self._profile_drops,
            " | ".join(parts),
        )
