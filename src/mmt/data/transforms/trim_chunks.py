"""
TrimChunksTransform
===================

Trim input/actuator chunk histories to a maximum number of chunks and compute relative positional indices ("pos") using
index logic (no time-based fields).

Definitions (index-based)
-------------------------
For a role with N chunks indexed oldest→newest:

    chunk_index_in_window = 0,1,...,N-1

We define positional index (1 = closest to output, i.e., newest):

    pos = (N - 1 - chunk_index_in_window) + 1

Behavior
--------
- Adds integer `pos` to each chunk.
- Keeps at most `max_chunks` chunks per role ("input" and "actuator"), unless a role-specific cap is configured via
  `max_chunks_by_role`. Chunks with the smallest `pos` are closest to the output and are kept first.
- Returns the window unchanged except for the trimmed/enriched chunk lists.

Expected input
--------------
window must contain:
  - "chunks": {"input": [chunk...], "actuator": [chunk...]}

each chunk must contain:
  - "chunk_index_in_window": int
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional
import logging


# ----------------------------------------------------------------------------------------------------------------------

logger = logging.getLogger("mmt.TrimChunks")


# ======================================================================================================================
class TrimChunksTransform:
    """
    Trim chunk histories and compute relative positions (pos) using indexes.

    Input
    -----
    window : dict
        Dictionary with keys described in module docstring.

    Output
    ------
    window: dict
        Dictionary with trimmed window["chunks"]["input"/"actuator"] and added "pos" field per chunk. Returns None if
        input window is None.

    Attributes
    ----------
    self.max_chunks : int
        Default maximum number of chunks.
    self.max_chunks_by_role : dict[str, int]
        Optional per-role chunk caps.

    Methods
    -------
    _compute_pos(n_chunks, chunk_index_in_window)
        Compute chunk position.
    _enrich_and_trim(chunks)
        Enrich and trim a list of chunks.
    __call__(window)
        Call method for the class instances to behave like a function.

    Example: a five-slot role with indices 0 through 4 receives positions
    5 through 1. A cap of 3 retains indices 2,3,4 with positions 3,2,1.
    The returned role list remains chronological, whereas BuildTokensTransform
    may reorder by position for a stable packed token layout.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *, max_chunks: int, max_chunks_by_role: Optional[Mapping[str, int]] = None) -> None:
        """
        Initialize class attributes.

        Parameters
        ----------
        max_chunks : int
            Default maximum number of chunks.
        max_chunks_by_role : Optional[Mapping[str, int]]
            Optional per-role caps for "input" and "actuator". This allows non-Markovian tasks to preserve the
            model-wide positional budget while trimming each token role according to the task protocol.

        Returns
        -------
        # None  # REMARK: Commented out to avoid type checking mistakes, as this is a callable class.

        Raises
        ------
        ValueError
            If `max_chunks` or a role-specific cap is not greater than 0.

        """

        if max_chunks <= 0:
            raise ValueError("[TrimChunksTransform] `max_chunks` must be > 0.")

        self.max_chunks = int(max_chunks)
        self.max_chunks_by_role: dict[str, int] = {}
        if max_chunks_by_role:
            for role, cap in max_chunks_by_role.items():
                role_s = str(role)
                if role_s not in {"input", "actuator"}:
                    raise ValueError(
                        "[TrimChunksTransform] `max_chunks_by_role` supports only 'input' and 'actuator', "
                        f"got {role_s!r}."
                    )
                cap_i = int(cap)
                if cap_i <= 0:
                    raise ValueError(
                        f"[TrimChunksTransform] `max_chunks_by_role[{role_s!r}]` must be > 0, got {cap!r}."
                    )
                self.max_chunks_by_role[role_s] = cap_i

    # ------------------------------------------------------------------------------------------------------------------
    def _max_for_role(self, role: str) -> int:
        """
        Resolve the chunk cap for a role.

        Parameters
        ----------
        role : str
            Token role, expected to be "input" or "actuator".

        Returns
        -------
        int
            Role-specific cap if configured, otherwise the default cap.
        """

        return int(self.max_chunks_by_role.get(role, self.max_chunks))

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _compute_pos(*, n_chunks: int, chunk_index_in_window: int) -> int:
        """
        Compute chunk position.

        Parameters
        ----------
        n_chunks : int
            Number of chunks.
        chunk_index_in_window : int
            Chunk index in window.

        Returns
        -------
        int
            Computed chunk position.

        """

        # pos=1 for newest (chunk_index_in_window == n_chunks-1)
        pos = (int(n_chunks) - 1 - int(chunk_index_in_window)) + 1
        if pos < 1:
            pos = 1

        return int(pos)

    # ------------------------------------------------------------------------------------------------------------------
    def _enrich_and_trim(self, chunks: list[Mapping[str, Any]], *, max_chunks: int) -> list[dict[str, Any]]:
        """
        Enrich and trim a list of chunks.

        Parameters
        ----------
        chunks : list[Mapping[str, Any]]
            List of chunks to be enriched/trimmed.
        max_chunks : int
            Maximum chunks to keep for this role.

        Returns
        -------
        list[dict[str, Any]]
            Enriched/trimmed chunks, reordered in chronological order (oldest→newest).

        Raises
        ------
        KeyError
            If a given chunk does not have a key "chunk_index_in_window".

        Position is relative to the untrimmed role sequence, not a timestamp
        or an index into a list of only valid signal values. Preserve each
        chunk dictionary (including the global identity used for cache reuse)
        and select the nearest slots before restoring chronological order.
        """

        if not chunks:
            return []

        n = len(chunks)

        # Assign distance-from-output positions before trimming so retained chunks keep their temporal meaning.
        enriched: list[dict[str, Any]] = []
        for ch in chunks:
            if "chunk_index_in_window" not in ch:
                raise KeyError("[TrimChunksTransform] chunk missing 'chunk_index_in_window'.")

            pos = self._compute_pos(n_chunks=n, chunk_index_in_window=int(ch["chunk_index_in_window"]))

            ch2 = dict(ch)
            ch2["pos"] = int(pos)
            enriched.append(ch2)

        # Keep chunks closest to output (smallest pos). Tie-break deterministically.
        closest = sorted(
            enriched,
            key=lambda c: (int(c["pos"]), int(c["chunk_index_in_window"])),
        )[:max_chunks]

        # Return in chronological order (oldest→newest) for determinism/readability.
        return sorted(closest, key=lambda c: int(c["chunk_index_in_window"]))

    # ------------------------------------------------------------------------------------------------------------------
    def __call__(self, window: dict[str, Any] | None) -> dict[str, Any] | None:
        """
        Call method for the class instances to behave like a function.

        Parameters
        ----------
        window : dict[str, Any]
            Window on which the transform is applied.

        Returns
        -------
        dict[str, Any] | None
            Transformed window with updated values for "input" and "actuator" keys.

        Raises
        ------
        KeyError
            If `window` does not have the required key "chunks".

        """

        if window is None:
            return None

        if "chunks" not in window:
            raise KeyError("[TrimChunksTransform] `window` missing required key 'chunks'.")

        chunks = window.get("chunks") or {}
        in_chunks = chunks.get("input") or []
        act_chunks = chunks.get("actuator") or []
        # Different input and actuator caps allow a role-specific history length.
        max_input = self._max_for_role(role="input")
        max_actuator = self._max_for_role(role="actuator")

        trimmed_in = self._enrich_and_trim(chunks=in_chunks, max_chunks=max_input)
        trimmed_act = self._enrich_and_trim(chunks=act_chunks, max_chunks=max_actuator)

        logger.debug(
            "win=%s (shot=%s) | input %d→%d | actuator %d→%d | max=%d role_caps=%s",
            window.get("window_index"),
            window.get("shot_id"),
            len(in_chunks),
            len(trimmed_in),
            len(act_chunks),
            len(trimmed_act),
            self.max_chunks,
            self.max_chunks_by_role or {},
        )

        out = dict(window)
        out["chunks"] = {"input": trimmed_in, "actuator": trimmed_act}

        return out
