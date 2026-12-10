"""
EmbedChunksTransform
====================

Embed chunk-level and window-level output signals using the codecs and SignalSpec definitions provided at configuration
time.

Expected input window
---------------------
window = {
    "chunks": {
        "input":    [chunk_dict, ...],
        "actuator": [chunk_dict, ...],
    },
    "output": { <signal_name>: {"values": ndarray or list, ...}, ... },
    "shot_id": <identifier>,
    "window_index": <int>,
    ...
}

Each chunk_dict must contain (from ChunkWindowsTransform / TrimChunksTransform):

    {
        "signals": { <signal_name>: ndarray or list (or None), ... },
        "chunk_index_in_window": <int>,   # 0,1,2,... within the role span
        "chunk_index_global": <int>,      # stable slot ID on the stride grid
        "pos": <int>,                     # added upstream by TrimChunksTransform
        ...
    }

This transform:
1) Encodes every signal in each chunk using the appropriate codec.
2) Optionally keeps native chunk tensors as standardized payloads for the diffusion context encoder.
3) Stores results as:
       chunk["embeddings"][signal_id]   = embedding_vector
       chunk["native_signals"][signal_id] = pre-DCT native tensor, if keep_native_chunks=True
4) Encodes window-level outputs (if present) into:
       window["embedded_output"]
       window["embedded_output_shapes"]
5) Drops chunk raw "signals" on the returned copy to reduce memory.

Caching (v0)
------------
Cache key (robust, no fallbacks):

    (shot_id, role, signal_id, chunk_index_global)

This should produce cache hits for overlapping windows within a shot when window_stride_sec == chunk_stride_sec.
"""

from __future__ import annotations

from typing import Any, Optional
from collections.abc import Mapping
import logging
import numpy as np

from mmt.data.signal_spec import SignalSpecRegistry


# ----------------------------------------------------------------------------------------------------------------------

logger = logging.getLogger("mmt.EmbedChunks")


# ======================================================================================================================
class EmbedChunksTransform:
    """
    Embed all chunk-level and output-level signals of a window according to the provided `SignalSpecRegistry` and codec
    mapping.

    Attributes
    ----------
    signal_specs : SignalSpecRegistry
        Registry of signal specifications.
    codecs : Mapping[int, Any]
        Codec mapping (signal_id -> codec).
    _cache : dict[tuple[Any, str, int, int], np.ndarray]
        Supporting variable to cache (shot_id, role, signal_id, chunk_index_global).
    _last_shot_id : Any
        Supporting variable to hold the last shot ID.

    Methods
    -------
    __call__(window)
        Call method for the class instances to behave like a function.
    _get_spec(role, name)
        Get `SignalSpec` instance associated with a given role/name.
    _get_codec(sid)
        Get codec from signal ID.

    The embedding dimension is tied to the role-specific SignalSpec, not the
    number of chunks in the current window. For a DCT context chunk of native
    shape (H,W,T), one retained vector of length K is written under its sid.
    A corresponding output can have a different native time span and K.
    Standardization is performed upstream; this stage encodes or retains that
    standardized native data, not physical units or diffusion-normalized values.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        signal_specs: SignalSpecRegistry,
        codecs: Mapping[int, Any],
        *,
        keep_native_chunks: bool = False,
        skip_context_dct: bool = False,
        skip_output_embed: bool = False,
        output_space: str = "dct",
    ) -> None:
        """
        Initialize class attributes.

        Parameters
        ----------
        signal_specs : SignalSpecRegistry
            Registry of signal specifications.
        codecs : Mapping[int, Any]
            Codec mapping (signal_id -> codec).
        keep_native_chunks : bool
            If True, keep standardized native chunk tensors before codec/DCT encoding under
            ``chunk["native_signals"]``. Disabled by default because it increases cache RAM.
        skip_context_dct : bool
            If True, skip context DCT encoding and emit tiny placeholder embeddings so downstream tokenization can
            still align context-native payloads.  With ``keep_native_chunks=False`` this is an output-only transform
            and omits context tokens entirely.
        skip_output_embed : bool
            If True, skip output-level DCT encoding (used when only context native sidecars are materialized).
        output_space : str
            ``dct`` (default): encode outputs with codecs. ``native``: flatten standardized native tensors
            for diffusion in native space. Does not affect context encoding.

        Returns
        -------
        # None  # REMARK: Commented out to avoid type checking errors, as this is a callable class.

        """

        self.signal_specs = signal_specs
        self.codecs = dict(codecs)
        self.keep_native_chunks = bool(keep_native_chunks)
        self.skip_context_dct = bool(skip_context_dct)
        self.skip_output_embed = bool(skip_output_embed)
        space = str(output_space or "dct").strip().lower()
        if space not in {"dct", "native"}:
            raise ValueError(f"EmbedChunksTransform output_space must be 'dct' or 'native', got {output_space!r}.")
        self.output_space = space

        # Deterministic cache:
        # (shot_id, role, signal_id, chunk_index_global) -> embedding
        self._cache: dict[tuple[Any, str, int, int], np.ndarray] = {}

        # We only need within-shot reuse; clear caches when shot_id changes.
        self._last_shot_id: Any = None

    # ------------------------------------------------------------------------------------------------------------------
    def _get_spec(self, role: str, name: str) -> Any:
        """
        Get `SignalSpec` instance associated with a given role/name.

        Parameters
        ----------
        role : str
            Target role.
        name : str
            Target name.

        Returns
        -------
        Any
            `SignalSpec` instance associated with the passed `role` and `name`.

        Raises
        ------
        KeyError
            If no `SignalSpec` instance found within `self.signal_specs` for passed `role`.

        """

        spec = self.signal_specs.get(role, name)
        if spec is None:
            raise KeyError(f"[EmbedChunksTransform] No SignalSpec found for `role={role!r}`, name={name!r}.")

        return spec

    # ------------------------------------------------------------------------------------------------------------------
    def _get_codec(self, sid: int) -> Any:
        """
        Get codec from signal ID.

        Parameters
        ----------
        sid : int
            Target signal ID.

        Returns
        -------
        Any
            Codec associated with target signal ID.

        Raises
        ------
        KeyError
            If no codec is registered for the target signal ID.

        """

        if sid not in self.codecs:
            raise KeyError(f"[EmbedChunksTransform] No codec registered for `signal_id={sid}`.")

        return self.codecs[sid]

    # ------------------------------------------------------------------------------------------------------------------
    def __call__(  # NOSONAR - Ignore cognitive complexity
        self, window: Optional[dict[str, Any]]
    ) -> Optional[dict[str, Any]]:
        """
        Call method for the class instances to behave like a function.

        Parameters
        ----------
        window : Optional[dict[str, Any]]
            Window on which the transform is applied.

        Returns
        -------
        Optional[dict[str, Any]]
            Extended window with updated/new values for "chunks", "embedded_output", and "embedded_output_shapes" keys.

        Raises
        ------
        ValueError
            If `window` does not define the required key "window_index".
        KeyError
            If `window["chunks"]` does not have the required "chunk_index_global" for "input" or "actuator" role.

        The returned window retains positional and shot/window metadata. Each
        present chunk signal is converted to its configured vector (or native-only
        payload on a specialized cache-building path); missing entries are not
        encoded. Context DCT results can be reused within the same shot/global slot,
        but whole output windows are encoded separately because their spans differ.
        BuildTokensTransform consumes the embeddings/native_signals mapping and
        embedded_output, then FinalizeWindowTransform drops intermediate arrays.
        """

        if window is None:
            return None

        shot_id = window.get("shot_id")
        w_idx = window.get("window_index")
        if w_idx is None:
            raise ValueError("[EmbedChunksTransform] `window['window_index']` is required.")

        # ..............................................................................................................
        # Prevent unbounded cache growth across shots.
        # The cache key includes shot_id, so cross-shot reuse is impossible; keeping old entries only wastes RAM during
        # long streaming/caching runs.
        # ..............................................................................................................

        if shot_id != self._last_shot_id:
            self._cache.clear()
            self._last_shot_id = shot_id

        chunks_dict = window.get("chunks") or {}

        debug_enabled = logger.isEnabledFor(logging.DEBUG)
        if debug_enabled:
            n_chunks_total = 0
            n_signal_emb_new = 0
            n_signal_cache_hits = 0
            n_out_signals = 0
            n_out_emb_new = 0

        out_window = dict(window)

        # ..............................................................................................................
        # Embed chunk-level signals
        # ..............................................................................................................

        new_chunks: dict[str, Any] = {}
        for role in ("input", "actuator"):
            role_chunks = chunks_dict.get(role) or []
            if debug_enabled:
                n_chunks_total += len(role_chunks)

            # Output-only sidecar path: validity/windowing has already run, and downstream only consumes output_emb
            # plus shot/window identifiers.  Do not walk or copy any context signals.
            if self.skip_context_dct and not self.keep_native_chunks:
                new_chunks[role] = []
                continue

            new_role_chunks = []
            for ch in role_chunks:
                ch2: dict[str, Any] = dict(ch)  # type: ignore[arg-type]

                if "chunk_index_global" not in ch:
                    raise KeyError(
                        f"[EmbedChunksTransform] Chunk missing 'chunk_index_global' (role={role}, win={w_idx}, "
                        f"shot={shot_id})."
                    )

                chunk_g = int(ch["chunk_index_global"])
                signals = ch.get("signals") or {}
                emb_map: dict[int, np.ndarray] = {}
                native_map: dict[int, np.ndarray] = {}

                for name, values in signals.items():
                    if values is None:
                        continue

                    spec = self._get_spec(role=role, name=name)
                    sid = int(spec.signal_id)

                    # Convert to finite float32 values before applying either native retention or the configured codec.
                    arr = np.nan_to_num(np.asarray(values, dtype=np.float32), copy=True)
                    if self.keep_native_chunks:
                        native_map[sid] = arr

                    if self.skip_context_dct:
                        emb_map[sid] = np.zeros((1,), dtype=np.float32)
                        continue

                    # Overlapping windows in the same shot can share a chunk encoding by its absolute slot.
                    codec = self._get_codec(sid=sid)
                    key = (shot_id, role, sid, chunk_g)

                    if key in self._cache:
                        emb = self._cache[key]
                        if debug_enabled:
                            n_signal_cache_hits += 1
                    else:
                        emb = codec.encode(arr)
                        self._cache[key] = emb
                        if debug_enabled:
                            n_signal_emb_new += 1

                    emb_map[sid] = emb

                ch2["embeddings"] = emb_map
                if self.keep_native_chunks:
                    ch2["native_signals"] = native_map

                # Drop raw values on the returned copy (reduces memory)
                ch2["signals"] = None

                new_role_chunks.append(ch2)

            new_chunks[role] = new_role_chunks

        # Preserve any other keys under "chunks" if present
        for k, v in (chunks_dict or {}).items():
            if k not in new_chunks:
                new_chunks[k] = v

        out_window["chunks"] = new_chunks

        # ..............................................................................................................
        # Embed output-level signals (not cached in v0)
        # ..............................................................................................................

        if not self.skip_output_embed:
            outputs = window.get("output") or {}

            emb_out: dict[int, np.ndarray] = {}
            shape_out: dict[int, Any] = {}

            if isinstance(outputs, dict):
                for name, info in outputs.items():
                    if not isinstance(info, dict):
                        continue

                    values = info.get("values")
                    if values is None:
                        continue

                    spec = self._get_spec(role="output", name=name)
                    sid = int(spec.signal_id)

                    arr = np.nan_to_num(np.asarray(values, dtype=np.float32), copy=True)
                    # A native-output sidecar uses flattened physical-grid values; the ordinary path encodes the full output window.
                    if self.output_space == "native":
                        if spec.modality not in {"timeseries", "profile", "video"}:
                            raise ValueError(
                                f"[EmbedChunksTransform] Unsupported output modality={spec.modality!r} "
                                f"for output_space=native."
                            )
                        expected_shape = tuple(int(v) for v in (spec.native_shape or ()))
                        if not expected_shape or tuple(arr.shape) != expected_shape:
                            raise ValueError(
                                f"[EmbedChunksTransform] Native output shape mismatch for {spec.canonical_key}: "
                                f"got={tuple(arr.shape)}, expected={expected_shape}."
                            )
                        emb = arr.reshape(-1)
                    else:
                        codec = self._get_codec(sid=sid)
                        emb = codec.encode(arr)

                    emb_out[sid] = emb
                    shape_out[sid] = tuple(arr.shape)

                    if debug_enabled:
                        n_out_signals += 1
                        n_out_emb_new += 1

            if emb_out:
                out_window["embedded_output"] = emb_out
                out_window["embedded_output_shapes"] = shape_out

        # ..............................................................................................................
        # Debug summary
        # ..............................................................................................................

        if debug_enabled:
            logger.debug(
                "win %s (shot %s) | chunks=%d, signal_new_emb=%d, signal_cache_hits=%d, out_signals=%d, "
                "out_new_emb=%d",
                w_idx,
                shot_id,
                n_chunks_total,
                n_signal_emb_new,
                n_signal_cache_hits,
                n_out_signals,
                n_out_emb_new,
            )

        return out_window
