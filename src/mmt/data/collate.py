"""
Batch collation for the MMT window-level dataloaders.

MMTCollate takes a list of per-window dictionaries (produced by the transforms pipeline) and builds a padded,
model-ready batch by:

- padding variable-length token sequences and packing token embeddings by signal_id,
- applying per-token and per-chunk dropout for inputs/actuators (and optional per-output dropout),
- producing masks for padding and dropped tokens,
- assembling output embeddings (and optionally native output tensors for eval).

This collate uses explicit PAD semantics (PAD ID/role/mod/pos) so padding/dropped slots are never confused with real
signals.

The returned batch dict is the conditioning and target format expected by
DiffusionMultiModalTransformer and its training/sampling helpers. Let B be the
batch size and L the maximum number of conditioning tokens in a window:

- emb[sid]: (N_sid, D_sid), packed vectors for surviving chunks of signal sid.
- emb_index[sid]: (N_sid,), their flat indices b * L + token_index.
- pos, id, mod, role: (B, L), padded metadata arrays.
- padding_mask: (B, L), True for slots in the original sequence. Dropout also
  sets PAD metadata, so the model checks those sentinels to exclude dropped
  slots; input_mask and actuator_mask record the applied role-specific dropout.
- output_emb[sid]: (B, D_sid), one whole-window vector per sample.
- output_mask[sid]: (B,), True where a target exists and was not dropped.
  Missing or dropped rows have zero placeholders, not valid zero targets.
- output_native[sid] (optional): standardized values before codec encoding,
  retained for evaluation. They are not conditioning tokens.

Different signals may have different D_sid, so coefficient vectors are stacked
within a signal, not padded to a common feature dimension across signals.
Upstream, BuildTokensTransform orders input tokens first and actuator tokens
second; within each role the chunks are ordered by relative position and then
chunk index, with signals in each chunk in signal-ID order. The target
window embeddings remain separate from these conditioning tokens.

The unit of batching is a single transformed window, never a whole shot.
Conditioning arrays have variable token count and codec width. Metadata
is padded across windows to L_max, but coefficients are packed by sid;
output vectors, in contrast, have one row per batch sample and signal.
The denoiser consumes this structure directly while output_mask is also
used by the diffusion loss and evaluation rather than treating missing
targets as physical zero.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional, Literal
import logging
import numpy as np
import random

import torch

from mmt.constants import (
    ROLE_CONTEXT,
    ROLE_ACTUATOR,
    PAD_ID,
    PAD_ROLE,
    PAD_MOD,
    PAD_POS,
)


# ----------------------------------------------------------------------------------------------------------------------

logger = logging.getLogger("mmt.Collate")


# ----------------------------------------------------------------------------------------------------------------------
def _coerce_overrides_to_int_keys(d: Mapping[int, Any] | None, *, name: str) -> dict[int, float]:
    """
    Coerce a mapping {signal_id -> p} into a dict[int, float].

    The public YAML config is allowed to be name-keyed, but it must be converted to ID-keyed *once at startup* (see
    pipeline_ops.make_collate_fn).

    Keeping collate ID-keyed avoids storing per-token signal names in every window.

    Parameters
    ----------
    d : Mapping[int, Any] | None
        Input mapping (dict) to be coerced.
    name : str
        Name for the passed `d` mapping (dict).

    Returns
    -------
    dict[int, float]
        Coerced dictionary.

    Raises
    ------
    TypeError
        If `d` is not a mapping (dict).
        If `d` is not a valid mapping with keys of type int.

    """

    if d is None:
        return {}
    if not isinstance(d, dict):
        raise TypeError(f"`d` (mapping {name!r}) must be a dict of type {{signal_id: p}}, got {type(d).__name__}.")

    out: dict[int, float] = {}
    for k, v in d.items():
        if not isinstance(k, (int, np.integer)):
            raise TypeError(
                f"`d` must be a mapping (dict) keyed by int signal IDs, got key={k!r} type={type(k).__name__}. "
                "Convert name-based overrides to IDs once at startup."
            )

        out[int(k)] = float(v)

    return out


# ======================================================================================================================
class MMTCollate:
    """
    Collate function for window-level MMT batches (pretraining + finetuning).

    Expected input
    --------------
    Each element in the batch is a single *window dict* produced by the preprocessing/transforms chain.

    The **minimal** required keys are:

    .code-block:: python

        {
            "emb_chunks": [np.ndarray(D_i), ...],  # ragged token embeddings
            "pos": np.ndarray(L,),                 # token positions
            "id": np.ndarray(L,),                  # signal IDs
            "mod": np.ndarray(L,),                 # modality IDs
            "role": np.ndarray(L,),                # role IDs
            "output_emb": {signal_id: np.ndarray(D_out), ...},

            # Optional (only if keep_output_native=True):
            # "output": {output_name: {"values": np.ndarray(...)}, ...}
        }

    Configuration
    -------------
    Public config still specifies override keys by *signal name* (human-friendly). The run pipeline converts those
    override dicts to be keyed by numeric `signal_id` once at startup (see `pipeline_ops.make_collate_fn`).

    This class expects the post-conversion form:

    .code-block:: yaml

        collate:
          # INPUT DROPOUT
          p_drop_inputs: 0.08
          p_drop_inputs_overrides: {}          # keyed by signal_id (after conversion)

          # OUTPUT DROPOUT
          p_drop_outputs: 0.0
          p_drop_outputs_overrides: {}         # keyed by output signal_id (after conversion)

          # ACTUATORS DROPOUT
          p_drop_actuators: 0.0
          p_drop_actuators_overrides: {}       # keyed by signal_id (after conversion)

          # CHUNK DROPOUT (coarse time-based masking)
          p_drop_inputs_chunks: 0.08
          p_drop_actuators_chunks: 0.0

          # EVAL-ONLY: include native output (Y_native)
          # keep_output_native: false

    Notes
    -----
    - Per-signal dropout overrides used by collate are keyed by **signal_id**. Name-keyed overrides should be converted
      once at startup (see `pipeline_ops.make_collate_fn`).

    - This collate keeps the dtype of token embeddings and output embeddings (e.g., float16 cached windows remain
      float16 through collation).

    For example, two windows with 3 and 5 context tokens produce (B=2, L=5)
    metadata tensors. If sid 4 occurs at coordinates (0,1) and (1,3), its
    two vectors are stacked to emb[4] (2, D_4), with emb_index[4] = [1,8].
    All other sids are packed independently. The model scatters projected
    rows back into (2,5,d_model), so shorter signal widths need no shared
    coefficient padding.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, cfg_collate: Mapping[str, Any]) -> None:
        """
        Initialize class attributes.

        Parameters
        ----------
        cfg_collate : cfg_collate: Mapping[str, Any]
            Input mapping (dict) to be used to configure the MMTCollate instance.

        Returns
        -------
        # None  # REMARK: Commented out to avoid type checking errors.

        Raises
        ------
        ValueError
            If `cfg_collate["output_id_to_name"]` is None when `cfg_collate['keep_output_native']=True`.
        TypeError
            If `cfg_collate["output_id_to_name"]` is not a mapping(dict) when `cfg_collate['keep_output_native']=True`.

        """

        self.cfg = dict(cfg_collate)
        self.keep_output_native = bool(self.cfg.get("keep_output_native", False))

        # Override dicts are expected to be keyed by signal_id (int).
        self.drop_inputs_overrides = _coerce_overrides_to_int_keys(
            d=self.cfg.get("p_drop_inputs_overrides", {}),
            name="p_drop_inputs_overrides",
        )
        self.drop_act_overrides = _coerce_overrides_to_int_keys(
            d=self.cfg.get("p_drop_actuators_overrides", {}),
            name="p_drop_actuators_overrides",
        )
        self.drop_outputs_overrides = _coerce_overrides_to_int_keys(
            d=self.cfg.get("p_drop_outputs_overrides", {}),
            name="p_drop_outputs_overrides",
        )

        # Optional: output_id -> output_name mapping (used only for output_native).
        # This mapping should be built once at startup from the SignalSpecRegistry.
        self.output_id_to_name: Optional[dict[int, str]] = None
        if self.keep_output_native:
            m = self.cfg.get("output_id_to_name")
            if m is None:
                raise ValueError(
                    "MMTCollate `cfg_collate['keep_output_native']=True` requires cfg_collate['output_id_to_name'] (a "
                    "dict {output_signal_id: output_name})."
                )

            if not isinstance(m, dict):
                raise TypeError(f"`cfg_collate['output_id_to_name']` must be a dict, got {type(m).__name__}.")

            self.output_id_to_name = {int(k): str(v) for k, v in m.items()}

    # ------------------------------------------------------------------------------------------------------------------
    def __call__(  # NOSONAR - Ignore cognitive complexity
        self, batch: list[Any]
    ) -> dict[str, Any]:
        """
        Call method for the class instances to behave like a function.

        Parameters
        ----------
        batch : list[Any]
            Input batch on which the MMTCollate will be applied.

        Returns
        -------
        dict[str, Any]
            Assembled final batch.

        Raises
        ------
        TypeError
            If a batch element is not a single window dict.
            If a batch item  does not have a key "output_emb" with mapping (dict) value.
        ValueError
            If an empty batch of windows is passed.
            If an inconsistent native output shape is identified.
            If resulting embeddings cannot be stacked.
        RuntimeError
            If `self.output_id_to_name` is None but `self.keep_output_native` is True.

        Returns the following CPU tensor contract before move_batch_to_device:
            emb, emb_index : mappings by sid, (N_sid,D_sid) floating and
                             (N_sid,) int64 flat indices respectively
            pos, id, mod, role : int64 tensors (B,L_max)
            padding_mask : bool (B,L_max), True for original non-padding slots
            input_mask, actuator_mask : bool (B,L_max), role dropout indicators
            output_emb : mapping by output sid, floating (B,D_out)
            output_mask : mapping by output sid, bool (B,), True when present/kept
            native/native_index : optional aligned packed native payloads
            output_native : optional standardized native truth (B,...)
            shot_id, window_index : optional lists of B identifiers
            t_cut : optional float64 tensor (B,), window cutoff in seconds

        Dropout occurs before packing; sentinel ids/roles/positions identify dropped
        tokens even if the length-based padding mask still marks their original
        slots. Empty target rows are zero-filled, with a separate availability bit.
        Only signal IDs observed somewhere in the batch receive output tensors.
        The model merges the pad/sentinel tests and output availability for
        attention; training separately masks each target's MSE.
        """

        # ..............................................................................................................
        def _drop_token(i_: int, t_: int, *, kind: Literal["input", "actuator"]) -> None:
            """
            Helper method: drop a token (set PAD metadata + update role mask).

            Parameters
            ----------
            i_ : int
                Batch row index.
            t_ : int
                Token index within that row.
            kind : Literal["input", "actuator"]
                Drop kind. Valid options: ["input", "actuator"].

            Returns
            -------
            None

            Raises
            ------
            ValueError
                If unknown drop `kind` is passed.

            """
            if kind == "input":
                input_mask[i_, t_] = 0
            elif kind == "actuator":
                actuator_mask[i_, t_] = 0
            else:
                raise ValueError(f"Unknown drop kind: {kind!r}. Valid options: ['input', 'actuator'].")

            # Replace all semantic metadata with PAD sentinels so the dropped token cannot enter the encoder pack.
            id_batch[i_, t_] = PAD_ID
            mod_batch[i_, t_] = PAD_MOD
            role_batch[i_, t_] = PAD_ROLE
            pos_batch[i_, t_] = PAD_POS

        # ..............................................................................................................

        # ..............................................................................................................
        # 0) Safety-check + filter None
        # ..............................................................................................................

        flat_windows: list[dict[str, Any]] = []
        for item in batch:
            if item is None:
                continue
            if not isinstance(item, dict):
                raise TypeError(
                    f"MMTCollate expects each batch element to be a single window dict, got {type(item)} instead."
                )

            flat_windows.append(item)

        B = len(flat_windows)
        if B == 0:
            raise ValueError("MMTCollate received an empty batch of windows.")

        # ..............................................................................................................
        # 1) Extract per-window arrays
        # ..............................................................................................................

        emb_lists: list[list[np.ndarray | None]] = []
        native_lists: list[list[np.ndarray | None]] = []
        pos_lists: list[np.ndarray] = []
        id_lists: list[np.ndarray] = []
        mod_lists: list[np.ndarray] = []
        role_lists: list[np.ndarray] = []

        out_dicts: list[dict[int, Any]] = []
        all_target_ids: set[int] = set()

        for w in flat_windows:
            emb_list = list(w["emb_chunks"])
            native_list = w.get("native_chunks")
            if native_list is None:
                native_list = [None] * len(emb_list)
            native_list = list(native_list)
            if len(native_list) != len(emb_list):
                raise ValueError(
                    "MMTCollate expects native_chunks to align with emb_chunks, got "
                    f"{len(native_list)} vs {len(emb_list)}."
                )

            emb_lists.append(emb_list)
            native_lists.append(native_list)

            # Force signed dtypes (prevents accidental uint wrap).
            pos_lists.append(np.asarray(w["pos"], dtype=np.int32))
            id_lists.append(np.asarray(w["id"], dtype=np.int32))
            mod_lists.append(np.asarray(w["mod"], dtype=np.int16))
            role_lists.append(np.asarray(w["role"], dtype=np.int8))

            out_emb = w.get("output_emb")
            if not isinstance(out_emb, dict):
                raise TypeError(
                    "MMTCollate expects window['output_emb'] to be a dict of the form {signal_id: embedding}."
                )

            out_dicts.append(out_emb)
            all_target_ids.update(int(k) for k in out_emb.keys())

        # ..............................................................................................................
        # 2) Allocate padded token arrays
        # ..............................................................................................................

        # Pad only token metadata to a common sequence length; signal vectors retain their individual widths.
        lengths = [len(e) for e in emb_lists]
        L_max = max(lengths)  # NOSONAR # noqa - Ignore lowercase warning

        pos_batch = np.full(shape=(B, L_max), fill_value=PAD_POS, dtype=np.int32)
        id_batch = np.full(shape=(B, L_max), fill_value=PAD_ID, dtype=np.int32)
        mod_batch = np.full(shape=(B, L_max), fill_value=PAD_MOD, dtype=np.int16)
        role_batch = np.full(shape=(B, L_max), fill_value=PAD_ROLE, dtype=np.int8)

        padding_mask = np.zeros(shape=(B, L_max), dtype=np.int8)
        input_mask = np.ones(shape=(B, L_max), dtype=np.int8)
        actuator_mask = np.ones(shape=(B, L_max), dtype=np.int8)

        # ..............................................................................................................
        # 3) Fill padded arrays
        # ..............................................................................................................

        for i in range(B):
            Li = lengths[i]  # NOSONAR # noqa - Ignore lowercase warning
            if Li == 0:
                continue
            pos_batch[i, :Li] = pos_lists[i]
            id_batch[i, :Li] = id_lists[i]
            mod_batch[i, :Li] = mod_lists[i]
            role_batch[i, :Li] = role_lists[i]
            padding_mask[i, :Li] = 1

        # ..............................................................................................................
        # 4) Input dropout (per-token)
        # ..............................................................................................................

        p_drop_in = float(self.cfg.get("p_drop_inputs", 0.0))
        if (p_drop_in > 0.0) or self.drop_inputs_overrides:
            for i in range(B):
                Li = lengths[i]
                if Li == 0:
                    continue
                idxs = np.nonzero(role_batch[i, :Li] == ROLE_CONTEXT)[0]  # noqa - Ignore expected type warning
                for t in idxs:
                    sid = int(id_batch[i, int(t)])
                    if sid == PAD_ID:
                        continue
                    p = float(self.drop_inputs_overrides.get(sid, p_drop_in))
                    if random.random() < p:
                        _drop_token(i_=i, t_=int(t), kind="input")

        # ..............................................................................................................
        # 5) Actuator dropout (per-token)
        # ..............................................................................................................

        p_drop_act = float(self.cfg.get("p_drop_actuators", 0.0))
        if (p_drop_act > 0.0) or self.drop_act_overrides:
            for i in range(B):
                Li = lengths[i]
                if Li == 0:
                    continue
                idxs = np.nonzero(role_batch[i, :Li] == ROLE_ACTUATOR)[0]  # noqa - Ignore expected type warning
                for t in idxs:
                    sid = int(id_batch[i, int(t)])
                    if sid == PAD_ID:
                        continue
                    p = float(self.drop_act_overrides.get(sid, p_drop_act))
                    if random.random() < p:
                        _drop_token(i_=i, t_=int(t), kind="actuator")

        # ..............................................................................................................
        # 6) Chunk dropout (coarse time masking, per-pos group)
        # ..............................................................................................................

        p_drop_inputs_chunks = float(self.cfg.get("p_drop_inputs_chunks", 0.0))
        p_drop_actuators_chunks = float(self.cfg.get("p_drop_actuators_chunks", 0.0))

        if (p_drop_inputs_chunks > 0.0) or (p_drop_actuators_chunks > 0.0):
            for i in range(B):
                Li = lengths[i]
                if Li == 0:
                    continue

                pos_i = pos_batch[i, :Li]
                order = np.argsort(pos_i)
                pos_sorted = pos_i[order]
                split = np.nonzero(np.diff(pos_sorted) != 0)[0] + 1  # noqa - Ignore expected type warning
                groups = np.split(order, split)

                for idxs in groups:
                    if idxs.size == 0:
                        continue

                    roles = role_batch[i, idxs]

                    # Drop input tokens in this chunk-position group.
                    if np.any(roles == ROLE_CONTEXT) and (random.random() < p_drop_inputs_chunks):
                        for t in idxs:
                            if role_batch[i, int(t)] == ROLE_CONTEXT:
                                _drop_token(i_=i, t_=int(t), kind="input")

                    # Drop actuator tokens in this chunk-position group.
                    if np.any(roles == ROLE_ACTUATOR) and (random.random() < p_drop_actuators_chunks):
                        for t in idxs:
                            if role_batch[i, int(t)] == ROLE_ACTUATOR:
                                _drop_token(i_=i, t_=int(t), kind="actuator")

        # ..............................................................................................................
        # Guard: keep at least one conditioning token for nonempty windows
        # ..............................................................................................................

        # With stochastic per-token/per-chunk dropout (and some inherently missing signals), it is possible for a
        # nonempty conditioning sequence to lose all its tokens. Restore one
        # original token (preferably an input) deterministically. A window
        # that started with no conditioning tokens is not modified here.

        restored = 0
        for i in range(B):
            Li = lengths[i]
            if Li == 0:
                continue
            if np.any(id_batch[i, :Li] != PAD_ID):
                continue

            # Prefer restoring the first context token if one existed.
            orig_roles = role_lists[i]
            candidates = np.nonzero(orig_roles[:Li] == ROLE_CONTEXT)[0]  # noqa - Ignore expected type warning
            if candidates.size == 0:
                candidates = np.arange(Li)

            t_restore = int(candidates[0])

            # Restore original metadata for this token.
            id_batch[i, t_restore] = int(id_lists[i][t_restore])
            mod_batch[i, t_restore] = int(mod_lists[i][t_restore])
            role_batch[i, t_restore] = int(role_lists[i][t_restore])
            pos_batch[i, t_restore] = int(pos_lists[i][t_restore])

            # Mark token as kept (setting both to 1 is safe).
            input_mask[i, t_restore] = 1
            actuator_mask[i, t_restore] = 1
            restored += 1

        if restored > 0:
            logger.debug(
                "[CollateGuard] Restored 1 token for %d/%d samples after dropout.",
                restored,
                B,
            )

        # ..............................................................................................................
        # 7) Output embeddings + dropout
        # ..............................................................................................................

        p_drop_outputs = float(self.cfg.get("p_drop_outputs", 0.0))

        output_emb_batch: dict[int, list[np.ndarray]] = {}
        output_mask_batch_np: dict[int, np.ndarray] = {}

        for sig_id in sorted(all_target_ids):
            # Find a reference embedding to infer shape + dtype.
            ref_arr: Optional[np.ndarray] = None
            for i in range(B):
                emb = out_dicts[i].get(sig_id)
                if emb is None:
                    continue
                ref_arr = np.asarray(emb).reshape(-1)
                break

            # Given how all_target_ids is built, this should always exist.
            if ref_arr is None:
                continue

            ref_dtype = ref_arr.dtype
            if ref_dtype not in (np.float16, np.float32):
                ref_dtype = np.float32

            ref_shape = tuple(ref_arr.shape)

            emb_list: list[np.ndarray] = []
            mask = np.ones(shape=(B,), dtype=np.int8)

            # Missing target vectors are represented by zeros plus a false availability bit, never by zeros alone.
            for i in range(B):
                emb = out_dicts[i].get(sig_id)
                if emb is None:
                    mask[i] = 0
                    emb_list.append(np.zeros(shape=ref_shape, dtype=ref_dtype))
                else:
                    arr = np.asarray(emb, dtype=ref_dtype).reshape(-1)
                    emb_list.append(arr)

            # Per-output dropout (mask + zero embedding).
            p = float(self.drop_outputs_overrides.get(sig_id, p_drop_outputs))
            if p > 0.0:
                for i in range(B):
                    if mask[i] == 0:
                        continue
                    if random.random() < p:
                        mask[i] = 0
                        emb_list[i] = np.zeros(shape=ref_shape, dtype=ref_dtype)

            output_emb_batch[sig_id] = emb_list
            output_mask_batch_np[sig_id] = mask

        # ..............................................................................................................
        # 8) Optional: native outputs (eval only)
        # ..............................................................................................................

        output_native_batch_np: dict[int, np.ndarray] = {}
        if self.keep_output_native:
            if self.output_id_to_name is None:
                raise RuntimeError(
                    "[MMTCollate] `self.output_id_to_name` is None but `self.keep_output_native` is True. "
                    "This should have been caught in __init__."
                )

            for sig_id in sorted(all_target_ids):
                out_name = self.output_id_to_name.get(sig_id)
                if not out_name:
                    # If mapping is incomplete, skip rather than crashing.
                    continue

                # Infer shape from the first present value in this batch.
                ref_shape: Optional[tuple[int, ...]] = None
                for i in range(B):
                    w = flat_windows[i]
                    out_group = w.get("output") or {}
                    out_info = out_group.get(out_name)

                    val = None
                    if isinstance(out_info, dict):
                        val = out_info.get("values", None)
                    elif out_info is not None:
                        val = out_info

                    if val is None:
                        continue

                    arr = np.asarray(val)
                    ref_shape = tuple(arr.shape)
                    break

                # If this output is missing everywhere in the batch, skip.
                if ref_shape is None:
                    continue

                per_sig_vals: list[np.ndarray] = []
                for i in range(B):
                    w = flat_windows[i]
                    out_group = w.get("output") or {}
                    out_info = out_group.get(out_name)

                    val = None
                    if isinstance(out_info, dict):
                        val = out_info.get("values", None)
                    elif out_info is not None:
                        val = out_info

                    if val is None:
                        arr = np.zeros(shape=ref_shape, dtype=np.float32)
                    else:
                        arr = np.asarray(val, dtype=np.float32)
                        if tuple(arr.shape) != ref_shape:
                            raise ValueError(
                                f"Inconsistent native output shape for output={out_name!r} (signal_id={sig_id}): "
                                f"expected {ref_shape}, got {tuple(arr.shape)}."
                            )

                    per_sig_vals.append(arr)

                output_native_batch_np[sig_id] = np.stack(per_sig_vals, axis=0)

        # ..............................................................................................................
        # 9) Convert arrays to torch
        # ..............................................................................................................

        pos_t = torch.from_numpy(pos_batch).long()
        id_t = torch.from_numpy(id_batch).long()
        mod_t = torch.from_numpy(mod_batch.astype(np.int64))
        role_t = torch.from_numpy(role_batch.astype(np.int64))

        padding_mask_t = torch.from_numpy(padding_mask.astype(bool))
        input_mask_t = torch.from_numpy(input_mask.astype(bool))
        actuator_mask_t = torch.from_numpy(actuator_mask.astype(bool))

        # ..............................................................................................................
        # 10) Pack embeddings by signal_id (scatter indices refer to B * L_max)
        # ..............................................................................................................

        emb_by_sid_np: dict[int, list[np.ndarray]] = {}
        emb_index_np: dict[int, list[int]] = {}
        native_by_sid_np: dict[int, list[np.ndarray]] = {}
        native_index_np: dict[int, list[int]] = {}

        # Pack only surviving tokens of each signal and record their flat scatter locations for the encoder.
        for i in range(B):
            Li = lengths[i]
            if Li == 0:
                continue
            emb_list_i = emb_lists[i]
            native_list_i = native_lists[i]
            for t in range(Li):
                sid_i = int(id_batch[i, t])
                if sid_i == PAD_ID:
                    continue
                arr = emb_list_i[t]
                if arr is not None:
                    arr = np.asarray(arr)
                    if arr.size > 0:
                        emb_by_sid_np.setdefault(sid_i, []).append(arr)
                        emb_index_np.setdefault(sid_i, []).append(i * L_max + t)

                native_arr = native_list_i[t]
                if native_arr is not None:
                    native_arr = np.asarray(native_arr)
                    if native_arr.size > 0:
                        native_by_sid_np.setdefault(sid_i, []).append(native_arr)
                        native_index_np.setdefault(sid_i, []).append(i * L_max + t)

        emb_by_sid_t: dict[int, torch.Tensor] = {}
        emb_index_t: dict[int, torch.Tensor] = {}
        native_by_sid_t: dict[int, torch.Tensor] = {}
        native_index_t: dict[int, torch.Tensor] = {}

        # Stack within a signal ID rather than forcing distinct modalities into a common coefficient dimension.
        for sid_i, arr_list in emb_by_sid_np.items():
            try:
                stacked = np.stack(arr_list, axis=0)
            except Exception as e:
                shapes = [tuple(a.shape) for a in arr_list]
                raise ValueError(f"Cannot stack embeddings for signal_id={sid_i}. shapes={shapes}.") from e

            emb_by_sid_t[sid_i] = torch.from_numpy(stacked)
            emb_index_t[sid_i] = torch.as_tensor(emb_index_np[sid_i], dtype=torch.long)

        for sid_i, arr_list in native_by_sid_np.items():
            try:
                stacked = np.stack(arr_list, axis=0)
            except Exception as e:
                shapes = [tuple(a.shape) for a in arr_list]
                raise ValueError(f"Cannot stack native chunks for signal_id={sid_i}. shapes={shapes}.") from e

            native_by_sid_t[sid_i] = torch.from_numpy(stacked)
            native_index_t[sid_i] = torch.as_tensor(native_index_np[sid_i], dtype=torch.long)

        # Outputs: dense tensors of shape (B, D).
        output_emb_t: dict[int, torch.Tensor] = {}
        output_mask_t: dict[int, torch.Tensor] = {}

        for sig_id, emb_list in output_emb_batch.items():
            emb_arr = np.stack(emb_list, axis=0)
            output_emb_t[sig_id] = torch.from_numpy(emb_arr)
            output_mask_t[sig_id] = torch.from_numpy(output_mask_batch_np[sig_id].astype(bool))

        # Native outputs (optional).
        output_native_t: dict[int, torch.Tensor] = {}
        if self.keep_output_native:
            for sig_id, arr in output_native_batch_np.items():
                output_native_t[sig_id] = torch.from_numpy(arr)

        # ..............................................................................................................
        # 11) Assemble final batch dict
        # ..............................................................................................................

        batch_out: dict[str, Any] = {
            "emb": emb_by_sid_t,
            "emb_index": emb_index_t,
            "native": native_by_sid_t,
            "native_index": native_index_t,
            "pos": pos_t,
            "id": id_t,
            "mod": mod_t,
            "role": role_t,
            "padding_mask": padding_mask_t,
            "input_mask": input_mask_t,
            "actuator_mask": actuator_mask_t,
            "output_emb": output_emb_t,
            "output_mask": output_mask_t,
        }

        if self.keep_output_native:
            batch_out["output_native"] = output_native_t

        # Keep shot/window identifiers if present (useful for debug).
        first = flat_windows[0]
        if "shot_id" in first:
            batch_out["shot_id"] = [w.get("shot_id") for w in flat_windows]
        if "window_index" in first:
            batch_out["window_index"] = [w.get("window_index") for w in flat_windows]
        if "t_cut" in first:
            if any("t_cut" not in window for window in flat_windows):
                raise ValueError("MMTCollate requires t_cut to be present on every window when present on one.")
            try:
                t_cut_values = np.asarray([window["t_cut"] for window in flat_windows], dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError("MMTCollate requires numeric t_cut values.") from exc
            if t_cut_values.shape != (B,) or not np.all(np.isfinite(t_cut_values)):
                raise ValueError("MMTCollate requires one finite t_cut value per window.")
            batch_out["t_cut"] = torch.from_numpy(t_cut_values)

        return batch_out
