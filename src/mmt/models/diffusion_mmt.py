"""
GenToka conditional diffusion transformer over multimodal output coefficients.

Each input/actuator chunk contributes one conditioning token, and each requested
output signal contributes one token for its entire target window. Signal-specific
linear layers map these variable-width coefficient vectors into a common token
width. Joint self-attention mixes conditioning and noisy output tokens; output
heads map only the latter back to their original coefficient dimensions.

Pipeline and interfaces
-----------------------
SignalSpecRegistry describes the role-specific coefficient width and the
metadata vocabulary. BuildTokensTransform and MMTCollate produce packed
context embeddings; this file is the boundary where those variable-length
conditioning sequences become dense hidden tokens.

    standardized native data -> DCT codecs -> packed context batch
        + current noisy output coefficients x_t
        -> context encoder and output projections
        -> LatteTokenBackbone(x, timestep, padding_mask)
        -> per-output objective predictions

The diffusion schedule and its target parameterization (eps, x0 or v) live
in diffusion.schedule. Training forms x_t from clean output_emb, whereas
diffusion.sampling starts from Gaussian noise and repeatedly calls the same
forward method. Neither the raw native truth nor output_emb is read as
conditioning by the denoiser. The sampler returns codec coefficients;
eval.forward subsequently decodes and destandardizes into physical units.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

from mmt.constants import PAD_ID, PAD_POS, PAD_ROLE, ROLE_OUTPUT
from mmt.data.signal_spec import SignalSpecRegistry, canonical_key

from .latte_backbone import LatteTokenBackbone


def _module_param_dtype(module: nn.Module) -> torch.dtype:
    try:
        return next(module.parameters()).dtype
    except StopIteration:
        return torch.float32


class DiffusionContextTokenEncoder(nn.Module):
    """
    Project packed conditioning coefficients into a dense token sequence.

    The batch from MMTCollate packs the N_sid retained chunks of each signal
    into emb[sid] of shape (N_sid, D_sid). emb_index[sid] contains their flat
    positions (b * L + token_index) in the padded metadata tensors (B, L).
    The projections use canonical "role:name" keys and are constructed eagerly
    from the registry. Thus different roles of a signal can use different
    coefficient dimensions.

    The result has shape (B, L, d_model), with the position, signal, modality and
    role embeddings added to each valid token and zeros in invalid slots.

    Parameters
    ----------
    d_model : int
        Common hidden width independent of the signal-specific codec widths.
    signal_specs : SignalSpecRegistry
        Supplies role/name keys, numeric IDs, modalities and embedding dimensions.
        Only input and actuator specs receive context projection layers.
    max_positions : int
        Maximum discrete temporal position for the learned table (inclusive).
    native_branch_cfg : Mapping or None
        Compatibility field; enabling a native branch is not supported here.

    Tensor example
    --------------
    For B=2, L=5 and d_model=384, a signal with D_sid=24 appearing at
    sample/token coordinates (0, 2) and (1, 3) has emb[sid] shaped (2, 24)
    and emb_index[sid] equal to [2, 8]. Projection gives (2, 384); scattering
    fills those rows of (10, 384), then reshaping restores (2, 5, 384).
    Other signals may have different D_sid yet share the same destination.
    Validity is determined by the padding mask and sentinel metadata, not by
    whether a coefficient vector happens to be zero.
    """

    def __init__(
        self,
        *,
        d_model: int,
        signal_specs: SignalSpecRegistry,
        max_positions: int,
        native_branch_cfg: Mapping[str, Any] | None = None,
    ) -> None:
        """
        Construct signal-specific input adapters and four shared metadata tables.
        The projection ModuleDict uses canonical role:name keys rather than numeric
        IDs so that checkpoint transfer can match overlapping signals correctly.
        The role embedding contains three rows (input, actuator, output); no separate
        learned padding vector is needed because invalid slots are cleared.
        """
        super().__init__()
        self.d_model = int(d_model)
        self.max_positions = int(max_positions)
        self.num_signals = signal_specs.num_signals
        self.num_modalities = len(signal_specs.modalities)

        if (native_branch_cfg or {}).get("enabled"):
            raise ValueError("GenToka uses DCT-base context embeddings.")

        self.sid_to_key: dict[int, str] = {spec.signal_id: spec.canonical_key for spec in signal_specs.specs}
        self.proj_layers = nn.ModuleDict()
        self.proj_in_dim: dict[str, int] = {}

        # Each condition signal has its own DCT width but projects into the same transformer hidden dimension.
        token_roles = {"input", "actuator"}
        for spec in signal_specs.specs:
            if spec.role not in token_roles:
                continue
            key = spec.canonical_key
            in_dim = int(spec.embedding_dim)
            if in_dim <= 0 or key in self.proj_layers:
                continue

            self.proj_layers[key] = nn.Linear(in_dim, self.d_model)
            self.proj_in_dim[key] = in_dim

        self.pos_embed = nn.Embedding(self.max_positions + 1, self.d_model)
        self.id_embed = nn.Embedding(self.num_signals, self.d_model)
        self.mod_embed = nn.Embedding(self.num_modalities, self.d_model)
        self.role_embed = nn.Embedding(3, self.d_model)

    def metadata_embedding(
        self,
        *,
        pos: torch.Tensor,
        sid: torch.Tensor,
        mod: torch.Tensor,
        role: torch.Tensor,
    ) -> torch.Tensor:
        """
        Sum four learned metadata vectors at each token coordinate.

        pos, sid, mod and role are integer tensors with matching leading dimensions,
        usually (B, L) for context or (B, S) for outputs. Their values index temporal
        positions, role-specific SignalSpec IDs, sorted modality IDs and role codes,
        respectively. The returned tensor adds a final dimension d_model. Clamping
        makes sentinel positions safe to index; the caller must apply the validity
        mask because the clamped metadata alone does not represent PAD.
        """
        # PAD metadata can be outside the embedding tables; lookup safely and
        # mask the resulting token at the caller.
        pos_clamped = pos.clamp(min=0, max=self.max_positions)
        sid_clamped = sid.clamp(min=0, max=max(0, self.num_signals - 1))
        mod_clamped = mod.clamp(min=0, max=max(0, self.num_modalities - 1))
        role_clamped = role.clamp(min=0, max=2)
        return (
            self.pos_embed(pos_clamped)
            + self.id_embed(sid_clamped)
            + self.mod_embed(mod_clamped)
            + self.role_embed(role_clamped)
        )

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        """
        Convert a packed MMTCollate batch to a dense (B, L, d_model) float32 tensor.

        Required batch fields:
            emb       : dict[int, Tensor(N_sid, D_sid)]
            emb_index : dict[int, LongTensor(N_sid)], flat b*L + l indices
            pos, id, mod, role : LongTensor(B, L)
            padding_mask : BoolTensor(B, L), True for available sequence slots

        Embedding widths are fixed per registry entry, but N_sid may vary with
        missing signals, window length and dropout. Scatter projected values only
        at packed indices; add metadata at every position and finally zero invalid
        slots. This method does not assemble or read noisy output vectors.
        """
        emb = batch["emb"]
        emb_index = batch["emb_index"]
        pos = batch["pos"]
        sid = batch["id"]
        mod = batch["mod"]
        role = batch["role"]
        padding_mask = batch["padding_mask"]

        batch_size, seq_len = pos.shape
        device = pos.device
        out = torch.zeros(batch_size * seq_len, self.d_model, device=device, dtype=torch.float32)

        # Project packed per-signal values, then scatter them into their flattened batch/sequence positions.
        for sid_i, values in emb.items():
            sid_int = int(sid_i)
            key = self.sid_to_key[sid_int]
            proj = self.proj_layers[key]
            values = values.to(device=device, dtype=torch.float32)
            idx = emb_index[sid_i].to(device=device, dtype=torch.long)

            out[idx] = proj(values).to(dtype=out.dtype)

        out = out.view(batch_size, seq_len, self.d_model)

        # Add token metadata before masking so padding remains exactly zero after embedding lookup.
        valid = padding_mask.to(device=device, dtype=torch.bool) & (sid != PAD_ID) & (role != PAD_ROLE) & (pos != PAD_POS)
        out = out + self.metadata_embedding(pos=pos, sid=sid, mod=mod, role=role).to(dtype=out.dtype)
        return out.masked_fill(~valid.unsqueeze(-1), 0.0)


class DiffusionMultiModalTransformer(nn.Module):
    """
    Joint denoiser for the conditioning and output token sequence.

    The diffusion state is a mapping from output signal ID to tensors of shape
    (B, D_sid), not a diffusion process on transformer hidden states. A separate
    input projection and denoising head for each output signal preserve its
    coefficient layout. The schedule, objective (eps, x0 or v), normalization
    and noise generation are handled outside this model.

    Architecture
    ------------
    1. DiffusionContextTokenEncoder projects each retained input/actuator chunk.
    2. For each requested output signal, output_token_projs applies one linear
       projection to the entire noisy forecast-window vector.
    3. Concatenate output and context tokens, with outputs first. The Latte
       backbone uses full self-attention and diffusion-timestep AdaLN; all valid
       tokens can interact, including outputs at the shared diffusion step.
    4. Slice the contextualized output prefix and apply one denoising head per
       signal. Heads return the caller's chosen objective in coefficient space.

    The contextualized output prefix carries information from every available
    context and output token to the per-signal denoising heads.

    Parameters and expected layouts
    -------------------------------
    signal_specs : SignalSpecRegistry
        Defines input, actuator and output roles, codec widths, canonical keys
        and the metadata vocabularies. At least one output is required.
    d_model, n_layers, n_heads, dim_ff : int
        Hidden width, number of AdaLN blocks, attention heads, MLP hidden width.
    dropout : float
        Attention and feed-forward dropout probability.
    max_positions : int
        Context metadata table limit, in discrete chunk positions (not seconds).
    backbone_attention_mode, backbone_token_attention : str
        Release supports explicit math attention and full token connectivity.
    output_token_pos : int
        Metadata position assigned to each whole-window output token.
    native_branch_cfg, output_space :
        DCT context and DCT output coefficients are the supported paths.

    Example
    -------
    For B=8, L=100 context slots and requested output widths 64, 128 and 400,
    there are S=3 output tokens, not 592 tokens. With d_model=384 the backbone
    input/return shapes are (8, 103, 384). Each output head restores a tensor
    of shape (8, 64), (8, 128) or (8, 400), respectively, in an ID-keyed dict.
    No row is interpreted as valid solely because it has finite coefficients:
    output_mask is also required by loss and native-space metric callers.

    Checkpoint interface
    --------------------
    The token encoder and backbone are ordinary state dictionaries. The
    modality_heads slot is intentionally empty; output_adapters groups both the
    output-token projections and denoising heads. This preserves the four-slot
    checkpoint interface while keeping this denoising architecture explicit.
    """

    def __init__(
        self,
        *,
        signal_specs: SignalSpecRegistry,
        d_model: int,
        n_layers: int,
        n_heads: int,
        dim_ff: int,
        dropout: float,
        max_positions: int,
        backbone_attention_mode: str = "math",
        backbone_token_attention: str = "full",
        output_token_pos: int = 1,
        native_branch_cfg: Mapping[str, Any] | None = None,
        output_space: str = "dct",
    ) -> None:
        """
        Build all trainable layers from registry-known dimensions before the first
        batch. Canonical keys provide stable names for output projections and heads;
        numeric IDs remain the public routing interface. Separate entity IDs align
        the same physical signal across roles for the backbone interface, although
        release full attention does not use entity IDs to limit connectivity.
        """
        super().__init__()
        self.signal_specs = signal_specs
        self.d_model = int(d_model)
        self.output_token_pos = int(output_token_pos)
        space = str(output_space or "dct").strip().lower()
        if space != "dct":
            raise ValueError("GenToka uses DCT output space.")
        self.output_space = space

        # 1. Construct shared context encoding and the timestep-conditioned backbone.
        self.tokens = DiffusionContextTokenEncoder(
            d_model=d_model,
            signal_specs=signal_specs,
            max_positions=max_positions,
            native_branch_cfg=native_branch_cfg,
        )
        self.backbone = LatteTokenBackbone(
            d_model=d_model,
            n_heads=n_heads,
            dim_ff=dim_ff,
            n_layers=n_layers,
            dropout=dropout,
            conditioning="timestep",
            attention_mode=backbone_attention_mode,
            token_attention=backbone_token_attention,
            block_style="adaln",
            init_mode="zero",
        )

        # 2. Construct one projection/head pair per whole-window output.
        self.output_specs = [spec for spec in signal_specs.specs if spec.role == "output"]
        if not self.output_specs:
            raise ValueError("Diffusion model requires at least one output signal.")

        self.output_token_projs = nn.ModuleDict()
        self.output_denoise_heads = nn.ModuleDict()
        self.output_target_dims: dict[str, int] = {}

        # Pair each output-specific noisy-coefficient projection with a head of matching output width.
        for spec in self.output_specs:
            key = canonical_key(spec.role, spec.name)
            dim = int(spec.embedding_dim)
            self.output_token_projs[key] = nn.Linear(dim, self.d_model)
            self.output_denoise_heads[key] = nn.Linear(self.d_model, dim)
            self.output_target_dims[key] = dim

        # Maintain the four-slot checkpoint interface while keeping denoising heads in output_adapters.
        self.modality_heads = nn.ModuleDict()
        self.output_adapters = nn.ModuleDict(
            {
                "output_token_projs": self.output_token_projs,
                "output_denoise_heads": self.output_denoise_heads,
            }
        )

        # Role-specific IDs are kept for metadata embeddings; entity IDs align
        # the same physical signal across roles in the backbone interface. The
        # current full-attention implementation does not partition by entity.
        unique_names = sorted({spec.name for spec in signal_specs.specs})
        self.name_to_entity = {name: i for i, name in enumerate(unique_names)}
        self.sid_to_entity = {spec.signal_id: self.name_to_entity[spec.name] for spec in signal_specs.specs}
        self.modality_to_id = {name: i for i, name in enumerate(signal_specs.modalities)}
        self.sid_to_mod = {spec.signal_id: self.modality_to_id[spec.modality] for spec in signal_specs.specs}

    def _context_entity_ids(self, batch: Mapping[str, Any], device: torch.device) -> torch.Tensor:
        """
        Map (B, L) role-specific context IDs to physical-name entity IDs, retaining
        PAD_ID for unmatched slots. Used for backbone metadata, not the learned ID
        embedding or loss indexing.
        """
        sid = batch["id"].to(device=device)
        entity = torch.full_like(sid, fill_value=PAD_ID)
        for sid_i, entity_i in self.sid_to_entity.items():
            entity = torch.where(sid == int(sid_i), torch.full_like(entity, int(entity_i)), entity)
        return entity

    def _context_keep_mask(self, batch: Mapping[str, Any], device: torch.device) -> torch.Tensor:
        """
        Return BoolTensor(B, L), True only for an available, non-sentinel context
        slot. The logical convention matches MMTCollate and is reversed before
        calling the backbone.
        """
        pos = batch["pos"].to(device=device)
        sid = batch["id"].to(device=device)
        role = batch["role"].to(device=device)
        return (
            batch["padding_mask"].to(device=device, dtype=torch.bool)
            & (sid != PAD_ID)
            & (role != PAD_ROLE)
            & (pos != PAD_POS)
        )

    @staticmethod
    def _output_keep_for_sid(
        *,
        output_mask: Mapping[int, torch.Tensor] | None,
        sid: int,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Return one availability bit per output token and sample. A missing mask
        means all rows are available. Higher-dimensional availability is reduced
        by any over non-batch axes; a completely unavailable row is excluded from
        attention. This is token-level validity, not coefficient-level loss weighting.
        """
        # A whole-window output vector is one token, so its attention
        # availability is a single boolean per sample.
        if output_mask is None or sid not in output_mask:
            return torch.ones(batch_size, device=device, dtype=torch.bool)

        keep = output_mask[sid].to(device=device, dtype=torch.bool)
        if keep.ndim > 1:
            keep = keep.view(keep.shape[0], -1).any(dim=1)
        if keep.shape != (batch_size,):
            raise ValueError(
                f"`batch['output_mask'][{sid}]` must reduce to shape ({batch_size},), got {tuple(keep.shape)}."
            )
        return keep

    def _make_output_tokens(
        self,
        *,
        noisy_outputs: Mapping[int, torch.Tensor],
        output_mask: Mapping[int, torch.Tensor] | None,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        """
        Project only output IDs present in noisy_outputs to a dense prefix.

        For S selected specs, returns:
            tokens : Tensor(B, S, d_model), including learned metadata
            pos    : LongTensor(B, S), configured whole-window position
            entity : LongTensor(B, S), physical-signal entity IDs
            keep   : BoolTensor(B, S), True for available output rows
            output_sids : list[int], registry order matching the S columns

        Each noisy vector must be (B, D_sid), with D_sid matching its output
        spec. Noisy values can be in diffusion-normalized coefficient space,
        depending on the external normalizer; neither this projection nor the
        output head changes that normalization contract.
        """
        tokens = []
        pos = []
        sid_values = []
        mod = []
        role = []
        entity = []
        keep = []
        output_sids = []

        # Request only the output signals supplied by the diffusion state, in the registry's stable order.
        for spec in self.output_specs:
            sid = int(spec.signal_id)
            if sid not in noisy_outputs:
                continue
            key = canonical_key(spec.role, spec.name)
            values = noisy_outputs[sid].to(device=device, dtype=_module_param_dtype(self.output_token_projs[key]))
            if values.shape[0] != batch_size:
                raise ValueError(
                    f"`noisy_outputs[{sid}]` batch size must be {batch_size}, got {int(values.shape[0])}."
                )
            tokens.append(self.output_token_projs[key](values))
            pos.append(torch.full((batch_size,), self.output_token_pos, device=device, dtype=torch.long))
            sid_values.append(torch.full((batch_size,), sid, device=device, dtype=torch.long))
            mod.append(torch.full((batch_size,), self.sid_to_mod[sid], device=device, dtype=torch.long))
            role.append(torch.full((batch_size,), ROLE_OUTPUT, device=device, dtype=torch.long))
            entity.append(torch.full((batch_size,), self.sid_to_entity[sid], device=device, dtype=torch.long))
            keep.append(
                self._output_keep_for_sid(
                    output_mask=output_mask,
                    sid=sid,
                    batch_size=batch_size,
                    device=device,
                )
            )
            output_sids.append(sid)

        if not tokens:
            raise ValueError("No noisy output tensors were provided for diffusion forward.")

        # Stack one token per requested output and add the same metadata embedding used by context tokens.
        tokens_t = torch.stack(tokens, dim=1)
        pos_t = torch.stack(pos, dim=1)
        sid_t = torch.stack(sid_values, dim=1)
        mod_t = torch.stack(mod, dim=1)
        role_t = torch.stack(role, dim=1)
        metadata = self.tokens.metadata_embedding(pos=pos_t, sid=sid_t, mod=mod_t, role=role_t)
        tokens_t = tokens_t + metadata.to(dtype=tokens_t.dtype)

        return tokens_t, pos_t, torch.stack(entity, dim=1), torch.stack(keep, dim=1), output_sids

    def forward(
        self,
        batch: Mapping[str, Any],
        *,
        noisy_outputs: Mapping[int, torch.Tensor],
        diffusion_t: torch.Tensor,
    ) -> dict[int, torch.Tensor]:
        """
        Predict one coefficient-space objective tensor per requested output.

        noisy_outputs contains current diffusion states (B, D_sid); diffusion_t
        is (B,), shared by all output signals of the same sample. Conditioning
        values come from the packed context fields, not from output_emb.
        Outputs retain their input signal IDs and dimensions. Masked output rows
        are excluded from attention and must be excluded from losses/metrics by
        the caller (a head's bias can still give a nonzero prediction).

        Parameters
        ----------
        batch : Mapping[str, Any]
            Packed context batch from MMTCollate. emb/emb_index and pos/id/mod/role
            determine the context; padding_mask uses True=keep. Optional
            output_mask[sid] contains per-sample availability.
        noisy_outputs : Mapping[int, Tensor]
            Current noisy coefficient-space state, one (B, D_sid) tensor for each
            selected output. Training passes q_sample results and sampling passes
            the current reverse-process iterate.
        diffusion_t : Tensor
            Length-B timestep index vector from DiffusionSchedule, not physical time
            or the chunk position index.

        Returns
        -------
        dict[int, Tensor]
            Objective predictions with matching output IDs and (B, D_sid) shapes.
            In diffusion.training these are compared against schedule.target with
            the target availability mask. In diffusion.sampling they are converted
            by prediction_to_x0_eps and used for the next reverse step. The model
            itself neither generates Gaussian noise nor computes the loss.
        """
        # 1. Expand the packed context into dense hidden slots (B, L, d_model).
        context_tokens = self.tokens(batch)
        device = context_tokens.device
        batch_size = context_tokens.shape[0]

        context_keep = self._context_keep_mask(batch=batch, device=device)
        context_pos = batch["pos"].to(device=device, dtype=torch.long) + 1
        context_entity = self._context_entity_ids(batch=batch, device=device)

        output_mask = batch.get("output_mask")
        if output_mask is not None and not isinstance(output_mask, Mapping):
            raise TypeError("`batch['output_mask']` must be a mapping when provided.")

        # 2. Encode the current diffusion state as an output-token prefix (B, S, d_model).
        output_tokens, output_pos, output_entity, output_keep, output_sids = self._make_output_tokens(
            noisy_outputs=noisy_outputs,
            output_mask=output_mask,
            batch_size=batch_size,
            device=device,
        )

        # Prefix the S requested output tokens in registry order, followed by
        # L context tokens. The first S hidden states feed the denoising heads.
        # Batch masks use True for available tokens; the backbone key-padding
        # mask uses the opposite convention.
        tokens = torch.cat([output_tokens, context_tokens], dim=1)
        keep = torch.cat([output_keep, context_keep], dim=1)
        pos = torch.cat([output_pos, context_pos], dim=1)
        entity = torch.cat([output_entity, context_entity], dim=1)

        # 3. Mix valid condition and output tokens jointly. The output prefix preserves
        # its original column order throughout the backbone.
        h = self.backbone(
            tokens,
            src_key_padding_mask=~keep,
            pos=pos,
            signal_id=entity,
            diffusion_t=diffusion_t,
        )

        # Decode the output prefix only; each linear head restores its signal-specific coefficient dimension.
        preds: dict[int, torch.Tensor] = {}
        for idx, sid in enumerate(output_sids):
            spec = next(spec for spec in self.output_specs if int(spec.signal_id) == int(sid))
            key = canonical_key(spec.role, spec.name)
            preds[int(sid)] = self.output_denoise_heads[key](h[:, idx, :])
        return preds

    def get_token_encoder_state_dict(self) -> dict[str, Any]:
        """Return the context projection and metadata parameter block for checkpoints."""
        return self.tokens.state_dict()

    def load_token_encoder_state_dict(self, state: Mapping[str, Any], strict: bool = True) -> None:
        """Restore the context projection and metadata block with PyTorch strict-key checking when requested."""
        self.tokens.load_state_dict(state, strict=strict)

    def get_backbone_state_dict(self) -> dict[str, Any]:
        """Return timestep embedder and transformer-block parameters for serialization."""
        return self.backbone.state_dict()

    def load_backbone_state_dict(self, state: Mapping[str, Any], strict: bool = True) -> None:
        """Restore the transformer blocks, final normalization and timestep embedding."""
        self.backbone.load_state_dict(state, strict=strict)

    def get_modality_heads_state_dict(self) -> dict[str, Any]:
        """Return the intentionally empty compatibility slot; there is no modality-head computation."""
        return {}

    def load_modality_heads_state_dict(self, state: Mapping[str, Any], strict: bool = True) -> None:
        """Accept the compatibility slot without mutating any trainable parameters."""
        _ = state, strict

    def get_output_adapters_state_dict(self) -> dict[str, Any]:
        """Return a flattened state mapping covering both noisy-output projections and denoising heads."""
        return self.output_adapters.state_dict()

    def load_output_adapters_state_dict(self, state: Mapping[str, Any], strict: bool = True) -> None:
        """Restore either a nested two-block representation or the flat ModuleDict state representation."""
        if ("output_token_projs" in state) or ("output_denoise_heads" in state):
            self.output_token_projs.load_state_dict(state.get("output_token_projs", {}), strict=strict)
            self.output_denoise_heads.load_state_dict(state.get("output_denoise_heads", {}), strict=strict)
            return

        self.output_adapters.load_state_dict(state, strict=strict)
