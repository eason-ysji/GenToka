"""
Latte/DiT-style token backbone for GenToka.

The model processes dense multimodal token sequences of shape ``(B, L, D)``
using full self-attention over valid tokens and timestep-conditioned adaptive
layer normalization.

Unlike a video-grid backbone, this implementation works on arbitrary
multimodal token sequences: the caller (DiffusionMultiModalTransformer)
has already projected signal-specific DCT vectors and embedded position,
signal, modality and role. The same sample-level timestep conditions every
token, including both clean context and noisy output tokens.

    x (B, L, D) -> [AdaLN attention -> AdaLN MLP] x n_layers
                -> final LayerNorm (B, L, D)

There is no change of token order, no pooling, and no prediction in raw
coefficient space. The denoiser's own heads perform the final projection.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Optional

import torch
import torch.nn as nn
from timm.models.vision_transformer import Mlp


# ======================================================================================================================
class TimestepEmbedder(nn.Module):
    """
    Latte/DiT sinusoidal diffusion-timestep embedder.

    Noise-step indices (not seconds) become an embedding of shape (B, hidden_size).
    The fixed sinusoidal features provide a smooth frequency basis, then a
    two-layer SiLU MLP maps that basis into the width expected by AdaLN. For a
    batch of eight and hidden_size=384, the default feature size is 256, so the
    fixed features have shape (8, 256) and the learned output (8, 384).
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        """Create the learned map from frequency_embedding_size fixed features to hidden_size timestep features."""
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = int(frequency_embedding_size)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        """
        Compute fixed cosine/sine features for t shaped (B,) with exponential
        frequencies down to the scale set by max_period. Returns float32 features
        with dim columns (a trailing zero column is used for odd dim). No learned
        parameters or physical time units enter this calculation.
        """
        half = dim // 2
        # Represent the noise step by sine/cosine frequencies before the learned timestep MLP.
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    # ------------------------------------------------------------------------------------------------------------------
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Transform timestep indices (B,) into a learned condition tensor (B, hidden_size)."""
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq)


# ----------------------------------------------------------------------------------------------------------------------
LATTE_TOKEN_PRESETS: dict[str, dict[str, Any]] = {
    "latte-s": {"d_model": 384, "n_layers": 12, "n_heads": 6, "dim_ff": 1536},
}


# ----------------------------------------------------------------------------------------------------------------------
def _normalize_latte_preset_name(name: str) -> str:
    name_key = name.strip().lower().replace("_", "-").replace("/", "-")
    size = name_key.removeprefix("latte").strip("-")
    if size == "s":
        return "latte-s"

    raise ValueError(
        f"Unknown Latte preset {name!r}. Expected one of: "
        f"{', '.join(sorted(LATTE_TOKEN_PRESETS.keys()))}."
    )


# ----------------------------------------------------------------------------------------------------------------------
def resolve_latte_token_backbone_config(backbone_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """
    Resolve the token backbone dimensions and attention settings.

    The input is the backbone subsection of a merged experiment mapping.
    Returns a new dictionary: without preset, explicit fields are unchanged;
    with a preset, the named dimensions and supported attention/AdaLN settings
    override the input. The latte-s preset is width 384, depth 12, six heads,
    and MLP width 1536. Model construction consumes these resolved values.
    """

    resolved = dict(backbone_cfg)
    preset = resolved.get("preset", None)
    if preset is None:
        return resolved

    canonical = _normalize_latte_preset_name(str(preset))
    preset_cfg = dict(LATTE_TOKEN_PRESETS[canonical])
    # The named preset fixes both the model width/depth and attention/modulation choices.
    resolved.update(
        {
            "type": "latte_token",
            "preset": canonical,
            **preset_cfg,
            "dropout": 0.0,
            "block_style": "adaln",
            "init_mode": "zero",
            "attention_mode": "math",
            "token_attention": "full",
            "mlp_ratio": 4.0,
        }
    )
    return resolved


# ----------------------------------------------------------------------------------------------------------------------
def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    Apply DiT/Latte adaptive layer norm modulation.

    x is a normalized (B, L, D) tensor. shift and scale are (B, D) learned
    sample-level conditions, broadcast over L; scale is offset by one so
    zero shift/scale leaves normalized features unchanged.
    """

    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


# ======================================================================================================================
class MaskedSelfAttention(nn.Module):
    """
    Multi-head self-attention with a boolean key padding mask (True denotes padding).

    For x of shape (B, L, D), jointly project Q, K and V then split into
    num_heads with head_dim=D/num_heads. Attention scores have shape
    (B, num_heads, L, L); normalization runs along the final key axis.
    Every valid token may attend to every valid key, irrespective of modality,
    time position or role. True mask entries suppress padded key columns.
    The output also clears padded query rows to keep them out of subsequent
    residual updates. This is explicit math attention, not a causal mask.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        dim: int,
        num_heads: int,
        dropout: float = 0.0,
        qkv_bias: bool = True,
    ) -> None:
        """Set head width, inverse-square-root attention scaling, joint QKV projection and probability/output dropout."""
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"`dim` ({dim}) must be divisible by `num_heads` ({num_heads}).")

        self.num_heads = int(num_heads)
        self.head_dim = int(dim) // int(num_heads)
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)

    # ------------------------------------------------------------------------------------------------------------------
    def forward(self, x: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Run masked self-attention.

        Parameters
        ----------
        x : torch.Tensor
            Token tensor, shape ``(B, L, D)``.
        src_key_padding_mask : Optional[torch.Tensor]
            Boolean tensor of shape ``(B, L)`` where True means PAD. PAD keys
            are not attended to; PAD query outputs are zeroed before return.

        Returns
        -------
        torch.Tensor
            Contextualized tokens, same (B, L, D) layout as x. For example with
            D=384 and six heads, Q/K/V each have 64 features per head and the
            combined projection has 1152 features per token. No per-signal widths
            remain at this stage.
        """

        bsz, seq_len, dim = x.shape
        # Split the joint projection into Q, K and V tensors of shape (B, heads, L, head_dim).
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4).contiguous()
        q, k, v = qkv.unbind(dim=0)

        # 1. Form dense scaled head-wise pair scores (B, heads, L, L).
        attn = (q @ k.transpose(-2, -1)) * self.scale
        # Exclude padded keys from the attention softmax for every query and head.
        if src_key_padding_mask is not None:
            key_mask = src_key_padding_mask.to(device=x.device, dtype=torch.bool)
            attn = attn.masked_fill(key_mask[:, None, None, :], torch.finfo(attn.dtype).min)

        # 2. Normalize over keys and read weighted values; restore the hidden width.
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(bsz, seq_len, dim)
        out = self.proj_drop(self.proj(out))

        # Clear padded query states too, since a key mask alone does not eliminate them.
        if src_key_padding_mask is not None:
            out = out.masked_fill(key_mask.unsqueeze(-1), 0.0)

        return out


# ======================================================================================================================
class LatteTokenBlock(nn.Module):
    """
    Latte adaptive-layer-norm transformer block over an arbitrary token sequence.

    Both sublayers normalize their input without learned static affine terms.
    The condition c has shape (B, D); a SiLU/linear mapping gives (B, 6*D),
    split into shift, scale and residual gate separately for attention and MLP.

        x <- x + gate_msa * Attention(modulate(norm1(x)))
        x <- x + gate_mlp * MLP(modulate(norm2(x)))

    Each gate is a per-feature multiplier rather than an attention mask.
    If the modulation projection is zero-initialized, both residual updates
    are initially zero; valid tokens pass through the block unchanged.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        """Construct non-affine LayerNorm, math attention, approximate-GELU MLP and six-way timestep modulation."""
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = MaskedSelfAttention(
            dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            qkv_bias=True,
        )
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(
            in_features=hidden_size,
            hidden_features=mlp_hidden_dim,
            act_layer=approx_gelu,
            drop=dropout,
        )
        # Two AdaLN sublayers each consume their own shift, scale and residual gate.
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor(B, L, D)
            Input sequence in common hidden width D.
        c : Tensor(B, D)
            Learned diffusion-timestep condition from TimestepEmbedder.
        src_key_padding_mask : BoolTensor(B, L) or None
            True for PAD. Both residual paths use the same sequence layout.

        Returns a (B, L, D) tensor with padded rows explicitly zeroed. MLP is
        tokenwise while attention mixes tokens, and both use the same timestep
        but distinct shift/scale/gate vectors.
        """
        # One condition vector per sample supplies shift, scale and residual
        # gate for each sublayer; these parameters are broadcast across tokens.
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)

        # 1. Adaptive pre-normalization and gated cross-token update.
        x = x + gate_msa.unsqueeze(1) * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa),
            src_key_padding_mask=src_key_padding_mask,
        )
        # 2. Adaptive pre-normalization and gated tokenwise update.
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))

        # Mask again after both residual updates because the MLP can introduce nonzero padded states.
        if src_key_padding_mask is not None:
            x = x.masked_fill(src_key_padding_mask.to(device=x.device, dtype=torch.bool).unsqueeze(-1), 0.0)

        return x


# ======================================================================================================================
class LatteTokenBackbone(nn.Module):
    """
    Latte/DiT token backbone conditioned on diffusion timesteps.

    This class owns the sequence-level transformer but not the codec or
    output projections. The denoiser builds a prefix of S requested signals
    and a suffix of L conditioning chunks, and the backbone preserves those
    S+L token slots.

    Parameters
    ----------
    d_model : int
        Common token/condition width, divisible by n_heads.
    n_heads : int
        Number of self-attention heads.
    dim_ff : int
        Requested hidden size of the tokenwise feed-forward MLP.
    n_layers : int
        Number of stacked adaptive-normalization blocks.
    dropout : float
        Dropout probability applied inside attention and MLP.
    conditioning, attention_mode, token_attention, block_style, init_mode : str
        Supported release tuple is timestep/math/full/adaln/zero.

    Initialization gives zero gates to each residual branch, but the final
    LayerNorm is still applied to the last token states. Padding slots are
    cleared within each block, and final LayerNorm has no affine bias.
    With B=4, S=3, L=12 and D=384, an input (4, 15, 384), padding mask
    (4, 15) and timestep vector (4,) produce output (4, 15, 384).
    DiffusionMultiModalTransformer reads the first three hidden slots and
    maps each to its own objective vector; the backbone is independent of
    whether the objective denotes epsilon, x0 or velocity.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_ff: int,
        n_layers: int,
        dropout: float,
        conditioning: str = "timestep",
        attention_mode: str = "math",
        token_attention: str = "full",
        block_style: str = "adaln",
        init_mode: str = "zero",
    ) -> None:
        """Validate supported architecture choices and assemble timestep embedder, n_layers residual blocks and the final non-affine normalization."""
        super().__init__()
        if attention_mode != "math":
            raise ValueError("LatteTokenBackbone currently supports only attention_mode='math'.")

        self.d_model = int(d_model)
        self.conditioning = str(conditioning).lower()
        self.token_attention = str(token_attention).lower()
        self.block_style = str(block_style).lower()
        self.init_mode = str(init_mode).lower()
        mlp_ratio = float(dim_ff) / float(d_model)

        if (self.token_attention, self.block_style, self.init_mode, self.conditioning) != ("full", "adaln", "zero", "timestep"):
            raise ValueError("GenToka uses full attention and zero-initialized timestep AdaLN blocks.")

        self.blocks = nn.ModuleList(
            [
                LatteTokenBlock(
                    hidden_size=d_model,
                    num_heads=n_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)

        self.t_embedder = TimestepEmbedder(d_model)
        self._initialize_weights()

    # ------------------------------------------------------------------------------------------------------------------
    def _initialize_weights(self) -> None:
        """
        Apply Xavier initialization to linear weights and zero biases, then
        specialize the AdaLN gates and timestep MLP. Since the output heads are
        outside this backbone, these initialization rules affect only hidden
        sequence processing, not the individual denoising head weights.
        """
        def _basic_init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        if self.init_mode not in {"zero", "standard"}:
            raise ValueError("`init_mode` must be either 'zero' or 'standard'.")

        # Zero the AdaLN modulation layer so valid tokens initially pass
        # through the residual blocks unchanged (before final_norm).
        if self.init_mode == "zero":
            for block in self.blocks:
                if hasattr(block, "adaLN_modulation"):
                    nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                    nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        if self.t_embedder is not None:
            nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
            nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

    # ------------------------------------------------------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None,
        signal_id: Optional[torch.Tensor] = None,
        role: Optional[torch.Tensor] = None,
        diffusion_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Transform (B, L, D) tokens using per-sample diffusion timesteps.

        The boolean key-padding mask is (B, L), with True for excluded slots.
        Position, signal and role information is embedded before this backbone;
        the current full-attention path does not use the separate pos, signal_id
        or role arguments to restrict token-to-token attention.

        Returns a tensor with the same shape and order as x. diffusion_t must be
        provided, with one schedule index per row; each block receives a learned
        condition (B, D). The mask shape follows the combined output/context token
        layout, and does not express physical-time causality.
        """
        if diffusion_t is None:
            raise ValueError("GenToka requires diffusion_t.")
        if x.ndim != 3:
            raise ValueError(f"Expected (batch, tokens, width), got {tuple(x.shape)}.")
        # Every block receives the per-sample diffusion-time condition and preserves the same token mask.
        for block in self.blocks:
            condition = self.t_embedder(diffusion_t.to(device=x.device))
            x = block(x, condition, src_key_padding_mask=src_key_padding_mask)
        return self.final_norm(x)
