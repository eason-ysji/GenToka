"""
mmt.train.scheduler

Optimizer + LR schedule helpers.

This module is intentionally *simple* and stage-driven.

Expected (validated) stage config fields
---------------------------------------
optimizer:
  lr:
    token_encoder: float
    backbone: float
    modality_heads: float
    output_adapters: float
  wd:
    token_encoder: float
    backbone: float
    modality_heads: float
    output_adapters: float

The validator is expected to already:
  • apply lr/wd inheritance (e.g., token_encoder inherits from backbone when null)
  • apply freeze policies by setting lr=0 and wd=0 for frozen blocks (optional), *and/or* the caller will apply
    requires_grad=False via apply_stage_freeze_policy.

Design choices
--------------
- **No per-batch LR toggling**. The loss is already masked by `output_mask`, so missing outputs do not contribute
  gradients.
- Param groups are 4 coarse blocks: token_encoder, backbone, modality_heads, output_adapters. This keeps the optimizer
  state compact and avoids brittle per-output bookkeeping.

"""

from __future__ import annotations

import math
from typing import Optional, Iterable

import torch
import torch.nn as nn

from mmt.constants import FLOAT_STABILITY_EPS


# ----------------------------------------------------------------------------------------------------------------------
def _set_trainable(module: nn.Module | torch.Tensor, flag: bool) -> None:
    """Set requires_grad=flag for all parameters of a module."""
    if isinstance(module, torch.Tensor):
        return
    for p in module.parameters():
        p.requires_grad = flag


# ----------------------------------------------------------------------------------------------------------------------
def _flatten_params(
    modules: Iterable[nn.Module] | Iterable[torch.Tensor],
) -> list[nn.Parameter]:
    """Return a flat list of parameters from a list/iterable of modules."""
    params: list[nn.Parameter] = []
    for m in modules:
        if isinstance(m, nn.Module):
            params.extend(list(m.parameters()))
    return params


# ----------------------------------------------------------------------------------------------------------------------
def build_param_groups(  # NOSONAR - Ignore cognitive complexity
    model: nn.Module,
    *,
    lr_token_encoder: float,
    wd_token_encoder: float,
    lr_backbone: float,
    wd_backbone: float,
    lr_modality_heads: float,
    wd_modality_heads: float,
    lr_output_adapters: float,
    wd_output_adapters: float,
) -> list[dict]:
    """
    Build optimizer parameter groups for four coarse blocks:

      • token_encoder   (model.tokens)
      • backbone        (model.backbone)
      • modality_heads  (all heads in model.modality_heads)
      • output_adapters (all adapters in model.output_adapters)

    Notes
    -----
    - Frozen params (requires_grad=False) are allowed in groups; PyTorch optimizers skip params with grad=None during
      step().
    - group_type is used by logging utilities (e.g., backbone_lr()).

    Raises
    ------
    AttributeError
        If `model` does not expose attributes "tokens", "backbone", "modality_heads", or "output_adapters".
    RuntimeError
        `model.backbone` has no parameters.

    Each group corresponds to a coarse checkpoint block, with its own LR and
    weight-decay values; frozen parameters remain in the groups.
    For GenToka modality_heads is an empty compatibility slot; output_adapters
    contains both noisy-input projections and denoising heads.
    """

    # Optimizer groups follow the same block boundaries as the checkpoint format.
    for attribute in ["tokens", "backbone", "modality_heads", "output_adapters"]:
        if not hasattr(model, attribute):
            raise AttributeError(f"Model must expose .{attribute}.")

    groups: list[dict] = []

    # ..................................................................................................................
    # Token encoder
    # ..................................................................................................................

    tokens_module = getattr(model, "tokens")
    if isinstance(tokens_module, nn.Module):
        tok_params = list(tokens_module.parameters())
    else:
        tok_params = []
    if tok_params:
        groups.append(
            {
                "params": tok_params,
                "lr": float(lr_token_encoder),
                "weight_decay": float(wd_token_encoder),
                "group_type": "token_encoder",
            }
        )

    # ..................................................................................................................
    # Backbone
    # ..................................................................................................................

    backbone_module = getattr(model, "backbone")
    if isinstance(backbone_module, nn.Module):
        back_params = list(backbone_module.parameters())
        if not back_params:
            raise RuntimeError("`model.backbone` has no parameters.")

        groups.append(
            {
                "params": back_params,
                "lr": float(lr_backbone),
                "weight_decay": float(wd_backbone),
                "group_type": "backbone",
            }
        )

    # ..................................................................................................................
    # Modality heads (single group)
    # ..................................................................................................................

    modality_heads = getattr(model, "modality_heads")
    if isinstance(modality_heads, nn.ModuleDict):
        mh_params = _flatten_params(modality_heads.values())
    else:
        mh_params = []
    if mh_params:
        groups.append(
            {
                "params": mh_params,
                "lr": float(lr_modality_heads),
                "weight_decay": float(wd_modality_heads),
                "group_type": "modality_heads",
            }
        )

    # ..................................................................................................................
    # Output adapters (single group)
    # ..................................................................................................................

    output_adapters = getattr(model, "output_adapters")
    if isinstance(output_adapters, nn.ModuleDict):
        oa_params = _flatten_params(output_adapters.values())
    else:
        oa_params = []
    if oa_params:
        groups.append(
            {
                "params": oa_params,
                "lr": float(lr_output_adapters),
                "weight_decay": float(wd_output_adapters),
                "group_type": "output_adapters",
            }
        )

    # ..................................................................................................................
    # Return
    # ..................................................................................................................

    return groups


# ----------------------------------------------------------------------------------------------------------------------
def build_optimizer_and_scheduler(
    model: nn.Module,
    *,
    lr_token_encoder: float,
    wd_token_encoder: float,
    lr_backbone: float,
    wd_backbone: float,
    lr_modality_heads: float,
    wd_modality_heads: float,
    lr_output_adapters: float,
    wd_output_adapters: float,
    total_steps: int,
    warmup_steps: int,
    use_adamw: bool,
    backbone_warmup_steps: int = 0,
) -> tuple[torch.optim.Optimizer, Optional[torch.optim.lr_scheduler.LambdaLR]]:
    """
    Build optimizer and warmup+cosine scheduler.

    Scheduler definition
    --------------------
    - linear warmup from ~0 to 1 over warmup_steps
    - cosine decay from 1 to 0 over remaining steps
    - optional extra linear ramp (0→1) on the backbone group over backbone_warmup_steps

    The schedule advances by optimizer updates, not by native windows,
    diffusion noise indices or individual microbatches. Warmup length and
    total steps are resolved from the stage's planned optimizer-step budget.
    The returned optimizer and scheduler objects are saved by save_latest
    so a strict same-run resume preserves their progress.
    """

    # ..................................................................................................................
    def base_lr_lambda(step: int) -> float:
        """Return the LR multiplier for a given step: linear warmup followed by cosine decay."""

        step = max(0, int(step))

        # Warmup
        if (warmup_steps > 0) and (step < warmup_steps):
            # Avoid exact 0 multiplier (can break some schedulers / logs)
            return max(FLOAT_STABILITY_EPS, step / float(warmup_steps))

        # Cosine with floor (set min_lr_ratio to 0 to have no floor)
        min_lr_ratio = 0.0
        denom = max(1, total_steps - warmup_steps)
        progress = (step - warmup_steps) / float(denom)
        progress = min(max(progress, 0.0), 1.0)

        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))  # in [0, 1]

        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    def backbone_lr_lambda(step: int) -> float:
        multiplier = base_lr_lambda(step)
        bb_warmup = int(backbone_warmup_steps)
        if bb_warmup > 0 and step < bb_warmup:
            ramp = max(FLOAT_STABILITY_EPS, step / float(bb_warmup))
            return multiplier * ramp
        return multiplier

    # ..................................................................................................................

    param_groups = build_param_groups(
        model=model,
        lr_token_encoder=lr_token_encoder,
        wd_token_encoder=wd_token_encoder,
        lr_backbone=lr_backbone,
        wd_backbone=wd_backbone,
        lr_modality_heads=lr_modality_heads,
        wd_modality_heads=wd_modality_heads,
        lr_output_adapters=lr_output_adapters,
        wd_output_adapters=wd_output_adapters,
    )

    OptimClass = torch.optim.AdamW if use_adamw else torch.optim.Adam  # NOSONAR # noqa - Ignore lowercase warning
    optimizer = OptimClass(param_groups, betas=(0.9, 0.999), eps=1e-8)

    total_steps = int(total_steps)
    warmup_steps = int(warmup_steps)
    backbone_warmup_steps = int(backbone_warmup_steps)

    if total_steps <= 0:
        return optimizer, None

    # Only the backbone group receives the extra ramp when a stage explicitly requests it.
    use_backbone_ramp = backbone_warmup_steps > 0 and float(lr_backbone) > 0.0
    if use_backbone_ramp:
        lr_lambdas = [
            backbone_lr_lambda if group.get("group_type") == "backbone" else base_lr_lambda
            for group in param_groups
        ]
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambdas)
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, base_lr_lambda)

    return optimizer, scheduler


# ----------------------------------------------------------------------------------------------------------------------
def apply_stage_freeze_policy(
    model: nn.Module,
    *,
    freeze_token_encoder: bool,
    freeze_backbone: bool,
    freeze_modality_heads: bool,
    freeze_output_adapters: bool,
) -> None:
    """
    Freeze/unfreeze whole blocks at the beginning of a stage.

    Called at the beginning of a training stage before construction of new
    optimizer parameter groups. Each flag acts on all parameters of its
    corresponding model block, via requires_grad, rather than changing the
    model topology or checkpoint representation.
    """

    # Set requires_grad according to the stage policy independently of the configured group learning rates.
    if hasattr(model, "tokens"):
        _set_trainable(module=model.tokens, flag=(not freeze_token_encoder))  # type: ignore[arg-type]

    if hasattr(model, "backbone"):
        _set_trainable(module=model.backbone, flag=(not freeze_backbone))  # type: ignore[arg-type]

    if hasattr(model, "modality_heads"):
        for head in model.modality_heads.values():  # type: ignore[attr-defined]
            _set_trainable(module=head, flag=(not freeze_modality_heads))  # type: ignore[arg-type]

    if hasattr(model, "output_adapters"):
        for adp in model.output_adapters.values():  # type: ignore[attr-defined]
            _set_trainable(module=adp, flag=(not freeze_output_adapters))  # type: ignore[arg-type]
