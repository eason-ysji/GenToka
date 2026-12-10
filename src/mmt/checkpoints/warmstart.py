"""
Warm-start (overlap) loading utilities for GenToka checkpoints.

This module implements *partial checkpoint loading* used to initialize a model from a previous run when the
architecture is compatible but not identical (e.g., new or removed signals).

Key behavior
------------
- By default, loads parameters only when *both key and tensor shape match*.
- An optional token-encoder transfer manifest can safely remap numeric signal-ID embeddings and protect per-signal
  projections with codec-contract fingerprints.
- Never overwrites mismatched or missing parameters (they remain randomly initialized).
- Does NOT restore optimizer, scheduler, RNG, or training state.
- Uses checkpoints/latest by default.

In addition to loading, the module provides detailed component-level logging (reused / initialized / incompatible /
removed) for token projections and output adapters, making warm-start behavior explicit and auditable.

This functionality is intended for pretraining → finetuning or cross-task initialization, not for strict training
resume.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn

from .io import torch_load, resolve_checkpoint_dir
import logging


# ----------------------------------------------------------------------------------------------------------------------

logger = logging.getLogger("mmt.WarmStart")


# ======================================================================================================================
# Token-encoder semantic transfer planning
# ======================================================================================================================


_ID_EMBEDDING_KEY = "id_embed.weight"


# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TokenEncoderTransferManifest:
    """
    Describe the semantic contracts required for token-encoder warm-start.

    Numeric signal IDs are registry-local. ``source_id_keys`` and ``target_id_keys`` must therefore list canonical
    signal keys (normally ``"role:name"``) in exact numeric-ID row order. When both are present, matching signal rows
    are remapped by canonical key and any trailing non-signal rows are
    copied by trailing-row position. When either registry is unavailable, ``id_embed`` is rejected by default instead
    of being loaded merely because its tensor shape happens to match.

    Projection weights can have equal shapes while representing different encoded feature spaces. To guard against
    that case, provide one or both codec-fingerprint mappings. Once this guard is active, a projection is reusable
    only when its canonical key has the same fingerprint on both sides. A fingerprint should cover every property
    that changes feature semantics: encoder kind/version, parameters, basis/order, normalization, and output layout.

    Omitting the manifest intentionally falls back to key-and-shape overlap.

    Parameters
    ----------
    source_id_keys : Sequence[str] | None
        Source canonical signal keys in numeric-ID row order, excluding trailing special rows.
    target_id_keys : Sequence[str] | None
        Target canonical signal keys in numeric-ID row order, excluding trailing special rows.
    source_codec_fingerprints : Mapping[str, str] | None
        Source codec fingerprints keyed by canonical projection key.
    target_codec_fingerprints : Mapping[str, str] | None
        Target codec fingerprints keyed by canonical projection key.
    trailing_special_id_rows : int | None
        Expected number of non-signal rows after the registry-addressed ID rows on both sides. If omitted, zero or one
        row is inferred; larger counts require an
        explicit value so an incomplete signal registry cannot be mistaken for special rows.
    excluded_keys : Sequence[str]
        Exact token-encoder state keys that must not be transferred.
    allow_unsafe_numeric_id_embed : bool
        Explicit escape hatch restoring shape-only loading for ``id_embed`` when registry metadata is unavailable.
        This should remain False for cross-task transfer.
    allow_unverified_projections : bool
        If True, projections missing a fingerprint on either side may still use shape-overlap loading. Known
        fingerprint mismatches are always rejected.

    Projection parameters use stable role:name keys but id_embed rows use
    the source registry's numeric order. The manifest supplies the semantic
    row keys and, when available, codec fingerprints to distinguish
    equal-width vectors with different coefficient meaning. Its exclusions
    and compatibility flags make transfer decisions auditable.
    """

    source_id_keys: Sequence[str] | None = None
    target_id_keys: Sequence[str] | None = None
    source_codec_fingerprints: Mapping[str, str] | None = None
    target_codec_fingerprints: Mapping[str, str] | None = None
    trailing_special_id_rows: int | None = None
    excluded_keys: Sequence[str] = ()
    allow_unsafe_numeric_id_embed: bool = False
    allow_unverified_projections: bool = False


# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TokenEncoderTransferPlan:
    """A filtered/remapped token-encoder state and its audit information."""

    state_dict: dict[str, Any]
    rejected_keys: dict[str, str]
    remapped_id_keys: tuple[str, ...] = ()
    copied_special_id_rows: int = 0
    id_embedding_strategy: str = "legacy_shape_overlap"


# ----------------------------------------------------------------------------------------------------------------------
def _validated_id_keys(keys: Sequence[str], *, label: str) -> tuple[str, ...]:
    """Normalize and validate a numeric-ID registry sequence."""

    if isinstance(keys, (str, bytes)):
        raise TypeError(f"{label} must be a sequence of canonical keys, not a single string.")
    if any(not isinstance(key, str) for key in keys):
        raise TypeError(f"{label} must contain only string canonical signal keys.")
    normalized = tuple(keys)
    if any(not key for key in normalized):
        raise ValueError(f"{label} contains an empty canonical signal key.")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{label} must contain unique canonical signal keys in numeric-ID order.")
    return normalized


# ----------------------------------------------------------------------------------------------------------------------
def _remap_id_embedding(
    loaded: Any,
    current: Any,
    *,
    source_id_keys: Sequence[str],
    target_id_keys: Sequence[str],
    trailing_special_id_rows: int | None,
) -> tuple[torch.Tensor | None, tuple[str, ...], int, str | None]:
    """Remap registry-local ID rows by canonical key while retaining unmatched target initialization."""

    if not (isinstance(loaded, torch.Tensor) and isinstance(current, torch.Tensor)):
        return None, (), 0, "source or target id embedding is not a tensor"
    if loaded.ndim != 2 or current.ndim != 2:
        return None, (), 0, "source or target id embedding is not rank 2"
    if loaded.shape[1] != current.shape[1]:
        return None, (), 0, "source and target id embedding dimensions differ"

    source_keys = _validated_id_keys(source_id_keys, label="source_id_keys")
    target_keys = _validated_id_keys(target_id_keys, label="target_id_keys")
    source_special_rows = int(loaded.shape[0]) - len(source_keys)
    target_special_rows = int(current.shape[0]) - len(target_keys)
    if source_special_rows < 0 or target_special_rows < 0:
        return None, (), 0, "registry contains more signal keys than id embedding rows"
    if source_special_rows != target_special_rows:
        return None, (), 0, "source and target trailing special-row counts differ"
    if trailing_special_id_rows is None:
        if source_special_rows not in {0, 1}:
            return None, (), 0, "registry is incomplete or trailing_special_id_rows must be declared explicitly"
    elif isinstance(trailing_special_id_rows, bool) or not isinstance(trailing_special_id_rows, int):
        return None, (), 0, "trailing_special_id_rows must be a non-negative integer"
    elif trailing_special_id_rows < 0:
        return None, (), 0, "trailing_special_id_rows must be a non-negative integer"
    elif source_special_rows != trailing_special_id_rows:
        return None, (), 0, "id embedding rows do not match the declared trailing_special_id_rows contract"

    # Start from target initialization, replacing only rows whose role/name keys are shared.
    remapped = current.detach().clone()
    source_for_copy = loaded.detach().to(device=remapped.device, dtype=remapped.dtype)
    source_index = {key: row for row, key in enumerate(source_keys)}
    remapped_keys: list[str] = []
    for target_row, key in enumerate(target_keys):
        source_row = source_index.get(key)
        if source_row is None:
            continue
        remapped[target_row].copy_(source_for_copy[source_row])
        remapped_keys.append(key)

    if source_special_rows:
        remapped[-source_special_rows:].copy_(source_for_copy[-source_special_rows:])

    return remapped, tuple(remapped_keys), source_special_rows, None


# ----------------------------------------------------------------------------------------------------------------------
def _projection_rejection_reason(key: str, manifest: TokenEncoderTransferManifest) -> str | None:
    """Return a codec-contract rejection reason for one projection state key, if any."""

    component = _extract_token_proj_component(key)
    if component is None:
        return None

    source_fingerprints = manifest.source_codec_fingerprints
    target_fingerprints = manifest.target_codec_fingerprints
    if source_fingerprints is None and target_fingerprints is None:
        return None

    # Equal tensor dimensions alone do not prove that a projection sees the same DCT coefficient ordering.
    source_fingerprint = None if source_fingerprints is None else source_fingerprints.get(component)
    target_fingerprint = None if target_fingerprints is None else target_fingerprints.get(component)
    if source_fingerprint is None or target_fingerprint is None:
        if manifest.allow_unverified_projections:
            return None
        return f"codec fingerprint missing for projection {component!r}"
    if not isinstance(source_fingerprint, str) or not isinstance(target_fingerprint, str):
        return f"codec fingerprint is not a string for projection {component!r}"
    if not source_fingerprint or not target_fingerprint:
        return f"codec fingerprint is empty for projection {component!r}"
    if source_fingerprint != target_fingerprint:
        return f"codec fingerprint mismatch for projection {component!r}"
    return None


# ----------------------------------------------------------------------------------------------------------------------
def plan_token_encoder_transfer(
    loaded: Mapping[str, Any],
    current: Mapping[str, Any],
    manifest: TokenEncoderTransferManifest | None = None,
) -> TokenEncoderTransferPlan:
    """
    Plan a token-encoder transfer without mutating the model.

    Passing ``manifest=None`` intentionally reproduces the historical key-and-shape overlap filter. Passing a
    manifest activates safe numeric-ID handling; codec protection activates when at least one codec-fingerprint map is
    present.

    Inputs are source checkpoint and current initialized target state
    dictionaries. First remove explicit exclusions and incompatible codec
    projections, then check key/shape overlap for ordinary parameters.
    Handle the numeric-ID embedding independently: copy shared canonical
    signal rows into a clone of the target table when registry maps are
    available, preserve target-only rows, and reject unsafe transfer unless
    the explicit compatibility option allows it. Return the filtered state,
    rejection reasons and row-remapping diagnostics without loading the
    model. For example if source sid 0 denotes input:A and target sid 3
    denotes input:A, the row copies to index 3 rather than index 0.
    """

    if manifest is None:
        return TokenEncoderTransferPlan(
            state_dict=_filter_overlap_state(loaded=loaded, current=current),
            rejected_keys={},
        )

    # Filter semantic exclusions before checking tensor-shape compatibility.
    rejected: dict[str, str] = {}
    excluded = {str(key) for key in manifest.excluded_keys}
    eligible: dict[str, Any] = {}
    for key, value in loaded.items():
        if key in excluded:
            rejected[key] = "explicitly excluded by transfer manifest"
            continue
        if key.startswith("id_embed."):
            # Numeric-ID state is handled as one semantic unit below.
            continue
        projection_reason = _projection_rejection_reason(key, manifest)
        if projection_reason is not None:
            rejected[key] = projection_reason
            continue
        eligible[key] = value

    overlap = _filter_overlap_state(loaded=eligible, current=current)
    remapped_id_keys: tuple[str, ...] = ()
    copied_special_rows = 0

    # ID embeddings need row-level remapping because numeric identifiers are registry-local.
    loaded_id = loaded.get(_ID_EMBEDDING_KEY)
    current_id = current.get(_ID_EMBEDDING_KEY)
    if _ID_EMBEDDING_KEY in excluded:
        rejected[_ID_EMBEDDING_KEY] = "explicitly excluded by transfer manifest"
        id_strategy = "rejected_explicitly"
    elif loaded_id is None:
        id_strategy = "absent_in_source"
    elif current_id is None:
        rejected[_ID_EMBEDDING_KEY] = "target token encoder has no id embedding"
        id_strategy = "rejected_target_missing"
    elif manifest.source_id_keys is not None and manifest.target_id_keys is not None:
        remapped, remapped_id_keys, copied_special_rows, error = _remap_id_embedding(
            loaded_id,
            current_id,
            source_id_keys=manifest.source_id_keys,
            target_id_keys=manifest.target_id_keys,
            trailing_special_id_rows=manifest.trailing_special_id_rows,
        )
        if error is None and remapped is not None:
            overlap[_ID_EMBEDDING_KEY] = remapped
            id_strategy = "canonical_key_remap"
        else:
            rejected[_ID_EMBEDDING_KEY] = str(error)
            id_strategy = "rejected_invalid_registry_contract"
    elif manifest.allow_unsafe_numeric_id_embed:
        unsafe_overlap = _filter_overlap_state(
            loaded={_ID_EMBEDDING_KEY: loaded_id},
            current=current,
        )
        if _ID_EMBEDDING_KEY in unsafe_overlap:
            overlap[_ID_EMBEDDING_KEY] = unsafe_overlap[_ID_EMBEDDING_KEY]
            id_strategy = "unsafe_shape_overlap"
        else:
            rejected[_ID_EMBEDDING_KEY] = "numeric id embedding does not have a matching target shape"
            id_strategy = "rejected_shape_mismatch"
    else:
        rejected[_ID_EMBEDDING_KEY] = "source and target numeric-ID registries are both required for safe transfer"
        id_strategy = "rejected_registry_unavailable"

    for key in loaded:
        if key.startswith("id_embed.") and key != _ID_EMBEDDING_KEY:
            rejected.setdefault(key, "unsupported numeric-ID embedding state key")

    return TokenEncoderTransferPlan(
        state_dict=overlap,
        rejected_keys=rejected,
        remapped_id_keys=remapped_id_keys,
        copied_special_id_rows=copied_special_rows,
        id_embedding_strategy=id_strategy,
    )


# ======================================================================================================================
# Warm-start overlap loading
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def _filter_overlap_state(loaded: Mapping[str, Any], current: Mapping[str, Any]) -> dict[str, Any]:
    """
    Filter items in input loaded state.

    Parameters
    ----------
    loaded : Mapping[str, Any]
        Input loaded state mapping to be filtered.
    current : current: Mapping[str, Any]
        Reference mapping for filtering. Items in `loaded` but not in `current`, items in `loaded` with different shape
        in `current`, and items in `loaded` with different type in `current`, will be filtered out.

    Returns
    -------
    dict[str, Any]
        Dictionary with filtered loaded items.

    """

    # Only tensors present under the same name and shape can be loaded by the generic overlap path.
    out = {}
    for k, v in loaded.items():
        if k not in current:
            continue
        if not (isinstance(v, torch.Tensor) and isinstance(current[k], torch.Tensor)):
            continue
        if v.shape != current[k].shape:
            continue
        out[k] = v

    return out


# ----------------------------------------------------------------------------------------------------------------------
def _flatten_nested_state_dict(state: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten one-level nested checkpoint blocks such as diffusion output adapters."""

    # Flatten block-local state for uniform component-level diagnostics.
    out: dict[str, Any] = {}
    for key, value in state.items():
        if isinstance(value, Mapping):
            for sub_key, sub_value in value.items():
                out[f"{key}.{sub_key}"] = sub_value
        else:
            out[str(key)] = value
    return out


# ----------------------------------------------------------------------------------------------------------------------
def _format_name_list(names: Sequence[str] | set[str] | list[str], *, max_items: int = 20) -> str:
    """
    Format a possibly-long list for logs.

    Parameters
    ----------
    names : Sequence[str] | set[str] | list[str]
        A sequence of names to be formated as string.
    max_items : int
        Maximum number of items for formatting.

    Returns
    -------
    str
        Formatted list in str format for logs.

    """

    names = sorted(set(names))
    if len(names) <= max_items:
        return "[" + ", ".join(names) + "]"
    head = names[:max_items]

    return "[" + ", ".join(head) + f", ... (+{len(names) - max_items} more)]"


# ----------------------------------------------------------------------------------------------------------------------
def _extract_token_proj_component(key: str) -> Optional[str]:
    """
    Extract TokenEncoder per-signal projection component from a state_dict key.

    Expected patterns include:
      - "proj_layers.<something>.<param>"
    Where <something> is often like:
      - "input:pf_active-coil_current"
      - "output:pf_active-solenoid_current"

    Parameters
    ----------
    key : str
        Input state_dict key used for extraction of token projection component.

    Returns
    -------
    Optional[str]
        Extracted token projection component in str format, or None if not possible.

    """

    if not key.startswith("proj_layers."):
        return None

    rest = key[len("proj_layers.") :]  # E.g., "proj_layers.output:pf_active-coil_current.weight"
    comp = rest.split(sep=".", maxsplit=1)[0]  # "output:pf_active-coil_current"

    return comp or None


# ----------------------------------------------------------------------------------------------------------------------
def _extract_output_adapter_component(key: str) -> Optional[str]:
    """
    Extract output adapter name from a key in the *output_adapters* state_dict.

    Note: model.get_output_adapters_state_dict() is typically scoped, so keys look like:
      - "<adapter_key>.weight"
      - "<adapter_key>.bias"

    Parameters
    ----------
    key : str
        Input state_dict key used for extraction of output adapter name.

    Returns
    -------
    Optional[str]
        Extracted output adapter name in str format, or None if not possible.

    """

    if not key:
        return None

    return key.split(sep=".", maxsplit=1)[0]  # "<adapter_key>"


# ----------------------------------------------------------------------------------------------------------------------
def _component_sets(
    loaded_sd: Mapping[str, Any], current_sd: Mapping[str, Any], *, extractor: Callable
) -> dict[str, set[str]]:
    """
    Compute component-level categories (reused / initialized / incompatible / removed) based on state_dict keys and
    tensor shapes.

    Definitions
    -----------
    reused:
        Component exists in both checkpoint and current model AND all common tensor parameters match in shape (i.e., no
        shape mismatches for that component).
        (Example: Linear weight+bias both match.)

    incompatible:
        Component exists in both, but at least one common tensor parameter has a shape mismatch (even if others match).
        This avoids reporting "reused" when only bias matches but weight does not.

    initialized:
        Component exists only in current model (not in checkpoint).

    removed:
        Component exists only in checkpoint (not in current model).

    Parameters
    ----------
    loaded_sd : Mapping[str, Any]
        Loaded state_dict mapping.
    current_sd : Mapping[str, Any]
        Current state_dict mapping.
    extractor : Callable
        Target function for component extraction.

    Returns
    -------
    dict[str, set[str]]
        Dictionary with resulting components in ["reused", "initialized", "incompatible", "removed"] categories and
        "shape_mismatch" information.

    """

    loaded_keys = [k for k in loaded_sd.keys() if extractor(k) is not None]
    current_keys = [k for k in current_sd.keys() if extractor(k) is not None]

    loaded_comps = {extractor(k) for k in loaded_keys}
    current_comps = {extractor(k) for k in current_keys}

    present_in_both = loaded_comps & current_comps
    removed_comps = loaded_comps - current_comps
    initialized_comps = current_comps - loaded_comps

    common_keys = set(loaded_keys) & set(current_keys)

    # Track, per component, whether we saw any matching/mismatching tensor params.
    comp_has_match: dict[str, bool] = dict.fromkeys(present_in_both, False)
    comp_has_mismatch: dict[str, bool] = dict.fromkeys(present_in_both, False)

    for k in common_keys:
        comp = extractor(k)
        if (comp is None) or (comp not in present_in_both):
            continue

        v_old = loaded_sd.get(k)
        v_new = current_sd.get(k)
        if not (isinstance(v_old, torch.Tensor) and isinstance(v_new, torch.Tensor)):
            continue

        if v_old.shape == v_new.shape:
            comp_has_match[comp] = True
        else:
            comp_has_mismatch[comp] = True

    # Components with any mismatch are incompatible, even if some params match.
    incompatible_comps = {c for c in present_in_both if comp_has_mismatch.get(c, False)}

    # Reused means: at least one param matched AND no mismatches.
    reused_comps = {
        c for c in present_in_both if comp_has_match.get(c, False) and (not comp_has_mismatch.get(c, False))
    }

    # For debugging / optional logs
    shape_mismatch = incompatible_comps.copy()

    return {
        "reused": reused_comps,
        "initialized": initialized_comps,
        "incompatible": incompatible_comps,
        "removed": removed_comps,
        "shape_mismatch": shape_mismatch,
    }


# ----------------------------------------------------------------------------------------------------------------------
def load_parts_from_run_dir(  # NOSONAR - Ignore cognitive complexity
    model: nn.Module,
    run_dir: str,
    *,
    load_parts: Optional[Mapping[str, bool]] = None,
    map_location: Callable | torch.device | str | dict[str, str] | None = "cpu",
    checkpoint_preference: str = "latest",
    token_encoder_transfer: TokenEncoderTransferManifest | None = None,
) -> dict[str, Any]:
    """
    Overlap-load selected parts of `model` from a previous run_dir.

    This function is meant for *initialising a new run from pretraining*, not for strict resume.
    Optimizer/scheduler/scaler/RNG are NOT touched.

    It looks for either:
        run_dir/checkpoints/best/
    or
        run_dir/checkpoints/latest/
    (uses the specified checkpoint, default latest).

    Parameters
    ----------
    model : nn.Module
        MultiModalTransformer instance exposing:
          - get_token_encoder_state_dict()
          - get_backbone_state_dict()
          - get_modality_heads_state_dict()
          - get_output_adapters_state_dict()
          - load_token_encoder_state_dict(sd, strict=False)
          - load_backbone_state_dict(sd, strict=False)
          - load_modality_heads_state_dict(sd, strict=False)
          - load_output_adapters_state_dict(sd, strict=False)

    run_dir : str
        Path to a *previous* run directory.

    load_parts : Optional[Mapping[str, bool]]
        Mapping (dict) with optional boolean flags:
            {
              "token_encoder": True/False,
              "backbone": True/False,
              "modality_heads": True/False,
              "output_adapters": True/False
            }
        Optional. Default: None.

        If None, defaults to loading all four with overlap:
            {"token_encoder": True, "backbone": True, "modality_heads": True, "output_adapters": True}

        For each part with True:
          - loads its state_dict from checkpoint
          - intersects with current state_dict (key+shape overlap)
          - loads that filtered dict with strict=False

    map_location : Callable | torch.device | str | dict[str, str] | None
        Device to map tensors to when loading. Same as `map_location` parameter of `torch.load()`.

    checkpoint_preference : str
        ``best`` or ``latest``. Finetune warm-start from pretrain typically uses ``latest`` when
        validation metrics on a small val subset are not reliable for model selection.

    token_encoder_transfer : TokenEncoderTransferManifest | None
        Optional semantic transfer contract for the token encoder. ``None`` preserves legacy shape-overlap loading.
        Supplying a manifest activates safe numeric-ID filtering/remapping and, when codec fingerprints are provided,
        projection contract checks.

    Raises
    ------
    FileNotFoundError
        If no 'checkpoints/best' or 'checkpoints/latest' directory is found under run_dir, or if required .pt files are
        missing.

    Called for initializing a new task/run with selected components from
    an existing run. It resolves the checkpoint directory, filters each
    requested block to compatible keys/shapes (with semantic protection
    for token encoder projections and ID rows), then applies the partial
    state to the already-initialized target. Unmatched target components
    retain their initialization; audit information distinguishes reused,
    newly initialized, incompatible and removed entries. Unlike strict
    resume, optimizer/scheduler/RNG and source progress counters are not
    used to continue the target training run.
    """

    # ..................................................................................................................
    def _count(sd: Mapping[str, Any] | torch.Tensor) -> int:
        """Count number of elements in values of input state_dict `sd`."""
        return sum(v.numel() for v in sd.values() if isinstance(v, torch.Tensor))

    # ..................................................................................................................
    def _load(blk: str, get_fn: Callable, load_fn: Callable, filename: str) -> None:
        """
        Supporting function to load model blocks.

        Parameters
        ----------
        blk : str
            Block name to be loaded.
        get_fn : Callable
            Get method to be used during block loading.
        load_fn : Callable
            Load method to be used during block loading.
        filename : str
            Target checkpoint filename for the block to be loaded.

        Returns
        -------
        None

        """

        if not load_parts.get(blk, False):
            return

        path = os.path.join(ckpt, filename)  # type: ignore[arg-type]
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing '{filename}' in checkpoint {ckpt}.")

        loaded_sd_ = torch_load(path=path, map_location=map_location)  # type: ignore[arg-type]
        current_sd_ = get_fn()
        if blk == "output_adapters":
            loaded_sd_ = _flatten_nested_state_dict(loaded_sd_)
            current_sd_ = _flatten_nested_state_dict(current_sd_)

        if blk == "token_encoder" and token_encoder_transfer is not None:
            transfer_plan = plan_token_encoder_transfer(
                loaded=loaded_sd_,
                current=current_sd_,
                manifest=token_encoder_transfer,
            )
            overlap_sd_ = transfer_plan.state_dict
            _transfer_plans[blk] = transfer_plan
        else:
            overlap_sd_ = _filter_overlap_state(loaded=loaded_sd_, current=current_sd_)
        if overlap_sd_:
            load_fn(overlap_sd_, strict=False)

        stats[blk] = (_count(sd=overlap_sd_), _count(sd=current_sd_))
        _debug_sds[blk] = (loaded_sd_, current_sd_)

    # ..................................................................................................................

    stats: dict[str, tuple[int, int]] = {}
    component_reports: dict[str, dict[str, list[str]]] = {}

    # Store state_dicts for component-level reporting (only for blocks we load)
    _debug_sds: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}

    # Semantic transfer audit information (currently used by token_encoder only).
    _transfer_plans: dict[str, TokenEncoderTransferPlan] = {}

    ckpt = resolve_checkpoint_dir(run_dir=run_dir, prefer=checkpoint_preference)
    if ckpt is None:
        raise FileNotFoundError(f"No checkpoints/best or checkpoints/latest found under '{run_dir}'.")

    if load_parts is None:
        load_parts = {
            "token_encoder": True,
            "backbone": True,
            "modality_heads": True,
            "output_adapters": True,
        }

    # ..................................................................................................................
    # Load four blocks
    # ..................................................................................................................

    _load(
        blk="token_encoder",
        get_fn=model.get_token_encoder_state_dict,  # type: ignore[arg-type]
        load_fn=model.load_token_encoder_state_dict,  # type: ignore[arg-type]
        filename="token_encoder.pt",
    )
    _load(
        blk="backbone",
        get_fn=model.get_backbone_state_dict,  # type: ignore[arg-type]
        load_fn=model.load_backbone_state_dict,  # type: ignore[arg-type]
        filename="backbone.pt",
    )
    _load(
        blk="modality_heads",
        get_fn=model.get_modality_heads_state_dict,  # type: ignore[arg-type]
        load_fn=model.load_modality_heads_state_dict,  # type: ignore[arg-type]
        filename="modality_heads.pt",
    )
    _load(
        blk="output_adapters",
        get_fn=model.get_output_adapters_state_dict,  # type: ignore[arg-type]
        load_fn=model.load_output_adapters_state_dict,  # type: ignore[arg-type]
        filename="output_adapters.pt",
    )

    # ..................................................................................................................
    # Summary: block-level param overlap (keep your existing style)
    # ..................................................................................................................

    summary = []
    for block in ("token_encoder", "backbone", "modality_heads", "output_adapters"):
        if load_parts.get(block, False):
            if block in stats:
                L, T = stats[block]  # noqa - Ignore lowercase warning
                summary.append(f"{block}: {L}/{T} params matched")
            else:
                summary.append(f"{block}: loaded (no overlapping params found)")
        else:
            summary.append(f"{block}: skipped (load_parts=False)")

    logger.info("")
    logger.info(f"Loaded from {ckpt}: " + " | ".join(summary))

    if "token_encoder" in _transfer_plans:
        transfer_plan = _transfer_plans["token_encoder"]
        logger.info("")
        logger.info("Warm-start transfer guard [token_encoder]")
        logger.info(
            "  id_embedding=%s | remapped_signal_rows=%d | copied_special_rows=%d | rejected_state_keys=%d",
            transfer_plan.id_embedding_strategy,
            len(transfer_plan.remapped_id_keys),
            transfer_plan.copied_special_id_rows,
            len(transfer_plan.rejected_keys),
        )
        if transfer_plan.remapped_id_keys:
            logger.info("  remapped ID keys: %s", _format_name_list(names=transfer_plan.remapped_id_keys))
        for key, reason in sorted(transfer_plan.rejected_keys.items()):
            logger.info("  rejected %s: %s", key, reason)

    # ..................................................................................................................
    # Detailed warm-start report: token encoder projections
    # ..................................................................................................................

    if load_parts.get("token_encoder", False) and ("token_encoder" in _debug_sds):
        loaded_sd, current_sd = _debug_sds["token_encoder"]
        rep = _component_sets(
            loaded_sd=loaded_sd,
            current_sd=current_sd,
            extractor=_extract_token_proj_component,
        )

        # Shape-compatible projections rejected by the semantic guard are incompatible, not reused.
        transfer_plan = _transfer_plans.get("token_encoder")
        if transfer_plan is not None:
            current_components = {
                component
                for key in current_sd
                if (component := _extract_token_proj_component(key)) is not None
            }
            rejected_components = {
                component
                for key in transfer_plan.rejected_keys
                if (component := _extract_token_proj_component(key)) is not None
            } & current_components
            rep["reused"] -= rejected_components
            rep["incompatible"] |= rejected_components

        logger.info("")
        logger.info("Warm-start detail [token_encoder.proj_layers]")
        logger.info(
            "  reused=%d | initialized=%d | incompatible=%d | removed=%d",
            len(rep["reused"]),
            len(rep["initialized"]),
            len(rep["incompatible"]),
            len(rep["removed"]),
        )

        if rep["reused"]:
            logger.info("  reused: %s", _format_name_list(names=rep["reused"]))
        if rep["initialized"]:
            logger.info(
                "  initialized (new in current): %s",
                _format_name_list(names=rep["initialized"]),
            )
        if rep["incompatible"]:
            logger.info(
                "  incompatible (present but not reusable): %s",
                _format_name_list(names=rep["incompatible"]),
            )
        if rep["removed"]:
            logger.info(
                "  removed (present in checkpoint only): %s",
                _format_name_list(names=rep["removed"]),
            )
        component_reports["token_encoder.proj_layers"] = {
            key: sorted(str(item) for item in rep[key])
            for key in ("reused", "initialized", "incompatible", "removed")
        }

    # ..................................................................................................................
    # Detailed warm-start report: output adapters
    # ..................................................................................................................

    if load_parts.get("output_adapters", False) and ("output_adapters" in _debug_sds):
        loaded_sd, current_sd = _debug_sds["output_adapters"]
        rep = _component_sets(
            loaded_sd=loaded_sd,
            current_sd=current_sd,
            extractor=_extract_output_adapter_component,
        )

        logger.info("")
        logger.info("Warm-start detail [output_adapters]")
        logger.info(
            "  reused=%d | initialized=%d | incompatible=%d | removed=%d",
            len(rep["reused"]),
            len(rep["initialized"]),
            len(rep["incompatible"]),
            len(rep["removed"]),
        )

        if rep["reused"]:
            logger.info("  reused: %s", _format_name_list(names=rep["reused"]))
        if rep["initialized"]:
            logger.info(
                "  initialized (new in current): %s",
                _format_name_list(names=rep["initialized"]),
            )
        if rep["incompatible"]:
            logger.info(
                "  incompatible (present but not reusable): %s",
                _format_name_list(names=rep["incompatible"]),
            )
        if rep["removed"]:
            logger.info(
                "  removed (present in checkpoint only): %s",
                _format_name_list(names=rep["removed"]),
            )

        component_reports["output_adapters"] = {
            key: sorted(str(item) for item in rep[key])
            for key in ("reused", "initialized", "incompatible", "removed")
        }

        logger.info("")

    transfer_audit: dict[str, Any] | None = None
    if "token_encoder" in _transfer_plans:
        transfer_plan = _transfer_plans["token_encoder"]
        transfer_audit = {
            "id_embedding_strategy": transfer_plan.id_embedding_strategy,
            "remapped_id_keys": list(transfer_plan.remapped_id_keys),
            "copied_special_id_rows": int(transfer_plan.copied_special_id_rows),
            "rejected_keys": dict(sorted(transfer_plan.rejected_keys.items())),
        }
    return {
        "checkpoint_dir": str(ckpt),
        "blocks": {
            block: {
                "matched_parameters": int(stats[block][0]),
                "target_parameters": int(stats[block][1]),
                "enabled": bool(load_parts.get(block, False)),
            }
            for block in stats
        },
        "token_encoder_transfer": transfer_audit,
        "component_reports": component_reports,
    }
