"""
Shared helpers for the `scripts_mast/run_*.py` entrypoints.

Purpose
-------
The open-source `mmt/` package is intentionally dataset-agnostic.
All FAIR/MAST integration (benchmark task_config loading, dataset creation, metadata handling) lives under
`scripts_mast/`.

As a consequence, the phase entrypoints (`run_pretrain_diffusion.py`, `run_finetune_diffusion.py`, `run_eval_diffusion.py`) would otherwise repeat
the same boilerplate:
  - device selection + multiprocessing setup
  - standard shot -> windows transform chain
  - collate construction

This module centralizes those shared blocks while keeping the run scripts thin and easy to read.

Config conventions
------------------
Helpers assume the config layout:

    scripts_mast/configs/
    common/
        embeddings.yaml
        eval.yaml
        finetune.yaml
        pretrain.yaml

    tasks_overrides/
        <task>/
        finetune_overrides.yaml
        eval_overrides.yaml
        embeddings_overrides/
                <embedding_profile>.yaml
                vae.yaml

Notes
-----
- This module may import benchmark FAIR MAST utilities from `scripts/...`.
  Do NOT import it from the core `mmt/` package.

Window format boundary
----------------------
Chunk and validity stages operate on source windows with physical time
coordinates in seconds. Trimming fixes the retained context per role;
embedding converts native arrays to per-signal vectors whose sizes come
from SignalSpecRegistry. BuildTokens supplies signal/role/position fields
for packed batching; finalization controls whether native target data
survives for evaluation. The inverse stream already has semantic chunk
positions and therefore enters the common chain after generic windowing.

The collate factory converts human-readable role/name dropout controls to
stable IDs for the current registry. The actual padded batch and masking
operations remain in the core mmt.data module.
"""

from __future__ import annotations

import os
from typing import Any, Literal, Optional, Union
from collections.abc import Mapping, Sequence

import torch
import torch.multiprocessing as mp

from mmt.utils.distributed import distributed_env_enabled
from mmt.data import (
    ChunkWindowsTransform,
    SelectValidWindowsTransform,
    TrimChunksTransform,
    EmbedChunksTransform,
    BuildTokensTransform,
    FinalizeWindowTransform,
    ComposeTransforms,
    MMTCollate,
)
from mmt.data.signal_spec import SignalSpecRegistry
from mmt.utils.config.schema import ExperimentConfig


# ======================================================================================================================
# Runtime / config bootstrap
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def setup_device_and_mp(cfg_mmt: ExperimentConfig) -> torch.device:
    """
    Pick the best available torch device and configure multiprocessing.

    Parameters
    ----------
    cfg_mmt : ExperimentConfig
        Merged ExperimentConfig.

    Returns
    -------
    torch.device
        CUDA if available, else MPS, else CPU.

    Notes
    -----
    - We force the multiprocessing start method to `spawn` because some datasets/transforms are not fork-safe and
      PyTorch DataLoader workers often behave better with spawn.
    - CUDA device index (among *visible* devices), resolved in order:
        1. Env ``MMT_CUDA_DEVICE`` (integer), if set.
        2. Top-level ``cfg.raw["cuda_device"]`` (YAML or injected by CLI e.g. ``--cuda-device``).
        3. Legacy: ``cfg.raw["runtime"]["cuda_device"]``.
        4. Otherwise ``cuda`` (PyTorch default visible device).

    """

    def _resolve_cuda_index() -> int | None:
        # Under torchrun, bind each process to its launcher-assigned GPU before considering user defaults.
        if distributed_env_enabled():
            local_rank = os.environ.get("LOCAL_RANK", "").strip()
            if local_rank:
                try:
                    return int(local_rank, 10)
                except ValueError as e:
                    raise ValueError(f"LOCAL_RANK must be an integer, got {local_rank!r}.") from e

        dev_env = os.environ.get("MMT_CUDA_DEVICE", "").strip()
        if dev_env:
            try:
                return int(dev_env, 10)
            except ValueError as e:
                raise ValueError(f"MMT_CUDA_DEVICE must be an integer, got {dev_env!r}.") from e
        rt = cfg_mmt.get("runtime")
        if not isinstance(rt, dict):
            rt = {}
        cfg_dev = cfg_mmt.get("cuda_device")
        if cfg_dev is None:
            cfg_dev = rt.get("cuda_device")
        if cfg_dev is None or cfg_dev == "":
            return None
        try:
            # YAML may parse as int/float; int(x, base) only works for str.
            if isinstance(cfg_dev, str):
                return int(cfg_dev.strip(), 10)
            return int(cfg_dev)
        except (TypeError, ValueError) as e:
            raise ValueError(f"cuda_device / runtime.cuda_device must be an integer, got {cfg_dev!r}.") from e

    # Use CUDA when available, with the selected index resolving rank or single-device placement.
    if torch.cuda.is_available():
        idx = _resolve_cuda_index()
        if idx is not None:
            n = torch.cuda.device_count()
            if not (0 <= idx < n):
                raise RuntimeError(
                    f"CUDA device index {idx} out of range: {n} CUDA device(s) visible (need 0 <= idx < {n})."
                )
            selected_device = f"cuda:{idx}"
        else:
            selected_device = "cuda"
    else:
        if torch.backends.mps.is_available():
            selected_device = "mps"
        else:
            selected_device = "cpu"

    device = torch.device(selected_device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)

    # Needed for DataLoader(num_workers>0) on some platforms.
    # force=True avoids "context has already been set" errors in notebooks/tests.
    mp.set_start_method(method="spawn", force=True)

    return device


# ======================================================================================================================
# Extract signal stats
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def extract_signal_stats(dict_metadata: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """
    Extract simple (mean/std) statistics per signal from FAIR MAST metadata.

    This is primarily used by evaluation code (metrics/traces) to de-normalize outputs.

    Parameters
    ----------
    dict_metadata : Mapping[str, Any]
        Dictionary with signal metadata.

    Returns
    -------
    dict[str, dict[str, Any]]
        Mapping: `signal_name -> {"mean": ..., "std": ...}`.

    """

    stats: dict[str, dict[str, Any]] = {}
    # Preserve the role traversal while gathering per-signal normalization metadata for transforms.
    for role in ("input", "actuator", "output"):
        role_meta = dict_metadata.get(role, {})
        if not isinstance(role_meta, dict):
            continue
        for name, meta in role_meta.items():
            if isinstance(meta, dict) and ("mean" in meta) and ("std" in meta):
                stats[name] = meta

    return stats


# ======================================================================================================================
# Transforms (shot → windows)
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def build_default_transform(
    cfg_mmt: ExperimentConfig,
    *,
    dict_metadata: Mapping[str, Any],
    signal_specs: SignalSpecRegistry,
    codecs: Mapping[int, Any],
    keep_output_native: bool,
    keep_native_chunks: bool = False,
    skip_context_dct: bool = False,
    skip_output_embed: bool = False,
    output_space: str | None = None,
) -> ComposeTransforms:
    """
    Build the standard MMT transform chain used by pretrain/finetune/eval.

    The chain matches what is currently duplicated in run_pretrain/run_finetune/run_eval:

      ChunkWindowsTransform
      → SelectValidWindowsTransform
      → TrimChunksTransform
      → EmbedChunksTransform
      → BuildTokensTransform

    Parameters
    ----------
    cfg_mmt : ExperimentConfig
        Merged ExperimentConfig.
    dict_metadata : Mapping[str, Any]
        FAIR MAST metadata dictionary.
    signal_specs : SignalSpecRegistry
        SignalSpec registry.
    codecs : Mapping[int, Any]
        Codec mapping (signal_id -> codec).
    keep_output_native : bool
        If True, the final window dict will keep native output payloads (needed for eval metrics/traces). If False,
        native outputs are dropped by FinalizeWindowTransform to reduce RAM usage (especially when caching).
    keep_native_chunks : bool
        If True, keep standardized native chunk tensors for the diffusion context encoder native branch.
    skip_context_dct : bool
        If True, skip context DCT when materializing native sidecars against an existing emb cache.
    skip_output_embed : bool
        If True, skip output DCT when materializing native sidecars against an existing emb cache.
    output_space : str | None
        Optional override for diffusion output space (``dct``|``native``). When None, reads
        ``diffusion.output_space`` from config (default ``dct``).

    Returns
    -------
    ComposeTransforms
        A callable transform mapping a shot object to an iterable of window dicts.

    Every produced window is filtered before expensive codec transforms.
    chunk_length, stride, and window_stride_sec are times in seconds;
    max_chunks (and per-role variants) limits discrete retained context slots.
    The EmbedChunks transform is responsible for output space selection:
    "dct" produces retained coefficients, "native" produces standardized
    native targets. The keep flags retain native side data independently of
    the chosen output embedding representation. Runtime profile switches
    instrument stages without changing their order.
    """

    cfg_prep = cfg_mmt.preprocess
    cfg_chunks = cfg_prep["chunk"]
    cfg_trim = cfg_prep["trim_chunks"]
    cfg_valid_win = cfg_prep["valid_windows"]
    cfg_prep = cfg_mmt.preprocess
    cfg_profile = cfg_mmt.raw.get("runtime", {}).get("profile_transforms", {})
    if isinstance(cfg_profile, bool):
        profile_enabled = cfg_profile
        profile_log_every = 0
    else:
        profile_enabled = bool((cfg_profile or {}).get("enable", False))
        profile_log_every = int((cfg_profile or {}).get("log_every", 0) or 0)
    cfg_filter_profile = cfg_mmt.raw.get("runtime", {}).get("profile_window_filter", {})
    if isinstance(cfg_filter_profile, bool):
        filter_profile_enabled = cfg_filter_profile
        filter_profile_log_every = 0
    else:
        filter_profile_enabled = bool((cfg_filter_profile or {}).get("enable", False))
        filter_profile_log_every = int((cfg_filter_profile or {}).get("log_every", 0) or 0)
    # Profiling tags identify the run when available but are not part of
    # the numerical meaning of a chunk or coefficient.
    profile_name = str(cfg_mmt.raw.get("run_id") or cfg_mmt.raw.get("task") or "mmt")

    if output_space is None:
        diffusion_cfg = cfg_mmt.raw.get("diffusion") or {}
        output_space = str((diffusion_cfg.get("output_space") if isinstance(diffusion_cfg, Mapping) else None) or "dct")
    # Normalize the output-space spelling at the point where it becomes part of
    # the embedding transform configuration.
    output_space = str(output_space).strip().lower()

    # Compose transforms in data dependency order: window construction and validity precede embedding.
    return ComposeTransforms(
        [
            ChunkWindowsTransform(
                dict_metadata=dict_metadata,
                chunk_length_sec=cfg_chunks["chunk_length"],
                stride_sec=cfg_chunks["stride"],
            ),
            SelectValidWindowsTransform(
                min_valid_inputs_actuators=cfg_valid_win["min_valid_inputs_actuators"],
                min_valid_chunks=cfg_valid_win["min_valid_chunks"],
                min_valid_outputs=cfg_valid_win["min_valid_outputs"],
                window_stride_sec=cfg_valid_win["window_stride_sec"],
                profile_drops=filter_profile_enabled,
                profile_name=profile_name,
                profile_log_every=filter_profile_log_every,
            ),
            TrimChunksTransform(
                max_chunks=cfg_trim["max_chunks"],
                max_chunks_by_role=cfg_trim.get("max_chunks_by_role"),
            ),
            EmbedChunksTransform(
                signal_specs=signal_specs,
                codecs=codecs,
                keep_native_chunks=keep_native_chunks,
                skip_context_dct=skip_context_dct,
                skip_output_embed=skip_output_embed,
                output_space=output_space,
            ),
            BuildTokensTransform(signal_specs=signal_specs),
            FinalizeWindowTransform(keep_output_native=keep_output_native),
        ],
        profile=profile_enabled,
        profile_name=profile_name,
        profile_log_every=profile_log_every,
    )


# ----------------------------------------------------------------------------------------------------------------------
def build_disruption_supervised_transform(
    cfg_mmt: ExperimentConfig,
    *,
    cfg_task: Mapping[str, Any],
    dict_metadata: Mapping[str, Any],
    signal_specs: SignalSpecRegistry,
    codecs: Mapping[int, Any],
    keep_output_native: bool,
    keep_native_chunks: bool = False,
    skip_context_dct: bool = False,
    skip_output_embed: bool = False,
    output_space: str | None = None,
    train_window_selection_mode: Literal["protocol", "full_grid_audit"] = "protocol",
) -> ComposeTransforms:
    """
    Build Task 6's physical-anchor -> derived-scalar supervised chain.

    The contract and data protocol supply eligible labels and selected training
    window identities. The adapter runs first so the model-facing derived
    scalar is present before generic chunking/validity. Normal callers use
    the protocol's train selection; full_grid_audit intentionally omits that
    selection while retaining the label authority and the same downstream
    transforms. The profiling options are inherited from the base chain.
    """

    from .disruption_prediction import (
        DisruptionSupervisedAdapter,
        contract_from_task_definition,
        load_disruption_data_protocol,
    )

    # Load the frozen protocol before choosing the task-specific window-selection mode.
    contract = contract_from_task_definition(cfg_task)
    protocol = load_disruption_data_protocol(contract)
    if train_window_selection_mode == "protocol":
        train_window_selection = protocol.train_window_selection
    # The dedicated audit suppresses selected-training-window membership,
    # not label generation or the standard validity filters.
    elif train_window_selection_mode == "full_grid_audit":
        # This mode is exposed only through the dedicated frozen-checkpoint
        # audit entrypoint. Formal train/eval callers retain the protocol
        # selection by default.
        train_window_selection = None
    else:
        raise ValueError(
            "Task 6 train_window_selection_mode must be 'protocol' or "
            f"'full_grid_audit', got {train_window_selection_mode!r}."
        )
    # Construct the standard pipeline, then prepend the supervised adapter to create its required input layout.
    base = build_default_transform(
        cfg_mmt=cfg_mmt,
        dict_metadata=dict_metadata,
        signal_specs=signal_specs,
        codecs=codecs,
        keep_output_native=keep_output_native,
        keep_native_chunks=keep_native_chunks,
        skip_context_dct=skip_context_dct,
        skip_output_embed=skip_output_embed,
        output_space=output_space,
    )
    return ComposeTransforms(
        [
            DisruptionSupervisedAdapter(
                contract=contract,
                labels=protocol.eligible_labels,
                train_window_selection=train_window_selection,
            ),
            *base.transforms,
        ],
        profile=base.profile,
        profile_name=base.profile_name,
        profile_log_every=base.profile_log_every,
    )


# ----------------------------------------------------------------------------------------------------------------------
def build_inverse_supervised_transform(
    cfg_mmt: ExperimentConfig,
    *,
    signal_specs: SignalSpecRegistry,
    codecs: Mapping[int, Any],
    keep_output_native: bool,
    keep_native_chunks: bool = False,
    skip_context_dct: bool = False,
    skip_output_embed: bool = False,
    output_space: str | None = None,
    pre_adapted_v2: bool = False,
) -> ComposeTransforms:
    """
    Build the semantic-inverse -> original supervised MMT transform.

    The adapter already emits time-aware chunks and positions.  In particular,
    this chain must never contain the legacy ``ChunkWindowsTransform`` (future
    actuator leakage) or ``TrimChunksTransform`` (which would recompute the
    adapter's cross-slot positions).

    The legacy inverse adapter receives physical chunk length and stride in
    seconds. For a v2 pre-adapted stream it is omitted; the stream already
    produces the supervised roles and chunk positions. Both cases still
    apply minimum-validity thresholds and window stride, then embedding,
    token construction and finalization. Native-retention and skip flags
    have the same meaning as the ordinary transform builder.
    """

    from .inverse_control.supervised_adapter import InverseControlSupervisedAdapter

    cfg_prep = cfg_mmt.preprocess
    cfg_chunks = cfg_prep["chunk"]
    cfg_valid = cfg_prep["valid_windows"]
    cfg_profile = cfg_mmt.raw.get("runtime", {}).get("profile_transforms", {})
    if isinstance(cfg_profile, bool):
        profile_enabled, profile_log_every = cfg_profile, 0
    else:
        profile_enabled = bool((cfg_profile or {}).get("enable", False))
        profile_log_every = int((cfg_profile or {}).get("log_every", 0) or 0)
    cfg_filter_profile = cfg_mmt.raw.get("runtime", {}).get("profile_window_filter", {})
    if isinstance(cfg_filter_profile, bool):
        filter_enabled, filter_log_every = cfg_filter_profile, 0
    else:
        filter_enabled = bool((cfg_filter_profile or {}).get("enable", False))
        filter_log_every = int((cfg_filter_profile or {}).get("log_every", 0) or 0)
    profile_name = str(cfg_mmt.raw.get("run_id") or cfg_mmt.raw.get("task") or "inverse-mmt")

    if output_space is None:
        diffusion_cfg = cfg_mmt.raw.get("diffusion") or {}
        output_space = str((diffusion_cfg.get("output_space") if isinstance(diffusion_cfg, Mapping) else None) or "dct")

    # Version 2 streams already emit the supervised layout; older streams still need the adapter.
    transforms = []
    # Legacy inverse windows require semantic-to-supervised conversion here.
    # The v2 stream has already performed it using its frozen binding plan.
    if not pre_adapted_v2:
        transforms.append(
            InverseControlSupervisedAdapter(
                chunk_length_sec=float(cfg_chunks["chunk_length"]),
                stride_sec=cfg_chunks.get("stride"),
            )
        )
    # The remaining transforms consume the common supervised layout, independent of its producer.
    transforms.extend(
        [
            SelectValidWindowsTransform(
                min_valid_inputs_actuators=cfg_valid["min_valid_inputs_actuators"],
                min_valid_chunks=cfg_valid["min_valid_chunks"],
                min_valid_outputs=cfg_valid["min_valid_outputs"],
                window_stride_sec=cfg_valid["window_stride_sec"],
                profile_drops=filter_enabled,
                profile_name=profile_name,
                profile_log_every=filter_log_every,
            ),
            EmbedChunksTransform(
                signal_specs=signal_specs,
                codecs=codecs,
                keep_native_chunks=keep_native_chunks,
                skip_context_dct=skip_context_dct,
                skip_output_embed=skip_output_embed,
                output_space=str(output_space).strip().lower(),
            ),
            BuildTokensTransform(signal_specs=signal_specs),
            FinalizeWindowTransform(keep_output_native=keep_output_native),
        ]
    )
    return ComposeTransforms(
        transforms,
        profile=profile_enabled,
        profile_name=profile_name,
        profile_log_every=profile_log_every,
    )


# ======================================================================================================================
# Collate
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def make_collate_fn(  # NOSONAR - Ignore cognitive complexity
    *,
    signal_specs: SignalSpecRegistry,
    base_cfg: Optional[Mapping[str, Any]] = None,
    keep_output_native: bool,
    # Below, force-drop lists (mostly used for eval ablations):
    drop_inputs: Optional[Sequence[str]] = None,
    drop_actuators: Optional[Sequence[str]] = None,
    drop_outputs: Optional[Sequence[str]] = None,
) -> MMTCollate:
    """
    Create an MMTCollate configured for train/eval.

    Important:
    ----------

    To keep YAML configs user-friendly, dropout overrides are still specified by *signal name* in config, but we
    convert them **once at startup** to ID-based dicts (keyed by `SignalSpec.signal_id`) before constructing the
    collate function.

    Parameters
    ----------
    signal_specs : SignalSpecRegistry
        SignalSpec registry for the *current task*.
    base_cfg : Optional[Mapping[str, Any]]
        Base collate configuration (usually cfg_mmt.collate for train). For eval you can pass None.
        Optional. Default: None.
    keep_output_native : bool
        Whether to include native output payloads in batches.
    drop_inputs / drop_actuators / drop_outputs:
        If provided, these signals are *forced dropped* by setting per-signal dropout overrides to 1.0.
    drop_inputs : Optional[Sequence[str]]
        List of input signal names to force-drop (p=1.0).
        Optional. Default: None.
    drop_actuators : Optional[Sequence[str]]
        List of actuator signal names to force-drop (p=1.0).
        Optional. Default: None.
    drop_outputs : Optional[Sequence[str]]
        List of output signal names to force-drop (p=1.0).
        Optional. Default: None.

    Returns
    -------
    MMTCollate
        Ready to be used as DataLoader.collate_fn.

    The input windows use signal IDs from the registry to identify packed
    embedding arrays. An override keyed by name resolves within its role
    (not across all occurrences of that physical signal); numeric keys
    are forwarded unchanged. Forced drop lists override configured rates
    after conversion. Evaluation preserving native outputs also supplies
    output_id_to_name so raw target dictionaries can be collated by signal.
    """

    # ..................................................................................................................
    def _name_to_id(role: str, name: str) -> int:
        """
        Map signal name to signal ID.

        Parameters
        ----------
        role : str
            Signal role.
        name : str
            Signal name.

        Returns
        -------
        int
            Signal ID.

        Raises
        ------
        ValueError
            If `signal_specs` does not contain a key named `role`.

        """

        spec = signal_specs.get(role=role, name=name)  # -> Recall: This is not a mapping.
        if spec is None:
            raise ValueError(f"Unknown {role!r} signal named {name!r}.")

        return int(spec.signal_id)

    # ..................................................................................................................
    def _convert_overrides(role: str, overrides: Mapping[Union[int, str], Any], *, label: str) -> dict[int, float]:
        """
        Convert configured overrides.

        Parameters
        ----------
        role : str
            Signal role.
        overrides : Mapping[Union[int, str], Any]
            Dictionary
        label : str
            Required label for the passed `overrides` parameter.

        Returns
        -------
        dict[int, float]
            Dictionary with resulting override values.

        Raises
        ------
        TypeError
            If `overrides` is not a dictionary.

        """

        if overrides is None:
            return {}
        if not isinstance(overrides, dict):
            raise TypeError(
                f"Parameter `overrides` labeled as {label!r} must be a dictionary keyed by signal name (str) or "
                f"signal_id (int), got {type(overrides).__name__}."
            )

        # Convert human-readable override keys to role-local IDs while preserving numeric IDs.
        out: dict[int, float] = {}
        for k, v in overrides.items():
            if isinstance(k, int):
                sid = int(k)
            else:
                sid = _name_to_id(role=role, name=str(k))
            out[sid] = float(v)

        return out

    # ..................................................................................................................

    cfg: dict[str, Any] = dict(base_cfg or {})
    cfg["keep_output_native"] = bool(keep_output_native)

    # ..................................................................................................................
    # Convert any configured overrides (name -> ID). If user passes IDs directly, we keep them as-is (useful for
    # programmatic callers).

    in_over = _convert_overrides(
        role="input",
        overrides=cfg.get("p_drop_inputs_overrides", {}),
        label="p_drop_inputs_overrides",
    )
    act_over = _convert_overrides(
        role="actuator",
        overrides=cfg.get("p_drop_actuators_overrides", {}),
        label="p_drop_actuators_overrides",
    )
    out_over = _convert_overrides(
        role="output",
        overrides=cfg.get("p_drop_outputs_overrides", {}),
        label="p_drop_outputs_overrides",
    )

    # Force-drop lists (names) -> ID overrides.
    if drop_inputs:
        for name_ in drop_inputs:
            in_over[_name_to_id(role="input", name=str(name_))] = 1.0
    if drop_actuators:
        for name_ in drop_actuators:
            act_over[_name_to_id(role="actuator", name=str(name_))] = 1.0
    if drop_outputs:
        for name_ in drop_outputs:
            out_over[_name_to_id(role="output", name=str(name_))] = 1.0

    # The downstream collator consumes role-specific numeric-ID probabilities.
    # Force-drop CLI lists intentionally take precedence over base rates.
    cfg["p_drop_inputs_overrides"] = in_over
    cfg["p_drop_actuators_overrides"] = act_over
    cfg["p_drop_outputs_overrides"] = out_over

    # For eval-only native output collation, collate needs ID->name mapping once.
    if keep_output_native:
        # The reverse lookup is only needed for raw output payloads; model-facing
        # coefficient and token dictionaries are already indexed by the numeric ID.
        cfg["output_id_to_name"] = {int(spec.signal_id): spec.name for spec in signal_specs.specs_for_role("output")}

    return MMTCollate(cfg_collate=cfg)
