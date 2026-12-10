"""Compile semantic inverse-control windows into the supervised MMT contract.

The inverse-control schema deliberately uses model-independent slots.  The
original supervised MMT pipeline instead consumes two chunk roles and one
window-level output role::

    state_history   -> input chunks
    control_history -> actuator chunks
    goal            -> actuator chunks
    control_target  -> output values when generated, actuator chunks when a
                       policy explicitly marks that future control as known

The defaults above preserve useful pretrained role semantics, but condition
bindings may override ``model_role`` and ``model_name`` through binding
metadata.  Generated ``control_target`` values are forced to ``output``.  A
policy-resolved known future control may be emitted as an actuator condition,
but one binding can never be both conditioned and generated.

The returned mapping is accepted directly by
``SelectValidWindowsTransform -> EmbedChunksTransform -> BuildTokensTransform
-> FinalizeWindowTransform``.  It already contains fixed-duration chunks and
``pos`` fields, so legacy ``ChunkWindowsTransform`` and ``TrimChunksTransform``
must not be placed around this adapter.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import Any

import numpy as np


SUPERVISED_ADAPTER_SCHEMA = "gentoka.inverse_control.supervised_adapter/v1"

_SEMANTIC_SLOTS = ("state_history", "control_history", "goal", "control_target")
_CONDITION_SLOTS = frozenset(("state_history", "control_history", "goal"))
_DEFAULT_SLOT_ROLES = {
    "state_history": "input",
    "control_history": "actuator",
    "goal": "actuator",
    "control_target": "output",
}
_CONDITION_ROLES = frozenset(("input", "actuator"))
_TIME_TICK_HZ = 1_000_000_000  # Stable nanosecond ticks used only by EmbedChunks' cache key.


def _positive_finite(value: Any, *, name: str) -> float:
    out = float(value)
    if not math.isfinite(out) or out <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}.")
    return out


def _time_tick(seconds: float) -> int:
    if not math.isfinite(seconds):
        raise ValueError(f"Chunk absolute time must be finite, got {seconds!r}.")
    return int(round(float(seconds) * _TIME_TICK_HZ))


def _require_bool_mask(value: Any, *, shape: tuple[int, ...], path: str) -> np.ndarray:
    mask = np.asarray(value, dtype=bool)
    if tuple(mask.shape) != shape:
        raise ValueError(f"{path} shape={tuple(mask.shape)} does not match values shape={shape}.")
    return mask.copy()


def _values_shape(metadata: Mapping[str, Any]) -> tuple[int, ...] | None:
    raw = metadata.get("values_shape")
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)):
        raise TypeError("binding metadata values_shape must be a sequence of integers.")
    try:
        return tuple(int(item) for item in raw)
    except TypeError as exc:
        raise TypeError("binding metadata values_shape must be a sequence of integers.") from exc


def _canonicalize_payload(
    *,
    values: Any,
    observed_mask: Any,
    condition_mask: Any,
    supervision_mask: Any,
    generation_mask: Any,
    metadata: Mapping[str, Any],
    binding_id: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Canonicalize one binding and synchronously squeeze legacy scalar masks.

    TokaMark metadata represents a scalar time series with
    ``values_shape=(1,)`` even when the legacy window contract presents the
    native signal as ``(T,)``.  Raw MAST records may still arrive as ``(1,T)``.
    Squeezing values and every semantic mask together keeps inherited codec
    coefficient shapes and ``SignalSpec.native_shape`` consistent.
    """

    values_arr = np.asarray(values)
    if values_arr.ndim == 0:
        raise ValueError(f"Binding {binding_id!r} values must have a trailing time axis.")
    shape = tuple(values_arr.shape)
    observed = _require_bool_mask(observed_mask, shape=shape, path=f"{binding_id}.observed_mask")
    condition = _require_bool_mask(condition_mask, shape=shape, path=f"{binding_id}.condition_mask")
    supervision = _require_bool_mask(supervision_mask, shape=shape, path=f"{binding_id}.supervision_mask")
    generation = _require_bool_mask(generation_mask, shape=shape, path=f"{binding_id}.generation_mask")

    # Canonicalize singleton scalar axes together for values and all aligned masks.
    if _values_shape(metadata) == (1,) and values_arr.ndim == 2 and values_arr.shape[0] == 1:
        values_arr = values_arr[0]
        observed = observed[0]
        condition = condition[0]
        supervision = supervision[0]
        generation = generation[0]

    return (
        np.array(values_arr, copy=True),
        np.array(observed, dtype=bool, copy=True),
        np.array(condition, dtype=bool, copy=True),
        np.array(supervision, dtype=bool, copy=True),
        np.array(generation, dtype=bool, copy=True),
    )


def _binding_metadata(
    window: Any,
    *,
    binding_id: str,
    overrides: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    raw = getattr(window, "metadata", None) or {}
    if not isinstance(raw, Mapping):
        raise TypeError(f"Binding {binding_id!r} metadata must be a mapping.")
    out = copy.deepcopy(dict(raw))
    override = overrides.get(binding_id)
    if override is not None:
        if not isinstance(override, Mapping):
            raise TypeError(f"binding_metadata[{binding_id!r}] must be a mapping.")
        out.update(copy.deepcopy(dict(override)))
    return out


def _model_binding(
    window: Any,
    metadata: Mapping[str, Any],
    *,
    resolved_target_role: str | None = None,
) -> tuple[str | None, str]:
    binding_id = str(getattr(window, "binding_id"))
    slot = str(getattr(window, "slot"))
    if slot not in _DEFAULT_SLOT_ROLES:
        raise ValueError(f"Binding {binding_id!r} has unsupported semantic slot {slot!r}.")

    signal = getattr(window, "signal", None)
    default_name = getattr(signal, "canonical_name", None)
    model_name = metadata.get("model_name", default_name)
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(f"Binding {binding_id!r} requires a non-empty model_name or signal.canonical_name.")
    model_name = model_name.strip()

    default_role: str | None = _DEFAULT_SLOT_ROLES[slot]
    if slot == "control_target":
        default_role = resolved_target_role
        if resolved_target_role is None:
            return None, model_name
    model_role = str(metadata.get("model_role", default_role)).strip()
    if slot == "control_target":
        if model_role != resolved_target_role:
            raise ValueError(
                f"Future-control binding {binding_id!r} resolved as {resolved_target_role!r} "
                f"but metadata requests model_role={model_role!r}."
            )
    elif model_role not in _CONDITION_ROLES:
        raise ValueError(
            f"Condition binding {binding_id!r} must map to input/actuator chunks, got {model_role!r}."
        )
    return model_role, model_name


def _integer_samples(seconds: float, dt: float, *, description: str) -> int:
    exact = float(seconds) / float(dt)
    rounded = int(round(exact))
    tolerance = max(1e-8, abs(exact) * 1e-8)
    if rounded <= 0 or abs(exact - rounded) > tolerance:
        raise ValueError(f"{description}={seconds} is not a positive integer multiple of dt={dt}.")
    return rounded


def _chunk_slices(
    *,
    num_samples: int,
    dt: float,
    chunk_length_sec: float,
    stride_sec: float,
    binding_id: str,
) -> tuple[tuple[int, int], ...]:
    """
    Convert the binding's full relative time interval into context chunks using exact duration/dt
    multiples. Reject non-integral lengths and uncovered tails rather than silently truncating the
    native horizon. Slice along the last (time) axis.
    """
    chunk_samples = _integer_samples(
        chunk_length_sec,
        dt,
        description=f"chunk_length_sec for binding {binding_id!r}",
    )
    stride_samples = _integer_samples(
        stride_sec,
        dt,
        description=f"stride_sec for binding {binding_id!r}",
    )
    if num_samples < chunk_samples:
        raise ValueError(
            f"Binding {binding_id!r} has {num_samples} samples, fewer than one {chunk_samples}-sample chunk."
        )
    # Require exact chunk coverage instead of silently dropping an unrepresented tail.
    remainder = (num_samples - chunk_samples) % stride_samples
    if remainder:
        raise ValueError(
            f"Binding {binding_id!r} interval is not exactly covered by chunk_length_sec={chunk_length_sec} "
            f"and stride_sec={stride_sec}; trailing_samples={remainder}."
        )
    return tuple(
        (start, start + chunk_samples)
        for start in range(0, num_samples - chunk_samples + 1, stride_samples)
    )


def _iter_semantic_windows(example: Any) -> tuple[Any, ...]:
    slots = getattr(example, "slots", None)
    if not isinstance(slots, Mapping):
        raise TypeError("InverseControlExample.slots must be a mapping.")
    missing = [slot for slot in _SEMANTIC_SLOTS if slot not in slots]
    if missing:
        raise KeyError(f"InverseControlExample.slots is missing semantic slots {missing!r}.")

    windows: list[Any] = []
    for slot in _SEMANTIC_SLOTS:
        group = slots[slot]
        if not isinstance(group, Mapping):
            raise TypeError(f"InverseControlExample.slots[{slot!r}] must be a mapping.")
        for binding_id in sorted(group):
            window = group[binding_id]
            if str(getattr(window, "binding_id", "")) != str(binding_id):
                raise ValueError(f"Slot key {binding_id!r} does not match WindowedSignal.binding_id.")
            if str(getattr(window, "slot", "")) != slot:
                raise ValueError(f"Binding {binding_id!r} is stored under slot {slot!r} but declares another slot.")
            windows.append(window)
    return tuple(windows)


def _resolution_masks(resolution: Any, *, binding_id: str) -> Any:
    masks = getattr(resolution, "masks", None)
    if not isinstance(masks, Mapping) or binding_id not in masks:
        raise KeyError(f"Policy resolution has no masks for binding {binding_id!r}.")
    return masks[binding_id]


def _add_condition_binding(  # NOSONAR - explicit safety checks are intentionally local
    *,
    chunk_tables: dict[str, dict[int, dict[str, Any]]],
    window: Any,
    model_role: str,
    model_name: str,
    metadata: Mapping[str, Any],
    values: np.ndarray,
    observed: np.ndarray,
    condition: np.ndarray,
    chunk_length_sec: float,
    stride_sec: float,
    t_cut: float,
) -> None:
    """
    For a history, goal or known-control condition, gather values and condition mask on each
    canonical chunk and insert by relative start position into the appropriate role table.
    Different signals may share chunk positions but retain independent sample shape and validity.
    """
    binding_id = str(getattr(window, "binding_id"))
    relative_times = np.asarray(getattr(window, "relative_times"), dtype=np.float64)
    if relative_times.ndim != 1 or relative_times.size != values.shape[-1]:
        raise ValueError(
            f"Binding {binding_id!r} relative_times must be rank-1 and align with values' trailing time axis."
        )
    dt = _positive_finite(metadata.get("dt"), name=f"{binding_id}.metadata.dt")
    if relative_times.size > 1 and not np.allclose(np.diff(relative_times), dt, rtol=1e-7, atol=1e-12):
        raise ValueError(f"Binding {binding_id!r} relative_times are not uniformly spaced by metadata dt={dt}.")

    slices = _chunk_slices(
        num_samples=int(values.shape[-1]),
        dt=dt,
        chunk_length_sec=chunk_length_sec,
        stride_sec=stride_sec,
        binding_id=binding_id,
    )
    # Chunks share their relative start position with other context signals, but retain their own validity masks.
    for start, end in slices:
        condition_chunk = condition[..., start:end]
        if not np.any(condition_chunk):
            continue

        start_s = float(relative_times[start])
        local_tick = _time_tick(start_s)
        role_table = chunk_tables[model_role]
        chunk = role_table.get(local_tick)
        if chunk is None:
            chunk = {
                "role": model_role,
                "relative_start_s": start_s,
                "relative_end_s": start_s + chunk_length_sec,
                "chunk_index_global": _time_tick(t_cut + start_s),
                "signals": {},
                "signal_masks": {},
                "signal_bindings": {},
            }
            role_table[local_tick] = chunk
        elif not math.isclose(float(chunk["relative_start_s"]), start_s, rel_tol=0.0, abs_tol=0.5 / _TIME_TICK_HZ):
            raise ValueError("Two condition chunks collide on the adapter's stable time tick.")

        signals = chunk["signals"]
        if model_name in signals:
            other = chunk["signal_bindings"][model_name]["binding_id"]
            raise ValueError(
                f"Bindings {other!r} and {binding_id!r} collide at {model_role}:{model_name} in one chunk."
            )

        value_chunk = np.asarray(values[..., start:end])
        masked_values = np.array(value_chunk, dtype=np.result_type(value_chunk.dtype, np.float32), copy=True)
        masked_values[~condition_chunk] = np.nan
        signals[model_name] = masked_values
        chunk["signal_masks"][model_name] = {
            "observed_mask": np.array(observed[..., start:end], dtype=bool, copy=True),
            "condition_mask": np.array(condition_chunk, dtype=bool, copy=True),
        }
        chunk["signal_bindings"][model_name] = {
            "binding_id": binding_id,
            "semantic_slot": str(getattr(window, "slot")),
            "metadata": copy.deepcopy(dict(metadata)),
        }


def _finalize_chunks(chunk_tables: Mapping[str, Mapping[int, dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    chunks: dict[str, list[dict[str, Any]]] = {}
    for role in ("input", "actuator"):
        ordered = sorted(chunk_tables[role].values(), key=lambda item: float(item["relative_start_s"]))
        total = len(ordered)
        finalized: list[dict[str, Any]] = []
        for index, chunk in enumerate(ordered):
            item = dict(chunk)
            item["chunk_index_in_window"] = index
            item["pos"] = total - index
            finalized.append(item)
        chunks[role] = finalized
    return chunks


def adapt_inverse_control_example(
    *,
    example: Any,
    resolution: Any,
    chunk_length_sec: float,
    stride_sec: float | None = None,
    binding_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    window_index: int | str = 0,
) -> dict[str, Any]:
    """
    Adapt one semantic inverse example to the legacy supervised window.

    ``example`` and ``resolution`` follow the structural contracts of
    :class:`InverseControlExample` and :class:`PolicyResolution`.  Runtime
    imports are intentionally avoided so this adapter remains a thin boundary
    rather than coupling the physical schema to MMT implementation modules.

    Current supervised loss masks complete output vectors, not individual
    coefficients.  In training mode a generated target must consequently have
    full-vector generation and supervision masks.  Partial targets fail fast
    instead of being zero-filled and scored incorrectly.

    Translate semantic windows plus policy masks into the existing supervised representation. For
    each binding, canonicalize scalar axes, construct role-local metadata, and route visible
    context to per-position chunk tables; generated controls are output values with supervision
    masks, never input tokens. Preserve binding audit data even when a binding is not model-
    visible. The resulting window is consumed by the standard embedding/token collation path.
    """

    chunk_length = _positive_finite(chunk_length_sec, name="chunk_length_sec")
    stride = chunk_length if stride_sec is None else _positive_finite(stride_sec, name="stride_sec")
    metadata_overrides = binding_metadata or {}
    if not isinstance(metadata_overrides, Mapping):
        raise TypeError("binding_metadata must be a mapping keyed by binding_id.")

    if not bool(getattr(resolution, "accepted", False)):
        missing = tuple(getattr(resolution, "missing_required_bindings", ()))
        raise ValueError(f"Cannot adapt a rejected inverse-control policy resolution; missing={missing!r}.")
    mode = str(getattr(resolution, "mode", ""))
    if mode not in {"train", "inference"}:
        raise ValueError(f"Policy resolution mode must be 'train' or 'inference', got {mode!r}.")

    t_cut = float(getattr(example, "t_cut"))
    if not math.isfinite(t_cut):
        raise ValueError(f"InverseControlExample.t_cut must be finite, got {t_cut!r}.")

    # Build model inputs and outputs separately while preserving an audit entry for every semantic binding.
    chunk_tables: dict[str, dict[int, dict[str, Any]]] = {"input": {}, "actuator": {}}
    outputs: dict[str, dict[str, Any]] = {}
    binding_audit: dict[str, dict[str, Any]] = {}

    # 1) Validate aligned masks and resolve each signal's actual model-visible role.
    for window in _iter_semantic_windows(example):
        binding_id = str(getattr(window, "binding_id"))
        slot = str(getattr(window, "slot"))
        masks = _resolution_masks(resolution, binding_id=binding_id)
        metadata = _binding_metadata(window, binding_id=binding_id, overrides=metadata_overrides)
        values, observed, condition, supervision, generation = _canonicalize_payload(
            values=getattr(window, "values"),
            observed_mask=getattr(window, "observed_mask"),
            condition_mask=getattr(masks, "condition_mask"),
            supervision_mask=getattr(masks, "supervision_mask"),
            generation_mask=getattr(masks, "generation_mask"),
            metadata=metadata,
            binding_id=binding_id,
        )
        resolved_target_role: str | None = None
        if slot == "control_target":
            has_condition = bool(np.any(condition))
            has_generation = bool(np.any(generation))
            if has_condition and (has_generation or np.any(supervision)):
                raise ValueError(
                    f"Future-control binding {binding_id!r} cannot be both conditioned and generated/supervised."
                )
            if has_condition:
                resolved_target_role = "actuator"
            elif has_generation:
                resolved_target_role = "output"
        model_role, model_name = _model_binding(
            window,
            metadata,
            resolved_target_role=resolved_target_role,
        )

        # 2) Preserve semantic audit metadata for all bindings, including policy-disabled ones.
        binding_audit[binding_id] = {
            "semantic_slot": slot,
            "model_role": model_role,
            "model_name": model_name,
            "observed_mask": observed.copy(),
            "condition_mask": condition.copy(),
            "supervision_mask": supervision.copy(),
            "generation_mask": generation.copy(),
            "metadata": copy.deepcopy(metadata),
        }

        if slot in _CONDITION_SLOTS:
            if np.any(supervision) or np.any(generation):
                raise ValueError(f"Condition binding {binding_id!r} unexpectedly carries target masks.")
            _add_condition_binding(
                chunk_tables=chunk_tables,
                window=window,
                model_role=model_role,
                model_name=model_name,
                metadata=metadata,
                values=values,
                observed=observed,
                condition=condition,
                chunk_length_sec=chunk_length,
                stride_sec=stride,
                t_cut=t_cut,
            )
            continue

        # A future control is a token only when the semantic policy explicitly
        # resolves it as known. Generated controls remain output-only.
        if np.any(condition):
            assert model_role == "actuator"
            _add_condition_binding(
                chunk_tables=chunk_tables,
                window=window,
                model_role=model_role,
                model_name=model_name,
                metadata=metadata,
                values=values,
                observed=observed,
                condition=condition,
                chunk_length_sec=chunk_length,
                stride_sec=stride,
                t_cut=t_cut,
            )
            continue
        if not np.any(generation):
            # Policy-disabled future controls stay visible in the audit map but
            # are absent from both model conditions and output specs.
            continue
        assert model_role == "output"
        if model_name in outputs:
            other = outputs[model_name]["binding_id"]
            raise ValueError(f"Future-control bindings {other!r} and {binding_id!r} share output name {model_name!r}.")

        # 3) The supervised legacy loss uses complete output vectors; partial generated
        # supervision cannot be represented by this adapter and is rejected.
        target_values: np.ndarray | None = None
        if np.any(generation) and mode == "train":
            if not np.all(generation) or not np.all(supervision):
                raise ValueError(
                    f"Generated target {binding_id!r} has a partial element mask that the supervised MMT loss "
                    "cannot represent safely."
                )
            target_values = values.copy()

        outputs[model_name] = {
            # EmbedChunks reads only `values`; all native/mask fields remain audit/eval payloads.
            "values": target_values,
            "native_target": values.copy(),
            "observed_mask": observed.copy(),
            "condition_mask": condition.copy(),
            "supervision_mask": supervision.copy(),
            "generation_mask": generation.copy(),
            "binding_id": binding_id,
            "semantic_slot": slot,
            "metadata": copy.deepcopy(metadata),
        }

    return {
        "shot_id": getattr(example, "shot_id", None),
        "window_index": window_index,
        "t_cut": t_cut,
        "chunks": _finalize_chunks(chunk_tables),
        "output": outputs,
        "inverse_control": {
            "schema": SUPERVISED_ADAPTER_SCHEMA,
            "task_id": getattr(example, "task_id", None),
            "task_revision": getattr(example, "task_revision", None),
            "contract_hash": getattr(example, "contract_hash", None),
            "policy_name": getattr(resolution, "policy_name", None),
            "mode": mode,
            "bindings": binding_audit,
        },
    }


class InverseControlSupervisedAdapter:
    """Reusable callable wrapper around :func:`adapt_inverse_control_example`."""

    def __init__(
        self,
        *,
        chunk_length_sec: float,
        stride_sec: float | None = None,
        binding_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self.chunk_length_sec = _positive_finite(chunk_length_sec, name="chunk_length_sec")
        self.stride_sec = (
            self.chunk_length_sec if stride_sec is None else _positive_finite(stride_sec, name="stride_sec")
        )
        if binding_metadata is not None and not isinstance(binding_metadata, Mapping):
            raise TypeError("binding_metadata must be a mapping keyed by binding_id.")
        self.binding_metadata = copy.deepcopy(dict(binding_metadata or {}))

    def __call__(
        self,
        example: Any,
        resolution: Any | None = None,
        *,
        window_index: int | str = 0,
    ) -> dict[str, Any]:
        # Dataset integration passes one lightweight envelope so this adapter
        # remains directly usable inside ComposeTransforms/DataLoader workers.
        # The explicit (example, resolution) form remains the public leaf API.
        """
        Allow a dataset worker to supply its lightweight example/resolution envelope, or the two
        arguments directly. Both paths use the same adaptation function and immutable
        configuration; missing/rejected examples do not produce model inputs.
        """
        if resolution is None and isinstance(example, Mapping):
            payload = example
            if "inverse_example" not in payload or "inverse_policy" not in payload:
                raise KeyError("Inverse adapter payload requires inverse_example and inverse_policy.")
            window_index = payload.get("window_index", window_index)
            resolution = payload["inverse_policy"]
            example = payload["inverse_example"]
        if resolution is None:
            raise TypeError("InverseControlSupervisedAdapter requires a policy resolution.")
        return adapt_inverse_control_example(
            example=example,
            resolution=resolution,
            chunk_length_sec=self.chunk_length_sec,
            stride_sec=self.stride_sec,
            binding_metadata=self.binding_metadata,
            window_index=window_index,
        )


__all__ = [
    "SUPERVISED_ADAPTER_SCHEMA",
    "InverseControlSupervisedAdapter",
    "adapt_inverse_control_example",
]
