"""Minimal shared metadata/adapter bridge for versioned Task 5 v2 tasks.

The bridge follows one rule only: history inputs and actuators plus future
desired outputs condition the model, while every future actuator is an output.
It deliberately contains no task-specific signal lists.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .reference_adapter_v2 import (
    AffineNormalizationV2,
    BindingAdapterPlanV2,
)
from .schema_v2 import BindingSpecV2, InverseTaskContractV2
from .semantic_window_v2 import TimeGridAuthorityV2


def load_time_grid_authority_v2(
    *,
    contract: InverseTaskContractV2,
    configs_root: str | Path,
) -> tuple[TimeGridAuthorityV2, Path]:
    """Load the convention-based instance time-grid manifest and validate it."""

    path = (
        Path(configs_root)
        / "local_tasks_def"
        / contract.task_id
        / "manifests"
        / f"time_grid.v{contract.time.time_grid_ref.version}.json"
    ).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Task 5 v2 time-grid manifest is missing for "
            f"{contract.task_id}@{contract.revision} ref="
            f"{contract.time.time_grid_ref.version}: {path}"
        )
    authority = TimeGridAuthorityV2.from_json_bytes(path.read_bytes())
    authority.validate_contract(contract)
    return authority, path


def _axis_ids(binding: BindingSpecV2) -> tuple[str, ...]:
    if binding.axis_semantics == "scalar":
        return ()
    if binding.axis_semantics == "physical_component":
        assert binding.component_selector is not None
        return tuple(binding.component_selector.components)
    assert binding.axis_selector is not None
    selector = binding.axis_selector
    if selector.axis == "contour_point":
        prefix = "contour_point"
    elif "thomson" in selector.axis or "major_radius" in selector.axis:
        prefix = "major_radius_source"
    else:
        prefix = selector.axis
    return tuple(
        f"{prefix}:{index:03d}" for index in range(selector.start, selector.stop)
    )


def _semantic_shape(binding: BindingSpecV2) -> tuple[int, ...]:
    components = _axis_ids(binding)
    return () if binding.axis_semantics == "scalar" else (len(components),)


def _is_ordered_component_subset(
    smaller: tuple[str, ...],
    larger: tuple[str, ...],
) -> bool:
    """Return whether unique ``smaller`` IDs preserve their order in ``larger``."""

    if not smaller or len(set(smaller)) != len(smaller) or len(set(larger)) != len(larger):
        return False
    positions = {component_id: index for index, component_id in enumerate(larger)}
    try:
        selected = [positions[component_id] for component_id in smaller]
    except KeyError:
        return False
    return selected == sorted(selected)


def _relative_ticks(
    *,
    binding: BindingSpecV2,
    contract: InverseTaskContractV2,
    time_grid: TimeGridAuthorityV2,
) -> np.ndarray:
    tick_hz = contract.time.tick_hz
    interval = binding.timing.effective_interval
    start_tick = int(round(interval.start_s * tick_hz))
    end_tick = int(round(interval.end_s * tick_hz))
    dt_tick = int(round(time_grid.sample_period_for(binding) * tick_hz))
    if dt_tick <= 0 or start_tick >= end_tick:
        raise ValueError(f"Invalid v2 adapter time grid for {binding.binding_id!r}.")
    ticks = np.arange(start_tick, end_tick, dt_tick, dtype=np.int64)
    if ticks.size == 0:
        raise ValueError(f"Empty v2 adapter time grid for {binding.binding_id!r}.")
    return ticks


def _normalization(
    *,
    binding: BindingSpecV2,
    source_metadata: Mapping[str, Any],
    semantic_shape: tuple[int, ...],
) -> AffineNormalizationV2 | None:
    # Load normalization statistics from source metadata before reconciling the selected semantic axis.
    """
    Start from raw catalog statistics. Preserve scalar signal-global statistics where declared, or
    reorder/select component statistics to the binding's named axis. If normalization has a
    declared content authority, the effective parameters must agree with it. The returned object
    represents affine native-to-model conversion, not a semantic transformation.
    """
    mean_raw = source_metadata.get("mean")
    scale_raw = source_metadata.get("std")
    if mean_raw is None or scale_raw is None:
        return None
    mean_array = np.asarray(mean_raw, dtype=np.float64)
    scale_array = np.asarray(scale_raw, dtype=np.float64)
    if mean_array.shape != scale_array.shape or mean_array.size == 0:
        raise ValueError(
            f"Mean/std shapes disagree for {binding.signal.canonical_name!r}."
        )
    shape = semantic_shape
    if mean_array.size == 1:
        # Preserve the benchmark's historical signal-global normalization.
        mean_scalar = float(mean_array.reshape(-1)[0])
        scale_scalar = float(scale_array.reshape(-1)[0])
        mean = np.full(shape, mean_scalar, dtype=np.float64)
        scale = np.full(shape, scale_scalar, dtype=np.float64)
        payload = {
            "schema": "gentoka.inverse_control.benchmark_affine_normalization/v1",
            "signal": binding.signal.canonical_name,
            "semantic_shape": list(shape),
            "mean": mean_scalar,
            "scale": scale_scalar,
        }
    else:
        stats_ids_raw = source_metadata.get("stats_component_ids")
        if isinstance(stats_ids_raw, (str, bytes)) or not isinstance(stats_ids_raw, (list, tuple)):
            raise ValueError(
                f"Vector statistics for {binding.signal.canonical_name!r} require explicit stats_component_ids."
            )
        stats_ids = tuple(str(item) for item in stats_ids_raw)
        if len(stats_ids) != mean_array.size or len(set(stats_ids)) != len(stats_ids):
            raise ValueError(
                f"Vector statistics component identity is invalid for {binding.signal.canonical_name!r}."
            )
        desired_ids = _axis_ids(binding)
        if not desired_ids or shape != (len(desired_ids),):
            raise ValueError(
                f"Vector statistics require one explicit semantic component axis for "
                f"{binding.signal.canonical_name!r}."
            )
        index_by_id = {component_id: index for index, component_id in enumerate(stats_ids)}
        missing = [component_id for component_id in desired_ids if component_id not in index_by_id]
        if missing:
            raise ValueError(
                f"Vector statistics for {binding.signal.canonical_name!r} lack selected components {missing!r}."
            )
        indices = np.asarray([index_by_id[item] for item in desired_ids], dtype=np.int64)
        mean = mean_array.reshape(-1)[indices]
        scale = scale_array.reshape(-1)[indices]
        payload = {
            "schema": "gentoka.inverse_control.named_component_affine_normalization/v1",
            "signal": binding.signal.canonical_name,
            "component_ids": list(desired_ids),
            "mean": mean.tolist(),
            "scale": scale.tolist(),
        }
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError(
            f"Invalid normalization mean/std for {binding.signal.canonical_name!r}."
        )

    # A declared normalization authority must match the statistics applied by the adapter.
    authority = source_metadata.get("normalization_authority")
    if authority is not None:
        if not isinstance(authority, Mapping):
            raise TypeError(
                f"normalization_authority for {binding.signal.canonical_name!r} must be a mapping."
            )
        artifact_id = str(authority.get("artifact_id", ""))
        artifact_version = str(authority.get("version", ""))
        digest = str(authority.get("sha256", ""))
        if not artifact_id or not artifact_version:
            raise ValueError(
                f"normalization_authority for {binding.signal.canonical_name!r} is incomplete."
            )
    else:
        artifact_id = f"tokamark.stats.{binding.signal.canonical_name}"
        artifact_version = "1"
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    declared = getattr(binding, "normalization_ref", None)
    if declared is not None:
        expected = (
            declared.artifact.artifact_id,
            declared.artifact.version,
            declared.artifact.sha256,
        )
        actual = (artifact_id, artifact_version, digest)
        if actual != expected:
            raise ValueError(
                f"Normalization authority for {binding.binding_id!r} does not match its "
                f"contract reference: expected={expected!r}, actual={actual!r}."
            )
    return AffineNormalizationV2(
        artifact_id=artifact_id,
        artifact_version=artifact_version,
        artifact_sha256=digest,
        mean_native=mean,
        scale_native=scale,
    )


def build_binding_plans_v2(
    *,
    contract: InverseTaskContractV2,
    time_grid: TimeGridAuthorityV2,
    signals_metadata: Mapping[str, Any],
    use_benchmark_normalization: bool = True,
) -> dict[str, BindingAdapterPlanV2]:
    """
    Build deterministic plans without inspecting a runtime window.

    Resolve the canonical semantic axes and relative grid ticks using the time-grid authority.
    Attach a reversible normalization with verified source-statistics identity for each binding.
    Plans are static (no shot samples) and therefore independently validate exact native and model
    array shapes before encoding or decoding.
    """

    # The plans share the same time-grid artifact as semantic materialization.
    time_grid.validate_contract(contract)
    plans: dict[str, BindingAdapterPlanV2] = {}
    for binding in contract.bindings:
        name = binding.signal.canonical_name
        source_metadata = signals_metadata.get(name)
        if not isinstance(source_metadata, Mapping):
            raise KeyError(f"Task 5 v2 signal {name!r} is absent from benchmark metadata.")
        shape = _semantic_shape(binding)
        plans[binding.binding_id] = BindingAdapterPlanV2(
            binding_id=binding.binding_id,
            model_name=name,
            semantic_shape=shape,
            component_ids=_axis_ids(binding),
            relative_time_ticks=_relative_ticks(
                binding=binding,
                contract=contract,
                time_grid=time_grid,
            ),
            semantic_transform_sha256=(
                None
                if binding.semantic_transform_ref is None
                else binding.semantic_transform_ref.sha256
            ),
            normalization=(
                _normalization(
                    binding=binding,
                    source_metadata=source_metadata,
                    semantic_shape=shape,
                )
                if use_benchmark_normalization
                else None
            ),
        )
    return plans


def policy_signal_pairs_v2(
    contract: InverseTaskContractV2,
    policy_id: str,
) -> tuple[tuple[str, str], ...]:
    """Return the ordered physical signal inventory consumed by one policy."""

    policy = contract.policy(policy_id)
    selected: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for binding in contract.bindings:
        include = binding.slot in ("state_history", "control_history")
        include = include or (
            binding.slot == "goal" and binding.group in policy.goal.enabled_groups
        )
        include = include or (
            binding.slot == "control_target"
            and binding.group
            in set(policy.control.generated_groups).union(
                policy.control.known_future_groups
            )
        )
        pair = (binding.signal.source, binding.signal.name)
        if include and pair not in seen:
            seen.add(pair)
            selected.append(pair)
    return tuple(selected)


def build_policy_fetch_task_definition_v2(
    *,
    cfg_task: Mapping[str, Any],
    contract: InverseTaskContractV2,
    policy_id: str,
) -> dict[str, Any]:
    """Build the fetch-only task passed to the shot-level MAST dataset."""

    output = copy.deepcopy(dict(cfg_task))
    pairs = [list(pair) for pair in policy_signal_pairs_v2(contract, policy_id)]
    output["sources_and_signals"] = {
        "input_name": pairs,
        "actuator_name": [],
        "output_name": [],
    }
    output["data_fetch"] = {"signals": copy.deepcopy(pairs)}
    return output


def _model_role(binding: BindingSpecV2, contract: InverseTaskContractV2, policy_id: str) -> str | None:
    policy = contract.policy(policy_id)
    if binding.slot == "state_history":
        return "input"
    if binding.slot == "control_history":
        return "actuator"
    if binding.slot == "goal" and binding.group in policy.goal.enabled_groups:
        return "actuator"
    if binding.slot == "control_target":
        if binding.group in policy.control.generated_groups:
            return "output"
        if binding.group in policy.control.known_future_groups:
            return "actuator"
    return None


def build_inverse_task_metadata_v2(
    *,
    contract: InverseTaskContractV2,
    policy_id: str,
    signals_metadata: Mapping[str, Any],
    time_grid: TimeGridAuthorityV2,
) -> dict[str, Any]:
    """
    Compile one strict v2 contract into the existing supervised metadata view.

    Produce both the raw fetch catalog and role-scoped supervised metadata from contract and
    binding plans. Keep the full raw axis for source reader validation; model-facing component
    subsets get the corresponding exact statistics and shapes. History and desired future states
    enter context, while generated future actions are output bindings. The bridge derives these
    roles from semantics rather than a task-specific signal list.
    """

    policy = contract.policy(policy_id)
    plans = build_binding_plans_v2(
        contract=contract,
        time_grid=time_grid,
        signals_metadata=signals_metadata,
    )
    output: dict[str, Any] = {
        "stride_in_secs": contract.time.candidate_stride_s,
        "input": {},
        "actuator": {},
        "output": {},
        "signal_catalog": {},
        "inverse_control": {
            "schema": contract.schema,
            "task_id": contract.task_id,
            "task_revision": contract.revision,
            "policy_id": policy.policy_id,
            "bindings": {},
        },
    }

    # Emit both the signal catalog for fetching raw records and the role metadata for exact binding layouts.
    for binding in contract.bindings:
        name = binding.signal.canonical_name
        raw = signals_metadata.get(name)
        if not isinstance(raw, Mapping):
            raise KeyError(f"Task 5 v2 signal {name!r} is absent from benchmark metadata.")
        plan = plans[binding.binding_id]
        catalog = copy.deepcopy(dict(raw))
        catalog.update(
            {
                "dt": time_grid.sample_period_for(binding),
                "native_units": binding.value_space.native_units,
                "value_representation": binding.value_space.representation,
                "values_shape": list(plan.semantic_shape or (1,)),
                "component_ids": list(plan.component_ids),
                "semantic_transform_sha256": plan.semantic_transform_sha256,
                "quality_rule_sha256": binding.quality_rule_ref.sha256,
            }
        )
        if binding.component_selector is not None:
            catalog.update(
                {
                    "component_catalog_sha256": binding.component_selector.catalog_ref.sha256,
                    "component_evidence_sha256": binding.component_selector.evidence_ref.sha256,
                }
            )
        if binding.axis_selector is not None:
            catalog.update(
                {
                    "axis_id": binding.axis_selector.axis,
                    "axis_order": binding.axis_selector.order,
                }
            )
        previous_catalog = output["signal_catalog"].get(name)
        if previous_catalog is None:
            output["signal_catalog"][name] = catalog
        else:
            for key in (
                "dt",
                "native_units",
                "value_representation",
                "semantic_transform_sha256",
                "quality_rule_sha256",
                "component_catalog_sha256",
                "component_evidence_sha256",
                "axis_id",
                "axis_order",
            ):
                if previous_catalog.get(key) != catalog.get(key):
                    raise ValueError(
                        f"Bindings for signal {name!r} disagree on runtime metadata field {key!r}."
                    )
            # One raw physical signal can legitimately serve different
            # semantic slots through nested named selectors.  Task 5-1, for
            # example, keeps the complete PF-current axis in history but
            # excludes P3 from the future circuit goal because no P3 voltage
            # is generated.  Preserve the largest declared source axis in the
            # raw signal catalog while retaining each binding's exact shape in
            # its role metadata and adapter plan.  Non-nested axes remain
            # ambiguous and therefore fail closed.
            previous_ids = tuple(previous_catalog.get("component_ids", ()))
            current_ids = tuple(catalog.get("component_ids", ()))
            if previous_ids != current_ids:
                previous_set = set(previous_ids)
                current_set = set(current_ids)
                if (
                    not previous_ids
                    or not current_ids
                    or len(previous_set) != len(previous_ids)
                    or len(current_set) != len(current_ids)
                    or not (
                        _is_ordered_component_subset(previous_ids, current_ids)
                        or _is_ordered_component_subset(current_ids, previous_ids)
                    )
                ):
                    raise ValueError(
                        f"Bindings for signal {name!r} declare non-nested component axes: "
                        f"{previous_ids!r} versus {current_ids!r}."
                    )
                if previous_set < current_set:
                    output["signal_catalog"][name] = catalog
            elif previous_catalog.get("values_shape") != catalog.get("values_shape"):
                raise ValueError(
                    f"Bindings for signal {name!r} disagree on runtime metadata field "
                    "'values_shape' without a distinct named component selector."
                )

        interval = binding.timing.effective_interval
        role = _model_role(binding, contract, policy_id)
        output["inverse_control"]["bindings"][binding.binding_id] = {
            "slot": binding.slot,
            "group": binding.group,
            "signal": name,
            "role": role,
            "relative_start_s": interval.start_s,
            "relative_end_s": interval.end_s,
            "binding_plan_sha256": plan.sha256(),
        }
        if role is None:
            continue
        role_metadata = copy.deepcopy(catalog)
        # The raw-signal catalog deliberately keeps source-axis statistics so
        # the loader can validate and normalize the complete physical record.
        # A model role, however, may expose only a named component subset.  In
        # that case publish the exact binding-plan statistics; evaluation and
        # native decoding must never try to broadcast a 12-channel raw vector
        # onto (for example) the six selected fuelling valves.
        raw_mean = np.asarray(raw.get("mean")) if raw.get("mean") is not None else None
        if plan.normalization is not None and raw_mean is not None and raw_mean.size > 1:
            role_metadata["mean"] = plan.normalization.mean_native.tolist()
            role_metadata["std"] = plan.normalization.scale_native.tolist()
            role_metadata["stats_component_ids"] = list(plan.component_ids)
        dt = float(role_metadata["dt"])
        role_metadata.update(
            {
                "length_in_seconds": interval.duration_s,
                "length_in_time_stamps": int(round(interval.duration_s / dt)),
                "stride_in_time_stamps": int(
                    round(contract.time.candidate_stride_s / dt)
                ),
                "inverse_binding_ids": [binding.binding_id],
            }
        )
        if name in output[role]:
            output[role][name]["inverse_binding_ids"].append(binding.binding_id)
        else:
            output[role][name] = role_metadata

    if not output["input"] or not output["output"]:
        raise ValueError("A supervised Task 5 v2 task requires input history and actuator targets.")
    return output


__all__ = [
    "build_binding_plans_v2",
    "build_inverse_task_metadata_v2",
    "build_policy_fetch_task_definition_v2",
    "load_time_grid_authority_v2",
    "policy_signal_pairs_v2",
]
