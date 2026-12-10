"""
Compile Task 6 semantics into separate fetch and model metadata views.

Compiles two deliberately different task views. The fetch view contains real physical arrays,
including Ip as a windowing anchor; the model view uses a synthetic Soft-TTD output and the
physical context signals. Keeping these distinct prevents the learning target from being fetched as
if it were a raw diagnostic.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from .contract import DisruptionTaskContract, OUTPUT_CANONICAL_NAME
from .data_protocol import DisruptionDataProtocol


FETCH_TASK_KEY = "_disruption_fetch_task"
FETCH_METADATA_KEY = "_disruption_fetch_metadata"


def build_fetch_task_definition(contract: DisruptionTaskContract) -> dict[str, Any]:
    """Return the internal physical task used only for MAST/TokaMark I/O.

    The physical Ip output gives TokaMark a real timestamp grid on which to
    place ``t_cut``.  The supervised adapter removes it before model-facing
    transforms run.
    """

    # Fetch ordinary context diagnostics and the physical anchor; the model target is derived later.
    input_pairs = [ref.as_pair() for ref in contract.inputs]
    actuator_pairs = [ref.as_pair() for ref in contract.actuators]
    anchor_pair = contract.anchor.as_pair()
    return {
        "task_name": f"{contract.task_id}__physical_fetch",
        "task_type": "markovian",
        "sources_and_signals": {
            "input_name": copy.deepcopy(input_pairs),
            "actuator_name": copy.deepcopy(actuator_pairs),
            "output_name": [copy.deepcopy(anchor_pair)],
        },
        "task_window_segmenter": {
            "input_keys": copy.deepcopy(input_pairs),
            "actuator_keys": copy.deepcopy(actuator_pairs),
            "output_keys": [copy.deepcopy(anchor_pair)],
            "input_length": contract.history_s,
            "output_length": contract.output_length_s,
            "delta": 0.0,
        },
        "stride_window": contract.cadence_s,
    }


def build_disruption_task_metadata(
    *,
    contract: DisruptionTaskContract,
    protocol: DisruptionDataProtocol,
    signals_metadata: Mapping[str, Any],
    fetch_task: Mapping[str, Any],
    fetch_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Build the model-facing role view with one independent scalar output.

    Construct model-facing role metadata without changing the caller's source catalog. Resolve
    physical context metadata from the MAST definitions and attach a synthetic single-scalar output
    so downstream SignalSpec and codec construction use the derived canonical name, identity-scale
    statistics and the task's timing.
    """

    def _context_metadata(
        refs: tuple[Any, ...],
        *,
        role: str,
    ) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for ref in refs:
            name = ref.canonical_name
            raw = signals_metadata.get(name)
            if not isinstance(raw, Mapping):
                raise KeyError(
                    f"Task 6 {role} signal {name!r} is absent from resolved "
                    "signal metadata."
                )
            signal_metadata = copy.deepcopy(dict(raw))
            dt = float(signal_metadata["dt"])
            signal_metadata.update(
                {
                    "length_in_seconds": contract.history_s,
                    "length_in_time_stamps": int(round(contract.history_s / dt)),
                    "stride_in_time_stamps": int(
                        round(contract.cadence_s / dt)
                    ),
                }
            )
            result[name] = signal_metadata
        return result

    input_metadata = _context_metadata(contract.inputs, role="input")
    actuator_metadata = _context_metadata(contract.actuators, role="actuator")

    # Expose an independent identity-normalized scalar rather than reusing the anchor's physical statistics.
    output_metadata = {
        OUTPUT_CANONICAL_NAME: {
            "dt": contract.output_length_s,
            "values_shape": [1],
            "mean": 0.0,
            "std": 1.0,
            "units": "1",
            "length_in_seconds": contract.output_length_s,
            "length_in_time_stamps": 1,
            "stride_in_time_stamps": int(round(contract.cadence_s / contract.output_length_s)),
            "derived": True,
            "target_kind": "soft_ttd",
        }
    }
    # Attach protocol identities to model metadata so the eventual evaluation can verify its data source.
    derived_ref = protocol.payload["derived_split"]
    metadata: dict[str, Any] = {
        "stride_in_secs": contract.cadence_s,
        "input": input_metadata,
        "actuator": actuator_metadata,
        "output": output_metadata,
        "disruption_prediction": {
            "schema": "gentoka.disruption_prediction.runtime/v1",
            "task_id": contract.task_id,
            "task_revision": contract.revision,
            "variant": contract.variant,
            "contract_sha256": contract.contract_sha256,
            "data_protocol_path": str(protocol.path),
            "data_protocol_sha256": protocol.sha256,
            "label_path": str(protocol.label_path),
            "label_sha256": protocol.label_sha256,
            "parent_split_path": str(protocol.parent_split_path),
            "parent_split_sha256": protocol.parent_split_sha256,
            "resolved_split_sha256": derived_ref["ordered_resolved_shot_ids_sha256"],
            "resolved_split_counts": copy.deepcopy(derived_ref["counts"]),
            "stats_path": str(protocol.stats_path),
            "stats_sha256": protocol.stats_sha256,
            "outlier_metadata_path": str(protocol.outlier_metadata_path),
            "outlier_metadata_sha256": protocol.outlier_metadata_sha256,
            "window_grid_path": str(protocol.window_grid_path),
            "window_grid_sha256": protocol.window_grid_sha256,
            "window_grid_source_zarr_root": protocol.payload["window_grid_authority"][
                "source_zarr_root"
            ],
            "window_grid_counts": copy.deepcopy(
                protocol.payload["window_grid_authority"]["counts"]
            ),
            "anchor_signal": contract.anchor.canonical_name,
            "actuator_signals": [
                ref.canonical_name for ref in contract.actuators
            ],
            "output_signal": OUTPUT_CANONICAL_NAME,
            "history_s": contract.history_s,
            "cadence_s": contract.cadence_s,
            "soft_ttd": {
                "safe_s": contract.target.safe_s,
                "urgent_s": contract.target.urgent_s,
                "midpoint_s": contract.target.midpoint_s,
                "scale_s": contract.target.scale_s,
                "non_disruptive_value": contract.target.non_disruptive_value,
            },
            "evaluation": {
                "label_threshold": contract.evaluation.label_threshold,
                "target_shot_fpr": contract.evaluation.target_shot_fpr,
                "warning_min_s": contract.evaluation.warning_min_s,
                "warning_max_s": contract.evaluation.warning_max_s,
                "score_comparator": "ge",
                "min_consecutive_windows": 1,
            },
        },
        FETCH_TASK_KEY: copy.deepcopy(dict(fetch_task)),
        FETCH_METADATA_KEY: copy.deepcopy(dict(fetch_metadata)),
    }
    if protocol.train_window_selection_path is not None:
        selection_ref = protocol.payload.get("train_window_selection_authority")
        if not isinstance(selection_ref, Mapping):
            raise TypeError(
                "Task 6 protocol has a selected-window artifact without its "
                "authority metadata."
            )
        metadata["disruption_prediction"]["train_window_selection"] = {
            "mode": "explicit_window_keys",
            "schema": selection_ref["schema"],
            "policy": selection_ref["policy"],
            "path": str(protocol.train_window_selection_path),
            "sha256": protocol.train_window_selection_sha256,
            "counts": copy.deepcopy(selection_ref["counts"]),
            "parent_window_keys_sha256": selection_ref[
                "parent_window_keys_sha256"
            ],
            "selected_window_keys_sha256": selection_ref[
                "selected_window_keys_sha256"
            ],
        }
    return metadata


def disruption_signals_by_role(dict_metadata: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """
    Infer modalities from the compiled model-facing Task 6 roles.

    Read the compiled input, actuator and output roles for the supervised registry, rather than
    deriving the list from the physical fetch YAML.
    """

    from mmt.data import infer_modality

    result: dict[str, dict[str, str]] = {}
    for role in ("input", "actuator", "output"):
        raw_role = dict_metadata.get(role)
        if not isinstance(raw_role, Mapping):
            raise TypeError(f"Task 6 metadata role {role!r} must be a mapping.")
        result[role] = {
            str(name): infer_modality(tuple(meta.get("values_shape", ())))
            for name, meta in raw_role.items()
            if isinstance(meta, Mapping)
        }
    return result


__all__ = [
    "FETCH_METADATA_KEY",
    "FETCH_TASK_KEY",
    "build_disruption_task_metadata",
    "build_fetch_task_definition",
    "disruption_signals_by_role",
]
