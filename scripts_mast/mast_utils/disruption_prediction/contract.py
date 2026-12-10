"""
Strict semantic contract for Task 6 disruption prediction.

Compile a versioned benchmark task YAML into immutable signal, target, evaluation and data-protocol
authority. Consumers in metadata, training, adaptation and evaluation share this contract instead
of independently interpreting YAML fields. The SHA identifies canonical JSON semantics; the
protocol path and SHA bind the external split and label authority.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mmt.utils.paths import REPO_ROOT


TASK_SCHEMA = "gentoka.disruption_prediction.task_definition/v1"
OUTPUT_CANONICAL_NAME = "derived-disruption_soft_ttd"


@dataclass(frozen=True)
class SignalRef:
    source: str
    signal: str

    @property
    def canonical_name(self) -> str:
        return f"{self.source}-{self.signal}"

    def as_pair(self) -> list[str]:
        return [self.source, self.signal]


@dataclass(frozen=True)
class SoftTTDTarget:
    """
    Time constants are in seconds relative to an event, not sample indices. The adapter supplies a
    dimensionless scalar using these parameters; normal shots are assigned the declared constant
    independently of any candidate event time.
    """
    safe_s: float
    urgent_s: float
    midpoint_s: float
    scale_s: float
    non_disruptive_value: float


@dataclass(frozen=True)
class EvaluationPolicy:
    label_threshold: float
    target_shot_fpr: float
    warning_min_s: float
    warning_max_s: float


@dataclass(frozen=True)
class TargetWeightedMSEPolicy:
    """Train-only relative sample weighting for the scalar Soft-TTD output."""

    alpha: float
    normalization: str
    train_only: bool


@dataclass(frozen=True)
class DisruptionTaskContract:
    """
    Frozen Task 6 revision, including physical inputs, physical grid anchor and synthetic learned
    output. The history, stride and output lengths describe the window builder in seconds. Optional
    training-only selection and loss-weighting policies are carried alongside the shared evaluation
    semantics.
    """
    task_id: str
    revision: str
    variant: str
    inputs: tuple[SignalRef, ...]
    anchor: SignalRef
    output: SignalRef
    history_s: float
    cadence_s: float
    output_length_s: float
    target: SoftTTDTarget
    evaluation: EvaluationPolicy
    data_protocol_path: Path
    data_protocol_sha256: str
    contract_sha256: str
    training_window_selection: str | None = None
    training_loss_policy: TargetWeightedMSEPolicy | None = None
    actuators: tuple[SignalRef, ...] = ()


def _require_mapping(value: Any, *, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping, got {type(value).__name__}.")
    return value


def _require_float(value: Any, *, path: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{path} must be numeric, not boolean.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{path} must be finite, got {value!r}.")
    return number


def _signal_ref(value: Any, *, path: str) -> SignalRef:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
        raise TypeError(f"{path} must be a two-element [source, signal] pair.")
    source, signal = (str(value[0]).strip(), str(value[1]).strip())
    if not source or not signal or "-" in source:
        raise ValueError(f"{path} contains an invalid signal pair: {value!r}.")
    return SignalRef(source=source, signal=signal)


def _signal_refs(value: Any, *, path: str) -> tuple[SignalRef, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{path} must be a sequence of signal pairs.")
    refs = tuple(_signal_ref(item, path=f"{path}[{index}]") for index, item in enumerate(value))
    names = [ref.canonical_name for ref in refs]
    if not refs or len(names) != len(set(names)):
        raise ValueError(f"{path} must contain at least one unique signal pair.")
    return refs


def _resolve_repo_path(raw: Any, *, path: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{path} must be a non-empty path string.")
    value = Path(raw).expanduser()
    return value.resolve() if value.is_absolute() else (REPO_ROOT / value).resolve()


def _canonical_contract_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def contract_from_task_definition(
    cfg_task: Mapping[str, Any],
    *,
    expected_revision: str | None = None,
) -> DisruptionTaskContract:
    """
    Parse and fail-closed validate one versioned Task 6 definition.

    The boundary checks the outer task type and identity, then checks that signal inventories,
    timing, Soft-TTD definition and evaluation parameters agree with the supported revision.
    Training-only optional policies are validated rather than inferred from the variant. Data
    authority references are resolved against the repository and the final canonical payload is
    hashed. Returns the typed contract, not the model's fetch or role metadata.
    """

    # 1) Resolve schema and task identity before examining variant-dependent fields.
    task_id = str(cfg_task.get("task_name") or "").strip()
    if cfg_task.get("task_type") != "disruption_prediction":
        raise ValueError(f"Task {task_id!r} is not a disruption_prediction task.")
    raw = _require_mapping(cfg_task.get("disruption_prediction"), path="disruption_prediction")
    if raw.get("schema") != TASK_SCHEMA:
        raise ValueError(f"Unsupported disruption task schema {raw.get('schema')!r}.")

    identity = _require_mapping(raw.get("task"), path="disruption_prediction.task")
    declared_id = str(identity.get("id") or "").strip()
    revision = str(identity.get("revision") or "").strip()
    variant = str(identity.get("variant") or "").strip()
    if not task_id or declared_id != task_id:
        raise ValueError(f"Task identity mismatch: task_name={task_id!r}, contract={declared_id!r}.")
    if str(identity.get("family") or "") != "task_6" or not revision or not variant:
        raise ValueError("Task 6 identity requires family=task_6, revision, and variant.")
    if expected_revision is not None and revision != str(expected_revision):
        raise ValueError(
            f"Task 6 revision mismatch: requested {expected_revision!r}, YAML declares {revision!r}."
        )

    # 2) Resolve the exact input/actuator inventory; no generic diagnostic fallback.
    sources = _require_mapping(cfg_task.get("sources_and_signals"), path="sources_and_signals")
    # Interpret the signal roles declared by this exact task revision.
    inputs = _signal_refs(sources.get("input_name"), path="sources_and_signals.input_name")
    actuator_raw = sources.get("actuator_name")
    actuators = (
        ()
        if actuator_raw in (None, [])
        else _signal_refs(actuator_raw, path="sources_and_signals.actuator_name")
    )
    expected_pf_context = (SignalRef("pf_active", "coil_voltage"),)
    full_inputs = (
        "summary-ip",
        "interferometer-n_e_line",
        "summary-power_radiated",
        "spectrometer_visible-filter_spectrometer_dalpha_voltage",
        "soft_x_rays-horizontal_cam_lower",
        "equilibrium-q95",
        "equilibrium-li",
        "equilibrium-whmd",
        "equilibrium-minor_radius",
    )
    if revision == "0.4.0":
        family_specs = {
            "task_6-1": (
                "full_9_plus_pf_command",
                full_inputs,
                expected_pf_context,
            ),
            "task_6-2": (
                "reduced_5_signal",
                (
                    "summary-ip",
                    "interferometer-n_e_line",
                    "spectrometer_visible-filter_spectrometer_dalpha_voltage",
                    "soft_x_rays-horizontal_cam_lower",
                    "equilibrium-minor_radius",
                ),
                (),
            ),
            "task_6-3": (
                "ip_only",
                ("summary-ip",),
                (),
            ),
        }
        expected_spec = family_specs.get(task_id)
        if (
            expected_spec is None
            or variant != expected_spec[0]
            or tuple(ref.canonical_name for ref in inputs) != expected_spec[1]
            or actuators != expected_spec[2]
        ):
            raise ValueError(
                "Task 6 v0.4.0 family baseline requires the frozen task-specific "
                "input and actuator roles."
            )
    elif revision in {"0.5.0", "0.6.0"}:
        expected_inputs = (
            "summary-ip",
            "interferometer-n_e_line",
            "summary-power_radiated",
            "spectrometer_visible-filter_spectrometer_dalpha_voltage",
            "soft_x_rays-horizontal_cam_lower",
            "equilibrium-q95",
            "equilibrium-li",
            "equilibrium-whmd",
            "equilibrium-minor_radius",
        )
        if (
            task_id != "task_6-1"
            or variant != "full_9_plus_pf_command"
            or tuple(ref.canonical_name for ref in inputs) != expected_inputs
            or actuators != expected_pf_context
        ):
            raise ValueError(
                f"Task 6 v{revision} is the task_6-1 full-9 plus "
                "pf_active-coil_voltage single-variable probe."
            )
    elif actuators:
        raise ValueError("Task 6 revisions before v0.4.0 do not define actuator signals.")
    # All variants share a scalar target, regardless of the number of context diagnostics.
    output_refs = _signal_refs(sources.get("output_name"), path="sources_and_signals.output_name")
    if len(output_refs) != 1 or output_refs[0].canonical_name != OUTPUT_CANONICAL_NAME:
        raise ValueError(f"Task 6 output must be the single derived signal {OUTPUT_CANONICAL_NAME!r}.")

    # 3) Ensure all cuts have the revision-specific history and cadence.
    time = _require_mapping(raw.get("time"), path="disruption_prediction.time")
    # Validate causal history duration and revision-specific candidate spacing in seconds.
    anchor = _signal_ref(time.get("anchor_signal"), path="disruption_prediction.time.anchor_signal")
    history_s = _require_float(time.get("history_s"), path="disruption_prediction.time.history_s")
    cadence_s = _require_float(time.get("cadence_s"), path="disruption_prediction.time.cadence_s")
    if anchor not in inputs:
        raise ValueError("Task 6 anchor_signal must also be a declared input.")
    if time.get("history_interval") != "left_closed_right_open":
        raise ValueError("Task 6 history must use the causal [t_cut-history, t_cut) interval.")
    expected_cadence_by_revision = {
        "0.1.0": 0.025,
        "0.2.0": 0.010,
        "0.3.0": 0.010,
        "0.4.0": 0.010,
        "0.5.0": 0.010,
        "0.6.0": 0.010,
    }
    expected_cadence = expected_cadence_by_revision.get(revision)
    if expected_cadence is None:
        raise ValueError(f"Unsupported Task 6 revision {revision!r}.")
    if not math.isclose(history_s, 0.100, abs_tol=1e-12) or not math.isclose(
        cadence_s,
        expected_cadence,
        abs_tol=1e-12,
    ):
        raise ValueError(
            f"Task 6 {revision} fixes history_s=0.100 and cadence_s={expected_cadence:.3f}."
        )

    # Cross-check the generic segmenter settings against the Task 6 contract.
    segmenter = _require_mapping(cfg_task.get("task_window_segmenter"), path="task_window_segmenter")
    if _signal_refs(segmenter.get("input_keys"), path="task_window_segmenter.input_keys") != inputs:
        raise ValueError("Task 6 segmenter inputs disagree with sources_and_signals inputs.")
    segmenter_actuator_raw = segmenter.get("actuator_keys")
    segmenter_actuators = (
        ()
        if segmenter_actuator_raw in (None, [])
        else _signal_refs(
            segmenter_actuator_raw,
            path="task_window_segmenter.actuator_keys",
        )
    )
    if segmenter_actuators != actuators:
        raise ValueError(
            "Task 6 segmenter actuators disagree with sources_and_signals actuators."
        )
    if _signal_refs(segmenter.get("output_keys"), path="task_window_segmenter.output_keys") != output_refs:
        raise ValueError("Task 6 segmenter output disagrees with the derived output.")
    if not math.isclose(_require_float(segmenter.get("input_length"), path="task_window_segmenter.input_length"), history_s, abs_tol=1e-12):
        raise ValueError("Task 6 segmenter input_length disagrees with history_s.")
    output_length_s = _require_float(segmenter.get("output_length"), path="task_window_segmenter.output_length")
    if not math.isclose(output_length_s, 0.001, abs_tol=1e-12):
        raise ValueError("Task 6 derived output must be represented by one 1 ms scalar slot.")
    if not math.isclose(_require_float(segmenter.get("delta"), path="task_window_segmenter.delta"), 0.0, abs_tol=1e-12):
        raise ValueError("Task 6 v1 requires delta=0.")
    if not math.isclose(_require_float(cfg_task.get("stride_window"), path="stride_window"), cadence_s, abs_tol=1e-12):
        raise ValueError("Task 6 stride_window disagrees with cadence_s.")

    # The target is a dimensionless risk derived from TTD in seconds, not a fetched diagnostic.
    target_raw = _require_mapping(raw.get("target"), path="disruption_prediction.target")
    if target_raw.get("kind") != "soft_ttd" or target_raw.get("post_disruption_windows") != "reject":
        raise ValueError("Task 6 v1 requires Soft-TTD and rejects post-disruption windows.")
    target = SoftTTDTarget(
        safe_s=_require_float(target_raw.get("safe_s"), path="target.safe_s"),
        urgent_s=_require_float(target_raw.get("urgent_s"), path="target.urgent_s"),
        midpoint_s=_require_float(target_raw.get("midpoint_s"), path="target.midpoint_s"),
        scale_s=_require_float(target_raw.get("scale_s"), path="target.scale_s"),
        non_disruptive_value=_require_float(target_raw.get("non_disruptive_value"), path="target.non_disruptive_value"),
    )
    if target != SoftTTDTarget(0.100, 0.010, 0.0525, 0.015, 0.0):
        raise ValueError("Task 6 Soft-TTD constants differ from the frozen target definition.")

    output_raw = _require_mapping(raw.get("output"), path="disruption_prediction.output")
    if (
        _signal_ref(output_raw.get("signal"), path="disruption_prediction.output.signal") != output_refs[0]
        or output_raw.get("canonical_name") != OUTPUT_CANONICAL_NAME
        or output_raw.get("representation") != "scalar"
        or output_raw.get("normalization") != "identity"
    ):
        raise ValueError("Task 6 output semantics must be the independent identity-normalized Soft-TTD scalar.")

    # 4) Freeze evaluation semantics independently of the training sampler and objective.
    eval_raw = _require_mapping(raw.get("evaluation"), path="disruption_prediction.evaluation")
    if eval_raw.get("score_comparator") != "ge" or int(eval_raw.get("min_consecutive_windows", 0)) != 1:
        raise ValueError("Task 6 v1 uses >= alarms with min_consecutive_windows=1.")
    evaluation = EvaluationPolicy(
        label_threshold=_require_float(eval_raw.get("label_threshold"), path="evaluation.label_threshold"),
        target_shot_fpr=_require_float(eval_raw.get("target_shot_fpr"), path="evaluation.target_shot_fpr"),
        warning_min_s=_require_float(eval_raw.get("warning_min_s"), path="evaluation.warning_min_s"),
        warning_max_s=_require_float(eval_raw.get("warning_max_s"), path="evaluation.warning_max_s"),
    )
    if evaluation != EvaluationPolicy(0.5, 0.05, 0.010, 0.100):
        raise ValueError("Task 6 evaluation constants differ from the frozen protocol.")

    # 5) Validate any training-only sampling and weighting authorities.
    training_raw = raw.get("training")
    if revision == "0.1.0":
        if training_raw not in (None, {}):
            raise ValueError("Task 6 v0.1.0 does not define train-only window selection.")
        training_window_selection = None
    else:
        training = _require_mapping(training_raw, path="disruption_prediction.training")
        training_window_selection = str(training.get("window_selection") or "").strip()
        expected_selection_by_revision = {
            "0.2.0": "frozen_balanced_soft_ttd_v1",
            "0.3.0": "frozen_natural_strata_v1",
            "0.4.0": "frozen_natural_strata_v1",
            "0.5.0": "frozen_model_hardness_mixed_v1",
            "0.6.0": "frozen_model_hardness_mixed_v1",
        }
        expected_selection = expected_selection_by_revision[revision]
        if training_window_selection != expected_selection:
            raise ValueError(
                f"Task 6 v{revision} requires training.window_selection="
                f"{expected_selection!r}."
            )
    training_loss_raw = (
        None
        if revision == "0.1.0"
        else _require_mapping(training_raw, path="disruption_prediction.training").get("loss")
    )
    if revision != "0.6.0":
        if training_loss_raw not in (None, {}):
            raise ValueError(
                f"Task 6 v{revision} does not define target-weighted training loss."
            )
        training_loss_policy = None
    else:
        loss = _require_mapping(
            training_loss_raw,
            path="disruption_prediction.training.loss",
        )
        expected_keys = {
            "kind",
            "sample_weight",
            "alpha",
            "normalization",
            "train_only",
        }
        if set(loss) != expected_keys:
            raise ValueError(
                "Task 6 v0.6.0 training.loss must contain exactly "
                f"{sorted(expected_keys)!r}."
            )
        alpha = _require_float(
            loss.get("alpha"),
            path="disruption_prediction.training.loss.alpha",
        )
        if (
            loss.get("kind") != "target_weighted_mse"
            or loss.get("sample_weight") != "linear_soft_ttd"
            or not math.isclose(alpha, 0.5, abs_tol=1e-12)
            or loss.get("normalization") != "sum_weights"
            or loss.get("train_only") is not True
        ):
            raise ValueError(
                "Task 6 v0.6.0 fixes train-only target-weighted MSE to "
                "w(y)=1+0.5*y with sum-of-weights normalization."
            )
        training_loss_policy = TargetWeightedMSEPolicy(
            alpha=alpha,
            normalization="sum_weights",
            train_only=True,
        )

    # Pin the frozen data protocol by content digest before returning the task contract.
    protocol_ref = _require_mapping(raw.get("data_protocol"), path="disruption_prediction.data_protocol")
    protocol_sha = str(protocol_ref.get("sha256") or "").strip().lower()
    if len(protocol_sha) != 64 or any(ch not in "0123456789abcdef" for ch in protocol_sha):
        raise ValueError("Task 6 data_protocol.sha256 must be a lowercase SHA-256 digest.")

    return DisruptionTaskContract(
        task_id=task_id,
        revision=revision,
        variant=variant,
        inputs=inputs,
        anchor=anchor,
        output=output_refs[0],
        history_s=history_s,
        cadence_s=cadence_s,
        output_length_s=output_length_s,
        target=target,
        evaluation=evaluation,
        data_protocol_path=_resolve_repo_path(protocol_ref.get("path"), path="data_protocol.path"),
        data_protocol_sha256=protocol_sha,
        contract_sha256=_canonical_contract_hash(raw),
        training_window_selection=training_window_selection,
        training_loss_policy=training_loss_policy,
        actuators=actuators,
    )


def validate_disruption_eval_data_config(data_cfg: Mapping[str, Any]) -> None:
    """
    Reject cache policies that would truncate Task 6 shot trajectories.

    Inspect runtime data options before constructing evaluation loaders. The dense, chronological
    evaluation protocol is incompatible with sample-selection or cache settings that silently omit
    windows.
    """

    cache = data_cfg.get("cache") or {}
    if not isinstance(cache, Mapping):
        raise TypeError("Task 6 evaluation data.cache must be a mapping.")
    max_windows = cache.get("max_windows") or {}
    if not isinstance(max_windows, Mapping):
        raise TypeError("Task 6 evaluation data.cache.max_windows must be a mapping.")
    limited = {
        split: max_windows.get(split)
        for split in ("val", "test")
        if max_windows.get(split) is not None
    }
    if limited:
        raise ValueError(
            "Task 6 evaluation forbids val/test max-window caps because disruption metrics "
            f"require complete shot trajectories; configured={limited!r}."
        )
    selection = cache.get("window_selection")
    if selection not in (None, {}):
        raise ValueError(
            "Task 6 evaluation forbids cache.window_selection because disruption metrics "
            "require the complete frozen window grid."
        )


__all__ = [
    "DisruptionTaskContract",
    "EvaluationPolicy",
    "OUTPUT_CANONICAL_NAME",
    "SignalRef",
    "SoftTTDTarget",
    "TargetWeightedMSEPolicy",
    "TASK_SCHEMA",
    "contract_from_task_definition",
    "validate_disruption_eval_data_config",
]
