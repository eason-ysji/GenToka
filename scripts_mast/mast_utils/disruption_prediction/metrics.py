"""Pure metrics for the Task 6 disruption-prediction contract.

The module deliberately has no dependency on scikit-learn and performs no
artifact I/O.  It keeps the two evaluation levels separate:

* window metrics compare the continuous Soft-TTD target with the risk score;
* shot metrics apply one validation-selected alarm threshold and judge the
  chronologically first alarm for every shot.

An alarm is always defined as ``score >= threshold``.  This convention is
also used while selecting the threshold, including at tied normal-shot
scores.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np


SOFT_TTD_URGENT_S = 0.010
SOFT_TTD_SAFE_S = 0.100
SOFT_TTD_MIDPOINT_S = 0.0525
SOFT_TTD_SCALE_S = 0.015
SOFT_TTD_BOUNDARY_ATOL_S = 1e-12

DEFAULT_SHOT_FPR_CAP = 0.05
MIN_VALID_WARNING_S = 0.010
MAX_VALID_WARNING_S = 0.100


def _float_vector(value: Any, *, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a one-dimensional numeric array.") from exc
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape!r}.")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values only.")
    return array


def _same_length(*, expected: int, arrays: dict[str, np.ndarray]) -> None:
    for name, array in arrays.items():
        if array.size != expected:
            raise ValueError(
                f"{name} has {array.size} entries, but the other window arrays have {expected}."
            )


def _binary_vector(value: Any, *, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape!r}.")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if array.dtype.kind == "b":
        return array.astype(bool, copy=False)
    try:
        numeric = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must contain booleans or binary 0/1 values.") from exc
    if not np.all(np.isfinite(numeric)) or not np.all((numeric == 0.0) | (numeric == 1.0)):
        raise ValueError(f"{name} must contain booleans or binary 0/1 values only.")
    return numeric.astype(bool)


def _shot_id_vector(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError(f"shot_ids must be one-dimensional, got shape {array.shape!r}.")
    if array.size == 0:
        raise ValueError("shot_ids must not be empty.")
    try:
        numeric = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("shot_ids must contain positive integers.") from exc
    if (
        not np.all(np.isfinite(numeric))
        or not np.all(numeric == np.floor(numeric))
        or not np.all(numeric > 0.0)
    ):
        raise ValueError("shot_ids must contain positive integers only.")
    integers = numeric.astype(np.int64)
    if not np.all(integers.astype(np.float64) == numeric):
        raise ValueError("shot_ids contain integers outside the exactly representable range.")
    return integers


def soft_ttd_target(
    ttd_s: Any,
    *,
    safe_s: float = SOFT_TTD_SAFE_S,
    urgent_s: float = SOFT_TTD_URGENT_S,
    midpoint_s: float = SOFT_TTD_MIDPOINT_S,
    scale_s: float = SOFT_TTD_SCALE_S,
) -> float | np.ndarray:
    """
    Map time-to-disruption in seconds to the fixed Task 6 Soft-TTD target.

    ``TTD <= 10 ms`` maps exactly to one, ``TTD > 100 ms`` maps exactly to
    zero, and the remaining interval uses a decreasing sigmoid centred at
    52.5 ms with scale 15 ms.  The scalar and array paths share the same
    finite-input validation and numerically stable sigmoid implementation.

    Input may be a scalar or array of lead times (seconds); output preserves the input shape and
    stays in [0, 1] for valid times. The bounded transition is applied between the fixed urgent and
    safe boundaries; exact boundary assignments avoid extrapolating sigmoid tails.
    """

    parameter_values: dict[str, float] = {}
    for name, raw in {
        "safe_s": safe_s,
        "urgent_s": urgent_s,
        "midpoint_s": midpoint_s,
        "scale_s": scale_s,
    }.items():
        if isinstance(raw, bool):
            raise ValueError(f"{name} must be finite.")
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be finite.") from exc
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")
        parameter_values[name] = value
    safe = parameter_values["safe_s"]
    urgent_boundary = parameter_values["urgent_s"]
    midpoint = parameter_values["midpoint_s"]
    scale = parameter_values["scale_s"]
    if not urgent_boundary < midpoint < safe:
        raise ValueError("Soft-TTD boundaries must satisfy urgent_s < midpoint_s < safe_s.")
    if scale <= 0.0:
        raise ValueError("scale_s must be positive.")

    try:
        values = np.asarray(ttd_s, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("ttd_s must be numeric.") from exc
    if values.size == 0:
        raise ValueError("ttd_s must not be empty.")
    if not np.all(np.isfinite(values)):
        raise ValueError("ttd_s must contain finite values only.")

    # TTD is commonly obtained by subtracting two absolute timestamps.  Values
    # intended to be exactly 10, 52.5, or 100 ms can therefore land a few ulps
    # away from the decimal boundary (for example, ``1.01 - 1.00``).  Snap
    # only this picosecond-scale neighbourhood to the declared boundary before
    # applying the exact <=/> policy and midpoint-centred sigmoid.
    bounded_values = values.copy()
    bounded_values[np.isclose(
        bounded_values,
        urgent_boundary,
        rtol=0.0,
        atol=SOFT_TTD_BOUNDARY_ATOL_S,
    )] = urgent_boundary
    bounded_values[np.isclose(
        bounded_values,
        safe,
        rtol=0.0,
        atol=SOFT_TTD_BOUNDARY_ATOL_S,
    )] = safe
    bounded_values[np.isclose(
        bounded_values,
        midpoint,
        rtol=0.0,
        atol=SOFT_TTD_BOUNDARY_ATOL_S,
    )] = midpoint

    target = np.empty(values.shape, dtype=np.float64)
    urgent_mask = bounded_values <= urgent_boundary
    safe_mask = bounded_values > safe
    middle = ~(urgent_mask | safe_mask)
    target[urgent_mask] = 1.0
    target[safe_mask] = 0.0

    z = (bounded_values[middle] - midpoint) / scale
    positive = z >= 0.0
    middle_target = np.empty(z.shape, dtype=np.float64)
    # 1 / (1 + exp(z)), written by sign to avoid overflow.
    exp_negative = np.exp(-z[positive])
    middle_target[positive] = exp_negative / (1.0 + exp_negative)
    exp_positive = np.exp(z[~positive])
    middle_target[~positive] = 1.0 / (1.0 + exp_positive)
    target[middle] = middle_target

    if values.ndim == 0:
        return float(target)
    return target


def binary_roc_auc(labels: Any, scores: Any) -> float:
    """
    Return tie-aware binary AUROC without importing scikit-learn.

    Sort finite scores and accumulate the positive/negative ranking statistics with ties sharing
    the same rank. This makes equal scores contribute half credit instead of depending on sample
    order.
    """

    binary = _binary_vector(labels, name="labels")
    risk = _float_vector(scores, name="scores")
    _same_length(expected=binary.size, arrays={"scores": risk})
    positives = int(np.count_nonzero(binary))
    negatives = int(binary.size - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("AUROC requires at least one positive and one negative window.")

    # Count ordered positive-negative score pairs, awarding half credit for ties.
    order = np.argsort(risk, kind="mergesort")
    ordered_scores = risk[order]
    ordered_labels = binary[order]
    favourable_pairs = 0.0
    negatives_before = 0
    start = 0
    while start < binary.size:
        end = start + 1
        while end < binary.size and ordered_scores[end] == ordered_scores[start]:
            end += 1
        group = ordered_labels[start:end]
        group_positives = int(np.count_nonzero(group))
        group_negatives = int(group.size - group_positives)
        favourable_pairs += group_positives * (negatives_before + 0.5 * group_negatives)
        negatives_before += group_negatives
        start = end
    return float(favourable_pairs / (positives * negatives))


def binary_average_precision(labels: Any, scores: Any) -> float:
    """
    Return non-interpolated, tie-grouped binary average precision.

    Group equal scores before computing the precision-recall increments so all examples at a
    threshold enter together. This is stepwise average precision, not trapezoidal integration of a
    PR curve.
    """

    binary = _binary_vector(labels, name="labels")
    risk = _float_vector(scores, name="scores")
    _same_length(expected=binary.size, arrays={"scores": risk})
    positives = int(np.count_nonzero(binary))
    if positives == 0:
        raise ValueError("Average precision requires at least one positive window.")

    # Group ties at one score threshold so AP is independent of tie ordering.
    order = np.argsort(-risk, kind="mergesort")
    ordered_scores = risk[order]
    ordered_labels = binary[order]
    true_positives = 0
    false_positives = 0
    previous_recall = 0.0
    average_precision = 0.0
    start = 0
    while start < binary.size:
        end = start + 1
        while end < binary.size and ordered_scores[end] == ordered_scores[start]:
            end += 1
        group = ordered_labels[start:end]
        group_positives = int(np.count_nonzero(group))
        true_positives += group_positives
        false_positives += int(group.size - group_positives)
        recall = true_positives / positives
        precision = true_positives / (true_positives + false_positives)
        average_precision += (recall - previous_recall) * precision
        previous_recall = recall
        start = end
    return float(average_precision)


@dataclass(frozen=True)
class WindowMetrics:
    windows: int
    positive_windows: int
    negative_windows: int
    mae: float
    auroc: float
    average_precision: float


def compute_window_metrics(
    soft_targets: Any,
    predictions: Any,
    *,
    label_threshold: float = 0.5,
) -> WindowMetrics:
    """Compute the concise Task 6 window-level metric set.

    Soft-TTD is continuous for MAE. For the two ranking metrics, a positive
    window has a Soft-TTD target at or above the frozen label threshold.
    """

    targets = _float_vector(soft_targets, name="soft_targets")
    risk = _float_vector(predictions, name="predictions")
    _same_length(expected=targets.size, arrays={"predictions": risk})
    if not np.all((targets >= 0.0) & (targets <= 1.0)):
        raise ValueError("soft_targets must lie in the closed interval [0, 1].")
    threshold = float(label_threshold)
    if not math.isfinite(threshold) or not 0.0 < threshold <= 1.0:
        raise ValueError("label_threshold must be finite and in (0, 1].")
    # Threshold the reference target for classification metrics but preserve continuous prediction scores.
    labels = targets >= threshold
    positives = int(np.count_nonzero(labels))
    return WindowMetrics(
        windows=int(targets.size),
        positive_windows=positives,
        negative_windows=int(targets.size - positives),
        mae=float(np.mean(np.abs(risk - targets))),
        auroc=binary_roc_auc(labels, risk),
        average_precision=binary_average_precision(labels, risk),
    )


def normal_shot_maxima(
    shot_ids: Any,
    predictions: Any,
    is_disruptive: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ordered validation-normal shot IDs and their maximum scores."""

    shots = _shot_id_vector(shot_ids)
    risk = _float_vector(predictions, name="predictions")
    disruptive = _binary_vector(is_disruptive, name="is_disruptive")
    _same_length(
        expected=shots.size,
        arrays={"predictions": risk, "is_disruptive": disruptive},
    )

    normal_ids: list[int] = []
    maxima: list[float] = []
    for shot_id in np.unique(shots):
        mask = shots == shot_id
        states = disruptive[mask]
        if np.any(states != states[0]):
            raise ValueError(f"Shot {int(shot_id)} has inconsistent is_disruptive values.")
        if not bool(states[0]):
            normal_ids.append(int(shot_id))
            maxima.append(float(np.max(risk[mask])))
    if not normal_ids:
        raise ValueError("Threshold selection requires at least one validation normal shot.")
    return np.asarray(normal_ids, dtype=np.int64), np.asarray(maxima, dtype=np.float64)


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    fpr_cap: float
    normal_shots: int
    allowed_false_positives: int
    observed_false_positives: int
    observed_fpr: float


def _allowed_false_positives(fpr_cap: float, normal_shots: int) -> int:
    try:
        exact_product = Decimal(str(fpr_cap)) * Decimal(normal_shots)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("fpr_cap must be a finite scalar in [0, 1).") from exc
    return int(exact_product // Decimal(1))


def select_alarm_threshold(
    normal_shot_max_scores: Any,
    *,
    fpr_cap: float = DEFAULT_SHOT_FPR_CAP,
) -> ThresholdSelection:
    """Select the most permissive representable threshold under a shot-FPR cap.

    With ``score >= threshold``, at most ``floor(cap * N)`` validation normal
    shots may alarm.  The threshold is one floating-point step above the first
    excluded score.  Consequently, a tie spanning the allowance boundary is
    excluded as a whole instead of violating the cap.
    """

    scores = _float_vector(normal_shot_max_scores, name="normal_shot_max_scores")
    if isinstance(fpr_cap, bool):
        raise ValueError("fpr_cap must be a finite scalar in [0, 1).")
    try:
        cap = float(fpr_cap)
    except (TypeError, ValueError) as exc:
        raise ValueError("fpr_cap must be a finite scalar in [0, 1).") from exc
    if not math.isfinite(cap) or cap < 0.0 or cap >= 1.0:
        raise ValueError("fpr_cap must be a finite scalar in [0, 1).")

    # The cap is a number of normal shots, not a number of windows; exclude the first violating maximum.
    allowed = _allowed_false_positives(cap, int(scores.size))
    descending = np.sort(scores)[::-1]
    first_excluded = float(descending[allowed])
    threshold = float(np.nextafter(first_excluded, math.inf))
    if not math.isfinite(threshold):
        raise ValueError("Cannot represent an alarm threshold above the validation boundary score.")
    observed = int(np.count_nonzero(scores >= threshold))
    if observed > allowed:  # Defensive assertion of the public >= convention.
        raise RuntimeError("Internal threshold selection error: empirical shot-FPR exceeds its cap.")
    return ThresholdSelection(
        threshold=threshold,
        fpr_cap=cap,
        normal_shots=int(scores.size),
        allowed_false_positives=allowed,
        observed_false_positives=observed,
        observed_fpr=float(observed / scores.size),
    )


@dataclass(frozen=True)
class ShotOutcome:
    shot_id: int
    is_disruptive: bool
    classification: str
    first_alarm_s: float | None
    warning_time_s: float | None


@dataclass(frozen=True)
class ShotMetrics:
    threshold: float
    disruptive_shots: int
    normal_shots: int
    true_positives: int
    false_negatives: int
    false_positives: int
    true_negatives: int
    tpr: float
    fpr: float
    median_warning_s: float | None
    outcomes: tuple[ShotOutcome, ...]


def _inclusive_warning_lead(lead_s: float) -> bool:
    # Arithmetic such as (1.01 - 1.00) can land a few ulps outside 10 ms.
    # A picosecond tolerance preserves the intended inclusive decimal bounds
    # without materially expanding the valid prediction interval.
    return (
        lead_s > MIN_VALID_WARNING_S
        or math.isclose(lead_s, MIN_VALID_WARNING_S, rel_tol=0.0, abs_tol=1e-12)
    ) and (
        lead_s < MAX_VALID_WARNING_S
        or math.isclose(lead_s, MAX_VALID_WARNING_S, rel_tol=0.0, abs_tol=1e-12)
    )


def aggregate_shot_metrics(
    shot_ids: Any,
    t_cut_s: Any,
    predictions: Any,
    is_disruptive: Any,
    disruption_time_s: Any,
    *,
    threshold: float,
) -> ShotMetrics:
    """
    Aggregate window risks into Task 6 shot-level outcomes.

    For a disruptive shot, the effective first alarm is the earliest alarm in
    the inclusive 10--100 ms warning interval; alarms outside that interval do
    not count as valid warnings. A normal shot is an FP if any window alarms.
    Ordering is determined from ``t_cut`` rather than input row order, and the
    median warning time is reported across true-positive shots only.

    Join aligned shot IDs, risk scores and event/TTD metadata, then examine chronological threshold
    crossings within each shot. Normal shots contribute false positives; disruptive shots
    distinguish useful warnings in the inclusive lead-time band from alarms outside it. The unit of
    reporting is a shot, not its window count.
    """

    shots = _shot_id_vector(shot_ids)
    cuts = _float_vector(t_cut_s, name="t_cut_s")
    risk = _float_vector(predictions, name="predictions")
    disruptive = _binary_vector(is_disruptive, name="is_disruptive")
    try:
        disruption_times = np.asarray(disruption_time_s, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("disruption_time_s must be a one-dimensional numeric array.") from exc
    if disruption_times.ndim != 1:
        raise ValueError(
            f"disruption_time_s must be one-dimensional, got shape {disruption_times.shape!r}."
        )
    _same_length(
        expected=shots.size,
        arrays={
            "t_cut_s": cuts,
            "predictions": risk,
            "is_disruptive": disruptive,
            "disruption_time_s": disruption_times,
        },
    )
    if isinstance(threshold, bool):
        raise ValueError("threshold must be finite.")
    try:
        alarm_threshold = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("threshold must be finite.") from exc
    if not math.isfinite(alarm_threshold):
        raise ValueError("threshold must be finite.")

    outcomes: list[ShotOutcome] = []
    tp_warnings: list[float] = []
    # Process each complete shot trajectory so repeated alarms count at shot level rather than window level.
    for shot_id in np.unique(shots):
        mask = shots == shot_id
        states = disruptive[mask]
        if np.any(states != states[0]):
            raise ValueError(f"Shot {int(shot_id)} has inconsistent is_disruptive values.")
        event = bool(states[0])
        alarm_cuts = cuts[mask & (risk >= alarm_threshold)]

        if event:
            event_times = disruption_times[mask]
            if not np.all(np.isfinite(event_times)):
                raise ValueError(f"Disruptive shot {int(shot_id)} requires finite disruption_time_s values.")
            if not np.all(event_times == event_times[0]):
                raise ValueError(f"Shot {int(shot_id)} has inconsistent disruption_time_s values.")
            event_time = float(event_times[0])
            valid_alarm_cuts = np.asarray(
                [cut for cut in alarm_cuts if _inclusive_warning_lead(event_time - float(cut))],
                dtype=np.float64,
            )
            first_alarm = float(np.min(valid_alarm_cuts)) if valid_alarm_cuts.size else None
            warning = None if first_alarm is None else float(event_time - first_alarm)
            classification = "TP" if warning is not None else "FN"
            if classification == "TP":
                tp_warnings.append(float(warning))
        else:
            # Negative-shot timestamp fields are intentionally ignored.  The
            # label source contains legacy finite candidate times for some
            # normal shots; they are not physical disruption timestamps.
            first_alarm = float(np.min(alarm_cuts)) if alarm_cuts.size else None
            warning = None
            classification = "FP" if first_alarm is not None else "TN"
        outcomes.append(
            ShotOutcome(
                shot_id=int(shot_id),
                is_disruptive=event,
                classification=classification,
                first_alarm_s=first_alarm,
                warning_time_s=warning,
            )
        )

    true_positives = sum(outcome.classification == "TP" for outcome in outcomes)
    false_negatives = sum(outcome.classification == "FN" for outcome in outcomes)
    false_positives = sum(outcome.classification == "FP" for outcome in outcomes)
    true_negatives = sum(outcome.classification == "TN" for outcome in outcomes)
    disruptive_shots = true_positives + false_negatives
    normal_shots = false_positives + true_negatives
    if disruptive_shots == 0 or normal_shots == 0:
        raise ValueError("Shot TPR/FPR require at least one disruptive and one normal shot.")

    return ShotMetrics(
        threshold=alarm_threshold,
        disruptive_shots=disruptive_shots,
        normal_shots=normal_shots,
        true_positives=true_positives,
        false_negatives=false_negatives,
        false_positives=false_positives,
        true_negatives=true_negatives,
        tpr=float(true_positives / disruptive_shots),
        fpr=float(false_positives / normal_shots),
        median_warning_s=float(np.median(tp_warnings)) if tp_warnings else None,
        outcomes=tuple(outcomes),
    )
