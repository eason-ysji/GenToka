"""
Pinned label authority and pretrain-aligned split protocol for Task 6.

The task contract points to a pinned protocol JSON. This module resolves its label, parent-split,
normalization, outlier, dense-window and optional selected-training-window authorities, checking
the exact bytes before trusting derived counts or identities. Consumers get ordered split lists and
a lookup table, not a freshly sampled train/validation/test split.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mmt.utils.paths import REPO_ROOT

from .contract import DisruptionTaskContract


DATA_PROTOCOL_SCHEMA = "gentoka.disruption_prediction.data_protocol/v1"
WINDOW_GRID_SCHEMA = "gentoka.disruption_prediction.window_grid/v1"
TRAIN_WINDOW_SELECTION_SCHEMA = (
    "gentoka.disruption_prediction.train_window_selection/v1"
)
WINDOW_GRID_DTYPE = np.dtype(
    [
        ("split", "u1"),
        ("shot_id", "<i8"),
        ("first_t_cut_s", "<f8"),
        ("window_count", "<i4"),
        ("positive_windows", "<i4"),
    ]
)
TRAIN_WINDOW_SELECTION_DTYPE = np.dtype(
    [
        ("shot_id", "<i8"),
        ("window_index", "<i4"),
        ("stratum", "u1"),
    ]
)
WINDOW_GRID_SPLIT_CODES = {"train": 0, "val": 1, "test": 2}
TRAIN_WINDOW_STRATA = {
    "normal_zero": 0,
    "disruptive_safe_zero": 1,
    "warning_early": 2,
    "warning_high": 3,
    "too_late": 4,
}
BALANCED_SOFT_TTD_SELECTION_POLICY = "frozen_balanced_soft_ttd_v1"
NATURAL_STRATA_SELECTION_POLICY = "frozen_natural_strata_v1"
MODEL_HARD_SELECTION_POLICY = "frozen_model_hardness_mixed_v1"
MODEL_HARD_SELECTION_ALLOCATION = "baseline_exact_quotas_mixed_hardness_v1"
MODEL_HARD_SELECTION_AUDIT_SCHEMA = "gentoka.task6_model_hard_selection_audit/v1"
NATURAL_STRATA_SELECTION_BUDGET = 113_148
MODEL_HARD_SELECTION_FRACTION = 0.5


def proportional_stratum_quotas(
    capacities: Mapping[str, int],
    *,
    budget: int,
) -> dict[str, int]:
    """Allocate a fixed budget by Hamilton's largest-remainder method.

    Input order is the deterministic tie-break.  Task 6 callers pass the
    canonical ``TRAIN_WINDOW_STRATA`` order, so regeneration is independent of
    dictionary sorting conventions and floating-point rounding.
    """

    names = list(capacities)
    if names != list(TRAIN_WINDOW_STRATA):
        raise ValueError(
            "Task 6 proportional allocation requires canonical stratum order."
        )
    normalized = {name: int(capacities[name]) for name in names}
    if any(value < 0 for value in normalized.values()):
        raise ValueError("Task 6 stratum capacities must be non-negative.")
    total = sum(normalized.values())
    budget_i = int(budget)
    if total <= 0 or budget_i < 0 or budget_i > total:
        raise ValueError(
            f"Task 6 proportional selection budget {budget_i} is outside 0..{total}."
        )

    # Allocate whole-window quotas first, then distribute the residual by largest remainder.
    quotas = {
        name: (budget_i * normalized[name]) // total
        for name in names
    }
    remaining = budget_i - sum(quotas.values())
    ranked = sorted(
        names,
        key=lambda name: (
            -((budget_i * normalized[name]) % total),
            names.index(name),
        ),
    )
    for name in ranked[:remaining]:
        quotas[name] += 1
    if sum(quotas.values()) != budget_i:
        raise RuntimeError("Task 6 proportional allocation did not exhaust its budget.")
    return quotas


@dataclass(frozen=True)
class DisruptionShotLabel:
    shot_id: int
    is_disruptive: bool | None
    t_disruption_s: float | None
    status: str


@dataclass(frozen=True)
class DisruptionWindowGrid:
    split: str
    shot_id: int
    first_t_cut_s: float
    window_count: int
    positive_windows: int

    def t_cuts(self, *, cadence_s: float) -> np.ndarray:
        return self.first_t_cut_s + float(cadence_s) * np.arange(
            self.window_count,
            dtype=np.float64,
        )


@dataclass(frozen=True)
class DisruptionDataProtocol:
    """
    Loaded authority data and the paths and SHA-256 digests needed to replay it. eligible_labels is
    the valid shot subset; derived_splits retain parent order after eligibility filtering.
    window_grids is split- then shot-keyed. The optional structured training table identifies
    selected windows but does not redefine the evaluation grids.
    """
    path: Path
    sha256: str
    label_path: Path
    label_sha256: str
    parent_split_path: Path
    parent_split_sha256: str
    stats_path: Path
    stats_sha256: str
    outlier_metadata_path: Path
    outlier_metadata_sha256: str
    window_grid_path: Path
    window_grid_sha256: str
    window_grids: Mapping[str, Mapping[int, DisruptionWindowGrid]]
    labels: Mapping[int, DisruptionShotLabel]
    eligible_labels: Mapping[int, DisruptionShotLabel]
    parent_splits: Mapping[str, tuple[int, ...]]
    derived_splits: Mapping[str, tuple[int, ...]]
    payload: Mapping[str, Any]
    train_window_selection_path: Path | None = None
    train_window_selection_sha256: str | None = None
    train_window_selection: np.ndarray | None = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_path(raw: Any, *, field: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{field} must be a non-empty path string.")
    path = Path(raw).expanduser()
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def _verify_file(ref: Mapping[str, Any], *, field: str) -> tuple[Path, str]:
    path = _resolve_path(ref.get("path"), field=f"{field}.path")
    expected = str(ref.get("sha256") or "").strip().lower()
    if len(expected) != 64:
        raise ValueError(f"{field}.sha256 must contain 64 hexadecimal characters.")
    if not path.is_file():
        raise FileNotFoundError(f"Task 6 authority is absent: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"Task 6 {field} SHA mismatch: expected={expected}, actual={actual}, path={path}.")
    return path, actual


def _parse_optional_float(raw: str, *, field: str) -> float | None:
    text = str(raw or "").strip()
    if not text:
        return None
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite when present, got {raw!r}.")
    return value


def _load_labels(path: Path, authority: Mapping[str, Any]) -> dict[int, DisruptionShotLabel]:
    """
    Parse labeled shots from the pinned CSV and establish a single source for class, status and
    event time. Invalid or ineligible rows remain distinguishable from valid normal shots; normal
    candidate event times do not become targets.
    """
    columns = authority.get("columns")
    if not isinstance(columns, Mapping):
        raise TypeError("Task 6 label_authority.columns must be a mapping.")
    required_keys = {"shot_id", "is_disruptive", "disruption_time_s", "status"}
    if set(columns) != required_keys:
        raise ValueError(f"Task 6 label column contract must be exactly {sorted(required_keys)!r}.")
    allowed = set(authority.get("allowed_statuses") or ())
    if allowed != {"valid", "secondary_disruption", "invalid", "missing_signal"}:
        raise ValueError("Task 6 label authority declares an unexpected status vocabulary.")

    labels: dict[int, DisruptionShotLabel] = {}
    with path.open(mode="r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required_columns = {str(columns[key]) for key in required_keys}
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                f"Task 6 label CSV is missing required columns {sorted(required_columns)!r}; "
                f"found {reader.fieldnames!r}."
            )
        for row_index, row in enumerate(reader, start=2):
            shot_raw = str(row[str(columns["shot_id"])] or "").strip()
            if not shot_raw:
                raise ValueError(f"Task 6 label CSV row {row_index} has an empty shot ID.")
            shot_id = int(shot_raw)
            if shot_id <= 0 or shot_id in labels:
                raise ValueError(f"Task 6 label CSV has invalid or duplicate shot ID {shot_id}.")
            status = str(row[str(columns["status"])] or "").strip()
            if status not in allowed:
                raise ValueError(f"Task 6 label CSV row {row_index} has unknown status {status!r}.")
            disruptive_raw = str(row[str(columns["is_disruptive"])] or "").strip()
            time_raw = row[str(columns["disruption_time_s"])]

            if status in {"valid", "secondary_disruption"}:
                if disruptive_raw not in {"0", "1"}:
                    raise ValueError(f"Task 6 usable label row {row_index} must contain binary is_disruptive.")
                is_disruptive: bool | None = disruptive_raw == "1"
                parsed_time = _parse_optional_float(time_raw, field=f"row {row_index} disruption time")
                if is_disruptive:
                    if parsed_time is None or parsed_time <= 0:
                        raise ValueError(f"Task 6 disruptive row {row_index} requires a positive disruption time.")
                    normalized_time = parsed_time
                else:
                    # Candidate peak times attached to negative shots are not event labels.
                    normalized_time = None
            else:
                is_disruptive = None
                normalized_time = None

            labels[shot_id] = DisruptionShotLabel(
                shot_id=shot_id,
                is_disruptive=is_disruptive,
                t_disruption_s=normalized_time,
                status=status,
            )

    expected = authority.get("counts")
    if not isinstance(expected, Mapping):
        raise TypeError("Task 6 label_authority.counts must be a mapping.")
    status_counts = Counter(label.status for label in labels.values())
    valid = [label for label in labels.values() if label.status == "valid"]
    actual = {
        "rows": len(labels),
        "valid": len(valid),
        "valid_disruptive": sum(label.is_disruptive is True for label in valid),
        "valid_non_disruptive": sum(label.is_disruptive is False for label in valid),
        "secondary_disruption": status_counts["secondary_disruption"],
        "invalid": status_counts["invalid"],
        "missing_signal": status_counts["missing_signal"],
    }
    if dict(expected) != actual:
        raise ValueError(f"Task 6 label counts disagree: expected={dict(expected)!r}, actual={actual!r}.")
    return labels


def _manifest_array(payload: Mapping[str, Any], name: str) -> tuple[int, ...]:
    raw = payload.get(f"{name}_shot_ids", payload.get(name))
    if raw is None:
        raise KeyError(f"Task 6 parent split is missing {name!r}.")
    values = tuple(int(item) for item in np.asarray(raw).ravel())
    if any(value <= 0 for value in values) or len(values) != len(set(values)):
        raise ValueError(f"Task 6 parent split {name!r} has invalid or duplicate shot IDs.")
    return values


def _hash_ids(values: Sequence[int]) -> str:
    encoded = json.dumps(list(values), separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _hash_splits(splits: Mapping[str, Sequence[int]]) -> str:
    payload = {name: list(splits[name]) for name in ("train", "val", "test")}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def hash_window_keys(keys: Sequence[tuple[int, int]]) -> str:
    """Hash a sorted sequence of integer ``(shot_id, window_index)`` keys."""

    digest = hashlib.sha256()
    previous: tuple[int, int] | None = None
    for raw_shot_id, raw_window_index in keys:
        key = (int(raw_shot_id), int(raw_window_index))
        if previous is not None and key <= previous:
            raise ValueError("Window keys must be strictly increasing before hashing.")
        digest.update(f"{key[0]}:{key[1]}\n".encode("ascii"))
        previous = key
    return digest.hexdigest()


def _window_stratum(
    *,
    label: DisruptionShotLabel,
    t_cut_s: float,
    contract: DisruptionTaskContract,
) -> int:
    if label.is_disruptive is False:
        return TRAIN_WINDOW_STRATA["normal_zero"]
    if label.is_disruptive is not True or label.t_disruption_s is None:
        raise ValueError(f"Task 6 selected window references an unusable label {label}.")
    ttd_s = float(label.t_disruption_s) - float(t_cut_s)
    tolerance = 1e-12
    if ttd_s > contract.target.safe_s + tolerance:
        return TRAIN_WINDOW_STRATA["disruptive_safe_zero"]
    if ttd_s > contract.target.midpoint_s + tolerance:
        return TRAIN_WINDOW_STRATA["warning_early"]
    if ttd_s >= contract.target.urgent_s - tolerance:
        return TRAIN_WINDOW_STRATA["warning_high"]
    if ttd_s > 0.0:
        return TRAIN_WINDOW_STRATA["too_late"]
    raise ValueError("Task 6 selected train window is not strictly pre-disruption.")


def _load_train_window_selection(
    *,
    authority: Mapping[str, Any],
    grids: Mapping[int, DisruptionWindowGrid],
    labels: Mapping[int, DisruptionShotLabel],
    contract: DisruptionTaskContract,
) -> tuple[Path, str, np.ndarray]:
    """
    Read the pinned selection authority and verify the selection against dense train grids, label-
    derived time-to-disruption strata, and expected quotas. Validate identities and timestamps,
    class/stratum counts and canonical deterministic metadata before returning the structured NumPy
    table. This is training sampling only, not a new shot split.
    """
    if authority.get("schema") != TRAIN_WINDOW_SELECTION_SCHEMA:
        raise ValueError(
            "Task 6 train-window selection has unsupported schema "
            f"{authority.get('schema')!r}."
        )
    path, sha256 = _verify_file(
        authority,
        field="train_window_selection_authority",
    )
    # 1) Validate the binary table layout before using the row fields.
    raw = np.load(path, allow_pickle=False)
    if (
        not isinstance(raw, np.ndarray)
        or raw.ndim != 1
        or raw.dtype != TRAIN_WINDOW_SELECTION_DTYPE
    ):
        raise ValueError(
            "Task 6 train-window selection must be a 1-D "
            f"{TRAIN_WINDOW_SELECTION_DTYPE!r} array: {path}."
        )

    selected_keys = [
        (int(row["shot_id"]), int(row["window_index"]))
        for row in raw
    ]
    if selected_keys != sorted(set(selected_keys)):
        raise ValueError(
            "Task 6 train-window selection keys must be unique and sorted."
        )

    policy = str(authority.get("policy") or "").strip()
    if policy != contract.training_window_selection:
        raise ValueError(
            "Task 6 train-window selection policy disagrees with the task contract."
        )

    # Reconstruct the parent window population and strata from the authoritative label and grid tables.
    expected_all_keys: list[tuple[int, int]] = []
    expected_nonzero_keys: list[tuple[int, int]] = []
    available_counts = {name: 0 for name in TRAIN_WINDOW_STRATA}
    observed_counts = {name: 0 for name in TRAIN_WINDOW_STRATA}
    code_to_name = {code: name for name, code in TRAIN_WINDOW_STRATA.items()}
    for shot_id, grid in sorted(grids.items()):
        label = labels[shot_id]
        cuts = grid.t_cuts(cadence_s=contract.cadence_s)
        for window_index, t_cut_s in enumerate(cuts):
            key = (int(shot_id), int(window_index))
            expected_all_keys.append(key)
            stratum = _window_stratum(
                label=label,
                t_cut_s=float(t_cut_s),
                contract=contract,
            )
            available_counts[code_to_name[stratum]] += 1
            if stratum >= TRAIN_WINDOW_STRATA["warning_early"]:
                expected_nonzero_keys.append(key)

    expected_key_set = set(expected_all_keys)
    unexpected = [key for key in selected_keys if key not in expected_key_set]
    if unexpected:
        raise ValueError(
            "Task 6 train-window selection contains keys outside the frozen "
            f"train grid: {unexpected[:10]!r}."
        )

    selected_nonzero_keys: list[tuple[int, int]] = []
    selected_shots: set[int] = set()
    observed_shot_stratum_quotas: Counter[tuple[int, int]] = Counter()
    # Check each selected key and stratum against its parent shot before accepting the artifact.
    for row, key in zip(raw, selected_keys, strict=True):
        shot_id, window_index = key
        grid = grids[shot_id]
        label = labels[shot_id]
        t_cut_s = float(
            grid.first_t_cut_s + contract.cadence_s * window_index
        )
        expected_stratum = _window_stratum(
            label=label,
            t_cut_s=t_cut_s,
            contract=contract,
        )
        observed_stratum = int(row["stratum"])
        if observed_stratum != expected_stratum:
            raise ValueError(
                "Task 6 train-window selection stratum mismatch for "
                f"{key}: expected={expected_stratum}, observed={observed_stratum}."
            )
        stratum_name = code_to_name[observed_stratum]
        observed_counts[stratum_name] += 1
        observed_shot_stratum_quotas[(shot_id, observed_stratum)] += 1
        if observed_stratum >= TRAIN_WINDOW_STRATA["warning_early"]:
            selected_nonzero_keys.append(key)
        selected_shots.add(shot_id)

    # 2) Verify the quota and selection rules of the specific revision.
    if policy == BALANCED_SOFT_TTD_SELECTION_POLICY:
        if selected_nonzero_keys != expected_nonzero_keys:
            missing = sorted(
                set(expected_nonzero_keys).difference(selected_nonzero_keys)
            )
            extra = sorted(
                set(selected_nonzero_keys).difference(expected_nonzero_keys)
            )
            raise ValueError(
                "Task 6 balanced train-window selection must retain every "
                f"Soft-TTD>0 window: missing={missing[:5]!r}, extra={extra[:5]!r}."
            )

        nonzero_count = len(expected_nonzero_keys)
        expected_normal_zero = nonzero_count // 2
        expected_disruptive_safe = nonzero_count - expected_normal_zero
        if observed_counts["normal_zero"] != expected_normal_zero:
            raise ValueError(
                "Task 6 selected normal-zero count disagrees with the frozen "
                "1:1 zero/nonzero policy."
            )
        if observed_counts["disruptive_safe_zero"] != expected_disruptive_safe:
            raise ValueError(
                "Task 6 selected disruptive-safe-zero count disagrees with the "
                "frozen 1:1 zero/nonzero policy."
            )
    elif policy == NATURAL_STRATA_SELECTION_POLICY:
        if (
            authority.get("allocation")
            != "hamilton_natural_strata_fixed_budget_v1"
        ):
            raise ValueError(
                "Task 6 natural-strata selection requires the frozen Hamilton "
                "allocation rule."
            )
        if int(authority.get("selection_budget", -1)) != (
            NATURAL_STRATA_SELECTION_BUDGET
        ):
            raise ValueError(
                "Task 6 natural-strata selection budget disagrees with the "
                f"frozen value {NATURAL_STRATA_SELECTION_BUDGET}."
            )
        expected_counts = proportional_stratum_quotas(
            available_counts,
            budget=NATURAL_STRATA_SELECTION_BUDGET,
        )
        if observed_counts != expected_counts:
            raise ValueError(
                "Task 6 selected stratum counts disagree with the frozen "
                f"natural distribution: expected={expected_counts!r}, "
                f"actual={observed_counts!r}."
            )
    elif policy == MODEL_HARD_SELECTION_POLICY:
        if authority.get("allocation") != MODEL_HARD_SELECTION_ALLOCATION:
            raise ValueError(
                "Task 6 model-hard selection requires the frozen baseline-quota "
                "allocation rule."
            )
        if int(authority.get("selection_budget", -1)) != (
            NATURAL_STRATA_SELECTION_BUDGET
        ):
            raise ValueError(
                "Task 6 model-hard selection budget disagrees with the frozen "
                f"value {NATURAL_STRATA_SELECTION_BUDGET}."
            )
        hard_fraction = float(authority.get("hard_fraction", math.nan))
        if not math.isclose(
            hard_fraction,
            MODEL_HARD_SELECTION_FRACTION,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "Task 6 model-hard selection requires an exact 50% hard fraction."
            )
        expected_counts = proportional_stratum_quotas(
            available_counts,
            budget=NATURAL_STRATA_SELECTION_BUDGET,
        )
        if observed_counts != expected_counts:
            raise ValueError(
                "Task 6 model-hard selection changed the frozen natural stratum "
                f"counts: expected={expected_counts!r}, actual={observed_counts!r}."
            )

        baseline_ref = authority.get("baseline_selection_authority")
        if not isinstance(baseline_ref, Mapping):
            raise TypeError(
                "Task 6 model-hard selection requires baseline_selection_authority."
            )
        if baseline_ref.get("schema") != TRAIN_WINDOW_SELECTION_SCHEMA:
            raise ValueError("Task 6 model-hard baseline selection schema disagrees.")
        baseline_path, baseline_sha = _verify_file(
            baseline_ref,
            field="baseline_selection_authority",
        )
        baseline = np.load(baseline_path, allow_pickle=False)
        if (
            not isinstance(baseline, np.ndarray)
            or baseline.ndim != 1
            or baseline.dtype != TRAIN_WINDOW_SELECTION_DTYPE
        ):
            raise ValueError(
                "Task 6 model-hard baseline selection has an invalid array contract."
            )
        baseline_keys = [
            (int(row["shot_id"]), int(row["window_index"]))
            for row in baseline
        ]
        if baseline_keys != sorted(set(baseline_keys)):
            raise ValueError(
                "Task 6 model-hard baseline selection keys must be unique and sorted."
            )
        if baseline_ref.get("selected_window_keys_sha256") != hash_window_keys(
            baseline_keys
        ):
            raise ValueError(
                "Task 6 model-hard baseline selected-key hash disagrees."
            )
        baseline_shot_stratum_quotas: Counter[tuple[int, int]] = Counter(
            (int(row["shot_id"]), int(row["stratum"]))
            for row in baseline
        )
        if observed_shot_stratum_quotas != baseline_shot_stratum_quotas:
            raise ValueError(
                "Task 6 model-hard selection changed exact per-shot/per-stratum quotas."
            )

        audit_ref = authority.get("selection_audit_authority")
        if not isinstance(audit_ref, Mapping):
            raise TypeError(
                "Task 6 model-hard selection requires selection_audit_authority."
            )
        if audit_ref.get("schema") != MODEL_HARD_SELECTION_AUDIT_SCHEMA:
            raise ValueError("Task 6 model-hard selection audit schema disagrees.")
        audit_path, _audit_sha = _verify_file(
            audit_ref,
            field="selection_audit_authority",
        )
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        audit_candidate = audit.get("candidate")
        audit_baseline = audit.get("baseline")
        audit_hard_slots = audit.get("hard_slots")
        audit_invariants = audit.get("invariants")
        if (
            audit.get("schema") != MODEL_HARD_SELECTION_AUDIT_SCHEMA
            or audit.get("policy") != MODEL_HARD_SELECTION_POLICY
            or audit.get("allocation") != MODEL_HARD_SELECTION_ALLOCATION
            or not math.isclose(
                float(audit.get("hard_fraction", math.nan)),
                MODEL_HARD_SELECTION_FRACTION,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            or not isinstance(audit_candidate, Mapping)
            or audit_candidate.get("sha256") != sha256
            or audit_candidate.get("selected_window_keys_sha256")
            != hash_window_keys(selected_keys)
            or int(audit_candidate.get("selected_windows", -1)) != int(raw.size)
            or int(audit_candidate.get("selected_shots", -1)) != len(selected_shots)
            or not isinstance(audit_baseline, Mapping)
            or audit_baseline.get("sha256") != baseline_sha
            or not isinstance(audit_hard_slots, Mapping)
            or int(audit_hard_slots.get("requested", -1))
            != NATURAL_STRATA_SELECTION_BUDGET // 2
            or int(audit_hard_slots.get("actual", -1))
            != NATURAL_STRATA_SELECTION_BUDGET // 2
            or not math.isclose(
                float(audit_hard_slots.get("actual_fraction", math.nan)),
                MODEL_HARD_SELECTION_FRACTION,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            or not isinstance(audit_invariants, Mapping)
            or not audit_invariants
            or not all(value is True for value in audit_invariants.values())
        ):
            raise ValueError(
                "Task 6 model-hard selection audit disagrees with its frozen authority."
            )
    else:
        raise ValueError(f"Unsupported Task 6 train-window selection policy {policy!r}.")
    # Selection must preserve representation of every shot in its parent grid.
    if selected_shots != set(grids):
        missing_shots = sorted(set(grids).difference(selected_shots))
        raise ValueError(
            "Task 6 train-window selection must cover every train shot; "
            f"missing={missing_shots[:10]!r}."
        )

    # 3) Recompute summary counts and window-key digests from the actual selected rows.
    declared_counts = authority.get("counts")
    actual_counts = {
        "parent_windows": len(expected_all_keys),
        "selected_windows": int(raw.size),
        "selected_shots": len(selected_shots),
        "strata": observed_counts,
    }
    if declared_counts != actual_counts:
        raise ValueError(
            "Task 6 train-window selection counts disagree: "
            f"expected={declared_counts!r}, actual={actual_counts!r}."
        )
    if authority.get("available_strata") != available_counts:
        raise ValueError(
            "Task 6 train-window selection available-stratum counts disagree."
        )
    if authority.get("parent_window_keys_sha256") != hash_window_keys(
        expected_all_keys
    ):
        raise ValueError("Task 6 train-window selection parent-key hash disagrees.")
    if authority.get("selected_window_keys_sha256") != hash_window_keys(
        selected_keys
    ):
        raise ValueError("Task 6 train-window selection selected-key hash disagrees.")
    return path, sha256, raw


def _load_window_grids(
    *,
    path: Path,
    authority: Mapping[str, Any],
    derived: Mapping[str, tuple[int, ...]],
    eligible: Mapping[int, DisruptionShotLabel],
    contract: DisruptionTaskContract,
) -> dict[str, dict[int, DisruptionWindowGrid]]:
    """
    Load the authority describing complete cut-time support per shot and split. Check shot
    membership, counts and timestamp metadata against the derived cohorts and contract cadence
    before exposing the per-shot grid lookup.
    """
    if authority.get("schema") != WINDOW_GRID_SCHEMA:
        raise ValueError(f"Unsupported Task 6 window-grid schema {authority.get('schema')!r}.")
    frozen_fields = {
        "anchor_signal": contract.anchor.canonical_name,
        "history_interval": "left_closed_right_open",
        "disruptive_cut_policy": "t_cut < t_disruption_s",
    }
    for field, expected in frozen_fields.items():
        if authority.get(field) != expected:
            raise ValueError(
                f"Task 6 window-grid {field} disagrees: expected={expected!r}, "
                f"actual={authority.get(field)!r}."
            )
    for field, expected in {
        "history_s": contract.history_s,
        "output_length_s": contract.output_length_s,
        "cadence_s": contract.cadence_s,
    }.items():
        actual = float(authority.get(field, math.nan))
        if not math.isfinite(actual) or not math.isclose(actual, expected, abs_tol=1e-12):
            raise ValueError(
                f"Task 6 window-grid {field} disagrees: expected={expected}, actual={actual}."
            )

    raw = np.load(path, allow_pickle=False)
    if not isinstance(raw, np.ndarray) or raw.ndim != 1 or raw.dtype != WINDOW_GRID_DTYPE:
        raise ValueError(
            f"Task 6 window-grid authority must be a 1-D {WINDOW_GRID_DTYPE!r} array: {path}."
        )
    valid_codes = set(WINDOW_GRID_SPLIT_CODES.values())
    if any(int(code) not in valid_codes for code in raw["split"]):
        raise ValueError("Task 6 window-grid authority contains an unknown split code.")

    result: dict[str, dict[int, DisruptionWindowGrid]] = {}
    actual_counts: dict[str, dict[str, int]] = {}
    # Rebuild each split's dense per-shot grid from the stored records.
    for split, code in WINDOW_GRID_SPLIT_CODES.items():
        rows = raw[raw["split"] == code]
        shot_ids = tuple(int(value) for value in rows["shot_id"])
        expected_ids = tuple(sorted(int(value) for value in derived[split]))
        if shot_ids != expected_ids:
            raise ValueError(
                f"Task 6 window-grid {split} shot IDs disagree with the frozen derived split."
            )
        grids: dict[int, DisruptionWindowGrid] = {}
        for row in rows:
            shot_id = int(row["shot_id"])
            first_t_cut = float(row["first_t_cut_s"])
            count = int(row["window_count"])
            positive = int(row["positive_windows"])
            if not math.isfinite(first_t_cut) or count <= 0 or not 0 <= positive <= count:
                raise ValueError(f"Task 6 window-grid row is invalid for shot {shot_id}.")
            label = eligible[shot_id]
            grid = DisruptionWindowGrid(
                split=split,
                shot_id=shot_id,
                first_t_cut_s=first_t_cut,
                window_count=count,
                positive_windows=positive,
            )
            cuts = grid.t_cuts(cadence_s=contract.cadence_s)
            if label.is_disruptive:
                assert label.t_disruption_s is not None
                if not np.all(cuts < float(label.t_disruption_s)):
                    raise ValueError(
                        f"Task 6 window-grid includes a post-disruption cut for shot {shot_id}."
                    )
                expected_positive = int(
                    np.count_nonzero(
                        (float(label.t_disruption_s) - cuts)
                        <= contract.target.midpoint_s + 1e-12
                    )
                )
                if positive != expected_positive or positive <= 0:
                    raise ValueError(
                        f"Task 6 window-grid positive-window count disagrees for shot {shot_id}."
                    )
            elif positive != 0:
                raise ValueError(
                    f"Task 6 normal shot {shot_id} must have zero positive windows in the grid."
                )
            grids[shot_id] = grid
        counts = [grid.window_count for grid in grids.values()]
        actual_counts[split] = {
            "shots": len(grids),
            "windows": int(sum(counts)),
            "min_windows": min(counts),
            "max_windows": max(counts),
        }
        result[split] = grids
    if authority.get("counts") != actual_counts:
        raise ValueError(
            f"Task 6 window-grid counts disagree: expected={authority.get('counts')!r}, "
            f"actual={actual_counts!r}."
        )
    if int(authority.get("zero_window_shots", -1)) != 0:
        raise ValueError("Task 6 window-grid authority must contain zero zero-window shots.")
    if int(authority.get("disruptive_without_positive_windows", -1)) != 0:
        raise ValueError(
            "Task 6 window-grid authority must contain no disruptive shot without positives."
        )
    return result


def load_disruption_data_protocol(contract: DisruptionTaskContract) -> DisruptionDataProtocol:
    """
    Load every pinned Task 6 authority and validate the derived split.

    Pipeline: resolve and hash protocol -> load pinned source authorities -> reproduce eligible
    shots in the parent split order -> validate derived split identities -> validate the dense
    grids -> optionally load a training-only selection. Missing or mismatched authority is a hard
    error; no fallback statistics, event labels or shuffled split are substituted.
    """

    # 1) Load the root protocol authority and compare bytes to its task-level digest.
    if not contract.data_protocol_path.is_file():
        raise FileNotFoundError(f"Task 6 data protocol is absent: {contract.data_protocol_path}")
    actual_protocol_sha = sha256_file(contract.data_protocol_path)
    if actual_protocol_sha != contract.data_protocol_sha256:
        raise ValueError(
            "Task 6 data protocol SHA mismatch: "
            f"expected={contract.data_protocol_sha256}, actual={actual_protocol_sha}."
        )
    payload = json.loads(contract.data_protocol_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != DATA_PROTOCOL_SCHEMA:
        raise ValueError(f"Unsupported Task 6 data protocol: {contract.data_protocol_path}.")

    label_ref = payload.get("label_authority")
    parent_ref = payload.get("parent_split")
    stats_ref = payload.get("signal_stats_authority")
    outlier_ref = payload.get("outlier_metadata_authority")
    window_grid_ref = payload.get("window_grid_authority")
    if not all(
        isinstance(item, Mapping)
        for item in (label_ref, parent_ref, stats_ref, outlier_ref, window_grid_ref)
    ):
        raise TypeError(
            "Task 6 data protocol requires label, parent split, signal stats, outlier, and "
            "window-grid authorities."
        )
    # Verify every referenced artifact before reading its contents as a data authority.
    label_path, label_sha = _verify_file(label_ref, field="label_authority")
    parent_path, parent_sha = _verify_file(parent_ref, field="parent_split")
    stats_path, stats_sha = _verify_file(stats_ref, field="signal_stats_authority")
    outlier_path, outlier_sha = _verify_file(
        outlier_ref,
        field="outlier_metadata_authority",
    )
    window_grid_path, window_grid_sha = _verify_file(
        window_grid_ref,
        field="window_grid_authority",
    )
    # 2) Reconstruct label eligibility and the ordered parent partition.
    labels = _load_labels(label_path, label_ref)
    eligible = {shot_id: label for shot_id, label in labels.items() if label.status == "valid"}

    raw_parent = np.load(parent_path, allow_pickle=True)
    if not isinstance(raw_parent, np.ndarray) or raw_parent.ndim != 0 or not isinstance(raw_parent.item(), Mapping):
        raise ValueError(f"Task 6 parent split must be a pickled 0-d mapping: {parent_path}.")
    parent_payload = raw_parent.item()
    parent = {name: _manifest_array(parent_payload, name) for name in ("train", "val", "test")}
    if set(parent["train"]) & set(parent["val"]) or set(parent["train"]) & set(parent["test"]) or set(parent["val"]) & set(parent["test"]):
        raise ValueError("Task 6 parent splits are not pairwise disjoint.")
    expected_parent_counts = parent_ref.get("counts")
    actual_parent_counts = {name: len(values) for name, values in parent.items()}
    if dict(expected_parent_counts or {}) != actual_parent_counts:
        raise ValueError(
            f"Task 6 parent split counts disagree: expected={expected_parent_counts!r}, "
            f"actual={actual_parent_counts!r}."
        )

    # 3) Validate the explicit exclusion ledger before filtering parent shot membership.
    derived_ref = payload.get("derived_split")
    if not isinstance(derived_ref, Mapping):
        raise TypeError("Task 6 derived_split must be a mapping.")
    excluded_raw = derived_ref.get("explicit_excluded_shot_ids") or []
    if (
        isinstance(excluded_raw, (str, bytes))
        or not isinstance(excluded_raw, Sequence)
    ):
        raise TypeError(
            "Task 6 derived_split.explicit_excluded_shot_ids must be a sequence."
        )
    excluded = tuple(int(shot_id) for shot_id in excluded_raw)
    if (
        len(excluded) != len(set(excluded))
        or any(shot_id not in eligible for shot_id in excluded)
    ):
        raise ValueError(
            "Task 6 explicit exclusions must be unique valid-labeled shots."
        )
    parent_union = set().union(*(set(values) for values in parent.values()))
    if any(shot_id not in parent_union for shot_id in excluded):
        raise ValueError(
            "Task 6 explicit exclusions must belong to the frozen parent split."
        )
    exclusion_records = derived_ref.get("explicit_exclusions") or []
    if (
        isinstance(exclusion_records, (str, bytes))
        or not isinstance(exclusion_records, Sequence)
    ):
        raise TypeError(
            "Task 6 derived_split.explicit_exclusions must be a sequence."
        )
    record_ids: list[int] = []
    for record in exclusion_records:
        if not isinstance(record, Mapping):
            raise TypeError("Task 6 explicit exclusion records must be mappings.")
        shot_id = int(record.get("shot_id"))
        reason = str(record.get("reason") or "").strip()
        if not reason:
            raise ValueError(
                f"Task 6 explicit exclusion {shot_id} requires a reason."
            )
        record_ids.append(shot_id)
    if tuple(record_ids) != excluded:
        raise ValueError(
            "Task 6 explicit exclusion records disagree with their ID list."
        )
    # Filter within the ordered parent splits, preserving their original split membership and order.
    excluded_set = set(excluded)
    derived = {
        name: tuple(
            shot_id
            for shot_id in parent[name]
            if shot_id in eligible and shot_id not in excluded_set
        )
        for name in ("train", "val", "test")
    }
    # 4) Compare derived class counts and ordered shot hashes with the pinned declarations.
    expected_counts = derived_ref.get("counts")
    actual_counts: dict[str, dict[str, int]] = {}
    for name, values in derived.items():
        actual_counts[name] = {
            "total": len(values),
            "disruptive": sum(eligible[shot_id].is_disruptive is True for shot_id in values),
            "non_disruptive": sum(eligible[shot_id].is_disruptive is False for shot_id in values),
        }
    if expected_counts != actual_counts:
        raise ValueError(f"Task 6 derived split counts disagree: expected={expected_counts!r}, actual={actual_counts!r}.")
    expected_hashes = derived_ref.get("ordered_shot_ids_sha256")
    actual_hashes = {name: _hash_ids(values) for name, values in derived.items()}
    if expected_hashes != actual_hashes:
        raise ValueError(f"Task 6 derived split hashes disagree: expected={expected_hashes!r}, actual={actual_hashes!r}.")
    combined_hash = _hash_splits(derived)
    if derived_ref.get("ordered_resolved_shot_ids_sha256") != combined_hash:
        raise ValueError("Task 6 combined derived split hash disagrees with the frozen protocol.")
    outside = len(set(eligible).difference(parent_union))
    if int(derived_ref.get("valid_shots_outside_parent_split", -1)) != outside:
        raise ValueError("Task 6 valid_shots_outside_parent_split count disagrees.")
    # 5) Qualify the complete per-shot window grids before any training-only downselection.
    window_grids = _load_window_grids(
        path=window_grid_path,
        authority=window_grid_ref,
        derived=derived,
        eligible=eligible,
        contract=contract,
    )

    # Training selection is an additional authority; validation and test retain the dense grid.
    selection_ref = payload.get("train_window_selection_authority")
    selection_path: Path | None = None
    selection_sha: str | None = None
    train_selection: np.ndarray | None = None
    if contract.training_window_selection is None:
        if selection_ref not in (None, {}):
            raise ValueError(
                "Task 6 protocol declares train-window selection but the task "
                "contract does not enable it."
            )
    else:
        if not isinstance(selection_ref, Mapping):
            raise TypeError(
                "Task 6 selected-window training requires a "
                "train_window_selection_authority mapping."
            )
        if (
            selection_ref.get("policy")
            != contract.training_window_selection
        ):
            raise ValueError(
                "Task 6 train-window selection policy disagrees with the task "
                "contract."
            )
        selection_path, selection_sha, train_selection = (
            _load_train_window_selection(
                authority=selection_ref,
                grids=window_grids["train"],
                labels=eligible,
                contract=contract,
            )
        )

    return DisruptionDataProtocol(
        path=contract.data_protocol_path,
        sha256=actual_protocol_sha,
        label_path=label_path,
        label_sha256=label_sha,
        parent_split_path=parent_path,
        parent_split_sha256=parent_sha,
        stats_path=stats_path,
        stats_sha256=stats_sha,
        outlier_metadata_path=outlier_path,
        outlier_metadata_sha256=outlier_sha,
        window_grid_path=window_grid_path,
        window_grid_sha256=window_grid_sha,
        window_grids=window_grids,
        labels=labels,
        eligible_labels=eligible,
        parent_splits=parent,
        derived_splits=derived,
        payload=payload,
        train_window_selection_path=selection_path,
        train_window_selection_sha256=selection_sha,
        train_window_selection=train_selection,
    )


def resolve_runtime_splits(
    protocol: DisruptionDataProtocol,
    *,
    train: Sequence[int],
    val: Sequence[int],
    test: Sequence[int],
    allow_subset: bool,
) -> tuple[list[int], list[int], list[int]]:
    """
    Resolve either the exact parent->derived cohort or an explicit smoke subset.

    A request exactly equal to the parent split is converted to the frozen derived split. Only
    explicitly authorized subsets can bypass that mapping; their IDs must belong to the respective
    derived split and be unique across all three splits.
    """

    requested = {
        "train": tuple(int(value) for value in train),
        "val": tuple(int(value) for value in val),
        "test": tuple(int(value) for value in test),
    }
    if requested == dict(protocol.parent_splits):
        return (
            list(protocol.derived_splits["train"]),
            list(protocol.derived_splits["val"]),
            list(protocol.derived_splits["test"]),
        )
    if not allow_subset:
        raise ValueError(
            "Task 6 runtime split is neither the pinned parent split nor an explicitly authorized subset."
        )
    resolved: dict[str, list[int]] = {}
    seen: set[int] = set()
    for name in ("train", "val", "test"):
        authority = set(protocol.derived_splits[name])
        values = list(requested[name])
        outside = [shot_id for shot_id in values if shot_id not in authority]
        if outside:
            raise ValueError(f"Task 6 {name} subset contains ineligible/out-of-split shots: {outside[:20]!r}.")
        if len(values) != len(set(values)) or seen.intersection(values):
            raise ValueError("Task 6 runtime subsets must be unique and pairwise disjoint.")
        seen.update(values)
        resolved[name] = values
    return resolved["train"], resolved["val"], resolved["test"]


__all__ = [
    "BALANCED_SOFT_TTD_SELECTION_POLICY",
    "DATA_PROTOCOL_SCHEMA",
    "DisruptionDataProtocol",
    "DisruptionShotLabel",
    "DisruptionWindowGrid",
    "NATURAL_STRATA_SELECTION_BUDGET",
    "NATURAL_STRATA_SELECTION_POLICY",
    "WINDOW_GRID_DTYPE",
    "WINDOW_GRID_SCHEMA",
    "TRAIN_WINDOW_SELECTION_DTYPE",
    "TRAIN_WINDOW_SELECTION_SCHEMA",
    "TRAIN_WINDOW_STRATA",
    "hash_window_keys",
    "load_disruption_data_protocol",
    "proportional_stratum_quotas",
    "resolve_runtime_splits",
    "sha256_file",
]
