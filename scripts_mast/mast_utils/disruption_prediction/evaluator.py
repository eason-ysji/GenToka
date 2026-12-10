"""
Evaluate the frozen GenToka disruption-risk window protocol.

The evaluator joins the ordinary forward/decode path to a frozen Task 6 protocol. It accepts
decoded scalar predictions keyed by the exact derived output name, validates each label against
shot metadata, gathers all ranks and checks dense coverage before reporting paper window metrics.
Predictions and aggregate metrics are published with content hashes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
import zipfile
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from mmt.utils.distributed import get_rank, is_distributed, is_rank0

from .contract import DisruptionTaskContract, OUTPUT_CANONICAL_NAME
from .data_protocol import DisruptionDataProtocol, sha256_file
from .metrics import binary_roc_auc, soft_ttd_target


logger = logging.getLogger("mmt.DisruptionEval")

EVALUATION_SCHEMA = "gentoka.disruption_window_metrics/v1"
PREDICTIONS_SCHEMA = "gentoka.disruption_prediction.predictions/v1"
PAPER_SCORE_THRESHOLD = 0.4
_SPLIT_NAMES = ("val", "test")


@dataclass(frozen=True)
class _CollectedSplit:
    """
    Columnar collection of one-dimensional arrays, one element per decoded window. Shot and window
    indices identify rows; cuts, event time and TTD are seconds. Risks are dimensionless. Normal
    shots carry NaN event time and TTD.
    """
    shot_id: np.ndarray
    window_index: np.ndarray
    t_cut_s: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray
    is_disruptive: np.ndarray
    t_disruption_s: np.ndarray
    ttd_s: np.ndarray

    @property
    def windows(self) -> int:
        return int(self.shot_id.size)


def _to_numpy(value: Any, *, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.dtype == torch.bfloat16:
            value = value.float()
        return value.numpy()
    try:
        return np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} cannot be converted to a NumPy array.") from exc


def _integer_vector(value: Any, *, name: str, positive: bool) -> np.ndarray:
    raw = _to_numpy(value, name=name)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {raw.shape!r}.")
    try:
        numeric = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must contain integers.") from exc
    if not np.all(np.isfinite(numeric)) or not np.all(numeric == np.floor(numeric)):
        raise ValueError(f"{name} must contain finite integers only.")
    if positive and not np.all(numeric > 0.0):
        raise ValueError(f"{name} must contain positive integers only.")
    if not positive and not np.all(numeric >= 0.0):
        raise ValueError(f"{name} must contain non-negative integers only.")
    result = numeric.astype(np.int64)
    if not np.all(result.astype(np.float64) == numeric):
        raise ValueError(f"{name} contains integers outside the supported exact range.")
    return result


def _finite_float_vector(value: Any, *, name: str) -> np.ndarray:
    raw = _to_numpy(value, name=name)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {raw.shape!r}.")
    try:
        result = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must contain numeric values.") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite values only.")
    return result


def _scalar_per_window(value: Any, *, batch_size: int, name: str) -> np.ndarray:
    raw = _to_numpy(value, name=name)
    if raw.ndim == 0 or raw.shape[0] != batch_size:
        raise ValueError(
            f"{name} must have leading batch dimension {batch_size}, got shape {raw.shape!r}."
        )
    flattened = raw.reshape(batch_size, -1)
    if flattened.shape[1] != 1:
        raise ValueError(
            f"{name} must contain exactly one scalar per window, got shape {raw.shape!r}."
        )
    try:
        result = np.asarray(flattened[:, 0], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must contain numeric scalar values.") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite values only.")
    return result


def _valid_scalar_mask(value: Any, *, batch_size: int, name: str) -> None:
    raw = _to_numpy(value, name=name)
    if raw.ndim == 0 or raw.shape[0] != batch_size:
        raise ValueError(
            f"{name} must have leading batch dimension {batch_size}, got shape {raw.shape!r}."
        )
    flattened = raw.reshape(batch_size, -1)
    if flattened.shape[1] != 1:
        raise ValueError(
            f"{name} must contain exactly one scalar mask per window, got shape {raw.shape!r}."
        )
    if raw.dtype.kind not in "biuf":
        raise TypeError(f"{name} must contain boolean or numeric mask values.")
    numeric = np.asarray(flattened[:, 0], dtype=np.float64)
    if not np.all(np.isfinite(numeric)) or not np.all((numeric == 0.0) | (numeric == 1.0)):
        raise ValueError(f"{name} must contain binary finite mask values.")
    if not np.all(numeric == 1.0):
        raise ValueError(f"{name} marks one or more Task 6 scalar targets invalid.")


def _authoritative_targets(
    *,
    shot_ids: np.ndarray,
    t_cut_s: np.ndarray,
    contract: DisruptionTaskContract,
    protocol: DisruptionDataProtocol,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Derive fresh continuous targets from (shot ID, t_cut) instead of relying on decoded labels.
    Return aligned 1-D arrays of risk, disruptive flag, event time and time remaining. Reject
    unknown shots and noncausal cuts on disruptive shots; the normal event fields remain NaN.
    """
    y_true = np.empty(shot_ids.size, dtype=np.float64)
    disruptive = np.empty(shot_ids.size, dtype=np.bool_)
    disruption_time = np.full(shot_ids.size, np.nan, dtype=np.float64)
    ttd = np.full(shot_ids.size, np.nan, dtype=np.float64)

    # Recompute labels from the frozen shot table independently of decoded supervision.
    for index, (shot_id_raw, t_cut_raw) in enumerate(zip(shot_ids, t_cut_s, strict=True)):
        shot_id = int(shot_id_raw)
        t_cut = float(t_cut_raw)
        label = protocol.eligible_labels.get(shot_id)
        if label is None or label.status != "valid" or label.is_disruptive is None:
            raise ValueError(f"Task 6 prediction references non-authoritative shot {shot_id}.")
        disruptive[index] = bool(label.is_disruptive)
        if label.is_disruptive:
            if label.t_disruption_s is None or not math.isfinite(float(label.t_disruption_s)):
                raise ValueError(f"Authoritative disruptive shot {shot_id} has no finite event time.")
            event_time = float(label.t_disruption_s)
            lead = event_time - t_cut
            if not math.isfinite(lead) or lead <= 0.0:
                raise ValueError(
                    f"Disruptive shot {shot_id} has a non-causal evaluation window at t_cut={t_cut!r}."
                )
            disruption_time[index] = event_time
            ttd[index] = lead
            y_true[index] = float(
                soft_ttd_target(
                    lead,
                    safe_s=contract.target.safe_s,
                    urgent_s=contract.target.urgent_s,
                    midpoint_s=contract.target.midpoint_s,
                    scale_s=contract.target.scale_s,
                )
            )
        else:
            # A normal shot has a zero-risk target and null event time.
            y_true[index] = float(contract.target.non_disruptive_value)
    return y_true, disruptive, disruption_time, ttd


def _empty_split() -> _CollectedSplit:
    return _CollectedSplit(
        shot_id=np.empty(0, dtype=np.int64),
        window_index=np.empty(0, dtype=np.int64),
        t_cut_s=np.empty(0, dtype=np.float64),
        y_true=np.empty(0, dtype=np.float64),
        y_pred=np.empty(0, dtype=np.float64),
        is_disruptive=np.empty(0, dtype=np.bool_),
        t_disruption_s=np.empty(0, dtype=np.float64),
        ttd_s=np.empty(0, dtype=np.float64),
    )


def _concat_splits(parts: Sequence[_CollectedSplit]) -> _CollectedSplit:
    nonempty = [part for part in parts if part.windows]
    if not nonempty:
        return _empty_split()
    return _CollectedSplit(
        **{
            field: np.concatenate([getattr(part, field) for part in nonempty])
            for field in _CollectedSplit.__dataclass_fields__
        }
    )


def _collect_loader(
    *,
    split_name: str,
    loader: Iterable[MutableMapping[str, Any]],
    model: torch.nn.Module,
    device: torch.device,
    stats: Mapping[str, Mapping[str, float]],
    codecs: Mapping[int, Any],
    id_to_name: Mapping[int, str],
    contract: DisruptionTaskContract,
    protocol: DisruptionDataProtocol,
    amp_enabled: bool,
    forward_decode_fn: Callable[..., tuple[Any, Any, Any, Any, Any]],
    forward_decode_kwargs: Mapping[str, Any],
) -> _CollectedSplit:
    """
    Run the caller-provided decoding helper under no_grad. Capture identity metadata before
    forwarding, check each output is a finite scalar per window with all-valid mask, and recompute
    target values from the pinned label table. A disagreement is a protocol error rather than a
    prediction error. Return a concatenable columnar collection for rank-local windows.
    """
    parts: list[_CollectedSplit] = []
    output_name = contract.output.canonical_name
    if output_name != OUTPUT_CANONICAL_NAME:
        raise ValueError(f"Task 6 evaluator requires output {OUTPUT_CANONICAL_NAME!r}.")

    with torch.no_grad():
        for batch_number, batch in enumerate(loader):
            if not isinstance(batch, MutableMapping):
                raise TypeError(f"Task 6 {split_name} batch {batch_number} must be a mutable mapping.")
            if "t_cut" not in batch:
                raise KeyError(f"Task 6 {split_name} batch {batch_number} is missing 't_cut'.")
            # Capture metadata before the supplied forward helper moves or
            # otherwise transforms its local batch view.
            t_cut_s = _finite_float_vector(batch["t_cut"], name=f"{split_name}.t_cut")
            batch_shot_ids = None
            if "shot_id" in batch:
                batch_shot_ids = _integer_vector(
                    batch["shot_id"], name=f"{split_name}.batch_shot_id", positive=True
                )

            result = forward_decode_fn(
                batch=batch,
                model=model,
                device=device,
                stats=stats,
                codecs=codecs,
                id_to_name=id_to_name,
                amp_enabled=amp_enabled,
                **forward_decode_kwargs,
            )
            if not isinstance(result, tuple) or len(result) != 5:
                raise TypeError(
                    "Task 6 forward_decode_fn must return "
                    "(y_true, y_pred, y_mask, shot_ids, window_indices)."
                )
            decoded_true, decoded_pred, decoded_mask, raw_shots, raw_windows = result
            if not all(isinstance(item, Mapping) for item in (decoded_true, decoded_pred, decoded_mask)):
                raise TypeError("Task 6 decoded outputs and masks must be mappings keyed by signal name.")
            for mapping_name, mapping in (
                ("y_true", decoded_true),
                ("y_pred", decoded_pred),
                ("y_mask", decoded_mask),
            ):
                if output_name not in mapping:
                    raise KeyError(
                        f"Task 6 {mapping_name} is missing exact scalar output {output_name!r}."
                    )

            shot_ids = _integer_vector(raw_shots, name=f"{split_name}.shot_ids", positive=True)
            window_indices = _integer_vector(
                raw_windows, name=f"{split_name}.window_indices", positive=False
            )
            batch_size = shot_ids.size
            if t_cut_s.size != batch_size or window_indices.size != batch_size:
                raise ValueError(
                    f"Task 6 {split_name} batch metadata lengths disagree: "
                    f"shot_id={batch_size}, window_index={window_indices.size}, t_cut={t_cut_s.size}."
                )
            if batch_shot_ids is not None and not np.array_equal(batch_shot_ids, shot_ids):
                raise ValueError(
                    f"Task 6 {split_name} forward result shot IDs disagree with the input batch."
                )

            forward_true = _scalar_per_window(
                decoded_true[output_name], batch_size=batch_size, name=f"{split_name}.y_true"
            )
            predictions = _scalar_per_window(
                decoded_pred[output_name], batch_size=batch_size, name=f"{split_name}.y_pred"
            )
            _valid_scalar_mask(
                decoded_mask[output_name], batch_size=batch_size, name=f"{split_name}.y_mask"
            )
            # Recompute the reference values in the original time coordinates
            # and verify decoded supervision before assigning binary labels.
            authority_true, disruptive, event_time, ttd = _authoritative_targets(
                shot_ids=shot_ids,
                t_cut_s=t_cut_s,
                contract=contract,
                protocol=protocol,
            )
            if not np.allclose(forward_true, authority_true, rtol=1e-6, atol=1e-6):
                first = int(np.flatnonzero(~np.isclose(forward_true, authority_true, rtol=1e-6, atol=1e-6))[0])
                raise ValueError(
                    "Task 6 decoded target disagrees with the authoritative Soft-TTD target: "
                    f"split={split_name}, shot={int(shot_ids[first])}, "
                    f"t_cut={float(t_cut_s[first])}, decoded={float(forward_true[first])}, "
                    f"authority={float(authority_true[first])}."
                )
            parts.append(
                _CollectedSplit(
                    shot_id=shot_ids,
                    window_index=window_indices,
                    t_cut_s=t_cut_s,
                    y_true=authority_true,
                    y_pred=predictions,
                    is_disruptive=disruptive,
                    t_disruption_s=event_time,
                    ttd_s=ttd,
                )
            )
    return _concat_splits(parts)


def _sort_and_validate(split_name: str, data: _CollectedSplit) -> _CollectedSplit:
    if not data.windows:
        return data
    # Establish a canonical per-shot temporal order and reject duplicate window identities.
    order = np.lexsort((data.window_index, data.t_cut_s, data.shot_id))
    sorted_data = _CollectedSplit(
        **{field: np.asarray(getattr(data, field))[order] for field in _CollectedSplit.__dataclass_fields__}
    )
    seen_windows: set[tuple[int, int]] = set()
    seen_times: set[tuple[int, float]] = set()
    for shot_raw, window_raw, cut_raw in zip(
        sorted_data.shot_id,
        sorted_data.window_index,
        sorted_data.t_cut_s,
        strict=True,
    ):
        shot_id, window_index, t_cut = int(shot_raw), int(window_raw), float(cut_raw)
        window_key = (shot_id, window_index)
        time_key = (shot_id, t_cut)
        if window_key in seen_windows:
            raise ValueError(
                f"Task 6 {split_name} contains duplicate (shot_id, window_index)={window_key!r}."
            )
        if time_key in seen_times:
            raise ValueError(
                f"Task 6 {split_name} contains duplicate (shot_id, t_cut)={time_key!r}."
            )
        seen_windows.add(window_key)
        seen_times.add(time_key)
    return sorted_data


def _validate_protocol_binding(
    contract: DisruptionTaskContract,
    protocol: DisruptionDataProtocol,
) -> None:
    if contract.output.canonical_name != OUTPUT_CANONICAL_NAME:
        raise ValueError("Task 6 evaluator received a contract with an unexpected output signal.")
    if protocol.path.resolve() != contract.data_protocol_path.resolve():
        raise ValueError("Task 6 contract and loaded data protocol paths disagree.")
    if protocol.sha256 != contract.data_protocol_sha256:
        raise ValueError("Task 6 contract and loaded data protocol SHA-256 digests disagree.")
    if protocol.payload.get("schema") != "gentoka.disruption_prediction.data_protocol/v1":
        raise ValueError("Task 6 evaluator received an unsupported data protocol payload.")


def _expected_cohorts(
    *,
    protocol: DisruptionDataProtocol,
    expected_shot_ids: Mapping[str, Sequence[int]] | None,
) -> tuple[dict[str, tuple[int, ...]], bool]:
    explicit = expected_shot_ids is not None
    source: Mapping[str, Sequence[int]] = (
        expected_shot_ids if expected_shot_ids is not None else protocol.derived_splits
    )
    if explicit and set(source) != set(_SPLIT_NAMES):
        raise ValueError("expected_shot_ids must contain exactly the 'val' and 'test' cohorts.")
    result: dict[str, tuple[int, ...]] = {}
    for split_name in _SPLIT_NAMES:
        raw_values = source.get(split_name)
        if raw_values is None:
            raise KeyError(f"Task 6 protocol is missing the {split_name!r} split.")
        values = tuple(int(value) for value in raw_values)
        if any(value <= 0 for value in values) or len(values) != len(set(values)):
            raise ValueError(f"Task 6 expected {split_name} shot IDs must be unique positive integers.")
        authority = set(protocol.derived_splits[split_name])
        outside = [value for value in values if value not in authority]
        if outside:
            raise ValueError(
                f"Task 6 expected {split_name} cohort contains out-of-protocol shots: {outside[:20]!r}."
            )
        result[split_name] = values
    if set(result["val"]) & set(result["test"]):
        raise ValueError("Task 6 expected validation and test cohorts must be disjoint.")
    return result, explicit


def _validate_cohort_coverage(
    *,
    split_name: str,
    data: _CollectedSplit,
    expected: Sequence[int],
    explicit: bool,
    contract: DisruptionTaskContract,
    protocol: DisruptionDataProtocol,
) -> None:
    """
    Compare observed window identities and times with the exact expected shot subset and its pinned
    dense-window grids. This check is after gathering, so missing or duplicate distributed rows
    cannot be hidden by per-rank metric averaging.
    """
    observed = set(int(value) for value in np.unique(data.shot_id))
    expected_set = set(int(value) for value in expected)
    missing = sorted(expected_set - observed)
    extra = sorted(observed - expected_set)
    if missing:
        mode = "explicit smoke/subset" if explicit else "authoritative full-split"
        raise ValueError(
            f"Task 6 {split_name} {mode} evaluation has zero windows for "
            f"{len(missing)} expected shots: {missing[:20]!r}."
        )
    if extra:
        raise ValueError(
            f"Task 6 {split_name} loader emitted {len(extra)} shots outside its expected cohort: "
            f"{extra[:20]!r}."
        )
    split_grids = protocol.window_grids.get(split_name)
    if not isinstance(split_grids, Mapping):
        raise TypeError(f"Task 6 protocol is missing its {split_name!r} window-grid authority.")
    # Check per-shot dense window keys against the frozen windows, not just the shot-ID set.
    for shot_id in expected:
        grid = split_grids.get(int(shot_id))
        if grid is None:
            raise KeyError(
                f"Task 6 window-grid authority is missing {split_name} shot {int(shot_id)}."
            )
        selector = data.shot_id == int(shot_id)
        observed_indices = data.window_index[selector]
        observed_cuts = data.t_cut_s[selector]
        # Require the complete dense trajectory to preserve the class mix.
        expected_indices = np.arange(grid.window_count, dtype=np.int64)
        expected_cuts = grid.t_cuts(cadence_s=contract.cadence_s)
        if not np.array_equal(observed_indices, expected_indices):
            raise ValueError(
                f"Task 6 {split_name} shot {int(shot_id)} has an incomplete window-index "
                f"trajectory: expected={grid.window_count}, observed={observed_indices.size}."
            )
        if not np.allclose(observed_cuts, expected_cuts, rtol=0.0, atol=1e-9):
            first = int(np.flatnonzero(~np.isclose(observed_cuts, expected_cuts, rtol=0.0, atol=1e-9))[0])
            raise ValueError(
                f"Task 6 {split_name} shot {int(shot_id)} t_cut trajectory disagrees with "
                f"the frozen grid at window {first}: observed={float(observed_cuts[first])}, "
                f"expected={float(expected_cuts[first])}."
            )


def _canonical_ids_sha256(values: Sequence[int]) -> str:
    payload = json.dumps([int(value) for value in values], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def paper_window_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Score one complete split at the common paper operating point."""
    if y_true.ndim != 1 or y_true.shape != y_pred.shape or not y_true.size:
        raise ValueError("Expected aligned nonempty 1-D targets and predictions.")
    if not np.isfinite(y_pred).all() or not np.isfinite(y_true).all():
        raise ValueError("Non-finite disruption target or prediction.")
    # Binary window labels come from the continuous Soft-TTD target.
    # AUROC uses continuous scores; only F1 uses the fixed score threshold.
    labels = y_true >= 0.5
    positive = y_pred >= PAPER_SCORE_THRESHOLD
    tp = int(np.count_nonzero(labels & positive))
    denominator = int(labels.sum() + positive.sum())
    return {
        "windows": int(labels.size),
        "positive_windows": int(labels.sum()),
        "auroc": float(binary_roc_auc(labels, y_pred)) if labels.any() and not labels.all() else None,
        "f1": 2.0 * tp / denominator if denominator else 0.0,
    }


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _write_deterministic_npz(
    path: Path,
    arrays: Sequence[tuple[str, np.ndarray]],
) -> None:
    """Atomically write an NPZ with fixed member order and ZIP metadata."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            with zipfile.ZipFile(stream, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
                for name, raw in arrays:
                    array = np.ascontiguousarray(np.asarray(raw))
                    if array.dtype.hasobject:
                        raise TypeError(f"Task 6 NPZ member {name!r} must not use object dtype.")
                    info = zipfile.ZipInfo(filename=f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_STORED
                    info.create_system = 3
                    info.external_attr = 0o600 << 16
                    with archive.open(info, mode="w", force_zip64=True) as member:
                        np.lib.format.write_array(member, array, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _prediction_arrays(
    *, split_name: str, data: _CollectedSplit, contract: DisruptionTaskContract, protocol: DisruptionDataProtocol
) -> list[tuple[str, np.ndarray]]:
    return [
        ("schema", np.asarray(PREDICTIONS_SCHEMA)),
        ("task_id", np.asarray(contract.task_id)),
        ("task_revision", np.asarray(contract.revision)),
        ("split", np.asarray(split_name)),
        ("output_signal", np.asarray(OUTPUT_CANONICAL_NAME)),
        ("contract_sha256", np.asarray(contract.contract_sha256)),
        ("data_protocol_sha256", np.asarray(protocol.sha256)),
        ("label_sha256", np.asarray(protocol.label_sha256)),
        ("window_grid_sha256", np.asarray(protocol.window_grid_sha256)),
        ("shot_id", data.shot_id.astype(np.int64, copy=False)),
        ("window_index", data.window_index.astype(np.int64, copy=False)),
        ("t_cut_s", data.t_cut_s.astype(np.float64, copy=False)),
        ("y_true", data.y_true.astype(np.float64, copy=False)),
        ("y_pred", data.y_pred.astype(np.float64, copy=False)),
        ("is_disruptive", data.is_disruptive.astype(np.bool_, copy=False)),
        ("t_disruption_s", data.t_disruption_s.astype(np.float64, copy=False)),
        ("ttd_s", data.ttd_s.astype(np.float64, copy=False)),
    ]


def evaluate_disruption_prediction(
    *,
    model: torch.nn.Module,
    val_loader: Iterable[MutableMapping[str, Any]],
    test_loader: Iterable[MutableMapping[str, Any]],
    device: torch.device,
    stats: Mapping[str, Mapping[str, float]],
    codecs: Mapping[int, Any],
    id_to_name: Mapping[int, str],
    contract: DisruptionTaskContract,
    protocol: DisruptionDataProtocol,
    run_dir: Path,
    amp_enabled: bool,
    forward_decode_fn: Callable[..., tuple[Any, Any, Any, Any, Any]],
    forward_decode_kwargs: Mapping[str, Any] | None = None,
    expected_shot_ids: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """
    Evaluate both splits at the paper’s fixed score threshold.

    ``expected_shot_ids=None`` means a full evaluation and requires every
    authoritative validation and test shot to emit at least one window.  A
    smoke or other explicitly authorized subset must pass exact ``val`` and
    ``test`` shot-ID sequences via ``expected_shot_ids``; those IDs must still
    be members of their frozen protocol splits.

    In distributed evaluation, every rank participates in one object gather.
    Rank zero validates the merged cohort and writes artifacts; other ranks
    return a small non-writer status mapping.

    Stages: validate protocol/stats and resolve expected shot IDs; collect both splits through the
    injected decoder; merge and sort rank-local predictions; verify complete grid coverage; persist
    deterministic predictions_val/test.npz and metrics.json below metrics/<task>/disruption. The
    paper metrics use a common fixed score threshold and dimensionless risks, not a fitted alarm
    threshold. The return value on the writer includes paths, digests and test summary metrics.
    """

    _validate_protocol_binding(contract, protocol)
    if OUTPUT_CANONICAL_NAME not in stats:
        raise KeyError(f"Task 6 stats are missing exact output {OUTPUT_CANONICAL_NAME!r}.")
    expected, explicit_expected = _expected_cohorts(
        protocol=protocol, expected_shot_ids=expected_shot_ids
    )
    decode_kwargs = dict(forward_decode_kwargs or {})

    # 1) Collect unaggregated predictions locally, so rank partitioning cannot change the metric.
    local = {
        "val": _collect_loader(
            split_name="val",
            loader=val_loader,
            model=model,
            device=device,
            stats=stats,
            codecs=codecs,
            id_to_name=id_to_name,
            contract=contract,
            protocol=protocol,
            amp_enabled=amp_enabled,
            forward_decode_fn=forward_decode_fn,
            forward_decode_kwargs=decode_kwargs,
        ),
        "test": _collect_loader(
            split_name="test",
            loader=test_loader,
            model=model,
            device=device,
            stats=stats,
            codecs=codecs,
            id_to_name=id_to_name,
            contract=contract,
            protocol=protocol,
            amp_enabled=amp_enabled,
            forward_decode_fn=forward_decode_fn,
            forward_decode_kwargs=decode_kwargs,
        ),
    }

    # Combine worker-local predictions before checking complete split coverage and computing metrics.
    if is_distributed():
        gathered: list[Any] = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered, local)
        if not is_rank0():
            return {
                "task": contract.task_id,
                "rank": get_rank(),
                "is_writer": False,
                "distributed_gather_complete": True,
            }
        merged: dict[str, _CollectedSplit] = {}
        for split_name in _SPLIT_NAMES:
            split_parts: list[_CollectedSplit] = []
            for rank_payload in gathered:
                if not isinstance(rank_payload, Mapping) or not isinstance(
                    rank_payload.get(split_name), _CollectedSplit
                ):
                    raise TypeError("Task 6 distributed gather returned an invalid rank payload.")
                split_parts.append(rank_payload[split_name])
            merged[split_name] = _concat_splits(split_parts)
        local = merged

    # 2) Establish canonical row order and enforce exact dense-window identities on the writer.
    data = {name: _sort_and_validate(name, local[name]) for name in _SPLIT_NAMES}
    for split_name in _SPLIT_NAMES:
        _validate_cohort_coverage(
            split_name=split_name,
            data=data[split_name],
            expected=expected[split_name],
            explicit=explicit_expected,
            contract=contract,
            protocol=protocol,
        )

    # 3) Publish reproducible prediction arrays first; metrics reference their actual file digests.
    output_dir = Path(run_dir) / "metrics" / contract.task_id / "disruption"
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_paths = {
        split_name: output_dir / f"predictions_{split_name}.npz" for split_name in _SPLIT_NAMES
    }
    for split_name in _SPLIT_NAMES:
        _write_deterministic_npz(
            predictions_paths[split_name],
            _prediction_arrays(
                split_name=split_name,
                data=data[split_name],
                contract=contract,
                protocol=protocol,
            ),
        )
    # Publish content hashes for the saved prediction arrays alongside aggregate metrics.
    prediction_hashes = {
        split_name: sha256_file(path) for split_name, path in predictions_paths.items()
    }

    metrics_path = output_dir / "metrics.json"
    metrics_payload = {
        "schema": EVALUATION_SCHEMA,
        "task": {
            "id": contract.task_id,
            "revision": contract.revision,
            "variant": contract.variant,
            "output_signal": OUTPUT_CANONICAL_NAME,
        },
        "provenance": {
            "contract_sha256": contract.contract_sha256,
            "data_protocol_path": str(protocol.path),
            "data_protocol_sha256": protocol.sha256,
            "label_path": str(protocol.label_path),
            "label_sha256": protocol.label_sha256,
            "parent_split_path": str(protocol.parent_split_path),
            "parent_split_sha256": protocol.parent_split_sha256,
            "outlier_metadata_path": str(protocol.outlier_metadata_path),
            "outlier_metadata_sha256": protocol.outlier_metadata_sha256,
            "window_grid_path": str(protocol.window_grid_path),
            "window_grid_sha256": protocol.window_grid_sha256,
            "window_grid_source_zarr_root": protocol.payload["window_grid_authority"][
                "source_zarr_root"
            ],
            "resolved_split_sha256": protocol.payload["derived_split"][
                "ordered_resolved_shot_ids_sha256"
            ],
        },
        "cohorts": {
            split_name: {
                "mode": "explicit_subset" if explicit_expected else "authoritative_full_split",
                "shots": len(expected[split_name]),
                "windows": data[split_name].windows,
                "expected_windows": sum(
                    protocol.window_grids[split_name][int(shot_id)].window_count
                    for shot_id in expected[split_name]
                ),
                "ordered_expected_shot_ids_sha256": _canonical_ids_sha256(expected[split_name]),
            }
            for split_name in _SPLIT_NAMES
        },
        "label_threshold": 0.5,
        "score_threshold": PAPER_SCORE_THRESHOLD,
        "window_metrics": {
            split_name: paper_window_metrics(data[split_name].y_true, data[split_name].y_pred)
            for split_name in _SPLIT_NAMES
        },
        "artifacts": {
            "predictions_val": {
                "path": predictions_paths["val"].name,
                "sha256": prediction_hashes["val"],
            },
            "predictions_test": {
                "path": predictions_paths["test"].name,
                "sha256": prediction_hashes["test"],
            },
        },
    }
    _atomic_write_bytes(metrics_path, _json_bytes(metrics_payload))

    logger.info("Task 6 window metrics written to %s: %s", metrics_path, metrics_payload["window_metrics"]["test"])
    return {
        "task": contract.task_id,
        "is_writer": True,
        "metrics_path": str(metrics_path),
        "metrics_sha256": sha256_file(metrics_path),
        "artifacts": metrics_payload["artifacts"],
        **metrics_payload["window_metrics"]["test"],
    }
