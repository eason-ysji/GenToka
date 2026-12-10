"""Small, model-independent data authorities for Task-5 experiments.

The helpers in this module deliberately do not know about training, model
configuration, or Task-5 bindings.  They only validate two file artifacts and
merge their normalized payloads into the data structures already consumed by
the MAST/TokaMark pipeline.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import yaml


OUTLIER_OVERLAY_SCHEMA = "gentoka.inverse_control.outlier_overlay/v1"
SIGNAL_STATS_OVERRIDE_SCHEMA = "gentoka.inverse_control.signal_stats_override/v1"

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_POSITIVE_SHOT_PATTERN = re.compile(r"^[1-9][0-9]*$")
_CANONICAL_SIGNAL_PATTERN = re.compile(
    r"^[a-z0-9][a-z0-9_]*(?:-[a-z0-9][a-z0-9_]*)+$"
)


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys."""


def _construct_unique_mapping(
    loader: _UniqueKeySafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    # Flatten YAML merge nodes before checking duplicate keys in the effective mapping.
    loader.flatten_mapping(node)
    output: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in output
        except TypeError as exc:
            raise TypeError("YAML mapping keys must be scalar and hashable.") from exc
        if duplicate:
            raise ValueError(f"Duplicate YAML mapping key: {key!r}.")
        output[key] = loader.construct_object(value_node, deep=deep)
    return output


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(frozen=True)
class OutlierOverlay:
    """
    Validated task-specific additions to the base shot outlier manifest.

    Stores normalized shot-to-signal additions and the exact file authority
    they extend. The overlay is additive rather than an alternate base manifest;
    the artifact digest records the bytes used by cache/data provenance.
    """

    schema: str
    artifact_id: str
    artifact_revision: str
    base_manifest: dict[str, str]
    shot_signals: dict[int, list[str]]
    sha256: str
    extra_fields: dict[str, Any]


@dataclass(frozen=True)
class SignalStatsOverride:
    """
    Validated normalization statistics for one explicitly identified cohort.

    A normalization-only artifact tied to an explicit training cohort.
    Per-signal scalar or ordered component-wise mean/std values are kept
    with the cohort dependencies and the exact artifact digest. No signal
    geometry or timing changes are encoded by this override.
    """

    schema: str
    artifact_id: str
    artifact_revision: str
    cohort: dict[str, Any]
    signals: dict[str, dict[str, Any]]
    sha256: str
    extra_fields: dict[str, Any]


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _nonempty_string(value: Any, *, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{path} must be a non-empty string.")
    if value != value.strip():
        raise ValueError(f"{path} must already be stripped.")
    return value


def _canonical_signal(value: Any, *, path: str) -> str:
    signal = _nonempty_string(value, path=path)
    if _CANONICAL_SIGNAL_PATTERN.fullmatch(signal) is None:
        raise ValueError(
            f"{path} must be a canonical '<source>-<signal>' identifier, got {signal!r}."
        )
    return signal


def _sha256_string(value: Any, *, path: str) -> str:
    digest = _nonempty_string(value, path=path)
    if _SHA256_PATTERN.fullmatch(digest) is None:
        raise ValueError(f"{path} must be a lowercase SHA256 hex digest.")
    return digest


def _mapping(value: Any, *, path: str, nonempty: bool = False) -> Mapping[Any, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping.")
    if nonempty and not value:
        raise ValueError(f"{path} must be non-empty.")
    return value


def _required_fields(data: Mapping[Any, Any], required: set[str], *, path: str) -> None:
    non_string = [key for key in data if not isinstance(key, str)]
    if non_string:
        raise TypeError(f"{path} keys must be strings, got {non_string!r}.")
    missing = sorted(required.difference(data))
    if missing:
        raise KeyError(f"{path} is missing required fields: {missing!r}.")


def _artifact_identity(data: Mapping[str, Any], *, path: str) -> tuple[str, str]:
    return (
        _nonempty_string(data["artifact_id"], path=f"{path}.artifact_id"),
        _nonempty_string(data["artifact_revision"], path=f"{path}.artifact_revision"),
    )


def _shot_id(value: Any, *, path: str) -> int:
    # Reject booleans explicitly because Python treats them as integers.
    if isinstance(value, bool):
        raise TypeError(f"{path} must be a positive integer, not bool.")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"{path} must be a positive integer.")
        return value
    if isinstance(value, str) and _POSITIVE_SHOT_PATTERN.fullmatch(value) is not None:
        return int(value)
    raise TypeError(f"{path} must be a positive integer or canonical decimal string.")


def _signal_list(
    value: Any,
    *,
    path: str,
    require_unique: bool,
) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{path} must be a non-empty sequence of canonical signal strings.")
    if not value:
        raise ValueError(f"{path} must be non-empty.")
    signals = [
        _canonical_signal(item, path=f"{path}[{index}]")
        for index, item in enumerate(value)
    ]
    if require_unique and len(set(signals)) != len(signals):
        raise ValueError(f"{path} must not contain duplicate signals.")
    return sorted(set(signals))


def _normalize_shot_signals(
    value: Any,
    *,
    path: str,
    require_unique_signals: bool,
) -> dict[int, list[str]]:
    raw = _mapping(value, path=path)
    output: dict[int, list[str]] = {}
    # Normalize shot identifiers before comparing keys, including integer/string aliases.
    for raw_shot, raw_signals in raw.items():
        shot = _shot_id(raw_shot, path=f"{path} key")
        if shot in output:
            raise ValueError(f"{path} contains duplicate normalized shot id {shot}.")
        output[shot] = _signal_list(
            raw_signals,
            path=f"{path}[{shot}]",
            require_unique=require_unique_signals,
        )
    return {shot: output[shot] for shot in sorted(output)}


def _load_yaml_mapping(path: Path) -> tuple[dict[str, Any], bytes]:
    payload = path.read_bytes()
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"YAML artifact is not valid UTF-8: {path}") from exc
    # Use the duplicate-detecting YAML loader so an authority file cannot silently replace a previous field.
    value = yaml.load(text, Loader=_UniqueKeySafeLoader)
    if not isinstance(value, dict):
        raise TypeError(f"YAML artifact root must be a mapping: {path}")
    return value, payload


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {value}.")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in pairs:
        if key in output:
            raise ValueError(f"Duplicate JSON object key: {key!r}.")
        output[key] = value
    return output


def _load_json_mapping(path: Path) -> tuple[dict[str, Any], bytes]:
    payload = path.read_bytes()
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"JSON artifact is not valid UTF-8: {path}") from exc
    # Reject duplicate object fields and non-finite constants instead of accepting JSON extensions.
    value = json.loads(
        text,
        object_pairs_hook=_unique_json_object,
        parse_constant=_reject_json_constant,
    )
    if not isinstance(value, dict):
        raise TypeError(f"JSON artifact root must be a mapping: {path}")
    return value, payload


def load_task_outlier_overlay(path: str | Path) -> OutlierOverlay:
    """
    Load a strict Task-5 outlier overlay and hash the exact file bytes.

    Validate the overlay schema and artifact identity, base manifest path
    and SHA-256, and explicit shot/signal additions. Decode YAML with duplicate
    key detection; normalize integer and string shot keys before checking
    uniqueness, and reject malformed canonical signal identifiers. The
    content hash reflects original bytes, not a reserialized mapping.
    """

    artifact_path = Path(path)
    data, payload = _load_yaml_mapping(artifact_path)
    required = {
        "schema",
        "artifact_id",
        "artifact_revision",
        "base_manifest",
        "shot_signals",
    }
    _required_fields(data, required, path="outlier_overlay")
    if data["schema"] != OUTLIER_OVERLAY_SCHEMA:
        raise ValueError(
            f"Unsupported outlier overlay schema {data['schema']!r}; "
            f"expected {OUTLIER_OVERLAY_SCHEMA!r}."
        )
    artifact_id, revision = _artifact_identity(data, path="outlier_overlay")

    # The overlay identifies the exact base manifest to which its additions apply.
    base = _mapping(data["base_manifest"], path="outlier_overlay.base_manifest")
    _required_fields(base, {"path", "sha256"}, path="outlier_overlay.base_manifest")
    unexpected_base = sorted(set(base).difference({"path", "sha256"}))
    if unexpected_base:
        raise KeyError(
            "outlier_overlay.base_manifest has unsupported fields: "
            f"{unexpected_base!r}."
        )
    base_manifest = {
        "path": _nonempty_string(base["path"], path="outlier_overlay.base_manifest.path"),
        "sha256": _sha256_string(
            base["sha256"], path="outlier_overlay.base_manifest.sha256"
        ),
    }
    shot_signals = _normalize_shot_signals(
        data["shot_signals"],
        path="outlier_overlay.shot_signals",
        require_unique_signals=True,
    )
    extras = {key: copy.deepcopy(value) for key, value in data.items() if key not in required}
    return OutlierOverlay(
        schema=OUTLIER_OVERLAY_SCHEMA,
        artifact_id=artifact_id,
        artifact_revision=revision,
        base_manifest=base_manifest,
        shot_signals=shot_signals,
        sha256=_sha256(payload),
        extra_fields=extras,
    )


def merge_outlier_overlay(
    base_outliers: Mapping[Any, Sequence[str]],
    overlay: OutlierOverlay | Mapping[Any, Sequence[str]],
) -> dict[int, list[str]]:
    """
    Return a sorted union of base and overlay shot/signal mappings.

    Produce a new shot-ID to signal-list map without deleting base
    exclusions. Canonical set unions and sorted output keep equivalent
    additions deterministic.
    """

    base = _normalize_shot_signals(
        base_outliers,
        path="base_outliers",
        require_unique_signals=False,
    )
    overlay_value = overlay.shot_signals if isinstance(overlay, OutlierOverlay) else overlay
    additions = _normalize_shot_signals(
        overlay_value,
        path="overlay",
        require_unique_signals=False,
    )
    # Union additions with the base mask; no overlay entry can remove existing exclusions.
    merged: dict[int, list[str]] = {shot: list(signals) for shot, signals in base.items()}
    for shot, signals in additions.items():
        merged[shot] = sorted(set(merged.get(shot, ())).union(signals))
    return {shot: merged[shot] for shot in sorted(merged)}


def _component_ids(value: Any, *, path: str) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{path} must be a non-empty sequence of strings.")
    if not value:
        raise ValueError(f"{path} must be non-empty.")
    output = [
        _nonempty_string(item, path=f"{path}[{index}]")
        for index, item in enumerate(value)
    ]
    if len(set(output)) != len(output):
        raise ValueError(f"{path} must contain unique component ids.")
    return output


def _finite_number(value: Any, *, path: str, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{path} must be a real number.")
    output = float(value)
    if not math.isfinite(output):
        raise ValueError(f"{path} must be finite.")
    if positive and output <= 0:
        raise ValueError(f"{path} must be strictly positive.")
    return output


def _stat_value(value: Any, *, path: str, positive: bool = False) -> float | list[float]:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{path} must be a scalar or a non-empty numeric vector.")
    if isinstance(value, Sequence):
        if not value:
            raise ValueError(f"{path} vector must be non-empty.")
        return [
            _finite_number(item, path=f"{path}[{index}]", positive=positive)
            for index, item in enumerate(value)
        ]
    return _finite_number(value, path=path, positive=positive)


def _normalize_signal_stats(signal: str, value: Any) -> dict[str, Any]:
    """
    Validate finite mean and strictly positive std, each scalar or vector.
    Scalar-vs-vector layout must agree between mean/std; vectors require
    explicit ordered component IDs of matching length. These names provide
    the binding authority for semantic output statistics rather than relying
    on the source's axis order.
    """
    path = f"signal_stats_override.signals[{signal!r}]"
    raw = _mapping(value, path=path)
    _required_fields(raw, {"mean", "std"}, path=path)
    mean = _stat_value(raw["mean"], path=f"{path}.mean")
    std = _stat_value(raw["std"], path=f"{path}.std", positive=True)
    # Require compatible normalization shapes before associating values with ordered component IDs.
    mean_vector = isinstance(mean, list)
    std_vector = isinstance(std, list)
    if mean_vector != std_vector:
        raise ValueError(f"{path}.mean and std must both be scalar or both be vectors.")
    if mean_vector and len(mean) != len(std):
        raise ValueError(f"{path}.mean and std vectors must have identical lengths.")

    component_ids: list[str] | None = None
    if "component_ids" in raw:
        component_ids = _component_ids(raw["component_ids"], path=f"{path}.component_ids")
    # Vector statistics must explicitly bind each entry to a component label.
    if mean_vector:
        if component_ids is None:
            raise KeyError(f"{path}.component_ids is required for vector statistics.")
        if len(component_ids) != len(mean):
            raise ValueError(
                f"{path}.component_ids must have the same length as vector mean/std."
            )

    output = copy.deepcopy(dict(raw))
    output["mean"] = mean
    output["std"] = std
    if component_ids is not None:
        output["component_ids"] = component_ids
    return output


def load_signal_stats_override(path: str | Path) -> SignalStatsOverride:
    """
    Load strict scalar/vector signal statistics and hash the exact file bytes.

    Reject duplicate JSON keys and nonfinite JSON extensions, then validate
    the artifact schema/identity, cohort mapping, and every signal entry.
    Return normalized signal statistics with the original file digest so
    callers can authenticate the paired split/outlier artifacts separately.
    """

    artifact_path = Path(path)
    data, payload = _load_json_mapping(artifact_path)
    required = {"schema", "artifact_id", "artifact_revision", "cohort", "signals"}
    _required_fields(data, required, path="signal_stats_override")
    if data["schema"] != SIGNAL_STATS_OVERRIDE_SCHEMA:
        raise ValueError(
            f"Unsupported signal stats override schema {data['schema']!r}; "
            f"expected {SIGNAL_STATS_OVERRIDE_SCHEMA!r}."
        )
    artifact_id, revision = _artifact_identity(data, path="signal_stats_override")
    cohort_raw = _mapping(data["cohort"], path="signal_stats_override.cohort", nonempty=True)
    _required_fields(cohort_raw, set(), path="signal_stats_override.cohort")
    cohort = copy.deepcopy(dict(cohort_raw))

    # Normalize values into a deterministic per-signal map while preserving the artifact's own byte digest.
    raw_signals = _mapping(data["signals"], path="signal_stats_override.signals", nonempty=True)
    normalized: dict[str, dict[str, Any]] = {}
    for raw_signal, raw_stats in raw_signals.items():
        signal = _canonical_signal(raw_signal, path="signal_stats_override.signals key")
        if signal in normalized:
            raise ValueError(f"Duplicate normalized signal stats key {signal!r}.")
        normalized[signal] = _normalize_signal_stats(signal, raw_stats)
    normalized = {signal: normalized[signal] for signal in sorted(normalized)}
    extras = {key: copy.deepcopy(value) for key, value in data.items() if key not in required}
    return SignalStatsOverride(
        schema=SIGNAL_STATS_OVERRIDE_SCHEMA,
        artifact_id=artifact_id,
        artifact_revision=revision,
        cohort=cohort,
        signals=normalized,
        sha256=_sha256(payload),
        extra_fields=extras,
    )


def merge_signal_stats_metadata(
    signals_metadata: Mapping[str, Mapping[str, Any]],
    override: SignalStatsOverride,
) -> dict[str, dict[str, Any]]:
    """
    Return signal metadata with only the override's normalization fields replaced.

    Copy the benchmark metadata, look up each overridden canonical name
    and replace normalization fields only, recording the authority and
    component IDs for downstream semantic alignment. Other metadata such as
    native shape and cadence are preserved.
    """

    if not isinstance(signals_metadata, Mapping):
        raise TypeError("signals_metadata must be a mapping.")
    merged: dict[str, dict[str, Any]] = {}
    for raw_signal, raw_metadata in signals_metadata.items():
        signal = _canonical_signal(raw_signal, path="signals_metadata key")
        if not isinstance(raw_metadata, Mapping):
            raise TypeError(f"signals_metadata[{signal!r}] must be a mapping.")
        merged[signal] = copy.deepcopy(dict(raw_metadata))

    # Attach normalization provenance to the merged metadata consumed by codecs and evaluators.
    authority = {
        "artifact_id": override.artifact_id,
        "artifact_revision": override.artifact_revision,
        # Existing Task-5 normalization consumers call this field ``version``.
        "version": override.artifact_revision,
        "sha256": override.sha256,
    }
    for signal, stats in override.signals.items():
        if signal not in merged:
            raise KeyError(
                f"Signal stats override references unknown get_signals_metadata() key {signal!r}."
            )
        target = merged[signal]
        target["mean"] = copy.deepcopy(stats["mean"])
        target["std"] = copy.deepcopy(stats["std"])
        if "component_ids" in stats:
            target["stats_component_ids"] = copy.deepcopy(stats["component_ids"])
        else:
            target.pop("stats_component_ids", None)
        target["normalization_authority"] = copy.deepcopy(authority)
    return merged


__all__ = [
    "OUTLIER_OVERLAY_SCHEMA",
    "SIGNAL_STATS_OVERRIDE_SCHEMA",
    "OutlierOverlay",
    "SignalStatsOverride",
    "load_signal_stats_override",
    "load_task_outlier_overlay",
    "merge_outlier_overlay",
    "merge_signal_stats_metadata",
]
