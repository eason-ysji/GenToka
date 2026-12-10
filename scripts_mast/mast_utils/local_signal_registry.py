"""Local registration bridge for raw MAST signals absent from TokaMark metadata.

The upstream ``MastDataset`` can read arbitrary numeric Zarr variables, but it
drops non-time coordinates and the benchmark statistics catalog only contains
signals used by the original fourteen tasks.  This module adds a deliberately
small, artifact-backed bridge:

* merge local numeric metadata/statistics without editing the TokaMark package;
* recover ordered component identities from the raw coordinate variable;
* accept only an explicitly registered component cohort; and
* attach source component identities to the raw record for the generic v2
  semantic selector.

No model roles or Task-5 binding lists live here.  A registration is activated
only when a task already asks the shot loader to fetch that physical signal.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


logger = logging.getLogger("mmt.LocalSignalRegistry")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_PATH = (
    REPO_ROOT
    / "scripts_mast/configs/local_signal_registry/mast_raw_signal_registry.v0.1.0.json"
)
REGISTRY_SCHEMA = "gentoka.mast.raw_signal_registry/v1"
STATS_SCHEMA = "gentoka.mast.component_stats/v1"


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _nonempty(value: Any, *, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty string.")
    if value != value.strip():
        raise ValueError(f"{path} must already be stripped.")
    return value


def _string_sequence(value: Any, *, path: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{path} must be a sequence of strings.")
    result = tuple(_nonempty(item, path=f"{path}[{index}]") for index, item in enumerate(value))
    if not result or len(set(result)) != len(result):
        raise ValueError(f"{path} must be non-empty, ordered and unique.")
    return result


def _load_json(path: Path) -> tuple[dict[str, Any], str]:
    payload = path.read_bytes()
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise TypeError(f"JSON artifact must be a mapping: {path}")
    return data, _sha256_bytes(payload)


@dataclass(frozen=True)
class LocalSignalRegistration:
    """
    A registration binds one canonical source-signal name and raw component
    axis to the accepted physical component identity set. sample_period_s is
    in seconds; raw_values_shape excludes the time coordinate. Canonicalization
    uses the configured regex/template and preserves source array order;
    there is no fallback to positional labels.
    """
    canonical_name: str
    source: str
    signal: str
    component_coordinate: str
    axis_id: str
    accepted_component_ids: tuple[str, ...]
    component_pattern: str
    component_template: str
    raw_values_shape: tuple[int, ...]
    sample_period_s: float
    mismatch_policy: str
    registry_sha256: str

    def canonicalize_components(self, values: Sequence[Any]) -> tuple[str, ...] | None:
        """Canonicalize only exact regex witnesses; never infer by position."""

        # Canonicalize coordinate labels in their existing array order, without reordering their values.
        expression = re.compile(self.component_pattern, flags=re.IGNORECASE)
        output: list[str] = []
        for value in values:
            raw = str(value)
            match = expression.fullmatch(raw)
            if match is None:
                return None
            try:
                canonical = self.component_template.format(*match.groups())
            except (IndexError, KeyError) as exc:
                raise ValueError(
                    f"Invalid component template for {self.canonical_name!r}."
                ) from exc
            output.append(canonical)
        result = tuple(output)
        if len(set(result)) != len(result):
            return None
        return result

    def accepts(self, component_ids: Sequence[str]) -> bool:
        return tuple(component_ids) == self.accepted_component_ids


@dataclass(frozen=True)
class LocalSignalRegistry:
    """
    Resolved registry identity, registration contracts and model-facing signal
    metadata. Metadata includes sampling period, shape, named statistics
    components and normalization authority when eligible. The registry digest
    identifies the raw registration artifact separately from fitted statistics.
    """
    artifact_id: str
    artifact_revision: str
    sha256: str
    registrations: tuple[LocalSignalRegistration, ...]
    signal_metadata: tuple[tuple[str, dict[str, Any]], ...]

    def registration(self, canonical_name: str) -> LocalSignalRegistration | None:
        return {item.canonical_name: item for item in self.registrations}.get(canonical_name)

    def metadata(self) -> dict[str, dict[str, Any]]:
        return {key: copy.deepcopy(value) for key, value in self.signal_metadata}


def load_local_signal_registry(
    path: str | Path = DEFAULT_REGISTRY_PATH,
) -> LocalSignalRegistry:
    """
    Load and strictly validate the local signal and stats authorities.

    Parse the local registry JSON and authenticate each referenced stats
    artifact. Check signal identity, raw shape, sample period, component
    normalization rule and accepted coordinate cohort before exposing metadata.
    Statistics means/std vectors must have one entry per accepted component
    in exactly the same order, finite values and nonnegative standard deviations.
    Only normalization-eligible signals with all-positive std get mean/std
    fields; others retain an explicit unavailable reason.
    """

    # Retain the registry digest for provenance alongside each normalized signal registration.
    registry_path = Path(path).resolve()
    data, registry_sha = _load_json(registry_path)
    if data.get("schema") != REGISTRY_SCHEMA:
        raise ValueError(f"Unsupported local signal registry schema in {registry_path}.")
    artifact_id = _nonempty(data.get("artifact_id"), path="registry.artifact_id")
    revision = _nonempty(data.get("artifact_revision"), path="registry.artifact_revision")
    raw_signals = data.get("signals")
    if not isinstance(raw_signals, Mapping) or not raw_signals:
        raise ValueError("registry.signals must be a non-empty mapping.")

    registrations: list[LocalSignalRegistration] = []
    metadata_items: list[tuple[str, dict[str, Any]]] = []
    # Compile each local signal and its component-axis contract from the registry entry.
    for canonical_name, raw in sorted(raw_signals.items()):
        canonical = _nonempty(canonical_name, path="registry.signals key")
        if not isinstance(raw, Mapping):
            raise TypeError(f"registry.signals[{canonical!r}] must be a mapping.")
        source = _nonempty(raw.get("source"), path=f"{canonical}.source")
        signal = _nonempty(raw.get("signal"), path=f"{canonical}.signal")
        if canonical != f"{source}-{signal}":
            raise ValueError(f"Registration identity mismatch for {canonical!r}.")
        accepted = _string_sequence(
            raw.get("accepted_component_ids"), path=f"{canonical}.accepted_component_ids"
        )
        shape_raw = raw.get("raw_values_shape")
        if isinstance(shape_raw, (str, bytes)) or not isinstance(shape_raw, Sequence):
            raise TypeError(f"{canonical}.raw_values_shape must be a sequence.")
        shape = tuple(int(item) for item in shape_raw)
        if len(shape) != 1 or shape[0] != len(accepted):
            raise ValueError(
                f"{canonical}.raw_values_shape must exactly describe its registered component cohort."
            )
        dt = float(raw.get("sample_period_s"))
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError(f"{canonical}.sample_period_s must be finite and positive.")
        mismatch_policy = _nonempty(
            raw.get("mismatch_policy"), path=f"{canonical}.mismatch_policy"
        )
        if mismatch_policy != "mark_absent":
            raise ValueError(f"Unsupported mismatch policy {mismatch_policy!r} for {canonical!r}.")
        canonicalization = raw.get("canonicalization")
        if not isinstance(canonicalization, Mapping):
            raise TypeError(f"{canonical}.canonicalization must be a mapping.")
        if canonicalization.get("kind") != "regex_capture":
            raise ValueError(f"{canonical} only supports regex_capture canonicalization.")
        pattern = _nonempty(canonicalization.get("pattern"), path=f"{canonical}.canonicalization.pattern")
        template = _nonempty(
            canonicalization.get("template"), path=f"{canonical}.canonicalization.template"
        )
        re.compile(pattern, flags=re.IGNORECASE)

        stats_ref = raw.get("stats_ref")
        if not isinstance(stats_ref, Mapping):
            raise TypeError(f"{canonical}.stats_ref must be a mapping.")
        stats_rel = _nonempty(stats_ref.get("path"), path=f"{canonical}.stats_ref.path")
        stats_path = (REPO_ROOT / stats_rel).resolve()
        stats, stats_sha = _load_json(stats_path)
        expected_sha = _nonempty(stats_ref.get("sha256"), path=f"{canonical}.stats_ref.sha256")
        if stats_sha != expected_sha:
            raise ValueError(
                f"Stats artifact SHA mismatch for {canonical!r}: expected={expected_sha}, actual={stats_sha}."
            )
        if stats.get("schema") != STATS_SCHEMA:
            raise ValueError(f"Unsupported stats schema for {canonical!r}: {stats_path}")
        stats_key = _nonempty(stats_ref.get("signal_key"), path=f"{canonical}.stats_ref.signal_key")
        signal_stats = (stats.get("signals") or {}).get(stats_key)
        if not isinstance(signal_stats, Mapping):
            raise KeyError(f"Stats artifact {stats_path} is missing signal {stats_key!r}.")
        stats_components = _string_sequence(
            signal_stats.get("component_ids"), path=f"{canonical}.stats.component_ids"
        )
        if stats_components != accepted:
            raise ValueError(f"Stats component axis disagrees with registration for {canonical!r}.")
        means = np.asarray(signal_stats.get("mean"), dtype=np.float64)
        stds = np.asarray(signal_stats.get("std"), dtype=np.float64)
        if means.shape != (len(accepted),) or stds.shape != means.shape:
            raise ValueError(f"Stats vectors have invalid shape for {canonical!r}.")
        if not np.all(np.isfinite(means)) or not np.all(np.isfinite(stds)) or np.any(stds < 0):
            raise ValueError(f"Stats vectors must be finite with non-negative std for {canonical!r}.")

        registrations.append(
            LocalSignalRegistration(
                canonical_name=canonical,
                source=source,
                signal=signal,
                component_coordinate=_nonempty(
                    raw.get("component_coordinate"), path=f"{canonical}.component_coordinate"
                ),
                axis_id=_nonempty(raw.get("axis_id"), path=f"{canonical}.axis_id"),
                accepted_component_ids=accepted,
                component_pattern=pattern,
                component_template=template,
                raw_values_shape=shape,
                sample_period_s=dt,
                mismatch_policy=mismatch_policy,
                registry_sha256=registry_sha,
            )
        )
        metadata: dict[str, Any] = {
            "dt": dt,
            "values_shape": list(shape),
            "stats_component_ids": list(stats_components),
            "source_component_axis_id": _nonempty(
                raw.get("axis_id"), path=f"{canonical}.axis_id"
            ),
            "local_signal_registration_sha256": registry_sha,
            "stats_authority": {
                "artifact_id": _nonempty(
                    stats.get("artifact_id"), path=f"{canonical}.stats.artifact_id"
                ),
                "version": _nonempty(
                    stats.get("artifact_revision"), path=f"{canonical}.stats.artifact_revision"
                ),
                "sha256": stats_sha,
            },
        }
        # A zero-variance component cannot define a valid standardization scale.
        # Expose the signal geometry but do not install unusable statistics.
        normalization_eligible = bool(signal_stats.get("normalization_eligible"))
        if normalization_eligible:
            if np.any(stds <= 0):
                raise ValueError(
                    f"Stats artifact incorrectly marks non-positive std as normalization eligible for {canonical!r}."
                )
            metadata.update(
                {
                    "mean": means.tolist(),
                    "std": stds.tolist(),
                    "normalization_authority": copy.deepcopy(metadata["stats_authority"]),
                }
            )
        else:
            metadata["normalization_unavailable_reason"] = "one_or_more_zero_variance_components"

        metadata_items.append(
            (
                canonical,
                metadata,
            )
        )

    # Store both registration contracts and model-facing metadata in the resolved registry.
    return LocalSignalRegistry(
        artifact_id=artifact_id,
        artifact_revision=revision,
        sha256=registry_sha,
        registrations=tuple(registrations),
        signal_metadata=tuple(metadata_items),
    )


def merge_local_signal_metadata(
    benchmark_metadata: Mapping[str, Any],
    *,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
) -> dict[str, Any]:
    """Add local-only entries while refusing to shadow benchmark authority."""

    # Do not mutate upstream metadata or silently replace a benchmark-defined signal.
    output = copy.deepcopy(dict(benchmark_metadata))
    registry = load_local_signal_registry(registry_path)
    for name, metadata in registry.metadata().items():
        if name in output:
            raise ValueError(
                f"Local signal registry refuses to shadow benchmark metadata for {name!r}."
            )
        output[name] = metadata
    return output


def local_registered_axes_match_zarr(
    shot_root: str | Path,
    signal_pairs: Sequence[tuple[str, str]],
    *,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    coordinate_reader: Callable[[Path], Sequence[Any]] | None = None,
) -> bool:
    """Cheaply validate registered component coordinates for smoke selection.

    Structural ``.zarray`` checks cannot distinguish the legacy 18-channel gas
    axis from the registered G1..G12 cohort.  Read only the small coordinate
    arrays for locally registered signals; full values and finite-window gates
    remain the responsibility of the normal semantic dataset.
    """

    root = Path(shot_root)
    selected = {(str(source), str(signal)) for source, signal in signal_pairs}
    registrations = (
        item
        for item in load_local_signal_registry(registry_path).registrations
        if (item.source, item.signal) in selected
    )

    def _read(path: Path) -> Sequence[Any]:
        import zarr

        return np.asarray(zarr.open_array(str(path), mode="r")[:]).reshape(-1).tolist()

    # Validate only requested registered signals against the local shot's component coordinates.
    reader = coordinate_reader or _read
    for registration in registrations:
        coordinate_path = root / registration.source / registration.component_coordinate
        if not coordinate_path.is_dir():
            return False
        try:
            raw_ids = tuple(str(item) for item in reader(coordinate_path))
            canonical_ids = registration.canonicalize_components(raw_ids)
        except Exception:  # noqa: BLE001 - smoke eligibility is a boolean prefilter.
            return False
        if canonical_ids is None or not registration.accepts(canonical_ids):
            return False
    return True


ComponentReader = Callable[[Any, int, LocalSignalRegistration], Sequence[Any]]


def _default_component_reader(
    base_dataset: Any,
    index: int,
    registration: LocalSignalRegistration,
) -> Sequence[Any]:
    """Read a non-time coordinate from the same raw source group as the signal."""

    shot_id = int(base_dataset.get_shot_id(index))
    source_profile = base_dataset.sig.get_source_profiles(
        data_origin={"shot_id": shot_id, "local": bool(base_dataset.local)},
        source_name=registration.source,
        verbose=False,
    )
    if source_profile is None or registration.component_coordinate not in source_profile:
        raise KeyError(
            f"Shot {shot_id} lacks {registration.source}.{registration.component_coordinate}."
        )
    return np.asarray(source_profile[registration.component_coordinate].values).reshape(-1).tolist()


class RegisteredComponentDataset:
    """
    Map-style dataset decorator that attaches evidence-backed component IDs.

    Wrap a shot-indexed physical dataset without changing its length or shot
    IDs. Reads of registered signals attach coordinate evidence from the raw
    Zarr group, not from downstream semantic selection. Nonempty values must
    have a leading component axis agreeing with the observed labels; on mismatch
    the signal record is marked absent and a warning is emitted once for the
    registration/reason. Unregistered records pass through unchanged.
    """

    def __init__(
        self,
        base_dataset: Any,
        registrations: Sequence[LocalSignalRegistration],
        *,
        component_reader: ComponentReader | None = None,
    ) -> None:
        self.base_dataset = base_dataset
        self.registrations = tuple(registrations)
        self.component_reader = component_reader or _default_component_reader
        self._warned: set[tuple[str, str]] = set()

    def __getattr__(self, name: str) -> Any:
        # During pickle/spawn reconstruction Python probes special attributes
        # before ``base_dataset`` has been restored into ``__dict__``.  Looking
        # it up through ``self.base_dataset`` would re-enter ``__getattr__``
        # indefinitely.  Fail the probe normally until the wrapped dataset is
        # available, then preserve transparent attribute delegation.
        base_dataset = self.__dict__.get("base_dataset")
        if base_dataset is None:
            raise AttributeError(name)
        return getattr(base_dataset, name)

    def __len__(self) -> int:
        return len(self.base_dataset)

    def get_shot_id(self, index: int) -> int:
        return int(self.base_dataset.get_shot_id(index))

    def _mark_absent(self, record: Mapping[str, Any], *, reason: str) -> dict[str, Any]:
        # Record the absence reason while preserving the rest of the record schema.
        metadata = copy.deepcopy(dict(record.get("metadata") or {}))
        metadata["local_component_registration_status"] = reason
        return {
            "time": np.asarray([], dtype=np.float64),
            "values": np.asarray([], dtype=np.float64),
            "metadata": metadata,
        }

    def _warn_once(self, registration: LocalSignalRegistration, reason: str) -> None:
        # Avoid emitting the same coordinate-validation warning for every shot.
        key = (registration.canonical_name, reason)
        if key not in self._warned:
            self._warned.add(key)
            logger.warning(
                "Local signal %s marked absent by component registration: %s",
                registration.canonical_name,
                reason,
            )

    def __getitem__(self, index: int) -> Any:
        """
        Get a physical shot dict from the wrapped dataset. For each registered
        record, compare raw coordinate count to values.shape[0], canonicalize
        labels, and verify the accepted cohort. Attach source_component_ids,
        raw_component_ids and registry provenance to metadata while retaining
        values in original source order. Later semantic adapters select or reorder
        these named components. Failed validation does not invent substitute IDs.
        """
        sample = self.base_dataset[index]
        if not isinstance(sample, Mapping):
            return sample
        output = dict(sample)
        # Validate registered components before allowing their physical values into the model-facing data.
        for registration in self.registrations:
            record = output.get(registration.canonical_name)
            if not isinstance(record, Mapping):
                continue
            values = np.asarray(record.get("values", ()))
            times = np.asarray(record.get("time", ()))
            if values.size == 0 or times.size == 0:
                continue
            # Reject a registered signal if its required component identity is missing or inconsistent.
            try:
                raw_ids = tuple(
                    str(item) for item in self.component_reader(self.base_dataset, index, registration)
                )
                canonical_ids = registration.canonicalize_components(raw_ids)
                if canonical_ids is None:
                    raise ValueError("component names do not match the registered canonicalization rule")
                if values.ndim < 2 or values.shape[0] != len(raw_ids):
                    raise ValueError(
                        f"values first axis={values.shape[0] if values.ndim else None} "
                        f"but coordinate count={len(raw_ids)}"
                    )
                if not registration.accepts(canonical_ids):
                    raise ValueError(
                        f"canonical axis={canonical_ids!r}, expected exact cohort="
                        f"{registration.accepted_component_ids!r}"
                    )
            except Exception as exc:  # noqa: BLE001 - mismatch is a fail-closed absent record.
                reason = f"{type(exc).__name__}: {exc}"
                self._warn_once(registration, reason)
                output[registration.canonical_name] = self._mark_absent(record, reason=reason)
                continue

            # Do not mutate the parent dataset record when attaching evidence: another
            # consumer may separately apply semantic selection to this same source shot.
            updated = copy.deepcopy(dict(record))
            metadata = copy.deepcopy(dict(updated.get("metadata") or {}))
            metadata.update(
                {
                    # Keep the source axis distinct from the contract catalog's
                    # final semantic component_ids.  The generic semantic
                    # selector consumes this named superset and emits the
                    # selected contract axis.
                    "source_component_ids": list(canonical_ids),
                    "raw_component_ids": list(raw_ids),
                    "source_component_axis_id": registration.axis_id,
                    "source_component_registration_sha256": registration.registry_sha256,
                    "local_component_registration_status": "accepted_exact_named_cohort",
                }
            )
            updated["metadata"] = metadata
            output[registration.canonical_name] = updated
        return output

    def get_windows_for_shot(self, index: int) -> list[Any]:
        value = self[index]
        return value if isinstance(value, list) else [value]


def _task_signal_names(config_task: Mapping[str, Any]) -> set[str]:
    sources_and_signals = config_task.get("sources_and_signals") or {}
    if not isinstance(sources_and_signals, Mapping):
        return set()
    names: set[str] = set()
    for key in ("input_name", "actuator_name", "output_name"):
        for pair in sources_and_signals.get(key) or ():
            if isinstance(pair, Sequence) and not isinstance(pair, (str, bytes)) and len(pair) == 2:
                names.add(f"{pair[0]}-{pair[1]}")
    return names


def wrap_mast_dataset_with_local_signal_registry(
    dataset: Any,
    config_task: Mapping[str, Any],
    *,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    component_reader: ComponentReader | None = None,
) -> Any:
    """
    Decorate only when the fetch task contains a locally registered signal.

    Determine which requested physical signals appear in the registration map;
    only install the decorator for those signals. The current fetch task
    rather than the model output catalog determines what is actually read
    from Zarr.
    """

    if dataset is None:
        return None
    # Install the wrapper only when the fetch task uses local registered signals.
    names = _task_signal_names(config_task)
    registry = load_local_signal_registry(registry_path)
    selected = tuple(item for item in registry.registrations if item.canonical_name in names)
    if not selected:
        return dataset
    return RegisteredComponentDataset(
        dataset,
        selected,
        component_reader=component_reader,
    )


__all__ = [
    "DEFAULT_REGISTRY_PATH",
    "LocalSignalRegistration",
    "LocalSignalRegistry",
    "RegisteredComponentDataset",
    "load_local_signal_registry",
    "local_registered_axes_match_zarr",
    "merge_local_signal_metadata",
    "wrap_mast_dataset_with_local_signal_registry",
]
