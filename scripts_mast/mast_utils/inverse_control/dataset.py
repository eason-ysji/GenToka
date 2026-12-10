"""
Worker-safe shot-to-window iterable for inverse-control tasks.

This module is deliberately independent of :class:`TokaMarkDataset`.  The
legacy TokaMark actuator window contains both historical and future controls,
which is correct for forward prediction but would leak the inverse target into
the model conditions.  Here semantic windows are built first and only then
compiled by a model adapter.

Data flow: shot records -> candidate cut times -> four-slot semantic windows ->
selection/availability decisions -> optional shuffled goals -> model adapter. The iterable owns
worker sharding and streaming order rather than a globally materialized list of windows.
Physical target observations are kept out of the model's condition slots.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import math
import numbers
import random
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass
from itertools import chain
from typing import Any, Literal

import numpy as np
from torch.utils.data import IterableDataset, get_worker_info

from .availability import PolicyResolution, resolve_policy
from .goal_variant import GoalVariantSpec, parse_goal_variant, validate_goal_variant_for_policy
from .schema import HISTORY_SLOTS, InverseTaskContract
from .selection import resolve_selection_policy_name
from .windowing import InverseControlExample, WindowedSignal, build_inverse_control_example


logger = logging.getLogger("mmt.InverseControlDataset")


@dataclass(frozen=True)
class _GoalDonor:
    """Goal-only view of one accepted donor window."""

    shot_id: int | str
    window_index: int
    t_cut: float
    goals: Mapping[str, WindowedSignal]


def _shot_identity(shot_id: Any) -> str:
    """Return a stable typed identity and reject ambiguous split entries."""

    if isinstance(shot_id, bool):
        raise TypeError("Boolean shot IDs are not supported for deterministic goal shuffling.")
    if isinstance(shot_id, numbers.Integral):
        return f"int:{int(shot_id)}"
    if isinstance(shot_id, str) and shot_id:
        return f"str:{shot_id}"
    raise TypeError(
        "Deterministic goal shuffling requires every shot ID to be a non-empty string or integer, "
        f"got {shot_id!r}."
    )


def _stable_digest(*, seed: int, purpose: str, identities: tuple[str, ...]) -> bytes:
    digest = hashlib.sha256()
    digest.update(f"{int(seed)}\n{purpose}\n".encode("utf-8"))
    for identity in identities:
        encoded = identity.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="big", signed=False))
        digest.update(encoded)
    return digest.digest()


def _shuffle_buffer(iterator: Generator[Any, None, None], *, buffer_size: int, seed: int) -> Generator[Any, None, None]:
    """Shuffle a stream with bounded memory and deterministic worker-local RNG."""

    if buffer_size <= 1:
        yield from iterator
        return
    rng = random.Random(int(seed))
    buffer: list[Any] = []
    for item in iterator:
        if len(buffer) < buffer_size:
            buffer.append(item)
            continue
        index = rng.randrange(len(buffer))
        yield buffer[index]
        buffer[index] = item
    rng.shuffle(buffer)
    yield from buffer


def _lookup_record(sample: Mapping[Any, Any], canonical_name: str, source: str, name: str) -> Any | None:
    if canonical_name in sample:
        return sample[canonical_name]
    if (source, name) in sample:
        return sample[(source, name)]
    nested = sample.get(source)
    if isinstance(nested, Mapping):
        return nested.get(name)
    return None


def _finite_time_bounds(record: Any) -> tuple[float, float] | None:
    """Return first/last timestamps that have at least one finite value."""

    if not isinstance(record, Mapping):
        return None
    times = np.asarray(record.get("time", ()), dtype=np.float64)
    values = np.asarray(record.get("values", ()))
    if times.ndim != 1 or values.ndim == 0 or values.shape[-1] != times.size or times.size == 0:
        return None
    if values.ndim == 1:
        finite_values = np.isfinite(values)
    else:
        finite_values = np.any(np.isfinite(values), axis=tuple(range(values.ndim - 1)))
    valid = np.isfinite(times) & finite_values
    if not np.any(valid):
        return None
    selected = times[valid]
    return float(selected[0]), float(selected[-1])


def _binding_dt(signal_metadata: Mapping[Any, Any], canonical_name: str, source: str, name: str) -> float:
    raw = signal_metadata.get(canonical_name)
    if raw is None:
        raw = signal_metadata.get((source, name))
    if raw is None:
        nested = signal_metadata.get(source)
        if isinstance(nested, Mapping):
            raw = nested.get(name)
    if not isinstance(raw, Mapping) or raw.get("dt") is None:
        raise KeyError(f"Missing dt metadata for inverse binding signal {canonical_name!r}.")
    dt = float(raw["dt"])
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError(f"Invalid dt={dt!r} for inverse binding signal {canonical_name!r}.")
    return dt


def candidate_cut_times(
    *,
    contract: InverseTaskContract,
    sample: Mapping[Any, Any],
    signal_metadata: Mapping[Any, Any],
    policy_name: str,
    mode: Literal["train", "inference"],
    stride_s: float,
) -> np.ndarray:
    """
    Construct candidate anchors without endpoint clipping.

    Required future bindings use an intersection of their real finite ranges.
    Historical bindings use a union because the model contract permits sparse
    context and the downstream validity transform decides how many context
    signals are sufficient.

    Input records carry values with time as the last axis and finite support is computed over the
    other axes. Convert each required future binding's physical interval into constraints on
    possible t_cut values; optional future records must not change the candidate range. A
    historical union contributes the context range. Return un-clipped cut times at the requested
    stride in seconds.
    """

    if not math.isfinite(stride_s) or stride_s <= 0:
        raise ValueError(f"candidate stride must be finite and positive, got {stride_s!r}.")
    policy = contract.policy(policy_name)
    history_lower: list[float] = []
    history_upper: list[float] = []
    required_lower: list[float] = []
    required_upper: list[float] = []

    # Collect feasible cut-time bounds from each relevant signal using its own sampling period.
    for binding in contract.bindings:
        canonical = binding.signal.canonical_name
        record = _lookup_record(sample, canonical, binding.signal.source, binding.signal.name)
        bounds = _finite_time_bounds(record)
        interval = contract.interval_for(binding)
        required = False
        if binding.slot in HISTORY_SLOTS:
            required = binding.group in policy.required_context_groups
        elif binding.slot == "goal":
            required = binding.group in policy.required_goal_groups
        elif binding.slot == "control_target":
            required = binding.group in policy.known_control_groups or (
                mode == "train" and binding.group in policy.required_control_groups
            )

        if bounds is None:
            if required:
                return np.empty((0,), dtype=np.float64)
            continue
        # Present-but-optional/disabled future signals must not silently
        # shrink the anchor range. Their masks are resolved after slicing.
        if binding.slot not in HISTORY_SLOTS and not required:
            continue
        dt = _binding_dt(
            signal_metadata,
            canonical,
            binding.signal.source,
            binding.signal.name,
        )
        first, last = bounds
        lower = first - interval.start_s
        # A half-open interval's last requested sample is end_s - dt.
        upper = last - interval.end_s + dt
        if binding.slot in HISTORY_SLOTS and not required:
            history_lower.append(lower)
            history_upper.append(upper)
        else:
            required_lower.append(lower)
            required_upper.append(upper)

    if history_lower:
        required_lower.append(min(history_lower))
        required_upper.append(max(history_upper))
    if not required_lower or not required_upper:
        return np.empty((0,), dtype=np.float64)

    # Intersect required time bounds before constructing individual semantic windows.
    lower = max(required_lower)
    upper = min(required_upper)
    if not (math.isfinite(lower) and math.isfinite(upper)) or upper < lower - 1e-12:
        return np.empty((0,), dtype=np.float64)

    # Keep the physical reference grid inherited from the selected range; do
    # not round indices or clip a source endpoint.
    count = int(math.floor((upper - lower) / stride_s + 1e-9)) + 1
    if count <= 0:
        return np.empty((0,), dtype=np.float64)
    return lower + np.arange(count, dtype=np.float64) * stride_s


class InverseControlIterableDataset(IterableDataset):
    """
    Build policy-resolved inverse examples from a shot-level dataset.

    Wrap a shot-indexed dataset and produce policy-resolved semantic windows. A selection policy
    fixes which receiver windows are accepted, while the runtime policy defines which goals and
    future controls are shown or predicted. Worker iteration order and the goal donor cycle are
    deterministic given their seed and shot identities. An optional downstream transform receives
    the prepared examples.
    """

    def __init__(
        self,
        *,
        base_dataset: Any,
        contract: InverseTaskContract,
        signal_metadata: Mapping[Any, Any],
        policy_name: str,
        goal_variant: Mapping[str, Any] | GoalVariantSpec,
        selection_policy_name: str | None = None,
        mode: Literal["train", "inference"] = "train",
        candidate_stride_s: float = 0.001,
        custom_transform: Callable[[dict[str, Any]], Any] | None = None,
        shuffle_windows: bool = False,
        shuffle_buffer_size: int = 512,
        seed: int = 0,
        skip_shot_on_load_failure: bool = True,
    ) -> None:
        super().__init__()
        if mode not in ("train", "inference"):
            raise ValueError(f"mode must be 'train' or 'inference', got {mode!r}.")
        self.base = base_dataset
        self.contract = contract
        self.signal_metadata = signal_metadata
        self.policy_name = str(policy_name)
        self.goal_variant = parse_goal_variant(goal_variant)
        self.mode = mode
        self.candidate_stride_s = float(candidate_stride_s)
        self.custom_transform = custom_transform
        self.shuffle_windows = bool(shuffle_windows)
        self.shuffle_buffer_size = int(shuffle_buffer_size)
        self.seed = int(seed)
        self.skip_shot_on_load_failure = bool(skip_shot_on_load_failure)
        # Fail during construction rather than after DataLoader workers spawn.
        policy = self.contract.policy(self.policy_name)
        self.selection_policy_name = resolve_selection_policy_name(
            contract=self.contract,
            resolved_policy_name=self.policy_name,
            selection_policy_name=selection_policy_name,
            mode=self.mode,
        )
        validate_goal_variant_for_policy(
            variant=self.goal_variant,
            contract=self.contract,
            policy_name=self.policy_name,
        )
        self._enabled_goal_binding_ids = frozenset(
            binding.binding_id
            for binding in self.contract.bindings_for_slot("goal")
            if binding.group in policy.enabled_goal_groups
        )
        self._shuffled_shot_identities: tuple[str, ...] = ()
        self._shuffled_shot_order: tuple[int, ...] = ()
        self._shuffled_shot_positions: dict[int, int] = {}
        if self.goal_variant.kind == "deterministic_shuffled":
            self._initialize_shuffled_shot_order()

    def get_shot_id(self, idx: int) -> int | str:
        getter = getattr(self.base, "get_shot_id", None)
        if callable(getter):
            return getter(idx)
        shots = getattr(self.base, "shots_list", None)
        if shots is not None:
            return shots[idx]
        return idx

    def _initialize_shuffled_shot_order(self) -> None:
        """
        Build one deterministic cross-shot cycle over the current split.

        Choose donor order by stable hashes of typed shot identities and seed. Defining this cycle
        independently of local worker order ensures that receiver/donor relationships do not depend
        on scheduling.
        """

        size = len(self.base)
        if size < 2:
            raise ValueError(
                "deterministic_shuffled requires at least two shots in the current split; "
                f"got {size}."
            )
        shot_ids = tuple(self.get_shot_id(index) for index in range(size))
        identities = tuple(_shot_identity(shot_id) for shot_id in shot_ids)
        if len(set(identities)) != len(identities):
            raise ValueError("deterministic_shuffled requires unique shot IDs within each split.")
        seed = self.goal_variant.seed
        assert seed is not None
        # Hash shot identities rather than dataset order to define a reproducible donor cycle.
        order = tuple(
            sorted(
                range(size),
                key=lambda index: (
                    _stable_digest(
                        seed=seed,
                        purpose="shot-order",
                        identities=(identities[index],),
                    ),
                    index,
                ),
            )
        )
        self._shuffled_shot_identities = identities
        self._shuffled_shot_order = order
        self._shuffled_shot_positions = {shot_index: position for position, shot_index in enumerate(order)}

    def __iter__(self) -> Generator[Any, None, None]:
        worker = get_worker_info()
        if worker is None:
            start, end, worker_id = 0, len(self.base), 0
        else:
            per_worker = int(math.ceil(len(self.base) / worker.num_workers))
            start = worker.id * per_worker
            end = min(start + per_worker, len(self.base))
            worker_id = int(worker.id)
        iterator = self._iterate_shots(start=start, end=end)
        if self.shuffle_windows:
            iterator = _shuffle_buffer(
                iterator,
                buffer_size=self.shuffle_buffer_size,
                seed=self.seed + worker_id,
            )
        yield from iterator

    def _iterate_shots(self, *, start: int, end: int) -> Generator[Any, None, None]:
        for shot_idx in range(start, end):
            try:
                sample = self.base[shot_idx]
            except Exception as exc:  # noqa: BLE001 - optional corrupt-shot isolation is intentional.
                if not self.skip_shot_on_load_failure:
                    raise
                logger.warning("Skipping inverse shot_id=%s after shot-load failure: %s", self.get_shot_id(shot_idx), exc)
                continue
            # Contract, windowing, policy, adapter, and codec failures are
            # programming/configuration errors and must not be converted into
            # an apparently valid empty dataset.
            yield from self._process_shot(shot_idx, sample=sample)

    def _semantic_payloads_for_shot(
        self,
        shot_idx: int,
        *,
        sample: Mapping[Any, Any],
        mode: Literal["train", "inference"],
    ) -> Generator[dict[str, Any], None, None]:
        """
        For a receiver shot, enumerate candidate cuts, materialize the shared semantic example and
        keep only candidates satisfying the selection policy. Yield the original window index with
        its example so subsequent goal replacement does not redefine identity.
        """
        if not isinstance(sample, Mapping):
            raise TypeError(f"Shot sample must be a mapping, got {type(sample).__name__}.")
        shot_id = self.get_shot_id(shot_idx)
        # Select candidate anchors using the cohort policy before slicing the receiver's semantic example.
        cuts = candidate_cut_times(
            contract=self.contract,
            sample=sample,
            signal_metadata=self.signal_metadata,
            policy_name=self.selection_policy_name,
            mode=mode,
            stride_s=self.candidate_stride_s,
        )
        for window_index, t_cut in enumerate(cuts):
            example: InverseControlExample = build_inverse_control_example(
                contract=self.contract,
                sample=sample,
                signal_metadata=self.signal_metadata,
                t_cut=float(t_cut),
                shot_id=shot_id,
            )
            selection_resolution = resolve_policy(
                contract=self.contract,
                example=example,
                policy_name=self.selection_policy_name,
                mode=mode,
            )
            if not selection_resolution.accepted:
                continue
            resolution: PolicyResolution = resolve_policy(
                contract=self.contract,
                example=example,
                policy_name=self.policy_name,
                mode=mode,
            )
            if not resolution.accepted:
                raise RuntimeError(
                    f"selection_policy {self.selection_policy_name!r} accepted a window that resolved_policy "
                    f"{self.policy_name!r} rejected; missing={resolution.missing_required_bindings!r}."
                )
            yield {
                "inverse_example": example,
                "inverse_policy": resolution,
                "inverse_selection_policy": selection_resolution,
                "shot_id": shot_id,
                "window_index": int(window_index),
                "t_cut": float(t_cut),
            }

    def _goal_donor_candidates(self, receiver_shot_idx: int) -> Generator[int, None, None]:
        position = self._shuffled_shot_positions[receiver_shot_idx]
        size = len(self._shuffled_shot_order)
        for offset in range(1, size):
            yield self._shuffled_shot_order[(position + offset) % size]

    def _collect_goal_donors(self, donor_shot_idx: int) -> list[_GoalDonor]:
        """
        Collect windows that can supply the enabled goal conditions. Inference-mode availability
        deliberately does not require the donor's future action label; donors are not supervision
        sources.
        """
        try:
            sample = self.base[donor_shot_idx]
        except Exception as exc:  # noqa: BLE001 - same corrupt-shot isolation as receiver loading.
            if not self.skip_shot_on_load_failure:
                raise
            logger.warning(
                "Ignoring shuffled-goal donor shot_id=%s after shot-load failure: %s",
                self.get_shot_id(donor_shot_idx),
                exc,
            )
            return []
        donors: list[_GoalDonor] = []
        # Donors provide conditions, not action labels.  Inference-mode policy
        # resolution therefore enforces goal/history availability without
        # unnecessarily requiring a future control target in the donor shot.
        for payload in self._semantic_payloads_for_shot(
            donor_shot_idx,
            sample=sample,
            mode="inference",
        ):
            example = payload["inverse_example"]
            donors.append(
                _GoalDonor(
                    shot_id=payload["shot_id"],
                    window_index=int(payload["window_index"]),
                    t_cut=float(payload["t_cut"]),
                    goals=dict(example.slots["goal"]),
                )
            )
        return donors

    def _find_goal_donors(self, receiver_shot_idx: int) -> tuple[int, list[_GoalDonor]]:
        receiver_id = self.get_shot_id(receiver_shot_idx)
        for donor_shot_idx in self._goal_donor_candidates(receiver_shot_idx):
            donor_id = self.get_shot_id(donor_shot_idx)
            if _shot_identity(donor_id) == _shot_identity(receiver_id):
                raise RuntimeError("Internal shuffled-goal error: donor and receiver shot identities match.")
            donors = self._collect_goal_donors(donor_shot_idx)
            if donors:
                return donor_shot_idx, donors
        raise RuntimeError(
            "deterministic_shuffled could not find any cross-shot donor with an accepted future goal "
            f"for receiver shot_id={receiver_id!r}; refusing to fall back to the real goal."
        )

    def _donor_offset(self, *, receiver_shot_idx: int, donor_shot_idx: int, donor_count: int) -> int:
        seed = self.goal_variant.seed
        assert seed is not None
        digest = _stable_digest(
            seed=seed,
            purpose=f"window-offset:{self.selection_policy_name}",
            identities=(
                self._shuffled_shot_identities[receiver_shot_idx],
                self._shuffled_shot_identities[donor_shot_idx],
            ),
        )
        return int.from_bytes(digest[:8], byteorder="big", signed=False) % donor_count

    def _shuffled_goal_window(
        self,
        *,
        receiver: WindowedSignal,
        donor: WindowedSignal,
        receiver_payload: Mapping[str, Any],
        donor_window: _GoalDonor,
    ) -> WindowedSignal:
        """
        Transfer values and masks from a donor binding onto the receiver's relative goal grid.
        Receiver position/time metadata still defines model coordinates, whereas source times and
        indices preserve provenance of where values came from.
        """
        if receiver.binding_id != donor.binding_id or receiver.signal != donor.signal:
            raise RuntimeError(
                "Shuffled-goal binding mismatch: "
                f"receiver={receiver.binding_id!r}, donor={donor.binding_id!r}."
            )
        if receiver.relative_times.shape != donor.relative_times.shape or not np.allclose(
            receiver.relative_times,
            donor.relative_times,
            rtol=0.0,
            atol=1e-12,
        ):
            raise RuntimeError(f"Shuffled-goal time grid mismatch for binding {receiver.binding_id!r}.")
        shuffled = copy.deepcopy(donor)
        if "inverse_goal_variant" in shuffled.metadata:
            raise RuntimeError(
                f"Goal binding {receiver.binding_id!r} already contains inverse_goal_variant provenance."
            )
        # Donor values are interpreted at the receiver's relative goal times.
        # Keep source_times/source_indices as donor audit evidence, while model
        # time/position construction remains anchored to the receiver window.
        shuffled.times = float(receiver_payload["t_cut"]) + shuffled.relative_times
        shuffled.metadata["inverse_goal_variant"] = {
            "kind": self.goal_variant.kind,
            "algorithm": self.goal_variant.algorithm,
            "seed": self.goal_variant.seed,
            "receiver_shot_id": receiver_payload["shot_id"],
            "receiver_window_index": int(receiver_payload["window_index"]),
            "receiver_t_cut": float(receiver_payload["t_cut"]),
            "donor_shot_id": donor_window.shot_id,
            "donor_window_index": donor_window.window_index,
            "donor_t_cut": donor_window.t_cut,
        }
        return shuffled

    def _apply_shuffled_goal(
        self,
        *,
        receiver_payload: Mapping[str, Any],
        donor_window: _GoalDonor,
    ) -> dict[str, Any]:
        """
        Replace enabled goal windows only, preserving receiver history and future-control targets.
        Resolve availability again on the substituted example; a missing or incompatible donor must
        not silently produce an invalid model condition.
        """
        receiver_example = receiver_payload["inverse_example"]
        receiver_goals = dict(receiver_example.slots["goal"])
        for binding_id in self._enabled_goal_binding_ids:
            if binding_id not in receiver_goals or binding_id not in donor_window.goals:
                raise RuntimeError(f"Missing enabled shuffled-goal binding {binding_id!r}.")
            receiver_goals[binding_id] = self._shuffled_goal_window(
                receiver=receiver_goals[binding_id],
                donor=donor_window.goals[binding_id],
                receiver_payload=receiver_payload,
                donor_window=donor_window,
            )

        slots = dict(receiver_example.slots)
        slots["goal"] = receiver_goals
        shuffled_example = InverseControlExample(
            shot_id=receiver_example.shot_id,
            t_cut=receiver_example.t_cut,
            task_id=receiver_example.task_id,
            task_revision=receiver_example.task_revision,
            contract_hash=receiver_example.contract_hash,
            slots=slots,
        )
        # Re-resolve masks after replacing goals; donor conditions must satisfy the receiver policy.
        resolution = resolve_policy(
            contract=self.contract,
            example=shuffled_example,
            policy_name=self.policy_name,
            mode=self.mode,
        )
        if not resolution.accepted:
            raise RuntimeError(
                "A receiver and donor that were accepted independently produced a rejected shuffled view; "
                f"missing={resolution.missing_required_bindings!r}."
            )
        result = dict(receiver_payload)
        result["inverse_example"] = shuffled_example
        result["inverse_policy"] = resolution
        result["inverse_goal_variant"] = {
            "variant": self.goal_variant.to_dict(),
            "receiver": {
                "shot_id": receiver_payload["shot_id"],
                "window_index": int(receiver_payload["window_index"]),
                "t_cut": float(receiver_payload["t_cut"]),
            },
            "donor": {
                "shot_id": donor_window.shot_id,
                "window_index": donor_window.window_index,
                "t_cut": donor_window.t_cut,
            },
        }
        return result

    def _emit(self, payload: dict[str, Any]) -> Any | None:
        return self.custom_transform(payload) if self.custom_transform is not None else payload

    def _process_shot(
        self,
        shot_idx: int,
        *,
        sample: Mapping[Any, Any] | None = None,
    ) -> Generator[Any, None, None]:
        """
        Enumerate receiver semantic payloads selected by the fixed cohort policy, apply a
        deterministic goal donor if requested, resolve the runtime policy, and emit the accepted
        (example, masks) payload or its downstream transformed representation.
        """
        if sample is None:
            sample = self.base[shot_idx]
        receiver_iterator = self._semantic_payloads_for_shot(
            shot_idx,
            sample=sample,
            mode=self.mode,
        )
        if self.goal_variant.kind == "real":
            for payload in receiver_iterator:
                payload["inverse_goal_variant"] = {
                    "variant": self.goal_variant.to_dict(),
                    "receiver": {
                        "shot_id": payload["shot_id"],
                        "window_index": int(payload["window_index"]),
                        "t_cut": float(payload["t_cut"]),
                    },
                    "donor": None,
                }
                result = self._emit(payload)
                if result is not None:
                    yield result
            return

        first_payload = next(receiver_iterator, None)
        if first_payload is None:
            return
        # Choose donors once per receiver shot, independently of the streaming window order.
        donor_shot_idx, donors = self._find_goal_donors(shot_idx)
        offset = self._donor_offset(
            receiver_shot_idx=shot_idx,
            donor_shot_idx=donor_shot_idx,
            donor_count=len(donors),
        )
        for ordinal, payload in enumerate(chain((first_payload,), receiver_iterator)):
            shuffled_payload = self._apply_shuffled_goal(
                receiver_payload=payload,
                donor_window=donors[(ordinal + offset) % len(donors)],
            )
            result = self._emit(shuffled_payload)
            if result is not None:
                yield result


__all__ = ["InverseControlIterableDataset", "candidate_cut_times"]
