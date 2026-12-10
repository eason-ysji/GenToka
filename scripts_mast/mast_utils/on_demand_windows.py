"""Index valid window identities, then materialize DCT samples only on demand.

The index contains integer window keys (not native windows, chunks, or
embeddings). At most one shot generator and the current minibatch are live
per worker. Window-level shuffling matches the cached training path; each
minibatch is materialized in shot order and then restored to its sampled
order. Distributed indexing and sampling never duplicate examples.
"""
from __future__ import annotations

import bisect
import copy
import logging
from itertools import groupby
import os
import random
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, Sampler

from mmt.data.val_window_selection import select_stratified_per_shot_windows
from mmt.utils.distributed import get_rank, get_world_size, is_distributed
from mmt.utils.seed import make_worker_seed_fn

logger = logging.getLogger("mmt.OnDemandWindows")


def _shot_windows(stream: Any, shot_index: int):
    # TokaMark and Task5 legacy use _iterate_shots; v2 exposes an equivalent
    # shot-level method (independent of PyTorch's worker sharding).
    yield from stream._iterate_shots(start=shot_index, end=shot_index + 1)


def _shot_id(stream: Any, shot_index: int) -> int:
    return int(stream.get_shot_id(shot_index))


def _expected_task6_keys(stream: Any, metadata: dict, split: str):
    """Read the already validated protocol's dense grid/selected train keys."""
    shot_ids = {_shot_id(stream, i) for i in range(len(stream.base))}
    # Load the published window grid as the expected identity authority, not as cached data payloads.
    grid = np.load(metadata["window_grid_path"], allow_pickle=False)
    rows = {
        int(row["shot_id"]): row
        for row in grid
        if int(row["split"]) == {"train": 0, "val": 1, "test": 2}[split]
        and int(row["shot_id"]) in shot_ids
    }
    if set(rows) != shot_ids:
        raise ValueError("Task6 frozen grid does not cover the runtime shots.")
    selected = metadata.get("train_window_selection")
    selected_keys: dict[int, list[int]] = {}
    if split == "train" and selected is not None:
        for row in np.load(selected["path"], allow_pickle=False):
            sid = int(row["shot_id"])
            if sid in shot_ids:
                selected_keys.setdefault(sid, []).append(int(row["window_index"]))
    return rows, selected_keys if split == "train" and selected is not None else None


class OnDemandWindowDataset(Dataset):
    """
    Map valid identities to fresh source windows; no prebuilt payload cache.

    The stream owns the validity/selection transforms. The tail starts at
    embedding and finishes token assembly. Group offsets convert a global
    Dataset index into a shot index and source window key, which need not be
    consecutive after validity filtering.

    Index representation
    --------------------
    groups stores (base shot index, physical shot ID, int64 window keys); offsets
    contains prefix counts of the groups, of length len(groups)+1. A Dataset
    index is therefore neither a shot ID nor the source window_index. Keys can
    have gaps after validity/stride filtering. The table stores no coefficients.

    The constructor scans the pre-embedding stream and checks the published
    Task 6 time grid when supplied (t_cut and cadence are in seconds). Each DDP
    rank scans disjoint shots, then shares only the compact group metadata.
    Selection/capping occurs before offsets are built. PyTorch workers consume
    the same index table but open their own iterator; the transform tail only
    materializes the sampled windows. Its optional dtype matches cache-backed
    embedding precision.
    """

    def __init__(
        self,
        stream: Any,
        tail: Any,
        *,
        split: str,
        selection: dict | None,
        max_windows: int | None,
        disruption_metadata: dict | None = None,
        seed: int = 0,
        dtype: str | None = None,
    ):
        self.stream = stream
        self.tail = tail
        self.dtype = np.dtype(dtype) if dtype else None
        self._iterator = None
        self._current_shot = None
        self._last_key = -1
        rank, world = get_rank(), get_world_size()
        expected = (
            _expected_task6_keys(stream, disruption_metadata, split)
            if disruption_metadata is not None else None
        )
        local = []
        # Each shot's validity is inspected once globally. We do not encode
        # any DCT coefficients during this metadata scan.
        logger.info("Indexing %s window identities (rank=%d/%d)", split, rank, world)
        # Distribute identity-index construction by shot so each rank scans only its own source partition.
        for shot_index in range(rank, len(stream.base), world):
            sid = _shot_id(stream, shot_index)
            keys = []
            for window in _shot_windows(stream, shot_index):
                if int(window["shot_id"]) != sid:
                    raise ValueError("A shot stream emitted a foreign shot ID.")
                key = int(window["window_index"])
                if keys and key <= keys[-1]:
                    raise ValueError("Window indices are not strictly increasing within a shot.")
                if expected is not None:
                    row = expected[0][sid]
                    # Reconstruct the declared physical cut time from the source key,
                    # not its position among retained windows (which may be sparse).
                    t = float(row["first_t_cut_s"]) + key * float(disruption_metadata["cadence_s"])
                    if not (0 <= key < int(row["window_count"])) or not np.isclose(
                        float(window["t_cut"]), t, rtol=0.0, atol=1e-9
                    ):
                        raise ValueError(f"Task6 frozen grid time/key mismatch at {(sid, key)}.")
                keys.append(key)
            if expected is not None:
                row = expected[0][sid]
                target = (list(range(int(row["window_count"]))) if expected[1] is None
                          else expected[1].get(sid, []))
                if keys != target:
                    raise ValueError(
                        f"Task6 {split} window keys differ for shot {sid}: "
                        f"observed={len(keys)}, expected={len(target)}."
                    )
            if keys:
                local.append((shot_index, sid, np.asarray(keys, dtype=np.int64)))
        # Gather compact identities rather than carrying the materialized arrays across ranks.
        if is_distributed():
            # Compact numeric key arrays, not Python objects per window.
            shards = [None] * world
            dist.all_gather_object(shards, local)
            groups = [group for shard in shards for group in shard]
        else:
            groups = local
        # All ranks start from the same deterministic base-shot order, even
        # though each rank observed a different subset of shots.
        groups.sort(key=lambda row: row[0])
        # Apply a requested subset to identities before building the map-style indexing table.
        if selection is not None:
            if selection.get("mode") != "stratified_per_shot":
                raise ValueError(f"Unsupported window selection {selection!r}.")
            # If a separate max_windows is specified, respect the smaller bound
            # while retaining the stratified-per-shot identity selection.
            budget = int(selection["budget"])
            if max_windows is not None:
                budget = min(budget, int(max_windows))
            picks = set(select_stratified_per_shot_windows(
                {sid: keys for _, sid, keys in groups},
                budget=budget, seed=int(selection["seed"]),
            ))
            groups = [(i, sid, np.asarray([k for k in keys if (sid, int(k)) in picks], dtype=np.int64))
                      for i, sid, keys in groups]
        elif max_windows is not None:
            # For bounded diagnostics, choose a deterministic shot order (as
            # for train cache construction) and retain no more than the cap.
            if split == "train":
                random.Random(seed).shuffle(groups)
            retained = []
            remaining = int(max_windows)
            for i, sid, keys in groups:
                if remaining <= 0:
                    break
                keys = keys[:remaining]
                retained.append((i, sid, keys))
                remaining -= len(keys)
            groups = retained
        # Prefix offsets give a compact mapping from global item index to shot-local window key.
        self.groups = [(i, sid, keys) for i, sid, keys in groups if len(keys)]
        # The sentinel endpoints let bisect locate a group in logarithmic
        # time and provide exact Dataset length as offsets[-1].
        self.offsets = [0]
        for _, _, keys in self.groups:
            self.offsets.append(self.offsets[-1] + len(keys))
        if len(self) == 0:
            raise ValueError(f"No valid {split} windows found in the selected shots.")
        # Known window indices already encode the stateful minimum-stride
        # filter from the sequential scan. Direct selected-window reads
        # still re-run the full validity masks but not that stateful filter.
        # Use a specialized indexed transform when the stream supports selective window access.
        self.indexed_transform = None
        if callable(getattr(stream, "iter_selected_windows", None)):
            from mmt.data import ComposeTransforms, SelectValidWindowsTransform
            transforms = []
            for transform in stream.custom_transform.transforms:
                if isinstance(transform, SelectValidWindowsTransform):
                    transform = copy.copy(transform)
                    transform.window_stride_sec = None
                    transform._last_tcut_and_widx_kept_by_shot = {}
                transforms.append(transform)
            # Other validity checks still run on each directly loaded window. The stride
            # subsequence is already encoded by the saved keys and must not be filtered
            # again in arbitrary minibatch order.
            self.indexed_transform = ComposeTransforms(transforms)
        logger.info("Indexed %s: %d valid windows from %d shots (no payload cache)",
                    split, len(self), len(self.groups))

    def __len__(self) -> int:
        return self.offsets[-1]

    def __getstate__(self):
        # Spawned workers must open their own source iterator, never inherit
        # an active generator or partially consumed shot from the parent.
        state = self.__dict__.copy()
        state.update(_iterator=None, _current_shot=None, _last_key=-1)
        return state

    def _raw_window(self, index: int):
        """
        Recover one pre-embedding window by its group offset and source key.
        An open shot iterator can continue only in increasing key order; revisiting
        a key or changing shots starts a fresh iterator. The method rejects both
        out-of-range Dataset indices and a source that fails to reproduce a key.
        """
        if not 0 <= index < len(self):
            raise IndexError(index)
        # Find the shot containing this index by binary search over the cumulative window counts.
        group = bisect.bisect_right(self.offsets, index) - 1
        shot_index, sid, keys = self.groups[group]
        key = int(keys[index - self.offsets[group]])
        # Sequential access per shot avoids rereading Zarr and keeps DCT
        # context-chunk memoization limited to the current shot.
        # Reuse an open iterator only when access can continue forward within the same shot.
        if shot_index != self._current_shot or key <= self._last_key or self._iterator is None:
            if self._iterator is not None:
                self._iterator.close()
            # Reset the source iterator when requests move backward or change shot;
            # no stale generator state can determine a different raw window.
            self._iterator = _shot_windows(self.stream, shot_index)
            self._current_shot = shot_index
            self._last_key = -1
        for window in self._iterator:
            actual_key = int(window["window_index"])
            self._last_key = actual_key
            if actual_key == key:
                return window
            if actual_key > key:
                break
        raise RuntimeError(f"Indexed window {(sid, key)} no longer exists in source data.")

    def _materialize(self, window):
        """
        Run the embedding/token/finalization tail on a valid source window.
        The returned dict follows the same model/collate contract as cached data;
        when requested, cast floating embeddings to the configured NumPy dtype.
        """
        result = self.tail(window)
        if result is None:
            raise RuntimeError("Indexed window failed materialization.")
        # Convert the materialized payload to the same configured precision used by cache-backed windows.
        if self.dtype is not None:
            from mmt.data.datasets import _cast_window_embeddings_inplace
            _cast_window_embeddings_inplace(result, dtype=self.dtype)
        return result

    def __getitem__(self, index: int):
        return self._materialize(self._raw_window(index))

    def iter_output_emb_range(self, start: int, stop: int):
        """Fit output statistics without embedding the context chunks."""
        # Use a private copy of the embedding transform so statistics scans cannot alter loader state.
        embed = copy.copy(self.tail.transforms[0])
        embed._cache = {}
        embed._last_shot_id = None
        # Statistics fitting only consumes embedded outputs; context encoding
        # would spend time and memory without affecting those fitted values.
        embed.skip_context_dct = True
        embed.keep_native_chunks = False
        for idx in range(start, stop):
            output = embed(self._raw_window(idx)).get("embedded_output") or {}
            if self.dtype is not None:
                output = {sid: np.asarray(arr, dtype=self.dtype) for sid, arr in output.items()}
            yield output

    def __getitems__(self, indices: list[int]) -> list[Any]:
        # Group reads for the same shot within this minibatch while preserving
        # the exact random training order consumed by collate/model.
        """
        Batch-index fast path used by PyTorch DataLoader.

        Sort indices by Dataset position internally and group by shot to reduce
        source reads. If selective access is supported, request exactly the
        known keys with the stateless indexed validity transform. Repeated indices
        are materialized once per shot/key and scattered to their original batch
        positions. Verify identity/coverage and restore the original transform
        even after an exception. The returned list preserves the sampler's order.
        """
        positions = sorted(range(len(indices)), key=indices.__getitem__)
        result = [None] * len(indices)
        if self.indexed_transform is None:
            for position in positions:
                result[position] = self[int(indices[position])]
            return result
        if self._iterator is not None:
            self._iterator.close()
            self._iterator = None
            self._current_shot = None
            self._last_key = -1
        # Temporarily install the indexed transform and restore the original even if materialization fails.
        old_transform = self.stream.custom_transform
        self.stream.custom_transform = self.indexed_transform
        try:
            for group, members in groupby(
                positions, key=lambda p: bisect.bisect_right(self.offsets, indices[p]) - 1
            ):
                shot_index, sid, keys = self.groups[group]
                # Map source window keys to every minibatch position requesting them;
                # selected-window streams emit each key at most once.
                requested = {}
                for position in members:
                    key = int(keys[indices[position] - self.offsets[group]])
                    # Keep every requested position even when a caller repeats a key.
                    requested.setdefault(key, []).append(position)
                observed = set()
                for window in self.stream.iter_selected_windows(shot_index, sorted(requested)):
                    key = int(window["window_index"])
                    if int(window["shot_id"]) != sid or key not in requested or key in observed:
                        raise RuntimeError("Direct window materialization disagrees with the index.")
                    observed.add(key)
                    materialized = self._materialize(window)
                    for position in requested[key]:
                        result[position] = materialized
                if observed != set(requested):
                    raise RuntimeError(f"Indexed windows disappeared for shot {sid}: "
                                       f"{sorted(set(requested) - observed)[:10]}")
        finally:
            self.stream.custom_transform = old_transform
        return result


class WindowSampler(Sampler[int]):
    """
    Shuffle individual windows, then partition a global ordering without padding.

    All ranks construct the same permutation of Dataset indices using
    seed+epoch; rank-local bounds select disjoint slices. exact=True partitions
    all n examples for evaluation, possibly with unequal counts. Otherwise
    each rank receives floor(n/world) examples and the remainder is discarded
    to align synchronized train/validation updates.
    """

    def __init__(self, dataset: OnDemandWindowDataset, *, shuffle: bool, seed: int, exact: bool):
        self.dataset = dataset
        self.shuffle = shuffle
        self.seed = int(seed)
        self.epoch = 0
        self.rank, self.world = get_rank(), get_world_size()
        n = len(dataset)
        # Evaluation covers all indices without padding. Training instead
        # uses equal-length rank partitions for synchronized collectives.
        if exact:
            self.start = (n * self.rank) // self.world
            self.stop = (n * (self.rank + 1)) // self.world
        else:
            # Training and validation loss execute synchronized collectives.
            # Every rank consumes the same number of samples, dropping at
            # most world_size-1 windows rather than duplicating examples.
            per_rank = n // self.world
            self.start = self.rank * per_rank
            self.stop = self.start + per_rank

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return self.stop - self.start

    def __iter__(self):
        if not self.shuffle:
            yield from range(self.start, self.stop)
            return
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        # Contiguous rank slices of the same global permutation; no repeated
        # examples or independent rank RNG's that overlap shards.
        order = torch.randperm(len(self.dataset), generator=generator)
        for index in order[self.start:self.stop].numpy():
            yield int(index)


def make_on_demand_loader(dataset: OnDemandWindowDataset, *, collate_fn: Any,
                          batch_size: int, num_workers: int, shuffle: bool,
                          drop_last: bool, seed: int, exact: bool):
    """
    Wrap the map-style window dataset with rank-aware window sampling.
    Worker processes persist when num_workers>0; prefetch count is bounded
    by GENTOKA_LOADER_PREFETCH_FACTOR (default one). Non-exact empty shards
    are rejected before constructing a loader, and a drop_last batch is
    reduced when the shard is shorter than requested. The loader advertises
    a known length despite deferred materialization.
    """
    sampler = WindowSampler(dataset, shuffle=shuffle, seed=seed, exact=exact)
    # Validation shards may be smaller than the nominal global train batch.
    if not exact and len(sampler) == 0:
        raise ValueError("Not enough windows for all distributed ranks.")
    if drop_last and len(sampler) < batch_size:
        batch_size = len(sampler)
    kwargs = {}
    if num_workers > 0:
        kwargs.update(persistent_workers=True,
                      prefetch_factor=max(1, int(os.environ.get("GENTOKA_LOADER_PREFETCH_FACTOR", "1"))))
    # Seed the loader generator independently of the rank sampler's epoch permutation.
    generator = torch.Generator().manual_seed(int(seed))
    loader = DataLoader(dataset, sampler=sampler, collate_fn=collate_fn,
                        batch_size=batch_size, drop_last=drop_last, num_workers=num_workers,
                        pin_memory=torch.cuda.is_available(), worker_init_fn=make_worker_seed_fn(),
                        generator=generator, **kwargs)
    loader.is_streaming = False  # exact length available; payloads still lazy
    return loader
