"""Atomic, lossless trace export from uneven distributed evaluation shards."""
from __future__ import annotations

import json
import os
from pathlib import Path
import uuid

import numpy as np
import torch.distributed as dist

from mmt.utils.distributed import get_rank, get_world_size, is_distributed, is_rank0


def _atomic_npz(path, **arrays):
    # Write to a unique same-directory temporary file so rename publishes a complete archive.
    """
    Write named ndarray fields to a temporary archive on the same filesystem,
    then atomically publish the final path. Clean up any temporary file on
    success or failure; no compressed or lossy format conversion occurs.
    """
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("wb") as stream:
            np.savez(stream, **arrays)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_traces(collected, directory: Path, *, n_max: int, shot_ids=None):
    """
    Persist rank shards, then merge on rank zero without GPU tensor gather.

    Unique per-invocation shard directories prevent stale rank files being
    included. All ranks, including empty ranks, enter both collectives.
    Only metadata/errors cross the process group. Large arrays stay on disk.

    Input collected maps shot_id -> output signal -> tuples of
    (window_index, true_native_array, pred_native_array). Each shard NPZ
    stores int64 window_index [N] and stacked true/pred arrays [N, ...].
    The rank-zero merge sorts by the stable shot/signal and window key,
    deduplicates padded distributed rows, and rejects disagreements in truth
    for duplicate identities. Explicit shot_ids override the lowest-n_max
    selection. The final manifest records output files, counts and source
    ranks; individual archives retain the native array shape.
    """
    token = [uuid.uuid4().hex if is_rank0() else None]
    if is_distributed():
        dist.broadcast_object_list(token, src=0)
    shards = directory / "shards" / token[0]
    report = {"rank": get_rank(), "files": [], "error": None}
    try:
        # Each rank materializes its own arrays locally; collective communication carries file locations only.
        shards.mkdir(parents=True, exist_ok=True)
        for sid, outputs in sorted(collected.items()):
            for signal, rows in sorted(outputs.items()):
                if not rows:
                    continue
                rows.sort(key=lambda row: row[0])
                path = shards / f"{sid}__{signal}.rank{get_rank()}.npz"
                _atomic_npz(path, window_index=np.array([r[0] for r in rows], dtype=np.int64),
                            true=np.stack([r[1] for r in rows]), pred=np.stack([r[2] for r in rows]))
                report["files"].append({"shot_id": sid, "signal": signal,
                                        "path": str(path.relative_to(directory)), "rows": len(rows)})
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    reports = [report]
    # All ranks report their success or error before the coordinator attempts a merge.
    if is_distributed():
        reports = [None] * get_world_size()
        dist.all_gather_object(reports, report)
    status = [None]
    if is_rank0():
        try:
            errors = [r for r in reports if r["error"]]
            if errors:
                raise RuntimeError(f"Trace shard write failed: {errors}")
            files = [dict(f, rank=r["rank"]) for r in reports for f in r["files"]]
            selected = (set(int(s) for s in shot_ids) if shot_ids is not None else
                        set(sorted({f["shot_id"] for f in files})[:n_max]))
            # Combine windows for each selected shot/signal across all rank shards.
            merged = []
            for sid, signal in sorted({(f["shot_id"], f["signal"]) for f in files if f["shot_id"] in selected}):
                sources = [f for f in files if (f["shot_id"], f["signal"]) == (sid, signal)]
                arrays = []
                for source in sources:
                    with np.load(directory / source["path"], allow_pickle=False) as z:
                        arrays.append({key: z[key] for key in ("true", "pred", "window_index")})
                # Concatenate windows only on the leading axis; the component/time
                # geometry is preserved and must match across all contributing ranks.
                joined = {key: np.concatenate([a[key] for a in arrays]) for key in arrays[0]}
                order = np.argsort(joined["window_index"], kind="stable")
                joined = {key: value[order] for key, value in joined.items()}
                unique = np.r_[True, np.diff(joined["window_index"]) != 0]
                # DistributedSampler may pad its tail. Keep the first rank's
                # prediction, but never silently merge conflicting targets.
                for i in np.flatnonzero(~unique):
                    if not np.array_equal(joined["true"][i], joined["true"][i - 1]):
                        raise ValueError(f"Conflicting truth for {sid}/{signal}/{joined['window_index'][i]}")
                target = directory / f"{sid}__{signal}.npz"
                _atomic_npz(target, **{key: value[unique] for key, value in joined.items()})
                merged.append({"shot_id": sid, "signal": signal, "file": target.name,
                               "rows": int(unique.sum()), "duplicate_rows": int((~unique).sum()),
                               "source_ranks": [s["rank"] for s in sources]})
            manifest = {"schema_version": 1, "world_size": get_world_size(),
                        "invocation": token[0], "ranks": reports, "merged": merged}
            # Publish the manifest only after all merged arrays have been successfully written.
            temp = directory / f".manifest.{token[0]}.tmp"
            temp.write_text(json.dumps(manifest, indent=2) + "\n")
            os.replace(temp, directory / "manifest.json")
        except Exception as exc:
            status[0] = f"{type(exc).__name__}: {exc}"
    # Propagate rank-zero merge errors so every rank exits consistently.
    if is_distributed():
        dist.broadcast_object_list(status, src=0)
    if status[0] is not None:
        raise RuntimeError(f"Trace export failed: {status[0]}")
