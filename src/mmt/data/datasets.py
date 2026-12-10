"""
mmt.data.datasets

RAM-backed dataset and helpers for cached *window-level* MMT data.

This module provides:

- WindowCachedDataset:
    A simple torch.utils.data.Dataset storing pre-tokenized **windows** in memory, ready to be fed directly to
    MMTCollate.

- materialize_tokenized_split_to_ram():
    A helper that runs the full model-specific transform chain once per window on top of a *shot-level* dataset adapter
    and returns a WindowCachedDataset.

Internally it also defines FlattenedStreamingDataset and a trivial collate function used only during the parallel
caching step.

The goal is to keep a clean separation between:

- shot-level datasets (shot -> iterable of windows), and
- cached, window-level datasets (index -> single window dict),

while keeping a symmetric, user-friendly API in the train scripts.

Notes on shuffling
------------------
- WindowCachedDataset is a map-style Dataset. When used with a standard DataLoader, shuffling is applied at the
  *window* level.
- During caching/materialization itself, we can optionally shuffle *shots* (the order of indices into the shot-level
  dataset adapter) to avoid bias when using max_windows caps.

Dtype / memory
--------------
We accept only:
  - None
  - "float16"
  - "float32"

The base-cache dtype cast is applied to token/DCT output embeddings. Context-native and output-native sidecars use
their own declared cache dtypes; tensors are promoted to float32 before model normalization/noising.

Storage and loading paths
-------------------------
The public window-cache interface has three phases:
1. ensure_persistent_split_cache_on_disk consumes the transformed window
   stream and publishes the indexed SQLite base. If a fixed stratified
   validation subset is requested, its rows may instead be copied from
   a separately keyed full validation parent.
2. When requested, independently keyed native sidecars are materialized
   against that immutable base. Alignment is by physical (shot_id,
   window_index), not source iteration order, since base rows may have
   been shuffled during publication.
3. load_persistent_split_cache resolves the completed cache and selects
   the configured lazy or preloaded Dataset view. initialize_mmt_dataloader
   sees ordinary window indexing and MMTCollate assembles the final batch.

An embedding row contains ragged vectors emb_chunks, aligned pos/id/mod/role
arrays of length L, a sid-keyed output_emb mapping, and shot/window identity.
A context-native sidecar stores a token-aligned native_chunks list; an
output-native sidecar stores standardized, flattened output vectors keyed
by sid. Sidecar readers validate the stored key against the base row
before merging. Legacy/native cache variants are storage utilities; their
presence does not change the DCT-only contract of the release denoiser.

Cache key, metadata and validation
----------------------------------
A split is complete only when the resolved base and all required sidecars
exist and satisfy their metadata contracts. Temporary SQLite writers
publish finalized databases and metadata; readers open SQLite read-only
and recreate connections in worker processes. Output-native validation
can attest publication or scan physical key alignment, with a persisted
signature to avoid repeated scans across processes. For a frozen window
roster the key authority is checked before a cache hit is accepted.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from typing import Any, Iterable, Mapping, Optional
from pathlib import Path
from datetime import datetime, timezone
import ctypes
import fcntl
import gc
import hashlib
import json
import logging
import multiprocessing as mp
import os
import pickle
import random
import sqlite3
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import psutil
import torch

from mmt.constants import PAD_ID, PAD_MOD, PAD_POS, PAD_ROLE

from torch.utils.data import DataLoader, Dataset, IterableDataset


# ----------------------------------------------------------------------------------------------------------------------

logger = logging.getLogger("mmt.Cache")

# We print the number of total preprocessed windows every _LOG_INTERVAL windows.
_LOG_INTERVAL = 50000
_PERSISTENT_CACHE_FORMAT_VERSION = 1
_INDEXED_CACHE_FORMAT_VERSION = 1
_INDEXED_NATIVE_SIDECAR_FORMAT_VERSION = 1
_INDEXED_OUTPUT_NATIVE_SIDECAR_FORMAT_VERSION = 1
_OUTPUT_NATIVE_VALIDATION_STAMP_VERSION = 1
_OUTPUT_NATIVE_VALIDATED_SIGNATURES: set[str] = set()


def _output_native_validation_stamp_path(data_path: Path) -> Path:
    return data_path.with_name(f"{data_path.name}.validated.json")


def _output_native_validation_lock_path(data_path: Path) -> Path:
    return data_path.with_name(f"{data_path.name}.validation.lock")


def _output_native_validation_signature(
    *,
    data_path: Path,
    meta_path: Path,
    n_windows: int,
    resolved_base_key: str,
    contract_hash: str,
    window_key_hash: str,
) -> dict[str, Any]:
    """Fingerprint the exact immutable sidecar and validation expectations."""

    # File identity includes both on-disk generation metadata and the semantic output/window contracts.
    data_stat = data_path.stat()
    meta_stat = meta_path.stat()
    return {
        "validation_stamp_version": _OUTPUT_NATIVE_VALIDATION_STAMP_VERSION,
        "data_path": str(data_path.resolve()),
        "data_size": int(data_stat.st_size),
        "data_mtime_ns": int(data_stat.st_mtime_ns),
        "meta_size": int(meta_stat.st_size),
        "meta_mtime_ns": int(meta_stat.st_mtime_ns),
        "n_windows": int(n_windows),
        "resolved_base_key": str(resolved_base_key),
        "contract_hash": str(contract_hash),
        "window_key_hash": str(window_key_hash),
    }


def _output_native_validation_signature_key(signature: Mapping[str, Any]) -> str:
    return json.dumps(dict(signature), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _output_native_validation_stamp_matches(data_path: Path, signature: Mapping[str, Any]) -> bool:
    stamp_path = _output_native_validation_stamp_path(data_path)
    try:
        with stamp_path.open("r", encoding="utf-8") as f:
            stored = json.load(f)
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return False
    return stored == dict(signature)


def _output_native_atomic_publication_is_attested(
    *,
    data_path: Path,
    meta_path: Path,
    meta: Mapping[str, Any],
) -> bool:
    """Recognize a sidecar that is unchanged since the writer's atomic publication.

    Legacy sidecars predate validation stamps, but their writer closed the SQLite
    database, recorded its exact byte size, wrote metadata, and only then atomically
    renamed both files.  The metadata mtime must therefore be slightly newer than
    the data mtime.  Any later SQLite mutation invalidates this attestation and falls
    back to the full row/key scan.
    """

    try:
        data_stat = data_path.stat()
        meta_stat = meta_path.stat()
        declared_size = int(meta.get("sqlite_bytes", -1))
        created_at = str(meta.get("created_at_utc") or "").strip()
    except (OSError, TypeError, ValueError):
        return False
    if not created_at or declared_size != int(data_stat.st_size):
        return False
    if int(data_stat.st_mtime_ns) > int(meta_stat.st_mtime_ns):
        return False
    # Both atomic publications happen back-to-back.  A large gap indicates copied
    # or independently rewritten metadata and must not inherit publisher trust.
    return int(meta_stat.st_mtime_ns) - int(data_stat.st_mtime_ns) <= 300 * 1_000_000_000


def _write_output_native_validation_stamp(data_path: Path, signature: Mapping[str, Any]) -> None:
    """Publish an exact validation stamp atomically beside the immutable SQLite file."""

    stamp_path = _output_native_validation_stamp_path(data_path)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{stamp_path.name}.", suffix=".tmp", dir=str(stamp_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(dict(signature), f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, stamp_path)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        tmp_path.unlink(missing_ok=True)
        raise


def _strictly_validate_output_native_sidecar_rows(
    *,
    data_path: Path,
    n_windows: int,
    expected_window_key_hash: str,
    prefix: str,
) -> None:
    """Scan row indices and keys once without making a separate COUNT(*) payload pass."""

    logger.info(
        "%sStrict output-native row/key validation started: %s (%d rows; one-time scan)",
        prefix,
        data_path.name,
        int(n_windows),
    )
    # Scan keys in storage order to verify alignment without loading the larger coefficient payloads.
    digest = hashlib.sha256()
    count = 0
    min_idx = -1
    max_idx = -1
    t0 = time.perf_counter()
    conn = sqlite3.connect(f"file:{data_path}?mode=ro", uri=True)
    try:
        for idx, shot_id, window_index in conn.execute(
            "SELECT idx, shot_id, window_index FROM output_windows ORDER BY idx"
        ):
            idx_i = int(idx)
            if count == 0:
                min_idx = idx_i
            max_idx = idx_i
            digest.update(f"{int(shot_id)}:{int(window_index)}\n".encode("ascii"))
            count += 1
            if count % 100000 == 0:
                elapsed = max(time.perf_counter() - t0, 1e-9)
                logger.info(
                    "%sStrict output-native validation: %d/%d rows (%.1f rows/s)",
                    prefix,
                    count,
                    int(n_windows),
                    count / elapsed,
                )
    finally:
        conn.close()

    if count != int(n_windows) or min_idx != 0 or max_idx != int(n_windows) - 1:
        raise ValueError(
            f"row index coverage is count={count}, range={min_idx}..{max_idx}, "
            f"expected=0..{int(n_windows)-1}."
        )
    sidecar_key_hash = digest.hexdigest()
    if sidecar_key_hash != str(expected_window_key_hash):
        raise ValueError(
            f"window_key_hash={sidecar_key_hash!r}, expected={expected_window_key_hash!r}."
        )
    elapsed = max(time.perf_counter() - t0, 1e-9)
    logger.info(
        "%sStrict output-native row/key validation complete: %d rows in %.1fs",
        prefix,
        count,
        elapsed,
    )


def _ensure_output_native_sidecar_validated_once(
    *,
    data_path: Path,
    signature: Mapping[str, Any],
    prefix: str,
    publisher_attested: bool = False,
) -> str:
    """Serialize the expensive validation across processes and persist its exact result."""

    # Use process-local and persistent validation stamps before starting a full scan.
    signature_key = _output_native_validation_signature_key(signature)
    if signature_key in _OUTPUT_NATIVE_VALIDATED_SIGNATURES:
        return signature_key
    if _output_native_validation_stamp_matches(data_path, signature):
        _OUTPUT_NATIVE_VALIDATED_SIGNATURES.add(signature_key)
        return signature_key

    # Only one process validates a previously unseen sidecar generation while other readers wait.
    lock_path = _output_native_validation_lock_path(data_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_file:
        logger.info("%sWaiting for exclusive output-native validation lock: %s", prefix, lock_path.name)
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            if not _output_native_validation_stamp_matches(data_path, signature):
                if publisher_attested:
                    logger.info(
                        "%sBootstrapping validation stamp from unchanged atomic publisher metadata: %s",
                        prefix,
                        data_path.name,
                    )
                else:
                    _strictly_validate_output_native_sidecar_rows(
                        data_path=data_path,
                        n_windows=int(signature["n_windows"]),
                        expected_window_key_hash=str(signature["window_key_hash"]),
                        prefix=prefix,
                    )
                _write_output_native_validation_stamp(data_path, signature)
                logger.info(
                    "%sPublished output-native validation stamp: %s",
                    prefix,
                    _output_native_validation_stamp_path(data_path).name,
                )
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    _OUTPUT_NATIVE_VALIDATED_SIGNATURES.add(signature_key)
    return signature_key


def _stable_mapping_hash(value: Mapping[str, Any]) -> str:
    """Hash a JSON-compatible mapping using the cache-key canonicalization rules."""

    blob = json.dumps(dict(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _validated_output_native_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize an output-native sidecar contract."""

    # Recompute the contract digest over the body rather than trusting the declared hash.
    normalized = dict(contract)
    declared_hash = str(normalized.pop("hash", "") or "").strip()
    actual_hash = _stable_mapping_hash(normalized)
    if declared_hash != actual_hash:
        raise ValueError(
            f"output_native_contract hash mismatch: declared={declared_hash!r}, computed={actual_hash!r}."
        )
    if int(normalized.get("version", -1)) != 2:
        raise ValueError(f"Unsupported output_native_contract version={normalized.get('version')!r}.")
    if str(normalized.get("value_space")) != "mast_standardized_native":
        raise ValueError(f"Unsupported output native value_space={normalized.get('value_space')!r}.")
    if str(normalized.get("dtype")) not in {"float16", "float32"}:
        raise ValueError(
            f"Output-native sidecar dtype must be float16 or float32, got {normalized.get('dtype')!r}."
        )
    producer_files = normalized.get("producer_files")
    if not isinstance(producer_files, Mapping) or not producer_files:
        raise ValueError("output_native_contract.producer_files must be a non-empty mapping.")
    for name, digest in producer_files.items():
        if not str(name).strip() or not str(digest or "").strip():
            raise ValueError(f"Invalid output-native producer fingerprint: {name!r}={digest!r}.")

    signals = normalized.get("signals")
    if not isinstance(signals, list) or not signals:
        raise ValueError("output_native_contract.signals must be a non-empty list.")
    seen_sids: set[int] = set()
    normalized_signals: list[dict[str, Any]] = []
    for raw in signals:
        if not isinstance(raw, Mapping):
            raise TypeError(f"output_native_contract signal entry must be a mapping, got {type(raw)!r}.")
        item = dict(raw)
        sid = int(item["sid"])
        if sid in seen_sids:
            raise ValueError(f"Duplicate output-native SID in contract: {sid}.")
        seen_sids.add(sid)
        shape = tuple(int(v) for v in item.get("native_shape") or ())
        dim = int(item.get("native_dim", 0))
        if not shape or any(v <= 0 for v in shape) or int(np.prod(shape)) != dim:
            raise ValueError(f"Invalid output-native contract for sid={sid}: shape={shape}, dim={dim}.")
        item["sid"] = sid
        item["native_shape"] = list(shape)
        item["native_dim"] = dim
        normalized_signals.append(item)
    normalized["signals"] = normalized_signals
    normalized["hash"] = declared_hash
    return normalized


# ======================================================================================================================
# Small RAM helper
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def get_ram_gb() -> float:
    """Return the current RAM usage of this process in GiB."""
    return psutil.Process(os.getpid()).memory_info().rss / (1024**3)


def _release_process_memory() -> None:
    """Best-effort return of freed numpy/Python allocations to the OS."""

    gc.collect()
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except (OSError, AttributeError):
        pass


# ======================================================================================================================
# Persistent cache helpers
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def _normalize_persistent_cache_cfg(cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize optional persistent-cache settings."""

    if not cfg:
        return {"enable": False}

    enable = bool(cfg.get("enable", False))
    if not enable:
        return {"enable": False}

    key = str(cfg.get("key") or "").strip()
    if not key:
        raise ValueError("Persistent cache is enabled but no cache `key` was provided.")

    cache_dir_raw = cfg.get("cache_dir")
    if cache_dir_raw is None:
        raise ValueError("Persistent cache is enabled but no `cache_dir` was provided.")

    write_mode = str(cfg.get("write", "async")).strip().lower()
    if write_mode in {"false", "none", "off", "no", "0"}:
        write_mode = "none"
    if write_mode not in {"none", "sync", "async"}:
        raise ValueError("Persistent cache `write` must be one of: none, sync, async.")

    nice = int(cfg.get("nice", 10))

    out: dict[str, Any] = {
        "enable": True,
        "key": key,
        "cache_dir": Path(str(cache_dir_raw)).expanduser().resolve(),
        "read": bool(cfg.get("read", True)),
        "write": write_mode,
        "metadata": dict(cfg.get("metadata") or {}),
        "nice": nice,
        "keep_native_chunks": bool(cfg.get("keep_native_chunks", False)),
        "lazy_native_chunks": bool(cfg.get("lazy_native_chunks", False)),
    }
    # The output-native sidecar has its own target-space contract separate from the reusable DCT cache.
    if bool(cfg.get("output_native_sidecar", False)):
        contract = cfg.get("output_native_contract")
        if not isinstance(contract, Mapping):
            raise ValueError("output_native_sidecar=True requires an output_native_contract mapping.")
        contract_dict = _validated_output_native_contract(contract)
        out["output_native_sidecar"] = True
        out["output_native_contract"] = contract_dict
    legacy_lookup_keys = cfg.get("legacy_lookup_keys")
    if legacy_lookup_keys:
        out["legacy_lookup_keys"] = [str(k) for k in legacy_lookup_keys]
    window_selection = cfg.get("window_selection")
    if window_selection:
        out["window_selection"] = dict(window_selection)
    window_key_authority = cfg.get("window_key_authority")
    if window_key_authority:
        if not isinstance(window_key_authority, Mapping):
            raise TypeError("window_key_authority must be a mapping.")
        out["window_key_authority"] = dict(window_key_authority)
    parent_key = cfg.get("parent_key")
    if parent_key:
        out["parent_key"] = str(parent_key)
    max_windows = cfg.get("max_windows")
    if max_windows is not None:
        out["max_windows"] = int(max_windows)
    return out


# ----------------------------------------------------------------------------------------------------------------------
def _emb_cache_files_exist(cache_dir: Path, key: str) -> bool:
    """Return True when both indexed emb sqlite payload and metadata exist."""

    return (cache_dir / f"{key}.sqlite").is_file() and (cache_dir / f"{key}.sqlite.json").is_file()


# ----------------------------------------------------------------------------------------------------------------------
def _resolve_on_disk_emb_cache_key(cfg: dict[str, Any]) -> str:
    """Resolve the emb cache key to use for reads (primary or an explicit, content-derived legacy alias)."""

    cached = cfg.get("_resolved_emb_cache_key")
    if isinstance(cached, str) and cached:
        return cached

    # Prefer the current content-derived key; explicitly documented legacy aliases are considered only if it is absent.
    primary = str(cfg["key"])
    cache_dir = Path(cfg["cache_dir"])
    if _emb_cache_files_exist(cache_dir, primary):
        cfg["_resolved_emb_cache_key"] = primary
        return primary

    # Never infer compatibility from descriptive metadata such as task/phase/split.  Those fields do not bind the
    # selected shots, window count, transforms, normalization, or inverse-task semantics; an uncapped run could
    # otherwise silently consume a tiny smoke cache.  Key-formula migrations must enumerate content-derived aliases
    # in ``legacy_lookup_keys`` instead.
    for alt in cfg.get("legacy_lookup_keys") or []:
        alt_key = str(alt)
        if alt_key == primary:
            continue
        if _emb_cache_files_exist(cache_dir, alt_key):
            logger.info(
                "Emb cache hit via legacy key alias: %s -> %s",
                primary[:16],
                alt_key[:16],
            )
            cfg["_resolved_emb_cache_key"] = alt_key
            return alt_key

    cfg["_resolved_emb_cache_key"] = primary
    return primary


# ----------------------------------------------------------------------------------------------------------------------
def _resolve_on_disk_native_sidecar_cache_key(cfg: dict[str, Any]) -> str:
    """Resolve native sidecar key; may differ from emb key when duplicates were built under spurious keys."""

    cached = cfg.get("_resolved_native_sidecar_cache_key")
    if isinstance(cached, str) and cached:
        return cached

    # Resolve context-native data relative to the DCT base generation being read.
    emb_key = _resolve_on_disk_emb_cache_key(cfg)
    cache_dir = Path(cfg["cache_dir"])
    native_data = cache_dir / f"{emb_key}.native.sqlite"
    native_meta = cache_dir / f"{emb_key}.native.sqlite.json"
    if native_data.is_file() and native_meta.is_file():
        cfg["_resolved_native_sidecar_cache_key"] = emb_key
        return emb_key

    meta = cfg.get("metadata") or {}
    emb_meta_path = cache_dir / f"{emb_key}.sqlite.json"
    try:
        with emb_meta_path.open("r", encoding="utf-8") as f:
            emb_meta = json.load(f)
        emb_n_windows = int(emb_meta.get("n_windows", -1))
    except Exception:
        emb_n_windows = -1
    candidates: list[tuple[str, str]] = []
    for meta_path in cache_dir.glob("*.native.sqlite.json"):
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                side_meta = json.load(f)
        except Exception:
            continue
        if not isinstance(side_meta, Mapping):
            continue
        # Resolve the physical cache by its filename.  ``base_key`` is validated after selection; using a declared
        # (and possibly corrupt) metadata key to construct the path would silently hide the sidecar instead.
        base_key = meta_path.name.removesuffix(".native.sqlite.json")
        if str(side_meta.get("task", "")) != str(meta.get("task", "")):
            continue
        if str(side_meta.get("phase", "")) != str(meta.get("phase", "")):
            continue
        if str(side_meta.get("split_name", "")) != str(meta.get("split_name", "")):
            continue
        if emb_n_windows >= 0 and int(side_meta.get("n_windows", -1)) != emb_n_windows:
            continue
        sel = cfg.get("window_selection")
        side_sel = side_meta.get("window_selection")
        if bool(sel) != bool(side_sel):
            continue
        if sel:
            if not isinstance(side_sel, Mapping):
                continue
            if int(side_sel.get("budget", -1)) != int(sel.get("budget", -2)):
                continue
            if int(side_sel.get("seed", -1)) != int(sel.get("seed", -2)):
                continue
        native_path = cache_dir / f"{base_key}.native.sqlite"
        if not native_path.is_file():
            continue
        candidates.append((str(side_meta.get("created_at_utc") or ""), base_key))

    if candidates:
        candidates.sort(key=lambda item: item[0])
        resolved = candidates[0][1]
        if resolved != emb_key:
            logger.info(
                "Native sidecar semantic hit: emb=%s -> native_base=%s",
                emb_key[:16],
                resolved[:16],
            )
        cfg["_resolved_native_sidecar_cache_key"] = resolved
        return resolved

    cfg["_resolved_native_sidecar_cache_key"] = emb_key
    return emb_key


# ----------------------------------------------------------------------------------------------------------------------
def _indexed_cache_key(cfg: Mapping[str, Any], *, for_write: bool = False) -> str:
    """Return the emb cache key used for path construction."""

    if for_write:
        return str(cfg["key"])
    if not isinstance(cfg, dict):
        cfg_dict = dict(cfg)
        return _resolve_on_disk_emb_cache_key(cfg_dict)
    return _resolve_on_disk_emb_cache_key(cfg)


# ----------------------------------------------------------------------------------------------------------------------
def _reset_resolved_cache_key_state(cfg: dict[str, Any]) -> None:
    """Clear memoized on-disk key resolution after mutating cfg['key']."""

    cfg.pop("_resolved_emb_cache_key", None)
    cfg.pop("_resolved_native_sidecar_cache_key", None)
    cfg.pop("_validated_output_native_sidecar", None)


# ----------------------------------------------------------------------------------------------------------------------
def _persistent_cache_paths(cfg: Mapping[str, Any]) -> tuple[Path, Path]:
    """Return data and metadata paths for a normalized persistent-cache config."""

    cache_dir = Path(cfg["cache_dir"])
    key = str(cfg["key"])
    return cache_dir / f"{key}.pkl", cache_dir / f"{key}.json"


# ----------------------------------------------------------------------------------------------------------------------
def _indexed_cache_paths(cfg: Mapping[str, Any], *, for_write: bool = False) -> tuple[Path, Path]:
    """Return indexed-cache data and metadata paths for a normalized persistent-cache config."""

    cache_dir = Path(cfg["cache_dir"])
    key = _indexed_cache_key(cfg, for_write=for_write)
    return cache_dir / f"{key}.sqlite", cache_dir / f"{key}.sqlite.json"


def _indexed_native_sidecar_paths(cfg: Mapping[str, Any], *, for_write: bool = False) -> tuple[Path, Path]:
    """Return indexed native-sidecar data and metadata paths for a base emb cache key."""

    cache_dir = Path(cfg["cache_dir"])
    if for_write:
        # Sidecars belong to the DCT base actually selected for reads (which may be an explicit legacy alias hit),
        # not to a newly computed alias that has no base sqlite beside it.
        key = _indexed_cache_key(cfg, for_write=False)
    elif isinstance(cfg, dict):
        key = _resolve_on_disk_native_sidecar_cache_key(cfg)
    else:
        key = _resolve_on_disk_native_sidecar_cache_key(dict(cfg))
    return cache_dir / f"{key}.native.sqlite", cache_dir / f"{key}.native.sqlite.json"


def _indexed_output_native_sidecar_paths(cfg: Mapping[str, Any]) -> tuple[Path, Path]:
    """Return the contract-keyed raw-output sidecar paths for the resolved DCT base cache."""

    contract = cfg.get("output_native_contract")
    if not isinstance(contract, Mapping) or not str(contract.get("hash") or "").strip():
        raise ValueError("Output-native sidecar paths require output_native_contract.hash.")
    cache_dir = Path(cfg["cache_dir"])
    base_key = _indexed_cache_key(cfg, for_write=False)
    contract_tag = str(contract["hash"])
    stem = f"{base_key}.output-native-{contract_tag}.sqlite"
    return cache_dir / stem, cache_dir / f"{stem}.json"


# ----------------------------------------------------------------------------------------------------------------------
def _strip_native_chunks_from_window(window: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of a cached window without context native payloads."""

    out = dict(window)
    out.pop("native_chunks", None)
    return out


# ----------------------------------------------------------------------------------------------------------------------
def _extract_native_chunks_from_window(window: Mapping[str, Any]) -> list[np.ndarray | None] | None:
    """Return context native chunks from a materialized window, if present."""

    native_chunks = window.get("native_chunks")
    if native_chunks is None:
        return None
    return list(native_chunks)


# ----------------------------------------------------------------------------------------------------------------------
def _persistent_cache_format_mode() -> str:
    """Return persistent cache read preference: indexed, pkl (legacy), or auto."""

    mode = str(os.environ.get("GENTOKA_PERSISTENT_CACHE_FORMAT", "indexed")).strip().lower()
    if mode in {"sqlite", "indexed_sqlite"}:
        mode = "indexed"
    if mode not in {"pkl", "indexed", "auto"}:
        raise ValueError("GENTOKA_PERSISTENT_CACHE_FORMAT must be one of: pkl, indexed, auto.")
    return mode


# ----------------------------------------------------------------------------------------------------------------------
def _indexed_cache_write_batch_size() -> int:
    """SQLite insert batch size for indexed persistent-cache writes."""

    raw = os.environ.get("GENTOKA_INDEXED_CACHE_WRITE_BATCH", "2048")
    return max(1, int(raw))


# ----------------------------------------------------------------------------------------------------------------------
def _ddp_rank0_only_cache_miss_enabled() -> bool:
    """Whether DDP cache misses should be built only on rank0."""

    rank_world = _distributed_rank_world()
    if rank_world is None or rank_world[1] <= 1:
        return False
    if "GENTOKA_DDP_RANK0_CACHE_BUILD" in os.environ:
        return _env_flag("GENTOKA_DDP_RANK0_CACHE_BUILD", default=True)
    return True


# ----------------------------------------------------------------------------------------------------------------------
def _effective_cache_workers_for_rank0_build(num_workers_cache: int) -> int:
    """Boost cache workers when only rank0 materializes a DDP cache miss."""

    base = max(0, int(num_workers_cache))
    override = os.environ.get("GENTOKA_DDP_RANK0_CACHE_WORKERS")
    if override is not None:
        return max(base, int(override))

    cpu_count = int(os.cpu_count() or 16)
    # Only rank0 builds cache in DDP, so use nearly all logical CPUs.
    reserve = int(os.environ.get("GENTOKA_DDP_RANK0_CACHE_CPU_RESERVE", "8"))
    boosted = max(cpu_count - max(0, reserve), base)
    return max(base, boosted)


# ----------------------------------------------------------------------------------------------------------------------
def _sqlite_connect_for_write(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA locking_mode=EXCLUSIVE")
    return conn


# ----------------------------------------------------------------------------------------------------------------------
def _env_flag(name: str, default: bool = False) -> bool:
    """Parse a boolean environment flag."""

    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    return str(raw).strip().lower() not in {"", "0", "false", "off", "no", "none"}


# ----------------------------------------------------------------------------------------------------------------------
def _is_eval_phase() -> bool:
    return os.environ.get("GENTOKA_PHASE", "").strip().lower() == "eval"


# ----------------------------------------------------------------------------------------------------------------------
def _lazy_native_shot_cache_size() -> int:
    """Max shots to keep in RAM for task-4 eval lazy native hydration."""

    raw = os.environ.get("GENTOKA_LAZY_NATIVE_SHOT_CACHE_SIZE", "8")
    return max(1, int(raw))


# ----------------------------------------------------------------------------------------------------------------------
def _persistent_cache_wants_native_sidecar_on_disk(cfg: Mapping[str, Any]) -> bool:
    """Return True when a native sidecar sqlite file must exist before eval/ft can proceed."""

    if bool(cfg.get("lazy_native_chunks", False)):
        return False
    return bool(cfg.get("keep_native_chunks", False))


def _persistent_cache_wants_output_native_sidecar(cfg: Mapping[str, Any]) -> bool:
    """Return True when native diffusion outputs must overlay the reusable DCT base cache."""

    return bool(cfg.get("output_native_sidecar", False))


# ----------------------------------------------------------------------------------------------------------------------
def _apply_sqlite_read_pragmas(conn: sqlite3.Connection) -> None:
    """Tune read-only SQLite for streaming eval (single-pass; small per-connection cache)."""

    conn.execute("PRAGMA query_only=ON")
    raw = os.environ.get("GENTOKA_SQLITE_CACHE_KIB")
    if raw is not None:
        cache_kib = max(0, int(raw))
    elif _is_eval_phase():
        cache_kib = 32768  # 32 MiB: eval windows are read once, not revisited
    else:
        cache_kib = 65536
    if cache_kib > 0:
        conn.execute(f"PRAGMA cache_size=-{cache_kib}")
    mmap_raw = os.environ.get("GENTOKA_SQLITE_MMAP_BYTES", "134217728")
    if mmap_raw.strip().lower() not in {"", "0", "false", "off", "no", "none"}:
        conn.execute(f"PRAGMA mmap_size={int(mmap_raw)}")


# ----------------------------------------------------------------------------------------------------------------------
def _indexed_cache_preload_rank_shard_enabled() -> bool:
    """Whether DDP ranks should eagerly preload their own indexed-cache shard.

    Train/finetune multi-rank runs default to rank-shard preload. Eval defaults to lazy streaming (single-pass).
    """

    if "GENTOKA_DDP_INDEXED_PRELOAD_SHARD" in os.environ:
        return _env_flag("GENTOKA_DDP_INDEXED_PRELOAD_SHARD", default=False)

    if _is_eval_phase():
        return False

    rank_world = _distributed_rank_world()
    return rank_world is not None and rank_world[1] > 1


# ----------------------------------------------------------------------------------------------------------------------
def _indexed_cache_preload_all_enabled() -> bool:
    """Whether a single-process indexed cache should be fully materialized into memory."""

    return _env_flag("GENTOKA_INDEXED_CACHE_PRELOAD", default=False)


# ----------------------------------------------------------------------------------------------------------------------
def _hybrid_cache_preload_enabled() -> bool:
    """Preload native + emb fully for each DDP rank shard."""

    return _env_flag("GENTOKA_HYBRID_CACHE_PRELOAD", default=False)


# ----------------------------------------------------------------------------------------------------------------------
def _native_cache_dtype() -> np.dtype:
    """Dtype for native chunks on disk (sidecar write) and in host-RAM preload (GENTOKA_NATIVE_CACHE_DTYPE)."""

    raw = os.environ.get("GENTOKA_NATIVE_CACHE_DTYPE", "float16")
    s = str(raw).strip().lower()
    if s in ("float16", "fp16"):
        return np.dtype(np.float16)
    if s in ("float32", "fp32"):
        return np.dtype(np.float32)
    raise ValueError(
        f"Invalid GENTOKA_NATIVE_CACHE_DTYPE={raw!r}; expected 'float16', 'float32', 'fp16', or 'fp32'."
    )


# ----------------------------------------------------------------------------------------------------------------------
def _prepare_native_chunks_for_cache(
    native_chunks: list[np.ndarray | None],
) -> list[np.ndarray | None]:
    """Cast native chunks to the configured cache dtype before sidecar write or RAM preload."""

    return _cast_native_chunks(native_chunks, dtype=_native_cache_dtype())


# ----------------------------------------------------------------------------------------------------------------------
def _cast_native_chunks(
    native_chunks: list[np.ndarray | None],
    *,
    dtype: np.dtype,
) -> list[np.ndarray | None]:
    """Cast one window's native chunk list to the configured preload dtype."""

    if dtype == np.float32:
        return native_chunks
    out: list[np.ndarray | None] = []
    for arr in native_chunks:
        if arr is None:
            out.append(None)
        else:
            out.append(np.asarray(arr, dtype=dtype))
    return out


# ----------------------------------------------------------------------------------------------------------------------
def _preload_full_merged_max_windows() -> int:
    """Caches with at most this many global windows use full merged preload (e.g. stratified val)."""

    raw = os.environ.get("GENTOKA_PRELOAD_FULL_MAX_WINDOWS", "10000")
    return max(1, int(raw))


# ----------------------------------------------------------------------------------------------------------------------
_CACHE_PRELOAD_POLICY: dict[str, Any] = {}


def configure_cache_preload_policy(cfg_cache: Mapping[str, Any] | None) -> None:
    """Install per-run cache preload policy from ``data.cache`` (see eval.yaml ``preload`` keys)."""

    global _CACHE_PRELOAD_POLICY
    _CACHE_PRELOAD_POLICY = dict(cfg_cache) if cfg_cache else {}


def _preload_max_cache_gb() -> float | None:
    raw = os.environ.get("GENTOKA_PRELOAD_MAX_CACHE_GB")
    if raw is not None and str(raw).strip() != "":
        return max(0.0, float(raw))
    cfg_val = _CACHE_PRELOAD_POLICY.get("preload_max_gb")
    if cfg_val is not None:
        return max(0.0, float(cfg_val))
    return None


def _split_preload_mode(split_name: str | None) -> str | None:
    """Return ``always`` | ``never`` | ``auto`` for a split, or None to keep legacy defaults."""

    split_env = {
        "train": "GENTOKA_PRELOAD_TRAIN_LAZY",
        "val": "GENTOKA_PRELOAD_VAL_LAZY",
        "test": "GENTOKA_PRELOAD_TEST_LAZY",
    }.get(str(split_name or ""))
    if split_env and _env_flag(split_env, default=False):
        return "never"
    if _env_flag("GENTOKA_INDEXED_CACHE_LAZY", default=False):
        return "never"

    preload_cfg = _CACHE_PRELOAD_POLICY.get("preload")
    if isinstance(preload_cfg, str):
        mode = preload_cfg.strip().lower()
        if mode in {"always", "never", "auto"}:
            return mode
    if isinstance(preload_cfg, Mapping) and split_name is not None:
        raw = preload_cfg.get(split_name)
        if raw is not None:
            mode = str(raw).strip().lower()
            if mode in {"always", "never", "auto"}:
                return mode
    return None


def _indexed_emb_cache_size_bytes(cfg: Mapping[str, Any]) -> int:
    data_path, _ = _indexed_cache_paths(cfg=cfg)
    return int(data_path.stat().st_size) if data_path.is_file() else 0


def _indexed_merged_cache_size_bytes(cfg: Mapping[str, Any]) -> int:
    total = _indexed_emb_cache_size_bytes(cfg)
    if _persistent_cache_wants_native_sidecar_on_disk(cfg):
        native_path, _ = _indexed_native_sidecar_paths(cfg=cfg)
        if native_path.is_file():
            total += int(native_path.stat().st_size)
    if _persistent_cache_wants_output_native_sidecar(cfg):
        output_path, _ = _indexed_output_native_sidecar_paths(cfg)
        if output_path.is_file():
            total += int(output_path.stat().st_size)
    return total


def _should_use_lazy_indexed_cache(
    *,
    split_name: str | None,
    n_windows: int,
    cache_size_bytes: int,
) -> bool:
    """Skip RAM preload and read windows from indexed SQLite on demand.

    Used for eval/test caches that are hundreds of GB on disk: DDP ranks stream their
    shard via ``DistributedSampler`` without materializing emb (or native sidecar) in RAM.
    """

    # Explicit split preload policy takes priority over cache size heuristics.
    mode = _split_preload_mode(split_name)
    if mode == "always":
        return False
    if mode == "never":
        return True
    # Eval test is single-pass: stream from sqlite and discard windows after each batch.
    if _is_eval_phase() and split_name == "test":
        return True

    if (
        split_name == "train"
        and mode is None
        and _hybrid_cache_preload_enabled()
        and not _env_flag("GENTOKA_PRELOAD_TRAIN_LAZY", default=False)
    ):
        return False

    if mode == "auto" or mode is None:
        max_gb = _preload_max_cache_gb()
        if max_gb is not None and cache_size_bytes > max_gb * (1024**3):
            return mode == "auto" or split_name in {"test", "val"}

    return False


def _log_lazy_indexed_cache(
    *,
    prefix: str,
    split_name: str | None,
    n_windows: int,
    cache_size_bytes: int,
    data_path: Path,
    elapsed: float,
    native_path: Path | None = None,
) -> None:
    size_gb = cache_size_bytes / (1024**3)
    max_gb = _preload_max_cache_gb()
    mode = _split_preload_mode(split_name) or "threshold"
    paths = f"{data_path}" + (f" + {native_path.name}" if native_path is not None else "")
    logger.info(
        "%sUsing lazy indexed cache (%s, split=%s, windows=%d, %.3f GB on disk%s): %s "
        "(sqlite per-batch IO, elapsed=%.2fs)",
        prefix,
        mode,
        split_name or "?",
        n_windows,
        size_gb,
        f", preload_max_gb={max_gb}" if max_gb is not None else "",
        paths,
        elapsed,
    )


# ----------------------------------------------------------------------------------------------------------------------
def _use_full_merged_preload(*, split_name: str | None, n_windows: int) -> bool:
    """Return True when this rank should materialize the entire split (no DDP shard preload)."""

    if _indexed_cache_preload_rank_shard_enabled():
        # Under DDP shard preload, train/val/finetune all use the same per-rank materialization.
        if split_name == "val" and _env_flag("GENTOKA_PRELOAD_VAL_FULL", default=False):
            return True
        return False
    if split_name == "val" and _env_flag("GENTOKA_PRELOAD_VAL_FULL", default=True):
        return True
    return int(n_windows) <= _preload_full_merged_max_windows()


# ======================================================================================================================
# Lazy indexed cache dataset
# ======================================================================================================================


class IndexedWindowCacheDataset(Dataset):
    """
    Lazy, random-access window cache backed by one SQLite file.

    One integer row index resolves one pickled window mapping, with length
    read from metadata when not supplied. The mapping has the same per-window
    layout as FinalizeWindowTransform. Cache files are opened read-only and
    the connection is created lazily; __getstate__ omits it when serializing
    the dataset to subprocesses. This path avoids materializing every row
    in host memory.
    """

    def __init__(self, data_path: Path, *, n_windows: int | None = None) -> None:
        self.data_path = Path(data_path).resolve()
        self._conn: sqlite3.Connection | None = None
        self._n_windows = int(n_windows) if n_windows is not None else self._read_length()
        if self._n_windows == 0:
            logger.warning("[IndexedWindowCacheDataset] Created with 0 windows.")

    def __getstate__(self) -> dict[str, Any]:
        # SQLite connections cannot be serialized into DataLoader workers; open lazily in the reader process.
        state = dict(self.__dict__)
        state["_conn"] = None
        return state

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            uri = f"file:{self.data_path}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            _apply_sqlite_read_pragmas(conn)
            self._conn = conn
        return self._conn

    def _read_length(self) -> int:
        conn = sqlite3.connect(f"file:{self.data_path}?mode=ro", uri=True)
        try:
            row = conn.execute("SELECT value FROM metadata WHERE key='n_windows'").fetchone()
            if row is not None:
                return int(row[0])
            row = conn.execute("SELECT COUNT(*) FROM windows").fetchone()
            return int(row[0])
        finally:
            conn.close()

    def __len__(self) -> int:
        return self._n_windows

    def __getitem__(self, idx: int) -> dict[str, Any]:
        idx = int(idx)
        if idx < 0:
            idx += self._n_windows
        if idx < 0 or idx >= self._n_windows:
            raise IndexError(idx)
        # The integer cache row resolves one already-tokenized window without replaying its source shot.
        row = self._connect().execute("SELECT payload FROM windows WHERE idx=?", (idx,)).fetchone()
        if row is None:
            raise IndexError(idx)
        return pickle.loads(row[0])


class IndexedNativeSidecarCacheDataset(Dataset):
    """
    Lazy, random-access native sidecar aligned with a base indexed emb cache.

    Rows contain (shot_id, window_index) and a list of native arrays or None,
    whose slot ordering matches the original tokenized window. get_with_key
    exposes identity as well as payload so a merged dataset can reject a
    same-length but misaligned cache rather than silently attaching another
    window's context.
    """

    def __init__(self, data_path: Path, *, n_windows: int | None = None) -> None:
        self.data_path = Path(data_path).resolve()
        self._conn: sqlite3.Connection | None = None
        self._n_windows = int(n_windows) if n_windows is not None else self._read_length()
        if self._n_windows == 0:
            logger.warning("[IndexedNativeSidecarCacheDataset] Created with 0 windows.")

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_conn"] = None
        return state

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            uri = f"file:{self.data_path}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            _apply_sqlite_read_pragmas(conn)
            self._conn = conn
        return self._conn

    def _read_length(self) -> int:
        conn = sqlite3.connect(f"file:{self.data_path}?mode=ro", uri=True)
        try:
            row = conn.execute("SELECT value FROM metadata WHERE key='n_windows'").fetchone()
            if row is not None:
                return int(json.loads(row[0]))
            row = conn.execute("SELECT COUNT(*) FROM native_windows").fetchone()
            return int(row[0])
        finally:
            conn.close()

    def __len__(self) -> int:
        return self._n_windows

    def __getitem__(self, idx: int) -> list[np.ndarray | None]:
        _shot_id, _window_index, native_chunks = self.get_with_key(idx)
        return native_chunks

    def get_with_key(self, idx: int) -> tuple[int, int, list[np.ndarray | None]]:
        """Return the stored alignment key together with one native payload."""

        idx = int(idx)
        if idx < 0:
            idx += self._n_windows
        if idx < 0 or idx >= self._n_windows:
            raise IndexError(idx)
        # Return physical window keys with native context data so the merged reader can check alignment.
        row = self._connect().execute(
            "SELECT shot_id, window_index, payload FROM native_windows WHERE idx=?",
            (idx,),
        ).fetchone()
        if row is None:
            raise IndexError(idx)
        native_chunks = pickle.loads(row[2])
        if not isinstance(native_chunks, list):
            raise TypeError(f"Native sidecar idx={idx} payload must be a list, got {type(native_chunks)!r}.")
        return int(row[0]), int(row[1]), native_chunks


class IndexedOutputNativeSidecarCacheDataset(Dataset):
    """
    Lazy standardized raw-output payloads aligned with an indexed DCT base cache.

    Rows carry standardized flattened native targets, not DCT coefficients
    or physical-unit values. The constructor validates a persisted contract
    describing each sid's native dimension and payload dtype. Row reads
    enforce that shape/dtype contract, and contiguous-range iteration permits
    the diffusion normalizer to scan output-only data without decoding large
    context payloads.
    """

    def __init__(
        self,
        data_path: Path,
        *,
        contract: Mapping[str, Any],
        n_windows: int | None = None,
    ) -> None:
        self.data_path = Path(data_path).resolve()
        self._conn: sqlite3.Connection | None = None
        self.contract = _validated_output_native_contract(contract)
        # Derive the expected vector width per output ID from the stored native-target contract.
        self._dims = {int(item["sid"]): int(item["native_dim"]) for item in self.contract["signals"]}
        self._dtype = np.dtype(self.contract["dtype"])
        self._n_windows = int(n_windows) if n_windows is not None else self._read_length()
        if self._n_windows <= 0:
            raise ValueError("Output-native sidecar must contain at least one window.")

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_conn"] = None
        return state

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            uri = f"file:{self.data_path}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            _apply_sqlite_read_pragmas(conn)
            self._conn = conn
        return self._conn

    def _read_length(self) -> int:
        conn = sqlite3.connect(f"file:{self.data_path}?mode=ro", uri=True)
        try:
            row = conn.execute("SELECT value FROM metadata WHERE key='n_windows'").fetchone()
            if row is not None:
                return int(json.loads(row[0]))
            row = conn.execute("SELECT COUNT(*) FROM output_windows").fetchone()
            return int(row[0])
        finally:
            conn.close()

    def __len__(self) -> int:
        return self._n_windows

    def _decode_output_payload(self, *, idx: int, payload_blob: bytes) -> dict[int, np.ndarray]:
        payload = pickle.loads(payload_blob)
        if not isinstance(payload, Mapping) or not payload:
            raise TypeError(f"Output-native sidecar idx={idx} payload must be a non-empty mapping.")

        # Validate native target tensors at row access before exposing them as model inputs.
        output_emb: dict[int, np.ndarray] = {}
        for raw_sid, raw_arr in payload.items():
            sid = int(raw_sid)
            expected_dim = self._dims.get(sid)
            if expected_dim is None:
                raise ValueError(
                    f"Output-native sidecar idx={idx} contains unknown sid={sid}; "
                    f"contract SIDs={sorted(self._dims)}."
                )
            arr = np.asarray(raw_arr)
            if arr.dtype != self._dtype or arr.ndim != 1 or int(arr.size) != expected_dim:
                raise ValueError(
                    f"Output-native sidecar idx={idx} sid={sid} payload contract mismatch: "
                    f"dtype={arr.dtype}, shape={arr.shape}, expected={self._dtype}[{expected_dim}]."
                )
            output_emb[sid] = arr
        return output_emb

    def __getitem__(self, idx: int) -> tuple[int, int, dict[int, np.ndarray]]:
        idx = int(idx)
        if idx < 0:
            idx += self._n_windows
        if idx < 0 or idx >= self._n_windows:
            raise IndexError(idx)
        row = self._connect().execute(
            "SELECT shot_id, window_index, payload FROM output_windows WHERE idx=?",
            (idx,),
        ).fetchone()
        if row is None:
            raise IndexError(idx)
        output_emb = self._decode_output_payload(idx=idx, payload_blob=row[2])
        return int(row[0]), int(row[1]), output_emb

    def iter_output_emb_range(self, start: int, stop: int) -> Iterable[dict[int, np.ndarray]]:
        """Stream one contiguous output-only range with a single SQLite cursor.

        This deliberately uses a short-lived connection instead of ``self._conn`` so
        a pre-training normalization pass cannot leave a live SQLite handle to be
        inherited by later DataLoader worker processes.
        """

        start_i = max(0, int(start))
        stop_i = min(int(stop), self._n_windows)
        if stop_i < start_i:
            raise ValueError(f"Invalid output-native range: {start_i}..{stop_i}.")
        # Stream a contiguous index interval with one cursor instead of random-reading each cached window.
        conn = sqlite3.connect(f"file:{self.data_path}?mode=ro", uri=True)
        _apply_sqlite_read_pragmas(conn)
        expected_idx = start_i
        try:
            for idx, payload_blob in conn.execute(
                "SELECT idx, payload FROM output_windows WHERE idx>=? AND idx<? ORDER BY idx",
                (start_i, stop_i),
            ):
                idx_i = int(idx)
                if idx_i != expected_idx:
                    raise ValueError(
                        f"Output-native sidecar range is non-contiguous: got idx={idx_i}, expected={expected_idx}."
                    )
                yield self._decode_output_payload(idx=idx_i, payload_blob=payload_blob)
                expected_idx += 1
        finally:
            conn.close()
        if expected_idx != stop_i:
            raise ValueError(
                f"Output-native sidecar range ended early: got through idx={expected_idx - 1}, expected={stop_i - 1}."
            )


class OutputNativeMergedIndexedWindowCacheDataset(Dataset):
    """
    Overlay native output_emb onto a DCT-base dataset without touching context payloads.

    A map-style view over an aligned base and output-native sidecar. Resolve
    the same storage index in both, check their physical keys and replace
    only output_emb with the sidecar's sid-keyed vectors. The original base
    row's context and metadata remain intact.
    """

    def __init__(self, base: Dataset, output_native: IndexedOutputNativeSidecarCacheDataset) -> None:
        if len(base) != len(output_native):
            raise ValueError(
                f"Output-native sidecar length mismatch: base={len(base)} output_native={len(output_native)}."
            )
        self.base = base
        self.output_native = output_native

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        # Read the DCT base and native target row, then compare their physical keys before merging.
        window = dict(self.base[idx])
        shot_id, window_index, output_emb = self.output_native[idx]
        base_key = (int(window["shot_id"]), int(window["window_index"]))
        sidecar_key = (shot_id, window_index)
        if base_key != sidecar_key:
            raise ValueError(
                f"Output-native sidecar key mismatch at idx={idx}: base={base_key}, sidecar={sidecar_key}."
            )
        base_output = window.get("output_emb")
        if not isinstance(base_output, Mapping):
            raise TypeError(f"DCT base cache idx={idx} output_emb must be a mapping.")
        base_sids = {int(sid) for sid in base_output}
        native_sids = {int(sid) for sid in output_emb}
        if base_sids != native_sids:
            raise ValueError(
                f"Output-native sidecar SID mismatch at idx={idx}, key={base_key}: "
                f"base={sorted(base_sids)}, sidecar={sorted(native_sids)}."
            )
        # This assignment is the only legal conversion from a DCT base cache to native diffusion targets.
        window["output_emb"] = output_emb
        return window


class NativeMergedIndexedWindowCacheDataset(Dataset):
    """
    Merge a base emb indexed cache with an aligned native sidecar.

    Attach the context-native list from the matching sidecar row after
    checking shot/window identity. The returned window retains its DCT
    embeddings and all original scalar metadata. Both underlying datasets
    are independently read-only.
    """

    def __init__(
        self,
        base: IndexedWindowCacheDataset,
        native: IndexedNativeSidecarCacheDataset,
    ) -> None:
        if len(base) != len(native):
            raise ValueError(
                f"Native sidecar length mismatch: base={len(base)} native={len(native)} "
                f"(base={base.data_path}, native={native.data_path})."
            )
        self.base = base
        self.native = native

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        window = dict(self.base[idx])
        shot_id, window_index, native_chunks = self.native.get_with_key(idx)
        base_key = (int(window["shot_id"]), int(window["window_index"]))
        sidecar_key = (shot_id, window_index)
        if base_key != sidecar_key:
            raise ValueError(
                f"Context-native sidecar key mismatch at idx={idx}: base={base_key}, sidecar={sidecar_key}."
            )
        # The native context sidecar must supply one entry for each DCT context token, in the same order.
        emb_chunks = window.get("emb_chunks") or []
        if len(native_chunks) != len(emb_chunks):
            raise ValueError(
                f"Native sidecar token mismatch at idx={idx}: native={len(native_chunks)} emb={len(emb_chunks)}."
            )
        window["native_chunks"] = native_chunks
        return window



class HybridPreloadedRankShardDataset(Dataset):
    """
    Rank-sharded cache with native + emb fully preloaded in host RAM.

    Stores base and native payloads for this rank's assigned row indices.
    Sampler-facing indices are rank-local offsets; rank_indices records
    their source row numbers for diagnostics. No SQLite read is needed
    at batch access.
    It is a cache loading strategy, not a different window/token format.
    """

    def __init__(
        self,
        *,
        emb_windows: list[dict[str, Any]],
        rank_indices: list[int],
        native_windows: list[list[np.ndarray | None]],
        data_path: Path,
        rank: int,
        world_size: int,
        n_global_windows: int,
    ) -> None:
        if len(rank_indices) != len(native_windows) or len(rank_indices) != len(emb_windows):
            raise ValueError(
                f"Hybrid shard length mismatch: rank_indices={len(rank_indices)} "
                f"native={len(native_windows)} emb={len(emb_windows)}."
            )
        self.emb_windows = emb_windows
        self.rank_indices = list(rank_indices)
        self.native_windows = native_windows
        self.data_path = Path(data_path)
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._n_global_windows = int(n_global_windows)

        setattr(self, "ddp_pre_sharded", True)
        setattr(self, "ddp_rank", self._rank)
        setattr(self, "ddp_world_size", self._world_size)
        setattr(self, "ddp_global_n_windows", self._n_global_windows)
        setattr(self, "ddp_source_path", str(self.data_path))

    def __len__(self) -> int:
        return len(self.rank_indices)

    def __getitem__(self, local_i: int) -> dict[str, Any]:
        local_i = int(local_i)
        if local_i < 0 or local_i >= len(self.rank_indices):
            raise IndexError(local_i)
        global_idx = int(self.rank_indices[local_i])
        window = dict(self.emb_windows[local_i])
        native_chunks = self.native_windows[local_i]
        emb_chunks = window.get("emb_chunks") or []
        if len(native_chunks) != len(emb_chunks):
            raise ValueError(
                f"Hybrid shard token mismatch at local={local_i} global={global_idx}: "
                f"native={len(native_chunks)} emb={len(emb_chunks)}."
            )
        window["native_chunks"] = native_chunks
        return window


class _ShotNativeWindowCache:
    """LRU cache of per-shot native_chunks keyed by window_index (task-4 eval lazy path)."""

    def __init__(self, tokamark_dataset: Any, *, max_shots: int) -> None:
        shots_list = getattr(tokamark_dataset, "shots_list", None)
        if shots_list is None:
            raise TypeError("lazy native hydration requires a TokaMarkDataset with shots_list.")
        process_shot = getattr(tokamark_dataset, "_process_shot", None)
        if process_shot is None:
            raise TypeError("lazy native hydration requires TokaMarkDataset._process_shot.")
        self._ds = tokamark_dataset
        self._process_shot = process_shot
        self._shot_to_idx = {int(sid): int(i) for i, sid in enumerate(shots_list)}
        self._max_shots = int(max_shots)
        self._by_shot: OrderedDict[int, dict[int, list[np.ndarray | None]]] = OrderedDict()

    def get_native_chunks(self, *, shot_id: int, window_index: int) -> list[np.ndarray | None]:
        shot_windows = self._by_shot.get(int(shot_id))
        if shot_windows is None:
            shot_windows = self._load_shot(int(shot_id))
        else:
            self._by_shot.move_to_end(int(shot_id))
        native_chunks = shot_windows.get(int(window_index))
        if native_chunks is None:
            raise KeyError(
                f"lazy native cache miss for shot_id={shot_id} window_index={window_index} "
                f"(shot had {len(shot_windows)} windows)."
            )
        return native_chunks

    def _load_shot(self, shot_id: int) -> dict[int, list[np.ndarray | None]]:
        shot_idx = self._shot_to_idx.get(int(shot_id))
        if shot_idx is None:
            raise KeyError(f"shot_id={shot_id} is not in the eval split shots_list.")

        windows: dict[int, list[np.ndarray | None]] = {}
        for window in self._process_shot(shot_idx=shot_idx):
            if window is None:
                continue
            wi = int(window["window_index"])
            native_chunks = window.get("native_chunks")
            if native_chunks is None:
                raise ValueError(
                    f"lazy native hydration expected native_chunks for shot_id={shot_id} window_index={wi}."
                )
            windows[wi] = list(native_chunks)

        self._by_shot[int(shot_id)] = windows
        self._by_shot.move_to_end(int(shot_id))
        while len(self._by_shot) > self._max_shots:
            self._by_shot.popitem(last=False)
        return windows


class LazyNativeMergedIndexedWindowCacheDataset(Dataset):
    """
    Emb indexed cache + on-demand native_chunks hydrated per shot from zarr.

    Read the immutable base window by row index and resolve native chunks
    from its shot/window coordinates through the per-shot cache. This
    avoids an eagerly materialized context-native sidecar when the caller
    explicitly selects lazy native hydration.
    """

    def __init__(
        self,
        base: IndexedWindowCacheDataset,
        native_cache: _ShotNativeWindowCache,
    ) -> None:
        self.base = base
        self._native_cache = native_cache

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        window = dict(self.base[idx])
        shot_id = int(window["shot_id"])
        window_index = int(window["window_index"])
        native_chunks = self._native_cache.get_native_chunks(shot_id=shot_id, window_index=window_index)
        emb_chunks = window.get("emb_chunks") or []
        if len(native_chunks) != len(emb_chunks):
            raise ValueError(
                f"Lazy native token mismatch at idx={idx}: native={len(native_chunks)} emb={len(emb_chunks)}."
            )
        window["native_chunks"] = native_chunks
        return window


def _load_indexed_persistent_cache(
    cfg: Mapping[str, Any],
    *,
    prefix: str,
    split_name: str | None = None,
) -> Optional[IndexedWindowCacheDataset]:
    """Load an indexed persistent window cache if present and valid."""

    data_path, meta_path = _indexed_cache_paths(cfg=cfg, for_write=False)
    if (not data_path.is_file()) or (not meta_path.is_file()):
        logger.info("%sIndexed persistent cache miss: %s", prefix, data_path)
        return None

    t0 = time.perf_counter()
    try:
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        if int(meta.get("indexed_format_version", -1)) != _INDEXED_CACHE_FORMAT_VERSION:
            logger.warning(
                "%sIndexed persistent cache ignored: indexed_format_version=%r expected=%r",
                prefix,
                meta.get("indexed_format_version"),
                _INDEXED_CACHE_FORMAT_VERSION,
            )
            return None
        dataset = IndexedWindowCacheDataset(data_path=data_path, n_windows=int(meta.get("n_windows", 0)))
    except Exception as e:
        logger.warning("%sIndexed persistent cache load failed for %s: %s: %s", prefix, data_path, type(e).__name__, e)
        return None

    cache_size_bytes = _indexed_emb_cache_size_bytes(cfg)
    if _should_use_lazy_indexed_cache(
        split_name=split_name,
        n_windows=len(dataset),
        cache_size_bytes=cache_size_bytes,
    ):
        elapsed = max(time.perf_counter() - t0, 1e-12)
        _log_lazy_indexed_cache(
            prefix=prefix,
            split_name=split_name,
            n_windows=len(dataset),
            cache_size_bytes=cache_size_bytes,
            data_path=data_path,
            elapsed=elapsed,
        )
        return dataset

    if _indexed_cache_preload_rank_shard_enabled():
        sharded_dataset = _preload_indexed_cache_rank_shard(dataset=dataset, data_path=data_path, prefix=prefix)
        if sharded_dataset is not None:
            return sharded_dataset  # type: ignore[return-value]

    if _indexed_cache_preload_all_enabled():
        return _preload_indexed_cache_all(dataset=dataset, data_path=data_path, prefix=prefix)  # type: ignore[return-value]

    elapsed = max(time.perf_counter() - t0, 1e-12)
    size_gb = data_path.stat().st_size / (1024**3)
    logger.info(
        "%sLoaded indexed persistent cache with %d tokenized windows from %s (%.3f GB, lazy, elapsed=%.2fs)",
        prefix,
        len(dataset),
        data_path,
        size_gb,
        elapsed,
    )
    return dataset


# ----------------------------------------------------------------------------------------------------------------------
def _open_indexed_base_cache_dataset(cfg: Mapping[str, Any], *, prefix: str) -> Optional[IndexedWindowCacheDataset]:
    """Open a base emb indexed cache without optional RAM preload."""

    data_path, meta_path = _indexed_cache_paths(cfg=cfg, for_write=False)
    if (not data_path.is_file()) or (not meta_path.is_file()):
        return None
    try:
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        if int(meta.get("indexed_format_version", -1)) != _INDEXED_CACHE_FORMAT_VERSION:
            return None
        return IndexedWindowCacheDataset(data_path=data_path, n_windows=int(meta.get("n_windows", 0)))
    except Exception as e:
        logger.warning("%sIndexed base cache open failed for %s: %s: %s", prefix, data_path, type(e).__name__, e)
        return None


# ----------------------------------------------------------------------------------------------------------------------
def _distributed_rank_world() -> tuple[int, int] | None:
    """Return DDP rank/world_size when torch.distributed is active."""

    try:
        from mmt.utils.distributed import get_rank, get_world_size, is_distributed

        if not is_distributed():
            return None
        return int(get_rank()), int(get_world_size())
    except Exception:
        return None


# ----------------------------------------------------------------------------------------------------------------------
def _rank_shard_indices(n_windows: int, *, rank: int, world_size: int) -> list[int]:
    """
    Build a fixed rank shard.

    Padding mirrors DistributedSampler(drop_last=False) enough to keep all ranks at the same length. The fixed shard
    trades exact per-epoch global reshuffling for in-memory access after startup. For exact DDP eval, keep the natural
    non-padded shard so every global window is evaluated once.
    """

    n_windows = int(n_windows)
    if n_windows <= 0:
        return []
    if world_size <= 1:
        return list(range(n_windows))
    if rank < 0 or rank >= world_size:
        raise ValueError(f"Invalid DDP rank/world_size: rank={rank}, world_size={world_size}.")

    # Evaluation can use exact non-padded shards; training normally needs equally many samples on all ranks.
    if _env_flag("GENTOKA_DDP_EVAL_EXACT_SHARD", default=False):
        return list(range(rank, n_windows, world_size))

    num_samples = int(np.ceil(n_windows / world_size))
    total_size = num_samples * world_size
    indices = list(range(n_windows))
    padding = total_size - n_windows
    if padding > 0:
        repeats = int(np.ceil(padding / max(1, n_windows)))
        indices.extend((indices * repeats)[:padding])
    return indices[rank:total_size:world_size]


# ----------------------------------------------------------------------------------------------------------------------
def _preload_indexed_cache_rank_shard(
    *,
    dataset: IndexedWindowCacheDataset,
    data_path: Path,
    prefix: str,
) -> Optional["WindowCachedDataset"]:
    """
    Materialize only this DDP rank's fixed shard from an indexed cache.

    Use global rank/world-size information to select the fixed row subset,
    then materialize just those windows in host memory. The caller's
    DataLoader sees ddp_pre_sharded=True and uses local indexing rather
    than sharding again; within-rank shuffling remains possible.
    """

    rank_world = _distributed_rank_world()
    if rank_world is None:
        return None
    rank, world_size = rank_world
    if world_size <= 1:
        return None

    n_windows = len(dataset)
    rank_indices = _rank_shard_indices(n_windows=n_windows, rank=rank, world_size=world_size)
    t0 = time.perf_counter()
    logger.info(
        "%sPreloading indexed persistent cache rank shard %d/%d from %s (%d/%d windows)",
        prefix,
        rank,
        world_size,
        data_path,
        len(rank_indices),
        n_windows,
    )

    windows: list[dict[str, Any]] = []
    for local_i, source_idx in enumerate(rank_indices, start=1):
        windows.append(dataset[source_idx])
        if local_i % _LOG_INTERVAL == 0:
            elapsed = max(time.perf_counter() - t0, 1e-12)
            logger.info(
                "%sRank shard preload %d/%d: %d/%d windows (%.1f win/s, rss=%.2f GiB)",
                prefix,
                rank,
                world_size,
                local_i,
                len(rank_indices),
                local_i / elapsed,
                get_ram_gb(),
            )

    elapsed = max(time.perf_counter() - t0, 1e-12)
    # Mark a rank-local preload so the DataLoader does not shard the same rows again.
    sharded = WindowCachedDataset(windows=windows)
    setattr(sharded, "ddp_pre_sharded", True)
    setattr(sharded, "ddp_rank", rank)
    setattr(sharded, "ddp_world_size", world_size)
    setattr(sharded, "ddp_global_n_windows", n_windows)
    setattr(sharded, "ddp_source_path", str(data_path))

    size_gb = data_path.stat().st_size / (1024**3)
    logger.info(
        "%sLoaded indexed persistent cache rank shard %d/%d with %d/%d windows from %s "
        "(source=%.3f GB, elapsed=%.1fs, %.1f win/s, rss=%.2f GiB)",
        prefix,
        rank,
        world_size,
        len(sharded),
        n_windows,
        data_path,
        size_gb,
        elapsed,
        len(sharded) / elapsed,
        get_ram_gb(),
    )
    return sharded


# ----------------------------------------------------------------------------------------------------------------------

def _preload_hybrid_rank_shard(
    *,
    base: IndexedWindowCacheDataset,
    native: IndexedNativeSidecarCacheDataset,
    data_path: Path,
    prefix: str,
) -> Optional[HybridPreloadedRankShardDataset]:
    """Materialize the full native + emb rank shard in host RAM."""

    rank_world = _distributed_rank_world()
    if rank_world is None:
        return None
    rank, world_size = rank_world
    if world_size <= 1:
        return None

    n_windows = len(base)
    if len(native) != n_windows:
        raise ValueError(f"{prefix}Hybrid preload length mismatch: base={n_windows} native={len(native)}.")

    rank_indices = _rank_shard_indices(n_windows=n_windows, rank=rank, world_size=world_size)
    shard_len = len(rank_indices)
    native_dtype = _native_cache_dtype()
    t0 = time.perf_counter()
    logger.info(
        "%sHybrid preload rank shard %d/%d: native+emb=%d/%d (native_dtype=%s) from %s",
        prefix,
        rank,
        world_size,
        shard_len,
        n_windows,
        native_dtype,
        data_path,
    )

    # Preload the bulky native arrays separately before reading the smaller DCT payloads.
    native_windows: list[list[np.ndarray | None]] = []
    native_window_keys: list[tuple[int, int]] = []
    for local_i, source_idx in enumerate(rank_indices, start=1):
        native_shot_id, native_window_index, raw_native = native.get_with_key(int(source_idx))
        native_window_keys.append((native_shot_id, native_window_index))
        native_windows.append(_prepare_native_chunks_for_cache(raw_native))
        del raw_native
        if local_i % _LOG_INTERVAL == 0:
            elapsed = max(time.perf_counter() - t0, 1e-12)
            logger.info(
                "%sHybrid native preload %d/%d: %d/%d windows (%.1f win/s, rss=%.2f GiB)",
                prefix,
                rank,
                world_size,
                local_i,
                shard_len,
                local_i / elapsed,
                get_ram_gb(),
            )

    _release_process_memory()
    logger.info(
        "%sHybrid native preload complete rank %d/%d: windows=%d native_dtype=%s rss=%.2f GiB",
        prefix,
        rank,
        world_size,
        shard_len,
        native_dtype,
        get_ram_gb(),
    )

    # Read DCT rows in the identical local index order to preserve native alignment.
    emb_windows: list[dict[str, Any]] = []
    for local_i, source_idx in enumerate(rank_indices, start=1):
        base_window = dict(base[int(source_idx)])
        base_key = (int(base_window["shot_id"]), int(base_window["window_index"]))
        sidecar_key = native_window_keys[local_i - 1]
        if base_key != sidecar_key:
            raise ValueError(
                f"{prefix}Hybrid context-native key mismatch at global idx={source_idx}: "
                f"base={base_key}, sidecar={sidecar_key}."
            )
        emb_windows.append(base_window)
        if local_i % _LOG_INTERVAL == 0 or local_i == shard_len:
            elapsed = max(time.perf_counter() - t0, 1e-12)
            logger.info(
                "%sHybrid emb preload %d/%d: %d/%d windows (%.1f win/s, rss=%.2f GiB)",
                prefix,
                rank,
                world_size,
                local_i,
                shard_len,
                local_i / elapsed,
                get_ram_gb(),
            )

    elapsed = max(time.perf_counter() - t0, 1e-12)
    hybrid = HybridPreloadedRankShardDataset(
        emb_windows=emb_windows,
        rank_indices=rank_indices,
        native_windows=native_windows,
        data_path=data_path,
        rank=rank,
        world_size=world_size,
        n_global_windows=n_windows,
    )

    size_gb = (data_path.stat().st_size + native.data_path.stat().st_size) / (1024**3)
    logger.info(
        "%sLoaded hybrid cache rank shard %d/%d: windows=%d native_dtype=%s "
        "(source=%.3f GB, elapsed=%.1fs, rss=%.2f GiB)",
        prefix,
        rank,
        world_size,
        len(hybrid),
        native_dtype,
        size_gb,
        elapsed,
        get_ram_gb(),
    )
    return hybrid


def _preload_indexed_cache_all(
    *,
    dataset: IndexedWindowCacheDataset,
    data_path: Path,
    prefix: str,
) -> "WindowCachedDataset":
    """
    Materialize the full indexed cache for single-process runs that should avoid lazy sqlite access.

    Single-process full preload trades host memory for avoiding per-batch
    SQLite reads. The returned window dataset preserves source storage order
    and the original emitted per-window dict contract.
    """

    n_windows = len(dataset)
    t0 = time.perf_counter()
    logger.info("%sPreloading indexed persistent cache from %s (%d windows)", prefix, data_path, n_windows)

    windows: list[dict[str, Any]] = []
    for idx in range(n_windows):
        windows.append(dataset[idx])
        loaded = idx + 1
        if loaded % _LOG_INTERVAL == 0:
            elapsed = max(time.perf_counter() - t0, 1e-12)
            logger.info(
                "%sIndexed cache preload: %d/%d windows (%.1f win/s, rss=%.2f GiB)",
                prefix,
                loaded,
                n_windows,
                loaded / elapsed,
                get_ram_gb(),
            )

    elapsed = max(time.perf_counter() - t0, 1e-12)
    preloaded = WindowCachedDataset(windows=windows)
    setattr(preloaded, "indexed_preloaded", True)
    setattr(preloaded, "indexed_source_path", str(data_path))

    size_gb = data_path.stat().st_size / (1024**3)
    logger.info(
        "%sLoaded indexed persistent cache with %d tokenized windows from %s "
        "(source=%.3f GB, preloaded, elapsed=%.1fs, %.1f win/s, rss=%.2f GiB)",
        prefix,
        len(preloaded),
        data_path,
        size_gb,
        elapsed,
        len(preloaded) / elapsed,
        get_ram_gb(),
    )
    return preloaded


# ----------------------------------------------------------------------------------------------------------------------
def _load_legacy_pkl_persistent_cache(cfg: Mapping[str, Any], *, prefix: str) -> Optional["WindowCachedDataset"]:
    """Load a legacy pickle persistent cache if present and valid."""

    data_path, meta_path = _persistent_cache_paths(cfg=cfg)
    if (not data_path.is_file()) or (not meta_path.is_file()):
        logger.info("%sLegacy persistent cache miss: %s", prefix, data_path)
        return None

    t0 = time.perf_counter()
    try:
        with data_path.open("rb") as f:
            payload = pickle.load(f)
    except Exception as e:
        logger.warning("%sLegacy persistent cache load failed for %s: %s: %s", prefix, data_path, type(e).__name__, e)
        return None

    if not isinstance(payload, dict):
        logger.warning("%sLegacy persistent cache ignored: unexpected payload type %s", prefix, type(payload).__name__)
        return None

    if payload.get("format_version") != _PERSISTENT_CACHE_FORMAT_VERSION:
        logger.warning(
            "%sLegacy persistent cache ignored: format_version=%r expected=%r",
            prefix,
            payload.get("format_version"),
            _PERSISTENT_CACHE_FORMAT_VERSION,
        )
        return None

    windows = payload.get("windows")
    if not isinstance(windows, list):
        logger.warning("%sLegacy persistent cache ignored: payload['windows'] is %s", prefix, type(windows).__name__)
        return None

    elapsed = max(time.perf_counter() - t0, 1e-12)
    size_gb = data_path.stat().st_size / (1024**3)
    logger.warning(
        "%sLoaded legacy pickle persistent cache %s (%.3f GB). New runs write indexed SQLite only.",
        prefix,
        data_path,
        size_gb,
    )
    logger.info(
        "%sLoaded %d tokenized windows from legacy persistent cache %s (elapsed=%.1fs, %.1f win/s)",
        prefix,
        len(windows),
        data_path,
        elapsed,
        len(windows) / elapsed,
    )
    return WindowCachedDataset(windows=windows)


# ----------------------------------------------------------------------------------------------------------------------
def _load_indexed_native_sidecar_cache(
    cfg: Mapping[str, Any],
    *,
    prefix: str,
    n_windows: int,
) -> Optional[IndexedNativeSidecarCacheDataset]:
    """Load an indexed native sidecar cache if present and valid."""

    data_path, meta_path = _indexed_native_sidecar_paths(cfg=cfg)
    if (not data_path.is_file()) or (not meta_path.is_file()):
        logger.info("%sIndexed native sidecar cache miss: %s", prefix, data_path)
        return None

    try:
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        if int(meta.get("indexed_native_sidecar_format_version", -1)) != _INDEXED_NATIVE_SIDECAR_FORMAT_VERSION:
            logger.warning(
                "%sIndexed native sidecar ignored: indexed_native_sidecar_format_version=%r expected=%r",
                prefix,
                meta.get("indexed_native_sidecar_format_version"),
                _INDEXED_NATIVE_SIDECAR_FORMAT_VERSION,
            )
            return None
        expected_base_key = _indexed_cache_key(cfg, for_write=False)
        stored_base_key = str(meta.get("base_key") or "")
        selected_base_key = data_path.name.removesuffix(".native.sqlite")
        if stored_base_key != selected_base_key:
            raise ValueError(
                f"Context-native sidecar base_key={stored_base_key!r} does not match its filename key "
                f"{selected_base_key!r}."
            )
        if stored_base_key != str(expected_base_key):
            # A cache-key formula change can leave two byte-equivalent DCT bases under different names.  The
            # resolver deliberately permits a context-native sidecar from such a semantic duplicate.
            # Alignment remains strict: the
            # semantic resolver matches task/phase/split/selection/length, and every merged row verifies its
            # (shot_id, window_index) against the selected DCT base before exposing native_chunks.
            logger.warning(
                "%sReusing context-native sidecar across semantic DCT cache aliases: base=%s native_base=%s; "
                "row keys remain strictly verified on access",
                prefix,
                str(expected_base_key)[:16],
                stored_base_key[:16],
            )
        expected_dtype = np.dtype(_native_cache_dtype()).name
        stored_dtype_raw = meta.get("native_dtype")
        if stored_dtype_raw is None:
            raise ValueError(
                "Context-native sidecar metadata is missing native_dtype; refusing to reuse a legacy sidecar whose "
                "actual RAM dtype is ambiguous. Convert it explicitly to FP16 first."
            )
        stored_dtype = np.dtype(str(stored_dtype_raw)).name
        if stored_dtype != expected_dtype:
            raise ValueError(
                f"Context-native sidecar native_dtype={stored_dtype!r}, expected={expected_dtype!r}. "
                "Convert the sidecar instead of relying on a preload-time implicit cast."
            )
        sidecar_n = int(meta.get("n_windows", 0))
        if sidecar_n != int(n_windows):
            logger.warning(
                "%sIndexed native sidecar ignored: n_windows=%d expected=%d",
                prefix,
                sidecar_n,
                int(n_windows),
            )
            return None
        return IndexedNativeSidecarCacheDataset(data_path=data_path, n_windows=sidecar_n)
    except Exception as e:
        raise RuntimeError(
            f"{prefix}Context-native sidecar validation failed for {data_path}: {type(e).__name__}: {e}"
        ) from e


# ----------------------------------------------------------------------------------------------------------------------
def _load_indexed_output_native_sidecar_cache(
    cfg: Mapping[str, Any],
    *,
    prefix: str,
    n_windows: int,
) -> Optional[IndexedOutputNativeSidecarCacheDataset]:
    """
    Load and strictly validate the native-output overlay for a resolved DCT base cache.

    Resolve the output-native SQLite and metadata paths from the selected
    base cache key. Validate format version, expected row count, base key,
    the exact native-coordinate contract and ordered physical key hash.
    A validation signature includes file identity and these expectations;
    reuse an existing matching signature or verify rows once under a lock.
    Return the lazy reader if valid, None for a missing pair of files, or
    raise for malformed/incompatible artifacts.
    """

    data_path, meta_path = _indexed_output_native_sidecar_paths(cfg)
    if (not data_path.is_file()) or (not meta_path.is_file()):
        logger.info("%sIndexed output-native sidecar cache miss: %s", prefix, data_path)
        return None

    expected_contract = _validated_output_native_contract(cfg["output_native_contract"])
    expected_base_key = _indexed_cache_key(cfg, for_write=False)
    try:
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        if int(meta.get("indexed_output_native_sidecar_format_version", -1)) != (
            _INDEXED_OUTPUT_NATIVE_SIDECAR_FORMAT_VERSION
        ):
            raise ValueError(
                "indexed_output_native_sidecar_format_version="
                f"{meta.get('indexed_output_native_sidecar_format_version')!r}, "
                f"expected={_INDEXED_OUTPUT_NATIVE_SIDECAR_FORMAT_VERSION}."
            )
        if int(meta.get("n_windows", -1)) != int(n_windows):
            raise ValueError(f"n_windows={meta.get('n_windows')!r}, expected={int(n_windows)}.")
        if str(meta.get("resolved_base_key") or "") != str(expected_base_key):
            raise ValueError(
                f"resolved_base_key={meta.get('resolved_base_key')!r}, expected={expected_base_key!r}."
            )
        stored_contract = _validated_output_native_contract(meta.get("output_native_contract") or {})
        if stored_contract != expected_contract:
            raise ValueError("output_native_contract does not match the active SignalSpec contract.")
        if not str(meta.get("window_key_hash") or ""):
            raise ValueError("window_key_hash is missing.")

        validation_signature = _output_native_validation_signature(
            data_path=data_path,
            meta_path=meta_path,
            n_windows=int(n_windows),
            resolved_base_key=str(expected_base_key),
            contract_hash=str(expected_contract["hash"]),
            window_key_hash=str(meta["window_key_hash"]),
        )
        validation_signature_key = _output_native_validation_signature_key(validation_signature)
        if isinstance(cfg, dict) and cfg.get("_validated_output_native_sidecar") == validation_signature_key:
            return IndexedOutputNativeSidecarCacheDataset(
                data_path=data_path,
                contract=expected_contract,
                n_windows=int(n_windows),
            )
        validation_signature_key = _ensure_output_native_sidecar_validated_once(
            data_path=data_path,
            signature=validation_signature,
            prefix=prefix,
            publisher_attested=_output_native_atomic_publication_is_attested(
                data_path=data_path,
                meta_path=meta_path,
                meta=meta,
            ),
        )
        if isinstance(cfg, dict):
            cfg["_validated_output_native_sidecar"] = validation_signature_key
        return IndexedOutputNativeSidecarCacheDataset(
            data_path=data_path,
            contract=expected_contract,
            n_windows=int(n_windows),
        )
    except Exception as e:
        raise RuntimeError(
            f"{prefix}Output-native sidecar validation failed for {data_path}: {type(e).__name__}: {e}"
        ) from e


# ----------------------------------------------------------------------------------------------------------------------
def _apply_indexed_cache_preload(
    dataset: Dataset,
    *,
    data_path: Path,
    prefix: str,
) -> Dataset:
    """Optionally preload an indexed cache dataset into RAM."""

    if _indexed_cache_preload_rank_shard_enabled():
        sharded_dataset = _preload_indexed_cache_rank_shard(dataset=dataset, data_path=data_path, prefix=prefix)
        if sharded_dataset is not None:
            return sharded_dataset  # type: ignore[return-value]

    if _indexed_cache_preload_all_enabled():
        return _preload_indexed_cache_all(dataset=dataset, data_path=data_path, prefix=prefix)  # type: ignore[return-value]

    return dataset


# ----------------------------------------------------------------------------------------------------------------------
def _load_merged_indexed_persistent_cache(
    cfg: Mapping[str, Any],
    *,
    prefix: str,
    split_name: str | None = None,
) -> Optional[Dataset]:
    """Load base emb cache merged with its native sidecar."""

    # This merged reader starts from the reusable base and resolves its aligned native-context sidecar.
    data_path, meta_path = _indexed_cache_paths(cfg=cfg, for_write=False)
    if (not data_path.is_file()) or (not meta_path.is_file()):
        return None

    t0 = time.perf_counter()
    try:
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        if int(meta.get("indexed_format_version", -1)) != _INDEXED_CACHE_FORMAT_VERSION:
            return None
        base = IndexedWindowCacheDataset(data_path=data_path, n_windows=int(meta.get("n_windows", 0)))
        native = _load_indexed_native_sidecar_cache(cfg=cfg, prefix=prefix, n_windows=len(base))
        if native is None:
            return None
    except Exception as e:
        logger.warning("%sMerged indexed cache load failed for %s: %s: %s", prefix, data_path, type(e).__name__, e)
        return None

    # Account for both payload files when choosing between a lazy reader and in-memory preloads.
    n_windows = len(base)
    cache_size_bytes = _indexed_merged_cache_size_bytes(cfg=cfg)
    if _should_use_lazy_indexed_cache(
        split_name=split_name,
        n_windows=n_windows,
        cache_size_bytes=cache_size_bytes,
    ):
        merged = NativeMergedIndexedWindowCacheDataset(base, native)
        elapsed = max(time.perf_counter() - t0, 1e-12)
        native_path, _ = _indexed_native_sidecar_paths(cfg=cfg)
        _log_lazy_indexed_cache(
            prefix=prefix,
            split_name=split_name,
            n_windows=n_windows,
            cache_size_bytes=cache_size_bytes,
            data_path=data_path,
            elapsed=elapsed,
            native_path=native_path,
        )
        return merged

    if _hybrid_cache_preload_enabled() and _indexed_cache_preload_rank_shard_enabled():
        hybrid = _preload_hybrid_rank_shard(
            base=base,
            native=native,
            data_path=data_path,
            prefix=prefix,
        )
        if hybrid is None:
            merged = NativeMergedIndexedWindowCacheDataset(base, native)
            merged = _apply_indexed_cache_preload(merged, data_path=data_path, prefix=prefix)
        else:
            merged = hybrid
    elif _use_full_merged_preload(split_name=split_name, n_windows=n_windows):
        merged = NativeMergedIndexedWindowCacheDataset(base, native)
        merged = _apply_indexed_cache_preload(merged, data_path=data_path, prefix=prefix)
    elif _indexed_cache_preload_rank_shard_enabled():
        merged = NativeMergedIndexedWindowCacheDataset(base, native)
        merged = _apply_indexed_cache_preload(merged, data_path=data_path, prefix=prefix)
    else:
        merged = NativeMergedIndexedWindowCacheDataset(base, native)

    elapsed = max(time.perf_counter() - t0, 1e-12)
    native_path, _ = _indexed_native_sidecar_paths(cfg=cfg)
    size_gb = (data_path.stat().st_size + native_path.stat().st_size) / (1024**3)
    logger.info(
        "%sLoaded merged indexed cache with %d windows from %s + %s (%.3f GB, elapsed=%.2fs)",
        prefix,
        len(merged),
        data_path,
        native_path.name,
        size_gb,
        elapsed,
    )
    return merged


def _load_output_native_merged_indexed_cache(
    cfg: Mapping[str, Any],
    *,
    prefix: str,
    split_name: str | None,
    lazy_native_stream: IterableDataset | None = None,
) -> Dataset:
    """Load a reusable DCT base and overlay the required native-output sidecar."""

    data_path, meta_path = _indexed_cache_paths(cfg=cfg, for_write=False)
    if (not data_path.is_file()) or (not meta_path.is_file()):
        raise RuntimeError(f"{prefix}DCT base cache is unavailable for native-output overlay: {data_path}.")
    with meta_path.open("r", encoding="utf-8") as f:
        base_meta = json.load(f)
    if int(base_meta.get("indexed_format_version", -1)) != _INDEXED_CACHE_FORMAT_VERSION:
        raise RuntimeError(f"{prefix}Unsupported DCT base cache format in {meta_path}.")
    # Only a DCT-base cache is valid for replacement by this native-output sidecar.
    if str(base_meta.get("output_space", "dct") or "dct").strip().lower() != "dct":
        raise RuntimeError(
            f"{prefix}Native output requires a DCT-semantic base cache, got "
            f"output_space={base_meta.get('output_space')!r} in {meta_path}."
        )

    base: Dataset = IndexedWindowCacheDataset(data_path=data_path, n_windows=int(base_meta.get("n_windows", 0)))
    n_windows = len(base)
    if bool(cfg.get("lazy_native_chunks", False)):
        if lazy_native_stream is None:
            raise RuntimeError(f"{prefix}lazy_native_chunks requires a TokaMark native stream.")
        base = LazyNativeMergedIndexedWindowCacheDataset(
            base,  # type: ignore[arg-type]
            _ShotNativeWindowCache(lazy_native_stream, max_shots=_lazy_native_shot_cache_size()),
        )
    elif bool(cfg.get("keep_native_chunks", False)):
        native = _load_indexed_native_sidecar_cache(cfg=cfg, prefix=prefix, n_windows=n_windows)
        if native is None:
            raise RuntimeError(f"{prefix}Context-native sidecar is required but unavailable.")
        base = NativeMergedIndexedWindowCacheDataset(base, native)  # type: ignore[arg-type]

    output_native = _load_indexed_output_native_sidecar_cache(
        cfg=cfg,
        prefix=prefix,
        n_windows=n_windows,
    )
    if output_native is None:
        raise RuntimeError(f"{prefix}Output-native sidecar is required but unavailable.")
    merged: Dataset = OutputNativeMergedIndexedWindowCacheDataset(base, output_native)

    cache_size_bytes = _indexed_merged_cache_size_bytes(cfg)
    if bool(cfg.get("lazy_native_chunks", False)) or _should_use_lazy_indexed_cache(
        split_name=split_name,
        n_windows=n_windows,
        cache_size_bytes=cache_size_bytes,
    ):
        elapsed = 0.0
        output_path, _ = _indexed_output_native_sidecar_paths(cfg)
        _log_lazy_indexed_cache(
            prefix=prefix,
            split_name=split_name,
            n_windows=n_windows,
            cache_size_bytes=cache_size_bytes,
            data_path=data_path,
            elapsed=elapsed,
            native_path=output_path,
        )
        return merged

    # Compose every sidecar before DDP sharding/preload so local indices can never be mistaken for global indices.
    merged = _apply_indexed_cache_preload(merged, data_path=data_path, prefix=prefix)
    output_path, _ = _indexed_output_native_sidecar_paths(cfg)
    logger.info(
        "%sLoaded DCT base + output-native overlay with %d windows from %s + %s",
        prefix,
        len(merged),
        data_path,
        output_path.name,
    )
    return merged


# ----------------------------------------------------------------------------------------------------------------------
def _indexed_emb_cache_exists(cfg: Mapping[str, Any]) -> bool:
    data_path, meta_path = _indexed_cache_paths(cfg=cfg, for_write=False)
    return data_path.is_file() and meta_path.is_file()


# ----------------------------------------------------------------------------------------------------------------------
def _indexed_native_sidecar_exists(cfg: Mapping[str, Any]) -> bool:
    data_path, meta_path = _indexed_native_sidecar_paths(cfg=cfg, for_write=False)
    return data_path.is_file() and meta_path.is_file()


def _indexed_output_native_sidecar_exists(cfg: Mapping[str, Any]) -> bool:
    data_path, meta_path = _indexed_output_native_sidecar_paths(cfg)
    return data_path.is_file() and meta_path.is_file()


# ----------------------------------------------------------------------------------------------------------------------
def _persistent_split_cache_is_complete(cfg: Mapping[str, Any]) -> bool:
    """Return True when the on-disk indexed emb (+ optional native) cache is ready."""

    if not bool(cfg.get("enable", False)):
        return True
    if not _indexed_emb_cache_exists(cfg):
        return False
    # Completeness depends on which sidecars the caller actually needs, not just the existence of a base file.
    if _persistent_cache_wants_native_sidecar_on_disk(cfg) and not _indexed_native_sidecar_exists(cfg):
        return False
    if _persistent_cache_wants_output_native_sidecar(cfg) and not _indexed_output_native_sidecar_exists(cfg):
        return False
    if _persistent_cache_wants_output_native_sidecar(cfg):
        _base_path, base_meta_path = _indexed_cache_paths(cfg=cfg, for_write=False)
        with base_meta_path.open("r", encoding="utf-8") as f:
            base_meta = json.load(f)
        if _load_indexed_output_native_sidecar_cache(
            cfg=cfg,
            prefix="cache completeness | ",
            n_windows=int(base_meta.get("n_windows", 0)),
        ) is None:
            return False
    return True


# ----------------------------------------------------------------------------------------------------------------------
def persistent_split_cache_is_complete_on_disk(cfg: Mapping[str, Any]) -> bool:
    """Public wrapper: primary/explicit-alias emb cache and every required sidecar are complete."""

    return _persistent_split_cache_is_complete(cfg)


# ----------------------------------------------------------------------------------------------------------------------
def load_persistent_split_cache(
    *,
    persistent_cache: Mapping[str, Any] | None,
    split_name: str | None = None,
    lazy_native_stream: IterableDataset | None = None,
) -> Dataset:
    """
    Load a complete on-disk persistent split cache into RAM (with optional DDP shard preload).

    Parameters
    ----------
    persistent_cache : Mapping
        Resolved split key/path and options selecting overlays and preload.
    split_name : str or None
        Split label used for logs and preload policy.
    lazy_native_stream : IterableDataset or None
        Native-window provider required by the lazy hydration variant.

    Returns a map-style Dataset suitable for MMTCollate; depending on policy
    it may be backed by SQLite, host RAM or a rank-local preload. The base
    and requested overlays must already be complete. The function does not
    silently reconstruct missing data or reinterpret DCT vectors as raw
    native targets.
    """

    persistent_cfg = _normalize_persistent_cache_cfg(persistent_cache)
    prefix = f"{split_name} | " if split_name else ""
    if not persistent_cfg.get("enable"):
        raise ValueError(f"{prefix}load_persistent_split_cache requires persistent cache to be enabled.")
    if not _persistent_split_cache_is_complete(persistent_cfg):
        raise RuntimeError(f"{prefix}Persistent cache is incomplete on disk; build caches before loading.")

    if _persistent_cache_wants_output_native_sidecar(persistent_cfg):
        return _load_output_native_merged_indexed_cache(
            cfg=persistent_cfg,
            prefix=prefix,
            split_name=split_name,
            lazy_native_stream=lazy_native_stream,
        )

    if bool(persistent_cfg.get("lazy_native_chunks", False)):
        if lazy_native_stream is None:
            raise RuntimeError(f"{prefix}lazy_native_chunks requires lazy_native_stream (TokaMarkDataset).")
        merged = _load_lazy_native_merged_indexed_persistent_cache(
            cfg=persistent_cfg,
            prefix=prefix,
            split_name=split_name,
            native_stream=lazy_native_stream,
        )
        if merged is None:
            raise RuntimeError(f"{prefix}Failed to load emb cache with lazy native hydration.")
        return merged

    keep_native = bool(persistent_cfg.get("keep_native_chunks", False))
    if keep_native:
        merged = _load_merged_indexed_persistent_cache(cfg=persistent_cfg, prefix=prefix, split_name=split_name)
        if merged is None:
            raise RuntimeError(f"{prefix}Failed to load merged indexed persistent cache.")
        return merged

    cached = _load_persistent_cache(cfg=persistent_cfg, prefix=prefix, split_name=split_name)
    if cached is None:
        raise RuntimeError(f"{prefix}Failed to load indexed persistent cache.")
    return cached


# ----------------------------------------------------------------------------------------------------------------------
def ensure_all_persistent_split_caches_on_disk(jobs: list[Mapping[str, Any]]) -> None:
    """
    Build every split cache on disk before any split is loaded into RAM.

    The caller provides job mappings, each with a stream and cache
    configuration for one split. Complete publication for each split before
    any loader preloads windows into memory, so building a missing split
    does not have to coexist with all other split payloads in RAM.
    """

    if not jobs:
        return

    rank_world = _distributed_rank_world()
    ddp = rank_world is not None and rank_world[1] > 1
    rank = rank_world[0] if rank_world else 0
    world_size = rank_world[1] if rank_world else 1

    # With DDP, rank zero builds missing cache files and other ranks wait for completion.
    if ddp and rank != 0:
        for job in jobs:
            cfg = _normalize_persistent_cache_cfg(job.get("persistent_cache"))
            split_name = job.get("split_name")
            prefix = f"{split_name} | " if split_name else ""
            _wait_for_indexed_cache_files(cfg=cfg, prefix=prefix, rank=rank, world_size=world_size)
        from mmt.utils.distributed import barrier

        barrier()
        return

    for job in jobs:
        ensure_persistent_split_cache_on_disk(
            streaming_dataset=job["streaming_dataset"],
            max_windows=job.get("max_windows"),
            num_workers_cache=int(job.get("num_workers_cache", 0)),
            shuffle_shots=bool(job.get("shuffle_shots", False)),
            seed=int(job.get("seed", 0)),
            dtype=job.get("dtype"),
            split_name=job.get("split_name"),
            prefetch_factor_cache=job.get("prefetch_factor_cache", 1),
            persistent_cache=job.get("persistent_cache"),
            native_sidecar_streaming_dataset=job.get("native_sidecar_streaming_dataset"),
            output_native_sidecar_streaming_dataset=job.get("output_native_sidecar_streaming_dataset"),
        )

    if ddp:
        from mmt.utils.distributed import barrier

        barrier()


def _env_enabled(name: str, *, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _mem_available_bytes() -> int:
    return int(psutil.virtual_memory().available)


def _persistent_cache_payload_paths(cfg: Mapping[str, Any]) -> list[Path]:
    """Return every immutable SQLite payload participating in one split."""

    # Collect the physical cache files that can actually be read by the requested split.
    normalized = _normalize_persistent_cache_cfg(cfg)
    base_path, _ = _indexed_cache_paths(cfg=normalized, for_write=False)
    paths = [base_path]
    if _persistent_cache_wants_native_sidecar_on_disk(normalized):
        native_path, _ = _indexed_native_sidecar_paths(cfg=normalized, for_write=False)
        paths.append(native_path)
    if _persistent_cache_wants_output_native_sidecar(normalized):
        output_path, _ = _indexed_output_native_sidecar_paths(normalized)
        paths.append(output_path)
    return paths


def _prewarm_one_file(path: Path, *, chunk_bytes: int, log_every_bytes: int) -> tuple[Path, int, float]:
    """Sequentially touch a cache file so its pages enter the shared Linux page cache."""

    size = int(path.stat().st_size)
    t0 = time.perf_counter()
    fd = os.open(path, os.O_RDONLY)
    try:
        if hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
            except OSError:
                pass
        touched = 0
        next_log = int(log_every_bytes)
        while True:
            block = os.read(fd, int(chunk_bytes))
            if not block:
                break
            touched += len(block)
            if touched >= next_log:
                elapsed = max(time.perf_counter() - t0, 1e-9)
                logger.info(
                    "Page-cache prewarm %s: %.1f/%.1f GiB (%.2f GiB/s)",
                    path.name,
                    touched / 2**30,
                    size / 2**30,
                    touched / elapsed / 2**30,
                )
                next_log += int(log_every_bytes)
        if touched != size:
            raise RuntimeError(f"Short page-cache prewarm read for {path}: {touched}/{size} bytes")
    finally:
        os.close(fd)
    return path, size, max(time.perf_counter() - t0, 1e-9)


def prewarm_persistent_split_cache_files(jobs: list[Mapping[str, Any]]) -> None:
    """
    Preload complete cache files into shared page cache without object materialization.

    Only rank 0 performs I/O; every DDP rank waits at a barrier before opening the
    lazy SQLite datasets.  File pages are shared and reclaimable, unlike millions
    of rank-private Python/NumPy objects.

    This optional phase reads already-published cache files into the shared
    OS page cache. It does not unpickle payloads into Python window objects
    or mutate cache contents; later readers still resolve individual rows.
    """

    if not jobs or not _env_enabled("GENTOKA_CACHE_PAGE_PREWARM", default=False):
        return

    rank_world = _distributed_rank_world()
    rank = rank_world[0] if rank_world else 0
    ddp = rank_world is not None and rank_world[1] > 1

    if rank == 0:
        unique: dict[tuple[int, int], Path] = {}
        for job in jobs:
            cfg = job.get("persistent_cache") or {}
            for path in _persistent_cache_payload_paths(cfg):
                if not path.is_file():
                    raise FileNotFoundError(f"Cannot prewarm missing persistent-cache payload: {path}")
                st = path.stat()
                unique[(int(st.st_dev), int(st.st_ino))] = path
        paths = sorted(unique.values(), key=lambda p: p.stat().st_size, reverse=True)
        total_bytes = sum(int(path.stat().st_size) for path in paths)
        reserve_gib = float(os.environ.get("GENTOKA_CACHE_PAGE_PREWARM_RESERVE_GIB", "96"))
        reserve_bytes = int(max(0.0, reserve_gib) * 2**30)
        available = _mem_available_bytes()
        if total_bytes + reserve_bytes > available:
            raise MemoryError(
                "Page-cache prewarm budget is unsafe: "
                f"cache={total_bytes / 2**30:.1f} GiB + reserve={reserve_gib:.1f} GiB > "
                f"MemAvailable={available / 2**30:.1f} GiB."
            )

        workers = max(1, int(os.environ.get("GENTOKA_CACHE_PAGE_PREWARM_WORKERS", "3")))
        chunk_mib = max(1, int(os.environ.get("GENTOKA_CACHE_PAGE_PREWARM_CHUNK_MIB", "64")))
        logger.info(
            "Starting shared page-cache prewarm: files=%d total=%.1f GiB workers=%d reserve=%.1f GiB",
            len(paths),
            total_bytes / 2**30,
            workers,
            reserve_gib,
        )
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=min(workers, len(paths)), thread_name_prefix="cache-prewarm") as pool:
            futures = {
                pool.submit(
                    _prewarm_one_file,
                    path,
                    chunk_bytes=chunk_mib * 2**20,
                    log_every_bytes=16 * 2**30,
                ): path
                for path in paths
            }
            for future in as_completed(futures):
                path, size, elapsed = future.result()
                logger.info(
                    "Page-cache prewarm complete: %s %.1f GiB in %.1fs (%.2f GiB/s)",
                    path.name,
                    size / 2**30,
                    elapsed,
                    size / elapsed / 2**30,
                )
        elapsed = max(time.perf_counter() - t0, 1e-9)
        logger.info(
            "Shared page-cache prewarm complete: %.1f GiB in %.1fs (aggregate %.2f GiB/s)",
            total_bytes / 2**30,
            elapsed,
            total_bytes / elapsed / 2**30,
        )

    if ddp:
        from mmt.utils.distributed import barrier

        barrier()


# ----------------------------------------------------------------------------------------------------------------------
def _write_indexed_native_sidecar_cache(
    *,
    native_payloads: list[list[np.ndarray | None]],
    window_keys: list[tuple[int, int]],
    cfg: Mapping[str, Any],
    prefix: str,
) -> None:
    """Write an indexed native sidecar cache aligned with a base emb cache."""

    data_path, meta_path = _indexed_native_sidecar_paths(cfg=cfg)
    cache_dir = data_path.parent
    cache_dir.mkdir(parents=True, exist_ok=True)

    if data_path.exists() and meta_path.exists():
        logger.info("%sIndexed native sidecar already exists, skipping write: %s", prefix, data_path)
        return

    if len(native_payloads) != len(window_keys):
        raise ValueError(
            f"Native sidecar write mismatch: payloads={len(native_payloads)} keys={len(window_keys)}."
        )

    metadata = dict(cfg.get("metadata") or {})
    native_dtype = _native_cache_dtype()
    metadata.update(
        {
            "format_version": _PERSISTENT_CACHE_FORMAT_VERSION,
            "indexed_native_sidecar_format_version": _INDEXED_NATIVE_SIDECAR_FORMAT_VERSION,
            "base_key": _indexed_cache_key(cfg, for_write=False),
            "n_windows": len(native_payloads),
            "native_dtype": str(native_dtype),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )

    batch_size = _indexed_cache_write_batch_size()
    t0 = time.perf_counter()
    fd, tmp_name = tempfile.mkstemp(prefix=f".{data_path.name}.", suffix=".tmp", dir=str(cache_dir))
    os.close(fd)
    tmp_data_path = Path(tmp_name)
    tmp_meta_path = tmp_data_path.with_suffix(tmp_data_path.suffix + ".json")

    try:
        conn = _sqlite_connect_for_write(tmp_data_path)
        try:
            conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            conn.execute(
                "CREATE TABLE native_windows (idx INTEGER PRIMARY KEY, shot_id INTEGER NOT NULL, "
                "window_index INTEGER NOT NULL, payload BLOB NOT NULL)"
            )
            conn.executemany(
                "INSERT INTO metadata(key, value) VALUES (?, ?)",
                [(str(k), json.dumps(v, sort_keys=True, default=str)) for k, v in metadata.items()],
            )
            for start in range(0, len(native_payloads), batch_size):
                chunk_payloads = native_payloads[start : start + batch_size]
                chunk_keys = window_keys[start : start + batch_size]
                conn.executemany(
                    "INSERT INTO native_windows(idx, shot_id, window_index, payload) VALUES (?, ?, ?, ?)",
                    [
                        (
                            start + offset,
                            int(shot_id),
                            int(window_index),
                            sqlite3.Binary(
                                pickle.dumps(
                                    _prepare_native_chunks_for_cache(payload),
                                    protocol=pickle.HIGHEST_PROTOCOL,
                                )
                            ),
                        )
                        for offset, (payload, (shot_id, window_index)) in enumerate(zip(chunk_payloads, chunk_keys))
                    ],
                )
                conn.commit()
            conn.execute("CREATE INDEX IF NOT EXISTS native_windows_idx ON native_windows(idx)")
            conn.commit()
        finally:
            conn.close()

        final_meta = dict(metadata)
        final_meta["sqlite_bytes"] = tmp_data_path.stat().st_size
        with tmp_meta_path.open("w", encoding="utf-8") as f:
            json.dump(final_meta, f, indent=2, sort_keys=True)

        os.replace(tmp_data_path, data_path)
        os.replace(tmp_meta_path, meta_path)
    except Exception:
        tmp_data_path.unlink(missing_ok=True)
        tmp_meta_path.unlink(missing_ok=True)
        raise

    elapsed = max(time.perf_counter() - t0, 1e-12)
    size_gb = data_path.stat().st_size / (1024**3)
    logger.info(
        "%sWrote indexed native sidecar %s (windows=%d, native_dtype=%s, %.3f GB, elapsed=%.1fs, %.1f win/s)",
        prefix,
        data_path,
        len(native_payloads),
        native_dtype,
        size_gb,
        elapsed,
        len(native_payloads) / elapsed,
    )


# ----------------------------------------------------------------------------------------------------------------------
def _build_base_window_alignment(
    base_dataset: IndexedWindowCacheDataset,
    *,
    prefix: str,
) -> tuple[dict[tuple[int, int], int], list[tuple[int, int]], list[int], list[frozenset[int]]]:
    """
    Map window keys to base rows and collect token/output alignment contracts.

    Scan the selected indexed base once, building the mapping from physical
    keys to database row indices plus ordered keys, token-list lengths and
    sets of available output IDs. These sufficient alignment fields let
    both sidecar builders validate their streamed payloads without depending
    on stream order.
    """

    # Map physical window identity to storage order and record the expected token count and output IDs.
    key_to_idx: dict[tuple[int, int], int] = {}
    window_keys: list[tuple[int, int]] = []
    emb_lens: list[int] = []
    output_sid_sets: list[frozenset[int]] = []
    n_windows = len(base_dataset)
    t0 = time.perf_counter()
    for idx in range(n_windows):
        window = base_dataset[idx]
        key = (int(window["shot_id"]), int(window["window_index"]))
        if key in key_to_idx:
            raise ValueError(f"{prefix}Duplicate base cache window key {key} at idx={idx} and idx={key_to_idx[key]}.")
        key_to_idx[key] = idx
        window_keys.append(key)
        emb_lens.append(len(window.get("emb_chunks") or []))
        output_emb = window.get("output_emb")
        if not isinstance(output_emb, Mapping) or not output_emb:
            raise ValueError(f"{prefix}DCT base cache window {key} has no output_emb mapping.")
        output_sid_sets.append(frozenset(int(sid) for sid in output_emb))
        if (idx + 1) % _LOG_INTERVAL == 0:
            elapsed = max(time.perf_counter() - t0, 1e-12)
            logger.info(
                "%sIndexed %d/%d base cache windows for native sidecar alignment (%.1f win/s)",
                prefix,
                idx + 1,
                n_windows,
                (idx + 1) / elapsed,
            )
    return key_to_idx, window_keys, emb_lens, output_sid_sets


# ----------------------------------------------------------------------------------------------------------------------
def _copy_context_native_subset_from_parent(
    *,
    parent: IndexedWindowCacheDataset,
    parent_cfg: Mapping[str, Any],
    subset_cfg: Mapping[str, Any],
    selected_keys: list[tuple[int, int]],
    key_to_idx: Mapping[tuple[int, int], int],
    prefix: str,
) -> bool:
    """Copy selected context-native rows from the explicit full-val parent sidecar."""

    if not _persistent_cache_wants_native_sidecar_on_disk(subset_cfg):
        return False
    if _indexed_native_sidecar_exists(subset_cfg):
        return True

    parent_native_cfg = dict(parent_cfg)
    parent_native_cfg["keep_native_chunks"] = True
    parent_native_cfg["lazy_native_chunks"] = False
    _reset_resolved_cache_key_state(parent_native_cfg)
    if not _indexed_native_sidecar_exists(parent_native_cfg):
        return False

    parent_native = _load_indexed_native_sidecar_cache(
        cfg=parent_native_cfg,
        prefix=prefix,
        n_windows=len(parent),
    )
    if parent_native is None:
        raise RuntimeError(f"{prefix}Explicit parent context-native sidecar exists but failed validation.")

    writer = _NativeSidecarIncrementalWriter(
        cfg=subset_cfg,
        prefix=prefix,
        n_windows=len(selected_keys),
    )
    try:
        for subset_idx, key in enumerate(selected_keys):
            parent_idx = key_to_idx.get(key)
            if parent_idx is None:
                raise ValueError(f"{prefix}Selected context-native window {key} is missing from the parent index.")
            shot_id, window_index, native_chunks = parent_native.get_with_key(parent_idx)
            sidecar_key = (shot_id, window_index)
            if sidecar_key != key:
                raise ValueError(
                    f"{prefix}Parent context-native key mismatch at idx={parent_idx}: "
                    f"base={key}, sidecar={sidecar_key}."
                )
            parent_window = parent[parent_idx]
            parent_base_key = (int(parent_window["shot_id"]), int(parent_window["window_index"]))
            if parent_base_key != key:
                raise ValueError(
                    f"{prefix}Explicit parent base/native alignment mismatch at idx={parent_idx}: "
                    f"base={parent_base_key}, native={key}."
                )
            emb_chunks = parent_window.get("emb_chunks") or []
            if len(native_chunks) != len(emb_chunks):
                raise ValueError(
                    f"{prefix}Parent context-native token mismatch for {key}: "
                    f"native={len(native_chunks)}, emb={len(emb_chunks)}."
                )
            writer.append(
                idx=subset_idx,
                shot_id=key[0],
                window_index=key[1],
                native_chunks=native_chunks,
            )
        writer.finalize()
    except Exception:
        writer.abort()
        raise
    logger.info(
        "%sCopied %d context-native rows from explicit parent_key=%s into stratified subset sidecar",
        prefix,
        len(selected_keys),
        parent_cfg["key"],
    )
    return True


def _copy_existing_subset_context_native_from_parent(
    *,
    subset_cfg: Mapping[str, Any],
    prefix: str,
) -> bool:
    """Hydrate an existing subset base from its explicit full-parent native sidecar, if available."""

    parent_key = subset_cfg.get("parent_key")
    if not parent_key or not subset_cfg.get("window_selection"):
        return False
    if not _persistent_cache_wants_native_sidecar_on_disk(subset_cfg):
        return False
    if _indexed_native_sidecar_exists(subset_cfg):
        return True

    subset = _open_indexed_base_cache_dataset(subset_cfg, prefix=prefix)
    if subset is None:
        return False

    parent_cfg = dict(subset_cfg)
    parent_cfg["key"] = str(parent_key)
    parent_cfg["legacy_lookup_keys"] = []
    parent_cfg.pop("window_selection", None)
    parent_cfg.pop("parent_key", None)
    parent_cfg["output_native_sidecar"] = False
    parent_cfg.pop("output_native_contract", None)
    _reset_resolved_cache_key_state(parent_cfg)
    parent = _open_indexed_base_cache_dataset(parent_cfg, prefix=prefix)
    if parent is None:
        return False

    parent_native_cfg = dict(parent_cfg)
    parent_native_cfg["keep_native_chunks"] = True
    parent_native_cfg["lazy_native_chunks"] = False
    _reset_resolved_cache_key_state(parent_native_cfg)
    if not _indexed_native_sidecar_exists(parent_native_cfg):
        return False

    _subset_key_to_idx, subset_keys, _subset_emb_lens, _subset_output_sids = _build_base_window_alignment(
        subset, prefix=prefix
    )
    selected_key_set = set(subset_keys)
    parent_native_path, _parent_native_meta = _indexed_native_sidecar_paths(parent_native_cfg)
    parent_key_to_idx: dict[tuple[int, int], int] = {}
    first_parent_idx: int | None = None
    last_parent_idx: int | None = None
    parent_row_count = 0
    conn = sqlite3.connect(f"file:{parent_native_path}?mode=ro", uri=True)
    try:
        for raw_idx, raw_shot_id, raw_window_index in conn.execute(
            "SELECT idx, shot_id, window_index FROM native_windows ORDER BY idx"
        ):
            idx = int(raw_idx)
            if first_parent_idx is None:
                first_parent_idx = idx
            last_parent_idx = idx
            parent_row_count += 1
            key = (int(raw_shot_id), int(raw_window_index))
            if key not in selected_key_set:
                continue
            if key in parent_key_to_idx:
                raise ValueError(
                    f"{prefix}Duplicate parent context-native key {key} at idx={idx} "
                    f"and idx={parent_key_to_idx[key]}."
                )
            parent_key_to_idx[key] = idx
    finally:
        conn.close()
    if parent_row_count != len(parent):
        raise ValueError(
            f"{prefix}Parent context-native row count mismatch: "
            f"native={parent_row_count}, emb={len(parent)}."
        )
    if first_parent_idx != 0 or last_parent_idx != len(parent) - 1:
        raise ValueError(
            f"{prefix}Parent context-native idx coverage mismatch: "
            f"range={first_parent_idx}..{last_parent_idx}, expected=0..{len(parent)-1}."
        )
    if len(parent_key_to_idx) != len(selected_key_set):
        missing = sorted(selected_key_set.difference(parent_key_to_idx))[:5]
        raise ValueError(
            f"{prefix}Explicit parent context-native sidecar is missing "
            f"{len(selected_key_set) - len(parent_key_to_idx)} subset keys (examples={missing})."
        )
    return _copy_context_native_subset_from_parent(
        parent=parent,
        parent_cfg=parent_cfg,
        subset_cfg=subset_cfg,
        selected_keys=subset_keys,
        key_to_idx=parent_key_to_idx,
        prefix=prefix,
    )


# ----------------------------------------------------------------------------------------------------------------------
def _extract_indexed_subset_from_parent_cache(
    *,
    parent_cfg: Mapping[str, Any],
    subset_cfg: Mapping[str, Any],
    window_selection: Mapping[str, Any],
    prefix: str,
) -> None:
    """Write a stratified subset emb cache by copying windows from a parent indexed cache."""

    from mmt.data.val_window_selection import (
        scan_indexed_cache_windows_by_shot,
        select_stratified_per_shot_windows,
    )

    parent = _open_indexed_base_cache_dataset(parent_cfg, prefix=prefix)
    if parent is None:
        raise RuntimeError(f"{prefix}Parent indexed emb cache is unavailable for subset extraction.")

    parent_path, _ = _indexed_cache_paths(cfg=parent_cfg)
    logger.info(
        "%sBuilding stratified subset emb cache from parent %s (%d windows)",
        prefix,
        parent_path.name,
        len(parent),
    )

    windows_by_shot, key_to_idx = scan_indexed_cache_windows_by_shot(
        parent,
        prefix=prefix,
        logger=logger,
    )
    # Choose validation windows once from the uncapped parent, then copy matching rows without replaying raw shots.
    selected_keys = select_stratified_per_shot_windows(
        windows_by_shot,
        budget=int(window_selection["budget"]),
        seed=int(window_selection["seed"]),
    )
    if not selected_keys:
        raise RuntimeError(f"{prefix}Stratified val selection produced zero windows.")

    logger.info(
        "%sStratified val selection chose %d/%d windows across %d shots (budget=%d, seed=%d)",
        prefix,
        len(selected_keys),
        len(parent),
        len(windows_by_shot),
        int(window_selection["budget"]),
        int(window_selection["seed"]),
    )

    subset_windows: list[dict[str, Any]] = []
    for key in selected_keys:
        parent_idx = key_to_idx.get(key)
        if parent_idx is None:
            raise ValueError(f"{prefix}Selected window {key} is missing from parent cache {parent_path}.")
        subset_windows.append(parent[parent_idx])

    # Record exact selected keys with the subset metadata so provenance survives parent cache reuse.
    write_cfg = dict(subset_cfg)
    write_meta = dict(write_cfg.get("metadata") or {})
    write_meta["window_selection"] = dict(window_selection)
    write_meta["parent_key"] = str(parent_cfg["key"])
    write_meta["selected_window_keys"] = [[int(s), int(w)] for s, w in selected_keys]
    write_cfg["metadata"] = write_meta
    _write_indexed_persistent_cache(windows=subset_windows, cfg=write_cfg, prefix=prefix)
    _copy_context_native_subset_from_parent(
        parent=parent,
        parent_cfg=parent_cfg,
        subset_cfg=write_cfg,
        selected_keys=selected_keys,
        key_to_idx=key_to_idx,
        prefix=prefix,
    )


# ----------------------------------------------------------------------------------------------------------------------
def _maybe_build_stratified_subset_emb_cache(
    *,
    persistent_cfg: Mapping[str, Any],
    prefix: str,
) -> bool:
    """Materialize a stratified val emb subset from a parent cache when needed.

    On cache hit the fixed subset sqlite (e.g. 3000 windows) is reused and the parent
    val cache is never scanned again.
    """

    window_selection = persistent_cfg.get("window_selection")
    parent_key = persistent_cfg.get("parent_key")
    if not window_selection or not parent_key:
        return False
    if _indexed_emb_cache_exists(persistent_cfg):
        data_path, meta_path = _indexed_cache_paths(cfg=persistent_cfg)
        n_windows = "?"
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                n_windows = json.load(f).get("n_windows", "?")
        except Exception:
            pass
        logger.info(
            "%sStratified val subset emb cache hit (%s, n_windows=%s); skipping parent selection scan",
            prefix,
            data_path.name,
            n_windows,
        )
        return False

    parent_cfg = dict(persistent_cfg)
    parent_cfg["key"] = str(parent_key)
    # Remove subset selection from the parent configuration to avoid resolving a capped alias as the full cache.
    parent_cfg.pop("window_selection", None)
    parent_cfg.pop("parent_key", None)
    parent_cfg["keep_native_chunks"] = False
    parent_cfg["output_native_sidecar"] = False
    parent_cfg.pop("output_native_contract", None)
    _reset_resolved_cache_key_state(parent_cfg)
    if not _indexed_emb_cache_exists(parent_cfg):
        return False

    _extract_indexed_subset_from_parent_cache(
        parent_cfg=parent_cfg,
        subset_cfg=persistent_cfg,
        window_selection=window_selection,
        prefix=prefix,
    )
    return True


# ----------------------------------------------------------------------------------------------------------------------
def _ensure_stratified_val_parent_emb_cache(
    *,
    persistent_cfg: Mapping[str, Any],
    streaming_dataset: IterableDataset,
    num_workers_cache: int,
    shuffle_shots: bool,
    seed: int,
    dtype: str | None,
    split_name: str | None,
    prefetch_factor_cache: int | None,
    prefix: str,
) -> None:
    """Build the full-val emb parent cache when a stratified subset emb cache is missing."""

    window_selection = persistent_cfg.get("window_selection")
    parent_key = persistent_cfg.get("parent_key")
    if not window_selection or not parent_key:
        return
    if _indexed_emb_cache_exists(persistent_cfg):
        return

    parent_cfg = dict(persistent_cfg)
    parent_cfg["key"] = str(parent_key)
    parent_cfg.pop("window_selection", None)
    parent_cfg.pop("parent_key", None)
    # Parent is staging for subset extraction; native sidecar is materialized on the subset only.
    parent_cfg["keep_native_chunks"] = False
    parent_cfg["output_native_sidecar"] = False
    parent_cfg.pop("output_native_contract", None)
    _reset_resolved_cache_key_state(parent_cfg)
    if _indexed_emb_cache_exists(parent_cfg):
        return

    logger.info(
        "%sStratified val subset miss: building parent full val emb cache first "
        "(emb-only, parent_key=%s)",
        prefix,
        parent_key,
    )
    ensure_persistent_split_cache_on_disk(
        streaming_dataset=streaming_dataset,
        max_windows=None,
        num_workers_cache=num_workers_cache,
        shuffle_shots=shuffle_shots,
        seed=seed,
        dtype=dtype,
        split_name=split_name,
        prefetch_factor_cache=prefetch_factor_cache,
        persistent_cache=parent_cfg,
        native_sidecar_streaming_dataset=None,
    )


# ----------------------------------------------------------------------------------------------------------------------
class _NativeSidecarIncrementalWriter:
    """
    Stream native sidecar rows to SQLite without holding all payloads in RAM.

    Open a temporary SQLite sidecar, append token-aligned native lists
    together with their physical keys and fixed row indices, and publish
    only on successful finalize. abort discards unfinished temporary state.
    The base cache determines the expected row count.
    """

    def __init__(self, *, cfg: Mapping[str, Any], prefix: str, n_windows: int) -> None:
        self._prefix = prefix
        self._n_windows = int(n_windows)
        self._data_path, self._meta_path = _indexed_native_sidecar_paths(cfg=cfg, for_write=True)
        self._cache_dir = self._data_path.parent
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        if self._data_path.exists() and self._meta_path.exists():
            raise FileExistsError(f"{prefix}Indexed native sidecar already exists: {self._data_path}")

        self._metadata = dict(cfg.get("metadata") or {})
        self._native_dtype = _native_cache_dtype()
        self._metadata.update(
            {
                "format_version": _PERSISTENT_CACHE_FORMAT_VERSION,
                "indexed_native_sidecar_format_version": _INDEXED_NATIVE_SIDECAR_FORMAT_VERSION,
                "base_key": _indexed_cache_key(cfg, for_write=False),
                "n_windows": self._n_windows,
                "native_dtype": str(self._native_dtype),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )

        self._batch_size = _indexed_cache_write_batch_size()
        self._pending: list[tuple[int, int, int, bytes]] = []
        self._n_matched = 0
        self._t0 = time.perf_counter()

        fd, tmp_name = tempfile.mkstemp(prefix=f".{self._data_path.name}.", suffix=".tmp", dir=str(self._cache_dir))
        os.close(fd)
        self._tmp_data_path = Path(tmp_name)
        self._tmp_meta_path = self._tmp_data_path.with_suffix(self._tmp_data_path.suffix + ".json")
        self._conn = _sqlite_connect_for_write(self._tmp_data_path)
        self._conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self._conn.execute(
            "CREATE TABLE native_windows (idx INTEGER PRIMARY KEY, shot_id INTEGER NOT NULL, "
            "window_index INTEGER NOT NULL, payload BLOB NOT NULL)"
        )
        self._conn.executemany(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            [(str(k), json.dumps(v, sort_keys=True, default=str)) for k, v in self._metadata.items()],
        )
        self._conn.commit()

    def append(self, *, idx: int, shot_id: int, window_index: int, native_chunks: list[np.ndarray | None]) -> None:
        """Persist one indexed row with physical shot/window identity and its aligned native array list."""
        self._pending.append(
            (
                int(idx),
                int(shot_id),
                int(window_index),
                pickle.dumps(
                    _prepare_native_chunks_for_cache(native_chunks),
                    protocol=pickle.HIGHEST_PROTOCOL,
                ),
            )
        )
        self._n_matched += 1
        if len(self._pending) >= self._batch_size:
            self._flush_pending()

    def _flush_pending(self) -> None:
        if not self._pending:
            return
        self._conn.executemany(
            "INSERT INTO native_windows(idx, shot_id, window_index, payload) VALUES (?, ?, ?, ?)",
            [(idx, shot_id, window_index, sqlite3.Binary(payload)) for idx, shot_id, window_index, payload in self._pending],
        )
        self._conn.commit()
        self._pending.clear()

    def finalize(self) -> None:
        """Validate row coverage and publish the completed sidecar with metadata."""
        self._flush_pending()
        row = self._conn.execute("SELECT COUNT(*), MIN(idx), MAX(idx) FROM native_windows").fetchone()
        count, min_idx, max_idx = int(row[0]), int(row[1] or 0), int(row[2] or -1)
        if count != self._n_windows or min_idx != 0 or max_idx != self._n_windows - 1:
            raise RuntimeError(
                f"{self._prefix}Native sidecar materialization incomplete: wrote {count}/{self._n_windows} windows "
                f"(idx range={min_idx}..{max_idx})."
            )
        self._conn.execute("CREATE INDEX IF NOT EXISTS native_windows_idx ON native_windows(idx)")
        self._conn.commit()
        self._conn.close()
        self._conn = None  # type: ignore[assignment]

        final_meta = dict(self._metadata)
        final_meta["sqlite_bytes"] = self._tmp_data_path.stat().st_size
        with self._tmp_meta_path.open("w", encoding="utf-8") as f:
            json.dump(final_meta, f, indent=2, sort_keys=True)

        os.replace(self._tmp_data_path, self._data_path)
        os.replace(self._tmp_meta_path, self._meta_path)

        elapsed = max(time.perf_counter() - self._t0, 1e-12)
        size_gb = self._data_path.stat().st_size / (1024**3)
        logger.info(
            "%sWrote indexed native sidecar %s (windows=%d, native_dtype=%s, %.3f GB, elapsed=%.1fs, %.1f win/s)",
            self._prefix,
            self._data_path,
            self._n_windows,
            self._native_dtype,
            size_gb,
            elapsed,
            self._n_windows / elapsed,
        )

    def abort(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]
        self._tmp_data_path.unlink(missing_ok=True)
        self._tmp_meta_path.unlink(missing_ok=True)


# ----------------------------------------------------------------------------------------------------------------------
def _materialize_native_sidecar_from_streaming(  # NOSONAR
    *,
    base_dataset: IndexedWindowCacheDataset,
    streaming_dataset: IterableDataset,
    max_windows: int | None,
    num_workers_cache: int,
    dtype: str | None,
    split_name: str | None,
    prefetch_factor_cache: int | None,
    persistent_cfg: Mapping[str, Any],
    prefix: str,
    load_into_memory: bool = True,
) -> Dataset | None:
    """
    Materialize only the native sidecar for an existing emb cache.

    The base dataset determines each target row index and expected token
    list length. Match the native-retaining stream by (shot_id,window_index);
    skip source windows excluded from the base roster and verify that the
    native list aligns one-to-one with cached context tokens. The incremental
    writer avoids holding an entire sidecar in RAM. On success publish the
    sidecar and optionally reload the merged dataset; abort on errors.
    """

    dtype_np = _normalize_cache_dtype(dtype)
    prefetch_factor_i = _normalize_cache_prefetch_factor(prefetch_factor_cache)
    worker_cast = (int(num_workers_cache) > 0) and (dtype_np is not None)
    main_cast = (not worker_cast) and (dtype_np is not None)

    n_windows = len(base_dataset)
    # Native reconstruction follows physical identities because stream order may differ from cached row order.
    key_to_idx, _window_keys, emb_lens, _output_sid_sets = _build_base_window_alignment(
        base_dataset, prefix=prefix
    )

    def _iter_windows() -> Iterable[dict[str, Any]]:
        if num_workers_cache > 0:
            batched_dataset = _ShotBatchedIterableDataset(base_iterable=streaming_dataset, dtype_np=dtype_np)
            loader = DataLoader(
                dataset=batched_dataset,
                batch_size=1,
                num_workers=int(num_workers_cache),
                collate_fn=_cache_collate_identity,
                prefetch_factor=prefetch_factor_i,
                persistent_workers=False,
            )
            for window_list in loader:
                for window in window_list:
                    yield window
        else:
            yield from streaming_dataset

    logger.info(
        "%sStarting native sidecar materialization against existing emb cache (%d windows)",
        prefix,
        n_windows,
    )

    # Keep the sidecar writer incremental so large native arrays need not accumulate in RAM.
    writer = _NativeSidecarIncrementalWriter(cfg=persistent_cfg, prefix=prefix, n_windows=n_windows)
    t0 = time.perf_counter()
    n_seen = 0
    n_matched = 0
    try:
        for n, window in enumerate(_iter_windows(), start=1):
            if main_cast and dtype_np is not None:
                _cast_window_embeddings_inplace(window, dtype=dtype_np)

            key = (int(window["shot_id"]), int(window["window_index"]))
            idx = key_to_idx.get(key)
            if idx is None:
                continue

            native_chunks = _extract_native_chunks_from_window(window)
            if native_chunks is None:
                raise ValueError(f"{prefix}Streaming window {key} did not produce native_chunks.")

            base_emb_len = emb_lens[idx]
            if len(native_chunks) != base_emb_len:
                raise ValueError(
                    f"{prefix}Native token mismatch for window {key}: native={len(native_chunks)} emb={base_emb_len}."
                )

            writer.append(idx=idx, shot_id=key[0], window_index=key[1], native_chunks=native_chunks)
            n_matched += 1
            n_seen = n

            if n_matched >= n_windows:
                break

            if n_matched % _LOG_INTERVAL == 0:
                elapsed = max(time.perf_counter() - t0, 1e-12)
                logger.info(
                    "%sMatched %d/%d native sidecar windows so far (streamed=%d, %.1f win/s, RAM: %.3f GB)",
                    prefix,
                    n_matched,
                    n_windows,
                    n_seen,
                    n_matched / elapsed,
                    get_ram_gb(),
                )

        writer.finalize()
    except Exception:
        writer.abort()
        raise

    if n_matched < n_windows:
        raise RuntimeError(
            f"{prefix}Native sidecar materialization incomplete: matched {n_matched}/{n_windows} windows "
            f"after streaming {n_seen} windows."
        )

    if not load_into_memory:
        return None

    merged = _load_merged_indexed_persistent_cache(cfg=persistent_cfg, prefix=prefix, split_name=split_name)
    if merged is None:
        raise RuntimeError(f"{prefix}Native sidecar write succeeded but merged cache reload failed.")
    return merged


def _prepare_output_native_payload(
    output_emb: Mapping[int, Any],
    *,
    contract: Mapping[str, Any] | None = None,
    dims: Mapping[int, int] | None = None,
    window_key: tuple[int, int],
) -> dict[int, np.ndarray]:
    """Validate one native output mapping and canonicalize it to contiguous float32 vectors.

    Windows are allowed to contain a sparse subset of the contract SIDs (same as DCT base
    caches).  Every present SID must still belong to the contract and match its native_dim.
    Full SID equality against the DCT base row is enforced by the materialize/merge path.
    """

    if not isinstance(output_emb, Mapping) or not output_emb:
        raise ValueError(f"Output-native window {window_key} has no output_emb payload.")
    if dims is None:
        if contract is None:
            raise ValueError("Output-native payload validation requires contract or dims.")
        validated = _validated_output_native_contract(contract)
        dims = {int(item["sid"]): int(item["native_dim"]) for item in validated["signals"]}
    target_dtype = np.dtype(contract["dtype"]) if contract is not None else np.dtype(np.float32)
    payload: dict[int, np.ndarray] = {}
    for raw_sid, raw_arr in output_emb.items():
        sid = int(raw_sid)
        expected_dim = dims.get(sid)
        if expected_dim is None:
            raise ValueError(
                f"Output-native window {window_key} contains unknown sid={sid}; "
                f"contract SIDs={sorted(int(s) for s in dims)}."
            )
        arr = np.asarray(raw_arr)
        if arr.ndim != 1 or int(arr.size) != expected_dim:
            raise ValueError(
                f"Output-native window {window_key} sid={sid} has shape={arr.shape}; "
                f"expected flattened native_dim={expected_dim}."
            )
        payload[sid] = np.ascontiguousarray(arr, dtype=target_dtype)
    return payload


def _window_key_hash(window_keys: Iterable[tuple[int, int]]) -> str:
    # Hash the ordered physical window keys, which may differ from chronological order after cache shuffling.
    digest = hashlib.sha256()
    for shot_id, window_index in window_keys:
        digest.update(f"{int(shot_id)}:{int(window_index)}\n".encode("ascii"))
    return digest.hexdigest()


class _OutputNativeSidecarIncrementalWriter:
    """
    Write a contract-keyed native-output overlay aligned to an immutable DCT base cache.

    The expected_window_keys list comes from the selected immutable DCT
    base. Appended standardized output vectors must satisfy the native-output
    contract and match the expected physical key at their destination row.
    Only a complete set of aligned rows can be finalized for reuse.
    """

    def __init__(
        self,
        *,
        cfg: Mapping[str, Any],
        prefix: str,
        expected_window_keys: list[tuple[int, int]],
    ) -> None:
        self._prefix = prefix
        self._expected_window_keys = list(expected_window_keys)
        self._n_windows = len(self._expected_window_keys)
        if self._n_windows <= 0:
            raise ValueError(f"{prefix}Cannot write an empty output-native sidecar.")
        self._contract = _validated_output_native_contract(cfg["output_native_contract"])
        self._dims = {int(item["sid"]): int(item["native_dim"]) for item in self._contract["signals"]}
        self._dtype = np.dtype(self._contract["dtype"])
        self._data_path, self._meta_path = _indexed_output_native_sidecar_paths(cfg)
        self._cache_dir = self._data_path.parent
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        if self._data_path.exists() and self._meta_path.exists():
            raise FileExistsError(f"{prefix}Indexed output-native sidecar already exists: {self._data_path}")

        self._metadata = dict(cfg.get("metadata") or {})
        self._metadata.update(
            {
                "format_version": _PERSISTENT_CACHE_FORMAT_VERSION,
                "indexed_output_native_sidecar_format_version": _INDEXED_OUTPUT_NATIVE_SIDECAR_FORMAT_VERSION,
                "resolved_base_key": _indexed_cache_key(cfg, for_write=False),
                "n_windows": self._n_windows,
                "window_key_hash": _window_key_hash(self._expected_window_keys),
                "output_native_contract": self._contract,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        self._batch_size = _indexed_cache_write_batch_size()
        self._pending: list[tuple[int, int, int, bytes]] = []
        self._n_matched = 0
        self._t0 = time.perf_counter()

        # Build the new sidecar in a temporary database so readers do not see a partially materialized cache.
        fd, tmp_name = tempfile.mkstemp(prefix=f".{self._data_path.name}.", suffix=".tmp", dir=str(self._cache_dir))
        os.close(fd)
        self._tmp_data_path = Path(tmp_name)
        self._tmp_meta_path = self._tmp_data_path.with_suffix(self._tmp_data_path.suffix + ".json")
        self._conn = _sqlite_connect_for_write(self._tmp_data_path)
        self._conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self._conn.execute(
            "CREATE TABLE output_windows (idx INTEGER PRIMARY KEY, shot_id INTEGER NOT NULL, "
            "window_index INTEGER NOT NULL, payload BLOB NOT NULL)"
        )
        self._conn.executemany(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            [(str(k), json.dumps(v, sort_keys=True, default=str)) for k, v in self._metadata.items()],
        )
        self._conn.commit()

    def append(
        self,
        *,
        idx: int,
        shot_id: int,
        window_index: int,
        output_emb: Mapping[int, Any],
    ) -> None:
        """Validate and serialize one row of sid-keyed native output vectors using the destination key contract."""
        # Validate every native target row against the corresponding physical key before writing it.
        idx = int(idx)
        key = (int(shot_id), int(window_index))
        if idx < 0 or idx >= self._n_windows:
            raise IndexError(f"{self._prefix}Output-native sidecar idx={idx} is out of range.")
        if key != self._expected_window_keys[idx]:
            raise ValueError(
                f"{self._prefix}Output-native alignment mismatch at idx={idx}: "
                f"stream={key}, base={self._expected_window_keys[idx]}."
            )
        payload = _prepare_output_native_payload(
            output_emb,
            contract=self._contract,
            dims=self._dims,
            window_key=key,
        )
        self._pending.append(
            (idx, key[0], key[1], pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
        )
        self._n_matched += 1
        if len(self._pending) >= self._batch_size:
            self._flush_pending()

    def _flush_pending(self) -> None:
        if not self._pending:
            return
        self._conn.executemany(
            "INSERT INTO output_windows(idx, shot_id, window_index, payload) VALUES (?, ?, ?, ?)",
            [
                (idx, shot_id, window_index, sqlite3.Binary(payload))
                for idx, shot_id, window_index, payload in self._pending
            ],
        )
        self._conn.commit()
        self._pending.clear()

    def finalize(self) -> None:
        """Finalize a complete aligned sidecar and its metadata, then publish the files for later read-only access."""
        # Require contiguous index coverage before publishing the output-native database.
        self._flush_pending()
        row = self._conn.execute("SELECT COUNT(*), MIN(idx), MAX(idx) FROM output_windows").fetchone()
        count = int(row[0])
        min_idx = int(row[1]) if row[1] is not None else -1
        max_idx = int(row[2]) if row[2] is not None else -1
        if count != self._n_windows or min_idx != 0 or max_idx != self._n_windows - 1:
            raise RuntimeError(
                f"{self._prefix}Output-native sidecar incomplete: wrote {count}/{self._n_windows} rows "
                f"(idx range={min_idx}..{max_idx}, append calls={self._n_matched})."
            )
        self._conn.execute("CREATE INDEX IF NOT EXISTS output_windows_idx ON output_windows(idx)")
        self._conn.commit()
        self._conn.close()
        self._conn = None  # type: ignore[assignment]

        final_meta = dict(self._metadata)
        final_meta["sqlite_bytes"] = self._tmp_data_path.stat().st_size
        with self._tmp_meta_path.open("w", encoding="utf-8") as f:
            json.dump(final_meta, f, indent=2, sort_keys=True)
        os.replace(self._tmp_data_path, self._data_path)
        os.replace(self._tmp_meta_path, self._meta_path)

        # The writer has already enforced exact base-row order, count, SID set and dimensions.
        # Stamp this immutable publication so the first training launch does not reread the
        # potentially hundreds-of-GiB SQLite payload merely to hash its row keys.
        validation_signature = _output_native_validation_signature(
            data_path=self._data_path,
            meta_path=self._meta_path,
            n_windows=self._n_windows,
            resolved_base_key=str(self._metadata["resolved_base_key"]),
            contract_hash=str(self._contract["hash"]),
            window_key_hash=str(self._metadata["window_key_hash"]),
        )
        _write_output_native_validation_stamp(self._data_path, validation_signature)
        _OUTPUT_NATIVE_VALIDATED_SIGNATURES.add(_output_native_validation_signature_key(validation_signature))

        elapsed = max(time.perf_counter() - self._t0, 1e-12)
        logger.info(
            "%sWrote output-native sidecar %s (windows=%d, dtype=%s, %.3f GB, elapsed=%.1fs, %.1f win/s)",
            self._prefix,
            self._data_path,
            self._n_windows,
            self._dtype,
            self._data_path.stat().st_size / (1024**3),
            elapsed,
            self._n_windows / elapsed,
        )

    def abort(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]
        self._tmp_data_path.unlink(missing_ok=True)
        self._tmp_meta_path.unlink(missing_ok=True)


def _materialize_output_native_sidecar_from_streaming(  # NOSONAR
    *,
    base_dataset: IndexedWindowCacheDataset,
    streaming_dataset: IterableDataset,
    num_workers_cache: int,
    prefetch_factor_cache: int | None,
    persistent_cfg: Mapping[str, Any],
    prefix: str,
) -> None:
    """
    Scan only standardized raw outputs and align them to an existing reusable DCT cache.

    The source stream must supply standardized raw output vectors under
    output_emb (not ordinary DCT target vectors) with a sid set matching
    the base row. Resolve each row by physical key regardless of stream
    order. The writer validates target dimensions and available signals,
    then publishes only after the complete base row roster is matched.
    This pass does not rewrite context or DCT base rows.
    """

    # Use the base cache as authority for both row order and the signals available in each native target.
    key_to_idx, window_keys, _emb_lens, base_output_sid_sets = _build_base_window_alignment(
        base_dataset, prefix=prefix
    )
    writer = _OutputNativeSidecarIncrementalWriter(
        cfg=persistent_cfg,
        prefix=prefix,
        expected_window_keys=window_keys,
    )
    prefetch_factor_i = _normalize_cache_prefetch_factor(prefetch_factor_cache)

    def _iter_windows() -> Iterable[dict[str, Any]]:
        if num_workers_cache > 0:
            batched_dataset = _ShotBatchedIterableDataset(base_iterable=streaming_dataset, dtype_np=None)
            loader = DataLoader(
                dataset=batched_dataset,
                batch_size=1,
                num_workers=int(num_workers_cache),
                collate_fn=_cache_collate_identity,
                prefetch_factor=prefetch_factor_i,
                persistent_workers=False,
            )
            for window_list in loader:
                yield from window_list
        else:
            yield from streaming_dataset

    logger.info(
        "%sDCT base cache hit (%d windows); materializing only the missing output-native sidecar",
        prefix,
        len(base_dataset),
    )
    n_seen = 0
    n_matched = 0
    t0 = time.perf_counter()
    try:
        for n_seen, window in enumerate(_iter_windows(), start=1):
            key = (int(window["shot_id"]), int(window["window_index"]))
            idx = key_to_idx.get(key)
            if idx is None:
                continue
            stream_output = window.get("output_emb")
            if not isinstance(stream_output, Mapping) or not stream_output:
                raise ValueError(f"{prefix}Output-native stream window {key} has no output_emb mapping.")
            stream_sids = frozenset(int(sid) for sid in stream_output)
            if stream_sids != base_output_sid_sets[idx]:
                raise ValueError(
                    f"{prefix}Output-native SID mismatch for key={key}: "
                    f"base={sorted(base_output_sid_sets[idx])}, stream={sorted(stream_sids)}."
                )
            writer.append(
                idx=idx,
                shot_id=key[0],
                window_index=key[1],
                output_emb=stream_output,
            )
            n_matched += 1
            if n_matched >= len(base_dataset):
                break
            if n_matched % _LOG_INTERVAL == 0:
                elapsed = max(time.perf_counter() - t0, 1e-12)
                logger.info(
                    "%sMatched %d/%d output-native windows (streamed=%d, %.1f win/s)",
                    prefix,
                    n_matched,
                    len(base_dataset),
                    n_seen,
                    n_matched / elapsed,
                )
        if n_matched != len(base_dataset):
            raise RuntimeError(
                f"{prefix}Output-native sidecar scan matched {n_matched}/{len(base_dataset)} base windows "
                f"after reading {n_seen}."
            )
        writer.finalize()
    except Exception:
        writer.abort()
        raise


# ----------------------------------------------------------------------------------------------------------------------
def _load_lazy_native_merged_indexed_persistent_cache(
    *,
    cfg: Mapping[str, Any],
    prefix: str,
    split_name: str | None,
    native_stream: IterableDataset,
) -> LazyNativeMergedIndexedWindowCacheDataset | None:
    """Load emb sqlite and hydrate native_chunks per shot from zarr (no native sidecar on disk)."""

    base = _load_indexed_persistent_cache(cfg=cfg, prefix=prefix, split_name=split_name)
    if base is None:
        return None

    # Lazy native mode reconstructs and retains only a bounded number of source shots.
    native_cache = _ShotNativeWindowCache(
        native_stream,
        max_shots=_lazy_native_shot_cache_size(),
    )
    merged = LazyNativeMergedIndexedWindowCacheDataset(base, native_cache)
    cache_size_bytes = _indexed_emb_cache_size_bytes(cfg)
    logger.info(
        "%sUsing lazy native hydration for task-4 eval (%s, split=%s, windows=%d, emb=%.3f GB on disk, "
        "shot_lru=%d): emb sqlite + zarr native per shot",
        prefix,
        "never",
        split_name or "?",
        len(merged),
        cache_size_bytes / (1024**3),
        _lazy_native_shot_cache_size(),
    )
    return merged


# ----------------------------------------------------------------------------------------------------------------------
def _load_persistent_cache(
    cfg: Mapping[str, Any],
    *,
    prefix: str,
    split_name: str | None = None,
) -> Optional["WindowCachedDataset"]:
    """Load a persistent window cache if present and valid."""

    keep_native = bool(cfg.get("keep_native_chunks", False))
    mode = _persistent_cache_format_mode()
    if mode in {"indexed", "auto"}:
        if keep_native and _indexed_emb_cache_exists(cfg) and _indexed_native_sidecar_exists(cfg):
            merged = _load_merged_indexed_persistent_cache(cfg=cfg, prefix=prefix, split_name=split_name)
            if merged is not None:
                return merged  # type: ignore[return-value]
        if keep_native:
            return None
        indexed = _load_indexed_persistent_cache(cfg=cfg, prefix=prefix, split_name=split_name)
        if indexed is not None:
            return indexed  # type: ignore[return-value]
        if mode == "indexed":
            return None

    if mode in {"pkl", "auto"}:
        return _load_legacy_pkl_persistent_cache(cfg=cfg, prefix=prefix)
    return None


# ----------------------------------------------------------------------------------------------------------------------
class _EmbCacheIncrementalWriter:
    """
    Stream emb window payloads to SQLite without holding all windows in RAM.

    The base writer serializes transformed windows one at a time to limit
    peak RAM. Optional seeded row shuffling is applied during finalization,
    before native sidecar construction. Storage indices are not physical
    window identities; the shot/window key survives reordering and enables
    alignment of later passes.
    """

    def __init__(self, *, cfg: Mapping[str, Any], prefix: str) -> None:
        self._prefix = prefix
        self._data_path, self._meta_path = _indexed_cache_paths(cfg=cfg, for_write=True)
        self._cache_dir = self._data_path.parent
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        if self._data_path.exists() and self._meta_path.exists():
            raise FileExistsError(f"{prefix}Indexed persistent cache already exists: {self._data_path}")

        self._metadata = dict(cfg.get("metadata") or {})
        self._metadata.update(
            {
                "format_version": _PERSISTENT_CACHE_FORMAT_VERSION,
                "indexed_format_version": _INDEXED_CACHE_FORMAT_VERSION,
                "key": str(cfg["key"]),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )

        self._batch_size = _indexed_cache_write_batch_size()
        self._pending: list[tuple[int, bytes]] = []
        self._n_windows = 0
        self._t0 = time.perf_counter()

        fd, tmp_name = tempfile.mkstemp(prefix=f".{self._data_path.name}.", suffix=".tmp", dir=str(self._cache_dir))
        os.close(fd)
        self._tmp_data_path = Path(tmp_name)
        self._tmp_meta_path = self._tmp_data_path.with_suffix(self._tmp_data_path.suffix + ".json")
        self._conn = _sqlite_connect_for_write(self._tmp_data_path)
        self._conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self._conn.execute("CREATE TABLE windows (idx INTEGER PRIMARY KEY, payload BLOB NOT NULL)")
        self._conn.executemany(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            [(str(k), json.dumps(v, sort_keys=True, default=str)) for k, v in self._metadata.items()],
        )
        self._conn.commit()

    def append(self, *, window: Mapping[str, Any]) -> None:
        """Append one transformed window mapping to the temporary indexed cache."""
        # Keep native arrays out of the reusable embedding payload; they belong in their separate sidecar.
        payload = pickle.dumps(_strip_native_chunks_from_window(window), protocol=pickle.HIGHEST_PROTOCOL)
        self._pending.append((self._n_windows, payload))
        self._n_windows += 1
        if len(self._pending) >= self._batch_size:
            self._flush_pending()

    def _flush_pending(self) -> None:
        if not self._pending:
            return
        self._conn.executemany(
            "INSERT INTO windows(idx, payload) VALUES (?, ?)",
            [(idx, sqlite3.Binary(payload)) for idx, payload in self._pending],
        )
        self._conn.commit()
        self._pending.clear()

    def finalize(self, *, shuffle_seed: int | None = None) -> None:
        """Complete the database and publish the finalized index/metadata using the requested shuffle seed if supplied."""
        self._flush_pending()
        if self._n_windows <= 0:
            raise RuntimeError(f"{self._prefix}Indexed emb cache materialization produced zero windows.")

        # Optionally shuffle the base order before sidecar construction, using a deterministic index permutation.
        if shuffle_seed is not None:
            self._shuffle_rows_in_place(seed=int(shuffle_seed))

        row = self._conn.execute("SELECT COUNT(*), MIN(idx), MAX(idx) FROM windows").fetchone()
        count, min_idx, max_idx = int(row[0]), int(row[1] or 0), int(row[2] or -1)
        if count != self._n_windows or min_idx != 0 or max_idx != self._n_windows - 1:
            raise RuntimeError(
                f"{self._prefix}Indexed emb cache materialization incomplete: wrote {count}/{self._n_windows} windows "
                f"(idx range={min_idx}..{max_idx})."
            )

        self._metadata["n_windows"] = self._n_windows
        self._conn.execute("DELETE FROM metadata WHERE key = 'n_windows'")
        self._conn.execute(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            ("n_windows", json.dumps(self._n_windows)),
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS windows_idx ON windows(idx)")
        self._conn.commit()
        self._conn.close()
        self._conn = None  # type: ignore[assignment]

        final_meta = dict(self._metadata)
        final_meta["sqlite_bytes"] = self._tmp_data_path.stat().st_size
        with self._tmp_meta_path.open("w", encoding="utf-8") as f:
            json.dump(final_meta, f, indent=2, sort_keys=True)

        # Publish both the data and metadata only after all row writes have completed.
        os.replace(self._tmp_data_path, self._data_path)
        os.replace(self._tmp_meta_path, self._meta_path)

        elapsed = max(time.perf_counter() - self._t0, 1e-12)
        size_gb = self._data_path.stat().st_size / (1024**3)
        logger.info(
            "%sWrote indexed persistent cache %s (windows=%d, %.3f GB, elapsed=%.1fs, %.1f win/s)",
            self._prefix,
            self._data_path,
            self._n_windows,
            size_gb,
            elapsed,
            self._n_windows / elapsed,
        )

    def _shuffle_rows_in_place(self, *, seed: int) -> None:
        """Reorder rows by idx using only a permutation vector (bounded RAM)."""

        rows = self._conn.execute("SELECT idx FROM windows ORDER BY idx").fetchall()
        perm = [int(r[0]) for r in rows]
        random.Random(int(seed)).shuffle(perm)
        # Preserve metadata across the rewrite; finalize() still needs this table.
        metadata_rows = list(self._conn.execute("SELECT key, value FROM metadata").fetchall())

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self._data_path.name}.shuffle.",
            suffix=".tmp",
            dir=str(self._cache_dir),
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        tmp_conn = _sqlite_connect_for_write(tmp_path)
        try:
            tmp_conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            tmp_conn.execute("CREATE TABLE windows (idx INTEGER PRIMARY KEY, payload BLOB NOT NULL)")
            if metadata_rows:
                tmp_conn.executemany("INSERT INTO metadata(key, value) VALUES (?, ?)", metadata_rows)
                tmp_conn.commit()
            # Copy bounded batches of permuted payloads rather than materializing the entire database in memory.
            batch_size = max(1, self._batch_size)
            for start in range(0, len(perm), batch_size):
                chunk_perm = perm[start : start + batch_size]
                placeholders = ",".join("?" for _ in chunk_perm)
                payloads = self._conn.execute(
                    f"SELECT idx, payload FROM windows WHERE idx IN ({placeholders})",
                    chunk_perm,
                ).fetchall()
                payload_by_idx = {int(idx): payload for idx, payload in payloads}
                tmp_conn.executemany(
                    "INSERT INTO windows(idx, payload) VALUES (?, ?)",
                    [
                        (start + offset, sqlite3.Binary(payload_by_idx[int(old_idx)]))
                        for offset, old_idx in enumerate(chunk_perm)
                        if int(old_idx) in payload_by_idx
                    ],
                )
                tmp_conn.commit()
            self._conn.close()
            self._conn = None  # type: ignore[assignment]
            tmp_conn.close()
            os.replace(tmp_path, self._tmp_data_path)
            self._conn = _sqlite_connect_for_write(self._tmp_data_path)
        except Exception:
            tmp_conn.close()
            tmp_path.unlink(missing_ok=True)
            if self._conn is None:
                self._conn = _sqlite_connect_for_write(self._tmp_data_path)
            raise

    def abort(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]
        self._tmp_data_path.unlink(missing_ok=True)
        self._tmp_meta_path.unlink(missing_ok=True)


# ----------------------------------------------------------------------------------------------------------------------
def _write_indexed_persistent_cache(
    *,
    windows: list[dict[str, Any]],
    cfg: Mapping[str, Any],
    prefix: str,
) -> None:
    """Write an indexed SQLite persistent window cache with atomic finalization."""

    data_path, meta_path = _indexed_cache_paths(cfg=cfg, for_write=True)
    cache_dir = data_path.parent
    cache_dir.mkdir(parents=True, exist_ok=True)

    if data_path.exists() and meta_path.exists():
        logger.info("%sIndexed persistent cache already exists, skipping write: %s", prefix, data_path)
        return

    metadata = dict(cfg.get("metadata") or {})
    metadata.update(
        {
            "format_version": _PERSISTENT_CACHE_FORMAT_VERSION,
            "indexed_format_version": _INDEXED_CACHE_FORMAT_VERSION,
            "key": str(cfg["key"]),
            "n_windows": len(windows),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )

    batch_size = _indexed_cache_write_batch_size()
    t0 = time.perf_counter()
    fd, tmp_name = tempfile.mkstemp(prefix=f".{data_path.name}.", suffix=".tmp", dir=str(cache_dir))
    os.close(fd)
    tmp_data_path = Path(tmp_name)
    tmp_meta_path = tmp_data_path.with_suffix(tmp_data_path.suffix + ".json")

    try:
        conn = _sqlite_connect_for_write(tmp_data_path)
        try:
            conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            conn.execute("CREATE TABLE windows (idx INTEGER PRIMARY KEY, payload BLOB NOT NULL)")
            indexed_meta = dict(metadata)
            conn.executemany(
                "INSERT INTO metadata(key, value) VALUES (?, ?)",
                [(str(k), json.dumps(v, sort_keys=True, default=str)) for k, v in indexed_meta.items()],
            )
            for start in range(0, len(windows), batch_size):
                chunk = windows[start : start + batch_size]
                conn.executemany(
                    "INSERT INTO windows(idx, payload) VALUES (?, ?)",
                    [
                        (start + offset, sqlite3.Binary(
                            pickle.dumps(_strip_native_chunks_from_window(window), protocol=pickle.HIGHEST_PROTOCOL)
                        ))
                        for offset, window in enumerate(chunk)
                    ],
                )
                conn.commit()
            conn.execute("CREATE INDEX IF NOT EXISTS windows_idx ON windows(idx)")
            conn.commit()
        finally:
            conn.close()

        final_meta = dict(metadata)
        final_meta["sqlite_bytes"] = tmp_data_path.stat().st_size
        with tmp_meta_path.open("w", encoding="utf-8") as f:
            json.dump(final_meta, f, indent=2, sort_keys=True)

        os.replace(tmp_data_path, data_path)
        os.replace(tmp_meta_path, meta_path)
    except Exception:
        tmp_data_path.unlink(missing_ok=True)
        tmp_meta_path.unlink(missing_ok=True)
        raise

    elapsed = max(time.perf_counter() - t0, 1e-12)
    size_gb = data_path.stat().st_size / (1024**3)
    logger.info(
        "%sWrote indexed persistent cache %s (windows=%d, %.3f GB, elapsed=%.1fs, %.1f win/s)",
        prefix,
        data_path,
        len(windows),
        size_gb,
        elapsed,
        len(windows) / elapsed,
    )


# ----------------------------------------------------------------------------------------------------------------------
def _write_indexed_persistent_cache_child(windows: list[dict[str, Any]], cfg: Mapping[str, Any], prefix: str) -> None:
    """Child-process entrypoint for best-effort async indexed-cache writes."""

    try:
        nice = int(cfg.get("nice", 10))
        if nice > 0:
            try:
                os.nice(nice)
            except OSError:
                pass
        _write_indexed_persistent_cache(windows=windows, cfg=cfg, prefix=prefix)
    except Exception as e:  # pragma: no cover - async best-effort path
        logger.warning("%sAsync indexed cache write failed: %s: %s", prefix, type(e).__name__, e, exc_info=True)


# ----------------------------------------------------------------------------------------------------------------------
def _start_async_indexed_cache_write(
    *,
    windows: list[dict[str, Any]],
    cfg: Mapping[str, Any],
    prefix: str,
) -> None:
    """Start a best-effort background indexed-cache write without blocking training."""

    data_path, meta_path = _indexed_cache_paths(cfg=cfg, for_write=True)
    if data_path.exists() and meta_path.exists():
        logger.info("%sIndexed persistent cache already exists, skipping async write: %s", prefix, data_path)
        return

    try:
        ctx = mp.get_context("fork")
        proc = ctx.Process(
            target=_write_indexed_persistent_cache_child,
            args=(windows, dict(cfg), prefix),
            name=f"mmt-cache-save-{cfg['key'][:12]}",
        )
        proc.daemon = True
        proc.start()
        logger.info(
            "%sStarted async indexed cache writer pid=%d -> %s (best effort; training continues immediately)",
            prefix,
            int(proc.pid or -1),
            data_path,
        )
        return
    except Exception as e:
        logger.warning(
            "%sCould not start forked indexed cache writer (%s: %s); falling back to daemon thread.",
            prefix,
            type(e).__name__,
            e,
        )

    thread = threading.Thread(
        target=_write_indexed_persistent_cache_child,
        args=(windows, dict(cfg), prefix),
        name=f"mmt-cache-save-{cfg['key'][:12]}",
        daemon=True,
    )
    thread.start()
    logger.info("%sStarted threaded async indexed cache writer -> %s", prefix, data_path)


# ----------------------------------------------------------------------------------------------------------------------
def _wait_for_indexed_cache_files(
    *,
    cfg: Mapping[str, Any],
    prefix: str,
    rank: int,
    world_size: int,
    poll_sec: float = 5.0,
    log_interval_sec: float = 60.0,
) -> None:
    """Poll the filesystem until rank0 finishes an atomic indexed-cache write."""

    cfg_dict = dict(cfg) if not isinstance(cfg, dict) else cfg
    data_path, meta_path = _indexed_cache_paths(cfg=cfg_dict, for_write=False)
    native_data_path, native_meta_path = _indexed_native_sidecar_paths(cfg=cfg_dict, for_write=False)
    wait_native = _persistent_cache_wants_native_sidecar_on_disk(cfg)
    wait_output_native = _persistent_cache_wants_output_native_sidecar(cfg)
    output_data_path: Path | None = None
    output_meta_path: Path | None = None
    if wait_output_native:
        output_data_path, output_meta_path = _indexed_output_native_sidecar_paths(cfg_dict)
    t0 = time.perf_counter()
    t_last_log = t0
    # A waiting rank must see the requested base and sidecar file pairs before loading the split.
    while True:
        base_ready = data_path.is_file() and meta_path.is_file()
        native_ready = (not wait_native) or (native_data_path.is_file() and native_meta_path.is_file())
        output_ready = (not wait_output_native) or (
            output_data_path is not None
            and output_meta_path is not None
            and output_data_path.is_file()
            and output_meta_path.is_file()
        )
        if base_ready and native_ready and output_ready:
            break
        now = time.perf_counter()
        if now - t_last_log >= float(log_interval_sec):
            if not base_ready:
                waiting_for = data_path.name
            elif not native_ready:
                waiting_for = native_data_path.name
            else:
                waiting_for = output_data_path.name if output_data_path is not None else "output-native sidecar"
            logger.info(
                "%sDDP rank %d/%d still waiting for rank0 indexed cache: %s (elapsed=%.0fs)",
                prefix,
                rank,
                world_size,
                waiting_for,
                now - t0,
            )
            t_last_log = now
        time.sleep(float(poll_sec))

    elapsed = max(time.perf_counter() - t0, 0.0)
    ready_desc = f"{data_path.name}"
    if wait_native:
        ready_desc = f"{data_path.name} + {native_data_path.name}"
    if wait_output_native and output_data_path is not None:
        ready_desc = f"{ready_desc} + {output_data_path.name}"
    logger.info(
        "%sDDP rank %d/%d detected rank0 indexed cache ready: %s (waited %.1fs)",
        prefix,
        rank,
        world_size,
        ready_desc,
        elapsed,
    )


# ----------------------------------------------------------------------------------------------------------------------
def _ddp_reload_persistent_cache_after_rank0_build(
    *,
    cfg: Mapping[str, Any],
    prefix: str,
    rank: int,
    world_size: int,
) -> "WindowCachedDataset":
    """Reload after rank0 finishes a DDP cache build.

    Non-zero ranks poll the filesystem instead of blocking in a long NCCL barrier, which can
    trip the default ~10 minute process-group timeout while rank0 materializes large caches.
    All ranks then meet at a short barrier before loading shards.
    """

    from mmt.utils.distributed import barrier

    if rank != 0:
        _wait_for_indexed_cache_files(cfg=cfg, prefix=prefix, rank=rank, world_size=world_size)
    # Synchronize only after cache construction has completed, then reload through the ordinary cache interface.
    barrier()
    cached = _load_persistent_cache(cfg=cfg, prefix=prefix)
    if cached is None:
        raise RuntimeError(
            f"{prefix}DDP rank0 cache build failed: no persistent cache available after barrier "
            f"(rank={rank}, world_size={world_size})."
        )
    return cached


# ======================================================================================================================
# Dtype helpers (cache only)
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def _normalize_cache_dtype(dtype: str | None) -> Optional[np.dtype]:
    """
    Normalize a user-provided dtype spec.



    Parameters
    ----------
    dtype : str | None
        Target dtype. Accepted values: "float16", "float32", None.

    Returns
    -------
    np.dtype | None
        The normalized numpy dtype, or None meaning "do not cast".

    Raises
    ------
    ValueError
        If Unsupported cache `dtype` is passed.

    """

    if dtype is None:
        return None

    s = dtype.strip().lower()
    if s == "float16":
        return np.dtype(np.float16)
    if s == "float32":
        return np.dtype(np.float32)

    raise ValueError(f"Unsupported cache `dtype={dtype!r}`. Expected 'float16', 'float32', or null (None).")


# ----------------------------------------------------------------------------------------------------------------------
def _normalize_cache_prefetch_factor(prefetch_factor: int | None) -> int:
    """
    Normalize cache DataLoader prefetch factor.

    Parameters
    ----------
    prefetch_factor : int | None
        Number of batches prefetched by each cache worker. None keeps the historical value of 1.

    Returns
    -------
    int
        Positive prefetch factor.

    Raises
    ------
    ValueError
        If `prefetch_factor` is not positive.
    """

    if prefetch_factor is None:
        return 1

    pf = int(prefetch_factor)
    if pf <= 0:
        raise ValueError(f"Unsupported cache `prefetch_factor={prefetch_factor!r}`. Expected a positive integer.")

    return pf


# ----------------------------------------------------------------------------------------------------------------------
def _cast_window_embeddings_inplace(  # NOSONAR - Ignore cognitive complexity
    window: dict[str, Any], *, dtype: np.dtype
) -> None:
    """
    Cast cached *embedding* arrays in-place.

    This intentionally only touches *embeddings*:
    - token embeddings (`window["emb_chunks"]`)
    - output embeddings (`window["output_emb"]`)

    Native outputs (`window["output"]` values) are not modified.

    Parameters
    ----------
    window : dict[str, Any]
        Window embeddings to be type cast.
    dtype : np.dtype
        Target dtype.

    Returns
    -------
    None

    """

    # Token embeddings (ragged list).
    emb_chunks = window.get("emb_chunks")
    if isinstance(emb_chunks, list):
        for i, arr in enumerate(emb_chunks):
            if arr is None:
                continue
            emb_chunks[i] = np.asarray(arr, dtype=dtype)

    # Native chunks are kept in float32 physical space; do not cast them with embedding dtype.
    out_emb = window.get("output_emb")
    if isinstance(out_emb, dict):
        for sid, arr in out_emb.items():
            if arr is None:
                continue
            out_emb[sid] = np.asarray(arr, dtype=dtype)

    # (Defensive) legacy fields if present.
    emb_out = window.get("embedded_output")
    if isinstance(emb_out, dict):
        for sid, arr in emb_out.items():
            if arr is None:
                continue
            emb_out[sid] = np.asarray(arr, dtype=dtype)


# ======================================================================================================================
# In-RAM dataset of tokenized windows
# ======================================================================================================================


# ======================================================================================================================
class WindowCachedDataset(Dataset):
    """
    Simple in-RAM dataset of *tokenized windows*.

    Attributes
    ----------
    _windows : Iterable[dict[str, Any]]
        Tokenized windows.

    Methods
    -------
    __len__()
        Return the size of `self._windows`.
    __getitem__()
        Return samples by window index.

    Unlike raw shot streaming, __getitem__ returns an already transformed
    window by integer index. The in-memory list needs no extra tokenization;
    the DataLoader may shuffle windows on each epoch and MMTCollate handles
    padding, packing and stochastic dropout independently of this storage.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, windows: Iterable[dict[str, Any]]) -> None:
        """
        Initialize class attributes.

        Parameters
        ----------
        windows : Iterable[dict[str, Any]]
            Input tokenized windows.

        Returns
        -------
        # None  # REMARK: Commented out to avoid type checking errors.

        """

        self._windows: list[dict[str, Any]] = list(windows)
        if len(self._windows) == 0:
            logger.warning(
                "[WindowCachedDataset] Created with 0 windows. "
                "Downstream collate / loaders may raise on empty datasets."
            )

    # ------------------------------------------------------------------------------------------------------------------
    def __len__(self) -> int:
        """Return the size of `self._windows`."""
        return len(self._windows)

    # ------------------------------------------------------------------------------------------------------------------
    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return samples by window index."""
        return self._windows[idx]

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def from_streaming(
        cls,
        streaming_dataset: IterableDataset,
        max_windows: int | None = None,
        num_workers_cache: int = 0,
        *,
        shuffle_shots: bool = False,
        seed: int = 0,
        dtype: str | None = None,
        split_name: str | None = None,
        prefetch_factor_cache: int | None = 1,
        persistent_cache: Mapping[str, Any] | None = None,
        native_sidecar_streaming_dataset: IterableDataset | None = None,
        output_native_sidecar_streaming_dataset: IterableDataset | None = None,
    ) -> "WindowCachedDataset":
        """
        Create a WindowCachedDataset from an IterableDataset.

        Parameters
        ----------
        streaming_dataset : IterableDataset
            An IterableDataset that yields windows (e.g., TokaMarkDataset).
        max_windows : int | None
            Cap on number of windows to cache.
            Optional. Default: None.
        num_workers_cache : int
            Number of DataLoader workers for parallel caching.
            Optional. Default: 0.
        shuffle_shots : bool
            If True, shuffle windows before caching.
            Optional. Default: False.
        seed : int
            Random seed for shuffling (only used if shuffle_shots=True).
            Optional. Default: 0.
        dtype : str | None
            dtype for cached embeddings ("float16" or "float32").
            Optional. Default: None.
        split_name : str | None
            Split label for logging (e.g., "train", "val", "test").
            Optional. Default: None.
        prefetch_factor_cache : int | None
            Cache DataLoader prefetch factor when `num_workers_cache > 0`.
            Optional. Default: 1.
        persistent_cache : Mapping[str, Any] | None
            Optional persistent-cache settings. When enabled, a matching disk cache is loaded before materialization;
            misses are materialized normally and may be written back according to the configured write mode.
            Optional. Default: None.

        Returns
        -------
        WindowCachedDataset
            Materialized in-RAM dataset.

        """

        return materialize_tokenized_split_to_ram(
            streaming_dataset=streaming_dataset,
            max_windows=max_windows,
            num_workers_cache=num_workers_cache,
            shuffle_shots=shuffle_shots,
            seed=seed,
            dtype=dtype,
            split_name=split_name,
            prefetch_factor_cache=prefetch_factor_cache,
            persistent_cache=persistent_cache,
            native_sidecar_streaming_dataset=native_sidecar_streaming_dataset,
            output_native_sidecar_streaming_dataset=output_native_sidecar_streaming_dataset,
        )


# ======================================================================================================================
# Shot-batched wrapper for efficient IPC during parallel caching
# ======================================================================================================================


# ======================================================================================================================
class _ShotBatchedIterableDataset(IterableDataset):
    """
    Wrapper that batches windows by shot to reduce IPC overhead.

    Instead of yielding individual windows (causing many small pickle operations), this collects all windows from each
    shot and yields them as a list, reducing serialization overhead.

    Attributes
    ----------
    base_iterable : IterableDataset
        Base iterable dataset.

    Methods
    -------
    __iter__()
        Batch iterator.

    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, base_iterable: IterableDataset, *, dtype_np: Optional[np.dtype] = None) -> None:
        """
        Initialize class parameters.

        Parameters
        ----------
        base_iterable : IterableDataset
            Base iterable dataset.
        dtype_np : Optional[np.dtype]
            If set, cast embedding arrays inside the worker before IPC.

        Returns
        -------
        # None  # REMARK: Commented out to avoid type checking errors.

        """

        super().__init__()
        self.base_iterable = base_iterable
        self.dtype_np = dtype_np

    # ------------------------------------------------------------------------------------------------------------------
    def __iter__(self) -> Iterator:
        """Batch iterator."""

        current_shot_id = None
        current_batch = []

        for window in self.base_iterable:
            if self.dtype_np is not None:
                _cast_window_embeddings_inplace(window, dtype=self.dtype_np)

            shot_id = window.get("shot_id")

            # If shot changed and we have accumulated windows, yield the batch.
            if shot_id != current_shot_id and current_batch:
                yield current_batch
                current_batch = []

            current_shot_id = shot_id
            current_batch.append(window)

        # Yield final batch if any.
        if current_batch:
            yield current_batch


# ======================================================================================================================
# Collate function used for parallel caching
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def _cache_collate_identity(batch: list):
    """Identity collate for caching (batch_size=1, just unwrap the single item)."""
    return batch[0]


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_persistent_window_key_authority(
    cfg: Mapping[str, Any],
    *,
    prefix: str,
) -> None:
    """
    Fail closed when a Task 6 cache differs from its frozen window keys.

    When a frozen Task 6 window roster is configured, read the hashed
    structured grid artifact and construct expected (shot_id,window_index)
    pairs with their physical cutoff times in seconds. Explicit train
    selection may restrict that dense grid to a hashed subset. Validate
    unique keys and requested shot coverage before reading the indexed
    cache. The observed cache may be stored in any row order but must
    contain exactly the expected set, with matching cutoff times to an
    absolute tolerance of 1e-9 seconds. This is distinct from cache-file
    integrity: a well-formed database can still contain the wrong windows.
    """

    authority = cfg.get("window_key_authority")
    if not authority:
        return
    if not isinstance(authority, Mapping):
        raise TypeError(f"{prefix}window_key_authority must be a mapping.")

    mode = str(authority.get("mode") or "")
    split_name = str(authority.get("split_name") or "")
    split_codes = {"train": 0, "val": 1, "test": 2}
    if mode not in {"explicit_train_selection", "dense_grid"}:
        raise ValueError(f"{prefix}Unknown window-key authority mode {mode!r}.")
    if split_name not in split_codes:
        raise ValueError(
            f"{prefix}Unknown window-key authority split {split_name!r}."
        )
    runtime_shots_raw = authority.get("runtime_shot_ids")
    if (
        isinstance(runtime_shots_raw, (str, bytes))
        or not isinstance(runtime_shots_raw, Iterable)
    ):
        raise TypeError(f"{prefix}runtime_shot_ids must be an iterable.")
    runtime_shots = {int(value) for value in runtime_shots_raw}
    if not runtime_shots:
        raise ValueError(f"{prefix}window-key authority has no runtime shots.")

    # Verify the authoritative grid artifact before relying on its window keys or cut times.
    grid_path = Path(str(authority.get("grid_path") or "")).expanduser().resolve()
    expected_grid_sha = str(authority.get("grid_sha256") or "")
    if not grid_path.is_file() or _sha256_path(grid_path) != expected_grid_sha:
        raise ValueError(
            f"{prefix}Task 6 window-grid authority is missing or changed: {grid_path}."
        )
    cadence_s = float(authority.get("cadence_s"))
    if not np.isfinite(cadence_s) or cadence_s <= 0.0:
        raise ValueError(f"{prefix}Task 6 cadence must be finite and positive.")

    grid = np.load(grid_path, allow_pickle=False)
    required_grid_fields = {
        "split",
        "shot_id",
        "first_t_cut_s",
        "window_count",
    }
    if (
        not isinstance(grid, np.ndarray)
        or grid.ndim != 1
        or grid.dtype.names is None
        or not required_grid_fields.issubset(grid.dtype.names)
    ):
        raise ValueError(f"{prefix}Invalid Task 6 window-grid array: {grid_path}.")
    split_rows = grid[grid["split"] == split_codes[split_name]]
    rows_by_shot = {
        int(row["shot_id"]): row
        for row in split_rows
        if int(row["shot_id"]) in runtime_shots
    }
    if set(rows_by_shot) != runtime_shots:
        missing = sorted(runtime_shots.difference(rows_by_shot))
        raise ValueError(
            f"{prefix}Task 6 grid is missing runtime shots: {missing[:10]!r}."
        )

    # Expand each shot's grid into physical window keys with expected cut times.
    dense_t_cuts: dict[tuple[int, int], float] = {}
    for shot_id, row in sorted(rows_by_shot.items()):
        first_t_cut_s = float(row["first_t_cut_s"])
        count = int(row["window_count"])
        for window_index in range(count):
            dense_t_cuts[(shot_id, window_index)] = (
                first_t_cut_s + cadence_s * window_index
            )

    # The dense grid defines admissible cutoff times even when training uses
    # an explicitly selected subset of those keys.
    if mode == "explicit_train_selection":
        selection_path = Path(
            str(authority.get("selection_path") or "")
        ).expanduser().resolve()
        expected_selection_sha = str(authority.get("selection_sha256") or "")
        if (
            not selection_path.is_file()
            or _sha256_path(selection_path) != expected_selection_sha
        ):
            raise ValueError(
                f"{prefix}Task 6 train-window selection is missing or changed: "
                f"{selection_path}."
            )
        selection = np.load(selection_path, allow_pickle=False)
        required_selection_fields = {"shot_id", "window_index"}
        if (
            not isinstance(selection, np.ndarray)
            or selection.ndim != 1
            or selection.dtype.names is None
            or not required_selection_fields.issubset(selection.dtype.names)
        ):
            raise ValueError(
                f"{prefix}Invalid Task 6 train-window selection: {selection_path}."
            )
        expected_keys = [
            (int(row["shot_id"]), int(row["window_index"]))
            for row in selection
            if int(row["shot_id"]) in runtime_shots
        ]
    else:
        expected_keys = sorted(dense_t_cuts)

    if expected_keys != sorted(set(expected_keys)):
        raise ValueError(
            f"{prefix}Task 6 expected window keys are not unique and sorted."
        )
    unexpected_expected = [
        key for key in expected_keys if key not in dense_t_cuts
    ]
    if unexpected_expected:
        raise ValueError(
            f"{prefix}Task 6 selected keys are outside the dense grid: "
            f"{unexpected_expected[:10]!r}."
        )

    dataset = _open_indexed_base_cache_dataset(cfg, prefix=prefix)
    if dataset is None:
        raise RuntimeError(
            f"{prefix}Task 6 cache conformance requires an indexed base cache."
        )
    # Compare actual cached window identities and cut times to the explicit authority.
    observed: dict[tuple[int, int], float] = {}
    for index in range(len(dataset)):
        window = dataset[index]
        key = (int(window["shot_id"]), int(window["window_index"]))
        if key in observed:
            raise ValueError(
                f"{prefix}Task 6 cache contains duplicate window key {key}."
            )
        observed[key] = float(window["t_cut"])

    # Compare physical identity sets independently of SQLite storage order,
    # then compare each cutoff time against the dense-grid formula.
    expected_set = set(expected_keys)
    observed_set = set(observed)
    if observed_set != expected_set:
        missing = sorted(expected_set.difference(observed_set))
        extra = sorted(observed_set.difference(expected_set))
        raise ValueError(
            f"{prefix}Task 6 cache window-grid mismatch: "
            f"missing={missing[:10]!r} ({len(missing)}), "
            f"extra={extra[:10]!r} ({len(extra)})."
        )
    for key in expected_keys:
        if not np.isclose(
            observed[key],
            dense_t_cuts[key],
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                f"{prefix}Task 6 cache t_cut mismatch for {key}: "
                f"observed={observed[key]}, expected={dense_t_cuts[key]}."
            )
    logger.info(
        "%sTask 6 cache conformance passed: mode=%s windows=%d shots=%d",
        prefix,
        mode,
        len(expected_keys),
        len(runtime_shots),
    )


# ======================================================================================================================
# Main caching helper
# ======================================================================================================================


# ----------------------------------------------------------------------------------------------------------------------
def ensure_persistent_split_cache_on_disk(  # NOSONAR - Ignore cognitive complexity
    *,
    streaming_dataset: IterableDataset,
    max_windows: int | None = None,
    num_workers_cache: int = 0,
    shuffle_shots: bool = False,
    seed: int = 0,
    dtype: str | None = None,
    split_name: str | None = None,
    prefetch_factor_cache: int | None = 1,
    persistent_cache: Mapping[str, Any] | None = None,
    native_sidecar_streaming_dataset: IterableDataset | None = None,
    output_native_sidecar_streaming_dataset: IterableDataset | None = None,
) -> None:
    """
    Ensure a split's indexed persistent cache exists on disk without loading it into RAM.

    This is the build phase only; it returns no dataset. The streaming_dataset
    yields transformed single-window mappings with physical keys and embedding
    arrays. max_windows limits retained rows, dtype controls the base
    embedding cache precision, and num_workers_cache enables shot-batched
    worker conversion with the configured prefetch factor. Optional distinct
    native streams provide sidecar payloads without requiring DCT recomputation.

    First check for a valid complete cache or extract a fixed validation
    subset from its parent. If the DCT base already exists, build just
    missing sidecars. Otherwise iterate windows into a temporary indexed
    writer and finalize; clean up the partial writer on error. Then align
    required sidecars against the finalized base's physical key order and
    verify completeness. In DDP the rank/build policy prevents redundant
    publication. Loading/preloading into RAM is performed separately by
    load_persistent_split_cache.
    """

    dtype_np = _normalize_cache_dtype(dtype)
    prefetch_factor_i = _normalize_cache_prefetch_factor(prefetch_factor_cache)
    worker_cast = (int(num_workers_cache) > 0) and (dtype_np is not None)
    main_cast = (not worker_cast) and (dtype_np is not None)
    prefix = f"{split_name} | " if split_name else ""
    persistent_cfg = _normalize_persistent_cache_cfg(persistent_cache)
    if not persistent_cfg.get("enable"):
        return

    # Skip materialization when a complete cache is already present, while still checking key authority.
    if _persistent_split_cache_is_complete(persistent_cfg):
        _validate_persistent_window_key_authority(
            persistent_cfg,
            prefix=prefix,
        )
        if persistent_cfg.get("window_selection"):
            data_path, _ = _indexed_cache_paths(cfg=persistent_cfg)
            logger.info(
                "%sStratified val subset cache complete on disk (%s); skipping build and parent scan",
                prefix,
                data_path.name,
            )
        else:
            logger.info("%sPersistent cache already complete on disk; skipping build", prefix)
        return

    # Determine the distributed cache-publication policy before resolving a
    # possible parent/subset cache or creating a writer.
    rank_world = _distributed_rank_world()
    ddp_rank0_build = _ddp_rank0_only_cache_miss_enabled()
    if ddp_rank0_build and rank_world is not None and rank_world[0] == 0:
        boosted_workers = _effective_cache_workers_for_rank0_build(num_workers_cache)
        if boosted_workers != int(num_workers_cache):
            logger.info(
                "%sDDP rank0 cache build using boosted num_workers_cache=%d (config=%d)",
                prefix,
                boosted_workers,
                int(num_workers_cache),
            )
            num_workers_cache = boosted_workers

    can_build_cache = rank_world is None or rank_world[0] == 0
    if can_build_cache:
        _maybe_build_stratified_subset_emb_cache(persistent_cfg=persistent_cfg, prefix=prefix)

    # A stratified subset can be extracted directly from its parent cache rather than computed from scratch.
    if persistent_cfg.get("window_selection") and not _indexed_emb_cache_exists(persistent_cfg):
        parent_key = persistent_cfg.get("parent_key")
        if not parent_key:
            raise RuntimeError(f"{prefix}Stratified val cache miss without parent_key.")
        if can_build_cache:
            _ensure_stratified_val_parent_emb_cache(
                persistent_cfg=persistent_cfg,
                streaming_dataset=streaming_dataset,
                num_workers_cache=num_workers_cache,
                shuffle_shots=shuffle_shots,
                seed=seed,
                dtype=dtype,
                split_name=split_name,
                prefetch_factor_cache=prefetch_factor_cache,
                prefix=prefix,
            )
            _maybe_build_stratified_subset_emb_cache(persistent_cfg=persistent_cfg, prefix=prefix)
        if not _indexed_emb_cache_exists(persistent_cfg):
            raise RuntimeError(
                f"{prefix}Stratified val cache miss and parent emb cache unavailable "
                f"(parent_key={parent_key!r}). Build the full val emb cache first."
            )

    # The finalized DCT base is the authoritative row order for both overlays.
    def _ensure_required_sidecars() -> None:
        """Build only missing overlays after the immutable DCT base has been selected."""

        base_dataset = _open_indexed_base_cache_dataset(persistent_cfg, prefix=prefix)
        if base_dataset is None:
            raise RuntimeError(f"{prefix}Sidecar materialization requires an indexed DCT base cache.")

        if (
            _persistent_cache_wants_native_sidecar_on_disk(persistent_cfg)
            and not _indexed_native_sidecar_exists(persistent_cfg)
        ):
            copied_from_parent = _copy_existing_subset_context_native_from_parent(
                subset_cfg=persistent_cfg,
                prefix=prefix,
            )
            if not copied_from_parent:
                sidecar_stream = native_sidecar_streaming_dataset or streaming_dataset
                _materialize_native_sidecar_from_streaming(
                    base_dataset=base_dataset,
                    streaming_dataset=sidecar_stream,
                    max_windows=max_windows,
                    num_workers_cache=num_workers_cache,
                    dtype=dtype,
                    split_name=split_name,
                    prefetch_factor_cache=prefetch_factor_cache,
                    persistent_cfg=persistent_cfg,
                    prefix=prefix,
                    load_into_memory=False,
                )

        if (
            _persistent_cache_wants_output_native_sidecar(persistent_cfg)
            and not _indexed_output_native_sidecar_exists(persistent_cfg)
        ):
            if output_native_sidecar_streaming_dataset is None:
                raise RuntimeError(
                    f"{prefix}Native output cache requires an explicit output-only native stream; "
                    "refusing to reinterpret DCT output_emb as native targets."
                )
            _materialize_output_native_sidecar_from_streaming(
                base_dataset=base_dataset,
                streaming_dataset=output_native_sidecar_streaming_dataset,
                num_workers_cache=num_workers_cache,
                prefetch_factor_cache=prefetch_factor_cache,
                persistent_cfg=persistent_cfg,
                prefix=prefix,
            )

    if _indexed_emb_cache_exists(persistent_cfg):
        _validate_persistent_window_key_authority(
            persistent_cfg,
            prefix=prefix,
        )
        _ensure_required_sidecars()
        if not _persistent_split_cache_is_complete(persistent_cfg):
            raise RuntimeError(f"{prefix}Persistent cache remained incomplete after sidecar materialization.")
        logger.info("%sReused DCT base cache and ensured all required sidecars", prefix)
        return

    def _iter_windows() -> Iterable[dict[str, Any]]:
        if num_workers_cache > 0:
            batched_dataset = _ShotBatchedIterableDataset(base_iterable=streaming_dataset, dtype_np=dtype_np)
            loader = DataLoader(
                dataset=batched_dataset,
                batch_size=1,
                num_workers=int(num_workers_cache),
                collate_fn=_cache_collate_identity,
                prefetch_factor=prefetch_factor_i,
                persistent_workers=False,
            )
            for window_list in loader:
                for window in window_list:
                    yield window
        else:
            yield from streaming_dataset

    logger.info(
        "%sStarting on-disk cache materialization: max_windows=%s | num_workers_cache=%d | shuffle_shots=%s | "
        "dtype=%s | worker_cast=%s | prefetch_factor=%d",
        prefix,
        "all" if max_windows is None else int(max_windows),
        int(num_workers_cache),
        bool(shuffle_shots),
        str(dtype) if dtype is not None else "none",
        bool(worker_cast),
        prefetch_factor_i,
    )

    write_mode = str(persistent_cfg.get("write", "none"))
    write_base = not _indexed_emb_cache_exists(persistent_cfg)
    if not write_base:
        logger.info("%sPersistent cache already complete on disk after resolution; skipping materialization", prefix)
        return

    # Stream windows to the indexed writer instead of keeping all transformed data in memory.
    emb_writer: _EmbCacheIncrementalWriter | None = None
    if write_base:
        emb_writer = _EmbCacheIncrementalWriter(cfg=persistent_cfg, prefix=prefix)

    t0 = time.perf_counter()
    t_last = t0
    n_last = 0
    n_windows = 0

    try:
        for n, w in enumerate(_iter_windows(), start=1):
            if main_cast:
                _cast_window_embeddings_inplace(w, dtype=dtype_np)

            if emb_writer is not None:
                emb_writer.append(window=w)

            n_windows += 1
            if max_windows is not None and n >= int(max_windows):
                break

            if n % _LOG_INTERVAL == 0:
                now = time.perf_counter()
                elapsed = max(now - t0, 1e-12)
                recent_elapsed = max(now - t_last, 1e-12)
                recent_rate = (n_windows - n_last) / recent_elapsed
                avg_rate = n_windows / elapsed
                logger.info(
                    "%sCached %d windows so far (recent %.1f win/s | avg %.1f win/s | RAM: %.3f GB)",
                    prefix,
                    n_windows,
                    recent_rate,
                    avg_rate,
                    get_ram_gb(),
                )
                t_last = now
                n_last = n_windows

        elapsed_total = max(time.perf_counter() - t0, 1e-12)
        avg_rate_total = n_windows / elapsed_total if n_windows else 0.0
        logger.info(
            "%sMaterialized %d tokenized windows via streaming writer (num_workers_cache=%d, shuffle_shots=%s, "
            "dtype=%s, elapsed=%.1fs, avg=%.1f win/s, Final RAM: %.3f GB)",
            prefix,
            n_windows,
            int(num_workers_cache),
            bool(shuffle_shots),
            str(dtype) if dtype is not None else "none",
            elapsed_total,
            avg_rate_total,
            get_ram_gb(),
        )

        shuffle_seed = int(seed) if shuffle_shots and n_windows > 0 else None
        if emb_writer is not None:
            emb_writer.finalize(shuffle_seed=shuffle_seed)
    except Exception:
        if emb_writer is not None:
            emb_writer.abort()
        raise

    _validate_persistent_window_key_authority(
        persistent_cfg,
        prefix=prefix,
    )

    # Sidecars are always built in a second, key-aligned pass.  This is required when base rows were shuffled and is
    # what permits reuse of a pre-existing DCT base and/or context-native sidecar.
    _ensure_required_sidecars()
    if not _persistent_split_cache_is_complete(persistent_cfg):
        raise RuntimeError(f"{prefix}Persistent cache remained incomplete after DCT base + sidecar build.")

    if ddp_rank0_build:
        if write_mode == "none" and write_base:
            logger.info(
                "%sDDP rank0 cache miss: forcing indexed sync write so other ranks can load rank shards.",
                prefix,
            )
        return

    if write_mode == "async" and write_base:
        logger.warning(
            "%sAsync emb cache writes are deprecated with streaming materialization; cache was written synchronously.",
            prefix,
        )


# ----------------------------------------------------------------------------------------------------------------------
def materialize_tokenized_split_to_ram(  # NOSONAR - Ignore cognitive complexity
    *,
    streaming_dataset: IterableDataset,
    max_windows: int | None = None,
    num_workers_cache: int = 0,
    shuffle_shots: bool = False,
    seed: int = 0,
    dtype: str | None = None,
    split_name: str | None = None,
    prefetch_factor_cache: int | None = 1,
    persistent_cache: Mapping[str, Any] | None = None,
    native_sidecar_streaming_dataset: IterableDataset | None = None,
    output_native_sidecar_streaming_dataset: IterableDataset | None = None,
) -> WindowCachedDataset:
    """
    Ensure on-disk cache then load a split into RAM.

    Compatibility entry point used by WindowCachedDataset.from_streaming.
    With persistent caching enabled, ensure the split and all required
    overlays exist before loading the Dataset view. Otherwise consume the
    stream directly into in-memory windows. The return object supports
    window indexing for initialize_mmt_dataloader.
    """

    # Choose between a temporary RAM-only dataset and the shared persistent-cache path.
    persistent_cfg = _normalize_persistent_cache_cfg(persistent_cache)
    if not persistent_cfg.get("enable"):
        return _materialize_streaming_split_to_ram(
            streaming_dataset=streaming_dataset,
            max_windows=max_windows,
            num_workers_cache=num_workers_cache,
            shuffle_shots=shuffle_shots,
            seed=seed,
            dtype=dtype,
            split_name=split_name,
            prefetch_factor_cache=prefetch_factor_cache,
        )

    ensure_persistent_split_cache_on_disk(
        streaming_dataset=streaming_dataset,
        max_windows=max_windows,
        num_workers_cache=num_workers_cache,
        shuffle_shots=shuffle_shots,
        seed=seed,
        dtype=dtype,
        split_name=split_name,
        prefetch_factor_cache=prefetch_factor_cache,
        persistent_cache=persistent_cache,
        native_sidecar_streaming_dataset=native_sidecar_streaming_dataset,
        output_native_sidecar_streaming_dataset=output_native_sidecar_streaming_dataset,
    )
    loaded = load_persistent_split_cache(persistent_cache=persistent_cache, split_name=split_name)
    return loaded  # type: ignore[return-value]


# ----------------------------------------------------------------------------------------------------------------------
def _materialize_streaming_split_to_ram(  # NOSONAR - Ignore cognitive complexity
    *,
    streaming_dataset: IterableDataset,
    max_windows: int | None = None,
    num_workers_cache: int = 0,
    shuffle_shots: bool = False,
    seed: int = 0,
    dtype: str | None = None,
    split_name: str | None = None,
    prefetch_factor_cache: int | None = 1,
) -> WindowCachedDataset:
    """Materialize a split directly into RAM without persistent cache."""

    dtype_np = _normalize_cache_dtype(dtype)
    prefetch_factor_i = _normalize_cache_prefetch_factor(prefetch_factor_cache)
    worker_cast = (int(num_workers_cache) > 0) and (dtype_np is not None)
    main_cast = (not worker_cast) and (dtype_np is not None)
    prefix = f"{split_name} | " if split_name else ""

    def _iter_windows() -> Iterable[dict[str, Any]]:
        if num_workers_cache > 0:
            batched_dataset = _ShotBatchedIterableDataset(base_iterable=streaming_dataset, dtype_np=dtype_np)
            loader = DataLoader(
                dataset=batched_dataset,
                batch_size=1,
                num_workers=int(num_workers_cache),
                collate_fn=_cache_collate_identity,
                prefetch_factor=prefetch_factor_i,
                persistent_workers=False,
            )
            for window_list in loader:
                for window in window_list:
                    yield window
        else:
            yield from streaming_dataset

    logger.info(
        "%sStarting in-memory cache materialization: max_windows=%s | num_workers_cache=%d | shuffle_shots=%s",
        prefix,
        "all" if max_windows is None else int(max_windows),
        int(num_workers_cache),
        bool(shuffle_shots),
    )

    # With persistence disabled, gather transformed windows in memory for the map-style DataLoader.
    flat_windows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for n, w in enumerate(_iter_windows(), start=1):
        if main_cast:
            _cast_window_embeddings_inplace(w, dtype=dtype_np)
        flat_windows.append(w)
        if max_windows is not None and n >= int(max_windows):
            break

    if shuffle_shots and flat_windows:
        random.Random(int(seed)).shuffle(flat_windows)

    elapsed_total = max(time.perf_counter() - t0, 1e-12)
    logger.info(
        "%sMaterialized %d tokenized windows in memory (elapsed=%.1fs, avg=%.1f win/s)",
        prefix,
        len(flat_windows),
        elapsed_total,
        len(flat_windows) / elapsed_total,
    )
    return WindowCachedDataset(windows=flat_windows)
