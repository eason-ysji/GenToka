"""
Scan a local TokaMark-style Zarr folder and produce train/val/test shot lists without explicit IDs or CSV splits.

Convention (matches ``MASTStorageManager``): one store per shot, directory names ``{shot_id}.zarr`` with numeric shot_id.

Frozen split: set ``data.local_zarr_split.split_manifest_path`` to a ``.npy`` file. If it exists, train/val/test lists
are loaded from disk (no re-scan, no RNG). If missing, all ``*.zarr`` under ``local_path`` are discovered once,
split using ``generation_seed`` and fractions, then saved for later runs.
"""

from __future__ import annotations

import logging
import os
import random
import hashlib
import json
import fcntl
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable

import numpy as np

from mmt.utils.paths import REPO_ROOT

logger = logging.getLogger("mmt.LocalZarrShots")

_MANIFEST_TRAIN_KEYS = ("train_shot_ids", "train")
_MANIFEST_VAL_KEYS = ("val_shot_ids", "val")
_MANIFEST_TEST_KEYS = ("test_shot_ids", "test")

_FROZEN_SPLIT_SCHEMA = "gentoka.inverse_control.frozen_split_protocol/v1"


# ----------------------------------------------------------------------------------------------------------------------
def split_kwargs_from_data_cfg(cfg_data: Mapping[str, Any]) -> dict[str, Any]:
    """Build kwargs for ``get_train_test_val_shots`` from an experiment data config."""

    split_file_path = cfg_data.get("split_file_path") or cfg_data.get("data_splits_file_path")
    kwargs: dict[str, Any] = {}
    if split_file_path:
        kwargs["data_splits_file_path"] = split_file_path

    _subset = cfg_data.get("subset_of_shots")
    if _subset is not None and isinstance(_subset, int) and _subset > 0:
        kwargs["max_index"] = _subset
    for _yaml_key, _fn_key in (
        ("subset_of_shots_train", "max_index_for_train"),
        ("subset_of_shots_val", "max_index_for_val"),
        ("subset_of_shots_test", "max_index_for_test"),
    ):
        _v = cfg_data.get(_yaml_key)
        if _v is not None and isinstance(_v, int) and _v > 0:
            kwargs[_fn_key] = _v

    return kwargs


# ----------------------------------------------------------------------------------------------------------------------
def _sample_smoke_shot_ids(
    ids: Sequence[int],
    n: int,
    *,
    seed: int,
    salt: str,
    shot_filter: Callable[[int], bool] | None = None,
) -> list[int]:
    """
    Pick ``n`` reproducible pseudo-random, optionally eligible, shots.

    Python's built-in ``hash`` is process-randomized, so it cannot be used to
    derive a reproducible split salt.  A stable digest also makes the selected
    smoke shots auditable across machines and worker processes.

    Selection is over shot identities from a given split, not over window
    indices. Stable split-specific RNG salt prevents identical random streams
    for train, val and test while making repeated smoke setup deterministic.
    """

    pool = [int(x) for x in ids]
    if not pool:
        return []
    # Use a stable split-specific salt so smoke samples are reproducible across processes.
    salt_seed = int.from_bytes(hashlib.sha256(str(salt).encode("utf-8")).digest()[:8], "big")
    rng = random.Random(int(seed) ^ salt_seed)
    rng.shuffle(pool)
    if shot_filter is None:
        return pool[: int(n)]
    selected: list[int] = []
    for shot_id in pool:
        if bool(shot_filter(shot_id)):
            selected.append(shot_id)
            if len(selected) >= int(n):
                break
    return selected


def resolve_smoke_shot_subset(
    cfg_data: Mapping[str, Any],
    *,
    experiment_seed: int = 42,
    n_train: int = 2,
    n_val: int = 1,
    n_test: int = 1,
    shot_filter: Callable[[int], bool] | None = None,
) -> tuple[list[int], list[int], list[int]] | None:
    """
    Resolve a tiny train/val/test shot list for smoke runs.

    Priority:
      1) local Zarr split manifest when discover mode is enabled
      2) explicit_shots_* in legacy/non-discovery configs
      3) CSV split via split_file_path

    Produce a bounded diagnostic cohort using the requested split sizes
    and optional eligibility filtering. Prefer a saved split authority to
    be sure the subset remains in its original train/val/test membership.
    Return lists only; callers may pass the selected IDs to the separate
    symlink-view helper to constrain local discovery without copying data.
    """

    from mast_utils.benchmark_imports import get_train_test_val_shots

    explicit_train = cfg_data.get("explicit_shots_train")
    explicit_val = cfg_data.get("explicit_shots_val")
    explicit_test = cfg_data.get("explicit_shots_test")
    if explicit_train and explicit_val and not cfg_data.get("discover_shots_from_local_zarr"):
        def _explicit(items: Sequence[int], count: int) -> list[int]:
            values = [int(x) for x in items]
            if shot_filter is None:
                return values[:count]
            selected: list[int] = []
            for shot_id in values:
                if bool(shot_filter(shot_id)):
                    selected.append(shot_id)
                    if len(selected) >= count:
                        break
            return selected

        train = _explicit(explicit_train, n_train)
        val = _explicit(explicit_val, n_val)
        test = _explicit(explicit_test or [], n_test)
        return train, val, test

    # Prefer existing split membership when selecting a bounded smoke run.
    split_cfg = cfg_data.get("local_zarr_split") or {}
    manifest = split_cfg.get("split_manifest_path") or split_cfg.get("manifest_path")
    if manifest:
        manifest_path = resolve_repo_relative_path(str(manifest))
        if manifest_path.is_file():
            split = np.load(manifest_path, allow_pickle=True).item()
            train = _sample_smoke_shot_ids(
                split.get("train_shot_ids", []),
                n_train,
                seed=experiment_seed,
                salt="train",
                shot_filter=shot_filter,
            )
            val = _sample_smoke_shot_ids(
                split.get("val_shot_ids", []),
                n_val,
                seed=experiment_seed,
                salt="val",
                shot_filter=shot_filter,
            )
            test = _sample_smoke_shot_ids(
                split.get("test_shot_ids", []),
                n_test,
                seed=experiment_seed,
                salt="test",
                shot_filter=shot_filter,
            )
            if train and val:
                return train, val, test

    train_full, test_full, val_full = get_train_test_val_shots(**split_kwargs_from_data_cfg(cfg_data))
    if not train_full or not val_full:
        return None

    train = _sample_smoke_shot_ids(
        train_full, n_train, seed=experiment_seed, salt="train", shot_filter=shot_filter
    )
    val = _sample_smoke_shot_ids(val_full, n_val, seed=experiment_seed, salt="val", shot_filter=shot_filter)
    test = _sample_smoke_shot_ids(
        test_full, n_test, seed=experiment_seed, salt="test", shot_filter=shot_filter
    )
    return train, val, test


# ----------------------------------------------------------------------------------------------------------------------
def resolve_repo_relative_path(raw: str | Path) -> Path:
    """Resolve config path relative to GenToka repository root when not absolute."""

    p = Path(raw).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (REPO_ROOT / p).resolve()


# ----------------------------------------------------------------------------------------------------------------------
def _coerce_int_id_list(raw: Any) -> list[int]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [int(x) for x in raw]
    return [int(x) for x in np.asarray(raw).ravel()]


def validate_shot_splits(
    train: Sequence[int],
    val: Sequence[int],
    test: Sequence[int],
    *,
    source: str,
) -> tuple[list[int], list[int], list[int]]:
    """Validate positive, unique and pairwise-disjoint split identities."""

    normalized: dict[str, list[int]] = {}
    seen: set[int] = set()
    # Validate split membership on normalized IDs to detect duplicate shots and split leakage.
    for name, raw in (("train", train), ("val", val), ("test", test)):
        values: list[int] = []
        for index, shot_id in enumerate(raw):
            if isinstance(shot_id, (bool, np.bool_)):
                raise ValueError(
                    f"{source} split {name!r} contains boolean shot ID at index {index}."
                )
            value = int(shot_id)
            if value <= 0:
                raise ValueError(
                    f"{source} split {name!r} contains non-positive shot ID {value}."
                )
            values.append(value)
        if len(values) != len(set(values)):
            raise ValueError(f"{source} split {name!r} contains duplicate shot IDs.")
        overlap = seen.intersection(values)
        if overlap:
            preview = sorted(overlap)[:20]
            raise ValueError(
                f"{source} split {name!r} overlaps an earlier split: {preview!r}."
            )
        seen.update(values)
        normalized[name] = values
    return normalized["train"], normalized["val"], normalized["test"]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolved_split_hash(train: Sequence[int], val: Sequence[int], test: Sequence[int]) -> str:
    payload = {"train": list(train), "val": list(val), "test": list(test)}
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_frozen_split_protocol(
    cfg_data: Mapping[str, Any],
) -> tuple[dict[str, Any], Path, tuple[list[int], list[int], list[int]]] | None:
    """
    Load and verify an optional immutable Task-5 split sidecar.

    Input data.frozen_split_protocol provides an explicit path and expected
    SHA-256 for the sidecar. Validate its schema, referenced manifest path
    and bytes, decoded counts and ordered resolved shot-ID hash. Return the
    decoded dictionary, path and (train, val, test) lists, or None when the
    optional authority is not configured. A frozen manifest must never be
    regenerated during runtime discovery.
    """

    raw = cfg_data.get("frozen_split_protocol")
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError("data.frozen_split_protocol must be a mapping.")
    path_raw = raw.get("path")
    expected_sidecar_sha = str(raw.get("sha256") or "").strip()
    if not isinstance(path_raw, str) or not path_raw.strip() or len(expected_sidecar_sha) != 64:
        raise ValueError(
            "data.frozen_split_protocol requires non-empty path and 64-character sha256."
        )
    path = resolve_repo_relative_path(path_raw)
    if not path.is_file():
        raise FileNotFoundError(f"Frozen split protocol is absent: {path}")
    # Verify the protocol bytes before trusting any of its manifest references.
    actual_sidecar_sha = _sha256_file(path)
    if actual_sidecar_sha != expected_sidecar_sha:
        raise ValueError(
            "Frozen split protocol SHA mismatch: "
            f"expected={expected_sidecar_sha}, actual={actual_sidecar_sha}, path={path}."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != _FROZEN_SPLIT_SCHEMA:
        raise ValueError(f"Unsupported frozen split protocol: {path}")
    manifest = payload.get("manifest")
    if not isinstance(manifest, Mapping):
        raise TypeError("Frozen split protocol manifest must be a mapping.")
    manifest_raw = manifest.get("path")
    expected_manifest_sha = str(manifest.get("sha256") or "").strip()
    if not isinstance(manifest_raw, str) or not manifest_raw.strip() or len(expected_manifest_sha) != 64:
        raise ValueError("Frozen split protocol manifest path/SHA is incomplete.")
    manifest_path = resolve_repo_relative_path(manifest_raw)
    configured_split = cfg_data.get("local_zarr_split") or {}
    configured_raw = configured_split.get("split_manifest_path") or configured_split.get("manifest_path")
    if configured_raw is None:
        raise ValueError("Frozen split protocol requires data.local_zarr_split.split_manifest_path.")
    configured_path = resolve_repo_relative_path(str(configured_raw))
    if configured_path != manifest_path:
        raise ValueError(
            "Configured split manifest disagrees with frozen Task-5 authority: "
            f"configured={configured_path}, authority={manifest_path}."
        )
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Frozen split manifest is absent; runtime regeneration is forbidden: {manifest_path}"
        )
    actual_manifest_sha = _sha256_file(manifest_path)
    if actual_manifest_sha != expected_manifest_sha:
        raise ValueError(
            "Frozen split manifest SHA mismatch: "
            f"expected={expected_manifest_sha}, actual={actual_manifest_sha}."
        )
    # Validate decoded membership in addition to the manifest's raw file digest.
    splits = load_shot_split_manifest(manifest_path)
    train, val, test = splits
    expected_counts = manifest.get("counts")
    actual_counts = {"train": len(train), "val": len(val), "test": len(test)}
    if expected_counts != actual_counts:
        raise ValueError(
            f"Frozen split counts disagree: expected={expected_counts!r}, actual={actual_counts!r}."
        )
    expected_hash = str(manifest.get("ordered_resolved_shot_ids_sha256") or "")
    actual_hash = _resolved_split_hash(train, val, test)
    if expected_hash != actual_hash:
        raise ValueError(
            "Frozen split ordered identity hash disagrees: "
            f"expected={expected_hash}, actual={actual_hash}."
        )
    return payload, path, splits


def _validate_against_frozen_protocol(
    cfg_data: Mapping[str, Any],
    train: Sequence[int],
    val: Sequence[int],
    test: Sequence[int],
) -> tuple[list[int], list[int], list[int]]:
    """
    Always validate positivity, uniqueness and pairwise split disjointness.
    Formal runs require exact ordered lists; explicit diagnostic subset mode
    allows fewer IDs but never moves a shot into a different frozen split.
    """
    actual = validate_shot_splits(train, val, test, source="resolved")
    frozen = load_frozen_split_protocol(cfg_data)
    if frozen is None:
        return actual
    expected = frozen[2]
    # Only explicitly derived smoke/pilot cohorts may relax the exact frozen membership requirement.
    if bool(cfg_data.get("frozen_split_allow_subset", False)):
        for name, values, authority in zip(("train", "val", "test"), actual, expected):
            missing = [shot_id for shot_id in values if shot_id not in set(authority)]
            if missing:
                raise ValueError(
                    f"Derived split {name!r} contains shots outside its frozen authority: {missing[:20]!r}."
                )
    elif actual != expected:
        raise ValueError(
            "Resolved Task-5 split does not exactly match its frozen authority; "
            "set frozen_split_allow_subset only for an explicitly derived smoke/pilot cohort."
        )
    return actual


# ----------------------------------------------------------------------------------------------------------------------
def _pick_manifest_array(data: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in data:
            return data[k]
    raise KeyError(f"Manifest dict missing keys (tried any of): {keys!r}. Available: {sorted(data)!r}")


# ----------------------------------------------------------------------------------------------------------------------
def load_shot_split_manifest(path: Path) -> tuple[list[int], list[int], list[int]]:
    """Load train / val / test shot IDs (manifest returns semantic train, val, test order)."""

    if not path.is_file():
        raise FileNotFoundError(f"Shot split manifest not found: {path}")

    # The benchmark's historical manifest format is a scalar NumPy object containing a split dictionary.
    blob = np.load(path, allow_pickle=True)
    if not isinstance(blob, np.ndarray) or blob.ndim != 0:
        raise ValueError(f"Shot split manifest must be a pickled 0-d ndarray at {path}.")

    payload = blob.item()
    if not isinstance(payload, dict):
        raise TypeError(f"Shot split manifest payload must be a dict at {path}, got {type(payload)!r}")

    train = _coerce_int_id_list(_pick_manifest_array(payload, _MANIFEST_TRAIN_KEYS))
    val = _coerce_int_id_list(_pick_manifest_array(payload, _MANIFEST_VAL_KEYS))
    test = _coerce_int_id_list(_pick_manifest_array(payload, _MANIFEST_TEST_KEYS))

    return validate_shot_splits(train, val, test, source=str(path))


# ----------------------------------------------------------------------------------------------------------------------
def ensure_local_zarr_symlink_view(local_path: str, shot_ids: list[int], *, view_name: str) -> Path:
    """
    Build a tiny local Zarr directory view containing symlinks for selected shots.

    This keeps smoke tests from listing a very large shared Zarr directory while still letting downstream code use the
    normal ``{shot_id}.zarr`` directory convention.

    The view restricts local discovery to the intended shot cohort without
    duplicating source arrays. Use a filesystem lock around view maintenance
    because distributed workers may initialize smoke configuration before
    their process group exists.
    """

    override_raw = os.environ.get("GENTOKA_LOCAL_ZARR_PATH", "").strip()
    source_root = Path(override_raw or local_path).expanduser()
    if not source_root.is_absolute():
        source_root = (REPO_ROOT / source_root).resolve()
    if override_raw and not source_root.is_dir():
        raise NotADirectoryError(f"GENTOKA_LOCAL_ZARR_PATH is not a directory: {source_root}")
    if not source_root.is_dir():
        raise NotADirectoryError(f"local_path is not a directory: {source_root}")

    safe_name = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(view_name)).strip("._")
    if not safe_name:
        safe_name = "smoke"
    views_root = REPO_ROOT / "runs" / "smoke_zarr_views"
    views_root.mkdir(parents=True, exist_ok=True)
    view_root = views_root / safe_name
    lock_path = views_root / f".{safe_name}.lock"
    # Smoke overrides run before process-group initialization, so all torchrun
    # ranks can enter here concurrently. Serialize the small symlink update
    # rather than relying on a metadata check/create race over shared storage.
    # Hold the lock across view creation so concurrent ranks agree on the same shot links.
    with lock_path.open("a+", encoding="utf-8") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        view_root.mkdir(parents=True, exist_ok=True)

        for shot_id in sorted({int(x) for x in shot_ids}):
            src = source_root / f"{shot_id}.zarr"
            if not src.is_dir():
                logger.warning("Smoke Zarr view skips missing shot store: %s", src)
                continue
            dst = view_root / src.name
            if dst.is_symlink():
                try:
                    if dst.resolve() == src.resolve():
                        continue
                except OSError:
                    pass
                # Generated smoke views are allowed to follow an explicitly
                # changed data-root override across reruns.
                dst.unlink()
            elif dst.exists():
                raise FileExistsError(f"Smoke Zarr view target already exists and is not a symlink: {dst}")
            try:
                dst.symlink_to(src, target_is_directory=True)
            except FileExistsError:
                # Defensive fallback for non-cooperating creators. Exact
                # idempotent links are safe; conflicting targets still fail.
                if dst.is_symlink():
                    try:
                        if dst.resolve() == src.resolve():
                            continue
                    except OSError:
                        pass
                raise
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)

    logger.info("Smoke Zarr view ready: %s", view_root)
    return view_root


# ----------------------------------------------------------------------------------------------------------------------
def save_shot_split_manifest(path: Path, train: list[int], val: list[int], test: list[int]) -> None:
    """Write train / val / test shot IDs to a single ``.npy`` (0-d object array wrapping dict + int64 vectors)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    # Retain the scalar object format expected by the benchmark manifest reader.
    payload = {
        "train_shot_ids": np.asarray(train, dtype=np.int64),
        "val_shot_ids": np.asarray(val, dtype=np.int64),
        "test_shot_ids": np.asarray(test, dtype=np.int64),
    }
    holder = np.empty((), dtype=object)
    holder[()] = payload
    np.save(path, holder, allow_pickle=True)
    logger.info("Wrote shot split manifest → %s", path)


# ----------------------------------------------------------------------------------------------------------------------
def list_local_zarr_shot_ids(local_path: str) -> list[int]:
    """
    Collect shot IDs from ``*.zarr`` filenames under ``local_path``.
    """

    root = Path(local_path)
    if not root.is_dir():
        raise NotADirectoryError(f"local_path is not a directory: {root}")

    out: list[int] = []
    for p in root.iterdir():
        if not p.is_dir():
            continue
        if not p.name.endswith(".zarr"):
            continue
        stem = p.name[:-5]
        if not stem.isdigit():
            logger.warning("Skip non-numeric Zarr stem: %s", p.name)
            continue
        out.append(int(stem))

    return sorted(set(out))


# ----------------------------------------------------------------------------------------------------------------------
def _allocate_split_counts(n: int, tr: float, va: float, te: float) -> tuple[int, int, int]:
    """
    Largest-reminder style integer allocation so counts sum to ``n``.

    Start from integer floors of fraction*n and allocate any remaining
    shots by largest fractional remainder. Attempt to keep train nonempty,
    and val nonempty for n>=2 with positive requested fraction. Adjust
    counts to preserve the total; small datasets need not have a test shot.
    """

    total = float(tr + va + te)
    if abs(total - 1.0) > 1e-5:
        raise ValueError(f"train/val/test fractions must sum to 1.0, got {total:.6g}")

    if n == 0:
        return 0, 0, 0

    # Allocate integer split sizes by largest remainder before ensuring usable small splits.
    raw = [n * tr, n * va, n * te]
    counts = [int(x) for x in raw]
    rem = n - sum(counts)
    order = sorted(range(3), key=lambda i: (raw[i] - counts[i], i), reverse=True)
    for k in range(rem):
        counts[order[k % 3]] += 1

    if counts[0] == 0:
        counts[0] = 1
        if counts[2] > 0:
            counts[2] -= 1
        elif counts[1] > 0:
            counts[1] -= 1
        elif n > 1:
            counts[0] -= 1
            counts[1] += 1

    if n >= 2 and va > 1e-12 and counts[1] == 0:
        counts[1] = 1
        if counts[2] > 0:
            counts[2] -= 1
        else:
            counts[0] = max(1, counts[0] - 1)

    while sum(counts) > n:
        mi = max(range(3), key=lambda i: counts[i])
        counts[mi] -= 1
    while sum(counts) < n:
        counts[2] += 1

    return counts[0], counts[1], counts[2]


# ----------------------------------------------------------------------------------------------------------------------
def split_train_val_test(
    shot_ids: list[int],
    *,
    seed: int,
    train_fraction: float,
    val_fraction: float,
    test_fraction: float,
) -> tuple[list[int], list[int], list[int]]:
    # Shuffle once before slicing so every shot belongs to exactly one partition.
    """
    Shuffle a copy of the ID list using the specified seed, compute integer
    split counts, then slice into disjoint train/val/test lists. Splitting
    happens at shot level so windows from the same discharge cannot cross
    split boundaries.
    """
    rng = random.Random(int(seed))
    pool = list(shot_ids)
    rng.shuffle(pool)
    n = len(pool)
    n_tr, n_va, n_te = _allocate_split_counts(n, train_fraction, val_fraction, test_fraction)
    a = pool[:n_tr]
    b = pool[n_tr : n_tr + n_va]
    c = pool[n_tr + n_va :]
    assert len(a) + len(b) + len(c) == n  # noqa: S101 — invariant for debugging splits
    return a, b, c


# ----------------------------------------------------------------------------------------------------------------------
def get_train_val_test_shot_lists(
    cfg_data: Mapping[str, Any],
    *,
    experiment_seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    """
    Resolve train / val / test shot ID lists from ``cfg_mmt.data``-compatible mapping.

    Modes:

    - ``discover_shots_from_local_zarr: true`` — read ``split_manifest_path`` ``.npy`` if present (frozen lists); else scan
      ``local_path`` once, split via ``generation_seed`` and fractions (``local_zarr_split``), write manifest. Requires
      ``local: true`` and ``local_path`` set.

    - ``explicit_shots_train`` present — legacy explicit lists (+ optional explicit val/test).

    - Else — CSV-based ``get_train_test_val_shots`` with optional subset caps.

    Raises
    ------
    ValueError / NotADirectoryError
        On invalid discovery configuration or empty scan result.

    Compatibility detail: the public return order is (train, test, val),
    matching the upstream helper even though the saved .npy manifest and most
    internal routines use (train, val, test). Manifest membership takes
    precedence over a generation seed once the manifest exists. A new scan
    uses the supplied generation seed (or experiment_seed fallback);
    frozen protocol validation is still applied to every returned cohort.
    """

    from mast_utils.benchmark_imports import get_train_test_val_shots

    # Local discovery takes precedence over explicitly listed shots and benchmark CSV defaults.
    if cfg_data.get("discover_shots_from_local_zarr"):
        lp = cfg_data.get("local_path")
        if not lp:
            raise ValueError("`data.discover_shots_from_local_zarr` requires `data.local_path` to be set.")
        if not bool(cfg_data.get("local", True)):
            raise ValueError("`data.discover_shots_from_local_zarr` is only meaningful with `data.local: true`.")
        split = cfg_data.get("local_zarr_split") or {}
        manifest_raw = split.get("split_manifest_path") or split.get("manifest_path")
        if not manifest_raw:
            raise ValueError(
                "When `discover_shots_from_local_zarr` is true, set `data.local_zarr_split.split_manifest_path` "
                "to a `.npy` file (loads when present, or computed once then saved)."
            )
        manifest_path = resolve_repo_relative_path(str(manifest_raw))

        # A frozen protocol is an immutable authority, not a request to create
        # a new random split. Validate it before the legacy discovery fallback.
        if cfg_data.get("frozen_split_protocol") is not None:
            load_frozen_split_protocol(cfg_data)

        if manifest_path.is_file():
            train_shots, val_shots, test_shots = load_shot_split_manifest(manifest_path)
            train_shots, val_shots, test_shots = _validate_against_frozen_protocol(
                cfg_data, train_shots, val_shots, test_shots
            )
            logger.info(
                "Loaded shot split manifest: %s | train=%d val=%d test=%d",
                manifest_path,
                len(train_shots),
                len(val_shots),
                len(test_shots),
            )
            return train_shots, test_shots, val_shots

        ids = list_local_zarr_shot_ids(str(lp))
        if not ids:
            raise ValueError(f"No `*.zarr` stores found under `{lp}`.")

        gen_opt = split.get("generation_seed", split.get("seed"))
        seed_use = experiment_seed if (gen_opt is None or gen_opt == "") else int(gen_opt)
        tf = float(split.get("train_fraction", 0.8))
        vf = float(split.get("val_fraction", 0.1))
        tef = float(split.get("test_fraction", 0.1))

        train_shots, val_shots, test_shots = split_train_val_test(
            ids,
            seed=seed_use,
            train_fraction=tf,
            val_fraction=vf,
            test_fraction=tef,
        )
        train_shots, val_shots, test_shots = _validate_against_frozen_protocol(
            cfg_data, train_shots, val_shots, test_shots
        )
        save_shot_split_manifest(manifest_path, train_shots, val_shots, test_shots)

        logger.info(
            "Local Zarr discovery (new manifest): root=%s | found=%d | train=%d val=%d test=%d | manifest=%s",
            lp,
            len(ids),
            len(train_shots),
            len(val_shots),
            len(test_shots),
            manifest_path,
        )

        return train_shots, test_shots, val_shots

    # If discovery is disabled, explicit lists override the benchmark's CSV selection.
    _ex_tr = cfg_data.get("explicit_shots_train")
    if _ex_tr is not None:
        train_shots = [int(x) for x in _ex_tr]
        _ex_va = cfg_data.get("explicit_shots_val")
        val_shots = [int(x) for x in _ex_va] if _ex_va is not None else []
        _ex_te = cfg_data.get("explicit_shots_test")
        test_shots = [int(x) for x in _ex_te] if _ex_te is not None else []
        train_shots, val_shots, test_shots = _validate_against_frozen_protocol(
            cfg_data, train_shots, val_shots, test_shots
        )
        return train_shots, test_shots, val_shots

    _subset = cfg_data.get("subset_of_shots")
    _kw = split_kwargs_from_data_cfg(cfg_data)
    train_shots, test_shots, val_shots = get_train_test_val_shots(**_kw)
    train_shots, val_shots, test_shots = _validate_against_frozen_protocol(
        cfg_data, train_shots, val_shots, test_shots
    )
    return train_shots, test_shots, val_shots
