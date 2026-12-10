"""Output-target normalization and its persisted diffusion contract.

This is distinct from the native signal standardization performed by the data
pipeline before encoding. It transforms only the output coefficient vectors
used by the diffusion process, and is inverted after sampling but before codec
decoding. Context coefficients are not passed through this normalizer.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from mmt.utils.distributed import get_rank, get_world_size, is_distributed, is_rank0


logger = logging.getLogger("mmt.DiffusionNorm")

NORMALIZER_FILENAME = "diffusion_output_normalizer.pt"
NORMALIZER_CONTRACT_VERSION = 1

_MODE_ALIASES = {
    "": "none",
    "none": "none",
    "off": "none",
    "false": "none",
    "0": "none",
    "standardize": "standardize",
    "per_coefficient": "standardize",
    "signal_scalar": "signal_scalar",
    "per_signal": "signal_scalar",
    "per_signal_scalar": "signal_scalar",
}


def canonical_output_normalization_mode(mode: Any) -> str:
    """Return the canonical normalization mode or fail on an unknown value."""

    key = str(mode if mode is not None else "none").strip().lower()
    try:
        return _MODE_ALIASES[key]
    except KeyError as exc:
        raise ValueError(
            "diffusion.output_normalization.mode must be one of: none, standardize, "
            "per_coefficient, signal_scalar, per_signal, per_signal_scalar; "
            f"got {mode!r}."
        ) from exc


def _canonical_output_space(output_space: Any) -> str:
    space = str(output_space if output_space is not None else "dct").strip().lower()
    if space not in {"dct", "native"}:
        raise ValueError(f"diffusion.output_space must be 'dct' or 'native', got {output_space!r}.")
    return space


def _positive_std_floor(std_floor: Any) -> float:
    value = float(std_floor)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"diffusion.output_normalization.std_floor must be finite and > 0, got {std_floor!r}.")
    return value


def _target_dim_and_shape(spec: Any, *, output_space: str) -> tuple[int, tuple[int, ...]]:
    sid = int(spec.signal_id)
    name = str(getattr(spec, "name", sid))
    if output_space == "dct":
        dim = int(getattr(spec, "embedding_dim", 0) or 0)
        if dim <= 0:
            raise ValueError(f"Output sid={sid} ({name}) has invalid DCT embedding_dim={dim}.")
        return dim, (dim,)

    native_shape = tuple(int(value) for value in (getattr(spec, "native_shape", ()) or ()))
    if not native_shape or any(value <= 0 for value in native_shape):
        raise ValueError(
            f"Native diffusion output sid={sid} ({name}) requires a non-empty, positive native_shape; "
            f"got {native_shape!r}."
        )
    shape_dim = int(math.prod(native_shape))
    native_dim = int(getattr(spec, "native_dim", 0) or 0)
    if native_dim <= 0:
        raise ValueError(f"Native diffusion output sid={sid} ({name}) has invalid native_dim={native_dim}.")
    if native_dim != shape_dim:
        raise ValueError(
            f"Native diffusion output sid={sid} ({name}) contract is inconsistent: "
            f"native_dim={native_dim}, product(native_shape={native_shape})={shape_dim}."
        )
    return native_dim, native_shape


def build_output_normalization_contract(
    *,
    output_specs: Iterable[Any],
    output_space: str,
    mode: str,
    std_floor: float,
) -> dict[str, Any]:
    """Build the JSON-serializable contract tied to normalizer statistics."""

    space = _canonical_output_space(output_space)
    canonical_mode = canonical_output_normalization_mode(mode)
    floor = _positive_std_floor(std_floor)
    signals: list[dict[str, Any]] = []
    seen_sids: set[int] = set()
    # Include target dimensions and native shape in the artifact contract so it cannot be reused for a different output representation.
    for spec in output_specs:
        sid = int(spec.signal_id)
        if sid in seen_sids:
            raise ValueError(f"Duplicate output signal_id={sid} while building the normalization contract.")
        seen_sids.add(sid)
        target_dim, target_shape = _target_dim_and_shape(spec, output_space=space)
        native_shape = tuple(int(value) for value in (getattr(spec, "native_shape", ()) or ()))
        signals.append(
            {
                "signal_id": sid,
                "name": str(getattr(spec, "name", sid)),
                "role": str(getattr(spec, "role", "output")),
                "modality": str(getattr(spec, "modality", "")),
                "embedding_dim": int(getattr(spec, "embedding_dim", 0) or 0),
                "native_shape": list(native_shape),
                "native_dim": int(getattr(spec, "native_dim", 0) or 0),
                "target_shape": list(target_shape),
                "target_dim": int(target_dim),
            }
        )
    if not signals and canonical_mode != "none":
        raise ValueError("Enabled diffusion output normalization requires at least one output SignalSpec.")
    signals.sort(key=lambda item: int(item["signal_id"]))
    return {
        "version": NORMALIZER_CONTRACT_VERSION,
        "output_space": space,
        "mode": canonical_mode,
        "std_floor": floor,
        "signals": signals,
    }


def _contract_signals_by_sid(contract: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    raw_signals = contract.get("signals")
    if not isinstance(raw_signals, list):
        raise ValueError("Diffusion output normalizer contract field 'signals' must be a list.")
    signals: dict[int, Mapping[str, Any]] = {}
    for item in raw_signals:
        if not isinstance(item, Mapping) or "signal_id" not in item:
            raise ValueError("Every diffusion output normalizer contract signal must contain signal_id.")
        sid = int(item["signal_id"])
        if sid in signals:
            raise ValueError(f"Duplicate signal_id={sid} in diffusion output normalizer contract.")
        signals[sid] = item
    return signals


def _validate_contract_schema(contract: Mapping[str, Any]) -> dict[str, Any]:
    version = int(contract.get("version", 0))
    if version != NORMALIZER_CONTRACT_VERSION:
        raise ValueError(
            f"Unsupported diffusion output normalizer contract version={version}; "
            f"expected {NORMALIZER_CONTRACT_VERSION}."
        )
    space = _canonical_output_space(contract.get("output_space"))
    mode = canonical_output_normalization_mode(contract.get("mode"))
    floor = _positive_std_floor(contract.get("std_floor", 1e-6))
    signals_by_sid = _contract_signals_by_sid(contract)
    signals: list[dict[str, Any]] = []
    for sid, item in signals_by_sid.items():
        target_dim = int(item.get("target_dim", 0))
        target_shape = tuple(int(value) for value in (item.get("target_shape") or ()))
        if target_dim <= 0 or not target_shape or int(math.prod(target_shape)) != target_dim:
            raise ValueError(
                f"Invalid target shape/dimension for sid={sid} in diffusion output normalizer contract: "
                f"target_shape={target_shape}, target_dim={target_dim}."
            )
        if space == "native":
            native_shape = tuple(int(value) for value in (item.get("native_shape") or ()))
            native_dim = int(item.get("native_dim", 0))
            if not native_shape or int(math.prod(native_shape)) != native_dim or native_dim != target_dim:
                raise ValueError(
                    f"Invalid native shape/dimension for sid={sid} in diffusion output normalizer contract: "
                    f"native_shape={native_shape}, native_dim={native_dim}, target_dim={target_dim}."
                )
        normalized = dict(item)
        normalized["signal_id"] = sid
        for key in ("embedding_dim", "native_dim", "target_dim"):
            normalized[key] = int(normalized.get(key, 0))
        for key in ("native_shape", "target_shape"):
            normalized[key] = [int(value) for value in (normalized.get(key) or [])]
        normalized["name"] = str(normalized.get("name", sid))
        normalized["role"] = str(normalized.get("role", "output"))
        normalized["modality"] = str(normalized.get("modality", ""))
        signals.append(normalized)
    signals.sort(key=lambda item: int(item["signal_id"]))
    return {
        "version": version,
        "output_space": space,
        "mode": mode,
        "std_floor": floor,
        "signals": signals,
    }


def _raise_contract_mismatch(*, actual: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    for key in ("output_space", "mode", "std_floor"):
        if actual.get(key) != expected.get(key):
            raise ValueError(
                f"Diffusion output normalizer contract mismatch for {key}: "
                f"artifact={actual.get(key)!r}, expected={expected.get(key)!r}."
            )

    actual_signals = _contract_signals_by_sid(actual)
    expected_signals = _contract_signals_by_sid(expected)
    if set(actual_signals) != set(expected_signals):
        raise ValueError(
            "Diffusion output normalizer SID contract mismatch: "
            f"artifact={sorted(actual_signals)}, expected={sorted(expected_signals)}."
        )
    fields = (
        "name",
        "role",
        "modality",
        "embedding_dim",
        "native_shape",
        "native_dim",
        "target_shape",
        "target_dim",
    )
    for sid in sorted(expected_signals):
        actual_signal = actual_signals[sid]
        expected_signal = expected_signals[sid]
        for key in fields:
            if actual_signal.get(key) != expected_signal.get(key):
                raise ValueError(
                    f"Diffusion output normalizer signal contract mismatch for sid={sid}, field={key}: "
                    f"artifact={actual_signal.get(key)!r}, expected={expected_signal.get(key)!r}."
                )


class DiffusionOutputNormalizer:
    """
    Apply an invertible affine transform independently to each output signal.

    Statistics are stored by output signal ID, with one mean and scale entry
    per coefficient. In signal_scalar mode the same scale is repeated across
    that signal's coefficients. The saved contract binds these vectors to the
    target dimensions, signal identities and normalization settings.

    This normalization is separate from native mean/std scaling. For retained
    codec vectors x with shape (B,D_sid), z=(x-mean_sid)/std_sid, before
    DiffusionSchedule adds unit Gaussian noise. Both means and scales have
    D_sid elements; signal_scalar mode uses equal scale across coordinates
    but retains coordinate-specific means. The sampler reverses z->x once
    before codec decoding. Fitted statistics, counts and codec/shape metadata
    are persisted as a contract so resume and evaluation do not silently use
    a different output coordinate system.
    """

    def __init__(
        self,
        *,
        stats: Mapping[int, Mapping[str, torch.Tensor | int]],
        mode: str = "standardize",
        std_floor: float = 1e-6,
        contract: Mapping[str, Any] | None = None,
    ) -> None:
        self.mode = canonical_output_normalization_mode(mode)
        self.std_floor = _positive_std_floor(std_floor)
        self.contract = _validate_contract_schema(contract) if isinstance(contract, Mapping) else None
        self.legacy_contract_inferred = False
        if self.contract is not None:
            if self.contract["mode"] != self.mode:
                raise ValueError(
                    "Diffusion output normalizer payload mode disagrees with its contract: "
                    f"payload={self.mode!r}, contract={self.contract['mode']!r}."
                )
            if self.contract["std_floor"] != self.std_floor:
                raise ValueError(
                    "Diffusion output normalizer payload std_floor disagrees with its contract: "
                    f"payload={self.std_floor!r}, contract={self.contract['std_floor']!r}."
                )

        self.stats: dict[int, dict[str, torch.Tensor | int]] = {}
        for sid_raw, stat in stats.items():
            sid = int(sid_raw)
            if not isinstance(stat, Mapping) or "mean" not in stat or "std" not in stat:
                raise ValueError(f"Diffusion output normalizer statistics for sid={sid} require mean and std.")
            mean = torch.as_tensor(stat["mean"], dtype=torch.float32).detach().cpu().reshape(-1)
            std = torch.as_tensor(stat["std"], dtype=torch.float32).detach().cpu().reshape(-1)
            count = int(stat.get("count", 0))
            if mean.numel() <= 0 or std.numel() != mean.numel():
                raise ValueError(
                    f"Invalid diffusion output normalizer statistic dimensions for sid={sid}: "
                    f"mean={mean.numel()}, std={std.numel()}."
                )
            if not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(std).all()):
                raise ValueError(f"Non-finite diffusion output normalizer statistics for sid={sid}.")
            if bool((std <= 0.0).any()):
                raise ValueError(f"Non-positive diffusion output normalizer std for sid={sid}.")
            if self.mode != "none" and count <= 0:
                raise ValueError(f"Enabled diffusion output normalizer has no observations for sid={sid}.")
            std = std.clamp_min(self.std_floor)
            if self.mode == "signal_scalar" and not torch.allclose(
                std, std[:1].expand_as(std), rtol=1e-6, atol=max(1e-8, self.std_floor * 1e-3)
            ):
                raise ValueError(f"signal_scalar normalizer requires one shared std for sid={sid}.")
            self.stats[sid] = {"mean": mean, "std": std, "count": count}

        if self.mode != "none" and not self.stats:
            raise ValueError("Enabled diffusion output normalizer contains no signal statistics.")
        if self.mode == "none" and self.stats:
            raise ValueError("Disabled diffusion output normalizer (mode=none) must not contain statistics.")
        self._validate_stats_against_contract()

    @property
    def enabled(self) -> bool:
        return self.mode != "none"

    @property
    def output_space(self) -> str | None:
        if self.contract is None:
            return None
        return str(self.contract["output_space"])

    def _validate_stats_against_contract(self) -> None:
        if self.contract is None:
            return
        signals = _contract_signals_by_sid(self.contract)
        if self.enabled and set(signals) != set(self.stats):
            raise ValueError(
                "Diffusion output normalizer statistics/contract SID mismatch: "
                f"stats={sorted(self.stats)}, contract={sorted(signals)}."
            )
        for sid, stat in self.stats.items():
            expected_dim = int(signals[sid]["target_dim"])
            actual_dim = int(torch.as_tensor(stat["mean"]).numel())
            if actual_dim != expected_dim:
                raise ValueError(
                    f"Diffusion output normalizer dimension mismatch for sid={sid}: "
                    f"stats={actual_dim}, contract={expected_dim}."
                )

    def validate_contract(
        self,
        *,
        output_specs: Iterable[Any],
        output_space: str,
        mode: str,
        std_floor: float,
        expected_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Validate artifact, config/checkpoint metadata and current SignalSpecs together."""

        # Reconstruct the expected statistics contract from the current signal registry before accepting a saved artifact.
        expected = build_output_normalization_contract(
            output_specs=output_specs,
            output_space=output_space,
            mode=mode,
            std_floor=std_floor,
        )
        if self.mode != expected["mode"]:
            raise ValueError(
                "Diffusion output normalizer mode mismatch: "
                f"artifact={self.mode!r}, expected={expected['mode']!r}."
            )
        if self.std_floor != expected["std_floor"]:
            raise ValueError(
                "Diffusion output normalizer std_floor mismatch: "
                f"artifact={self.std_floor!r}, expected={expected['std_floor']!r}."
            )

        if self.contract is None:
            # Legacy artifacts did not persist target-space metadata. Current specs
            # still make SID and target-dimension validation strict; all newly saved
            # artifacts contain the complete contract.
            expected_signals = _contract_signals_by_sid(expected)
            if set(self.stats) != set(expected_signals):
                raise ValueError(
                    "Legacy diffusion output normalizer SID mismatch: "
                    f"artifact={sorted(self.stats)}, expected={sorted(expected_signals)}."
                )
            for sid, stat in self.stats.items():
                actual_dim = int(torch.as_tensor(stat["mean"]).numel())
                expected_dim = int(expected_signals[sid]["target_dim"])
                if actual_dim != expected_dim:
                    raise ValueError(
                        f"Legacy diffusion output normalizer dimension mismatch for sid={sid}: "
                        f"artifact={actual_dim}, expected={expected_dim}."
                    )
            self.contract = expected
            self.legacy_contract_inferred = True
            logger.warning(
                "Loaded legacy diffusion output normalizer without an embedded contract; "
                "validated SID/dimensions and inferred output_space=%s from current checkpoint/config.",
                expected["output_space"],
            )
        else:
            _raise_contract_mismatch(actual=self.contract, expected=expected)

        self._validate_stats_against_contract()
        if expected_metadata is not None:
            self.validate_metadata(expected_metadata)

    def validate_metadata(self, metadata: Mapping[str, Any]) -> None:
        """Fail if config/checkpoint metadata disagrees with the loaded artifact."""

        if "mode" in metadata:
            metadata_mode = canonical_output_normalization_mode(metadata["mode"])
            if metadata_mode != self.mode:
                raise ValueError(
                    "Checkpoint/config normalization mode disagrees with the normalizer artifact: "
                    f"metadata={metadata_mode!r}, artifact={self.mode!r}."
                )
        if "std_floor" in metadata and float(metadata["std_floor"]) != self.std_floor:
            raise ValueError(
                "Checkpoint/config normalization std_floor disagrees with the normalizer artifact: "
                f"metadata={float(metadata['std_floor'])!r}, artifact={self.std_floor!r}."
            )
        if "output_space" in metadata and self.output_space is not None:
            metadata_space = _canonical_output_space(metadata["output_space"])
            if metadata_space != self.output_space:
                raise ValueError(
                    "Checkpoint normalization output_space disagrees with the normalizer artifact: "
                    f"metadata={metadata_space!r}, artifact={self.output_space!r}."
                )
        metadata_contract = metadata.get("contract")
        if isinstance(metadata_contract, Mapping) and self.contract is not None:
            checkpoint_contract = _validate_contract_schema(metadata_contract)
            _raise_contract_mismatch(actual=self.contract, expected=checkpoint_contract)
        counts = [int(stat["count"]) for stat in self.stats.values()]
        summaries = {
            "n_signals": len(self.stats),
            "min_count": min(counts) if counts else 0,
            "max_count": max(counts) if counts else 0,
        }
        for key, actual in summaries.items():
            if key in metadata and int(metadata[key]) != actual:
                raise ValueError(
                    f"Checkpoint normalization metadata mismatch for {key}: "
                    f"metadata={int(metadata[key])}, artifact={actual}."
                )

    def metadata(self) -> dict[str, Any]:
        counts = [int(stat.get("count", 0)) for stat in self.stats.values()]
        metadata = {
            "mode": self.mode,
            "std_floor": self.std_floor,
            "n_signals": len(self.stats),
            "min_count": min(counts) if counts else 0,
            "max_count": max(counts) if counts else 0,
            "filename": NORMALIZER_FILENAME,
        }
        if self.contract is not None:
            metadata["output_space"] = self.contract["output_space"]
            metadata["contract_version"] = self.contract["version"]
            metadata["contract"] = self.contract
        return metadata

    def _stat_for(self, sid: int, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        stat = self.stats.get(int(sid))
        if stat is None:
            raise KeyError(
                f"Diffusion output normalizer has no statistics for sid={int(sid)}; "
                f"available SIDs={sorted(self.stats)}."
            )
        # Use the tensor's current device and dtype so statistics broadcast over its leading batch dimension.
        mean = torch.as_tensor(stat["mean"], device=tensor.device, dtype=tensor.dtype)
        std = torch.as_tensor(stat["std"], device=tensor.device, dtype=tensor.dtype).clamp_min(self.std_floor)
        if tensor.ndim == 0 or int(tensor.shape[-1]) != int(mean.numel()):
            raise ValueError(
                f"Diffusion output tensor dimension mismatch for sid={int(sid)}: "
                f"tensor shape={tuple(tensor.shape)}, normalizer target_dim={int(mean.numel())}."
            )
        return mean, std

    def normalize_outputs(self, outputs: Mapping[int, torch.Tensor]) -> dict[int, torch.Tensor]:
        """Apply the frozen sid-specific affine transform to a mapping of coefficient tensors, preserving each tensor shape."""
        if not self.enabled:
            return {int(sid): value for sid, value in outputs.items()}
        normalized: dict[int, torch.Tensor] = {}
        for sid, value in outputs.items():
            mean, std = self._stat_for(int(sid), value)
            # Normalize diffusion target space before adding noise; dataset-level native scaling is a separate operation.
            normalized[int(sid)] = (value - mean) / std
        return normalized

    def denormalize_outputs(self, outputs: Mapping[int, torch.Tensor]) -> dict[int, torch.Tensor]:
        """Invert normalization on sampled clean vectors before passing them to signal codecs for native reconstruction."""
        if not self.enabled:
            return {int(sid): value for sid, value in outputs.items()}
        denormalized: dict[int, torch.Tensor] = {}
        for sid, value in outputs.items():
            mean, std = self._stat_for(int(sid), value)
            # Reverse this coordinate transform after sampling, before decoding the DCT coefficients.
            denormalized[int(sid)] = value * std + mean
        return denormalized

    def save(self, path: str | Path) -> None:
        """Persist the normalizer payload including mode, statistics and semantic contract for checkpoint-associated reuse."""
        payload = {
            "mode": self.mode,
            "std_floor": self.std_floor,
            "stats": self.stats,
            "contract": self.contract,
            "metadata": self.metadata(),
        }
        torch.save(payload, Path(path))

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        output_specs: Iterable[Any] | None = None,
        expected_output_space: str | None = None,
        expected_mode: str | None = None,
        expected_std_floor: float | None = None,
        expected_metadata: Mapping[str, Any] | None = None,
    ) -> "DiffusionOutputNormalizer":
        """Load saved statistics and validate the optional expected signal/space/mode/metadata constraints before returning an instance."""
        payload = torch.load(Path(path), map_location="cpu")
        if not isinstance(payload, Mapping):
            raise ValueError(f"Invalid diffusion output normalizer payload at {path}: expected a mapping.")
        normalizer = cls(
            stats=payload.get("stats", {}),
            mode=str(payload.get("mode", "standardize")),
            std_floor=float(payload.get("std_floor", 1e-6)),
            contract=(payload.get("contract") if isinstance(payload.get("contract"), Mapping) else None),
        )
        if output_specs is not None:
            if expected_output_space is None or expected_mode is None:
                raise ValueError(
                    "Strict diffusion output normalizer loading with output_specs also requires "
                    "expected_output_space and expected_mode."
                )
            normalizer.validate_contract(
                output_specs=output_specs,
                output_space=expected_output_space,
                mode=expected_mode,
                std_floor=(normalizer.std_floor if expected_std_floor is None else expected_std_floor),
                expected_metadata=expected_metadata,
            )
        elif normalizer.contract is None:
            raise ValueError(
                "Legacy diffusion output normalizer lacks an embedded contract; "
                "strict loading requires current output_specs/output_space/mode."
            )
        elif expected_metadata is not None:
            normalizer.validate_metadata(expected_metadata)
        return normalizer


def normalizer_path_for_run(run_dir: str | Path) -> Path:
    return Path(run_dir) / NORMALIZER_FILENAME


def _output_spec_dims(output_specs: Iterable[Any], *, output_space: str = "dct") -> dict[int, int]:
    space = _canonical_output_space(output_space)
    dims: dict[int, int] = {}
    for spec in output_specs:
        sid = int(spec.signal_id)
        if sid in dims:
            raise ValueError(f"Duplicate output signal_id={sid} while resolving normalization dimensions.")
        dims[sid] = _target_dim_and_shape(spec, output_space=space)[0]
    return dims


def _local_window_iter(loader: DataLoader) -> Iterable[Mapping[str, Any]]:
    dataset = getattr(loader, "dataset", None)
    if dataset is None:
        raise ValueError("Cannot compute diffusion output normalization without a loader dataset.")

    if hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__"):
        n_items = int(len(dataset))  # type: ignore[arg-type]
        pre_sharded = bool(getattr(dataset, "ddp_pre_sharded", False))
        if is_distributed() and not pre_sharded:
            rank = get_rank()
            world_size = get_world_size()
            start = n_items * rank // world_size
            stop = n_items * (rank + 1) // world_size
        else:
            start = 0
            stop = n_items

        # Native-output training wraps the reusable DCT/context cache with a dedicated
        # output sidecar.  Normalization needs only output_emb: bypass the base/context
        # payloads and stream the rank's contiguous sidecar range with one SQL cursor.
        output_native = getattr(dataset, "output_native", None)
        iter_output_range = getattr(output_native, "iter_output_emb_range", None)
        if not callable(iter_output_range):
            iter_output_range = getattr(dataset, "iter_output_emb_range", None)
        if not pre_sharded and callable(iter_output_range):
            for output_emb in iter_output_range(start, stop):
                yield {"output_emb": output_emb}
            return

        indices: Iterable[int] = range(start, stop)
        for idx in indices:
            yield dataset[idx]  # type: ignore[index]
        return

    # Fallback for iterable loaders. This path uses collated batches and should
    # only be used for small diagnostics; full DDP training should use cache.
    for batch in loader:
        output_emb = batch.get("output_emb")
        output_mask = batch.get("output_mask") or {}
        if not isinstance(output_emb, Mapping):
            continue
        batch_size = next(iter(output_emb.values())).shape[0]
        for row_idx in range(batch_size):
            out: dict[int, torch.Tensor] = {}
            for sid, values in output_emb.items():
                keep = output_mask.get(sid)
                if keep is not None:
                    keep_row = keep[row_idx]
                    if bool(torch.as_tensor(keep_row).reshape(-1).any().item()) is False:
                        continue
                out[int(sid)] = values[row_idx]
            yield {"output_emb": out}


def compute_output_normalizer(
    *,
    loader: DataLoader,
    output_specs: Iterable[Any],
    device: torch.device,
    mode: str = "standardize",
    std_floor: float = 1e-6,
    log_interval: int = 50000,
    output_space: str = "dct",
) -> DiffusionOutputNormalizer:
    """
    Compute output normalization statistics from training windows.

    Each observed output contributes one vector; sums, squared sums and
    observation counts are accumulated in float64 and reduced across DDP ranks
    before computing population moments. The map-style dataset is scanned
    directly rather than passing through stochastic training collation.

    Modes:
      - standardize/per_coefficient: per-signal, per-coefficient mean/std.
      - signal_scalar/per_signal_scalar: per-coefficient mean, shared scale
        sqrt(mean(coefficient_variances)), after flooring the variances.
      - none: identity transform with no fitted statistics.

    Input loader must expose training windows and output_specs must include
    every required output. Missing vectors do not enter the observation count.
    For sid width D, keep two D-element float64 moments plus one count;
    distributed reduction combines those sufficient statistics without
    averaging per-rank means. Return frozen mean/std vectors and counts in
    a DiffusionOutputNormalizer, not a normalized copy of the dataset.
    The stats remain fixed for all training stages and sampled validation.
    """

    mode = canonical_output_normalization_mode(mode)
    output_space = _canonical_output_space(output_space)
    std_floor = _positive_std_floor(std_floor)
    specs = list(output_specs)
    contract = build_output_normalization_contract(
        output_specs=specs,
        output_space=output_space,
        mode=mode,
        std_floor=std_floor,
    )
    if mode == "none":
        return DiffusionOutputNormalizer(stats={}, mode=mode, std_floor=std_floor, contract=contract)

    dims = _output_spec_dims(specs, output_space=output_space)
    # Accumulate per-coordinate first and second moments in float64 to preserve small variances.
    sums = {sid: torch.zeros(dim, dtype=torch.float64) for sid, dim in dims.items()}
    sq_sums = {sid: torch.zeros(dim, dtype=torch.float64) for sid, dim in dims.items()}
    counts = {sid: 0 for sid in dims}

    if is_rank0():
        dataset = getattr(loader, "dataset", None)
        global_windows = int(len(dataset)) if dataset is not None and hasattr(dataset, "__len__") else -1
        local_windows = (
            (global_windows + get_world_size() - 1) // get_world_size()
            if global_windows >= 0 and is_distributed()
            else global_windows
        )
        output_only = callable(getattr(dataset, "iter_output_emb_range", None)) or callable(
            getattr(getattr(dataset, "output_native", None), "iter_output_emb_range", None)
        )
        logger.info(
            "Output normalization scan starting: mode=%s global_windows=%d rank0_windows~%d "
            "output_only_sidecar=%s",
            mode,
            global_windows,
            local_windows,
            output_only,
        )

    # For cached datasets, read training windows directly, avoiding stochastic collation and output dropout.
    seen = 0
    for window in _local_window_iter(loader):
        seen += 1
        output_emb = window.get("output_emb") if isinstance(window, Mapping) else None
        if not isinstance(output_emb, Mapping):
            continue
        for sid_raw, arr in output_emb.items():
            sid = int(sid_raw)
            if sid not in sums:
                raise KeyError(
                    f"Training cache contains output sid={sid} outside the normalization contract; "
                    f"expected SIDs={sorted(sums)}."
                )
            value = torch.as_tensor(arr, dtype=torch.float64).reshape(-1)
            if value.numel() != sums[sid].numel():
                raise ValueError(
                    f"Output sid={sid} has dim={value.numel()}, expected {sums[sid].numel()} while computing "
                    "diffusion output normalization."
                )
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"Non-finite output values for sid={sid} while computing normalization statistics.")
            sums[sid] += value
            sq_sums[sid] += value.square()
            counts[sid] += 1
        if is_rank0() and log_interval > 0 and (seen % int(log_interval)) == 0:
            logger.info("Output normalization scan: %d local windows processed", seen)

    # Reduce sufficient statistics across ranks, then derive the shared means and standard deviations.
    stats: dict[int, dict[str, torch.Tensor | int]] = {}
    for sid, total in sums.items():
        sq_total = sq_sums[sid]
        count_t = torch.tensor([float(counts[sid])], device=device, dtype=torch.float64)
        total_dev = total.to(device=device)
        sq_dev = sq_total.to(device=device)
        if is_distributed():
            dist.all_reduce(total_dev, op=dist.ReduceOp.SUM)
            dist.all_reduce(sq_dev, op=dist.ReduceOp.SUM)
            dist.all_reduce(count_t, op=dist.ReduceOp.SUM)
        count = int(count_t.item())
        if count <= 0:
            raise ValueError(
                f"No training observations found for required output sid={sid}; "
                "refusing to create an incomplete diffusion output normalizer."
            )
        # Clamp variance before the square root to avoid a zero scale on constant coefficients.
        mean_dev = total_dev / float(count)
        var_dev = (sq_dev / float(count) - mean_dev.square()).clamp_min(float(std_floor) ** 2)
        mean = mean_dev.detach().cpu().float()
        if mode == "signal_scalar":
            scalar_std = torch.sqrt(var_dev.mean()).clamp_min(float(std_floor))
            std = torch.full_like(mean, float(scalar_std.detach().cpu().item()))
        else:
            std = torch.sqrt(var_dev).detach().cpu().float().clamp_min(float(std_floor))
        stats[sid] = {"mean": mean, "std": std, "count": count}

    normalizer = DiffusionOutputNormalizer(stats=stats, mode=mode, std_floor=std_floor, contract=contract)
    if is_rank0():
        counts_nonzero = [int(stat["count"]) for stat in normalizer.stats.values() if int(stat["count"]) > 0]
        logger.info(
            "Output normalization ready: mode=%s signals=%d count_range=%s",
            normalizer.mode,
            len(normalizer.stats),
            (min(counts_nonzero), max(counts_nonzero)) if counts_nonzero else (0, 0),
        )
    return normalizer


def load_output_normalizer_for_run(
    *,
    run_dir: str | Path,
    diffusion_cfg: Mapping[str, Any] | None = None,
    output_specs: Iterable[Any] | None = None,
) -> DiffusionOutputNormalizer | None:
    cfg = diffusion_cfg or {}
    norm_cfg = cfg.get("output_normalization") if isinstance(cfg, Mapping) else None
    if not isinstance(norm_cfg, Mapping):
        return None
    mode = canonical_output_normalization_mode(norm_cfg.get("mode", "none"))
    if mode == "none":
        return None
    if output_specs is None:
        raise ValueError(
            "Enabled diffusion output normalization requires output_specs for strict SID/shape/dimension validation."
        )
    # Evaluation must reuse the persisted training statistics, never fit a fresh transform on held-out windows.
    path = normalizer_path_for_run(run_dir)
    if not path.is_file():
        raise FileNotFoundError(f"Diffusion output normalizer is enabled but missing: {path}")
    output_space = _canonical_output_space(cfg.get("output_space", "dct"))
    return DiffusionOutputNormalizer.load(
        path,
        output_specs=output_specs,
        expected_output_space=output_space,
        expected_mode=mode,
        expected_std_floor=float(norm_cfg.get("std_floor", 1e-6)),
        expected_metadata=norm_cfg,
    )
