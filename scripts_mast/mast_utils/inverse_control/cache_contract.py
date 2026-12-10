"""
Content-addressed cache contracts for inverse-control data layers.

Three nested content addresses make reuse across policy and model experiments explicit. The
semantic key identifies physical sampling; the view key identifies which windows and binding roles
are selected; the encoded key identifies the model-specific representation. Each child embeds its
parent key so changing an upstream authority invalidates downstream reuse.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import numbers
from collections.abc import Mapping, Sequence, Set
from pathlib import Path
from typing import Any

from .goal_variant import GoalVariantSpec, parse_goal_variant
from .schema import InverseTaskContract
from .schema_v2 import InverseTaskContractV2


SEMANTIC_CACHE_VERSION = 1
POLICY_VIEW_CACHE_VERSION = 1
ENCODED_CACHE_VERSION = 3


def canonicalize(value: Any) -> Any:
    """Convert a JSON-compatible value into a deterministic structure."""

    if isinstance(value, InverseTaskContract):
        return canonicalize(value.to_dict())
    if dataclasses.is_dataclass(value):
        return canonicalize(dataclasses.asdict(value))
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        real_value = float(value)
        if not math.isfinite(real_value):
            raise ValueError("Cache-contract floats must be finite.")
        # Normalize negative zero, which has no task-semantic distinction.
        return 0.0 if real_value == 0.0 else real_value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"Cache-contract mapping keys must be strings, got {type(key).__name__}.")
            normalized[key] = canonicalize(item)
        return {key: normalized[key] for key in sorted(normalized)}
    if isinstance(value, Set):
        normalized_items = [canonicalize(item) for item in value]
        return sorted(normalized_items, key=lambda item: canonical_json(item))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [canonicalize(item) for item in value]
    raise TypeError(f"Unsupported cache-contract value type: {type(value).__name__}.")


def canonical_json(value: Any) -> str:
    """Serialize a value with stable keys, separators, and finite floats."""

    return json.dumps(canonicalize(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def hash_payload(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


InverseTaskContractAny = InverseTaskContract | InverseTaskContractV2


def task_contract_hash(contract: InverseTaskContractAny) -> str:
    """Hash the full task snapshot, including every named policy."""

    if isinstance(contract, InverseTaskContractV2):
        return hash_payload(contract.to_dict())
    return hash_payload(contract.to_dict(include_policies=True))


def _semantic_contract_payload(contract: InverseTaskContractAny) -> Mapping[str, Any]:
    # Exclude policy choices from semantic-layer identity so different views can reuse windows.
    if isinstance(contract, InverseTaskContractV2):
        normalized = contract.to_dict()
        return {
            "schema": normalized["schema"],
            "task": normalized["task"],
            "time": normalized["time"],
            "masks": normalized["masks"],
            "bindings": normalized["bindings"],
        }
    return contract.semantic_data_dict()


def semantic_contract_hash(contract: InverseTaskContractAny) -> str:
    """Hash only policy-independent bindings, windows, and sampling semantics."""

    return hash_payload(_semantic_contract_payload(contract))


def semantic_cache_payload(
    *,
    contract: InverseTaskContractAny,
    dataset_revision: str,
    split_manifest_hash: str,
    builder_version: str,
    source_metadata_hash: str,
    value_space: str = "physical_native",
    normalization_hash: str | None = None,
    window_selection: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build the model- and policy-independent semantic-window payload.

    Include dataset identity, normalized physical binding and sampling semantics, source metadata
    and candidate-window selection; exclude policy-local and model-specific representation choices.
    Different goal/control policies can therefore reference the same physical window data.
    """

    required_strings = {
        "dataset_revision": dataset_revision,
        "split_manifest_hash": split_manifest_hash,
        "builder_version": builder_version,
        "source_metadata_hash": source_metadata_hash,
        "value_space": value_space,
    }
    for name, value in required_strings.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string.")
    if value_space != "physical_native" and not normalization_hash:
        raise ValueError("A non-physical semantic value_space requires normalization_hash.")

    # Key physical data by dataset, preprocessing, and candidate-selection authority, not model representation.
    return canonicalize(
        {
            "cache_layer": "inverse_semantic_window",
            "cache_version": SEMANTIC_CACHE_VERSION,
            "task_id": contract.task_id,
            "task_revision": contract.revision,
            "semantic_contract_hash": semantic_contract_hash(contract),
            "semantic_contract": _semantic_contract_payload(contract),
            "dataset_revision": dataset_revision,
            "split_manifest_hash": split_manifest_hash,
            "source_metadata_hash": source_metadata_hash,
            "builder_version": builder_version,
            "value_space": value_space,
            "normalization_hash": normalization_hash,
            "window_selection": dict(window_selection or {}),
        }
    )


def semantic_cache_key(**kwargs: Any) -> str:
    return hash_payload(semantic_cache_payload(**kwargs))


def policy_view_cache_payload(
    *,
    contract: InverseTaskContractAny,
    semantic_key: str,
    policy_name: str,
    selection_manifest_hash: str,
) -> dict[str, Any]:
    """
    Build a policy-specific view/index payload over semantic windows.

    Add resolved policy, selection and availability semantics to the semantic cache key. The output
    is a JSON-compatible hashing payload, not an encoded dataset.
    """

    for name, value in {
        "semantic_key": semantic_key,
        "policy_name": policy_name,
        "selection_manifest_hash": selection_manifest_hash,
    }.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string.")
    policy = contract.policy(policy_name)
    resolved_policy_id = policy.policy_id if isinstance(contract, InverseTaskContractV2) else policy.name
    # The view key adds the exact policy and selected cohort to the semantic parent key.
    return canonicalize(
        {
            "cache_layer": "inverse_policy_view",
            "cache_version": POLICY_VIEW_CACHE_VERSION,
            "semantic_key": semantic_key,
            "policy_name": resolved_policy_id,
            "policy": policy.to_dict(),
            "availability_requirements": [
                requirement.to_dict()
                for requirement in sorted(
                    contract.availability_requirements, key=lambda item: item.requirement_id
                )
            ],
            "selection_manifest_hash": selection_manifest_hash,
        }
    )


def policy_view_cache_key(**kwargs: Any) -> str:
    return hash_payload(policy_view_cache_payload(**kwargs))


def encoded_cache_payload(
    *,
    policy_view_key: str,
    adapter_version: str,
    goal_variant: Mapping[str, Any] | GoalVariantSpec,
    selection_policy_name: str,
    representation: Mapping[str, Any],
    codec_artifact_hashes: Mapping[str, Any],
    chunking: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Build a model-adapter/representation-specific encoded-cache payload.

    Add adapter, codec/representation and goal-variant authority to the selected view. Encoding
    changes do not require changing the identity of already materialized physical windows.
    """

    if not isinstance(policy_view_key, str) or not policy_view_key.strip():
        raise ValueError("policy_view_key must be a non-empty string.")
    if not isinstance(adapter_version, str) or not adapter_version.strip():
        raise ValueError("adapter_version must be a non-empty string.")
    if not isinstance(selection_policy_name, str) or not selection_policy_name.strip():
        raise ValueError("selection_policy_name must be a non-empty string.")
    # Only the encoded layer depends on the actual goal perturbation, adapter, and codec representation.
    variant = parse_goal_variant(goal_variant)
    return canonicalize(
        {
            "cache_layer": "inverse_encoded",
            "cache_version": ENCODED_CACHE_VERSION,
            "policy_view_key": policy_view_key,
            "adapter_version": adapter_version,
            "goal_variant": variant.to_dict(),
            "selection_policy_name": selection_policy_name.strip(),
            "representation": dict(representation),
            "codec_artifact_hashes": dict(codec_artifact_hashes),
            "chunking": dict(chunking),
        }
    )


def encoded_cache_key(**kwargs: Any) -> str:
    return hash_payload(encoded_cache_payload(**kwargs))
