"""
MAST task → MMT signal mapping helpers.

This module is part of the MAST integration layer (scripts_mast/).

It converts a FAIR MAST-style task config (config_task_*.yaml / pretrain_task_*.yaml) into the minimal, dataset-agnostic
structure that the core MMT package expects:

    signals_by_role: dict[str, dict[str, str]]
        role -> { canonical_signal_name -> modality }

Where:
  - role is one of {"input", "actuator", "output"}
  - canonical_signal_name is "source-signal" (e.g., "pf_active-coil_current")
  - modality is inferred from metadata["values_shape"] via mmt.data.infer_modality

MMT core does not depend on the FAIR MAST task YAML schema. This adapter
uses compiled model-facing metadata for inverse-control and disruption tasks,
whose physical fetch signals are not necessarily the signals predicted by the
model. The same physical name in two roles remains two distinct role entries.
"""

from __future__ import annotations

from typing import Any, Iterable
from collections.abc import Mapping

from mmt.data import infer_modality


# ----------------------------------------------------------------------------------------------------------------------

Role = str
CanonicalName = str
Modality = str

ROLE_TO_KEY = {
    "input": "input_name",
    "actuator": "actuator_name",
    "output": "output_name",
}


# ----------------------------------------------------------------------------------------------------------------------
def _pairs_to_names(pairs: Iterable[tuple[str, str]]) -> list[str]:
    """
    Convert [[source, signal], ...] pairs to canonical names 'source-signal'.

    Parameters
    ----------
    pairs : Iterable[tuple[str, str]]
        Input pairs to be converted to names.

    Returns
    -------
    list[str]
        Converted input `pairs` into names in list["<source>-<signal>"] format.

    """

    names: list[str] = []
    for src, sig in pairs:
        names.append(f"{src}-{sig}")
    return names


# ----------------------------------------------------------------------------------------------------------------------
def build_signals_by_role_from_task_definition(
    cfg_task: Mapping[str, Any],
    dict_metadata: Mapping[str, Any],
) -> dict[Role, dict[CanonicalName, Modality]]:
    """
    Build signals_by_role from a FAIR MAST-style task config.

    Parameters
    ----------
    cfg_task:
        Task configuration mapping (dict) containing:
            cfg_task["sources_and_signals"] with keys:
              - input_name:    [[source, signal], ...]
              - actuator_name: [[source, signal], ...]
              - output_name:   [[source, signal], ...]

    dict_metadata:
        benchmark metadata mapping (dict) with role-scoped entries:
            dict_metadata["input"][canonical_name]["values_shape"]
            dict_metadata["actuator"][canonical_name]["values_shape"]
            dict_metadata["output"][canonical_name]["values_shape"]

    Returns
    -------
    dict[Role, dict[CanonicalName, Modality]]
        Dictionary mapping each role to a nested dictionary {canonical_name -> modality}.

    Raises
    ------
    TypeError
        If `cfg_task['sources_and_signals']` is not a mapping (dict).
        If `cfg_task['sources_and_signals']['{task_key}']` is not a list.
        If `dict_metadata['{role}']` is not mapping (dict).
    KeyError
        If a given signal name is missing from `dict_metadata['{role}']`.

    The returned role mapping is the input to build_signal_specs. Canonical
    names encode source and signal, and equivalently named physical signals
    remain distinct across roles. For compiled semantic tasks, role
    membership is read from the model-facing task metadata rather than the
    physical fetch list, which can include additional source signals.
    """

    if isinstance(dict_metadata.get("disruption_prediction"), Mapping):
        # Task 6 has a physical fetch view (Ip anchors) and an independent
        # model-facing derived output.  Always infer roles from the compiled
        # model metadata so the fetch placeholder cannot become a model head.
        from .disruption_prediction.metadata import disruption_signals_by_role

        return disruption_signals_by_role(dict_metadata)

    if isinstance(dict_metadata.get("inverse_control"), Mapping):
        # The semantic contract has already been compiled into a supervised
        # role view by build_mast_datasets.  Do not use the fetch-only
        # sources_and_signals compatibility list as model roles.
        from .inverse_control.metadata import inverse_signals_by_role

        return inverse_signals_by_role(dict_metadata)

    ss_cfg = cfg_task.get("sources_and_signals") or {}
    if not isinstance(ss_cfg, dict):
        raise TypeError("`cfg_task['sources_and_signals']` must be a mapping (dict).")

    signals_by_role: dict[Role, dict[CanonicalName, Modality]] = {}

    # Keep input, actuator and output registries separate, even when physical names repeat.
    for role, task_key in ROLE_TO_KEY.items():
        pairs = ss_cfg.get(task_key) or []
        if not isinstance(pairs, list):
            raise TypeError(f"`cfg_task['sources_and_signals']['{task_key}']` must be a list.")

        role_meta = dict_metadata.get(role) or {}
        if not isinstance(role_meta, dict):
            raise TypeError(f"`dict_metadata['{role}']` must be a mapping (dict).")

        role_map: dict[CanonicalName, Modality] = {}
        for name in _pairs_to_names(pairs=pairs):
            meta = role_meta.get(name)
            if meta is None:
                raise KeyError(f"Signal {name!r} missing from `dict_metadata['{role}']`.")

            # Use metadata shapes rather than name heuristics to select the core encoder modality.
            values_shape = meta.get("values_shape", ())
            modality = infer_modality(values_shape=tuple(values_shape))
            role_map[name] = modality

        signals_by_role[role] = role_map

    return signals_by_role
