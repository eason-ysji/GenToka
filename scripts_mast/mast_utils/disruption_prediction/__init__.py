"""
Repository-native Task 6 disruption-prediction integration.

Public integration surface for Task 6. Import the contract and frozen data protocol here, together
with the metadata compiler, pre-chunk target adapter and evaluation helpers. Actual data loading
and prediction remain in the respective implementation modules.
"""

from .adapter import DisruptionSupervisedAdapter
from .dataset import AnchorAlignedShotDataset
from .contract import (
    DisruptionTaskContract,
    OUTPUT_CANONICAL_NAME,
    TargetWeightedMSEPolicy,
    contract_from_task_definition,
    validate_disruption_eval_data_config,
)
# Expose the frozen data-protocol authorities together with the task adapters.
from .data_protocol import (
    DisruptionDataProtocol,
    DisruptionShotLabel,
    DisruptionWindowGrid,
    MODEL_HARD_SELECTION_ALLOCATION,
    MODEL_HARD_SELECTION_FRACTION,
    MODEL_HARD_SELECTION_POLICY,
    TRAIN_WINDOW_SELECTION_DTYPE,
    TRAIN_WINDOW_SELECTION_SCHEMA,
    TRAIN_WINDOW_STRATA,
    hash_window_keys,
    load_disruption_data_protocol,
    resolve_runtime_splits,
)
from .metadata import (
    FETCH_METADATA_KEY,
    FETCH_TASK_KEY,
    build_disruption_task_metadata,
    build_fetch_task_definition,
    disruption_signals_by_role,
)
from .smoke import build_disruption_smoke_shot_filter, resolve_disruption_smoke_shots
# Training and persisted-contract validation are separate runtime integration steps.
from .training import (
    TARGET_WEIGHT_KIND,
    TARGET_WEIGHT_NORMALIZATION,
    apply_disruption_training_objective,
    expected_disruption_target_weights,
    validate_disruption_training_objective,
)
from .provenance import (
    attach_disruption_contract_snapshot,
    build_disruption_run_contract,
    validate_disruption_eval_contract,
    validate_disruption_resume_contract,
    write_disruption_contract_artifact,
)

# Keep the package API explicit for callers of the shared MAST entry points.
__all__ = [
    "DisruptionDataProtocol",
    "DisruptionShotLabel",
    "DisruptionWindowGrid",
    "MODEL_HARD_SELECTION_ALLOCATION",
    "MODEL_HARD_SELECTION_FRACTION",
    "MODEL_HARD_SELECTION_POLICY",
    "TRAIN_WINDOW_SELECTION_DTYPE",
    "TRAIN_WINDOW_SELECTION_SCHEMA",
    "TRAIN_WINDOW_STRATA",
    "DisruptionSupervisedAdapter",
    "DisruptionTaskContract",
    "AnchorAlignedShotDataset",
    "FETCH_METADATA_KEY",
    "FETCH_TASK_KEY",
    "OUTPUT_CANONICAL_NAME",
    "TargetWeightedMSEPolicy",
    "TARGET_WEIGHT_KIND",
    "TARGET_WEIGHT_NORMALIZATION",
    "apply_disruption_training_objective",
    "build_disruption_task_metadata",
    "build_fetch_task_definition",
    "build_disruption_smoke_shot_filter",
    "resolve_disruption_smoke_shots",
    "attach_disruption_contract_snapshot",
    "build_disruption_run_contract",
    "contract_from_task_definition",
    "expected_disruption_target_weights",
    "validate_disruption_eval_data_config",
    "disruption_signals_by_role",
    "hash_window_keys",
    "load_disruption_data_protocol",
    "resolve_runtime_splits",
    "validate_disruption_eval_contract",
    "validate_disruption_resume_contract",
    "validate_disruption_training_objective",
    "write_disruption_contract_artifact",
]
