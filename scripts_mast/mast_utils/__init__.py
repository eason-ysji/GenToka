"""
MAST integration utilities (scripts_mast).

This package connects the dataset-agnostic `mmt/` core library to the MAST benchmark stack.
The adjacent README.md maps the data flow, task adapters, codec artifacts and cache contracts.

Key modules
-----------
- benchmark_imports.py : centralized baseline (tokamark) imports
- config/              : convention-based YAML merge into ExperimentConfig
- task_definition.py   : resolve benchmark/local task definition by task name
- task_signals.py      : convert task definition -> signals_by_role for MMT core
- pipeline_ops.py      : low-level transforms/collate helpers for run_*.py
- entry_helpers.py     : high-level run_*.py orchestration helpers
- embedding_resolution.py : pretrain/finetune/eval embedding resolution
- benchmark_eval.py       : benchmark-aligned evaluation runner
- tune_dct3d.py        : DCT3D tuning step (run + load overrides)

Public orchestration surface for run_pretrain_diffusion, run_finetune_diffusion
and run_eval_diffusion. These helpers resolve the experiment and task first,
then datasets, fitted codecs, model and diagnostics. Implementations stay in
their individual modules; core mmt does not depend on this MAST-facing package.
"""

from .config import load_experiment_config
from .task_definition import available_task_revisions, load_task_definition
from .task_signals import build_signals_by_role_from_task_definition

from .pipeline_ops import (
    setup_device_and_mp,
    extract_signal_stats,
    build_default_transform,
    make_collate_fn,
)
from .entry_helpers import (
    init_run_context,
    build_mast_datasets,
    build_window_data,
)
from .embedding_resolution import (
    resolve_pretrain_embeddings,
    resolve_finetune_embeddings,
    resolve_resume_finetune_embeddings,
    resolve_eval_embeddings,
    load_resolved_embeddings_from_run_snapshot,
)
from .benchmark_eval import evaluate_benchmark_and_diagnostics
from .diffusion_entry import (
    apply_cache_limits,
    apply_val_cache_limit_for_sampled_validation,
    apply_finetune_validation_defaults,
    apply_local_data_overrides,
    build_diffusion_model,
    ensure_diffusion_config,
    force_diffusion_backbone_config,
    inherit_diffusion_config_from_source,
    resolve_diffusion_output_space,
    warmstart_diffusion_model,
)

from .tune_dct3d import run_dct3d_tuning, load_embeddings_overrides


# ----------------------------------------------------------------------------------------------------------------------

__all__ = [
    # Config
    # Entry scripts share this config loader for both fresh runs and checkpoint continuation.
    "load_experiment_config",
    # Task definition + signals
    "available_task_revisions",
    # Resolve the task definition before turning physical fetch metadata into model roles.
    "load_task_definition",
    "build_signals_by_role_from_task_definition",
    # Pipeline helpers
    "setup_device_and_mp",
    "extract_signal_stats",
    "build_default_transform",
    "make_collate_fn",
    # Entry script helpers
    "init_run_context",
    "build_mast_datasets",
    "build_window_data",
    # Embedding resolution
    # The resolver selects or reconstructs fitted codecs before the model is built.
    "resolve_pretrain_embeddings",
    "resolve_finetune_embeddings",
    "resolve_resume_finetune_embeddings",
    "resolve_eval_embeddings",
    "load_resolved_embeddings_from_run_snapshot",
    # Evaluation
    "evaluate_benchmark_and_diagnostics",
    # Diffusion entry helpers
    "apply_cache_limits",
    "apply_val_cache_limit_for_sampled_validation",
    "apply_finetune_validation_defaults",
    "apply_local_data_overrides",
    "build_diffusion_model",
    "ensure_diffusion_config",
    "force_diffusion_backbone_config",
    "inherit_diffusion_config_from_source",
    "resolve_diffusion_output_space",
    "warmstart_diffusion_model",
    # Embedding tuning
    "run_dct3d_tuning",
    "load_embeddings_overrides",
]
