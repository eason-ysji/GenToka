"""
Configuration loading and merging for scripts_mast experiments.

This package provides convention-based YAML configuration assembly for pretrain/finetune/eval phases, with support for
task-specific overrides, CLI parameter injection, and warm-start inheritance.

Key modules
-----------
- loader.py        : top-level experiment config loading orchestration
- merge.py         : YAML loading and deep-merge utilities
- inheritance.py   : source model config inheritance for warmstart/eval
- cli_overrides.py : CLI parameter injection (--model, --init, --tag, etc.)
- finalize.py      : path computation and config snapshot persistence
- ids.py           : run-id and model-id naming conventions

Configuration hierarchy
-----------------------
Configs are assembled in this order (later overrides earlier):
1. scripts_mast/configs/common/embeddings.yaml
2. scripts_mast/configs/common/{phase}.yaml
3. scripts_mast/configs/tasks_overrides/{task}/{phase}_overrides.yaml
4. Training phases only: task embeddings_overrides/{profile}.yaml, falling back to
   common/embedding_profiles/{profile}.yaml if no task-specific profile exists
5. CLI overrides (--model, --init, --tag, --run-id)
6. Phase-specific model semantics and source inheritance (warmstart/eval only)

Resume uses this merge to identify the existing run, then reloads its saved
configuration instead of applying the fresh-run inheritance and snapshot write.

The public config loader owns precedence and phase dispatch; callers should
not independently merge source and task YAML. Fresh runs resolve a recipe
and persist it; continuation uses the saved run snapshot instead.
"""

from .loader import load_experiment_config


# ----------------------------------------------------------------------------------------------------------------------

# Expose one orchestration entry point so callers do not bypass resume and inheritance checks.
__all__ = ["load_experiment_config"]
