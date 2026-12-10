# MAST integration and window construction

This package connects TokaMark to the dataset-agnostic [`mmt`](../../src/mmt)
library. Start with the root [README](../../README.md) for training/evaluation
commands and [DATA.md](../../DATA.md) for data preparation.

## From a task to a minibatch

Start at the phase entrypoint and follow these calls in order.

1. `load_experiment_config` merges phase and task YAML, applies command-line selections and resolves the source model. [Configuration loader](config/loader.py)
2. `load_task_definition` identifies the signals, roles and timing for the requested task. [Task definitions](task_definition.py)
3. `build_mast_datasets` resolves shot membership and returns `(metadata, train, val, test)`. Training consumes the train and validation readers. Evaluation uses the test reader and, for Group 6, the validation reader as well. [Shot and window builders](entry_helpers.py)
4. `build_signals_by_role_from_task_definition` identifies each role's signal names and modalities. The model and transforms then share one `SignalSpecRegistry` and one map from signal ID to codec. [Signal roles](task_signals.py) · [Codec resolution](embedding_resolution.py)
5. `build_window_data` returns an entry for each requested split. Its `loader` yields batches for the training and evaluation loops. [Window construction](entry_helpers.py)

The ordinary transform chain in `pipeline_ops.py` is
`ChunkWindowsTransform → SelectValidWindowsTransform → TrimChunksTransform →
EmbedChunksTransform → BuildTokensTransform → FinalizeWindowTransform`.
`make_collate_fn` assembles signal-ID-based batches with optional training
signal dropout or explicit evaluation drops.

Task-specific adapters keep **physical fetch signals** separate from
**model-facing role signals**:

- **Task 5 (inverse control):** the v2 dataset reads raw physical values
  without upstream standardization/NaN filling. Its adapter emits supervised
  chunks with contract-defined time/slot semantics; the generic chunk/trim
  steps must not run again.
- **Task 6 (disruption prediction):** the anchor-aligned reader supplies
  physical `Ip` windows and the adapter replaces the temporary physical
  output with the derived scalar target. Training/evaluation share the
  post-adapter validity filter. The fetch placeholder is not a model head.

For worked descriptions of the time grids, masks and metrics, see
[actuator voltage reconstruction](inverse_control/README.md) and [disruption prediction](disruption_prediction/README.md).

## Configuration and codec inheritance

YAML merge order: common embeddings, common phase, optional task-phase
override, then a training-only embedding profile (task profile preferred
over common profile). Named stage lists preserve order and merge by name;
other lists are replaced.

- **Scratch:** build `model_scratch` plus shared finetune overrides, without
  source weights.
- **Warm-start:** inherit source architecture, apply shared and warm-start
  overrides, and keep current task preprocessing. `diffusion_entry.py`
  copies the diffusion process contract without transferring fitted
  output-normalization state or validation settings into a new task.
- **Evaluation:** inherit the training model, embeddings and chunk/trim
  settings from the saved snapshot and use its codec artifacts.
- **Resume:** restore the existing run snapshot and checkpoint contract,
  rather than adopting current recipe defaults. `diffusion_resume.py`
  checks CLI consistency and validation/cache-selection settings.

The training entrypoints use precomputed [codec artifacts](../../paper_assets/codecs)
by default. A codec source is independent of the model checkpoint source
and can be an artifact-only directory. `embedding_resolution.py` stages
task-relevant files and validates inherited DCT3D overrides. When tuning is
enabled, `tune_dct3d.py` samples training shots and writes
`embeddings/dct3d.yaml` and `embeddings/dct3d_indices/*.npy`.
Rank-mode encoding/decoding need the same coefficient shape and index
selection; an identity-encoded scalar does not need a DCT artifact.

## Shot data and window storage

`benchmark_imports.py` wraps TokaMark metadata and shot initialization with
additional physical signal/component registrations (`local_signal_registry.py`)
and optional validated Task 5 data overlays (`task5_data_protocol.py`).
`local_zarr_shots.py` resolves splits in this order: local Zarr discovery
with a manifest, explicit shot lists, then benchmark CSV. Existing manifests
are reused; a pinned frozen split cannot be regenerated.
The resolver `get_train_val_test_shot_lists` returns **train, test, val**
to match the upstream API (unlike the named fields in the manifest).

**Default — on demand:** `build_window_data` splits the transform chain at
`EmbedChunksTransform`. `OnDemandWindowDataset` scans the validity prefix
to index shot/window identities, then loads and embeds windows when the
loader requests a batch. It groups reads by shot and restores sampler order.
Distributed training uses equal-count disjoint shards; evaluation uses
exact, possibly uneven shards.

**Optional — `--cache`:** the entrypoints enable persistent caching and
`mmt/data/datasets.py` materializes or loads the compatible cache. The DCT
key includes task metadata, resolved shot IDs, preprocessing, codec
configuration and artifact content, selection, dtype and producer hashes.
A deterministic validation subset can reuse a compatible full parent
cache. Context-native chunks and standardized native output values use
separate sidecars, allowing reuse of the DCT base. Task 4 evaluation can
read context-native chunks lazily from Zarr. `keep_output_native` controls
reference retention for evaluation; it is not a switch to native-output
diffusion.

Cache keys and inverse-control provenance include producer source SHA256
hashes (see `entry_helpers.py` and `inverse_control/run_provenance.py`).
Even a comment-only edit to a hashed source can invalidate cache identity.
