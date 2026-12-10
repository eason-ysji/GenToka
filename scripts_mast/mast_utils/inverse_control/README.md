# Task 5: inverse control

Task 5 generates actuator voltages conditioned on measured history and
the corresponding later plasma response from the same shot. The
[versioned definitions](../../configs/local_tasks_def/) describe the physical
signals, timing and policies. The
[run overrides](../../configs/tasks_overrides/) select a revision and policy ID.

## Window construction

- [metadata_v2.py](metadata_v2.py) resolves signal-role metadata including
  binding IDs, normalization statistics, units and ordered physical component
  IDs. One signal can have distinct time intervals or component selectors
  in different roles.
- [dataset_v2.py](dataset_v2.py) prepares raw signals and enumerates candidate
  cuts on the contract's integer-tick origin/stride grid. Required history,
  goal and offline target intervals bound the candidate cuts.
- [semantic_window_v2.py](semantic_window_v2.py) builds four slots (state
  history, control history, goal, control target) at each cut. Each binding
  has its own time interval and sample period. Named selectors align
  components. Samples are matched to the declared grid within a tolerance,
  with unmatched samples marked missing.
- The policy resolver determines **condition**, **supervision** and
  **generation** masks for the binding from its semantic role. Presence
  and quality masks identify valid measurements. Generated future controls
  are output-only, with generation defined by the requested layout and
  supervision restricted to valid measurements.
- [reference_adapter_v2.py](reference_adapter_v2.py) normalizes and converts
  the four slots into model roles. In offline mode it requires supervision
  to match generation, so retained training/evaluation windows have fully
  supervised targets. [pipeline_ops.py](../pipeline_ops.py) connects the
  adapter to the shared chunking, validity and embedding transforms.

The MAST entry point uses `mode="train"` in
`InverseControlV2IterableDataset` for both fine-tuning and evaluation.
Its separate `inference` mode allows unobserved generated targets while
enforcing required context and goals.

## Metrics

[benchmark_eval.py](../benchmark_eval.py) evaluates decoded predictions in
native units. Benchmark summaries pool window errors within each shot/signal,
average signal scores within each shot, then average across shots. Squared
errors are averaged before taking the square root within each shot/signal.

[native_component_metrics.py](../native_component_metrics.py) also writes
`native_component_metrics.csv` for individual named actuator components.
The decoded output validity mask is broadcast to component-time shape and
intersected with finite targets and predictions. Each component has:

- MAE and RMSE in volts, and dimensionless RMSE divided by the fixed
  output-role standard deviation.
- Equal-shot values (pool valid point errors per shot, compute the metric,
  then average across shots) and micro-point values (pool all valid points).
- Counts and hashes identifying the evaluated cohort and scored masks.
  Components with no scored points are marked not applicable.

Window caches and run provenance include source-file SHA-256 digests.
Regenerate materialized windows when their cache keys change.
