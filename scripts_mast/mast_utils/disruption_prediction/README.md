# Task 6: disruption prediction

The 9-, 5- and 1-signal variants share shot identities and predict one
Soft-TTD risk score per window from 100 ms of history, with a 10 ms cadence.
See the [versioned task definitions](../../configs/local_tasks_def/) for
input signals and parameters.

## Windows and targets

- [data_protocol.py](data_protocol.py) verifies the frozen shot splits,
  labels, complete window grid and training selection.
- [metadata.py](metadata.py) resolves the physical fetch and model views.
  [dataset.py](dataset.py) masks samples before the first valid Ip time
  so all variants share the plasma-current time anchor.
- [adapter.py](adapter.py) replaces the temporary physical Ip output
  with the derived risk scalar at the cut time, before shared chunking
  and embedding. A normal-shot target is zero. For disruptive shots, only
  pre-disruption cuts are eligible, with TTD equal to the event time
  minus the cut.
- [metrics.py](metrics.py) maps TTD <= 10 ms to 1, TTD > 100 ms to 0, and
  the remaining interval through a decreasing sigmoid centered at
  52.5 ms with a 15 ms scale.

Training retains all nonzero target windows and an equal number of
zero-target windows split between normal and disruptive-but-safe shots.
Filtering uses the original `(shot_id, window_index)` keys. Validation
and test retain the complete eligible grid.

## Metrics

[evaluator.py](evaluator.py) is called by
[run_eval_diffusion.py](../../run_eval_diffusion.py). It reconstructs
targets from reference event times, checks them against decoded labels,
and verifies the complete frozen trajectory of each expected shot.

The paper metrics use all windows in each split:

- AUROC: continuous predicted scores against binary labels
  (Soft-TTD >= 0.5). A one-class split has undefined AUROC.
- F1: precision/recall harmonic mean using the same labels and the fixed
  inclusive score threshold of 0.4.

The output files are `metrics/<task>/disruption/metrics.json` and
`predictions_val.npz` / `predictions_test.npz`. Separate shot-alarm
diagnostic utilities in [metrics.py](metrics.py) select thresholds from
validation normal-shot maxima and assess the first alarm per shot.

Persistent window-cache keys include source-file digests and protocol
identities, including the frozen training selection.
