# MAST Data and Task Definitions

Training and evaluation use shot-level measurements from MAST. This repository includes task definitions, shot splits, signal statistics, DCT coefficient indices, and disruption labels. Users must obtain the raw diagnostic signals. Model weights can be generated through pretraining and downstream training.

## Preparing Shot-Level Zarr Data

The S3 endpoint for the TokaMark v1 dataset is `https://s3.echo.stfc.ac.uk`, with bucket `mast` and prefix `tokamark/v1/`. Use the AWS CLI to list the publicly accessible directory:

```bash
aws --no-sign-request --endpoint-url https://s3.echo.stfc.ac.uk s3 ls s3://mast/tokamark/v1/
```

For the `task_1-1` quickstart in the README, the default seed selects two training shots, one validation shot, and one test shot. Download these four shots from the repository root:

```bash
for shot in 16668 28260 27181 12981; do
    aws --no-sign-request --endpoint-url https://s3.echo.stfc.ac.uk s3 sync \
        "s3://mast/tokamark/v1/${shot}.zarr/" "data/tokamark_v1/${shot}.zarr/"
done
```

Full-task runs require all shots in the corresponding splits. To obtain the complete TokaMark v1 dataset, synchronize all shot-level Zarr stores using:

```bash
aws --no-sign-request --endpoint-url https://s3.echo.stfc.ac.uk s3 sync \
    s3://mast/tokamark/v1/ data/tokamark_v1/ --exclude "*" --include "*.zarr/*"
```

The directory layout is shown below. Each Zarr store is named by shot ID, corresponds to a single discharge, and contains diagnostic signals and their time coordinates.

```text
data/
  tokamark_v1/                 # Pretraining and task groups 1–5
    <shot_id>.zarr/
      summary/
      magnetics/
      equilibrium/
      ...
  disruption/                  # Task group 6
    <shot_id>.zarr/
      summary/
      ...
```

If you already have local copies, link them to the default paths or use `--local-path` in each training or evaluation command to specify the directory containing the Zarr stores.

```bash
mkdir -p data
ln -s /path/to/tokamark_v1 data/tokamark_v1
ln -s /path/to/disruption_shots data/disruption
```

Task groups 5 and 6 require signals, time coordinates, and channel axes that match their task definitions. Tasks 5-2 and 5-3 use `gas_injection/valve_voltage`, and task 6-1 uses `summary/power_radiated`, `equilibrium/li`, and `equilibrium/whmd`. These arrays are read from the corresponding shot-level Zarr stores. When preparing data for these tasks, verify that the FAIR-MAST discharge data contain the required arrays. If a local dataset meets the signal and time-axis requirements of both directories, both paths can point to that dataset. Group 6 also uses the native time coordinates of the plasma current signal, `summary/ip`, to align fixed windows. The included CSV provides disruption times and labels; model inputs are still read from the shot-level signals. For the full list of signals, see the [task definitions](scripts_mast/configs/local_tasks_def/).

## Pretraining and Task Groups 1–4

The [pretraining definition](scripts_mast/configs/local_tasks_def/pretrain_inputs_actuators_to_inputs_outputs.yaml) uses diagnostic and actuator signals as inputs to reconstruct target signals within the same 50 ms window. Signals are encoded in 5 ms time blocks.

The 14 tasks in groups 1–4 use the [TokaMark task definitions](third_party/tokamark/src/tokamark/tasks_configs/). The training, validation, and test splits of the positive-current discharge set contain 8,963, 1,115, and 1,110 shots, respectively. The number of available windows per task depends on signal coverage and window validity. The included data reader handles physical signal normalization, missing-value imputation, and short-time Fourier transforms for selected high-frequency signals.

[Shot splits](third_party/tokamark/src/tokamark/metadata/TokaMark_data_splits.csv) · [Signal statistics](third_party/tokamark/src/tokamark/metadata/dict_signals_stats.yaml) · [Outlier signal list](third_party/tokamark/src/MAST_tools/metadata/dict_outlier_metadata.yaml)

The downstream training window stride is 5 ms for groups 1 and 2, 10 ms for group 3, and 20 ms for group 4. Full test evaluation uses a 1 ms stride. During training, validation metrics are computed from 3,000 candidate windows selected via stratified sampling with a fixed random seed. Multi-GPU batching may reduce the number of windows actually evaluated if incomplete batches are dropped. The `standard` and `paper-large` training profiles share the same shot splits and window definitions.

## Task Group 5: Actuator Voltage Inversion

Each sample contains measurements of the historical state and subsequent plasma response from the same discharge. The objective is to generate the actuator voltages aligned with that response.

| Task | Definition version | History window | Response window | Evaluation stride |
|---|---|---|---|---|
| 5-1 | 0.5.0 | 5 ms | 25 ms | 1 ms |
| 5-2 | 0.4.0 | 150 ms (5 ms for Thomson scattering history) | 50 ms | 1 ms |
| 5-3 | 0.2.0 | 5 ms | 50 ms | 1 ms |

All three tasks use the same shot splits, aligned with pretraining. Poloidal field coil voltage commands diverge in five discharges, and the corresponding signals are marked as missing for the entire shot. Poloidal field coil and gas valve voltages are normalized using statistics computed from valid, finite values in the training set. Tasks 5-2 and 5-3 share voltage statistics.

[Shot splits and exclusion lists](scripts_mast/configs/local_tasks_def/task_5_family/manifests/) · [5-1 voltage statistics](scripts_mast/configs/local_tasks_def/task_5-1/manifests/signal_stats.v0.5.0.json) · [5-2 and 5-3 voltage statistics](scripts_mast/configs/local_tasks_def/task_5-2/manifests/signal_stats.v0.4.0.json)

## Task Group 6: Disruption Risk Prediction

The [disruption labels](paper_assets/metadata/mast_labels_disruption.csv) are derived from FAIR-MAST plasma current traces and contain 10,129 records, of which 9,733 have valid labels. All three tasks use version 0.2.0 of the task definitions. They select shots from the base splits that have valid labels and readable required data. Prediction times are placed every 10 ms along the plasma current time axis, with a 100 ms preceding history window.

| Split | Number of shots | Windows on full grid | Windows used for training or evaluation |
|---|---:|---:|---|
| Training | 7,486 | 322,955 | 113,148, including all nonzero-label windows and a stratified sample of zero-label windows |
| Validation | 937 | 40,502 | Full grid |
| Test | 933 | 39,967 | Full grid |

The target, Soft-TTD, is a risk label ranging from 0 to 1 computed from the time remaining until disruption. AUROC uses continuous prediction scores. For F1, windows with Soft-TTD ≥ 0.5 are labeled positive, and predicted scores ≥ 0.4 are classified as positive. The training window indices, full window grids, and shot selection rules are provided in the [group 6 data manifests](scripts_mast/configs/local_tasks_def/task_6_family/manifests/).

**Task 6-1 input normalization.** Radiated power (`summary/power_radiated`), internal inductance (`equilibrium/li`), and stored energy (`equilibrium/whmd`) use the included fixed physical signal statistics. The samples used to estimate these three sets of statistics include shots from the validation and test sets. The inputs to tasks 6-2 and 6-3 do not include these three signals.

## Signal Codecs and Diffusion Targets

The [codec configurations](paper_assets/codecs/) include one pretraining configuration and 20 downstream task configurations each for GenToka and Scratch. Each configuration's `dct3d.yaml` specifies the encoding method for each signal, and `dct3d_indices/*.npy` contains the ordered DCT coefficient indices. Together, the indices and their order determine the meaning of each signal dimension in the model.

After physical signal normalization, the training pipeline separately estimates the scale of the diffusion target coefficients. Full training fits this scale to the current training set, and evaluation loads the corresponding training run's `diffusion_output_normalizer.pt`. Runs with a small number of samples may use the statistics supplied with the codec configurations. Window caching is enabled with `--cache`, and the cache is generated locally.

Verify the integrity of all included codec configurations, indices, and normalization files from the repository root:

```bash
python - <<'PY'
import csv
import hashlib
from pathlib import Path

with open("paper_assets/codecs/SHA256SUMS.csv", encoding="utf-8", newline="") as manifest:
    rows = list(csv.DictReader(manifest))
for row in rows:
    path = Path(row["path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise SystemExit(f"SHA256 mismatch: {path}")
print(f"Verified {len(rows)} files")
PY
```

## Data and Software Attribution

Please cite FAIR-MAST and TokaMark when using the MAST signals and benchmark tasks. When using the disruption labels, please also acknowledge the MAST Disruption Labels dataset. License files for the included data reader and labels are provided separately. The raw discharge data are subject to the license of their data source.

[TokaMark software license](third_party/tokamark/LICENSE.md) · [Disruption labels license](paper_assets/metadata/LICENSE-disruption-labels)
