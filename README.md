# A Generative Foundation Model for Multimodal Tokamak Tasks

### Official PyTorch implementation of GenToka

[![arXiv:2611.08153](https://img.shields.io/badge/arXiv-2611.08153-b31b1b.svg)](https://arxiv.org/abs/2611.08153)

GenToka is a multimodal conditional diffusion model for discharge data from MAST (Mega Ampere Spherical Tokamak). This repository provides code for pretraining, downstream training, and evaluation across 20 tasks, including equilibrium reconstruction, diagnostic signal prediction, actuator voltage inference, and disruption risk prediction.

Downstream experiments use two initialization strategies. **GenToka** loads pretrained signal encoders and a pretrained Transformer backbone, while **Scratch** starts from randomly initialized weights. Both use the same architecture, training recipes, and evaluation procedures. Signals are encoded with a discrete cosine transform (DCT) or an identity transform and projected into tokens. These tokens are processed by a 12-layer Latte-style Transformer backbone with a hidden dimension of 384 and six attention heads per layer. The model learns diffusion velocity (v) in coefficient space and uses two-step DDIM sampling for inference.

## Installation and Data

On Linux, set up Python 3.11 or later and a PyTorch environment compatible with your GPU. From the repository root, install the model and the bundled TokaMark data reader:

```bash
python -m pip install -e ./third_party/tokamark -e .
```

Training uses local Zarr data, with one directory per MAST discharge (shot). By default, pretraining and task groups 1–5 read from `data/tokamark_v1/`, while group 6 reads from `data/disruption/`. If your data are stored elsewhere, pass `--local-path /path/to/shots` to the training and evaluation commands. The [data guide](DATA.md) provides download commands for the four shots required by the quickstart, as well as the directory layout, signal requirements, and label requirements for the full set of tasks.

## Quickstart

Task `task_1-1` reconstructs equilibrium quantities from magnetic measurements, coil currents, and plasma current. The following commands train Scratch on a small number of windows using a single GPU, then evaluate the latest checkpoint. This example requires only the original discharge data, not pretrained weights.

```bash
run_scripts/gentoka.sh finetune --task task_1-1 --init scratch --smoke --tag quickstart
run_scripts/gentoka.sh eval --task task_1-1 --model ft-task_1-1-scratch-quickstart --smoke
```

Open `runs/ft-task_1-1-scratch-quickstart/eval/metrics/task_1-1/task_metrics.csv` to inspect the task-level error metrics. The `shots_metrics.csv` file in the same directory reports results for each shot. The `--smoke` option verifies the data and computation pipeline; omit it from both training and evaluation commands when running the full task.

## Pretraining and Downstream Training

The following commands train and evaluate GenToka and Scratch on the same task:

```bash
run_scripts/gentoka.sh pretrain
run_scripts/gentoka.sh finetune --task task_1-1
run_scripts/gentoka.sh eval --task task_1-1 --model ft-task_1-1-ws-gentoka-pretrain-diffusion

run_scripts/gentoka.sh finetune --task task_1-1 --init scratch
run_scripts/gentoka.sh eval --task task_1-1 --model ft-task_1-1-scratch-diffusion
```

The first command generates the pretrained weights, which are saved to `runs/gentoka-pretrain/` by default. Use `--run-id` during pretraining to set a run name, `--model` during fine-tuning to select the pretraining run, and `--tag` to label the downstream run. During evaluation, `--model` identifies the downstream run directory. Each run directory contains the effective configuration, training logs, and checkpoints. To resume pretraining or fine-tuning, reuse the same run name and add `--resume`.

### Training Settings

| Setting | Default | Options |
|---|---|---|
| Global batch size and learning rate | `standard`. The pretraining batch size is 512. For downstream training, it is generally 512, except for task 3-2 and group 4, which use 256 | `--profile paper-large` uses the large-batch recipe from the paper and its corresponding learning rates. The batch size is 2048 for pretraining and all downstream tasks except group 4, which uses 1024 |
| GPU | One GPU, one process | `--gpus N` launches N processes on a single node using torchrun. The global batch size must be divisible by the number of processes. Use `CUDA_VISIBLE_DEVICES` to select visible GPUs |
| Window caching | Index valid windows first, then read samples on demand | `--cache` builds or loads a window cache before the run. It can be enabled independently for training and evaluation |
| Checkpoints | GenToka fine-tuning loads the `latest` pretraining checkpoint; evaluation of all downstream tasks loads the `latest` fine-tuning checkpoint | Use `--checkpoint best` during evaluation to select the checkpoint with the best validation metric |

Both recipes pretrain for 250 epochs. Downstream training freezes the backbone for 25 epochs, then unfreezes it for another 75 epochs, including a six-epoch warmup of the backbone learning rate in the second stage. Use the following commands to inspect the length of each stage, the global batch size, and the learning rates for each parameter group before starting training. Inspecting a recipe requires only the Python standard library.

```bash
run_scripts/gentoka.sh recipe --phase finetune --task 3-2
run_scripts/gentoka.sh recipe --phase finetune --task 3-2 --profile paper-large
```

For example, to run pretraining, fine-tuning, and evaluation with eight GPUs, the large-batch recipe from the paper, and window caching:

```bash
run_scripts/gentoka.sh pretrain --profile paper-large --gpus 8 --cache
run_scripts/gentoka.sh finetune --task task_3-2 --profile paper-large --gpus 8 --cache
run_scripts/gentoka.sh eval --task task_3-2 --profile paper-large --gpus 8 --cache \
    --model ft-task_3-2-ws-gentoka-pretrain-paper-large-diffusion-paper-large
```

### Downstream Tasks and Metrics

| Tasks | Model outputs | Main metrics |
|---|---|---|
| Groups 1–4 (14 tasks) | Equilibrium reconstruction, magnetic field dynamics, profile and diagnostic signal dynamics, and signals associated with magnetohydrodynamic instabilities | Normalized root mean square error (NRMSE) in the native signal space, aggregated with equal weight across valid shots |
| 5-1, 5-2, 5-3 | Actuator voltages inferred from historical signals and the observed subsequent plasma response within the same discharge | Task-level NRMSE and errors for individual physical output components |
| 6-1, 6-2, 6-3 | Each window's disruption risk score, predicted from 100 ms of history for 9, 5, and 1 signals, respectively | Window-level AUROC and F1. Soft-TTD labels ≥ 0.5 are positive; predicted scores ≥ 0.4 are classified as positive |

Results for all tasks are saved to `runs/<run-name>/eval/metrics/`. Group 6 also writes `disruption/metrics.json` within each task's subdirectory, containing validation and test metrics.

## Repository Structure

Using the quickstart task `task_1-1` as an example, the following walkthrough traces a discharge window through the pipeline to the final error metrics:

1. **Define what to reconstruct.** The task definition specifies magnetic measurements, coil currents, and plasma current as inputs, and equilibrium quantities such as elongation and magnetic axis position as outputs. The inputs and targets span the same 5 ms window. This definition determines which signals enter the model. [Task 1-1 definition](third_party/tokamark/src/tokamark/tasks_configs/group_1_reconstruction/task_1-1.yaml)
2. **Build a batch of windows.** `build_window_data` assembles the window loading and transformation pipeline, and `MMTCollate` combines multiple windows into a batch. Each signal can have a different coefficient dimension; the batch stores coefficients by signal ID and uses indices to track each token's position in the sequence. [Data pipeline](scripts_mast/mast_utils/README.md) · [Batch collation](src/mmt/data/collate.py)
3. **Trace a training forward pass.** See `_diffusion_loss` for how noise is added to the clean target coefficients, and `DiffusionMultiModalTransformer.forward` for how noisy output tokens and observation tokens are concatenated. The backbone processes the entire sequence, and predictions for each output signal are read from its corresponding token positions. To see which weights are updated during fine-tuning, compare the `freeze` settings for the two stages. [Diffusion training](src/mmt/diffusion/training.py) · [Model forward pass](src/mmt/models/diffusion_mmt.py) · [Fine-tuning stage configuration](scripts_mast/configs/common/finetune.yaml)
4. **Trace an evaluation pass.** `diffusion_forward_decode_native` calls the sampler and decodes the outputs, and the evaluator aligns predictions with the targets within each window. For task 1-1, window errors are first aggregated by shot and signal to obtain per-shot and task-level metrics. [Sampling and decoding](src/mmt/eval/forward.py) · [Evaluation entry point](scripts_mast/run_eval_diffusion.py)

Group 5 requires alignment of measured plasma responses with actuator voltages by time and channel, while group 6 constructs window-level risk labels from disruption times. For details on how samples are constructed and metrics are implemented for these two groups, see [actuator voltage inference](scripts_mast/mast_utils/inverse_control/README.md) and [disruption risk prediction](scripts_mast/mast_utils/disruption_prediction/README.md).

| Location | Contents |
|---|---|
| [src/mmt](src/mmt/) | Signal encoding and decoding, diffusion models, training loops, sampling, and checkpoints |
| [run_scripts/gentoka.sh](run_scripts/gentoka.sh) | Command-line entry point for single-GPU and multi-GPU runs and recipe inspection |
| [scripts_mast](scripts_mast/) | Pretraining, downstream training, and evaluation entry points, as well as [training recipes](scripts_mast/paper_recipe.py) |
| [scripts_mast/configs](scripts_mast/configs/) | Model and data configurations, task definitions for groups 5–6, data splits, and window lists |
| [paper_assets](paper_assets/) | Task-specific coefficient indices, diffusion output normalization statistics, and disruption labels |
| [third_party/tokamark](third_party/tokamark/) | TokaMark data loading, benchmark tasks, and metric implementations |

From the repository root, run `python -m unittest discover -s tests` to check the integrity of coefficient files, training recipes, checkpoint selection, and window-level risk metrics.

## License

GenToka is licensed under the [Apache License 2.0](LICENSE.md). The multimodal Transformer components contributed by IBM Research and the bundled TokaMark software retain their [OpenMDW-1.0 license](third_party/tokamark/LICENSE.md). See the [data guide](DATA.md) for dataset licenses and attribution.
