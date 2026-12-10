#!/usr/bin/env bash
# Start the same Python entrypoint directly or with one torchrun process per GPU.
# Example: finetune --task task_1-1 --gpus 2 selects the fine-tuning script
# and sends --task task_1-1 to both workers. The Python loader partitions the
# configured global batch using the process group created by torchrun.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: run_scripts/gentoka.sh {pretrain|finetune|eval} [--gpus N] [entrypoint options]
       run_scripts/gentoka.sh recipe --phase {pretrain|finetune} [--task ID] [--profile standard|paper-large]

The default uses one process. Set CUDA_VISIBLE_DEVICES to select a GPU or a set of GPUs.
Pass --help after a command for its options.
USAGE
}
case "${1:-}" in
    pretrain|finetune|eval) entry="run_${1}_diffusion.py" ;;
    recipe) entry="paper_recipe.py" ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
shift
# GPU count selects the launcher. Preserve all other arguments for the phase's Python parser.
gpus=1
args=()
while (($#)); do
    case "$1" in
        --gpus)
            gpus=${2:?--gpus requires a positive integer}
            shift 2 ;;
        --gpus=*) gpus=${1#*=}; shift ;;
        *) args+=("$1"); shift ;;
    esac
done
[[ "$gpus" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid --gpus: $gpus" >&2; exit 2; }
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# Resolve both Python packages from this checkout even when launched from another directory.
export PYTHONPATH="$root/src:$root/third_party/tokamark/src${PYTHONPATH:+:$PYTHONPATH}"
python_bin=${PYTHON:-python}
# Recipe inspection reads ordinary Python data structures. For training and
# evaluation, a direct exec keeps the single process's exit status and signals;
# the multi-GPU branch delegates worker startup and failure reporting to torchrun.
if [[ "$entry" == paper_recipe.py || "$gpus" == 1 ]]; then
    exec "$python_bin" "$root/scripts_mast/$entry" "${args[@]}"
fi
exec "$python_bin" -m torch.distributed.run --standalone --nproc-per-node "$gpus" \
    "$root/scripts_mast/$entry" "${args[@]}"
