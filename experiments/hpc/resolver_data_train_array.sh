#!/bin/bash
#SBATCH --job-name=resolver_train
#SBATCH --output=logs/resolver_train_%A_%a.out
#SBATCH --partition=gpu-m
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --array=1-15
# Training on cut and oracle CSVs, one array task per row of resolver_data_runs.tsv (tasks/train_resolver_data.sh).
# Submit from experiments/hpc/ with logs/ present; sbatch --nodelist, --time and --array override the defaults.

set -euo pipefail
export PYTHONUNBUFFERED=1

module load uv/0.11.2
module load cuda/12.9

DEVICE=cuda
HPC_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
if [ ! -f "$HPC_DIR/config.sh" ]; then
    echo "ERROR: $HPC_DIR/config.sh nie istnieje - uruchom sbatch z katalogu experiments/hpc/." >&2
    exit 1
fi
ROOT="$(git -C "$HPC_DIR" rev-parse --show-toplevel)"
export ROOT
source "$HPC_DIR/config.sh"

# The venv of tune_array.sh: array tasks do not sync, so no races.
export UV_PROJECT_ENVIRONMENT="${TUNE_VENV:-$SCRATCH/venv-tune}"
export UV_NO_SYNC=1
if [ ! -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]; then
    echo "ERROR: brak venv $UV_PROJECT_ENVIRONMENT (zbuduj go: uv sync --frozen --no-group cpu --group cu128)." >&2
    exit 1
fi

echo "hostname=$(hostname)"
echo "cpu_model=$(awk -F': ' '/^model name/ { print $2; exit }' /proc/cpuinfo)"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
echo "git_head=$(git -C "$ROOT" rev-parse HEAD)"
echo "git_status_lines=$(git -C "$ROOT" status --porcelain | wc -l)"
"$UV_PROJECT_ENVIRONMENT/bin/python" -c '
import torch
print(f"torch={torch.__version__}")
print(f"torch_cuda={torch.version.cuda}")
print(f"cuda_device={torch.cuda.get_device_name(0)}")
'

bash "$HPC_DIR/tasks/train_resolver_data.sh"
