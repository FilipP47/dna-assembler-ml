#!/bin/bash
#SBATCH --job-name=resolver_eval
#SBATCH --output=logs/resolver_eval_%A_%a.out
#SBATCH --partition=gpu-m
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
# Test accuracy of the resolver_data_runs.tsv checkpoints (tasks/eval_resolver_data.sh); TEST_VARIANT picks the test CSVs:
#   sbatch --export=ALL,TEST_VARIANT=oracle --array=1-15 resolver_data_eval_array.sh
#   sbatch --export=ALL,TEST_VARIANT=cut --array=1-6 resolver_data_eval_array.sh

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

bash "$HPC_DIR/tasks/eval_resolver_data.sh"
