#!/bin/bash
#SBATCH --job-name=mv1_tune
#SBATCH --output=logs/tune_%A_%a.out
#SBATCH --partition=gpu-m
#SBATCH --nodelist=glasser
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
# Tuning sweep, one array task per (config, seed); see tasks/tune.sh and
# tuning_sets.tsv. Submit from experiments/hpc/ (logs/ must exist), e.g.
#   mkdir -p logs
#   sbatch --export=ALL,TUNE_SET=glasser --array=1-27%2 tune_array.sh
#   sbatch --export=ALL,TUNE_SET=h32_variants --nodelist=h32 --array=1-21 tune_array.sh
#   sbatch --export=ALL,TUNE_SET=h32_confirm --nodelist=h32 --array=1-27 tune_array.sh
# --nodelist, --time and --array given to sbatch override the defaults above.

set -euo pipefail
export PYTHONUNBUFFERED=1

if [ -z "${TUNE_SET:-}" ]; then
    echo "ERROR: TUNE_SET nie jest ustawiony (np. sbatch --export=ALL,TUNE_SET=h32_variants ...)." >&2
    exit 1
fi

module load uv/0.11.2
module load cuda/12.9

DEVICE=cuda
HPC_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
if [ ! -f "$HPC_DIR/config.sh" ]; then
    echo "ERROR: $HPC_DIR/config.sh nie istnieje - uruchom sbatch z katalogu experiments/hpc/." >&2
    exit 1
fi
# The repo root comes from git, not from an inherited ROOT (config.sh keeps it).
ROOT="$(git -C "$HPC_DIR" rev-parse --show-toplevel)"
export ROOT
source "$HPC_DIR/config.sh"

# One shared, pre-built venv (see README): array tasks do not sync, so no races.
export UV_PROJECT_ENVIRONMENT="${TUNE_VENV:-$SCRATCH/venv-tune}"
export UV_NO_SYNC=1
if [ ! -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]; then
    echo "ERROR: brak venv $UV_PROJECT_ENVIRONMENT (zbuduj go: uv sync --frozen --no-group cpu --group cu128)." >&2
    exit 1
fi

# Environment record, parsed by verify_tuning.py (key=value lines).
echo "hostname=$(hostname)"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
echo "git_head=$(git -C "$ROOT" rev-parse HEAD)"
echo "git_status_lines=$(git -C "$ROOT" status --porcelain | wc -l)"
echo "tune_set=$TUNE_SET"
echo "smoke=${SMOKE:-0}"
"$UV_PROJECT_ENVIRONMENT/bin/python" -c '
import torch
print(f"torch={torch.__version__}")
print(f"torch_cuda={torch.version.cuda}")
print(f"cuda_device={torch.cuda.get_device_name(0)}")
print(f"cuda_capability={torch.cuda.get_device_capability(0)}")
'

bash "$HPC_DIR/tasks/tune.sh"
