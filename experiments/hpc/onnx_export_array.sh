#!/bin/bash
#SBATCH --job-name=onnx_export
#SBATCH --output=logs/onnx_export_%A_%a.out
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --array=1-15
# ONNX export of rows 1-15 of resolver_data_runs.tsv (the runs of the assembly evaluation), one per array task
# (tasks/export_onnx.sh); other rows with --array. CPU only.
# Needs the venv $SCRATCH/venv-export (EXPORT_VENV) with the export group, built on the login node (README.md).

set -euo pipefail
export PYTHONUNBUFFERED=1

module load uv/0.11.2

HPC_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
if [ ! -f "$HPC_DIR/config.sh" ]; then
    echo "ERROR: $HPC_DIR/config.sh nie istnieje - uruchom sbatch z katalogu experiments/hpc/." >&2
    exit 1
fi
ROOT="$(git -C "$HPC_DIR" rev-parse --show-toplevel)"
export ROOT
source "$HPC_DIR/config.sh"

export UV_PROJECT_ENVIRONMENT="${EXPORT_VENV:-$SCRATCH/venv-export}"
export UV_NO_SYNC=1
if [ ! -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]; then
    echo "ERROR: brak venv $UV_PROJECT_ENVIRONMENT (zbuduj go: uv sync --frozen --group export, zob. README.md)." >&2
    exit 1
fi

echo "hostname=$(hostname)"
echo "cpu_model=$(awk -F': ' '/^model name/ { print $2; exit }' /proc/cpuinfo)"
echo "git_head=$(git -C "$ROOT" rev-parse HEAD)"
echo "git_status_lines=$(git -C "$ROOT" status --porcelain | wc -l)"
"$UV_PROJECT_ENVIRONMENT/bin/python" -c 'import torch, onnx; print(f"torch={torch.__version__}"); print(f"onnx={onnx.__version__}")'

bash "$HPC_DIR/tasks/export_onnx.sh"
