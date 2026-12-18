#!/bin/bash
#SBATCH --job-name=eval_reads
#SBATCH --output=logs/eval_reads_%A_%a.out
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
# Reads of the test genomes for the assembly evaluation, one genome (row of $EVAL_DIR/genomes.tsv) per array task
# (tasks/assembly_eval_reads.sh). --array is given to sbatch, e.g. --array=1-38%20 (README.md).

set -euo pipefail
HPC_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
if [ ! -f "$HPC_DIR/config.sh" ]; then
    echo "ERROR: $HPC_DIR/config.sh nie istnieje - uruchom sbatch z katalogu experiments/hpc/." >&2
    exit 1
fi
ROOT="$(git -C "$HPC_DIR" rev-parse --show-toplevel)"
export ROOT
source "$HPC_DIR/config.sh"

echo "hostname=$(hostname)"
echo "git_head=$(git -C "$ROOT" rev-parse HEAD)"

bash "$HPC_DIR/tasks/assembly_eval_reads.sh"
