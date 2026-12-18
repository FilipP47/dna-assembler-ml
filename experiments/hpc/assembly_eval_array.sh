#!/bin/bash
#SBATCH --job-name=assembly_eval
#SBATCH --output=logs/assembly_eval_%A_%a.out
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=8G
#SBATCH --time=01:00:00
# Assembly and QUAST of one row of $EVAL_DIR/tasks_$EVAL_TASKS.tsv per array task (tasks/assembly_eval.sh).
# EVAL_TASKS (baseline or model) and --array are given to sbatch, e.g.
#   sbatch --export=ALL,EVAL_TASKS=baseline --array=1-190%20 assembly_eval_array.sh
# Resources and the time limit are justified in README.md. Times measured here are not the reported times:
# tasks share nodes; assembly_timing.sh measures on an exclusive node.

set -euo pipefail
HPC_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
if [ ! -f "$HPC_DIR/config.sh" ]; then
    echo "ERROR: $HPC_DIR/config.sh nie istnieje - uruchom sbatch z katalogu experiments/hpc/." >&2
    exit 1
fi
ROOT="$(git -C "$HPC_DIR" rev-parse --show-toplevel)"
export ROOT
source "$HPC_DIR/config.sh"

bash "$HPC_DIR/tasks/assembly_eval.sh"
