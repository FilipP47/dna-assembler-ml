#!/bin/bash
# Training CSV for one group B genome; needs the release binary (build.sh).
# Called by groupB_full_gen_array.sh and run_local.sh; SLURM_ARRAY_TASK_ID is a line of full_pool_100.txt.
set -euo pipefail

POOL_FILE="$ROOT/experiments/hpc/data/genomes_enterobacteriaceae/full_pool_100.txt"
ACC=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$POOL_FILE")
if [ -z "$ACC" ]; then
    echo "gen_group_b.sh: no line ${SLURM_ARRAY_TASK_ID} in $POOL_FILE" >&2
    exit 1
fi

echo "=== Task ${SLURM_ARRAY_TASK_ID}: $ACC ==="
time "$ROOT/target/release/dna-assembler" pipeline \
    --reference "$ROOT/experiments/hpc/data/genomes_enterobacteriaceae/fasta/${ACC}.fna" \
    --k 21 \
    --coverage 100 \
    --gen-train-data \
    --train-data-dir "$ROOT/data/training" \
    --results-dir "$ROOT/results/group_b/${ACC}"
