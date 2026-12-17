#!/bin/bash
# Training CSV of one genome built with --resolver $DATA_VARIANT; needs the release binary (build.sh).
# Called by resolver_data_gen_array.sh and run_local.sh; requires ROOT and SLURM_ARRAY_TASK_ID.
# DATA_VARIANT=oracle: indices 1-100 are the group A pool, 101-200 the group B pool (every split of A and B).
# DATA_VARIANT=cut: indices 1-100 are the group A pool (only A farthest is trained on cut CSVs).
set -euo pipefail

case "${DATA_VARIANT:-}" in
    oracle) GROUPS_OF_VARIANT=(a b) ;;
    cut)    GROUPS_OF_VARIANT=(a) ;;
    *) echo "gen_resolver_data.sh: DATA_VARIANT must be oracle or cut, got '${DATA_VARIANT:-}'" >&2; exit 1 ;;
esac

genome_dir() {
    case "$1" in
        a) echo "$ROOT/experiments/hpc/data/genomes_ecoli" ;;
        b) echo "$ROOT/experiments/hpc/data/genomes_enterobacteriaceae" ;;
    esac
}

IDX="${SLURM_ARRAY_TASK_ID:-}"
if ! [[ "$IDX" =~ ^[0-9]+$ ]] || [ "$IDX" -lt 1 ]; then
    echo "gen_resolver_data.sh: unexpected SLURM_ARRAY_TASK_ID=$IDX" >&2
    exit 1
fi

GRP=""
ACC=""
REMAINING="$IDX"
TOTAL=0
for g in "${GROUPS_OF_VARIANT[@]}"; do
    pool="$(genome_dir "$g")/full_pool_100.txt"
    n=$(grep -c . "$pool")
    TOTAL=$((TOTAL + n))
    if [ -z "$ACC" ] && [ "$REMAINING" -le "$n" ]; then
        GRP="$g"
        ACC=$(grep . "$pool" | sed -n "${REMAINING}p")
    elif [ -z "$ACC" ]; then
        REMAINING=$((REMAINING - n))
    fi
done
if [ -z "$ACC" ]; then
    echo "gen_resolver_data.sh: index $IDX is past the $TOTAL genomes of DATA_VARIANT=$DATA_VARIANT" >&2
    exit 1
fi

FASTA="$(genome_dir "$GRP")/fasta/${ACC}.fna"
if [ ! -f "$FASTA" ]; then
    echo "gen_resolver_data.sh: missing $FASTA (FASTA files are downloaded separately, see README.md)" >&2
    exit 1
fi

echo "=== Task ${IDX}/${TOTAL}: ${DATA_VARIANT}, group ${GRP}, ${ACC} ==="
time "$ROOT/target/release/dna-assembler" pipeline \
    --reference "$FASTA" \
    --k 21 \
    --coverage 100 \
    --resolver "$DATA_VARIANT" \
    --gen-train-data \
    --train-data-dir "$ROOT/data/training/${DATA_VARIANT}" \
    --results-dir "$ROOT/results/gen_${DATA_VARIANT}/group_${GRP}/${ACC}"
