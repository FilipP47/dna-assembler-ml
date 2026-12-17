#!/bin/bash
# Training of one row of resolver_data_runs.tsv; SLURM_ARRAY_TASK_ID is the 1-based data row (row order = priority).
# Called by resolver_data_train_array.sh and run_local.sh; requires ROOT; DEVICE defaults to cuda.
# DRY_RUN=1 prints the command and only warns about missing data.
set -euo pipefail

TSV="$ROOT/experiments/hpc/resolver_data_runs.tsv"
DEVICE="${DEVICE:-cuda}"
N_RUNS=$(($(grep -c . "$TSV") - 1))
TASK_ID="${SLURM_ARRAY_TASK_ID:-}"
if ! [[ "$TASK_ID" =~ ^[0-9]+$ ]] || [ "$TASK_ID" -lt 1 ] || [ "$TASK_ID" -gt "$N_RUNS" ]; then
    echo "train_resolver_data.sh: unexpected SLURM_ARRAY_TASK_ID=$TASK_ID (expected 1-$N_RUNS)" >&2
    exit 1
fi
IFS=$'\t' read -r RUN_NAME SPLIT DATA SEED TRAIN_FLAGS _ < <(sed -n "$((TASK_ID + 1))p" "$TSV")

TRAIN_DIR="$ROOT/data/training/${DATA}/${SPLIT}_train"
OUT="$ROOT/results/resolver_data/${RUN_NAME}"

TRAIN_CSVS=("$TRAIN_DIR"/*.csv)
if [ ! -e "${TRAIN_CSVS[0]}" ]; then
    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "# warning: no CSVs in $TRAIN_DIR; showing the command anyway" >&2
    else
        echo "train_resolver_data.sh: no CSVs in $TRAIN_DIR (run organize_resolver_data.sh first)" >&2
        exit 1
    fi
fi

# Flag strings are word-split on purpose: they hold plain "--flag value" tokens.
# shellcheck disable=SC2206
TRAIN_CMD=(uv run --no-sync --project "$ROOT/ml" python3 "$ROOT/ml/main.py" train
    --data_path "$TRAIN_DIR"
    --ckpt_dir "$OUT/checkpoints"
    --device "$DEVICE"
    --seed "$SEED"
    --run_name "$RUN_NAME"
    $TRAIN_FLAGS)

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "# task=$TASK_ID run_name=$RUN_NAME"
    echo "${TRAIN_CMD[*]}"
    exit 0
fi

mkdir -p "$OUT"
echo "run_name=${RUN_NAME}"
echo "split=${SPLIT}"
echo "data=${DATA}"
echo "seed=${SEED}"
echo "[$(date +%T)] Task ${TASK_ID}: ${RUN_NAME} (${TRAIN_DIR}, ${#TRAIN_CSVS[@]} CSV) flags: ${TRAIN_FLAGS}"
"${TRAIN_CMD[@]}"
echo "[$(date +%T)] Koniec: ${RUN_NAME}"
