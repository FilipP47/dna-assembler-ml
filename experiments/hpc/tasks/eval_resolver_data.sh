#!/bin/bash
# Junction accuracy of one run of resolver_data_runs.tsv on the test CSVs of its split, generated with --resolver $TEST_VARIANT.
# Called by resolver_data_eval_array.sh and run_local.sh; requires ROOT and SLURM_ARRAY_TASK_ID (1-based data row).
# TEST_VARIANT=oracle exists for every split, TEST_VARIANT=cut only for group_a/farthest (rows 1-6 and 16-18).
# DEVICE defaults to cuda; DRY_RUN=1 prints the commands.
set -euo pipefail

TSV="$ROOT/experiments/hpc/resolver_data_runs.tsv"
DEVICE="${DEVICE:-cuda}"
case "${TEST_VARIANT:-}" in
    oracle|cut) ;;
    *) echo "eval_resolver_data.sh: TEST_VARIANT must be oracle or cut, got '${TEST_VARIANT:-}'" >&2; exit 1 ;;
esac
N_RUNS=$(($(grep -c . "$TSV") - 1))
TASK_ID="${SLURM_ARRAY_TASK_ID:-}"
if ! [[ "$TASK_ID" =~ ^[0-9]+$ ]] || [ "$TASK_ID" -lt 1 ] || [ "$TASK_ID" -gt "$N_RUNS" ]; then
    echo "eval_resolver_data.sh: unexpected SLURM_ARRAY_TASK_ID=$TASK_ID (expected 1-$N_RUNS)" >&2
    exit 1
fi
IFS=$'\t' read -r RUN_NAME SPLIT _ _ _ EVAL_FLAGS < <(sed -n "$((TASK_ID + 1))p" "$TSV")

if [ "$TEST_VARIANT" = "cut" ] && [ "$SPLIT" != "group_a/farthest" ]; then
    echo "eval_resolver_data.sh: cut test CSVs exist only for group_a/farthest; ${RUN_NAME} is ${SPLIT}" >&2
    exit 1
fi

TEST_DIR="$ROOT/data/training/${TEST_VARIANT}/${SPLIT}_test"
OUT="$ROOT/results/resolver_data/${RUN_NAME}"
CKPT="$OUT/checkpoints/mv1_siamese_cnn_${RUN_NAME}_best.pt"
EVAL_DIR="$OUT/eval_${TEST_VARIANT}"

TEST_CSVS=("$TEST_DIR"/*.csv)
if [ "${DRY_RUN:-0}" != "1" ]; then
    if [ ! -e "${TEST_CSVS[0]}" ]; then
        echo "eval_resolver_data.sh: no CSVs in $TEST_DIR (run organize_resolver_data.sh first)" >&2
        exit 1
    fi
    if [ ! -f "$CKPT" ]; then
        echo "eval_resolver_data.sh: missing checkpoint $CKPT" >&2
        exit 1
    fi
fi

eval_cmd() {
    local csv_file="$1" acc
    acc=$(basename "$csv_file" _training.csv)
    # shellcheck disable=SC2206
    EVAL_CMD=(uv run --no-sync --project "$ROOT/ml" python3 "$ROOT/ml/main.py" evaluate
        --model_path "$CKPT"
        --test_csv "$csv_file"
        --device "$DEVICE"
        --output_json "$EVAL_DIR/${acc}.json"
        $EVAL_FLAGS)
}

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "# task=$TASK_ID run_name=$RUN_NAME test_variant=$TEST_VARIANT"
    for csv_file in "${TEST_CSVS[@]}"; do
        eval_cmd "$csv_file"
        echo "${EVAL_CMD[*]}"
    done
    exit 0
fi

mkdir -p "$EVAL_DIR"
echo "run_name=${RUN_NAME}"
echo "test_variant=${TEST_VARIANT}"
for csv_file in "${TEST_CSVS[@]}"; do
    echo "[$(date +%T)] -- eval $(basename "$csv_file" _training.csv) --"
    eval_cmd "$csv_file"
    "${EVAL_CMD[@]}"
done
echo "[$(date +%T)] Koniec: ${RUN_NAME} na ${TEST_VARIANT}"
