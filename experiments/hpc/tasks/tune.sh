#!/bin/bash
# Task body for the tuning sweeps. Configurations come from
# experiments/hpc/tuning_sets.tsv (columns set, name, train_flags, eval_flags
# and the optional train_data, test_data); TUNE_SET picks the rows.
# train_data/test_data are directories under data/training; an empty or
# missing value means group_a/farthest_train / group_a/farthest_test.
# Array index 1..N*3 maps to (config, seed):
# config = (idx-1) % N, seed = SEEDS[(idx-1) / N].
#
# Required: TUNE_SET, SLURM_ARRAY_TASK_ID.
# Optional: DEVICE (default cuda), DRY_RUN=1 (print the train/evaluate
# commands and exit), SMOKE=1 (2 epochs, evaluate on the first test CSV only,
# results under results/tuning_smoke/).
# The repo root is `git rev-parse --show-toplevel` of SLURM_SUBMIT_DIR (or of
# this script's directory when not under SLURM); an inherited ROOT is ignored.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TSV="$SCRIPT_DIR/../tuning_sets.tsv"
START_DIR="${SLURM_SUBMIT_DIR:-$SCRIPT_DIR}"
if ! ROOT="$(git -C "$START_DIR" rev-parse --show-toplevel 2>/dev/null)"; then
    echo "tune.sh: $START_DIR is not inside a git checkout (needed to find the repo root)" >&2
    exit 1
fi
DEVICE="${DEVICE:-cuda}"
SEEDS=(42 123 7)

if [ -z "${TUNE_SET:-}" ]; then
    echo "tune.sh: TUNE_SET is not set (one of: $(cut -f1 "$TSV" | tail -n +2 | sort -u | tr '\n' ' '))" >&2
    exit 1
fi

CFG_NAMES=()
CFG_TRAIN=()
CFG_EVAL=()
CFG_TRAIN_DATA=()
CFG_TEST_DATA=()
while IFS=$'\x1f' read -r name train_flags eval_flags train_data test_data; do
    CFG_NAMES+=("$name")
    CFG_TRAIN+=("$train_flags")
    CFG_EVAL+=("$eval_flags")
    CFG_TRAIN_DATA+=("${train_data:-group_a/farthest_train}")
    CFG_TEST_DATA+=("${test_data:-group_a/farthest_test}")
done < <(awk -F'\t' -v set="$TUNE_SET" 'NR > 1 && $1 == set { print $2 "\x1f" $3 "\x1f" $4 "\x1f" $5 "\x1f" $6 }' "$TSV")

N=${#CFG_NAMES[@]}
if [ "$N" -eq 0 ]; then
    echo "tune.sh: unknown TUNE_SET=$TUNE_SET (one of: $(cut -f1 "$TSV" | tail -n +2 | sort -u | tr '\n' ' '))" >&2
    exit 1
fi

N_TASKS=$((N * ${#SEEDS[@]}))
TASK_ID="${SLURM_ARRAY_TASK_ID:-}"
if ! [[ "$TASK_ID" =~ ^[0-9]+$ ]] || [ "$TASK_ID" -lt 1 ] || [ "$TASK_ID" -gt "$N_TASKS" ]; then
    echo "tune.sh: unexpected SLURM_ARRAY_TASK_ID=$TASK_ID for TUNE_SET=$TUNE_SET (expected 1-$N_TASKS)" >&2
    exit 1
fi
IDX=$((TASK_ID - 1))
CI=$((IDX % N))
SI=$((IDX / N))
NAME="${CFG_NAMES[$CI]}"
SEED="${SEEDS[$SI]}"
TRAIN_FLAGS="${CFG_TRAIN[$CI]}"
EVAL_FLAGS="${CFG_EVAL[$CI]}"
TRAIN_DIR="$ROOT/data/training/${CFG_TRAIN_DATA[$CI]}"
TEST_DIR="$ROOT/data/training/${CFG_TEST_DATA[$CI]}"

SUFFIX=""
EXTRA=""
if [ "${SMOKE:-0}" = "1" ]; then
    SUFFIX="_smoke"
    EXTRA="--epochs 2 --early_stop 2 --warmup_epochs 0"
fi

RUN_NAME="${NAME}_s${SEED}"
OUT="$ROOT/results/tuning${SUFFIX}/${RUN_NAME}"
CKPT="$OUT/checkpoints/mv1_siamese_cnn_${RUN_NAME}_best.pt"
# Both data directories are checked before training; DRY_RUN only warns.
data_error() {
    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "# warning: $1; showing the commands anyway" >&2
    else
        echo "tune.sh: $1 (checked before training)" >&2
        exit 1
    fi
}
if [ ! -d "$TRAIN_DIR" ]; then
    data_error "training directory $TRAIN_DIR does not exist"
fi
if [ ! -d "$TEST_DIR" ]; then
    data_error "test directory $TEST_DIR does not exist"
fi
TEST_CSVS=("$TEST_DIR"/*.csv)
if [ ! -e "${TEST_CSVS[0]}" ]; then
    data_error "no test CSVs in $TEST_DIR (the evaluate command uses a placeholder)"
fi
if [ "${SMOKE:-0}" = "1" ]; then
    TEST_CSVS=("${TEST_CSVS[0]}")
fi

# Flag strings are word-split on purpose: they hold plain "--flag value" tokens.
# shellcheck disable=SC2206
TRAIN_CMD=(uv run --no-sync --project "$ROOT/ml" python3 "$ROOT/ml/main.py" train
    --data_path "$TRAIN_DIR"
    --ckpt_dir "$OUT/checkpoints"
    --device "$DEVICE"
    --seed "$SEED"
    --run_name "$RUN_NAME"
    $TRAIN_FLAGS $EXTRA)

eval_cmd() {
    local csv_file="$1" acc
    acc=$(basename "$csv_file" _training.csv)
    # shellcheck disable=SC2206
    EVAL_CMD=(uv run --no-sync --project "$ROOT/ml" python3 "$ROOT/ml/main.py" evaluate
        --model_path "$CKPT"
        --test_csv "$csv_file"
        --device "$DEVICE"
        --output_json "$OUT/eval/${acc}.json"
        $EVAL_FLAGS)
}

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "# task=$TASK_ID set=$TUNE_SET run_name=$RUN_NAME"
    echo "${TRAIN_CMD[*]}"
    for csv_file in "${TEST_CSVS[@]}"; do
        eval_cmd "$csv_file"
        echo "${EVAL_CMD[*]}"
    done
    exit 0
fi

mkdir -p "$OUT/eval"
echo "run_name=${RUN_NAME}"
echo "[$(date +%T)] Task ${TASK_ID} (${TUNE_SET}): ${RUN_NAME} train flags: ${TRAIN_FLAGS} ${EXTRA} | eval flags: ${EVAL_FLAGS}"
"${TRAIN_CMD[@]}"

for csv_file in "${TEST_CSVS[@]}"; do
    echo "[$(date +%T)] -- eval $(basename "$csv_file" _training.csv) --"
    eval_cmd "$csv_file"
    "${EVAL_CMD[@]}"
done
echo "[$(date +%T)] Koniec: ${RUN_NAME}"
