#!/bin/bash
# ONNX export of the best checkpoint of one run of resolver_data_runs.tsv (SLURM_ARRAY_TASK_ID = 1-based data row),
# with ml/main.py export, the path of models/mv1_group_a_farthest.onnx (docs/ml.md, "Model w repozytorium").
# Reads $RESOLVER_RESULTS/<run_name>/checkpoints/*best.pt (exactly one file) and writes $ONNX_DIR/<run_name>.onnx
# and $ONNX_DIR/<run_name>.md5 (md5sum lines of the checkpoint and the ONNX file).
# Called by onnx_export_array.sh; requires ROOT and a venv with the export group (UV_PROJECT_ENVIRONMENT).
# DRY_RUN=1 prints the command.
set -euo pipefail
source "$ROOT/experiments/hpc/tasks/assembly_eval_lib.sh"

N_RUNS=$(($(grep -c . "$RUNS_TSV") - 1))
IDX="${SLURM_ARRAY_TASK_ID:-}"
if ! [[ "$IDX" =~ ^[0-9]+$ ]] || [ "$IDX" -lt 1 ] || [ "$IDX" -gt "$N_RUNS" ]; then
    die "unexpected SLURM_ARRAY_TASK_ID=$IDX (expected 1-$N_RUNS)"
fi
RUN_NAME=$(tsv_row "$RUNS_TSV" "$IDX" | cut -f1)

CKPTS=("$RESOLVER_RESULTS/$RUN_NAME/checkpoints/"*best.pt)
ONNX="$ONNX_DIR/$RUN_NAME.onnx"
CMD=(uv run --no-sync --project "$ROOT/ml" python3 "$ROOT/ml/main.py" export
    --model_path "${CKPTS[0]}" --output_onnx "$ONNX_DIR/$RUN_NAME.tmp.onnx")

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "# task=$IDX run_name=$RUN_NAME"
    echo "${CMD[*]}"
    exit 0
fi

[ -e "${CKPTS[0]}" ] || die "no *best.pt in $RESOLVER_RESULTS/$RUN_NAME/checkpoints/"
[ "${#CKPTS[@]}" -eq 1 ] || die "${#CKPTS[@]} *best.pt files in $RESOLVER_RESULTS/$RUN_NAME/checkpoints/, expected 1"
mkdir -p "$ONNX_DIR"
echo "run_name=$RUN_NAME"
echo "checkpoint=${CKPTS[0]}"
"${CMD[@]}"
mv "$ONNX_DIR/$RUN_NAME.tmp.onnx" "$ONNX"
md5sum "${CKPTS[0]}" "$ONNX" > "$ONNX_DIR/$RUN_NAME.md5.tmp"
mv "$ONNX_DIR/$RUN_NAME.md5.tmp" "$ONNX_DIR/$RUN_NAME.md5"
cat "$ONNX_DIR/$RUN_NAME.md5"
