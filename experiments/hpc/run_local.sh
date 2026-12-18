#!/bin/bash
# Run experiments/hpc/tasks/<task>.sh without SLURM: xargs -P CORES over indices, SLURM_ARRAY_* set as sbatch does.
# Usage: ./run_local.sh <task> <n_tasks> [max_task_index], e.g. CORES=2 DEVICE=cpu ./run_local.sh gen_group_a 100
# All tasks share ml/.venv (UV_PROJECT_ENVIRONMENT): locally there is no shared-filesystem race to avoid.
set -euo pipefail

usage() {
    echo "Usage: $0 <task> <n_tasks>" >&2
    echo "  task: gen_group_a | gen_group_b | gen_resolver_data | train_full | train_solo | train_repeat | train_resolver_data | eval_zero_shot | eval_repeats | eval_resolver_data | export_onnx | assembly_eval_reads | assembly_eval" >&2
    echo "  gen_resolver_data needs DATA_VARIANT=oracle|cut, eval_resolver_data TEST_VARIANT=oracle|cut, assembly_eval EVAL_TASKS=baseline|model" >&2
    exit 1
}

TASK="${1:-}"
N_TASKS="${2:-}"
[ -z "$TASK" ] && usage
[ -z "$N_TASKS" ] && usage

source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

TASK_SCRIPT="$HPC_DIR/tasks/${TASK}.sh"
if [ ! -f "$TASK_SCRIPT" ]; then
    echo "run_local.sh: unknown task '$TASK' (no $TASK_SCRIPT)" >&2
    usage
fi

case "$TASK" in
    train_full|train_solo|train_repeat|train_resolver_data|eval_zero_shot|eval_repeats|eval_resolver_data)
        export UV_PROJECT_ENVIRONMENT="$ROOT/ml/.venv"
        echo "[$(date +%T)] uv sync ($ROOT/ml, group matching DEVICE=$DEVICE)..."
        uv sync --frozen --project "$ROOT/ml" $UV_SYNC_EXTRA_ARGS
        ;;
    export_onnx)
        export UV_PROJECT_ENVIRONMENT="$ROOT/ml/.venv"
        echo "[$(date +%T)] uv sync ($ROOT/ml, group export)..."
        uv sync --frozen --project "$ROOT/ml" --group export $UV_SYNC_EXTRA_ARGS
        ;;
esac

echo "[$(date +%T)] Running '$TASK' for tasks 1..$N_TASKS with $CORES parallel workers (DEVICE=$DEVICE)"

seq 1 "$N_TASKS" | xargs -P "$CORES" -I{} env \
    SLURM_ARRAY_TASK_ID={} \
    SLURM_ARRAY_JOB_ID=local \
    ROOT="$ROOT" \
    DEVICE="$DEVICE" \
    UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-}" \
    bash "$TASK_SCRIPT"

echo "[$(date +%T)] run_local.sh: '$TASK' done (1..$N_TASKS)"
