#!/bin/bash
# One assembly of the evaluation: row SLURM_ARRAY_TASK_ID of $EVAL_DIR/tasks_$EVAL_TASKS.tsv
# (EVAL_TASKS=baseline|model, files from assembly_eval_tasks.py). Called by assembly_eval_array.sh and
# run_local.sh; requires ROOT.
#
# The assembler reads the shared reads of the genome, checked by md5, under GNU time -v.
# A main run evaluates the contigs with QUAST twice (--min-contig 500 and --min-contig k). An analysis run adds
# --decision-log and skips QUAST; its contigs must have the md5 of the main run (aggregate_assembly_eval.py
# checks it).
# Output: $EVAL_DIR/runs/<accession>/<config>[@<model_run>]/<main|analysis>/ with task.tsv (key, value),
# stdout.log, time.txt, contigs.fasta, quast/<min500|all>/report.tsv and decisions.tsv. The directory is
# written as <dir>.tmp and renamed at the end, so a finished task is skipped on a rerun (FORCE=1 redoes it)
# and a failed one leaves <dir>.tmp. DRY_RUN=1 prints the commands.
set -euo pipefail
HPC_DIR="$ROOT/experiments/hpc"
source "$HPC_DIR/tasks/assembly_eval_lib.sh"

case "${EVAL_TASKS:-}" in
    baseline|model) ;;
    *) die "EVAL_TASKS must be baseline or model, got '${EVAL_TASKS:-}'" ;;
esac
TASK_FILE="$EVAL_DIR/tasks_${EVAL_TASKS}.tsv"
IDX="${SLURM_ARRAY_TASK_ID:-}"
[[ "$IDX" =~ ^[0-9]+$ ]] && [ "$IDX" -ge 1 ] || die "unexpected SLURM_ARRAY_TASK_ID=$IDX"
[ -f "$TASK_FILE" ] || die "missing $TASK_FILE (run assembly_eval_tasks.py first)"
ROW=$(tsv_row "$TASK_FILE" "$IDX")
[ -n "$ROW" ] || die "task $IDX is past the end of $TASK_FILE"
IFS=$'\t' read -r ACC GROUP CONFIG MODEL_RUN RUN_KIND SPLITS <<< "$ROW"

LABEL="$CONFIG"
[ "$MODEL_RUN" != "-" ] && LABEL="$CONFIG@$MODEL_RUN"
DIR="$EVAL_DIR/runs/$ACC/$LABEL/$RUN_KIND"
WORK="$DIR.tmp"
FASTA=$(genome_fasta "$ACC")
[ -n "$FASTA" ] || die "$ACC is not in $EVAL_DIR/genomes.tsv"
READS="$READS_DIR/$ACC.fasta"

LOG=""
if [ "$RUN_KIND" = analysis ]; then
    case "$CONFIG" in
        oracle|model|model_repeat) LOG="$WORK/decisions.tsv" ;;
        *) die "analysis run of $CONFIG: only oracle and model write a decision log" ;;
    esac
fi
ONNX=""
case "$CONFIG" in
    model|model_repeat) ONNX="$ONNX_DIR/$MODEL_RUN.onnx" ;;
esac

CONTIGS="$WORK/contigs.fasta"
assembler_cmd "$CONFIG" "$READS" "$WORK" "$FASTA" "$ONNX" "$LOG"

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "# task=$IDX tasks=$EVAL_TASKS accession=$ACC config=$CONFIG model_run=$MODEL_RUN run=$RUN_KIND splits=$SPLITS"
    echo "# dir=$DIR"
    echo "$TIME_BIN -v -o $WORK/time.txt ${ASM_CMD[*]}"
    if [ "$RUN_KIND" = main ]; then
        for v in "${QUAST_VARIANTS[@]}"; do
            quast_cmd "$v" "$CONTIGS" "$FASTA" "$WORK/quast" "$CONFIG"
            echo "${QUAST_CMD[*]}"
        done
    fi
    exit 0
fi

if [ "${FORCE:-0}" != "1" ] && grep -qx $'status\tok' "$DIR/task.tsv" 2>/dev/null; then
    echo "task $IDX: $DIR is complete, skipped (FORCE=1 redoes it)"
    exit 0
fi

check_tools
[ "$RUN_KIND" = main ] && { [ -x "$QUAST" ] || die "missing QUAST $QUAST (README.md, section on QUAST)"; }
[ -s "$FASTA" ] || die "missing $FASTA"

rm -rf "$WORK"
mkdir -p "$WORK"
META="$WORK/task.tsv"
meta() {
    printf '%s\t%s\n' "$1" "$2" >> "$META"
    echo "$1=$2"
}
meta task_file "$(basename "$TASK_FILE")"
meta task_id "$IDX"
meta slurm_job "${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${SLURM_ARRAY_TASK_ID:-}"
while IFS='=' read -r key value; do meta "$key" "$value"; done < <(host_info)
meta accession "$ACC"
meta group "$GROUP"
meta config "$CONFIG"
meta model_run "$MODEL_RUN"
meta run_kind "$RUN_KIND"
meta splits "$SPLITS"
meta binary_md5 "$(md5_of "$BIN")"
# Assigned first: a failed check inside "meta key $(...)" would not stop the script.
READS_MD5=$(checked_reads_md5 "$ACC")
meta reads_md5 "$READS_MD5"
if [ -n "$ONNX" ]; then
    ONNX_MD5=$(checked_onnx_md5 "$MODEL_RUN")
    meta onnx "$ONNX"
    meta onnx_md5 "$ONNX_MD5"
fi
meta command "${ASM_CMD[*]}"
meta start "$(date -Is)"

rc=0
"$TIME_BIN" -v -o "$WORK/time.txt" "${ASM_CMD[@]}" > "$WORK/stdout.log" 2>&1 || rc=$?
meta exit_code "$rc"
grep -E '^(Branch resolver|Oracle|Model|Decision log|Cut inside repeat):' "$WORK/stdout.log" || true
if [ "$rc" -ne 0 ] || [ ! -f "$CONTIGS" ]; then
    tail -n 20 "$WORK/stdout.log"
    meta status failed
    die "assembly failed (exit $rc), output in $WORK"
fi
meta contigs_md5 "$(md5_of "$CONTIGS")"

if [ "$RUN_KIND" = main ]; then
    meta quast_version "$("$QUAST" --version 2>&1 | tail -n 1)"
    mkdir -p "$WORK/quast"
    for v in "${QUAST_VARIANTS[@]}"; do
        name="${v%%:*}"
        quast_cmd "$v" "$CONTIGS" "$FASTA" "$WORK/quast" "$CONFIG"
        if ! "${QUAST_CMD[@]}" > "$WORK/quast/$name.log" 2>&1; then
            tail -n 20 "$WORK/quast/$name.log"
            meta status failed
            die "QUAST $name failed, output in $WORK"
        fi
    done
fi

meta end "$(date -Is)"
meta status ok
rm -rf "$DIR"
mv "$WORK" "$DIR"
echo "[$(date +%T)] done: $DIR"
