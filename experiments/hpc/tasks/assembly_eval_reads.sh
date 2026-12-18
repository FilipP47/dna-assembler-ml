#!/bin/bash
# Reads of one test genome for the assembly evaluation: row SLURM_ARRAY_TASK_ID of $EVAL_DIR/genomes.tsv
# (assembly_eval_tasks.py). simulate with coverage 100x and seed 42 (read length 150, the default) writes
# $EVAL_DIR/reads/<accession>.fasta and its md5 (<accession>.fasta.md5); every assembly reads this file, and
# dnaasm_eval_local.sh compares its local reads with the md5.
# Called by assembly_eval_reads_array.sh and run_local.sh; requires ROOT. Existing reads with a matching md5 are kept.
# DRY_RUN=1 prints the command.
set -euo pipefail
source "$ROOT/experiments/hpc/tasks/assembly_eval_lib.sh"

IDX="${SLURM_ARRAY_TASK_ID:-}"
[[ "$IDX" =~ ^[0-9]+$ ]] && [ "$IDX" -ge 1 ] || die "unexpected SLURM_ARRAY_TASK_ID=$IDX"
ROW=$(tsv_row "$EVAL_DIR/genomes.tsv" "$IDX")
[ -n "$ROW" ] || die "task $IDX is past the end of $EVAL_DIR/genomes.tsv"
IFS=$'\t' read -r ACC GROUP FASTA SPLITS <<< "$ROW"

READS="$READS_DIR/$ACC.fasta"
simulate_cmd "$FASTA" "$READS.tmp"
if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "# task=$IDX accession=$ACC group=$GROUP splits=$SPLITS"
    echo "${SIM_CMD[*]}"
    exit 0
fi

[ -x "$BIN" ] || die "missing assembler $BIN (run build.sh)"
[ -s "$FASTA" ] || die "missing $FASTA (FASTA files are downloaded separately, see README.md)"
mkdir -p "$READS_DIR"
echo "=== Task $IDX: $ACC (group $GROUP, $SPLITS) ==="
if [ -s "$READS" ] && [ -s "$READS.md5" ] && [ "$(md5_of "$READS")" = "$(cut -d' ' -f1 "$READS.md5")" ]; then
    echo "reads exist, md5 matches: $(cat "$READS.md5")"
    exit 0
fi
"${SIM_CMD[@]}" > "$READS_DIR/$ACC.simulate.log" 2>&1
mv "$READS.tmp" "$READS"
(cd "$READS_DIR" && md5sum "$ACC.fasta" > "$ACC.fasta.md5.tmp" && mv "$ACC.fasta.md5.tmp" "$ACC.fasta.md5")
echo "reads=$READS"
echo "reads_md5=$(cut -d' ' -f1 "$READS.md5")"
echo "reads_count=$(grep -c '^>' "$READS")"
