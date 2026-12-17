#!/bin/bash
#SBATCH --job-name=assembly_smoke
#SBATCH --output=logs/assembly_smoke_%j.out
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=8G
#SBATCH --time=01:30:00
# Assembly smoke test of the built binary on one genome: cut, oracle with --decision-log, maxcov with
# --cut-inside-repeat and, in a build with --features ml, model with --decision-log with and without
# --cut-inside-repeat. Writes results/smoke_assembly/summary.tsv (contigs, N50, CSV and decision-log rows)
# and fails when a run fails or a contig contains N; differing cut and oracle CSV row counts only warn.
# REFERENCE=<fasta> overrides the genome; by default the first pool genome (A, then B) with 2 or more records.

set -euo pipefail
HPC_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
if [ ! -f "$HPC_DIR/config.sh" ]; then
    echo "ERROR: $HPC_DIR/config.sh nie istnieje. Pod SLURM-em ten skrypt jest kopiowany do spool, wiec BASH_SOURCE nie wskazuje repo - uruchom 'sbatch' z katalogu experiments/hpc/ (zob. README.md)." >&2
    exit 1
fi
source "$HPC_DIR/config.sh"
cd "$ROOT"

BIN="$ROOT/target/release/dna-assembler"
MODEL="$ROOT/models/mv1_group_a_farthest.onnx"
OUT="$ROOT/results/smoke_assembly"

if [ -z "${REFERENCE:-}" ]; then
    for dir in "$HPC_DIR/data/genomes_ecoli" "$HPC_DIR/data/genomes_enterobacteriaceae"; do
        while read -r acc; do
            f="$dir/fasta/${acc}.fna"
            if [ -f "$f" ] && [ "$(grep -c '^>' "$f")" -ge 2 ]; then
                REFERENCE="$f"
                break 2
            fi
        done < "$dir/full_pool_100.txt"
    done
fi
if [ -z "${REFERENCE:-}" ] || [ ! -f "$REFERENCE" ]; then
    echo "smoke_test_assembly.sh: no reference FASTA (set REFERENCE=<fasta> or download the pool FASTA files)" >&2
    exit 1
fi
N_RECORDS=$(grep -c '^>' "$REFERENCE")

echo "hostname=$(hostname)"
echo "cpu_model=$(awk -F': ' '/^model name/ { print $2; exit }' /proc/cpuinfo)"
echo "git_head=$(git rev-parse HEAD)"
echo "binary=$BIN ($("$BIN" --version))"
echo "reference=$REFERENCE (${N_RECORDS} records)"
[ "$N_RECORDS" -lt 2 ] && echo "WARNING: one record only, the N separator between records is not exercised"

rm -rf "$OUT"
mkdir -p "$OUT"
SUMMARY="$OUT/summary.tsv"
printf 'run\tstatus\tcontigs\ttotal_length\tn50\tbranching\tn_in_contigs\tcsv_rows\tdecision_log_rows\n' > "$SUMMARY"
fail=0

stat_of() {
    sed -n "s/^  $1 *= *\([0-9]*\).*/\1/p" "$2" | tail -n 1
}

run() {
    local name="$1" dir="$OUT/$1" status=ok csv_rows=- log_rows=- n_in csv
    shift
    mkdir -p "$dir"
    echo "[$(date +%T)] -- $name: $* --"
    if ! "$BIN" pipeline --reference "$REFERENCE" --k 21 --coverage 100 \
        --results-dir "$dir" "$@" > "$dir/stdout.log" 2>&1; then
        if grep -q "features ml" "$dir/stdout.log"; then
            echo "$name: skipped, the binary was built without --features ml"
            printf '%s\tskipped\t-\t-\t-\t-\t-\t-\t-\n' "$name" >> "$SUMMARY"
            return
        fi
        status=failed
        fail=1
        tail -n 20 "$dir/stdout.log"
    fi
    n_in=-
    if [ -f "$dir/contigs.fasta" ]; then
        # grep -v exits 1 on a file without sequence lines (no contigs), which pipefail would turn into an exit.
        n_in=$({ grep -v '^>' "$dir/contigs.fasta" || true; } | tr -cd 'Nn' | wc -c)
        if [ "$n_in" -ne 0 ]; then
            echo "FAIL: $name: ${n_in} N bases in contigs.fasta"
            fail=1
        fi
    else
        echo "FAIL: $name: no contigs.fasta"
        status=failed
        fail=1
    fi
    csv=""
    [ -d "$dir/training" ] && csv=$(find "$dir/training" -name '*_training.csv' | head -n 1)
    [ -n "$csv" ] && csv_rows=$(($(wc -l < "$csv") - 1))
    [ -f "$dir/decisions.tsv" ] && log_rows=$(($(wc -l < "$dir/decisions.tsv") - 1))
    grep -E '^(Branch resolver|Oracle|Decision log|Cut inside repeat):' "$dir/stdout.log" || true
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$status" \
        "$(stat_of Count "$dir/stdout.log")" "$(stat_of 'Total length' "$dir/stdout.log")" \
        "$(stat_of N50 "$dir/stdout.log")" "$(stat_of Branching "$dir/stdout.log")" \
        "$n_in" "$csv_rows" "$log_rows" >> "$SUMMARY"
}

run cut --resolver cut --gen-train-data --train-data-dir "$OUT/cut/training"
run oracle --resolver oracle --decision-log "$OUT/oracle/decisions.tsv" \
    --gen-train-data --train-data-dir "$OUT/oracle/training"
run maxcov_repeat --resolver maxcov --cut-inside-repeat
run model --resolver model --model "$MODEL" --decision-log "$OUT/model/decisions.tsv"
run model_repeat --resolver model --model "$MODEL" --decision-log "$OUT/model_repeat/decisions.tsv" \
    --cut-inside-repeat

CUT_ROWS=$(awk -F'\t' '$1 == "cut" { print $8 }' "$SUMMARY")
ORACLE_ROWS=$(awk -F'\t' '$1 == "oracle" { print $8 }' "$SUMMARY")
echo "csv_rows: cut=${CUT_ROWS} oracle=${ORACLE_ROWS}"
if [ "$CUT_ROWS" != "$ORACLE_ROWS" ]; then
    echo "WARNING: CSV rows differ between cut and oracle; equality was measured on one genome only, the test goes on"
fi

echo "=== $SUMMARY ==="
column -t -s $'\t' "$SUMMARY" 2>/dev/null || cat "$SUMMARY"
if [ "$fail" -ne 0 ]; then
    echo "SMOKE TEST FAILED"
    exit 1
fi
echo "SMOKE TEST OK"
