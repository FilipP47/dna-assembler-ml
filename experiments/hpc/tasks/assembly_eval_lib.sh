#!/bin/bash
# Shared parameters and commands of the assembly evaluation (tasks/assembly_eval*.sh, assembly_timing.sh,
# dnaasm_eval_local.sh); the SLURM scripts source config.sh first. Needs ROOT. Paths can be overridden from the
# environment:
#   EVAL_DIR          evaluation directory (default $ROOT/results/assembly_eval)
#   RESOLVER_RESULTS  training runs of resolver_data_runs.tsv (default $ROOT/results/resolver_data)
#   ONNX_DIR          exported models <run_name>.onnx and <run_name>.md5 (default $RESOLVER_RESULTS/onnx)
#   BIN               assembler binary (default $ROOT/target/release/dna-assembler)
#   QUAST             quast.py of QUAST 5.2.0 (default $SCRATCH/venv-quast/bin/quast.py)
#   TIME_BIN          GNU time (default /usr/bin/time)

K=21
COVERAGE=100
READ_SEED=42
QUAST_VARIANTS=("min500:500" "all:$K")

: "${EVAL_DIR:=$ROOT/results/assembly_eval}"
: "${RESOLVER_RESULTS:=$ROOT/results/resolver_data}"
: "${ONNX_DIR:=$RESOLVER_RESULTS/onnx}"
: "${BIN:=$ROOT/target/release/dna-assembler}"
: "${QUAST:=${SCRATCH:-/nonexistent}/venv-quast/bin/quast.py}"
: "${TIME_BIN:=/usr/bin/time}"
READS_DIR="$EVAL_DIR/reads"
RUNS_TSV="$ROOT/experiments/hpc/resolver_data_runs.tsv"

die() {
    echo "ERROR: $*" >&2
    exit 1
}

host_info() {
    echo "hostname=$(hostname)"
    echo "cpu_model=$(awk -F': ' '/^model name/ { print $2; exit }' /proc/cpuinfo)"
    echo "n_cpus=$(nproc)"
    echo "git_head=$(git -C "$ROOT" rev-parse HEAD)"
    echo "git_status_lines=$(git -C "$ROOT" status --porcelain | wc -l)"
}

md5_of() {
    md5sum "$1" | cut -d' ' -f1
}

# Data row $2 (1-based, header skipped) of TSV $1, empty past the end.
tsv_row() {
    awk -F'\t' -v n="$(($2 + 1))" 'NR == n' "$1"
}

# Value of column $2 (by header name) in TSV $1 for the row whose first column is $3.
tsv_lookup() {
    awk -F'\t' -v col="$2" -v key="$3" '
        NR == 1 { for (i = 1; i <= NF; i++) if ($i == col) c = i; next }
        $1 == key { print $c; exit }' "$1"
}

genome_fasta() {
    tsv_lookup "$EVAL_DIR/genomes.tsv" fasta "$1"
}

# Reads of accession $1, checked against the md5 the reads task wrote; prints the md5.
checked_reads_md5() {
    local reads="$READS_DIR/$1.fasta" expected actual
    [ -s "$reads" ] || die "missing reads $reads (run the reads array first)"
    expected=$(cut -d' ' -f1 "$reads.md5")
    actual=$(md5_of "$reads")
    [ "$actual" = "$expected" ] || die "md5 of $reads is $actual, $reads.md5 says $expected"
    echo "$actual"
}

# ONNX of training run $1, checked against $ONNX_DIR/<run>.md5; prints the md5.
checked_onnx_md5() {
    local onnx="$ONNX_DIR/$1.onnx" expected actual
    [ -s "$onnx" ] || die "missing model $onnx (run onnx_export_array.sh first)"
    expected=$(awk '$2 ~ /\.onnx$/ { print $1 }' "$ONNX_DIR/$1.md5")
    actual=$(md5_of "$onnx")
    [ "$actual" = "$expected" ] || die "md5 of $onnx is $actual, $ONNX_DIR/$1.md5 says $expected"
    echo "$actual"
}

# Fill ASM_CMD with the assembler call of configuration $1 on reads $2 into directory $3.
# $4: reference FASTA, $5: ONNX (model configurations), $6: decision log path or empty.
assembler_cmd() {
    local config="$1" reads="$2" dir="$3" fasta="$4" onnx="$5" log="$6"
    ASM_CMD=("$BIN" assemble --input "$reads" --kmer-length "$K" --results-dir "$dir")
    case "$config" in
        cut)           ASM_CMD+=(--resolver cut) ;;
        maxcov)        ASM_CMD+=(--resolver maxcov) ;;
        maxcov_repeat) ASM_CMD+=(--resolver maxcov --cut-inside-repeat) ;;
        oracle)        ASM_CMD+=(--resolver oracle) ;;
        model)         ASM_CMD+=(--resolver model --model "$onnx") ;;
        model_repeat)  ASM_CMD+=(--resolver model --model "$onnx" --cut-inside-repeat) ;;
        *) die "unknown assembler configuration '$config'" ;;
    esac
    if [ "$config" = oracle ] || [ -n "$log" ]; then
        ASM_CMD+=(--reference "$fasta")
    fi
    [ -n "$log" ] && ASM_CMD+=(--decision-log "$log")
    return 0
}

# Fill SIM_CMD with the simulation of the shared reads of FASTA $1 into file $2.
simulate_cmd() {
    SIM_CMD=("$BIN" simulate --reference "$1" --output "$2" --coverage "$COVERAGE" --seed "$READ_SEED")
}

# Fill QUAST_CMD with QUAST of contigs $2 against FASTA $3 into $4/<name>, labelled $5, for variant $1
# (an entry of QUAST_VARIANTS, name:min_contig); the options of experiments/eval_contigs.py.
quast_cmd() {
    local name="${1%%:*}" min="${1#*:}"
    QUAST_CMD=("$QUAST" "$2" -r "$3" -o "$4/$name" --min-contig "$min" --threads 1 --labels "$5")
}

check_tools() {
    [ -x "$BIN" ] || die "missing assembler $BIN (run build.sh)"
    [ -x "$TIME_BIN" ] || die "missing GNU time $TIME_BIN (set TIME_BIN)"
}
