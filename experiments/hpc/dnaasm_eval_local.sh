#!/bin/bash
# dnaasm on test genomes of the assembly evaluation, run once on a local machine through Docker, for contig
# quality only: no time or memory is recorded. Not a SLURM script: the nodes of the cpu partition have no
# Singularity.
#
# For every accession (arguments, default the group A farthest test list):
#   1. simulates the reads with the parameters of the HPC reads array (tasks/assembly_eval_lib.sh) and stops
#      unless their md5 equals $EVAL_DIR/reads/<accession>.fasta.md5 copied from the HPC evaluation;
#      reads already present with that md5 are used as they are;
#   2. runs dnaasm from the pinned image with the parameters of the earlier dnaasm comparison;
#   3. removes the reverse-complement copies (dedup_strands.py) and runs QUAST with the options of the arrays.
# Output: $EVAL_DIR/runs/<accession>/dnaasm/main/ in the layout of tasks/assembly_eval.sh (task.tsv,
# dnaasm.log, contigs.fasta, contigs.dedup.fasta, dedup.tsv, quast/<min500|all>/report.tsv), read by
# aggregate_assembly_eval.py --dnaasm-dir $EVAL_DIR. Written as <dir>.tmp and renamed at the end; a finished
# genome is skipped (FORCE=1 redoes it). DRY_RUN=1 prints the commands.
#
# Environment:
#   EVAL_DIR      local directory (default $ROOT/results/assembly_eval_dnaasm)
#   GENOMES_DIR   genome directories with fasta/<accession>.fna (default $ROOT/experiments/hpc/data)
#   BIN           assembler binary built from the commit used on the HPC (default $ROOT/target/release/dna-assembler)
#   QUAST         quast.py of QUAST 5.2.0 (default quast.py on PATH)
#   DNAASM_IMAGE  Docker image (default wkusmirek/dnaasm pinned by its sha256 digest)
#
# Usage: bash dnaasm_eval_local.sh [ACCESSION ...]
set -euo pipefail
HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git -C "$HPC_DIR" rev-parse --show-toplevel)"
: "${EVAL_DIR:=$ROOT/results/assembly_eval_dnaasm}"
: "${GENOMES_DIR:=$HPC_DIR/data}"
: "${QUAST:=$(command -v quast.py || echo quast.py)}"
: "${DNAASM_IMAGE:=wkusmirek/dnaasm@sha256:771f7163b9cd4ec2d55b2d168eadd8114467a1ff0a99ee067f1a297b25795cd0}"
source "$HPC_DIR/tasks/assembly_eval_lib.sh"

if [ "$#" -gt 0 ]; then
    ACCS=("$@")
else
    mapfile -t ACCS < <(grep -v '^[[:space:]]*$' "$HPC_DIR/data/genomes_ecoli/output/test_farthest_10.txt")
fi

# Sum of the record lengths of FASTA $1 (-genome_length of dnaasm).
genome_length() {
    grep -v '^>' "$1" | tr -d '\n\r' | wc -c
}

# Group (a or b) and FASTA of accession $1, tab-separated.
find_genome() {
    local group sub
    for group in a b; do
        case "$group" in
            a) sub=genomes_ecoli ;;
            b) sub=genomes_enterobacteriaceae ;;
        esac
        if [ -s "$GENOMES_DIR/$sub/fasta/$1.fna" ]; then
            printf '%s\t%s\n' "$group" "$GENOMES_DIR/$sub/fasta/$1.fna"
            return
        fi
    done
    die "no FASTA of $1 in $GENOMES_DIR/genomes_*/fasta/ (copy it from the HPC, README.md)"
}

# Reads of accession $1 from FASTA $2 with the md5 of the HPC reads; prints the md5.
local_reads() {
    local acc="$1" fasta="$2" reads="$READS_DIR/$1.fasta" expected actual
    [ -s "$reads.md5" ] || die "missing $reads.md5: copy it from the HPC evaluation (README.md)"
    expected=$(cut -d' ' -f1 "$reads.md5")
    if [ -s "$reads" ] && [ "$(md5_of "$reads")" = "$expected" ]; then
        echo "$expected"
        return
    fi
    simulate_cmd "$fasta" "$reads.tmp"
    "${SIM_CMD[@]}" > "$READS_DIR/$acc.simulate.log" 2>&1 || die "simulate failed, see $READS_DIR/$acc.simulate.log"
    actual=$(md5_of "$reads.tmp")
    if [ "$actual" != "$expected" ]; then
        rm -f "$reads.tmp"
        die "reads of $acc simulated here have md5 $actual, the HPC reads $expected: the binary or the FASTA" \
            "differs from the HPC run. Build the binary from the commit of the HPC run or copy the reads" \
            "from the HPC (README.md)"
    fi
    mv "$reads.tmp" "$reads"
    echo "$actual"
}

# Fill ASM_CMD with dnaasm on the reads of accession $1 into directory $2 for FASTA $3.
dnaasm_cmd() {
    ASM_CMD=(docker run --rm --user "$(id -u):$(id -g)" -v "$READS_DIR:/reads:ro" -v "$2:/out" -w /out
        "$DNAASM_IMAGE" sh -c 'mkdir -p /tmp/dnaasm && exec "$@"' sh
        dnaasm -assembly -k "$K" -genome_length "$(genome_length "$3")" -correct 1 -paired_reads_algorithm 0
        -i1_1 "/reads/$1.fasta" -output_file_name /out/contigs.fasta)
}

run_genome() {
    local acc="$1" genome group fasta dir work meta reads_md5 rc=0 v name
    genome=$(find_genome "$acc")
    group="${genome%%$'\t'*}"
    fasta="${genome#*$'\t'}"
    dir="$EVAL_DIR/runs/$acc/dnaasm/main"
    work="$dir.tmp"
    dnaasm_cmd "$acc" "$work" "$fasta"
    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "# accession=$acc group=$group dir=$dir"
        simulate_cmd "$fasta" "$READS_DIR/$acc.fasta.tmp"
        echo "${SIM_CMD[*]}"
        printf '%q ' "${ASM_CMD[@]}"
        echo
        echo "python3 -I $HPC_DIR/dedup_strands.py $work/contigs.fasta $work/contigs.dedup.fasta --stats $work/dedup.tsv"
        for v in "${QUAST_VARIANTS[@]}"; do
            quast_cmd "$v" "$work/contigs.dedup.fasta" "$fasta" "$work/quast" dnaasm
            echo "${QUAST_CMD[*]}"
        done
        return
    fi
    if [ "${FORCE:-0}" != "1" ] && grep -qx $'status\tok' "$dir/task.tsv" 2>/dev/null; then
        echo "$acc: $dir is complete, skipped (FORCE=1 redoes it)"
        return
    fi

    echo "[$(date +%T)] $acc: reads"
    mkdir -p "$READS_DIR"
    reads_md5=$(local_reads "$acc" "$fasta")
    rm -rf "$work"
    mkdir -p "$work"
    meta="$work/task.tsv"
    {
        printf 'task_file\tdnaasm_local\n'
        host_info | sed 's/=/\t/'
        printf 'accession\t%s\ngroup\t%s\nconfig\tdnaasm\nmodel_run\t-\nrun_kind\tmain\n' "$acc" "$group"
        printf 'fasta_md5\t%s\n' "$(md5_of "$fasta")"
        printf 'binary_md5\t%s\n' "$(md5_of "$BIN")"
        printf 'reads_md5\t%s\n' "$reads_md5"
        printf 'dnaasm_image\t%s\n' "$DNAASM_IMAGE"
        printf 'command\t%s\n' "${ASM_CMD[*]}"
    } > "$meta"

    echo "[$(date +%T)] $acc: dnaasm"
    "${ASM_CMD[@]}" > "$work/dnaasm.log" 2>&1 || rc=$?
    printf 'dnaasm_image_id\t%s\n' "$(docker image inspect -f '{{.Id}}' "$DNAASM_IMAGE")" >> "$meta"
    printf 'exit_code\t%s\n' "$rc" >> "$meta"
    if [ "$rc" -ne 0 ] || [ ! -s "$work/contigs.fasta" ]; then
        tail -n 20 "$work/dnaasm.log"
        printf 'status\tfailed\n' >> "$meta"
        die "dnaasm failed (exit $rc), output in $work"
    fi
    printf 'contigs_md5\t%s\n' "$(md5_of "$work/contigs.fasta")" >> "$meta"
    python3 -I "$HPC_DIR/dedup_strands.py" "$work/contigs.fasta" "$work/contigs.dedup.fasta" \
        --stats "$work/dedup.tsv"
    printf 'dedup_md5\t%s\n' "$(md5_of "$work/contigs.dedup.fasta")" >> "$meta"

    echo "[$(date +%T)] $acc: QUAST"
    printf 'quast_version\t%s\n' "$("$QUAST" --version 2>&1 | tail -n 1)" >> "$meta"
    mkdir -p "$work/quast"
    for v in "${QUAST_VARIANTS[@]}"; do
        name="${v%%:*}"
        quast_cmd "$v" "$work/contigs.dedup.fasta" "$fasta" "$work/quast" dnaasm
        if ! "${QUAST_CMD[@]}" > "$work/quast/$name.log" 2>&1; then
            tail -n 20 "$work/quast/$name.log"
            printf 'status\tfailed\n' >> "$meta"
            die "QUAST $name failed, output in $work"
        fi
    done
    printf 'status\tok\n' >> "$meta"
    rm -rf "$dir"
    mv "$work" "$dir"
    echo "[$(date +%T)] $acc: done, $dir"
}

if [ "${DRY_RUN:-0}" != "1" ]; then
    [ -x "$BIN" ] || die "missing assembler $BIN (cargo build --release --locked --features ml at the commit of the HPC run)"
    command -v docker > /dev/null || die "no docker command"
    command -v "$QUAST" > /dev/null || die "missing QUAST '$QUAST' (set QUAST to quast.py of QUAST 5.2.0)"
fi
for acc in "${ACCS[@]}"; do
    run_genome "$acc"
done
