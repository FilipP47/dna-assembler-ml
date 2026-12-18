#!/bin/bash
#SBATCH --job-name=assembly_timing
#SBATCH --output=logs/assembly_timing_%j.out
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
# Assembly times for the report: one group A farthest genome, REPS (default 3) repetitions of cut, maxcov,
# maxcov with --cut-inside-repeat, oracle, model of MODEL_RUN (default a_farthest_oracle_s42) without and with
# --cut-inside-repeat, one after another on a node reserved for this job alone (--exclusive).
# The array tasks of assembly_eval_array.sh share nodes, so their times are not measurements for the report.
# Reads and the model come from the evaluation (checked by md5) and are copied to node-local disk first.
# Writes $EVAL_DIR/timing/<job>/: timing.tsv (one row per run), node.tsv (node, CPU model, cores) and
# rep<N>_<config>.time.txt and .stdout.log of every run. ACC selects the genome (default GCF_002587005.1);
# DRY_RUN=1 prints the commands. Resources and the time limit are justified in README.md.

set -euo pipefail
HPC_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
if [ ! -f "$HPC_DIR/config.sh" ]; then
    echo "ERROR: $HPC_DIR/config.sh nie istnieje - uruchom sbatch z katalogu experiments/hpc/." >&2
    exit 1
fi
ROOT="$(git -C "$HPC_DIR" rev-parse --show-toplevel)"
export ROOT
source "$HPC_DIR/config.sh"
source "$HPC_DIR/tasks/assembly_eval_lib.sh"

: "${ACC:=GCF_002587005.1}"
: "${MODEL_RUN:=a_farthest_oracle_s42}"
: "${REPS:=3}"
CONFIGS=(cut maxcov maxcov_repeat oracle model model_repeat)
JOB="${SLURM_JOB_ID:-local}"
OUT="$EVAL_DIR/timing/$JOB"
LOCAL="${LOCAL_DIR:-${TMPDIR:-/tmp}}/assembly_timing_$JOB"

FASTA=$(genome_fasta "$ACC")
[ -n "$FASTA" ] || die "$ACC is not in $EVAL_DIR/genomes.tsv (run assembly_eval_tasks.py first)"
[[ ",$(tsv_lookup "$EVAL_DIR/genomes.tsv" splits "$ACC")," == *,group_a/farthest,* ]] \
    || die "$ACC is not a group A farthest test genome"

# Seconds from the "Elapsed (wall clock)" value of time -v: h:mm:ss or m:ss.ss.
time_field() {
    awk -F': ' -v key="$1" '
        index($0, key) {
            v = $NF
            if (key ~ /Elapsed/) {
                n = split(v, p, ":"); s = 0
                for (i = 1; i <= n; i++) s = s * 60 + p[i]
                v = s
            }
            print v; exit
        }' "$2"
}

run_one() {
    local rep="$1" config="$2" dir="$LOCAL/run/$2" rc=0
    rm -rf "$dir"
    mkdir -p "$dir"
    assembler_cmd "$config" "$LOCAL/$ACC.fasta" "$dir" "$LOCAL/$ACC.fna" "$LOCAL/$MODEL_RUN.onnx" ""
    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "$TIME_BIN -v -o $OUT/rep${rep}_$config.time.txt ${ASM_CMD[*]}"
        return
    fi
    echo "[$(date +%T)] rep $rep: $config"
    "$TIME_BIN" -v -o "$OUT/rep${rep}_$config.time.txt" "${ASM_CMD[@]}" > "$OUT/rep${rep}_$config.stdout.log" 2>&1 || rc=$?
    local t="$OUT/rep${rep}_$config.time.txt" md5=-
    [ -f "$dir/contigs.fasta" ] && md5=$(md5_of "$dir/contigs.fasta")
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$rep" "$config" "$(time_field 'Elapsed (wall clock)' "$t")" \
        "$(time_field 'User time' "$t")" "$(time_field 'System time' "$t")" \
        "$(time_field 'Maximum resident set size' "$t")" "$rc" "$md5" >> "$OUT/timing.tsv"
    rm -rf "$dir"
}

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "# accession=$ACC model_run=$MODEL_RUN reps=$REPS out=$OUT local=$LOCAL"
    for rep in $(seq 1 "$REPS"); do
        for config in "${CONFIGS[@]}"; do run_one "$rep" "$config"; done
    done
    exit 0
fi

check_tools
mkdir -p "$OUT" "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT
READS_MD5=$(checked_reads_md5 "$ACC")
ONNX_MD5=$(checked_onnx_md5 "$MODEL_RUN")
cp "$READS_DIR/$ACC.fasta" "$FASTA" "$LOCAL/"
[ "$(basename "$FASTA")" = "$ACC.fna" ] || mv "$LOCAL/$(basename "$FASTA")" "$LOCAL/$ACC.fna"
cp "$ONNX_DIR/$MODEL_RUN.onnx" "$LOCAL/"
[ "$(md5_of "$LOCAL/$ACC.fasta")" = "$READS_MD5" ] || die "md5 of the local copy of the reads differs"
[ "$(md5_of "$LOCAL/$MODEL_RUN.onnx")" = "$ONNX_MD5" ] || die "md5 of the local copy of the model differs"

{
    host_info | sed 's/=/\t/'
    printf 'slurm_job\t%s\n' "$JOB"
    printf 'slurm_cpus_on_node\t%s\n' "${SLURM_CPUS_ON_NODE:-}"
    printf 'oversubscribe\t%s\n' "$(scontrol show job "$JOB" 2>/dev/null | grep -o 'OverSubscribe=[A-Z]*' | cut -d= -f2)"
    printf 'other_jobs_on_node\t%s\n' "$(squeue -h -w "$(hostname)" 2>/dev/null | grep -vc "^ *$JOB " || true)"
    lscpu | awk -F': *' '
        $1 == "CPU(s)" { print "cpus\t" $2 }
        $1 == "Socket(s)" { print "sockets\t" $2 }
        $1 == "Core(s) per socket" { print "cores_per_socket\t" $2 }
        $1 == "Thread(s) per core" { print "threads_per_core\t" $2 }
        $1 == "CPU max MHz" { print "cpu_max_mhz\t" $2 }'
    printf 'mem_total_kb\t%s\n' "$(awk '/^MemTotal/ { print $2 }' /proc/meminfo)"
    printf 'local_dir\t%s\n' "$LOCAL"
    printf 'accession\t%s\n' "$ACC"
    printf 'reads_md5\t%s\n' "$READS_MD5"
    printf 'model_run\t%s\n' "$MODEL_RUN"
    printf 'onnx_md5\t%s\n' "$ONNX_MD5"
    printf 'binary_md5\t%s\n' "$(md5_of "$BIN")"
} > "$OUT/node.tsv"
cat "$OUT/node.tsv"

printf 'rep\tconfig\twall_s\tuser_s\tsys_s\tmax_rss_kb\texit_code\tcontigs_md5\n' > "$OUT/timing.tsv"
for rep in $(seq 1 "$REPS"); do
    for config in "${CONFIGS[@]}"; do run_one "$rep" "$config"; done
done
column -t -s $'\t' "$OUT/timing.tsv" 2>/dev/null || cat "$OUT/timing.tsv"
