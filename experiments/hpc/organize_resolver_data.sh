#!/bin/bash
# Symlink the CSVs of tasks/gen_resolver_data.sh into split directories; run on the login node after generation.
# oracle: data/training/oracle/group_{a,b}/{farthest,random}_{train,test}/; cut: data/training/cut/group_a/farthest_{train,test}/.
# Usage: ./organize_resolver_data.sh [oracle|cut]... (default: both); exit 1, with the list, when a pool CSV is missing or empty.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$ROOT"

VARIANTS=("$@")
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(oracle cut)

pool_of() {
    case "$1" in
        a) echo experiments/hpc/data/genomes_ecoli/full_pool_100.txt ;;
        b) echo experiments/hpc/data/genomes_enterobacteriaceae/full_pool_100.txt ;;
    esac
}

absent=()
for variant in "${VARIANTS[@]}"; do
    case "$variant" in
        oracle) POOL_GROUPS=(a b) ;;
        cut)    POOL_GROUPS=(a) ;;
        *) echo "organize_resolver_data.sh: unknown variant '$variant' (oracle or cut)" >&2; exit 1 ;;
    esac
    for grp in "${POOL_GROUPS[@]}"; do
        while read -r acc; do
            [ -z "$acc" ] && continue
            csv="data/training/${variant}/${acc}_training.csv"
            [ -s "$csv" ] || absent+=("$csv")
        done < "$(pool_of "$grp")"
    done
done
if [ ${#absent[@]} -gt 0 ]; then
    echo "FAIL: ${#absent[@]} CSV(s) missing or empty; rerun their generation tasks:" >&2
    printf '  %s\n' "${absent[@]}" >&2
    exit 1
fi

link_list() {
    local list="$1" dir="$2" acc
    mkdir -p "$dir"
    while read -r acc; do
        [ -z "$acc" ] && continue
        ln -sf "../../${acc}_training.csv" "${dir}/${acc}_training.csv"
    done < "$list"
}

for variant in "${VARIANTS[@]}"; do
    case "$variant" in
        oracle) PAIRS=("a farthest" "a random" "b farthest" "b random") ;;
        cut)    PAIRS=("a farthest") ;;
    esac
    csv_dir="data/training/${variant}"
    for pair in "${PAIRS[@]}"; do
        read -r grp split <<< "$pair"
        base=experiments/hpc/data/genomes_ecoli/output
        [ "$grp" = "b" ] && base=experiments/hpc/data/genomes_enterobacteriaceae/output
        out="${csv_dir}/group_${grp}"
        link_list "${base}/train_90_for_${split}_split.txt" "${out}/${split}_train"
        link_list "${base}/test_${split}_10.txt" "${out}/${split}_test"
        echo "${variant} group_${grp}/${split}: train=$(find "${out}/${split}_train" -name '*.csv' | wc -l), test=$(find "${out}/${split}_test" -name '*.csv' | wc -l)"
    done
done
