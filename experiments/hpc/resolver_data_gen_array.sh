#!/bin/bash
#SBATCH --job-name=resolver_gen
#SBATCH --output=logs/resolver_gen_%A_%a.out
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=8G
#SBATCH --time=00:40:00
# One genome per array task, see tasks/gen_resolver_data.sh; DATA_VARIANT and --array are given to sbatch:
#   sbatch --export=ALL,DATA_VARIANT=oracle --array=1-200%10 resolver_data_gen_array.sh
#   sbatch --export=ALL,DATA_VARIANT=cut --array=1-100%10 resolver_data_gen_array.sh
# Time limit: earlier group A generation with 10 tasks at once took up to about 12 min per genome,
# oracle about 1.11x that (13.3 min), so 40 min leaves about 3x headroom (see README.md).

set -euo pipefail
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env"
HPC_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
if [ ! -f "$HPC_DIR/config.sh" ]; then
    echo "ERROR: $HPC_DIR/config.sh nie istnieje. Pod SLURM-em ten skrypt jest kopiowany do spool, wiec BASH_SOURCE nie wskazuje repo - uruchom 'sbatch' z katalogu experiments/hpc/ (zob. README.md)." >&2
    exit 1
fi
source "$HPC_DIR/config.sh"

echo "hostname=$(hostname)"
echo "cpu_model=$(awk -F': ' '/^model name/ { print $2; exit }' /proc/cpuinfo)"
echo "git_head=$(git -C "$ROOT" rev-parse HEAD)"
echo "data_variant=${DATA_VARIANT:-}"

bash "$HPC_DIR/tasks/gen_resolver_data.sh"
