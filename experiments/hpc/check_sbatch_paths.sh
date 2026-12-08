#!/bin/bash
# Static lint: in a #SBATCH script, `dirname "${BASH_SOURCE` must share its line with SLURM_SUBMIT_DIR.
# Under sbatch the script runs from a spool copy, so BASH_SOURCE alone does not reach the repo.
# Usage: ./check_sbatch_paths.sh (exit 1 and the offending lines on failure).
set -euo pipefail

HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fail=0

while IFS= read -r -d '' f; do
    grep -q "^#SBATCH" "$f" || continue
    while IFS=: read -r lineno line; do
        if [[ "$line" == *'dirname "${BASH_SOURCE'* ]] && [[ "$line" != *'SLURM_SUBMIT_DIR'* ]]; then
            echo "${f#"$HPC_DIR"/}:${lineno}: unguarded \`dirname \"\${BASH_SOURCE...}\"\` in an sbatch script - breaks under SLURM (script is copied to spool, see job 91700). Add a \$SLURM_SUBMIT_DIR fallback." >&2
            fail=1
        fi
    done < <(grep -n "" "$f")
done < <(find "$HPC_DIR" -name "*.sh" -print0)

if [ "$fail" -eq 1 ]; then
    echo "FAIL: unguarded BASH_SOURCE-based path lookup found in sbatch script(s) above." >&2
    exit 1
fi
echo "OK: no unguarded dirname/BASH_SOURCE pattern in any #SBATCH script under $HPC_DIR"
