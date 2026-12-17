#!/bin/bash
#SBATCH --job-name=dna_build
#SBATCH --output=job-%j.out
#SBATCH --error=job-%j.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:30:00

# Build the release binary that the generation tasks and smoke_test_assembly.sh call; runs under sbatch or directly.
# The toolchain comes from rust-toolchain.toml and must be installed once on the login node, where there is network:
#   rustup toolchain install 1.91.1 --profile minimal --component rustfmt,clippy
#   cd "$ROOT" && cargo fetch --locked
# Under sbatch the build is offline by default (compute nodes have no network), so both steps must be done first.
# OFFLINE=0|1 overrides the default; CARGO_FEATURES (default "ml", the --resolver model) sets the features.
set -euo pipefail
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env"
HPC_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
if [ ! -f "$HPC_DIR/config.sh" ]; then
    echo "ERROR: $HPC_DIR/config.sh nie istnieje. Pod SLURM-em ten skrypt jest kopiowany do spool, wiec BASH_SOURCE nie wskazuje repo - uruchom 'sbatch' z katalogu experiments/hpc/ (zob. README.md)." >&2
    exit 1
fi
source "$HPC_DIR/config.sh"

cd "$ROOT"
if [ -n "${SLURM_JOB_ID:-}" ]; then
    : "${OFFLINE:=1}"
else
    : "${OFFLINE:=0}"
fi
: "${CARGO_FEATURES:=ml}"

CHANNEL=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' rust-toolchain.toml)
if [ "$OFFLINE" = "1" ]; then
    TOOLCHAINS=$(rustup toolchain list)
    if ! grep -q "^${CHANNEL}" <<< "$TOOLCHAINS"; then
        echo "ERROR: toolchain ${CHANNEL} (rust-toolchain.toml) nie jest zainstalowany, a build offline go nie pobierze. Na wezle logowania: rustup toolchain install ${CHANNEL} --profile minimal --component rustfmt,clippy" >&2
        exit 1
    fi
fi

ARGS=(build --release --locked)
[ "$OFFLINE" = "1" ] && ARGS+=(--offline)
[ -n "$CARGO_FEATURES" ] && ARGS+=(--features "$CARGO_FEATURES")
echo "toolchain=$(rustc --version)"
echo "git_head=$(git rev-parse HEAD)"
echo "cargo ${ARGS[*]}"
cargo "${ARGS[@]}"
