#!/bin/bash
# Shared settings of experiments/hpc/, sourced by *_array.sh, run_local.sh and the login-node scripts.
# Any value can be exported before sourcing, e.g. ROOT=/scratch/$HPC_USER/dna-assembler CORES=16.
set -euo pipefail

# config.local.sh (config.example.sh) is sourced first, so the defaults below only fill gaps.
_CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$_CONFIG_DIR/config.local.sh" ]; then
    # shellcheck source=/dev/null
    source "$_CONFIG_DIR/config.local.sh"
fi
unset _CONFIG_DIR

# HPC_USER comes from the environment or config.local.sh; require_hpc_user stops when it is empty.
: "${HPC_USER:=}"
: "${HPC_HOST:=hpc}"

require_hpc_user() {
    if [ -z "$HPC_USER" ]; then
        echo "BLAD: zmienna HPC_USER nie jest ustawiona. Ustaw ja (export HPC_USER=<login>) albo skopiuj experiments/hpc/config.example.sh do config.local.sh i uzupelnij (zob. experiments/hpc/README.md, sekcja \"Konfiguracja HPC\")." >&2
        exit 1
    fi
}

# Repo root from this file's location; on the cluster ROOT may point at a checkout on scratch.
: "${ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

# cpu or cuda: --device of ml/main.py and the uv group; GPU SLURM scripts set cuda before sourcing.
: "${DEVICE:=cpu}"

# Seeds of the 3-seed repeat-variant runs.
SEEDS=(42 123 7)

# Parallelism of run_local.sh (xargs -P); SLURM arrays use --cpus-per-task instead.
: "${CORES:=$(nproc 2>/dev/null || echo 4)}"

# uv groups for $DEVICE (cpu and cu128 conflict); a plain string so it word-splits in any bash.
if [ "$DEVICE" = "cuda" ]; then
    UV_SYNC_EXTRA_ARGS="--no-group cpu --group cu128"
else
    UV_SYNC_EXTRA_ARGS=""  # "cpu" is already in [tool.uv] default-groups
fi

# mash: $HOME/bin/mash on the cluster, on PATH in the Docker image; MASH_BIN overrides.
if [ -x "$HOME/bin/mash" ]; then
    : "${MASH_BIN:=$HOME/bin/mash}"
else
    : "${MASH_BIN:=mash}"
fi

# Data roots (relative to $ROOT).
DATA_DIR="$ROOT/data"
TRAIN_DATA_DIR="$ROOT/data/training"
RESULTS_DIR="$ROOT/results"
HPC_DIR="$ROOT/experiments/hpc"

export HPC_USER HPC_HOST ROOT DEVICE CORES MASH_BIN DATA_DIR TRAIN_DATA_DIR RESULTS_DIR HPC_DIR UV_SYNC_EXTRA_ARGS
