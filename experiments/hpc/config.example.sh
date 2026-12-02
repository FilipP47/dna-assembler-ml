#!/bin/bash
# Template for local HPC settings. Copy it next to config.sh as
# config.local.sh (ignored by git) and fill in the values:
#   cp experiments/hpc/config.example.sh experiments/hpc/config.local.sh
# config.sh sources config.local.sh, if present, before its own defaults.
# The same variables can instead be exported in the shell (e.g. ~/.bashrc):
#   export HPC_USER=<login>
#   export HPC_HOST=hpc
# A value exported in the shell takes precedence over this file. The login
# is never stored in the repo.

# Login on the HPC cluster: put it after ":-", e.g. "${HPC_USER:-jkowalski}".
# Required only by scripts that call require_hpc_user; empty means "not set".
HPC_USER="${HPC_USER:-}"

# ssh host (an alias from ~/.ssh/config or a full host name). Empty means
# the default alias "hpc".
HPC_HOST="${HPC_HOST:-}"
