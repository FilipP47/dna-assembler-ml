#!/bin/bash
# Template of local HPC settings: copy to config.local.sh (ignored by git), which config.sh sources first.
# Values exported in the shell take precedence; the login is never stored in the repo.

# HPC login, e.g. "${HPC_USER:-jkowalski}"; needed only by require_hpc_user, empty means not set.
HPC_USER="${HPC_USER:-}"

# ssh host (alias from ~/.ssh/config or host name); empty means the alias "hpc".
HPC_HOST="${HPC_HOST:-}"
