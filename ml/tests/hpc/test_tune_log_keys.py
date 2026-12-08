"""Contract between the tune_*.out log writers and verify_tuning.py.

tune_array.sh and tasks/tune.sh print ``key=value`` lines into the SLURM log;
verify_tuning.py reads some of them back. The test parses the script texts and
the reader's source, so a renamed key fails here instead of on the cluster.
"""

from __future__ import annotations

import re
from pathlib import Path

HPC = Path(__file__).resolve().parents[3] / "experiments" / "hpc"

# Keys verify_tuning.read_env_logs accepts (its regex is ``[a-z_]+=``).
KEY = r"[a-z_]+"


def written_keys() -> set[str]:
    """Keys printed by tune_array.sh (shell echo and inline Python) and tune.sh."""
    keys: set[str] = set()
    for script in (HPC / "tune_array.sh", HPC / "tasks" / "tune.sh"):
        text = script.read_text()
        keys |= set(re.findall(rf'^\s*echo "({KEY})=', text, re.MULTILINE))
        keys |= set(re.findall(rf'^\s*print\(f"({KEY})=', text, re.MULTILINE))
    return keys


def read_keys() -> set[str]:
    """Keys verify_tuning.py takes from a parsed log entry."""
    src = (HPC / "verify_tuning.py").read_text()
    reader = src.split("def read_env_logs", 1)[1].split("\ndef ", 1)[0]
    keys = set(re.findall(r'run_env\.get\("([a-z_]+)"', src))
    keys |= set(re.findall(r'values\["([a-z_]+)"\]', reader))
    return keys


def test_reader_keys_are_found() -> None:
    """The parser of verify_tuning.py still yields the keys this test expects."""
    assert {"run_name", "hostname", "gpu"} <= read_keys()


def test_tune_array_log_has_every_key_verify_reads() -> None:
    """Every key verify_tuning.py reads from tune_*.out is written to the log."""
    written = written_keys()
    assert {
        "hostname",
        "gpu",
        "git_head",
        "git_status_lines",
        "tune_set",
        "smoke",
    } <= written
    assert {
        "torch",
        "torch_cuda",
        "cuda_device",
        "cuda_capability",
        "run_name",
    } <= written
    missing = read_keys() - written
    assert not missing, (
        f"verify_tuning.py reads keys no script writes: {sorted(missing)}"
    )
