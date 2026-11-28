#!/usr/bin/env python3
"""Aggregate a tuning sweep: weighted zero-shot accuracy per config over seeds.

Usage: python3 aggregate_tuning.py [root] [base_cfg]

``root`` (default ``../../results/tuning``) holds one ``<cfg>_s<seed>``
directory per run with ``eval/*.json``; ``base_cfg`` (default ``base``) is
the reference configuration. The accuracy of a run is the junction accuracy
weighted by ``n_junctions`` over its test CSVs. Configurations with fewer
seeds than others are expected (conditional runs) and shown with their own
``n``. Stdlib only.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PAIRED_SEED = 42
EXPECTED_EVAL_FILES = 10


def run_accuracy(run_dir: Path) -> tuple[float, int] | None:
    """Return (weighted accuracy in %, number of eval JSON files) of one run.

    Args:
        run_dir: A ``<cfg>_s<seed>`` directory.

    Returns:
        ``None`` when the run has no evaluated junctions yet.
    """
    files = sorted((run_dir / "eval").glob("*.json"))
    num = den = 0.0
    for f in files:
        j = json.loads(f.read_text())
        try:
            acc, n = float(j["junction_accuracy"]), int(j["n_junctions"])
        except KeyError:
            sys.exit(f"{f}: unexpected keys {sorted(j)}")
        if acc <= 1.0:
            acc *= 100
        num += acc * n
        den += n
    if den == 0:
        return None
    return num / den, len(files)


def collect(root: Path) -> dict[str, dict[int, tuple[float, int]]]:
    """Collect ``config -> seed -> (accuracy %, n eval files)`` under ``root``.

    Args:
        root: Sweep results directory.

    Returns:
        Nested dict; runs without results are left out.
    """
    runs: dict[str, dict[int, tuple[float, int]]] = defaultdict(dict)
    for d in sorted(root.glob("*_s*")):
        m = re.fullmatch(r"(.+)_s(\d+)", d.name)
        if not m or not d.is_dir():
            continue
        res = run_accuracy(d)
        if res is not None:
            runs[m.group(1)][int(m.group(2))] = res
    return dict(runs)


def table(runs: dict[str, dict[int, tuple[float, int]]], base: str) -> list[str]:
    """Format the summary table, best mean first.

    Columns: config, number of seeds, mean, std (``-`` for one seed), mean
    minus the base mean, and the difference to the base on seed 42 (``-``
    when either lacks seed 42).

    Args:
        runs: Output of :func:`collect`.
        base: Name of the reference configuration.

    Returns:
        Table lines.
    """
    base_runs = runs.get(base, {})
    base_mean = statistics.mean(v[0] for v in base_runs.values()) if base_runs else None
    base_paired = base_runs.get(PAIRED_SEED)
    rows = []
    for cfg, by_seed in runs.items():
        accs = [v[0] for v in by_seed.values()]
        mean = statistics.mean(accs)
        std = f"{statistics.stdev(accs):.2f}" if len(accs) > 1 else "-"
        d_mean = f"{mean - base_mean:+.2f}" if base_mean is not None else "-"
        paired = by_seed.get(PAIRED_SEED)
        d_paired = (
            f"{paired[0] - base_paired[0]:+.2f}"
            if paired is not None and base_paired is not None
            else "-"
        )
        incomplete = any(v[1] != EXPECTED_EVAL_FILES for v in by_seed.values())
        rows.append((mean, cfg, len(accs), std, d_mean, d_paired, incomplete))
    rows.sort(key=lambda r: (-r[0], r[1]))
    d_mean_h = f"d_vs_{base}"
    d_paired_h = f"d_vs_{base}_s{PAIRED_SEED}"
    lines = [
        f"{'config':22s} {'n':>3s} {'mean%':>7s} {'std':>5s} {d_mean_h:>12s} {d_paired_h:>16s}"
    ]
    for mean, cfg, n, std, d_mean, d_paired, inc in rows:
        flag = "  (INCOMPLETE EVAL)" if inc else ""
        lines.append(
            f"{cfg:22s} {n:3d} {mean:7.2f} {std:>5s} {d_mean:>12s} {d_paired:>16s}{flag}"
        )
    return lines


def main() -> None:
    """Print the summary table for ``sys.argv[1:]``."""
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "../../results/tuning")
    base = sys.argv[2] if len(sys.argv) > 2 else "base"
    runs = collect(root)
    if not runs:
        sys.exit(f"no results under {root}")
    if base not in runs:
        print(f"note: base config {base!r} has no results; deltas are '-'")
    print("\n".join(table(runs, base)))
    print(
        "\nWeighted by n_junctions over the test CSVs. n = seeds with results; "
        f"d_vs_{base}_s{PAIRED_SEED} compares both on seed {PAIRED_SEED}. "
        "Differences below ~2 pp with 1 seed are noise."
    )


if __name__ == "__main__":
    main()
