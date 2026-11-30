#!/usr/bin/env python3
"""Aggregate a tuning sweep: weighted zero-shot accuracy per config over seeds.

Usage:
    python3 aggregate_tuning.py [root] [base_cfg]
    python3 aggregate_tuning.py <root> --set <set> --base-of <suffix>
        [--data-root <dir>]

``root`` (default ``../../results/tuning``) holds one ``<cfg>_s<seed>``
directory per run with ``eval/*.json``; ``base_cfg`` (default ``base``) is
the reference configuration. The accuracy of a run is the junction accuracy
weighted by ``n_junctions`` over its test CSVs. Configurations with fewer
seeds than others are expected (conditional runs) and shown with their own
``n``.

With ``--set`` the rows of that set in tuning_sets.tsv are grouped by
``test_data``. In each group the reference is the row whose name ends with
``_<suffix>`` (e.g. ``ctrl``), and every row also shows the max-coverage
baseline of its test set. The baseline is computed per test CSV with
``evaluate_file`` from baseline_max_coverage.py (the script behind the
baseline column of docs/reports/transfer-a-b.md), on the test directory under
``--data-root``. When that directory is not available it falls back to the
``baseline_correct`` column of the runs' ``*_predictions.csv`` (junctions with
a non-empty ``correct``, i.e. the population of the model's ``n_junctions``).
Stdlib only.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

HPC_DIR = Path(__file__).resolve().parent
if str(HPC_DIR) not in sys.path:
    sys.path.insert(0, str(HPC_DIR))

from baseline_max_coverage import evaluate_file
from verify_tuning import DATA_ROOT, TuningConfig, read_tuning_sets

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


@dataclass
class MaxCov:
    """Max-coverage baseline of one test set.

    Attributes:
        source: ``"csv"`` (test CSVs) or ``"predictions"`` (*_predictions.csv).
        per_file: ``(organism, correct, usable)`` per test CSV.
    """

    source: str
    per_file: list[tuple[str, int, int]]

    @property
    def n(self) -> int:
        """Total usable junctions."""
        return sum(u for _, _, u in self.per_file)

    @property
    def weighted(self) -> float:
        """Accuracy in % pooled over all junctions (as the model's mean%)."""
        return 100 * sum(c for _, c, _ in self.per_file) / self.n

    @property
    def organism_mean(self) -> float:
        """Mean of the per-organism accuracies in % (the report's table)."""
        return 100 * statistics.mean(c / u for _, c, u in self.per_file)


def maxcov_from_csvs(test_dir: Path) -> MaxCov | None:
    """Compute the baseline from the test CSVs with baseline_max_coverage.py.

    Args:
        test_dir: Directory with the ``*_training.csv`` test files.

    Returns:
        ``None`` when the directory has no CSV with usable junctions.
    """
    per_file = []
    for f in sorted(test_dir.glob("*.csv")):
        r = evaluate_file(f)
        if r["usable"]:
            per_file.append(
                (f.stem.replace("_training", ""), r["correct"], r["usable"])
            )
    return MaxCov("csv", per_file) if per_file else None


def maxcov_from_predictions(run_dirs: list[Path]) -> MaxCov | None:
    """Read the baseline from the first run with complete ``*_predictions.csv``.

    Counts ``baseline_correct`` over junctions with a non-empty ``correct``
    (the junctions behind the model's ``n_junctions``).

    Args:
        run_dirs: Run directories, preferred first.

    Returns:
        ``None`` when no run has prediction files with both columns.
    """
    for run_dir in run_dirs:
        files = sorted((run_dir / "eval").glob("*_predictions.csv"))
        per_file = []
        for f in files:
            with f.open(newline="") as fh:
                reader = csv.DictReader(fh)
                if not {"correct", "baseline_correct"} <= set(reader.fieldnames or []):
                    break
                ok = n = 0
                for row in reader:
                    if row["correct"].strip() and row["baseline_correct"].strip():
                        ok += int(float(row["baseline_correct"]))
                        n += 1
            if n:
                per_file.append((f.name.removesuffix("_predictions.csv"), ok, n))
        else:
            if per_file:
                return MaxCov("predictions", per_file)
    return None


def _cell(value: float | None, fmt: str) -> str:
    """Format a number, ``-`` for ``None``."""
    return "-" if value is None else format(value, fmt)


def grouped_table(
    runs: dict[str, dict[int, tuple[float, int]]],
    configs: list[TuningConfig],
    suffix: str,
    baselines: dict[str, MaxCov | None],
    expected_files: dict[str, int | None],
) -> list[str]:
    """Format the per-test_data table of the ``--set`` mode.

    Rows keep the TSV order, grouped by ``test_data`` in order of first
    appearance; configurations without results are left out.

    Args:
        runs: Output of :func:`collect`.
        configs: The set's rows from tuning_sets.tsv.
        suffix: Reference row of a group = the one named ``*_<suffix>``.
        baselines: ``test_data -> MaxCov`` (``None``: unknown).
        expected_files: ``test_data -> number of test CSVs`` (``None``:
            unknown, then the most eval files in the group is expected).

    Returns:
        Table lines.

    Raises:
        ValueError: A group with more than one ``*_<suffix>`` row.
    """
    groups: dict[str, list[TuningConfig]] = {}
    for cfg in configs:
        groups.setdefault(cfg.test_data, []).append(cfg)
    d_h, dp_h = f"d_vs_{suffix}", f"d_vs_{suffix}_s{PAIRED_SEED}"
    header = (
        f"{'config':22s} {'test_data':22s} {'n':>3s} {'mean%':>7s} {'std':>5s} "
        f"{d_h:>12s} {dp_h:>16s} {'maxcov%':>8s} {'d_vs_maxcov':>12s}"
    )
    lines = [header]
    for test_data, cfgs in groups.items():
        bases = [c.name for c in cfgs if c.name.endswith(f"_{suffix}")]
        if len(bases) > 1:
            raise ValueError(f"{test_data}: several *_{suffix} rows: {bases}")
        base_runs = runs.get(bases[0], {}) if bases else {}
        base_mean = (
            statistics.mean(v[0] for v in base_runs.values()) if base_runs else None
        )
        base_paired = base_runs.get(PAIRED_SEED)
        maxcov = baselines.get(test_data)
        bl = maxcov.weighted if maxcov is not None else None
        group_runs = [runs[c.name] for c in cfgs if c.name in runs]
        want_files = expected_files.get(test_data) or max(
            (v[1] for r in group_runs for v in r.values()), default=0
        )
        for cfg in cfgs:
            by_seed = runs.get(cfg.name)
            if not by_seed:
                continue
            accs = [v[0] for v in by_seed.values()]
            mean = statistics.mean(accs)
            std = f"{statistics.stdev(accs):.2f}" if len(accs) > 1 else "-"
            paired = by_seed.get(PAIRED_SEED)
            d_mean = mean - base_mean if base_mean is not None else None
            d_paired = (
                paired[0] - base_paired[0]
                if paired is not None and base_paired is not None
                else None
            )
            inc = any(v[1] != want_files for v in by_seed.values())
            flag = "  (INCOMPLETE EVAL)" if inc else ""
            lines.append(
                f"{cfg.name:22s} {test_data:22s} {len(accs):3d} {mean:7.2f} {std:>5s} "
                f"{_cell(d_mean, '+.2f'):>12s} {_cell(d_paired, '+.2f'):>16s} "
                f"{_cell(bl, '.2f'):>8s} "
                f"{_cell(None if bl is None else mean - bl, '+.2f'):>12s}{flag}"
            )
    return lines


def main_set(root: Path, set_name: str, suffix: str, data_root: Path) -> None:
    """Print the ``--set`` table and the baseline of each test set.

    Args:
        root: Sweep results directory.
        set_name: Tuning set from tuning_sets.tsv.
        suffix: Reference row suffix (``ctrl`` for ``*_ctrl``).
        data_root: The data/training directory.
    """
    sets = read_tuning_sets()
    if set_name not in sets:
        sys.exit(f"unknown set {set_name!r} (known: {', '.join(sets)})")
    configs = sets[set_name]
    runs = {k: v for k, v in collect(root).items() if k in {c.name for c in configs}}
    if not runs:
        sys.exit(f"no results of set {set_name!r} under {root}")
    baselines: dict[str, MaxCov | None] = {}
    expected_files: dict[str, int | None] = {}
    for test_data in dict.fromkeys(c.test_data for c in configs):
        test_dir = data_root / test_data
        csvs = list(test_dir.glob("*.csv")) if test_dir.is_dir() else []
        expected_files[test_data] = len(csvs) or None
        maxcov = maxcov_from_csvs(test_dir) if csvs else None
        if maxcov is None:
            # Prefer the reference row on seed 42, then any run of the group.
            names = sorted(
                (c.name for c in configs if c.test_data == test_data),
                key=lambda n: not n.endswith(f"_{suffix}"),
            )
            dirs = [root / f"{n}_s{PAIRED_SEED}" for n in names]
            dirs += sorted(d for n in names for d in root.glob(f"{n}_s*"))
            maxcov = maxcov_from_predictions(dirs)
        baselines[test_data] = maxcov
    try:
        lines = grouped_table(runs, configs, suffix, baselines, expected_files)
    except ValueError as exc:
        sys.exit(str(exc))
    print("\n".join(lines))
    print("\nmax-coverage baseline per test_data:")
    for test_data, mc in baselines.items():
        if mc is None:
            print(
                f"  {test_data:22s} -  (no test CSVs under {data_root} and no "
                "*_predictions.csv with baseline_correct)"
            )
            continue
        print(
            f"  {test_data:22s} pooled {mc.weighted:6.2f}%  organism mean "
            f"{mc.organism_mean:6.2f}%  n={mc.n}  files={len(mc.per_file)}  "
            f"source={mc.source}"
        )
    print(
        "\nWeighted by n_junctions over the test CSVs. n = seeds with results; "
        f"d_vs_{suffix} compares with the *_{suffix} row of the same test_data, "
        f"d_vs_{suffix}_s{PAIRED_SEED} on seed {PAIRED_SEED}. maxcov% is the "
        "pooled baseline (same weighting as mean%); the organism mean is the "
        "unweighted per-organism average. Differences below ~2 pp with 1 seed "
        "are noise."
    )


def main(argv: list[str] | None = None) -> None:
    """Print the summary table for ``argv`` (default ``sys.argv[1:]``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default="../../results/tuning", type=Path)
    parser.add_argument("base", nargs="?", default=None)
    parser.add_argument("--set", dest="set_name", default=None)
    parser.add_argument("--base-of", dest="base_of", default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.set_name is not None or args.base_of is not None:
        if args.set_name is None or args.base_of is None or args.base is not None:
            parser.error("--set and --base-of go together, without base_cfg")
        data_root = args.data_root if args.data_root is not None else DATA_ROOT
        main_set(args.root, args.set_name, args.base_of, data_root)
        return
    root = args.root
    base = args.base if args.base is not None else "base"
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
