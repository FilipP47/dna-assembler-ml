#!/usr/bin/env python3
"""Per-genome test accuracy against Mash distance to the training set (group A).

Usage:
    python3 distance_vs_accuracy.py --run <split>:<config>=<dir> [--run ...]
        [--triangle <path>] [--splits-dir <path>] [--n-perm 10000]
        [--rng-seed 0] [--csv <path>]

Each ``--run`` token adds one result directory (one training seed) to a
configuration of a split. Tokens with the same ``<split>:<config>`` are the
seeds of that configuration, so shell brace expansion works directly::

    --run farthest:ctrl=<root>/h32_ctrl_s{42,123,7} \\
    --run random:ctrl=<root>/a_random_ctrl_s{42,123,7}

A directory holds ``<accession>_predictions.csv`` files either in ``eval/``
(a tuning run ``<cfg>_s<seed>``) or directly (e.g. ``eval_group_a_farthest``).
As in bootstrap_ci.py, a junction counts when its ``correct`` cell is
``1``/``0``; the accuracy of a genome in one run is correct / counted
junctions, and the accuracy of a configuration is the mean over its runs.

The test and training lists of a split are ``test_<split>_10.txt`` and
``train_90_for_<split>_split.txt`` under ``--splits-dir``. For every test
genome the script takes the minimum Mash distance to the genomes of the
training list of the same split (``mash triangle`` output, ``--triangle``).
A genome in both test lists gets one row per split.

Output: a table per genome (accession, split, min_dist, accuracy of each
configuration), and per configuration the Spearman correlation of accuracy
with min_dist for each split and for both splits pooled. The p-value is
two-sided from ``--n-perm`` random permutations of the accuracies,
``(#(|rho_perm| >= |rho|) + 1) / (n_perm + 1)``. The rows also go to a CSV.
Uses only the standard library and numpy (run it with the ml/ environment:
``uv run --no-sync --project ../../ml python3 ...``).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HPC_DIR = Path(__file__).resolve().parent
if str(HPC_DIR) not in sys.path:
    sys.path.insert(0, str(HPC_DIR))

from verify_tuning import truthy

GENOMES_DIR = HPC_DIR / "data" / "genomes_ecoli"
DEFAULT_TRIANGLE = GENOMES_DIR / "distance_matrix_triangle.txt"
DEFAULT_SPLITS_DIR = GENOMES_DIR / "output"
SPLITS = ("farthest", "random")
N_PERM = 10000
POOLED = "pooled"
GENOME_COLUMNS = ["kind", "accession", "split", "min_dist", "nearest_train"]
CORR_COLUMNS = ["config", "n", "spearman_rho", "p_value", "n_perm"]


def parse_triangle(path: Path) -> dict[tuple[str, str], float]:
    """Read ``mash triangle`` output into a symmetric distance lookup.

    The first line is the number of genomes; line ``i`` then holds the name
    (a path such as ``fasta/GCF_x.fna``, reduced to its stem) and the ``i - 1``
    distances to the genomes above it.

    Args:
        path: Triangle file.

    Returns:
        ``(a, b) -> distance`` for every ordered pair, including ``(a, a)``.

    Raises:
        ValueError: Malformed file (wrong row count or row length).
    """
    lines = [line.rstrip("\n") for line in path.read_text().splitlines()]
    n = int(lines[0].strip())
    rows = [line for line in lines[1:] if line.strip()]
    if len(rows) != n:
        raise ValueError(f"{path}: header says {n} genomes, found {len(rows)} rows")
    names: list[str] = []
    dist: dict[tuple[str, str], float] = {}
    for i, line in enumerate(rows):
        parts = line.split("\t")
        name = Path(parts[0].strip()).stem
        values = [float(x) for x in parts[1:] if x.strip()]
        if len(values) != i:
            raise ValueError(
                f"{path}: row {i + 1} ({name}) has {len(values)} distances, "
                f"expected {i}"
            )
        for other, d in zip(names, values, strict=True):
            dist[(name, other)] = dist[(other, name)] = d
        dist[(name, name)] = 0.0
        names.append(name)
    return dist


def read_list(path: Path) -> list[str]:
    """Read one accession per line, skipping blank lines.

    Args:
        path: List file.

    Returns:
        Accessions in file order.
    """
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def min_distance(
    genome: str, train: list[str], dist: dict[tuple[str, str], float]
) -> tuple[float, str]:
    """Minimum distance from ``genome`` to the training genomes.

    Args:
        genome: Test accession.
        train: Training accessions.
        dist: Output of :func:`parse_triangle`.

    Returns:
        ``(distance, nearest training accession)``.

    Raises:
        ValueError: A genome missing from the matrix, or an empty train list.
    """
    if not train:
        raise ValueError("empty training list")
    missing = [g for g in [genome, *train] if (g, g) not in dist]
    if missing:
        raise ValueError(f"not in the distance matrix: {', '.join(missing)}")
    return min((dist[(genome, t)], t) for t in train)


def genome_accuracy(run_dir: Path, accession: str) -> tuple[float, int]:
    """Accuracy of one test genome in one run.

    Args:
        run_dir: Run directory with ``eval/`` or the prediction files.
        accession: Test genome.

    Returns:
        ``(accuracy in %, number of counted junctions)``.

    Raises:
        ValueError: Missing file or ``correct`` column, or no counted junction.
    """
    eval_dir = run_dir / "eval" if (run_dir / "eval").is_dir() else run_dir
    path = eval_dir / f"{accession}_predictions.csv"
    if not path.is_file():
        raise ValueError(f"{path} not found")
    correct = total = 0
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        if "correct" not in (reader.fieldnames or []):
            raise ValueError(f"{path}: no correct column")
        for row in reader:
            value = truthy(row["correct"])
            if value is not None:
                correct += value
                total += 1
    if total == 0:
        raise ValueError(f"{path}: no junctions with a correct value")
    return 100 * correct / total, total


def rank(values: np.ndarray) -> np.ndarray:
    """Ranks starting at 1, ties get the average of their ranks."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(
    x: np.ndarray, y: np.ndarray, n_perm: int, rng_seed: int
) -> tuple[float, float]:
    """Spearman correlation with a two-sided permutation p-value.

    Args:
        x: First variable.
        y: Second variable (permuted).
        n_perm: Number of permutations.
        rng_seed: Seed of the random generator.

    Returns:
        ``(rho, p_value)``; both NaN with fewer than 3 points or a constant
        variable.
    """
    if len(x) < 3:
        return math.nan, math.nan
    rx, ry = rank(np.asarray(x, float)), rank(np.asarray(y, float))
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denom = math.sqrt(float(rx @ rx) * float(ry @ ry))
    if denom == 0:
        return math.nan, math.nan
    rho = float(rx @ ry) / denom
    rng = np.random.default_rng(rng_seed)
    perms = np.argsort(rng.random((n_perm, len(ry))), axis=1)
    null = (ry[perms] @ rx) / denom
    extreme = int((np.abs(null) >= abs(rho) - 1e-12).sum())
    return rho, (extreme + 1) / (n_perm + 1)


@dataclass
class GenomeRow:
    """One test genome of one split.

    Attributes:
        accession: Test genome.
        split: ``farthest`` or ``random``.
        min_dist: Minimum Mash distance to the training set of the split.
        nearest_train: Training genome at that distance.
        acc: ``config -> mean accuracy in %`` over its runs.
        n_junctions: ``config -> counted junctions`` (from the first run).
    """

    accession: str
    split: str
    min_dist: float
    nearest_train: str
    acc: dict[str, float] = field(default_factory=dict)
    n_junctions: dict[str, int] = field(default_factory=dict)


@dataclass
class CorrRow:
    """Spearman correlation of one configuration on one split (or pooled)."""

    config: str
    split: str
    n: int
    rho: float
    p_value: float


def parse_runs(tokens: list[str]) -> dict[str, dict[str, list[Path]]]:
    """Group ``<split>:<config>=<dir>`` tokens.

    Args:
        tokens: ``--run`` values.

    Returns:
        ``split -> config -> run directories`` in the order given.

    Raises:
        ValueError: Malformed token, unknown split or duplicate directory.
    """
    runs: dict[str, dict[str, list[Path]]] = {}
    for token in tokens:
        head, sep, path = token.partition("=")
        split, colon, config = head.partition(":")
        if not sep or not colon or not split or not config or not path:
            raise ValueError(f"--run {token!r}: expected <split>:<config>=<dir>")
        if split not in SPLITS:
            raise ValueError(f"--run {token!r}: split must be one of {SPLITS}")
        dirs = runs.setdefault(split, {}).setdefault(config, [])
        if Path(path) in dirs:
            raise ValueError(f"--run {token!r}: directory given twice")
        dirs.append(Path(path))
    return runs


def build_rows(
    runs: dict[str, dict[str, list[Path]]],
    dist: dict[tuple[str, str], float],
    splits_dir: Path,
) -> list[GenomeRow]:
    """Distances and accuracies of the test genomes of every split in ``runs``.

    Args:
        runs: Output of :func:`parse_runs`.
        dist: Output of :func:`parse_triangle`.
        splits_dir: Directory with the test/train lists.

    Returns:
        Rows in split order (``SPLITS``), then test-list order.

    Raises:
        ValueError: Missing genomes, files or columns (see the helpers).
    """
    rows = []
    for split in SPLITS:
        if split not in runs:
            continue
        test = read_list(splits_dir / f"test_{split}_10.txt")
        train = read_list(splits_dir / f"train_90_for_{split}_split.txt")
        overlap = set(test) & set(train)
        if overlap:
            raise ValueError(f"{split}: test genomes in train list: {overlap}")
        for accession in test:
            d, nearest = min_distance(accession, train, dist)
            row = GenomeRow(accession, split, d, nearest)
            for config, dirs in runs[split].items():
                results = [genome_accuracy(r, accession) for r in dirs]
                row.acc[config] = float(np.mean([a for a, _ in results]))
                row.n_junctions[config] = results[0][1]
            rows.append(row)
    return rows


def correlations(
    rows: list[GenomeRow], configs: list[str], n_perm: int, rng_seed: int
) -> list[CorrRow]:
    """Spearman correlation of accuracy with min_dist per config and split.

    Args:
        rows: Output of :func:`build_rows`.
        configs: Configuration names.
        n_perm: Permutations for the p-value.
        rng_seed: Seed of every permutation test.

    Returns:
        Per configuration one row per split present, then the pooled one
        (only when the configuration has more than one split).
    """
    out = []
    for config in configs:
        with_cfg = [r for r in rows if config in r.acc]
        splits = [s for s in SPLITS if any(r.split == s for r in with_cfg)]
        groups = [(s, [r for r in with_cfg if r.split == s]) for s in splits]
        if len(splits) > 1:
            groups.append((POOLED, with_cfg))
        for name, group in groups:
            x = np.array([r.min_dist for r in group])
            y = np.array([r.acc[config] for r in group])
            rho, p = spearman(x, y, n_perm, rng_seed)
            out.append(CorrRow(config, name, len(group), rho, p))
    return out


def _num(value: float, fmt: str) -> str:
    """Format a number, ``-`` for NaN."""
    return "-" if math.isnan(value) else format(value, fmt)


def format_report(
    rows: list[GenomeRow], configs: list[str], corr: list[CorrRow], n_perm: int
) -> list[str]:
    """Format the per-genome table and the correlations.

    Args:
        rows: Output of :func:`build_rows`.
        configs: Configuration names (column order).
        corr: Output of :func:`correlations`.
        n_perm: Permutations used for the p-values.

    Returns:
        Text lines.
    """
    lines = [
        f"{'accession':16s} {'split':8s} {'min_dist':>9s} "
        + " ".join(f"{c:>10s}" for c in configs)
    ]
    for r in rows:
        accs = " ".join(
            f"{r.acc[c]:10.2f}" if c in r.acc else f"{'-':>10s}" for c in configs
        )
        lines.append(f"{r.accession:16s} {r.split:8s} {r.min_dist:9.6f} {accs}")
    lines += [
        "",
        f"Spearman rho (acc vs min_dist), p from {n_perm} permutations",
        f"{'config':10s} {'split':8s} {'n':>3s} {'rho':>7s} {'p':>7s}",
    ]
    for c in corr:
        lines.append(
            f"{c.config:10s} {c.split:8s} {c.n:3d} {_num(c.rho, '+7.3f')} "
            f"{_num(c.p_value, '7.4f')}"
        )
    return lines


def write_csv(
    rows: list[GenomeRow],
    configs: list[str],
    corr: list[CorrRow],
    n_perm: int,
    path: Path,
) -> None:
    """Write genome rows and correlation rows to one CSV.

    Columns: ``kind`` (``genome`` or ``spearman``), ``accession``, ``split``,
    ``min_dist``, ``nearest_train``, then ``acc_<config>`` and
    ``n_junctions_<config>`` per configuration, then ``config``, ``n``,
    ``spearman_rho``, ``p_value``, ``n_perm``. Cells that do not apply to a
    row kind are empty.

    Args:
        rows: Output of :func:`build_rows`.
        configs: Configuration names.
        corr: Output of :func:`correlations`.
        n_perm: Permutations used for the p-values.
        path: Output CSV.
    """
    acc_cols = [f"acc_{c}" for c in configs]
    nj_cols = [f"n_junctions_{c}" for c in configs]
    header = GENOME_COLUMNS + acc_cols + nj_cols + CORR_COLUMNS
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header, restval="")
        w.writeheader()
        for r in rows:
            record: dict[str, str | int] = {
                "kind": "genome",
                "accession": r.accession,
                "split": r.split,
                "min_dist": f"{r.min_dist:.6g}",
                "nearest_train": r.nearest_train,
            }
            for c in configs:
                if c in r.acc:
                    record[f"acc_{c}"] = f"{r.acc[c]:.4f}"
                    record[f"n_junctions_{c}"] = r.n_junctions[c]
            w.writerow(record)
        for c in corr:
            w.writerow(
                {
                    "kind": "spearman",
                    "split": c.split,
                    "config": c.config,
                    "n": c.n,
                    "spearman_rho": "" if math.isnan(c.rho) else f"{c.rho:.6f}",
                    "p_value": "" if math.isnan(c.p_value) else f"{c.p_value:.6f}",
                    "n_perm": n_perm,
                }
            )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run",
        action="extend",
        nargs="+",
        required=True,
        metavar="SPLIT:CONFIG=DIR",
        help="result directory of one seed of a configuration (repeatable)",
    )
    parser.add_argument("--triangle", type=Path, default=DEFAULT_TRIANGLE)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--n-perm", type=int, default=N_PERM)
    parser.add_argument("--rng-seed", type=int, default=0)
    parser.add_argument("--csv", type=Path, default=None, help="output CSV")
    args = parser.parse_args(argv)
    if args.n_perm < 1:
        parser.error("--n-perm must be positive")
    try:
        runs = parse_runs(args.run)
    except ValueError as exc:
        parser.error(str(exc))
    configs = list(dict.fromkeys(c for split in runs.values() for c in split))
    try:
        dist = parse_triangle(args.triangle)
        rows = build_rows(runs, dist, args.splits_dir)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    corr = correlations(rows, configs, args.n_perm, args.rng_seed)
    print("\n".join(format_report(rows, configs, corr, args.n_perm)))
    if args.csv is not None:
        write_csv(rows, configs, corr, args.n_perm, args.csv)
        print(f"\nCSV: {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
