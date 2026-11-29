#!/usr/bin/env python3
"""Bootstrap confidence intervals for the accuracies of a tuning sweep.

Usage:
    python3 bootstrap_ci.py <root> --set <set> [--pair <cfg_a> <cfg_b>]
        [--seed N] [--n-boot 10000] [--rng-seed 0] [--csv <path>]

``root`` (e.g. ``results/tuning``) holds one ``<cfg>_s<seed>`` directory per
run. The per-junction outcomes come from ``eval/*_predictions.csv``: a
junction counts when its ``correct`` cell is ``1``/``0`` (empty for junctions
without a (correct, wrong) pair), the same rows verify_tuning.py compares with
the JSON. The pooled accuracy of a run (correct / all such junctions over its
test CSVs) is the ``n_junctions``-weighted JSON accuracy; a run where the two
differ by more than 0.01 pp is an error.

For every configuration of the set with results it reports the accuracy of
each seed and, with several seeds, their mean, each with a 95% percentile
interval from ``--n-boot`` bootstrap replicates at two levels:

- ``junction``: the junctions of the test set are resampled with replacement.
- ``genome``: the test CSVs (genomes) are resampled with replacement, then the
  junctions inside every drawn genome. A genome drawn twice gets two
  independent junction resamples.

With ``--pair A B`` it also reports the paired difference ``A - B`` in pp
per seed and averaged over the seeds both have. Each replicate applies the
same resample of junctions (or genomes) to every run, so the difference is
paired on the test set. The two-sided p-value is
``min(1, 2 * min(#(d <= 0) + 1, #(d >= 0) + 1) / (n_boot + 1))`` over the
replicate differences ``d``. The seed mean is taken inside each replicate, so
its interval reflects test-set sampling only, not training-seed variance.

Every (analysis, level) starts from the same ``--rng-seed``, so results do not
depend on which other configurations are present. Needs numpy (run it with
the ml/ environment: ``uv run --no-sync --project ../../ml python3 ...``).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HPC_DIR = Path(__file__).resolve().parent
if str(HPC_DIR) not in sys.path:
    sys.path.insert(0, str(HPC_DIR))

from verify_tuning import SEEDS, read_tuning_sets, truthy

N_BOOT = 10000
CI_LEVEL = 0.95
JSON_TOLERANCE_PP = 0.01
CHUNK = 500  # replicates drawn at once (CHUNK x n_junctions weights)
LEVELS = ("junction", "genome")
CSV_COLUMNS = [
    "kind",
    "name",
    "seed",
    "level",
    "n_seeds",
    "n_genomes",
    "n_junctions",
    "estimate_pp",
    "ci_low_pp",
    "ci_high_pp",
    "p_value",
    "n_boot",
]


@dataclass
class RunData:
    """Per-junction outcomes of one run.

    Attributes:
        name: Run directory name (``<cfg>_s<seed>``).
        outcomes: ``(genome, junction_id) -> 0/1``.
        acc_json: ``n_junctions``-weighted JSON accuracy in %.
    """

    name: str
    outcomes: dict[tuple[str, str], int]
    acc_json: float

    @property
    def accuracy(self) -> float:
        """Pooled accuracy of the prediction files in %."""
        return 100 * sum(self.outcomes.values()) / len(self.outcomes)


def load_run(run_dir: Path) -> RunData:
    """Read the predictions of one run and check them against the JSON.

    Args:
        run_dir: A ``<cfg>_s<seed>`` directory with ``eval/``.

    Returns:
        The run's outcomes.

    Raises:
        ValueError: No prediction or JSON files, a missing ``correct`` column,
            a duplicate junction id in one file, or pooled accuracy differing
            from the JSON by more than :data:`JSON_TOLERANCE_PP`.
    """
    pfiles = sorted((run_dir / "eval").glob("*_predictions.csv"))
    jfiles = sorted((run_dir / "eval").glob("*.json"))
    if not pfiles or not jfiles:
        raise ValueError(f"{run_dir}: no *_predictions.csv or *.json in eval/")
    outcomes: dict[tuple[str, str], int] = {}
    for f in pfiles:
        genome = f.name.removesuffix("_predictions.csv")
        with f.open(newline="") as fh:
            reader = csv.DictReader(fh)
            if not {"junction_id", "correct"} <= set(reader.fieldnames or []):
                raise ValueError(f"{f}: no junction_id/correct column")
            for row in reader:
                value = truthy(row["correct"])
                if value is None:
                    continue
                key = (genome, row["junction_id"])
                if key in outcomes:
                    raise ValueError(f"{f}: duplicate junction_id {key[1]}")
                outcomes[key] = value
    if not outcomes:
        raise ValueError(f"{run_dir}: no junctions with a correct value")
    num = den = 0.0
    for f in jfiles:
        j = json.loads(f.read_text())
        acc, n = float(j["junction_accuracy"]), int(j["n_junctions"])
        num += (acc * 100 if acc <= 1.0 else acc) * n
        den += n
    run = RunData(run_dir.name, outcomes, num / den if den else float("nan"))
    if not abs(run.accuracy - run.acc_json) <= JSON_TOLERANCE_PP:
        raise ValueError(
            f"{run_dir.name}: predictions {run.accuracy:.4f}% vs JSON "
            f"{run.acc_json:.4f}% (more than {JSON_TOLERANCE_PP} pp)"
        )
    return run


def align(runs: list[RunData]) -> tuple[np.ndarray, np.ndarray]:
    """Stack the outcomes of runs evaluated on the same junctions.

    Args:
        runs: Runs to compare; all must cover the same junctions.

    Returns:
        ``(genome_index, matrix)``: per junction (sorted by genome, then id)
        the genome number and a ``(n_junctions, len(runs))`` 0/1 matrix.

    Raises:
        ValueError: The runs cover different junctions.
    """
    keys = sorted(runs[0].outcomes)
    for run in runs[1:]:
        if run.outcomes.keys() != runs[0].outcomes.keys():
            diff = len(run.outcomes.keys() ^ runs[0].outcomes.keys())
            raise ValueError(
                f"{run.name} and {runs[0].name} cover different junctions "
                f"({diff} not shared); they cannot be paired"
            )
    genomes = {g: i for i, g in enumerate(sorted({g for g, _ in keys}))}
    genome_index = np.array([genomes[g] for g, _ in keys])
    matrix = np.array([[run.outcomes[k] for run in runs] for k in keys], dtype=float)
    return genome_index, matrix


def resample_weights(
    genome_index: np.ndarray, level: str, n_boot: int, rng: np.random.Generator
) -> Iterator[np.ndarray]:
    """Yield bootstrap weights (times each junction is drawn), chunk by chunk.

    Args:
        genome_index: Genome number per junction, sorted (genomes contiguous).
        level: ``junction`` or ``genome``.
        n_boot: Total number of replicates.
        rng: Random generator.

    Yields:
        Arrays of shape ``(chunk, n_junctions)``.

    Raises:
        ValueError: Unknown level.
    """
    n = len(genome_index)
    bounds = np.flatnonzero(np.diff(genome_index)) + 1
    starts = np.concatenate([[0], bounds])
    sizes = np.diff(np.concatenate([starts, [n]]))
    for begin in range(0, n_boot, CHUNK):
        chunk = min(CHUNK, n_boot - begin)
        if level == "junction":
            idx = rng.integers(n, size=(chunk, n))
            flat = (np.arange(chunk)[:, None] * n + idx).ravel()
            yield np.bincount(flat, minlength=chunk * n).reshape(chunk, n)
        elif level == "genome":
            # Times each genome is drawn; a genome drawn c times contributes
            # c independent resamples of its junctions, i.e. one multinomial
            # draw of c * size over its junctions.
            picks = rng.multinomial(
                len(sizes), np.full(len(sizes), 1 / len(sizes)), size=chunk
            )
            weights = np.empty((chunk, n), dtype=np.int64)
            for g, (start, size) in enumerate(zip(starts, sizes, strict=True)):
                weights[:, start : start + size] = rng.multinomial(
                    picks[:, g] * size, np.full(size, 1 / size)
                )
            yield weights
        else:
            raise ValueError(f"unknown level {level!r}")


def bootstrap(
    genome_index: np.ndarray,
    matrix: np.ndarray,
    contrast: np.ndarray,
    level: str,
    n_boot: int,
    rng_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Point estimates and bootstrap replicates of linear accuracy statistics.

    A statistic is ``100 * accuracy @ contrast``, where ``accuracy`` holds the
    pooled accuracy of every column of ``matrix``.

    Args:
        genome_index: Output of :func:`align`.
        matrix: Output of :func:`align`.
        contrast: ``(n_runs, n_stats)`` weights.
        level: ``junction`` or ``genome``.
        n_boot: Number of replicates.
        rng_seed: Seed of the random generator.

    Returns:
        ``(estimates, replicates)`` of shapes ``(n_stats,)`` and
        ``(n_boot, n_stats)``.
    """
    rng = np.random.default_rng(rng_seed)
    estimate = 100 * matrix.mean(axis=0) @ contrast
    parts = []
    for weights in resample_weights(genome_index, level, n_boot, rng):
        acc = (weights @ matrix) / weights.sum(axis=1, keepdims=True)
        parts.append(100 * acc @ contrast)
    return estimate, np.concatenate(parts)


def percentile_ci(replicates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the :data:`CI_LEVEL` percentile interval per column."""
    alpha = (1 - CI_LEVEL) / 2
    return (
        np.quantile(replicates, alpha, axis=0),
        np.quantile(replicates, 1 - alpha, axis=0),
    )


def p_value(replicates: np.ndarray) -> np.ndarray:
    """Two-sided bootstrap p-value of ``difference == 0`` per column."""
    n = len(replicates)
    below = ((replicates <= 0).sum(axis=0) + 1) / (n + 1)
    above = ((replicates >= 0).sum(axis=0) + 1) / (n + 1)
    return np.minimum(1.0, 2 * np.minimum(below, above))


@dataclass
class Row:
    """One output row (a configuration or pair, one seed or the mean, one level)."""

    kind: str
    name: str
    seed: str
    level: str
    n_seeds: int
    n_genomes: int
    n_junctions: int
    estimate_pp: float
    ci_low_pp: float
    ci_high_pp: float
    p_value: float | None
    n_boot: int


def analyse(
    kind: str,
    name: str,
    runs: list[RunData],
    seeds: list[int],
    n_boot: int,
    rng_seed: int,
) -> list[Row]:
    """Bootstrap one configuration (``kind="config"``) or pair (``"pair"``).

    Args:
        kind: ``config``: ``runs`` are its seeds. ``pair``: ``runs`` are the
            seeds of A followed by the same seeds of B.
        name: Configuration name or ``"A - B"``.
        runs: Runs in the order described above.
        seeds: Seeds of the runs (per configuration).
        n_boot: Replicates per level.
        rng_seed: Seed of the random generator.

    Returns:
        Rows per seed, then the seed mean (with more than one seed), for both
        levels.
    """
    k = len(seeds)
    per_seed = np.eye(k)
    if kind == "pair":
        per_seed = np.vstack([per_seed, -per_seed])
    contrast = per_seed
    labels = [str(s) for s in seeds]
    if k > 1:
        contrast = np.hstack([per_seed, per_seed.mean(axis=1, keepdims=True)])
        labels.append("mean")
    genome_index, matrix = align(runs)
    rows = []
    for level in LEVELS:
        est, reps = bootstrap(genome_index, matrix, contrast, level, n_boot, rng_seed)
        low, high = percentile_ci(reps)
        pvals = p_value(reps) if kind == "pair" else [None] * len(labels)
        for i, label in enumerate(labels):
            rows.append(
                Row(
                    kind,
                    name,
                    label,
                    level,
                    k if label == "mean" else 1,
                    int(genome_index.max()) + 1,
                    len(genome_index),
                    float(est[i]),
                    float(low[i]),
                    float(high[i]),
                    None if pvals[i] is None else float(pvals[i]),
                    n_boot,
                )
            )
    return rows


def collect_runs(
    root: Path, configs: list[str], seeds: tuple[int, ...]
) -> dict[str, dict[int, RunData]]:
    """Load ``<cfg>_s<seed>`` runs that exist under ``root``.

    Args:
        root: Sweep results directory.
        configs: Configuration names (TSV order).
        seeds: Seeds to look for.

    Returns:
        ``config -> seed -> RunData`` for configurations with any run.
    """
    found: dict[str, dict[int, RunData]] = {}
    for cfg in configs:
        for seed in seeds:
            run_dir = root / f"{cfg}_s{seed}"
            if (run_dir / "eval").is_dir():
                found.setdefault(cfg, {})[seed] = load_run(run_dir)
    return found


def run_analyses(
    runs: dict[str, dict[int, RunData]],
    pair: tuple[str, str] | None,
    n_boot: int,
    rng_seed: int,
) -> list[Row]:
    """Bootstrap every configuration and, optionally, the pair.

    Args:
        runs: Output of :func:`collect_runs`.
        pair: ``(A, B)`` for the paired difference ``A - B``.
        n_boot: Replicates per level.
        rng_seed: Seed of the random generator.

    Returns:
        All rows: configurations in order, then the pair.

    Raises:
        ValueError: A pair configuration without results, or no common seed.
    """
    rows = []
    for cfg, by_seed in runs.items():
        seeds = list(by_seed)
        rows += analyse("config", cfg, list(by_seed.values()), seeds, n_boot, rng_seed)
    if pair is not None:
        a, b = pair
        missing = [c for c in pair if c not in runs]
        if missing:
            raise ValueError(f"no results for {', '.join(missing)}")
        seeds = [s for s in runs[a] if s in runs[b]]
        if not seeds:
            raise ValueError(f"{a} and {b} have no seed in common")
        paired = [runs[a][s] for s in seeds] + [runs[b][s] for s in seeds]
        rows += analyse("pair", f"{a} - {b}", paired, seeds, n_boot, rng_seed)
    return rows


def _ci(row: Row) -> str:
    """Format the interval of a row."""
    return f"[{row.ci_low_pp:6.2f}, {row.ci_high_pp:6.2f}]"


def format_table(rows: list[Row]) -> list[str]:
    """Format the rows: one line per (name, seed) with both levels side by side.

    Args:
        rows: Output of :func:`run_analyses`.

    Returns:
        Table lines (configurations, then the pair if present).
    """
    by_key: dict[tuple[str, str, str], dict[str, Row]] = {}
    for r in rows:
        by_key.setdefault((r.kind, r.name, r.seed), {})[r.level] = r
    header = (
        f"{'config':22s} {'seed':>5s} {'n_jct':>6s} {'acc%':>7s} "
        f"{'junction 95% CI':>18s} {'genome 95% CI':>18s}"
    )
    lines = [header]
    pair_lines = []
    for (kind, name, seed), levels in by_key.items():
        j, g = levels["junction"], levels["genome"]
        if kind == "config":
            lines.append(
                f"{name:22s} {seed:>5s} {j.n_junctions:6d} {j.estimate_pp:7.2f} "
                f"{_ci(j):>18s} {_ci(g):>18s}"
            )
            continue
        if not pair_lines:
            pair_lines = [
                "",
                f"pair {name} (pp, paired on the same junctions/genomes)",
                (
                    f"{'seed':>5s} {'diff':>7s} {'junction 95% CI':>18s} {'p':>7s} "
                    f"{'genome 95% CI':>18s} {'p':>7s}"
                ),
            ]
        pair_lines.append(
            f"{seed:>5s} {j.estimate_pp:+7.2f} {_ci(j):>18s} {j.p_value:7.4f} "
            f"{_ci(g):>18s} {g.p_value:7.4f}"
        )
    return lines + pair_lines


def write_csv(rows: list[Row], path: Path) -> None:
    """Write the rows with :data:`CSV_COLUMNS` (p_value empty for configs).

    Args:
        rows: Output of :func:`run_analyses`.
        path: Output CSV.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_COLUMNS)
        for r in rows:
            w.writerow(
                [
                    r.kind,
                    r.name,
                    r.seed,
                    r.level,
                    r.n_seeds,
                    r.n_genomes,
                    r.n_junctions,
                    f"{r.estimate_pp:.4f}",
                    f"{r.ci_low_pp:.4f}",
                    f"{r.ci_high_pp:.4f}",
                    "" if r.p_value is None else f"{r.p_value:.6f}",
                    r.n_boot,
                ]
            )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="results/tuning")
    parser.add_argument(
        "--set", required=True, dest="set_name", help="set from tuning_sets.tsv"
    )
    parser.add_argument(
        "--pair", nargs=2, metavar=("A", "B"), default=None, help="report A - B"
    )
    parser.add_argument("--seed", type=int, default=None, help="only this seed")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--rng-seed", type=int, default=0)
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="output CSV (default <root>/bootstrap_ci_<set>[_s<seed>].csv)",
    )
    args = parser.parse_args(argv)
    sets = read_tuning_sets()
    if args.set_name not in sets:
        parser.error(f"unknown set {args.set_name!r} (known: {', '.join(sets)})")
    names = [c.name for c in sets[args.set_name]]
    if args.pair is not None:
        unknown = [c for c in args.pair if c not in names]
        if unknown:
            parser.error(f"--pair {', '.join(unknown)} not in set {args.set_name}")
    if args.n_boot < 1:
        parser.error("--n-boot must be positive")
    seeds = SEEDS if args.seed is None else (args.seed,)
    try:
        runs = collect_runs(args.root, names, seeds)
        if not runs:
            print(
                f"no runs of set {args.set_name!r} under {args.root}", file=sys.stderr
            )
            return 1
        rows = run_analyses(
            runs, tuple(args.pair) if args.pair else None, args.n_boot, args.rng_seed
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    suffix = "" if args.seed is None else f"_s{args.seed}"
    out = args.csv or args.root / f"bootstrap_ci_{args.set_name}{suffix}.csv"
    write_csv(rows, out)
    print("\n".join(format_table(rows)))
    print(
        f"\n{args.n_boot} bootstrap replicates per level, percentile {CI_LEVEL:.0%} "
        "intervals. junction: junctions resampled; genome: test CSVs resampled, "
        "then junctions inside them. The seed mean interval covers test-set "
        f"sampling only. CSV: {out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
