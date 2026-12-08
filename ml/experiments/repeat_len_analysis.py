"""Repeat-length distribution: does labeled == short repeat, ambiguous == long repeat?

Loads the CSV given in ``--data`` (default: the cerevisiae k=21 CSV) with the
length filters but without the label filter, and compares the distribution of
``repeat_len`` (steps back from the junction to a node with in-degree >= 2 or
a source, capped at 300: the length of the repeat shared before the junction)
between labeled and ambiguous rows. The hypothesis
from the report: `Known` labels have their disambiguating flank inside the 100 bp context
window (short repeats), while `Ambiguous` junctions sit inside repeats longer than the window.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loader import load_training_csv

DATA = (
    Path(__file__).resolve().parent.parent.parent
    / "data/training/cerevisiae_training.csv"
)
"""Default input: the CSV written by the cerevisiae command in docs/ml.md."""


def summarize(name: str, vals: np.ndarray) -> None:
    """Print one line with n, mean, median, p75, p90, p95 and max of ``vals``.

    Args:
        name: Row label, e.g. ``labeled``.
        vals: ``repeat_len`` values; an empty array prints ``no rows``.
    """
    if len(vals) == 0:
        print(f"{name:>12}: no rows")
        return
    pct = np.percentile(vals, [50, 75, 90, 95])
    print(
        f"{name:>12}: n={len(vals):>5}  mean={vals.mean():6.1f}  "
        f"median={pct[0]:5.0f}  p75={pct[1]:5.0f}  p90={pct[2]:5.0f}  p95={pct[3]:5.0f}  "
        f"max={vals.max():.0f}"
    )


def share_below(vals: np.ndarray, thr: int) -> str:
    """Return the percentage of ``vals`` below ``thr`` (e.g. ``97.5%``), or ``n/a`` when empty."""
    if len(vals) == 0:
        return "n/a"
    return f"{(vals < thr).mean() * 100:.1f}%"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line (``--data``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data", type=Path, default=DATA, help=f"Training CSV (default: {DATA})"
    )
    return parser.parse_args(argv)


def main() -> None:
    """Print the row count and k, the distribution of ``repeat_len`` per group,
    the share of rows with ``repeat_len`` below 50 and 100, and counts per
    ``repeat_len`` bin.

    Without a ``repeat_len`` column it prints a message and returns.
    """
    args = parse_args()
    df, stats = load_training_csv(args.data, only_labeled=False)
    print(f"Rows after the length filters: {df.height}, k={stats.k_value}")
    if "repeat_len" not in df.columns:
        print(
            "No repeat_len column in the CSV; generate it with pipeline --gen-train-data."
        )
        return

    labeled = df.filter(
        pl.col("ground_truth").is_not_null() & (pl.col("ground_truth") != "ambiguous")
    )
    ambiguous = df.filter(pl.col("ground_truth") == "ambiguous")

    r_lab = labeled["repeat_len"].to_numpy()
    r_amb = ambiguous["repeat_len"].to_numpy()

    print("\nrepeat_len distribution:")
    summarize("labeled", r_lab)
    summarize("ambiguous", r_amb)

    # Fraction with repeat inside vs beyond the 100 bp context window.
    for thr in (50, 100):
        lab_below = share_below(r_lab, thr)
        amb_below = share_below(r_amb, thr)
        print(f"\n  repeat_len < {thr}:  labeled {lab_below}   ambiguous {amb_below}")

    edges = [0, 10, 20, 40, 60, 100, 300, 10_000]
    lbls = ["<10", "10-20", "20-40", "40-60", "60-100", "100-300", ">=300"]
    print(f"\n{'repeat_len':>12}  {'labeled':>10}  {'ambiguous':>10}")
    print("-" * 38)
    for lo, hi, lb in zip(edges[:-1], edges[1:], lbls):
        nl = int(((r_lab >= lo) & (r_lab < hi)).sum())
        na = int(((r_amb >= lo) & (r_amb < hi)).sum())
        print(f"{lb:>12}  {nl:>10}  {na:>10}")


if __name__ == "__main__":
    main()
