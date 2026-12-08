"""Reading the training CSV, length and label filters, and row splits.

:func:`load_training_csv` reads the CSV written by ``pipeline
--gen-train-data`` (one file or a directory of files), checks the columns and
applies the filters of REQ005. :func:`split_dataset` and :func:`kfold_splits`
split rows with scikit-learn, stratified by ``ground_truth``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)

BASES = ["A", "C", "G", "T"]

REQUIRED_COLS = [
    "junction_id", "contig_id", "depth_in_contig",
    "out_degree", "in_degree",
    "node_seq", "context_seq",
    "branch_A_seq", "branch_A_cov",
    "branch_C_seq", "branch_C_cov",
    "branch_G_seq", "branch_G_cov",
    "branch_T_seq", "branch_T_cov",
    "ground_truth", "gt_ambiguous",
    "cov_ratio_max", "total_reads",
]


@dataclass
class DatasetStats:
    """Statistics of a training CSV.

    All fields except ``total_rows`` count the rows left after the length
    filters and before the label filter.

    Attributes:
        total_rows: Number of rows before any filtering.
        usable_rows: Rows whose ``ground_truth`` is neither ``"ambiguous"``
            nor null.
        ambiguous_rows: Rows whose ``ground_truth`` is ``"ambiguous"``.
        not_found_rows: Rows with a null ``ground_truth``.
        label_distribution: Number of usable rows per ``ground_truth`` base.
        avg_context_len: Mean ``context_seq`` length in bases.
        avg_branch_len: Mean length of the longest branch of a row, in bases.
        avg_out_degree: Mean ``out_degree``.
        coverage_stats: ``min``, ``mean`` and ``max`` of all non-null
            ``branch_<base>_cov`` values; all 0 when there are none.
        k_value: Smallest positive value of the ``k`` column (0 stands for a
            missing or invalid value); ``None`` without that column or
            without a positive value. Several positive values log a warning.
    """
    total_rows:         int
    usable_rows:        int
    ambiguous_rows:     int
    not_found_rows:     int
    label_distribution: Dict[str, int]
    avg_context_len:    float
    avg_branch_len:     float
    avg_out_degree:     float
    coverage_stats:     Dict[str, float]
    k_value:            Optional[int] = None

    def print(self) -> None:
        """Print a human-readable summary of the dataset statistics."""
        print("=" * 55)
        print("Dataset statistics:")
        print(f"  Total rows:          {self.total_rows}")
        print(f"  Usable (labeled):    {self.usable_rows}  "
              f"({self.usable_rows/max(self.total_rows,1)*100:.1f}%)")
        print(f"  Ambiguous:           {self.ambiguous_rows}")
        print(f"  Not in reference:    {self.not_found_rows}")
        print(f"  Label distribution:  {self.label_distribution}")
        print(f"  Avg context length:  {self.avg_context_len:.1f} bp")
        print(f"  Avg branch length:   {self.avg_branch_len:.1f} bp")
        print(f"  Avg out-degree:      {self.avg_out_degree:.2f}")
        print(f"  Coverage (min/mean/max): "
              f"{self.coverage_stats['min']:.0f} / "
              f"{self.coverage_stats['mean']:.0f} / "
              f"{self.coverage_stats['max']:.0f}")
        if self.k_value is not None:
            print(f"  k (de Bruijn):           {self.k_value}")
        print("=" * 55)


def _read_raw_csv(path: Path) -> pl.DataFrame:
    """Read ``path`` with every column as a string and the null markers of :func:`load_training_csv`."""
    return pl.read_csv(path, infer_schema_length=0, null_values=["NA", "na", "NaN", "nan", ""])


def load_training_csv(
    csv_path: Path,
    min_context_len: int = 10,
    min_branch_len:  int = 5,
    only_labeled:    bool = True,
) -> Tuple[pl.DataFrame, DatasetStats]:
    """Load the training CSV written by the assembler, filter it and compute statistics.

    For a directory, the ``*.csv`` files directly in it (not in
    subdirectories) are read in name order and concatenated; the
    ``junction_id`` of the i-th file (from 0) is increased by
    ``i * 1_000_000``, so IDs stay unique while every ``junction_id`` in a file
    is below 1_000_000.

    ``NA``, ``na``, ``NaN``, ``nan`` and empty fields are read as null.
    Integer columns (``junction_id``, ``contig_id``, ``depth_in_contig``,
    ``out_degree``, ``in_degree``, ``total_reads`` and, when present, ``k``
    and ``repeat_len``) turn null or non-numeric values into 0;
    ``cov_ratio_max`` and ``branch_<base>_cov`` turn them into null.

    The returned frame has the extra columns ``source_file`` (name of the CSV
    of the row; ``--split_by genome`` groups on it), ``context_len``,
    ``branch_<base>_len``, ``max_branch_len`` and ``n_active_branches``, and
    ``gt_ambiguous`` as a boolean.

    Args:
        csv_path: A training CSV file or a directory of them (e.g. one per
            reference genome).
        min_context_len: Rows whose ``context_seq`` is shorter are dropped.
        min_branch_len: Rows whose longest branch is shorter are dropped.
        only_labeled: Also drop rows whose ``ground_truth`` is
            ``"ambiguous"`` or null.

    Returns:
        A tuple ``(df, stats)``: the filtered frame and its
        :class:`DatasetStats`.

    Raises:
        FileNotFoundError: If ``csv_path`` does not exist, or it is a
            directory with no CSV file directly in it.
        ValueError: If a column of ``REQUIRED_COLS`` is missing (for a
            directory: missing from every file).
    """
    csv_path = Path(csv_path)

    if csv_path.is_dir():
        csv_files = sorted(csv_path.glob("*.csv"))
        if not csv_files:
            # A directory of per-genome subdirectories (as produced by the
            # group_a data generator) is a common mistake - point at it.
            nested = list(csv_path.rglob("*.csv"))
            hint = (
                f" Found {len(nested)} CSV file(s) in subdirectories, but this loader "
                "only looks at the top level - point csv_path at the directory that "
                "directly contains the CSVs."
                if nested
                else ""
            )
            raise FileNotFoundError(f"No CSV files found in directory: {csv_path}.{hint}")
        logger.info("Loading %d CSV files from %s", len(csv_files), csv_path)
        parts = []
        for i, f in enumerate(csv_files):
            part = _read_raw_csv(f)
            # Offset junction_id per file so IDs stay unique across genomes.
            part = part.with_columns(
                pl.lit(i).alias("_source_file_idx"), pl.lit(f.name).alias("source_file")
            )
            parts.append(part)
            logger.info("  [%d/%d] %s - %d rows", i + 1, len(csv_files), f.name, part.height)
        df = pl.concat(parts, how="diagonal_relaxed")
    else:
        if not csv_path.exists():
            raise FileNotFoundError(f"Training CSV not found: {csv_path}")
        logger.info("Loading training data from %s", csv_path)
        df = _read_raw_csv(csv_path)
        df = df.with_columns(
            pl.lit(0).alias("_source_file_idx"), pl.lit(csv_path.name).alias("source_file")
        )

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")

    total_rows = df.height
    logger.info("Loaded %d rows total", total_rows)

    int_cols = ["junction_id", "contig_id", "depth_in_contig", "out_degree", "in_degree", "total_reads", "k", "repeat_len"]
    int_cols = [c for c in int_cols if c in df.columns]
    float_cols = ["cov_ratio_max"]
    cov_cols = [f"branch_{b}_cov" for b in BASES]

    # strict=False mirrors pandas errors='coerce': invalid entries become null
    df = df.with_columns([
        pl.col(col).cast(pl.Int64, strict=False).fill_null(0) for col in int_cols
    ] + [
        pl.col(col).cast(pl.Float32, strict=False) for col in float_cols + cov_cols
    ] + [
        (pl.col("gt_ambiguous").str.to_lowercase() == "true").alias("gt_ambiguous")
    ])

    # Ensure junction_ids are globally unique when multiple files were loaded.
    df = df.with_columns(
        (pl.col("junction_id") + pl.col("_source_file_idx") * 1_000_000).alias("junction_id")
    ).drop("_source_file_idx")

    df = df.with_columns(
        pl.col("context_seq").fill_null("").str.len_chars().alias("context_len")
    )

    for b in BASES:
        df = df.with_columns(
            pl.col(f"branch_{b}_seq").fill_null("").str.len_chars().alias(f"branch_{b}_len")
        )

    df = df.with_columns([
        pl.max_horizontal([f"branch_{b}_len" for b in BASES]).alias("max_branch_len"),
        pl.sum_horizontal([pl.col(f"branch_{b}_seq").is_not_null() for b in BASES]).alias("n_active_branches")
    ])

    df = df.filter(
        (pl.col("context_len") >= min_context_len) &
        (pl.col("max_branch_len") >= min_branch_len)
    )
    logger.info(f"After length filtering: {df.height} rows")

    ambiguous_rows = df.filter(pl.col("ground_truth") == "ambiguous").height
    not_found_rows = df.filter(pl.col("ground_truth").is_null()).height

    usable_df = df.filter(
        pl.col("ground_truth").is_not_null() & (pl.col("ground_truth") != "ambiguous")
    )
    usable_rows = usable_df.height

    label_counts = usable_df["ground_truth"].value_counts()
    label_dist = {row["ground_truth"]: row["count"] for row in label_counts.iter_rows(named=True)}

    all_covs = df.select(cov_cols).unpivot().select("value").drop_nulls()
    if all_covs.height > 0:
        cov_stats = {
            "min":  float(all_covs["value"].min()),
            "mean": float(all_covs["value"].mean()),
            "max":  float(all_covs["value"].max()),
        }
    else:
        cov_stats = {"min": 0.0, "mean": 0.0, "max": 0.0}

    k_value: Optional[int] = None
    if "k" in df.columns:
        # Missing or invalid k was filled with 0 above; skip it.
        k_vals = df["k"].filter(df["k"] > 0).unique().sort()
        if len(k_vals) > 1:
            logger.warning("Multiple k values found in CSV: %s", k_vals.to_list())
        if len(k_vals) > 0:
            k_value = int(k_vals[0])

    stats = DatasetStats(
        total_rows=total_rows,
        usable_rows=usable_rows,
        ambiguous_rows=ambiguous_rows,
        not_found_rows=not_found_rows,
        label_distribution=label_dist,
        avg_context_len=float(df["context_len"].mean() or 0.0),
        avg_branch_len=float(df["max_branch_len"].mean() or 0.0),
        avg_out_degree=float(df["out_degree"].mean() or 0.0),
        coverage_stats=cov_stats,
        k_value=k_value,
    )

    if only_labeled:
        df = usable_df
        logger.info(f"After label filtering: {df.height} usable rows")

    return df, stats


def kfold_splits(
    df: pl.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[pl.DataFrame, pl.DataFrame]]:
    """Split rows into ``n_splits`` stratified, shuffled folds.

    Folds are stratified by ``ground_truth``; null labels form one class.

    Args:
        df: Rows to split.
        n_splits: Number of folds.
        seed: Random seed for reproducible fold assignment.

    Returns:
        List of ``(df_train, df_val)`` tuples, one per fold.
    """
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    labels = df["ground_truth"].fill_null("MISSING").to_numpy()
    indices = np.arange(df.height)

    splits = []
    for train_idx, val_idx in skf.split(indices, labels):
        splits.append((df.gather(train_idx), df.gather(val_idx)))

    logger.info(
        "kfold_splits: %d-fold, n=%d, seed=%d -> fold sizes train~%d val~%d",
        n_splits, df.height, seed,
        len(splits[0][0]) if splits else 0,
        len(splits[0][1]) if splits else 0,
    )
    return splits


def split_dataset(
    df: pl.DataFrame,
    val_split:  float = 0.15,
    test_split: float = 0.15,
    seed:       int   = 42,
    stratify:   bool  = True,
) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Split rows into train, validation and test sets.

    The test set is drawn first, then val from the rest, both with
    scikit-learn's ``train_test_split``. When the stratified val split fails
    (a class with too few rows), it is redone without stratification and a
    warning is logged; the test split has no such fallback.

    Args:
        df: Rows to split.
        val_split: Fraction of all rows for validation.
        test_split: Fraction of all rows for testing; ``0.0`` gives no test
            set.
        seed: Seed of both draws.
        stratify: Stratify both splits by ``ground_truth`` (null labels form
            one class).

    Returns:
        A tuple ``(df_train, df_val, df_test)``.  ``df_test`` is empty
        when ``test_split == 0``.
    """
    from sklearn.model_selection import train_test_split

    indices = np.arange(df.height)
    stratify_array = df["ground_truth"].fill_null("MISSING").to_numpy() if stratify else None

    if test_split > 0.0:
        train_val_idx, test_idx = train_test_split(
            indices,
            test_size=test_split,
            random_state=seed,
            stratify=stratify_array,
        )
    else:
        train_val_idx = indices
        test_idx = np.array([], dtype=int)

    val_fraction = val_split / (1.0 - test_split) if test_split < 1.0 else 0.0
    stratify_tv = df.gather(train_val_idx)["ground_truth"].fill_null("MISSING").to_numpy() if stratify else None

    try:
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=val_fraction,
            random_state=seed,
            stratify=stratify_tv,
        )
    except ValueError:
        logger.warning("Stratified split failed (too few samples per class) - falling back to random split.")
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=val_fraction,
            random_state=seed,
            stratify=None,
        )

    df_train = df.gather(train_idx)
    df_val   = df.gather(val_idx)
    df_test  = df.gather(test_idx)

    logger.info(
        f"Split: train={df_train.height} | val={df_val.height} | test={df_test.height}"
    )
    return df_train, df_val, df_test
