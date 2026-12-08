"""Per-junction predictions of ``main.py evaluate`` (REQ035, REQ042).

One row per junction left after the length filters, labeled or not;
``ml/analysis/error_analysis.py`` reads these files. Columns, in file order
(:data:`PREDICTION_COLUMNS`):

- ``organism``, ``junction_id``: name from the evaluated path and junction id.
- ``label_type``: ``Known`` (``ground_truth`` is a base), ``Ambiguous``
  (``ground_truth == "ambiguous"``) or ``NotFound`` (anything else, also
  empty), as in ``src/pipeline/training_data/ground_truth.rs``.
- ``ground_truth``: the CSV value (a base, ``ambiguous`` or empty).
- ``n_branches``: branches with a sequence (``n_active_branches`` of the
  loader).
- ``out_degree``, ``repeat_len``, ``k``, ``cov_ratio_max``, ``total_reads``:
  copied from the CSV (``repeat_len`` and ``k`` are empty for CSVs without
  those columns).
- ``cov_tie``: the two highest non-null branch coverages are equal.
- ``predicted_branch``: base with the highest score, the first in A, C, G, T
  order on a tie.
- ``correct``: 1 when every (correct, wrong) pair of the junction was
  classified correctly, 0 otherwise (the definition of ``junction_accuracy``);
  empty for ``Ambiguous`` and ``NotFound`` rows and for junctions without a
  pair, e.g. with one branch.
- ``baseline_branch``, ``baseline_correct``: max-coverage baseline
  (docs/glossary.md); ``baseline_correct`` is empty unless ``Known``.
- ``score_A`` .. ``score_T``: score of each branch (see
  :func:`score_branches`), empty for branches without a sequence.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import torch

from data.dataset import (
    BASES,
    branch_cov_features,
    branch_coverage,
    coverage_features,
    one_hot,
    one_hot_right,
)
from models.base import BaseJunctionModel

PREDICTION_COLUMNS = [
    "organism",
    "junction_id",
    "label_type",
    "ground_truth",
    "n_branches",
    "out_degree",
    "repeat_len",
    "k",
    "cov_ratio_max",
    "total_reads",
    "cov_tie",
    "predicted_branch",
    "correct",
    "baseline_branch",
    "baseline_correct",
    *[f"score_{b}" for b in BASES],
]


def default_predictions_path(output_json: str | Path) -> Path:
    """Return ``<output_json without .json>_predictions.csv``.

    Args:
        output_json: Path given to ``--output_json``.

    Returns:
        Path of the predictions CSV in the same directory; the last suffix
        is dropped, whatever it is.
    """
    path = Path(output_json)
    return path.with_name(f"{path.stem}_predictions.csv")


def label_type(ground_truth: str | None) -> str:
    """Map a ``ground_truth`` CSV value to ``Known``, ``Ambiguous`` or ``NotFound``.

    A base in either case is ``Known``; ``None`` and any other value are
    ``NotFound``.

    Args:
        ground_truth: Value of the ``ground_truth`` column (``None`` for NA).

    Returns:
        The label type name.
    """
    if ground_truth is None:
        return "NotFound"
    if ground_truth == "ambiguous":
        return "Ambiguous"
    return "Known" if ground_truth.upper() in BASES else "NotFound"


def _active_branches(row: dict) -> dict[str, str]:
    """Return ``{base: sequence}`` for the branches with a sequence, in A, C, G, T order."""
    out = {}
    for base in BASES:
        seq = row.get(f"branch_{base}_seq")
        if seq and seq != "NA":
            out[base] = seq
    return out


def _coverages(row: dict) -> dict[str, float]:
    """Return per-base coverage, ``-1`` when null (as ``baseline_max_coverage.py``)."""
    covs = {}
    for base in BASES:
        cov = row.get(f"branch_{base}_cov")
        covs[base] = float(cov) if cov is not None else -1.0
    return covs


def baseline_branch(row: dict) -> str:
    """Pick the max-coverage base, ties broken in A, C, G, T order.

    Null coverage counts as -1, so a base without coverage is picked only
    when no base has one.

    Args:
        row: Row dict from ``pl.DataFrame.iter_rows(named=True)``.

    Returns:
        The chosen base.
    """
    covs = _coverages(row)
    return max(BASES, key=lambda b: covs[b])


def coverage_tie(row: dict) -> bool:
    """Return whether the two highest coverages of the active branches are equal.

    Args:
        row: Row dict from ``pl.DataFrame.iter_rows(named=True)``.

    Returns:
        ``True`` for a tie; ``False`` with fewer than two coverages.
    """
    covs = sorted((c for c in _coverages(row).values() if c >= 0), reverse=True)
    return len(covs) >= 2 and covs[0] == covs[1]


def score_branches(
    model: BaseJunctionModel,
    df: pl.DataFrame,
    context_len: int,
    branch_len: int,
    use_cov: bool,
    device: torch.device,
    batch_size: int = 256,
    cov_mode: str = "legacy",
    right_align_context: bool = False,
) -> list[dict[str, float]]:
    """Score every branch with a sequence in every row.

    The score of ``branch`` is ``model(context, branch, branch, cov)[0]``,
    i.e. ``sim_a`` with the branch on position A, so scores of runs with
    different seeds can be averaged per branch (REQ042). Inputs are encoded
    as in :class:`data.dataset.JunctionDataset` (last ``context_len`` context
    bases, first ``branch_len`` branch bases).

    In ``pair`` and ``logit`` mode ``cov`` is
    ``[cov_own, cov_other, total_reads, cov_ratio_max]`` with ``cov_own`` the
    branch's own ``branch_<base>_cov`` and ``cov_other`` the highest coverage
    among the other branches with a sequence (0 without one). For a
    two-branch junction this is the evaluation pair; ``logit`` does not use
    ``cov_other``.

    Args:
        model: Model in eval mode, already on ``device``.
        df: Rows to score (output of ``load_training_csv``).
        context_len: Context window (``--context_len``).
        branch_len: Branch window (``--branch_len``).
        use_cov: Whether the model takes coverage input.
        device: Device of the model.
        batch_size: Number of (row, branch) items per forward pass.
        cov_mode: The model's ``cov_mode``.
        right_align_context: Right-align the context (``--joint`` models).

    Returns:
        One ``{base: score}`` dict per row, in ``df`` order; empty for a row
        without a branch sequence.
    """
    items: list[tuple[int, str, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    encode_context = one_hot_right if right_align_context else one_hot
    for i, row in enumerate(df.iter_rows(named=True)):
        context = encode_context(
            str(row.get("context_seq") or "")[-context_len:], context_len
        )
        row_cov = coverage_features(row) if use_cov else torch.zeros(0)
        branches = _active_branches(row)
        for base, seq in branches.items():
            cov = row_cov
            if use_cov and cov_mode != "legacy":
                others = [branch_coverage(row, b) for b in branches if b != base]
                cov = branch_cov_features(
                    row, branch_coverage(row, base), max(others, default=0.0)
                )
            items.append((i, base, context, one_hot(seq, branch_len), cov))

    scores: list[dict[str, float]] = [{} for _ in range(df.height)]
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            context = torch.stack([it[2] for it in chunk]).to(device)
            branch = torch.stack([it[3] for it in chunk]).to(device)
            cov = torch.stack([it[4] for it in chunk]).to(device)
            sim, _ = model(context, branch, branch, cov)
            for (i, base, *_), value in zip(chunk, sim.cpu().tolist(), strict=True):
                scores[i][base] = value
    return scores


def build_predictions(
    df: pl.DataFrame,
    scores: list[dict[str, float]],
    junction_correct: dict[int, bool],
    organism: str,
) -> pl.DataFrame:
    """Build the predictions table, one row per row of ``df``.

    Args:
        df: All rows after the length filters (labeled or not).
        scores: Output of :func:`score_branches` for ``df``.
        junction_correct: ``junction_id -> all pairs correct`` from the
            evaluation loop (labeled junctions only).
        organism: Value of the ``organism`` column.

    Returns:
        DataFrame with :data:`PREDICTION_COLUMNS`.
    """
    rows = []
    for row, row_scores in zip(df.iter_rows(named=True), scores, strict=True):
        gt = row.get("ground_truth")
        kind = label_type(gt)
        jid = int(row["junction_id"])
        base_pick = baseline_branch(row)
        correct = junction_correct.get(jid)
        rows.append(
            {
                "organism": organism,
                "junction_id": jid,
                "label_type": kind,
                "ground_truth": gt,
                "n_branches": row.get("n_active_branches"),
                "out_degree": row.get("out_degree"),
                "repeat_len": row.get("repeat_len"),
                "k": row.get("k"),
                "cov_ratio_max": row.get("cov_ratio_max"),
                "total_reads": row.get("total_reads"),
                "cov_tie": coverage_tie(row),
                "predicted_branch": (
                    max(row_scores, key=row_scores.__getitem__) if row_scores else None
                ),
                "correct": None if correct is None else int(correct),
                "baseline_branch": base_pick,
                "baseline_correct": (
                    int(base_pick == gt.upper()) if kind == "Known" else None
                ),
                **{
                    f"score_{b}": (round(row_scores[b], 6) if b in row_scores else None)
                    for b in BASES
                },
            }
        )
    schema = {
        "organism": pl.String,
        "junction_id": pl.Int64,
        "label_type": pl.String,
        "ground_truth": pl.String,
        "n_branches": pl.Int64,
        "out_degree": pl.Int64,
        "repeat_len": pl.Int64,
        "k": pl.Int64,
        "cov_ratio_max": pl.Float64,
        "total_reads": pl.Int64,
        "cov_tie": pl.Boolean,
        "predicted_branch": pl.String,
        "correct": pl.Int64,
        "baseline_branch": pl.String,
        "baseline_correct": pl.Int64,
        **{f"score_{b}": pl.Float64 for b in BASES},
    }
    return pl.DataFrame(rows, schema=schema)
