"""Golden inputs for checking an exported ONNX scorer against PyTorch (REQ051).

Builds a fixed set of junction cases (rows of a training CSV, see
:func:`csv_cases`, plus the edge cases of :func:`synthetic_cases`), encodes
them as :class:`data.dataset.JunctionDataset` does, scores every candidate
branch with the PyTorch model and with ONNX Runtime, and checks that the
scores agree within :data:`TOLERANCE` and give the same argmax. Only then
is the JSON written (``tests/fixtures/mv1_golden.json`` in the
repository). Readers: the tract tests in ``src/pipeline/model_resolver.rs``
(REQ052, TST052) and ``ml/tests/training/test_export.py`` with ONNX Runtime
(TST051). Case counts and the regeneration command: ``docs/ml.md``,
sections "export" and "Model w repozytorium".

JSON layout:

- ``meta``: ``checkpoint_md5``, ``onnx_md5``, ``model_hparams``,
  ``context_len``, ``branch_len``, ``cov_feat_dim``, ``min_branch_coverage``,
  ``tolerance``, ``encoding`` (the encoding rules) and ``score`` (the ONNX
  inputs and output).
- ``cases``: one entry per junction with ``name``, the raw inputs
  (``context``, ``branches`` as ``{base: {"seq", "coverage"}}``), the
  expected encoding (``context_channels`` and ``branch_channels``, the
  latter as ``{base: str}`` for every branch, also those filtered out; see
  :func:`channels`), the ``candidates`` left after the coverage filter, the
  PyTorch ``scores`` of the candidates and the ``choice`` (argmax, first
  base on a tie). With fewer than two candidates ``scores`` is empty and
  ``choice`` is ``null``.

Needs the optional ``export`` group (``onnxruntime``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from data.dataset import BASES, one_hot, one_hot_right
from training.export import BranchScorer, load_model

logger = logging.getLogger(__name__)

TOLERANCE = 1e-4
"""Largest allowed absolute difference between PyTorch and ONNX scores;
stored as ``meta.tolerance`` for the Rust tests."""

MIN_BRANCH_COVERAGE = 2
"""Candidate filter: the default ``TrainingDataConfig::min_branch_coverage``
of the Rust training data generator."""

ROWS_PER_OUT_DEGREE = {2: 20, 3: 6, 4: 4}
"""How many CSV rows to take for each out-degree (first rows by junction_id)."""

SEED = 1234
"""Seed of the random bases in :func:`synthetic_cases`; :func:`main` also
seeds torch and numpy with it."""


def md5(path: Path) -> str:
    """Return the hex md5 of a file.

    Args:
        path: File to hash.

    Returns:
        Hex digest.
    """
    return hashlib.md5(path.read_bytes()).hexdigest()


def channels(t: torch.Tensor) -> str:
    """Describe a one-hot tensor column by column.

    Args:
        t: Tensor of shape ``(4, length)``.

    Returns:
        One character per column: the index of the hot row (``0``-``3`` for
        A, C, G, T), or ``.`` for an all-zero column.
    """
    out = []
    for col in t.T:
        hot = torch.nonzero(col).flatten().tolist()
        out.append(str(hot[0]) if hot else ".")
    return "".join(out)


def candidates(branches: dict[str, dict[str, Any]]) -> list[str]:
    """Return the bases that pass the coverage filter, in base order.

    Args:
        branches: ``{base: {"seq": str, "coverage": int}}``.

    Returns:
        Bases with coverage ``>= MIN_BRANCH_COVERAGE``.
    """
    return [
        b
        for b in BASES
        if b in branches and branches[b]["coverage"] >= MIN_BRANCH_COVERAGE
    ]


def csv_cases(csv_path: Path) -> list[dict[str, Any]]:
    """Take the first rows by ``junction_id`` for each out-degree in :data:`ROWS_PER_OUT_DEGREE`.

    A CSV with fewer rows of a degree gives fewer cases.

    Args:
        csv_path: Training CSV written by the Rust generator.

    Returns:
        Cases with ``name`` (``<csv stem>_junction_<junction_id>``),
        ``context`` and ``branches``; a branch whose sequence is empty or
        ``NA`` is left out.
    """
    df = pl.read_csv(csv_path, infer_schema_length=0).with_columns(
        pl.col("junction_id").cast(pl.Int64), pl.col("out_degree").cast(pl.Int64)
    )
    cases = []
    for degree, n in ROWS_PER_OUT_DEGREE.items():
        for row in (
            df.filter(pl.col("out_degree") == degree)
            .sort("junction_id")
            .head(n)
            .iter_rows(named=True)
        ):
            branches = {
                b: {
                    "seq": row[f"branch_{b}_seq"],
                    "coverage": int(row[f"branch_{b}_cov"]),
                }
                for b in BASES
                if row[f"branch_{b}_seq"] not in (None, "NA")
            }
            cases.append(
                {
                    "name": f"{csv_path.stem}_junction_{row['junction_id']}",
                    "context": row["context_seq"],
                    "branches": branches,
                }
            )
    return cases


def synthetic_cases() -> list[dict[str, Any]]:
    """Return the hand-written edge cases; random bases come from :data:`SEED`.

    Returns:
        Cases with ``name``, ``context`` and ``branches``.
    """
    rng = random.Random(SEED)

    def seq(n: int, first: str = "") -> str:
        return first + "".join(rng.choice(BASES) for _ in range(n - len(first)))

    return [
        {
            "name": "context_21_nt",
            "context": seq(21),
            "branches": {
                "A": {"seq": seq(100, "A"), "coverage": 30},
                "G": {"seq": seq(100, "G"), "coverage": 25},
            },
        },
        {
            "name": "branch_1_nt",
            "context": seq(100),
            "branches": {
                "C": {"seq": "C", "coverage": 40},
                "T": {"seq": seq(100, "T"), "coverage": 40},
            },
        },
        {
            "name": "context_longer_than_window",
            "context": seq(160),
            "branches": {
                "A": {"seq": seq(120, "A"), "coverage": 10},
                "C": {"seq": seq(60, "C"), "coverage": 12},
            },
        },
        {
            "name": "context_with_n",
            "context": seq(50) + "N" + seq(49),
            "branches": {
                "G": {"seq": seq(100, "G"), "coverage": 8},
                "T": {"seq": seq(100, "T"), "coverage": 9},
            },
        },
        {
            "name": "out_degree_4",
            "context": seq(100),
            "branches": {
                b: {"seq": seq(100, b), "coverage": 5 + i} for i, b in enumerate(BASES)
            },
        },
        {
            "name": "branch_below_min_coverage",
            "context": seq(100),
            "branches": {
                "A": {"seq": seq(100, "A"), "coverage": 5},
                "C": {"seq": seq(100, "C"), "coverage": 3},
                "T": {"seq": seq(100, "T"), "coverage": 1},
            },
        },
        {
            "name": "single_candidate_after_filter",
            "context": seq(100),
            "branches": {
                "A": {"seq": seq(100, "A"), "coverage": 4},
                "G": {"seq": seq(100, "G"), "coverage": 1},
            },
        },
    ]


def build(
    model_path: Path, onnx_path: Path, csv_path: Path, tolerance: float = TOLERANCE
) -> tuple[dict[str, Any], float, bool]:
    """Score all cases with PyTorch and ONNX Runtime and assemble the JSON.

    Args:
        model_path: Source ``.pt`` checkpoint.
        onnx_path: Exported scorer (``training/export.py``).
        csv_path: Training CSV to take rows from.
        tolerance: Value stored in ``meta.tolerance``; :func:`main`
            checks the scores against :data:`TOLERANCE`.

    Returns:
        ``(document, max_abs_diff, argmax_agrees)``: the largest absolute
        score difference over all scored candidates (0 when none are
        scored) and whether every case with at least two candidates has
        the same argmax.

    Raises:
        ValueError: If the model takes coverage input, or from
            :func:`training.export.load_model`.
        FileNotFoundError: If the checkpoint does not exist.
    """
    import onnxruntime as ort

    model, _, (context_len, branch_len) = load_model(model_path)
    hparams = model.hparams()
    if hparams["cov_feat_dim"] > 0:
        raise ValueError(
            "golden inputs for models with coverage input are not implemented"
        )
    scorer = BranchScorer(model).eval()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    encode_context = one_hot_right if hparams["joint"] else one_hot

    max_diff = 0.0
    argmax_agrees = True
    cases = []
    for case in csv_cases(csv_path) + synthetic_cases():
        ctx = encode_context(case["context"][-context_len:], context_len)
        branch_t = {
            b: one_hot(v["seq"], branch_len) for b, v in case["branches"].items()
        }
        cand = candidates(case["branches"])
        scores: dict[str, float] = {}
        choice = None
        if len(cand) >= 2:
            context_batch = ctx.unsqueeze(0).repeat(len(cand), 1, 1)
            branch_batch = torch.stack([branch_t[b] for b in cand])
            with torch.no_grad():
                torch_scores = scorer(context_batch, branch_batch).numpy()
            onnx_scores = session.run(
                None, {"context": context_batch.numpy(), "branch": branch_batch.numpy()}
            )[0]
            max_diff = max(max_diff, float(np.abs(torch_scores - onnx_scores).max()))
            argmax_agrees &= int(np.argmax(torch_scores)) == int(np.argmax(onnx_scores))
            scores = {b: float(s) for b, s in zip(cand, torch_scores, strict=True)}
            choice = cand[int(np.argmax(torch_scores))]
        cases.append(
            {
                **case,
                "context_channels": channels(ctx),
                "branch_channels": {b: channels(t) for b, t in branch_t.items()},
                "candidates": cand,
                "scores": scores,
                "choice": choice,
            }
        )

    document = {
        "meta": {
            "checkpoint_md5": md5(model_path),
            "onnx_md5": md5(onnx_path),
            "model_hparams": hparams,
            "context_len": context_len,
            "branch_len": branch_len,
            "cov_feat_dim": hparams["cov_feat_dim"],
            "min_branch_coverage": MIN_BRANCH_COVERAGE,
            "tolerance": tolerance,
            "encoding": (
                "rows A,C,G,T; context: last context_len bases, left-aligned, zero columns on the right "
                "(right-aligned for joint models); branch: first branch_len bases, zero columns on the "
                "right; a base outside ACGT is an all-zero column"
            ),
            "score": "ONNX input context (B,4,context_len), branch (B,4,branch_len); output score (B,)",
        },
        "cases": cases,
    }
    return document, max_diff, argmax_agrees


def main() -> None:
    """Build the golden JSON from the command line arguments.

    Exits with an error and writes nothing when a score differs by more
    than :data:`TOLERANCE` or an argmax differs.
    """
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model_path", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output_json", type=Path, required=True)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    document, max_diff, argmax_agrees = build(args.model_path, args.onnx, args.csv)
    n_scored = sum(len(c["scores"]) for c in document["cases"])
    logger.info(
        "%d cases, %d scored branches: max |torch - onnx| = %.3g, argmax agrees: %s",
        len(document["cases"]),
        n_scored,
        max_diff,
        argmax_agrees,
    )
    if max_diff > TOLERANCE or not argmax_agrees:
        raise SystemExit(
            f"ONNX scores do not match PyTorch (max diff {max_diff:.3g}, argmax {argmax_agrees})"
        )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(document, indent=1) + "\n")
    logger.info("Golden inputs -> %s", args.output_json)


if __name__ == "__main__":
    main()
