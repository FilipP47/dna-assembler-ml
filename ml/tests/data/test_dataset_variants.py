"""Tests for the per-branch coverage, --no_rc and right-aligned context options
of ``JunctionDataset`` (REQ038-REQ040).

``tests/legacy/dataset_pre_variants.py`` is a verbatim copy of
``data/dataset.py`` before the options were added.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import polars as pl
import pytest
import torch

from data.dataset import (
    JunctionDataset,
    branch_cov_features,
    one_hot,
    one_hot_right,
    reverse_complement,
)
from data.loader import load_training_csv
from tests.helpers import make_junction_df
from tests.legacy.dataset_pre_variants import JunctionDataset as LegacyDataset


def _load(df: pl.DataFrame) -> pl.DataFrame:
    """Round-trip a synthetic frame through the CSV loader, as training does."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "toy_training.csv"
        df.write_csv(path)
        loaded, _ = load_training_csv(
            csv_path=path, min_context_len=10, min_branch_len=5, only_labeled=True
        )
    return loaded


def _two_branch_df(n: int = 10) -> pl.DataFrame:
    """make_junction_df after the loader."""
    return _load(make_junction_df(n))


def _three_branch_df() -> pl.DataFrame:
    """make_junction_df plus a third (wrong) branch on every row, after the loader."""
    rows = make_junction_df(12, seed=4).to_dicts()
    for row in rows:
        spare = next(b for b in "ACGT" if row[f"branch_{b}_seq"] == "NA")
        row[f"branch_{spare}_seq"] = "T" * 30
        row[f"branch_{spare}_cov"] = "7"
        row["out_degree"] = 3
    return _load(pl.DataFrame(rows))


@pytest.mark.parametrize("augment", [False, True])
@pytest.mark.parametrize("use_cov", [False, True])
@pytest.mark.parametrize("context_len", [100, 37])
def test_default_dataset_matches_pre_variant_dataset(
    augment: bool, use_cov: bool, context_len: int
) -> None:
    """Default options give the same samples and tensors as the old dataset."""
    df = _three_branch_df()
    kwargs = {
        "context_len": context_len,
        "branch_len": 50,
        "augment": augment,
        "use_cov_feat": use_cov,
        "pair_seed": 3,
    }
    old, new = LegacyDataset(df, **kwargs), JunctionDataset(df, **kwargs)
    assert len(new) == len(old)
    for i in range(len(old)):
        so, sn = old.samples[i], new.samples[i]
        assert (sn.context_seq, sn.branch_a_seq, sn.branch_b_seq) == (
            so.context_seq,
            so.branch_a_seq,
            so.branch_b_seq,
        )
        assert (sn.label, sn.junction_id) == (so.label, so.junction_id)
        assert torch.equal(sn.cov_feat, so.cov_feat)
        go, gn = old[i], new[i]
        assert go.keys() == gn.keys()
        assert all(torch.equal(go[k], gn[k]) for k in go)


def test_no_rc_keeps_pair_and_swap_only() -> None:
    """rc_augment=False: 2 samples per pair, the first two of the 4 RC variants."""
    df = _two_branch_df()
    full = JunctionDataset(df, augment=True)
    no_rc = JunctionDataset(df, augment=True, rc_augment=False)
    assert len(no_rc) == len(full) // 2
    for i, sample in enumerate(no_rc.samples):
        ref = full.samples[(i // 2) * 4 + i % 2]
        assert sample.branch_a_seq == ref.branch_a_seq
        assert sample.label == ref.label
    labels = [s.label for s in no_rc.samples]
    assert labels.count(0) == labels.count(1)


def test_no_rc_without_augment_changes_nothing() -> None:
    """rc_augment only matters together with augment."""
    df = _two_branch_df()
    a = JunctionDataset(df, augment=False)
    b = JunctionDataset(df, augment=False, rc_augment=False)
    assert len(a) == len(b)
    for sa, sb in zip(a.samples, b.samples, strict=True):
        assert (sa.branch_a_seq, sa.branch_b_seq, sa.label) == (
            sb.branch_a_seq,
            sb.branch_b_seq,
            sb.label,
        )
        assert torch.equal(sa.cov_feat, sb.cov_feat)


@pytest.mark.parametrize("cov_mode", ["pair", "logit"])
@pytest.mark.parametrize("rc_augment", [True, False])
def test_branch_coverage_follows_the_branches(cov_mode: str, rc_augment: bool) -> None:
    """cov_feat = [cov(base of branch_a), cov(base of branch_b), total_reads, ratio]."""
    df = _three_branch_df()
    ds = JunctionDataset(
        df, augment=True, cov_mode=cov_mode, rc_augment=rc_augment, branch_len=100
    )
    rows = {r["junction_id"]: r for r in df.iter_rows(named=True)}
    n_checked = 0
    for sample in ds.samples:
        row = rows[sample.junction_id]
        seq_to_base = {}
        for base in "ACGT":
            seq = row[f"branch_{base}_seq"]
            if seq not in (None, "NA"):
                seq_to_base[seq] = base
                seq_to_base[reverse_complement(seq)] = base
        base_a = seq_to_base[sample.branch_a_seq]
        base_b = seq_to_base[sample.branch_b_seq]
        expected = torch.tensor(
            [
                float(row[f"branch_{base_a}_cov"]),
                float(row[f"branch_{base_b}_cov"]),
                float(row["total_reads"]),
                float(row["cov_ratio_max"]),
            ]
        )
        assert torch.equal(sample.cov_feat, expected)
        correct_pos = sample.branch_a_seq if sample.label == 0 else sample.branch_b_seq
        assert seq_to_base[correct_pos] == row["ground_truth"]
        n_checked += 1
    assert n_checked == len(ds) == 12 * 2 * (4 if rc_augment else 2)


def test_branch_cov_features_handles_missing_values() -> None:
    """Missing total_reads / cov_ratio_max become 0."""
    cov = branch_cov_features({"total_reads": None, "cov_ratio_max": None}, 2.0, 5.0)
    assert torch.equal(cov, torch.tensor([2.0, 5.0, 0.0, 0.0]))


@pytest.mark.parametrize("seq", ["", "AC", "ACGTN" * 10])
def test_one_hot_right_aligns_last_bases(seq: str) -> None:
    """The last base lands on the last column, padding on the left."""
    length = 16
    t = one_hot_right(seq, length)
    tail = seq[-length:]
    pad = length - len(tail)
    assert t.shape == (4, length)
    assert t[:, :pad].sum() == 0
    assert torch.equal(t[:, pad:], one_hot(tail, len(tail)))


def test_right_aligned_context_in_getitem() -> None:
    """right_align_context switches the context encoding only."""
    df = _two_branch_df(3)
    left = JunctionDataset(df, context_len=120)
    right = JunctionDataset(df, context_len=120, right_align_context=True)
    for i in range(len(left)):
        seq = left.samples[i].context_seq
        assert torch.equal(right[i]["context"], one_hot_right(seq, 120))
        assert torch.equal(left[i]["context"], one_hot(seq, 120))
        assert torch.equal(right[i]["branch_a"], left[i]["branch_a"])
