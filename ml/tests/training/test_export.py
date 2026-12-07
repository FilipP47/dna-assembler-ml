"""Tests for ``ml/training/export.py`` and ``ml/training/golden.py`` (REQ051)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from data.dataset import one_hot
from models.mv1 import Mv1JunctionModel
from training.export import (
    BranchScorer,
    export_scorer,
    load_model,
    strip_debug_metadata,
)
from training.golden import candidates, channels, md5

GOLDEN = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "mv1_golden.json"

_HPARAMS = {
    "context_embed_dim": 8,
    "branch_embed_dim": 8,
    "cov_feat_dim": 0,
    "hidden_dim": 8,
}


def _onehot_batch(gen: torch.Generator, batch: int, length: int) -> torch.Tensor:
    """Random one-hot DNA batch of shape ``(batch, 4, length)``."""
    idx = torch.randint(0, 4, (batch, length), generator=gen)
    return torch.zeros(batch, 4, length).scatter_(1, idx.unsqueeze(1), 1.0)


def _save_checkpoint(path: Path, model: Mv1JunctionModel, config: dict | None) -> None:
    """Save ``model`` in the trainer's checkpoint format."""
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_hparams": model.hparams(),
            "config": config,
        },
        path,
    )


def test_branch_scorer_matches_first_model_score() -> None:
    torch.manual_seed(0)
    model = Mv1JunctionModel(**_HPARAMS).eval()
    gen = torch.Generator().manual_seed(1)
    context, branch, other = (_onehot_batch(gen, 5, n) for n in (30, 20, 20))

    with torch.no_grad():
        score = BranchScorer(model)(context, branch)
        expected, _ = model(context, branch, other, torch.zeros(5, 0))

    torch.testing.assert_close(score, expected)


def test_branch_scorer_rejects_pair_coverage() -> None:
    model = Mv1JunctionModel(**{**_HPARAMS, "cov_feat_dim": 4}, cov_mode="pair")
    with pytest.raises(ValueError, match="pair"):
        BranchScorer(model)


def test_export_rejects_joint_model(tmp_path: Path) -> None:
    """A --joint model is refused before anything is written."""
    model = Mv1JunctionModel(
        **_HPARAMS, joint=True, joint_ctx_len=16, joint_branch_len=16
    ).eval()
    out = tmp_path / "joint.onnx"

    with pytest.raises(ValueError, match="--joint nie jest obslugiwany"):
        export_scorer(model, 16, 16, out)
    assert not out.exists()


def test_load_model_takes_windows_from_config(tmp_path: Path) -> None:
    torch.manual_seed(0)
    ckpt = tmp_path / "model.pt"
    _save_checkpoint(
        ckpt, Mv1JunctionModel(**_HPARAMS), {"context_len": 150, "branch_len": 90}
    )

    model, _, windows = load_model(ckpt)

    assert windows == (150, 90)
    assert not model.training


def test_load_model_rejects_window_that_differs_from_training(tmp_path: Path) -> None:
    ckpt = tmp_path / "model.pt"
    _save_checkpoint(
        ckpt, Mv1JunctionModel(**_HPARAMS), {"context_len": 150, "branch_len": 100}
    )
    with pytest.raises(ValueError, match="context_len"):
        load_model(ckpt, argparse.Namespace(context_len=100, branch_len=None))


def test_channels_and_candidates() -> None:
    assert channels(one_hot("ACGTN", 7)) == "0123..."
    branches = {"A": {"coverage": 5}, "C": {"coverage": 1}, "T": {"coverage": 2}}
    assert candidates(branches) == ["A", "T"]


def test_golden_fixture_matches_dataset_encoding() -> None:
    """The committed golden inputs encode sequences as ``JunctionDataset`` does."""
    doc = json.loads(GOLDEN.read_text())
    meta = doc["meta"]
    assert meta["model_hparams"]["joint"] is False
    for case in doc["cases"]:
        ctx = case["context"][-meta["context_len"] :]
        assert case["context_channels"] == channels(
            one_hot(ctx, meta["context_len"])
        ), case["name"]
        for base, branch in case["branches"].items():
            assert case["branch_channels"][base] == channels(
                one_hot(branch["seq"], meta["branch_len"])
            )
        assert case["candidates"] == candidates(case["branches"]), case["name"]
        if len(case["candidates"]) >= 2:
            assert set(case["scores"]) == set(case["candidates"])
            best = max(case["candidates"], key=lambda b: case["scores"][b])
            assert case["choice"] == best, case["name"]
        else:
            assert case["choice"] is None


@pytest.mark.parametrize(
    "variant",
    [{}, {"n_blocks": 4, "residual": True}],
    ids=["plain", "residual_4_blocks"],
)
def test_exported_scorer_matches_pytorch(tmp_path: Path, variant: dict) -> None:
    """Export a small model and compare ONNX Runtime with PyTorch (export group only)."""
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    model = Mv1JunctionModel(**_HPARAMS, **variant).eval()
    out = tmp_path / "scorer.onnx"

    export_scorer(model, 30, 20, out)

    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    shapes = {i.name: i.shape for i in session.get_inputs()}
    assert shapes["context"][1:] == [4, 30]
    assert shapes["branch"][1:] == [4, 20]
    gen = torch.Generator().manual_seed(2)
    for batch in (1, 3):
        context, branch = _onehot_batch(gen, batch, 30), _onehot_batch(gen, batch, 20)
        got = session.run(None, {"context": context.numpy(), "branch": branch.numpy()})[
            0
        ]
        with torch.no_grad():
            expected = BranchScorer(model)(context, branch).numpy()
        assert abs(got - expected).max() < 1e-4


def test_exported_scorer_has_no_debug_metadata(tmp_path: Path) -> None:
    """No stack traces or local paths in the file; stripping again is a no-op."""
    pytest.importorskip("onnxscript")
    torch.manual_seed(0)
    out = tmp_path / "scorer.onnx"

    export_scorer(Mv1JunctionModel(**_HPARAMS).eval(), 30, 20, out)

    data = out.read_bytes()
    for needle in (b"/home/", b"stack_trace", b"pkg.torch", b".py"):
        assert needle not in data, needle
    strip_debug_metadata(out)
    assert out.read_bytes() == data


def test_committed_model_has_no_debug_metadata(tmp_path: Path) -> None:
    """The committed model is already stripped: stripping it changes nothing."""
    onnx_path = GOLDEN.parents[2] / "models" / "mv1_group_a_farthest.onnx"
    data = onnx_path.read_bytes()
    assert b"/home/" not in data
    assert b"stack_trace" not in data
    pytest.importorskip("onnx")
    copy = tmp_path / "model.onnx"
    copy.write_bytes(data)
    strip_debug_metadata(copy)
    assert copy.read_bytes() == data


def test_golden_fixture_matches_committed_model() -> None:
    """The fixture was built from the committed ONNX file (Rust tests use both)."""
    meta = json.loads(GOLDEN.read_text())["meta"]
    onnx = GOLDEN.parents[2] / "models" / "mv1_group_a_farthest.onnx"
    assert md5(onnx) == meta["onnx_md5"]


def _from_channels(desc: str) -> list[list[float]]:
    """Inverse of ``channels``: one-hot rows A, C, G, T from a column string."""
    rows = [[0.0] * len(desc) for _ in range(4)]
    for col, ch in enumerate(desc):
        if ch != ".":
            rows[int(ch)][col] = 1.0
    return rows


def test_committed_model_matches_golden_scores_in_onnx_runtime() -> None:
    """ONNX Runtime on the committed model reproduces the PyTorch scores in the fixture."""
    ort = pytest.importorskip("onnxruntime")
    doc = json.loads(GOLDEN.read_text())
    tol = doc["meta"]["tolerance"]
    session = ort.InferenceSession(
        str(GOLDEN.parents[2] / "models" / "mv1_group_a_farthest.onnx"),
        providers=["CPUExecutionProvider"],
    )
    max_diff, n_scores = 0.0, 0
    for case in doc["cases"]:
        cands = case["candidates"]
        if len(cands) < 2:
            continue
        context = np.array([_from_channels(case["context_channels"])] * len(cands))
        branch = np.array([_from_channels(case["branch_channels"][b]) for b in cands])
        got = session.run(
            None,
            {
                "context": context.astype(np.float32),
                "branch": branch.astype(np.float32),
            },
        )[0]
        want = np.array([case["scores"][b] for b in cands])
        max_diff = max(max_diff, float(np.abs(got - want).max()))
        n_scores += len(cands)
        assert cands[int(np.argmax(got))] == case["choice"], case["name"]
    print(f"onnxruntime: {n_scores} scores, max |onnxruntime - torch| = {max_diff:.3e}")
    assert n_scores == 88
    assert max_diff < tol, f"max |onnxruntime - torch| = {max_diff:.3e} > {tol}"
