"""CLI and end-to-end tests for --cov_mode, --cov_dropout, --joint and --no_rc
(REQ038-REQ041).

The bit-for-bit tests run ``train_model`` / ``evaluate_model`` once with the
current code and once with the model, dataset and branch scoring swapped for
the frozen copies in ``tests/legacy/``, and require identical weights,
metrics and predictions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl
import pytest
import torch

import training.evaluate as evaluate_mod
import training.train as train_mod
from data.dataset import BASES
from main import build_parser
from tests.helpers import make_junction_df
from tests.legacy import predictions_pre_variants
from tests.legacy.dataset_pre_variants import JunctionDataset as LegacyDataset
from tests.legacy.mv1_pre_variants import Mv1JunctionModel as LegacyMv1
from training.evaluate import evaluate_model
from training.train import model_variant, train_model

VARIANT_FLAG_DEFAULTS = {
    "cov_mode": "legacy",
    "cov_dropout": 0.0,
    "joint": False,
    "joint_ctx_len": 64,
    "joint_branch_len": 64,
    "no_rc": False,
}
NEW_MODEL_KWARGS = {
    "cov_mode": "legacy",
    "cov_dropout": 0.0,
    "joint": False,
    "joint_ctx_len": 64,
    "joint_branch_len": 64,
}
NEW_DATASET_KWARGS = {
    "cov_mode": "legacy",
    "rc_augment": True,
    "right_align_context": False,
}


def test_variant_flags_default_to_original_behaviour() -> None:
    """Without the new flags the parsed values mean the old setup."""
    args = build_parser().parse_args(["train"])
    for name, value in VARIANT_FLAG_DEFAULTS.items():
        assert getattr(args, name) == value, name
    assert model_variant(args) == {
        "cov_mode": "legacy",
        "cov_feat_dim": 6,
        "context_len": 100,
        "branch_len": 100,
        "right_align_context": False,
        "rc_augment": True,
        "cov_dropout": 0.0,
        "joint": False,
        "joint_ctx_len": 64,
        "joint_branch_len": 64,
    }


def test_variant_flags_parse() -> None:
    """Every new flag is accepted with the documented type."""
    args = build_parser().parse_args(
        [
            "train",
            "--cov_mode",
            "pair",
            "--cov_dropout",
            "0.25",
            "--joint",
            "--joint_ctx_len",
            "32",
            "--joint_branch_len",
            "48",
            "--no_rc",
        ]
    )
    assert (args.cov_mode, args.cov_dropout) == ("pair", 0.25)
    assert (args.joint, args.joint_ctx_len, args.joint_branch_len) == (True, 32, 48)
    assert args.no_rc is True


@pytest.mark.parametrize(
    "argv", [["--cov_mode", "both"], ["--cov_dropout", "x"], ["--joint_ctx_len", "1.5"]]
)
def test_invalid_variant_flag_values_are_rejected(argv: list[str]) -> None:
    """argparse rejects values outside the choices or of the wrong type."""
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train", *argv])


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            ["--cov_mode", "pair"],
            {"cov_mode": "pair", "cov_feat_dim": 4, "rc_augment": True},
        ),
        (["--cov_mode", "logit"], {"cov_mode": "logit", "cov_feat_dim": 4}),
        (["--no_cov", "--cov_mode", "pair"], {"cov_mode": "legacy", "cov_feat_dim": 0}),
        (["--no_rc"], {"rc_augment": False, "right_align_context": False}),
        (
            ["--joint", "--context_len", "150", "--joint_ctx_len", "40"],
            {
                "rc_augment": False,
                "right_align_context": True,
                "context_len": 40,
                "branch_len": 64,
            },
        ),
    ],
)
def test_model_variant_resolution(argv: list[str], expected: dict) -> None:
    """--no_cov wins over --cov_mode; --joint fixes the windows and drops RC."""
    variant = model_variant(build_parser().parse_args(["train", *argv]))
    assert {k: variant[k] for k in expected} == expected


def _tiny_args(tmp_path: Path, name: str, *extra: str) -> argparse.Namespace:
    """Arguments for a 2-epoch CPU run on synthetic data."""
    csv_path = tmp_path / "toy_training.csv"
    if not csv_path.exists():
        make_junction_df(40).write_csv(csv_path)
    return build_parser().parse_args(
        [
            "train",
            "--data_path",
            str(csv_path),
            "--ckpt_dir",
            str(tmp_path / name),
            "--epochs",
            "2",
            "--batch_size",
            "16",
            "--embed_dim",
            "8",
            "--hidden_dim",
            "8",
            "--device",
            "cpu",
            "--run_name",
            "variant",
            *extra,
        ]
    )


def _legacy_model(**kwargs: object) -> LegacyMv1:
    """Build the frozen MV1, requiring the new options to be at their defaults."""
    for key, value in NEW_MODEL_KWARGS.items():
        assert kwargs.pop(key, value) == value, key
    return LegacyMv1(**kwargs)


_legacy_model.from_hparams = LegacyMv1.from_hparams  # type: ignore[attr-defined]


def _legacy_dataset(*args: object, **kwargs: object) -> LegacyDataset:
    """Build the frozen dataset, requiring the new options to be at their defaults."""
    for key, value in NEW_DATASET_KWARGS.items():
        assert kwargs.pop(key, value) == value, key
    return LegacyDataset(*args, **kwargs)


def _legacy_score_branches(*args: object, **kwargs: object) -> list[dict[str, float]]:
    """The frozen branch scoring, requiring the new options to be at their defaults."""
    assert kwargs.pop("cov_mode", "legacy") == "legacy"
    assert kwargs.pop("right_align_context", False) is False
    return predictions_pre_variants.score_branches(*args, **kwargs)


def _use_legacy_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """Swap model, dataset and branch scoring for the pre-variant copies."""
    monkeypatch.setattr(train_mod, "Mv1JunctionModel", _legacy_model)
    monkeypatch.setattr(train_mod, "JunctionDataset", _legacy_dataset)
    monkeypatch.setattr(evaluate_mod, "Mv1JunctionModel", LegacyMv1)
    monkeypatch.setattr(evaluate_mod, "JunctionDataset", _legacy_dataset)
    monkeypatch.setattr(evaluate_mod, "score_branches", _legacy_score_branches)


def _run(args: argparse.Namespace) -> tuple[dict, dict, str, dict, str]:
    """Train, then evaluate the best checkpoint with predictions."""
    train_model(args)
    ckpt_dir = Path(args.ckpt_dir)
    (ckpt_path,) = ckpt_dir.glob("*_best.pt")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state"]
    metrics = json.loads((ckpt_dir / "variant_metrics.json").read_text())
    history = (ckpt_dir / "training_history.csv").read_text()
    out_json = ckpt_dir / "eval.json"
    result = evaluate_model(
        argparse.Namespace(
            model_path=str(ckpt_path),
            test_csv=args.data_path,
            output_json=str(out_json),
            device="cpu",
        )
    )
    predictions = (ckpt_dir / "eval_predictions.csv").read_text()
    return state, metrics, history, result, predictions


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--augment"],
        ["--no_cov", "--augment"],
        ["--augment", "--residual", "--batchnorm"],
    ],
)
def test_defaults_reproduce_pre_variant_code_bit_for_bit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str]
) -> None:
    """Same weights, metrics, history, eval JSON and predictions as before."""
    new = _run(_tiny_args(tmp_path, "new", *extra))
    with monkeypatch.context() as m:
        _use_legacy_code(m)
        old = _run(_tiny_args(tmp_path, "old", *extra))

    new_state, new_metrics, new_history, new_result, new_pred = new
    old_state, old_metrics, old_history, old_result, old_pred = old
    assert list(new_state) == list(old_state)
    assert all(torch.equal(new_state[k], old_state[k]) for k in old_state)
    for key in ("epochs_run", "best_epoch", "best_val", "final_train", "final_val"):
        assert new_metrics[key] == old_metrics[key], key
    assert new_history == old_history
    del new_result["checkpoint"], old_result["checkpoint"]
    assert new_result == old_result
    assert new_pred == old_pred


VARIANTS = {
    "pair": ["--cov_mode", "pair", "--augment"],
    "logit": ["--cov_mode", "logit", "--cov_dropout", "0.3"],
    "joint": [
        "--joint",
        "--augment",
        "--joint_ctx_len",
        "24",
        "--joint_branch_len",
        "16",
    ],
    "joint_pair": ["--joint", "--cov_mode", "pair", "--cov_dropout", "0.2"],
    "no_rc": ["--augment", "--no_rc"],
}


@pytest.mark.parametrize("name", list(VARIANTS))
def test_variant_trains_stores_hparams_and_evaluates(tmp_path: Path, name: str) -> None:
    """Each variant trains, its checkpoint rebuilds it, and the predictions'
    per-branch scores agree with the evaluation pairs."""
    args = _tiny_args(tmp_path, name, *VARIANTS[name])
    _, metrics, _, result, _ = _run(args)
    (ckpt_path,) = Path(args.ckpt_dir).glob("*_best.pt")
    hparams = torch.load(ckpt_path, map_location="cpu", weights_only=False)[
        "model_hparams"
    ]
    variant = model_variant(args)
    for key in (
        "cov_mode",
        "cov_dropout",
        "joint",
        "joint_ctx_len",
        "joint_branch_len",
    ):
        assert hparams[key] == variant[key], key
    assert hparams["cov_feat_dim"] == variant["cov_feat_dim"]
    assert metrics["config"]["no_rc"] == args.no_rc

    assert result["n_junctions"] == 40
    pred = pl.read_csv(Path(args.ckpt_dir) / "eval_predictions.csv")
    assert pred.columns[-4:] == [f"score_{b}" for b in BASES]
    known = pred.filter(pl.col("label_type") == "Known")
    # Two-branch junctions: the branch with the higher score is correct
    # exactly when the evaluation pair was classified correctly.
    agree = (known["predicted_branch"] == known["ground_truth"]).cast(pl.Int64)
    assert agree.to_list() == known["correct"].to_list()
    assert known["correct"].mean() == pytest.approx(result["junction_accuracy"])


def test_no_rc_halves_augmented_training_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--augment --no_rc builds 2 samples per pair instead of 4; --joint too."""
    sizes: dict[str, int] = {}
    real = train_mod.JunctionDataset

    def spy(*args: object, **kwargs: object) -> object:
        ds = real(*args, **kwargs)
        if kwargs.get("augment"):
            sizes[current] = len(ds)
        return ds

    monkeypatch.setattr(train_mod, "JunctionDataset", spy)
    for current, extra in [("rc", []), ("no_rc", ["--no_rc"]), ("joint", ["--joint"])]:
        train_model(_tiny_args(tmp_path, current, "--augment", "--epochs", "1", *extra))
    assert sizes["no_rc"] * 2 == sizes["rc"]
    assert sizes["joint"] == sizes["no_rc"]


def test_joint_with_freeze_context_encoder_is_an_error(tmp_path: Path) -> None:
    """The joint model has no context encoder to freeze."""
    args = _tiny_args(tmp_path, "freeze", "--joint", "--freeze_context_encoder")
    with pytest.raises(ValueError, match="freeze_context_encoder"):
        train_model(args)
