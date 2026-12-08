"""CLI and end-to-end tests for --cov_mode, --cov_dropout, --joint and --no_rc
(REQ038-REQ041).

The bit-for-bit tests run ``train_model`` / ``evaluate_model`` once with the
code in ``ml/`` and once with the model, dataset and branch scoring swapped for
the frozen copies in ``tests/legacy/``, and require identical weights,
metrics and predictions.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
import torch

import training.evaluate as evaluate_mod
import training.train as train_mod
from data.dataset import BASES
from main import build_parser
from models.mv1 import Mv1JunctionModel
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
    """Without the variant flags the parsed values are the defaults."""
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
    """Every variant flag is accepted with the documented type."""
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
        (["--no_cov"], {"cov_mode": "legacy", "cov_feat_dim": 0}),
        (["--no_rc"], {"rc_augment": False, "right_align_context": False}),
        (["--context_len", "150"], {"context_len": 150, "branch_len": 100}),
        (
            ["--joint", "--joint_ctx_len", "40"],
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
    """--joint fixes the windows and drops RC; unset lengths resolve to 100."""
    variant = model_variant(build_parser().parse_args(["train", *argv]))
    assert {k: variant[k] for k in expected} == expected


def test_window_length_flags_default_to_none() -> None:
    """None marks "not given"; model_variant resolves it to 100."""
    args = build_parser().parse_args(["train"])
    assert (args.context_len, args.branch_len) == (None, None)
    args = build_parser().parse_args(
        ["evaluate", "--model_path", "m", "--test_csv", "t"]
    )
    assert (args.context_len, args.branch_len) == (None, None)


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (
            ["--no_cov", "--cov_mode", "pair"],
            "--no_cov disables coverage, so --cov_mode pair",
        ),
        (
            ["--no_cov", "--cov_mode", "logit"],
            "--no_cov disables coverage, so --cov_mode logit",
        ),
        (
            ["--no_cov", "--cov_dropout", "0.2"],
            "--no_cov disables coverage, so --cov_dropout 0.2",
        ),
        (
            ["--joint", "--context_len", "150"],
            "--joint_ctx_len/--joint_branch_len; remove --context_len$",
        ),
        (["--joint", "--branch_len", "100"], "remove --branch_len$"),
        (
            ["--joint", "--context_len", "100", "--branch_len", "100"],
            "remove --context_len and --branch_len$",
        ),
    ],
)
def test_conflicting_flags_are_errors(
    tmp_path: Path, argv: list[str], message: str
) -> None:
    """Conflicting combinations fail in train before anything is written."""
    args = _tiny_args(tmp_path, "conflict", *argv)
    with pytest.raises(ValueError, match=message):
        model_variant(args)
    with pytest.raises(ValueError, match=message):
        train_model(args)
    assert not (tmp_path / "conflict").exists()


def test_no_cov_with_legacy_and_zero_dropout_still_trains(tmp_path: Path) -> None:
    """--no_cov alone (or with the default --cov_mode/--cov_dropout) is fine."""
    args = _tiny_args(
        tmp_path, "nocov", "--no_cov", "--cov_mode", "legacy", "--cov_dropout", "0"
    )
    train_model(args)
    (ckpt,) = (tmp_path / "nocov").glob("*_best.pt")
    assert torch.load(ckpt, weights_only=False)["model_hparams"]["cov_feat_dim"] == 0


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
    """Build the frozen MV1, requiring the variant options to be at their defaults."""
    for key, value in NEW_MODEL_KWARGS.items():
        assert kwargs.pop(key, value) == value, key
    return LegacyMv1(**kwargs)


_legacy_model.from_hparams = LegacyMv1.from_hparams  # type: ignore[attr-defined]


def _legacy_dataset(*args: object, **kwargs: object) -> LegacyDataset:
    """Build the frozen dataset, requiring the variant options to be at their defaults."""
    for key, value in NEW_DATASET_KWARGS.items():
        assert kwargs.pop(key, value) == value, key
    return LegacyDataset(*args, **kwargs)


def _legacy_score_branches(*args: object, **kwargs: object) -> list[dict[str, float]]:
    """The frozen branch scoring, requiring the variant options to be at their defaults."""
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
        [
            "--lr_schedule",
            "cosine",
            "--warmup_epochs",
            "3",
            "--n_blocks",
            "4",
            "--residual",
            "--no_cov",
            "--augment",
            "--context_len",
            "150",
        ],
    ],
)
def test_defaults_reproduce_pre_variant_code_bit_for_bit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str]
) -> None:
    """Same weights, metrics, history, eval JSON and predictions as the frozen copies."""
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


@pytest.mark.parametrize(
    "cov_argv",
    [["--cov_mode", "pair"], ["--cov_mode", "logit"], ["--no_cov"]],
    ids=["pair", "logit", "no_cov"],
)
def test_joint_with_coverage_modes(tmp_path: Path, cov_argv: list[str]) -> None:
    """--joint with pair, logit and no coverage: trains, evaluates, rebuilds."""
    args = _tiny_args(
        tmp_path,
        "joint",
        "--joint",
        "--joint_ctx_len",
        "24",
        "--joint_branch_len",
        "16",
        *cov_argv,
    )
    _, _, _, result, _ = _run(args)
    (ckpt_path,) = Path(args.ckpt_dir).glob("*_best.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hparams = ckpt["model_hparams"]
    variant = model_variant(args)
    assert hparams["joint"] is True
    assert (hparams["joint_ctx_len"], hparams["joint_branch_len"]) == (24, 16)
    assert hparams["cov_mode"] == variant["cov_mode"]
    assert hparams["cov_feat_dim"] == variant["cov_feat_dim"]

    rebuilt = Mv1JunctionModel.from_hparams(hparams)
    assert rebuilt.hparams() == hparams
    rebuilt.load_state_dict(ckpt["model_state"])
    assert hasattr(rebuilt, "joint_encoder") and not hasattr(rebuilt, "context_encoder")
    assert hasattr(rebuilt, "cov_weight") == (variant["cov_mode"] == "logit")

    pred = pl.read_csv(Path(args.ckpt_dir) / "eval_predictions.csv")
    known = pred.filter(pl.col("label_type") == "Known")
    agree = (known["predicted_branch"] == known["ground_truth"]).cast(pl.Int64)
    assert agree.to_list() == known["correct"].to_list()
    assert known["correct"].mean() == pytest.approx(result["junction_accuracy"])


def _eval_args(ckpt_path: Path, csv_path: str, **lengths: int) -> argparse.Namespace:
    """evaluate arguments as main.py parses them, with optional window lengths."""
    argv = [
        "evaluate",
        "--model_path",
        str(ckpt_path),
        "--test_csv",
        csv_path,
        "--device",
        "cpu",
    ]
    for name, value in lengths.items():
        argv += [f"--{name}", str(value)]
    return build_parser().parse_args(argv)


def _trained_checkpoint(tmp_path: Path, name: str, *extra: str) -> tuple[Path, str]:
    """Train a 1-epoch model and return its checkpoint and CSV path."""
    args = _tiny_args(tmp_path, name, "--epochs", "1", *extra)
    train_model(args)
    (ckpt_path,) = Path(args.ckpt_dir).glob("*_best.pt")
    return ckpt_path, args.data_path


@pytest.mark.parametrize(
    "lengths",
    [{"context_len": 24}, {"branch_len": 16}, {"context_len": 24, "branch_len": 16}],
)
def test_evaluate_joint_rejects_explicit_window_lengths(
    tmp_path: Path, lengths: dict
) -> None:
    """A joint checkpoint takes its windows only from model_hparams."""
    ckpt, csv = _trained_checkpoint(
        tmp_path,
        "joint",
        "--joint",
        "--joint_ctx_len",
        "24",
        "--joint_branch_len",
        "16",
    )
    with pytest.raises(ValueError, match="cannot be set for a --joint checkpoint"):
        evaluate_model(_eval_args(ckpt, csv, **lengths))


def test_evaluate_joint_uses_windows_from_hparams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the flags the dataset gets joint_ctx_len/joint_branch_len."""
    ckpt, csv = _trained_checkpoint(
        tmp_path,
        "joint",
        "--joint",
        "--joint_ctx_len",
        "24",
        "--joint_branch_len",
        "16",
    )
    seen: dict[str, object] = {}
    real = evaluate_mod.JunctionDataset

    def spy(*args: object, **kwargs: object) -> object:
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(evaluate_mod, "JunctionDataset", spy)
    assert evaluate_model(_eval_args(ckpt, csv))["n_junctions"] == 40
    assert (seen["context_len"], seen["branch_len"]) == (24, 16)
    assert seen["right_align_context"] is True


@pytest.mark.parametrize("name", ["context_len", "branch_len"])
def test_evaluate_rejects_length_different_from_training(
    tmp_path: Path, name: str
) -> None:
    """Non-joint: an explicit length must equal the stored training value."""
    ckpt, csv = _trained_checkpoint(tmp_path, "plain", "--context_len", "120")
    stored = torch.load(ckpt, map_location="cpu", weights_only=False)["config"]
    assert (stored["context_len"], stored["branch_len"]) == (120, 100)
    with pytest.raises(ValueError, match=f"--{name} 90 differs .* trained with"):
        evaluate_model(_eval_args(ckpt, csv, **{name: 90}))
    # The matching values are accepted.
    evaluate_model(_eval_args(ckpt, csv, context_len=120, branch_len=100))


def _spy_dataset_kwargs(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Record the keyword arguments evaluate passes to JunctionDataset."""
    seen: dict[str, object] = {}
    real = evaluate_mod.JunctionDataset

    def spy(*args: object, **kwargs: object) -> object:
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(evaluate_mod, "JunctionDataset", spy)
    return seen


def test_evaluate_without_length_flags_uses_stored_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Non-joint without the flags: the training values from checkpoint config."""
    ckpt, csv = _trained_checkpoint(tmp_path, "plain", "--context_len", "150")
    stored = torch.load(ckpt, map_location="cpu", weights_only=False)["config"]
    assert (stored["context_len"], stored["branch_len"]) == (150, 100)
    seen = _spy_dataset_kwargs(monkeypatch)
    with caplog.at_level("WARNING", logger=evaluate_mod.__name__):
        evaluate_model(_eval_args(ckpt, csv))
    assert (seen["context_len"], seen["branch_len"]) == (150, 100)
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_evaluate_explicit_flags_give_same_result_as_stored_config(
    tmp_path: Path,
) -> None:
    """Explicit matching flags and no flags evaluate identically."""
    ckpt, csv = _trained_checkpoint(tmp_path, "plain", "--context_len", "150")
    implicit = evaluate_model(_eval_args(ckpt, csv))
    explicit = evaluate_model(_eval_args(ckpt, csv, context_len=150, branch_len=100))
    assert implicit == explicit


def _strip_config(ckpt: Path, keys: tuple[str, ...] | None = None) -> Path:
    """Save a copy of ``ckpt`` without ``config`` (or without some of its keys)."""
    data = torch.load(ckpt, map_location="cpu", weights_only=False)
    if keys is None:
        del data["config"]
    else:
        for key in keys:
            del data["config"][key]
    out = ckpt.with_name("stripped_" + ckpt.name)
    torch.save(data, out)
    return out


def test_evaluate_checkpoint_without_config_defaults_to_100_with_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """No provenance config: 100 for both, and a warning naming both."""
    ckpt, csv = _trained_checkpoint(tmp_path, "plain", "--context_len", "150")
    old = _strip_config(ckpt)
    seen = _spy_dataset_kwargs(monkeypatch)
    with caplog.at_level("WARNING", logger=evaluate_mod.__name__):
        evaluate_model(_eval_args(old, csv))
    assert (seen["context_len"], seen["branch_len"]) == (100, 100)
    (warning,) = [r for r in caplog.records if r.levelname == "WARNING"]
    assert "context_len/branch_len" in warning.getMessage()
    assert "default 100" in warning.getMessage()

    # Explicit flags are taken as given, with nothing to check against.
    caplog.clear()
    with caplog.at_level("WARNING", logger=evaluate_mod.__name__):
        evaluate_model(_eval_args(old, csv, context_len=150, branch_len=100))
    assert (seen["context_len"], seen["branch_len"]) == (150, 100)
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_evaluate_config_missing_one_length_defaults_only_that_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A config without branch_len: context_len from config, branch_len 100."""
    ckpt, csv = _trained_checkpoint(tmp_path, "plain", "--context_len", "150")
    partial = _strip_config(ckpt, ("branch_len",))
    seen = _spy_dataset_kwargs(monkeypatch)
    with caplog.at_level("WARNING", logger=evaluate_mod.__name__):
        evaluate_model(_eval_args(partial, csv))
    assert (seen["context_len"], seen["branch_len"]) == (150, 100)
    (warning,) = [r for r in caplog.records if r.levelname == "WARNING"]
    assert "does not store branch_len;" in warning.getMessage()


def test_evaluate_cli_warning_goes_to_stderr(tmp_path: Path) -> None:
    """main.py evaluate prints the fallback warning on stderr."""
    ckpt, csv = _trained_checkpoint(tmp_path, "plain")
    old = _strip_config(ckpt)
    main_py = Path(__file__).resolve().parents[2] / "main.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(main_py),
            "evaluate",
            "--model_path",
            str(old),
            "--test_csv",
            csv,
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=main_py.parent,
    )
    assert "[WARNING]" in proc.stderr
    assert "does not store context_len/branch_len" in proc.stderr
    assert "does not store" not in proc.stdout
