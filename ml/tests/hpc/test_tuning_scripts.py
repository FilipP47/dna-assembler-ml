"""Tests for the tuning sweep scripts in experiments/hpc (REQ043).

Covers tuning_sets.tsv parsing (including the per-row train_data/test_data
columns), the array-index mapping and data directory checks of tasks/tune.sh,
the flag matching and run checks of verify_tuning.py on synthetic result
directories, and both aggregate_tuning.py tables.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

from main import build_parser
from training.provenance import run_config
from training.train import DEFAULT_BRANCH_LEN, DEFAULT_CONTEXT_LEN, model_variant

HPC = Path(__file__).resolve().parents[3] / "experiments" / "hpc"


def _load(name: str) -> ModuleType:
    """Import a script from experiments/hpc by path."""
    spec = importlib.util.spec_from_file_location(name, HPC / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look the module up while defining
    spec.loader.exec_module(module)
    return module


verify = _load("verify_tuning")
aggregate = _load("aggregate_tuning")
SETS = verify.read_tuning_sets()

GLASSER = [
    "base",
    "cos150",
    "cos150_w2",
    "cos150_w4",
    "cos150_deep_res",
    "cos300_deep_res",
    "cos150_deep6_res",
    "cos150_deep_res_w2",
    "cos150_deep_res_bn",
]
H32 = [
    "h32_ctrl",
    "h32_noaug",
    "h32_no_rc",
    "h32_cov_pair",
    "h32_cov_logit",
    "h32_joint",
    "h32_joint_cov_logit",
]
# h32_confirm row -> (h32_variants row with the same flags, data prefix).
CONFIRM = {
    "a_random_ctrl": ("h32_ctrl", "group_a/random"),
    "a_random_no_rc": ("h32_no_rc", "group_a/random"),
    "b_farthest_ctrl": ("h32_ctrl", "group_b/farthest"),
    "b_farthest_no_rc": ("h32_no_rc", "group_b/farthest"),
    "b_random_ctrl": ("h32_ctrl", "group_b/random"),
    "b_random_no_rc": ("h32_no_rc", "group_b/random"),
    "a_random_noaug": ("h32_noaug", "group_a/random"),
    "b_farthest_noaug": ("h32_noaug", "group_b/farthest"),
    "b_random_noaug": ("h32_noaug", "group_b/random"),
}
ALL_SETS = ["glasser", "h32_variants", "h32_confirm"]
TSV_HEADER = "set\tname\ttrain_flags\teval_flags\ttrain_data\ttest_data\n"


# --- tuning_sets.tsv ---------------------------------------------------------


def test_tsv_sets_and_order() -> None:
    """Three sets with the configurations in array order."""
    assert list(SETS) == ALL_SETS
    assert [c.name for c in SETS["glasser"]] == GLASSER
    assert [c.name for c in SETS["h32_variants"]] == H32
    assert [c.name for c in SETS["h32_confirm"]] == list(CONFIRM)


def test_tsv_data_columns() -> None:
    """glasser/h32_variants keep group_a farthest; h32_confirm rows set their own."""
    for set_name in ("glasser", "h32_variants"):
        for cfg in SETS[set_name]:
            assert (cfg.train_data, cfg.test_data) == (
                "group_a/farthest_train",
                "group_a/farthest_test",
            )
    for cfg in SETS["h32_confirm"]:
        twin, data = CONFIRM[cfg.name]
        src = _cfg("h32_variants", twin)
        assert (cfg.train_flags, cfg.eval_flags) == (src.train_flags, src.eval_flags)
        assert (cfg.train_data, cfg.test_data) == (f"{data}_train", f"{data}_test")


def test_glasser_rows_carry_the_former_common_flags() -> None:
    """--context_len 150 --no_cov --augment moved into every glasser row."""
    for cfg in SETS["glasser"]:
        assert cfg.train_flags[:4] == ["--context_len", "150", "--no_cov", "--augment"]
        assert cfg.eval_flags == ["--context_len", "150"]


@pytest.mark.parametrize("set_name", ALL_SETS)
def test_every_row_is_a_valid_training_and_eval_setup(set_name: str) -> None:
    """Rows parse with main.py, pass model_variant and give compatible eval flags."""
    for cfg in SETS[set_name]:
        args = build_parser().parse_args(["train", *cfg.train_flags])
        variant = model_variant(args)  # raises on conflicting flags
        eval_args = build_parser().parse_args(
            ["evaluate", "--model_path", "m", "--test_csv", "t", *cfg.eval_flags]
        )
        if variant["joint"]:
            # A joint checkpoint rejects explicit window lengths in evaluate.
            assert (eval_args.context_len, eval_args.branch_len) == (None, None)
        else:
            # Explicit, as in eval_zero_shot.sh; evaluate checks it against config.
            assert eval_args.context_len == variant["context_len"]
            assert eval_args.branch_len in (None, variant["branch_len"])
        expected = verify.expected_config(cfg.train_flags)
        assert expected["joint"] == variant["joint"]


def test_h32_joint_rows_use_the_default_branch_len() -> None:
    """BL = the training default --branch_len (100), not the joint default 64."""
    joint = [c for c in SETS["h32_variants"] if "--joint" in c.train_flags]
    assert [c.name for c in joint] == ["h32_joint", "h32_joint_cov_logit"]
    for cfg in joint:
        flags = cfg.train_flags
        assert flags[flags.index("--joint_branch_len") + 1] == str(DEFAULT_BRANCH_LEN)
        assert flags[flags.index("--joint_ctx_len") + 1] == "150"
        assert "--context_len" not in flags and cfg.eval_flags == []


def test_flag_spec_defaults_match_main_py() -> None:
    """verify_tuning.py's stdlib flag table agrees with the real parser."""
    args = vars(build_parser().parse_args(["train"]))
    for key, (kind, default) in verify.FLAG_SPECS.items():
        if key == "no_cov":
            assert args["use_cov"] is (not default)
        elif key == "context_len":
            assert args[key] is None and default == DEFAULT_CONTEXT_LEN
        else:
            assert args[key] == default, key
            assert isinstance(args[key], kind), key


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("set\tname\ttrain\teval\n", "unexpected header"),
        ("set\tname\ttrain_flags\teval_flags\n", "unexpected header"),
        (TSV_HEADER + "g\ta\t--epochs 1\n", "expected 4-6"),
        (TSV_HEADER + "g\ta\t\t\tx_train\tx_test\textra\n", "expected 4-6"),
        (TSV_HEADER + "g\ta\t\t\ng\ta\t\t\n", "duplicate"),
        (TSV_HEADER + "g\ta\t\t\t/abs/train\t\n", "not a path relative"),
        (TSV_HEADER + "g\ta\t\t\t\t../x_test\n", "not a path relative"),
        (TSV_HEADER + "g\ta\t\t\tgroup_b//x\t\n", "not a path relative"),
    ],
)
def test_tsv_errors(tmp_path: Path, text: str, match: str) -> None:
    """Bad header, column count, duplicate names and data paths are errors."""
    path = tmp_path / "sets.tsv"
    path.write_text(text)
    with pytest.raises(ValueError, match=match):
        verify.read_tuning_sets(path)


def test_tsv_empty_eval_column_and_comments(tmp_path: Path) -> None:
    """An empty last column is an empty flag list; '#' lines are skipped."""
    path = tmp_path / "sets.tsv"
    path.write_text(TSV_HEADER + "# note\ng\ta\t--joint\t\n")
    (cfg,) = verify.read_tuning_sets(path)["g"]
    assert (cfg.name, cfg.train_flags, cfg.eval_flags) == ("a", ["--joint"], [])


@pytest.mark.parametrize(
    ("row", "train", "test"),
    [
        ("g\ta\t\t", "group_a/farthest_train", "group_a/farthest_test"),
        ("g\ta\t\t\t\t", "group_a/farthest_train", "group_a/farthest_test"),
        (
            "g\ta\t\t\tgroup_b/random_train",
            "group_b/random_train",
            "group_a/farthest_test",
        ),
        (
            "g\ta\t\t\t\tgroup_b/random_test",
            "group_a/farthest_train",
            "group_b/random_test",
        ),
    ],
    ids=["4_columns", "empty", "train_only", "test_only"],
)
def test_tsv_data_defaults(tmp_path: Path, row: str, train: str, test: str) -> None:
    """Missing or empty train_data/test_data fall back to group_a farthest."""
    path = tmp_path / "sets.tsv"
    path.write_text(TSV_HEADER + row + "\n")
    (cfg,) = verify.read_tuning_sets(path)["g"]
    assert (cfg.train_data, cfg.test_data) == (train, test)


def test_expected_config_parsing() -> None:
    """Flags override defaults; context_len only for non-joint; smoke overrides."""
    plain = verify.expected_config(["--epochs", "150", "--no_cov", "--width_mult", "2"])
    assert (plain["epochs"], plain["no_cov"], plain["width_mult"]) == (150, True, 2.0)
    assert plain["context_len"] == 100 and "joint_ctx_len" not in plain
    joint = verify.expected_config(["--joint", "--joint_branch_len", "100"], smoke=True)
    assert "context_len" not in joint
    assert (joint["joint_ctx_len"], joint["joint_branch_len"]) == (64, 100)
    assert (joint["epochs"], joint["early_stop"], joint["warmup_epochs"]) == (2, 2, 0)
    with pytest.raises(ValueError, match="not known"):
        verify.expected_config(["--lr", "0.1"])
    with pytest.raises(ValueError, match="no value"):
        verify.expected_config(["--epochs"])


# --- array index mapping -----------------------------------------------------


def test_task_index_mapping() -> None:
    """cfg = (idx-1) % N, seed = SEEDS[(idx-1) // N]; out of range is an error."""
    assert [verify.task_index(7, i) for i in (1, 7, 8, 14, 15, 21)] == [
        (0, 42),
        (6, 42),
        (0, 123),
        (6, 123),
        (0, 7),
        (6, 7),
    ]
    for bad in (0, 22):
        with pytest.raises(ValueError):
            verify.task_index(7, bad)


def _tune_sh(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run tasks/tune.sh with DRY_RUN=1 and the given extra environment."""
    base = {
        k: v for k, v in os.environ.items() if k not in ("TUNE_SET", "SLURM_SUBMIT_DIR")
    }
    return subprocess.run(
        ["bash", str(HPC / "tasks" / "tune.sh")],
        env={**base, "DRY_RUN": "1", **env},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("set_name", ALL_SETS)
def test_tune_sh_dry_run_matches_python_mapping(set_name: str) -> None:
    """Every array index of tune.sh names the run and data task_index predicts."""
    configs = SETS[set_name]
    for task_id in range(1, 3 * len(configs) + 1):
        res = _tune_sh({"TUNE_SET": set_name, "SLURM_ARRAY_TASK_ID": str(task_id)})
        assert res.returncode == 0, res.stderr
        ci, seed = verify.task_index(len(configs), task_id)
        cfg = configs[ci]
        header, train, first_eval = res.stdout.splitlines()[:3]
        assert header.endswith(f"run_name={cfg.name}_s{seed}")
        assert train.endswith(" ".join(cfg.train_flags))
        assert f"--seed {seed} " in train
        assert f"--data_path {HPC.parents[1]}/data/training/{cfg.train_data} " in train
        assert (
            f" --test_csv {HPC.parents[1]}/data/training/{cfg.test_data}/" in first_eval
        )


def test_h32_confirm_index_mapping() -> None:
    """N=9: seed 42 = 1-9, 123 = 10-18, 7 = 19-27, rows in TSV order."""
    names = list(CONFIRM)
    for task_id in range(1, 28):
        res = _tune_sh({"TUNE_SET": "h32_confirm", "SLURM_ARRAY_TASK_ID": str(task_id)})
        seed = (42, 123, 7)[(task_id - 1) // 9]
        name = names[(task_id - 1) % 9]
        assert res.stdout.splitlines()[0].endswith(f"run_name={name}_s{seed}")
    assert _tune_sh({"TUNE_SET": "h32_confirm", "SLURM_ARRAY_TASK_ID": "28"}).returncode


def _fake_repo(tmp_path: Path, train: bool = True, test_csvs: int | None = 2) -> Path:
    """A git checkout with group_b/farthest_{train,test} in some state.

    Args:
        tmp_path: Pytest temporary directory.
        train: Create the training directory.
        test_csvs: CSVs in the test directory; ``None``: no test directory.

    Returns:
        The repo root (pass it as SLURM_SUBMIT_DIR).
    """
    repo = tmp_path / "repo"
    data = repo / "data" / "training" / "group_b"
    data.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    if train:
        (data / "farthest_train").mkdir()
    if test_csvs is not None:
        (data / "farthest_test").mkdir()
        for i in range(test_csvs):
            (data / "farthest_test" / f"GCF_{i}_training.csv").write_text("x\n")
    return repo


@pytest.mark.parametrize(
    ("train", "test_csvs", "message"),
    [
        (False, 2, "training directory"),
        (True, None, "test directory"),
        (True, 0, "no test CSVs"),
    ],
    ids=["no_train_dir", "no_test_dir", "empty_test_dir"],
)
def test_tune_sh_checks_data_dirs_before_training(
    tmp_path: Path, train: bool, test_csvs: int | None, message: str
) -> None:
    """Missing data directories stop the task; DRY_RUN only warns."""
    repo = _fake_repo(tmp_path, train, test_csvs)
    env = {
        "TUNE_SET": "h32_confirm",
        "SLURM_ARRAY_TASK_ID": "3",
        "SLURM_SUBMIT_DIR": str(repo),
    }
    res = _tune_sh({**env, "DRY_RUN": "0"})
    assert res.returncode == 1
    assert "tune.sh:" in res.stderr and message in res.stderr
    assert "(checked before training)" in res.stderr and res.stdout == ""
    dry = _tune_sh(env)
    assert dry.returncode == 0 and f"# warning: {message}" in dry.stderr


def test_tune_sh_dry_run_evaluates_every_test_csv(tmp_path: Path) -> None:
    """One evaluate command per CSV of the row's test directory."""
    repo = _fake_repo(tmp_path, test_csvs=3)
    res = _tune_sh(
        {
            "TUNE_SET": "h32_confirm",
            "SLURM_ARRAY_TASK_ID": "12",
            "SLURM_SUBMIT_DIR": str(repo),
        }
    )
    assert res.returncode == 0 and res.stderr == ""
    header, train, *evals = res.stdout.splitlines()
    assert header.endswith("run_name=b_farthest_ctrl_s123")
    assert f"--data_path {repo}/data/training/group_b/farthest_train " in train
    test_dir = repo / "data" / "training" / "group_b" / "farthest_test"
    assert [e.split("--test_csv ")[1].split()[0] for e in evals] == [
        str(test_dir / f"GCF_{i}_training.csv") for i in range(3)
    ]
    assert f"{repo}/results/tuning/b_farthest_ctrl_s123/eval/GCF_0.json" in evals[0]


@pytest.mark.parametrize(
    "env",
    [
        {"SLURM_ARRAY_TASK_ID": "1"},
        {"TUNE_SET": "nope", "SLURM_ARRAY_TASK_ID": "1"},
        {"TUNE_SET": "h32_variants", "SLURM_ARRAY_TASK_ID": "22"},
        {"TUNE_SET": "h32_variants", "SLURM_ARRAY_TASK_ID": "0"},
        {"TUNE_SET": "h32_variants"},
    ],
)
def test_tune_sh_rejects_bad_set_or_index(env: dict[str, str]) -> None:
    """Missing/unknown TUNE_SET and indices outside 1..N*3 exit non-zero."""
    res = _tune_sh(env)
    assert res.returncode != 0 and "tune.sh:" in res.stderr


def test_tune_sh_smoke_dry_run_uses_smoke_dir() -> None:
    """SMOKE=1 appends the 2-epoch overrides and writes under results/tuning_smoke."""
    res = _tune_sh(
        {"TUNE_SET": "h32_variants", "SLURM_ARRAY_TASK_ID": "6", "SMOKE": "1"}
    )
    train = res.stdout.splitlines()[1]
    assert "/results/tuning_smoke/h32_joint_s42/checkpoints" in train
    assert train.endswith("--epochs 2 --early_stop 2 --warmup_epochs 0")


# --- verify_tuning.py on synthetic runs --------------------------------------


@pytest.fixture(autouse=True)
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data/training tree with 10 test CSVs per test_data of the TSV.

    verify_tuning.py counts the expected eval files there; the fixture points
    its default ``DATA_ROOT`` at the tree.
    """
    root = tmp_path / "data_training"
    for test_data in {c.test_data for cfgs in SETS.values() for c in cfgs}:
        (root / test_data).mkdir(parents=True)
        for i in range(10):
            (root / test_data / f"GCF_{i}_training.csv").write_text("x\n")
    monkeypatch.setattr(verify, "DATA_ROOT", root)
    return root


def _config(cfg: verify.TuningConfig, seed: int, smoke: bool = False) -> dict:
    """The config train_model records for this row (as main.py would)."""
    extra = (
        ["--epochs", "2", "--early_stop", "2", "--warmup_epochs", "0"] if smoke else []
    )
    args = build_parser().parse_args(
        [
            "train",
            "--data_path",
            f"/x/data/training/{cfg.train_data}",
            "--seed",
            str(seed),
            *cfg.train_flags,
            *extra,
        ]
    )
    variant = model_variant(args)
    if not variant["joint"]:
        args.context_len, args.branch_len = (
            variant["context_len"],
            variant["branch_len"],
        )
    return run_config(args)


def _make_run(
    root: Path,
    cfg: verify.TuningConfig,
    seed: int,
    *,
    n_files: int = 10,
    commit: str = "abc1234def",
    dirty: bool = False,
    smoke: bool = False,
    config_edit: dict | None = None,
    acc: float = 0.6,
    total: int = 6345,
    baseline_acc: float = 0.5,
) -> Path:
    """Write a complete, consistent run directory.

    With 10 eval files the junction counts add up to ``total`` (6345 is the
    group_a farthest test set); otherwise every file has 50 junctions.
    """
    run = root / f"{cfg.name}_s{seed}"
    (run / "eval").mkdir(parents=True)
    (run / "checkpoints").mkdir()
    sizes = (
        [634] * (n_files - 1) + [total - 634 * (n_files - 1)]
        if n_files == 10
        else [50] * n_files
    )
    for i, n in enumerate(sizes):
        n_ok = round(acc * n)
        n_base = round(baseline_acc * n)
        (run / "eval" / f"GCF_{i}.json").write_text(
            json.dumps(
                {
                    "checkpoint": f"/x/{run.name}/checkpoints/mv1_siamese_cnn_{run.name}_best.pt",
                    "git_commit": commit,
                    "eval_csv": f"/x/data/training/{cfg.test_data}/GCF_{i}_training.csv",
                    "junction_accuracy": n_ok / n,
                    "n_junctions": n,
                }
            )
        )
        with (run / "eval" / f"GCF_{i}_predictions.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["junction_id", "correct", "baseline_correct"])
            for j in range(n):
                w.writerow([j, int(j < n_ok), int(j < n_base)])
            w.writerow([n, "", ""])  # an Ambiguous junction
    config = {**_config(cfg, seed, smoke), **(config_edit or {})}
    for key, value in (config_edit or {}).items():
        if value is None:
            del config[key]
    epochs = verify.expected_config(cfg.train_flags, smoke)["epochs"]
    (run / "checkpoints" / f"{run.name}_metrics.json").write_text(
        json.dumps(
            {
                "best_epoch": 1,
                "git_commit": commit,
                "git_dirty": dirty,
                "config": config,
            }
        )
    )
    (run / "checkpoints" / "training_history.csv").write_text(
        "epoch\n" + "".join(f"{e}\n" for e in range(1, epochs + 1))
    )
    torch.save(
        {"config": config}, run / "checkpoints" / f"mv1_siamese_cnn_{run.name}_best.pt"
    )
    return run


def _log(logs: Path, run_name: str, host: str, gpu: str) -> None:
    """Write a tune_array.sh log with the key=value environment lines."""
    logs.mkdir(exist_ok=True)
    (logs / f"tune_1_{run_name}.out").write_text(
        f"hostname={host}\ngpu={gpu}\ntune_set=x\nrun_name={run_name}\n[12:00] Task 1\n"
    )


H32_GPU = "NVIDIA RTX PRO 6000 Blackwell"


def _cfg(set_name: str, name: str) -> verify.TuningConfig:
    return next(c for c in SETS[set_name] if c.name == name)


def test_verify_accepts_consistent_runs_and_reports_missing_as_info(
    tmp_path: Path,
) -> None:
    """Correct runs pass; absent (config, seed) runs are INFO, not errors."""
    logs = tmp_path / "logs"
    for name in ("h32_ctrl", "h32_joint", "h32_cov_pair"):
        run = _make_run(tmp_path / "res", _cfg("h32_variants", name), 42)
        _log(logs, run.name, "h32", H32_GPU)
    reports, infos = verify.verify(
        "h32_variants", tmp_path / "res", commit="abc12", logs_dir=logs
    )
    assert [r.name for r in reports] == [
        "h32_ctrl_s42",
        "h32_cov_pair_s42",
        "h32_joint_s42",
    ]
    assert all(not r.problems for r in reports), [r.problems for r in reports]
    assert len(infos) == 7 * 3 - 3 and all(
        i.startswith("INFO: brak przebiegu") for i in infos
    )
    assert (
        verify.main(
            [
                "--set",
                "h32_variants",
                "--root",
                str(tmp_path / "res"),
                "--logs",
                str(logs),
            ]
        )
        == 0
    )


@pytest.mark.parametrize(
    ("name", "edit", "message"),
    [
        (
            "h32_cov_logit",
            {"cov_mode": "pair"},
            "config cov_mode='pair', oczekiwano 'logit'",
        ),
        ("h32_no_rc", {"no_rc": False}, "config no_rc=False, oczekiwano True"),
        ("h32_noaug", {"augment": True}, "config augment=True"),
        ("h32_ctrl", {"context_len": 100}, "config context_len=100, oczekiwano 150"),
        (
            "h32_joint",
            {"joint_branch_len": 64},
            "config joint_branch_len=64, oczekiwano 100",
        ),
        ("h32_ctrl", {"n_blocks": 3}, "config n_blocks=3"),
        ("h32_ctrl", {"seed": 7}, "config seed=7"),
        ("h32_cov_pair", {"cov_mode": None}, "config bez klucza cov_mode"),
    ],
)
def test_verify_flags_mismatch(
    tmp_path: Path, name: str, edit: dict, message: str
) -> None:
    """A stored flag that differs from the TSV is a problem."""
    _make_run(tmp_path, _cfg("h32_variants", name), 42, config_edit=edit)
    reports, _ = verify.verify("h32_variants", tmp_path, logs_dir=tmp_path / "none")
    (rep,) = reports
    assert any(message in p for p in rep.problems), rep.problems
    assert verify.main(["--set", "h32_variants", "--root", str(tmp_path)]) == 1


def test_verify_joint_ignores_context_len(tmp_path: Path) -> None:
    """Joint runs record context_len=None; it is not compared."""
    run = _make_run(
        tmp_path / "res",
        _cfg("h32_variants", "h32_joint"),
        123,
        config_edit={"context_len": None},
    )
    _log(tmp_path / "logs", run.name, "h32", H32_GPU)
    (rep,), _ = verify.verify(
        "h32_variants", tmp_path / "res", logs_dir=tmp_path / "logs"
    )
    assert rep.problems == []


@pytest.mark.parametrize("smoke", [False, True], ids=["full", "smoke"])
def test_verify_missing_log_is_problem_for_h32_info_for_glasser(
    tmp_path: Path, smoke: bool
) -> None:
    """No tune_*.out with the run_name: a problem on h32, INFO on glasser."""
    n_files = 1 if smoke else 10
    missing = "wezel/GPU niesprawdzone (brak logu tune_*.out z run_name)"
    _make_run(
        tmp_path / "h32",
        _cfg("h32_variants", "h32_ctrl"),
        42,
        n_files=n_files,
        smoke=smoke,
    )
    reports, _ = verify.verify(
        "h32_variants", tmp_path / "h32", smoke=smoke, logs_dir=tmp_path / "none"
    )
    rep = next(r for r in reports if r.name == "h32_ctrl_s42")
    assert rep.problems == [missing]
    assert rep.infos == []

    _make_run(
        tmp_path / "gl", _cfg("glasser", "base"), 42, n_files=n_files, smoke=smoke
    )
    reports, _ = verify.verify(
        "glasser", tmp_path / "gl", smoke=smoke, logs_dir=tmp_path / "none"
    )
    rep = next(r for r in reports if r.name == "base_s42")
    assert rep.problems == []
    assert rep.infos == [missing]


def test_verify_accepts_pre_variant_glasser_config(tmp_path: Path) -> None:
    """glasser runs predate cov_mode/joint/...; missing default keys are fine."""
    drop = dict.fromkeys(verify.VARIANT_KEYS)
    _make_run(tmp_path, _cfg("glasser", "cos150_deep_res_bn"), 7, config_edit=drop)
    (rep,), _ = verify.verify("glasser", tmp_path, logs_dir=tmp_path / "none")
    assert rep.problems == []
    assert any("wezel/GPU niesprawdzone" in i for i in rep.infos)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_files": 9}, "9 plikow JSON zamiast 10"),
        ({"dirty": True}, "git_dirty=True"),
        ({"commit": "fff0000"}, "!= abc"),
    ],
)
def test_verify_run_level_problems(tmp_path: Path, kwargs: dict, message: str) -> None:
    """Eval file count, dirty tree and commit prefix are checked."""
    _make_run(tmp_path, _cfg("glasser", "base"), 42, **kwargs)
    (rep,), _ = verify.verify(
        "glasser", tmp_path, commit="abc", logs_dir=tmp_path / "none"
    )
    assert any(message in p for p in rep.problems), rep.problems


def test_verify_json_vs_predictions(tmp_path: Path) -> None:
    """Accuracy from JSON must equal the predictions within 0.01 pp."""
    run = _make_run(tmp_path, _cfg("glasser", "base"), 42)
    f = run / "eval" / "GCF_0.json"
    j = json.loads(f.read_text())
    j["junction_accuracy"] = 0.9
    f.write_text(json.dumps(j))
    (rep,), _ = verify.verify("glasser", tmp_path, logs_dir=tmp_path / "none")
    assert any(p.startswith("JSON") for p in rep.problems)


def test_verify_epochs_without_early_stop(tmp_path: Path) -> None:
    """With early_stop >= epochs the run must last all epochs."""
    run = _make_run(tmp_path, _cfg("glasser", "cos150"), 42)
    (run / "checkpoints" / "training_history.csv").write_text("epoch\n1\n2\n")
    (rep,), _ = verify.verify("glasser", tmp_path, logs_dir=tmp_path / "none")
    assert any("2 epok zamiast 150" in p for p in rep.problems)


@pytest.mark.parametrize(
    ("set_name", "host", "gpu", "message"),
    [
        (
            "h32_variants",
            "glasser",
            "NVIDIA RTX PRO 6000",
            "wezel glasser, oczekiwano h32",
        ),
        ("h32_variants", "h32", "NVIDIA A100", "GPU 'NVIDIA A100'"),
        ("glasser", "h32", "NVIDIA A100", "wezel h32, oczekiwano glasser"),
    ],
)
def test_verify_node_and_gpu(
    tmp_path: Path, set_name: str, host: str, gpu: str, message: str
) -> None:
    """The node (and on h32 the GPU) recorded in the log must match the set."""
    cfg = SETS[set_name][0]
    run = _make_run(tmp_path / "res", cfg, 42)
    _log(tmp_path / "logs", run.name, host, gpu)
    (rep,), _ = verify.verify(set_name, tmp_path / "res", logs_dir=tmp_path / "logs")
    assert any(message in p for p in rep.problems), rep.problems


def test_verify_smoke(tmp_path: Path) -> None:
    """--smoke: seed 42 per config, JSON + predictions present, smoke flags."""
    root = tmp_path / "tuning_smoke"
    logs = tmp_path / "logs"
    for cfg in SETS["h32_variants"][:-1]:
        run = _make_run(root, cfg, 42, n_files=1, smoke=True)
        _log(logs, run.name, "h32", H32_GPU)
    reports, infos = verify.verify(
        "h32_variants", root, commit="abc", smoke=True, logs_dir=logs
    )
    assert infos == []
    by_name = {r.name: r.problems for r in reports}
    assert all(not p for n, p in by_name.items() if n != "h32_joint_cov_logit_s42"), (
        by_name
    )
    assert by_name["h32_joint_cov_logit_s42"] == ["brak przebiegu smoke"]

    # Full-length flags in a smoke dir are a mismatch.
    run = _make_run(root, SETS["h32_variants"][-1], 42, n_files=1)
    _log(logs, run.name, "h32", H32_GPU)
    (*_, last), _ = verify.verify("h32_variants", root, smoke=True, logs_dir=logs)
    assert any("config epochs=150, oczekiwano 2" in p for p in last.problems)


def test_verify_smoke_reports_provenance(tmp_path: Path) -> None:
    """--smoke fills commit, git_dirty, best epoch and node like the full mode."""
    run = _make_run(
        tmp_path / "res", _cfg("h32_variants", "h32_joint"), 42, n_files=1, smoke=True
    )
    _log(tmp_path / "logs", run.name, "h32", H32_GPU)
    reports, _ = verify.verify(
        "h32_variants",
        tmp_path / "res",
        commit="abc1",
        smoke=True,
        logs_dir=tmp_path / "logs",
    )
    rep = next(r for r in reports if r.name == run.name)
    assert rep.problems == []
    assert (rep.commit, rep.dirty, rep.host) == ("abc1234def", False, "h32")
    assert (rep.best, rep.epochs_run, rep.n_files, rep.n_junctions) == (1, 2, 1, 50)


@pytest.mark.parametrize(
    ("kwargs", "log", "message"),
    [
        ({"dirty": True}, ("h32", H32_GPU), "git_dirty=True"),
        ({"commit": "fff0000"}, ("h32", H32_GPU), "commit fff0000 != abc"),
        ({}, ("glasser", H32_GPU), "wezel glasser, oczekiwano h32"),
        ({}, ("h32", "NVIDIA A100"), "GPU 'NVIDIA A100'"),
        ({}, None, "wezel/GPU niesprawdzone"),
    ],
    ids=["dirty", "commit", "node", "gpu", "no_log"],
)
def test_verify_smoke_checks_commit_dirty_and_node(
    tmp_path: Path, kwargs: dict, log: tuple[str, str] | None, message: str
) -> None:
    """--smoke applies the commit, git_dirty and node/GPU checks."""
    run = _make_run(
        tmp_path / "res",
        _cfg("h32_variants", "h32_ctrl"),
        42,
        n_files=1,
        smoke=True,
        **kwargs,
    )
    if log is not None:
        _log(tmp_path / "logs", run.name, *log)
    reports, _ = verify.verify(
        "h32_variants",
        tmp_path / "res",
        commit="abc",
        smoke=True,
        logs_dir=tmp_path / "logs",
    )
    rep = next(r for r in reports if r.name == run.name)
    assert any(message in p for p in rep.problems), rep.problems


def test_verify_smoke_requires_predictions(tmp_path: Path) -> None:
    """A smoke run without *_predictions.csv is a problem."""
    run = _make_run(tmp_path, SETS["glasser"][0], 42, n_files=1, smoke=True)
    for f in (run / "eval").glob("*_predictions.csv"):
        f.unlink()
    reports, _ = verify.verify(
        "glasser", tmp_path, smoke=True, logs_dir=tmp_path / "none"
    )
    assert "brak plikow *_predictions.csv" in reports[0].problems


def _confirm_runs(root: Path, logs: Path, sizes: dict[str, int]) -> None:
    """Write seed-42 h32_confirm runs (10 eval files each) with logs.

    Args:
        root: Results directory.
        logs: SLURM log directory.
        sizes: ``row name -> total n_junctions`` of the run.
    """
    for name, total in sizes.items():
        run = _make_run(root, _cfg("h32_confirm", name), 42, total=total)
        _log(logs, run.name, "h32", H32_GPU)


def test_verify_h32_confirm_per_test_data_junctions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Runs of one test_data agree on n_junctions; 6345 only for A farthest."""
    root, logs = tmp_path / "res", tmp_path / "logs"
    _confirm_runs(
        root,
        logs,
        {"b_farthest_ctrl": 4709, "b_farthest_no_rc": 4709, "a_random_ctrl": 6016},
    )
    reports, _ = verify.verify("h32_confirm", root, logs_dir=logs)
    assert all(not r.problems for r in reports), [r.problems for r in reports]
    assert verify.junctions_by_test_data(reports) == {
        "group_a/random_test": [6016],
        "group_b/farthest_test": [4709],
    }
    assert (
        verify.main(["--set", "h32_confirm", "--root", str(root), "--logs", str(logs)])
        == 0
    )
    out = capsys.readouterr().out
    assert "group_b/farthest_test    4709  (2 przebiegow)" in out
    assert "group_a/random_test      6016  (1 przebiegow)" in out


def test_verify_junction_mismatch_within_test_data(tmp_path: Path) -> None:
    """A different n_junctions in one run of a test_data flags all its runs."""
    root, logs = tmp_path / "res", tmp_path / "logs"
    _confirm_runs(
        root,
        logs,
        {"b_random_ctrl": 6725, "b_random_no_rc": 6724, "b_farthest_ctrl": 4709},
    )
    reports, _ = verify.verify("h32_confirm", root, logs_dir=logs)
    by_name = {r.name: r.problems for r in reports}
    msg = "n_junctions rozne w przebiegach group_b/random_test: 6724, 6725"
    assert by_name["b_random_ctrl_s42"] == [msg]
    assert by_name["b_random_no_rc_s42"] == [msg]
    assert by_name["b_farthest_ctrl_s42"] == []


def test_verify_group_a_farthest_still_needs_6345(tmp_path: Path) -> None:
    """Consistent but wrong totals on group_a/farthest_test are a problem."""
    for seed in (42, 123):
        _make_run(tmp_path, _cfg("glasser", "base"), seed, total=6000)
    reports, _ = verify.verify("glasser", tmp_path, logs_dir=tmp_path / "none")
    for rep in reports:
        assert rep.problems == ["n_junctions=6000 zamiast 6345"]


def test_verify_eval_files_follow_test_dir(tmp_path: Path, data_root: Path) -> None:
    """The expected JSON count is the number of CSVs in the row's test dir."""
    (data_root / "group_b" / "random_test" / "GCF_9_training.csv").unlink()
    root, logs = tmp_path / "res", tmp_path / "logs"
    _confirm_runs(root, logs, {"b_random_ctrl": 6725, "b_farthest_ctrl": 4709})
    by_name = {
        r.name: r.problems for r in verify.verify("h32_confirm", root, logs_dir=logs)[0]
    }
    assert by_name["b_random_ctrl_s42"] == ["10 plikow JSON zamiast 9"]
    assert by_name["b_farthest_ctrl_s42"] == []


def test_verify_missing_test_dir(tmp_path: Path) -> None:
    """Without the test directory the eval file count is a problem."""
    run = _make_run(tmp_path / "res", _cfg("h32_confirm", "a_random_noaug"), 42)
    _log(tmp_path / "logs", run.name, "h32", H32_GPU)
    (rep,), _ = verify.verify(
        "h32_confirm",
        tmp_path / "res",
        logs_dir=tmp_path / "logs",
        data_root=tmp_path / "empty",
    )
    assert rep.problems == [
        "brak katalogu testowego group_a/random_test (liczba plikow niesprawdzona)"
    ]


def test_verify_checks_row_data_paths(tmp_path: Path) -> None:
    """eval_csv and data_path must point at the row's test_data/train_data."""
    cfg = _cfg("h32_confirm", "b_farthest_noaug")
    wrong = verify.TuningConfig(cfg.name, cfg.train_flags, cfg.eval_flags)
    run = _make_run(tmp_path / "res", wrong, 42, total=4709)  # group_a paths
    _log(tmp_path / "logs", run.name, "h32", H32_GPU)
    (rep,), _ = verify.verify(
        "h32_confirm", tmp_path / "res", logs_dir=tmp_path / "logs"
    )
    assert sum("zly zbior" in p for p in rep.problems) == 10
    assert "data_path=/x/data/training/group_a/farthest_train" in rep.problems


# --- aggregate_tuning.py ------------------------------------------------------


def test_aggregate_table(tmp_path: Path) -> None:
    """n, mean, std ('-' for one seed), delta vs base mean and vs base seed 42."""
    base, ctrl, joint = (
        _cfg("h32_variants", n) for n in ("h32_ctrl", "h32_cov_pair", "h32_joint")
    )
    for seed, acc in ((42, 0.60), (123, 0.62), (7, 0.58)):
        _make_run(tmp_path, base, seed, acc=acc)
    _make_run(tmp_path, ctrl, 42, acc=0.65)
    _make_run(tmp_path, ctrl, 123, acc=0.63)
    _make_run(tmp_path, joint, 123, acc=0.70)
    runs = aggregate.collect(tmp_path)
    assert {cfg: sorted(s) for cfg, s in runs.items()} == {
        "h32_ctrl": [7, 42, 123],
        "h32_cov_pair": [42, 123],
        "h32_joint": [123],
    }
    lines = aggregate.table(runs, "h32_ctrl")
    rows = {line.split()[0]: line.split()[1:] for line in lines[1:]}

    def num(cells: list[str]) -> list[object]:
        return [c if c == "-" else float(c) for c in cells]

    def close(got: list[str], want: list[object]) -> bool:
        # Synthetic accuracies are rounded per file, so compare within 0.1 pp.
        return got[0] == want[0] and num(got[1:]) == [
            w if w == "-" else pytest.approx(w, abs=0.1) for w in want[1:]
        ]

    assert close(rows["h32_joint"], ["1", 70, "-", 10, "-"]), rows
    assert close(rows["h32_cov_pair"], ["2", 64, 1.41, 4, 5]), rows
    assert close(rows["h32_ctrl"], ["3", 60, 2, 0, 0]), rows
    assert lines[1].startswith("h32_joint")


def test_aggregate_cli(tmp_path: Path) -> None:
    """`aggregate_tuning.py <root> <base>` prints the table."""
    _make_run(tmp_path, _cfg("glasser", "base"), 42)
    out = subprocess.run(
        ["python3", str(HPC / "aggregate_tuning.py"), str(tmp_path), "base"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    name, n, mean, std, *_ = out.splitlines()[1].split()
    assert "d_vs_base_s42" in out
    assert (name, n, std) == ("base", "1", "-") and float(mean) == pytest.approx(
        60, abs=0.1
    )


def _write_test_csv(path: Path, rows: list[tuple[str, dict[str, float]]]) -> None:
    """Write a minimal junction CSV for baseline_max_coverage.evaluate_file.

    Args:
        path: Output CSV.
        rows: ``(ground_truth, {base: coverage})`` per junction.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["context_seq", "gt_ambiguous", "ground_truth"]
            + [f"branch_{b}_{c}" for b in "ACGT" for c in ("seq", "cov")]
        )
        for gt, covs in rows:
            cells = []
            for b in "ACGT":
                cells += ["ACGTACGTAC" if b in covs else "", covs.get(b, "")]
            w.writerow(["A" * 20, "false", gt, *cells])


def _confirm_results(root: Path) -> None:
    """Three test_data groups of h32_confirm with known accuracies."""
    for seed, acc in ((42, 0.70), (123, 0.72), (7, 0.68)):
        _make_run(root, _cfg("h32_confirm", "b_farthest_ctrl"), seed, acc=acc)
    _make_run(root, _cfg("h32_confirm", "b_farthest_no_rc"), 42, acc=0.66)
    _make_run(root, _cfg("h32_confirm", "b_farthest_no_rc"), 123, acc=0.74)
    _make_run(root, _cfg("h32_confirm", "b_random_noaug"), 42, acc=0.55)
    _make_run(
        root, _cfg("h32_confirm", "a_random_ctrl"), 42, acc=0.80, baseline_acc=0.4
    )
    _make_run(
        root, _cfg("h32_confirm", "a_random_noaug"), 42, acc=0.75, baseline_acc=0.4
    )


def test_aggregate_set_mode(tmp_path: Path) -> None:
    """--set groups by test_data, compares with *_ctrl and adds the baseline."""
    root, data = tmp_path / "res", tmp_path / "data"
    _confirm_results(root)
    # group_b/farthest_test from CSVs: 2 files, 3/4 and 1/2 correct (A,C,G,T ties).
    test_dir = data / "group_b" / "farthest_test"
    _write_test_csv(
        test_dir / "GCF_1_training.csv",
        [
            ("A", {"A": 5, "C": 1}),
            ("C", {"A": 1, "C": 3}),
            ("G", {"G": 2, "T": 2}),
            ("T", {"G": 9, "T": 1}),
        ],
    )
    _write_test_csv(
        test_dir / "GCF_2_training.csv",
        [("A", {"A": 2, "C": 2}), ("C", {"A": 2, "C": 2})],
    )
    out = subprocess.run(
        [
            "python3",
            str(HPC / "aggregate_tuning.py"),
            str(root),
            "--set",
            "h32_confirm",
            "--base-of",
            "ctrl",
            "--data-root",
            str(data),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    lines = out.splitlines()
    assert lines[0].split() == [
        "config",
        "test_data",
        "n",
        "mean%",
        "std",
        "d_vs_ctrl",
        "d_vs_ctrl_s42",
        "maxcov%",
        "d_vs_maxcov",
    ]
    rows = {line.split()[0]: line.split()[1:] for line in lines[1:6]}
    # TSV order, grouped by test_data in order of first appearance.
    assert list(rows) == [
        "a_random_ctrl",
        "a_random_noaug",
        "b_farthest_ctrl",
        "b_farthest_no_rc",
        "b_random_noaug",
    ]

    def cells(name: str) -> list[object]:
        """test_data, then the numeric columns as floats ('-' kept)."""
        test_data, *rest = rows[name][:8]
        return [test_data, *(c if c == "-" else float(c) for c in rest)]

    def want(test_data: str, *values: object) -> list[object]:
        # Synthetic accuracies are rounded per file, so compare within 0.1 pp.
        return [
            test_data,
            *(v if v == "-" else pytest.approx(v, abs=0.1) for v in values),
        ]

    # Group A random: no test CSVs, baseline from *_predictions.csv (40%).
    assert cells("a_random_ctrl") == want(
        "group_a/random_test", 1, 80, "-", 0, 0, 40, 40
    )
    assert cells("a_random_noaug") == want(
        "group_a/random_test", 1, 75, "-", -5, -5, 40, 35
    )
    # Group B farthest: baseline from the 2 test CSVs (4/6 pooled); the runs
    # have 10 eval files, so they are flagged INCOMPLETE.
    assert cells("b_farthest_ctrl") == want(
        "group_b/farthest_test", 3, 70, 2, 0, 0, 66.67, 3.33
    )
    assert cells("b_farthest_no_rc") == want(
        "group_b/farthest_test", 2, 70, 5.66, 0, -4, 66.67, 3.33
    )
    assert all("(INCOMPLETE EVAL)" in line for line in lines[3:5])
    # Group B random: no *_ctrl row with results, so no deltas.
    assert cells("b_random_noaug") == want(
        "group_b/random_test", 1, 55, "-", "-", "-", 50, 5
    )
    assert "INCOMPLETE" not in lines[1] + lines[2] + lines[5]
    assert (
        "group_b/farthest_test  pooled  66.67%  organism mean  62.50%  n=6  files=2  "
        "source=csv" in out
    )
    assert (
        "group_a/random_test    pooled  40.06%  organism mean  40.06%  n=6345  files=10  "
        "source=predictions" in out
    )


def test_aggregate_set_mode_needs_both_options(tmp_path: Path) -> None:
    """--set without --base-of (or with base_cfg) is a usage error."""
    for extra in (["--set", "h32_confirm"], ["ctrl", "--set", "x", "--base-of", "y"]):
        res = subprocess.run(
            ["python3", str(HPC / "aggregate_tuning.py"), str(tmp_path), *extra],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 2 and "--set and --base-of" in res.stderr


def test_aggregate_set_mode_rejects_two_bases(tmp_path: Path) -> None:
    """Two *_<suffix> rows in one test_data group are an error."""
    cfgs = [
        verify.TuningConfig("x_ctrl", [], []),
        verify.TuningConfig("y_ctrl", [], []),
    ]
    with pytest.raises(ValueError, match="several"):
        aggregate.grouped_table({}, cfgs, "ctrl", {}, {})


def test_maxcov_reproduces_report_baseline() -> None:
    """The per-file outputs of baseline_max_coverage.py give the report's 56,33%.

    results/baseline_results.json holds evaluate_file() of every test CSV; the
    --set mode aggregates the same per-file numbers.
    """
    rows = json.loads((HPC / "results" / "baseline_results.json").read_text())
    by_variant: dict[str, list[tuple[str, int, int]]] = {}
    for r in rows:
        by_variant.setdefault(r["variant"], []).append(
            (r["organism"], r["correct"], r["usable"])
        )
    a_far = aggregate.MaxCov("csv", by_variant["group_a_farthest"])
    assert (len(a_far.per_file), a_far.n) == (10, 6345)
    assert f"{a_far.weighted:.2f}" == f"{a_far.organism_mean:.2f}" == "56.33"
    # Report table (organism mean) for the other variants.
    for variant, want in (
        ("group_a_random", "56.89"),
        ("group_b_farthest", "55.44"),
        ("group_b_random", "54.98"),
    ):
        assert (
            f"{aggregate.MaxCov('csv', by_variant[variant]).organism_mean:.2f}" == want
        )
