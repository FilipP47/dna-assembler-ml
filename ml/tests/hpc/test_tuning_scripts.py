"""Tests for the tuning sweep scripts in experiments/hpc (REQ043).

Covers tuning_sets.tsv parsing, the array-index mapping of tasks/tune.sh,
the flag matching and run checks of verify_tuning.py on synthetic result
directories, and the aggregate_tuning.py table.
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


# --- tuning_sets.tsv ---------------------------------------------------------


def test_tsv_sets_and_order() -> None:
    """Two sets with the configurations in array order."""
    assert list(SETS) == ["glasser", "h32_variants"]
    assert [c.name for c in SETS["glasser"]] == GLASSER
    assert [c.name for c in SETS["h32_variants"]] == H32


def test_glasser_rows_carry_the_former_common_flags() -> None:
    """--context_len 150 --no_cov --augment moved into every glasser row."""
    for cfg in SETS["glasser"]:
        assert cfg.train_flags[:4] == ["--context_len", "150", "--no_cov", "--augment"]
        assert cfg.eval_flags == ["--context_len", "150"]


@pytest.mark.parametrize("set_name", ["glasser", "h32_variants"])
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
        ("set\tname\ttrain_flags\teval_flags\ng\ta\t--epochs 1\n", "expected 4"),
        ("set\tname\ttrain_flags\teval_flags\ng\ta\t\t\ng\ta\t\t\n", "duplicate"),
    ],
)
def test_tsv_errors(tmp_path: Path, text: str, match: str) -> None:
    """Bad header, missing column and duplicate names are errors."""
    path = tmp_path / "sets.tsv"
    path.write_text(text)
    with pytest.raises(ValueError, match=match):
        verify.read_tuning_sets(path)


def test_tsv_empty_eval_column_and_comments(tmp_path: Path) -> None:
    """An empty last column is an empty flag list; '#' lines are skipped."""
    path = tmp_path / "sets.tsv"
    path.write_text("set\tname\ttrain_flags\teval_flags\n# note\ng\ta\t--joint\t\n")
    (cfg,) = verify.read_tuning_sets(path)["g"]
    assert (cfg.name, cfg.train_flags, cfg.eval_flags) == ("a", ["--joint"], [])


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


@pytest.mark.parametrize("set_name", ["glasser", "h32_variants"])
def test_tune_sh_dry_run_matches_python_mapping(set_name: str) -> None:
    """Every array index of tune.sh names the run task_index predicts."""
    configs = SETS[set_name]
    for task_id in range(1, 3 * len(configs) + 1):
        res = _tune_sh({"TUNE_SET": set_name, "SLURM_ARRAY_TASK_ID": str(task_id)})
        assert res.returncode == 0, res.stderr
        ci, seed = verify.task_index(len(configs), task_id)
        header, train = res.stdout.splitlines()[:2]
        assert header.endswith(f"run_name={configs[ci].name}_s{seed}")
        assert train.endswith(" ".join(configs[ci].train_flags))
        assert f"--seed {seed} " in train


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


def _config(cfg: verify.TuningConfig, seed: int, smoke: bool = False) -> dict:
    """The config train_model records for this row (as main.py would)."""
    extra = (
        ["--epochs", "2", "--early_stop", "2", "--warmup_epochs", "0"] if smoke else []
    )
    args = build_parser().parse_args(
        [
            "train",
            "--data_path",
            "/x/data/training/group_a/farthest_train",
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
) -> Path:
    """Write a complete, consistent run directory."""
    run = root / f"{cfg.name}_s{seed}"
    (run / "eval").mkdir(parents=True)
    (run / "checkpoints").mkdir()
    sizes = (
        [634] * (n_files - 1) + [6345 - 634 * (n_files - 1)]
        if n_files == 10
        else [50] * n_files
    )
    for i, n in enumerate(sizes):
        n_ok = round(acc * n)
        (run / "eval" / f"GCF_{i}.json").write_text(
            json.dumps(
                {
                    "checkpoint": f"/x/{run.name}/checkpoints/mv1_siamese_cnn_{run.name}_best.pt",
                    "git_commit": commit,
                    "eval_csv": f"/x/data/training/group_a/farthest_test/GCF_{i}_training.csv",
                    "junction_accuracy": n_ok / n,
                    "n_junctions": n,
                }
            )
        )
        with (run / "eval" / f"GCF_{i}_predictions.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["junction_id", "correct"])
            for j in range(n):
                w.writerow([j, int(j < n_ok)])
            w.writerow([n, ""])  # an Ambiguous junction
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
