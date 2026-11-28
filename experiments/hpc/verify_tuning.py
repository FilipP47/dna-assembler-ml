#!/usr/bin/env python3
"""Independent check of tuning sweep results against tuning_sets.tsv.

Usage:
    python3 verify_tuning.py --set {glasser,h32_variants} --root <dir>
        [--commit <hash or prefix>] [--smoke] [--logs <dir>]

For every ``<cfg>_s<seed>`` run of the set found under ``--root`` it checks
the eval files (10 JSON files, 6345 junctions, JSON accuracy equal to the
predictions within 0.01 pp, the right checkpoint and test set), the commit
(``--commit`` prefix, else consistency between training and evaluation),
``git_dirty == False``, the best epoch, the node/GPU recorded in the SLURM log
by ``tune_array.sh`` and the training flags stored with the run against the
set's ``train_flags``. ``--smoke`` expects one seed-42 run per configuration
(a missing one is a problem) and runs the same checks against the SMOKE=1
flags, except the number of eval files (10) and of junctions (6345). For
``h32_variants`` a run without a ``tune_*.out`` log (node/GPU unchecked) is a
problem; for ``glasser`` it is INFO, since its earlier runs have no such log.
Other missing (config, seed) runs are INFO. Exit code 1 on any problem.
Stdlib only; ``torch`` is used, when importable, to read the flags from the
checkpoint itself.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HPC_DIR = Path(__file__).resolve().parent
TSV_PATH = HPC_DIR / "tuning_sets.tsv"
SEEDS = (42, 123, 7)
N_EVAL_FILES = 10
N_JUNCTIONS = 6345
SMOKE_OVERRIDES = {"epochs": 2, "early_stop": 2, "warmup_epochs": 0}

# Expected node (short hostname) and GPU name substring per set; require_log
# makes a run without a tune_*.out log a problem (glasser runs predate the log).
EXPECTED_ENV: dict[str, dict[str, Any]] = {
    "glasser": {"hostname": "glasser", "gpu": None, "require_log": False},
    "h32_variants": {"hostname": "h32", "gpu": "RTX PRO 6000", "require_log": True},
}

# main.py train flags the sweep uses: name -> (type, default). bool = store_true
# (no_cov is the config key main.py's provenance derives from use_cov).
# context_len defaults to None in argparse and is recorded as 100 for non-joint runs.
FLAG_SPECS: dict[str, tuple[type, Any]] = {
    "epochs": (int, 50),
    "early_stop": (int, 10),
    "lr_schedule": (str, "plateau"),
    "warmup_epochs": (int, 0),
    "n_blocks": (int, 3),
    "residual": (bool, False),
    "width_mult": (float, 1.0),
    "batchnorm": (bool, False),
    "augment": (bool, False),
    "no_cov": (bool, False),
    "cov_mode": (str, "legacy"),
    "cov_dropout": (float, 0.0),
    "no_rc": (bool, False),
    "joint": (bool, False),
    "context_len": (int, 100),
    "joint_ctx_len": (int, 64),
    "joint_branch_len": (int, 64),
}
# Keys added with the model variants: runs trained before them lack the keys,
# which is fine as long as the expected value is the default.
VARIANT_KEYS = {
    "cov_mode",
    "cov_dropout",
    "no_rc",
    "joint",
    "joint_ctx_len",
    "joint_branch_len",
}


@dataclass
class TuningConfig:
    """One row of tuning_sets.tsv."""

    name: str
    train_flags: list[str]
    eval_flags: list[str]


def read_tuning_sets(path: Path = TSV_PATH) -> dict[str, list[TuningConfig]]:
    """Parse tuning_sets.tsv into ``set -> configs`` in file order.

    Args:
        path: TSV with the header ``set name train_flags eval_flags``.

    Returns:
        Dict of sets; flag strings are split on whitespace.

    Raises:
        ValueError: Wrong header, wrong column count or a duplicate name.
    """
    lines = path.read_text().splitlines()
    header = lines[0].split("\t") if lines else []
    if header != ["set", "name", "train_flags", "eval_flags"]:
        raise ValueError(f"{path}: unexpected header {header}")
    sets: dict[str, list[TuningConfig]] = {}
    for lineno, line in enumerate(lines[1:], start=2):
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) != 4:
            raise ValueError(
                f"{path}:{lineno}: expected 4 tab-separated columns, got {len(cols)}"
            )
        set_name, name, train, evals = cols
        configs = sets.setdefault(set_name, [])
        if any(c.name == name for c in configs):
            raise ValueError(
                f"{path}:{lineno}: duplicate config {name!r} in set {set_name!r}"
            )
        configs.append(TuningConfig(name, train.split(), evals.split()))
    return sets


def task_index(n_configs: int, task_id: int) -> tuple[int, int]:
    """Map a 1-based array index to ``(config index, seed)`` as tune.sh does.

    Args:
        n_configs: Configurations in the set.
        task_id: ``SLURM_ARRAY_TASK_ID``.

    Returns:
        ``((idx-1) % N, SEEDS[(idx-1) // N])``.

    Raises:
        ValueError: Index outside ``1..N*len(SEEDS)``.
    """
    if not 1 <= task_id <= n_configs * len(SEEDS):
        raise ValueError(f"task id {task_id} outside 1-{n_configs * len(SEEDS)}")
    idx = task_id - 1
    return idx % n_configs, SEEDS[idx // n_configs]


def expected_config(train_flags: list[str], smoke: bool = False) -> dict[str, Any]:
    """Return the checked config values implied by ``train_flags``.

    Args:
        train_flags: Tokens of the TSV ``train_flags`` column.
        smoke: Apply the SMOKE=1 overrides of tune.sh.

    Returns:
        Dict of the checked keys: all of :data:`FLAG_SPECS` except
        ``context_len`` for joint runs and ``joint_ctx_len`` /
        ``joint_branch_len`` for non-joint runs.

    Raises:
        ValueError: A flag outside :data:`FLAG_SPECS` or a missing value.
    """
    values = {k: default for k, (_, default) in FLAG_SPECS.items()}
    tokens = list(train_flags)
    while tokens:
        tok = tokens.pop(0)
        key = tok[2:] if tok.startswith("--") else None
        if key not in FLAG_SPECS:
            raise ValueError(f"flag {tok!r} is not known to verify_tuning.py")
        kind = FLAG_SPECS[key][0]
        if kind is bool:
            values[key] = True
            continue
        if not tokens:
            raise ValueError(f"flag {tok} has no value")
        values[key] = kind(tokens.pop(0))
    if smoke:
        values.update(SMOKE_OVERRIDES)
    if values["joint"]:
        del values["context_len"]
    else:
        del values["joint_ctx_len"], values["joint_branch_len"]
    return values


def check_flags(config: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """Compare a run's stored config with the expected values.

    Args:
        config: ``config`` dict stored with the run.
        expected: Output of :func:`expected_config` (plus ``seed``).

    Returns:
        Problem descriptions (empty when everything matches).
    """
    problems = []
    for key, want in expected.items():
        if key not in config:
            if key in VARIANT_KEYS and want == FLAG_SPECS[key][1]:
                continue  # trained before the key existed; default behaviour
            problems.append(f"config bez klucza {key}")
        elif config[key] != want:
            problems.append(f"config {key}={config[key]!r}, oczekiwano {want!r}")
    return problems


def truthy(s: str | None) -> int | None:
    """Parse a ``correct`` cell: 1, 0 or ``None`` when empty."""
    s = (s or "").strip().lower()
    if s in ("1", "true", "1.0"):
        return 1
    if s in ("0", "false", "0.0"):
        return 0
    return None


def read_env_logs(logs_dir: Path) -> dict[str, dict[str, str]]:
    """Read the ``key=value`` lines tune_array.sh/tune.sh print, per run name.

    Args:
        logs_dir: Directory with ``tune_<job>_<task>.out`` files.

    Returns:
        ``run_name -> {hostname, gpu, git_head, ...}``; the newest log wins.
    """
    env: dict[str, dict[str, str]] = {}
    if not logs_dir.is_dir():
        return env
    for f in sorted(logs_dir.glob("tune_*.out"), key=lambda p: p.stat().st_mtime):
        values = {}
        for line in f.read_text(errors="replace").splitlines():
            m = re.fullmatch(r"([a-z_]+)=(.*)", line.strip())
            if m:
                values[m.group(1)] = m.group(2)
        if "run_name" in values:
            env[values["run_name"]] = values
    return env


def load_checkpoint_config(path: Path) -> dict[str, Any] | None:
    """Return ``checkpoint["config"]`` when torch is importable, else ``None``."""
    try:
        import torch
    except ImportError:
        return None
    return torch.load(path, map_location="cpu", weights_only=False).get("config")


@dataclass
class RunReport:
    """Result of checking one run."""

    name: str
    n_files: int = 0
    n_junctions: int = 0
    acc_json: float = math.nan
    acc_pred: float = math.nan
    best: Any = None
    epochs_run: Any = None
    commit: str | None = None
    dirty: Any = None
    host: str | None = None
    problems: list[str] = field(default_factory=list)
    infos: list[str] = field(default_factory=list)


def check_run(
    run_dir: Path,
    cfg: TuningConfig,
    seed: int,
    set_name: str,
    commit: str | None,
    smoke: bool,
    env: dict[str, dict[str, str]],
) -> RunReport:
    """Check one ``<cfg>_s<seed>`` directory.

    Args:
        run_dir: The run directory.
        cfg: Its configuration from the TSV.
        seed: Seed from the directory name.
        set_name: Tuning set (selects the expected node/GPU).
        commit: Expected commit prefix, or ``None``.
        smoke: Smoke mode: SMOKE=1 flags, no eval file/junction counts.
        env: Output of :func:`read_env_logs`.

    Returns:
        The report.
    """
    rep = RunReport(run_dir.name)
    jfiles = sorted((run_dir / "eval").glob("*.json"))
    pfiles = sorted((run_dir / "eval").glob("*_predictions.csv"))
    rep.n_files = len(jfiles)
    if not jfiles:
        rep.problems.append("brak plikow JSON ewaluacji")
    if not pfiles:
        rep.problems.append("brak plikow *_predictions.csv")

    eval_commits = set()
    num = 0.0
    for f in jfiles:
        j = json.loads(f.read_text())
        acc, n = float(j["junction_accuracy"]), int(j["n_junctions"])
        if acc <= 1.0:
            acc *= 100
        rep.n_junctions += n
        num += acc * n
        eval_commits.add(j.get("git_commit") or "?")
        if f"mv1_siamese_cnn_{run_dir.name}_best.pt" not in j.get("checkpoint", ""):
            rep.problems.append(f"{f.name}: zly checkpoint {j.get('checkpoint')}")
        if "group_a/farthest_test" not in j.get("eval_csv", ""):
            rep.problems.append(f"{f.name}: zly zbior {j.get('eval_csv')}")
    if rep.n_junctions:
        rep.acc_json = num / rep.n_junctions

    ok = cnt = 0
    for f in pfiles:
        with f.open() as fh:
            reader = csv.DictReader(fh)
            if "correct" not in (reader.fieldnames or []):
                rep.problems.append(f"{f.name}: brak kolumny correct")
                break
            for row in reader:
                v = truthy(row["correct"])
                if v is not None:
                    ok += v
                    cnt += 1
    if cnt:
        rep.acc_pred = 100 * ok / cnt

    ckpt_dir = run_dir / "checkpoints"
    metrics_path = ckpt_dir / f"{run_dir.name}_metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
    config = (metrics or {}).get("config")
    ckpt_path = ckpt_dir / f"mv1_siamese_cnn_{run_dir.name}_best.pt"
    if ckpt_path.exists():
        ckpt_config = load_checkpoint_config(ckpt_path)
        if ckpt_config is None:
            rep.infos.append(
                "flagi z _metrics.json (torch niedostepny, checkpoint nieczytany)"
            )
        elif config is not None and ckpt_config != config:
            rep.problems.append("config w checkpoincie rozny od _metrics.json")
        else:
            config = ckpt_config
    else:
        rep.problems.append(f"brak checkpointu {ckpt_path.name}")
    if config is None:
        rep.problems.append("brak zapisanej konfiguracji (_metrics.json)")
    else:
        expected = {**expected_config(cfg.train_flags, smoke), "seed": seed}
        rep.problems += check_flags(config, expected)
        if "group_a/farthest_train" not in str(config.get("data_path", "")):
            rep.problems.append(f"data_path={config.get('data_path')}")

    if metrics is not None:
        rep.best = metrics.get("best_epoch")
        rep.commit = metrics.get("git_commit")
        rep.dirty = metrics.get("git_dirty")
    hist = ckpt_dir / "training_history.csv"
    if hist.exists():
        rep.epochs_run = sum(1 for _ in hist.open()) - 1
    if rep.dirty is not False:
        rep.problems.append(f"git_dirty={rep.dirty!r}")
    all_commits = eval_commits | {rep.commit or "?"}
    if commit is not None:
        bad = sorted(c for c in all_commits if not c.startswith(commit))
        if bad:
            rep.problems.append(f"commit {','.join(c[:12] for c in bad)} != {commit}")
    elif len(all_commits) > 1:
        rep.problems.append(
            f"rozne commity trening/ewaluacja: {sorted(c[:12] for c in all_commits)}"
        )
    if not isinstance(rep.best, int) or not isinstance(rep.epochs_run, int):
        rep.problems.append(
            f"brak best_epoch/historii (best={rep.best}, epok={rep.epochs_run})"
        )
    else:
        if not 1 <= rep.best <= rep.epochs_run:
            rep.problems.append(f"best_epoch={rep.best} poza 1..{rep.epochs_run}")
        want = expected_config(cfg.train_flags, smoke)
        if want["early_stop"] >= want["epochs"] and rep.epochs_run != want["epochs"]:
            rep.problems.append(
                f"{rep.epochs_run} epok zamiast {want['epochs']} (bez early stop)"
            )
    if not smoke and rep.n_files != N_EVAL_FILES:
        rep.problems.append(f"{rep.n_files} plikow JSON zamiast {N_EVAL_FILES}")
    if len(pfiles) != rep.n_files:
        rep.problems.append(f"{len(pfiles)} plikow predykcji na {rep.n_files} JSON")
    if not smoke and rep.n_junctions != N_JUNCTIONS:
        rep.problems.append(f"n_junctions={rep.n_junctions} zamiast {N_JUNCTIONS}")
    if not math.isnan(rep.acc_pred) and abs(rep.acc_json - rep.acc_pred) > 0.01:
        rep.problems.append(f"JSON {rep.acc_json:.3f} vs predykcje {rep.acc_pred:.3f}")

    run_env = env.get(run_dir.name)
    want_env = EXPECTED_ENV.get(set_name, {})
    if run_env is None:
        missing = "wezel/GPU niesprawdzone (brak logu tune_*.out z run_name)"
        if want_env.get("require_log", False):
            rep.problems.append(missing)
        else:
            rep.infos.append(missing)
    else:
        rep.host = run_env.get("hostname")
        if (rep.host or "").split(".")[0] != want_env.get("hostname"):
            rep.problems.append(
                f"wezel {rep.host}, oczekiwano {want_env.get('hostname')}"
            )
        gpu = want_env.get("gpu")
        if gpu and gpu not in run_env.get("gpu", ""):
            rep.problems.append(f"GPU {run_env.get('gpu')!r}, oczekiwano {gpu!r}")
    return rep


def verify(
    set_name: str,
    root: Path,
    commit: str | None = None,
    smoke: bool = False,
    logs_dir: Path | None = None,
    tsv: Path = TSV_PATH,
) -> tuple[list[RunReport], list[str]]:
    """Check every run of ``set_name`` under ``root``.

    Args:
        set_name: Tuning set name from the TSV.
        root: Results directory (``results/tuning`` or ``results/tuning_smoke``).
        commit: Expected commit prefix.
        smoke: Smoke mode.
        logs_dir: SLURM log directory (default ``experiments/hpc/logs``).
        tsv: Path of tuning_sets.tsv.

    Returns:
        ``(reports, infos)``: one report per existing run, and INFO lines for
        missing runs.

    Raises:
        ValueError: Unknown set.
    """
    sets = read_tuning_sets(tsv)
    if set_name not in sets:
        raise ValueError(f"unknown set {set_name!r} (known: {', '.join(sets)})")
    env = read_env_logs(logs_dir if logs_dir is not None else HPC_DIR / "logs")
    seeds = (42,) if smoke else SEEDS
    reports, infos = [], []
    for cfg in sets[set_name]:
        for seed in seeds:
            run_dir = root / f"{cfg.name}_s{seed}"
            if not run_dir.is_dir():
                if smoke:
                    reports.append(
                        RunReport(run_dir.name, problems=["brak przebiegu smoke"])
                    )
                else:
                    infos.append(f"INFO: brak przebiegu {run_dir.name}")
                continue
            reports.append(check_run(run_dir, cfg, seed, set_name, commit, smoke, env))
    return reports, infos


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--set", required=True, dest="set_name", choices=sorted(read_tuning_sets())
    )
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="results/tuning or results/tuning_smoke",
    )
    parser.add_argument(
        "--commit", default=None, help="expected git commit (hash or prefix)"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="smoke run: SMOKE=1 flags, seed 42, no eval file/junction counts",
    )
    parser.add_argument(
        "--logs",
        type=Path,
        default=None,
        help="SLURM logs (default experiments/hpc/logs)",
    )
    args = parser.parse_args(argv)

    reports, infos = verify(
        args.set_name, args.root, args.commit, args.smoke, args.logs
    )
    print(
        f"{'przebieg':28s} {'pliki':>5s} {'n':>5s} {'json%':>7s} {'pred%':>7s} {'best':>5s} "
        f"{'epok':>5s} {'commit':>8s} {'dirty':>6s} {'wezel':>8s}  status"
    )
    for r in reports:
        status = "OK" if not r.problems else "PROBLEM: " + "; ".join(r.problems)
        print(
            f"{r.name:28s} {r.n_files:5d} {r.n_junctions:5d} {r.acc_json:7.2f} {r.acc_pred:7.2f} "
            f"{r.best!s:>5s} {r.epochs_run!s:>5s} {str(r.commit)[:7]:>8s} {r.dirty!s:>6s} "
            f"{r.host!s:>8s}  {status}"
        )
        for info in r.infos:
            print(f"    INFO: {info}")
    for info in infos:
        print(info)
    bad = sum(bool(r.problems) for r in reports)
    print(f"\nPrzebiegi z problemami: {bad} / {len(reports)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
