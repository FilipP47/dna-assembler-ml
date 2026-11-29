"""Tests for experiments/hpc/bootstrap_ci.py (REQ044).

Synthetic runs: 10 genomes with different accuracies; ``h32_no_rc`` equals
``h32_ctrl`` plus a fixed number of wrong junctions turned correct in every
genome, so the paired difference is known exactly.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

HPC = Path(__file__).resolve().parents[3] / "experiments" / "hpc"


def _load(name: str) -> ModuleType:
    """Import a script from experiments/hpc by path."""
    spec = importlib.util.spec_from_file_location(name, HPC / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look the module up while defining
    spec.loader.exec_module(module)
    return module


boot = _load("bootstrap_ci")

N_GENOMES = 10
PER_GENOME = 300
FLIPS = 30  # per genome: +10 pp for h32_no_rc over h32_ctrl
N_BOOT = 2000


def _write_run(
    root: Path, name: str, outcomes: dict[str, np.ndarray], json_shift: float = 0.0
) -> Path:
    """Write eval/<genome>.json and <genome>_predictions.csv for one run.

    Args:
        root: Results directory.
        name: Run directory name.
        outcomes: ``genome -> 0/1 array`` per junction.
        json_shift: Added to the JSON accuracy (fraction) of every file.

    Returns:
        The run directory.
    """
    eval_dir = root / name / "eval"
    eval_dir.mkdir(parents=True)
    for genome, values in outcomes.items():
        (eval_dir / f"{genome}.json").write_text(
            json.dumps(
                {
                    "junction_accuracy": round(values.mean() + json_shift, 6),
                    "n_junctions": len(values),
                }
            )
        )
        with (eval_dir / f"{genome}_predictions.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["organism", "junction_id", "label_type", "correct"])
            for j, v in enumerate(values):
                w.writerow([genome, j, "Known", int(v)])
            w.writerow([genome, len(values), "Ambiguous", ""])
    return root / name


def _ctrl_outcomes(seed: int) -> dict[str, np.ndarray]:
    """Per-genome outcomes with accuracies spread over 0.50-0.80."""
    rng = np.random.default_rng(seed)
    return {
        f"GCF_{g}": (rng.random(PER_GENOME) < 0.5 + 0.3 * g / (N_GENOMES - 1)).astype(
            int
        )
        for g in range(N_GENOMES)
    }


def _improved(outcomes: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Turn the first FLIPS wrong junctions of every genome correct."""
    out = {}
    for genome, values in outcomes.items():
        better = values.copy()
        better[np.flatnonzero(values == 0)[:FLIPS]] = 1
        out[genome] = better
    return out


@pytest.fixture
def sweep(tmp_path: Path) -> Path:
    """h32_ctrl and h32_no_rc for seeds 42, 123, 7 (+10 pp each)."""
    for seed in (42, 123, 7):
        ctrl = _ctrl_outcomes(seed)
        _write_run(tmp_path, f"h32_ctrl_s{seed}", ctrl)
        _write_run(tmp_path, f"h32_no_rc_s{seed}", _improved(ctrl))
    return tmp_path


def _rows(rows: list, **match: str) -> list:
    return [r for r in rows if all(getattr(r, k) == v for k, v in match.items())]


def test_load_run_matches_json(sweep: Path) -> None:
    """Pooled prediction accuracy equals the weighted JSON accuracy."""
    run = boot.load_run(sweep / "h32_ctrl_s42")
    assert len(run.outcomes) == N_GENOMES * PER_GENOME  # Ambiguous rows skipped
    assert run.accuracy == pytest.approx(run.acc_json, abs=boot.JSON_TOLERANCE_PP)


def test_load_run_rejects_json_mismatch(tmp_path: Path) -> None:
    """More than 0.01 pp between predictions and JSON is an error."""
    _write_run(tmp_path, "x_s42", _ctrl_outcomes(1), json_shift=0.001)
    with pytest.raises(ValueError, match="vs JSON"):
        boot.load_run(tmp_path / "x_s42")


def test_known_paired_difference(sweep: Path) -> None:
    """+10 pp exactly per seed and on average; CI around it, p at its minimum."""
    runs = boot.collect_runs(sweep, ["h32_ctrl", "h32_no_rc"], (42, 123, 7))
    rows = boot.run_analyses(runs, ("h32_no_rc", "h32_ctrl"), N_BOOT, 0)
    pair = _rows(rows, kind="pair")
    assert [(r.seed, r.level) for r in pair] == [
        (s, lvl) for lvl in boot.LEVELS for s in ("42", "123", "7", "mean")
    ]
    for r in pair:
        assert r.name == "h32_no_rc - h32_ctrl"
        assert r.estimate_pp == pytest.approx(10.0)
        assert 0 < r.ci_low_pp < 10 < r.ci_high_pp
        assert r.p_value == pytest.approx(2 / (N_BOOT + 1))
        assert (r.n_genomes, r.n_junctions) == (N_GENOMES, N_GENOMES * PER_GENOME)
        assert r.n_seeds == (3 if r.seed == "mean" else 1)


def test_identical_configs_have_zero_difference(sweep: Path) -> None:
    """A run paired with itself: difference 0, CI [0, 0], p = 1."""
    runs = boot.collect_runs(sweep, ["h32_ctrl"], (42,))
    rows = boot.run_analyses(runs, ("h32_ctrl", "h32_ctrl"), 200, 0)
    for r in _rows(rows, kind="pair"):
        assert (r.estimate_pp, r.ci_low_pp, r.ci_high_pp, r.p_value) == (0, 0, 0, 1)


def test_config_intervals(sweep: Path) -> None:
    """Junction CI matches the binomial width; genome CI is wider here."""
    runs = boot.collect_runs(sweep, ["h32_ctrl"], (42, 123, 7))
    rows = boot.run_analyses(runs, None, N_BOOT, 0)
    assert not _rows(rows, kind="pair")
    assert [r.seed for r in _rows(rows, level="junction")] == ["42", "123", "7", "mean"]
    run = runs["h32_ctrl"][42]
    (j,) = _rows(rows, seed="42", level="junction")
    (g,) = _rows(rows, seed="42", level="genome")
    assert j.estimate_pp == pytest.approx(run.accuracy) == g.estimate_pp
    assert j.p_value is None
    p, n = run.accuracy / 100, len(run.outcomes)
    width = 2 * 1.96 * 100 * np.sqrt(p * (1 - p) / n)
    assert j.ci_high_pp - j.ci_low_pp == pytest.approx(width, rel=0.15)
    # Genome accuracies range over 50-80%, so genome resampling adds variance.
    assert g.ci_high_pp - g.ci_low_pp > 1.5 * (j.ci_high_pp - j.ci_low_pp)


def test_resample_weights_shapes_and_totals() -> None:
    """Junction weights sum to n; genome weights to the drawn genomes' sizes."""
    genome_index = np.repeat([0, 1, 2], [5, 3, 2])
    rng = np.random.default_rng(0)
    (w,) = boot.resample_weights(genome_index, "junction", 50, rng)
    assert w.shape == (50, 10) and (w.sum(axis=1) == 10).all()
    (w,) = boot.resample_weights(genome_index, "genome", 50, rng)
    sizes = np.array([5, 3, 2])
    for row in w:
        per_genome = np.add.reduceat(row, [0, 5, 8])
        # Every genome total is a multiple of its size (drawn c times).
        assert (per_genome % sizes == 0).all()
        assert (per_genome // sizes).sum() == 3
    with pytest.raises(ValueError, match="unknown level"):
        next(boot.resample_weights(genome_index, "organ", 1, rng))


def test_deterministic(sweep: Path) -> None:
    """The same --rng-seed gives the same rows; another seed differs."""
    runs = boot.collect_runs(sweep, ["h32_ctrl", "h32_no_rc"], (42,))
    a = boot.run_analyses(runs, ("h32_no_rc", "h32_ctrl"), 300, 5)
    b = boot.run_analyses(runs, ("h32_no_rc", "h32_ctrl"), 300, 5)
    c = boot.run_analyses(runs, ("h32_no_rc", "h32_ctrl"), 300, 6)
    assert a == b and a != c


def test_pair_needs_the_same_junctions(sweep: Path) -> None:
    """Runs on different junction sets cannot be paired."""
    outcomes = _ctrl_outcomes(42)
    outcomes["GCF_0"] = outcomes["GCF_0"][:-1]
    _write_run(sweep, "h32_noaug_s42", outcomes)
    runs = boot.collect_runs(sweep, ["h32_ctrl", "h32_noaug"], (42,))
    with pytest.raises(ValueError, match="different junctions"):
        boot.run_analyses(runs, ("h32_noaug", "h32_ctrl"), 10, 0)


def test_cli_writes_table_and_csv(
    sweep: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI: table on stdout, CSV with CSV_COLUMNS; --seed keeps one seed."""
    args = [str(sweep), "--set", "h32_variants", "--pair", "h32_no_rc", "h32_ctrl"]
    assert boot.main([*args, "--n-boot", "300"]) == 0
    out = capsys.readouterr().out
    assert "pair h32_no_rc - h32_ctrl" in out
    with (sweep / "bootstrap_ci_h32_variants.csv").open() as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == boot.CSV_COLUMNS
        rows = list(reader)
    # 2 configs x (3 seeds + mean) x 2 levels + pair x 4 x 2.
    assert len(rows) == 2 * 4 * 2 + 4 * 2
    mean_pair = next(
        r
        for r in rows
        if (r["kind"], r["seed"], r["level"]) == ("pair", "mean", "genome")
    )
    assert float(mean_pair["estimate_pp"]) == pytest.approx(10.0)
    assert all(r["p_value"] == "" for r in rows if r["kind"] == "config")

    assert boot.main([*args, "--n-boot", "100", "--seed", "42"]) == 0
    with (sweep / "bootstrap_ci_h32_variants_s42.csv").open() as fh:
        seeds = {r["seed"] for r in csv.DictReader(fh)}
    assert seeds == {"42"}


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--pair", "h32_no_rc", "nope"], "not in set"),
        (["--set", "nope"], "unknown set"),
        (["--n-boot", "0"], "must be positive"),
    ],
)
def test_cli_usage_errors(
    sweep: Path, capsys: pytest.CaptureFixture[str], extra: list[str], message: str
) -> None:
    """Unknown pair/set and a non-positive --n-boot are usage errors."""
    with pytest.raises(SystemExit) as exc:
        boot.main([str(sweep), "--set", "h32_variants", *extra])
    assert exc.value.code == 2 and message in capsys.readouterr().err


def test_cli_missing_pair_results(
    sweep: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A pair configuration without runs is an error (exit 1)."""
    args = [str(sweep), "--set", "h32_variants", "--pair", "h32_noaug", "h32_ctrl"]
    assert boot.main([*args, "--n-boot", "10"]) == 1
    assert "no results for h32_noaug" in capsys.readouterr().err
