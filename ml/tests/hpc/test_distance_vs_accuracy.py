"""Tests for experiments/hpc/distance_vs_accuracy.py (REQ045).

Synthetic group: three training genomes per split and five test genomes per
split. The minimum Mash distance of test genome ``i`` grows with ``i``; in the
``farthest`` split accuracy falls with the distance (rho = -1), in the
``random`` split it rises (rho = +1).
"""

from __future__ import annotations

import csv
import importlib.util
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


dva = _load("distance_vs_accuracy")

TRAIN = {"farthest": ["T1", "T2", "T3"], "random": ["T1", "T2", "U1"]}
TEST = {"farthest": [f"F{i}" for i in range(5)], "random": [f"R{i}" for i in range(5)]}
PER_GENOME = 100
SEEDS = (42, 123, 7)


def _dist(a: str, b: str) -> float:
    """Synthetic distance: test genome ``Xi`` is ``0.01 * (i + 1)`` from T1."""
    if a == b:
        return 0.0
    pair = {a, b}
    for name in pair:
        if name[0] in "FR" and "T1" in pair:
            return 0.01 * (int(name[1]) + 1)
    return 0.1


def _write_triangle(path: Path, names: list[str]) -> None:
    """Write ``mash triangle`` output for ``names`` with :func:`_dist`."""
    lines = [f"\t{len(names)}"]
    for i, a in enumerate(names):
        dists = [f"{_dist(a, b):g}" for b in names[:i]]
        lines.append("\t".join([f"fasta/{a}.fna", *dists]))
    path.write_text("\n".join(lines) + "\n")


def _accuracy(split: str, i: int, seed: int) -> int:
    """Correct junctions out of PER_GENOME for test genome ``i`` and a seed."""
    base = 80 - 5 * i if split == "farthest" else 50 + 5 * i
    return base + {42: 0, 123: 2, 7: -2}[seed]


def _write_predictions(path: Path, n_correct: int) -> None:
    """Write a predictions CSV with ``n_correct`` of PER_GENOME correct."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["organism", "junction_id", "label_type", "correct"])
        for j in range(PER_GENOME):
            w.writerow([path.stem, j, "Known", int(j < n_correct)])
        w.writerow([path.stem, PER_GENOME, "Ambiguous", ""])


@pytest.fixture
def group(tmp_path: Path) -> Path:
    """Triangle, split lists and runs (tuning layout with eval/)."""
    names = sorted({g for v in [*TRAIN.values(), *TEST.values()] for g in v})
    _write_triangle(tmp_path / "triangle.txt", names)
    splits = tmp_path / "output"
    splits.mkdir()
    for split in ("farthest", "random"):
        (splits / f"test_{split}_10.txt").write_text("\n".join(TEST[split]) + "\n")
        (splits / f"train_90_for_{split}_split.txt").write_text(
            "\n".join(TRAIN[split]) + "\n"
        )
        for seed in SEEDS:
            for i, g in enumerate(TEST[split]):
                _write_predictions(
                    tmp_path / "runs" / f"{split}_ctrl_s{seed}" / "eval" / f"{g}"
                    "_predictions.csv",
                    _accuracy(split, i, seed),
                )
    return tmp_path


def _cli(group: Path, *extra: str) -> list[str]:
    """CLI arguments with the synthetic triangle and lists, plus ``extra``."""
    return [
        "--triangle",
        str(group / "triangle.txt"),
        "--splits-dir",
        str(group / "output"),
        "--n-perm",
        "2000",
        *extra,
    ]


def _runs(group: Path, split: str, config: str = "ctrl") -> list[str]:
    """``--run`` tokens as brace expansion produces them."""
    return [f"{split}:{config}={group}/runs/{split}_ctrl_s{s}" for s in SEEDS]


def test_parse_triangle(group: Path) -> None:
    """Every pair is read symmetrically, names reduced to the file stem."""
    dist = dva.parse_triangle(group / "triangle.txt")
    assert dist[("F3", "T1")] == dist[("T1", "F3")] == pytest.approx(0.04)
    assert dist[("F3", "T2")] == pytest.approx(0.1)
    assert dist[("F3", "F3")] == 0.0


def test_parse_triangle_rejects_bad_rows(tmp_path: Path) -> None:
    """A row with the wrong number of distances is an error."""
    path = tmp_path / "t.txt"
    path.write_text("\t2\nfasta/A.fna\nfasta/B.fna\t0.1\t0.2\n")
    with pytest.raises(ValueError, match="row 2"):
        dva.parse_triangle(path)


def test_min_distance(group: Path) -> None:
    """The nearest training genome and its distance; unknown genome errors."""
    dist = dva.parse_triangle(group / "triangle.txt")
    assert dva.min_distance("F2", TRAIN["farthest"], dist) == (
        pytest.approx(0.03),
        "T1",
    )
    with pytest.raises(ValueError, match="X9"):
        dva.min_distance("X9", TRAIN["farthest"], dist)


def test_rank_and_spearman() -> None:
    """Average ranks for ties; rho matches the closed form without ties."""
    assert dva.rank(np.array([3.0, 1.0, 3.0, 2.0])).tolist() == [3.5, 1, 3.5, 2]
    rng = np.random.default_rng(1)
    x, y = rng.random(12), rng.random(12)
    d = dva.rank(x) - dva.rank(y)
    expected = 1 - 6 * (d @ d) / (12 * (12**2 - 1))
    rho, p = dva.spearman(x, y, 2000, 0)
    assert rho == pytest.approx(expected)
    assert 0 < p <= 1
    rho, p = dva.spearman(np.arange(8.0), -np.arange(8.0), 2000, 0)
    assert rho == pytest.approx(-1.0)
    assert p < 0.01
    assert np.isnan(dva.spearman(np.arange(2.0), np.arange(2.0), 10, 0)[0])
    assert np.isnan(dva.spearman(np.ones(5), np.arange(5.0), 10, 0)[0])


def test_genome_accuracy_layouts(group: Path, tmp_path: Path) -> None:
    """eval/ and flat directories both work; empty correct cells are skipped."""
    run = group / "runs" / "farthest_ctrl_s42"
    assert dva.genome_accuracy(run, "F1") == (pytest.approx(75.0), PER_GENOME)
    assert dva.genome_accuracy(run / "eval", "F1") == (
        pytest.approx(75.0),
        PER_GENOME,
    )
    with pytest.raises(ValueError, match="not found"):
        dva.genome_accuracy(run, "F9")


def test_parse_runs_errors() -> None:
    """Malformed tokens, unknown splits and repeated directories are errors."""
    with pytest.raises(ValueError, match="expected"):
        dva.parse_runs(["farthest=/x"])
    with pytest.raises(ValueError, match="split must be"):
        dva.parse_runs(["other:ctrl=/x"])
    with pytest.raises(ValueError, match="twice"):
        dva.parse_runs(["random:ctrl=/x", "random:ctrl=/x"])


def test_cli_table_correlations_and_csv(
    group: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Seed means per genome, rho -1 / +1 per split and the CSV layout."""
    out_csv = group / "out.csv"
    argv = _cli(group, "--csv", str(out_csv), "--run")
    argv += _runs(group, "farthest") + ["--run"] + _runs(group, "random")
    assert dva.main(argv) == 0
    text = capsys.readouterr().out
    assert "F0               farthest  0.010000      80.00" in text
    assert "R4               random    0.050000      70.00" in text

    with out_csv.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == [
        "kind",
        "accession",
        "split",
        "min_dist",
        "nearest_train",
        "acc_ctrl",
        "n_junctions_ctrl",
        "config",
        "n",
        "spearman_rho",
        "p_value",
        "n_perm",
    ]
    genomes = [r for r in rows if r["kind"] == "genome"]
    assert len(genomes) == 10
    f2 = next(r for r in genomes if r["accession"] == "F2")
    assert (f2["min_dist"], f2["nearest_train"], f2["acc_ctrl"]) == (
        "0.03",
        "T1",
        "70.0000",
    )
    assert f2["n_junctions_ctrl"] == str(PER_GENOME)
    corr = {r["split"]: r for r in rows if r["kind"] == "spearman"}
    assert set(corr) == {"farthest", "random", "pooled"}
    assert float(corr["farthest"]["spearman_rho"]) == pytest.approx(-1.0)
    assert float(corr["random"]["spearman_rho"]) == pytest.approx(1.0)
    assert int(corr["pooled"]["n"]) == 10
    # 2 of 120 permutations of 5 values reach |rho| = 1
    assert float(corr["farthest"]["p_value"]) == pytest.approx(2 / 120, abs=0.01)


def test_cli_single_split_without_pooled(
    group: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With one split there is no pooled correlation and no CSV by default."""
    assert dva.main(_cli(group, "--run", *_runs(group, "farthest"))) == 0
    text = capsys.readouterr().out
    assert "pooled" not in text
    assert "CSV:" not in text
    assert not list(group.glob("*.csv"))


def test_cli_errors(group: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A missing prediction file exits with 1; a bad token is a usage error."""
    argv = _cli(group, "--run", f"farthest:ctrl={group}/missing")
    assert dva.main(argv) == 1
    assert "not found" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        dva.main(_cli(group, "--run", "farthest-ctrl"))
    assert exc.value.code == 2
