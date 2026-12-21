"""Task lists of the assembly evaluation arrays on the test genomes.

Reads the test lists of the four splits (``test_{farthest,random}_10.txt`` of
groups A and B) and ``resolver_data_runs.tsv`` and writes, under ``--out``:

- ``genomes.tsv``: one row per unique test genome (a genome in two splits of
  its group is listed once), with its FASTA and the splits it belongs to;
  row n is task n of the reads array;
- ``tasks_baseline.tsv``: configurations that do not depend on a model
  (``oracle``, ``maxcov``, ``maxcov_repeat``, ``cut``), once per unique
  genome, and ``oracle`` again with the decision log;
- ``tasks_model.tsv``: ``model`` and ``model_repeat`` for every run of
  ``resolver_data_runs.tsv`` on every test genome of the run's split, with and
  without the decision log; reverse-complement augmentation runs (name with
  ``_rc_``) are left out.

Row n of a task file (after the header) is array task n. Main runs (no
decision log; quality metrics and times) come before analysis runs (with
``--decision-log``), so a partly finished array already has the metrics.
dnaasm is not in the arrays; dnaasm_eval_local.sh runs it on a local machine.
Standard library only::

    python3 assembly_eval_tasks.py --out ../../results/assembly_eval
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

HPC = Path(__file__).resolve().parent
GROUP_DIRS = {"a": "genomes_ecoli", "b": "genomes_enterobacteriaceae"}
SPLITS = ("farthest", "random")
# Longest first, so the slowest tasks do not start last.
BASELINE_CONFIGS = ("oracle", "maxcov", "maxcov_repeat", "cut")
MODEL_CONFIGS = ("model", "model_repeat")
# Configurations that write a decision log in the analysis run.
LOGGED_CONFIGS = ("oracle", "model", "model_repeat")
TASK_FIELDS = ("accession", "group", "config", "model_run", "run_kind", "splits")
GENOME_FIELDS = ("accession", "group", "fasta", "splits")
# Run name part of the reverse-complement augmentation runs, evaluated only on test CSVs.
ABLATION_TAG = "_rc_"


def read_list(path: Path) -> list[str]:
    """Return the non-empty lines of an accession list."""
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def read_genomes(data_dir: Path) -> list[dict[str, str]]:
    """Collect the unique test genomes of the four splits.

    Args:
        data_dir: Directory with ``genomes_ecoli/`` and
            ``genomes_enterobacteriaceae/``.

    Returns:
        One dict per genome (keys of :data:`GENOME_FIELDS`), in list order:
        group A farthest, A random, B farthest, B random.
    """
    genomes: dict[str, dict[str, str]] = {}
    for group, sub in GROUP_DIRS.items():
        for split in SPLITS:
            name = f"group_{group}/{split}"
            path = data_dir / sub / "output" / f"test_{split}_10.txt"
            for acc in read_list(path):
                row = genomes.setdefault(
                    acc,
                    {
                        "accession": acc,
                        "group": group,
                        "fasta": str(data_dir / sub / "fasta" / f"{acc}.fna"),
                        "splits": "",
                    },
                )
                if row["group"] != group:
                    raise ValueError(f"{acc} is a test genome of groups A and B")
                row["splits"] = ",".join(filter(None, [row["splits"], name]))
    return list(genomes.values())


def read_runs(path: Path) -> list[dict[str, str]]:
    """Read ``resolver_data_runs.tsv`` (``run_name``, ``split``, ``data``, ``seed``).

    Rows whose ``run_name`` contains :data:`ABLATION_TAG` are skipped.
    """
    with path.open(newline="") as f:
        rows = csv.DictReader(f, delimiter="\t")
        return [r for r in rows if ABLATION_TAG not in r["run_name"]]


def baseline_tasks(genomes: list[dict[str, str]]) -> list[dict[str, str]]:
    """Baseline configurations once per genome, then ``oracle`` with the log."""
    tasks = []
    for run_kind in ("main", "analysis"):
        for config in BASELINE_CONFIGS:
            if run_kind == "analysis" and config not in LOGGED_CONFIGS:
                continue
            for g in genomes:
                tasks.append(
                    {
                        "accession": g["accession"],
                        "group": g["group"],
                        "config": config,
                        "model_run": "-",
                        "run_kind": run_kind,
                        "splits": g["splits"],
                    }
                )
    return tasks


def model_tasks(
    genomes: list[dict[str, str]], runs: list[dict[str, str]]
) -> list[dict[str, str]]:
    """``model`` and ``model_repeat`` of every run on the test genomes of its split."""
    tasks = []
    for run_kind in ("main", "analysis"):
        for run in runs:
            members = [g for g in genomes if run["split"] in g["splits"].split(",")]
            if not members:
                raise ValueError(f"no test genomes for split {run['split']}")
            for config in MODEL_CONFIGS:
                for g in members:
                    tasks.append(
                        {
                            "accession": g["accession"],
                            "group": g["group"],
                            "config": config,
                            "model_run": run["run_name"],
                            "run_kind": run_kind,
                            "splits": run["split"],
                        }
                    )
    return tasks


def write_tsv(path: Path, fields: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    """Write ``rows`` as a TAB-separated file with a header."""
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(fields), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Write the three files and print the array sizes."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True, help="evaluation directory")
    p.add_argument("--data-dir", type=Path, default=HPC / "data")
    p.add_argument("--runs", type=Path, default=HPC / "resolver_data_runs.tsv")
    args = p.parse_args()

    genomes = read_genomes(args.data_dir)
    runs = read_runs(args.runs)
    baseline = baseline_tasks(genomes)
    model = model_tasks(genomes, runs)
    args.out.mkdir(parents=True, exist_ok=True)
    write_tsv(args.out / "genomes.tsv", GENOME_FIELDS, genomes)
    write_tsv(args.out / "tasks_baseline.tsv", TASK_FIELDS, baseline)
    write_tsv(args.out / "tasks_model.tsv", TASK_FIELDS, model)
    for name, rows in (
        ("genomes.tsv", genomes),
        ("tasks_baseline.tsv", baseline),
        ("tasks_model.tsv", model),
    ):
        print(f"{args.out / name}: {len(rows)} rows (--array=1-{len(rows)})")


if __name__ == "__main__":
    main()
