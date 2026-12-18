"""Tables of the assembly evaluation on the test genomes.

Reads the task files of ``assembly_eval_tasks.py`` and the run directories
of ``tasks/assembly_eval.sh`` under ``--eval-dir`` and writes, to ``--out``
(default ``<eval-dir>/summary``):

- ``runs.tsv``: one row per task, i.e. per (genome, configuration, seed,
  run), with status, times, md5 sums, ``git_head``, node and CPU model, the
  QUAST metrics of both variants (``<metric>_min500``, ``<metric>_all``) and
  the decision-log counters;
- ``summary.tsv``: per split, configuration, QUAST variant and metric, the
  mean over the split's test genomes for every seed and the mean, standard
  deviation, minimum and maximum of these per-seed means;
- ``pairwise.tsv``: per split, model configuration and seed (and ``mean``,
  the per-genome mean over seeds), on how many genomes the model is better,
  worse or equal to ``maxcov`` (``model_repeat`` against ``maxcov_repeat``),
  with the two-sided sign test p-value (ties dropped);
- ``decision_log.tsv``: decision-log counters summed per split,
  configuration and seed, with ``chosen = label`` as a share of Known;
- ``timing.tsv``: median, minimum and maximum wall time and the largest
  maximum RSS of every configuration of every ``assembly_timing.sh`` job,
  with the node, CPU model and core counts;
- ``checks.tsv``: the main and analysis runs of a configuration must have
  the same contigs md5, every task of a genome the md5 of its reads file,
  the decision-log TSV the counts of its summary line, and a timed run the
  contigs md5 of the same configuration in the arrays.

With ``--dnaasm-dir`` (the ``EVAL_DIR`` of ``dnaasm_eval_local.sh``) the
local dnaasm runs are added as configuration ``dnaasm`` with task file
``dnaasm_local``, without times. Their reads md5 is checked against the reads
of the evaluation like that of every task, and a dnaasm genome missing from
``genomes.tsv`` fails a check. Without it the tables have no dnaasm.

A baseline genome in two splits counts in both. Times in ``runs.tsv`` come
from array tasks sharing nodes and are not the reported times
(``assembly_timing.sh``). The exit code is 1 when a check fails. Standard
library only::

    python3 aggregate_assembly_eval.py --eval-dir ../../results/assembly_eval \
        --dnaasm-dir ../../results/assembly_eval_dnaasm
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HPC = Path(__file__).resolve().parent
TASK_FILES = ("tasks_baseline.tsv", "tasks_model.tsv")
VARIANTS = ("min500", "all")
SPLITS = ("group_a/farthest", "group_a/random", "group_b/farthest", "group_b/random")
SEEDS = ("42", "123", "7")

# QUAST report.tsv rows kept, as in experiments/eval_contigs.py, plus the
# duplication ratio, which shows whether both strands of dnaasm were deduplicated.
METRICS = {
    "# contigs": "contigs",
    "N50": "n50",
    "NG50": "ng50",
    "NGA50": "nga50",
    "Total length": "total_length",
    "Genome fraction (%)": "genome_fraction",
    "Duplication ratio": "duplication_ratio",
    "# misassemblies": "misassemblies",
    "Misassembled contigs length": "misassembled_length",
    "# mismatches per 100 kbp": "mismatches_per_100kbp",
}
TIME_FIELDS = {
    "Elapsed (wall clock) time": "wall_s",
    "User time (seconds)": "user_s",
    "System time (seconds)": "sys_s",
    "Maximum resident set size (kbytes)": "max_rss_kb",
}
META_FIELDS = (
    "contigs_md5",
    "reads_md5",
    "onnx_md5",
    "dedup_md5",
    "git_head",
    "git_status_lines",
    "hostname",
    "cpu_model",
    "n_cpus",
    "slurm_job",
    "quast_version",
)
LOG_FIELDS = (
    "log_rows",
    "log_decisions",
    "log_known",
    "log_chosen_eq_label",
    "log_ambiguous",
    "log_not_found",
    "log_cut",
    "log_repeat_known",
    "log_repeat_ambiguous",
    "log_repeat_not_found",
)
# Pairs of the sign test: model configuration and its baseline; metric and
# whether higher is better.
PAIRS = (("model", "maxcov"), ("model_repeat", "maxcov_repeat"))
PAIR_METRICS = (
    ("nga50", True),
    ("misassemblies", False),
    ("genome_fraction", True),
    ("contigs", False),
)
SUMMARY_LINE = re.compile(
    r"Decision log: (\d+) rows .*\(label Known (\d+), chosen = label (\d+); "
    r"Ambiguous (\d+); NotFound (\d+)"
)


def read_tsv(path: Path) -> list[dict[str, str]]:
    """Rows of a TAB-separated file with a header."""
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_key_value(path: Path) -> dict[str, str]:
    """``key<TAB>value`` lines of ``task.tsv``; a repeated key keeps the last value."""
    out = {}
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("\t")
        if sep:
            out[key] = value
    return out


def seconds(value: str) -> float:
    """Seconds from ``h:mm:ss`` or ``m:ss.ss`` (``Elapsed`` of ``time -v``)."""
    total = 0.0
    for part in value.split(":"):
        total = total * 60 + float(part)
    return total


def read_time(path: Path) -> dict[str, str]:
    """Wall, user and system time and maximum RSS from a ``time -v`` file."""
    out = {col: "" for col in TIME_FIELDS.values()}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        key, _, value = line.strip().rpartition(": ")
        for prefix, col in TIME_FIELDS.items():
            if key.startswith(prefix):
                out[col] = f"{seconds(value):.2f}" if col == "wall_s" else value
    return out


def read_quast(path: Path) -> dict[str, str]:
    """Kept metrics from a QUAST ``report.tsv``; empty when the file is missing."""
    if not path.exists():
        return {col: "" for col in METRICS.values()}
    rows = dict(
        line.rstrip("\n").split("\t", 1)
        for line in path.read_text().splitlines()
        if "\t" in line
    )
    return {col: rows.get(name, "-") for name, col in METRICS.items()}


def read_decision_log(path: Path) -> dict[str, int]:
    """Counters of a ``--decision-log`` TSV.

    Rows with ``chosen = repeat`` are cuts of ``--cut-inside-repeat`` and are
    counted apart from the resolver's decisions. Labels: a base for Known,
    ``ambiguous``, ``NA`` for NotFound.
    """
    c = dict.fromkeys(LOG_FIELDS, 0)
    for row in read_tsv(path):
        c["log_rows"] += 1
        label, chosen = row["label"], row["chosen"]
        kind = (
            "ambiguous"
            if label == "ambiguous"
            else "not_found"
            if label == "NA"
            else "known"
        )
        if chosen == "repeat":
            c[f"log_repeat_{kind}"] += 1
            continue
        c["log_decisions"] += 1
        c[f"log_{kind}"] += 1
        if chosen == "-":
            c["log_cut"] += 1
        elif kind == "known" and chosen == label:
            c["log_chosen_eq_label"] += 1
    return c


def summary_line_check(counts: dict[str, int], stdout: Path) -> str:
    """Compare the TSV counters with the ``Decision log:`` line of the run.

    Returns:
        ``""`` when they agree, otherwise a description of the difference.
    """
    match = None
    if stdout.exists():
        match = SUMMARY_LINE.search(stdout.read_text())
    if match is None:
        return "no 'Decision log:' line in stdout.log"
    rows, known, chosen, ambiguous, not_found = (int(g) for g in match.groups())
    tsv = (
        counts["log_rows"],
        counts["log_known"] + counts["log_repeat_known"],
        counts["log_chosen_eq_label"],
        counts["log_ambiguous"] + counts["log_repeat_ambiguous"],
        counts["log_not_found"] + counts["log_repeat_not_found"],
    )
    line = (rows, known, chosen, ambiguous, not_found)
    if tsv == line:
        return ""
    return f"TSV rows/Known/chosen=label/Ambiguous/NotFound {tsv}, stdout {line}"


def label_of(task: dict[str, str]) -> str:
    """Directory name of a configuration: ``config`` or ``config@model_run``."""
    if task["model_run"] == "-":
        return task["config"]
    return f"{task['config']}@{task['model_run']}"


def run_row(
    d: Path,
    task: dict[str, str],
    task_file: str,
    task_id: str,
    train: dict[str, str],
) -> tuple[dict[str, str], dict[str, str] | None]:
    """The ``runs.tsv`` row of run directory ``d`` and its decision-log check.

    Args:
        d: Run directory (``.../<main|analysis>``, without ``.tmp``).
        task: Task row (keys of ``assembly_eval_tasks.TASK_FIELDS``).
        task_file: Name of the task file, ``dnaasm_local`` for local dnaasm.
        task_id: Row number in the task file.
        train: Row of ``resolver_data_runs.tsv`` of the task's model, or ``{}``.

    Returns:
        ``(row, check)``; ``check`` is ``None`` without a decision log. A run
        without ``status ok`` has status ``failed`` (its ``.tmp`` directory
        exists) or ``missing``.
    """
    row = {
        "task_file": task_file,
        "task_id": task_id,
        "accession": task["accession"],
        "group": task["group"],
        "splits": task["splits"],
        "config": task["config"],
        "train_data": train.get("data", "-"),
        "seed": train.get("seed", "-"),
        "model_run": task["model_run"],
        "run_kind": task["run_kind"],
    }
    meta = read_key_value(d / "task.tsv") if (d / "task.tsv").exists() else {}
    row["status"] = meta.get("status", "")
    if row["status"] != "ok":
        tmp = d.with_name(d.name + ".tmp")
        row["status"] = "failed" if tmp.exists() else "missing"
    row.update(read_time(d / "time.txt"))
    row.update({k: meta.get(k, "") for k in META_FIELDS})
    for variant in VARIANTS:
        q = read_quast(d / "quast" / variant / "report.tsv")
        row.update({f"{k}_{variant}": v for k, v in q.items()})
    log = d / "decisions.tsv"
    if row["status"] != "ok" or not log.exists():
        row.update(dict.fromkeys(LOG_FIELDS, ""))
        return row, None
    counts = read_decision_log(log)
    row.update({k: str(v) for k, v in counts.items()})
    problem = summary_line_check(counts, d / "stdout.log")
    check = {
        "check": "decision_log_summary",
        "accession": task["accession"],
        "label": label_of(task),
        "expected": "stdout summary line",
        "found": problem or "equal",
        "ok": "no" if problem else "yes",
    }
    return row, check


def collect_runs(
    eval_dir: Path, runs_tsv: Path
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """One row per task of the task files, and the decision-log checks."""
    model_runs = {r["run_name"]: r for r in read_tsv(runs_tsv)}
    rows, checks = [], []
    for name in TASK_FILES:
        path = eval_dir / name
        if not path.exists():
            continue
        for task_id, task in enumerate(read_tsv(path), start=1):
            d = (
                eval_dir
                / "runs"
                / task["accession"]
                / label_of(task)
                / task["run_kind"]
            )
            train = model_runs.get(task["model_run"], {})
            row, check = run_row(d, task, name, str(task_id), train)
            rows.append(row)
            if check:
                checks.append(check)
    return rows, checks


def collect_dnaasm(
    dnaasm_dir: Path, eval_dir: Path
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Rows of the local dnaasm runs (``dnaasm_eval_local.sh``).

    Group and splits of a genome come from ``genomes.tsv`` of the evaluation;
    a run of a genome missing there is left out and fails a check.

    Returns:
        ``(rows, checks)``.
    """
    genomes_tsv = eval_dir / "genomes.tsv"
    genomes = (
        {g["accession"]: g for g in read_tsv(genomes_tsv)}
        if genomes_tsv.exists()
        else {}
    )
    accessions = sorted(
        {p.parents[1].name for p in (dnaasm_dir / "runs").glob("*/dnaasm/main*")}
    )
    rows, checks = [], []
    for task_id, acc in enumerate(accessions, start=1):
        if acc not in genomes:
            checks.append(
                {
                    "check": "dnaasm_genome",
                    "accession": acc,
                    "label": "dnaasm",
                    "expected": f"accession in {genomes_tsv}",
                    "found": "missing",
                    "ok": "no",
                }
            )
            continue
        task = {
            "accession": acc,
            "group": genomes[acc]["group"],
            "config": "dnaasm",
            "model_run": "-",
            "run_kind": "main",
            "splits": genomes[acc]["splits"],
        }
        d = dnaasm_dir / "runs" / acc / "dnaasm" / "main"
        row, _ = run_row(d, task, "dnaasm_local", str(task_id), {})
        rows.append(row)
    return rows, checks


def md5_checks(rows: list[dict[str, str]], eval_dir: Path) -> list[dict[str, str]]:
    """Contigs of main and analysis runs, and the reads md5 of every task."""
    checks = []
    by_label: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for r in rows:
        if r["status"] == "ok":
            by_label[(r["accession"], label_of(r))][r["run_kind"]] = r["contigs_md5"]
    for (acc, label), kinds in sorted(by_label.items()):
        if "analysis" not in kinds or "main" not in kinds:
            continue
        ok = kinds["main"] == kinds["analysis"]
        checks.append(
            {
                "check": "contigs_main_vs_analysis",
                "accession": acc,
                "label": label,
                "expected": kinds["main"],
                "found": kinds["analysis"],
                "ok": "yes" if ok else "no",
            }
        )
    for acc in sorted({r["accession"] for r in rows if r["status"] == "ok"}):
        md5_file = eval_dir / "reads" / f"{acc}.fasta.md5"
        expected = md5_file.read_text().split()[0] if md5_file.exists() else "missing"
        found = sorted(
            {
                r["reads_md5"]
                for r in rows
                if r["accession"] == acc and r["status"] == "ok"
            }
        )
        checks.append(
            {
                "check": "reads_md5",
                "accession": acc,
                "label": "all tasks",
                "expected": expected,
                "found": ",".join(found),
                "ok": "yes" if found == [expected] else "no",
            }
        )
    return checks


def number(value: str) -> float | None:
    """A float, or ``None`` for an empty cell or QUAST's ``-``."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def config_key(row: dict[str, str]) -> tuple[str, str]:
    """``(config, train_data)``; ``train_data`` is ``-`` for baselines."""
    return row["config"], row["train_data"]


def split_values(
    rows: list[dict[str, str]], column: str
) -> dict[tuple[str, tuple[str, str], str], dict[str, float]]:
    """Per (split, configuration, seed): ``{accession: value}`` of main runs."""
    out: dict[tuple[str, tuple[str, str], str], dict[str, float]] = defaultdict(dict)
    for r in rows:
        if r["status"] != "ok" or r["run_kind"] != "main":
            continue
        value = number(r.get(column, ""))
        if value is None:
            continue
        for split in r["splits"].split(","):
            out[(split, config_key(r), r["seed"])][r["accession"]] = value
    return out


def seed_order(seed: str) -> tuple[int, str]:
    """Sort key: the seeds of ``config.sh`` in its order, then anything else."""
    return (SEEDS.index(seed) if seed in SEEDS else len(SEEDS), seed)


def fmt(value: float | None) -> str:
    """Three decimals, or ``-``."""
    return "-" if value is None else f"{value:.3f}"


def summarize(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Mean over genomes per seed, then mean, SD, min and max over seeds."""
    columns = [(f"{m}_{v}", v, m) for v in VARIANTS for m in METRICS.values()]
    columns += [("wall_s", "-", "wall_s"), ("max_rss_kb", "-", "max_rss_kb")]
    out = []
    for column, variant, metric in columns:
        values = split_values(rows, column)
        groups: dict[tuple[str, tuple[str, str]], dict[str, dict[str, float]]] = (
            defaultdict(dict)
        )
        for (split, key, seed), per_genome in values.items():
            groups[(split, key)][seed] = per_genome
        for (split, (config, data)), seeds in sorted(groups.items()):
            names = sorted(seeds, key=seed_order)
            means = [statistics.mean(seeds[s].values()) for s in names]
            out.append(
                {
                    "split": split,
                    "config": config,
                    "train_data": data,
                    "quast_min_contig": variant,
                    "metric": metric,
                    "seeds": ",".join(names),
                    "n_genomes": ",".join(str(len(seeds[s])) for s in names),
                    "seed_means": ",".join(fmt(m) for m in means),
                    "mean": fmt(statistics.mean(means)),
                    "sd_seeds": fmt(statistics.stdev(means)) if len(means) > 1 else "-",
                    "min_seeds": fmt(min(means)),
                    "max_seeds": fmt(max(means)),
                }
            )
    return out


def sign_test(better: int, worse: int) -> float:
    """Two-sided exact sign test p-value; 1 when there is no untied genome."""
    n = better + worse
    if n == 0:
        return 1.0
    k = min(better, worse)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def pairwise(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Per-genome comparison of each model configuration with its baseline."""
    out = []
    for variant in VARIANTS:
        for metric, higher_better in PAIR_METRICS:
            values = split_values(rows, f"{metric}_{variant}")
            for split in SPLITS:
                for model, base in PAIRS:
                    ref = values.get((split, (base, "-"), "-"), {})
                    for data in ("oracle", "cut"):
                        seeds = {
                            seed: v
                            for (s, (c, d), seed), v in values.items()
                            if s == split and c == model and d == data
                        }
                        if not seeds:
                            continue
                        order = sorted(seeds, key=seed_order)
                        common = set.intersection(*(set(seeds[s]) for s in order))
                        seeds["mean"] = {
                            acc: statistics.mean(seeds[s][acc] for s in order)
                            for acc in common
                        }
                        for seed in [*order, "mean"]:
                            accs = sorted(set(seeds[seed]) & set(ref))
                            diffs = [seeds[seed][a] - ref[a] for a in accs]
                            if not higher_better:
                                diffs = [-d for d in diffs]
                            better = sum(d > 0 for d in diffs)
                            worse = sum(d < 0 for d in diffs)
                            out.append(
                                {
                                    "split": split,
                                    "config": model,
                                    "train_data": data,
                                    "baseline": base,
                                    "seed": seed,
                                    "quast_min_contig": variant,
                                    "metric": metric,
                                    "better_is": "higher" if higher_better else "lower",
                                    "n_genomes": str(len(accs)),
                                    "n_better": str(better),
                                    "n_worse": str(worse),
                                    "n_equal": str(len(accs) - better - worse),
                                    "sign_test_p": f"{sign_test(better, worse):.4f}",
                                }
                            )
    return out


def decision_log_table(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Decision-log counters summed per split, configuration and seed."""
    sums: dict[tuple[str, str, str, str], dict[str, int]] = {}
    genomes: dict[tuple[str, str, str, str], int] = defaultdict(int)
    for r in rows:
        if r["status"] != "ok" or r["run_kind"] != "analysis" or not r["log_rows"]:
            continue
        for split in r["splits"].split(","):
            key = (split, r["config"], r["train_data"], r["seed"])
            acc = sums.setdefault(key, dict.fromkeys(LOG_FIELDS, 0))
            for f in LOG_FIELDS:
                acc[f] += int(r[f])
            genomes[key] += 1
    out = []
    for (split, config, data, seed), c in sorted(
        sums.items(), key=lambda kv: (*kv[0][:3], seed_order(kv[0][3]))
    ):
        share = c["log_chosen_eq_label"] / c["log_known"] if c["log_known"] else None
        out.append(
            {
                "split": split,
                "config": config,
                "train_data": data,
                "seed": seed,
                "n_genomes": str(genomes[(split, config, data, seed)]),
                **{f: str(v) for f, v in c.items()},
                "chosen_eq_label_share": fmt(share),
            }
        )
    return out


def timing_tables(
    eval_dir: Path, rows: list[dict[str, str]]
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Median times of every ``assembly_timing.sh`` job, and their md5 checks.

    The contigs of a timed run must have the md5 of the main run of the same
    genome and configuration in the arrays (when that run exists).

    Returns:
        ``(table, checks)``; one table row per job and configuration, with the
        node description from ``node.tsv``.
    """
    main_md5 = {
        (r["accession"], label_of(r)): r["contigs_md5"]
        for r in rows
        if r["status"] == "ok" and r["run_kind"] == "main"
    }
    table, checks = [], []
    for job_dir in sorted((eval_dir / "timing").glob("*/")):
        if not (job_dir / "timing.tsv").exists():
            continue
        node = read_key_value(job_dir / "node.tsv")
        acc, model_run = node.get("accession", ""), node.get("model_run", "")
        runs: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in read_tsv(job_dir / "timing.tsv"):
            runs[r["config"]].append(r)
        for config, reps in runs.items():
            label = f"{config}@{model_run}" if config.startswith("model") else config
            walls = [float(r["wall_s"]) for r in reps if r["exit_code"] == "0"]
            rss = [float(r["max_rss_kb"]) for r in reps if r["exit_code"] == "0"]
            table.append(
                {
                    "job": job_dir.name,
                    "accession": acc,
                    "config": label,
                    "n_reps": str(len(reps)),
                    "n_ok": str(len(walls)),
                    "wall_s_median": fmt(statistics.median(walls) if walls else None),
                    "wall_s_min": fmt(min(walls) if walls else None),
                    "wall_s_max": fmt(max(walls) if walls else None),
                    "max_rss_kb_max": fmt(max(rss) if rss else None),
                    **{
                        k: node.get(k, "")
                        for k in (
                            "hostname",
                            "cpu_model",
                            "cpus",
                            "sockets",
                            "cores_per_socket",
                            "threads_per_core",
                            "oversubscribe",
                            "other_jobs_on_node",
                            "git_head",
                        )
                    },
                }
            )
            expected = main_md5.get((acc, label))
            if expected is None:
                continue
            found = sorted({r["contigs_md5"] for r in reps})
            checks.append(
                {
                    "check": "timing_contigs",
                    "accession": acc,
                    "label": f"{label} (timing job {job_dir.name})",
                    "expected": expected,
                    "found": ",".join(found),
                    "ok": "yes" if found == [expected] else "no",
                }
            )
    return table, checks


def write(
    path: Path, rows: list[dict[str, str]], fields: list[str] | None = None
) -> None:
    """Write ``rows`` as TSV (header only when there are no rows and no fields)."""
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    """Write the tables; return 1 when a check fails."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, help="default: <eval-dir>/summary")
    p.add_argument("--runs", type=Path, default=HPC / "resolver_data_runs.tsv")
    p.add_argument(
        "--dnaasm-dir",
        type=Path,
        help="EVAL_DIR of dnaasm_eval_local.sh; without it there are no dnaasm rows",
    )
    args = p.parse_args(argv)
    out = args.out or args.eval_dir / "summary"
    out.mkdir(parents=True, exist_ok=True)

    rows, checks = collect_runs(args.eval_dir, args.runs)
    if args.dnaasm_dir:
        dnaasm_rows, dnaasm_checks = collect_dnaasm(args.dnaasm_dir, args.eval_dir)
        rows += dnaasm_rows
        checks += dnaasm_checks
    timing, timing_checks = timing_tables(args.eval_dir, rows)
    checks = md5_checks(rows, args.eval_dir) + checks + timing_checks
    check_fields = ["check", "accession", "label", "expected", "found", "ok"]
    write(out / "runs.tsv", rows)
    write(out / "summary.tsv", summarize(rows))
    write(out / "pairwise.tsv", pairwise(rows))
    write(out / "decision_log.tsv", decision_log_table(rows))
    write(out / "checks.tsv", checks, check_fields)
    if timing:
        write(out / "timing.tsv", timing)

    for name in (*TASK_FILES, "dnaasm_local"):
        sel = [r for r in rows if r["task_file"] == name]
        if sel:
            status = defaultdict(int)
            for r in sel:
                status[r["status"]] += 1
            print(
                f"{name}: {len(sel)} tasks, "
                + ", ".join(f"{k} {v}" for k, v in sorted(status.items()))
            )
    failed = [c for c in checks if c["ok"] != "yes"]
    for c in failed:
        print(
            f"CHECK FAILED {c['check']}: {c['accession']} {c['label']}: "
            f"expected {c['expected']}, found {c['found']}"
        )
    print(f"{len(checks)} checks, {len(failed)} failed; tables in {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
