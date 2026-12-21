"""Tests for the assembly evaluation scripts in experiments/hpc.

Covers the task lists of ``assembly_eval_tasks.py`` (real genome lists and
``resolver_data_runs.tsv``), the commands of ``tasks/assembly_eval.sh`` in
``DRY_RUN`` mode, the local dnaasm script ``dnaasm_eval_local.sh`` with stub
``docker`` and QUAST, the strand deduplication of ``dedup_strands.py`` and the
tables and checks of ``aggregate_assembly_eval.py`` on synthetic run
directories.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[3]
HPC = REPO / "experiments" / "hpc"


def _load(name: str) -> ModuleType:
    """Import a script from experiments/hpc by path."""
    spec = importlib.util.spec_from_file_location(name, HPC / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


tasks_mod = _load("assembly_eval_tasks")
dedup_mod = _load("dedup_strands")
agg = _load("aggregate_assembly_eval")


def _tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


# --- task lists -------------------------------------------------------------


@pytest.fixture(scope="module")
def real_tasks(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Task files generated from the genome lists in the repository."""
    out = tmp_path_factory.mktemp("tasks")
    subprocess.run(
        [sys.executable, str(HPC / "assembly_eval_tasks.py"), "--out", str(out)],
        check=True,
        capture_output=True,
    )
    return out


def test_unique_genomes_and_shared_splits(real_tasks: Path) -> None:
    genomes = _tsv(real_tasks / "genomes.tsv")
    assert len(genomes) == 38
    assert len({g["accession"] for g in genomes}) == 38
    shared = {g["accession"] for g in genomes if "," in g["splits"]}
    assert shared == {"GCF_017639185.1", "GCF_041316455.1"}
    for g in genomes:
        if g["accession"] in shared:
            assert g["splits"] == "group_a/farthest,group_a/random"


def test_baseline_tasks(real_tasks: Path) -> None:
    rows = _tsv(real_tasks / "tasks_baseline.tsv")
    assert len(rows) == 190
    main = [r for r in rows if r["run_kind"] == "main"]
    analysis = [r for r in rows if r["run_kind"] == "analysis"]
    assert {r["config"] for r in main} == {"cut", "maxcov", "maxcov_repeat", "oracle"}
    assert {r["config"] for r in analysis} == {"oracle"}
    assert rows.index(analysis[0]) == len(main)
    assert all(r["model_run"] == "-" for r in rows)


def test_model_tasks(real_tasks: Path) -> None:
    rows = _tsv(real_tasks / "tasks_model.tsv")
    assert len(rows) == 600
    runs = {r["run_name"]: r for r in _tsv(HPC / "resolver_data_runs.tsv")}
    genomes = {g["accession"]: g for g in _tsv(real_tasks / "genomes.tsv")}
    per_run: dict[str, int] = {}
    for r in rows:
        run = runs[r["model_run"]]
        assert r["splits"] == run["split"]
        assert run["split"] in genomes[r["accession"]]["splits"].split(",")
        per_run[r["model_run"]] = per_run.get(r["model_run"], 0) + 1
    # 10 genomes x (model, model_repeat) x (main, analysis)
    assembled = [n for n in runs if tasks_mod.ABLATION_TAG not in n]
    assert len(assembled) == 15
    assert per_run == {name: 40 for name in assembled}
    cut_runs = {r["model_run"] for r in rows if runs[r["model_run"]]["data"] == "cut"}
    assert {runs[n]["split"] for n in cut_runs} == {"group_a/farthest"}


def _resolver_dry_run(script: str, task_id: int, **env: str) -> str:
    """Output of a resolver data task script in DRY_RUN mode."""
    result = subprocess.run(
        ["bash", str(HPC / "tasks" / script)],
        env={
            **os.environ,
            "ROOT": str(REPO),
            "SLURM_ARRAY_TASK_ID": str(task_id),
            "DRY_RUN": "1",
            **env,
        },
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


RESOLVER_RUNS = _tsv(HPC / "resolver_data_runs.tsv")


def test_resolver_runs_use_context_len_100() -> None:
    """18 runs; training and evaluation use the assembler window of 100 nt."""
    assert len(RESOLVER_RUNS) == 18
    assert len({r["run_name"] for r in RESOLVER_RUNS}) == 18
    for r in RESOLVER_RUNS:
        train = r["train_flags"].split()
        assert train[train.index("--context_len") + 1] == "100"
        assert train.count("--context_len") == 1
        assert r["eval_flags"].split() == ["--context_len", "100"]


def test_only_rc_runs_drop_no_rc() -> None:
    """Rows 1-15 train with --no_rc; rows 16-18 are their RC augmentation copies."""
    for r in RESOLVER_RUNS[:15]:
        assert tasks_mod.ABLATION_TAG not in r["run_name"]
        assert r["train_flags"].split().count("--no_rc") == 1
    for r in RESOLVER_RUNS[15:]:
        assert tasks_mod.ABLATION_TAG in r["run_name"]
        assert "--no_rc" not in r["train_flags"].split()
        assert "--augment" in r["train_flags"].split()


@pytest.mark.parametrize(("base", "rc"), [(2, 16), (4, 17), (6, 18)])
def test_rc_runs_copy_a_farthest_oracle(base: int, rc: int) -> None:
    """Rows 16-18 repeat A farthest oracle (rows 2, 4, 6) without --no_rc only."""
    b, a = RESOLVER_RUNS[base - 1], RESOLVER_RUNS[rc - 1]
    assert b["split"] == "group_a/farthest" and b["data"] == "oracle"
    assert a["run_name"] == b["run_name"].replace("oracle_", "oracle_rc_")
    for key in ("split", "data", "seed", "eval_flags"):
        assert a[key] == b[key]
    assert a["train_flags"] == b["train_flags"].replace(" --no_rc", "")

    train = _resolver_dry_run("train_resolver_data.sh", rc)
    assert "--augment" in train
    assert "--no_rc" not in train
    assert f"--run_name {a['run_name']}" in train


def test_assembly_skips_rc_runs() -> None:
    """read_runs drops the RC runs, so the model tasks list only rows 1-15."""
    runs = tasks_mod.read_runs(HPC / "resolver_data_runs.tsv")
    assert [r["run_name"] for r in runs] == [r["run_name"] for r in RESOLVER_RUNS[:15]]


@pytest.mark.parametrize("task_id", range(1, len(RESOLVER_RUNS) + 1))
def test_resolver_run_commands_pass_context_len_100(task_id: int) -> None:
    """Training and oracle evaluation commands of every row pass --context_len 100."""
    run = RESOLVER_RUNS[task_id - 1]
    train = _resolver_dry_run("train_resolver_data.sh", task_id)
    assert "--context_len 100" in train
    assert f"--seed {run['seed']}" in train
    assert f"/data/training/{run['data']}/{run['split']}_train" in train
    evaluate = _resolver_dry_run(
        "eval_resolver_data.sh", task_id, TEST_VARIANT="oracle"
    )
    commands = [line for line in evaluate.splitlines() if not line.startswith("#")]
    assert commands
    for line in commands:
        assert f"/results/resolver_data/{run['run_name']}/checkpoints/" in line
        assert line.endswith("--context_len 100")


# --- task commands ----------------------------------------------------------


def _dry_run(tmp_path: Path, task: dict[str, str], kind: str = "model") -> str:
    """Output of ``tasks/assembly_eval.sh`` in DRY_RUN mode for one task row."""
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir(exist_ok=True)
    fasta = tmp_path / "g.fna"
    fasta.write_text(">chr\nACGTACGTAC\nGT\n>plasmid\nAAAA\n")
    (eval_dir / "genomes.tsv").write_text(
        f"accession\tgroup\tfasta\tsplits\nG1\ta\t{fasta}\tgroup_a/farthest\n"
    )
    fields = tasks_mod.TASK_FIELDS
    (eval_dir / f"tasks_{kind}.tsv").write_text(
        "\t".join(fields) + "\n" + "\t".join(task[f] for f in fields) + "\n"
    )
    env = {
        **os.environ,
        "ROOT": str(REPO),
        "EVAL_DIR": str(eval_dir),
        "ONNX_DIR": "/models",
        "EVAL_TASKS": kind,
        "SLURM_ARRAY_TASK_ID": "1",
        "DRY_RUN": "1",
    }
    result = subprocess.run(
        ["bash", str(HPC / "tasks" / "assembly_eval.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def _task(config: str, run_kind: str, model_run: str = "-") -> dict[str, str]:
    return {
        "accession": "G1",
        "group": "a",
        "config": config,
        "model_run": model_run,
        "run_kind": run_kind,
        "splits": "group_a/farthest",
    }


def test_model_repeat_analysis_command(tmp_path: Path) -> None:
    out = _dry_run(tmp_path, _task("model_repeat", "analysis", "a_farthest_oracle_s42"))
    cmd = next(line for line in out.splitlines() if " assemble " in line)
    for part in (
        "--kmer-length 21",
        "--resolver model --model /models/a_farthest_oracle_s42.onnx",
        "--cut-inside-repeat",
        "--reference",
        "model_repeat@a_farthest_oracle_s42/analysis.tmp/decisions.tsv",
        "/usr/bin/time -v",
    ):
        assert part in cmd
    assert "quast" not in out


def test_main_runs_have_no_decision_log(tmp_path: Path) -> None:
    out = _dry_run(tmp_path, _task("model", "main", "b_random_oracle_s7"))
    cmd = next(line for line in out.splitlines() if " assemble " in line)
    assert "--decision-log" not in cmd
    assert "--reference" not in cmd
    assert "--cut-inside-repeat" not in cmd
    quast = [line for line in out.splitlines() if "quast.py" in line]
    assert [q.split("--min-contig ")[1].split()[0] for q in quast] == ["500", "21"]


def test_baseline_commands(tmp_path: Path) -> None:
    out = _dry_run(tmp_path, _task("oracle", "main"), "baseline")
    assert "--resolver oracle --reference" in out
    assert "--decision-log" not in out
    out = _dry_run(tmp_path, _task("maxcov_repeat", "main"), "baseline")
    assert "--resolver maxcov --cut-inside-repeat" in out


def test_analysis_run_of_unlogged_config_fails(tmp_path: Path) -> None:
    with pytest.raises(subprocess.CalledProcessError):
        _dry_run(tmp_path, _task("maxcov", "analysis"), "baseline")


# --- local dnaasm -----------------------------------------------------------

DNAASM_DIGEST = (
    "sha256:771f7163b9cd4ec2d55b2d168eadd8114467a1ff0a99ee067f1a297b25795cd0"
)
GENOME = ">chr\nACGTACGTAC\nGT\n>plasmid\nAAAA\n"
STUB_SIMULATE = """#!/bin/sh
while [ $# -gt 0 ]; do [ "$1" = --output ] && out=$2; shift; done
printf '>r1\\nACGT\\n' > "$out"
"""
# Writes a contig and its reverse complement to the directory mounted at /out.
STUB_DOCKER = """#!/bin/sh
[ "$1" = image ] && { echo sha256:stub; exit 0; }
while [ $# -gt 0 ]; do
    case "$2" in *:/out) out=${2%:/out} ;; esac
    shift
done
printf '>c1\\nAACG\\n>c2\\nCGTT\\n>c3\\nGGGA\\n' > "$out/contigs.fasta"
"""
STUB_QUAST = """#!/bin/sh
[ "$1" = --version ] && { echo "QUAST v5.2.0"; exit 0; }
while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; shift; done
mkdir -p "$out"
printf 'Assembly\\tdnaasm\\nNGA50\\t42\\n' > "$out/report.tsv"
"""


def _stub(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(0o755)
    return path


def _local_dnaasm(
    tmp_path: Path, reads_md5: str | None, dry_run: bool = False
) -> subprocess.CompletedProcess[str]:
    """``dnaasm_eval_local.sh G1`` with stub binary, docker and QUAST."""
    genomes = tmp_path / "data" / "genomes_ecoli" / "fasta"
    genomes.mkdir(parents=True, exist_ok=True)
    (genomes / "G1.fna").write_text(GENOME)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    _stub(bin_dir / "docker", STUB_DOCKER)
    eval_dir = tmp_path / "local"
    (eval_dir / "reads").mkdir(parents=True, exist_ok=True)
    if reads_md5 is not None:
        (eval_dir / "reads" / "G1.fasta.md5").write_text(f"{reads_md5}  G1.fasta\n")
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "EVAL_DIR": str(eval_dir),
        "GENOMES_DIR": str(tmp_path / "data"),
        "BIN": str(_stub(bin_dir / "dna-assembler", STUB_SIMULATE)),
        "QUAST": str(_stub(bin_dir / "quast.py", STUB_QUAST)),
        "DRY_RUN": "1" if dry_run else "0",
    }
    return subprocess.run(
        ["bash", str(HPC / "dnaasm_eval_local.sh"), "G1"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture(scope="module")
def stub_reads_md5(tmp_path_factory: pytest.TempPathFactory) -> str:
    """md5 of the reads file the stub simulator writes."""
    d = tmp_path_factory.mktemp("stub")
    out = d / "reads.fasta"
    subprocess.run(
        ["sh", str(_stub(d / "sim", STUB_SIMULATE)), "--output", str(out)], check=True
    )
    return hashlib.md5(out.read_bytes()).hexdigest()


def test_local_dnaasm_commands(tmp_path: Path) -> None:
    result = _local_dnaasm(tmp_path, None, dry_run=True)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    sim = next(line for line in lines if " simulate " in line)
    assert "--coverage 100 --seed 42" in sim
    cmd = next(line for line in lines if "dnaasm -assembly" in line)
    assert f"wkusmirek/dnaasm@{DNAASM_DIGEST}" in cmd
    # genome length: 12 + 4 bases over two records
    assert (
        "dnaasm -assembly -k 21 -genome_length 16 -correct 1 "
        "-paired_reads_algorithm 0 -i1_1 /reads/G1.fasta" in cmd
    )
    assert "time" not in cmd
    quast = [line for line in lines if "quast.py" in line]
    assert len(quast) == 2
    assert all("contigs.dedup.fasta" in q and "--labels dnaasm" in q for q in quast)

    # QUAST options are those of the HPC arrays
    hpc = _dry_run(tmp_path, _task("cut", "main"), "baseline")
    hpc_quast = [line for line in hpc.splitlines() if "quast.py" in line]

    def options(line: str) -> list[str]:
        words = line.split()
        return [w for w in words[2:] if "/" not in w and w not in ("cut", "dnaasm")]

    assert [options(q) for q in quast] == [options(q) for q in hpc_quast]


def test_local_dnaasm_reads_md5_mismatch(tmp_path: Path) -> None:
    result = _local_dnaasm(tmp_path, "0" * 32)
    assert result.returncode != 0
    assert "the HPC reads" in result.stderr
    assert not (tmp_path / "local" / "reads" / "G1.fasta").exists()
    assert not (tmp_path / "local" / "runs").exists()


def test_local_dnaasm_requires_hpc_md5(tmp_path: Path) -> None:
    result = _local_dnaasm(tmp_path, None)
    assert result.returncode != 0
    assert "G1.fasta.md5" in result.stderr


def test_local_dnaasm_run(tmp_path: Path, stub_reads_md5: str) -> None:
    result = _local_dnaasm(tmp_path, stub_reads_md5)
    assert result.returncode == 0, result.stderr
    run = tmp_path / "local" / "runs" / "G1" / "dnaasm" / "main"
    meta = agg.read_key_value(run / "task.tsv")
    assert meta["status"] == "ok"
    assert meta["reads_md5"] == stub_reads_md5
    assert meta["dnaasm_image"].endswith(DNAASM_DIGEST)
    assert not any("time" in key or "rss" in key for key in meta)
    assert not (run / "time.txt").exists()
    # c2 is the reverse complement of c1
    assert (run / "contigs.dedup.fasta").read_text() == ">c1\nAACG\n>c3\nGGGA\n"
    assert (run / "quast" / "all" / "report.tsv").exists()

    # the HPC evaluation with the same reads md5 takes the run in
    eval_dir = tmp_path / "eval"
    (eval_dir / "reads").mkdir(parents=True)
    (eval_dir / "reads" / "G1.fasta.md5").write_text(f"{stub_reads_md5}  G1.fasta\n")
    (eval_dir / "genomes.tsv").write_text(
        "accession\tgroup\tfasta\tsplits\nG1\ta\tx.fna\tgroup_a/farthest\n"
    )
    argv = ["--eval-dir", str(eval_dir), "--dnaasm-dir", str(tmp_path / "local")]
    assert agg.main(argv) == 0
    rows = _tsv(eval_dir / "summary" / "runs.tsv")
    assert [(r["config"], r["nga50_min500"], r["wall_s"]) for r in rows] == [
        ("dnaasm", "42", "")
    ]


# --- strand deduplication ---------------------------------------------------


def test_dedup_pairs_palindromes_and_unpaired() -> None:
    records = [
        ("c1", "AACG"),  # pair with c2, canonical
        ("c2", "CGTT"),
        ("c3", "ACGT"),  # palindrome, two copies -> one pair
        ("c4", "ACGT"),
        ("c5", "GGGA"),  # no reverse complement
        ("c6", "AT"),  # palindrome, single copy kept
    ]
    keep, stats = dedup_mod.dedup(records)
    assert [records[i][0] for i in keep] == ["c1", "c3", "c5", "c6"]
    assert stats["pairs"] == 2
    assert stats["unpaired_contigs"] == 2
    assert stats["unpaired_palindromic"] == 1
    assert stats["length_after"] == 4 + 4 + 4 + 2


def test_dedup_keeps_canonical_variant() -> None:
    keep, _ = dedup_mod.dedup([("a", "TTTG"), ("b", "CAAA")])
    assert keep == [1]


# --- aggregation ------------------------------------------------------------

QUAST_ROWS = (
    "# contigs",
    "N50",
    "NG50",
    "NGA50",
    "Total length",
    "Genome fraction (%)",
    "Duplication ratio",
    "# misassemblies",
    "Misassembled contigs length",
    "# mismatches per 100 kbp",
)
TIME_TXT = """\tCommand being timed: "dna-assembler assemble"
\tUser time (seconds): 100.50
\tSystem time (seconds): 2.25
\tElapsed (wall clock) time (h:mm:ss or m:ss): {wall}
\tMaximum resident set size (kbytes): 4057416
\tExit status: 0
"""
LOG_HEADER = (
    "resolver\tnode_seq\tcontig_len\tctx_len\tn_cand\tcands\tscores\tmargin"
    "\tchosen\tlabel\tctx_seq\n"
)


def _write_run(
    eval_dir: Path,
    task: dict[str, str],
    contigs_md5: str = "c0",
    nga50: float = 100,
    misassemblies: float = 5,
    log_rows: list[tuple[str, str]] | None = None,
    reads_md5: str = "r1",
    timed: bool = True,
) -> None:
    """A finished run directory as tasks/assembly_eval.sh writes it.

    ``timed=False`` leaves out ``time.txt``, as ``dnaasm_eval_local.sh`` does.
    """
    d = eval_dir / "runs" / task["accession"] / agg.label_of(task) / task["run_kind"]
    d.mkdir(parents=True)
    meta = {
        "git_head": "abc123",
        "hostname": "node1",
        "cpu_model": "Test CPU",
        "reads_md5": reads_md5,
        "contigs_md5": contigs_md5,
        "status": "ok",
    }
    (d / "task.tsv").write_text("".join(f"{k}\t{v}\n" for k, v in meta.items()))
    if timed:
        (d / "time.txt").write_text(TIME_TXT.format(wall="2:03.50"))
    if task["run_kind"] == "main":
        values = dict.fromkeys(QUAST_ROWS, "1")
        values.update({"NGA50": str(nga50), "# misassemblies": str(misassemblies)})
        for variant in ("min500", "all"):
            q = d / "quast" / variant
            q.mkdir(parents=True)
            (q / "report.tsv").write_text(
                "Assembly\tx\n" + "".join(f"{k}\t{v}\n" for k, v in values.items())
            )
    if log_rows is not None:
        (d / "decisions.tsv").write_text(
            LOG_HEADER
            + "".join(
                f"model\tN\t1\t1\t2\tAC\tNA\tNA\t{chosen}\t{label}\tA\n"
                for chosen, label in log_rows
            )
        )
        known = sum(lab in "ACGT" for _, lab in log_rows)
        eq = sum(c == lab for c, lab in log_rows if c not in ("-", "repeat"))
        amb = sum(lab == "ambiguous" for _, lab in log_rows)
        nf = sum(lab == "NA" for _, lab in log_rows)
        (d / "stdout.log").write_text(
            f"Decision log: {len(log_rows)} rows -> x (label Known {known}, "
            f"chosen = label {eq}; Ambiguous {amb}; NotFound {nf})\n"
        )


@pytest.fixture()
def eval_dir(tmp_path: Path) -> Path:
    """Two genomes of A farthest, maxcov, model on three seeds, oracle with a log.

    NGA50 per genome (G1, G2): maxcov 100, 100; model seed 42: 150, 90,
    seed 123: 120, 120, seed 7: 110, 80.
    """
    d = tmp_path / "eval"
    (d / "reads").mkdir(parents=True)
    for acc in ("G1", "G2"):
        (d / "reads" / f"{acc}.fasta.md5").write_text(f"r1  {acc}.fasta\n")
    fields = tasks_mod.TASK_FIELDS
    base, model = [], []
    split = "group_a/farthest"
    for acc in ("G1", "G2"):
        base.append(
            {
                "accession": acc,
                "group": "a",
                "config": "maxcov",
                "model_run": "-",
                "run_kind": "main",
                "splits": split,
            }
        )
        for kind in ("main", "analysis"):
            base.append({**base[-1], "config": "oracle", "run_kind": kind})
    nga = {"42": (150, 90), "123": (120, 120), "7": (110, 80)}
    for seed, values in nga.items():
        for acc, value in zip(("G1", "G2"), values):
            for kind in ("main", "analysis"):
                model.append(
                    {
                        "accession": acc,
                        "group": "a",
                        "config": "model",
                        "model_run": f"a_farthest_oracle_s{seed}",
                        "run_kind": kind,
                        "splits": split,
                        "nga50": value,
                    }
                )
    for name, rows in (("tasks_baseline.tsv", base), ("tasks_model.tsv", model)):
        (d / name).write_text(
            "\t".join(fields)
            + "\n"
            + "".join("\t".join(r[f] for f in fields) + "\n" for r in rows)
        )
    for t in base:
        log = [("A", "A"), ("C", "ambiguous")] if t["run_kind"] == "analysis" else None
        _write_run(d, t, contigs_md5=f"{t['accession']}-oracle", log_rows=log)
    for t in model:
        log = None
        if t["run_kind"] == "analysis":
            log = [("A", "A"), ("C", "A"), ("-", "G"), ("repeat", "NA"), ("G", "NA")]
        _write_run(
            d,
            t,
            contigs_md5=f"{t['accession']}-{t['model_run']}",
            nga50=t["nga50"],
            log_rows=log,
        )
    return d


def test_aggregate_tables(eval_dir: Path) -> None:
    assert agg.main(["--eval-dir", str(eval_dir)]) == 0
    out = eval_dir / "summary"
    runs = _tsv(out / "runs.tsv")
    assert len(runs) == 6 + 12
    assert {r["status"] for r in runs} == {"ok"}
    r = runs[0]
    assert (r["git_head"], r["hostname"], r["cpu_model"]) == (
        "abc123",
        "node1",
        "Test CPU",
    )
    assert r["wall_s"] == "123.50"
    assert r["max_rss_kb"] == "4057416"
    seeds = {(x["seed"], x["train_data"]) for x in runs if x["config"] == "model"}
    assert seeds == {("42", "oracle"), ("123", "oracle"), ("7", "oracle")}

    summary = {
        (s["config"], s["quast_min_contig"], s["metric"]): s
        for s in _tsv(out / "summary.tsv")
    }
    m = summary[("model", "min500", "nga50")]
    assert m["seeds"] == "42,123,7"
    assert m["n_genomes"] == "2,2,2"
    assert m["seed_means"] == "120.000,120.000,95.000"
    assert m["mean"] == "111.667"
    assert m["sd_seeds"] == "14.434"
    assert (m["min_seeds"], m["max_seeds"]) == ("95.000", "120.000")
    assert summary[("maxcov", "min500", "nga50")]["sd_seeds"] == "-"

    pw = {
        (p["seed"], p["quast_min_contig"], p["metric"]): p
        for p in _tsv(out / "pairwise.tsv")
    }
    p42 = pw[("42", "min500", "nga50")]
    assert (p42["n_better"], p42["n_worse"], p42["n_equal"]) == ("1", "1", "0")
    p123 = pw[("123", "min500", "nga50")]
    assert (p123["n_better"], p123["sign_test_p"]) == ("2", "0.5000")
    # mean over seeds: G1 126.7 > 100, G2 96.7 < 100
    pm = pw[("mean", "min500", "nga50")]
    assert (pm["n_better"], pm["n_worse"]) == ("1", "1")
    assert pw[("42", "min500", "misassemblies")]["n_equal"] == "2"

    logs = {(x["config"], x["seed"]): x for x in _tsv(out / "decision_log.tsv")}
    m42 = logs[("model", "42")]
    assert m42["n_genomes"] == "2"
    assert m42["log_rows"] == "10"
    assert m42["log_decisions"] == "8"
    assert m42["log_known"] == "6"
    assert m42["log_chosen_eq_label"] == "2"
    assert m42["log_cut"] == "2"
    assert m42["log_not_found"] == "2"
    assert m42["log_repeat_not_found"] == "2"
    assert m42["chosen_eq_label_share"] == "0.333"
    assert logs[("oracle", "-")]["chosen_eq_label_share"] == "1.000"

    checks = _tsv(out / "checks.tsv")
    kinds = {c["check"] for c in checks}
    assert kinds == {"contigs_main_vs_analysis", "reads_md5", "decision_log_summary"}
    assert all(c["ok"] == "yes" for c in checks)


def _dnaasm_dir(tmp_path: Path, accessions: tuple[str, ...], reads_md5: str) -> Path:
    """Local dnaasm runs as dnaasm_eval_local.sh writes them."""
    d = tmp_path / "local"
    for acc in accessions:
        task = {
            "accession": acc,
            "config": "dnaasm",
            "model_run": "-",
            "run_kind": "main",
        }
        _write_run(d, task, nga50=80, reads_md5=reads_md5, timed=False)
    return d


def _with_genomes(eval_dir: Path) -> None:
    (eval_dir / "genomes.tsv").write_text(
        "accession\tgroup\tfasta\tsplits\n"
        "G1\ta\tG1.fna\tgroup_a/farthest\nG2\ta\tG2.fna\tgroup_a/farthest\n"
    )


def test_dnaasm_rows(eval_dir: Path, tmp_path: Path) -> None:
    _with_genomes(eval_dir)
    local = _dnaasm_dir(tmp_path, ("G1", "G2"), "r1")
    assert agg.main(["--eval-dir", str(eval_dir), "--dnaasm-dir", str(local)]) == 0
    out = eval_dir / "summary"
    dnaasm = [r for r in _tsv(out / "runs.tsv") if r["config"] == "dnaasm"]
    assert [(r["accession"], r["task_file"], r["status"]) for r in dnaasm] == [
        ("G1", "dnaasm_local", "ok"),
        ("G2", "dnaasm_local", "ok"),
    ]
    assert all(r["splits"] == "group_a/farthest" and r["wall_s"] == "" for r in dnaasm)
    summary = [s for s in _tsv(out / "summary.tsv") if s["config"] == "dnaasm"]
    assert {s["metric"] for s in summary} == set(agg.METRICS.values())
    nga = next(s for s in summary if s["metric"] == "nga50")
    assert (nga["n_genomes"], nga["mean"]) == ("2", "80.000")
    # the arrays alone have no dnaasm and pass
    assert agg.main(["--eval-dir", str(eval_dir)]) == 0
    assert not [r for r in _tsv(out / "runs.tsv") if r["config"] == "dnaasm"]


def test_dnaasm_reads_md5_mismatch_fails(eval_dir: Path, tmp_path: Path) -> None:
    _with_genomes(eval_dir)
    local = _dnaasm_dir(tmp_path, ("G1",), "other")
    assert agg.main(["--eval-dir", str(eval_dir), "--dnaasm-dir", str(local)]) == 1
    bad = [c for c in _tsv(eval_dir / "summary/checks.tsv") if c["ok"] != "yes"]
    assert [(c["check"], c["accession"]) for c in bad] == [("reads_md5", "G1")]


def test_dnaasm_genome_not_in_evaluation_fails(eval_dir: Path, tmp_path: Path) -> None:
    _with_genomes(eval_dir)
    local = _dnaasm_dir(tmp_path, ("G1", "G9"), "r1")
    assert agg.main(["--eval-dir", str(eval_dir), "--dnaasm-dir", str(local)]) == 1
    bad = [c for c in _tsv(eval_dir / "summary/checks.tsv") if c["ok"] != "yes"]
    assert [(c["check"], c["accession"]) for c in bad] == [("dnaasm_genome", "G9")]


def test_contigs_md5_mismatch_fails(eval_dir: Path) -> None:
    task = eval_dir / "runs/G2/model@a_farthest_oracle_s7/analysis/task.tsv"
    task.write_text(task.read_text().replace("G2-a_farthest_oracle_s7", "other"))
    assert agg.main(["--eval-dir", str(eval_dir)]) == 1
    bad = [c for c in _tsv(eval_dir / "summary/checks.tsv") if c["ok"] != "yes"]
    assert [(c["check"], c["accession"]) for c in bad] == [
        ("contigs_main_vs_analysis", "G2")
    ]


def test_reads_md5_mismatch_fails(eval_dir: Path) -> None:
    (eval_dir / "reads/G1.fasta.md5").write_text("r2  G1.fasta\n")
    assert agg.main(["--eval-dir", str(eval_dir)]) == 1


def test_decision_log_summary_mismatch_fails(eval_dir: Path) -> None:
    stdout = eval_dir / "runs/G1/oracle/analysis/stdout.log"
    stdout.write_text(stdout.read_text().replace("Known 1", "Known 2"))
    assert agg.main(["--eval-dir", str(eval_dir)]) == 1


def test_missing_and_failed_tasks(eval_dir: Path) -> None:
    shutil.rmtree(eval_dir / "runs/G1/maxcov/main")
    failed = eval_dir / "runs/G2/maxcov/main"
    failed.rename(failed.with_name("main.tmp"))
    agg.main(["--eval-dir", str(eval_dir)])
    status = {
        r["accession"]: r["status"]
        for r in _tsv(eval_dir / "summary/runs.tsv")
        if r["config"] == "maxcov"
    }
    assert status == {"G1": "missing", "G2": "failed"}
    assert not [
        p for p in _tsv(eval_dir / "summary/pairwise.tsv") if p["n_genomes"] != "0"
    ]


def test_timing_table_and_md5_check(eval_dir: Path) -> None:
    job = eval_dir / "timing" / "777"
    job.mkdir(parents=True)
    (job / "node.tsv").write_text(
        "hostname\tnode9\ncpu_model\tTest CPU\ncpus\t64\naccession\tG1\n"
        "model_run\ta_farthest_oracle_s42\noversubscribe\tNO\n"
    )
    rows = [
        ("1", "maxcov", "200.0", "G1-oracle"),
        ("2", "maxcov", "220.0", "G1-oracle"),
        ("3", "maxcov", "210.0", "G1-oracle"),
        ("1", "model", "150.0", "G1-a_farthest_oracle_s42"),
    ]
    (job / "timing.tsv").write_text(
        "rep\tconfig\twall_s\tuser_s\tsys_s\tmax_rss_kb\texit_code\tcontigs_md5\n"
        + "".join(f"{r}\t{c}\t{w}\t1\t1\t4000000\t0\t{m}\n" for r, c, w, m in rows)
    )
    # maxcov main of G1 has md5 "G1-oracle" in the fixture, so it passes;
    # the model row matches its main run as well.
    assert agg.main(["--eval-dir", str(eval_dir)]) == 0
    timing = {t["config"]: t for t in _tsv(eval_dir / "summary/timing.tsv")}
    assert timing["maxcov"]["wall_s_median"] == "210.000"
    assert timing["maxcov"]["n_reps"] == "3"
    assert timing["model@a_farthest_oracle_s42"]["hostname"] == "node9"
    checks = [
        c
        for c in _tsv(eval_dir / "summary/checks.tsv")
        if c["check"] == "timing_contigs"
    ]
    assert len(checks) == 2 and all(c["ok"] == "yes" for c in checks)


def test_sign_test() -> None:
    assert agg.sign_test(0, 0) == 1.0
    assert agg.sign_test(5, 5) == 1.0
    assert agg.sign_test(10, 0) == pytest.approx(2 / 1024)
    assert agg.sign_test(1, 9) == pytest.approx(2 * 11 / 1024)


def test_elapsed_seconds() -> None:
    assert agg.seconds("1:02:03") == 3723
    assert agg.seconds("2:03.50") == 123.5
