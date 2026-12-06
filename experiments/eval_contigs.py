"""Contig-level evaluation of the branch resolvers with QUAST.

For every test genome the script downloads the reference from NCBI, simulates
one read set, assembles it with each resolver (cut, maxcov, model, oracle),
deletes the reads, and runs QUAST on every contig set twice: with QUAST's
default minimum contig length (500 bp) and with all contigs (``--min-contig``
equal to k). Finished steps are skipped on a rerun. Genomes run in parallel;
the number of jobs is ``min(nproc - 1, MemAvailable / 5 GiB)`` unless given.

Outputs (all under ``--out-dir``, outside the repository):

- ``genomes/<acc>.fna`` - references
- ``runs/<acc>/<resolver>/contigs.fasta`` and ``assemble.log``
- ``quast/<acc>/<resolver>/<min500|all>/report.tsv``
- ``results.tsv`` - one row per genome, resolver and QUAST variant
- ``summary.tsv`` - mean and median per resolver, and how many genomes the
  model beats cut and maxcov on NGA50 and on misassemblies

Needs the release binary built with ``--features ml`` (built here with cargo)
and ``quast.py`` (``--quast``). Standard library only::

    python3 experiments/eval_contigs.py \\
        --quast ~/dna-assembler-results/eval-integration/quast-venv/bin/quast.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import logging
import os
import re
import shutil
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

logger = logging.getLogger("eval_contigs")

REPO = Path(__file__).resolve().parents[1]
GENOME_LIST = REPO / "experiments/hpc/data/genomes_ecoli/output/test_farthest_10.txt"
BINARY = REPO / "target/release/dna-assembler"
MODEL = REPO / "models/mv1_group_a_farthest.onnx"
NCBI_FTP = "https://ftp.ncbi.nlm.nih.gov/genomes/all"
RESOLVERS = ("cut", "maxcov", "model", "oracle")
GIB = 1024**3

# QUAST report.tsv rows kept in results.tsv, with their column names.
METRICS = {
    "# contigs": "contigs",
    "N50": "n50",
    "NG50": "ng50",
    "NGA50": "nga50",
    "Total length": "total_length",
    "Genome fraction (%)": "genome_fraction",
    "# misassemblies": "misassemblies",
    "Misassembled contigs length": "misassembled_length",
    "# mismatches per 100 kbp": "mismatches_per_100kbp",
}


def run(cmd: list[str], log: Path | None = None) -> None:
    """Run ``cmd``, sending its output to ``log``; raise on failure.

    Args:
        cmd: Command and arguments.
        log: File for stdout and stderr; ``None`` discards them.
    """
    with open(log or os.devnull, "w") as out:
        subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True)


def download_genome(acc: str, dest: Path) -> None:
    """Download the RefSeq genomic FASTA of ``acc`` to ``dest`` (skip if present).

    Args:
        acc: Assembly accession, e.g. ``GCF_002587005.1``.
        dest: Target ``.fna`` path.
    """
    if dest.exists():
        return
    digits = acc.split("_")[1].split(".")[0]
    base = f"{NCBI_FTP}/GCF/{digits[0:3]}/{digits[3:6]}/{digits[6:9]}/"
    with urllib.request.urlopen(base) as resp:
        listing = resp.read().decode()
    match = re.search(rf"({re.escape(acc)}_[^/\"]+)/", listing)
    if not match:
        raise RuntimeError(f"no assembly directory for {acc} in {base}")
    name = match.group(1)
    url = f"{base}{name}/{name}_genomic.fna.gz"
    gz = dest.with_suffix(".fna.gz")
    logger.info("%s: downloading %s", acc, url)
    urllib.request.urlretrieve(url, gz)
    tmp = dest.with_suffix(".fna.tmp")
    with open(tmp, "wb") as out:
        subprocess.run(["gunzip", "-c", str(gz)], stdout=out, check=True)
    tmp.rename(dest)
    gz.unlink()


def assemble_genome(acc: str, args: argparse.Namespace) -> None:
    """Simulate reads once and assemble them with every resolver.

    The reads are deleted after the last resolver; a resolver whose
    ``contigs.fasta`` exists is skipped.

    Args:
        acc: Assembly accession.
        args: Parsed command-line arguments.
    """
    ref = args.out_dir / "genomes" / f"{acc}.fna"
    download_genome(acc, ref)
    todo = [
        r
        for r in RESOLVERS
        if not (args.out_dir / "runs" / acc / r / "contigs.fasta").exists()
    ]
    if not todo:
        return
    work = args.out_dir / "runs" / acc
    work.mkdir(parents=True, exist_ok=True)
    reads = work / "reads.fasta"
    start = time.monotonic()
    sim = [
        str(args.binary),
        "simulate",
        "--reference",
        str(ref),
        "--output",
        str(reads),
    ]
    sim += ["--coverage", str(args.coverage), "--seed", str(args.seed)]
    run(sim, work / "simulate.log")
    for resolver in todo:
        out, tmp = work / resolver, work / f"{resolver}.tmp"
        cmd = [str(args.binary), "assemble", "--input", str(reads), "--k", str(args.k)]
        cmd += ["--resolver", resolver, "--results-dir", str(tmp)]
        if resolver == "oracle":
            cmd += ["--reference", str(ref)]
        if resolver == "model":
            cmd += ["--model", str(args.model)]
        tmp.mkdir(exist_ok=True)
        run(cmd, tmp / "assemble.log")
        # Rename only when finished, so an interrupted run is redone.
        shutil.rmtree(out, ignore_errors=True)
        tmp.rename(out)
        logger.info(
            "%s: %s done (%.0f s since start)", acc, resolver, time.monotonic() - start
        )
    reads.unlink()


def quast_genome(acc: str, args: argparse.Namespace) -> None:
    """Run QUAST for every resolver of ``acc`` in both variants (skip finished).

    Args:
        acc: Assembly accession.
        args: Parsed command-line arguments.
    """
    ref = args.out_dir / "genomes" / f"{acc}.fna"
    for resolver in RESOLVERS:
        contigs = args.out_dir / "runs" / acc / resolver / "contigs.fasta"
        for variant, min_contig in (("min500", 500), ("all", args.k)):
            out = args.out_dir / "quast" / acc / resolver / variant
            if (out / "report.tsv").exists():
                continue
            cmd = [str(args.quast), str(contigs), "-r", str(ref), "-o", str(out)]
            cmd += [
                "--min-contig",
                str(min_contig),
                "--threads",
                "1",
                "--labels",
                resolver,
            ]
            out.parent.mkdir(parents=True, exist_ok=True)
            run(cmd, out.parent / f"{variant}.log")


def process(acc: str, args: argparse.Namespace) -> str:
    """Assemble and evaluate one genome.

    Args:
        acc: Assembly accession.
        args: Parsed command-line arguments.

    Returns:
        ``acc``, for progress logging.
    """
    assemble_genome(acc, args)
    quast_genome(acc, args)
    return acc


def read_report(path: Path) -> dict[str, str]:
    """Read the kept metrics from a QUAST ``report.tsv``.

    Args:
        path: ``report.tsv`` of a single assembly.

    Returns:
        ``{column: value}``; ``-`` when QUAST could not compute a value.
    """
    rows = dict(
        line.rstrip("\n").split("\t", 1) for line in path.open() if "\t" in line
    )
    return {col: rows.get(name, "-") for name, col in METRICS.items()}


def model_counters(log: Path) -> str:
    """Return the model counter line from an assemble log, or ``-``.

    Args:
        log: ``assemble.log`` of a ``--resolver model`` run.

    Returns:
        The line starting with ``Model:``.
    """
    if log.exists():
        for line in log.open():
            if line.startswith("Model:"):
                return line.strip()
    return "-"


def number(value: str) -> float | None:
    """Parse a QUAST value; ``None`` for ``-``.

    Args:
        value: Cell from ``results.tsv``.

    Returns:
        The value as a float.
    """
    try:
        return float(value)
    except ValueError:
        return None


def collect(accs: list[str], args: argparse.Namespace) -> None:
    """Write ``results.tsv`` and ``summary.tsv`` from the QUAST reports.

    Args:
        accs: Genomes to include.
        args: Parsed command-line arguments.
    """
    rows = []
    for acc in accs:
        for resolver in RESOLVERS:
            for variant in ("min500", "all"):
                report = (
                    args.out_dir / "quast" / acc / resolver / variant / "report.tsv"
                )
                if not report.exists():
                    continue
                row = {"genome": acc, "resolver": resolver, "quast_min_contig": variant}
                row.update(read_report(report))
                rows.append(row)
    fields = ["genome", "resolver", "quast_min_contig", *METRICS.values()]
    with (args.out_dir / "results.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for variant in ("min500", "all"):
        for resolver in RESOLVERS:
            sel = [
                r
                for r in rows
                if r["resolver"] == resolver and r["quast_min_contig"] == variant
            ]
            for col in METRICS.values():
                vals = [v for v in (number(r[col]) for r in sel) if v is not None]
                summary.append(
                    {
                        "quast_min_contig": variant,
                        "resolver": resolver,
                        "metric": col,
                        "n_genomes": len(vals),
                        "mean": f"{statistics.mean(vals):.3f}" if vals else "-",
                        "median": f"{statistics.median(vals):.3f}" if vals else "-",
                    }
                )
        by = {
            (r["genome"], r["resolver"]): r
            for r in rows
            if r["quast_min_contig"] == variant
        }
        for other in ("cut", "maxcov"):
            for col, better in (
                ("nga50", lambda m, o: m > o),
                ("misassemblies", lambda m, o: m < o),
            ):
                wins = n = 0
                for acc in accs:
                    m, o = by.get((acc, "model")), by.get((acc, other))
                    if m is None or o is None:
                        continue
                    mv, ov = number(m[col]), number(o[col])
                    if mv is None or ov is None:
                        continue
                    n += 1
                    wins += better(mv, ov)
                summary.append(
                    {
                        "quast_min_contig": variant,
                        "resolver": f"model_vs_{other}",
                        "metric": f"{col}_model_better",
                        "n_genomes": n,
                        "mean": str(wins),
                        "median": "-",
                    }
                )
    with (args.out_dir / "summary.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(summary)

    with (args.out_dir / "model_counters.tsv").open("w") as f:
        f.write("genome\tcounters\n")
        for acc in accs:
            f.write(
                f"{acc}\t{model_counters(args.out_dir / 'runs' / acc / 'model' / 'assemble.log')}\n"
            )


def default_jobs() -> int:
    """Return ``min(nproc - 1, MemAvailable / 5 GiB)``, at least 1."""
    mem_kib = 0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            mem_kib = int(line.split()[1])
    return max(1, min((os.cpu_count() or 2) - 1, mem_kib * 1024 // (5 * GIB)))


def main() -> None:
    """Parse arguments, check resources, run all genomes, collect results."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / "dna-assembler-results/eval-integration",
    )
    p.add_argument(
        "--genomes",
        type=Path,
        default=GENOME_LIST,
        help="file with one accession per line",
    )
    p.add_argument(
        "--only", nargs="*", help="accessions to run (default: all from --genomes)"
    )
    p.add_argument(
        "--quast", type=Path, default=Path(shutil.which("quast.py") or "quast.py")
    )
    p.add_argument("--binary", type=Path, default=BINARY)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--k", type=int, default=21)
    p.add_argument("--coverage", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--jobs", type=int, default=default_jobs())
    p.add_argument(
        "--min-free-gb", type=float, default=20.0, help="abort below this free space"
    )
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(args.out_dir).free / GIB
    if free_gb < args.min_free_gb:
        raise SystemExit(
            f"only {free_gb:.1f} GB free in {args.out_dir}, need {args.min_free_gb:.0f} GB"
        )
    if not args.quast.exists():
        raise SystemExit(f"QUAST not found: {args.quast} (pass --quast)")
    for sub in ("genomes", "runs", "quast"):
        (args.out_dir / sub).mkdir(exist_ok=True)
    run(
        ["cargo", "build", "--release", "--locked", "--features", "ml"],
        args.out_dir / "build.log",
    )

    accs = args.only or [
        a.strip() for a in args.genomes.read_text().split() if a.strip()
    ]
    logger.info("%d genomes, %d jobs, %.1f GB free", len(accs), args.jobs, free_gb)
    start = time.monotonic()
    failed = []
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        futures = {pool.submit(process, acc, args): acc for acc in accs}
        for fut in concurrent.futures.as_completed(futures):
            acc = futures[fut]
            try:
                fut.result()
                logger.info(
                    "%s: finished (%.0f s elapsed)", acc, time.monotonic() - start
                )
            except (subprocess.CalledProcessError, OSError, RuntimeError) as exc:
                failed.append(acc)
                logger.error("%s: failed: %s", acc, exc)
    collect(accs, args)
    logger.info(
        "done in %.0f s; results in %s",
        time.monotonic() - start,
        args.out_dir / "results.tsv",
    )
    if failed:
        raise SystemExit(f"failed genomes: {' '.join(failed)}")


if __name__ == "__main__":
    main()
