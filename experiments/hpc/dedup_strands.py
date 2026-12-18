"""Remove the reverse-complement copy of each contig written by dnaasm.

dnaasm assembles both strands and writes every contig together with its
reverse complement (duplication ratio about 2 in QUAST). Contigs are grouped
by canonical sequence, ``min(seq, revcomp(seq))``. In a group, a contig equal
to the canonical form and one equal to its reverse complement form a pair,
and the pair keeps the canonical one. Identical copies of a palindromic
contig (``seq == revcomp(seq)``) pair with each other. Contigs without a
partner are kept. The output keeps the input order.

This is the method of the earlier dnaasm comparison, so its QUAST numbers
stay comparable. Standard library only::

    python3 dedup_strands.py contigs.fasta contigs.dedup.fasta --stats dedup.tsv
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")
STATS_FIELDS = (
    "contigs",
    "pairs",
    "unpaired_contigs",
    "unpaired_palindromic",
    "contigs_after",
    "length_before",
    "length_after",
)


def revcomp(seq: str) -> str:
    """Reverse complement of ``seq``."""
    return seq.translate(COMPLEMENT)[::-1]


def read_fasta(path: Path) -> list[tuple[str, str]]:
    """Read ``(header, sequence)`` records; sequence lines are joined."""
    records: list[tuple[str, str]] = []
    name = None
    seq: list[str] = []
    with path.open() as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(seq)))
                name, seq = line[1:], []
            else:
                seq.append(line)
    if name is not None:
        records.append((name, "".join(seq)))
    return records


def dedup(records: list[tuple[str, str]]) -> tuple[list[int], dict[str, int]]:
    """Choose the records to keep.

    Args:
        records: ``(header, sequence)`` pairs.

    Returns:
        Indices of kept records in input order, and the counts of
        :data:`STATS_FIELDS`.
    """
    groups: dict[str, list[int]] = defaultdict(list)
    for i, (_, s) in enumerate(records):
        groups[min(s, revcomp(s))].append(i)
    keep: list[int] = []
    pairs = unpaired = palindromic_single = 0
    for canon, idx in groups.items():
        if canon == revcomp(canon):
            p, left = divmod(len(idx), 2)
            pairs += p
            keep += idx[: p + left]
            unpaired += left
            palindromic_single += left
            continue
        fwd = [i for i in idx if records[i][1] == canon]
        rev = [i for i in idx if records[i][1] != canon]
        p = min(len(fwd), len(rev))
        pairs += p
        rest = fwd[p:] + rev[p:]
        keep += fwd[:p] + rest
        unpaired += len(rest)
    keep.sort()
    stats = {
        "contigs": len(records),
        "pairs": pairs,
        "unpaired_contigs": unpaired,
        "unpaired_palindromic": palindromic_single,
        "contigs_after": len(keep),
        "length_before": sum(len(s) for _, s in records),
        "length_after": sum(len(records[i][1]) for i in keep),
    }
    return keep, stats


def main() -> None:
    """Write the deduplicated FASTA and, with ``--stats``, the counts."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("contigs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--stats", type=Path, help="TSV with one header and one row")
    args = p.parse_args()
    records = read_fasta(args.contigs)
    keep, stats = dedup(records)
    with args.output.open("w") as f:
        for i in keep:
            name, seq = records[i]
            f.write(f">{name}\n{seq}\n")
    if args.stats:
        args.stats.write_text(
            "\t".join(STATS_FIELDS)
            + "\n"
            + "\t".join(str(stats[k]) for k in STATS_FIELDS)
            + "\n"
        )


if __name__ == "__main__":
    main()
