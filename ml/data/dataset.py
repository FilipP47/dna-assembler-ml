"""Branch pairs of labeled junctions as a PyTorch dataset for the MV1 model.

:class:`JunctionDataset` builds one pair (correct branch, wrong branch) per
wrong branch of each labeled row (REQ006), optionally with augmented variants
(REQ007), and keeps the sequences as strings; ``__getitem__`` one-hot encodes
them. The coverage input depends on ``cov_mode`` (REQ038) and is empty with
``use_cov_feat=False`` (REQ008).
"""

from __future__ import annotations

import hashlib
import logging
import random
from typing import Dict, List, NamedTuple

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

BASES = ["A", "C", "G", "T"]
BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}


class RawSample(NamedTuple):
    """One sample before one-hot encoding.

    Attributes:
        context_seq: Last ``context_len`` bases of the row's ``context_seq``
            (reverse-complemented in the RC variants).
        branch_a_seq: Branch sequence on position A, not yet cut to
            ``branch_len``.
        branch_b_seq: Branch sequence on position B, not yet cut to
            ``branch_len``.
        cov_feat: Coverage input: the 6 row features of
            :func:`coverage_features` in ``legacy`` mode,
            ``[cov_a, cov_b, total_reads, cov_ratio_max]`` in ``pair`` and
            ``logit`` mode, an empty tensor of shape ``(0,)`` with
            ``use_cov_feat=False``.
        label: 0 if branch_a is correct, 1 if branch_b is correct.
        junction_id: ``junction_id`` of the source row.
    """
    context_seq: str
    branch_a_seq: str
    branch_b_seq: str
    cov_feat: torch.Tensor
    label: int
    junction_id: int


def one_hot(seq: str, length: int) -> torch.Tensor:
    """Encode the first ``length`` bases of ``seq``, left-aligned.

    Rows are A, C, G, T; lowercase bases count as uppercase, and any other
    character (e.g. N) gives an all-zero column. A shorter sequence is padded
    with zero columns on the right; a longer one loses its end.

    Args:
        seq: DNA sequence.
        length: Target tensor width.

    Returns:
        Float32 tensor of shape ``(4, length)``.
    """
    t = torch.zeros(4, length, dtype=torch.float32)
    for i, base in enumerate(seq[:length]):
        idx = BASE_TO_IDX.get(base.upper())
        if idx is not None:
            t[idx, i] = 1.0
    return t


def one_hot_right(seq: str, length: int) -> torch.Tensor:
    """Encode the last ``length`` bases of ``seq``, right-aligned.

    The last base always lands at index ``length - 1``; shorter sequences are
    padded with zero columns on the left. Characters are encoded as in
    :func:`one_hot`. Used for the context of the joint encoder, so the
    junction sits at a fixed index.

    Args:
        seq: DNA sequence.
        length: Target tensor width.

    Returns:
        Float32 tensor of shape ``(4, length)``.
    """
    tail = seq[-length:] if length > 0 else ""
    t = torch.zeros(4, length, dtype=torch.float32)
    offset = length - len(tail)
    for i, base in enumerate(tail):
        idx = BASE_TO_IDX.get(base.upper())
        if idx is not None:
            t[idx, offset + i] = 1.0
    return t


def branch_coverage(row: dict, base: str) -> float:
    """Return the raw ``branch_<base>_cov`` value of a row (0 when missing).

    Args:
        row: A dictionary produced by ``pl.DataFrame.iter_rows(named=True)``.
        base: One of A, C, G, T.

    Returns:
        The coverage as a float.
    """
    cov = row.get(f"branch_{base}_cov")
    return float(cov) if cov is not None else 0.0


def branch_cov_features(row: dict, cov_a: float, cov_b: float) -> torch.Tensor:
    """Build the raw per-pair coverage vector used by ``pair`` and ``logit``.

    The model turns it into features (``models.mv1.pair_cov_features``) or
    the ``w * log1p(cov_own)`` term, so the values here are not normalised.
    A null ``total_reads`` or ``cov_ratio_max`` gives 0.

    Args:
        row: A dictionary produced by ``pl.DataFrame.iter_rows(named=True)``.
        cov_a: Coverage of the branch on position A.
        cov_b: Coverage of the branch on position B.

    Returns:
        Float32 tensor ``[cov_a, cov_b, total_reads, cov_ratio_max]``.
    """
    return torch.tensor(
        [cov_a, cov_b, float(row.get("total_reads") or 0.0), float(row.get("cov_ratio_max") or 0.0)],
        dtype=torch.float32,
    )


def coverage_features(row: dict) -> torch.Tensor:
    """Build the 6 row-level coverage features used in ``legacy`` mode.

    Features (in order), each 0 when the value is null:

    1. ``cov_ratio_max`` (highest branch coverage / sum of branch
       coverages), unscaled.
    2. ``log1p(total_reads) / 10``; ``total_reads`` is the sum of branch
       coverages.
    3. ``log1p(branch_<base>_cov) / 10`` for A, C, G, T.

    Args:
        row: A dictionary produced by ``pl.DataFrame.iter_rows(named=True)``.
            Null values are represented as ``None``.

    Returns:
        Float32 tensor of shape ``(6,)``.
    """
    feats = []

    feats.append(float(row.get("cov_ratio_max") or 0.0))

    total = float(row.get("total_reads") or 0.0)
    feats.append(np.log1p(total) / 10.0)

    for base in BASES:
        cov = row.get(f"branch_{base}_cov")
        # Polars returns None for nulls, unlike pandas NA
        feats.append(np.log1p(float(cov)) / 10.0 if cov is not None else 0.0)

    return torch.tensor(feats, dtype=torch.float32)


_COMPLEMENT = str.maketrans("ACGTacgt", "TGCAtgca")


def reverse_complement(seq: str) -> str:
    """Return the reverse complement of a DNA sequence.

    Lowercase bases are complemented to lowercase; other characters (e.g. N)
    are kept and only reversed.

    Args:
        seq: DNA sequence string.

    Returns:
        Reverse-complemented sequence string.
    """
    return seq.translate(_COMPLEMENT)[::-1]


class JunctionDataset(Dataset):
    """Samples ``(context, branch_a, branch_b)`` with the label of the correct branch.

    A row gives one pair per wrong branch, so a junction with n branches gives
    n - 1 pairs, each with 1, 2 or 4 samples (see ``augment`` and
    ``rc_augment``). A row is skipped when its ``ground_truth`` is not one of
    A, C, G, T, when the correct branch has no sequence, or when no other
    branch has one. Samples keep the sequences as strings; ``__getitem__``
    one-hot encodes them.
    """

    def __init__(
        self,
        df: pl.DataFrame,
        context_len: int = 100,
        branch_len: int = 100,
        augment: bool = False,
        use_cov_feat: bool = True,
        pair_seed: int = 0,
        cov_mode: str = "legacy",
        rc_augment: bool = True,
        right_align_context: bool = False,
    ):
        """Initialise the dataset and build all sample pairs.

        Args:
            df: Polars DataFrame with one row per junction (output of
                ``load_training_csv``).
            context_len: Context window in bases. A longer context keeps its
                last ``context_len`` bases (the ones next to the junction); a
                shorter one is zero-padded.
            branch_len: Branch window in bases. A longer branch keeps its
                first ``branch_len`` bases; a shorter one is zero-padded on
                the right.
            augment: Add the position swap of every pair and, with
                ``rc_augment``, the reverse complement of the pair and of the
                swap (REQ007). The RC variant reverse-complements each
                sequence separately and keeps the order context, then branch,
                so it is not the junction seen from the other strand.
            use_cov_feat: When ``False``, coverage features are replaced with
                an empty tensor (``cov_feat_dim = 0``) and ``cov_mode`` is
                ignored.
            pair_seed: Seed of the position draw. Whether the correct branch
                goes to ``branch_a`` or ``branch_b`` is a function of
                ``(pair_seed, junction_id, wrong-branch index)`` (REQ006), so
                it does not depend on row order, DataLoader workers or
                ``augment``; about half of the pairs get label 1.
            cov_mode: ``"legacy"`` stores the row-level 6-feature vector for
                every pair; ``"pair"`` and ``"logit"`` store the raw vector
                ``[cov(branch_a), cov(branch_b), total_reads, cov_ratio_max]``,
                where ``cov(x)`` is ``branch_<base>_cov`` of the base that
                starts ``x`` (swapped together with the branches).
            rc_augment: With ``augment``, also add the two reverse-complement
                variants. ``False`` keeps only the base pair and its swap.
            right_align_context: Encode the context right-aligned
                (:func:`one_hot_right`) instead of left-aligned with right
                padding. Used by the joint encoder.
        """
        self.context_len  = context_len
        self.branch_len   = branch_len
        self.augment      = augment
        self.use_cov_feat = use_cov_feat
        self.pair_seed    = pair_seed
        self.cov_mode     = cov_mode
        self.rc_augment   = rc_augment
        self.right_align_context = right_align_context

        self.samples: List[RawSample] = []
        self._build_pairs(df)

        logger.info(
            f"JunctionDataset: {len(self.samples)} pairs built from {df.height} junctions"
            f" (augment={augment})"
        )

    def _position_swapped(self, junction_id: int, wrong_idx: int) -> bool:
        """Decide whether the correct branch should start on ``branch_b``.

        The draw seeds ``random.Random`` with the first 8 bytes of
        ``sha256("<pair_seed>:<junction_id>:<wrong_idx>")`` and returns
        ``random() < 0.5``.

        Args:
            junction_id: ``junction_id`` of the source row.
            wrong_idx: Index of the wrong branch among the row's wrong
                branches with a sequence, in A, C, G, T order.

        Returns:
            ``True`` if the base pair should place the correct branch on
            ``branch_b`` (base label 1), ``False`` to keep it on ``branch_a``
            (base label 0).
        """
        key = f"{self.pair_seed}:{junction_id}:{wrong_idx}".encode("ascii")
        digest = hashlib.sha256(key).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        return rng.random() < 0.5

    def _build_pairs(self, df: pl.DataFrame) -> None:
        """Append the samples of every row of ``df`` to ``self.samples``.

        Args:
            df: Rows of the training CSV (output of ``load_training_csv``).
        """
        for row in df.iter_rows(named=True):
            gt_base = str(row.get("ground_truth") or "NA").upper()
            if gt_base not in BASES:
                continue

            context_seq = str(row.get("context_seq") or "")
            # Keep the bases right before the junction (the end of context_seq).
            # Cut here, before the reverse complement, so RC variants keep the
            # same bases; one_hot then only pads.
            context_seq = context_seq[-self.context_len:]
            junction_id = int(row.get("junction_id") or 0)

            correct_seq = str(row.get(f"branch_{gt_base}_seq") or "")
            if not correct_seq or correct_seq == "NA":
                continue

            wrong_seqs = []
            wrong_bases = []
            for base in BASES:
                if base == gt_base:
                    continue
                seq = str(row.get(f"branch_{base}_seq") or "")
                if seq and seq != "NA":
                    wrong_seqs.append(seq)
                    wrong_bases.append(base)

            if not wrong_seqs:
                continue

            branch_cov = self.use_cov_feat and self.cov_mode != "legacy"
            cov_tensor = coverage_features(row) if self.use_cov_feat else torch.zeros(0)

            for wrong_idx, wrong_seq in enumerate(wrong_seqs):
                # Assign which sequence starts on branch_a for every dataset, not
                # only augment=True. Without this an augment=False set (val in
                # train.py, test in evaluate.py) would be 100% label=0 instead
                # of balanced in expectation.
                if self._position_swapped(junction_id, wrong_idx):
                    a_seq, b_seq, base_label = wrong_seq, correct_seq, 1
                else:
                    a_seq, b_seq, base_label = correct_seq, wrong_seq, 0

                cov_ab = cov_ba = cov_tensor
                if branch_cov:
                    cov_correct = branch_coverage(row, gt_base)
                    cov_wrong = branch_coverage(row, wrong_bases[wrong_idx])
                    if base_label == 0:
                        cov_ab = branch_cov_features(row, cov_correct, cov_wrong)
                    else:
                        cov_ab = branch_cov_features(row, cov_wrong, cov_correct)
                    cov_ba = cov_ab[[1, 0, 2, 3]]

                # Base pair, in the drawn position.
                self.samples.append(
                    RawSample(context_seq, a_seq, b_seq, cov_ab, base_label, junction_id)
                )

                if self.augment:
                    swap_label = 1 - base_label

                    # Position swap of the base pair.
                    self.samples.append(
                        RawSample(context_seq, b_seq, a_seq, cov_ba, swap_label, junction_id)
                    )

                    if not self.rc_augment:
                        continue

                    # Reverse-complement of the base pair.
                    self.samples.append(
                        RawSample(
                            reverse_complement(context_seq),
                            reverse_complement(a_seq),
                            reverse_complement(b_seq),
                            cov_ab,
                            base_label,
                            junction_id
                        )
                    )

                    # Reverse-complement of the position-swapped pair.
                    self.samples.append(
                        RawSample(
                            reverse_complement(context_seq),
                            reverse_complement(b_seq),
                            reverse_complement(a_seq),
                            cov_ba,
                            swap_label,
                            junction_id
                        )
                    )

    def __len__(self) -> int:
        """Return the number of samples, augmented variants included."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Return sample ``idx`` with its sequences one-hot encoded.

        Args:
            idx: Index of the sample.

        Returns:
            Dictionary with ``context`` ``(4, context_len)``, ``branch_a`` and
            ``branch_b`` ``(4, branch_len)``, ``cov_feat``, ``label`` and
            ``junction_id`` (both int64 scalars).
        """
        sample = self.samples[idx]

        return {
            "context":  (one_hot_right if self.right_align_context else one_hot)(
                sample.context_seq, self.context_len
            ),
            "branch_a": one_hot(sample.branch_a_seq, self.branch_len),
            "branch_b": one_hot(sample.branch_b_seq, self.branch_len),
            "cov_feat": sample.cov_feat,
            "label":    torch.tensor(sample.label, dtype=torch.long),
            "junction_id": torch.tensor(sample.junction_id, dtype=torch.long),
        }


def collate_junction_batch(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Stack a list of per-sample dicts into a batch of tensors.

    Args:
        batch: List of dicts as returned by ``JunctionDataset.__getitem__``.

    Returns:
        Dictionary with the same keys, where each value is a stacked tensor
        with leading batch dimension.
    """
    return {
        "context":     torch.stack([b["context"]  for b in batch]),
        "branch_a":    torch.stack([b["branch_a"] for b in batch]),
        "branch_b":    torch.stack([b["branch_b"] for b in batch]),
        "cov_feat":    torch.stack([b["cov_feat"] for b in batch]),
        "label":       torch.stack([b["label"]    for b in batch]),
        "junction_id": torch.stack([b["junction_id"] for b in batch]),
    }
