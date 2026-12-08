"""Pair and junction metrics of one pass, and the per-epoch history of a run.

Pair accuracy and junction accuracy follow REQ020 (definitions:
docs/glossary.md). Both count the samples the caller passes in: on an
augmented training set every augmented variant is a separate sample, and a
junction is correct only when all its samples are. Precision, recall and F1
treat label 0 (correct branch on position A) as the positive class.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class EpochMetrics:
    """Aggregated metrics for a single training or evaluation epoch.

    Attributes:
        loss: Mean of the per-batch mean losses (batches are not weighted
            by size).
        pair_accuracy: Correct samples / all samples.
        junction_accuracy: Junctions with every sample correct / junctions
            with at least one sample.
        precision: ``tp / (tp + fp)``, 0 when the denominator is 0.
        recall: ``tp / (tp + fn)``, 0 when the denominator is 0.
        f1: Harmonic mean of precision and recall, 0 when both are 0.
        tp: Predicted 0, label 0.
        fp: Predicted 0, label 1.
        tn: Predicted 1, label 1.
        fn: Predicted 1, label 0.
    """
    loss:              float = 0.0
    pair_accuracy:     float = 0.0
    junction_accuracy: float = 0.0
    precision:         float = 0.0
    recall:            float = 0.0
    f1:                float = 0.0

    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    def __str__(self) -> str:
        """Return a compact one-line summary of the epoch metrics."""
        return (
            f"loss={self.loss:.4f} | "
            f"pair_acc={self.pair_accuracy*100:.2f}% | "
            f"junc_acc={self.junction_accuracy*100:.2f}% | "
            f"F1={self.f1:.4f}"
        )


class MetricsTracker:
    """Accumulate per-batch predictions and labels, then compute epoch metrics.

    Typical usage::

        tracker = MetricsTracker()
        for batch in loader:
            ...
            tracker.update(preds, labels, junction_ids, loss.item())
        metrics = tracker.compute()
    """

    def __init__(self):
        """Start with no accumulated batches."""
        self.reset()

    def reset(self) -> None:
        """Drop all accumulated predictions, labels and losses."""
        self._all_preds:        list[int] = []
        self._all_labels:       list[int] = []
        self._all_junction_ids: list[int] = []
        self._total_loss:       float = 0.0
        self._n_batches:        int   = 0

    def update(
        self,
        preds:        torch.Tensor,
        labels:       torch.Tensor,
        junction_ids: torch.Tensor,
        loss:         float,
    ) -> None:
        """Accumulate predictions and loss from a single batch.

        Args:
            preds: Predicted branch indices of shape ``(B,)``, values 0 or 1;
                tie handling is the caller's (the trainer and evaluation use
                argmax, so a tie gives 0).
            labels: Ground-truth branch indices of shape ``(B,)``, values 0 or 1.
            junction_ids: Junction identifiers of shape ``(B,)`` used for
                junction-level accuracy aggregation.
            loss: Mean loss of the batch.
        """
        self._all_preds.extend(preds.cpu().numpy().tolist())
        self._all_labels.extend(labels.cpu().numpy().tolist())
        self._all_junction_ids.extend(junction_ids.cpu().numpy().tolist())
        self._total_loss += loss
        self._n_batches  += 1

    def compute(self) -> EpochMetrics:
        """Compute the metrics of all accumulated batches.

        Returns:
            The metrics; all zero when nothing was accumulated.
        """
        if not self._all_preds:
            return EpochMetrics()

        preds  = np.array(self._all_preds)
        labels = np.array(self._all_labels)
        j_ids  = np.array(self._all_junction_ids)

        correct = (preds == labels)
        pair_acc = correct.mean()

        # label=0 means branch_correct is at position 0
        tp = int(((preds == 0) & (labels == 0)).sum())
        fp = int(((preds == 0) & (labels == 1)).sum())
        tn = int(((preds == 1) & (labels == 1)).sum())
        fn = int(((preds == 1) & (labels == 0)).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)

        # A junction is "resolved" only when ALL its pairs are correct
        junction_correct: dict[int, bool] = {}
        for jid, is_correct in zip(j_ids, correct):
            if jid not in junction_correct:
                junction_correct[jid] = bool(is_correct)
            else:
                junction_correct[jid] = junction_correct[jid] and bool(is_correct)

        junction_acc = (np.array(list(junction_correct.values()))).mean()

        avg_loss = self._total_loss / max(self._n_batches, 1)

        return EpochMetrics(
            loss=avg_loss,
            pair_accuracy=float(pair_acc),
            junction_accuracy=float(junction_acc),
            precision=float(precision),
            recall=float(recall),
            f1=float(f1),
            tp=tp, fp=fp, tn=tn, fn=fn,
        )


@dataclass
class TrainingHistory:
    """Per-epoch train and validation metrics of a run.

    Attributes:
        train: List of :class:`EpochMetrics` for the training set.
        val: List of :class:`EpochMetrics` for the validation set.
    """
    train: list[EpochMetrics] = field(default_factory=list)
    val:   list[EpochMetrics] = field(default_factory=list)

    def append(self, train_m: EpochMetrics, val_m: EpochMetrics) -> None:
        """Append metrics from one completed epoch.

        Args:
            train_m: Training metrics for the epoch.
            val_m: Validation metrics for the epoch.
        """
        self.train.append(train_m)
        self.val.append(val_m)

    def best_val_epoch(self, metric: str = "junction_accuracy") -> int:
        """Return the zero-based index of the first epoch with the highest validation metric.

        Args:
            metric: Attribute name of :class:`EpochMetrics` to maximise.

        Returns:
            Zero-based epoch index.

        Raises:
            ValueError: If the history is empty.
        """
        values = [getattr(m, metric) for m in self.val]
        return int(np.argmax(values))

    def print_summary(self) -> None:
        """Print the epoch with the highest val ``junction_accuracy`` and its val metrics."""
        best_ep = self.best_val_epoch("junction_accuracy")
        best    = self.val[best_ep]
        print(f"\nBest epoch: {best_ep + 1}")
        print(f"  Val junction accuracy: {best.junction_accuracy*100:.2f}%")
        print(f"  Val pair accuracy:     {best.pair_accuracy*100:.2f}%")
        print(f"  Val F1:                {best.f1:.4f}")
        print(f"  Val loss:              {best.loss:.4f}")

    def to_csv(self, path) -> None:
        """Write one row per epoch with loss, pair and junction accuracy and F1 of train and val.

        Args:
            path: Destination file; parent directories are created. An empty
                history raises ``IndexError``.
        """
        import csv, pathlib
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, (t, v) in enumerate(zip(self.train, self.val)):
            rows.append({
                "epoch": i + 1,
                "train_loss": t.loss, "train_pair_acc": t.pair_accuracy,
                "train_junc_acc": t.junction_accuracy, "train_f1": t.f1,
                "val_loss":   v.loss, "val_pair_acc":   v.pair_accuracy,
                "val_junc_acc":   v.junction_accuracy, "val_f1":   v.f1,
            })
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        logger.info(f"Training history saved to {path}")
