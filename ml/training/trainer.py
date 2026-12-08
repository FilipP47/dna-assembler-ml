"""Training loop for a :class:`models.base.BaseJunctionModel`.

Cross-entropy on the logits ``(sim_a, sim_b)``, Adam with gradient-norm
clipping, the LR schedule of :func:`scheduled_lr` (REQ032), early stopping and
checkpointing on val ``junction_accuracy``, optional Weights & Biases logging.
Output files: docs/ml.md, section "Trening".
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from models.base import BaseJunctionModel
from training.device import resolve_device
from training.metrics import EpochMetrics, MetricsTracker, TrainingHistory

logger = logging.getLogger(__name__)

LR_SCHEDULES = ("constant", "cosine", "plateau")
"""Values of ``--lr_schedule``."""


def scheduled_lr(
    base_lr: float, epoch: int, epochs: int, schedule: str, warmup_epochs: int
) -> float | None:
    """Return the learning rate to set before ``epoch``, or ``None`` to keep it.

    During warm-up (epochs ``1..warmup_epochs``) the rate rises linearly to
    ``base_lr``: ``base_lr * epoch / warmup_epochs``. After warm-up:

    - ``constant``: ``base_lr``.
    - ``cosine``: ``base_lr * 0.5 * (1 + cos(pi * t / T))`` with
      ``t = epoch - warmup_epochs - 1`` and ``T = epochs - warmup_epochs``,
      so the first post-warm-up epoch uses ``base_lr``.
    - ``plateau``: ``None``; ``ReduceLROnPlateau`` owns the rate. With
      warm-up, the first post-warm-up epoch sets ``base_lr``.

    Args:
        base_lr: Initial learning rate (``--lr``).
        epoch: Current epoch, 1-based.
        epochs: Total number of epochs (``--epochs``).
        schedule: One of :data:`LR_SCHEDULES`.
        warmup_epochs: Number of linear warm-up epochs (``0`` disables it).

    Returns:
        The learning rate, or ``None`` when the optimiser's rate is left as is.
    """
    if epoch <= warmup_epochs:
        return base_lr * epoch / warmup_epochs
    if schedule == "constant":
        return base_lr
    if schedule == "cosine":
        t = epoch - warmup_epochs - 1
        total = max(epochs - warmup_epochs, 1)
        return base_lr * 0.5 * (1.0 + math.cos(math.pi * t / total))
    if warmup_epochs > 0 and epoch == warmup_epochs + 1:
        return base_lr
    return None


class Trainer:
    """Train a junction model, keep the best checkpoint and write the run metrics.

    Example::

        trainer = Trainer(model, checkpoint_dir, use_wandb=True)
        history = trainer.fit(train_loader, val_loader)
    """

    def __init__(
        self,
        model:          BaseJunctionModel,
        checkpoint_dir: Path,
        learning_rate:  float = 1e-3,
        weight_decay:   float = 1e-4,
        epochs:         int   = 50,
        early_stop:     int   = 10,
        lr_patience:    int   = 5,
        lr_factor:      float = 0.5,
        grad_clip:      float = 1.0,
        device:         str | None = None,
        use_wandb:      bool  = False,
        wandb_project:  str   = "dna-assembler-ml",
        wandb_config:   dict | None = None,
        run_name:       str | None = None,
        provenance:     dict[str, Any] | None = None,
        lr_schedule:    str   = "plateau",
        warmup_epochs:  int   = 0,
    ):
        """Move the model to the device and set up Adam, the scheduler and W&B.

        Logs the device, the model name and its parameter count.

        Args:
            model: Model implementing :class:`~models.base.BaseJunctionModel`.
            checkpoint_dir: Directory where checkpoints are saved.
            learning_rate: Initial Adam learning rate.
            weight_decay: L2 regularisation coefficient for Adam (``weight_decay``).
            epochs: Maximum number of training epochs.
            early_stop: Epochs without an improvement of val
                ``junction_accuracy`` before stopping.
            lr_patience: Epochs without improvement before LR is reduced
                (``plateau`` schedule only; no CLI flag).
            lr_factor: Multiplicative factor for LR reduction (``plateau``
                schedule only; no CLI flag).
            grad_clip: Max gradient norm for clipping (disabled when ``<= 0``;
                no CLI flag).
            device: ``--device`` value, resolved by
                :func:`training.device.resolve_device`.
            use_wandb: Enable Weights & Biases logging.
            wandb_project: W&B project name.
            wandb_config: Extra key-value pairs logged to the W&B run config.
            run_name: Part of the output file names:
                ``<model_name>_<run_name>_best.pt`` and
                ``<run_name>_metrics.json``; ``None`` gives
                ``<model_name>_best.pt`` and ``<model_name>_metrics.json``.
            provenance: Dict with ``git_commit``, ``git_dirty`` and
                ``config`` (:func:`training.provenance.collect_provenance`),
                stored in every checkpoint and in the metrics JSON.
            lr_schedule: ``"plateau"`` (default),
                ``"cosine"`` or ``"constant"``; see :func:`scheduled_lr`.
            warmup_epochs: Linear warm-up epochs before the schedule.
                ``ReduceLROnPlateau`` is not stepped during warm-up.

        Raises:
            ValueError: Unknown ``lr_schedule`` or negative ``warmup_epochs``.
            RuntimeError: ``cuda`` requested but not available (REQ013).
        """
        if lr_schedule not in LR_SCHEDULES:
            raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}, got {lr_schedule!r}")
        if warmup_epochs < 0:
            raise ValueError(f"warmup_epochs must be >= 0, got {warmup_epochs}")
        self.model     = model
        self.ckpt_dir  = Path(checkpoint_dir)
        self.epochs    = epochs
        self.grad_clip = grad_clip
        self.early_stop_patience = early_stop
        self.use_wandb = use_wandb
        self.run_name  = run_name
        self.provenance = provenance or {}
        self.base_lr = learning_rate
        self.lr_schedule = lr_schedule
        self.warmup_epochs = warmup_epochs

        self.device = resolve_device(device)
        self.model.to(self.device)
        logger.info(f"Training on device: {self.device}")
        logger.info(f"Model: {model.model_name()} "
                    f"({model.count_parameters():,} parameters)")

        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate,
                                    weight_decay=weight_decay)
        self.scheduler = None
        if lr_schedule == "plateau":
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="max",
                patience=lr_patience, factor=lr_factor,
            )
        self.criterion = nn.CrossEntropyLoss()

        if use_wandb:
            self._init_wandb(wandb_project, learning_rate, wandb_config or {})

    def _init_wandb(self, project: str, lr: float, extra_config: dict) -> None:
        """Start a Weights & Biases run and log gradients every 50 steps.

        The run config holds the trainer settings, ``model.hparams()`` and
        ``extra_config``. When ``wandb`` cannot be imported, logs a warning and
        turns W&B logging off.

        Args:
            project: W&B project name.
            lr: Learning rate included in the run config.
            extra_config: Additional config entries merged into the W&B config.
        """
        try:
            import wandb
            hparams = self.model.hparams() if hasattr(self.model, "hparams") else {}
            wandb.init(
                project=project,
                config={
                    "model":        self.model.model_name(),
                    "parameters":   self.model.count_parameters(),
                    "device":       str(self.device),
                    "epochs":       self.epochs,
                    "early_stop":   self.early_stop_patience,
                    "learning_rate": lr,
                    "grad_clip":    self.grad_clip,
                    "lr_schedule":  self.lr_schedule,
                    "warmup_epochs": self.warmup_epochs,
                    **hparams,
                    **extra_config,
                },
            )
            wandb.watch(self.model, log="gradients", log_freq=50)
            logger.info("Weights & Biases run: %s", wandb.run.url)
        except ImportError:
            logger.warning("wandb not installed - disabling W&B logging")
            self.use_wandb = False

    def _wandb_log(self, epoch: int, train: EpochMetrics, val: EpochMetrics, lr: float) -> None:
        """Log per-epoch train/val metrics to Weights & Biases.

        An error is logged at DEBUG level and does not stop training.

        Args:
            epoch: Current epoch number (1-based).
            train: Training metrics for this epoch.
            val: Validation metrics for this epoch.
            lr: Current learning rate.
        """
        try:
            import wandb
            wandb.log({
                "epoch": epoch,
                "lr": lr,
                "train/loss":          train.loss,
                "train/pair_acc":      train.pair_accuracy,
                "train/junction_acc":  train.junction_accuracy,
                "train/f1":            train.f1,
                "train/precision":     train.precision,
                "train/recall":        train.recall,
                "val/loss":            val.loss,
                "val/pair_acc":        val.pair_accuracy,
                "val/junction_acc":    val.junction_accuracy,
                "val/f1":              val.f1,
                "val/precision":       val.precision,
                "val/recall":          val.recall,
            }, step=epoch)
        except Exception:
            # W&B must never break training; the reason is visible at DEBUG level.
            logger.debug("W&B epoch log failed", exc_info=True)

    def _wandb_log_best(self, epoch: int, val: EpochMetrics, ckpt_path: Path) -> None:
        """Update the W&B run summary and upload the best checkpoint as an artifact.

        An error is logged at DEBUG level and does not stop training.

        Args:
            epoch: Epoch number of the new best checkpoint.
            val: Validation metrics at that epoch.
            ckpt_path: Path to the saved checkpoint file.
        """
        try:
            import wandb
            wandb.summary["best_epoch"]             = epoch
            wandb.summary["best_val_junction_acc"]  = val.junction_accuracy
            wandb.summary["best_val_pair_acc"]      = val.pair_accuracy
            wandb.summary["best_val_f1"]            = val.f1
            artifact = wandb.Artifact(
                name=f"{self.model.model_name()}_best",
                type="model",
                description=f"Best checkpoint (epoch {epoch}, val_junc_acc={val.junction_accuracy:.4f})",
            )
            artifact.add_file(str(ckpt_path))
            wandb.log_artifact(artifact)
        except Exception:
            logger.debug("W&B best-checkpoint upload failed", exc_info=True)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader:   DataLoader,
    ) -> TrainingHistory:
        """Train for up to ``epochs`` epochs and write the run files.

        Each epoch sets the scheduled LR, trains, validates and logs both
        passes. A checkpoint is written when val ``junction_accuracy`` is
        strictly higher than the best so far (starting from 0). Training
        stops after ``early_stop`` epochs without such an improvement. At the
        end it writes ``training_history.csv`` and the metrics JSON. The model
        in memory keeps the weights of the last epoch, not of the best one.
        When val ``junction_accuracy`` is 0 in every epoch, no checkpoint is
        written and the metrics JSON still gives ``best_epoch = 1``.

        Args:
            train_loader: DataLoader for the training set.
            val_loader: DataLoader for the validation set.

        Returns:
            :class:`~training.metrics.TrainingHistory` containing per-epoch
            train and validation metrics.
        """
        history = TrainingHistory()
        best_val_junc_acc = 0.0
        no_improve_count  = 0

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()

            new_lr = scheduled_lr(
                self.base_lr, epoch, self.epochs, self.lr_schedule, self.warmup_epochs
            )
            if new_lr is not None:
                for group in self.optimizer.param_groups:
                    group["lr"] = new_lr

            train_metrics = self._run_epoch(train_loader, training=True)
            val_metrics   = self._run_epoch(val_loader,   training=False)

            history.append(train_metrics, val_metrics)
            elapsed = time.time() - t0
            lr = self.optimizer.param_groups[0]["lr"]

            logger.info(
                f"Epoch {epoch:3d}/{self.epochs} ({elapsed:.1f}s) | "
                f"Train: {train_metrics} | Val: {val_metrics} | lr={lr:.2e}"
            )

            if self.use_wandb:
                self._wandb_log(epoch, train_metrics, val_metrics, lr)

            if self.scheduler is not None and epoch > self.warmup_epochs:
                self.scheduler.step(val_metrics.junction_accuracy)

            if val_metrics.junction_accuracy > best_val_junc_acc:
                best_val_junc_acc = val_metrics.junction_accuracy
                no_improve_count  = 0
                ckpt_path = self._save_best(epoch, val_metrics)
                logger.info(f"  New best val junction accuracy: "
                            f"{best_val_junc_acc*100:.2f}%")
                if self.use_wandb:
                    self._wandb_log_best(epoch, val_metrics, ckpt_path)
            else:
                no_improve_count += 1
                if no_improve_count >= self.early_stop_patience:
                    logger.info(f"Early stopping at epoch {epoch} "
                                f"(no improvement for {no_improve_count} epochs)")
                    break

        history.print_summary()
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        history.to_csv(self.ckpt_dir / "training_history.csv")
        self._save_final_metrics(history)

        if self.use_wandb:
            try:
                import wandb
                wandb.finish()
            except Exception:
                logger.debug("W&B finish failed", exc_info=True)

        return history

    def _run_epoch(self, loader: DataLoader, training: bool) -> EpochMetrics:
        """Run one pass over ``loader`` and return its metrics.

        The predicted branch is the argmax of ``(sim_a, sim_b)``; a tie gives
        branch_a.

        Args:
            loader: DataLoader to iterate over.
            training: Train mode with backpropagation and gradient clipping;
                otherwise eval mode without gradients.

        Returns:
            :class:`~training.metrics.EpochMetrics` for this pass.
        """
        self.model.train(training)
        tracker = MetricsTracker()

        ctx_mgr = torch.enable_grad if training else torch.no_grad
        with ctx_mgr():
            for batch in loader:
                context  = batch["context"].to(self.device)
                b_a      = batch["branch_a"].to(self.device)
                b_b      = batch["branch_b"].to(self.device)
                cov_feat = batch["cov_feat"].to(self.device)
                labels   = batch["label"].to(self.device)
                j_ids    = batch["junction_id"]

                sim_a, sim_b = self.model(context, b_a, b_b, cov_feat)
                logits = torch.stack([sim_a, sim_b], dim=1)
                loss   = self.criterion(logits, labels)

                if training:
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.grad_clip > 0:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.optimizer.step()

                preds = logits.argmax(dim=1)
                tracker.update(preds, labels, j_ids, loss.item())

        return tracker.compute()

    def _save_best(self, epoch: int, metrics: EpochMetrics) -> Path:
        """Save the model to ``<model_name>[_<run_name>]_best.pt``.

        Besides ``model_state`` and ``model_name`` the checkpoint holds
        ``epoch``, ``val_junction_accuracy``, ``val_f1``, ``model_hparams``
        and the provenance keys.

        Args:
            epoch: Current epoch number (used as metadata in the checkpoint).
            metrics: Validation metrics at this epoch.

        Returns:
            Path to the saved checkpoint file.
        """
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{self.model.model_name()}_{self.run_name}" if self.run_name else self.model.model_name()
        path = self.ckpt_dir / f"{stem}_best.pt"
        self.model.save_checkpoint(path, extra={
            "epoch": epoch,
            "val_junction_accuracy": metrics.junction_accuracy,
            "val_f1": metrics.f1,
            "model_hparams": self.model.hparams() if hasattr(self.model, "hparams") else {},
            **self.provenance,
        })
        return path

    def _save_final_metrics(self, history: TrainingHistory) -> Path:
        """Write the run metrics and provenance to ``<run_name>_metrics.json`` (REQ037).

        The file name uses the model name when no ``run_name`` was given.
        ``best_epoch`` is the first epoch with the highest val
        ``junction_accuracy``, i.e. the epoch of the saved checkpoint.

        Args:
            history: Per-epoch metrics of the finished run.

        Returns:
            Path to the written JSON file.
        """
        best_idx = history.best_val_epoch("junction_accuracy")
        result = {
            "run_name":    self.run_name,
            "epochs_run":  len(history.val),
            "best_epoch":  best_idx + 1,
            "best_val":    dataclasses.asdict(history.val[best_idx]),
            "final_train": dataclasses.asdict(history.train[-1]),
            "final_val":   dataclasses.asdict(history.val[-1]),
            **self.provenance,
        }
        path = self.ckpt_dir / f"{self.run_name or self.model.model_name()}_metrics.json"
        path.write_text(json.dumps(result, indent=2))
        logger.info("Final metrics saved to %s", path)
        return path
