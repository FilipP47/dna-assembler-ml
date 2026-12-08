"""``main.py evaluate``: metrics of a checkpoint on a CSV file or directory.

Writes the metrics JSON of REQ010 to ``--output_json`` and the per-junction
predictions of :mod:`training.predictions` (REQ035). Flags: docs/ml.md,
section "evaluate".
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from data.dataset import JunctionDataset, collate_junction_batch
from data.loader import load_training_csv
from models.mv1 import Mv1JunctionModel
from training.device import resolve_device
from training.metrics import MetricsTracker
from training.predictions import (
    build_predictions,
    default_predictions_path,
    score_branches,
)

logger = logging.getLogger(__name__)

DEFAULT_WINDOW_LEN = 100
"""Window length for a non-joint checkpoint whose ``config`` does not store it."""


def window_lengths(args, checkpoint: dict) -> tuple[int, int]:
    """Resolve the context and branch window lengths for evaluation.

    A ``--joint`` checkpoint takes both lengths only from its
    ``model_hparams`` (``joint_ctx_len``, ``joint_branch_len``); an explicit
    ``--context_len`` or ``--branch_len`` is an error. For other checkpoints
    an explicit value must equal the training value stored in the
    checkpoint's ``config`` (when it stores one); a value that is not given
    is taken from that ``config``. A checkpoint without the value (no
    provenance, REQ031) falls back to :data:`DEFAULT_WINDOW_LEN` with a
    warning (REQ039).

    Args:
        args: Parsed ``main.py evaluate`` arguments; ``None`` (or a missing
            attribute) means the flag was not given.
        checkpoint: The loaded checkpoint dict.

    Returns:
        ``(context_len, branch_len)``.

    Raises:
        ValueError: An explicit length for a joint checkpoint, or one that
            differs from the stored training value.
    """
    hparams = checkpoint.get("model_hparams", {})
    given = {
        name: getattr(args, name, None)
        for name in ("context_len", "branch_len")
        if getattr(args, name, None) is not None
    }
    if hparams.get("joint", False):
        if given:
            flags = " and ".join(f"--{name}" for name in given)
            raise ValueError(
                f"{flags} cannot be set for a --joint checkpoint: its windows come from "
                f"model_hparams (joint_ctx_len={hparams['joint_ctx_len']}, "
                f"joint_branch_len={hparams['joint_branch_len']})"
            )
        return hparams["joint_ctx_len"], hparams["joint_branch_len"]

    config = checkpoint.get("config") or {}
    resolved: dict[str, int] = {}
    defaulted: list[str] = []
    for name in ("context_len", "branch_len"):
        trained = config.get(name)
        if name in given:
            value = given[name]
            if trained is not None and value != trained:
                raise ValueError(
                    f"--{name} {value} differs from the value the checkpoint was trained with ({trained})"
                )
            resolved[name] = value
        elif trained is not None:
            resolved[name] = trained
        else:
            resolved[name] = DEFAULT_WINDOW_LEN
            defaulted.append(name)
    if defaulted:
        logger.warning(
            "checkpoint config does not store %s; using the default %d "
            "(pass the flag to set the training value)",
            "/".join(defaulted),
            DEFAULT_WINDOW_LEN,
        )
    return resolved["context_len"], resolved["branch_len"]


def evaluate_model(args) -> dict:
    """Evaluate a checkpoint on a CSV file or a directory of CSV files.

    The architecture comes from the checkpoint's ``model_hparams``. Metrics
    use the labeled rows left after the length filters (REQ005), one pair per
    wrong branch, without augmentation and with ``pair_seed = 0`` (REQ006);
    there is no train/val split. Per-junction predictions cover all rows
    left after the length filters, labeled or not (REQ035), and are written
    to ``output_predictions`` or, when only ``output_json`` is set, to
    :func:`training.predictions.default_predictions_path`. Without both
    paths nothing is written.

    Args:
        args: Namespace with ``model_path`` and ``test_csv``; optional
            ``output_json``, ``output_predictions``, ``context_len``,
            ``branch_len`` (see :func:`window_lengths`), ``min_context_len``,
            ``min_branch_len``, ``batch_size``, ``num_workers`` and
            ``device``, with the ``main.py evaluate`` defaults when missing.

    Returns:
        The dict written to the JSON (REQ010). ``organism`` is the stem of
        ``test_csv`` without ``_training``; ``n_junctions`` counts the
        distinct ``junction_id`` of the labeled rows and ``n_pairs`` the
        evaluated pairs.

    Raises:
        ValueError: From :func:`window_lengths`.
        RuntimeError: ``cuda`` requested but not available (REQ013).
    """
    ckpt_path = Path(args.model_path)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    hparams = checkpoint.get("model_hparams", {})
    # Architecture keys absent from the checkpoint fall back to the constructor
    # defaults, except cov_feat_dim, which falls back to 6.
    model = Mv1JunctionModel.from_hparams({"cov_feat_dim": 6, **hparams})
    model.load_state_dict(checkpoint["model_state"])
    use_cov = hparams.get("cov_feat_dim", 6) > 0
    cov_mode = hparams.get("cov_mode", "legacy")
    joint = hparams.get("joint", False)
    context_len, branch_len = window_lengths(args, checkpoint)

    device = resolve_device(getattr(args, "device", None))
    model.to(device)
    model.eval()

    logger.info("Evaluating %s on %s (device=%s)", ckpt_path.name, args.test_csv, device)

    csv_path = Path(args.test_csv)
    df, stats = load_training_csv(
        csv_path=csv_path,
        min_context_len=getattr(args, "min_context_len", 10),
        min_branch_len=getattr(args, "min_branch_len", 5),
        only_labeled=True,
    )
    stats.print()

    dataset = JunctionDataset(
        df=df,
        context_len=context_len,
        branch_len=branch_len,
        augment=False,
        use_cov_feat=use_cov,
        pair_seed=getattr(args, "seed", 0),
        cov_mode=cov_mode,
        right_align_context=joint,
    )
    loader = DataLoader(
        dataset,
        batch_size=getattr(args, "batch_size", 64),
        shuffle=False,
        num_workers=getattr(args, "num_workers", 0),
        collate_fn=collate_junction_batch,
    )

    criterion = nn.CrossEntropyLoss()
    tracker = MetricsTracker()
    junction_correct: dict[int, bool] = {}

    with torch.no_grad():
        for batch in loader:
            context  = batch["context"].to(device)
            b_a      = batch["branch_a"].to(device)
            b_b      = batch["branch_b"].to(device)
            cov_feat = batch["cov_feat"].to(device)
            labels   = batch["label"].to(device)
            j_ids    = batch["junction_id"]

            sim_a, sim_b = model(context, b_a, b_b, cov_feat)
            logits = torch.stack([sim_a, sim_b], dim=1)
            loss = criterion(logits, labels)

            preds = logits.argmax(dim=1)
            tracker.update(preds, labels, j_ids, loss.item())
            for jid, ok in zip(j_ids.tolist(), (preds == labels).cpu().tolist()):
                junction_correct[jid] = junction_correct.get(jid, True) and bool(ok)

    metrics = tracker.compute()

    organism = csv_path.stem.replace("_training", "")
    n_junctions = df["junction_id"].n_unique()
    result = {
        "checkpoint": str(ckpt_path),
        # Absent in checkpoints without provenance (REQ031); null then.
        "git_commit": checkpoint.get("git_commit"),
        "eval_csv":   str(csv_path),
        "organism":   organism,
        "junction_accuracy": round(metrics.junction_accuracy, 6),
        "pair_accuracy":     round(metrics.pair_accuracy, 6),
        "f1":                round(metrics.f1, 6),
        "precision":         round(metrics.precision, 6),
        "recall":            round(metrics.recall, 6),
        "loss":              round(metrics.loss, 6),
        "n_junctions":       int(n_junctions),
        "n_pairs":           len(dataset),
    }

    logger.info(
        "junction_accuracy=%.4f  pair_accuracy=%.4f  F1=%.4f  n_junctions=%d",
        result["junction_accuracy"], result["pair_accuracy"],
        result["f1"], result["n_junctions"],
    )

    output_json = getattr(args, "output_json", None)
    if output_json:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        logger.info("Evaluation results saved to %s", out_path)

    pred_path = getattr(args, "output_predictions", None)
    if pred_path is None and output_json:
        pred_path = default_predictions_path(output_json)
    if pred_path:
        # All junctions, including Ambiguous and NotFound, with the same length filters.
        df_all, _ = load_training_csv(
            csv_path=csv_path,
            min_context_len=getattr(args, "min_context_len", 10),
            min_branch_len=getattr(args, "min_branch_len", 5),
            only_labeled=False,
        )
        scores = score_branches(
            model,
            df_all,
            context_len=context_len,
            branch_len=branch_len,
            use_cov=use_cov,
            device=device,
            cov_mode=cov_mode,
            right_align_context=joint,
        )
        predictions = build_predictions(df_all, scores, junction_correct, organism)
        pred_path = Path(pred_path)
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        predictions.write_csv(pred_path)
        logger.info("Per-junction predictions (%d rows) saved to %s", predictions.height, pred_path)

    return result
