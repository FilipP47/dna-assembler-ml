"""``main.py train``: data, split, datasets and model for :class:`training.trainer.Trainer`.

Output files and their contents: docs/ml.md, section "Trening".
"""

from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import JunctionDataset, collate_junction_batch
from data.loader import load_training_csv
from data.splits import split_train_val
from models.mv1 import BRANCH_COV_DIM, LEGACY_COV_DIM, Mv1JunctionModel
from training.trainer import Trainer
from training.metrics import TrainingHistory
from training.provenance import collect_provenance

logger = logging.getLogger(__name__)

DEFAULT_CONTEXT_LEN = 100
"""``--context_len`` when it is not given (argparse default is ``None``)."""

DEFAULT_BRANCH_LEN = 100
"""``--branch_len`` when it is not given (argparse default is ``None``)."""


def model_variant(args) -> dict:
    """Resolve the --cov_mode/--joint/--no_rc flags into dataset and model settings.

    Missing attributes other than ``use_cov`` fall back to the ``main.py
    train`` defaults. ``context_len`` / ``branch_len`` of ``None`` mean "not
    given" and resolve to :data:`DEFAULT_CONTEXT_LEN` /
    :data:`DEFAULT_BRANCH_LEN`. With ``--joint`` the windows are
    ``--joint_ctx_len`` / ``--joint_branch_len``, the context is right-aligned
    and the RC variants are off (REQ039); ``--no_rc`` turns them off too
    (REQ040).

    Args:
        args: Parsed ``main.py train`` arguments.

    Returns:
        Dict with ``cov_mode``, ``cov_feat_dim``, ``context_len``,
        ``branch_len``, ``right_align_context``, ``rc_augment`` and the
        model-only keys ``cov_dropout``, ``joint``, ``joint_ctx_len``,
        ``joint_branch_len``.

    Raises:
        ValueError: ``--no_cov`` together with ``--cov_mode pair/logit`` or
            ``--cov_dropout > 0``; ``--joint`` together with an explicit
            ``--context_len`` or ``--branch_len``.
    """
    use_cov = args.use_cov
    cov_mode = getattr(args, "cov_mode", "legacy")
    cov_dropout = getattr(args, "cov_dropout", 0.0)
    if not use_cov and cov_mode != "legacy":
        raise ValueError(
            f"--no_cov disables coverage, so --cov_mode {cov_mode} has nothing to use; "
            "drop one of the two flags"
        )
    if not use_cov and cov_dropout > 0:
        raise ValueError(
            f"--no_cov disables coverage, so --cov_dropout {cov_dropout} has nothing to drop; "
            "drop one of the two flags"
        )
    if cov_mode == "legacy":
        cov_dim = LEGACY_COV_DIM if use_cov else 0
    else:
        cov_dim = BRANCH_COV_DIM
    joint = getattr(args, "joint", False)
    joint_ctx_len = getattr(args, "joint_ctx_len", 64)
    joint_branch_len = getattr(args, "joint_branch_len", 64)
    context_len = getattr(args, "context_len", None)
    branch_len = getattr(args, "branch_len", None)
    if joint:
        given = [
            f"--{name}"
            for name, value in (("context_len", context_len), ("branch_len", branch_len))
            if value is not None
        ]
        if given:
            raise ValueError(
                f"--joint sets its windows with --joint_ctx_len/--joint_branch_len; "
                f"remove {' and '.join(given)}"
            )
        context_len, branch_len = joint_ctx_len, joint_branch_len
    else:
        context_len = DEFAULT_CONTEXT_LEN if context_len is None else context_len
        branch_len = DEFAULT_BRANCH_LEN if branch_len is None else branch_len
    return {
        "cov_mode": cov_mode,
        "cov_feat_dim": cov_dim,
        "context_len": context_len,
        "branch_len": branch_len,
        "right_align_context": joint,
        # The reverse complement of a joint path is not a valid view of it.
        "rc_augment": not (joint or getattr(args, "no_rc", False)),
        "cov_dropout": cov_dropout,
        "joint": joint,
        "joint_ctx_len": joint_ctx_len,
        "joint_branch_len": joint_branch_len,
    }


def _set_seed(seed: int) -> None:
    """Seed random, numpy, torch and CUDA and make cuDNN deterministic (REQ028)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_model(args) -> TrainingHistory:
    """Train MV1 from parsed ``main.py train`` arguments.

    In order: seeds the run (REQ028); checks the flag combination, so a
    conflict fails before anything is written; logs the provenance (REQ031);
    loads the labeled rows (REQ005); splits them by ``--split_by`` (REQ009,
    REQ034); builds the datasets, with ``--augment`` only on the training set
    (REQ007) and ``pair_seed = --seed`` (REQ006); builds
    :class:`models.mv1.Mv1JunctionModel`; with ``--init_checkpoint`` loads its
    ``model_state`` and, with ``--freeze_context_encoder``, freezes
    ``context_encoder`` (without ``--init_checkpoint`` that flag is ignored);
    then runs :class:`training.trainer.Trainer`.

    Args:
        args: Parsed ``main.py train`` arguments. Required: ``seed``,
            ``use_cov``, ``data_path``, ``min_context_len``,
            ``min_branch_len``, ``val_split``, ``augment``, ``batch_size``,
            ``num_workers``, ``embed_dim``, ``hidden_dim``, ``ckpt_dir``,
            ``lr``, ``epochs``, ``early_stop``, ``device``. Optional, with
            the ``main.py`` defaults when missing: ``context_len``,
            ``branch_len``, ``split_by``, ``cov_mode``, ``cov_dropout``,
            ``joint``, ``joint_ctx_len``, ``joint_branch_len``, ``no_rc``,
            ``dropout``, ``width_mult``, ``n_blocks``, ``residual``,
            ``batchnorm``, ``init_checkpoint``, ``freeze_context_encoder``,
            ``weight_decay``, ``lr_schedule``, ``warmup_epochs``, ``wandb``,
            ``wandb_project``, ``run_name``. Without ``--joint``,
            ``context_len`` and ``branch_len`` are overwritten with the
            resolved values.

    Returns:
        Per-epoch train and val metrics.

    Raises:
        ValueError: A flag conflict from :func:`model_variant`, or
            ``--freeze_context_encoder`` with ``--joint``.
    """
    _set_seed(args.seed)

    # Validate the flag combination before anything is written.
    variant = model_variant(args)
    if variant["joint"] and getattr(args, "freeze_context_encoder", False):
        raise ValueError("--freeze_context_encoder has no context encoder to freeze with --joint")
    if not variant["joint"]:
        # Store the resolved lengths in args, so the run config holds numbers, not None.
        args.context_len = variant["context_len"]
        args.branch_len = variant["branch_len"]

    provenance = collect_provenance(args)
    logger.info(
        "Run provenance: git_commit=%s git_dirty=%s",
        provenance["git_commit"],
        provenance["git_dirty"],
    )
    logger.info("Run config: %s", provenance["config"])

    csv_path = Path(args.data_path)

    df, stats = load_training_csv(
        csv_path=csv_path,
        min_context_len=args.min_context_len,
        min_branch_len=args.min_branch_len,
        only_labeled=True,
    )
    stats.print()

    df_train, df_val = split_train_val(
        df=df,
        split_by=getattr(args, "split_by", "row"),
        val_split=args.val_split,
        seed=args.seed,
    )

    data_kwargs = {
        "context_len": variant["context_len"],
        "branch_len": variant["branch_len"],
        "use_cov_feat": args.use_cov,
        "pair_seed": args.seed,
        "cov_mode": variant["cov_mode"],
        "rc_augment": variant["rc_augment"],
        "right_align_context": variant["right_align_context"],
    }
    train_dataset = JunctionDataset(df=df_train, augment=args.augment, **data_kwargs)
    val_dataset = JunctionDataset(df=df_val, augment=False, **data_kwargs)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_junction_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_junction_batch,
    )

    model = Mv1JunctionModel(
        context_embed_dim=args.embed_dim,
        branch_embed_dim=args.embed_dim,
        cov_feat_dim=variant["cov_feat_dim"],
        hidden_dim=args.hidden_dim,
        dropout=getattr(args, "dropout", 0.3),
        width_mult=getattr(args, "width_mult", 1.0),
        n_blocks=getattr(args, "n_blocks", 3),
        residual=getattr(args, "residual", False),
        scorer_batchnorm=getattr(args, "batchnorm", False),
        cov_mode=variant["cov_mode"],
        cov_dropout=variant["cov_dropout"],
        joint=variant["joint"],
        joint_ctx_len=variant["joint_ctx_len"],
        joint_branch_len=variant["joint_branch_len"],
    )

    if getattr(args, "init_checkpoint", None):
        ckpt_path = Path(args.init_checkpoint)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        logger.info(
            "Loaded init checkpoint from %s (epoch=%s, val_junc_acc=%.4f)",
            ckpt_path,
            ckpt.get("epoch", "?"),
            ckpt.get("val_junction_accuracy", float("nan")),
        )
        if getattr(args, "freeze_context_encoder", False):
            for p in model.context_encoder.parameters():
                p.requires_grad = False
            logger.info("context_encoder frozen - only branch_encoder + scorer will be trained")

    wandb_config = {
        "data_path":   str(Path(args.data_path).name),
        "context_len": variant["context_len"],
        "branch_len":  variant["branch_len"],
        "augment":     args.augment,
        "use_cov":     args.use_cov,
        "cov_mode":    variant["cov_mode"],
        "rc_augment":  variant["rc_augment"],
        "batch_size":  args.batch_size,
        "val_split":   args.val_split,
        "split_by":    getattr(args, "split_by", "row"),
        "seed":        args.seed,
        "train_samples": len(train_dataset),
        "val_samples":   len(val_dataset),
        "git_commit":    provenance["git_commit"],
        "git_dirty":     provenance["git_dirty"],
        "run_config":    provenance["config"],
    }

    trainer = Trainer(
        model=model,
        checkpoint_dir=Path(args.ckpt_dir),
        learning_rate=args.lr,
        weight_decay=getattr(args, "weight_decay", 1e-4),
        epochs=args.epochs,
        early_stop=args.early_stop,
        device=args.device,
        use_wandb=getattr(args, "wandb", False),
        wandb_project=getattr(args, "wandb_project", "dna-assembler-ml"),
        wandb_config=wandb_config,
        run_name=getattr(args, "run_name", None),
        provenance=provenance,
        lr_schedule=getattr(args, "lr_schedule", "plateau"),
        warmup_epochs=getattr(args, "warmup_epochs", 0),
    )

    history = trainer.fit(train_loader, val_loader)
    logger.info("Training finished. Best checkpoint saved to %s", args.ckpt_dir)
    return history
