"""Command-line interface of the ML module.

Sub-commands:

- ``train`` - train the MV1 Siamese CNN on training CSVs from the Rust
  pipeline (:func:`training.train.train_model`).
- ``evaluate`` - evaluate a checkpoint on a CSV file or directory and write
  metrics (JSON) and per-junction predictions (CSV)
  (:func:`training.evaluate.evaluate_model`).
- ``export`` - export a checkpoint to ONNX as a single-branch scorer
  (:func:`training.export.export_to_onnx`). Needs the optional ``export``
  dependency group (``uv sync --group export``).

Flags and defaults: ``docs/ml.md`` and ``--help`` of each sub-command. The
error breakdown is a separate script, :mod:`analysis.error_analysis`.

Importing the module sets the root logger to INFO with timestamps. Exit
status: 0 on success, 2 for invalid arguments (argparse), 1 with a
traceback for any error raised by a sub-command.

Example::

    cd ml/
    uv run python3 main.py train \\
        --data_path ../data/training/cerevisiae_training.csv --augment
    uv run python3 main.py evaluate \\
        --model_path ../results/checkpoints/mv1_siamese_cnn_best.pt \\
        --test_csv ../data/training/cerevisiae_training.csv \\
        --output_json ../results/eval/cerevisiae.json
"""

from __future__ import annotations

import argparse
import logging

from training.train import train_model
from training.export import export_to_onnx
from training.evaluate import evaluate_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Show defaults in ``--help``, except ``None`` ("not given")."""

    def _get_help_string(self, action: argparse.Action) -> str | None:
        if action.default is None:
            return action.help
        return super()._get_help_string(action)


def build_parser() -> argparse.ArgumentParser:
    """Build the parser with the ``train``, ``export`` and ``evaluate`` sub-commands.

    Returns:
        The top-level parser.
    """
    parser = argparse.ArgumentParser(
        description="DNA Junction Resolver - ML pipeline",
        formatter_class=_HelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser(
        "train",
        help="Train the MV1 Siamese CNN",
        formatter_class=_HelpFormatter,
    )

    g_data = p_train.add_argument_group("data")
    g_data.add_argument("--data_path",       default="../data/training", help="Training CSV file or directory of CSVs")
    g_data.add_argument("--ckpt_dir",        default="../results/checkpoints", help="Output directory of the run (checkpoint, metrics JSON, training_history.csv)")
    # default=None marks "not given" (an error with --joint); train.py resolves it to 100.
    g_data.add_argument("--context_len",     type=int, default=None, help="Context window length (nt): a longer context keeps its last bases, a shorter one is zero-padded; 100 when not given. Not allowed with --joint")
    g_data.add_argument("--branch_len",      type=int, default=None, help="Branch window length (nt): a longer branch keeps its first bases, a shorter one is zero-padded; 100 when not given. Not allowed with --joint")
    g_data.add_argument("--min_context_len", type=int, default=10,   help="Discard junctions with shorter context")
    g_data.add_argument("--min_branch_len",  type=int, default=5,    help="Discard junctions with shorter branches")
    g_data.add_argument("--val_split",       type=float, default=0.15, help="Fraction of data for validation")
    g_data.add_argument("--split_by",        choices=["row", "node_seq", "genome"], default="row",
                        help="Train/val split unit: 'row' (stratified rows; val is optimistic because "
                             "rows sharing node_seq land on both sides), 'node_seq' (all rows with the "
                             "same node_seq on one side), 'genome' (whole source CSVs on one side; "
                             "needs a directory of >= 2 CSVs)")
    g_data.add_argument("--augment",         action="store_true",
                        help="Training only: add, for each pair, its A/B position swap and the "
                             "reverse-complement variants of both (see --no_rc)")
    g_data.add_argument("--no_cov",          dest="use_cov", action="store_false",
                        help="Disable coverage features (cov_feat_dim=0)")
    g_data.add_argument("--no_rc",           action="store_true",
                        help="With --augment, skip the reverse-complement variants (keep the pair and its "
                             "position swap)")
    g_data.add_argument("--cov_mode",        choices=["legacy", "pair", "logit"], default="legacy",
                        help="Coverage input: 'legacy' = 6 row-level features appended to both paths, "
                             "'pair' = per-path [log1p(cov_own)/10, log1p(cov_other)/10, "
                             "cov_own/(cov_own+cov_other), log1p(total_reads)/10, cov_ratio_max], "
                             "'logit' = score + w*log1p(cov_own) with one learned w (init 0). "
                             "pair/logit with --no_cov is an error")
    g_data.add_argument("--cov_dropout",     type=float, default=0.0,
                        help="Training only: probability of zeroing the coverage input of a whole row "
                             "(the w*log1p term with --cov_mode logit); > 0 with --no_cov is an error")
    g_data.add_argument("--init_checkpoint", default=None,
                        help="Checkpoint (.pt) to initialise the weights from (fine-tuning); "
                             "random initialisation when not given")
    g_data.add_argument("--freeze_context_encoder", action="store_true",
                        help="Freeze context_encoder weights after loading --init_checkpoint "
                             "(only branch_encoder + scorer are updated). Ignored without --init_checkpoint")

    g_model = p_train.add_argument_group("model")
    g_model.add_argument("--embed_dim",  type=int,   default=64,  help="CNN output embedding size")
    g_model.add_argument("--hidden_dim", type=int,   default=64,  help="MLP hidden layer size")
    g_model.add_argument("--dropout",    type=float, default=0.3, help="Dropout rate in CNN encoders and MLP scorer")
    g_model.add_argument("--width_mult", type=float, default=1.0, help="Multiplier for the hidden conv widths (32, 64); the embedding size stays --embed_dim")
    g_model.add_argument("--n_blocks",   type=int,   default=3,   help="Number of conv blocks per encoder (first kernel 5, others 3)")
    g_model.add_argument("--residual",   action="store_true",     help="Add skip connections to the conv blocks (1x1 conv when widths differ)")
    g_model.add_argument("--batchnorm",  action="store_true",     help="Add BatchNorm1d after each hidden Linear of the scorer MLP (the encoder always has BatchNorm)")
    g_model.add_argument("--joint",      action="store_true",
                         help="One shared encoder over [last --joint_ctx_len context nt (right-aligned), first "
                              "--joint_branch_len branch nt] + a segment channel, instead of separate context and "
                              "branch encoders; disables reverse-complement augmentation; an explicit "
                              "--context_len/--branch_len is an error")
    g_model.add_argument("--joint_ctx_len",    type=int, default=64, help="Context positions of the --joint input (>= 8)")
    g_model.add_argument("--joint_branch_len", type=int, default=64, help="Branch positions of the --joint input (>= 8)")

    g_opt = p_train.add_argument_group("training")
    g_opt.add_argument("--batch_size",    type=int,   default=64,   help="Batch size")
    g_opt.add_argument("--epochs",        type=int,   default=50,   help="Maximum number of epochs (also the end of the cosine schedule)")
    g_opt.add_argument("--lr",            type=float, default=1e-3, help="Adam learning rate")
    g_opt.add_argument("--weight_decay",  type=float, default=1e-4, help="Adam weight decay (L2 regularisation)")
    g_opt.add_argument("--early_stop",    type=int,   default=10,   help="Early-stopping patience (epochs)")
    g_opt.add_argument("--lr_schedule",   choices=["constant", "cosine", "plateau"], default="plateau",
                       help="LR schedule after warm-up: 'plateau' = ReduceLROnPlateau on val junction "
                            "accuracy (patience 5, factor 0.5), 'cosine' = cosine decay to 0 at --epochs, "
                            "'constant' = --lr throughout")
    g_opt.add_argument("--warmup_epochs", type=int,   default=0,    help="Linear LR warm-up epochs (lr * epoch / warmup_epochs)")
    g_opt.add_argument("--seed",        type=int,   default=42,   help="Random seed for training, train/val split and A/B branch position sampling")
    g_opt.add_argument("--device",        type=str,   default=None,               help="cuda, mps or cpu; detected when not given")
    g_opt.add_argument("--num_workers",   type=int,   default=0,                  help="DataLoader worker processes")
    g_opt.add_argument("--wandb",         action="store_true",                    help="Enable Weights & Biases logging")
    g_opt.add_argument("--wandb_project", type=str,   default="dna-assembler-ml", help="W&B project name")
    g_opt.add_argument("--run_name",      type=str,   default=None,               help="Run name: checkpoint mv1_siamese_cnn_<run_name>_best.pt and <run_name>_metrics.json")

    p_export = sub.add_parser(
        "export",
        help="Export a checkpoint to ONNX as a single-branch scorer",
        formatter_class=_HelpFormatter,
    )
    p_export.add_argument("--model_path",   required=True,         help="Checkpoint (.pt), e.g. mv1_siamese_cnn_<run_name>_best.pt")
    p_export.add_argument("--output_onnx",  default="model.onnx",  help="Output path for the .onnx file")
    p_export.add_argument("--context_len",  type=int, default=None, help="Context window length (nt). Default: the training value stored in the checkpoint "
                        "(100 with a warning when it stores none); an explicit value must match it")
    p_export.add_argument("--branch_len",   type=int, default=None, help="Branch window length (nt). Default: the training value stored in the checkpoint "
                        "(100 with a warning when it stores none); an explicit value must match it")
    # Fallback architecture args - used only for keys missing from model_hparams
    p_export.add_argument("--embed_dim",    type=int, default=64,  help="CNN embedding size when the checkpoint stores none")
    p_export.add_argument("--hidden_dim",   type=int, default=64,  help="MLP hidden size when the checkpoint stores none")
    p_export.add_argument("--cov_feat_dim", type=int, default=6,   help="Coverage feature width when the checkpoint stores none")

    p_eval = sub.add_parser(
        "evaluate",
        help="Evaluate a checkpoint on a CSV file or directory",
        formatter_class=_HelpFormatter,
    )
    p_eval.add_argument("--model_path",     required=True, help="Checkpoint (.pt)")
    p_eval.add_argument("--test_csv",       required=True, help="Evaluation CSV file or directory of CSVs")
    p_eval.add_argument("--output_json",    default=None,  help="Write metrics to this JSON file")
    p_eval.add_argument("--output_predictions", default=None,
                        help="Write per-junction predictions to this CSV. Default: "
                             "<output_json without .json>_predictions.csv when --output_json is set")
    # default=None marks "not given"; evaluate.py resolves it (see its docstring).
    p_eval.add_argument("--context_len",    type=int, default=None, help="Context window length (nt). Default: the training value stored in the "
                        "checkpoint (100 with a warning when it stores none); an explicit value must match it. "
                        "Not allowed for a --joint checkpoint")
    p_eval.add_argument("--branch_len",     type=int, default=None, help="Branch window length (nt). Default: the training value stored in the "
                        "checkpoint (100 with a warning when it stores none); an explicit value must match it. "
                        "Not allowed for a --joint checkpoint")
    p_eval.add_argument("--min_context_len",type=int, default=10,  help="Discard junctions with shorter context")
    p_eval.add_argument("--min_branch_len", type=int, default=5,   help="Discard junctions with shorter branches")
    p_eval.add_argument("--batch_size",     type=int, default=64,  help="Evaluation batch size")
    p_eval.add_argument("--num_workers",    type=int, default=0,   help="DataLoader worker processes")
    p_eval.add_argument("--device",         type=str, default=None,help="cuda, mps or cpu; detected when not given")

    return parser


def main() -> None:
    """Parse ``sys.argv`` and run the chosen sub-command."""
    args = build_parser().parse_args()

    if args.command == "train":
        train_model(args)
    elif args.command == "export":
        export_to_onnx(args)
    elif args.command == "evaluate":
        evaluate_model(args)


if __name__ == "__main__":
    main()
