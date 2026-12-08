"""ONNX export of a trained junction model as a single-branch scorer (REQ051).

The exported graph scores one (context, branch) pair: ``score =
model(context, branch, branch, cov_feat)[0]``. Outside ``cov_mode="pair"``
(refused here) the score of path A does not depend on branch B, so this is
the per-branch score of :func:`training.predictions.score_branches`
(REQ042), and an assembler can score all branches of a junction in one
batch and take the argmax.

The length axes are fixed to the windows from
:func:`training.evaluate.window_lengths`; only the batch axis is dynamic.
Global average pooling also averages the zero padding, so a caller must
always pass exactly these lengths: the last ``context_len`` context bases
left-aligned and zero-padded on the right, and the first ``branch_len``
branch bases zero-padded on the right. This is the encoding of
``src/pipeline/model_resolver.rs``; a ``--joint`` model, whose context is
right-aligned, is refused.

Inputs: ``context`` ``(B, 4, context_len)``, ``branch`` ``(B, 4, branch_len)``
and, only when the model uses coverage, ``cov_feat`` ``(B, cov_feat_dim)``.
Output: ``score`` ``(B,)``. Opset: :data:`OPSET_VERSION`.

The export writes only the ``.onnx`` file. After it,
:func:`strip_debug_metadata` removes the exporter's debug metadata (stack
traces with local paths, module names), so the same checkpoint and package
versions give the same file on any machine. Checksums and reference scores
come from :mod:`training.golden`.

Called from ``main.py`` via :func:`export_to_onnx`. Needs the optional
``export`` dependency group (``uv sync --group export``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn

from models.mv1 import Mv1JunctionModel
from training.evaluate import window_lengths

logger = logging.getLogger(__name__)

OPSET_VERSION = 18
"""ONNX opset of the exported graph."""

JOINT_NOT_SUPPORTED = (
    "model --joint nie jest obslugiwany przez asembler: "
    "kodowanie kontekstu w Rust jest tylko lewostronne"
)
"""Error for a ``--joint`` model, whose context is right-aligned."""


class BranchScorer(nn.Module):
    """Wrap a junction model so it scores one branch per row.

    Attributes:
        model: The wrapped model, in eval mode.
        cov_feat_dim: Width of the coverage input; 0 without coverage.
        uses_cov: Whether ``forward`` takes a ``cov_feat`` input.
    """

    def __init__(self, model: Mv1JunctionModel) -> None:
        """Wrap ``model``.

        Args:
            model: A trained MV1 model.

        Raises:
            ValueError: If the model uses ``cov_mode="pair"``, whose score
                depends on the competing branch.
        """
        super().__init__()
        hparams = model.hparams()
        if hparams["cov_mode"] == "pair" and hparams["cov_feat_dim"] > 0:
            raise ValueError(
                "cov_mode='pair' scores depend on the other branch; cannot export a single-branch scorer"
            )
        self.model = model.eval()
        self.cov_feat_dim = hparams["cov_feat_dim"]
        self.uses_cov = self.cov_feat_dim > 0

    def forward(
        self,
        context: torch.Tensor,
        branch: torch.Tensor,
        cov_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score each (context, branch) row.

        Args:
            context: One-hot context ``(B, 4, context_len)``.
            branch: One-hot branch ``(B, 4, branch_len)``.
            cov_feat: Coverage features ``(B, cov_feat_dim)``; ``None`` for a
                model without coverage.

        Returns:
            Raw scores ``(B,)``; higher means more likely the true branch.
        """
        if cov_feat is None:
            cov_feat = context.new_zeros(context.shape[0], self.cov_feat_dim)
        score, _ = self.model(context, branch, branch, cov_feat)
        return score


def load_model(
    model_path: Path, fallback: Any = None
) -> tuple[Mv1JunctionModel, dict, tuple[int, int]]:
    """Load a checkpoint into an eval-mode model and resolve its windows.

    Architecture hyperparameters come from ``model_hparams``; keys absent
    from it fall back to ``fallback.embed_dim``,
    ``fallback.hidden_dim`` and ``fallback.cov_feat_dim`` when given, else
    to the constructor defaults. Window lengths come from
    :func:`training.evaluate.window_lengths`.

    Args:
        model_path: Path to the ``.pt`` checkpoint.
        fallback: Optional namespace with fallback architecture values and
            optional ``context_len`` / ``branch_len`` (``None`` = take them
            from the checkpoint).

    Returns:
        ``(model, checkpoint, (context_len, branch_len))``.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
        ValueError: From :func:`training.evaluate.window_lengths`, when an
            explicit window differs from the training value.
    """
    if not model_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    hparams = dict(checkpoint.get("model_hparams", {}))
    for key, attr in (
        ("context_embed_dim", "embed_dim"),
        ("branch_embed_dim", "embed_dim"),
        ("hidden_dim", "hidden_dim"),
        ("cov_feat_dim", "cov_feat_dim"),
    ):
        if key not in hparams and getattr(fallback, attr, None) is not None:
            hparams[key] = getattr(fallback, attr)
    model = Mv1JunctionModel.from_hparams(hparams)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint, window_lengths(fallback, checkpoint)


def export_scorer(
    model: Mv1JunctionModel, context_len: int, branch_len: int, out_path: Path
) -> None:
    """Export ``model`` as a single-branch scorer with fixed length axes.

    Args:
        model: Eval-mode model.
        context_len: Context window (axis 2 of ``context``).
        branch_len: Branch window (axis 2 of ``branch``).
        out_path: Destination ``.onnx`` file; parent directories are created.

    Raises:
        ValueError: For a ``--joint`` model (:data:`JOINT_NOT_SUPPORTED`)
            or a ``cov_mode="pair"`` model (:class:`BranchScorer`); in both
            cases before anything is written.
    """
    if model.hparams()["joint"]:
        raise ValueError(JOINT_NOT_SUPPORTED)
    scorer = BranchScorer(model).eval()
    batch = torch.export.Dim("batch", min=1)
    # Batch 2 so the exporter does not specialise the batch axis to 1.
    inputs: tuple[torch.Tensor, ...] = (
        torch.zeros(2, 4, context_len),
        torch.zeros(2, 4, branch_len),
    )
    names = ["context", "branch"]
    if scorer.uses_cov:
        inputs += (torch.zeros(2, scorer.cov_feat_dim),)
        names.append("cov_feat")
    dynamic_shapes = tuple({0: batch} for _ in inputs)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Exporting to ONNX: %s (context_len=%d, branch_len=%d)",
        out_path,
        context_len,
        branch_len,
    )
    with torch.no_grad():
        torch.onnx.export(
            scorer,
            inputs,
            str(out_path),
            input_names=names,
            output_names=["score"],
            dynamic_shapes=dynamic_shapes,
            opset_version=OPSET_VERSION,
            dynamo=True,
            external_data=False,
        )
    strip_debug_metadata(out_path)


def strip_debug_metadata(path: Path) -> None:
    """Remove debug metadata from the ONNX file at ``path`` in place.

    Clears ``metadata_props`` and ``doc_string`` of the graph, its nodes,
    inputs, outputs, value infos and initializers (``pkg.torch.onnx.*``
    stack traces, FX node names, name scopes), of subgraphs and of the
    model's functions and their nodes. The graph, the weights and the
    model-level metadata stay.

    Args:
        path: ONNX file to rewrite.
    """
    import onnx

    def strip_graph(graph: onnx.GraphProto) -> None:
        del graph.metadata_props[:]
        graph.doc_string = ""
        for proto in (
            *graph.input,
            *graph.output,
            *graph.value_info,
            *graph.initializer,
        ):
            del proto.metadata_props[:]
            proto.doc_string = ""
        for node in graph.node:
            del node.metadata_props[:]
            node.doc_string = ""
            for attr in node.attribute:
                if attr.HasField("g"):
                    strip_graph(attr.g)
                for sub in attr.graphs:
                    strip_graph(sub)

    model = onnx.load(str(path))
    strip_graph(model.graph)
    for func in model.functions:
        del func.metadata_props[:]
        func.doc_string = ""
        for node in func.node:
            del node.metadata_props[:]
            node.doc_string = ""
    onnx.save(model, str(path))


def export_to_onnx(args: Any) -> None:
    """Export the checkpoint at ``args.model_path`` to ``args.output_onnx``.

    Args:
        args: Namespace with ``model_path``, ``output_onnx``, optional
            ``context_len`` / ``branch_len`` (``None`` = training values from
            the checkpoint) and fallback ``embed_dim``, ``hidden_dim``,
            ``cov_feat_dim``.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
        ValueError: See :func:`load_model` and :func:`export_scorer`.
    """
    model, checkpoint, (context_len, branch_len) = load_model(
        Path(args.model_path), args
    )
    logger.info(
        "Checkpoint: epoch=%s val_junction_accuracy=%.4f hparams=%s",
        checkpoint.get("epoch", "?"),
        checkpoint.get("val_junction_accuracy", float("nan")),
        model.hparams(),
    )
    export_scorer(model, context_len, branch_len, Path(args.output_onnx))
    logger.info("Export complete -> %s", args.output_onnx)
