"""Siamese CNN model (MV1) for de Bruijn junction resolution.

Inherits from :class:`~models.base.BaseJunctionModel`. Two separate 1-D CNN
encoders with their own weights embed the sequences into fixed-size vectors:
``context_encoder`` for the context and ``branch_encoder`` for the branches
(the same ``branch_encoder`` encodes branch A and branch B). One MLP scorer,
also used for both branches, scores each (context, branch) pair.

Variants (all off by default; with the defaults the model is bit for bit
MV1 without variants, REQ041):

- ``cov_mode="pair"``: branch-matched coverage features in the scorer input.
- ``cov_mode="logit"``: a learned ``w * log1p(cov_own)`` term added to the
  scorer output.
- ``joint=True``: one encoder (``joint_encoder``) over the concatenated
  [context || branch] window with a segment (marker) channel, used for both
  paths, instead of the separate context and branch encoders.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.base import BaseJunctionModel

COV_MODES = ("legacy", "pair", "logit")
"""Allowed values of ``cov_mode``."""

LEGACY_COV_DIM = 6
"""Width of the row-level coverage vector (``data.dataset.coverage_features``)."""

BRANCH_COV_DIM = 4
"""Width of the raw per-pair coverage vector used by ``pair`` and ``logit``:
``[cov_a, cov_b, total_reads, cov_ratio_max]`` (``data.dataset.branch_cov_features``)."""

PAIR_FEAT_DIM = 5
"""Width of the coverage features one path gets in ``pair`` mode."""

JOINT_WINDOW = 8
"""Half-width of the window around the junction pooled by the joint encoder."""


def pair_cov_features(cov_feat: torch.Tensor, own: int, other: int) -> torch.Tensor:
    """Build the ``pair`` coverage features of one path.

    The features are ``[log1p(cov_own)/10, log1p(cov_other)/10,
    cov_own/(cov_own+cov_other), log1p(total_reads)/10, cov_ratio_max]``.
    The share is 0.5 when both coverages are 0.

    Args:
        cov_feat: Raw coverage tensor of shape ``(B, BRANCH_COV_DIM)``
            (``[cov_a, cov_b, total_reads, cov_ratio_max]``).
        own: Column of the path's own branch coverage (0 for A, 1 for B).
        other: Column of the competing branch coverage.

    Returns:
        Float tensor of shape ``(B, PAIR_FEAT_DIM)``.
    """
    c_own = cov_feat[:, own]
    c_other = cov_feat[:, other]
    denom = c_own + c_other
    share = torch.where(
        denom > 0, c_own / torch.where(denom > 0, denom, torch.ones_like(denom)),
        torch.full_like(denom, 0.5),
    )
    return torch.stack([
        torch.log1p(c_own) / 10.0,
        torch.log1p(c_other) / 10.0,
        share,
        torch.log1p(cov_feat[:, 2]) / 10.0,
        cov_feat[:, 3],
    ], dim=1)


def encoder_channels(n_blocks: int, width_mult: float, embed_dim: int) -> list[int]:
    """Return the output channel count of every convolutional block.

    The base widths are 32 for the first block and 64 for every following
    hidden block; ``width_mult`` scales them. The last block always outputs
    ``embed_dim`` channels, so ``width_mult`` does not change the embedding
    size. With the defaults (``n_blocks=3``, ``width_mult=1.0``) this gives
    ``[32, 64, embed_dim]``.

    Args:
        n_blocks: Number of convolutional blocks (>= 1).
        width_mult: Multiplier for the hidden block widths (> 0).
        embed_dim: Output channels of the last block.

    Returns:
        List of ``n_blocks`` channel counts.

    Raises:
        ValueError: If ``n_blocks < 1`` or ``width_mult <= 0``.
    """
    if n_blocks < 1:
        raise ValueError(f"n_blocks must be >= 1, got {n_blocks}")
    if width_mult <= 0:
        raise ValueError(f"width_mult must be > 0, got {width_mult}")
    hidden = [max(1, round(base * width_mult)) for base in [32] + [64] * (n_blocks - 2)]
    return hidden[: n_blocks - 1] + [embed_dim]


def conv_stack(
    in_ch: int, n_blocks: int, width_mult: float, embed_dim: int, residual: bool
) -> nn.Sequential:
    """Build the convolutional blocks used by both encoder classes.

    Each call returns new layers; encoders built from it do not share weights.

    The first block uses kernel size 5, the others kernel size 3. Each block
    is Conv -> ReLU -> BatchNorm, optionally wrapped in a skip connection.
    Padding keeps the sequence length unchanged.

    Args:
        in_ch: Input channels (4 for one-hot DNA, 5 for the joint input).
        n_blocks: Number of convolutional blocks.
        width_mult: Multiplier for the hidden widths (see :func:`encoder_channels`).
        embed_dim: Output channels of the last block.
        residual: Use :class:`ResidualConvBlock` for every block.

    Returns:
        The blocks as one ``nn.Sequential``.
    """
    channels = encoder_channels(n_blocks, width_mult, embed_dim)
    in_channels = [in_ch] + channels[:-1]
    kernels = [5] + [3] * (n_blocks - 1)

    if residual:
        return nn.Sequential(*[
            ResidualConvBlock(c_in, c_out, k)
            for c_in, c_out, k in zip(in_channels, channels, kernels)
        ])
    layers: list[nn.Module] = []
    for c_in, c_out, k in zip(in_channels, channels, kernels):
        layers += [
            nn.Conv1d(in_channels=c_in, out_channels=c_out, kernel_size=k, padding=k // 2),
            nn.ReLU(),
            nn.BatchNorm1d(c_out),
        ]
    return nn.Sequential(*layers)


class ResidualConvBlock(nn.Module):
    """Conv -> ReLU -> BatchNorm block with a skip connection.

    The skip is the identity when the channel count is unchanged and a 1x1
    convolution otherwise.
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int):
        """Initialise the block.

        Args:
            in_ch: Input channels.
            out_ch: Output channels.
            kernel_size: Odd kernel size; padding keeps the length unchanged.
        """
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.ReLU(),
            nn.BatchNorm1d(out_ch),
        )
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv1d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``body(x) + skip(x)``.

        Args:
            x: Float tensor of shape ``(B, in_ch, length)``.

        Returns:
            Float tensor of shape ``(B, out_ch, length)``.
        """
        return self.body(x) + self.skip(x)


class DNASequenceEncoder(nn.Module):
    """Lightweight 1-D CNN that maps a one-hot DNA sequence to a dense embedding.

    MV1 builds two instances with separate weights: ``context_encoder`` for
    the context and ``branch_encoder``, which encodes both branch candidates
    (A and B) with the same weights.
    """

    def __init__(
        self,
        embed_dim:  int = 64,
        dropout:    float = 0.3,
        width_mult: float = 1.0,
        n_blocks:   int = 3,
        residual:   bool = False,
    ):
        """Initialise the convolutional encoder.

        The first block uses kernel size 5, the others kernel size 3. Each
        block is Conv -> ReLU -> BatchNorm. With the default arguments the
        module tree, parameter names and initialisation order are identical
        to the three-block encoder without these arguments, so checkpoints
        saved without them load and a seeded model gets the same weights.

        Args:
            embed_dim: Number of output channels (embedding dimension).
            dropout: Dropout probability applied after global average pooling.
            width_mult: Multiplier for the hidden block widths (see
                :func:`encoder_channels`).
            n_blocks: Number of convolutional blocks.
            residual: Wrap every block in a skip connection
                (:class:`ResidualConvBlock`).
        """
        super().__init__()
        self.conv_block = conv_stack(4, n_blocks, width_mult, embed_dim, residual)
        self.pool_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of one-hot sequences into embedding vectors.

        Args:
            x: Float tensor of shape ``(B, 4, length)``.

        Returns:
            Float tensor of shape ``(B, embed_dim)``.  Global average pooling
            over the length dimension makes the encoder length-agnostic,
            so sequences of any length are accepted at inference time.
        """
        x = self.conv_block(x)
        x = torch.mean(x, dim=2)
        return self.pool_drop(x)


class JointPathEncoder(nn.Module):
    """CNN over one path: the context window followed by the branch window.

    The input has 5 channels (one-hot A, C, G, T plus a segment channel that
    is 0 on context positions and 1 on branch positions) and the junction
    (first branch base) sits at the fixed index ``junction_idx``. The
    embedding concatenates global average pooling, global max pooling and the
    mean of the feature map over ``[junction_idx - JOINT_WINDOW,
    junction_idx + JOINT_WINDOW)``, so it has ``3 * embed_dim`` values.
    """

    def __init__(
        self,
        embed_dim:  int = 64,
        dropout:    float = 0.3,
        width_mult: float = 1.0,
        n_blocks:   int = 3,
        residual:   bool = False,
    ):
        """Initialise the joint encoder.

        Args:
            embed_dim: Channels of the last convolutional block.
            dropout: Dropout probability applied to the pooled embedding.
            width_mult: Multiplier for the hidden block widths.
            n_blocks: Number of convolutional blocks.
            residual: Wrap every block in a skip connection.
        """
        super().__init__()
        self.conv_block = conv_stack(5, n_blocks, width_mult, embed_dim, residual)
        self.pool_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, junction_idx: int) -> torch.Tensor:
        """Encode a batch of joint inputs.

        Args:
            x: Float tensor of shape ``(B, 5, length)``.
            junction_idx: Index of the first branch base; must satisfy
                ``JOINT_WINDOW <= junction_idx <= length - JOINT_WINDOW``.

        Returns:
            Float tensor of shape ``(B, 3 * embed_dim)``.
        """
        h = self.conv_block(x)
        window = h[:, :, junction_idx - JOINT_WINDOW : junction_idx + JOINT_WINDOW]
        pooled = torch.cat(
            [torch.mean(h, dim=2), torch.amax(h, dim=2), torch.mean(window, dim=2)], dim=1
        )
        return self.pool_drop(pooled)


class Mv1JunctionModel(BaseJunctionModel):
    """MV1 Siamese CNN for junction branch selection.

    Encodes the context with ``context_encoder`` and branches A and B with
    ``branch_encoder`` (two separate CNNs; the branch encoder's weights are
    the same for A and B), concatenates each branch embedding with the
    context embedding and coverage features, and scores both paths through
    one MLP scorer used for A and B, so swapping the branches swaps the scores.

    With ``joint=True`` a single :class:`JointPathEncoder` replaces the
    context and branch encoders: each path is [context || branch] with a
    segment (marker) channel, encoded by the same ``joint_encoder`` for A and
    B, and the scorer sees only that path embedding (plus coverage).
    ``cov_mode`` selects how coverage enters (see ``__init__``).
    """

    def __init__(
        self,
        context_embed_dim: int = 64,
        branch_embed_dim:  int = 64,
        cov_feat_dim:      int = 6,
        hidden_dim:        int = 64,
        dropout:           float = 0.3,
        width_mult:        float = 1.0,
        n_blocks:          int = 3,
        residual:          bool = False,
        scorer_batchnorm:  bool = False,
        cov_mode:          str = "legacy",
        cov_dropout:       float = 0.0,
        joint:             bool = False,
        joint_ctx_len:     int = 64,
        joint_branch_len:  int = 64,
    ):
        """Initialise the MV1 model.

        Args:
            context_embed_dim: Output embedding size of the context CNN encoder
                (unused with ``joint=True``).
            branch_embed_dim: Output embedding size of the branch CNN encoder;
                with ``joint=True`` the channel count of the joint encoder.
            cov_feat_dim: Width of the ``cov_feat`` input. ``0`` disables
                coverage. ``cov_mode="legacy"`` takes the 6 row-level features
                (:data:`LEGACY_COV_DIM`); ``"pair"`` and ``"logit"`` take the
                raw per-pair vector ``[cov_a, cov_b, total_reads,
                cov_ratio_max]`` (:data:`BRANCH_COV_DIM`).
            hidden_dim: Hidden layer width of the scoring MLP.
            dropout: Dropout probability used in CNN encoders and the MLP scorer.
            width_mult: Multiplier for the hidden convolution widths of both
                encoders (the embedding size stays ``*_embed_dim``).
            n_blocks: Number of convolutional blocks per encoder.
            residual: Use residual convolutional blocks in both encoders.
            scorer_batchnorm: Add ``BatchNorm1d`` after each hidden ``Linear``
                of the scorer MLP (Linear -> BatchNorm -> ReLU -> Dropout).
            cov_mode: ``"legacy"`` (the same 6 features appended to both
                paths), ``"pair"`` (path X gets :func:`pair_cov_features`
                with own = X, other = the other branch) or ``"logit"`` (no
                coverage in the scorer input; ``score = scorer(...) + w *
                log1p(cov_own)`` with one learned scalar ``w``, initialised
                to 0).
            cov_dropout: Training-only probability of zeroing the coverage
                input of a whole row (in ``logit`` mode the ``w * ...`` term).
                Ignored without coverage.
            joint: Replace the context and branch encoders with one
                :class:`JointPathEncoder` over [context || branch] plus a
                segment channel, used for both paths.
            joint_ctx_len: Context positions of the joint input; the context
                tensor must have this length (right-aligned).
            joint_branch_len: Branch positions of the joint input; the branch
                tensors must have this length.

        The defaults give MV1 without variants (49 473 parameters with
        ``cov_feat_dim=0``, 49 857 with ``cov_feat_dim=6``), with the same
        parameter names and initialisation order (REQ041).

        Raises:
            ValueError: Unknown ``cov_mode``, a ``cov_feat_dim`` that does not
                match it, ``cov_dropout`` outside ``[0, 1)``, or joint window
                lengths shorter than :data:`JOINT_WINDOW`.
        """
        super().__init__()
        if cov_mode not in COV_MODES:
            raise ValueError(f"cov_mode must be one of {COV_MODES}, got {cov_mode!r}")
        if cov_mode != "legacy" and cov_feat_dim not in (0, BRANCH_COV_DIM):
            raise ValueError(
                f"cov_mode={cov_mode!r} needs cov_feat_dim {BRANCH_COV_DIM} (or 0), got {cov_feat_dim}"
            )
        if not 0.0 <= cov_dropout < 1.0:
            raise ValueError(f"cov_dropout must be in [0, 1), got {cov_dropout}")
        if joint and min(joint_ctx_len, joint_branch_len) < JOINT_WINDOW:
            raise ValueError(
                f"joint_ctx_len and joint_branch_len must be >= {JOINT_WINDOW}, "
                f"got {joint_ctx_len} and {joint_branch_len}"
            )
        self._context_embed_dim = context_embed_dim
        self._branch_embed_dim  = branch_embed_dim
        self._cov_feat_dim      = cov_feat_dim
        self._hidden_dim        = hidden_dim
        self._dropout           = dropout
        self._width_mult        = width_mult
        self._n_blocks          = n_blocks
        self._residual          = residual
        self._scorer_batchnorm  = scorer_batchnorm
        self._cov_mode          = cov_mode
        self._cov_dropout       = cov_dropout
        self._joint             = joint
        self._joint_ctx_len     = joint_ctx_len
        self._joint_branch_len  = joint_branch_len

        encoder_kwargs = {"dropout": dropout, "width_mult": width_mult,
                          "n_blocks": n_blocks, "residual": residual}
        if joint:
            self.joint_encoder = JointPathEncoder(embed_dim=branch_embed_dim, **encoder_kwargs)
            path_dim = 3 * branch_embed_dim
        else:
            self.context_encoder = DNASequenceEncoder(embed_dim=context_embed_dim, **encoder_kwargs)
            self.branch_encoder  = DNASequenceEncoder(embed_dim=branch_embed_dim,  **encoder_kwargs)
            path_dim = context_embed_dim + branch_embed_dim

        # One scorer for both branches keeps the model symmetric in A and B:
        # branch_a and branch_b go through the same weights.
        mlp_in_dim = path_dim + self._scorer_cov_dim()

        scorer_layers: list[nn.Module] = []
        for d_in, d_out in [(mlp_in_dim, hidden_dim), (hidden_dim, hidden_dim // 2)]:
            scorer_layers.append(nn.Linear(d_in, d_out))
            if scorer_batchnorm:
                scorer_layers.append(nn.BatchNorm1d(d_out))
            scorer_layers += [nn.ReLU(), nn.Dropout(dropout)]
        scorer_layers.append(nn.Linear(hidden_dim // 2, 1))
        self.scorer = nn.Sequential(*scorer_layers)

        if self._uses_cov() and cov_mode == "logit":
            self.cov_weight = nn.Parameter(torch.zeros(1))

    def _uses_cov(self) -> bool:
        """Return whether the model takes coverage input."""
        return self._cov_feat_dim > 0

    def _scorer_cov_dim(self) -> int:
        """Return how many coverage values the scorer input gets per path."""
        if not self._uses_cov() or self._cov_mode == "logit":
            return 0
        if self._cov_mode == "pair":
            return PAIR_FEAT_DIM
        return self._cov_feat_dim

    @classmethod
    def from_hparams(cls, hparams: dict) -> "Mv1JunctionModel":
        """Build a model from a checkpoint's ``model_hparams`` dict.

        Keys missing from ``hparams`` (checkpoints saved without them) fall
        back to the constructor defaults, i.e. MV1 without variants or
        tuning options.

        Args:
            hparams: Dict as returned by :meth:`hparams`.

        Returns:
            An untrained model with the stored architecture.
        """
        known = {"context_embed_dim", "branch_embed_dim", "cov_feat_dim", "hidden_dim",
                 "dropout", "width_mult", "n_blocks", "residual", "scorer_batchnorm",
                 "cov_mode", "cov_dropout", "joint", "joint_ctx_len", "joint_branch_len"}
        return cls(**{k: v for k, v in hparams.items() if k in known})

    def model_name(self) -> str:
        """Return the model identifier string."""
        return "mv1_siamese_cnn"

    def hparams(self) -> dict:
        """Return a dict of hyperparameters for logging and checkpoint storage.

        Returns:
            Dictionary with keys ``context_embed_dim``, ``branch_embed_dim``,
            ``cov_feat_dim``, ``hidden_dim``, ``dropout``, ``width_mult``,
            ``n_blocks``, ``residual``, ``scorer_batchnorm``, ``cov_mode``,
            ``cov_dropout``, ``joint``, ``joint_ctx_len`` and
            ``joint_branch_len``.
        """
        return {
            "context_embed_dim": self._context_embed_dim,
            "branch_embed_dim":  self._branch_embed_dim,
            "cov_feat_dim":      self._cov_feat_dim,
            "hidden_dim":        self._hidden_dim,
            "dropout":           self._dropout,
            "width_mult":        self._width_mult,
            "n_blocks":          self._n_blocks,
            "residual":          self._residual,
            "scorer_batchnorm":  self._scorer_batchnorm,
            "cov_mode":          self._cov_mode,
            "cov_dropout":       self._cov_dropout,
            "joint":             self._joint,
            "joint_ctx_len":     self._joint_ctx_len,
            "joint_branch_len":  self._joint_branch_len,
        }

    def joint_input(self, context: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
        """Build the 5-channel joint input of one path.

        Args:
            context: Right-aligned one-hot context of shape
                ``(B, 4, joint_ctx_len)``.
            branch: One-hot branch of shape ``(B, 4, joint_branch_len)``.

        Returns:
            Tensor of shape ``(B, 5, joint_ctx_len + joint_branch_len)``; the
            first branch base is at index ``joint_ctx_len``.

        Raises:
            ValueError: If the input lengths differ from the joint lengths.
        """
        if context.shape[2] != self._joint_ctx_len or branch.shape[2] != self._joint_branch_len:
            raise ValueError(
                f"joint model expects context length {self._joint_ctx_len} and branch length "
                f"{self._joint_branch_len}, got {context.shape[2]} and {branch.shape[2]}"
            )
        seq = torch.cat([context, branch], dim=2)
        segment = torch.cat([
            torch.zeros_like(context[:, :1, :]),
            torch.ones_like(branch[:, :1, :]),
        ], dim=2)
        return torch.cat([seq, segment], dim=1)

    def _cov_keep(self, cov_feat: torch.Tensor) -> torch.Tensor | None:
        """Draw the per-row coverage-dropout mask, or ``None`` when inactive.

        No random numbers are drawn unless the model is training, uses
        coverage and has ``cov_dropout > 0``, so the default model draws the
        same random numbers as a model without coverage dropout.

        Args:
            cov_feat: Coverage input of shape ``(B, cov_feat_dim)``.

        Returns:
            Float tensor of shape ``(B, 1)`` with 0 (dropped) or 1, or ``None``.
        """
        if not (self.training and self._cov_dropout > 0 and self._uses_cov()):
            return None
        keep = torch.rand(cov_feat.shape[0], 1, device=cov_feat.device) >= self._cov_dropout
        return keep.to(cov_feat.dtype)

    def forward(
        self,
        context:  torch.Tensor,
        branch_a: torch.Tensor,
        branch_b: torch.Tensor,
        cov_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute similarity scores for both branch candidates.

        Args:
            context: One-hot context tensor of shape ``(B, 4, context_len)``
                (right-aligned, ``context_len == joint_ctx_len`` with ``joint``).
            branch_a: One-hot branch-A tensor of shape ``(B, 4, branch_len)``.
            branch_b: One-hot branch-B tensor of shape ``(B, 4, branch_len)``.
            cov_feat: Coverage features of shape ``(B, cov_feat_dim)``; in
                ``pair``/``logit`` mode columns 0 and 1 are the coverages of
                branch A and branch B.

        Returns:
            A tuple ``(sim_a, sim_b)`` of shape ``(B,)`` tensors containing
            the raw similarity logits for each branch.
        """
        if self._joint:
            feat_path_a = [self.joint_encoder(self.joint_input(context, branch_a), self._joint_ctx_len)]
            feat_path_b = [self.joint_encoder(self.joint_input(context, branch_b), self._joint_ctx_len)]
        else:
            ctx_emb = self.context_encoder(context)
            a_emb   = self.branch_encoder(branch_a)
            b_emb   = self.branch_encoder(branch_b)
            feat_path_a = [ctx_emb, a_emb]
            feat_path_b = [ctx_emb, b_emb]

        keep = self._cov_keep(cov_feat)
        if self._cov_mode == "legacy":
            cov = cov_feat if keep is None else cov_feat * keep
            feat_path_a.append(cov)
            feat_path_b.append(cov)
        elif self._cov_mode == "pair" and self._uses_cov():
            cov_a = pair_cov_features(cov_feat, own=0, other=1)
            cov_b = pair_cov_features(cov_feat, own=1, other=0)
            if keep is not None:
                cov_a, cov_b = cov_a * keep, cov_b * keep
            feat_path_a.append(cov_a)
            feat_path_b.append(cov_b)

        sim_a = self.scorer(torch.cat(feat_path_a, dim=1)).squeeze(1)
        sim_b = self.scorer(torch.cat(feat_path_b, dim=1)).squeeze(1)

        if self._cov_mode == "logit" and self._uses_cov():
            bonus_a = self.cov_weight * torch.log1p(cov_feat[:, 0])
            bonus_b = self.cov_weight * torch.log1p(cov_feat[:, 1])
            if keep is not None:
                bonus_a, bonus_b = bonus_a * keep[:, 0], bonus_b * keep[:, 0]
            sim_a = sim_a + bonus_a
            sim_b = sim_b + bonus_b

        return sim_a, sim_b
