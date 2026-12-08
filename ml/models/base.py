"""Interface of a junction model, used by ``training.trainer`` and ``training.predictions``.

``forward(context, branch_a, branch_b, cov_feat)`` returns ``(sim_a, sim_b)``,
one score per branch; the higher score marks the predicted branch
(0 = branch_a, 1 = branch_b). :class:`models.mv1.Mv1JunctionModel` is the only
implementation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import torch
import torch.nn as nn


class BaseJunctionModel(nn.Module, ABC):
    """Base class of junction models; subclasses implement ``forward`` and ``model_name``."""

    @abstractmethod
    def forward(
        self,
        context:  torch.Tensor,
        branch_a: torch.Tensor,
        branch_b: torch.Tensor,
        cov_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score both branches of each pair.

        Args:
            context: One-hot context of shape ``(B, 4, context_len)``.
            branch_a: One-hot branch A of shape ``(B, 4, branch_len)``.
            branch_b: One-hot branch B of shape ``(B, 4, branch_len)``.
            cov_feat: Coverage input of shape ``(B, cov_feat_dim)``.

        Returns:
            Tuple ``(sim_a, sim_b)`` of raw scores (logits), each of shape
            ``(B,)``.
        """
        ...

    @abstractmethod
    def model_name(self) -> str:
        """Return the identifier used in logs, checkpoint metadata and checkpoint file names."""
        ...

    def count_parameters(self) -> int:
        """Return the number of parameters with ``requires_grad=True``."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save_checkpoint(self, path: Path, extra: dict | None = None) -> None:
        """Save ``model_state``, ``model_name`` and the keys of ``extra`` with ``torch.save``.

        Args:
            path: Destination file; parent directories are created.
            extra: Further keys of the checkpoint dict (e.g. epoch, metrics);
                a key named ``model_state`` or ``model_name`` replaces the
                stored one.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model_state": self.state_dict(),
            "model_name":  self.model_name(),
            **(extra or {}),
        }
        torch.save(checkpoint, path)
