"""Group-disparity-penalised cross-entropy (Q3)."""

from __future__ import annotations

import torch
from torch import nn


def fairness_loss(preds, targets, sensitive_attributes, lambda_fair: float = 0.5):
    """``mean CE + lambda * (max_g CE_g - min_g CE_g)``; also returns per-sample CE."""
    ce_loss = nn.CrossEntropyLoss(reduction="none")(preds, targets)
    groups = torch.unique(sensitive_attributes)
    group_losses = [ce_loss[sensitive_attributes == g].mean() for g in groups]
    disparity = max(group_losses) - min(group_losses) if len(group_losses) > 1 else torch.tensor(0.0)
    return ce_loss.mean() + lambda_fair * disparity, ce_loss
