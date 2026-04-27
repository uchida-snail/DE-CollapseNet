from __future__ import annotations

import torch
import torch.nn.functional as F


def displacement_smoothness_loss(displacement: torch.Tensor) -> torch.Tensor:
    dz = torch.abs(displacement[:, :, 1:] - displacement[:, :, :-1]).mean()
    dy = torch.abs(displacement[:, :, :, 1:] - displacement[:, :, :, :-1]).mean()
    dx = torch.abs(displacement[:, :, :, :, 1:] - displacement[:, :, :, :, :-1]).mean()
    return dz + dy + dx


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    target_1h = F.one_hot(target.long(), num_classes=logits.shape[1]).movedim(-1, 1).float()
    dims = tuple(range(2, logits.ndim))
    inter = torch.sum(probs * target_1h, dim=dims)
    denom = torch.sum(probs + target_1h, dim=dims)
    return 1.0 - torch.mean((2.0 * inter + eps) / (denom + eps))
