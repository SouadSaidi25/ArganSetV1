"""Loss functions used in the paper: Dice, Dice + BCE and Dice + Focal."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice loss for binary segmentation (computed from logits)."""

    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        preds = torch.sigmoid(preds)

        num = 2 * torch.sum(preds * targets) + self.smooth
        den = torch.sum(preds + targets) + self.smooth

        return 1 - (num / den)


class DiceBCELoss(nn.Module):
    """Sum of binary cross-entropy (on logits) and soft Dice loss."""

    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()

        # BCE on raw logits is more numerically stable than BCE-after-sigmoid.
        bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="mean")

        inputs_sig = torch.sigmoid(inputs)
        inputs_flat = inputs_sig.view(-1)
        targets_flat = targets.view(-1)

        intersection = (inputs_flat * targets_flat).sum()
        dice_loss = 1 - (2.0 * intersection + self.smooth) / (
            inputs_flat.sum() + targets_flat.sum() + self.smooth
        )

        return bce + dice_loss


class DiceFocalLoss(nn.Module):
    """Equal-weight combination of soft Dice loss and binary focal loss.

    L = 0.5 * Dice + 0.5 * mean_i[ alpha * (1 - p_t,i)^gamma * BCE_i ] over all pixels,
    with alpha = 0.25 (a constant weight) and gamma = 2, as in the paper.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, smooth: float = 1e-6) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smooth = smooth

    def dice_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)
        pred = pred.view(-1)
        target = target.view(-1).float()
        intersection = (pred * target).sum()
        return 1 - (2 * intersection + self.smooth) / (
            pred.sum() + target.sum() + self.smooth
        )

    def focal_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.float()
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        pt = torch.exp(-bce)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.float()
        return 0.5 * self.dice_loss(pred, target) + 0.5 * self.focal_loss(pred, target)


_LOSSES = {
    "dice": DiceLoss,
    "dice_bce": DiceBCELoss,
    "dice_focal": DiceFocalLoss,
}


def get_loss(name: str, **kwargs) -> nn.Module:
    """Instantiate a loss function by name.

    Args:
        name: One of ``"dice"``, ``"dice_bce"``, ``"dice_focal"``.
        **kwargs: Forwarded to the loss constructor (e.g. ``alpha``,
            ``gamma`` for ``"dice_focal"``).

    Returns:
        An instantiated ``nn.Module`` loss.

    Raises:
        ValueError: If ``name`` is not a recognized loss.
    """
    key = name.lower()
    if key not in _LOSSES:
        raise ValueError(f"Unknown loss '{name}'. Available: {sorted(_LOSSES)}")
    return _LOSSES[key](**kwargs)
