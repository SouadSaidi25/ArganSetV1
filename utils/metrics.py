"""Batch IoU (training monitor) and a stateful accuracy / F1 / recall / precision tracker."""

from __future__ import annotations

from typing import Dict

import torch
import torchmetrics as tm


def iou_score(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1.0,
) -> torch.Tensor:
    """Compute Intersection-over-Union for binary segmentation logits.

    Args:
        preds: Raw model logits, shape ``(B, 1, H, W)``.
        targets: Ground-truth binary masks, same shape as ``preds``.
        threshold: Probability threshold used to binarize predictions.
        smooth: Smoothing constant to avoid division by zero.

    Returns:
        Scalar IoU tensor.
    """
    preds = torch.sigmoid(preds)
    preds = (preds > threshold).float()

    intersection = torch.sum(preds * targets)
    union = torch.sum(preds) + torch.sum(targets) - intersection

    return (intersection + smooth) / (union + smooth)


class SegmentationMetrics:
    """Stateful accuracy / F1 / recall / precision tracker for one phase.

    Wraps four binary ``torchmetrics`` metrics so callers don't need to
    manage global state. Call :meth:`update` once per batch, then
    :meth:`compute` (and :meth:`reset`) once per epoch.
    """

    def __init__(self, device: str = "cpu") -> None:
        self.accuracy = tm.Accuracy(task="binary").to(device)
        self.f1 = tm.F1Score(task="binary").to(device)
        self.recall = tm.Recall(task="binary").to(device)
        self.precision = tm.Precision(task="binary").to(device)

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """Accumulate statistics for one batch of logits/targets."""
        self.accuracy(preds, targets)
        self.f1(preds, targets)
        self.recall(preds, targets)
        self.precision(preds, targets)

    def compute(self) -> Dict[str, torch.Tensor]:
        """Compute accumulated metrics for the current epoch."""
        return {
            "accuracy": self.accuracy.compute().detach().cpu().numpy(),
            "f1": self.f1.compute().detach().cpu().numpy(),
            "recall": self.recall.compute().detach().cpu().numpy(),
            "precision": self.precision.compute().detach().cpu().numpy(),
        }

    def reset(self) -> None:
        """Reset all metric states (call at the start of each epoch)."""
        self.accuracy.reset()
        self.f1.reset()
        self.recall.reset()
        self.precision.reset()
