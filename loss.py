import torch
import torch.nn as nn
import torch.nn.functional as F


class SegLoss(nn.Module):
    """
    Dice + BCE loss for balanced binary segmentation.

    Dice Loss:
      Measures overlap between prediction and ground truth.
      Scale-invariant — works equally well on large glands
      and small crypts regardless of their size in the patch.

    BCE Loss:
      Measures pixel-level accuracy independently.
      Keeps the training signal stable, especially in early
      epochs before Dice becomes informative.

    Parameters
    ----------
    smooth : float
        Smoothing factor for Dice to avoid div-by-zero (default 1.0)
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def dice_loss(self, pred: torch.Tensor,
                  target: torch.Tensor) -> torch.Tensor:
        p = pred.contiguous().view(pred.size(0), -1)
        t = target.contiguous().view(target.size(0), -1)
        intersection = (p * t).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / \
               (p.sum(dim=1) + t.sum(dim=1) + self.smooth)
        return (1.0 - dice).mean()

    def forward(self, pred: torch.Tensor,
                target: torch.Tensor) -> tuple:
        """
        pred   : [B, 1, H, W]  sigmoid probabilities in [0, 1]
        target : [B, 1, H, W]  binary ground truth {0, 1}

        Returns
        -------
        total     : scalar loss
        loss_dict : {'dice': float, 'bce': float}
        """
        l_dice = self.dice_loss(pred, target)
        l_bce  = F.binary_cross_entropy(pred, target, reduction='mean')
        total  = l_dice + l_bce

        return total, {
            'dice': l_dice.item(),
            'bce' : l_bce.item(),
        }