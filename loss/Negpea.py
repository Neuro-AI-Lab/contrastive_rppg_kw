import torch
import torch.nn as nn

class NegPeaLoss(nn.Module):
    def __init__(self, eps=1e-8):
        super(NegPeaLoss, self).__init__()
        self.eps = eps

    def forward(self, pred, target):
        """
        pred: (B, T) - predicted rPPG or BVP
        target: (B, T) - ground truth BVP

        Returns:
            scalar: negative Pearson correlation loss
        """
        pred = pred - pred.mean(dim=1, keepdim=True)
        target = target - target.mean(dim=1, keepdim=True)

        numerator = (pred * target).sum(dim=1)
        denominator = (
            torch.sqrt((pred ** 2).sum(dim=1) + self.eps) *
            torch.sqrt((target ** 2).sum(dim=1) + self.eps)
        )

        corr = numerator / denominator  # (B,)
        loss = 1-corr.mean()
        return loss
