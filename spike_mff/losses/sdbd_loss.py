"""
SDBD-Net 联合损失函数 (对应论文第 4 章 4.5.2 节, 式 4-22 ~ 4-26)

公式:
    L_loss = alpha * L_BCE + beta * L_SSIM + lambda * L_IoU
    - L_BCE:  二元交叉熵损失 (像素级监督)
    - L_SSIM: 1 - SSIM(I_o, I_g) (局部区域结构相似性监督)
    - L_IoU:  1 - sum(O * G) / sum(O + G - O * G) (前景/背景区域交并比监督)
"""

from typing import Dict, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _create_gaussian_window(window_size: int, sigma: float = 1.5, channel: int = 1) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    window_2d = torch.outer(g, g)
    return window_2d.view(1, 1, window_size, window_size).repeat(channel, 1, 1, 1)


class SSIMLoss(nn.Module):
    """可微结构相似性损失 L_SSIM = 1 - SSIM(I_o, I_g) (式 4-24 ~ 4-25)。"""

    def __init__(self, window_size: int = 11, sigma: float = 1.5, c1: float = 0.01 ** 2, c2: float = 0.03 ** 2) -> None:
        super().__init__()
        self.window_size = window_size
        self.padding = window_size // 2
        self.c1 = c1
        self.c2 = c2
        self.register_buffer("window", _create_gaussian_window(window_size, sigma=sigma, channel=1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        w = self.window.to(device=pred.device, dtype=pred.dtype)
        mu1 = F.conv2d(pred, w, padding=self.padding)
        mu2 = F.conv2d(target, w, padding=self.padding)

        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = torch.clamp(F.conv2d(pred * pred, w, padding=self.padding) - mu1_sq, min=0.0)
        sigma2_sq = torch.clamp(F.conv2d(target * target, w, padding=self.padding) - mu2_sq, min=0.0)
        sigma12 = F.conv2d(pred * target, w, padding=self.padding) - mu1_mu2

        num = (2.0 * mu1_mu2 + self.c1) * (2.0 * sigma12 + self.c2)
        den = (mu1_sq + mu2_sq + self.c1) * (sigma1_sq + sigma2_sq + self.c2)
        ssim_map = num / (den + 1e-12)
        return 1.0 - ssim_map.mean()


class IoULoss(nn.Module):
    """可微交并比损失 L_IoU (式 4-26)。"""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        inter = (pred * target).sum(dim=(1, 2, 3))
        union = (pred + target - pred * target).sum(dim=(1, 2, 3))
        iou = (inter + self.eps) / (union + self.eps)
        return (1.0 - iou).mean()


class SDBDLoss(nn.Module):
    """SDBD-Net 三重混合损失函数: BCE + SSIM + IoU (式 4-22)。"""

    def __init__(
        self,
        alpha_bce: float = 1.0,
        beta_ssim: float = 1.0,
        lambda_iou: float = 1.0,
    ) -> None:
        super().__init__()
        self.alpha_bce = float(alpha_bce)
        self.beta_ssim = float(beta_ssim)
        self.lambda_iou = float(lambda_iou)

        self.bce = nn.BCELoss()
        self.ssim = SSIMLoss(window_size=11)
        self.iou = IoULoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        pred_clamped = torch.clamp(pred, 1e-6, 1.0 - 1e-6)
        l_bce = self.bce(pred_clamped, target)
        l_ssim = self.ssim(pred_clamped, target)
        l_iou = self.iou(pred_clamped, target)

        total = self.alpha_bce * l_bce + self.beta_ssim * l_ssim + self.lambda_iou * l_iou
        details = {
            "total": float(total.detach().item()),
            "bce": float(l_bce.detach().item()),
            "ssim": float(l_ssim.detach().item()),
            "iou": float(l_iou.detach().item()),
        }
        return total, details
