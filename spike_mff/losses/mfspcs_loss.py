"""
MFSPCS-Net 损失函数 (对应论文第 3 章 3.4.2 节, 式 3-19 ~ 3-24)

公式:
    L_loss = lambda * L_L1 + (1 - lambda) * L_gra
    L_L1   = || I_gt - Net(S_T) ||_1
    L_gra  = sqrt( sum_{i,j} (Delta_Gx(i,j)^2 + Delta_Gy(i,j)^2) )
    Delta_Gx = G_x^{fused} - G_x^{gt},  Delta_Gy = G_y^{fused} - G_y^{gt}
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientLoss(nn.Module):
    """
    水平与垂直梯度差异损失 L_gra (式 3-22 ~ 3-24)。
    支持 Sobel 梯度算子或一阶有限差分算子。
    """

    def __init__(
        self,
        operator: str = "sobel",
        eps: float = 1e-8,
        normalize_spatial: bool = True,
    ) -> None:
        super().__init__()
        self.operator = operator.lower()
        self.eps = eps
        self.normalize_spatial = normalize_spatial

        if self.operator == "sobel":
            kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 4.0
            ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32) / 4.0
            self.register_buffer("kernel_x", kx.view(1, 1, 3, 3))
            self.register_buffer("kernel_y", ky.view(1, 1, 3, 3))
        elif self.operator == "diff":
            self.register_buffer("kernel_x", None)
            self.register_buffer("kernel_y", None)
        else:
            raise ValueError(f"不支持的梯度算子类型: {operator}")

    def _compute_gradients(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.operator == "sobel":
            gx = F.conv2d(img, self.kernel_x, padding=1)
            gy = F.conv2d(img, self.kernel_y, padding=1)
            return gx, gy
        # 一阶差分
        gx = img[:, :, :, 1:] - img[:, :, :, :-1]
        gy = img[:, :, 1:, :] - img[:, :, :-1, :]
        # 裁齐公共空间尺寸 (H-1, W-1)
        return gx[:, :, :-1, :], gy[:, :, :, :-1]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        gx_p, gy_p = self._compute_gradients(pred)
        gx_t, gy_t = self._compute_gradients(target)
        dgx = gx_p - gx_t
        dgy = gy_p - gy_t
        sq_err = dgx * dgx + dgy * dgy

        if self.normalize_spatial:
            # 分辨率无关的均方根梯度损失，保证与 L1 均值损失量纲一致
            return torch.sqrt(sq_err.mean(dim=(1, 2, 3)) + self.eps).mean()
        # 字面式 (3-22): 空间求和后开方再对 batch 求均值
        return torch.sqrt(sq_err.sum(dim=(1, 2, 3)) + self.eps).mean()


class MFSPCSLoss(nn.Module):
    """MFSPCS-Net 联合重建与梯度保持损失函数 (式 3-19)。"""

    def __init__(
        self,
        lambda_l1: float = 0.7,
        grad_operator: str = "sobel",
        normalize_spatial: bool = True,
    ) -> None:
        super().__init__()
        if not (0.0 <= lambda_l1 <= 1.0):
            raise ValueError("lambda_l1 必须位于 [0, 1] 区间内")
        self.lambda_l1 = float(lambda_l1)
        self.l1_loss = nn.L1Loss()
        self.grad_loss = GradientLoss(operator=grad_operator, normalize_spatial=normalize_spatial)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        l_l1 = self.l1_loss(pred, target)
        l_gra = self.grad_loss(pred, target)
        total = self.lambda_l1 * l_l1 + (1.0 - self.lambda_l1) * l_gra
        details = {
            "total": float(total.detach().item()),
            "l1": float(l_l1.detach().item()),
            "grad": float(l_gra.detach().item()),
        }
        return total, details
