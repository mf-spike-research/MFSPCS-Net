"""
深度学习公共基础模块 (供 MFSPCS-Net 与 SDBD-Net 共享)

包含:
- ResBlock: 标准卷积残差块 (支持 ReLU / PReLU 激活)
- ChannelAttention / SpatialAttention / CBAM: 卷积块注意力机制 (Ref [103], 图 3-8)
- SEBlock: Squeeze-and-Excitation 通道注意力 (图 4-9 MSER EdgeEnhancer)
- channel_shuffle: 通道混洗操作 (图 3-7 CAFM Local branch)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    """通道混洗操作 (ShuffleNet / CAFM Local branch, 图 3-7)。"""
    b, c, h, w = x.shape
    if groups <= 1 or c % groups != 0:
        return x
    channels_per_group = c // groups
    x = x.view(b, groups, channels_per_group, h, w)
    x = x.transpose(1, 2).contiguous()
    return x.view(b, c, h, w)


class ResBlock(nn.Module):
    """标准双层 3x3 卷积残差块，支持配置 ReLU 或 PReLU 激活函数。"""

    def __init__(
        self,
        channels: int,
        activation: str = "relu",
        use_bn: bool = False,
    ) -> None:
        super().__init__()
        act_layer = nn.PReLU if activation.lower() == "prelu" else lambda: nn.ReLU(inplace=True)
        layers = [nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=not use_bn)]
        if use_bn:
            layers.append(nn.BatchNorm2d(channels))
        layers.append(act_layer())
        layers.append(nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=not use_bn))
        if use_bn:
            layers.append(nn.BatchNorm2d(channels))
        self.body = nn.Sequential(*layers)
        self.out_act = act_layer()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_act(x + self.body(x))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力模块 (用于 SDBD-Net MSER 的 EdgeEnhancer, 图 4-9)。"""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class ChannelAttention(nn.Module):
    """CBAM 通道注意力子模块 (AvgPool + MaxPool 共享 MLP)。"""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x))
        return x * self.sigmoid(attn)


class SpatialAttention(nn.Module):
    """CBAM / MSER 空间注意力子模块 (通道维 Avg/Max 池化 + 7x7 大核卷积 + Sigmoid)。"""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def get_attention_map(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.get_attention_map(x)


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Ref [103], 用于 LSEF 模块, 图 3-8)。"""

    def __init__(self, channels: int, reduction: int = 8, spatial_kernel: int = 7) -> None:
        super().__init__()
        self.ca = ChannelAttention(channels, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ca(x)
        x = self.sa(x)
        return x


def align_spatial(x: torch.Tensor, target_hw: tuple) -> torch.Tensor:
    """将特征图空间分辨率精确对齐到 target_hw (兼容 250x400 等非 16 整除分辨率)。"""
    if x.shape[-2:] == target_hw:
        return x
    return F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
