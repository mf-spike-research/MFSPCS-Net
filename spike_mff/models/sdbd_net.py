"""
SDBD-Net: 基于时空信息交互的脉冲散焦区域检测网络 (对应论文第 4 章 4.5 节)

网络架构 (图 4-6 ~ 图 4-9):
1. SpikeEmbedding (时空聚合脉冲特征提取, 图 4-6 左):
   将三维脉冲序列 S_g 沿时间轴均匀划分为 3 个子序列 S_{T1}, S_{T2}, S_{T3}，
   使用 4 个残差块组成的轻量级 Local FE 分别提取局部时空特征，同时利用 Global FE
   提取全局特征 FS_g 并拼接嵌入到三个子序列特征中。
2. HF-Encoder (多层次特征编码器, 图 4-6 中):
   4 层特征金字塔，每层为 stride=2 的 3x3 卷积 + PReLU + 残差块 (PReLU)，
   通道数依次为 [32, 64, 128, 256]，空间尺寸依次为 H/2, H/4, H/8, H/16。
3. SIA (时空交互瓶颈模块, 图 4-6 底):
   在 H/16 x W/16 瓶颈层进行三路时间特征的时空交叉交互聚合。
4. EMTSE (增强多尺度时空特征提取模块, 图 4-7 & 图 4-8):
   - SMDF (空间多尺度扩张融合模块): 4 路递增感受野与膨胀率的非对称卷积分支 + 残差连接。
   - 自注意力聚合 (式 4-18): F_out = F_p + Softmax(QK^T / sqrt(d)) V + 1x1 Conv + ReLU。
5. ST-Decoder (时空交互解码器, 图 4-6 右):
   4 级跨尺度跳跃连接 + 反卷积 (ConvTranspose2d) 逐步恢复空间分辨率。
6. MSER (多尺度边缘细化模块, 图 4-9 & 式 4-19 ~ 4-21):
   基于 FS_g 构建多级平均池化与多尺度卷积金字塔 (3x3, 5x5, 7x7)，送入边缘增强模块
   EdgeEnhancer (固定 Sobel 分支 + AvgPool 高频残差分支 + MaxPool 极值对比度分支 +
   深度可分离卷积 + SE 通道注意力)，再经空间注意力 SA 融合后与解码器输出 F_m 拼接，
   经 3 层卷积与 Sigmoid 输出高清晰边缘的聚焦/散焦分割掩码 Mask。
"""

from typing import List, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ResBlock, SEBlock, SpatialAttention, align_spatial


class SpikeEmbedding(nn.Module):
    """
    时空聚合脉冲特征提取模块 (论文 4.5.1 节, 图 4-6 左侧)。
    将长度 T 的输入脉冲流划分为 3 段子序列 S_{T1}, S_{T2}, S_{T3}，
    通过 4 个残差块提取局部特征，并嵌入全局特征 FS_g。
    """

    def __init__(self, spike_length: int = 41, embed_channels: int = 16) -> None:
        super().__init__()
        self.spike_length = spike_length
        self.sub_length = (spike_length + 2) // 3  # T=41 -> 14; T=42 -> 14; T=39 -> 13

        # 局部子序列特征提取器 Local FE: 初始投影 + 4 个残差块 (论文 4.5.1 节)
        self.local_fe = nn.Sequential(
            nn.Conv2d(self.sub_length, embed_channels, kernel_size=3, padding=1, bias=True),
            nn.PReLU(),
            ResBlock(embed_channels, activation="prelu"),
            ResBlock(embed_channels, activation="prelu"),
            ResBlock(embed_channels, activation="prelu"),
            ResBlock(embed_channels, activation="prelu"),
        )

        # 全局序列特征提取器 Global FE: 初始投影 + 4 个残差块
        self.global_fe = nn.Sequential(
            nn.Conv2d(spike_length, embed_channels, kernel_size=3, padding=1, bias=True),
            nn.PReLU(),
            ResBlock(embed_channels, activation="prelu"),
            ResBlock(embed_channels, activation="prelu"),
            ResBlock(embed_channels, activation="prelu"),
            ResBlock(embed_channels, activation="prelu"),
        )

    def _split_three_subsequences(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """沿时间维均匀切分为 3 段长度均为 self.sub_length 的子序列。"""
        t = s.shape[1]
        sub = self.sub_length
        if t >= 3 * sub:
            s1 = s[:, 0:sub]
            s2 = s[:, sub : 2 * sub]
            s3 = s[:, 2 * sub : 3 * sub]
        else:
            # 当 T 不能被 3 整除 (如 T=41, sub=14)，首尾对称切片保证三段长度一致且完全覆盖全序列
            mid_start = max(0, (t - sub) // 2)
            s1 = s[:, 0:sub]
            s2 = s[:, mid_start : mid_start + sub]
            s3 = s[:, t - sub : t]
        return s1, s2, s3

    def forward(
        self, spike_stream: torch.Tensor
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Args:
            spike_stream: (B, T, H, W)
        Returns:
            stream_feats: [FS_{T1}, FS_{T2}, FS_{T3}], 每个形状为 (B, 2*embed_channels, H, W)
            fs_g:         全局特征 (B, embed_channels, H, W)
        """
        s1, s2, s3 = self._split_three_subsequences(spike_stream)
        fs_g = self.global_fe(spike_stream)

        f1 = torch.cat([self.local_fe(s1), fs_g], dim=1)
        f2 = torch.cat([self.local_fe(s2), fs_g], dim=1)
        f3 = torch.cat([self.local_fe(s3), fs_g], dim=1)
        return [f1, f2, f3], fs_g


class HFEncoderStage(nn.Module):
    """
    多层次特征编码器单层结构 (论文 4.5.1 节):
    3x3 stride=2 二维卷积 + PReLU 下采样，随后接一个 PReLU 残差块。
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=True),
            nn.PReLU(),
        )
        self.res = ResBlock(out_channels, activation="prelu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.down(x))


class SMDFModule(nn.Module):
    """
    空间多尺度扩张融合模块 (Spatial Multi-Scale Dilated Fusion, 图 4-8)。
    接收三路脉冲子序列特征拼接张量 (3*C)，通过 4 个递增感受野/膨胀率的并行非对称卷积分支
    提取多尺度空间特征，经 Concat + 3x3 Conv 后与 1x1 Conv 残差分支相加并激活。
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        branch_ch = max(out_channels // 4, 8)

        # 分支 1: 1x1 卷积
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True),
        )
        # 分支 2: 1x1 -> 1x3 -> 3x1 -> 3x3 空洞卷积 (dilation=3)
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_ch, branch_ch, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.Conv2d(branch_ch, branch_ch, kernel_size=(3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_ch, branch_ch, kernel_size=3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(branch_ch),
        )
        # 分支 3: 1x1 -> 1x5 -> 5x1 -> 3x3 空洞卷积 (dilation=5)
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_ch, branch_ch, kernel_size=(1, 5), padding=(0, 2), bias=False),
            nn.Conv2d(branch_ch, branch_ch, kernel_size=(5, 1), padding=(2, 0), bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_ch, branch_ch, kernel_size=3, padding=5, dilation=5, bias=False),
            nn.BatchNorm2d(branch_ch),
        )
        # 分支 4: 1x1 -> 1x7 -> 7x1 -> 3x3 空洞卷积 (dilation=7)
        self.branch4 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_ch, branch_ch, kernel_size=(1, 7), padding=(0, 3), bias=False),
            nn.Conv2d(branch_ch, branch_ch, kernel_size=(7, 1), padding=(3, 0), bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_ch, branch_ch, kernel_size=3, padding=7, dilation=7, bias=False),
            nn.BatchNorm2d(branch_ch),
        )

        self.fuse_conv = nn.Sequential(
            nn.Conv2d(branch_ch * 4, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x_cat: torch.Tensor) -> torch.Tensor:
        b1 = self.branch1(x_cat)
        b2 = self.branch2(x_cat)
        b3 = self.branch3(x_cat)
        b4 = self.branch4(x_cat)
        out = self.fuse_conv(torch.cat([b1, b2, b3, b4], dim=1))
        return self.relu(out + self.shortcut(x_cat))


class EMTSEModule(nn.Module):
    """
    增强多尺度时空特征提取模块 (Enhanced Multi-Scale Spatiotemporal Feature Extraction, 图 4-7)。
    级联结构: SMDF 多尺度扩张融合 -> 自注意力长程上下文聚合 (式 4-18) -> 1x1 Conv + ReLU。
    """

    def __init__(
        self,
        stream_channels: int,
        attention_mode: str = "channel",
        max_spatial_tokens: int = 512,
    ) -> None:
        super().__init__()
        self.channels = stream_channels
        self.attention_mode = attention_mode
        self.max_spatial_tokens = max_spatial_tokens

        self.smdf = SMDFModule(in_channels=stream_channels * 3, out_channels=stream_channels)

        self.skip_conv = nn.Conv2d(stream_channels, stream_channels, kernel_size=1, bias=True)
        self.q_conv = nn.Conv2d(stream_channels, stream_channels, kernel_size=1, bias=False)
        self.k_conv = nn.Conv2d(stream_channels, stream_channels, kernel_size=1, bias=False)
        self.v_conv = nn.Conv2d(stream_channels, stream_channels, kernel_size=1, bias=False)

        self.out_proj = nn.Sequential(
            nn.Conv2d(stream_channels, stream_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, stream_feats: Sequence[torch.Tensor]) -> torch.Tensor:
        x_cat = torch.cat(list(stream_feats), dim=1)
        fp = self.smdf(x_cat)
        b, c, h, w = fp.shape

        q = self.q_conv(fp)
        k = self.k_conv(fp)
        v = self.v_conv(fp)

        if self.attention_mode == "spatial_pooled":
            # 空间自注意力: 当特征图较大时对 K, V 自适应池化以控制显存开销，严格执行式 (4-18)
            q_flat = q.view(b, c, h * w).transpose(1, 2)  # (B, HW, C)
            if h * w > self.max_spatial_tokens:
                pool_h = max(4, int((self.max_spatial_tokens * h / max(w, 1)) ** 0.5))
                pool_w = max(4, self.max_spatial_tokens // pool_h)
                k_p = F.adaptive_avg_pool2d(k, (pool_h, pool_w)).view(b, c, -1)
                v_p = F.adaptive_avg_pool2d(v, (pool_h, pool_w)).view(b, c, -1).transpose(1, 2)
            else:
                k_p = k.view(b, c, -1)
                v_p = v.view(b, c, -1).transpose(1, 2)

            scale = c ** -0.5
            attn = F.softmax(torch.bmm(q_flat, k_p) * scale, dim=-1)  # (B, HW, M)
            attn_out = torch.bmm(attn, v_p).transpose(1, 2).view(b, c, h, w)
        else:
            # 通道维缩放点积自注意力 (显存 O(C^2)，高分辨率 H/2xW/2 同样轻量高效)
            q_flat = q.view(b, c, h * w)
            k_flat = k.view(b, c, h * w)
            v_flat = v.view(b, c, h * w)
            scale = (h * w) ** -0.5
            attn = F.softmax(torch.bmm(q_flat, k_flat.transpose(1, 2)) * scale, dim=-1)  # (B, C, C)
            attn_out = torch.bmm(attn, v_flat).view(b, c, h, w)

        out = self.skip_conv(fp) + attn_out
        return self.out_proj(out)


class SIAModule(nn.Module):
    """
    瓶颈层时空交互聚合模块 SIA (图 4-6 底部粉色模块)。
    在最低分辨率 (H/16 x W/16, 256 通道) 处对三个时间子序列特征执行对称交叉注意力交互融合。
    """

    def __init__(self, channels: int = 256) -> None:
        super().__init__()
        self.q_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=3, padding=1, bias=True),
            nn.PReLU(),
            ResBlock(channels, activation="prelu"),
        )

    def _cross_interact(self, ref: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        b, c, h, w = ref.shape
        q = self.q_proj(ref).view(b, c, h * w).transpose(1, 2)  # (B, HW, C)
        k = self.k_proj(aux).view(b, c, h * w)                  # (B, C, HW)
        v = self.v_proj(aux).view(b, c, h * w).transpose(1, 2)  # (B, HW, C)
        attn = F.softmax(torch.bmm(q, k) * (c ** -0.5), dim=-1)
        out = torch.bmm(attn, v).transpose(1, 2).view(b, c, h, w)
        return ref + out

    def forward(self, stream_feats: Sequence[torch.Tensor]) -> torch.Tensor:
        f1, f2, f3 = stream_feats[0], stream_feats[1], stream_feats[2]
        # 以中心子序列 f2 为锚点，与前后子序列 f1, f3 进行对称时空交互
        f12 = self._cross_interact(f2, f1)
        f32 = self._cross_interact(f2, f3)
        return self.fuse(torch.cat([f12, f2, f32], dim=1))


class STDecoderStage(nn.Module):
    """
    时空交互解码器单级模块 (ST-Decoder 1 ~ 4, 图 4-6 右侧)。
    融合上一级解码特征、对应尺度的 EMTSE 增强特征与原始三路编码特征，
    再经 ConvTranspose2d 逐步上采样恢复空间分辨率。
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        # skip 拼接包含: EMTSE 输出 (skip_channels) + 三路编码特征 (3 * skip_channels)
        total_in = in_channels + skip_channels * 4
        self.fuse = nn.Sequential(
            nn.Conv2d(total_in, skip_channels, kernel_size=3, padding=1, bias=True),
            nn.PReLU(),
            ResBlock(skip_channels, activation="prelu"),
        )
        self.up = nn.Sequential(
            nn.ConvTranspose2d(skip_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=True),
            nn.PReLU(),
        )

    def forward(
        self,
        x_dec: torch.Tensor,
        emtse_feat: torch.Tensor,
        enc_streams: Sequence[torch.Tensor],
        target_hw: Tuple[int, int],
    ) -> torch.Tensor:
        x_dec = align_spatial(x_dec, emtse_feat.shape[-2:])
        cat_feat = torch.cat([x_dec, emtse_feat, *enc_streams], dim=1)
        fused = self.fuse(cat_feat)
        up = self.up(fused)
        return align_spatial(up, target_hw)


class EdgeEnhancer(nn.Module):
    """
    边缘增强核心子模块 (Edge Enhancer, 图 4-9 右侧 & 式 4-19 ~ 4-21)。

    三路高频边缘残差提取:
    1. Sobel 固定卷积分支 (不可训练, requires_grad=False)
    2. AvgPool 高频细节残差分支: F_avg = F - AvgPool_{3x3}(F)  (式 4-20)
    3. MaxPool 极值对比度分支:   F_max = F - MaxPool_{3x3}(F)  (式 4-21)
    拼接后经深度可分离卷积与 SE 通道注意力动态加权，并叠加输入残差。
    """

    def __init__(self, channels: int, sobel_mode: str = "xy") -> None:
        super().__init__()
        self.channels = channels
        self.sobel_mode = sobel_mode.lower()

        if self.sobel_mode == "thesis_literal":
            # 论文式 (4-19) 字面核 (归一化以避免数值发散)
            k = torch.tensor(
                [[-1.0, -2.0, -1.0], [-2.0, -4.0, -2.0], [-1.0, -2.0, -1.0]],
                dtype=torch.float32,
            ) / 16.0
            self.register_buffer("sobel_x", k.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))
            self.register_buffer("sobel_y", None)
        else:
            # 标准固定 Sobel X / Y 正交边缘检测核 (默认，物理边缘响应更准确)
            kx = torch.tensor(
                [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                dtype=torch.float32,
            ) / 4.0
            ky = torch.tensor(
                [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
                dtype=torch.float32,
            ) / 4.0
            self.register_buffer("sobel_x", kx.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))
            self.register_buffer("sobel_y", ky.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))

        self.avg_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

        # 深度可分离卷积 (DWConv 3x3 + PWConv 1x1)
        self.dw_conv = nn.Sequential(
            nn.Conv2d(channels * 3, channels * 3, kernel_size=3, padding=1, groups=channels * 3, bias=False),
            nn.BatchNorm2d(channels * 3),
            nn.ReLU(inplace=True),
        )
        self.pw_conv = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.se = SEBlock(channels, reduction=8)

    def _apply_fixed_sobel(self, x: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(x, self.sobel_x, padding=1, groups=self.channels)
        if self.sobel_y is None:
            return gx
        gy = F.conv2d(x, self.sobel_y, padding=1, groups=self.channels)
        return torch.sqrt(gx * gx + gy * gy + 1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_sobel = self._apply_fixed_sobel(x)
        f_avg = x - self.avg_pool(x)
        f_max = x - self.max_pool(x)

        cat = torch.cat([f_sobel, f_avg, f_max], dim=1)
        feat = self.pw_conv(self.dw_conv(cat))
        feat = self.se(feat)
        return x + feat


class MSERModule(nn.Module):
    """
    双注意力引导的多尺度边缘细化模块 (Multi-Scale Edge Refinement, 图 4-9 左侧)。

    输入全局脉冲特征 FS_g 与时空交互解码器顶层特征 F_m:
    - 对 FS_g 构建 3 级平均池化 + 多尺度卷积金字塔 (3x3, 5x5, 7x7) 并依次送入 EdgeEnhancer
    - 将 F_0^e 与三路增强边缘特征拼接，经空间注意力 SA 加权及 1x1 -> 3x3 卷积，叠加 FS_g 残差
    - 与 3x3 Conv(F_m) 拼接后经 3 层卷积与 Sigmoid 输出精细聚焦/散焦分割掩码 Mask
    """

    def __init__(
        self,
        global_channels: int,
        decoder_channels: int,
        hidden_channels: int = 32,
        sobel_mode: str = "xy",
    ) -> None:
        super().__init__()
        self.init_conv = nn.Sequential(
            nn.Conv2d(global_channels, hidden_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.global_skip = (
            nn.Identity()
            if global_channels == hidden_channels
            else nn.Conv2d(global_channels, hidden_channels, kernel_size=1, bias=False)
        )

        # 三级递增感受野池化与多尺度卷积金字塔
        self.ap1 = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.conv1 = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.ee1 = EdgeEnhancer(hidden_channels, sobel_mode=sobel_mode)

        self.ap2 = nn.AvgPool2d(kernel_size=5, stride=1, padding=2)
        self.conv2 = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=5, padding=2, bias=True),
            nn.ReLU(inplace=True),
        )
        self.ee2 = EdgeEnhancer(hidden_channels, sobel_mode=sobel_mode)

        self.ap3 = nn.AvgPool2d(kernel_size=7, stride=1, padding=3)
        self.conv3 = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=7, padding=3, bias=True),
            nn.ReLU(inplace=True),
        )
        self.ee3 = EdgeEnhancer(hidden_channels, sobel_mode=sobel_mode)

        # 空间注意力 SA 聚合四尺度边缘特征
        self.sa = SpatialAttention(kernel_size=7)
        self.edge_fuse = nn.Sequential(
            nn.Conv2d(hidden_channels * 4, hidden_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )

        # 解码器特征分支与最终 3 层卷积掩码预测头
        self.dec_conv = nn.Sequential(
            nn.Conv2d(decoder_channels, hidden_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.mask_head = nn.Sequential(
            nn.Conv2d(hidden_channels * 2, hidden_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels // 2, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels // 2, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, fs_g: torch.Tensor, f_m: torch.Tensor) -> torch.Tensor:
        f0 = self.init_conv(fs_g)
        f1 = self.conv1(self.ap1(f0))
        f2 = self.conv2(self.ap2(f1))
        f3 = self.conv3(self.ap3(f2))

        e1 = self.ee1(f1)
        e2 = self.ee2(f2)
        e3 = self.ee3(f3)

        multi_edge = torch.cat([f0, e1, e2, e3], dim=1)
        multi_edge = self.sa(multi_edge)
        edge_refined = self.edge_fuse(multi_edge) + self.global_skip(fs_g)

        dec_feat = self.dec_conv(align_spatial(f_m, fs_g.shape[-2:]))
        mask = self.mask_head(torch.cat([edge_refined, dec_feat], dim=1))
        return mask


class SDBDNet(nn.Module):
    """
    基于时空信息交互的脉冲散焦区域检测网络 SDBD-Net (论文第 4 章 4.5 节, 图 4-6)。

    输入一段二值脉冲序列 S_g (B, T, H, W)，输出聚焦/散焦区域概率掩码 Mask (B, 1, H, W) in (0, 1)。
    """

    def __init__(
        self,
        spike_length: int = 41,
        embed_channels: int = 16,
        encoder_channels: Sequence[int] = (32, 64, 128, 256),
        mser_hidden_channels: int = 32,
        sobel_mode: str = "xy",
        attention_mode: str = "channel",
    ) -> None:
        super().__init__()
        if len(encoder_channels) != 4:
            raise ValueError("HF-Encoder 固定为 4 层金字塔，encoder_channels 长度必须为 4")
        c1, c2, c3, c4 = [int(c) for c in encoder_channels]

        # 1. 时空聚合脉冲特征提取
        self.spike_embedding = SpikeEmbedding(spike_length=spike_length, embed_channels=embed_channels)

        # 2. 四层多层次特征编码器 HF-Encoder (权重在三路时间流之间共享)
        self.enc1 = HFEncoderStage(embed_channels * 2, c1)
        self.enc2 = HFEncoderStage(c1, c2)
        self.enc3 = HFEncoderStage(c2, c3)
        self.enc4 = HFEncoderStage(c3, c4)

        # 3. 瓶颈层时空交互模块 SIA
        self.sia = SIAModule(channels=c4)

        # 4. 四级增强多尺度时空特征提取模块 EMTSE
        self.emtse1 = EMTSEModule(c1, attention_mode=attention_mode)
        self.emtse2 = EMTSEModule(c2, attention_mode=attention_mode)
        self.emtse3 = EMTSEModule(c3, attention_mode=attention_mode)
        self.emtse4 = EMTSEModule(c4, attention_mode=attention_mode)

        # 5. 四级时空交互解码器 ST-Decoder 1 ~ 4
        self.dec1 = STDecoderStage(in_channels=c4, skip_channels=c4, out_channels=c3)
        self.dec2 = STDecoderStage(in_channels=c3, skip_channels=c3, out_channels=c2)
        self.dec3 = STDecoderStage(in_channels=c2, skip_channels=c2, out_channels=c1)
        self.dec4 = STDecoderStage(in_channels=c1, skip_channels=c1, out_channels=c1)

        # 6. 多尺度边缘细化模块 MSER
        self.mser = MSERModule(
            global_channels=embed_channels,
            decoder_channels=c1,
            hidden_channels=mser_hidden_channels,
            sobel_mode=sobel_mode,
        )

    def forward(self, spike_stream: torch.Tensor) -> torch.Tensor:
        """
        Args:
            spike_stream: (B, T, H, W) 脉冲子序列 (默认 T=41)

        Returns:
            mask: (B, 1, H, W) 聚焦/散焦分割概率图，值域 (0, 1)
        """
        h0, w0 = spike_stream.shape[-2:]

        # 1. Spike Embedding
        s0_streams, fs_g = self.spike_embedding(spike_stream)

        # 2. 4-Level Hierarchical Pyramid Encoding (三路共享编码器权重)
        e1_streams = [self.enc1(f) for f in s0_streams]  # H/2,  W/2,  32
        e2_streams = [self.enc2(f) for f in e1_streams]  # H/4,  W/4,  64
        e3_streams = [self.enc3(f) for f in e2_streams]  # H/8,  W/8,  128
        e4_streams = [self.enc4(f) for f in e3_streams]  # H/16, W/16, 256

        # 3. Bottleneck Spatiotemporal Interaction
        bottleneck = self.sia(e4_streams)

        # 4. EMTSE 增强跨尺度交互特征
        m4 = self.emtse4(e4_streams)
        m3 = self.emtse3(e3_streams)
        m2 = self.emtse2(e2_streams)
        m1 = self.emtse1(e1_streams)

        # 5. 4-Level ST-Decoder 逐级上采样解码
        d1 = self.dec1(bottleneck, m4, e4_streams, target_hw=e3_streams[0].shape[-2:])
        d2 = self.dec2(d1, m3, e3_streams, target_hw=e2_streams[0].shape[-2:])
        d3 = self.dec3(d2, m2, e2_streams, target_hw=e1_streams[0].shape[-2:])
        f_m = self.dec4(d3, m1, e1_streams, target_hw=(h0, w0))

        # 6. MSER 多尺度边缘细化并输出最终分割掩码
        mask = self.mser(fs_g, f_m)
        return mask

    def count_parameters(self) -> Tuple[int, float]:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, total / 1e6
