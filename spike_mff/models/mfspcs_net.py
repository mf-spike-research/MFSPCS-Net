"""
MFSPCS-Net: 基于压缩感知的轻量化多聚焦脉冲融合重建网络 (对应论文第 3 章)

核心组成 (图 3-6):
1. 脉冲输入与多重曝光机制 (MultiExposureExtractor, 图 3-5):
   对两路输入脉冲流 S_{T1}, S_{T2} (长度 K=41 或 21)，以中心时刻为对称中心，
   按奇数窗口 w in {3, 5, 7, ..., K} 提取多曝光 TFP 光强特征 E_{T1}, E_{T2} (N = (K-1)//2 通道)。
2. 特征融合与常数计算:
   - MEEF 模块 (Multi-Exposure Feature Matrix Fusion, 图 3-7):
     双路 1x1 Conv -> 初始相加 -> CAFM (局部通道混洗卷积分支 + 全局多头深度卷积注意力分支)
     -> 动态像素级注意力 PixelAttention (7x7 大核卷积 + Sigmoid 生成互补权重 W, 1-W)
     -> 加权融合 + 双路残差 + 1x1 Conv 输出融合多曝光特征 F_E。
   - LSEF 模块 (Lightweight Spike Feature Fusion, 图 3-8):
     双路 3x3 Conv(K->32) + ReLU -> Concat(64) -> 2x ResBlock -> CBAM -> 3x3 Conv + ReLU
     输出近似融合模糊矩阵特征 F_H。
   - 常数项预计算 (式 3-12 ~ 3-14):
     B_const = D^T(MeanPool(F_E * F_H))，F_HH = Conv(F_H)。
3. 稀疏编码优化 (ISTA Block, 图 3-6 & 式 3-12 ~ 3-17):
   迭代 K 次展开求解最优稀疏编码 Z^K:
     Z^k = clip( ReLU(Z^{k-1} + B_const - D^T(F_HH * D(Z^{k-1})) - theta) / V, 0, clip_max )
4. 图像重建 (图 3-6 右侧 D, 式 3-18):
   使用字典卷积层 D_recon 从最优稀疏编码 Z^K 直接重构清晰全聚焦灰度图 I_M。
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import CBAM, ResBlock, channel_shuffle


class MultiExposureExtractor(nn.Module):
    """
    脉冲流多重曝光机制 (论文 3.3.3 & 3.4.1 节, 图 3-5)。
    对输入长度 K 的脉冲流，生成窗口大小从 3 递增到 K (步长 2) 的共 N=(K-1)//2 幅
    中心对齐多曝光 TFP 图像。采用固定不可训练的 1x1 卷积矩阵实现，兼顾 GPU 高效性与 ONNX 导出。
    """

    def __init__(self, spike_length: int = 41) -> None:
        super().__init__()
        if spike_length < 3 or spike_length % 2 == 0:
            raise ValueError(f"spike_length 必须为 >=3 的奇数 (如 41 或 21)，当前为 {spike_length}")
        self.spike_length = spike_length
        self.windows = list(range(3, spike_length + 1, 2))
        self.num_exposures = len(self.windows)

        center = spike_length // 2
        weight = torch.zeros(self.num_exposures, spike_length, 1, 1, dtype=torch.float32)
        for idx, win in enumerate(self.windows):
            half = win // 2
            weight[idx, center - half : center + half + 1, 0, 0] = 1.0 / float(win)

        self.register_buffer("exposure_kernel", weight)

    def forward(self, spike_stream: torch.Tensor) -> torch.Tensor:
        """
        Args:
            spike_stream: (B, K, H, W)
        Returns:
            (B, N, H, W), 其中 N = (K - 1) // 2 (K=41 -> N=20; K=21 -> N=10)
        """
        return F.conv2d(spike_stream, self.exposure_kernel)


class CAFM(nn.Module):
    """
    卷积和注意力特征融合模块 (Convolution and Attention Feature Fusion Module, Ref [102], 图 3-7)。

    - Local branch:  1x1 Conv (扩展至 3C) -> Channel Shuffle (3 组) -> 3x3 Conv (压缩回 C)
    - Global branch: 1x1 Conv -> 3x3 Depthwise Conv 生成 Q, K, V -> 通道转置多头自注意力 -> 1x1 Conv + 残差
    """

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) 必须能被 num_heads ({num_heads}) 整除")

        # 局部卷积分支 (Local branch)
        self.local_expand = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=True)
        self.local_conv = nn.Conv2d(channels * 3, channels, kernel_size=3, padding=1, bias=True)

        # 全局注意力分支 (Global branch)
        self.qkv_proj = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False)
        self.q_dwconv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.k_dwconv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.v_dwconv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.global_out = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape

        # 1. Local branch
        local_feat = self.local_expand(x)
        local_feat = channel_shuffle(local_feat, groups=3)
        local_feat = self.local_conv(local_feat)

        # 2. Global branch (轻量化多头通道交叉协方差注意力, 复杂度 O(C^2 * H * W))
        qkv = self.qkv_proj(x)
        q, k, v = torch.chunk(qkv, 3, dim=1)
        q = self.q_dwconv(q)
        k = self.k_dwconv(k)
        v = self.v_dwconv(v)

        head_dim = c // self.num_heads
        q = q.view(b, self.num_heads, head_dim, h * w)
        k = k.view(b, self.num_heads, head_dim, h * w)
        v = v.view(b, self.num_heads, head_dim, h * w)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.temperature  # (B, heads, head_dim, head_dim)
        attn = F.softmax(attn, dim=-1)
        global_feat = torch.matmul(attn, v).view(b, c, h, w)
        global_feat = self.global_out(global_feat) + x

        return local_feat + global_feat


class PixelAttention(nn.Module):
    """
    动态像素级注意力机制模块 (论文 3.4.1 节, 图 3-7)。
    将初始融合特征与 CAFM 输出在通道维拼接，通过 7x7 大核卷积捕获宽感受野上下文，
    经 Sigmoid 生成空间-通道自适应融合权重图 W in (0, 1)。
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.pa_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=7, padding=3, groups=channels, bias=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, init_feat: torch.Tensor, cafm_feat: torch.Tensor) -> torch.Tensor:
        """
        拼接初始特征与 CAFM 特征，输出动态像素级权重图 W (B, C, H, W)。
        """
        # 按通道交错拼接，使每组深度 7x7 卷积直接感知对应通道的初始特征与 CAFM 特征
        b, c, h, w = init_feat.shape
        stacked = torch.stack([init_feat, cafm_feat], dim=2).view(b, 2 * c, h, w)
        return self.pa_conv(stacked)


class MEEFModule(nn.Module):
    """
    多曝光特征矩阵融合模块 (Multi-Exposure Feature Matrix Fusion, 图 3-7)。
    实现高低频多聚焦曝光特征的动态像素级自适应融合，输出融合曝光特征 F_E。
    """

    def __init__(self, in_channels: int, base_channels: int = 32, num_heads: int = 4) -> None:
        super().__init__()
        self.enc1 = nn.Conv2d(in_channels, base_channels, kernel_size=1, bias=True)
        self.enc2 = nn.Conv2d(in_channels, base_channels, kernel_size=1, bias=True)
        self.cafm = CAFM(base_channels, num_heads=num_heads)
        self.pixel_attn = PixelAttention(base_channels)
        self.out_conv = nn.Conv2d(base_channels, base_channels, kernel_size=1, bias=True)

    def forward(self, e1: torch.Tensor, e2: torch.Tensor) -> torch.Tensor:
        x1 = self.enc1(e1)
        x2 = self.enc2(e2)

        x_init = x1 + x2
        x_cafm = self.cafm(x_init)

        # 生成互补像素级融合权重 W 与 (1 - W)
        w = self.pixel_attn(x_init, x_cafm)
        x_weighted = w * x1 + (1.0 - w) * x2

        # 结合原始双路残差连接并投影输出 F_E
        out = self.out_conv(x_weighted + x1 + x2)
        return out


class LSEFModule(nn.Module):
    """
    轻量化脉冲特征融合模块 (Lightweight Spike Feature Fusion, 图 3-8)。
    直接对两段原始二值脉冲流 S_{T1}, S_{T2} 编码并融合，模拟融合后的模糊矩阵特征 F_H。
    首层采用双分支 Conv3x3(K -> base_channels) 提取两路脉冲流局部时空特征。
    """

    def __init__(self, spike_length: int = 41, base_channels: int = 32) -> None:
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(spike_length, base_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(spike_length, base_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        fused_ch = base_channels * 2
        self.res1 = ResBlock(fused_ch, activation="relu")
        self.res2 = ResBlock(fused_ch, activation="relu")
        self.cbam = CBAM(fused_ch, reduction=8, spatial_kernel=7)
        self.out_proj = nn.Sequential(
            nn.Conv2d(fused_ch, base_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, s1: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        f1 = self.branch1(s1)
        f2 = self.branch2(s2)
        fused = torch.cat([f1, f2], dim=1)
        fused = self.res1(fused)
        fused = self.res2(fused)
        fused = self.cbam(fused)
        return self.out_proj(fused)


class ISTABlock(nn.Module):
    """
    压缩感知稀疏编码展开迭代模块 (ISTA Block, 图 3-6 & 式 3-12 ~ 3-17)。
    使用卷积算子替代字典矩阵 D 与 D^T，采用哈达玛积近似模糊矩阵乘法 H_i^T H_i D Z_{k-1}，
    利用 ReLU 替代软阈值算子 H_lambda，并在每次迭代后引入稳定常数 V 与 clip 操作。
    """

    def __init__(
        self,
        feat_channels: int = 32,
        sparse_channels: int = 128,
        num_iters: int = 6,
        stability_scale: float = 2.0,
        clip_max: float = 10.0,
        share_weights: bool = True,
    ) -> None:
        super().__init__()
        self.num_iters = num_iters
        self.stability_scale = float(stability_scale)
        self.clip_max = float(clip_max)
        self.share_weights = share_weights

        if share_weights:
            self.dict_d = nn.Conv2d(sparse_channels, feat_channels, kernel_size=3, padding=1, bias=False)
            self.dict_dt = nn.Conv2d(feat_channels, sparse_channels, kernel_size=3, padding=1, bias=False)
            self.soft_thresh = nn.Parameter(torch.full((1, sparse_channels, 1, 1), 0.01))
        else:
            self.dict_d_list = nn.ModuleList(
                [nn.Conv2d(sparse_channels, feat_channels, kernel_size=3, padding=1, bias=False) for _ in range(num_iters)]
            )
            self.dict_dt_list = nn.ModuleList(
                [nn.Conv2d(feat_channels, sparse_channels, kernel_size=3, padding=1, bias=False) for _ in range(num_iters)]
            )
            self.soft_thresh_list = nn.ParameterList(
                [nn.Parameter(torch.full((1, sparse_channels, 1, 1), 0.01)) for _ in range(num_iters)]
            )
            # 初始常数支路使用首层 D^T
            self.init_dt = nn.Conv2d(feat_channels, sparse_channels, kernel_size=3, padding=1, bias=False)

    def project_constant(self, pooled_fe_fh: torch.Tensor) -> torch.Tensor:
        """计算常数项 B_const = D^T(MeanPool(F_E * F_H))。"""
        if self.share_weights:
            return self.dict_dt(pooled_fe_fh)
        return self.init_dt(pooled_fe_fh)

    def forward(self, const_term: torch.Tensor, f_hh: torch.Tensor) -> torch.Tensor:
        """
        Args:
            const_term: (B, sparse_channels, H, W), 预计算的常数项 D^T(MeanPool(F_E * F_H))
            f_hh:       (B, feat_channels, H, W), 预计算的模糊核自乘特征 Conv(F_H)
        Returns:
            z:          (B, sparse_channels, H, W), 迭代 K 次后的最优稀疏编码 Z^K
        """
        # Z^0 初始化为常数项正部
        z = torch.clamp(F.relu(const_term) / self.stability_scale, 0.0, self.clip_max)

        for k in range(self.num_iters):
            if self.share_weights:
                d_z = self.dict_d(z)
                grad_term = self.dict_dt(f_hh * d_z)
                thresh = self.soft_thresh
            else:
                d_z = self.dict_d_list[k](z)
                grad_term = self.dict_dt_list[k](f_hh * d_z)
                thresh = self.soft_thresh_list[k]

            # 式 (3-12): Z^k = ReLU(Z^{k-1} + const_term - D^T(F_HH * D(Z^{k-1})) - thresh)
            z_next = F.relu(z + const_term - grad_term - thresh)
            # 论文 3.4.1 节: 除以稳定常数 V 并通过 clip 限制稀疏编码范围，防止梯度爆炸
            z = torch.clamp(z_next / self.stability_scale, 0.0, self.clip_max)

        return z


class MFSPCSNet(nn.Module):
    """
    基于压缩感知的轻量化多聚焦脉冲融合重建网络 (MFSPCS-Net, 论文第 3 章)。

    端到端输入两段二值脉冲流 (S_{T1}, S_{T2})，直接输出全聚焦清晰灰度重建图像 I_M。
    注: 当 S_{T1} == S_{T2} 时，网络等价退化为高质量单路脉冲图像重建网络 (论文 3.5.3 节)。
    """

    def __init__(
        self,
        spike_length: int = 41,
        base_channels: int = 32,
        sparse_channels: int = 128,
        num_ista_iters: int = 6,
        num_heads: int = 4,
        stability_scale: float = 2.0,
        clip_max: float = 10.0,
        share_ista_weights: bool = True,
    ) -> None:
        super().__init__()
        self.spike_length = spike_length
        self.base_channels = base_channels
        self.sparse_channels = sparse_channels

        # 1. 脉冲流多重曝光模块
        self.multi_exposure = MultiExposureExtractor(spike_length=spike_length)
        num_exp = self.multi_exposure.num_exposures

        # 2. 多聚焦特征融合与常数计算
        self.meef = MEEFModule(in_channels=num_exp, base_channels=base_channels, num_heads=num_heads)
        self.lsef = LSEFModule(spike_length=spike_length, base_channels=base_channels)

        # 沿曝光特征通道执行滑动平均池化 Mean-Pool (聚合多曝光矩阵均值)
        self.exposure_mean_pool = nn.AvgPool1d(kernel_size=3, stride=1, padding=1)

        # 模糊矩阵二次项映射 Conv(F_H) -> 近似 sum H_i^T H_i
        self.hh_conv = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )

        # 3. 稀疏编码迭代优化 (ISTA Block)
        self.ista = ISTABlock(
            feat_channels=base_channels,
            sparse_channels=sparse_channels,
            num_iters=num_ista_iters,
            stability_scale=stability_scale,
            clip_max=clip_max,
            share_weights=share_ista_weights,
        )

        # 4. 图像重建字典卷积层 D (式 3-18: I_M = D_I Z_K)
        self.recon_dict = nn.Conv2d(sparse_channels, 1, kernel_size=3, padding=1, bias=True)

    def _channel_mean_pool(self, x: torch.Tensor) -> torch.Tensor:
        """在通道维度上执行多曝光均值池化 Mean-Pool，保持空间分辨率 (H, W) 不变。"""
        b, c, h, w = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(b * h * w, 1, c)
        pooled = self.exposure_mean_pool(x_flat)
        return pooled.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()

    def forward(
        self,
        spike_a: torch.Tensor,
        spike_b: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            spike_a: (B, K, H, W) 前景聚焦脉冲流 S_{T1}
            spike_b: (B, K, H, W) 背景聚焦脉冲流 S_{T2}

        Returns:
            recon: (B, 1, H, W) 融合重建灰度图像 (范围建议配合训练目标归一化到 [0, 1])
        """
        # Stage 1: 多重曝光特征生成 E_{T1}, E_{T2}
        exp_a = self.multi_exposure(spike_a)
        exp_b = self.multi_exposure(spike_b)

        # Stage 2: MEEF 与 LSEF 特征融合 + 常数预计算
        f_e = self.meef(exp_a, exp_b)
        f_h = self.lsef(spike_a, spike_b)

        fe_fh = f_e * f_h  # 式 (3-14): Hadamard 乘积近似 H_F(k) E_F(T)
        fe_fh_pooled = self._channel_mean_pool(fe_fh)

        const_term = self.ista.project_constant(fe_fh_pooled)
        f_hh = self.hh_conv(f_h)

        # Stage 3: ISTA 迭代求解最优稀疏编码 Z^K
        z_opt = self.ista(const_term, f_hh)

        # Stage 4: 字典卷积重建清晰图像 I_M
        recon = self.recon_dict(z_opt)
        return recon

    def count_parameters(self) -> Tuple[int, float]:
        """返回总可训练参数量及以百万 (M) 为单位的统计值。"""
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, total / 1e6
