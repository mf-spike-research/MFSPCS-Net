"""
脉冲相机基础图像重建与曲线统计模块 (对应论文第 2 章 2.2 节 & 第 4、5 章)

实现算法:
1. TFP (Texture From Playback / 滑动窗口图像重建, 式 2-4 ~ 2-6, 式 3-5 ~ 3-6)
2. TFI (Texture From Inter-Spike-Intervals / 脉冲间隔图像重建, 式 2-7 ~ 2-8)
3. 脉冲聚焦堆栈光强变化曲线 (式 4-28 ~ 4-29, 图 4-13 / 图 5-22)
4. TFP 重建图像 Sobel 梯度变化曲线 (式 5-1, 图 5-22)
"""

from typing import Optional, Tuple
import numpy as np

from .spike_io import apply_gamma_correction


def reconstruct_tfp(
    spikes: np.ndarray,
    center_idx: Optional[int] = None,
    window_size: Optional[int] = None,
    gamma: Optional[float] = None,
    return_uint8: bool = False,
) -> np.ndarray:
    """
    滑动窗口图像重建方法 TFP (Texture From Playback)。
    对应式 (3-5) ~ (3-6):
        E(T) = (theta / T_N) * sum_{k=1}^{K} S(k)

    Args:
        spikes: (T, H, W) 二值脉冲阵列
        center_idx: 重建中心时刻索引，默认取序列正中心 T // 2
        window_size: 窗口长度 T_N，默认使用整个输入序列长度 T
        gamma: 可选 Gamma 显示校正系数 (如 2.2)
        return_uint8: 是否返回 [0, 255] uint8 灰度图，否则返回 [0, 1] float32

    Returns:
        np.ndarray: (H, W) 重建灰度图像
    """
    if spikes.ndim != 3:
        raise ValueError(f"期望输入形状为 (T, H, W)，实际为 {spikes.shape}")
    total_t = spikes.shape[0]
    if window_size is None or window_size >= total_t:
        sub = spikes
    else:
        c = total_t // 2 if center_idx is None else int(center_idx)
        half = window_size // 2
        start = max(0, min(c - half, total_t - window_size))
        sub = spikes[start : start + window_size]

    recon = sub.astype(np.float32).mean(axis=0)
    recon = np.clip(recon, 0.0, 1.0)

    if gamma is not None:
        recon = apply_gamma_correction(recon, gamma=gamma)
    if return_uint8:
        return np.clip(recon * 255.0, 0.0, 255.0).astype(np.uint8)
    return recon


def reconstruct_tfi(
    spikes: np.ndarray,
    target_idx: Optional[int] = None,
    max_search_radius: int = 128,
    scale: float = 1.0,
    gamma: Optional[float] = None,
    return_uint8: bool = False,
) -> np.ndarray:
    """
    脉冲间隔图像重建方法 TFI (Texture From Inter-Spike-Intervals)。
    对应式 (2-7) ~ (2-8):
        I_s(x, y) = C / t_ISI(x, y)

    对每个像素位置，寻找包围 target_idx 的最近前向脉冲时刻 t_prev (<= target_idx)
    与最近后向脉冲时刻 t_next (> target_idx)，令 t_ISI = t_next - t_prev。

    Args:
        spikes: (T, H, W) 二值脉冲阵列
        target_idx: 目标重建时刻索引，默认取 T // 2
        max_search_radius: 单侧最大搜索帧数，防止超暗区域遍历整个 6000 帧堆栈
        scale: 常量系数 C = eta * theta * C_pd (归一化条件下默认 1.0)
        gamma: 可选 Gamma 校正系数
        return_uint8: 是否返回 uint8 [0, 255]

    Returns:
        np.ndarray: (H, W) 重建灰度图像
    """
    if spikes.ndim != 3:
        raise ValueError(f"期望输入形状为 (T, H, W)，实际为 {spikes.shape}")
    total_t, h, w = spikes.shape
    t0 = total_t // 2 if target_idx is None else int(np.clip(target_idx, 0, total_t - 1))

    left_start = max(0, t0 - max_search_radius)
    right_end = min(total_t, t0 + max_search_radius + 1)

    # 搜索 t_prev <= t0: 将 [left_start, t0] 倒序后求首次出现非零的位置
    left_slice = (spikes[left_start : t0 + 1] > 0)[::-1]  # shape: (L, H, W)
    has_left = np.any(left_slice, axis=0)
    dist_left = np.argmax(left_slice, axis=0).astype(np.float32)  # 0 表示 t0 处恰有脉冲

    # 搜索 t_next > t0: 在 [t0 + 1, right_end) 求首次出现非零的位置
    if t0 + 1 < right_end:
        right_slice = spikes[t0 + 1 : right_end] > 0
        has_right = np.any(right_slice, axis=0)
        dist_right = np.argmax(right_slice, axis=0).astype(np.float32) + 1.0
    else:
        has_right = np.zeros((h, w), dtype=bool)
        dist_right = np.full((h, w), np.inf, dtype=np.float32)

    valid = has_left & has_right
    isi = dist_left + dist_right  # t_next - t_prev >= 1

    # 边界补充: 若 target_idx 处本身为脉冲，也允许退化使用前一个完整间隔
    recon = np.zeros((h, w), dtype=np.float32)
    recon[valid] = np.clip(scale / np.maximum(isi[valid], 1.0), 0.0, 1.0)

    if gamma is not None:
        recon = apply_gamma_correction(recon, gamma=gamma)
    if return_uint8:
        return np.clip(recon * 255.0, 0.0, 255.0).astype(np.uint8)
    return recon


def compute_light_intensity_curve(
    spike_stack: np.ndarray,
    num_bins: int = 60,
    roi_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    计算脉冲聚焦堆栈的光强变化曲线 (对应论文式 4-28 ~ 4-29 & 5.4.3 节)。
        L_spike = (1 / N_pix) * sum_{i,j in ROI} sum_{k=1}^{T_bin} spike(i, j, k)

    Args:
        spike_stack: (T_total, H, W) 脉冲聚焦堆栈
        num_bins: 分段数量 (论文 5.4.3 节默认为 60)
        roi_mask: 可选 (H, W) 二值掩码，None 表示全局区域

    Returns:
        np.ndarray: 长度为 num_bins 的一维数组，表示各焦距位置的平均脉冲发放量
    """
    total_t, h, w = spike_stack.shape
    num_bins = max(1, min(num_bins, total_t))
    edges = np.linspace(0, total_t, num_bins + 1, dtype=int)

    if roi_mask is not None:
        mask_bool = roi_mask > 0
        n_pix = int(mask_bool.sum())
        if n_pix == 0:
            return np.zeros(num_bins, dtype=np.float32)
    else:
        mask_bool = None
        n_pix = h * w

    curve = np.zeros(num_bins, dtype=np.float32)
    for b in range(num_bins):
        seg = spike_stack[edges[b] : edges[b + 1]]
        if seg.shape[0] == 0:
            continue
        if mask_bool is not None:
            curve[b] = float(seg[:, mask_bool].sum()) / float(n_pix)
        else:
            curve[b] = float(seg.sum()) / float(n_pix)
    return curve


def _sobel_gradients_2d(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """纯 NumPy 实现 3x3 Sobel X/Y 梯度计算 (避免强依赖 OpenCV)。"""
    padded = np.pad(img.astype(np.float32), ((1, 1), (1, 1)), mode="reflect")
    gx = (
        -padded[:-2, :-2] + padded[:-2, 2:]
        - 2.0 * padded[1:-1, :-2] + 2.0 * padded[1:-1, 2:]
        - padded[2:, :-2] + padded[2:, 2:]
    )
    gy = (
        -padded[:-2, :-2] - 2.0 * padded[:-2, 1:-1] - padded[:-2, 2:]
        + padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]
    )
    return gx, gy


def compute_tfp_gradient_curve(
    spike_stack: np.ndarray,
    window_size: int = 80,
    stride: int = 40,
    roi_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算脉冲聚焦堆栈的 TFP 重建图像梯度变化曲线 (对应论文式 5-1 & 图 5-22)。
        Gradient = 0.5 * |dI_TFP / dx| + 0.5 * |dI_TFP / dy|

    Returns:
        centers: 各窗口中心帧索引数组
        grad_scores: 各窗口的平均 Sobel 梯度幅值
    """
    total_t = spike_stack.shape[0]
    starts = list(range(0, max(1, total_t - window_size + 1), stride))
    centers = np.array([s + window_size // 2 for s in starts], dtype=np.int64)
    scores = np.zeros(len(starts), dtype=np.float32)

    mask_bool = (roi_mask > 0) if roi_mask is not None else None
    for idx, s in enumerate(starts):
        tfp_img = reconstruct_tfp(spike_stack[s : s + window_size])
        gx, gy = _sobel_gradients_2d(tfp_img)
        grad_map = 0.5 * np.abs(gx) + 0.5 * np.abs(gy)
        if mask_bool is not None and mask_bool.any():
            scores[idx] = float(grad_map[mask_bool].mean())
        else:
            scores[idx] = float(grad_map.mean())
    return centers, scores
