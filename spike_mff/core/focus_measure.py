"""
基于脉冲离散度 (Spike Dispersion) 的聚焦评价方法

原理:
    受电路交流功率归一化分量启发，在时间窗口 [t - dt/2, t + dt/2] 内，
    记像素 x 累积脉冲数为 S_{x, dt} = sum_k S_x(k)，ROI 区域有效像素数为 N_roi，
    ROI 内平均累积脉冲数为:
        u_roi = (1 / N_roi) * sum_{x in roi} S_{x, dt}
    归一化交流分量 (脉冲离散度) 定义为:
        R_{s-roi}(t, dt) = [ (1 / N_roi) * sum_{x in roi} (S_{x, dt} - u_roi)^2 ] / (u_roi^2)

    脉冲离散度对全局光强波动具有鲁棒性，并在最佳聚焦位置达到极大值。
"""

from typing import Optional, Tuple
import numpy as np


def compute_spike_dispersion(
    spike_window: np.ndarray,
    roi_mask: Optional[np.ndarray] = None,
    eps: float = 1e-12,
) -> float:
    """
    计算单段脉冲子序列在指定 ROI 区域内的脉冲离散度 R_{s-roi}。

    Args:
        spike_window: (T, H, W) 二值脉冲子序列
        roi_mask: 可选 (H, W) 二值掩码 (1 表示参与评价的 ROI 像素，None 表示全局区域)
        eps: 数值稳定常数

    Returns:
        float: 脉冲离散度聚焦评价得分 (越大代表该区域越清晰)
    """
    if spike_window.ndim != 3:
        raise ValueError(f"期望脉冲窗口形状为 (T, H, W)，实际为 {spike_window.shape}")

    acc = spike_window.astype(np.float64).sum(axis=0)  # (H, W)

    if roi_mask is not None:
        mask = roi_mask > 0
        if not np.any(mask):
            return 0.0
        vals = acc[mask]
    else:
        vals = acc.reshape(-1)

    u_roi = float(vals.mean())
    if u_roi <= eps:
        return 0.0

    ac_var = float(np.mean((vals - u_roi) ** 2))
    return ac_var / (u_roi * u_roi + eps)


def evaluate_focus_stack(
    spike_stack: np.ndarray,
    window_size: int = 50,
    stride: int = 50,
    roi_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    对完整脉冲聚焦堆栈按滑动窗口进行脉冲离散度聚焦评价。

    Args:
        spike_stack: (T_total, H, W) 脉冲聚焦堆栈 (如 6000 帧)
        window_size: 单个评价子序列长度 (如 40, 50, 80)
        stride: 滑动步长
        roi_mask: 可选 (H, W) ROI 掩码

    Returns:
        centers: 各评价窗口对应的中心帧索引 (num_windows,)
        scores: 各评价窗口的脉冲离散度得分 (num_windows,)
        best_frame_idx: 最佳聚焦位置对应的脉冲堆栈中心帧索引
    """
    total_t = spike_stack.shape[0]
    if total_t < window_size:
        score = compute_spike_dispersion(spike_stack, roi_mask=roi_mask)
        center = total_t // 2
        return np.array([center], dtype=np.int64), np.array([score], dtype=np.float64), center

    starts = list(range(0, total_t - window_size + 1, stride))
    centers = np.array([s + window_size // 2 for s in starts], dtype=np.int64)
    scores = np.zeros(len(starts), dtype=np.float64)

    for i, s in enumerate(starts):
        scores[i] = compute_spike_dispersion(spike_stack[s : s + window_size], roi_mask=roi_mask)

    best_win = int(np.argmax(scores))
    best_frame_idx = int(centers[best_win])
    return centers, scores, best_frame_idx
