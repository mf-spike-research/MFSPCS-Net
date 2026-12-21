"""
脉冲视觉传感器物理模拟器 (对应论文第 2 章 2.3 节, 图 2-8, 式 2-9 ~ 2-11)

核心流程:
1. RGB -> YUV 空间转换，提取亮度通道 Y (论文 2.3.3 节)
2. 亮度-脉冲发放频率映射 (式 2-9):
       f_s = (eta * G) / (lambda * theta * C_pd),  I_s <= I_th
       f_s = 1 / T_r,                              I_s >  I_th
   并基于像素积分发放方程 (式 2-1 ~ 2-2) 异步积分生成二值脉冲流
3. 叠加两类物理噪声 (论文 2.3.2 节):
   - 漫反射/光子到达泊松扩散噪声 N_d: P(k | T_r, gamma) = ((gamma * T_r)^k / k!) * exp(-gamma * T_r) (式 2-10)
   - 暗电流/工艺失配固有噪声 N_i: 脉冲间隔高斯分布 N(k | mu, sigma) (式 2-11)
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union
import numpy as np


@dataclass
class SpikeSimulatorConfig:
    """脉冲模拟器物理参数配置。"""

    sampling_period_s: float = 50e-6      # T_r = 50 us (20 kHz 最大发放频率)
    threshold: float = 1.0                # 归一化积分发放阈值 theta
    gain: float = 0.85                    # 响应斜率系数 (eta / (lambda * theta * C_pd)) * T_r
    saturation_gray: float = 255.0        # 饱和阈值对应灰度 I_th
    enable_poisson_noise: bool = True     # 是否加入漫反射泊松噪声 N_d (式 2-10)
    poisson_gamma: float = 200.0          # 泊松率参数 gamma (使 gamma * T_r ~ 0.01)
    poisson_weight: float = 0.05          # 泊松光子噪声注入权重
    enable_intrinsic_noise: bool = True   # 是否加入暗电流固有高斯噪声 N_i (式 2-11)
    dark_isi_mean: float = 200.0          # 无光/暗电流脉冲间隔均值 mu (帧)
    dark_isi_std: float = 35.0            # 无光/暗电流脉冲间隔标准差 sigma (帧)
    prnu_std: float = 0.02                # 像素电容/晶体管失配固定模式噪声 (PRNU)
    random_init_phase: bool = True        # 是否对像素初始积分电压进行随机相位初始化


def rgb_to_y(image: np.ndarray) -> np.ndarray:
    """
    将 RGB 图像转换为 YUV 的 Y 亮度分量 (BT.601 标准)。
    若输入已为 2D 灰度图，则直接转换为 float32 返回。
    """
    img = image.astype(np.float32)
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 1:
        return img[:, :, 0]
    if img.ndim == 3 and img.shape[2] >= 3:
        r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        return 0.299 * r + 0.587 * g + 0.114 * b
    raise ValueError(f"无法解析图像形状: {image.shape}")


class SpikeSimulator:
    """
    基于积分-发放与双物理噪声建模的脉冲模拟器。
    支持:
    - 单帧静态 RGB/灰度图像 -> 长度为 K 的脉冲流 (K=41, 21, 50 等)
    - 多帧动态图像序列 / 聚焦堆栈 -> 连续脉冲流 (如 REDS / 6000 帧聚焦堆栈)
    """

    def __init__(
        self,
        config: Optional[SpikeSimulatorConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.cfg = config or SpikeSimulatorConfig()
        self.rng = np.random.default_rng(seed)

    def image_to_firing_rate(self, gray: np.ndarray) -> np.ndarray:
        """
        依据式 (2-9) 将亮度图像 G 映射为每时钟周期的归一化脉冲发放率 p in [0, 1]。
        """
        g = gray.astype(np.float32)
        if g.max() <= 1.0 + 1e-6:
            g = g * 255.0
        g_norm = np.clip(g / max(self.cfg.saturation_gray, 1e-6), 0.0, 1.0)
        # f_s * T_r = clip(gain * G_norm, 0, 1)
        rate = np.clip(self.cfg.gain * g_norm, 0.0, 1.0)
        return rate

    def _sample_dark_current(self, shape: tuple) -> np.ndarray:
        """
        依据式 (2-11) 生成像素级暗电流等效发放率 (固有噪声 N_i)。
        暗电流脉冲间隔服从高斯分布 N(mu, sigma)，对应暗电流等效速率 1 / ISI_dark。
        """
        if not self.cfg.enable_intrinsic_noise:
            return np.zeros(shape, dtype=np.float32)
        dark_isi = self.rng.normal(
            loc=self.cfg.dark_isi_mean,
            scale=self.cfg.dark_isi_std,
            size=shape,
        ).astype(np.float32)
        dark_isi = np.maximum(dark_isi, 5.0)
        return 1.0 / dark_isi

    def _sample_prnu_gain(self, shape: tuple) -> np.ndarray:
        """模拟芯片制造工艺引起的电容与晶体管不匹配 (式 2-3 中 C_pd 与 theta 的像素级微扰)。"""
        if not self.cfg.enable_intrinsic_noise or self.cfg.prnu_std <= 0:
            return np.ones(shape, dtype=np.float32)
        gain_map = self.rng.normal(loc=1.0, scale=self.cfg.prnu_std, size=shape).astype(np.float32)
        return np.clip(gain_map, 0.85, 1.15)

    def simulate_from_image(
        self,
        image: np.ndarray,
        num_frames: int = 41,
    ) -> np.ndarray:
        """
        从单帧 RGB 或灰度图像合成持续时间为 num_frames 的二值脉冲流 (论文 2.3.3 节)。

        Args:
            image: (H, W) 或 (H, W, 3) 图像，像素范围 [0, 255] 或 [0, 1]
            num_frames: 合成脉冲序列长度 K (如 41, 21, 50)

        Returns:
            np.ndarray: uint8 二值脉冲流，shape (num_frames, H, W)，元素为 {0, 1}
        """
        y = rgb_to_y(image)
        h, w = y.shape
        base_rate = self.image_to_firing_rate(y)

        # 芯片工艺像素级固有增益误差与暗电流
        prnu = self._sample_prnu_gain((h, w))
        dark_rate = self._sample_dark_current((h, w))
        eff_rate = np.clip(base_rate * prnu + dark_rate, 0.0, 1.0)

        # 初始积分膜电位 (异步相位)
        if self.cfg.random_init_phase:
            integrator = self.rng.uniform(0.0, self.cfg.threshold, size=(h, w)).astype(np.float32)
        else:
            integrator = np.zeros((h, w), dtype=np.float32)

        spikes = np.zeros((num_frames, h, w), dtype=np.uint8)
        lam_poisson = max(self.cfg.poisson_gamma * self.cfg.sampling_period_s, 1e-6)

        for t in range(num_frames):
            # 1. 信号光电流积分 + 暗电流
            step_charge = eff_rate.copy()

            # 2. 漫反射光子到达泊松扩散噪声 N_d (式 2-10)
            if self.cfg.enable_poisson_noise:
                # 泊松随机光子计数按光强调制，产生真实的 ISI 波动
                photon_noise = self.rng.poisson(lam=lam_poisson, size=(h, w)).astype(np.float32)
                # 零均值微扰 + 正向散粒噪声
                step_charge = step_charge + self.cfg.poisson_weight * (photon_noise - lam_poisson) * (
                    0.5 + base_rate
                )
                step_charge = np.maximum(step_charge, 0.0)

            integrator += step_charge

            # 3. 阈值比较与复位读出 (式 2-1, 每个时钟周期最多发放 1 个脉冲)
            fired = integrator >= self.cfg.threshold
            spikes[t] = fired.astype(np.uint8)
            integrator[fired] -= self.cfg.threshold
            # 若超强光导致单步残余仍大于阈值，钳位至最大读出速率 1/T_r
            integrator = np.minimum(integrator, self.cfg.threshold * 0.999)

        return spikes

    def simulate_from_sequence(
        self,
        frames: Union[np.ndarray, Sequence[np.ndarray]],
        spikes_per_frame: int = 1,
    ) -> np.ndarray:
        """
        从多帧图像序列 (如 REDS 视频序列或合成聚焦堆栈) 连续积分仿真脉冲流。

        Args:
            frames: 长度 M 的图像列表或 (M, H, W[, C]) 数组
            spikes_per_frame: 每帧图像对应的脉冲采样周期数

        Returns:
            np.ndarray: uint8 二值脉冲流，shape (M * spikes_per_frame, H, W)
        """
        frame_list = list(frames)
        if not frame_list:
            raise ValueError("输入图像序列不能为空")

        first_y = rgb_to_y(frame_list[0])
        h, w = first_y.shape
        total_t = len(frame_list) * spikes_per_frame

        prnu = self._sample_prnu_gain((h, w))
        dark_rate = self._sample_dark_current((h, w))
        if self.cfg.random_init_phase:
            integrator = self.rng.uniform(0.0, self.cfg.threshold, size=(h, w)).astype(np.float32)
        else:
            integrator = np.zeros((h, w), dtype=np.float32)

        spikes = np.zeros((total_t, h, w), dtype=np.uint8)
        lam_poisson = max(self.cfg.poisson_gamma * self.cfg.sampling_period_s, 1e-6)

        idx = 0
        for img in frame_list:
            y = rgb_to_y(img)
            base_rate = self.image_to_firing_rate(y)
            eff_rate = np.clip(base_rate * prnu + dark_rate, 0.0, 1.0)

            for _ in range(spikes_per_frame):
                step_charge = eff_rate.copy()
                if self.cfg.enable_poisson_noise:
                    photon_noise = self.rng.poisson(lam=lam_poisson, size=(h, w)).astype(np.float32)
                    step_charge = np.maximum(
                        step_charge
                        + self.cfg.poisson_weight * (photon_noise - lam_poisson) * (0.5 + base_rate),
                        0.0,
                    )
                integrator += step_charge
                fired = integrator >= self.cfg.threshold
                spikes[idx] = fired.astype(np.uint8)
                integrator[fired] -= self.cfg.threshold
                integrator = np.minimum(integrator, self.cfg.threshold * 0.999)
                idx += 1

        return spikes
