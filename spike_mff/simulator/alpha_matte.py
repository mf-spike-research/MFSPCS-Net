"""
alpha-Matte 边界散焦扩散模型 (对应论文第 2 章 2.4.2 & 2.5 节, 式 2-12 ~ 2-26)

精确实现论文中的两类散焦建模:
1. 两层前景/背景 alpha-Matte 散焦模型 (用于构建 SPIKE-MFIF-DUTS 数据集):
   - 二值焦点图 F in {0, 1}
   - FG^C = F * I,  BG^C = (1 - F) * I
   - F^B  = G(x, y; sigma) (*) F
   - FG^B = G(x, y; sigma) (*) FG^C
   - BG^B = G(x, y; sigma) (*) BG^C
   - 前景聚焦图: I_A = FG^C + (1 - F) * BG^B      (式 2-25)
   - 背景聚焦图: I_B = FG^B + (1 - F^B) * BG^C    (式 2-26, 精确模拟前景散焦扩散效应 DSE)
   - 论文指定随机参数空间:
       kernel_size in [3, 5, 7, 9, 11, 13, 15]
       sigma       in [3, 5, 7]
2. 通用 N 平面前向-后向 alpha-Matte 合成模型 (式 2-12 ~ 2-16):
   可用于合成连续焦距扫描的虚拟聚焦堆栈，便于离线测试第 4 章双聚焦搜索算法。
"""

from typing import List, Optional, Sequence, Tuple
import numpy as np


DEFAULT_KERNEL_SIZES: Tuple[int, ...] = (3, 5, 7, 9, 11, 13, 15)
DEFAULT_SIGMAS: Tuple[float, ...] = (3.0, 5.0, 7.0)


def _gaussian_kernel_1d(ksize: int, sigma: float) -> np.ndarray:
    """生成归一化一维高斯核 (对应式 2-12 可分离形式)。"""
    if ksize <= 1 or sigma <= 1e-6:
        return np.array([1.0], dtype=np.float32)
    radius = ksize // 2
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return k / np.sum(k)


def gaussian_blur_2d(array: np.ndarray, ksize: int, sigma: float) -> np.ndarray:
    """
    二维各向同性高斯卷积 (式 2-12)。
    优先使用 OpenCV (若已安装)，否则回退到纯 NumPy 可分离二维卷积，无第三方强依赖。
    """
    if ksize <= 1 or sigma <= 1e-6:
        return array.astype(np.float32).copy()

    try:
        import cv2  # type: ignore

        return cv2.GaussianBlur(
            array.astype(np.float32),
            (int(ksize), int(ksize)),
            sigmaX=float(sigma),
            sigmaY=float(sigma),
            borderType=cv2.BORDER_REFLECT_101,
        )
    except ImportError:
        pass

    # 纯 NumPy 精确可分离卷积
    arr = array.astype(np.float32)
    k1d = _gaussian_kernel_1d(int(ksize), float(sigma))
    pad = len(k1d) // 2

    def _blur_2d_single(ch: np.ndarray) -> np.ndarray:
        # 水平方向
        p_h = np.pad(ch, ((0, 0), (pad, pad)), mode="reflect")
        out_h = np.zeros_like(ch, dtype=np.float32)
        for i, w in enumerate(k1d):
            out_h += w * p_h[:, i : i + ch.shape[1]]
        # 垂直方向
        p_v = np.pad(out_h, ((pad, pad), (0, 0)), mode="reflect")
        out_v = np.zeros_like(ch, dtype=np.float32)
        for i, w in enumerate(k1d):
            out_v += w * p_v[i : i + ch.shape[0], :]
        return out_v

    if arr.ndim == 2:
        return _blur_2d_single(arr)
    if arr.ndim == 3:
        channels = [_blur_2d_single(arr[:, :, c]) for c in range(arr.shape[2])]
        return np.stack(channels, axis=-1)
    raise ValueError(f"不支持的数组维度: {arr.shape}")


def generate_multifocus_pair(
    clear_image: np.ndarray,
    saliency_mask: np.ndarray,
    ksize: Optional[int] = None,
    sigma: Optional[float] = None,
    ksize_choices: Sequence[int] = DEFAULT_KERNEL_SIZES,
    sigma_choices: Sequence[float] = DEFAULT_SIGMAS,
    rng: Optional[np.random.Generator] = None,
    mask_threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    依据论文 2.5 节式 (2-18) ~ (2-26) 从清晰图像与显著性掩码生成包含真实
    散焦扩散效应 (DSE) 的多聚焦图像对 (I_A: 前景聚焦, I_B: 背景聚焦)。

    Args:
        clear_image: (H, W) 或 (H, W, 3) 清晰原图 (float [0,1] 或 uint8 [0,255])
        saliency_mask: (H, W) 显著性分割标签图
        ksize: 指定高斯核大小，None 时从 ksize_choices 随机采样
        sigma: 指定高斯标准差，None 时从 sigma_choices 随机采样
        ksize_choices: 论文式 (2-23) 默认 [3, 5, 7, 9, 11, 13, 15]
        sigma_choices: 论文式 (2-24) 默认 [3, 5, 7]
        rng: 随机数生成器
        mask_threshold: 掩码二值化阈值

    Returns:
        img_fg_focus (I_A): 前景清晰、背景散焦图像 (与输入同值域与通道数)
        img_bg_focus (I_B): 背景清晰、前景散焦扩散图像 (与输入同值域与通道数)
        binary_mask (F): (H, W) 二值焦点图 float32 in {0.0, 1.0}
    """
    gen = rng or np.random.default_rng()
    if ksize is None:
        ksize = int(gen.choice(list(ksize_choices)))
    if sigma is None:
        sigma = float(gen.choice(list(sigma_choices)))

    is_uint8 = clear_image.dtype == np.uint8
    img = clear_image.astype(np.float32) / 255.0 if is_uint8 else clear_image.astype(np.float32)

    m = saliency_mask.astype(np.float32)
    if m.ndim == 3:
        m = m[:, :, 0]
    if m.max() > 1.0:
        m = m / 255.0
    binary_mask = (m >= mask_threshold).astype(np.float32)

    mask_expand = binary_mask[:, :, None] if img.ndim == 3 else binary_mask

    # 式 (2-18) & (2-19): 拆分前景与背景清晰层
    fg_clear = mask_expand * img
    bg_clear = (1.0 - mask_expand) * img

    # 式 (2-20) ~ (2-22): 分别对焦点图、前景与背景施加高斯散焦核
    mask_blur = gaussian_blur_2d(binary_mask, ksize=ksize, sigma=sigma)
    mask_blur = np.clip(mask_blur, 0.0, 1.0)
    mask_blur_expand = mask_blur[:, :, None] if img.ndim == 3 else mask_blur

    fg_blur = gaussian_blur_2d(fg_clear, ksize=ksize, sigma=sigma)
    bg_blur = gaussian_blur_2d(bg_clear, ksize=ksize, sigma=sigma)

    # 式 (2-25): 前景聚焦图像 I_A = FG^C + (1 - F) * BG^B
    img_a = fg_clear + (1.0 - mask_expand) * bg_blur

    # 式 (2-26): 背景聚焦图像 I_B = FG^B + (1 - F^B) * BG^C (模拟真实 DSE 扩散边界)
    img_b = fg_blur + (1.0 - mask_blur_expand) * bg_clear

    img_a = np.clip(img_a, 0.0, 1.0)
    img_b = np.clip(img_b, 0.0, 1.0)

    if is_uint8:
        img_a = np.clip(img_a * 255.0, 0, 255).astype(np.uint8)
        img_b = np.clip(img_b * 255.0, 0, 255).astype(np.uint8)

    return img_a, img_b, binary_mask


def generate_multilayer_focus_stack(
    clear_image: np.ndarray,
    layer_masks: Sequence[np.ndarray],
    layer_depths: Sequence[float],
    focus_depths: Sequence[float],
    defocus_scale: float = 8.0,
) -> List[np.ndarray]:
    """
    通用 N 表面前向-后向 alpha-Matte 散焦合成模型 (对应论文式 2-12 ~ 2-16)。
    按从近到远 (前到后) 顺序逐层施加深度相关高斯散焦核，生成连续对焦位置的聚焦堆栈图像。

    Args:
        clear_image: (H, W) 或 (H, W, 3) 清晰场景图
        layer_masks: 从前到后排列的 N 个清晰表面掩码 a_n^c
        layer_depths: 各表面深度 d_n in [0, 1]
        focus_depths: 镜头扫描对焦深度序列
        defocus_scale: 散焦模糊尺度系数 (sigma_n = defocus_scale * |d_n - d_focus|)

    Returns:
        List[np.ndarray]: 每个对焦深度对应的散焦合成图像
    """
    is_uint8 = clear_image.dtype == np.uint8
    img = clear_image.astype(np.float32) / 255.0 if is_uint8 else clear_image.astype(np.float32)

    surfaces_c = []
    alphas_c = []
    for mask in layer_masks:
        a = (mask.astype(np.float32) > 0.5).astype(np.float32)
        if a.ndim == 3:
            a = a[:, :, 0]
        alphas_c.append(a)
        a_exp = a[:, :, None] if img.ndim == 3 else a
        surfaces_c.append(a_exp * img)

    stack: List[np.ndarray] = []
    for d_f in focus_depths:
        accum_alpha = np.zeros_like(alphas_c[0], dtype=np.float32)
        out = np.zeros_like(img, dtype=np.float32)
        for s_c, a_c, d_n in zip(surfaces_c, alphas_c, layer_depths):
            sigma = defocus_scale * abs(float(d_n) - float(d_f))
            if sigma > 0.25:
                ksize = int(2 * round(2.5 * sigma) + 1)
                ksize = max(3, min(ksize, 25))
                a_0 = np.clip(gaussian_blur_2d(a_c, ksize=ksize, sigma=sigma), 0.0, 1.0)
                s_n = gaussian_blur_2d(s_c, ksize=ksize, sigma=sigma)
            else:
                a_0 = a_c
                s_n = s_c

            # 式 (2-15) & (2-16): 前方累积遮挡补集 (1 - sum_{t=0}^{n-1} a_t)
            transmittance = np.clip(1.0 - accum_alpha, 0.0, 1.0)
            t_exp = transmittance[:, :, None] if img.ndim == 3 else transmittance
            out += t_exp * s_n
            accum_alpha = np.clip(accum_alpha + a_0 * transmittance, 0.0, 1.0)

        out = np.clip(out, 0.0, 1.0)
        if is_uint8:
            out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        stack.append(out)
    return stack


class AlphaMatteDefocusModel:
    """alpha-Matte 边界散焦扩散模型面向对象封装。"""

    def __init__(
        self,
        ksize_choices: Sequence[int] = DEFAULT_KERNEL_SIZES,
        sigma_choices: Sequence[float] = DEFAULT_SIGMAS,
        seed: Optional[int] = None,
    ) -> None:
        self.ksize_choices = tuple(ksize_choices)
        self.sigma_choices = tuple(sigma_choices)
        self.rng = np.random.default_rng(seed)

    def synthesize_pair(
        self,
        clear_image: np.ndarray,
        saliency_mask: np.ndarray,
        ksize: Optional[int] = None,
        sigma: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return generate_multifocus_pair(
            clear_image=clear_image,
            saliency_mask=saliency_mask,
            ksize=ksize,
            sigma=sigma,
            ksize_choices=self.ksize_choices,
            sigma_choices=self.sigma_choices,
            rng=self.rng,
        )
