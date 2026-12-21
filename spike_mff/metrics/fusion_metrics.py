"""
多聚焦图像融合 8 项客观评价指标 (对应论文 2.6.2 节, 表 3-1 ~ 表 3-3, 表 5-2)

按照 Liu et al. (TPAMI 2012) 分类体系实现每类 2 项指标:
1. 基于信息论:
   - Q_MI   (↑): 归一化互信息指标 (Normalized Mutual Information)
   - Q_NCIE (↑): 非线性相关信息熵 (论文中写作 Q_NICE)
2. 基于图像特征:
   - Q_G    (↑): 基于梯度的边缘保持指标 Q^{AB/F} (Petrovic & Xydeas)
   - N_abf  (↓): 基于融合噪声与伪影评估的指标 (Shreyamsha Kumar)
3. 基于结构相似性:
   - Q_E    (↑): 边缘加权结构相似性指标 (Piella & Heijmans)
   - Q_Y    (↑): 局部结构相似性融合指标 (Yang et al.)
4. 基于人类视觉感知:
   - VIF    (↑): 多尺度视觉保真度融合指标 (VIFF, Han et al.)
   - Q_CB   (↑): 基于视觉对比度敏感特性的指标 (Chen & Blum)
"""

from typing import Dict, Tuple
import math
import numpy as np

from spike_mff.simulator.alpha_matte import gaussian_blur_2d


def _to_gray_float255(img: np.ndarray) -> np.ndarray:
    arr = img.astype(np.float64)
    if arr.ndim == 3:
        arr = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    if arr.max() <= 1.0 + 1e-6:
        arr = arr * 255.0
    return np.clip(arr, 0.0, 255.0)


def _sobel_xy(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    p = np.pad(img, ((1, 1), (1, 1)), mode="reflect")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    return gx, gy


def _joint_hist_entropy(x_u8: np.ndarray, y_u8: np.ndarray, bins: int = 256) -> Tuple[float, float, float]:
    h2d, _, _ = np.histogram2d(x_u8.ravel(), y_u8.ravel(), bins=bins, range=[[0, bins], [0, bins]])
    pxy = h2d / max(h2d.sum(), 1.0)
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)

    hx = -float(np.sum(px[px > 0] * np.log2(px[px > 0])))
    hy = -float(np.sum(py[py > 0] * np.log2(py[py > 0])))
    hxy = -float(np.sum(pxy[pxy > 0] * np.log2(pxy[pxy > 0])))
    return hx, hy, hxy


def _box_filter(img: np.ndarray, win: int = 8) -> np.ndarray:
    """基于积分图的 O(1) 滑动窗口均值滤波。"""
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    p = np.pad(img, ((pad_l, pad_r), (pad_l, pad_r)), mode="reflect")
    ii = np.pad(p, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    h, w = img.shape
    s = ii[win : win + h, win : win + w] - ii[:h, win : win + w] - ii[win : win + h, :w] + ii[:h, :w]
    return s / float(win * win)


def _local_stats(x: np.ndarray, y: np.ndarray, win: int = 8) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mx = _box_filter(x, win)
    my = _box_filter(y, win)
    vx = np.maximum(_box_filter(x * x, win) - mx * mx, 0.0)
    vy = np.maximum(_box_filter(y * y, win) - my * my, 0.0)
    cxy = _box_filter(x * y, win) - mx * my
    return mx, my, vx, vy, cxy


def _local_ssim_map(x: np.ndarray, y: np.ndarray, win: int = 7, c1: float = (0.01 * 255) ** 2, c2: float = (0.03 * 255) ** 2) -> np.ndarray:
    mx, my, vx, vy, cxy = _local_stats(x, y, win)
    num = (2.0 * mx * my + c1) * (2.0 * cxy + c2)
    den = (mx * mx + my * my + c1) * (vx + vy + c2)
    return num / (den + 1e-12)


# ------------------------------------------------------------------------------
# 1. Q_MI: 归一化互信息 (↑)
# ------------------------------------------------------------------------------
def metric_q_mi(img_a: np.ndarray, img_b: np.ndarray, fused: np.ndarray) -> float:
    a = np.round(_to_gray_float255(img_a)).astype(np.uint8)
    b = np.round(_to_gray_float255(img_b)).astype(np.uint8)
    f = np.round(_to_gray_float255(fused)).astype(np.uint8)

    ha, hf, haf = _joint_hist_entropy(a, f)
    hb, _, hbf = _joint_hist_entropy(b, f)
    mi_af = max(0.0, ha + hf - haf)
    mi_bf = max(0.0, hb + hf - hbf)
    return float(2.0 * (mi_af / max(ha + hf, 1e-12) + mi_bf / max(hb + hf, 1e-12)) * 0.5)


# ------------------------------------------------------------------------------
# 2. Q_NCIE (论文中称 Q_NICE): 非线性相关信息熵 (↑)
# ------------------------------------------------------------------------------
def metric_q_ncie(img_a: np.ndarray, img_b: np.ndarray, fused: np.ndarray) -> float:
    a = np.round(_to_gray_float255(img_a)).astype(np.uint8)
    b = np.round(_to_gray_float255(img_b)).astype(np.uint8)
    f = np.round(_to_gray_float255(fused)).astype(np.uint8)

    def _ncc(x: np.ndarray, y: np.ndarray) -> float:
        hx, hy, hxy = _joint_hist_entropy(x, y, bins=256)
        # 按 256 为底的对数换底: log_256(p) = log2(p) / 8
        hx_b = hx / 8.0
        hy_b = hy / 8.0
        hxy_b = hxy / 8.0
        return float(np.clip(hx_b + hy_b - hxy_b, 0.0, 1.0))

    r_ab = _ncc(a, b)
    r_af = _ncc(a, f)
    r_bf = _ncc(b, f)

    mat = np.array(
        [[1.0, r_ab, r_af], [r_ab, 1.0, r_bf], [r_af, r_bf, 1.0]],
        dtype=np.float64,
    )
    eigvals = np.linalg.eigvalsh(mat)
    eigvals = np.maximum(eigvals, 1e-12)
    norm_eigs = eigvals / 3.0
    hr = -float(np.sum(norm_eigs * (np.log(norm_eigs) / math.log(256.0))))
    return float(1.0 - hr)


# ------------------------------------------------------------------------------
# 3. Q_G (Q^{AB/F}): 基于梯度的融合指标 (↑)
# ------------------------------------------------------------------------------
def _gradient_preservation(img_a: np.ndarray, img_b: np.ndarray, fused: np.ndarray):
    a = _to_gray_float255(img_a)
    b = _to_gray_float255(img_b)
    f = _to_gray_float255(fused)

    gax, gay = _sobel_xy(a)
    gbx, gby = _sobel_xy(b)
    gfx, gfy = _sobel_xy(f)

    ga = np.sqrt(gax * gax + gay * gay)
    gb = np.sqrt(gbx * gbx + gby * gby)
    gf = np.sqrt(gfx * gfx + gfy * gfy)

    aa = np.arctan2(gay, gax + 1e-12)
    ab = np.arctan2(gby, gbx + 1e-12)
    af = np.arctan2(gfy, gfx + 1e-12)

    def _edge_q(gs: np.ndarray, ang_s: np.ndarray):
        # 相对梯度强度
        g_rel = np.where(gs > gf, gf / (gs + 1e-12), gs / (gf + 1e-12))
        g_rel = np.where((gs == 0) & (gf == 0), 0.0, g_rel)
        # 方向保留度
        a_rel = 1.0 - np.abs(ang_s - af) / (math.pi / 2.0)
        a_rel = np.clip(a_rel, 0.0, 1.0)
        # Sigmoid 感知映射 (Petrovic 标准常数)
        qg = 0.9994 / (1.0 + np.exp(-15.0 * (g_rel - 0.5)))
        qa = 0.9879 / (1.0 + np.exp(-22.0 * (a_rel - 0.8)))
        return qg * qa

    qaf = _edge_q(ga, aa)
    qbf = _edge_q(gb, ab)
    return ga, gb, gf, qaf, qbf


def metric_q_g(img_a: np.ndarray, img_b: np.ndarray, fused: np.ndarray) -> float:
    ga, gb, _, qaf, qbf = _gradient_preservation(img_a, img_b, fused)
    num = float(np.sum(qaf * ga + qbf * gb))
    den = float(np.sum(ga + gb)) + 1e-12
    return num / den


# ------------------------------------------------------------------------------
# 4. N^{abf}: 基于噪声与伪影评估的融合指标 (↓)
# ------------------------------------------------------------------------------
def metric_n_abf(img_a: np.ndarray, img_b: np.ndarray, fused: np.ndarray) -> float:
    ga, gb, gf, qaf, qbf = _gradient_preservation(img_a, img_b, fused)
    # 融合图中梯度大于两张源图之处视为潜在伪影/噪声引入区域
    am = np.where((gf > ga) & (gf > gb), 1.0, 0.0)
    num = float(np.sum(am * ((1.0 - qaf) * ga + (1.0 - qbf) * gb)))
    den = float(np.sum(ga + gb)) + 1e-12
    return num / den


# ------------------------------------------------------------------------------
# 5. Q_E: Piella 边缘依赖结构相似性指标 (↑)
# ------------------------------------------------------------------------------
def _piella_qw(a: np.ndarray, b: np.ndarray, f: np.ndarray, win: int = 8) -> float:
    _, _, va, vf, caf = _local_stats(a, f, win)
    _, _, vb, _, cbf = _local_stats(b, f, win)
    q_af = _local_ssim_map(a, f, win=win)
    q_bf = _local_ssim_map(b, f, win=win)

    sa = va
    sb = vb
    lam = sa / (sa + sb + 1e-12)
    c_w = np.maximum(sa, sb)
    c_sum = float(np.sum(c_w)) + 1e-12
    return float(np.sum(c_w * (lam * q_af + (1.0 - lam) * q_bf)) / c_sum)


def metric_q_e(img_a: np.ndarray, img_b: np.ndarray, fused: np.ndarray, alpha: float = 1.0) -> float:
    a = _to_gray_float255(img_a)
    b = _to_gray_float255(img_b)
    f = _to_gray_float255(fused)

    qw = max(_piella_qw(a, b, f), 0.0)
    gax, gay = _sobel_xy(a)
    gbx, gby = _sobel_xy(b)
    gfx, gfy = _sobel_xy(f)
    ea = np.sqrt(gax * gax + gay * gay)
    eb = np.sqrt(gbx * gbx + gby * gby)
    ef = np.sqrt(gfx * gfx + gfy * gfy)
    qw_edge = max(_piella_qw(ea, eb, ef), 0.0)

    return float((qw ** (1.0 - 0.5 * alpha)) * (qw_edge ** (0.5 * alpha)))


# ------------------------------------------------------------------------------
# 6. Q_Y: Yang 结构相似性融合指标 (↑)
# ------------------------------------------------------------------------------
def metric_q_y(img_a: np.ndarray, img_b: np.ndarray, fused: np.ndarray, win: int = 7) -> float:
    a = _to_gray_float255(img_a)
    b = _to_gray_float255(img_b)
    f = _to_gray_float255(fused)

    ssim_ab = _local_ssim_map(a, b, win=win)
    ssim_af = _local_ssim_map(a, f, win=win)
    ssim_bf = _local_ssim_map(b, f, win=win)

    _, _, va, _, _ = _local_stats(a, b, win=win)
    _, _, vb, _, _ = _local_stats(b, a, win=win)
    lam = va / (va + vb + 1e-12)

    q_map = np.where(
        ssim_ab >= 0.75,
        lam * ssim_af + (1.0 - lam) * ssim_bf,
        np.maximum(ssim_af, ssim_bf),
    )
    return float(np.mean(q_map))


# ------------------------------------------------------------------------------
# 7. VIF (VIFF): 多尺度视觉信息保真度指标 (↑)
# ------------------------------------------------------------------------------
def _vif_single_pair(ref: np.ndarray, dist: np.ndarray, num_scales: int = 4, sigma_nsq: float = 2.0) -> float:
    num_total = 0.0
    den_total = 0.0
    r = ref.astype(np.float64)
    d = dist.astype(np.float64)

    for scale in range(num_scales):
        if scale > 0:
            r = gaussian_blur_2d(r, ksize=5, sigma=1.0).astype(np.float64)[::2, ::2]
            d = gaussian_blur_2d(d, ksize=5, sigma=1.0).astype(np.float64)[::2, ::2]
        if min(r.shape) < 8:
            break

        ksize = 2 * (4 - scale) + 1
        sigma = ksize / 5.0
        mu_r = gaussian_blur_2d(r, ksize=ksize, sigma=sigma).astype(np.float64)
        mu_d = gaussian_blur_2d(d, ksize=ksize, sigma=sigma).astype(np.float64)

        var_r = np.maximum(gaussian_blur_2d(r * r, ksize=ksize, sigma=sigma).astype(np.float64) - mu_r * mu_r, 0.0)
        var_d = np.maximum(gaussian_blur_2d(d * d, ksize=ksize, sigma=sigma).astype(np.float64) - mu_d * mu_d, 0.0)
        cov_rd = gaussian_blur_2d(r * d, ksize=ksize, sigma=sigma).astype(np.float64) - mu_r * mu_d

        g = cov_rd / (var_r + 1e-10)
        sv_sq = np.maximum(var_d - g * cov_rd, 0.0)
        g = np.where(var_r < 1e-10, 0.0, g)
        sv_sq = np.where(var_r < 1e-10, var_d, sv_sq)
        g = np.maximum(g, 0.0)

        num_total += float(np.sum(np.log10(1.0 + (g * g * var_r) / (sv_sq + sigma_nsq))))
        den_total += float(np.sum(np.log10(1.0 + var_r / sigma_nsq)))

    return num_total / max(den_total, 1e-12)


def metric_vif(img_a: np.ndarray, img_b: np.ndarray, fused: np.ndarray) -> float:
    a = _to_gray_float255(img_a)
    b = _to_gray_float255(img_b)
    f = _to_gray_float255(fused)
    return float(_vif_single_pair(a, f) + _vif_single_pair(b, f))


# ------------------------------------------------------------------------------
# 8. Q_CB: Chen-Blum 人类视觉感知融合指标 (↑)
# ------------------------------------------------------------------------------
def metric_q_cb(img_a: np.ndarray, img_b: np.ndarray, fused: np.ndarray) -> float:
    a = _to_gray_float255(img_a) / 255.0
    b = _to_gray_float255(img_b) / 255.0
    f = _to_gray_float255(fused) / 255.0

    def _local_contrast(x: np.ndarray) -> np.ndarray:
        # DoG 局部对比度模拟人类视觉对比度敏感函数 (CSF)
        c_center = gaussian_blur_2d(x, ksize=5, sigma=1.0).astype(np.float64)
        c_surround = gaussian_blur_2d(x, ksize=9, sigma=2.0).astype(np.float64)
        contrast = np.abs(c_center - c_surround) / (c_surround + 0.05)
        # 对比度掩蔽非线性响应
        p, q, z, t = 3.0, 2.0, 2.0, 1.0
        return (t * (contrast ** p)) / (contrast ** q + z)

    ca = _local_contrast(a)
    cb = _local_contrast(b)
    cf = _local_contrast(f)

    def _contrast_preserve(cs: np.ndarray) -> np.ndarray:
        return np.where(cs < cf, cs / (cf + 1e-12), cf / (cs + 1e-12))

    qaf = _contrast_preserve(ca)
    qbf = _contrast_preserve(cb)

    lam_a = (ca * ca) / (ca * ca + cb * cb + 1e-12)
    lam_b = 1.0 - lam_a
    return float(np.mean(lam_a * qaf + lam_b * qbf))


def evaluate_all_fusion_metrics(
    img_a: np.ndarray,
    img_b: np.ndarray,
    fused: np.ndarray,
) -> Dict[str, float]:
    """一次计算论文中全部 8 项多聚焦图像融合客观评价指标。"""
    return {
        "Q_MI": metric_q_mi(img_a, img_b, fused),
        "Q_NICE": metric_q_ncie(img_a, img_b, fused),
        "Q_G": metric_q_g(img_a, img_b, fused),
        "N_abf": metric_n_abf(img_a, img_b, fused),
        "Q_E": metric_q_e(img_a, img_b, fused),
        "Q_Y": metric_q_y(img_a, img_b, fused),
        "VIF": metric_vif(img_a, img_b, fused),
        "Q_CB": metric_q_cb(img_a, img_b, fused),
    }
