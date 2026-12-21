"""
脉冲图像重建质量与散焦分割质量评价指标 (对应论文 2.6.2 节, 表 3-4, 表 3-5, 第 4 章)

包含:
1. 有参考脉冲重建评价指标 (4 项): PSNR (↑), SSIM (↑), MSE (↓), LPIPS (↓)
2. 无参考脉冲重建评价指标 (4 项): NIQE (↓), BRISQUE (↓), PIQE (↓), CLIP-IQA (↑)
   (若环境已安装 pyiqa 则调用标准权威实现，未安装时给出清晰提示并返回 None 占位)
3. 脉冲散焦区域检测分割指标 (SDBD-Net): IoU, F1/Dice, MAE, Accuracy
"""

from typing import Dict, Optional
import math
import numpy as np

from spike_mff.simulator.alpha_matte import gaussian_blur_2d


def _to_float01(img: np.ndarray) -> np.ndarray:
    arr = img.astype(np.float64)
    if arr.ndim == 3:
        arr = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    if arr.max() > 1.0 + 1e-6:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def compute_mse(pred: np.ndarray, gt: np.ndarray) -> float:
    p = _to_float01(pred)
    g = _to_float01(gt)
    return float(np.mean((p - g) ** 2))


def compute_psnr(pred: np.ndarray, gt: np.ndarray, data_range: float = 1.0) -> float:
    mse = compute_mse(pred, gt)
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10((data_range * data_range) / mse))


def compute_ssim(pred: np.ndarray, gt: np.ndarray, data_range: float = 1.0) -> float:
    p = _to_float01(pred)
    g = _to_float01(gt)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu1 = gaussian_blur_2d(p, ksize=11, sigma=1.5).astype(np.float64)
    mu2 = gaussian_blur_2d(g, ksize=11, sigma=1.5).astype(np.float64)
    s1 = np.maximum(gaussian_blur_2d(p * p, ksize=11, sigma=1.5).astype(np.float64) - mu1 * mu1, 0.0)
    s2 = np.maximum(gaussian_blur_2d(g * g, ksize=11, sigma=1.5).astype(np.float64) - mu2 * mu2, 0.0)
    s12 = gaussian_blur_2d(p * g, ksize=11, sigma=1.5).astype(np.float64) - mu1 * mu2

    ssim_map = ((2.0 * mu1 * mu2 + c1) * (2.0 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2) + 1e-12)
    return float(np.mean(ssim_map))


def compute_lpips(pred: np.ndarray, gt: np.ndarray, net: str = "alex", device: str = "cpu") -> Optional[float]:
    """
    计算感知相似性指标 LPIPS (↓)。需安装 torch 与 lpips (pip install lpips)。
    """
    try:
        import torch
        import lpips  # type: ignore
    except ImportError:
        return None

    p = _to_float01(pred).astype(np.float32)
    g = _to_float01(gt).astype(np.float32)
    # 转为 3 通道 [-1, 1] 张量
    tp = torch.from_numpy(p)[None, None].repeat(1, 3, 1, 1).to(device) * 2.0 - 1.0
    tg = torch.from_numpy(g)[None, None].repeat(1, 3, 1, 1).to(device) * 2.0 - 1.0
    loss_fn = lpips.LPIPS(net=net).to(device).eval()
    with torch.no_grad():
        val = loss_fn(tp, tg).item()
    return float(val)


def compute_no_reference_metrics(
    image: np.ndarray,
    device: str = "cpu",
) -> Dict[str, Optional[float]]:
    """
    计算论文表 3-4 中的 4 项无参考图像质量指标:
        NIQE (↓), BRISQUE (↓), PIQE (↓), CLIP-IQA (↑)
    当安装 pyiqa 库时自动调用对应官方模型；未安装时返回 None 并保留接口。
    """
    results: Dict[str, Optional[float]] = {
        "NIQE": None,
        "BRISQUE": None,
        "PIQE": None,
        "CLIP-IQA": None,
    }
    try:
        import torch
        import pyiqa  # type: ignore
    except ImportError:
        return results

    img = _to_float01(image).astype(np.float32)
    tensor = torch.from_numpy(img)[None, None].repeat(1, 3, 1, 1).to(device)

    name_map = {
        "NIQE": "niqe",
        "BRISQUE": "brisque",
        "PIQE": "piqe",
        "CLIP-IQA": "clipiqa",
    }
    for disp_name, metric_key in name_map.items():
        try:
            scorer = pyiqa.create_metric(metric_key, device=device)
            with torch.no_grad():
                results[disp_name] = float(scorer(tensor).item())
        except Exception:
            results[disp_name] = None
    return results


def compute_segmentation_metrics(
    pred_prob: np.ndarray,
    gt_mask: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """计算 SDBD-Net 脉冲散焦区域检测指标: IoU, Dice/F1, MAE, Accuracy。"""
    p = _to_float01(pred_prob)
    g = (_to_float01(gt_mask) >= 0.5).astype(np.float64)
    p_bin = (p >= threshold).astype(np.float64)

    inter = float(np.sum(p_bin * g))
    union = float(np.sum(np.clip(p_bin + g, 0.0, 1.0)))
    iou = inter / max(union, 1e-12)
    dice = (2.0 * inter) / max(float(np.sum(p_bin) + np.sum(g)), 1e-12)
    mae = float(np.mean(np.abs(p - g)))
    acc = float(np.mean(p_bin == g))
    return {"IoU": iou, "Dice": dice, "MAE": mae, "Accuracy": acc}
