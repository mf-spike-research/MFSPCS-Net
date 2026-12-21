"""
脉冲聚焦堆栈双聚焦搜索与多聚焦融合重建完整流水线

算法流程:
1. 全局粗聚焦搜索:
   设置 ROI = Global，利用脉冲离散度评估完整脉冲聚焦堆栈，定位全局最佳聚焦位置 pos_1，
   并提取长度为 K (默认 41) 的脉冲子序列 S_1。
2. 脉冲散焦区域检测:
   将 S_1 送入 SDBD-Net，生成聚焦区域分割掩码 M_F in {0, 1}^{H x W}。
3. ROI-A (前景/区域 A) 精细聚焦搜索:
   将 ROI 设置为 M_F，重新评估脉冲聚焦堆栈，找到最佳聚焦位置 pos_2，提取子序列 S_{T1}。
4. ROI-B (背景/区域 B) 精细聚焦搜索:
   对 M_F 像素级取反得到 M_B = 1 - M_F，重新评估脉冲聚焦堆栈，找到最佳位置 pos_3，提取子序列 S_{T2}。
5. 端到端多聚焦脉冲融合重建:
   将 (S_{T1}, S_{T2}) 送入 MFSPCS-Net，直接输出全聚焦清晰灰度图 I_fused。
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple
import time
import numpy as np

from spike_mff.core.focus_measure import evaluate_focus_stack
from spike_mff.core.reconstruction import reconstruct_tfp
from spike_mff.core.spike_io import extract_window


@dataclass
class DualFocusConfig:
    """双聚焦搜索与融合重建参数配置。"""

    search_window_size: int = 50        # 脉冲离散度评价窗口大小 (40 / 50 / 80)
    search_stride: int = 50             # 脉冲离散度窗口滑动步长
    spike_length: int = 41              # 送入 SDBD-Net 与 MFSPCS-Net 的脉冲长度 (静态 41, 运动 21)
    mask_threshold: float = 0.5         # SDBD-Net 概率掩码二值化阈值
    device: str = "cpu"                 # PyTorch 推理设备 ("cuda" / "cpu")


@dataclass
class DualFocusResult:
    """双聚焦搜索与多聚焦融合重建全流程输出结果。"""

    window_centers: np.ndarray
    curve_global: np.ndarray
    curve_roi_a: np.ndarray
    curve_roi_b: np.ndarray
    pos_global: int
    pos_roi_a: int
    pos_roi_b: int
    focus_mask_prob: np.ndarray         # (H, W) float32 in [0, 1]
    focus_mask_bin: np.ndarray          # (H, W) uint8 in {0, 1}
    spike_roi_a: np.ndarray             # (K, H, W)
    spike_roi_b: np.ndarray             # (K, H, W)
    tfp_global: np.ndarray              # (H, W) float32 in [0, 1]
    tfp_roi_a: np.ndarray               # (H, W) float32 in [0, 1]
    tfp_roi_b: np.ndarray               # (H, W) float32 in [0, 1]
    fused_image: np.ndarray             # (H, W) float32 in [0, 1]
    timings_ms: Dict[str, float] = field(default_factory=dict)


class DualFocusPipeline:
    """
    脉冲聚焦堆栈双聚焦搜索与多聚焦融合重建流水线。
    支持直接传入 PyTorch 模型 (SDBDNet / MFSPCSNet) 或自定义 ONNX/推理回调函数。
    """

    def __init__(
        self,
        config: Optional[DualFocusConfig] = None,
        sdbd_model: Optional[object] = None,
        mfspcs_model: Optional[object] = None,
        sdbd_infer_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        mfspcs_infer_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    ) -> None:
        self.cfg = config or DualFocusConfig()
        self.sdbd_model = sdbd_model
        self.mfspcs_model = mfspcs_model
        self.sdbd_infer_fn = sdbd_infer_fn
        self.mfspcs_infer_fn = mfspcs_infer_fn

    def _eval_focus(
        self,
        spike_stack: np.ndarray,
        roi_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        return evaluate_focus_stack(
            spike_stack,
            window_size=self.cfg.search_window_size,
            stride=self.cfg.search_stride,
            roi_mask=roi_mask,
        )

    def _predict_defocus_mask(self, spike_sub: np.ndarray) -> np.ndarray:
        """执行 SDBD-Net 推理，返回 (H, W) float32 概率图 in [0, 1]。"""
        if self.sdbd_infer_fn is not None:
            prob = self.sdbd_infer_fn(spike_sub)
            return np.clip(prob.astype(np.float32), 0.0, 1.0)

        if self.sdbd_model is not None:
            import torch

            self.sdbd_model.eval()
            with torch.no_grad():
                inp = torch.from_numpy(spike_sub.astype(np.float32))[None].to(self.cfg.device)
                out = self.sdbd_model(inp)
                return np.clip(out.squeeze().detach().cpu().numpy().astype(np.float32), 0.0, 1.0)

        # 未加载权重时的无模型回退占位逻辑 (基于 TFP 局部梯度清晰度粗估计，便于纯代码联调)
        tfp = reconstruct_tfp(spike_sub)
        gy, gx = np.gradient(tfp)
        grad_mag = np.sqrt(gx * gx + gy * gy)
        thresh = float(np.median(grad_mag))
        prob = 1.0 / (1.0 + np.exp(-12.0 * (grad_mag - thresh)))
        return prob.astype(np.float32)

    def _fuse_spikes(self, spike_a: np.ndarray, spike_b: np.ndarray, mask_a: np.ndarray) -> np.ndarray:
        """执行 MFSPCS-Net 端到端多聚焦融合重建，返回 (H, W) float32 灰度图 in [0, 1]。"""
        if self.mfspcs_infer_fn is not None:
            fused = self.mfspcs_infer_fn(spike_a, spike_b)
            return np.clip(fused.astype(np.float32), 0.0, 1.0)

        if self.mfspcs_model is not None:
            import torch

            self.mfspcs_model.eval()
            with torch.no_grad():
                ta = torch.from_numpy(spike_a.astype(np.float32))[None].to(self.cfg.device)
                tb = torch.from_numpy(spike_b.astype(np.float32))[None].to(self.cfg.device)
                out = self.mfspcs_model(ta, tb)
                return np.clip(out.squeeze().detach().cpu().numpy().astype(np.float32), 0.0, 1.0)

        # 未加载模型权重时的加权 TFP 占位回退 (仅用于联调预览)
        tfp_a = reconstruct_tfp(spike_a)
        tfp_b = reconstruct_tfp(spike_b)
        m = mask_a.astype(np.float32)
        return np.clip(m * tfp_a + (1.0 - m) * tfp_b, 0.0, 1.0)

    def run(self, spike_stack: np.ndarray) -> DualFocusResult:
        """对输入的完整脉冲聚焦堆栈 (T_total, H, W) 执行完整双聚焦搜索与融合重建。"""
        timings: Dict[str, float] = {}
        t_start_all = time.perf_counter()

        # Step 1: 全局 ROI 初始聚焦搜索 -> pos_1
        t0 = time.perf_counter()
        centers, curve_global, pos_global = self._eval_focus(spike_stack, roi_mask=None)
        spike_global = extract_window(spike_stack, pos_global, window_length=self.cfg.spike_length)
        timings["global_focus_ms"] = (time.perf_counter() - t0) * 1000.0

        # Step 2: SDBD-Net 散焦区域检测 -> 聚焦区域掩码 M_F
        t0 = time.perf_counter()
        mask_prob = self._predict_defocus_mask(spike_global)
        mask_bin = (mask_prob >= self.cfg.mask_threshold).astype(np.uint8)
        if mask_bin.sum() == 0 or mask_bin.sum() == mask_bin.size:
            median_val = float(np.median(mask_prob))
            mask_bin = (mask_prob >= median_val).astype(np.uint8)
        timings["sdbd_seg_ms"] = (time.perf_counter() - t0) * 1000.0

        # Step 3: ROI-A (M_F) 聚焦搜索 -> pos_2
        t0 = time.perf_counter()
        _, curve_roi_a, pos_roi_a = self._eval_focus(spike_stack, roi_mask=mask_bin)
        spike_roi_a = extract_window(spike_stack, pos_roi_a, window_length=self.cfg.spike_length)
        timings["roi_a_focus_ms"] = (time.perf_counter() - t0) * 1000.0

        # Step 4: ROI-B (1 - M_F) 互补区域聚焦搜索 -> pos_3
        t0 = time.perf_counter()
        inv_mask = (1 - mask_bin).astype(np.uint8)
        _, curve_roi_b, pos_roi_b = self._eval_focus(spike_stack, roi_mask=inv_mask)
        spike_roi_b = extract_window(spike_stack, pos_roi_b, window_length=self.cfg.spike_length)
        timings["roi_b_focus_ms"] = (time.perf_counter() - t0) * 1000.0

        # Step 5: MFSPCS-Net 端到端多聚焦脉冲融合重建
        t0 = time.perf_counter()
        fused_image = self._fuse_spikes(spike_roi_a, spike_roi_b, mask_prob)
        timings["mfspcs_fusion_ms"] = (time.perf_counter() - t0) * 1000.0

        timings["total_ms"] = (time.perf_counter() - t_start_all) * 1000.0

        return DualFocusResult(
            window_centers=centers,
            curve_global=curve_global,
            curve_roi_a=curve_roi_a,
            curve_roi_b=curve_roi_b,
            pos_global=pos_global,
            pos_roi_a=pos_roi_a,
            pos_roi_b=pos_roi_b,
            focus_mask_prob=mask_prob,
            focus_mask_bin=mask_bin,
            spike_roi_a=spike_roi_a,
            spike_roi_b=spike_roi_b,
            tfp_global=reconstruct_tfp(spike_global),
            tfp_roi_a=reconstruct_tfp(spike_roi_a),
            tfp_roi_b=reconstruct_tfp(spike_roi_b),
            fused_image=fused_image,
            timings_ms=timings,
        )
