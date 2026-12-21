"""
端到端脉冲聚焦堆栈双聚焦搜索与多聚焦融合重建命令行工具

输入一段完整的脉冲聚焦堆栈 (.dat / .npy / .npz，如 6000 帧)，自动执行:
    1. 全局 ROI 脉冲离散度搜索 -> pos_1
    2. SDBD-Net 脉冲散焦区域检测 -> 聚焦掩码 M_F
    3. ROI-A (M_F) 与 ROI-B (1 - M_F) 双聚焦精细搜索 -> pos_2, pos_3
    4. MFSPCS-Net 端到端多聚焦脉冲融合重建 -> 全聚焦清晰图像

使用示例:
    python scripts/run_dual_focus_pipeline.py \
        --spike-stack ./data/focus_stack_01.dat \
        --sdbd-ckpt ./checkpoints/sdbd_net/best.pth \
        --mfspcs-ckpt ./checkpoints/mfspcs_net/best.pth \
        --output-dir ./outputs/dual_focus_run
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

from spike_mff.core.spike_io import load_spike_file
from spike_mff.pipeline import DualFocusConfig, DualFocusPipeline


def _load_models(sdbd_ckpt: str, mfspcs_ckpt: str, spike_length: int, device: str):
    sdbd_model = None
    mfspcs_model = None
    if sdbd_ckpt or mfspcs_ckpt:
        import torch
        from spike_mff.models import MFSPCSNet, SDBDNet

        if sdbd_ckpt:
            sdbd_model = SDBDNet(spike_length=spike_length).to(device)
            st = torch.load(sdbd_ckpt, map_location=device)
            sdbd_model.load_state_dict(st.get("model", st), strict=True)
            sdbd_model.eval()
        if mfspcs_ckpt:
            mfspcs_model = MFSPCSNet(spike_length=spike_length).to(device)
            st = torch.load(mfspcs_ckpt, map_location=device)
            mfspcs_model.load_state_dict(st.get("model", st), strict=True)
            mfspcs_model.eval()
    return sdbd_model, mfspcs_model


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end Dual-Focus Search & Multi-Focus Spike Fusion")
    parser.add_argument("--spike-stack", type=str, required=True, help="输入脉冲聚焦堆栈文件 (.dat/.npy/.npz)")
    parser.add_argument("--height", type=int, default=250)
    parser.add_argument("--width", type=int, default=400)
    parser.add_argument("--window-size", type=int, default=50, help="脉冲离散度窗口长度 (40/50/80)")
    parser.add_argument("--stride", type=int, default=50, help="滑动步长")
    parser.add_argument("--spike-length", type=int, default=41, help="送入 SDBD/MFSPCS 网络的脉冲长度 (41 或 21)")
    parser.add_argument("--sdbd-ckpt", type=str, default="", help="SDBD-Net 权重路径 (留空时使用梯度占位模式)")
    parser.add_argument("--mfspcs-ckpt", type=str, default="", help="MFSPCS-Net 权重路径 (留空时使用加权 TFP 占位模式)")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=str, default="./outputs/dual_focus_run")
    args = parser.parse_args()

    stack = load_spike_file(args.spike_stack, height=args.height, width=args.width)
    print(f"[Pipeline] Loaded spike focus stack: shape={stack.shape}, dtype={stack.dtype}")

    sdbd_model, mfspcs_model = _load_models(args.sdbd_ckpt, args.mfspcs_ckpt, args.spike_length, args.device)
    cfg = DualFocusConfig(
        search_window_size=args.window_size,
        search_stride=args.stride,
        spike_length=args.spike_length,
        device=args.device,
    )
    pipe = DualFocusPipeline(config=cfg, sdbd_model=sdbd_model, mfspcs_model=mfspcs_model)
    result = pipe.run(stack)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _save_u8(arr: np.ndarray, fname: str) -> None:
        Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8)).save(out_dir / fname)

    _save_u8(result.tfp_global, "01_global_focus_tfp.png")
    _save_u8(result.focus_mask_prob, "02_sdbd_focus_mask_prob.png")
    _save_u8(result.focus_mask_bin.astype(np.float32), "03_sdbd_focus_mask_bin.png")
    _save_u8(result.tfp_roi_a, "04_roi_a_focus_tfp.png")
    _save_u8(result.tfp_roi_b, "05_roi_b_focus_tfp.png")
    _save_u8(result.fused_image, "06_mfspcs_fused.png")

    summary = {
        "pos_global": result.pos_global,
        "pos_roi_a": result.pos_roi_a,
        "pos_roi_b": result.pos_roi_b,
        "timings_ms": result.timings_ms,
        "window_centers": result.window_centers.tolist(),
        "curve_global": result.curve_global.tolist(),
        "curve_roi_a": result.curve_roi_a.tolist(),
        "curve_roi_b": result.curve_roi_b.tolist(),
    }
    (out_dir / "dual_focus_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[Pipeline Done] pos_global={result.pos_global}, pos_roi_a={result.pos_roi_a}, "
        f"pos_roi_b={result.pos_roi_b}, total={result.timings_ms['total_ms']:.1f} ms"
    )
    print(f"[Saved] Outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
