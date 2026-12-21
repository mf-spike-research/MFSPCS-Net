"""
MFSPCS-Net 定量与定性评估脚本 (对应论文第 3 章 3.5.2 & 3.5.3 节)

支持两种评估模式:
1. --mode fusion (对应表 3-1, 3-2, 3-3):
   输入多聚焦脉冲对 (spike_a, spike_b)，计算融合重建图像及全部 8 项多聚焦融合客观指标
   (Q_MI, Q_NICE, Q_G, N_abf, Q_E, Q_Y, VIF, Q_CB)。
2. --mode recon (对应表 3-4, 3-5):
   将同一段脉冲同时作为 MFSPCS-Net 的双路输入，评估脉冲图像重建性能
   (有参考: PSNR, SSIM, MSE, LPIPS; 无参考: NIQE, BRISQUE, PIQE, CLIP-IQA)，
   并可同步输出 TFP / TFI 基线重建对比。
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
import torch

from spike_mff.core.reconstruction import reconstruct_tfi, reconstruct_tfp
from spike_mff.datasets import SpikeMFIFDataset, SpikeReconDataset
from spike_mff.metrics import (
    compute_lpips,
    compute_mse,
    compute_no_reference_metrics,
    compute_psnr,
    compute_ssim,
    evaluate_all_fusion_metrics,
)
from spike_mff.models import MFSPCSNet


def load_mfspcs(checkpoint: str, spike_length: int, device: torch.device) -> MFSPCSNet:
    model = MFSPCSNet(spike_length=spike_length).to(device)
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location=device)
        model.load_state_dict(ckpt.get("model", ckpt), strict=True)
    model.eval()
    return model


@torch.no_grad()
def eval_fusion_mode(args: argparse.Namespace, device: torch.device) -> None:
    ds = SpikeMFIFDataset(
        root=args.data_root,
        spike_length=args.spike_length,
        patch_size=None,
        augment=False,
        height=args.height,
        width=args.width,
    )
    if len(ds) == 0:
        raise RuntimeError(f"在 {args.data_root} 下未找到 spike_a / spike_b 数据对。")

    model = load_mfspcs(args.checkpoint, args.spike_length, device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_scores: List[Dict[str, float]] = []
    for idx in range(len(ds)):
        sample = ds[idx]
        sa = sample["spike_a"].unsqueeze(0).to(device)
        sb = sample["spike_b"].unsqueeze(0).to(device)
        name = str(sample["name"])

        fused = torch.clamp(model(sa, sb), 0.0, 1.0).squeeze().cpu().numpy()

        # 参考源图 (优先使用数据集附带 gray_a/gray_b，否则采用对应脉冲的 TFP 重建作为客观对比基准)
        gray_a_path = Path(args.data_root) / "gray_a" / f"{name}.png"
        gray_b_path = Path(args.data_root) / "gray_b" / f"{name}.png"
        if gray_a_path.exists() and gray_b_path.exists():
            ref_a = np.array(Image.open(gray_a_path).convert("L"), dtype=np.float32) / 255.0
            ref_b = np.array(Image.open(gray_b_path).convert("L"), dtype=np.float32) / 255.0
        else:
            ref_a = reconstruct_tfp(sample["spike_a"].numpy())
            ref_b = reconstruct_tfp(sample["spike_b"].numpy())

        scores = evaluate_all_fusion_metrics(ref_a, ref_b, fused)
        all_scores.append(scores)

        Image.fromarray(np.clip(fused * 255.0, 0, 255).astype(np.uint8)).save(out_dir / f"{name}_fused.png")
        print(f"[{idx + 1}/{len(ds)}] {name} | " + " ".join(f"{k}={v:.4f}" for k, v in scores.items()))

    mean_scores = {k: float(np.mean([s[k] for s in all_scores])) for k in all_scores[0]}
    print("\n=== Mean Multi-Focus Fusion Metrics ===")
    for k, v in mean_scores.items():
        print(f"  {k:8s}: {v:.4f}")
    (out_dir / "fusion_metrics_summary.json").write_text(
        json.dumps({"mean": mean_scores, "per_sample": all_scores}, indent=2), encoding="utf-8"
    )


@torch.no_grad()
def eval_recon_mode(args: argparse.Namespace, device: torch.device) -> None:
    ds = SpikeReconDataset(
        root=args.data_root,
        spike_length=args.spike_length,
        height=args.height,
        width=args.width,
    )
    if len(ds) == 0:
        raise RuntimeError(f"在 {args.data_root} 下未找到 spikes 数据。")

    model = load_mfspcs(args.checkpoint, args.spike_length, device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for idx in range(len(ds)):
        sample = ds[idx]
        s = sample["spike"].unsqueeze(0).to(device)
        name = str(sample["name"])

        # 论文 3.5.3 节: 双路输入同一段脉冲以测试脉冲图像重建性能
        recon = torch.clamp(model(s, s), 0.0, 1.0).squeeze().cpu().numpy()
        tfp = reconstruct_tfp(sample["spike"].numpy())
        tfi = reconstruct_tfi(sample["spike"].numpy())

        rec: Dict[str, object] = {"name": name}
        if "gt" in sample:
            gt = sample["gt"].squeeze().numpy()
            rec["PSNR"] = compute_psnr(recon, gt)
            rec["SSIM"] = compute_ssim(recon, gt)
            rec["MSE"] = compute_mse(recon, gt)
            rec["LPIPS"] = compute_lpips(recon, gt, device=str(device))
            rec["TFP_PSNR"] = compute_psnr(tfp, gt)
            rec["TFI_PSNR"] = compute_psnr(tfi, gt)
        if args.enable_nr_metrics:
            rec.update(compute_no_reference_metrics(recon, device=str(device)))

        records.append(rec)
        Image.fromarray(np.clip(recon * 255.0, 0, 255).astype(np.uint8)).save(out_dir / f"{name}_mfspcs.png")

    (out_dir / "recon_metrics_summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"[Eval Recon] Finished {len(records)} samples. Summary saved to {out_dir / 'recon_metrics_summary.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MFSPCS-Net (Fusion & Reconstruction)")
    parser.add_argument("--mode", type=str, required=True, choices=["fusion", "recon"])
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--spike-length", type=int, default=41)
    parser.add_argument("--height", type=int, default=250)
    parser.add_argument("--width", type=int, default=400)
    parser.add_argument("--output-dir", type=str, default="./outputs/mfspcs_eval")
    parser.add_argument("--enable-nr-metrics", action="store_true", help="是否启用 NIQE/BRISQUE/PIQE/CLIP-IQA")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "fusion":
        eval_fusion_mode(args, device)
    else:
        eval_recon_mode(args, device)


if __name__ == "__main__":
    main()
