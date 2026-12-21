"""
脉冲多聚焦融合 / 散焦检测 / 基准测试数据集构建脚本 (对应论文 2.5、2.6.1、4.6.1 节)

使用示例:
    # 1. 构建 SPIKE-MFIF-DUTS 训练集 (8000 样本, K=41)
    python scripts/build_datasets.py --task mfif_duts --image-dir /path/to/DUTS-TR/Image --mask-dir /path/to/DUTS-TR/Mask --output-dir ./data/SPIKE-MFIF-DUTS/train --max-samples 8000

    # 2. 构建 SPIKE-DBD-DUT 散焦检测数据集 (600 训练 / 100 测试)
    python scripts/build_datasets.py --task dbd_dut --image-dir /path/to/DUT/images --mask-dir /path/to/DUT/gt --output-dir ./data/SPIKE-DBD-DUT/train --max-samples 600

    # 3. 转换多聚焦融合测试基准 (Spike-Lytro / Spike-Grayscale / Spike-MFI-WHU / Spike-MFFW)
    python scripts/build_datasets.py --task benchmark --source-a /path/to/Lytro/A --source-b /path/to/Lytro/B --output-dir ./data/benchmarks/Spike-Lytro

    # 4. 构建 Spike-REDS 重建测试数据集 (400W x 250H)
    python scripts/build_datasets.py --task reds --image-dir /path/to/REDS --output-dir ./data/benchmarks/Spike-REDS
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spike_mff.datasets import (
    build_benchmark_spike_pairs,
    build_spike_dbd_dut,
    build_spike_mfif_duts,
    build_spike_reds,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build simulated spike datasets for training & evaluation")
    parser.add_argument("--task", type=str, required=True, choices=["mfif_duts", "dbd_dut", "benchmark", "reds"])
    parser.add_argument("--image-dir", type=str, default="", help="RGB 原图目录 (mfif_duts / dbd_dut / reds)")
    parser.add_argument("--mask-dir", type=str, default="", help="分割标签掩码目录 (mfif_duts / dbd_dut)")
    parser.add_argument("--source-a", type=str, default="", help="多聚焦源图 A 目录 (benchmark)")
    parser.add_argument("--source-b", type=str, default="", help="多聚焦源图 B 目录 (benchmark)")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--spike-length", type=int, default=41, help="脉冲序列长度 (静态 41, 高速运动 21)")
    parser.add_argument("--height", type=int, default=250)
    parser.add_argument("--width", type=int, default=400)
    parser.add_argument("--keep-orig-size", action="store_true", help="保持原始图像分辨率不缩放")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--format", type=str, default=".npy", choices=[".npy", ".dat", ".npz"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_hw = None if args.keep_orig_size else (args.height, args.width)

    if args.task == "mfif_duts":
        n = build_spike_mfif_duts(
            duts_image_dir=args.image_dir,
            duts_mask_dir=args.mask_dir,
            output_dir=args.output_dir,
            spike_length=args.spike_length,
            target_hw=target_hw,
            max_samples=args.max_samples,
            spike_format=args.format,
            seed=args.seed,
        )
    elif args.task == "dbd_dut":
        n = build_spike_dbd_dut(
            dut_image_dir=args.image_dir,
            dut_gt_dir=args.mask_dir,
            output_dir=args.output_dir,
            spike_length=args.spike_length,
            target_hw=target_hw,
            max_samples=args.max_samples,
            spike_format=args.format,
            seed=args.seed,
        )
    elif args.task == "benchmark":
        n = build_benchmark_spike_pairs(
            source_a_dir=args.source_a,
            source_b_dir=args.source_b,
            output_dir=args.output_dir,
            spike_length=args.spike_length,
            spike_format=args.format,
            seed=args.seed,
        )
    else:
        n = build_spike_reds(
            reds_root=args.image_dir,
            output_dir=args.output_dir,
            crop_hw=(args.height, args.width),
            spike_length=args.spike_length,
            spike_format=args.format,
            seed=args.seed,
        )

    print(f"[DatasetBuilder] Task '{args.task}' finished. Generated {n} samples in: {args.output_dir}")


if __name__ == "__main__":
    main()
