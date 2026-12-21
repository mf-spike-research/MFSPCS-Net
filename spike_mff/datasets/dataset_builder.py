"""
脉冲多聚焦融合 / 散焦检测 / 脉冲重建数据集构建器 (对应论文 2.5、2.6.1、4.6.1 节)

支持构建以下数据集:
1. SPIKE-MFIF-DUTS (第 3 章训练/测试集):
   基于 DUTS 显著性检测数据集 + alpha-Matte 边界散焦扩散模型 + 脉冲模拟器，
   生成 8000 组训练样本与 2000 组测试样本 (默认 K=41，高速模式可设 K=21)。
2. SPIKE-DBD-DUT (第 4 章 SDBD-Net 训练/测试集):
   基于 DUT 散焦区域检测数据集 + 脉冲模拟器，生成 600 对训练样本与 100 对测试样本。
3. Benchmark 多聚焦脉冲测试集:
   Spike-Lytro, Spike-Grayscale, Spike-MFI-WHU, Spike-MFFW (序列长度 41)。
4. Spike-REDS 脉冲重建测试集:
   裁剪至 400(W) x 250(H)，仿真对应脉冲流与清晰灰度 GT。
"""

from pathlib import Path
from typing import Optional, Tuple, Union
import numpy as np
from PIL import Image

from spike_mff.core.spike_io import save_spike_file
from spike_mff.simulator.alpha_matte import AlphaMatteDefocusModel
from spike_mff.simulator.spike_simulator import SpikeSimulator, SpikeSimulatorConfig, rgb_to_y


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _list_images(directory: Path):
    return sorted([p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def _load_rgb_and_resize(path: Path, target_hw: Optional[Tuple[int, int]] = None) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    if target_hw is not None:
        h, w = target_hw
        img = img.resize((w, h), Image.BILINEAR)
    return np.array(img, dtype=np.uint8)


def _load_mask_and_resize(path: Path, target_hw: Optional[Tuple[int, int]] = None) -> np.ndarray:
    mask = Image.open(path).convert("L")
    if target_hw is not None:
        h, w = target_hw
        mask = mask.resize((w, h), Image.NEAREST)
    return np.array(mask, dtype=np.uint8)


def build_spike_mfif_duts(
    duts_image_dir: Union[str, Path],
    duts_mask_dir: Union[str, Path],
    output_dir: Union[str, Path],
    spike_length: int = 41,
    target_hw: Optional[Tuple[int, int]] = (250, 400),
    max_samples: Optional[int] = None,
    spike_format: str = ".npy",
    sim_config: Optional[SpikeSimulatorConfig] = None,
    seed: int = 42,
) -> int:
    """
    构建 SPIKE-MFIF-DUTS 多聚焦脉冲融合数据集 (对应论文 2.5 节, 图 2-12)。

    输出目录结构:
        output_dir/
            spike_a/   # 前景聚焦脉冲流 (K, H, W)
            spike_b/   # 背景聚焦脉冲流 (K, H, W)
            gt/        # 清晰灰度真值图 (H, W)
            mask/      # 二值焦点图 F (H, W)
            rgb_a/     # 可选参考前景聚焦图
            rgb_b/     # 可选参考背景聚焦图
    """
    img_dir = Path(duts_image_dir)
    msk_dir = Path(duts_mask_dir)
    out_dir = Path(output_dir)

    for sub in ("spike_a", "spike_b", "gt", "mask", "rgb_a", "rgb_b"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    alpha_model = AlphaMatteDefocusModel(seed=seed)
    simulator = SpikeSimulator(config=sim_config, seed=seed)

    img_paths = _list_images(img_dir)
    if max_samples is not None:
        img_paths = img_paths[:max_samples]

    count = 0
    for img_path in img_paths:
        stem = img_path.stem
        mask_candidates = [msk_dir / f"{stem}{ext}" for ext in (".png", ".jpg", ".bmp")]
        mask_path = next((p for p in mask_candidates if p.exists()), None)
        if mask_path is None:
            continue

        clear_rgb = _load_rgb_and_resize(img_path, target_hw=target_hw)
        mask_u8 = _load_mask_and_resize(mask_path, target_hw=clear_rgb.shape[:2])

        # 1. alpha-Matte 边界散焦扩散模型生成 I_A, I_B
        img_a, img_b, bin_mask = alpha_model.synthesize_pair(clear_rgb, mask_u8)

        # 2. 脉冲模拟器将 I_A, I_B 分别合成为二值脉冲流
        spike_a = simulator.simulate_from_image(img_a, num_frames=spike_length)
        spike_b = simulator.simulate_from_image(img_b, num_frames=spike_length)

        # 3. 保存脉冲流、清晰 Y 通道真值及焦点掩码
        gt_gray = np.clip(rgb_to_y(clear_rgb), 0, 255).astype(np.uint8)
        save_spike_file(spike_a, out_dir / "spike_a" / f"{stem}{spike_format}")
        save_spike_file(spike_b, out_dir / "spike_b" / f"{stem}{spike_format}")
        Image.fromarray(gt_gray).save(out_dir / "gt" / f"{stem}.png")
        Image.fromarray((bin_mask * 255).astype(np.uint8)).save(out_dir / "mask" / f"{stem}.png")
        Image.fromarray(img_a).save(out_dir / "rgb_a" / f"{stem}.png")
        Image.fromarray(img_b).save(out_dir / "rgb_b" / f"{stem}.png")
        count += 1

    return count


def build_spike_dbd_dut(
    dut_image_dir: Union[str, Path],
    dut_gt_dir: Union[str, Path],
    output_dir: Union[str, Path],
    spike_length: int = 41,
    target_hw: Optional[Tuple[int, int]] = (250, 400),
    max_samples: Optional[int] = None,
    spike_format: str = ".npy",
    sim_config: Optional[SpikeSimulatorConfig] = None,
    seed: int = 42,
) -> int:
    """
    构建 SPIKE-DBD-DUT 脉冲散焦区域检测数据集 (对应论文 4.6.1 节: 600 训练 + 100 测试)。
    """
    img_dir = Path(dut_image_dir)
    gt_dir = Path(dut_gt_dir)
    out_dir = Path(output_dir)

    for sub in ("spikes", "masks"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    simulator = SpikeSimulator(config=sim_config, seed=seed)
    img_paths = _list_images(img_dir)
    if max_samples is not None:
        img_paths = img_paths[:max_samples]

    count = 0
    for img_path in img_paths:
        stem = img_path.stem
        mask_candidates = [gt_dir / f"{stem}{ext}" for ext in (".png", ".bmp", ".jpg")]
        mask_path = next((p for p in mask_candidates if p.exists()), None)
        if mask_path is None:
            continue

        rgb = _load_rgb_and_resize(img_path, target_hw=target_hw)
        mask_u8 = _load_mask_and_resize(mask_path, target_hw=rgb.shape[:2])
        bin_mask = ((mask_u8 > 127).astype(np.uint8)) * 255

        spikes = simulator.simulate_from_image(rgb, num_frames=spike_length)
        save_spike_file(spikes, out_dir / "spikes" / f"{stem}{spike_format}")
        Image.fromarray(bin_mask).save(out_dir / "masks" / f"{stem}.png")
        count += 1

    return count


def build_benchmark_spike_pairs(
    source_a_dir: Union[str, Path],
    source_b_dir: Union[str, Path],
    output_dir: Union[str, Path],
    spike_length: int = 41,
    spike_format: str = ".npy",
    sim_config: Optional[SpikeSimulatorConfig] = None,
    seed: int = 42,
) -> int:
    """
    将现有数字图像多聚焦融合基准测试集 (Lytro, Grayscale, MFI-WHU, MFFW)
    保持长宽不变转换为序列长度为 41 的多聚焦脉冲测试集 (对应论文 2.6.1 节)。
    """
    dir_a = Path(source_a_dir)
    dir_b = Path(source_b_dir)
    out_dir = Path(output_dir)
    for sub in ("spike_a", "spike_b", "gray_a", "gray_b"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    simulator = SpikeSimulator(config=sim_config, seed=seed)
    paths_a = _list_images(dir_a)
    paths_b = _list_images(dir_b)
    if len(paths_a) != len(paths_b):
        raise ValueError(f"源图像目录 A ({len(paths_a)}) 与 B ({len(paths_b)}) 数量不一致")

    count = 0
    for pa, pb in zip(paths_a, paths_b):
        stem = pa.stem
        img_a = _load_rgb_and_resize(pa, target_hw=None)
        img_b = _load_rgb_and_resize(pb, target_hw=img_a.shape[:2])

        sa = simulator.simulate_from_image(img_a, num_frames=spike_length)
        sb = simulator.simulate_from_image(img_b, num_frames=spike_length)

        save_spike_file(sa, out_dir / "spike_a" / f"{stem}{spike_format}")
        save_spike_file(sb, out_dir / "spike_b" / f"{stem}{spike_format}")
        Image.fromarray(np.clip(rgb_to_y(img_a), 0, 255).astype(np.uint8)).save(
            out_dir / "gray_a" / f"{stem}.png"
        )
        Image.fromarray(np.clip(rgb_to_y(img_b), 0, 255).astype(np.uint8)).save(
            out_dir / "gray_b" / f"{stem}.png"
        )
        count += 1
    return count


def build_spike_reds(
    reds_root: Union[str, Path],
    output_dir: Union[str, Path],
    crop_hw: Tuple[int, int] = (250, 400),
    spike_length: int = 41,
    spike_format: str = ".npy",
    sim_config: Optional[SpikeSimulatorConfig] = None,
    seed: int = 42,
) -> int:
    """
    构建 Spike-REDS 脉冲重建测试数据集 (论文 2.6.1 节: 裁剪为 400W x 250H)。
    目录结构假定为 reds_root/<scene_id>/*.png。
    """
    root = Path(reds_root)
    out_dir = Path(output_dir)
    (out_dir / "spikes").mkdir(parents=True, exist_ok=True)
    (out_dir / "gt").mkdir(parents=True, exist_ok=True)

    simulator = SpikeSimulator(config=sim_config, seed=seed)
    h_crop, w_crop = crop_hw
    count = 0

    scene_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if not scene_dirs:
        scene_dirs = [root]

    for sdir in scene_dirs:
        for img_path in _list_images(sdir):
            rgb = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)
            h, w = rgb.shape[:2]
            top = max(0, (h - h_crop) // 2)
            left = max(0, (w - w_crop) // 2)
            cropped = rgb[top : top + h_crop, left : left + w_crop]
            if cropped.shape[0] != h_crop or cropped.shape[1] != w_crop:
                cropped = np.array(
                    Image.fromarray(cropped).resize((w_crop, h_crop), Image.BILINEAR),
                    dtype=np.uint8,
                )

            spikes = simulator.simulate_from_image(cropped, num_frames=spike_length)
            gt_gray = np.clip(rgb_to_y(cropped), 0, 255).astype(np.uint8)
            name = f"{sdir.name}_{img_path.stem}"
            save_spike_file(spikes, out_dir / "spikes" / f"{name}{spike_format}")
            Image.fromarray(gt_gray).save(out_dir / "gt" / f"{name}.png")
            count += 1
    return count
