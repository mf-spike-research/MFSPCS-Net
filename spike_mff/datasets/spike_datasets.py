"""
PyTorch 数据集加载器 (对应论文第 2、3、4 章)

提供三种数据集类:
1. SpikeMFIFDataset:  MFSPCS-Net 多聚焦脉冲融合重建训练/评估数据集 (SPIKE-MFIF-DUTS & Benchmarks)
2. SpikeDBDDataset:   SDBD-Net 脉冲散焦区域检测训练/评估数据集 (SPIKE-DBD-DUT)
3. SpikeReconDataset: 脉冲图像重建评估数据集 (Spike-REDS 等，支持双路相同脉冲输入测试 MFSPCS-Net)
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # 允许无 PyTorch 环境下静态导入本模块
    torch = None  # type: ignore

    class Dataset:  # type: ignore
        pass


from spike_mff.core.spike_io import load_spike_file
from spike_mff.simulator.alpha_matte import AlphaMatteDefocusModel
from spike_mff.simulator.spike_simulator import SpikeSimulator, rgb_to_y


SPIKE_EXTS = {".npy", ".npz", ".dat"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _random_crop_params(h: int, w: int, crop_h: int, crop_w: int) -> Tuple[int, int]:
    top = 0 if h <= crop_h else int(np.random.randint(0, h - crop_h + 1))
    left = 0 if w <= crop_w else int(np.random.randint(0, w - crop_w + 1))
    return top, left


class SpikeMFIFDataset(Dataset):
    """
    多聚焦脉冲融合重建数据集 (SPIKE-MFIF-DUTS / Spike-Lytro / Spike-MFI-WHU 等)。

    支持两种运行模式:
    - online_simulate=False (默认): 从 root/{spike_a, spike_b, [gt]} 读取预生成脉冲文件。
    - online_simulate=True:         从 root/{images, masks} 在线应用 alpha-Matte + 脉冲模拟器。
    """

    def __init__(
        self,
        root: Union[str, Path],
        spike_length: int = 41,
        patch_size: Optional[Tuple[int, int]] = None,
        augment: bool = True,
        online_simulate: bool = False,
        height: int = 250,
        width: int = 400,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.spike_length = spike_length
        self.patch_size = patch_size
        self.augment = augment
        self.online_simulate = online_simulate
        self.height = height
        self.width = width

        self.samples: List[Dict[str, Optional[Path]]] = []
        if online_simulate:
            self.alpha_model = AlphaMatteDefocusModel()
            self.simulator = SpikeSimulator()
            img_dir = self.root / "images"
            msk_dir = self.root / "masks"
            if img_dir.exists() and msk_dir.exists():
                for p in sorted(img_dir.iterdir()):
                    if p.suffix.lower() not in IMAGE_EXTS:
                        continue
                    mp = next(
                        (msk_dir / f"{p.stem}{e}" for e in (".png", ".jpg", ".bmp") if (msk_dir / f"{p.stem}{e}").exists()),
                        None,
                    )
                    if mp is not None:
                        self.samples.append({"image": p, "mask": mp})
        else:
            dir_a = self.root / "spike_a"
            dir_b = self.root / "spike_b"
            dir_gt = self.root / "gt"
            if dir_a.exists() and dir_b.exists():
                for pa in sorted(dir_a.iterdir()):
                    if pa.suffix.lower() not in SPIKE_EXTS:
                        continue
                    pb = dir_b / pa.name
                    if not pb.exists():
                        continue
                    pgt = next(
                        (dir_gt / f"{pa.stem}{e}" for e in (".png", ".jpg", ".bmp") if (dir_gt / f"{pa.stem}{e}").exists()),
                        None,
                    )
                    self.samples.append({"spike_a": pa, "spike_b": pb, "gt": pgt})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        item = self.samples[index]
        if self.online_simulate:
            rgb = np.array(Image.open(item["image"]).convert("RGB"), dtype=np.uint8)
            mask = np.array(Image.open(item["mask"]).convert("L"), dtype=np.uint8)
            img_a, img_b, _ = self.alpha_model.synthesize_pair(rgb, mask)
            sa = self.simulator.simulate_from_image(img_a, num_frames=self.spike_length)
            sb = self.simulator.simulate_from_image(img_b, num_frames=self.spike_length)
            gt = np.clip(rgb_to_y(rgb) / 255.0, 0.0, 1.0).astype(np.float32)
            name = item["image"].stem
        else:
            sa = load_spike_file(item["spike_a"], height=self.height, width=self.width, num_frames=self.spike_length)
            sb = load_spike_file(item["spike_b"], height=self.height, width=self.width, num_frames=self.spike_length)
            gt = None
            if item["gt"] is not None:
                gt = np.array(Image.open(item["gt"]).convert("L"), dtype=np.float32) / 255.0
            name = item["spike_a"].stem

        sa = sa[: self.spike_length].astype(np.float32)
        sb = sb[: self.spike_length].astype(np.float32)
        _, h, w = sa.shape

        if self.patch_size is not None:
            ph, pw = self.patch_size
            top, left = _random_crop_params(h, w, ph, pw)
            sa = sa[:, top : top + ph, left : left + pw]
            sb = sb[:, top : top + ph, left : left + pw]
            if gt is not None:
                gt = gt[top : top + ph, left : left + pw]

        if self.augment:
            if np.random.rand() < 0.5:
                sa = np.flip(sa, axis=2).copy()
                sb = np.flip(sb, axis=2).copy()
                if gt is not None:
                    gt = np.flip(gt, axis=1).copy()
            if np.random.rand() < 0.5:
                sa = np.flip(sa, axis=1).copy()
                sb = np.flip(sb, axis=1).copy()
                if gt is not None:
                    gt = np.flip(gt, axis=0).copy()
            # 随机交换前后聚焦输入顺序，保证网络对称鲁棒性
            if np.random.rand() < 0.5:
                sa, sb = sb, sa

        result: Dict[str, object] = {
            "spike_a": torch.from_numpy(sa) if torch is not None else sa,
            "spike_b": torch.from_numpy(sb) if torch is not None else sb,
            "name": name,
        }
        if gt is not None:
            gt_arr = gt[None, :, :].astype(np.float32)
            result["gt"] = torch.from_numpy(gt_arr) if torch is not None else gt_arr
        return result


class SpikeDBDDataset(Dataset):
    """
    脉冲散焦区域检测数据集 (SPIKE-DBD-DUT，对应论文 4.6.1 节)。
    目录结构: root/spikes/*.{npy,dat}, root/masks/*.png
    """

    def __init__(
        self,
        root: Union[str, Path],
        spike_length: int = 41,
        patch_size: Optional[Tuple[int, int]] = None,
        augment: bool = True,
        height: int = 250,
        width: int = 400,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.spike_length = spike_length
        self.patch_size = patch_size
        self.augment = augment
        self.height = height
        self.width = width

        self.samples: List[Dict[str, Path]] = []
        s_dir = self.root / "spikes"
        m_dir = self.root / "masks"
        if s_dir.exists() and m_dir.exists():
            for sp in sorted(s_dir.iterdir()):
                if sp.suffix.lower() not in SPIKE_EXTS:
                    continue
                mp = next(
                    (m_dir / f"{sp.stem}{e}" for e in (".png", ".bmp", ".jpg") if (m_dir / f"{sp.stem}{e}").exists()),
                    None,
                )
                if mp is not None:
                    self.samples.append({"spike": sp, "mask": mp})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        item = self.samples[index]
        spikes = load_spike_file(
            item["spike"], height=self.height, width=self.width, num_frames=self.spike_length
        )[: self.spike_length].astype(np.float32)
        mask = (np.array(Image.open(item["mask"]).convert("L"), dtype=np.float32) > 127.0).astype(np.float32)

        _, h, w = spikes.shape
        if self.patch_size is not None:
            ph, pw = self.patch_size
            top, left = _random_crop_params(h, w, ph, pw)
            spikes = spikes[:, top : top + ph, left : left + pw]
            mask = mask[top : top + ph, left : left + pw]

        if self.augment:
            if np.random.rand() < 0.5:
                spikes = np.flip(spikes, axis=2).copy()
                mask = np.flip(mask, axis=1).copy()
            if np.random.rand() < 0.5:
                spikes = np.flip(spikes, axis=1).copy()
                mask = np.flip(mask, axis=0).copy()

        mask_arr = mask[None, :, :].astype(np.float32)
        return {
            "spike": torch.from_numpy(spikes) if torch is not None else spikes,
            "mask": torch.from_numpy(mask_arr) if torch is not None else mask_arr,
            "name": item["spike"].stem,
        }


class SpikeReconDataset(Dataset):
    """
    脉冲图像重建评估数据集 (如 Spike-REDS 或真实单场景脉冲序列)。
    当输入到 MFSPCS-Net 时，可将两路输入均设为同一段脉冲 (论文 3.5.3 节)。
    """

    def __init__(
        self,
        root: Union[str, Path],
        spike_length: int = 41,
        height: int = 250,
        width: int = 400,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.spike_length = spike_length
        self.height = height
        self.width = width

        self.samples: List[Dict[str, Optional[Path]]] = []
        s_dir = self.root / "spikes"
        gt_dir = self.root / "gt"
        if s_dir.exists():
            for sp in sorted(s_dir.iterdir()):
                if sp.suffix.lower() not in SPIKE_EXTS:
                    continue
                pgt = next(
                    (gt_dir / f"{sp.stem}{e}" for e in (".png", ".jpg", ".bmp") if (gt_dir / f"{sp.stem}{e}").exists()),
                    None,
                )
                self.samples.append({"spike": sp, "gt": pgt})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        item = self.samples[index]
        spikes = load_spike_file(
            item["spike"], height=self.height, width=self.width, num_frames=self.spike_length
        )[: self.spike_length].astype(np.float32)
        out: Dict[str, object] = {
            "spike": torch.from_numpy(spikes) if torch is not None else spikes,
            "name": item["spike"].stem,
        }
        if item["gt"] is not None:
            gt = np.array(Image.open(item["gt"]).convert("L"), dtype=np.float32) / 255.0
            gt_arr = gt[None, :, :]
            out["gt"] = torch.from_numpy(gt_arr) if torch is not None else gt_arr
        return out
