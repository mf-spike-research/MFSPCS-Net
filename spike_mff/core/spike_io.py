"""
脉冲数据读写与显示预处理工具 (对应论文第 2 章 & 第 5 章)

支持:
1. 脉冲相机标准 1-bit 紧凑打包二进制格式 (.dat)，默认传感器尺寸 250(H) x 400(W)
2. NumPy 格式 (.npy / .npz)
3. 1-bit 打包数据与 1-byte 解包张量的双向转换 (供深度学习模型推理前处理使用)
4. 显示 Gamma 校正与镜像翻转 (对应图 5-24 上位机配置项)
"""

from pathlib import Path
from typing import Optional, Tuple, Union
import numpy as np

DEFAULT_HEIGHT = 250
DEFAULT_WIDTH = 400


def load_spike_dat(
    filepath: Union[str, Path],
    height: int = DEFAULT_HEIGHT,
    width: int = DEFAULT_WIDTH,
    num_frames: Optional[int] = None,
    bitorder: str = "little",
    flip_ud: bool = False,
) -> np.ndarray:
    """
    从脉冲视觉传感器 1-bit 打包 .dat 文件读取二值脉冲阵列。

    Args:
        filepath: .dat 文件路径
        height: 传感器高度 H (默认 250)
        width: 传感器宽度 W (默认 400)
        num_frames: 指定读取帧数，为 None 时自动根据文件大小推算全部帧
        bitorder: 字节内位序，'little' (LSB 优先，标准脉冲相机格式) 或 'big'
        flip_ud: 是否执行垂直翻转以匹配特定传感器读出方向

    Returns:
        np.ndarray: uint8 二值脉冲序列，shape 为 (T, H, W)，元素取值为 {0, 1}
    """
    filepath = Path(filepath)
    pixels_per_frame = height * width
    if pixels_per_frame % 8 != 0:
        raise ValueError(f"单帧像素数 ({height}x{width}={pixels_per_frame}) 必须能被 8 整除")
    bytes_per_frame = pixels_per_frame // 8

    raw_bytes = np.fromfile(str(filepath), dtype=np.uint8)
    total_frames = raw_bytes.size // bytes_per_frame
    if num_frames is not None:
        total_frames = min(total_frames, int(num_frames))

    raw_bytes = raw_bytes[: total_frames * bytes_per_frame]
    unpacked = np.unpackbits(raw_bytes, bitorder=bitorder)
    spikes = unpacked.reshape(total_frames, height, width)

    if flip_ud:
        spikes = np.flip(spikes, axis=1).copy()
    return spikes


def save_spike_dat(
    spikes: np.ndarray,
    filepath: Union[str, Path],
    bitorder: str = "little",
) -> None:
    """
    将 (T, H, W) 二值脉冲阵列按 1-bit 紧凑打包保存为 .dat 文件。

    Args:
        spikes: 形状 (T, H, W) 的脉冲序列，非零值视为 1
        filepath: 输出 .dat 文件路径
        bitorder: 打包位序 ('little' 或 'big')
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    binary = (spikes > 0).astype(np.uint8).reshape(-1)
    if binary.size % 8 != 0:
        pad = 8 - (binary.size % 8)
        binary = np.pad(binary, (0, pad), mode="constant", constant_values=0)
    packed = np.packbits(binary, bitorder=bitorder)
    packed.tofile(str(filepath))


def load_spike_file(
    filepath: Union[str, Path],
    height: int = DEFAULT_HEIGHT,
    width: int = DEFAULT_WIDTH,
    num_frames: Optional[int] = None,
) -> np.ndarray:
    """统一加载 .dat / .npy / .npz 脉冲数据文件，返回 (T, H, W) uint8 二值数组。"""
    path = Path(filepath)
    suffix = path.suffix.lower()
    if suffix == ".dat":
        return load_spike_dat(path, height=height, width=width, num_frames=num_frames)
    if suffix == ".npy":
        arr = np.load(str(path))
    elif suffix == ".npz":
        data = np.load(str(path))
        key = "spikes" if "spikes" in data else list(data.keys())[0]
        arr = data[key]
    else:
        raise ValueError(f"不支持的脉冲文件格式: {suffix}")

    if arr.ndim != 3:
        raise ValueError(f"期望脉冲序列维度为 3 (T, H, W)，实际为 {arr.shape}")
    if num_frames is not None:
        arr = arr[:num_frames]
    return (arr > 0).astype(np.uint8)


def save_spike_file(spikes: np.ndarray, filepath: Union[str, Path]) -> None:
    """按文件扩展名自动保存脉冲数据 (.dat / .npy / .npz)。"""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    binary = (spikes > 0).astype(np.uint8)
    if suffix == ".dat":
        save_spike_dat(binary, path)
    elif suffix == ".npy":
        np.save(str(path), binary)
    elif suffix == ".npz":
        np.savez_compressed(str(path), spikes=binary)
    else:
        raise ValueError(f"不支持的输出脉冲格式: {suffix}")


def extract_window(
    spike_stack: np.ndarray,
    center_idx: int,
    window_length: int = 41,
) -> np.ndarray:
    """
    以 center_idx 为中心，从脉冲堆栈中安全提取指定长度 window_length 的子序列。
    若越界则自动平移起始位置以保证返回固定长度 window_length。

    Args:
        spike_stack: (T_total, H, W) 脉冲聚焦堆栈
        center_idx: 中心帧索引
        window_length: 子序列长度 (默认 41, 运动目标可为 21)

    Returns:
        np.ndarray: (window_length, H, W)
    """
    total = spike_stack.shape[0]
    if total < window_length:
        pad_before = (window_length - total) // 2
        pad_after = window_length - total - pad_before
        return np.pad(
            spike_stack,
            ((pad_before, pad_after), (0, 0), (0, 0)),
            mode="edge",
        )
    half = window_length // 2
    start = int(center_idx) - half
    start = max(0, min(start, total - window_length))
    return spike_stack[start : start + window_length]


def apply_gamma_correction(image: np.ndarray, gamma: float = 2.20) -> np.ndarray:
    """
    对归一化到 [0, 1] 或 [0, 255] 的灰度重建图像进行 Gamma 校正 (论文 5.4.3 节)。
    """
    if gamma <= 0:
        raise ValueError("gamma 必须大于 0")
    is_uint8 = image.dtype == np.uint8
    img = image.astype(np.float32) / 255.0 if is_uint8 else image.astype(np.float32)
    img = np.clip(img, 0.0, 1.0)
    corrected = np.power(img, 1.0 / float(gamma))
    if is_uint8:
        return np.clip(corrected * 255.0, 0, 255).astype(np.uint8)
    return corrected


def apply_display_mirror(image: np.ndarray, mode: str = "No Mirror") -> np.ndarray:
    """
    上位机图像显示镜像处理 (对应图 5-24 Display Mode)。
    mode: "No Mirror" | "Horizontal" | "Vertical" | "Both"
    """
    mode_norm = mode.strip().lower()
    if mode_norm in ("horizontal", "h"):
        return np.fliplr(image).copy()
    if mode_norm in ("vertical", "v"):
        return np.flipud(image).copy()
    if mode_norm in ("both", "hv"):
        return np.flipud(np.fliplr(image)).copy()
    return image


def pack_roi_to_1bit(roi_mask: np.ndarray, bitorder: str = "little") -> np.ndarray:
    """将 1-byte ROI 掩码 (H, W) 压缩为 1-bit 紧凑流 (对应论文 5.4.3 节 PL 端节省片上存储)。"""
    flat = (roi_mask > 0).astype(np.uint8).reshape(-1)
    if flat.size % 8 != 0:
        flat = np.pad(flat, (0, 8 - flat.size % 8), mode="constant")
    return np.packbits(flat, bitorder=bitorder)


def unpack_1bit_to_bytes(packed: np.ndarray, shape: Tuple[int, ...], bitorder: str = "little") -> np.ndarray:
    """将 1-bit 打包脉冲数据解包为 1-byte 字节数组。"""
    n_elems = int(np.prod(shape))
    bits = np.unpackbits(packed, bitorder=bitorder)[:n_elems]
    return bits.reshape(shape).astype(np.uint8)
