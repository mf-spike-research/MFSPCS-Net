<div align="center">

# SpikeMultiFocus: Multi-Focus Spike Fusion Reconstruction & Dual-Focus Search

**基于压缩感知的轻量化多聚焦脉冲融合重建网络（MFSPCS-Net）与脉冲聚焦堆栈双聚焦搜索算法（SDBD-Net）**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.13%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Task](https://img.shields.io/badge/Task-Multi--Focus%20Spike%20Fusion-blueviolet)](#)

*End-to-End PyTorch Implementation for Spike Camera Multi-Focus Fusion Reconstruction, Defocus Blur Detection, Physical Spike Simulation, and Quantitative Evaluation.*

</div>

---

## 📖 项目简介 (Overview)

**脉冲相机（Spike Camera）** 是一种模仿生物视网膜中央凹积分-发放机理的新型神经形态视觉传感器，能够以 20,000 FPS 的高时间分辨率输出 1-bit 二值脉冲流，兼具高动态范围与精细纹理重建能力。然而，脉冲相机目前仍依赖传统光学镜头，受限于有限景深（DoF），超出景深范围的目标会产生散焦模糊；而现有多聚焦融合（MFIF）方法均面向传统数字图像，若采用“先重建为灰度图再融合”的级联方案，不仅复杂度高、丢失脉冲流丰富的时序信息，而且融合结果极易受重建噪声影响。

本仓库提供面向**原始脉冲流数据**的纯软件端到端算法工程实现，包含以下核心内容：

1. **物理脉冲模拟器与 $\alpha$-Matte 散焦数据集构建**：结合泊松光子扩散噪声与暗电流高斯固有噪声建模脉冲流，并采用 $\alpha$-Matte 边界散焦扩散模型（DSE）合成高保真多聚焦脉冲训练与测试数据集。
2. **MFSPCS-Net（轻量化多聚焦脉冲融合重建网络）**：引入压缩感知（Compressed Sensing）理论与**脉冲流多重曝光机制**，结合多曝光特征融合模块（`MEEF` / `CAFM` / `PixelAttention`）、轻量化脉冲特征融合模块（`LSEF` / `CBAM`）与深度展开迭代软阈值算法（`ISTA Block`），实现**双路原始脉冲直接端到端输出全聚焦清晰图像**（当两路输入相同时等价于高性能脉冲图像重建网络）。
3. **脉冲聚焦堆栈双聚焦搜索与 SDBD-Net**：针对包含数千帧的脉冲聚焦堆栈，提出基于**脉冲离散度（Spike Dispersion）**与**时空交互脉冲散焦区域检测网络（`SDBD-Net`）**的双聚焦快速搜索算法，自动定位前景与背景最佳聚焦子序列并送入 `MFSPCS-Net` 完成全聚焦融合。
4. **完整评测与离线可视化工具**：内置 8 项多聚焦图像融合客观指标、有参考/无参考脉冲重建指标、ONNX 导出脚本及 PC 端 PyQt5 离线可视化界面。

---

## 🏗️ 整体框架 (Framework)

```mermaid
flowchart LR
    Stack["脉冲聚焦堆栈<br/>(T x 250 x 400)"] --> GlobalSearch["1. 全局 ROI<br/>脉冲离散度评价"]
    GlobalSearch --> Pos1["全局最佳聚焦子序列 S1<br/>(41 x H x W)"]
    Pos1 --> SDBD["2. SDBD-Net<br/>时空交互散焦区域检测"]
    SDBD --> MaskA["聚焦掩码 M_F (ROI-A)"]
    SDBD --> MaskB["互补掩码 1 - M_F (ROI-B)"]
    MaskA --> SearchA["3. ROI-A 脉冲离散度搜索<br/>-> 前景子序列 S_T1"]
    MaskB --> SearchB["4. ROI-B 脉冲离散度搜索<br/>-> 背景子序列 S_T2"]
    SearchA --> MFSPCS["5. MFSPCS-Net<br/>多重曝光 + MEEF/LSEF + ISTA"]
    SearchB --> MFSPCS
    MFSPCS --> Out["全聚焦清晰重建图像"]
```

### 核心网络亮点

- **MFSPCS-Net**：
  - **Multi-Exposure Mechanism**：对输入脉冲流（默认 $K=41$，高速运动目标可设 $K=21$）按中心对齐奇数窗口 $w \in \{3, 5, \dots, K\}$ 生成多曝光光强矩阵。
  - **MEEF（Multi-Exposure Feature Matrix Fusion）**：通过局部通道混洗卷积分支 + 全局多头深度卷积注意力分支（`CAFM`）与 `7x7` 大核动态像素级注意力（`PixelAttention`），自适应分配高低频融合权重 $W$ 与 $1-W$。
  - **LSEF（Lightweight Spike Feature Fusion）**：双路 `3x3` 卷积编码原始脉冲流，经级联残差块与 `CBAM` 通道/空间注意力估计融合模糊核特征。
  - **ISTA Unfolding**：以卷积层替代字典矩阵 $D / D^T$，引入 Hadamard 积近似矩阵乘法、稳定常数 $V$ 与 `clip` 约束避免梯度爆炸。
  - **损失函数**：$\mathcal{L} = \lambda \mathcal{L}_{L1} + (1 - \lambda)\mathcal{L}_{\text{gra}}$。

- **SDBD-Net**：
  - **SpikeEmbedding**：将脉冲序列沿时间轴切分为 3 段子序列，利用 4 层残差块提取局部时空特征并嵌入全局特征 $FS_g$。
  - **HF-Encoder + SIA + ST-Decoder**：4 级金字塔编码器（通道 `[32, 64, 128, 256]`）、瓶颈层时空交互模块（`SIA`）及 4 级反卷积跨尺度解码器。
  - **EMTSE（含 SMDF）**：4 路递增感受野与膨胀率的非对称空洞卷积 + 缩放点积自注意力聚合。
  - **MSER（含 EdgeEnhancer）**：多尺度平均池化金字塔 + 固定 Sobel / AvgPool 残差 / MaxPool 对比度三路高频边缘增强 + SE 与空间注意力细化掩码边界。
  - **损失函数**：$\mathcal{L} = \alpha \mathcal{L}_{\text{BCE}} + \beta \mathcal{L}_{\text{SSIM}} + \lambda \mathcal{L}_{\text{IoU}}$。

---

## 📂 目录结构 (Project Structure)

```text
SpikeMultiFocus-GitHub/
├── configs/
│   ├── mfspcs_config.yaml          # MFSPCS-Net 训练与评测超参数配置
│   ├── sdbd_config.yaml            # SDBD-Net 训练超参数配置
│   └── pipeline_config.yaml        # 双聚焦搜索与离线可视化配置
├── spike_mff/
│   ├── core/
│   │   ├── spike_io.py             # 1-bit .dat / .npy 脉冲读写、窗口切片、Gamma 校正与镜像
│   │   ├── reconstruction.py       # TFP 滑动窗口重建、TFI 脉冲间隔重建、光强/梯度曲线
│   │   └── focus_measure.py        # ROI 脉冲离散度聚焦评价算法
│   ├── simulator/
│   │   ├── spike_simulator.py      # 物理脉冲模拟器 (YUV-Y + 泊松扩散噪声 + 高斯固有噪声)
│   │   └── alpha_matte.py          # alpha-Matte 边界散焦扩散模型 (双层 DSE & N 层聚焦堆栈)
│   ├── datasets/
│   │   ├── dataset_builder.py      # SPIKE-MFIF-DUTS / SPIKE-DBD-DUT / Benchmarks / Spike-REDS 生成
│   │   └── spike_datasets.py       # PyTorch Dataset (支持预生成与在线仿真两种加载模式)
│   ├── models/
│   │   ├── common.py               # ResBlock, CBAM, SEBlock, SpatialAttention, channel_shuffle
│   │   ├── mfspcs_net.py           # MFSPCS-Net 完整网络实现
│   │   └── sdbd_net.py             # SDBD-Net 完整网络实现
│   ├── losses/
│   │   ├── mfspcs_loss.py          # L1 + Gradient 联合损失
│   │   └── sdbd_loss.py            # BCE + SSIM + IoU 混合损失
│   ├── metrics/
│   │   ├── fusion_metrics.py       # 8 项 MFIF 指标 (Q_MI, Q_NICE, Q_G, N_abf, Q_E, Q_Y, VIF, Q_CB)
│   │   └── recon_metrics.py        # PSNR, SSIM, MSE, LPIPS, NIQE/BRISQUE/PIQE/CLIP-IQA, IoU/Dice
│   └── pipeline/
│       └── dual_focus_search.py    # 双聚焦搜索 + SDBD-Net + MFSPCS-Net 端到端流水线
├── scripts/
│   ├── build_datasets.py           # 脉冲数据集构建 CLI
│   ├── train_mfspcs.py             # MFSPCS-Net 训练脚本
│   ├── train_sdbd.py               # SDBD-Net 训练脚本
│   ├── eval_fusion.py              # 多聚焦融合 & 单场景重建定量评测脚本
│   ├── run_dual_focus_pipeline.py  # 脉冲聚焦堆栈端到端双聚焦融合 CLI
│   └── export_onnx.py              # PyTorch -> ONNX 模型导出脚本
├── gui/
│   └── viewer.py                   # PC 端 PyQt5 离线可视化界面 (AutoFocus & FocusFusion)
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

---

## ⚙️ 环境安装 (Installation)

建议使用 Python 3.9–3.11 与 PyTorch 1.13.1+（CUDA 环境）：

```bash
git clone https://github.com/mf-spike-research/MFSPCS-Net.git
cd MFSPCS-Net

# 创建虚拟环境 (推荐)
conda create -n spike_mff python=3.10 -y
conda activate spike_mff

# 安装基础依赖
pip install -r requirements.txt

# (可选) 以可编辑模式安装本项目包
pip install -e .

# (可选) 如需 LPIPS 与无参考 IQA 指标 (NIQE / BRISQUE / PIQE / CLIP-IQA)
pip install lpips pyiqa

# (可选) 如需运行 PC 离线可视化 GUI 或导出 ONNX
pip install PyQt5 onnx onnxruntime
```

---

## 🚀 快速开始 (Quick Start)

### 1. 数据集准备与脉冲仿真

将公开图像数据集（[DUTS](http://saliencydetection.net/duts/)、[DUT-DBD](https://github.com/wdhudiekou/DBD)、Lytro、MFI-WHU、MFFW、REDS 等）下载至本地后，运行构建脚本自动生成带真实散焦扩散效应（DSE）与物理噪声的脉冲数据集：

```bash
# 1) 构建 SPIKE-MFIF-DUTS 训练集 (8000 组, 默认脉冲帧长 K=41; 高速运动目标可设 --spike-length 21)
python scripts/build_datasets.py \
    --task mfif_duts \
    --image-dir /path/to/DUTS-TR/DUTS-TR-Image \
    --mask-dir  /path/to/DUTS-TR/DUTS-TR-Mask \
    --output-dir ./data/SPIKE-MFIF-DUTS/train \
    --max-samples 8000 --spike-length 41

# 构建 SPIKE-MFIF-DUTS 测试集 (2000 组)
python scripts/build_datasets.py \
    --task mfif_duts \
    --image-dir /path/to/DUTS-TE/DUTS-TE-Image \
    --mask-dir  /path/to/DUTS-TE/DUTS-TE-Mask \
    --output-dir ./data/SPIKE-MFIF-DUTS/test \
    --max-samples 2000 --spike-length 41

# 2) 构建 SPIKE-DBD-DUT 散焦区域检测数据集 (600 训练 / 100 测试)
python scripts/build_datasets.py \
    --task dbd_dut \
    --image-dir /path/to/DUT/images \
    --mask-dir  /path/to/DUT/gt \
    --output-dir ./data/SPIKE-DBD-DUT/train \
    --max-samples 600

# 3) 转换多聚焦基准测试集 (Spike-Lytro / Spike-Grayscale / Spike-MFI-WHU / Spike-MFFW)
python scripts/build_datasets.py \
    --task benchmark \
    --source-a /path/to/Lytro/A \
    --source-b /path/to/Lytro/B \
    --output-dir ./data/benchmarks/Spike-Lytro

# 4) 构建 Spike-REDS 脉冲重建评测集 (裁剪至 400W x 250H)
python scripts/build_datasets.py \
    --task reds \
    --image-dir /path/to/REDS \
    --output-dir ./data/benchmarks/Spike-REDS
```

> **提示**：如空间有限，可在 `configs/mfspcs_config.yaml` 中将 `data.online_simulate` 设为 `true`，训练时直接从 RGB 图像与 Mask 在线实时合成脉冲对。

---

### 2. 模型训练 (Training)

默认超参数已在 YAML 配置文件中与论文实验设置对齐：

| 模型 | 数据集 | 优化器 | 初始学习率 | Batch Size | 总迭代轮次 | 学习率衰减节点 ($\gamma=0.2$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **MFSPCS-Net** | `SPIKE-MFIF-DUTS` | Adam | `1e-3` | `8` | `1200` | `[700, 1000]` |
| **SDBD-Net** | `SPIKE-DBD-DUT` | Adam | `1e-4` | `4` | `2000` | `[1000, 2000]` |

```bash
# 训练 MFSPCS-Net (多聚焦脉冲融合重建网络)
python scripts/train_mfspcs.py --config configs/mfspcs_config.yaml

# 训练 SDBD-Net (脉冲散焦区域检测网络)
python scripts/train_sdbd.py --config configs/sdbd_config.yaml

# 支持断点续训
python scripts/train_mfspcs.py --config configs/mfspcs_config.yaml --resume ./checkpoints/mfspcs_net/epoch_0500.pth
```

---

### 3. 定量评估 (Evaluation)

```bash
# 模式 A: 多聚焦脉冲融合 8 项客观指标评估 (Q_MI, Q_NICE, Q_G, N_abf, Q_E, Q_Y, VIF, Q_CB)
python scripts/eval_fusion.py \
    --mode fusion \
    --data-root ./data/benchmarks/Spike-Lytro \
    --checkpoint ./checkpoints/mfspcs_net/best.pth \
    --output-dir ./outputs/eval_lytro

# 模式 B: 单场景脉冲重建性能评估 (将同一段脉冲同时作为 MFSPCS-Net 双路输入)
python scripts/eval_fusion.py \
    --mode recon \
    --data-root ./data/benchmarks/Spike-REDS \
    --checkpoint ./checkpoints/mfspcs_net/best.pth \
    --output-dir ./outputs/eval_reds
```

---

### 4. 脉冲聚焦堆栈双聚焦搜索与端到端融合推理

```bash
# 命令行一键处理整段脉冲聚焦堆栈 (.dat / .npy / .npz)
python scripts/run_dual_focus_pipeline.py \
    --spike-stack ./data/focus_stack_01.dat \
    --sdbd-ckpt ./checkpoints/sdbd_net/best.pth \
    --mfspcs-ckpt ./checkpoints/mfspcs_net/best.pth \
    --window-size 50 --stride 50 --spike-length 41 \
    --output-dir ./outputs/dual_focus_result

# 导出静态尺寸 ONNX 模型 (支持 T=41 或 T=21)
python scripts/export_onnx.py --model mfspcs --checkpoint ./checkpoints/mfspcs_net/best.pth --spike-length 41 --output outputs/onnx/mfspcs_t41.onnx
python scripts/export_onnx.py --model sdbd   --checkpoint ./checkpoints/sdbd_net/best.pth   --spike-length 41 --output outputs/onnx/sdbd_t41.onnx

# 启动 PC 端离线可视化工具 (支持加载 .dat/.npy、手动框选 ROI、自动对焦曲线与多聚焦融合预览)
python gui/viewer.py
```

### 5. Python API 调用示例

```python
import torch
from spike_mff.models import MFSPCSNet, SDBDNet

# 1. 多聚焦脉冲融合重建 (支持 K=41 或 K=21)
mfspcs = MFSPCSNet(spike_length=41).eval()
spike_fg = torch.randint(0, 2, (1, 41, 250, 400)).float()
spike_bg = torch.randint(0, 2, (1, 41, 250, 400)).float()
with torch.no_grad():
    fused_img = mfspcs(spike_fg, spike_bg)  # (1, 1, 250, 400)

# 2. 脉冲散焦区域检测
sdbd = SDBDNet(spike_length=41).eval()
with torch.no_grad():
    focus_mask = sdbd(spike_fg)             # (1, 1, 250, 400), values in (0, 1)
```

---

## 📊 论文参考实验指标 (Benchmark Results)

以下数据摘自原论文实验结果，供复现训练后对比参考：

### 多聚焦脉冲融合综合定量对比

| 测试集 | $Q_{MI}$ ↑ | $Q_{NICE}$ ↑ | $Q_G$ ↑ | $N^{abf}$ ↓ | $Q_E$ ↑ | $Q_Y$ ↑ | $VIF$ ↑ | $Q_{CB}$ ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Spike-Lytro** | 0.7126 | 0.8305 | 0.6404 | 0.0149 | 0.9382 | 0.9358 | 1.1683 | 0.7946 |
| **Spike-MFI-WHU** | 0.8375 | 0.8427 | 0.6991 | 0.0124 | 0.9341 | 0.9685 | 1.4017 | 0.8021 |
| **Real Multi-Focus Spikes** | 0.7681 | 0.8342 | 0.6169 | 0.0116 | 0.9200 | 0.8243 | 1.0065 | 0.7140 |

### 脉冲图像重建与轻量化对比（Spike-REDS & Real Dataset）

| 方法 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MSE ↓ | NIQE ↓ (Real) | Params (M) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TFI | 18.5661 | 0.5905 | 0.4976 | 0.06130 | 11.1064 | — |
| TFP | 25.5952 | 0.8140 | 0.3632 | 0.04474 | 9.0382 | — |
| **MFSPCS-Net (Ours)** | **39.6484** | **0.9764** | **0.0055** | **0.00042** | **5.7858** | **0.597** |

---

## 🗺️ 开发进度与计划 (Roadmap)

- [x] 完成脉冲相机基础模块（`.dat` / `.npy` I/O、`TFP` / `TFI` 重建、脉冲离散度聚焦评价）
- [x] 完成物理脉冲模拟器与 $\alpha$-Matte 边界散焦扩散数据集构建器
- [x] 完成 `MFSPCS-Net` 与 `SDBD-Net` 网络架构及组合损失函数实现
- [x] 完成双聚焦搜索流水线、全部客观评价指标与 PC 离线可视化 GUI
- [ ] 发布在 `SPIKE-MFIF-DUTS` 与 `SPIKE-DBD-DUT` 上训练完成的预训练权重（`T=41` / `T=21`）
- [ ] 提供真实采集的多聚焦脉冲样例数据与可视化对比图

---
```

---

## 📄 开源协议与致谢 (License & Acknowledgements)

本项目基于 [MIT License](LICENSE) 开源。代码设计与实验基准参考了脉冲视觉成像（TFP/TFI、SpikingSIM、Spike Dispersion）与多聚焦图像融合（$\alpha$-Matte DSE、CAFM、CBAM、ISTA-Net）等领域的相关开源研究，在此一并致谢。
