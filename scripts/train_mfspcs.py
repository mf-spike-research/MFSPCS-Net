"""
MFSPCS-Net 训练脚本 (对应论文第 3 章 3.5.1 节)

默认训练超参数严格对应论文实验设置:
- 数据集: SPIKE-MFIF-DUTS
- 优化器: Adam, lr = 1e-3
- 学习率调度: 共 1200 次迭代, 在第 700 与 1000 次降低为原值的 1/5 (gamma = 0.2)
- 批大小: batch_size = 8
- 损失函数: L_loss = lambda * L_L1 + (1 - lambda) * L_gra

使用示例:
    python scripts/train_mfspcs.py --config configs/mfspcs_config.yaml
"""

import argparse
import csv
import random
from pathlib import Path
import sys
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from spike_mff.datasets import SpikeMFIFDataset
from spike_mff.losses import MFSPCSLoss
from spike_mff.metrics import compute_psnr, compute_ssim
from spike_mff.models import MFSPCSNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@torch.no_grad()
def validate(
    model: MFSPCSNet,
    val_loader: DataLoader,
    criterion: MFSPCSLoss,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    n_samples = 0

    for batch in val_loader:
        sa = batch["spike_a"].to(device)
        sb = batch["spike_b"].to(device)
        gt = batch["gt"].to(device)

        pred = torch.clamp(model(sa, sb), 0.0, 1.0)
        loss, _ = criterion(pred, gt)

        bs = sa.shape[0]
        total_loss += float(loss.item()) * bs
        pred_np = pred.detach().cpu().numpy()
        gt_np = gt.detach().cpu().numpy()
        for i in range(bs):
            total_psnr += compute_psnr(pred_np[i, 0], gt_np[i, 0])
            total_ssim += compute_ssim(pred_np[i, 0], gt_np[i, 0])
        n_samples += bs

    denom = max(n_samples, 1)
    return {
        "val_loss": total_loss / denom,
        "val_psnr": total_psnr / denom,
        "val_ssim": total_ssim / denom,
    }


def train(cfg: Dict[str, Any], resume_path: str = "") -> None:
    set_seed(int(cfg["experiment"].get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    save_dir = Path(cfg["experiment"]["save_dir"])
    log_dir = Path(cfg["experiment"]["log_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # 1. 数据集与加载器
    dcfg = cfg["data"]
    root = Path(dcfg["dataset_root"])
    patch = tuple(dcfg["train_patch_size"]) if dcfg.get("train_patch_size") else None
    crop_hw = tuple(dcfg.get("crop_size", [250, 400]))

    train_set = SpikeMFIFDataset(
        root=root / dcfg["train_split"],
        spike_length=int(dcfg["spike_length"]),
        patch_size=patch,
        augment=True,
        online_simulate=bool(dcfg.get("online_simulate", False)),
        height=crop_hw[0],
        width=crop_hw[1],
    )
    val_set = SpikeMFIFDataset(
        root=root / dcfg["val_split"],
        spike_length=int(dcfg["spike_length"]),
        patch_size=None,
        augment=False,
        online_simulate=bool(dcfg.get("online_simulate", False)),
        height=crop_hw[0],
        width=crop_hw[1],
    )
    if len(train_set) == 0:
        raise RuntimeError(f"未在 {root / dcfg['train_split']} 找到训练样本，请先运行 scripts/build_datasets.py 构建数据集。")

    tcfg = cfg["train"]
    train_loader = DataLoader(
        train_set,
        batch_size=int(tcfg["batch_size"]),
        shuffle=True,
        num_workers=int(dcfg.get("num_workers", 4)),
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = (
        DataLoader(val_set, batch_size=1, shuffle=False, num_workers=2)
        if len(val_set) > 0
        else None
    )

    # 2. 构建 MFSPCS-Net、损失函数与优化器
    mcfg = cfg["model"]
    model = MFSPCSNet(
        spike_length=int(mcfg["spike_length"]),
        base_channels=int(mcfg["base_channels"]),
        sparse_channels=int(mcfg["sparse_channels"]),
        num_ista_iters=int(mcfg["num_ista_iters"]),
        num_heads=int(mcfg["num_heads"]),
        stability_scale=float(mcfg["stability_scale"]),
        clip_max=float(mcfg["clip_max"]),
        share_ista_weights=bool(mcfg.get("share_ista_weights", True)),
    ).to(device)

    n_params, n_params_m = model.count_parameters()
    print(f"[MFSPCS-Net] Device={device} | Trainable Params={n_params:,} ({n_params_m:.3f} M)")

    lcfg = cfg["loss"]
    criterion = MFSPCSLoss(
        lambda_l1=float(lcfg["lambda_l1"]),
        grad_operator=str(lcfg.get("grad_operator", "sobel")),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(tcfg["lr"]),
        betas=tuple(tcfg.get("betas", [0.9, 0.999])),
        weight_decay=float(tcfg.get("weight_decay", 0.0)),
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[int(m) for m in tcfg["lr_milestones"]],
        gamma=float(tcfg["lr_gamma"]),
    )

    start_epoch = 1
    best_psnr = -1.0
    if resume_path:
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_psnr = float(ckpt.get("best_psnr", -1.0))
        print(f"[Resume] Loaded checkpoint from {resume_path} (epoch={start_epoch - 1})")

    csv_path = log_dir / "train_metrics.csv"
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if start_epoch == 1:
            writer.writerow(["epoch", "lr", "train_loss", "train_l1", "train_grad", "val_loss", "val_psnr", "val_ssim"])

    total_epochs = int(tcfg["total_epochs"])
    grad_clip = float(tcfg.get("grad_clip_norm", 5.0))
    save_interval = int(tcfg.get("save_interval", 50))
    val_interval = int(tcfg.get("val_interval", 20))

    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        sum_total, sum_l1, sum_grad, steps = 0.0, 0.0, 0.0, 0

        for batch in train_loader:
            sa = batch["spike_a"].to(device)
            sb = batch["spike_b"].to(device)
            gt = batch["gt"].to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = model(sa, sb)
            loss, info = criterion(pred, gt)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            sum_total += info["total"]
            sum_l1 += info["l1"]
            sum_grad += info["grad"]
            steps += 1

        scheduler.step()
        lr_cur = optimizer.param_groups[0]["lr"]
        avg_loss = sum_total / max(steps, 1)
        avg_l1 = sum_l1 / max(steps, 1)
        avg_grad = sum_grad / max(steps, 1)

        val_info = {"val_loss": -1.0, "val_psnr": -1.0, "val_ssim": -1.0}
        if val_loader is not None and (epoch % val_interval == 0 or epoch == total_epochs):
            val_info = validate(model, val_loader, criterion, device)
            if val_info["val_psnr"] > best_psnr:
                best_psnr = val_info["val_psnr"]
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "best_psnr": best_psnr,
                        "config": cfg,
                    },
                    save_dir / "best.pth",
                )

        if epoch % save_interval == 0 or epoch == total_epochs:
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_psnr": best_psnr,
                    "config": cfg,
                },
                save_dir / f"epoch_{epoch:04d}.pth",
            )

        print(
            f"[Epoch {epoch:04d}/{total_epochs}] lr={lr_cur:.2e} | "
            f"loss={avg_loss:.5f} (l1={avg_l1:.5f}, grad={avg_grad:.5f}) | "
            f"val_psnr={val_info['val_psnr']:.2f} val_ssim={val_info['val_ssim']:.4f}"
        )

        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [epoch, lr_cur, avg_loss, avg_l1, avg_grad, val_info["val_loss"], val_info["val_psnr"], val_info["val_ssim"]]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MFSPCS-Net (Chapter 3)")
    parser.add_argument("--config", type=str, default="configs/mfspcs_config.yaml")
    parser.add_argument("--resume", type=str, default="", help="可选断点恢复权重路径")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train(cfg, resume_path=args.resume)


if __name__ == "__main__":
    main()
