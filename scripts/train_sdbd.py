"""
SDBD-Net 脉冲散焦区域检测网络训练脚本 (对应论文第 4 章 4.6.1 节)

默认训练超参数严格对应论文实验设置:
- 数据集: SPIKE-DBD-DUT (600 训练 / 100 测试)
- 优化器: Adam, 初始学习率 1e-4
- 学习率调度: 总计 2000 次迭代, 第 1000 / 2000 次降低为原值的 1/5 (gamma = 0.2)
- 批大小: batch_size = 4
- 损失函数: L_loss = alpha * L_BCE + beta * L_SSIM + lambda * L_IoU

使用示例:
    python scripts/train_sdbd.py --config configs/sdbd_config.yaml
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

from spike_mff.datasets import SpikeDBDDataset
from spike_mff.losses import SDBDLoss
from spike_mff.metrics import compute_segmentation_metrics
from spike_mff.models import SDBDNet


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
    model: SDBDNet,
    val_loader: DataLoader,
    criterion: SDBDLoss,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    sum_loss, sum_iou, sum_dice, sum_mae, n = 0.0, 0.0, 0.0, 0.0, 0
    for batch in val_loader:
        s = batch["spike"].to(device)
        m = batch["mask"].to(device)
        pred = model(s)
        loss, _ = criterion(pred, m)

        bs = s.shape[0]
        sum_loss += float(loss.item()) * bs
        p_np = pred.detach().cpu().numpy()
        m_np = m.detach().cpu().numpy()
        for i in range(bs):
            seg = compute_segmentation_metrics(p_np[i, 0], m_np[i, 0])
            sum_iou += seg["IoU"]
            sum_dice += seg["Dice"]
            sum_mae += seg["MAE"]
        n += bs

    denom = max(n, 1)
    return {
        "val_loss": sum_loss / denom,
        "val_iou": sum_iou / denom,
        "val_dice": sum_dice / denom,
        "val_mae": sum_mae / denom,
    }


def train(cfg: Dict[str, Any], resume_path: str = "") -> None:
    set_seed(int(cfg["experiment"].get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    save_dir = Path(cfg["experiment"]["save_dir"])
    log_dir = Path(cfg["experiment"]["log_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    dcfg = cfg["data"]
    root = Path(dcfg["dataset_root"])
    patch = tuple(dcfg["train_patch_size"]) if dcfg.get("train_patch_size") else None
    img_hw = tuple(dcfg.get("image_size", [250, 400]))

    train_set = SpikeDBDDataset(
        root=root / dcfg["train_split"],
        spike_length=int(dcfg["spike_length"]),
        patch_size=patch,
        augment=True,
        height=img_hw[0],
        width=img_hw[1],
    )
    val_set = SpikeDBDDataset(
        root=root / dcfg["val_split"],
        spike_length=int(dcfg["spike_length"]),
        patch_size=None,
        augment=False,
        height=img_hw[0],
        width=img_hw[1],
    )
    if len(train_set) == 0:
        raise RuntimeError(f"未在 {root / dcfg['train_split']} 找到 SPIKE-DBD-DUT 训练样本。")

    tcfg = cfg["train"]
    train_loader = DataLoader(
        train_set,
        batch_size=int(tcfg["batch_size"]),
        shuffle=True,
        num_workers=int(dcfg.get("num_workers", 4)),
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=2) if len(val_set) > 0 else None

    mcfg = cfg["model"]
    model = SDBDNet(
        spike_length=int(mcfg["spike_length"]),
        embed_channels=int(mcfg["embed_channels"]),
        encoder_channels=mcfg["encoder_channels"],
        mser_hidden_channels=int(mcfg["mser_hidden_channels"]),
        sobel_mode=str(mcfg.get("sobel_mode", "xy")),
        attention_mode=str(mcfg.get("attention_mode", "channel")),
    ).to(device)

    n_params, n_params_m = model.count_parameters()
    print(f"[SDBD-Net] Device={device} | Trainable Params={n_params:,} ({n_params_m:.3f} M)")

    lcfg = cfg["loss"]
    criterion = SDBDLoss(
        alpha_bce=float(lcfg["alpha_bce"]),
        beta_ssim=float(lcfg["beta_ssim"]),
        lambda_iou=float(lcfg["lambda_iou"]),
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
    best_iou = -1.0
    if resume_path:
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_iou = float(ckpt.get("best_iou", -1.0))

    csv_path = log_dir / "sdbd_train_metrics.csv"
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        if start_epoch == 1:
            csv.writer(f).writerow(["epoch", "lr", "loss", "bce", "ssim", "iou_loss", "val_loss", "val_iou", "val_mae"])

    total_epochs = int(tcfg["total_epochs"])
    grad_clip = float(tcfg.get("grad_clip_norm", 5.0))
    save_interval = int(tcfg.get("save_interval", 100))
    val_interval = int(tcfg.get("val_interval", 20))

    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        s_tot, s_bce, s_ssim, s_iou, steps = 0.0, 0.0, 0.0, 0.0, 0

        for batch in train_loader:
            s = batch["spike"].to(device)
            m = batch["mask"].to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = model(s)
            loss, info = criterion(pred, m)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            s_tot += info["total"]
            s_bce += info["bce"]
            s_ssim += info["ssim"]
            s_iou += info["iou"]
            steps += 1

        scheduler.step()
        lr_cur = optimizer.param_groups[0]["lr"]
        avg_tot = s_tot / max(steps, 1)
        avg_bce = s_bce / max(steps, 1)
        avg_ssim = s_ssim / max(steps, 1)
        avg_iou = s_iou / max(steps, 1)

        val_info = {"val_loss": -1.0, "val_iou": -1.0, "val_mae": -1.0}
        if val_loader is not None and (epoch % val_interval == 0 or epoch == total_epochs):
            val_info = validate(model, val_loader, criterion, device)
            if val_info["val_iou"] > best_iou:
                best_iou = val_info["val_iou"]
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "best_iou": best_iou,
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
                    "best_iou": best_iou,
                    "config": cfg,
                },
                save_dir / f"epoch_{epoch:04d}.pth",
            )

        print(
            f"[Epoch {epoch:04d}/{total_epochs}] lr={lr_cur:.2e} | "
            f"loss={avg_tot:.4f} (bce={avg_bce:.4f}, ssim={avg_ssim:.4f}, iou={avg_iou:.4f}) | "
            f"val_iou={val_info['val_iou']:.4f} val_mae={val_info['val_mae']:.4f}"
        )
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [epoch, lr_cur, avg_tot, avg_bce, avg_ssim, avg_iou, val_info["val_loss"], val_info["val_iou"], val_info["val_mae"]]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SDBD-Net (Chapter 4)")
    parser.add_argument("--config", type=str, default="configs/sdbd_config.yaml")
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()
    train(load_config(args.config), resume_path=args.resume)


if __name__ == "__main__":
    main()
