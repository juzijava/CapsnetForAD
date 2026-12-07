# -*- coding: utf-8 -*-
"""Fan: 保留原始Fan训练方案，改用正常验证集MSE选checkpoint；训练期间绝不读取test。
将脚本放在CapsnetForAD项目内运行，保证src.network模块可以导入。
"""
import csv
import json
import random
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# 与上传的newstrain(1).py完全相同的模型模块
from src.network.hundernet import FanAutoEncoder

ROOT = Path(r"D:/tools/Pycode/CapsnetForAD")
TRAIN_H5 = ROOT / "workresult/train_fan_nomon.h5"
OUTDIR = ROOT / "workresult/CFC_Free"
SAVE_PATH = OUTDIR / "model_fan_CFCFree_val_best.pth"  # 不覆盖原先按test AUC选的权重
SPLIT_PATH = OUTDIR / "fan_val_split.json"
HISTORY_PATH = OUTDIR / "fan_val_history.csv"

SEED = 2026
VAL_COUNT = 100
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 1e-3
MASK_RATIO = 0.5


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def normal_validation_mse(model, loader, device):
    """不带mask的普通MSE；验证集只有正常训练录音，没有异常标签。"""
    model.eval()
    loss_sum = 0.0
    num_samples = 0
    for (batch_x,) in loader:
        batch_x = batch_x.to(device)
        recon, _ = model(batch_x, mask_ratio=0.0)
        per_sample = (recon - batch_x).square().reshape(len(batch_x), -1).mean(dim=1)
        loss_sum += per_sample.sum().item()
        num_samples += len(batch_x)
    return loss_sum / num_samples


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    if not TRAIN_H5.is_file():
        raise FileNotFoundError(f"找不到Fan正常训练H5: {TRAIN_H5}")
    with h5py.File(TRAIN_H5, "r") as f:
        if "F_fan" not in f:
            raise KeyError(f"训练H5缺少F_fan；实际键：{list(f.keys())}")
        x = torch.from_numpy(f["F_fan"][:]).float()
    if x.ndim != 3 or x.shape[-1] != 384:
        raise ValueError(f"预计训练特征形状[N,T,384]，实际{tuple(x.shape)}")
    if not 1 <= VAL_COUNT < len(x):
        raise ValueError(f"无效验证集大小VAL_COUNT={VAL_COUNT}，数据总数={len(x)}")

    # H5无可核实的逐样本域顺序时随机划分，避免猜测前990条均为Source
    all_indices = np.random.default_rng(SEED).permutation(len(x))
    val_indices = all_indices[:VAL_COUNT].tolist()
    train_indices = all_indices[VAL_COUNT:].tolist()
    SPLIT_PATH.write_text(json.dumps({
        "seed": SEED, "train_h5": str(TRAIN_H5), "total": len(x),
        "train_indices": train_indices, "validation_indices": val_indices,
        "checkpoint_rule": "minimum normal-validation unweighted MSE, eval mode, mask_ratio=0",
        "note": "random split; source/target composition unknown if H5 has no ordered domain metadata"
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    train_loader = DataLoader(TensorDataset(x[train_indices]), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(x[val_indices]), batch_size=BATCH_SIZE, shuffle=False)
    print(f"设备: {device} | 正常训练: {len(train_indices)} | 正常验证: {len(val_indices)}")
    print("训练期间不加载任何test录音或test标签；验证集为正常录音随机留出，域组成未经确认。")

    model = FanAutoEncoder(input_dim=384, hidden_dim=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn = nn.MSELoss()
    best_mse = float("inf")
    best_epoch = -1

    # 每轮输出验证MSE，以同一标尺比较checkpoint；保持100轮而不做test驱动早停
    with HISTORY_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_masked_mse", "normal_val_unmasked_mse", "learning_rate"])
        for epoch in range(1, EPOCHS + 1):
            model.train()
            train_sum, n_train = 0.0, 0
            progress = tqdm(train_loader, desc=f"Epoch [{epoch}/{EPOCHS}]")
            for (batch_x,) in progress:
                batch_x = batch_x.to(device)
                recon, _ = model(batch_x, mask_ratio=MASK_RATIO)
                loss = loss_fn(recon, batch_x)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_sum += loss.item() * len(batch_x)
                n_train += len(batch_x)
                progress.set_postfix(train_loss=f"{loss.item():.5f}")

            scheduler.step()  # 保留原始Fan代码的余弦退火
            train_loss = train_sum / n_train
            val_mse = normal_validation_mse(model, val_loader, device)
            writer.writerow([epoch, f"{train_loss:.9f}", f"{val_mse:.9f}", f"{optimizer.param_groups[0]['lr']:.10g}"])
            file.flush()  # 中断训练时也尽量留有历史日志
            print(f"Epoch {epoch:03d} | Masked train MSE={train_loss:.6f} | Normal val MSE={val_mse:.6f}")
            if np.isfinite(val_mse) and val_mse < best_mse:
                best_mse, best_epoch = val_mse, epoch
                torch.save(model.state_dict(), SAVE_PATH)  # 保留纯state_dict接口
                print(f"  [保存] 验证Loss下降，epoch={epoch}, path={SAVE_PATH}")

    print(f"训练结束：best_epoch={best_epoch}, best_normal_val_MSE={best_mse:.7f}")
    print(f"最佳模型: {SAVE_PATH}\n划分索引: {SPLIT_PATH}\n训练历史: {HISTORY_PATH}")
    print("下一步运行fan_eval_val.py。不可利用test AUC再次选择epoch或调整超参数。")


if __name__ == "__main__":
    main()
