# -*- coding: utf-8 -*-
"""ToyTrain: 原有动态加权训练 + 正常训练集验证Loss选权重（不接触test）。

运行位置：CapsnetForAD 项目根目录。
依赖：torch numpy h5py tqdm ncps（网络文件仍为 src/network/hundernet.py）。
"""
import json
import os
import random
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.network.hundernet import FanAutoEncoder

ROOT = Path(r"/")
TRAIN_H5 = ROOT / "workresult/train_toytrain_nomon.h5"
SAVE_PATH = ROOT / "workresult/model_toytrain_val_best.pth"
SPLIT_PATH = ROOT / "workresult/toytrain_val_split.json"
LOG_PATH = ROOT / "workresult/toytrain_val_history.csv"

SEED = 2026
VAL_COUNT = 100  # 从原正常训练H5取100条作验证；其余训练，test绝不参与
BATCH_SIZE = 16
EPOCHS = 100
LR = 1e-4
MASK_RATIO = 0.85


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DynamicWeightedLoss(nn.Module):
    """严格保留原 ToyTrain loss: 前128维0.05，其余为2.0+0.5*epoch。"""

    def __init__(self):
        super().__init__()
        self.register_buffer("base_weights", torch.ones(384))

    def forward(self, recon: torch.Tensor, target: torch.Tensor, epoch: int):
        weights = self.base_weights.clone().to(recon.device)
        weights[:128] = 0.05
        dynamic_factor = 2.0 + epoch * 0.5  # ToyTrain；ToyCar才是5.0+epoch*1.5
        weights[128:] = dynamic_factor
        return (((recon - target) ** 2) * weights.view(1, 1, -1)).mean()


def split_normal_data(x: torch.Tensor, val_count: int = VAL_COUNT):
    """H5无可靠逐样本域标签时，随机分出正常验证集，不假定前990条是source。"""
    n = len(x)
    if not 1 <= val_count < n:
        raise ValueError(f"VAL_COUNT={val_count} 必须在1到{n-1}之间")
    idx = np.random.default_rng(SEED).permutation(n)
    return idx[val_count:].tolist(), idx[:val_count].tolist()


@torch.no_grad()
def validation_loss(model: nn.Module, loader, device):
    """固定、无标签、无epoch权重的普通重构MSE；避免动态权重随epoch增长影响选模。"""
    model.eval()  # hundernet.py 在 eval() 下自动关闭Bernoulli mask
    loss_sum, item_count = 0.0, 0
    for (batch_x,) in loader:
        batch_x = batch_x.to(device)
        recon, _ = model(batch_x, mask_ratio=0.0)
        per_sample_loss = ((recon - batch_x) ** 2).reshape(len(batch_x), -1).mean(dim=1)
        loss_sum += per_sample_loss.sum().item()
        item_count += len(batch_x)
    return loss_sum / item_count


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not TRAIN_H5.is_file():
        raise FileNotFoundError(f"缺少正常训练H5: {TRAIN_H5}")
    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 与原代码一致：不重新提取或归一化特征
    with h5py.File(TRAIN_H5, "r") as f:
        if "F_fan" not in f:
            raise KeyError(f"{TRAIN_H5} 中没有 'F_fan'，实际键: {list(f.keys())}")
        x = torch.from_numpy(f["F_fan"][:]).float()
    if x.ndim != 3 or x.shape[-1] != 384:
        raise ValueError(f"预期数据形状[N,T,384]，得到{x.shape}")

    train_idx, val_idx = split_normal_data(x)
    train_loader = DataLoader(TensorDataset(x[train_idx]), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(x[val_idx]), batch_size=BATCH_SIZE, shuffle=False)
    print(f"设备: {device} | 正常训练: {len(train_idx)} | 正常验证: {len(val_idx)}")
    print("注意：如果H5没有域标签，这里是随机留出，不保证验证集全部来自Source。")
    print("训练过程中不会读取任何test录音或异常标签。")

    # 保存划分索引供复现；只保存索引，不修改原H5
    SPLIT_PATH.write_text(json.dumps({
        "seed": SEED, "source_h5": str(TRAIN_H5), "total_count": len(x),
        "train_indices": train_idx, "validation_indices": val_idx,
        "checkpoint_rule": "lowest held-out normal reconstruction MSE (eval mode, no masking)",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    model = FanAutoEncoder(input_dim=384, hidden_dim=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = DynamicWeightedLoss().to(device)
    best_val_loss = float("inf")
    best_epoch = -1
    rows = ["epoch,train_dynamic_weighted_loss,val_unweighted_mse"]

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss_total, n_train = 0.0, 0
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch}/{EPOCHS}]")
        for (batch_x,) in pbar:
            batch_x = batch_x.to(device)
            recon, _ = model(batch_x, mask_ratio=MASK_RATIO)
            loss = criterion(recon, batch_x, epoch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss_total += loss.item() * len(batch_x)
            n_train += len(batch_x)
            pbar.set_postfix(train_loss=f"{loss.item():.5f}")

        train_loss = train_loss_total / n_train
        val_loss = validation_loss(model, val_loader, device)
        rows.append(f"{epoch},{train_loss:.9f},{val_loss:.9f}")
        print(f"Epoch {epoch:03d} | Dynamic train loss={train_loss:.6f} | "
              f"Normal val MSE={val_loss:.6f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            # 仍保存纯 state_dict，兼容你的原有评估脚本加载接口
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  [保存] 验证Loss下降，epoch={epoch}, path={SAVE_PATH}")

    LOG_PATH.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"\n训练完成：best_epoch={best_epoch}, best_normal_val_MSE={best_val_loss:.7f}")
    print(f"新权重（不会覆盖旧best-AUC权重）：{SAVE_PATH}")
    print(f"划分记录：{SPLIT_PATH}\nLoss曲线CSV：{LOG_PATH}")
    print("下一步：单独运行 toytrain_eval_val.py；勿用test结果再选epoch。")


if __name__ == "__main__":
    main()
