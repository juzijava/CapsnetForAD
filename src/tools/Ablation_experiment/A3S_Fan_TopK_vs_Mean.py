# -*- coding: utf-8 -*-
"""A3-S: Fan评分策略消融 (Top-2% MSE vs Mean MSE).

同一checkpoint、同一批录音，仅改变时序残差聚合方式；
两组分数分别按相同的5个胶囊特征近邻做分数归一化。
不需要事先准备任何CSV文件。

依赖: torch, numpy, h5py, scikit-learn, 项目中的 src.network.hundernet
运行位置: CapsnetForAD 项目根目录。
"""
import csv
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from src.network.hundernet import FanAutoEncoder

# =====================================================================
# 只修改这里！确保以下路径全部是Fan，不要误用Bearing模型/数据。
# =====================================================================
MODEL_PATH = r"D:/tools/Pycode/CapsnetForAD/workresult/model_nomon_fan_best.pth"
TEST_H5 = r"D:/tools/Pycode/CapsnetForAD/workresult/test_fan_nomon.h5"
TEST_DIR = r"D:/tools/Pycode/CapsnetForAD/data/fan/test"
OUTPUT_DIR = r"D:/tools/Pycode/CapsnetForAD/workresult/A3S_Fan"

FEATURE_KEY = "F_fan"
LABEL_KEY = "labels"
TOP_RATIO = 0.02
REFERENCE_NEIGHBORS = 5
EPS = 1e-8
# =====================================================================


def read_h5():
    if not Path(TEST_H5).is_file():
        raise FileNotFoundError(f"找不到Fan测试H5: {TEST_H5}")
    with h5py.File(TEST_H5, "r") as f:
        if FEATURE_KEY not in f or LABEL_KEY not in f:
            raise KeyError(f"H5缺少{FEATURE_KEY}/{LABEL_KEY}，现有字段: {list(f.keys())}")
        x = np.asarray(f[FEATURE_KEY][:], dtype=np.float32)
        y = np.asarray(f[LABEL_KEY][:]).reshape(-1)
    if x.ndim != 3 or x.shape[-1] != 384:
        raise ValueError(f"期望输入[N,T,384]，实际{x.shape}")
    if len(x) != len(y):
        raise ValueError(f"H5特征数量{len(x)} != 标签数量{len(y)}")
    if not np.isfinite(x).all():
        raise ValueError("H5特征包含NaN或Inf")
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"H5标签应为0正常、1异常，实际为{np.unique(y)}")
    return x, y.astype(int)


def read_file_domains(labels):
    """与原fan_test.py一致：sorted(WAV)后用文件名解析域。"""
    if not Path(TEST_DIR).is_dir():
        raise FileNotFoundError(f"找不到Fan测试WAV文件夹: {TEST_DIR}")
    names = sorted(f for f in os.listdir(TEST_DIR) if f.endswith(".wav"))
    if len(names) != len(labels):
        raise ValueError(f"WAV有{len(names)}个，H5有{len(labels)}条，无法配对")
    domains = []
    filename_labels = []
    for name in names:
        lower = name.lower()
        if ("source" in lower) == ("target" in lower):
            raise ValueError(f"WAV文件名无法唯一识别source/target: {name}")
        domains.append(1 if "target" in lower else 0)
        if "anomaly" in lower and "normal" not in lower:
            filename_labels.append(1)
        elif "normal" in lower and "anomaly" not in lower:
            filename_labels.append(0)
        else:
            filename_labels.append(None)
    if all(v is not None for v in filename_labels):
        bad = np.flatnonzero(np.asarray(filename_labels, dtype=int) != labels)
        if bad.size:
            i = int(bad[0])
            raise ValueError(
                f"WAV排序与H5标签不一致：第{i}条WAV={names[i]}，H5标签={labels[i]}。"
                "请核对生成H5时的文件顺序。"
            )
        print("[核对] WAV文件名中的正常/异常标签与H5标签逐条一致。")
    else:
        print("[警告] 无法从全部WAV文件名核对正常/异常标签；"
              "与原测试脚本相同，假设H5顺序等于排序后的WAV顺序。")
    return names, np.asarray(domains, dtype=int)


def model_and_scores(x):
    if not Path(MODEL_PATH).is_file():
        raise FileNotFoundError(f"找不到Fan模型: {MODEL_PATH}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FanAutoEncoder(input_dim=384, hidden_dim=32).to(device)
    state = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    top_raw, mean_raw, latent = [], [], []
    print(f"[设备] {device} | 待评估{len(x)}条Fan录音")
    with torch.no_grad():
        for i in range(len(x)):
            sample = torch.from_numpy(x[i:i + 1]).to(device)
            reconstruction, feat = model(sample, mask_ratio=0.0)
            # 与旧fan_test一致：先算每帧在384个维度上的平均MSE
            frame_mse = torch.mean((reconstruction - sample) ** 2, dim=2).cpu().numpy()[0]
            k = max(1, int(len(frame_mse) * TOP_RATIO))
            top_raw.append(float(np.sort(frame_mse)[-k:].mean()))
            mean_raw.append(float(np.mean(frame_mse)))
            latent.append(torch.mean(feat, dim=1).cpu().numpy()[0])
            if (i + 1) % 50 == 0 or i + 1 == len(x):
                print(f"[推理] {i + 1}/{len(x)}")
    top_raw = np.asarray(top_raw, dtype=np.float64)
    mean_raw = np.asarray(mean_raw, dtype=np.float64)
    latent = np.asarray(latent)
    if not (np.isfinite(top_raw).all() and np.isfinite(mean_raw).all() and np.isfinite(latent).all()):
        raise ValueError("异常分数或潜在特征出现NaN/Inf")
    return top_raw, mean_raw, latent


def normalize_by_same_neighbors(top_raw, mean_raw, latent):
    if len(latent) <= REFERENCE_NEIGHBORS:
        raise ValueError("测试样本数少于近邻数量+1")
    # 原Fan代码请求6个近邻并排除返回列表第1项，保留相同实现。
    nn = NearestNeighbors(n_neighbors=REFERENCE_NEIGHBORS + 1, metric="cosine")
    nn.fit(latent)
    _, indices = nn.kneighbors(latent)
    neighbors = indices[:, 1:]
    # 两个分支共享同一组近邻，但各自用对应的raw score建立参考尺度。
    top_ref = np.mean(top_raw[neighbors], axis=1)
    mean_ref = np.mean(mean_raw[neighbors], axis=1)
    top_norm = top_raw / (top_ref + EPS)
    mean_norm = mean_raw / (mean_ref + EPS)
    return top_norm, mean_norm


def score_metrics(y, scores):
    if np.unique(y).size != 2:
        raise ValueError("某个域内缺少正常或异常样本，无法计算ROC AUC")
    return roc_auc_score(y, scores), roc_auc_score(y, scores, max_fpr=0.1)


def main():
    x, y = read_h5()
    names, domains = read_file_domains(y)
    top_raw, mean_raw, latent = model_and_scores(x)
    top_norm, mean_norm = normalize_by_same_neighbors(top_raw, mean_raw, latent)
    out = Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    scores_path = out / "A3S_fan_scores.csv"
    with scores_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label", "domain", "top2_raw", "mean_raw", "top2_norm", "mean_norm"])
        for i, name in enumerate(names):
            writer.writerow([name, int(y[i]), "Target" if domains[i] else "Source",
                             top_raw[i], mean_raw[i], top_norm[i], mean_norm[i]])

    rows = []
    print("\n" + "=" * 102)
    print(f"{'Domain':<10} {'Top2 AUC':>10} {'Mean AUC':>10} {'Delta AUC':>11} {'Top2 pAUC':>12} {'Mean pAUC':>12} {'Delta pAUC':>12}")
    print("-" * 102)
    for domain_name, sel in [
        ("Overall", np.ones(len(y), dtype=bool)),
        ("Source", domains == 0),
        ("Target", domains == 1),
    ]:
        top_auc, top_pauc = score_metrics(y[sel], top_norm[sel])
        mean_auc, mean_pauc = score_metrics(y[sel], mean_norm[sel])
        rows.append([domain_name, int(sel.sum()), top_auc, mean_auc, top_auc - mean_auc,
                     top_pauc, mean_pauc, top_pauc - mean_pauc])
        print(f"{domain_name:<10} {top_auc:>10.4f} {mean_auc:>10.4f} {top_auc-mean_auc:>+11.4f} "
              f"{top_pauc:>12.4f} {mean_pauc:>12.4f} {top_pauc-mean_pauc:>+12.4f}")
    print("=" * 102)
    print("注：Delta = Top-2% - Mean；两组都使用5近邻归一化。")

    metrics_path = out / "A3S_fan_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["domain", "count", "top2_auc", "mean_auc", "delta_auc",
                         "top2_pauc", "mean_pauc", "delta_pauc"])
        writer.writerows(rows)
    print(f"\n已保存：\n  {scores_path}\n  {metrics_path}")
    print("验证提示：Top2归一化指标应与你之前Fan A5实验的Norm指标一致（相同模型、数据、顺序时）。")


if __name__ == "__main__":
    main()
