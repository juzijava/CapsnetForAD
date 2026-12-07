# -*- coding: utf-8 -*-
"""只评估 toytrain_train_val.py 按正常验证Loss选出的checkpoint。

保留原 car_test(3).py 的:
- 测试H5中 F_fan 和 labels
- 加权残差(前128维0.1，后256维5.0)
- 余弦15近邻，排除第一个后14个作为LDN参考
- Overall / Source / Target AUC与标准化pAUC
注意：LDN依赖整个测试集合（transductive），不是纯独立逐条打分。
"""
from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from src.network.hundernet import FanAutoEncoder

ROOT = Path(r"/")
MODEL_PATH = ROOT / "workresult/model_toytrain_val_best.pth"
TEST_H5 = ROOT / "workresult/test_toytrain_nomon.h5"
TEST_DIR = ROOT / "data/ToyTrain/test"


def load_domains_from_h5(f, count):
    """优先使用H5逐样本domain信息；缺失时暂返回None。"""
    for key in ("domains", "domain_labels", "domain", "domain_ids"):
        if key not in f:
            continue
        a = np.asarray(f[key][:]).reshape(-1)
        if len(a) != count:
            continue
        if a.dtype.kind in "SUO":
            labels = [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in a]
            return np.array([1 if "target" in v.lower() else 0 for v in labels], dtype=np.int64)
        if np.isin(a, [0, 1]).all():
            return a.astype(np.int64)
    for key in ("filenames", "file_names", "files", "paths", "file_paths"):
        if key in f:
            a = np.asarray(f[key][:]).reshape(-1)
            if len(a) == count:
                names = [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in a]
                return np.array([1 if "target" in n.lower() else 0 for n in names], dtype=np.int64)
    return None


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"缺少新权重: {MODEL_PATH}。请先运行 toytrain_train_val.py")
    if not TEST_H5.is_file():
        raise FileNotFoundError(f"缺少测试H5: {TEST_H5}")

    with h5py.File(TEST_H5, "r") as f:
        if not {"F_fan", "labels"}.issubset(f.keys()):
            raise KeyError(f"测试H5需含 F_fan、labels；实际有: {list(f.keys())}")
        x_test = torch.from_numpy(f["F_fan"][:]).float()
        y_test = np.asarray(f["labels"][:]).reshape(-1).astype(np.int64)
        domain_labels = load_domains_from_h5(f, len(y_test))

    if x_test.ndim != 3 or x_test.shape[-1] != 384 or len(x_test) != len(y_test):
        raise ValueError(f"测试数据形状不匹配：X={tuple(x_test.shape)}, y={y_test.shape}")
    if not np.isin(y_test, [0, 1]).all():
        raise ValueError("测试labels应编码为0=normal、1=anomaly")

    if domain_labels is None:
        # 原文件假定：H5样本顺序等于测试wav文件名字典序；保留但明确提醒。
        if not TEST_DIR.is_dir():
            raise FileNotFoundError(f"测试H5缺少域标签且找不到wav目录: {TEST_DIR}")
        audio_files = sorted(p.name for p in TEST_DIR.iterdir() if p.suffix.lower() == ".wav")
        if len(audio_files) != len(y_test):
            raise ValueError(f"测试wav数{len(audio_files)}与H5样本数{len(y_test)}不符，不能可靠计算分域指标")
        domain_labels = np.array([1 if "target" in name.lower() else 0 for name in audio_files])
        print("[注意] H5缺少逐样本文件名/域信息：按原脚本假定H5顺序与sorted(wav)一致。")
        print("       请核对H5特征提取脚本中的实际文件顺序，否则Source/Target AUC可能错位。")

    model = FanAutoEncoder(input_dim=384, hidden_dim=32).to(device)
    try:
        state = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    except TypeError:  # 兼容旧版PyTorch
        state = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state)
    model.eval()   # hundernet.py 的 eval 模式会禁用mask
    print(f"加载验证集Loss选出的模型: {MODEL_PATH}")

    weights = torch.ones(384, device=device)
    weights[:128] = 0.1
    weights[128:] = 5.0
    raw_scores, all_features = [], []

    with torch.no_grad():
        for i in range(len(x_test)):
            sample = x_test[i:i+1].to(device)
            recon, feat = model(sample, mask_ratio=0.0)
            diff = (recon - sample).square() * weights.view(1, 1, -1)
            raw_scores.append(diff.mean().item())
            all_features.append(feat.mean(dim=1).cpu().numpy()[0])

    raw_scores = np.asarray(raw_scores, dtype=np.float64)
    all_features = np.asarray(all_features, dtype=np.float64)
    n_neighbors = 15
    if len(raw_scores) < n_neighbors:
        raise ValueError(f"LDN需至少{n_neighbors}条测试录音；当前只有{len(raw_scores)}条")
    knn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
    knn.fit(all_features)
    _, neighbors = knn.kneighbors(all_features)
    # 排除self；防止极端重复特征导致第一个邻居不是self
    ldn_scores = []
    for i, idx in enumerate(neighbors):
        others = [int(j) for j in idx if int(j) != i][:14]
        if len(others) != 14:
            raise ValueError("无法获取14个非自身邻居")
        avg = np.mean(raw_scores[others])
        ldn_scores.append(raw_scores[i] / (avg + 1e-8))
    ldn_scores = np.asarray(ldn_scores)

    def show_metrics(name, mask):
        y, s = y_test[mask], ldn_scores[mask]
        if len(np.unique(y)) != 2:
            print(f"{name:<15} | 无法计算：该分组缺少某个标签")
            return
        auc = roc_auc_score(y, s)
        pauc = roc_auc_score(y, s, max_fpr=0.1)
        print(f"{name:<15} | {auc:.4f}     | {pauc:.4f}    | N={len(y)}")

    print("\n" + "=" * 67)
    print("验证Loss选权重后的ToyTrain结果（不能拿此AUC再次挑选checkpoint）")
    print(f"{'Domain':<15} | {'AUC':<10} | {'pAUC (0.1)':<12} | Count")
    print("-" * 67)
    show_metrics("Overall", np.ones(len(y_test), dtype=bool))
    show_metrics("Source", domain_labels == 0)
    show_metrics("Target", domain_labels == 1)
    print("=" * 67)
    print("说明：LDN参考来自本次test集合，是transductive评分；这仍是已用于过往开发的development test。")


if __name__ == "__main__":
    evaluate()
