# -*- coding: utf-8 -*-
"""Fan: 使用正常验证MSE所选checkpoint，保留原fan_test(2).py的Top2%+余弦6NN LDN评分。
注意：LDN使用整个development test集进行归一化，属于transductive评价。
"""
from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

# 保持与原Fan训练和测试脚本一致的模型导入
from src.network.hundernet import FanAutoEncoder

ROOT = Path(r"D:/tools/Pycode/CapsnetForAD")
MODEL_PATH = ROOT / "workresult/CFC_Free/model_fan_CFCFree_val_best.pth"
TEST_H5 = ROOT / "workresult/test_fan_nomon.h5"
TEST_DIR = ROOT / "data/fan/test"


def get_domains_from_h5(f, count):
    """如H5存储了与特征逐条对应的域或文件名，则优先使用。"""
    for key in ("domains", "domain_labels", "domain", "domain_ids"):
        if key not in f:
            continue
        values = np.asarray(f[key][:]).reshape(-1)
        if len(values) != count:
            continue
        if values.dtype.kind in "SUO":
            names = [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]
            if all("source" in s.lower() or "target" in s.lower() for s in names):
                return np.array([1 if "target" in s.lower() else 0 for s in names])
        elif np.isin(values, [0, 1]).all():
            return values.astype(int)
    for key in ("filenames", "file_names", "files", "paths", "file_paths"):
        if key not in f:
            continue
        values = np.asarray(f[key][:]).reshape(-1)
        if len(values) != count:
            continue
        names = [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]
        if all("source" in s.lower() or "target" in s.lower() for s in names):
            return np.array([1 if "target" in s.lower() else 0 for s in names])
    return None


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"找不到新权重：{MODEL_PATH}；请先运行fan_train_val.py")
    if not TEST_H5.is_file():
        raise FileNotFoundError(f"找不到测试H5: {TEST_H5}")

    with h5py.File(TEST_H5, "r") as f:
        if not {"F_fan", "labels"}.issubset(f.keys()):
            raise KeyError(f"测试H5需含F_fan和labels；实际键：{list(f.keys())}")
        x_test = torch.from_numpy(f["F_fan"][:]).float()
        labels = np.asarray(f["labels"][:]).reshape(-1).astype(int)
        domains = get_domains_from_h5(f, len(labels))
    if x_test.ndim != 3 or x_test.shape[-1] != 384 or len(x_test) != len(labels):
        raise ValueError(f"测试H5维度不匹配: X={tuple(x_test.shape)}, labels={labels.shape}")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("测试labels应是0=正常、1=异常。")

    if domains is None:
        # 与上传的fan_test(2).py相同的回退策略；只在样本数匹配时执行
        if not TEST_DIR.is_dir():
            raise FileNotFoundError(f"H5未提供domain且缺少测试wav目录: {TEST_DIR}")
        wavs = sorted(p.name for p in TEST_DIR.iterdir() if p.suffix.lower() == ".wav")
        if len(wavs) != len(labels):
            raise ValueError(f"wav文件数{len(wavs)} != H5录音数{len(labels)}，不可靠的domain对齐已拒绝")
        domains = np.array([1 if "target" in name.lower() else 0 for name in wavs], dtype=int)
        print("[警告] H5没有逐条文件名/域标签，假设H5样本顺序与sorted(wav)一致。")
        print("        请根据生成H5的代码核实该顺序，否则Source/Target结果可能错位！")

    model = FanAutoEncoder(input_dim=384, hidden_dim=32).to(device)
    try:
        state = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    except TypeError:  # 旧版PyTorch兼容
        state = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"加载Fan正常验证Loss选权重: {MODEL_PATH}")

    raw_scores, features = [], []
    with torch.no_grad():
        for i in range(len(x_test)):
            sample = x_test[i:i+1].to(device)
            recon, feat = model(sample, mask_ratio=0.0)  # 与原Fan测试一致
            mse_per_frame = (recon - sample).square().mean(dim=2).cpu().numpy()[0]
            top_k = max(1, int(len(mse_per_frame) * 0.02))
            raw_scores.append(float(np.sort(mse_per_frame)[-top_k:].mean()))
            features.append(feat.mean(dim=1).cpu().numpy()[0])

    raw_scores = np.asarray(raw_scores, dtype=np.float64)
    features = np.asarray(features, dtype=np.float64)
    if len(raw_scores) < 6:
        raise ValueError("Fan LDN至少需要6条测试录音")
    knn = NearestNeighbors(n_neighbors=6, metric="cosine")
    knn.fit(features)
    _, neighbors = knn.kneighbors(features)
    ldn_scores = []
    for i, indices in enumerate(neighbors):
        # 显式剔除自身，避免重复样本时自身未出现在第一位置
        ref_indices = [int(j) for j in indices if int(j) != i][:5]
        if len(ref_indices) != 5:
            raise ValueError("某条录音未找到5个非自身的参考邻居。")
        mean_ref = float(np.mean(raw_scores[ref_indices]))
        ldn_scores.append(raw_scores[i] / (mean_ref + 1e-8))
    ldn_scores = np.asarray(ldn_scores, dtype=np.float64)

    def report(name, mask):
        y, scores = labels[mask], ldn_scores[mask]
        if len(np.unique(y)) != 2:
            print(f"{name:<15} | 无法计算：该域无足够的正常/异常标签 (N={len(y)})")
            return
        auc = roc_auc_score(y, scores)
        pauc = roc_auc_score(y, scores, max_fpr=0.1)
        print(f"{name:<15} | {auc:.4f}     | {pauc:.4f}    | N={len(y)}")

    print("\n" + "=" * 67)
    print("Fan正常验证Loss选权重后的结果（不可再用test AUC选择checkpoint）")
    print(f"{'Domain':<15} | {'AUC':<10} | {'pAUC (0.1)':<12} | Count")
    print("-" * 67)
    report("Overall", np.ones(len(labels), dtype=bool))
    report("Source", domains == 0)
    report("Target", domains == 1)
    print("=" * 67)
    print("说明：LDN从整个test集合寻找近邻，是transductive评分；本test此前已用于方法开发。")


if __name__ == "__main__":
    evaluate()
