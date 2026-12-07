import csv
import os
from pathlib import Path
import numpy as np
import h5py
import torch
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from src.network.hundernet import FanAutoEncoder

# =====================================================================
# ① 用户配置区：仅需修改这里
# =====================================================================
CATEGORY = "Slider"   # Fan / ToyCar / ToyTrain / Bearing / Gearbox / Valve / Slider
MODEL_PATH = r"D:/tools/Pycode/CapsnetForAD/workresult/model_slider_best.pth"
TEST_H5 = r"D:/tools/Pycode/CapsnetForAD/workresult/test_slider_nomon.h5"
TEST_DIR = r"D:/tools/Pycode/CapsnetForAD/data/slider/test"
OUTPUT_DIR = r"D:/tools/Pycode/CapsnetForAD/workresult/A5_ablation"

# 与你原有的 car_test/fan_test/slider_test 保持一致：
# 使用 sorted(os.listdir(TEST_DIR)) 的 WAV 顺序匹配 H5 行，不需要外部文件名CSV。
# 重要：这是原测评脚本采用的“顺序一致”假设；不能仅靠排序证明匹配。
# 下方程序会额外核对数量，以及文件名若包含normal/anomaly时的标签一致性。

FEATURE_KEY = "F_fan"
LABEL_KEY = "labels"
EPS = 1e-8
# =====================================================================

DYNAMIC_CATEGORIES = {"toycar", "toytrain", "bearing", "gearbox"}
IMPACT_CATEGORIES = {"valve", "slider"}
ALL_CATEGORIES = DYNAMIC_CATEGORIES | IMPACT_CATEGORIES | {"fan"}


def read_test_data(h5_path):
    with h5py.File(h5_path, "r") as file:
        if FEATURE_KEY not in file or LABEL_KEY not in file:
            raise KeyError(
                f"H5字段不匹配。文件包含：{list(file.keys())}；"
                f"当前要求{FEATURE_KEY!r}和{LABEL_KEY!r}。"
            )
        x = np.asarray(file[FEATURE_KEY][:], dtype=np.float32)
        y = np.asarray(file[LABEL_KEY][:]).reshape(-1)
    if x.ndim != 3 or x.shape[-1] != 384:
        raise ValueError(f"模型输入需要[N,T,384]，实际为{x.shape}。")
    if len(x) != len(y):
        raise ValueError(f"特征样本数{len(x)}与标签数{len(y)}不匹配。")
    try:
        y = y.astype(np.int64)
    except (ValueError, TypeError) as exc:
        raise ValueError("labels必须是0正常、1异常的二元数值。") from exc
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"labels仅支持0/1，实际类别：{np.unique(y)}")
    if not np.isfinite(x).all():
        raise ValueError("H5特征包含NaN/Inf。")
    return x, y


def get_filenames(n_samples, h5_labels):
    """沿用原评测：测试目录WAV按文件名排序，按同一索引对应H5样本。"""
    folder = Path(TEST_DIR)
    if not folder.is_dir():
        raise FileNotFoundError(f"测试音频目录不存在：{folder}")
    # 与 sorted([f for f in os.listdir(test_dir) if f.endswith('.wav')]) 一致
    names = sorted(f for f in os.listdir(folder) if f.endswith('.wav'))
    if len(names) != n_samples:
        raise ValueError(
            f"测试目录里有{len(names)}个.wav，但H5中有{n_samples}行。"
            "原脚本要求这两者严格相等，请核对目录和H5。"
        )
    unknown = [name for name in names if "source" not in name.lower() and "target" not in name.lower()]
    ambiguous = [name for name in names if "source" in name.lower() and "target" in name.lower()]
    if unknown or ambiguous:
        raise ValueError(f"文件名无法唯一确定Source/Target：unknown={unknown[:3]}, ambiguous={ambiguous[:3]}")
    domains = np.asarray([1 if "target" in name.lower() else 0 for name in names], dtype=np.int64)

    # 可核验则核验：DCASE文件名通常带 normal / anomaly；若名字完整提供标签，则比较H5标签顺序。
    inferred_labels = []
    for name in names:
        lower = name.lower()
        if 'anomaly' in lower and 'normal' not in lower:
            inferred_labels.append(1)
        elif 'normal' in lower and 'anomaly' not in lower:
            inferred_labels.append(0)
        else:
            inferred_labels.append(None)
    if all(value is not None for value in inferred_labels):
        mismatches = np.flatnonzero(np.asarray(inferred_labels, dtype=np.int64) != h5_labels)
        if len(mismatches):
            examples = [(int(i), names[i], int(h5_labels[i]), inferred_labels[i]) for i in mismatches[:5]]
            raise ValueError(
                f"H5标签与按文件名排序的WAV标签不一致，共{len(mismatches)}处；"
                f"示例(行,文件, H5标签, 文件名标签)：{examples}。"
                "请先检查H5生成脚本，不要直接用错位的域标签做论文实验。"
            )
        print("已检查：WAV文件名中的normal/anomaly标签与H5 labels逐行一致。")
    else:
        print("提示：有的WAV文件名没有normal/anomaly字样；仅能检查数量，无法自动证明H5与WAV行顺序完全一致。")
    print("域标签按你原测评脚本的方式：按文件名排序，再查找source/target。")
    return names, domains


def load_model(category, device):
    hidden_dim = 24 if category in IMPACT_CATEGORIES else 32
    model = FanAutoEncoder(input_dim=384, hidden_dim=hidden_dim).to(device)
    # 适用于你当前使用state_dict保存权重的脚本。PyTorch 2.6默认weights_only=True。
    state = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError("checkpoint不是有效的模型state_dict，请检查保存方式。")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def run_inference(category, model, x_np, device):
    """完全沿用原始三份测试脚本的raw score计算方式。"""
    raw_scores = []
    features = []
    if category in DYNAMIC_CATEGORIES:
        eval_weights = torch.ones(384, device=device)
        eval_weights[:128], eval_weights[128:] = 0.1, 5.0
    if category in IMPACT_CATEGORIES:
        weights = torch.zeros(384, device=device)
        weights[45:85] = 15.0
        weights[173:213] = 3.0
        weights[90:120] = 0.5
        mask_weight = weights > 0

    with torch.no_grad():
        for i in range(len(x_np)):
            sample = torch.from_numpy(x_np[i:i+1]).to(device)
            recon, feat = model(sample, mask_ratio=0.0)
            if category == "fan":
                mse_per_frame = ((recon-sample)**2).mean(dim=2).cpu().numpy()[0]
                top_k = max(1, int(len(mse_per_frame) * 0.02))
                score = float(np.sort(mse_per_frame)[-top_k:].mean())
            elif category in DYNAMIC_CATEGORIES:
                score = float((((recon-sample)**2) * eval_weights.view(1,1,-1)).mean().item())
            else:
                # 原slider_test中的计算：分别对原始与重构求带符号和值的缩放因子。
                s_m = (sample * mask_weight).sum() / (mask_weight.sum() + EPS)
                r_m = (recon * mask_weight).sum() / (mask_weight.sum() + EPS)
                diff = torch.abs(recon/(r_m+EPS) - sample/(s_m+EPS)) * weights
                score = float(diff.mean().item())
            raw_scores.append(score)
            if category not in IMPACT_CATEGORIES:
                features.append(feat.mean(dim=1).cpu().numpy()[0])
            if (i+1) % 50 == 0 or i+1 == len(x_np):
                print(f"推理进度：{i+1}/{len(x_np)}")
    raw = np.asarray(raw_scores, dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError("原始异常分数包含NaN/Inf，请检查模型与形状缩放因子。")
    return raw, np.asarray(features) if features else None


def normalize_scores(category, raw, features, domains):
    """遵循原脚本：Fan=5近邻，Dynamic=14近邻，Impact=域内最低5分。"""
    if category in IMPACT_CATEGORIES:
        out = np.empty_like(raw)
        for d in (0, 1):
            mask = (domains == d)
            if np.sum(mask) < 5:
                raise ValueError(f"Domain={d}不足5条，无法按原算法计算最低5分均值。")
            ref = float(np.sort(raw[mask])[:5].mean())
            out[mask] = raw[mask] / (ref+EPS)
    else:
        n = 6 if category == "fan" else 15
        if len(raw) < n:
            raise ValueError(f"测试数据不足{n}条，无法使用原脚本规定的近邻数量。")
        if not np.isfinite(features).all():
            raise ValueError("胶囊特征包含NaN/Inf。")
        knn = NearestNeighbors(n_neighbors=n, metric="cosine")
        knn.fit(features)
        _, indices = knn.kneighbors(features)
        # 与原脚本保持一致：丢弃每行第一个返回的近邻。
        out = np.array([raw[i] / (raw[indices[i][1:]].mean()+EPS)
                        for i in range(len(raw))], dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError("归一化分数包含NaN/Inf。")
    return out


def metrics(y, s):
    if np.unique(y).size < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(y,s)), float(roc_auc_score(y,s,max_fpr=0.1))


def write_csv(path, fieldnames, records):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def main():
    category = CATEGORY.strip().lower()
    if category not in ALL_CATEGORIES:
        raise ValueError(f"CATEGORY不合法：{CATEGORY}；支持{sorted(ALL_CATEGORIES)}")
    for required in (MODEL_PATH, TEST_H5):
        if not Path(required).is_file():
            raise FileNotFoundError(f"模型/H5文件不存在：{required}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"A5归一化消融 | 类别：{CATEGORY} | 设备：{device}")
    x, y = read_test_data(TEST_H5)
    names, domains = get_filenames(len(x), y)
    print(f"测试样本：{len(x)}；Source={sum(domains==0)}；Target={sum(domains==1)}")
    model = load_model(category, device)
    raw, features = run_inference(category, model, x, device)
    norm = normalize_scores(category, raw, features, domains)

    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"A5_{category}"
    score_rows = [
        {"h5_row":i, "filename":names[i], "domain":"Target" if domains[i] else "Source",
         "label":int(y[i]), "raw_score":raw[i], "normalized_score":norm[i]}
        for i in range(len(x))
    ]
    scores_path = out_dir / f"{prefix}_scores.csv"
    write_csv(scores_path, list(score_rows[0]), score_rows)

    print("\n" + "="*96)
    print(f"{'Domain':<10} {'Raw AUC':>10} {'Norm AUC':>10} {'Delta AUC':>11} {'Raw pAUC':>11} {'Norm pAUC':>12} {'Delta pAUC':>12}")
    print("-"*96)
    rows = []
    for name, mask in (("Overall", np.ones(len(y),dtype=bool)),
                       ("Source", domains==0), ("Target", domains==1)):
        ra, rp = metrics(y[mask],raw[mask])
        na, npauc = metrics(y[mask],norm[mask])
        row = {"category":CATEGORY,"domain":name,"count":int(mask.sum()),
               "auc_raw":ra,"auc_normalized":na,"delta_auc":na-ra,
               "pauc_raw":rp,"pauc_normalized":npauc,"delta_pauc":npauc-rp}
        rows.append(row)
        print(f"{name:<10} {ra:>10.4f} {na:>10.4f} {na-ra:>+11.4f} {rp:>11.4f} {npauc:>12.4f} {npauc-rp:>+12.4f}")
    print("="*96)
    metric_path = out_dir / f"{prefix}_metrics.csv"
    write_csv(metric_path,list(rows[0]),rows)
    print(f"\n逐录音分数：{scores_path}\n评价指标：{metric_path}")
    if category in IMPACT_CATEGORIES:
        print("提示：域内最低5分的正数缩放不会改变各域内部AUC/pAUC（允许浮点误差）。")
    print("注意：如果H5行顺序与WAV名不匹配，分域指标和CSV文件名均不可信。")


if __name__ == "__main__":
    main()