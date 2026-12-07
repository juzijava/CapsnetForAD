"""Evaluate once after label-free checkpoint selection; NEVER select by test AUC.

Based on uploaded Slider V5 scoring. Verify model, weights, H5, and WAV/H5
ordering before using as a Valve result. Uses transductive per-domain calibration.
"""
from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

# Same architecture as valve_train_val.py (source training used hundernet).
from src.network.hundernet import FanAutoEncoder

ROOT = Path(r"D:/tools/Pycode/CapsnetForAD")
MODEL_PATH = ROOT / "workresult/CFC_Free/model_valve_CFCFree_val_best.pth"
TEST_H5 = ROOT / "workresult/test_valve_nomon.h5"
TEST_DIR = ROOT / "data/valve/test"
FEATURE_KEY = "F_fan"
LABEL_KEY = "labels"
HIDDEN_DIM = 24  # Must agree with training; CHECK actual Valve implementation.


def surgical_weights(device):
    # From uploaded Slider V5. CHANGE if original Valve used different weights.
    weights = torch.zeros(384, device=device)
    weights[45:85] = 15.0
    weights[173:213] = 3.0
    weights[90:120] = 0.5
    return weights


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FanAutoEncoder(input_dim=384, hidden_dim=HIDDEN_DIM).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()
    with h5py.File(TEST_H5, "r") as h5:
        samples = torch.from_numpy(h5[FEATURE_KEY][:]).float()
        labels = np.asarray(h5[LABEL_KEY][:]).reshape(-1)
    wav_files = sorted(p for p in TEST_DIR.iterdir() if p.suffix.lower() == ".wav")
    domains = np.array([1 if "target" in p.name.lower() else 0 for p in wav_files], dtype=int)
    if len(samples) != len(labels) or len(samples) != len(wav_files):
        raise ValueError(f"H5 samples={len(samples)}, labels={len(labels)}, WAV={len(wav_files)}")
    if not (np.any(domains == 0) and np.any(domains == 1)):
        raise ValueError("Cannot find both source and target domains in WAV filenames")
    print("必须确认排序后的WAV文件顺序与H5样本顺序相同，否则分域指标无效。")
    print("评分：原Slider V5的加权归一化L1 + 分域最小5样本均值归一化（transductive）。")

    weights = surgical_weights(device)
    mask = weights > 0
    raw = []
    with torch.no_grad():
        for i in range(len(samples)):
            x = samples[i:i + 1].to(device)
            recon, _ = model(x, mask_ratio=0.0)
            # Preserve the supplied Slider V5 inference procedure.
            x_mean = (x * mask).sum() / (mask.sum() + 1e-8)
            r_mean = (recon * mask).sum() / (mask.sum() + 1e-8)
            diff = torch.abs(recon / (r_mean + 1e-8) - x / (x_mean + 1e-8)) * weights
            raw.append(diff.mean().item())
    raw = np.asarray(raw, dtype=np.float64)
    final = np.zeros_like(raw)
    for domain in (0, 1):
        subset = domains == domain
        domain_scores = raw[subset]
        if len(domain_scores) < 5:
            raise ValueError(f"Domain {domain} has fewer than five samples")
        reference = np.sort(domain_scores)[:5].mean()
        final[subset] = domain_scores / (reference + 1e-8)

    print("=" * 70)
    print("无标签验证Loss选权重后的结果（不得用此test AUC重新选择checkpoint）")
    print(f"{'Domain':<16} | {'AUC':<10} | {'pAUC (0.1)':<12} | Count")
    print("-" * 70)
    for name, mask in (("Overall", np.ones(len(labels), dtype=bool)),
                       ("Source", domains == 0), ("Target", domains == 1)):
        auc = roc_auc_score(labels[mask], final[mask])
        pauc = roc_auc_score(labels[mask], final[mask], max_fpr=0.1)
        print(f"{name:<16} | {auc:<10.4f} | {pauc:<12.4f} | N={mask.sum()}")
    print("=" * 70)
    print("说明：分域归一化依赖test集合本身，为transductive评分。")


if __name__ == "__main__":
    evaluate()
