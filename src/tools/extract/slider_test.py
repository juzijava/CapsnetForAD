import torch
import numpy as np
import h5py
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
import os

# 导入你的模型架构
from src.network.hundernet import FanAutoEncoder


def fast_eval_fix():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- 1. 路径配置 (请确保路径正确) ---
    test_h5 = r"D:/tools/Pycode/CapsnetForAD/workresult/test_slider_nomon.h5"
    model_path = r"D:/tools/Pycode/CapsnetForAD/workresult/model_slider_nomon_best.pth"
    test_dir = r"D:/tools/Pycode/CapsnetForAD/data/Slider/test"

    # --- 2. 加载数据 ---
    with h5py.File(test_h5, 'r') as f:
        X_test = torch.from_numpy(f['F_fan'][:]).float()
        Y_test = f['labels'][:]

    audio_files = sorted([f for f in os.listdir(test_dir) if f.endswith('.wav')])
    domain_labels = np.array([1 if 'target' in f.lower() else 0 for f in audio_files])

    # --- 3. 加载模型 ---
    model = FanAutoEncoder(input_dim=384, hidden_dim=32).to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    print(f">>> 已加载模型: {os.path.basename(model_path)}")
    print(">>> 正在执行复合判定评估 (重构误差 + 特征偏移)...")

    raw_scores, all_features = [], []

    # --- 4. 提取特征与窄带误差 ---
    with torch.no_grad():
        for i in range(len(X_test)):
            sample = X_test[i:i + 1].to(device)
            recon, feat = model(sample, mask_ratio=0.0)

            # 策略 A: 避开 0-24 维低频底噪，锁死 24-128 核心摩擦频段
            eval_w = torch.zeros(384).to(device)
            eval_w[24:128] = 1.0

            diff = ((recon - sample) ** 2) * eval_w.view(1, 1, -1)
            raw_scores.append(torch.mean(diff).item())
            all_features.append(torch.mean(feat, dim=1).cpu().numpy()[0])

    all_features, raw_scores = np.array(all_features), np.array(raw_scores)
    final_hybrid_scores = np.zeros_like(raw_scores)

    # --- 5. 分域 LDN + 距离惩罚 ---
    for d_id in [0, 1]:
        mask = (domain_labels == d_id)
        if np.any(mask):
            d_feat, d_raw = all_features[mask], raw_scores[mask]

            # 策略 B: 适中的邻居数 (7-10)，使用 Cosine 距离
            knn = NearestNeighbors(n_neighbors=8, metric='cosine')
            knn.fit(d_feat)
            distances, indices = knn.kneighbors(d_feat)

            for i in range(len(d_raw)):
                # 局部重构基准
                neighbor_avg_err = np.mean(d_raw[indices[i][1:]])
                # 特征偏移惩罚: 样本离邻居越远，说明它越“怪”
                avg_dist = np.mean(distances[i][1:])

                # 策略 C: 复合公式。即便重构误差反了，距离惩罚也能强行修正。
                # 这里的 2.0 是一个可调参数，代表你对“长得怪”的重视程度
                final_hybrid_scores[np.where(mask)[0][i]] = (d_raw[i] / (neighbor_avg_error + 1e-8)) * (
                            1 + avg_dist * 2.0)

    # --- 6. 计算结果 ---
    overall_auc = roc_auc_score(Y_test, final_hybrid_scores)
    source_auc = roc_auc_score(Y_test[domain_labels == 0], final_hybrid_scores[domain_labels == 0])
    target_auc = roc_auc_score(Y_test[domain_labels == 1], final_hybrid_scores[domain_labels == 1])

    print("-" * 30)
    print(f"Overall AUC: {overall_auc:.4f}")
    print(f"Source AUC:  {source_auc:.4f}")
    print(f"Target AUC:  {target_auc:.4f}")
    print("-" * 30)


if __name__ == "__main__":
    fast_eval_fix()