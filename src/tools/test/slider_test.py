import torch
import numpy as np
import h5py
import os
from sklearn.metrics import roc_auc_score
from src.network.Routing_Free_Capsulenet import FanAutoEncoder
# valve
# =======================================================
# Domain          | AUC        | pAUC (0.1) | Count
# -------------------------------------------------------
# Overall         | 0.6280   | 0.5626     | 200
# Source          | 0.7176   | 0.6316     | 100
# Target          | 0.5528   | 0.4989     | 100
# =======================================================
# =======================================================
# Domain          | AUC        | pAUC (0.1) | Count
# -------------------------------------------------------
# Overall         | 0.6078   | 0.5089     | 200
# Source          | 0.6248   | 0.5158     | 100
# Target          | 0.5920   | 0.5011     | 100
# =======================================================

def evaluate_slider_v5_with_domains():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- 1. 路径配置 (请确保与训练脚本一致) ---
    model_path = r"D:/tools/Pycode/CapsnetForAD/workresult/CFC_Free/model_slider_CFCFree_best.pth"
    test_data_path = r"D:/tools/Pycode/CapsnetForAD/workresult/test_slider_nomon.h5"
    test_dir = r"D:/tools/Pycode/CapsnetForAD/data/slider/test"

    # --- 2. 加载模型 ---
    # 这里的 hidden_dim 必须与 V5 训练时的 24 保持一致
    model = FanAutoEncoder(input_dim=384, hidden_dim=24).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f">>> 成功加载 Slider V5 模型: {os.path.basename(model_path)}")

    # --- 3. 准备数据与 Domain 标签 ---
    audio_files = sorted([f for f in os.listdir(test_dir) if f.endswith('.wav')])
    domain_labels = np.array([1 if 'target' in f.lower() else 0 for f in audio_files])

    with h5py.File(test_data_path, 'r') as f:
        X_test = torch.from_numpy(f['F_fan'][:]).float()
        Y_test = f['labels'][:]

    # --- 4. 设置物理手术刀权重 (完全复制 V5 训练逻辑) ---
    weights = torch.zeros(384).to(device)
    weights[45:85] = 15.0  # 核心摩擦频段
    weights[173:213] = 3.0  # Delta 动态项
    weights[90:120] = 0.5  # 微弱高频补偿

    mask_weight = (weights > 0)
    raw_scores = []

    # --- 5. 执行推理：含“形状归一化” ---
    print(">>> 正在执行形状归一化推理...")
    with torch.no_grad():
        for i in range(len(X_test)):
            sample = X_test[i:i + 1].to(device)
            # 测试时 mask_ratio 为 0
            recon, _ = model(sample, mask_ratio=0.0)

            # 形状归一化逻辑：消除响度偏差
            s_m = (sample * mask_weight).sum() / (mask_weight.sum() + 1e-8)
            r_m = (recon * mask_weight).sum() / (mask_weight.sum() + 1e-8)

            # 计算归一化后的 L1 物理距离
            diff = torch.abs((recon / (r_m + 1e-8)) - (sample / (s_m + 1e-8))) * weights
            raw_scores.append(torch.mean(diff).item())

    raw_scores = np.array(raw_scores)
    final_scores = np.zeros_like(raw_scores)

    # --- 6. 执行 LDN 校准 (分域独立校准) ---
    for d_val in [0, 1]:
        d_mask = (domain_labels == d_val)
        if np.any(d_mask):
            d_raw = raw_scores[d_mask]
            # 找到该域内最清白的 5 个样本作为基准
            sorted_raw = np.sort(d_raw)
            neighbor_avg = np.mean(sorted_raw[:5])

            final_scores[np.where(d_mask)[0]] = d_raw / (neighbor_avg + 1e-8)

    # --- 7. 打印分域报告 ---
    print("\n" + "=" * 55)
    print(f"{'Domain':<15} | {'AUC':<10} | {'pAUC (0.1)':<10} | {'Count'}")
    print("-" * 55)

    def print_metrics(mask, name):
        y, s = Y_test[mask], final_scores[mask]
        auc_val = roc_auc_score(y, s)
        pauc_val = roc_auc_score(y, s, max_fpr=0.1)
        print(f"{name:<15} | {auc_val:.4f}   | {pauc_val:.4f}     | {len(y)}")

    # 整体
    print_metrics(np.ones_like(Y_test, dtype=bool), "Overall")
    # 分 Source / Target
    for d_val, d_name in zip([0, 1], ["Source", "Target"]):
        mask = (domain_labels == d_val)
        if np.any(mask):
            print_metrics(mask, d_name)

    print("=" * 55)


if __name__ == "__main__":
    evaluate_slider_v5_with_domains()