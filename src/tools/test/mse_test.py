import torch
import numpy as np
import h5py
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

# 导入你的模型定义
from src.network.hundernet import FanAutoEncoder


def calculate_pauc(y_true, y_scores, max_fpr=0.1):
    """计算 Partial AUC (pAUC, FPR 限制在 0.1 以内)"""
    try:
        return roc_auc_score(y_true, y_scores, max_fpr=max_fpr)
    except Exception:
        return 0.5


def evaluate_mse():
    # --- 1. 配置参数 (请根据实际路径调整) ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = "D:/tools/Pycode/CapsnetForAD/workresult/model_slider_vanilla_mse_best.pth"
    test_h5_path = "D:/tools/Pycode/CapsnetForAD/workresult/test_slider_nomon.h5"

    # --- 2. 加载测试数据 ---
    print(f">>> 正在加载测试数据: {test_h5_path}")
    with h5py.File(test_h5_path, 'r') as f:
        X_test = torch.from_numpy(f['F_fan'][:]).float()
        Y_test = f['labels'][:]
        # 尝试读取域标签 (0: Source, 1: Target)，若无则设为 None
        domains = f['domains'][:] if 'domains' in f else None

    # --- 3. 加载模型与权重 ---
    print(f">>> 正在加载模型权重: {model_path}")
    model = FanAutoEncoder(input_dim=384, hidden_dim=32).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # --- 4. 执行 Vanilla MSE 异常得分推理 ---
    raw_mse_scores = []

    print(">>> 开始执行全时域 MSE 评分推理...")
    with torch.no_grad():
        for i in tqdm(range(len(X_test)), desc="Evaluating"):
            sample = X_test[i:i + 1].to(device)

            # 不使用掩码重构 (mask_ratio=0.0)
            recon, _ = model(sample, mask_ratio=0.0)

            # 计算全时域、全频段的标准全局 MSE 得分
            diff = (recon - sample) ** 2
            sample_mse = torch.mean(diff).cpu().item()
            raw_mse_scores.append(sample_mse)

    raw_mse_scores = np.array(raw_mse_scores)

    # --- 5. 计算并打印测评指标 ---
    overall_auc = roc_auc_score(Y_test, raw_mse_scores)
    overall_pauc = calculate_pauc(Y_test, raw_mse_scores, max_fpr=0.1)

    print("\n" + "=" * 50)
    print("        Vanilla MSE Baseline Evaluation        ")
    print("=" * 50)
    print(f"  Overall AUC  : {overall_auc * 100:.2f}% ({overall_auc:.4f})")
    print(f"  Overall pAUC : {overall_pauc * 100:.2f}% ({overall_pauc:.4f})")

    # 如果数据集里有 Source/Target 划分，则按域计算并输出
    if domains is not None:
        source_mask = (domains == 0)
        target_mask = (domains == 1)

        if np.sum(source_mask) > 0:
            source_auc = roc_auc_score(Y_test[source_mask], raw_mse_scores[source_mask])
            print(f"  Source AUC   : {source_auc * 100:.2f}% ({source_auc:.4f})")

        if np.sum(target_mask) > 0:
            target_auc = roc_auc_score(Y_test[target_mask], raw_mse_scores[target_mask])
            print(f"  Target AUC   : {target_auc * 100:.2f}% ({target_auc:.4f})")

    print("=" * 50 + "\n")


if __name__ == "__main__":
    evaluate_mse()