import torch
import torch.nn as nn
import numpy as np
import h5py
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import os

# 导入修改后的模型
from src.network.hundernet import FanAutoEncoder


def train_and_eval_vanilla_mse():
    # --- 1. 配置参数 ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 16
    epochs = 100
    learning_rate = 1e-3
    save_path = "D:/tools/Pycode/CapsnetForAD/workresult/model_slider_vanilla_mse_best.pth"

    # --- 2. 加载数据 ---
    print(">>> 正在加载训练与测试数据...")
    with h5py.File("D:/tools/Pycode/CapsnetForAD/workresult/train_slider_nomon.h5", 'r') as f:
        X_train = torch.from_numpy(f['F_fan'][:]).float()

    with h5py.File("D:/tools/Pycode/CapsnetForAD/workresult/test_slider_nomon.h5", 'r') as f:
        X_test = torch.from_numpy(f['F_fan'][:]).float()
        Y_test = f['labels'][:]

    train_loader = DataLoader(TensorDataset(X_train), batch_size=batch_size, shuffle=True)

    # --- 3. 初始化模型与优化器 ---
    model = FanAutoEncoder(input_dim=384, hidden_dim=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_auc = 0.0

    # --- 4. 训练循环 ---
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch}/{epochs}]")

        for batch_x, in pbar:
            batch_x = batch_x.to(device)

            # 变化 1：移除掩码 (mask_ratio=0.0)，进行标准的完整特征重构训练
            recon, _ = model(batch_x, mask_ratio=0.0)

            # 变化 2：计算全局标准 MSE 损失
            loss = nn.MSELoss()(recon, batch_x)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        scheduler.step()

        # --- 5. 动态评估逻辑 (Vanilla MSE 评估) ---
        if epoch < 50:
            should_eval = (epoch % 5 == 0)
        elif epoch < 80:
            should_eval = (epoch % 5 == 0)
        else:
            should_eval = True

        if should_eval:
            model.eval()
            raw_mse_scores = []

            print(f" >> Epoch {epoch} 执行 Vanilla MSE 评估...")
            with torch.no_grad():
                for i in range(len(X_test)):
                    sample = X_test[i:i + 1].to(device)
                    recon, _ = model(sample, mask_ratio=0.0)

                    # 变化 3：计算全局平均 MSE 得分（不做 Top-K 峰值提取，也不保留特征）
                    diff = (recon - sample) ** 2
                    raw_score = torch.mean(diff).cpu().item()
                    raw_mse_scores.append(raw_score)

            # 变化 4：不使用 LDN 得分归一化，直接使用 Raw MSE 得分计算 AUC
            raw_mse_scores = np.array(raw_mse_scores)
            current_auc = roc_auc_score(Y_test, raw_mse_scores)
            print(f" >> [评估结果] Epoch {epoch}: Raw MSE AUC = {current_auc:.4f}")

            # 保存逻辑：记录最佳 Vanilla MSE 模型
            if current_auc > best_auc:
                best_auc = current_auc
                torch.save(model.state_dict(), save_path)
                print(f" [!] 性能突破，已保存当前最佳权重。")

    print(f"\n>>> 训练结束！最佳 Raw MSE AUC: {best_auc:.4f}")


if __name__ == "__main__":
    train_and_eval_vanilla_mse()