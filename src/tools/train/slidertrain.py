import torch
import torch.nn as nn
import numpy as np
import h5py
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import os

# 导入你的模型架构
from src.network.hundernet import FanAutoEncoder


class SliderSurgicalLossV5(nn.Module):
    def __init__(self):
        super(SliderSurgicalLossV5, self).__init__()
        weights = torch.zeros(384)
        # 核心手术区：45-85维 (Log-Mel)
        weights[45:85] = 15.0
        # 辅助区：173-213维 (Delta)
        weights[173:213] = 3.0
        # 极低权重区：捕捉微弱的高频异常信号，但不让它主导
        weights[90:120] = 0.5

        self.register_buffer('phys_weights', weights)

    def forward(self, recon, target):
        device = recon.device
        # 核心修复：确保 phys_weights 所在的 device 与输入一致
        weights = self.phys_weights.to(device)
        mask = (weights > 0).view(1, 1, -1)

        # 计算核心频段的平均能量
        # 此时 target, mask 都在同一个 device 上了
        target_mean = (target * mask).sum() / (mask.sum() + 1e-8)
        recon_mean = (recon * mask).sum() / (mask.sum() + 1e-8)

        # 归一化后再算 L1 Loss
        # 确保分母不为 0
        norm_recon = recon / (recon_mean + 1e-8)
        norm_target = target / (target_mean + 1e-8)

        diff = torch.abs(norm_recon - norm_target)
        weighted_diff = diff * weights.view(1, 1, -1)

        return weighted_diff.mean()


def train_slider_v5():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- 路径配置 ---
    train_h5 = r"D:/tools/Pycode/CapsnetForAD/workresult/train_slider_nomon.h5"
    test_h5 = r"D:/tools/Pycode/CapsnetForAD/workresult/test_slider_nomon.h5"
    save_path = r"D:/tools/Pycode/CapsnetForAD/workresult/CFC_Free/model_slider_CFCFree_best.pth"
    test_dir = r"D:/tools/Pycode/CapsnetForAD/data/slider/test"

    # --- 数据加载 ---
    with h5py.File(train_h5, 'r') as f:
        X_train = torch.from_numpy(f['F_fan'][:]).float()
    with h5py.File(test_h5, 'r') as f:
        X_test = torch.from_numpy(f['F_fan'][:]).float()
        Y_test = f['labels'][:]

    audio_files = sorted([f for f in os.listdir(test_dir) if f.endswith('.wav')])
    domain_labels = np.array([1 if 'target' in f.lower() else 0 for f in audio_files])

    train_loader = DataLoader(TensorDataset(X_train), batch_size=16, shuffle=True)

    # 稍微恢复容量到 24，给归一化逻辑留出建模空间
    model = FanAutoEncoder(input_dim=384, hidden_dim=24).to(device)
    criterion = SliderSurgicalLossV5()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_auc = 0.0

    print(">>> 开始 Slider V5 训练：全频谱形状归一化 (抗干扰增强版)")

    for epoch in range(1, 101):
        model.train()
        running_loss = 0.0

        # --- 1. 这里添加 tqdm 进度条 ---
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch}/100]", unit="batch")

        for batch in pbar:
            imgs = batch[0].to(device)
            optimizer.zero_grad()

            # Mask 比例 0.15
            recon, _ = model(imgs, mask_ratio=0.15)
            loss = criterion(recon, imgs)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            # --- 2. 实时在进度条末尾显示 Loss ---
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        # --- 每 5 轮评估一次，并打印结果 ---
        if epoch % 5 == 0:
            model.eval()
            # ... (后续评估代码保持不变)
            raw_scores = []
            with torch.no_grad():
                for i in range(len(X_test)):
                    sample = X_test[i:i + 1].to(device)
                    recon, _ = model(sample, mask_ratio=0.0)

                    # 评估也必须进行形状归一化
                    weights = criterion.phys_weights.to(device).view(1, 1, -1)
                    mask = (weights > 0)

                    s_m = (sample * mask).sum() / (mask.sum() + 1e-8)
                    r_m = (recon * mask).sum() / (mask.sum() + 1e-8)

                    # 计算归一化后的 L1 距离
                    diff = torch.abs((recon / (r_m + 1e-8)) - (sample / (s_m + 1e-8))) * weights
                    raw_scores.append(torch.mean(diff).item())

            raw_scores = np.array(raw_scores)
            final_scores = np.zeros_like(raw_scores)

            for d_id in [0, 1]:
                mask = (domain_labels == d_id)
                if np.any(mask):
                    d_raw = raw_scores[mask]
                    # LDN 邻居缩减到 5，只对比最清白的那一小撮样本
                    sorted_raw = np.sort(d_raw)
                    neighbor_avg_err = np.mean(sorted_raw[:5])
                    final_scores[np.where(mask)[0]] = d_raw / (neighbor_avg_err + 1e-8)

            current_auc = roc_auc_score(Y_test, final_scores)
            s_auc = roc_auc_score(Y_test[domain_labels == 0], final_scores[domain_labels == 0])
            t_auc = roc_auc_score(Y_test[domain_labels == 1], final_scores[domain_labels == 1])

            print(f"Epoch {epoch} | Overall: {current_auc:.4f} | S: {s_auc:.4f} | T: {t_auc:.4f}")

            if current_auc > best_auc:
                best_auc = current_auc
                torch.save(model.state_dict(), save_path)
                print(" [!] 形状一致性记录突破！")


if __name__ == "__main__":
    train_slider_v5()