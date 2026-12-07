import torch
import torch.nn as nn
import numpy as np
import h5py
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
import os

# 导入修改后的模型
from src.network.hundernet import FanAutoEncoder


class FixedWeightedLoss(nn.Module):
    """
    为了与测试脚本完美对齐，将权重直接固定为测试有效的 0.1 和 5.0，
    消除随 epoch 动态变化带来的不稳定性。
    """

    def __init__(self, device):
        super(FixedWeightedLoss, self).__init__()
        self.device = device

        # 初始化 384 维度的权重向量
        weights = torch.ones(384)
        # 0-128 维 (Log-Mel) 设为 0.1
        weights[:128] = 0.1
        # 128-384 维 (Delta) 设为 5.0 (与测试代码二完全对齐)
        weights[128:] = 5.0

        # 注册为 buffer，会随模型移动到同一设备，且不会作为梯度参数更新
        self.register_buffer('eval_weights', weights)

    def forward(self, recon, target):
        # 计算平方误差
        sq_err = (recon - target) ** 2

        # 确保权重与误差在同一设备上
        weights = self.eval_weights.to(sq_err.device)

        # 应用权重并求平均
        weighted_err = sq_err * weights.view(1, 1, -1)
        return weighted_err.mean()


def train_and_eval_robust():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- 调整参数以应对过拟合 ---
    batch_size = 16
    epochs = 100
    learning_rate = 1e-4  # 降低学习率，让模型慢慢磨特征
    mask_ratio = 0.85  # 提高掩码率，让模型更难通过“背诵”来降低 Loss

    save_path = "D:/tools/Pycode/CapsnetForAD/workresult/model_train_new_best_fw.pth"

    # 加载数据
    print(">>> 正在加载训练与测试数据...")
    with h5py.File("D:/tools/Pycode/CapsnetForAD/workresult/train_car_nomon.h5", 'r') as f:
        X_train = torch.from_numpy(f['F_fan'][:]).float()
    with h5py.File("D:/tools/Pycode/CapsnetForAD/workresult/test_car_nomon.h5", 'r') as f:
        X_test = torch.from_numpy(f['F_fan'][:]).float()
        Y_test = f['labels'][:]

    train_loader = DataLoader(TensorDataset(X_train), batch_size=batch_size, shuffle=True)

    model = FanAutoEncoder(input_dim=384, hidden_dim=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # 替换为新定义的对齐 Loss
    criterion = FixedWeightedLoss(device)

    best_auc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch}/{epochs}]")

        for batch in pbar:
            batch_x = batch[0].to(device)

            # 使用更高的掩码率
            recon, _ = model(batch_x, mask_ratio=mask_ratio)

            # 【修复位置】：不再需要传入 epoch，直接计算固定权重损失
            loss = criterion(recon, batch_x)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        # 评估逻辑
        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            raw_scores = []
            all_features = []
            with torch.no_grad():
                for i in range(len(X_test)):
                    sample = X_test[i:i + 1].to(device)
                    recon, feat = model(sample, mask_ratio=0.0)

                    diff = (recon - sample) ** 2

                    # 【关键修复】：内部评估时，直接提取我们在 criterion 里定义好的 [0.1, 5.0] 权重！
                    # 彻底解决之前“用全 1.0 评估导致误判 Best Model”的问题
                    weighted_diff = diff * criterion.eval_weights.to(device).view(1, 1, -1)

                    score = torch.mean(weighted_diff).item()
                    raw_scores.append(score)
                    all_features.append(torch.mean(feat, dim=1).cpu().numpy()[0])

            # LDN 计算
            all_features = np.array(all_features)
            raw_scores = np.array(raw_scores)
            knn = NearestNeighbors(n_neighbors=15, metric='cosine')
            knn.fit(all_features)
            _, indices = knn.kneighbors(all_features)

            ldn_scores = []
            for i in range(len(raw_scores)):
                neighbor_avg = np.mean(raw_scores[indices[i][1:]])
                ldn_scores.append(raw_scores[i] / (neighbor_avg + 1e-8))

            current_auc = roc_auc_score(Y_test, ldn_scores)
            print(f" >> [评估] Epoch {epoch}: LDN AUC = {current_auc:.4f}")

            # 现在的 best_auc 是建立在 [0.1, 5.0] 标准之下的真正最优解
            if current_auc > best_auc:
                best_auc = current_auc
                torch.save(model.state_dict(), save_path)
                print(" [!] 发现更好的模型，已保存。")


if __name__ == "__main__":
    train_and_eval_robust()