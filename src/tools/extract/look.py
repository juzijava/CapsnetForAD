import h5py
import numpy as np
import matplotlib.pyplot as plt


def analyze_slider_h5_diff(file_path):
    print(f">>> 正在读取文件: {file_path}")
    with h5py.File(file_path, 'r') as f:
        features = f['F_fan'][:]  # (N, Frames, 384)
        labels = f['labels'][:]  # (N,)

    # 1. 分离正常和异常样本
    normal_idx = np.where(labels == 0)[0]
    anomaly_idx = np.where(labels == 1)[0]

    print(f"找到正常样本: {len(normal_idx)} 个, 异常样本: {len(anomaly_idx)} 个")

    # 2. 计算平均特征矩阵 (Frames, 384)
    # 这一步是为了看清 10 秒音频内，平均每个维度的能量分布
    avg_normal = np.mean(features[normal_idx], axis=0)
    avg_anomaly = np.mean(features[anomaly_idx], axis=0)

    # 3. 计算绝对差异
    diff = np.abs(avg_anomaly - avg_normal)

    # --- 绘图 ---
    fig, axes = plt.subplots(1, 3, figsize=(20, 8), sharey=True)

    # 图 A: 正常样本平均图
    im0 = axes[0].imshow(avg_normal.T, aspect='auto', origin='lower', cmap='viridis')
    axes[0].set_title("Average Normal Feature")
    plt.colorbar(im0, ax=axes[0])

    # 图 B: 异常样本平均图
    im1 = axes[1].imshow(avg_anomaly.T, aspect='auto', origin='lower', cmap='viridis')
    axes[1].set_title("Average Anomaly Feature")
    plt.colorbar(im1, ax=axes[1])

    # 图 C: 差异热力图 (最重要！)
    im2 = axes[2].imshow(diff.T, aspect='auto', origin='lower', cmap='hot')
    axes[2].set_title("Absolute Difference (The Evidence)")
    plt.colorbar(im2, ax=axes[2])

    # 绘制物理分界线
    for ax in axes:
        ax.axhline(y=128, color='white', linestyle='--', alpha=0.5)
        ax.axhline(y=256, color='white', linestyle='--', alpha=0.5)
        ax.set_ylabel("Dimensions (0-128:Mel, 128-256:D, 256-384:DD)")
        ax.set_xlabel("Time Frames")

    plt.tight_layout()
    plt.show()

    # 4. 打印量化分析数据
    print("\n>>> 物理维度差异分析 (Mean Absolute Error):")
    print(f"Log-Mel (0-128)      差异强度: {np.mean(diff[:, :128]):.6f}")
    print(f"Delta (128-256)      差异强度: {np.mean(diff[:, 128:256]):.6f}")
    print(f"Delta-Delta (256-384) 差异强度: {np.mean(diff[:, 256:]):.6f}")


if __name__ == "__main__":
    H5_FILE = r"D:\tools\Pycode\CapsnetForAD\workresult\test_slider_nomon.h5"
    analyze_slider_h5_diff(H5_FILE)