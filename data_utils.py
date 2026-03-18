# data_utils.py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.preprocessing import MinMaxScaler
import os
import config  # 导入我们的配置文件


class BatteryDataset(Dataset):
    def __init__(self, features, targets, seq_length):
        self.features = features
        self.targets = targets
        self.seq_length = seq_length

    def __len__(self):
        return len(self.features) - self.seq_length

    def __getitem__(self, idx):
        x = self.features[idx: idx + self.seq_length]
        y = self.targets[idx + self.seq_length]
        return torch.FloatTensor(x), torch.FloatTensor([y])


def generate_battery_data(n_cycles=1000, n_samples_per_cycle=10, seed=42):
    # ... (保持原代码不变，注意缩进) ...
    # 提示：这里面的 np.random 等代码完全不用动
    # 为了节省篇幅，请直接从原文件复制整个 generate_battery_data 函数体
    np.random.seed(seed)
    cycles, capacities, temperatures, voltages, currents, sohs = [], [], [], [], [], []
    initial_capacity = 2.5
    current_capacity = initial_capacity
    decay_rate_stable = 0.0008
    decay_rate_fast = 0.0025
    knee_point = int(n_cycles * 0.7)

    print(f"正在生成 {n_cycles} 次循环的电池老化数据...")

    for cycle in range(n_cycles):
        temp = 25 + np.random.uniform(0, 20)
        if cycle < int(n_cycles * 0.1):
            degradation = -np.random.uniform(0, 0.0005)
        elif cycle < knee_point:
            degradation = decay_rate_stable * (1 + (temp - 25) * 0.01)
        else:
            degradation = decay_rate_fast * (1 + (cycle - knee_point) / 100) * (1 + (temp - 25) * 0.02)

        current_capacity -= degradation
        current_capacity = max(0.5, min(initial_capacity * 1.02, current_capacity))
        noise = np.random.normal(0, 0.02)
        measured_capacity = current_capacity + noise
        if cycle % 50 == 0:
            measured_capacity += np.random.uniform(0.01, 0.03)

        for _ in range(n_samples_per_cycle):
            cycles.append(cycle)
            capacities.append(measured_capacity + np.random.normal(0, 0.005))
            temperatures.append(temp + np.random.normal(0, 1))
            sohs.append((measured_capacity / initial_capacity) * 100)
            base_voltage = 3.6 + (measured_capacity / initial_capacity) * 0.4
            voltages.append(base_voltage + np.random.uniform(-0.1, 0.1))
            currents.append(np.random.uniform(1.0, 5.0))

    df = pd.DataFrame({
        'cycle': cycles, 'capacity_Ah': capacities, 'temperature_C': temperatures,
        'voltage_V': voltages, 'current_A': currents, 'SOH_percent': sohs
    })

    df.to_csv(config.DATA_FILE, index=False)
    print(f"✅ 数据已生成：{config.DATA_FILE}")
    return df


def load_and_prepare_data():
    if not os.path.exists(config.DATA_FILE):
        generate_battery_data()

    print("📂 正在加载数据...")
    df = pd.read_csv(config.DATA_FILE)
    plot_data_distribution(df)
    data = df[config.FEATURE_COLS].values
    target = df[config.TARGET_COL].values

    scaler_feat = MinMaxScaler()
    scaler_tgt = MinMaxScaler()

    data_scaled = scaler_feat.fit_transform(data)
    target_scaled = scaler_tgt.fit_transform(target.reshape(-1, 1)).flatten()

    dataset = BatteryDataset(data_scaled, target_scaled, config.SEQUENCE_LENGTH)
    train_size = int(config.TRAIN_SPLIT * len(dataset))
    test_size = len(dataset) - train_size

    train_dataset, test_dataset = random_split(dataset, [train_size, test_size],
                                               generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    return train_loader, test_loader, scaler_tgt


# ... (data_utils.py 原有代码保持不变) ...

# === 新增：绘制数据趋势图的函数 ===
import matplotlib.pyplot as plt


def plot_data_distribution(df):
    """绘制电池 SOH 退化趋势图"""
    plt.figure(figsize=(10, 6))

    # 计算每个 cycle 的平均 SOH 用于画平滑曲线
    mean_soh = df.groupby('cycle')['SOH_percent'].mean()

    # 画散点 (模拟原始数据噪声)
    plt.scatter(df['cycle'], df['SOH_percent'], s=1, alpha=0.3, label='Simulated Data', color='gray')
    # 画均值线 (模拟真实趋势)
    plt.plot(mean_soh.index, mean_soh.values, linewidth=2, label='Mean Trend', color='red')

    plt.title('Battery SOH Degradation Simulation (3-Stage Model)')
    plt.xlabel('Cycle')
    plt.ylabel('SOH (%)')
    plt.grid(True, alpha=0.3)
    plt.legend()

    save_path = 'data_distribution.png'
    plt.savefig(save_path)
    print(f"📊 数据分布图已保存：{save_path}")
    plt.show()