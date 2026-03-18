# main.py (集成学习版 - 终极方案)
import torch
import copy
import matplotlib.pyplot as plt
import numpy as np
import config
from data_utils import load_and_prepare_data
from model import BatteryLSTM  # 确保这是原始的单向 LSTM 模型
import random
import os


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_single_model(seed):
    set_seed(seed)
    train_loader, test_loader, scaler_tgt = load_and_prepare_data()

    model = BatteryLSTM(
        input_size=config.INPUT_SIZE,
        hidden_size=config.HIDDEN_SIZE,
        num_layers=config.NUM_LAYERS,
        output_size=config.OUTPUT_SIZE,
        dropout=config.DROPOUT_RATE
    ).to(config.DEVICE)

    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)

    best_test_loss = float('inf')
    counter = 0
    best_model_state = None

    for epoch in range(config.NUM_EPOCHS):
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(config.DEVICE), targets.to(config.DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(config.DEVICE), targets.to(config.DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                test_loss += loss.item()
        test_loss /= len(test_loader)

        scheduler.step(test_loss)

        if test_loss < best_test_loss - config.MIN_DELTA:
            best_test_loss = test_loss
            counter = 0
            best_model_state = copy.deepcopy(model.state_dict())
        else:
            counter += 1
            if counter >= config.PATIENCE:
                break

    if best_model_state:
        model.load_state_dict(best_model_state)

    # 收集该模型的预测结果
    model.eval()
    preds = []
    targets = []
    with torch.no_grad():
        for inputs, lbls in test_loader:
            inputs = inputs.to(config.DEVICE)
            outputs = model(inputs)
            preds.extend(outputs.cpu().numpy().flatten())
            targets.extend(lbls.cpu().numpy().flatten())

    return np.array(preds), np.array(targets), scaler_tgt


if __name__ == "__main__":
    ENSEMBLE_NUM = 5  # 集成 5 个模型
    all_preds = []
    true_targets = None
    scaler = None

    print(f"🚀 开始集成学习 (共 {ENSEMBLE_NUM} 个单向 LSTM 模型)...")

    single_rmses = []

    for i in range(ENSEMBLE_NUM):
        seed = 42 + i * 100  # 每个模型不同种子
        print(f"\n--- 训练模型 {i + 1}/{ENSEMBLE_NUM} (Seed: {seed}) ---")
        p, t, s = train_single_model(seed)
        all_preds.append(p)

        if true_targets is None:
            true_targets = t
            scaler = s

        # 计算单模型 RMSE
        p_real = scaler.inverse_transform(p.reshape(-1, 1)).flatten()
        t_real = scaler.inverse_transform(t.reshape(-1, 1)).flatten()
        single_rmse = np.sqrt(np.mean((p_real - t_real) ** 2))
        single_rmses.append(single_rmse)
        print(f"模型 {i + 1} 单测 RMSE: {single_rmse:.4f}%")

    # === 集成预测 ===
    ensemble_preds = np.mean(all_preds, axis=0)

    # 反归一化
    preds_real = scaler.inverse_transform(ensemble_preds.reshape(-1, 1)).flatten()
    targets_real = scaler.inverse_transform(true_targets.reshape(-1, 1)).flatten()

    final_rmse = np.sqrt(np.mean((preds_real - targets_real) ** 2))

    print(f"\n{'=' * 50}")
    print(f"📊 单模型平均 RMSE: {np.mean(single_rmses):.4f}%")
    print(f"🏆 集成学习最终 RMSE: {final_rmse:.4f}%")
    print(f"💡 提升幅度: {(np.mean(single_rmses) - final_rmse) / np.mean(single_rmses) * 100:.2f}%")
    print(f"{'=' * 50}")

    # 绘图
    plt.figure(figsize=(10, 5))
    plt.plot(targets_real, label='True SOH', alpha=0.7, linewidth=2)
    plt.plot(preds_real, label='Ensemble Prediction', linestyle='--', linewidth=2, alpha=0.8, color='red')
    plt.title(f'Ensemble SOH Prediction (RMSE={final_rmse:.4f}%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('result_ensemble.png')
    print("📈 图片已保存为 result_ensemble.png")
    plt.show()