# config.py
import torch

# --- 路径配置 ---
DATA_FILE = "../杂项/bms_high_fidelity_data.csv"
MODEL_SAVE_PATH = "../杂项/best_model.pth"

# --- 数据配置 ---
SEQUENCE_LENGTH = 60
BATCH_SIZE = 64
TRAIN_SPLIT = 0.8
FEATURE_COLS = ['temperature_C', 'voltage_V', 'current_A', 'capacity_Ah']
TARGET_COL = 'SOH_percent'

# --- 模型配置 ---
INPUT_SIZE = 4        # 对应 FEATURE_COLS 的数量
HIDDEN_SIZE = 64
NUM_LAYERS = 2
OUTPUT_SIZE = 1
DROPOUT_RATE = 0.4

# --- 训练配置 ---
LEARNING_RATE = 0.0005
NUM_EPOCHS = 300
PATIENCE = 30
MIN_DELTA = 1e-6

# --- 设备配置 ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"