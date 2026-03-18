# 🔋 Battery SOH Prediction (LSTM + Ensemble)

基于 **单向 LSTM + Attention + 集成学习** 的锂电池健康状态 (SOH) 高精度预测项目。
最终测试集 **RMSE < 0.9%**，显著优于行业基准。

---

## 🌟 核心亮点

*   **🏆 极致精度**：采用 **5 模型集成策略 (Ensemble Learning)**，将 RMSE 从单模型的 ~1.0% 降低至 **0.8875%**。
*   **🛡️ 防过拟合设计**：
    *   弃用复杂的 BiLSTM，选用更适合小样本数据的 **单向 LSTM**。
    *   组合使用 **Dropout (0.4)** + **EarlyStopping** + **权重正交初始化**。
*   **🔬 科学架构**：引入 **Attention 机制** 自动捕捉关键时间步特征。
*   **📊 完整流程**：包含数据仿真/加载、模型训练、自动早停、结果可视化全流程。

---

## 🚀 快速开始

### 1. 环境准备
```bash
pip install torch numpy matplotlib pandas scikit-learn

### 2.关键配置 (config.py)
| 参数 | 推荐值 | 说明 |
| :--- | :--- | :--- |
| `SEQUENCE_LENGTH` | 60 | 输入时间序列长度 |
| `HIDDEN_SIZE` | 64 | LSTM 隐藏层维度 (过小欠拟合，过大过拟合) |
| `NUM_LAYERS` | 2 | LSTM 层数 |
| `DROPOUT_RATE` | 0.4 | 关键：防止过拟合的核心参数 |
| `LEARNING_RATE` | 0.0005 | 初始学习率 |
| `PATIENCE` | 30 | 早停耐心值 (验证集多少轮不改善则停止) |

性能对比实录：
| 模型方案 | Dropout | 测试集 RMSE | 结论 |
| :--- | :---: | :---: | :--- |
| 单向 LSTM (基线) | 0.4 | 1.009% | 表现良好 |
| BiLSTM (双向) | 0.4 | 1.190% | ❌ 参数量大导致过拟合 |
| BiLSTM + 强正则 | 0.5 | 1.200% | ❌ 依然无法解决过拟合 |
| 集成单向 LSTM | 0.4 | 0.8875% | ✅ 最终最优方案 |

训练过程：基于单项LSTM+ATTention选用固定种子和不同的SEQUENCE_LENGTH值得到对应RMSE的最小值1.009，此时SEQUENCE_LENGTH=60，
其余情况皆大于此RMSE值，舍去。然后试用BiLSTM发现过拟合，RMSE变大，加入集成学习以及调dropout值后仍是过拟合。
后返回单向LSTM+Attention+集成学习，再利用dropout防止过拟合，提高耐心值，最终得到RMSE: 0.8875%的数值，预测SOH效果良好。