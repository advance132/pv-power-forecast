# A1 · 新旧训练管线 power 列缩放口径核实与指标换算判定

> 核实日期：2026-10-27 ｜ 范围：只读分析 + 本文件 + `outputs/logs/closing/A1.md` ｜ 未改动任何其他文件
> 课题：基于 CNN-BiLSTM 的光伏发电（功率预测）决策系统

---

## 一、结论速览（TL;DR）

1. **新旧管线用的是同一种缩放方法**：逐特征 `sklearn.preprocessing.StandardScaler`（z-score：z=(x−μ)/σ），且都**只在训练段（前 70%）拟合**。pkl 里保存的 X、y 是标准化后的数据；scaler_meta JSON 里存的是拟合前的原始均值/标准差。
2. **关键修正（与交接文档预设不同）**：旧基线 RMSE=0.8088 **不是**"归一化空间里的数值"，而是**已经反归一化（inverse_transform）后、旧数据集物理功率单位下的误差**。这一点由 R² 恒等式精确闭合证明（见 §三）。它看起来像标准化数，只是因为旧功率均值只有 2.105、量程 −0.074~10.485，量纲很小。
3. **换算不可靠 / 不成立**：旧 power 的物理单位在数据集 README 中明确标注为"**量纲未知**"（量程 −0.074~10.485），无法映射到 kW；且新旧是不同电站、不同装机容量。因此旧 RMSE 不能换算成与新 kW 可比的物理值。
4. **唯一可靠的横向对比指标是 R²**：旧 CNN-BiLSTM R²=0.9384，新（MDPI Çanakkale 1MW）R²=0.9376，二者基本持平。RMSE/MAE 各自按自身口径报告并注明单位。
5. 任务中"85.09 kW ÷ 263.92 ≈ 0.322 与旧 0.8088"的差距（约 2.5 倍）**完全由口径/量纲错位解释**：0.322 是新误差在新 z 空间的值，0.8088 却是旧误差在旧物理单位下的值；若统一放到 z 空间，旧=0.271、新=0.322，二者接近（详见 §四）。

---

## 二、证据与可复现数字

### 2.1 旧管线（国能日新竞赛数据，station1，备份于 `data/backup/pre_mdpi_20261025/`）

**内嵌 scaler（pkl 内 `scalers` 字典逐列取出，n_samples_seen=66859）：**

| 特征 | mean_ (μ) | scale_ (σ) |
|---|---:|---:|
| irradiance_fcst | −0.1206 | 0.4182 |
| wind_speed | −0.6643 | 0.2675 |
| temperature | −0.0063 | 0.3800 |
| pressure | 0.1102 | 0.2842 |
| humidity | −0.0885 | 0.4427 |
| wind_dir | 163.366 | 95.692 |
| irradiance_obs | 236.338 | 342.078 |
| **power** | **2.10557703** | **2.98905999** |

- 类型全部为 `sklearn.preprocessing.StandardScaler`（z-score）。
- `data/features/scaler_meta_station1.json`（旧）记录的 power mean=2.105577、std=2.989060，与 pkl 内嵌 scaler 完全一致；其 `_feature_order` 为 7 特征（含 pressure）。

**旧原始 CSV `data_raw/pv_power/pv_train_station1.csv`（66859 行）实测：**
- power：mean=2.105577，std=2.989082，min=−0.073667，max=10.485300。
- 与 scaler 的 μ/σ 一致 → scaler_meta 存的就是**拟合前原始数据统计量**。
- README（`data_raw/pv_power/README-数据来源说明.md`）第 41 行明确：power"**量纲未知**，未归一化，各站量程差异大"；station1 峰值 10.5、station4 峰值 48.8，装机不同不可混合归一化。

**旧窗口 pkl `data/features/station1_windows.pkl` 实测统计（y 形状 (N,4)，4 步超前）：**

| 划分 | y 形状 | y z-space mean/std | y 反归一化后 mean/std/min/max |
|---|---|---|---|
| train | (46702,4) | −0.0057 / 0.9744 | 2.089 / 2.913 / −0.059 / 10.047 |
| val   | (9930,4)  | −0.0360 / 1.0204 | 1.998 / 3.050 / −0.042 / 10.485 |
| test  | (9930,4)  | +0.0604 / 1.0903 | 2.286 / **3.259** / −0.074 / 9.983 |

- X 的 7 个特征列全部 mean≈0、std≈1 → X 确为标准化后数据。
- y 同样 mean≈0、std≈1 → **保存的 y 是标准化后目标**。

**指标计算代码 `src/utils/trainer.py:148-161`：**
```python
def evaluate(self, X, y, scaler=None, stepwise=True):
    ...
    if scaler is not None:
        y_true = scaler.inverse_transform(y_true)   # 158
        y_pred = scaler.inverse_transform(y_pred) # 159
    overall = compute_all_metrics(y_true, y_pred)  # 161
```
所有训练脚本均以 `scaler = data['scalers']['power']` 传入（`train_power.py:134`、`phase2_all.py:70`、`ablation.py:44`、`evaluate_scenarios.py:77` 等）。即 **RMSE/MAE/R² 全部在反归一化后的物理功率上计算**，不是在 z 空间。

### 2.2 新管线（MDPI 公开数据集，土耳其 Çanakkale 1MW 电站，2022-08~2024-08，15min）

- `data/features/scaler_meta_station1.json`（新）：power mean=**173.7234 kW**、std=**263.9198 kW**；`_feature_order` 为 6 特征（无 pressure）。
- `scripts/preprocess_power.py` docstring 与代码（78-93、176-183）：逐列 `StandardScaler`，先按时间 70/15/15 切分，**仅在训练段拟合**，再 transform 全部数据。
- 新结果 `outputs/results/station1_ultra_short_results.json`、对比表 `outputs/results/summary_mdpi_vs_old.csv`：CNN-BiLSTM RMSE=**85.086 kW**、MAE=49.178 kW、R²=0.93763（训练时长 2.5 min，Colab T4）。指标同样经 inverse_transform 后取 kW。

---

## 三、关键修正的数学证明：旧 RMSE=0.8088 在旧物理单位，不在 z 空间

已知旧 CNN-BiLSTM：RMSE=0.808775，R²=0.938413；实测 test 反归一化后功率标准差 std=3.2590（方差=10.6211）。

R² 恒等式 `R² = 1 − MSE/Var(y)` 与所处空间无关（线性缩放同时缩放 MSE 与 Var，比值不变），代入检验：

- **假设旧 RMSE 在旧物理单位**：MSE_raw = 0.8088² = 0.6541；R² = 1 − 0.6541/10.6211 = **0.9384** → 与报告值 0.938413 **精确吻合（小数点后 4 位）**。
- **假设旧 RMSE 在 z 空间**：则反推 test z 方差 = 0.6541/(1−0.9384) = 10.62，std=3.259；但实测 test z-std 仅 1.0903，**严重不符**（若真在 z 空间，R² 只能≈1−0.6541/1.189=0.44）。

旁证：旧结果 MAPE=1,451,329%（新结果 MAPE≈2.09 亿%）。这种量级只有在"真实值夜间趋近于 0（旧功率 min≈−0.07、夜间≈0）"时才会出现；若 y 在 z 空间，夜间目标 z≈(0−2.106)/2.989=−0.70，不会出现除以近零值导致的百万级 MAPE。

**结论：旧 RMSE/MAE 与新 RMSE/MAE 口径一致，都是"反归一化后的物理功率误差"，只是物理单位不同（旧：量纲未知、量程 ~10.5；新：kW、量程 ~1100）。**

---

## 四、换算可行性判定：不可靠，不做物理 kW 换算

### 4.1 为什么不能把旧 RMSE 换成 kW

1. **旧功率单位未知**：README 明确"量纲未知"，没有任何证据把旧量程 10.485 映射成 kW。强行假设 1 旧单位 = 1 kW 属于臆断，违反硬约束。
2. **不同电站、不同装机**：旧 station1 峰值约 10.5（单位未知），新电站为 1 MW（峰值 ~1100 kW）。即便单位相同，"小电站误差"与"MW 级电站误差"也不是同一个物理量，横向比较没有物理意义。
3. **σ 不同**：旧 σ=2.989（旧单位），新 σ=263.92 kW；z 空间数值因 σ 基准不同而不能直接相减下定论。

### 4.2 任务中"0.322 vs 0.8088"差距的解释（诊断用，非物理换算）

把新旧误差各自除以本管线 power σ，统一成"误差占目标标准差倍数"的无量纲量：

| 模型 | 旧 RMSE（旧物理单位） | 旧 RMSE/σ_old（旧 z） | 新 RMSE（kW） | 新 RMSE/σ_new（新 z） | 旧 R² | 新 R² |
|---|---:|---:|---:|---:|---:|---:|
| CNN-BiLSTM | 0.8088 | **0.2706** | 85.086 | **0.3224** | 0.9384 | 0.9376 |
| LSTM | 0.7551 | 0.2526 | 76.786 | 0.2909 | 0.9463 | 0.9492 |
| BiLSTM | 0.7483 | 0.2503 | 76.759 | 0.2908 | 0.9473 | 0.9492 |
| CNN-LSTM | 0.8163 | 0.2731 | 80.353 | 0.3045 | 0.9373 | 0.9444 |
| GRU | 0.7325 | 0.2451 | 77.134 | 0.2923 | 0.9495 | 0.9487 |

- σ_old = 2.98906（旧 power scale_），σ_new = 263.91980 kW（新 power std）。
- 任务式 `85.09/263.92 = 0.3224` 是**新 z**；把它和**旧物理单位** 0.8088 直接比，等于拿"新误差/新σ"比"旧误差本体"，自然差 ~2.5 倍（实际比值 0.3224/0.8088=0.399）。
- 统一到 z 空间后：旧 0.2706 vs 新 0.3224，比值 1.19，接近；与 R²（旧 0.9384 ≳ 新 0.9376）方向一致——**不支持"新模型误差扩大 2.5 倍"的解读**。
- 注意：此 z 空间对照表仅用于解释口径错位，**不构成跨数据集的模型优劣结论**；正式横向比较只引用 R²。

---

## 五、可直接放入论文 / 审计 HTML 的"指标口径说明"文本

> 下文约 480 字，可直接复制。

**预测误差评价指标口径说明**

本文实验经历两次数据集切换：早期基线采用国能日新竞赛公开数据（station1，15 min 分辨率，功率量程约 −0.07~10.49，原数据未标注功率物理单位），最终模型采用 MDPI 公开数据集（土耳其 Çanakkale 1 MW 光伏电站，2022-08 至 2024-08，15 min 分辨率，功率单位 kW，峰值约 1100 kW）。两套管线均采用相同的标准化方法：对每个特征（含目标功率）使用 sklearn StandardScaler 做 z-score 变换，并仅在训练段（前 70%）拟合均值与标准差；为保证误差指标具有物理含义，模型预测值与真实值在计算 RMSE、MAE、R² 之前均经 inverse_transform 反归一化回功率量纲。因此，早期基线报告的 RMSE≈0.81、MAE≈0.46 是旧数据集"功率单位（量纲未知、量程约 10.5）"下的反归一化误差，而非标准化空间内的数值；最终模型报告的 RMSE≈85.1 kW、MAE≈49.2 kW 是 kW 量纲下的反归一化误差。由于两套数据来自不同电站、不同装机容量，且旧数据集未标注功率单位，两者的 RMSE/MAE 不存在可严格换算的物理倍率，不能直接比较绝对大小。R² 为无量纲量且对线性缩放不变，是唯一可跨数据集横向比较的精度指标：早期基线 CNN-BiLSTM 的 R²=0.938，最终 MDPI 数据集上 R²=0.938，二者精度水平一致。论文中凡引用 RMSE/MAE 处均标注其数据集与单位；跨数据集的模型结论一律以 R² 为准。

---

## 六、复算所用命令（PowerShell，指定 Python）

```powershell
# 解释 pkl / scaler / CSV 统计（脚本见 agent workspace scratch）
& python inspect_old.py
& python inspect_scalers.py
& python verify_metrics_space.py
& python final_calc.py
```
关键输出：内嵌 scaler 全为 StandardScaler；power μ=2.105577/σ=2.989060；y_test 反归一化 std=3.2590；R² 恒等式 1−0.8088²/3.2590²=0.9384 闭合。

## 七、无证据支撑事项（明确声明）

- 旧 power 的物理单位（kW？MW？标幺？）——README 标注"量纲未知"，**无证据**，故不做 kW 换算。
- 旧管线是否曾在某次实验中"漏做 inverse_transform"——代码与结果 R² 闭合证明正式结果已反归一化；历史中间实验无证据，不臆测。
