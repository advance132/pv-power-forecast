# A5 — 模型可训练参数量重算（MDPI 切换：7 特征 → 6/5 特征）

> 生成脚本：`scripts\calc_param_counts.py`（可复现）
> 模型定义：`src\models\cnn_bilstm.py`（`build_model(model_name, input_size=..., horizon=...)`）
> 运行环境：torch 2.11.0+cpu，Python 3.10.11
> 生成时间：2026-10-27

## 1. 口径说明

- **旧审计**：统一按 7 特征输入（含 pressure），`horizon=4`。
- **超短期路线（ultra_short）**：输入 6 特征（irradiance_fcst, wind_speed, temperature, humidity, wind_dir, irradiance_obs），`input_size=6, horizon=4`。
- **短期路线（short_term）**：输入 5 特征（仅预报量：irradiance_fcst, wind_speed, temperature, humidity, wind_dir），`input_size=5, horizon=16`。
- 其余超参保持默认：hidden_size=128, num_layers=2, cnn_channels=[64,128], kernel_size=3, dropout=0.3。

## 2. 参数量对照表（新 vs 旧）

| 模型 | 路线 | input_size | horizon | 参数量（新） | 旧参数量（7 特征, h=4） | 差异 |
|---|---|---:|---:|---:|---:|---|
| CNN-BiLSTM | 超短期 | 6 | 4 | 702,084 | 702,276 | −192 |
| CNN-BiLSTM | 短期 | 5 | 16 | 702,672 | 702,276 | +396 |
| BiLSTM | 超短期 | 6 | 4 | 551,236 | 552,260 | −1,024 |
| BiLSTM | 短期 | 5 | 16 | 550,992 | 552,260 | −1,268 |
| CNN-LSTM | 超短期 | 6 | 4 | 298,628 | 298,820 | −192 |
| CNN-LSTM | 短期 | 5 | 16 | 299,216 | 298,820 | +396 |
| LSTM | 超短期 | 6 | 4 | 210,244 | 210,756 | −512 |
| LSTM | 短期 | 5 | 16 | 210,512 | 210,756 | −244 |
| GRU | 超短期 | 6 | 4 | 159,812 | 160,196 | −384 |
| GRU | 短期 | 5 | 16 | 160,208 | 160,196 | +12 |

## 3. 差异来源拆解（CNN 输入通道 7→6/5 带来的变化）

参数量只受三处影响，其余（CNN 第二层、RNN 第 2 层、FC 第一层）与 input_size/horizon 无关：

1. **CNN 第一层 `Conv1d(input_size→64, k=3)`**：权重 `64 × input_size × 3` + 偏置 64。
   - 7→6 通道：`64×(7−6)×3 = 192`（即 CNN-BiLSTM / CNN-LSTM 超短期 −192 的来源）。
   - 7→5 通道：`64×(7−5)×3 = 384`。
2. **RNN 首层输入投影 `weight_ih_l0`**：形状 `(×4·H, input_size)`（LSTM/BiLSTM）或 `(×3·H, input_size)`（GRU），H=128。
   - LSTM（单向）：7→6 减少 `512×1 = 512`；7→5 减少 `512×2 = 1024`。
   - BiLSTM（双向，前向+后向各一份）：7→6 减少 `2×512×1 = 1024`；7→5 减少 `2×512×2 = 2048`。
   - GRU：7→6 减少 `384×1 = 384`；7→5 减少 `384×2 = 768`。
3. **FC 输出层 `Linear(64, horizon)`**：权重 `64×horizon` + 偏置 `horizon`。
   - 旧 horizon=4：`64×4+4 = 260`。
   - 新短期 horizon=16：`64×16+16 = 1040`，**+780**。

逐项验算（短期路线 = 旧值 − 通道缩减 + horizon 增加）：

- CNN-BiLSTM 短期：702,276 − 384（CNN 首层 7→5）+ 780（FC 输出 4→16）= **702,672** ✓
- CNN-LSTM 短期：298,820 − 384 + 780 = **299,216** ✓
- BiLSTM 短期：552,260 − 2,048（双向首层 7→5）+ 780 = **550,992** ✓
- LSTM 短期：210,756 − 1,024 + 780 = **210,512** ✓
- GRU 短期：160,196 − 768 + 780 = **160,208** ✓
- 超短期路线（horizon 仍为 4，FC 输出层无变化）：
  - CNN-BiLSTM：702,276 − 192 = **702,084** ✓
  - CNN-LSTM：298,820 − 192 = **298,628** ✓
  - BiLSTM：552,260 − 1,024 = **551,236** ✓
  - LSTM：210,756 − 512 = **210,244** ✓
  - GRU：160,196 − 384 = **159,812** ✓

## 4. 权重校验记录（strict load）

对 `models\saved\station1_<模型>_<路线>.pt` 共 10 个 checkpoint，按上述 `build_model` 参数构建模型后 `load_state_dict(..., strict=True)`：

| Checkpoint | build 参数 | strict 加载 | state_dict 求和 = build 参数量 |
|---|---|---|---|
| station1_CNN-BiLSTM_ultra_short.pt | input=6, h=4 | ✅ 通过 | 702,084 = 702,084 |
| station1_CNN-BiLSTM_short_term.pt | input=5, h=16 | ✅ 通过 | 702,672 = 702,672 |
| station1_BiLSTM_ultra_short.pt | input=6, h=4 | ✅ 通过 | 551,236 = 551,236 |
| station1_BiLSTM_short_term.pt | input=5, h=16 | ✅ 通过 | 550,992 = 550,992 |
| station1_CNN-LSTM_ultra_short.pt | input=6, h=4 | ✅ 通过 | 298,628 = 298,628 |
| station1_CNN-LSTM_short_term.pt | input=5, h=16 | ✅ 通过 | 299,216 = 299,216 |
| station1_LSTM_ultra_short.pt | input=6, h=4 | ✅ 通过 | 210,244 = 210,244 |
| station1_LSTM_short_term.pt | input=5, h=16 | ✅ 通过 | 210,512 = 210,512 |
| station1_GRU_ultra_short.pt | input=6, h=4 | ✅ 通过 | 159,812 = 159,812 |
| station1_GRU_short_term.pt | input=5, h=16 | ✅ 通过 | 160,208 = 160,208 |

**汇总：10/10 个 checkpoint strict 加载全部通过，missing=0 / unexpected=0；build 参数量与 state_dict 各张量 numel 求和完全一致，直接采用 build 值。**

> 备注：checkpoint 内 state_dict 存放在键 `model_state_dict` 下；首卷积核形状 `cnn.0.weight = [64,6,3]`（ultra_short）与 `[64,5,3]`（short_term），与本次特征口径一致。
