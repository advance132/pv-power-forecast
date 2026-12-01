# 光伏功率预测与决策支持系统

基于 CNN-BiLSTM 的光伏发电功率预测模型 + 规则引擎告警 + B/S 可视化仪表盘的端到端实现。
面向单座 1 MW 并网光伏电站，做**未来 1 小时（超短期）**与**未来 4 小时（短期）**两条预测路线，
输出可直接用于运行人员参考的功率曲线与越限告警。

> 本仓库只包含代码、模型权重、数据与实验结论；论文全文、开题/任务书、答辩材料等含个人信息的文档**不随仓库分发**。

---

## 一览

| 项目 | 说明 |
| --- | --- |
| 任务 | 光伏出力超短期（h=4，1 小时）/ 短期（h=16，4 小时）功率预测 |
| 数据 | MDPI 公开数据集，土耳其 Çanakkale 1 MW 电站，2022-08 ~ 2024-08，15 min 分辨率，70,386 条 |
| 输入 | 96 步滑动窗口（24 小时历史）；超短期 6 特征（含实测辐照），短期 5 特征（仅数值预报量） |
| 模型 | CNN-BiLSTM / BiLSTM / LSTM / CNN-LSTM / GRU，两路线共 10 个 checkpoint |
| 最佳结果 | 超短期 R²=0.9492（LSTM/BiLSTM，RMSE≈76.8 kW）；短期 R²=0.9354（LSTM），本文主模型 0.9159 |
| 系统 | SQLite + Flask + Chart.js 三层 B/S，16 条 HTTP 接口，规则引擎告警 |
| 时延 | 超短期 p99 118.70 ms、短期 p99 219.31 ms，SLA 2000 ms 内；连续 600 s 运行 0 失败 |

一条需要提前说明的结论：**在本数据规模下，混合结构的增益有限**。超短期路线上，单层 LSTM/BiLSTM 的 R² 反而比 CNN-BiLSTM 高约 0.0116；短期路线上 CNN-BiLSTM 相比自身旧基线提升 0.0362，但横向仍不占优。仓库里的实验记录、消融表都按这个事实写，没有修饰。

---

## 快速开始

### 1. 环境

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt # torch 默认拉 CUDA 版；纯 CPU 用下方索引
```

CPU 环境安装 torch：

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

### 2. 建库并回填数据

```bash
python scripts/init_db_auto.py
python scripts/backfill_mdpi_db.py
```

数据表来自 `data_raw/pv_power_mdpi/apw_features.csv`（已随仓库提供，约 4 MB），建库后生成 `data/pv_decision.db`（约 34 MB）。

### 3. 启动服务

```bash
start_web.bat          # Windows：探测 5000 端口后启动并打开浏览器
# 或
python src/web/app.py
```

访问 <http://127.0.0.1:5000>，先看 `/status` 确认模型加载情况。

### 4. 直接调接口

```bash
curl http://127.0.0.1:5000/status
curl http://127.0.0.1:5000/api/models
curl http://127.0.0.1:5000/api/features/get/1
```

预测接口需要 `features` 为 `[96, 6]` 的特征窗口：

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d "{\"station_id\": 1, \"features\": [[...], ...]}"
```

完整接口见 [docs/04-接口清单与部署.md](docs/04-接口清单与部署.md)。

---

## 目录结构

```
.
├── src/
│   ├── models/cnn_bilstm.py      # 五种网络结构的统一构建入口
│   ├── data/                     # 数据层、特征工程、预测服务、规则引擎
│   ├── utils/                    # 训练器、指标计算
│   └── web/                      # Flask 主应用、模板与本地化前端资源
├── scripts/                      # 预处理、训练、评测、回填、时延测试脚本
├── configs/config.yaml           # 项目配置（特征、窗口、路径、规则阈值）
├── models/saved/*.pt             # 10 个模型权重（5 结构 × 2 路线）
├── outputs/results/              # 实验结果 JSON、对比表、口径说明与消融记录
├── kaggle/mdpi_training.py|ipynb # Colab/Kaggle T4 训练包（自包含）
├── data_raw/pv_power_mdpi/       # 建模用特征表 + 数据来源说明
└── docs/                         # 技术总结、格式规范要点、实验结果、接口与部署
```

运行约定：**所有脚本以仓库根目录为工作目录**，脚本内的数据与产物路径均为相对路径。

---

## 数据

- 来源：Nematzadeh, M. & Esen, B. (2025). *A Photovoltaic Power Dataset for Modeling and Forecasting*. Applied Sciences, 15(14), 8005. DOI: [10.3390/app15148005](https://doi.org/10.3390/app15148005)
- 许可：CC BY 4.0，使用需署名
- 规模：70,386 行 × 8 列，15 min 分辨率，2022-08 ~ 2024-08，装机 1 MW，功率单位 kW
- 字段：`time, irradiance_fcst, wind_speed, temperature, humidity, wind_dir, irradiance_obs, power`
- 质量核查：闪电潜势字段缺失率 100%（弃用）、降雪高度缺失率 20.47%（忽略）；夜间哨兵值替换；14 处非 15 min 间隔未剔除（已在局限中披露）
- 相关性：实测辐照与功率 Pearson 0.942，湿度 −0.626

预处理口径：逐特征 z-score，**仅在训练段拟合**，再按时间 70%/15%/15% 切分，滑动窗口 96 步。

---

## 方法

```
输入 X[96, 6]
  → Conv1d(6→64, k=3) → ReLU → Dropout
  → Conv1d(64→128, k=3) → ReLU → Dropout
  → BiLSTM(128→256, 2 层, 双向) → 取末态
  → FC(64) → 输出未来 h 步
```

- 超短期：h=4（1 小时），6 特征，参数量 702,084
- 短期：h=16（4 小时），仅 5 个预报量特征，参数量 702,672
- 训练：seed=42、batch=128、lr=1e-3、weight_decay=1e-5、lookback=96、patience=8，Colab T4 上 10 个模型合计约 14.6 min，均 9~14 轮早停

未使用批归一化：输入已做 z-score，卷积层后只有 ReLU 与 Dropout（0.21），循环层与全连接层 Dropout 0.3。

---

## 实验结果

### 超短期（h=4，未来 1 小时）

| 模型 | RMSE/kW | R² |
| --- | ---: | ---: |
| LSTM | 76.79 | 0.9492 |
| BiLSTM | 76.76 | 0.9492 |
| GRU | 77.13 | 0.9487 |
| CNN-LSTM | 80.35 | 0.9444 |
| CNN-BiLSTM（主模型） | 85.09 | 0.9376 |

### 短期（h=16，未来 4 小时）

| 模型 | RMSE/kW | R² |
| --- | ---: | ---: |
| LSTM | 86.63 | 0.9354 |
| GRU | 87.13 | 0.9347 |
| CNN-LSTM | 87.22 | 0.9345 |
| BiLSTM | 88.84 | 0.9321 |
| CNN-BiLSTM（主模型） | 98.82 | 0.9159 |

### 分场景（主模型超短期，按白天辐照方差三分位分箱）

| 场景 | 窗口数 | RMSE/kW | MAE/kW | R² |
| --- | ---: | ---: | ---: | ---: |
| 晴 | 3,452 | 86.94 | 48.44 | 0.9192 |
| 多云 | 3,555 | 83.08 | 46.68 | 0.9448 |
| 阴雨 | 3,452 | 85.25 | 52.49 | 0.9427 |

### 其它

- 消融（超短期）：去 CNN 分支 ΔR²=+0.0116，去双向结构 ΔR²=+0.0116，即去掉后反而略好
- 故障分类（独立公开数据集，逻辑回归）：准确率 0.9806，宏平均 F1 0.9683，退化类精确率 0.8334
- 接口时延：超短期 p50 59.87 ms / p99 118.70 ms；短期 p50 115.46 ms / p99 219.31 ms
- 稳定性：连续 600 s 压测，失败 0 次

指标口径：RMSE/MAE 均为反归一化后的 kW；不报 MAPE（夜间真值趋零导致分母失真）。跨数据集只比较 R²。
明细与原始 JSON 见 [`outputs/results/`](outputs/results/)。

---

## 系统设计

三层结构，全部离线可跑：

1. **数据层**：SQLite（`data/pv_decision.db`），三张业务表 `predictions` / `alerts` / `system_status`；演示数据由历史 CSV 回填
2. **服务层**：Flask 提供预测与查询接口，`PREDICT_SERVICE` 启动时按 checkpoint 自动推导 `input_size` 与 `horizon`；规则引擎输出建议并附判定依据
3. **展示层**：单页仪表盘，Chart.js 本地化到 `static/vendor/`，断网也能渲染

规则引擎给出的是"建议 + 依据"，不是自动控制指令；系统定位为**辅助决策**，不替代人工判断。

---

## 训练复现

`kaggle/mdpi_training.py` 是自包含训练包，可直接在 Colab/Kaggle T4 运行，产出 10 个 `.pt` 权重与结果 JSON：

```bash
python kaggle/mdpi_training.py
```

训练完成后把权重放回 `models/saved/`、结果 JSON 放回 `outputs/results/` 即可复现上表。

---

## 已知局限

如实列出，答辩与后续迭代都以此为准：

1. **单站单气候带**：仅 Çanakkale 一座 1 MW 电站、约两年数据，跨站与跨气候带泛化未知
2. **样本非独立**：测试滑窗步长为 1，相邻窗口高度重叠；另有 14 处非 15 min 间隔未处理
3. **分场景有语义偏置**：按辐照方差分箱会把低辐照平稳日归入"晴"、高辐照跳变日归入"阴雨"，只能组内比较
4. **消融不严格**：以既有结构作代理，无法分离卷积支路与参数规模的贡献
5. **故障模块仅可行性验证**：公开数据集训练，未与本电站功率数据联合，`alerts` 表仍有 3 条演示告警
6. **系统为离线原型**：历史数据回填、SQLite 单写、Flask 单进程、无鉴权与限流，不可直接暴露公网

---

## 文档

| 文档 | 内容 |
| --- | --- |
| [docs/01-技术总结.md](docs/01-技术总结.md) | 从问题定义到系统落地的完整技术脉络 |
| [docs/02-论文格式规范要点.md](docs/02-论文格式规范要点.md) | 学位论文排版规范摘要（页面、字体、图表、公式、参考文献） |
| [docs/03-实验结果与指标口径.md](docs/03-实验结果与指标口径.md) | 全部实验数字、消融与跨数据集口径说明 |
| [docs/04-接口清单与部署.md](docs/04-接口清单与部署.md) | 16 条接口、建库回填、启动停止、常见问题 |

---

## 引用

```
Nematzadeh, M.; Esen, B. A Photovoltaic Power Dataset for Modeling and Forecasting.
Applied Sciences 2025, 15(14), 8005. https://doi.org/10.3390/app15148005
```
