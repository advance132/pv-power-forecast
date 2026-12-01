# PV Decision System — Web 应用说明

> 说明：本文件是早期阶段的内部记录，现行环境、数据与接口口径**以项目根目录 `部署说明.md` 为准**；二者冲突时以部署说明为准。

## 运行环境

- Python 3.10.11（Windows，CPU 推理；torch 2.11.0+cpu）
- 依赖版本见项目根目录 `requirements.txt`，安装命令：`pip install -r requirements.txt`

## 启动与停止

```bash
# 启动（项目根目录执行）
python -u src/web/app.py
# 或双击 start_web.bat（先探测 5000 端口占用）
```

服务地址：`http://127.0.0.1:5000`；停止使用根目录 `stop_web.bat`。

## 前端资源

页面不依赖任何外网 CDN：Bootstrap 5.3.0 与 Chart.js 4.4.0 已本地化到
`src/web/static/vendor/`（`bootstrap.min.css` 227 KB、`chart.umd.min.js` 200 KB），
页面以 `/static/vendor/...` 同源引用。断网、校园网关屏蔽或答辩现场无网络时，样式与曲线图仍正常渲染。

前端接口基址为同源相对路径（`API_BASE = ''`），换机器、换端口或用手机访问同一局域网地址均可直接使用，
不再依赖写死的 `http://127.0.0.1:5000`。

## 数据与模型口径

- 数据：MDPI 公开数据集，土耳其 Çanakkale 1 MW 电站，2022-08 至 2024-08，15 分钟分辨率
- 输入特征 6 个：`irradiance_fcst, wind_speed, temperature, humidity, wind_dir, irradiance_obs`
- 特征窗口：`X[96, 6]`（96 步 × 15 分钟 = 24 小时历史）
- 两条预测路线：超短期 `horizon=4`（1 小时）、短期 `horizon=16`（4 小时，仅用 5 个预报量特征）
- 输出单位：kW（已反归一化）
- 模型权重：`models/saved/station1_<结构>_<路线>.pt`，共 10 个

## 接口清单（共 16 条）

### 主应用

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 前端页面 |
| GET | `/status` | 服务健康检查与模型加载状态 |
| GET | `/api/models` | 已加载模型及其 input_size、horizon |
| GET | `/api/rules` | 规则引擎当前阈值配置 |
| POST | `/api/predict` | 超短期预测（horizon=4） |
| POST | `/api/predict_short` | 短期预测（horizon=16） |
| GET | `/api/alerts` | 最近告警记录 |
| GET | `/api/predictions/recent` | 最近预测记录 |

预测入参口径（`/api/predict`、`/api/predict_short`）：请求体为 `{station_id, features, metadata}`，其中
`metadata` 可选携带 `actual_power`（实测出力，kW）。带该字段时，实测值与预测值（取序列末步，与规则引擎判偏差的基准一致）
一并写入 `predictions` 行，`/api/predictions/recent` 可直接读到 `actual_power`，前端据此显示偏差百分比；
本次预测触发的新告警其 `related_prediction_id` 精确指向该行的 id。不带 `actual_power` 时该列保持 NULL。

### 特征蓝图（`/api/features`）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/features/get/<station_id>` | 最新特征窗口 X[96,6] 与元数据 |
| GET | `/api/features/report/<station_id>` | 特征窗口与数据质量报告 |
| GET | `/api/features/buffer/status` | 特征缓冲区状态 |
| POST | `/api/features/weather/classify` | 天气场景分类（前端未调用，内部端点） |

### 数据蓝图（`/api/data`）

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/data/import/csv` | 导入 CSV 历史数据 |
| GET | `/api/data/recent/<station_id>` | 指定站点最近数据 |
| POST | `/api/data/quality/check` | 数据质量检查 |
| GET | `/api/data/buffer/status` | 数据缓冲区状态 |

## 数据库

SQLite：`data/pv_decision.db`，含 `predictions`（功率序列与预测记录）、`alerts`（规则引擎告警）、`system_status`（服务心跳与运行时长）三张业务表。

## 目录

```
src/web/
├── app.py               # Flask 主应用（8 条路由）
├── templates/index.html # 前端仪表盘
├── static/              # 静态资源
└── README.md            # 本文件
```
