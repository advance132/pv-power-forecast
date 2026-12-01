import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

# -*- coding: utf-8 -*-
"""
毕业设计论文实验图表绘制脚本 (A4 任务)
================================================
从 outputs/results/*.json、models/saved/*.pt (history)、
data/features/station1_windows.pkl 直接读取数据绘图,
不手敲任何数字; 输出 PNG 到 outputs/figures/。

用法 (Windows, 固定解释器):
  python scripts\\plot_paper_figures.py
"""
import os
import sys
import json
import pickle

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ---------------- 全局样式 ----------------
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12
plt.rcParams["axes.linewidth"] = 1.0

BASE = _ROOT
FIG_DIR = os.path.join(BASE, "outputs", "figures")
RES_DIR = os.path.join(BASE, "outputs", "results")
MODEL_DIR = os.path.join(BASE, "models", "saved")
os.makedirs(FIG_DIR, exist_ok=True)

MODEL_ORDER = ["CNN-BiLSTM", "LSTM", "BiLSTM", "CNN-LSTM", "GRU"]
# 主模型高亮配色, 其余模型统一蓝色系
MODEL_COLORS = {
    "CNN-BiLSTM": "#C0392B",   # 主模型: 深红
    "LSTM": "#2E86C1",
    "BiLSTM": "#5DADE2",
    "CNN-LSTM": "#1E8449",
    "GRU": "#B9770E",
}
ERR_COLOR = "#2874A6"      # 误差柱统一蓝色
R2_COLOR = "#7D3C98"       # R2 柱紫色


def _save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [saved] {path}")
    return path


# ============================================================
# fig01 / fig02: 5 模型 RMSE / MAE / R2 对比柱状图
# ============================================================
def plot_metrics_5model(json_name, out_name, title):
    with open(os.path.join(RES_DIR, json_name), "r", encoding="utf-8") as f:
        res = json.load(f)

    models = MODEL_ORDER
    rmse = [res[m]["overall"]["RMSE"] for m in models]
    mae = [res[m]["overall"]["MAE"] for m in models]
    r2 = [res[m]["overall"]["R2"] for m in models]
    R2 = r"$R^2$"   # mathtext, 避免 SimHei 缺 ² 字形

    fig, ax1 = plt.subplots(figsize=(10, 6))
    groups = [0, 1, 2]                 # RMSE / MAE / R2
    width = 0.15
    offsets = (np.arange(len(models)) - (len(models) - 1) / 2) * width

    for j, m in enumerate(models):
        # RMSE / MAE 画在左轴
        b1 = ax1.bar(groups[0] + offsets[j], rmse[j], width,
                     color=MODEL_COLORS[m], edgecolor="black", linewidth=0.5)
        b2 = ax1.bar(groups[1] + offsets[j], mae[j], width,
                     color=MODEL_COLORS[m], edgecolor="black", linewidth=0.5,
                     alpha=0.85)
        ax1.text(groups[0] + offsets[j], rmse[j] + 1.0,
                 f"{rmse[j]:.4f}", ha="center", va="bottom", fontsize=8)
        ax1.text(groups[1] + offsets[j], mae[j] + 1.0,
                 f"{mae[j]:.4f}", ha="center", va="bottom", fontsize=8)

    # R2 画在右轴
    ax2 = ax1.twinx()
    for j, m in enumerate(models):
        ax2.bar(groups[2] + offsets[j], r2[j], width,
                color=MODEL_COLORS[m], edgecolor="black", linewidth=0.5,
                hatch="//", alpha=0.9)
        ax2.text(groups[2] + offsets[j], r2[j] + 0.002,
                 f"{r2[j]:.4f}", ha="center", va="bottom", fontsize=8)

    ax1.set_xticks(groups)
    ax1.set_xticklabels(["RMSE (kW)", "MAE (kW)", f"{R2} (右轴)"])
    ax1.set_ylabel("预测误差 (kW)")
    ax2.set_ylabel(f"决定系数 {R2}")
    ax1.set_ylim(0, max(rmse) * 1.25)
    ax2.set_ylim(min(r2) - 0.03, max(r2) + 0.03)
    ax1.set_title(title)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # 图例: 模型
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=MODEL_COLORS[m],
                             edgecolor="black", label=m)
               for m in models]
    ax1.legend(handles=handles, loc="upper right", framealpha=0.9,
               title="模型", fontsize=10)
    return _save(fig, out_name)


# ============================================================
# fig03: 分场景指标
# ============================================================
def plot_scenario_metrics():
    with open(os.path.join(RES_DIR, "scenario_results.json"),
              "r", encoding="utf-8") as f:
        res = json.load(f)

    names = ["晴天 Sunny", "多云 Cloudy", "阴雨 Rainy"]
    rmse = [res["results"][n]["RMSE"] for n in names]
    mae = [res["results"][n]["MAE"] for n in names]
    r2 = [res["results"][n]["R2"] for n in names]
    counts = [res["distribution"][n] for n in names]

    fig, ax1 = plt.subplots(figsize=(9, 6))
    x = np.arange(len(names))
    w = 0.22
    b1 = ax1.bar(x - w, rmse, w, label="RMSE (kW)", color="#2874A6",
                 edgecolor="black", linewidth=0.5)
    b2 = ax1.bar(x, mae, w, label="MAE (kW)", color="#85C1E9",
                 edgecolor="black", linewidth=0.5)
    for bar, v in zip(b1, rmse):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.8,
                 f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    for bar, v in zip(b2, mae):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.8,
                 f"{v:.4f}", ha="center", va="bottom", fontsize=9)

    R2 = r"$R^2$"
    ax2 = ax1.twinx()
    b3 = ax2.bar(x + w, r2, w, label=f"{R2} (右轴)", color=R2_COLOR,
                 edgecolor="black", linewidth=0.5, hatch="//")
    for bar, v in zip(b3, r2):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.003,
                 f"{v:.4f}", ha="center", va="bottom", fontsize=9)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{n}\n(n={c} 个测试窗口)"
                         for n, c in zip(names, counts)])
    ax1.set_ylabel("预测误差 (kW)")
    ax2.set_ylabel(f"决定系数 {R2}")
    ax1.set_ylim(0, max(rmse) * 1.25)
    ax2.set_ylim(min(r2) - 0.03, max(r2) + 0.03)
    ax1.set_title("不同天气场景下 CNN-BiLSTM（超短期）预测性能对比")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", framealpha=0.9)
    return _save(fig, "fig03_scenario_metrics.png")


# ============================================================
# fig04-06: 典型天气窗口预测曲线
# ============================================================
def select_typical_windows():
    """按 scripts/evaluate_scenarios.py 同源数据 (apw_features.csv)
    计算每个测试窗口的辐照形态, 返回 (sunny_idx, cloudy_idx, rainy_idx)"""
    with open(os.path.join(BASE, "data", "features",
                           "station1_windows.pkl"), "rb") as f:
        data = pickle.load(f)
    df = pd.read_csv(os.path.join(BASE, "data_raw", "pv_power_mdpi",
                                  "apw_features.csv"))
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)
    val_end = int(len(df) * 0.85)
    irr = df["irradiance_obs"].values[val_end:]   # 与 evaluate_scenarios 一致

    n_win = len(data["X_test"])
    day_mean = np.zeros(n_win)   # 窗口内白天辐照均值
    day_var = np.zeros(n_win)    # 窗口内白天辐照方差
    pred_irr = np.zeros(n_win)   # 4 个预测步位置的辐照均值
    center_hour = np.zeros(n_win)  # 预测中心时刻的小时
    for i in range(n_win):
        seg = irr[i:i + 96]
        mask = seg > 10
        if mask.sum() >= 5:
            day_mean[i] = seg[mask].mean()
            day_var[i] = seg[mask].var()
        else:
            day_mean[i] = seg.mean()
            day_var[i] = 0.0
        if i + 100 <= len(irr):
            pred_irr[i] = irr[i + 96:i + 100].mean()
        else:
            pred_irr[i] = 0.0
        center_hour[i] = (data["test_time"][0]
                          + pd.Timedelta(minutes=15 * (i + 97))).hour

    # 晴天: 白天辐照高且平滑、预测步位置仍在白天
    sunny_pool = np.where((day_mean > 600) & (pred_irr > 500))[0]
    sunny_idx = int(sunny_pool[np.argmin(day_var[sunny_pool])])
    # 多云: 预测步辐照中等、窗口内波动最大
    cloudy_pool = np.where((pred_irr > 200) & (pred_irr < 650)
                           & (day_mean > 200))[0]
    cloudy_idx = int(cloudy_pool[np.argmax(day_var[cloudy_pool])])
    # 阴雨: 预测步为正午白天 (10-13 点) 但辐照很低 (阴雨天), 取最低者
    rainy_pool = np.where((center_hour >= 10) & (center_hour <= 13)
                          & (pred_irr > 20) & (pred_irr < 180))[0]
    rainy_idx = int(rainy_pool[np.argmin(pred_irr[rainy_pool])])

    chosen = {"sunny": sunny_idx, "cloudy": cloudy_idx, "rainy": rainy_idx}
    print("  典型窗口选择:", chosen)
    for k, idx in chosen.items():
        start = data["test_time"][0] + pd.Timedelta(minutes=15 * idx)
        print(f"    {k}: window#{idx}, 输入窗起点={start}, "
              f"白天辐照均值={day_mean[idx]:.1f} W/m2, "
              f"预测步辐照均值={pred_irr[idx]:.1f} W/m2")
    return data, chosen


def plot_pred_curves():
    sys.path.insert(0, BASE)
    from src.models.cnn_bilstm import build_model

    data, chosen = select_typical_windows()
    model = build_model("CNN-BiLSTM", input_size=6, horizon=4)
    ckpt = torch.load(os.path.join(MODEL_DIR,
                                   "station1_CNN-BiLSTM_ultra_short.pt"),
                      map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    scaler = data["scalers"]["power"]
    test_start = data["test_time"][0]

    out_map = [("sunny", "fig04_pred_curves_sunny.png", "典型晴天"),
               ("cloudy", "fig05_pred_curves_cloudy.png", "典型多云"),
               ("rainy", "fig06_pred_curves_rainy.png", "典型阴雨")]
    paths = []
    for key, fname, label in out_map:
        idx = chosen[key]
        xw = torch.FloatTensor(data["X_test"][idx:idx + 1].astype(np.float32))
        with torch.no_grad():
            yp = model(xw).numpy()
        yt = data["y_test"][idx:idx + 1].astype(np.float32)
        yp_orig = scaler.inverse_transform(yp)[0]
        yt_orig = scaler.inverse_transform(yt)[0]

        # 4 个预测步对应时刻 = 输入窗起点 + (96+k)*15min
        win_start = test_start + pd.Timedelta(minutes=15 * idx)
        times = [win_start + pd.Timedelta(minutes=15 * (96 + k))
                 for k in range(4)]
        xlabels = [t.strftime("%m-%d %H:%M") for t in times]

        fig, ax = plt.subplots(figsize=(7.5, 5))
        ax.plot(range(4), yt_orig, "o-", color="black", lw=2, ms=8,
                label="实际功率")
        ax.plot(range(4), yp_orig, "^--", color="#C0392B", lw=2, ms=9,
                label="CNN-BiLSTM 预测")
        for k in range(4):
            ax.text(k, yt_orig[k] + max(yt_orig.max(), yp_orig.max()) * 0.02,
                    f"{yt_orig[k]:.2f}", ha="center", fontsize=9, color="black")
            ax.text(k, yp_orig[k] - max(yt_orig.max(), yp_orig.max()) * 0.06,
                    f"{yp_orig[k]:.2f}", ha="center", fontsize=9,
                    color="#C0392B")
        ax.set_xticks(range(4))
        ax.set_xticklabels(xlabels)
        ax.set_xlabel("预测时刻")
        ax.set_ylabel("功率 (kW)")
        ax.set_title(f"{label}测试窗口（window #{idx}，"
                     f"输入窗起点 {win_start.strftime('%Y-%m-%d %H:%M')}）"
                     f"\nCNN-BiLSTM 超短期预测 vs 实际功率")
        ax.grid(linestyle="--", alpha=0.4)
        ax.legend(loc="best")
        ymax = max(yt_orig.max(), yp_orig.max())
        ax.set_ylim(-ymax * 0.15, ymax * 1.25)
        paths.append(_save(fig, fname))
    return paths


# ============================================================
# fig07: 模型结构框线图
# ============================================================
def plot_model_structure():
    fig, ax = plt.subplots(figsize=(14.2, 4.6))
    ax.set_xlim(0, 14.6)
    ax.set_ylim(0, 5)
    ax.axis("off")

    blocks = [
        ("输入层\n(96, 6)\n24h × 6 特征", 0.2, 1.6, 2.0, 1.8, "#D6EAF8"),
        ("Conv1d\n6 → 64\nk=3, padding=same\nReLU + Dropout", 2.6, 1.6, 2.2, 1.8, "#FCF3CF"),
        ("Conv1d\n64 → 128\nk=3, padding=same\nReLU + Dropout", 5.2, 1.6, 2.2, 1.8, "#FCF3CF"),
        ("BiLSTM\n128 → 128×2\n2 层, 双向\nbatch_first", 7.8, 1.6, 2.2, 1.8, "#D5F5E3"),
        ("FC 全连接\n256 → 64\nReLU + Dropout", 10.4, 1.6, 2.0, 1.8, "#FADBD8"),
        ("输出层\n(4,)\n未来 1h × 4 步", 12.6, 1.6, 1.5, 1.8, "#E8DAEF"),
    ]
    for txt, x, y, w, h, fc in blocks:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                             facecolor=fc, edgecolor="black", linewidth=1.2)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=10.5)

    for x0, x1 in [(2.2, 2.6), (4.8, 5.2), (7.4, 7.8),
                   (10.0, 10.4), (12.4, 12.6)]:
        ax.add_patch(FancyArrowPatch((x0, 2.5), (x1, 2.5),
                                     arrowstyle="-|>", mutation_scale=18,
                                     color="black", linewidth=1.5))

    # 维度变化标注
    shapes = ["(96, 6)", "(96, 128)", "(96, 128)", "(96, 256)", "(64,)", "(4,)"]
    centers = [1.2, 3.7, 6.3, 8.9, 11.4, 13.35]
    for cx, s in zip(centers, shapes):
        ax.text(cx, 1.1, f"输出维度 {s}", ha="center", fontsize=9,
                color="#555555")
    ax.set_title("CNN-BiLSTM 混合预测模型结构（依据 src/models/cnn_bilstm.py）",
                 fontsize=13)
    return _save(fig, "fig07_model_structure.png")


# ============================================================
# fig08: 数据流图
# ============================================================
def plot_data_flow():
    fig, ax = plt.subplots(figsize=(13.5, 3.8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4)
    ax.axis("off")

    blocks = [
        ("原始数据集\napw.xlsx\n70386 × 50", "#D6EAF8"),
        ("特征工程\napw_features.csv\n70386 × 8", "#FCF3CF"),
        ("Z-score 标准化\n仅用训练段 (70%) 拟合\n6 气象特征 + 功率", "#D5F5E3"),
        ("滑动窗口\n输入 96 步 (24h)\n输出 4 步 (1h), 步长 15min", "#FADBD8"),
        ("时序切分\n训练 70% / 验证 15% / 测试 15%", "#E8DAEF"),
        ("训练 → 评估 → 推理\nmodels/saved/*.pt\nFlask 在线预测", "#F5B7B1"),
    ]
    w, h, y = 2.05, 1.6, 1.2
    xs = [0.2 + i * 2.25 for i in range(len(blocks))]
    for x, (txt, fc) in zip(xs, blocks):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                             facecolor=fc, edgecolor="black", linewidth=1.2)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=10)
    for i in range(len(blocks) - 1):
        ax.add_patch(FancyArrowPatch((xs[i] + w, y + h / 2),
                                     (xs[i + 1], y + h / 2),
                                     arrowstyle="-|>", mutation_scale=18,
                                     color="black", linewidth=1.5))
    ax.text(7, 3.4, "光伏功率预测数据流（station1，测试段 "
                    "2024-04-15 ~ 2024-08-03）",
            ha="center", fontsize=13)
    ax.text(7, 0.5, "文件路径: data_raw/mdpi_canakkale_pv/apw.xlsx → "
                    "data_raw/pv_power_mdpi/apw_features.csv → "
                    "data/features/station1_windows.pkl",
            ha="center", fontsize=9, color="#555555")
    return _save(fig, "fig08_data_flow.png")


# ============================================================
# fig09: B/S 系统架构图
# ============================================================
def plot_system_arch():
    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    layers = [
        ("前端可视化层 (Browser)\n"
         "src/web/templates + static\n功率曲线 / 预警面板 / 模型对比",
         8.2, "#D6EAF8"),
        ("Flask 应用层 (Web Server)\n"
         "src/web/app.py\n"
         "GET /, /status  |  POST /api/predict  |  "
         "GET /api/rules, /api/models,\n"
         "GET /api/alerts, /api/predictions/recent  |  "
         "Blueprint: /api/features/*, /api/data/*",
         6.0, "#FCF3CF"),
        ("服务层\n"
         "预测服务 src/data/predict_service.py（加载 CNN-BiLSTM 等 5 模型）\n"
         "规则引擎 src/data/rule_engine.py（越限预警）\n"
         "特征引擎 src/data/feature_engine.py（在线特征缓冲）",
         3.6, "#D5F5E3"),
        ("数据层\n"
         "SQLite: data/pv_decision.db（70386 行实测数据）\n"
         "窗口文件: data/features/station1_windows.pkl\n"
         "模型权重: models/saved/station1_*.pt（10 个 checkpoint）",
         1.2, "#FADBD8"),
    ]
    w, h = 9.0, 1.7
    x = 0.5
    for txt, y, fc in layers:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                             facecolor=fc, edgecolor="black", linewidth=1.2)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=10.5)
    for y_top, y_bot in [(8.2, 7.7), (6.0, 5.3), (3.6, 2.9)]:
        ax.add_patch(FancyArrowPatch((5, y_top), (5, y_bot),
                                     arrowstyle="<|-|>", mutation_scale=15,
                                     color="#C0392B", linewidth=1.6))
    ax.text(5, 9.7, "B/S 光伏发电功率预测与预警系统架构",
            ha="center", fontsize=14)
    ax.text(5, 0.4, "数据流: 前端 HTTP 请求 <-> Flask 路由 <-> "
                    "服务层推理/规则判断 <-> SQLite 与模型权重文件",
            ha="center", fontsize=9, color="#555555")
    return _save(fig, "fig09_system_architecture.png")


# ============================================================
# fig10: 训练/验证 loss 曲线
# ============================================================
def plot_loss_curves():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    specs = [
        ("station1_CNN-BiLSTM_ultra_short.pt",
         "超短期（1h）CNN-BiLSTM 训练/验证损失", axes[0]),
        ("station1_CNN-BiLSTM_short_term.pt",
         "短期（4h）CNN-BiLSTM 训练/验证损失", axes[1]),
    ]
    for ckpt_name, title, ax in specs:
        ck = torch.load(os.path.join(MODEL_DIR, ckpt_name),
                        map_location="cpu", weights_only=False)
        hist = ck["history"]
        tr, va = hist["train_loss"], hist["val_loss"]
        be = int(ck["best_epoch"])
        ep = np.arange(1, len(tr) + 1)
        ax.plot(ep, tr, "o-", color="#2874A6", lw=2, ms=6, label="训练损失")
        ax.plot(ep, va, "s--", color="#C0392B", lw=2, ms=6, label="验证损失")
        # best_epoch 竖线 (epoch 从 1 计)
        ax.axvline(be, color="green", linestyle=":", lw=1.8)
        ax.scatter([be], [va[be - 1]], s=160, facecolor="none",
                   edgecolor="green", linewidth=2, zorder=5)
        ax.annotate(f"best_epoch = {be}\nbest_val_loss = {va[be-1]:.4f}\n"
                    f"(早停选取点)",
                    xy=(be, va[be - 1]),
                    xytext=(be + 1.2, max(va) * 0.92),
                    arrowprops=dict(arrowstyle="->", color="green"),
                    fontsize=10, color="green")
        ax.set_xlabel("训练轮次 (Epoch)")
        ax.set_ylabel("MSE 损失（标准化域）")
        ax.set_title(title)
        ax.grid(linestyle="--", alpha=0.4)
        ax.legend(loc="upper right")
    fig.tight_layout()
    return _save(fig, "fig10_loss_curves.png")


# ============================================================
def main():
    print("== fig01 超短期 5 模型 ==")
    plot_metrics_5model("station1_ultra_short_results.json",
                        "fig01_ultra_short_5model_metrics.png",
                        r"超短期预测（未来 1h）5 模型 RMSE / MAE / $R^2$ 对比")
    print("== fig02 短期 5 模型 ==")
    plot_metrics_5model("station1_short_term_results.json",
                        "fig02_short_term_5model_metrics.png",
                        r"短期预测（未来 4h）5 模型 RMSE / MAE / $R^2$ 对比")
    print("== fig03 分场景 ==")
    plot_scenario_metrics()
    print("== fig04-06 典型窗口预测曲线 ==")
    plot_pred_curves()
    print("== fig07 模型结构 ==")
    plot_model_structure()
    print("== fig08 数据流 ==")
    plot_data_flow()
    print("== fig09 系统架构 ==")
    plot_system_arch()
    print("== fig10 loss 曲线 ==")
    plot_loss_curves()
    print("ALL DONE.")


if __name__ == "__main__":
    main()
