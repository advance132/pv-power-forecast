# -*- coding: utf-8 -*-
"""
mdpi_training.py — Kaggle 云端 GPU 训练包 (自包含)
=====================================================================
光伏功率预测项目: MDPI (土耳其 Canakkale 1MW, 15min) 数据集
- 超短期 ultra_short: 6 特征, horizon=4  (1h)
- 短期   short_term:   5 特征(剔除 irradiance_obs), horizon=16 (4h)
- 5 模型: CNN-BiLSTM / LSTM / BiLSTM / CNN-LSTM / GRU

本脚本在 Kaggle Notebook (GPU T4 x2 / P100) 中直接运行, 不依赖本地任何文件。
训练/评估口径与本地 scripts/phase2_full_run.py + src/utils/trainer.py 完全一致,
保证与旧基线 station1_*_results.json 可直接对比。
输出全部写入 /kaggle/working/, 运行结束后按 download_manifest.txt 回传本地。
"""

# %% [markdown]
# # 光伏功率预测 — MDPI 数据 Kaggle 云端训练
#
# **运行环境**: Kaggle Notebook, GPU T4 x2 或 P100
# **数据**: apw_features.csv (8 列: time + 6 特征 + power)
#
# 输出 (全部在 `/kaggle/working/`):
# - `station1_ultra_short_results.json` / `station1_short_term_results.json`
# - `scenario_results.json` (窗口日间辐照方差 + 33/67 分位数分场景)
# - `station1_<模型>_ultra_short.pt` / `station1_<模型>_short_term.pt` (共 10 个)
# - `summary_mdpi_vs_old.csv` (新旧基线对比表)
# - `training.log` / `download_manifest.txt`

# %%
# ===================== 0. 配置 & 依赖检查 =====================
import os
import sys
import json
import time
import glob
import zipfile
import platform

# ---- 依赖检查: Kaggle 一般已预装, 仅在缺失时安装 ----
import importlib
for pkg, mod in [('torch', 'torch'),
                 ('pandas', 'pandas'),
                 ('numpy', 'numpy'),
                 ('scikit-learn', 'sklearn')]:
    try:
        importlib.import_module(mod)
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', pkg, '-q'])

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from copy import deepcopy
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---- 路径配置 (一般无需改动; 若数据集目录名不同, 改这里) ----
DATA_PATH = '/kaggle/input/mdpi_data/apw_features.csv'
OUT_DIR = '/kaggle/working'

# ---- 训练超参 (与本地 scripts/phase2_full_run.py 一致, 请勿改动) ----
SEED = 42
BATCH = 128
LR = 1e-3
WEIGHT_DECAY = 1e-5
PATIENCE = 8
EPOCHS_ULTRA = 30
EPOCHS_SHORT = 24
LOOKBACK = 96            # 24h (96 x 15min)
HORIZON_ULTRA = 4
HORIZON_SHORT = 16

# ---- 特征列 (顺序固定, 勿改) ----
FEATURE_COLS_ULTRA = ['irradiance_fcst', 'wind_speed', 'temperature',
                      'humidity', 'wind_dir', 'irradiance_obs']          # 6 特征
FEATURE_COLS_SHORT = ['irradiance_fcst', 'wind_speed', 'temperature',
                      'humidity', 'wind_dir']                             # 5 特征
TARGET_COL = 'power'

MODELS = ['CNN-BiLSTM', 'LSTM', 'BiLSTM', 'CNN-LSTM', 'GRU']

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
os.makedirs(OUT_DIR, exist_ok=True)

# ---- 数据自动发现 (替代硬编码; DATA_PATH 留空或目录名不符时自动搜索) ----
def locate_data(preferred, input_root='/kaggle/input', work_dir=OUT_DIR):
    """按优先级定位 apw_features.csv:
    (a) preferred 非空且存在 -> 手动路径优先;
    (b) glob <input_root>/**/apw_features.csv, 取第一个命中
        (覆盖挂载目录名与文件名不一致、zip 已自动解压的场景);
    (c) glob <input_root>/**/*.zip, 找到内含 apw_features.csv 的 zip,
        解压到 <work_dir>/data_input/ 后返回 csv 路径 (覆盖 zip 未自动解压场景);
    全部失败 -> FileNotFoundError, 提示检查 Add input。
    """
    if preferred and os.path.exists(preferred):
        return preferred
    hits = glob.glob(os.path.join(input_root, '**', 'apw_features.csv'),
                     recursive=True)
    if hits:
        return hits[0]
    for zpath in glob.glob(os.path.join(input_root, '**', '*.zip'),
                           recursive=True):
        try:
            with zipfile.ZipFile(zpath) as zf:
                if 'apw_features.csv' in zf.namelist():
                    dest = os.path.join(work_dir, 'data_input')
                    zf.extractall(dest)
                    return os.path.join(dest, 'apw_features.csv')
        except (zipfile.BadZipFile, OSError):
            continue
    raise FileNotFoundError(
        '未找到 apw_features.csv。请检查: 1) Add input 是否已成功挂载数据集; '
        '2) 数据集内是否包含 apw_features.csv; '
        '3) 必要时在上方手动设置 DATA_PATH 为 csv 的完整路径。')

DATA_PATH = locate_data(DATA_PATH)
print(f'[env] python={platform.python_version()} torch={torch.__version__} '
      f'device={DEVICE}')
print(f'[data] resolved: {DATA_PATH}')

# 日志 tee: 同时打印并写入 training.log
LOG_PATH = os.path.join(OUT_DIR, 'training.log')
_log_f = open(LOG_PATH, 'w', encoding='utf-8')
def log(msg, tee=True):
    msg = str(msg)
    _log_f.write(msg + '\n')
    _log_f.flush()
    if tee:
        print(msg)

# %% [markdown]
# ## 1. 模型定义 (照抄 src/models/cnn_bilstm.py, input_size 默认 6)

# %%
# ===================== 1. 模型定义 =====================
class CNNBiLSTM(nn.Module):
    """CNN-BiLSTM 混合时序预测模型"""
    def __init__(self, input_size=6, hidden_size=128, num_layers=2,
                 cnn_channels=None, kernel_size=3, horizon=4, dropout=0.3):
        super().__init__()
        if cnn_channels is None:
            cnn_channels = [64, 128]
        cnn_layers = []
        in_ch = input_size
        for oc in cnn_channels:
            cnn_layers.extend([
                nn.Conv1d(in_ch, oc, kernel_size, padding='same'),
                nn.ReLU(),
                nn.Dropout(dropout * 0.7)
            ])
            in_ch = oc
        self.cnn = nn.Sequential(*cnn_layers)
        self.cnn_out_channels = cnn_channels[-1]
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.bilstm = nn.LSTM(self.cnn_out_channels, hidden_size, num_layers,
                              bidirectional=True, batch_first=True,
                              dropout=lstm_dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, horizon))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.bilstm(x)
        return self.fc(lstm_out[:, -1, :])


class LSTMModel(nn.Module):
    """纯 LSTM 基线"""
    def __init__(self, input_size=6, hidden_size=128, num_layers=2,
                 horizon=4, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, horizon))

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])


class BiLSTMModel(nn.Module):
    """纯 BiLSTM 基线"""
    def __init__(self, input_size=6, hidden_size=128, num_layers=2,
                 horizon=4, dropout=0.3):
        super().__init__()
        self.bilstm = nn.LSTM(input_size, hidden_size, num_layers,
                              bidirectional=True, batch_first=True,
                              dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, horizon))

    def forward(self, x):
        lstm_out, _ = self.bilstm(x)
        return self.fc(lstm_out[:, -1, :])


class CNNLSTMModel(nn.Module):
    """CNN-LSTM 基线 (单向)"""
    def __init__(self, input_size=6, hidden_size=128, num_layers=2,
                 cnn_channels=None, kernel_size=3, horizon=4, dropout=0.3):
        super().__init__()
        if cnn_channels is None:
            cnn_channels = [64, 128]
        cnn_layers = []
        in_ch = input_size
        for oc in cnn_channels:
            cnn_layers.extend([
                nn.Conv1d(in_ch, oc, kernel_size, padding='same'),
                nn.ReLU(), nn.Dropout(dropout * 0.7)])
            in_ch = oc
        self.cnn = nn.Sequential(*cnn_layers)
        self.lstm = nn.LSTM(cnn_channels[-1], hidden_size, num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, horizon))

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])


class GRUModel(nn.Module):
    """GRU 基线"""
    def __init__(self, input_size=6, hidden_size=128, num_layers=2,
                 horizon=4, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers,
                          batch_first=True,
                          dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, horizon))

    def forward(self, x):
        gru_out, _ = self.gru(x)
        return self.fc(gru_out[:, -1, :])


MODEL_REGISTRY = {
    'CNN-BiLSTM': CNNBiLSTM,
    'LSTM': LSTMModel,
    'BiLSTM': BiLSTMModel,
    'CNN-LSTM': CNNLSTMModel,
    'GRU': GRUModel,
}

def build_model(model_name, **kwargs):
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f'Unknown model: {model_name}')
    return MODEL_REGISTRY[model_name](**kwargs)

print('models ready:', list(MODEL_REGISTRY.keys()))

# %% [markdown]
# ## 2. 指标函数 (照抄 src/utils/metrics.py, 含 power 反标准化后计算)

# %%
# ===================== 2. 指标 =====================
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)

def r2(y_true, y_pred):
    return r2_score(y_true, y_pred)

def mape(y_true, y_pred, eps=1e-8):
    """MAPE, 跳过真值接近 0 的样本"""
    mask = np.abs(y_true) > eps
    if mask.sum() == 0:
        return float('nan')
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def smape(y_true, y_pred, eps=1e-8):
    """sMAPE"""
    denom = np.abs(y_true) + np.abs(y_pred) + eps
    return np.mean(2.0 * np.abs(y_true - y_pred) / denom) * 100

def compute_all_metrics(y_true, y_pred):
    y_t = y_true.ravel()
    y_p = y_pred.ravel()
    return {
        'RMSE': rmse(y_t, y_p),
        'MAE': mae(y_t, y_p),
        'R2': r2(y_t, y_p),
        'MAPE': mape(y_t, y_p),
        'sMAPE': smape(y_t, y_p),
    }

def compute_stepwise_metrics(y_true, y_pred):
    """逐步指标 (horizon 维度), 与本地口径一致"""
    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
        y_pred = y_pred.reshape(-1, 1)
    horizon = y_true.shape[1]
    out = []
    for h in range(horizon):
        out.append(compute_all_metrics(y_true[:, h], y_pred[:, h]))
    return out

# %% [markdown]
# ## 3. 训练器 (照抄 src/utils/trainer.py: 早停 / patience / ReduceLROnPlateau / grad-clip / save 格式)

# %%
# ===================== 3. 训练器 =====================
class EarlyStopping:
    """早停: 监控验证损失, patience 轮不下降则停止"""
    def __init__(self, patience=8, min_delta=1e-5, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = None
        self.counter = 0
        self.best_epoch = 0
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = 0
            return False
        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta
        if improved:
            self.best_score = score
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return True


class Trainer:
    """通用训练器 (与本地 src/utils/trainer.py 逻辑一致)"""
    def __init__(self, model, device='cpu', save_dir='.', random_seed=42):
        self.model = model.to(device)
        self.device = device
        self.save_dir = save_dir
        self.random_seed = random_seed
        os.makedirs(self.save_dir, exist_ok=True)
        self.history = {'train_loss': [], 'val_loss': []}
        self.best_model_state = None
        self.best_val_loss = float('inf')
        self.best_epoch = 0

    def _to_tensor(self, X, y):
        return (torch.FloatTensor(X).to(self.device),
                torch.FloatTensor(y).to(self.device))

    def train(self, X_train, y_train, X_val, y_val,
              batch_size=64, epochs=100, lr=1e-3,
              weight_decay=1e-5, patience=15,
              verbose=True, step_verbose=10):
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)

        train_ds = TensorDataset(*self._to_tensor(X_train, y_train))
        val_ds = TensorDataset(*self._to_tensor(X_val, y_val))
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        loss_fn = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr,
                                     weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5)
        early_stop = EarlyStopping(patience=patience)

        t0 = time.time()
        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            for Xb, yb in train_loader:
                optimizer.zero_grad()
                pred = self.model(Xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item() * Xb.size(0)
            train_loss /= len(train_loader.dataset)
            self.history['train_loss'].append(train_loss)

            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for Xb, yb in val_loader:
                    pred = self.model(Xb)
                    loss = loss_fn(pred, yb)
                    val_loss += loss.item() * Xb.size(0)
            val_loss /= len(val_loader.dataset)
            self.history['val_loss'].append(val_loss)
            scheduler.step(val_loss)

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = deepcopy(self.model.state_dict())
                self.best_epoch = epoch + 1

            early_stop(val_loss)

            if verbose and (epoch % step_verbose == 0 or epoch == epochs - 1):
                lr_now = optimizer.param_groups[0]['lr']
                print(f'  Epoch {epoch+1:3d}/{epochs} | '
                      f'Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | '
                      f'LR: {lr_now:.2e}')

            if early_stop.early_stop:
                if verbose:
                    print(f'  Early stopping at epoch {epoch+1}')
                break

        train_time = time.time() - t0
        self.model.load_state_dict(self.best_model_state)
        return {'best_epoch': self.best_epoch,
                'best_val_loss': self.best_val_loss,
                'train_time_s': train_time}

    def evaluate(self, X, y, scaler=None, stepwise=True):
        """评估模型, 可选 power 反标准化"""
        self.model.eval()
        Xt = torch.FloatTensor(X).to(self.device)
        yt = torch.FloatTensor(y).to(self.device)
        with torch.no_grad():
            y_pred = self.model(Xt).cpu().numpy()
        y_true = yt.cpu().numpy()
        if scaler is not None:
            y_true = scaler.inverse_transform(y_true)
            y_pred = scaler.inverse_transform(y_pred)
        overall = compute_all_metrics(y_true, y_pred)
        results = {'overall': overall}
        if stepwise and y_true.shape[1] > 1:
            results['stepwise'] = compute_stepwise_metrics(y_true, y_pred)
        return results, y_true, y_pred

    def save(self, path):
        """与本地 Trainer.save 完全一致: dict 含 model_state_dict,
        可被本地 predict_service.load_model (weights_only=True) 直接读回"""
        torch.save({
            'model_state_dict': self.best_model_state,
            'best_val_loss': self.best_val_loss,
            'best_epoch': self.best_epoch,
            'history': self.history,
        }, path)
        return path

# %% [markdown]
# ## 4. 数据预处理 (照抄 scripts/preprocess_power.py / preprocess_power_short.py)
#
# 按 time 排序 → irradiance_fcst 夜间哨兵 -1→0 → ffill/bfill 缺失 →
# **先 70/15/15 时序切分, 再仅在 train(前70%) 上拟合 StandardScaler** →
# lookback=96 滑动窗口。

# %%
# ===================== 4. 预处理 =====================
def load_clean(path):
    df = pd.read_csv(path)
    df['time'] = pd.to_datetime(df['time'])
    df = df.sort_values('time').reset_index(drop=True)
    # 夜间哨兵值 -1 -> 0 (MDPI 实际为 0, 保留与本地一致的防御逻辑)
    df.loc[df['irradiance_fcst'] == -1.0, 'irradiance_fcst'] = 0.0
    # 缺失值 ffill/bfill
    num_cols = [c for c in df.columns if c != 'time']
    if df[num_cols].isnull().sum().sum() > 0:
        df[num_cols] = df[num_cols].ffill().bfill()
    return df

def make_windows(data, feature_cols, target_col, lookback, horizon):
    features = data[feature_cols].values
    targets = data[target_col].values
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(features[i:i + lookback])
        y.append(targets[i + lookback:i + lookback + horizon])
    return np.array(X), np.array(y)

def build_route(df, feature_cols, horizon, lookback=LOOKBACK):
    """切分 -> train 段拟合 scaler -> 全量变换 -> 分段窗口"""
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    scalers = {}
    for col in feature_cols + [TARGET_COL]:
        sc = StandardScaler()
        sc.fit(df[col].iloc[:train_end].values.reshape(-1, 1))
        scalers[col] = sc

    d = df.copy()
    for col, sc in scalers.items():
        d[col] = sc.transform(d[col].values.reshape(-1, 1)).ravel()

    train_set = d.iloc[:train_end]
    val_set = d.iloc[train_end:val_end]
    test_set = d.iloc[val_end:]

    X_train, y_train = make_windows(train_set, feature_cols, TARGET_COL, lookback, horizon)
    X_val, y_val = make_windows(val_set, feature_cols, TARGET_COL, lookback, horizon)
    X_test, y_test = make_windows(test_set, feature_cols, TARGET_COL, lookback, horizon)

    # 测试段原始(未标准化)数据, 供分场景评估取 irradiance_obs 用
    test_raw = df.iloc[val_end:].reset_index(drop=True)

    return {
        'X_train': X_train.astype(np.float32),
        'y_train': y_train.astype(np.float32),
        'X_val': X_val.astype(np.float32),
        'y_val': y_val.astype(np.float32),
        'X_test': X_test.astype(np.float32),
        'y_test': y_test.astype(np.float32),
        'power_scaler': scalers[TARGET_COL],
        'test_raw': test_raw,
    }

# %% [markdown]
# ## 5. 旧基线 (从本地 outputs/results 读取后嵌入, 未编造)
#
# 以下三个 dict 直接来自本地:
# - outputs/results/station1_ultra_short_results.json
# - outputs/results/station1_short_term_results.json
# - outputs/results/scenario_results.json

# %%
# ===================== 5. 旧基线 (内嵌) =====================
OLD_ULTRA = {
  "CNN-BiLSTM": {
    "overall": {
      "RMSE": 0.8087751397024064,
      "MAE": 0.45929139852523804,
      "R2": 0.9384133815765381,
      "MAPE": 1451329.125,
      "sMAPE": 89.38520812988281
    },
    "best_epoch": 5,
    "best_val_loss": 0.06659857361293271,
    "train_time_min": 63.5,
    "stepwise": [
      {
        "RMSE": 0.7152924510434276,
        "MAE": 0.40620097517967224,
        "R2": 0.951850414276123,
        "MAPE": 1120502.875,
        "sMAPE": 72.17601013183594
      },
      {
        "RMSE": 0.7867337222601835,
        "MAE": 0.43701285123825073,
        "R2": 0.9417361617088318,
        "MAPE": 1269884.75,
        "sMAPE": 78.81433868408203
      },
      {
        "RMSE": 0.8406923132396975,
        "MAE": 0.4794561564922333,
        "R2": 0.9334447979927063,
        "MAPE": 1485153.0,
        "sMAPE": 95.79393005371094
      },
      {
        "RMSE": 0.882673370740916,
        "MAE": 0.5144957900047302,
        "R2": 0.9266083836555481,
        "MAPE": 1929775.375,
        "sMAPE": 110.75659942626953
      }
    ]
  },
  "LSTM": {
    "overall": {
      "RMSE": 0.755084406890235,
      "MAE": 0.4194485545158386,
      "R2": 0.9463188648223877,
      "MAPE": 1620213.125,
      "sMAPE": 110.77925109863281
    },
    "best_epoch": 12,
    "best_val_loss": 0.05807487352151885,
    "train_time_min": 20.0,
    "stepwise": [
      {
        "RMSE": 0.6027584572985475,
        "MAE": 0.34100720286369324,
        "R2": 0.9658089876174927,
        "MAPE": 864961.8125,
        "sMAPE": 112.20845031738281
      },
      {
        "RMSE": 0.7235474323760956,
        "MAE": 0.4016822874546051,
        "R2": 0.9507192373275757,
        "MAPE": 1284003.0,
        "sMAPE": 110.67675018310547
      },
      {
        "RMSE": 0.8011124833001624,
        "MAE": 0.44841355085372925,
        "R2": 0.9395641088485718,
        "MAPE": 1811588.875,
        "sMAPE": 110.51911926269531
      },
      {
        "RMSE": 0.8671734439294926,
        "MAE": 0.48669111728668213,
        "R2": 0.9291633367538452,
        "MAPE": 2520299.5,
        "sMAPE": 109.71261596679688
      }
    ]
  },
  "BiLSTM": {
    "overall": {
      "RMSE": 0.7482601489224139,
      "MAE": 0.4119037091732025,
      "R2": 0.9472847580909729,
      "MAPE": 1913702.875,
      "sMAPE": 100.1241455078125
    },
    "best_epoch": 6,
    "best_val_loss": 0.05731046828783651,
    "train_time_min": 175.1,
    "stepwise": [
      {
        "RMSE": 0.5882181161588185,
        "MAE": 0.318523645401001,
        "R2": 0.9674386382102966,
        "MAPE": 1144332.0,
        "sMAPE": 83.0345230102539
      },
      {
        "RMSE": 0.7152937843070826,
        "MAE": 0.38795554637908936,
        "R2": 0.9518371224403381,
        "MAPE": 1708092.625,
        "sMAPE": 89.77974700927734
      },
      {
        "RMSE": 0.7968640420197669,
        "MAE": 0.44470152258872986,
        "R2": 0.9402034282684326,
        "MAPE": 2136878.25,
        "sMAPE": 108.37720489501953
      },
      {
        "RMSE": 0.8642539848630812,
        "MAE": 0.49643421173095703,
        "R2": 0.929639458656311,
        "MAPE": 2665508.5,
        "sMAPE": 119.30512237548828
      }
    ]
  },
  "CNN-LSTM": {
    "overall": {
      "RMSE": 0.8162930058691972,
      "MAE": 0.4815012812614441,
      "R2": 0.9372631311416626,
      "MAPE": 1414669.0,
      "sMAPE": 106.66099548339844
    },
    "best_epoch": 3,
    "best_val_loss": 0.06513509311209632,
    "train_time_min": 16.9,
    "stepwise": [
      {
        "RMSE": 0.7089533102833018,
        "MAE": 0.4183424115180969,
        "R2": 0.9527000188827515,
        "MAPE": 873812.0,
        "sMAPE": 105.9238052368164
      },
      {
        "RMSE": 0.7887204628082459,
        "MAE": 0.45840778946876526,
        "R2": 0.941441535949707,
        "MAPE": 1150996.25,
        "sMAPE": 105.91432189941406
      },
      {
        "RMSE": 0.843437278156739,
        "MAE": 0.49616166949272156,
        "R2": 0.9330095052719116,
        "MAPE": 1552743.625,
        "sMAPE": 106.67805480957031
      },
      {
        "RMSE": 0.9106349095713212,
        "MAE": 0.5530933737754822,
        "R2": 0.9218848943710327,
        "MAPE": 2081125.25,
        "sMAPE": 108.1278076171875
      }
    ]
  },
  "GRU": {
    "overall": {
      "RMSE": 0.7324810767089235,
      "MAE": 0.388168066740036,
      "R2": 0.949484646320343,
      "MAPE": 1365893.75,
      "sMAPE": 75.16732788085938
    },
    "best_epoch": 11,
    "best_val_loss": 0.055266995983121375,
    "train_time_min": 29.3,
    "stepwise": [
      {
        "RMSE": 0.5744757304315062,
        "MAE": 0.30603259801864624,
        "R2": 0.9689423441886902,
        "MAPE": 782191.0,
        "sMAPE": 72.74747467041016
      },
      {
        "RMSE": 0.702635403884389,
        "MAE": 0.3730507493019104,
        "R2": 0.9535266757011414,
        "MAPE": 1108929.25,
        "sMAPE": 71.10249328613281
      },
      {
        "RMSE": 0.7807869492605846,
        "MAE": 0.41937732696533203,
        "R2": 0.9425919651985168,
        "MAPE": 1478374.0,
        "sMAPE": 76.13065338134766
      },
      {
        "RMSE": 0.8442553313846355,
        "MAE": 0.45421162247657776,
        "R2": 0.9328580498695374,
        "MAPE": 2094081.0,
        "sMAPE": 80.68868255615234
      }
    ]
  }
}
OLD_SHORT = {
  "CNN-BiLSTM": {
    "overall": {
      "RMSE": 1.1297022775023813,
      "MAE": 0.7159534096717834,
      "R2": 0.8797235488891602,
      "MAPE": 2420010.25,
      "sMAPE": 120.56343841552734
    },
    "best_epoch": 2,
    "best_val_loss": 0.1617298998655295,
    "train_time_min": 25.4,
    "stepwise": [
      {
        "RMSE": 1.0760294686752685,
        "MAE": 0.7064307928085327,
        "R2": 0.8911017775535583,
        "MAPE": 2282556.25,
        "sMAPE": 120.97212982177734
      },
      {
        "RMSE": 1.0701075448153345,
        "MAE": 0.6851739287376404,
        "R2": 0.8922678232192993,
        "MAPE": 2421602.5,
        "sMAPE": 120.74701690673828
      },
      {
        "RMSE": 1.0658630552663824,
        "MAE": 0.683923065662384,
        "R2": 0.8930803537368774,
        "MAPE": 2421639.75,
        "sMAPE": 122.44503784179688
      },
      {
        "RMSE": 1.066853020949475,
        "MAE": 0.6834310293197632,
        "R2": 0.8928475379943848,
        "MAPE": 2373547.5,
        "sMAPE": 122.61090087890625
      },
      {
        "RMSE": 1.0565517761895762,
        "MAE": 0.6576815843582153,
        "R2": 0.8948743939399719,
        "MAPE": 2357943.25,
        "sMAPE": 118.51847076416016
      },
      {
        "RMSE": 1.0747966529674824,
        "MAE": 0.6732656955718994,
        "R2": 0.8911795616149902,
        "MAPE": 2440789.5,
        "sMAPE": 122.43502044677734
      },
      {
        "RMSE": 1.0759191198936822,
        "MAE": 0.6641546487808228,
        "R2": 0.8909252882003784,
        "MAPE": 2480011.0,
        "sMAPE": 112.27255249023438
      },
      {
        "RMSE": 1.112622571472185,
        "MAE": 0.7090415954589844,
        "R2": 0.8833207488059998,
        "MAPE": 2422687.75,
        "sMAPE": 119.64077758789062
      },
      {
        "RMSE": 1.1192547538576274,
        "MAE": 0.7157512903213501,
        "R2": 0.8819003105163574,
        "MAPE": 2345318.5,
        "sMAPE": 123.43565368652344
      },
      {
        "RMSE": 1.1308531028033368,
        "MAE": 0.6984947323799133,
        "R2": 0.8794110417366028,
        "MAPE": 2211203.5,
        "sMAPE": 114.58041381835938
      },
      {
        "RMSE": 1.1572799734674537,
        "MAE": 0.7278420329093933,
        "R2": 0.8736832737922668,
        "MAPE": 2266399.0,
        "sMAPE": 114.88616180419922
      },
      {
        "RMSE": 1.169575788099637,
        "MAE": 0.7353870868682861,
        "R2": 0.8709625005722046,
        "MAPE": 2288525.5,
        "sMAPE": 122.51110076904297
      },
      {
        "RMSE": 1.186629227054774,
        "MAE": 0.7541425824165344,
        "R2": 0.8671551942825317,
        "MAPE": 2508237.0,
        "sMAPE": 124.64205932617188
      },
      {
        "RMSE": 1.2020007739262937,
        "MAE": 0.75340735912323,
        "R2": 0.8636777400970459,
        "MAPE": 2424867.25,
        "sMAPE": 123.64175415039062
      },
      {
        "RMSE": 1.224500587413393,
        "MAE": 0.7769824862480164,
        "R2": 0.8585048317909241,
        "MAPE": 2714646.0,
        "sMAPE": 121.88604736328125
      },
      {
        "RMSE": 1.2587077112301253,
        "MAE": 0.8301438093185425,
        "R2": 0.8504727482795715,
        "MAPE": 2760190.5,
        "sMAPE": 123.78980255126953
      }
    ]
  },
  "LSTM": {
    "overall": {
      "RMSE": 1.0949270182287003,
      "MAE": 0.6477745771408081,
      "R2": 0.8870144486427307,
      "MAPE": 2220817.5,
      "sMAPE": 108.5388412475586
    },
    "best_epoch": 6,
    "best_val_loss": 0.1560457011736985,
    "train_time_min": 10.2,
    "stepwise": [
      {
        "RMSE": 1.047182180401966,
        "MAE": 0.6258074641227722,
        "R2": 0.8968623876571655,
        "MAPE": 2239572.75,
        "sMAPE": 117.62870788574219
      },
      {
        "RMSE": 1.0448361940996351,
        "MAE": 0.6165584325790405,
        "R2": 0.897296130657196,
        "MAPE": 2201264.5,
        "sMAPE": 115.24652099609375
      },
      {
        "RMSE": 1.0429993814263563,
        "MAE": 0.6130951642990112,
        "R2": 0.8976182341575623,
        "MAPE": 2215819.0,
        "sMAPE": 112.77715301513672
      },
      {
        "RMSE": 1.0502067612117438,
        "MAE": 0.6185460090637207,
        "R2": 0.8961652517318726,
        "MAPE": 2259025.25,
        "sMAPE": 107.65644073486328
      },
      {
        "RMSE": 1.0549413869946527,
        "MAE": 0.6165496706962585,
        "R2": 0.8951945900917053,
        "MAPE": 2236730.0,
        "sMAPE": 97.93702697753906
      },
      {
        "RMSE": 1.060777389737358,
        "MAE": 0.6195807456970215,
        "R2": 0.8939998745918274,
        "MAPE": 2186905.0,
        "sMAPE": 102.57644653320312
      },
      {
        "RMSE": 1.0736473644617386,
        "MAE": 0.6265168786048889,
        "R2": 0.8913854360580444,
        "MAPE": 2197570.75,
        "sMAPE": 95.38055419921875
      },
      {
        "RMSE": 1.0807634217988298,
        "MAE": 0.6271935701370239,
        "R2": 0.8899071216583252,
        "MAPE": 2118583.5,
        "sMAPE": 98.60099029541016
      },
      {
        "RMSE": 1.0940801939504607,
        "MAE": 0.6347529888153076,
        "R2": 0.8871532082557678,
        "MAPE": 2074658.25,
        "sMAPE": 96.4301986694336
      },
      {
        "RMSE": 1.099881397702564,
        "MAE": 0.6401275396347046,
        "R2": 0.8859259486198425,
        "MAPE": 2080717.375,
        "sMAPE": 101.58724975585938
      },
      {
        "RMSE": 1.1086572823791574,
        "MAE": 0.6487805843353271,
        "R2": 0.8840745687484741,
        "MAPE": 2102391.5,
        "sMAPE": 107.27980041503906
      },
      {
        "RMSE": 1.1225978318467196,
        "MAE": 0.6650425791740417,
        "R2": 0.8811203241348267,
        "MAPE": 2179851.0,
        "sMAPE": 111.47339630126953
      },
      {
        "RMSE": 1.127244987576479,
        "MAE": 0.6674653887748718,
        "R2": 0.8801187872886658,
        "MAPE": 2078689.25,
        "sMAPE": 114.76094818115234
      },
      {
        "RMSE": 1.1500018099065719,
        "MAE": 0.6925093531608582,
        "R2": 0.8752173185348511,
        "MAPE": 2316515.5,
        "sMAPE": 116.59419250488281
      },
      {
        "RMSE": 1.1595574577278251,
        "MAE": 0.7063884735107422,
        "R2": 0.8731156587600708,
        "MAPE": 2428001.5,
        "sMAPE": 119.25641632080078
      },
      {
        "RMSE": 1.1874400173899256,
        "MAE": 0.7454794645309448,
        "R2": 0.8669257760047913,
        "MAPE": 2616780.5,
        "sMAPE": 121.43535614013672
      }
    ]
  }
}
OLD_SCENARIO = {
  "distribution": {
    "晴天 Sunny": 3278,
    "多云 Cloudy": 3375,
    "阴雨 Rainy": 3277
  },
  "results": {
    "晴天 Sunny": {
      "RMSE": 0.7989794301045707,
      "MAE": 0.4382440745830536,
      "R2": 0.921678900718689,
      "MAPE": 258.0412902832031,
      "sMAPE": 99.63206481933594
    },
    "多云 Cloudy": {
      "RMSE": 0.7931613782110681,
      "MAE": 0.4407319128513336,
      "R2": 0.9439374804496765,
      "MAPE": 3914885.25,
      "sMAPE": 90.48068237304688
    },
    "阴雨 Rainy": {
      "RMSE": 0.8340452292616949,
      "MAE": 0.49945980310440063,
      "R2": 0.9424852728843689,
      "MAPE": 365613.21875,
      "sMAPE": 78.00701141357422
    }
  }
}

# %% [markdown]
# ## 6. 分场景评估: 窗口日间辐照方差 + 33/67 分位数分档
#
# 口径与本地 scripts/evaluate_scenarios.py **完全一致** (原样移植):
# 对每个测试窗口 i, 取 irradiance_obs 切片 [i : i+lookback(96)],
# 白天点 (irradiance_obs > 10) 不足 5 个则该窗口方差记 0, 否则 np.var;
# 再对所有非零方差取 33/67 百分位分三档 (0 晴 / 1 多云 / 2 阴雨)。
# 用超短期 CNN-BiLSTM 最佳模型在测试集预测, power 反标准化后分场景统计。

# %%
# ===================== 6. 分场景评估 =====================
SCENARIO_NAMES = {0: '晴天 Sunny', 1: '多云 Cloudy', 2: '阴雨 Rainy'}

def classify_weather_by_irradiance_variance(irradiance_seq, day_starts, lookback=96):
    """按日间辐照方差分三类: 晴天 / 多云 / 阴雨
    (原样移植自 scripts/evaluate_scenarios.py, 未做任何改动)

    Args:
        irradiance_seq: 测试段按时间排列的 irradiance_obs 序列
        day_starts: 每个测试窗口起始位置 (=窗口序号 0..n-1)
    Returns:
        scenario_labels: array of ints, 0=晴天, 1=多云, 2=阴雨
    """
    n_windows = len(day_starts)
    window_var = np.zeros(n_windows)

    for i, start in enumerate(day_starts):
        end = min(start + lookback, len(irradiance_seq))
        window_slice = irradiance_seq[start:end]
        day_mask = window_slice > 10
        if day_mask.sum() < 5:
            window_var[i] = 0
        else:
            window_var[i] = np.var(window_slice[day_mask])

    if np.all(window_var == 0):
        return np.zeros(n_windows, dtype=int)

    q33 = np.percentile(window_var[window_var > 0], 33)
    q67 = np.percentile(window_var[window_var > 0], 67)

    labels = np.zeros(n_windows, dtype=int)
    labels[window_var > q33] = 1   # 多云
    labels[window_var > q67] = 2   # 阴雨

    return labels

def run_scenario_eval(best_model, route, log):
    irradiance_seq = route['test_raw']['irradiance_obs'].values
    labels = classify_weather_by_irradiance_variance(
        irradiance_seq, np.arange(len(route['X_test'])), lookback=LOOKBACK)
    counts = np.bincount(labels, minlength=3)
    log(f'  Scenario distribution (windows={len(labels)}):')
    for i in range(3):
        log(f'    {SCENARIO_NAMES[i]}: {int(counts[i])} '
            f'({100*counts[i]/len(labels):.1f}%)')

    best_model.eval()
    with torch.no_grad():
        y_pred = best_model(torch.FloatTensor(route['X_test']).to(DEVICE)).cpu().numpy()
    y_true = route['y_test']
    sc = route['power_scaler']
    y_true_o = sc.inverse_transform(y_true)
    y_pred_o = sc.inverse_transform(y_pred)

    out = {'distribution': {SCENARIO_NAMES[i]: int(counts[i]) for i in range(3)},
           'results': {}}
    for sid in range(3):
        mask = labels == sid
        if mask.sum() == 0:
            continue
        m = compute_all_metrics(y_true_o[mask], y_pred_o[mask])
        out['results'][SCENARIO_NAMES[sid]] = {k: float(v) for k, v in m.items()}
        log(f'    [{SCENARIO_NAMES[sid]}] n={int(mask.sum())} '
            f'RMSE={m["RMSE"]:.4f} MAE={m["MAE"]:.4f} R2={m["R2"]:.4f}')
    return out

# %% [markdown]
# ## 7. 主流程: 训练 5 模型 x 2 路线 → 保存结果 → 新旧对比

# %%
# ===================== 7. 主流程 =====================
def train_route(tag, label, route_data, horizon, epochs, log):
    log(f'\n{"="*70}\nROUTE: {label}  (horizon={horizon})\n{"="*70}')
    log(f'  data: train={route_data["X_train"].shape} '
        f'val={route_data["X_val"].shape} test={route_data["X_test"].shape} '
        f'input={route_data["X_train"].shape[2]}')
    results = {}
    best_model_for_scenario = None
    for name in MODELS:
        log(f'\n  [{name}] training (up to {epochs} epochs)...')
        t0 = time.time()
        model = build_model(name, input_size=route_data['X_train'].shape[2],
                            horizon=horizon)
        trainer = Trainer(model, device=DEVICE, save_dir=OUT_DIR, random_seed=SEED)
        trainer.train(route_data['X_train'], route_data['y_train'],
                      route_data['X_val'], route_data['y_val'],
                      batch_size=BATCH, epochs=epochs, lr=LR,
                      weight_decay=WEIGHT_DECAY, patience=PATIENCE,
                      step_verbose=5)
        dt = time.time() - t0
        evals, _, _ = trainer.evaluate(route_data['X_test'], route_data['y_test'],
                                      scaler=route_data['power_scaler'])
        o = evals['overall']
        log(f'    [{name}] {dt/60:.1f}min | best_epoch={trainer.best_epoch} | '
            f'RMSE={o["RMSE"]:.4f} MAE={o["MAE"]:.4f} R2={o["R2"]:.4f} '
            f'MAPE={o["MAPE"]:.2f}%')
        pt_path = os.path.join(OUT_DIR, f'station1_{name}_{tag}.pt')
        trainer.save(pt_path)
        log(f'    saved: {pt_path}')
        results[name] = {
            'overall': {k: float(v) for k, v in o.items()},
            'best_epoch': int(trainer.best_epoch),
            'best_val_loss': float(trainer.best_val_loss),
            'train_time_min': round(dt / 60, 1),
        }
        if 'stepwise' in evals:
            results[name]['stepwise'] = [
                {k: float(v) for k, v in sm.items()} for sm in evals['stepwise']]
        if name == 'CNN-BiLSTM' and tag == 'ultra_short':
            best_model_for_scenario = trainer.model
    return results, best_model_for_scenario


def main():
    t_start = time.time()
    log('=' * 70)
    log('MDPI Kaggle GPU training start')
    log(f'  device={DEVICE} seed={SEED} batch={BATCH} lr={LR} '
        f'patience={PATIENCE} wd={WEIGHT_DECAY}')
    log(f'  ultra: h={HORIZON_ULTRA} feat={len(FEATURE_COLS_ULTRA)} '
        f'epochs={EPOCHS_ULTRA}')
    log(f'  short: h={HORIZON_SHORT} feat={len(FEATURE_COLS_SHORT)} '
        f'epochs={EPOCHS_SHORT}')

    # 1) 加载与预处理
    df = load_clean(DATA_PATH)
    log(f'\n  raw data: {df.shape}, {df["time"].iloc[0]} ~ {df["time"].iloc[-1]}')

    ultra = build_route(df, FEATURE_COLS_ULTRA, HORIZON_ULTRA)
    short = build_route(df, FEATURE_COLS_SHORT, HORIZON_SHORT)

    # 2) 训练两条路线
    ultra_res, cnn_bilstm_ultra = train_route(
        'ultra_short', '超短期 (1h, 含实测辐照度, 6特征)',
        ultra, HORIZON_ULTRA, EPOCHS_ULTRA, log)
    short_res, _ = train_route(
        'short_term', '短期 (4h, 仅预报量, 5特征)',
        short, HORIZON_SHORT, EPOCHS_SHORT, log)

    # 3) 保存结果 JSON
    with open(os.path.join(OUT_DIR, 'station1_ultra_short_results.json'),
              'w', encoding='utf-8') as f:
        json.dump(ultra_res, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUT_DIR, 'station1_short_term_results.json'),
              'w', encoding='utf-8') as f:
        json.dump(short_res, f, indent=2, ensure_ascii=False)
    log('\n  saved: station1_ultra_short_results.json / station1_short_term_results.json')

    # 4) 分场景评估 (超短期 CNN-BiLSTM)
    log('\n' + '=' * 70)
    log('SCENARIO EVALUATION (ultra_short CNN-BiLSTM, 窗口日间辐照方差+33/67分位数)')
    log('=' * 70)
    scenario_out = run_scenario_eval(cnn_bilstm_ultra, ultra, log)
    with open(os.path.join(OUT_DIR, 'scenario_results.json'),
              'w', encoding='utf-8') as f:
        json.dump(scenario_out, f, indent=2, ensure_ascii=False)
    log('  saved: scenario_results.json')

    # 5) 新旧对比
    log('\n' + '=' * 70)
    log('NEW vs OLD BASELINE (MDPI new vs 本地旧基线)')
    log('=' * 70)
    rows = []
    for tag, new_res, old_res in [
            ('ultra_short', ultra_res, OLD_ULTRA),
            ('short_term', short_res, OLD_SHORT)]:
        log(f'\n  [{tag}]')
        log(f'  {"Model":<15s} {"oldRMSE":>9s} {"newRMSE":>9s} '
            f'{"oldR2":>8s} {"newR2":>8s}')
        for name in MODELS:
            if name not in new_res:
                continue
            n_o = new_res[name]['overall']
            old = old_res.get(name, {}).get('overall', {})
            o_rmse = old.get('RMSE', float('nan'))
            o_r2 = old.get('R2', float('nan'))
            log(f'  {name:<15s} {o_rmse:>9.4f} {n_o["RMSE"]:>9.4f} '
                f'{o_r2:>8.4f} {n_o["R2"]:>8.4f}')
            rows.append({
                'route': tag, 'model': name,
                'old_RMSE': o_rmse, 'new_RMSE': n_o['RMSE'],
                'old_MAE': old.get('MAE', float('nan')), 'new_MAE': n_o['MAE'],
                'old_R2': o_r2, 'new_R2': n_o['R2'],
            })

    # 旧场景对比
    log(f'\n  [scenario] old distribution={OLD_SCENARIO.get("distribution")}')
    log(f'  [scenario] new distribution={scenario_out["distribution"]}')
    for sc_name in ['晴天 Sunny', '多云 Cloudy', '阴雨 Rainy']:
        old_m = OLD_SCENARIO.get('results', {}).get(sc_name, {})
        new_m = scenario_out['results'].get(sc_name, {})
        log(f'    {sc_name}: oldRMSE={old_m.get("RMSE", float("nan")):.4f} '
            f'newRMSE={new_m.get("RMSE", float("nan")):.4f} '
            f'oldR2={old_m.get("R2", float("nan")):.4f} '
            f'newR2={new_m.get("R2", float("nan")):.4f}')

    # 6) summary csv
    import csv
    csv_path = os.path.join(OUT_DIR, 'summary_mdpi_vs_old.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log(f'\n  saved: {csv_path}')

    # 7) download manifest
    manifest = []
    for name in MODELS:
        manifest.append(
            f'station1_{name}_ultra_short.pt -> '
            f'models\\saved\\station1_{name}_ultra_short.pt')
        manifest.append(
            f'station1_{name}_short_term.pt -> '
            f'models\\saved\\station1_{name}_short_term.pt')
    manifest.append('station1_ultra_short_results.json -> '
                    'outputs\\results\\station1_ultra_short_results.json')
    manifest.append('station1_short_term_results.json -> '
                    'outputs\\results\\station1_short_term_results.json')
    manifest.append('scenario_results.json -> '
                    'outputs\\results\\scenario_results.json')
    manifest.append('summary_mdpi_vs_old.csv -> '
                    'outputs\\results\\summary_mdpi_vs_old.csv')
    manifest.append('training.log -> '
                    'outputs\\logs\\training_mdpi.log')
    with open(os.path.join(OUT_DIR, 'download_manifest.txt'),
              'w', encoding='utf-8') as f:
        f.write('# Kaggle /kaggle/working 输出文件 -> 本地 . 目标路径\n')
        f.write('\n'.join(manifest) + '\n')

    total_min = (time.time() - t_start) / 60
    log(f'\nALL DONE. total time = {total_min:.1f} min.')
    log_f_close()
    print('\n[OK] 全部完成, 请到 /kaggle/working 下载所有输出文件。')


def log_f_close():
    try:
        _log_f.close()
    except Exception:
        pass


if __name__ == '__main__':
    main()
