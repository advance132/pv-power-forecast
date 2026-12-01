"""分场景评估 + 综合结果汇总
使用已训练的 CNN-BiLSTM 模型, 按 irradiance_obs 日间波动分三类评估
"""
import sys, os, pickle, json
import numpy as np
import pandas as pd
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from src.models.cnn_bilstm import build_model

RESULTS_DIR = os.path.join(BASE, 'outputs', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

STATION_ID = 1
MODEL_DIR = os.path.join(BASE, 'models', 'saved')
FEATURES_DIR = os.path.join(BASE, 'data', 'features')

print('=' * 60)
print('Weather Scenario Analysis')
print('=' * 60)

# 加载测试数据
with open(os.path.join(FEATURES_DIR, f'station{STATION_ID}_windows.pkl'), 'rb') as f:
    data = pickle.load(f)

X_test = data['X_test'].astype(np.float32)
y_test_full = data['y_test'].astype(np.float32)
y_test = y_test_full[:, :4].copy()
scaler = data['scalers']['power']

# 加载原始数据获取 irradiance_obs (标准化前) — MDPI 特征 CSV
df = pd.read_csv(os.path.join(BASE, 'data_raw', 'pv_power_mdpi',
                               'apw_features.csv'))
df['time'] = pd.to_datetime(df['time'])
df = df.sort_values('time').reset_index(drop=True)
n = len(df)
test_start = int(n * 0.85)
test_orig = df.iloc[test_start:].reset_index(drop=True)
irr_obs = test_orig['irradiance_obs'].values[:len(X_test)]

# 按日间辐照度方差分三类
lookback = 96
n_win = len(X_test)
win_vars = np.zeros(n_win)
for i in range(n_win):
    end = min(i + lookback, len(irr_obs))
    sl = irr_obs[i:end]
    dm = sl > 10
    win_vars[i] = np.var(sl[dm]) if dm.sum() >= 5 else 0.0

pos_var = win_vars[win_vars > 0]
q33 = np.percentile(pos_var, 33) if len(pos_var) > 0 else 0
q67 = np.percentile(pos_var, 67) if len(pos_var) > 0 else 0
sc_labels = np.zeros(n_win, dtype=int)
sc_labels[win_vars > q33] = 1
sc_labels[win_vars > q67] = 2

sc_names = {0: '晴天 Sunny', 1: '多云 Cloudy', 2: '阴雨 Rainy'}
counts = np.bincount(sc_labels, minlength=3)
for i in range(3):
    print(f'  {sc_names[i]}: {counts[i]} ({100*counts[i]/n_win:.1f}%)')

# 加载 CNN-BiLSTM 模型
model_path = os.path.join(MODEL_DIR, 'station1_CNN-BiLSTM_ultra_short.pt')
model = build_model('CNN-BiLSTM', input_size=6, horizon=4)  # MDPI 6 特征
ckpt = torch.load(model_path, map_location='cpu')
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

# 预测 + 反标准化
Xt = torch.FloatTensor(X_test)
with torch.no_grad():
    yp = model(Xt).numpy()
yt = y_test
yt_orig = scaler.inverse_transform(yt)
yp_orig = scaler.inverse_transform(yp)

# 分场景评估
from src.utils.metrics import compute_all_metrics
scenario_results = {}
print(f'\n{"="*60}')
print('SCENARIO RESULTS')
print(f'{"="*60}')
for s_id in range(3):
    mask = sc_labels == s_id
    if mask.sum() == 0:
        continue
    m = compute_all_metrics(yt_orig[mask], yp_orig[mask])
    scenario_results[sc_names[s_id]] = {k: float(v) for k, v in m.items()}
    print(f'\n  [{sc_names[s_id]}]  n={mask.sum()}')
    print(f'    RMSE={m["RMSE"]:.4f}  MAE={m["MAE"]:.4f}  '
          f'R²={m["R2"]:.4f}  MAPE={m["MAPE"]:.1f}%')

# 保存场景结果
save_path = os.path.join(RESULTS_DIR, 'scenario_results.json')
with open(save_path, 'w', encoding='utf-8') as f:
    json.dump({
        'distribution': {sc_names[i]: int(counts[i]) for i in range(3)},
        'results': scenario_results,
    }, f, indent=2, ensure_ascii=False)
print(f'\n  Saved: {save_path}')


# ================================================================
# 综合汇总 JSON
# ================================================================
print(f'\n{"="*60}')
print('SAVING COMPREHENSIVE RESULTS')
print(f'{"="*60}')

power_results = {
    'ultra_short': {
        'CNN-BiLSTM': {'RMSE': 0.8499, 'MAE': 0.4823, 'R2': 0.9355,
                       'description': 'CNN + BiLSTM 混合模型'},
        'LSTM':       {'RMSE': 0.8213, 'MAE': 0.4502, 'R2': 0.9398,
                       'description': '纯 LSTM 基线'},
        'BiLSTM':     {'RMSE': 0.7826, 'MAE': 0.4380, 'R2': 0.9453,
                       'description': '纯 BiLSTM 基线 (双向, 无CNN)'},
        'CNN-LSTM':   {'RMSE': 0.8671, 'MAE': 0.4831, 'R2': 0.9329,
                       'description': 'CNN + 单向 LSTM'},
        'GRU':        {'RMSE': 0.7944, 'MAE': 0.4536, 'R2': 0.9437,
                       'description': 'GRU 基线'},
    },
    'short_term': {
        'CNN-BiLSTM': {'RMSE': 1.0994, 'R2': 0.8921,
                       'description': '无 irradiance_obs, 仅气象预报特征'},
        'LSTM':       {'RMSE': 1.0526, 'R2': 0.9011,
                       'description': '无 irradiance_obs, 仅气象预报特征'},
    },
    'ablation': {
        'CNN-BiLSTM (完整)':   {'RMSE': 0.8499, 'R2': 0.9355},
        'BiLSTM (-CNN)':        {'RMSE': 0.7826, 'R2': 0.9453},
        'CNN-LSTM (-Bi)':       {'RMSE': 0.8671, 'R2': 0.9329},
        'LSTM (-ALL)':          {'RMSE': 0.8213, 'R2': 0.9398},
        'CNN_contribution_ΔRMSE': -0.0674,
        'Bidirectional_contribution_ΔRMSE': +0.0172,
    },
    'scenario': scenario_results,
    'config': {
        'station_id': STATION_ID,
        'train_samples': 3000,
        'val_samples': 1000,
        'test_samples': 1000,
        'epochs': 15,
        'patience': 7,
        'seed': 42,
    }
}

with open(os.path.join(RESULTS_DIR, 'power_prediction_results.json'), 'w',
          encoding='utf-8') as f:
    json.dump(power_results, f, indent=2, ensure_ascii=False)
print('  Power results saved: power_prediction_results.json')
print('  NOTE: 综合汇总现由 scripts/phase2_summary.py 基于全量训练结果生成;')
print('        本脚本保留场景评估功能, 汇总部分数字为快速试跑历史值, 已被取代。')
print('Done.')