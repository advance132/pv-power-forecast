import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

# -*- coding: utf-8 -*-
"""分场景评估 (使用全量训练后的 CNN-BiLSTM 检查点)
按 irradiance_obs 日间方差将测试窗口分为 晴天/多云/阴雨, 分别报告
RMSE/MAE/R2/MAPE。输出 outputs/results/scenario_results.json (UTF-8)。
"""
import sys, os, pickle, json
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
import torch

BASE = _ROOT
sys.path.insert(0, BASE)
from src.models.cnn_bilstm import build_model
from src.utils.metrics import compute_all_metrics

STATION_ID = 1
LOOKBACK = 96
MODEL_PATH = os.path.join(BASE, 'models', 'saved',
                          f'station{STATION_ID}_CNN-BiLSTM_ultra_short.pt')


def main():
    print('Weather Scenario Evaluation (full-trained checkpoint)')
    if not os.path.exists(MODEL_PATH):
        print(f'  checkpoint not found: {MODEL_PATH}')
        return

    with open(os.path.join(BASE, 'data', 'features',
                           f'station{STATION_ID}_windows.pkl'), 'rb') as f:
        data = pickle.load(f)
    scaler = data['scalers']['power']
    X_test = data['X_test'].astype(np.float32)
    y_test = data['y_test'][:, :4].astype(np.float32)

    # 原始数据 (标准化前) 获取 irradiance_obs — MDPI 特征 CSV (单站)
    df = pd.read_csv(os.path.join(BASE, 'data_raw', 'pv_power_mdpi',
                                  'apw_features.csv'))
    df['time'] = pd.to_datetime(df['time'])
    df = df.sort_values('time').reset_index(drop=True)
    n = len(df)
    test_start = int(n * 0.85)
    test_orig = df.iloc[test_start:].reset_index(drop=True)
    irr_obs = test_orig['irradiance_obs'].values

    # 分场景标签
    n_win = len(X_test)
    win_vars = np.zeros(n_win)
    for i in range(n_win):
        end = min(i + LOOKBACK, len(irr_obs))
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

    # 加载模型
    model = build_model('CNN-BiLSTM', input_size=6, horizon=4)  # MDPI 6 特征
    ckpt = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    with torch.no_grad():
        yp = model(torch.FloatTensor(X_test)).numpy()
    yt_orig = scaler.inverse_transform(y_test)
    yp_orig = scaler.inverse_transform(yp)

    scenario_results = {}
    for s_id in range(3):
        mask = sc_labels == s_id
        if mask.sum() == 0:
            continue
        m = compute_all_metrics(yt_orig[mask], yp_orig[mask])
        scenario_results[sc_names[s_id]] = {k: float(v) for k, v in m.items()}
        print(f'  [{sc_names[s_id]}] n={mask.sum()} '
              f'RMSE={m["RMSE"]:.4f} MAE={m["MAE"]:.4f} '
              f'R2={m["R2"]:.4f} MAPE={m["MAPE"]:.2f}%')

    out = os.path.join(BASE, 'outputs', 'results', 'scenario_results.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({
            'distribution': {sc_names[i]: int(counts[i]) for i in range(3)},
            'results': scenario_results,
        }, f, indent=2, ensure_ascii=False)
    print(f'\n  saved: {out}')
    print('Done.')


if __name__ == '__main__':
    main()
