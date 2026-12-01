"""分场景评估: 按天气场景分箱评估预测效果
利用 irradiance_obs 的日间方差将数据分为:
- 晴天 (低波动)
- 多云 (中波动)
- 阴雨 (高波动)
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import pickle
import json
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.models.cnn_bilstm import build_model
from src.utils.metrics import compute_all_metrics

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_DIR = os.path.join(BASE_DIR, 'data', 'features')
MODELS_DIR = os.path.join(BASE_DIR, 'models', 'saved')
RESULTS_DIR = os.path.join(BASE_DIR, 'outputs', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

STATION_ID = 1
DEVICE = 'cpu'


def classify_weather_by_irradiance_variance(irradiance_seq, day_starts):
    """按日间辐照度方差分三类: 晴天 / 多云 / 阴雨

    Args:
        irradiance_seq: 整个测试集按时间排列的 irradiance_obs 序列
        day_starts: 每个滑动窗口起始位置对应的 irradiance 值所在索引
    Returns:
        scenario_labels: array of ints, 0=晴天, 1=多云, 2=阴雨
    """
    # 先计算每个窗口的日间辐照度方差
    n_windows = len(day_starts)
    window_var = np.zeros(n_windows)

    lookback = 96
    for i, start in enumerate(day_starts):
        # 取该窗口的白天部分 (简化: 后 48 个点, 对应 6:00-18:00)
        end = min(start + lookback, len(irradiance_seq))
        window_slice = irradiance_seq[start:end]
        # 只看辐照度 > 0 的点 (白天)
        day_mask = window_slice > 10
        if day_mask.sum() < 5:
            window_var[i] = 0
        else:
            window_var[i] = np.var(window_slice[day_mask])

    # 按分位数分三档
    if np.all(window_var == 0):
        return np.zeros(n_windows, dtype=int)

    q33 = np.percentile(window_var[window_var > 0], 33)
    q67 = np.percentile(window_var[window_var > 0], 67)

    labels = np.zeros(n_windows, dtype=int)
    labels[window_var > q33] = 1   # 多云
    labels[window_var > q67] = 2   # 阴雨

    return labels


def main():
    print('=' * 60)
    print('Phase 2: Weather Scenario Analysis')
    print('=' * 60)

    # 加载数据
    data_path = os.path.join(FEATURES_DIR, f'station{STATION_ID}_windows.pkl')
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    scaler = data['scalers']['power']

    # 需要原始的 irradiance_obs (在标准化前的数据)
    # 重新加载 MDPI 特征 CSV 以获取标准化前的 irradiance_obs
    import pandas as pd
    orig_path = os.path.join(BASE_DIR, 'data_raw', 'pv_power_mdpi',
                             'apw_features.csv')
    df_orig = pd.read_csv(orig_path)
    df_orig['time'] = pd.to_datetime(df_orig['time'])
    df_orig = df_orig.sort_values('time').reset_index(drop=True)

    n_total = len(df_orig)
    train_end = int(n_total * 0.7)
    val_end = int(n_total * 0.85)

    # 测试集对应的原始数据
    test_orig = df_orig.iloc[val_end:].reset_index(drop=True)
    irr_obs_raw = test_orig['irradiance_obs'].values

    # 加载模型 (正式重训后产物, 存于 models/saved 根目录)
    model_path = os.path.join(MODELS_DIR, 'station1_CNN-BiLSTM_ultra_short.pt')
    if not os.path.exists(model_path):
        print(f'  Model not found: {model_path}')
        print('  Run phase2_full_run.py (Kaggle) first.')
        return

    model = build_model('CNN-BiLSTM', input_size=6, horizon=4)  # MDPI 6 特征
    ckpt = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    X_test = data['X_test'].astype(np.float32)
    y_test = data['y_test'][:, :4].astype(np.float32)

    # 为每个测试窗口分配天气标签
    # 窗口 i 对应原始数据索引 val_end + i 开始的时间段
    scenario_labels = classify_weather_by_irradiance_variance(
        irr_obs_raw, np.arange(len(X_test)))

    scenario_names = {0: '晴天 (Sunny)', 1: '多云 (Cloudy)', 2: '阴雨 (Rainy)'}
    counts = np.bincount(scenario_labels, minlength=3)
    print(f'\n  Scenario distribution:')
    for i in range(3):
        print(f'    {scenario_names[i]}: {counts[i]} windows '
              f'({100*counts[i]/len(scenario_labels):.1f}%)')

    # 分场景预测
    Xt = torch.FloatTensor(X_test)
    with torch.no_grad():
        y_pred = model(Xt).numpy()
    y_true = y_test

    # 反标准化
    y_true_orig = scaler.inverse_transform(y_true)
    y_pred_orig = scaler.inverse_transform(y_pred)

    scenario_results = {}
    print(f'\n{"="*60}')
    print('SCENARIO RESULTS')
    print(f'{"="*60}')

    for scenario_id in range(3):
        mask = scenario_labels == scenario_id
        if mask.sum() == 0:
            continue
        m = compute_all_metrics(y_true_orig[mask], y_pred_orig[mask])
        scenario_results[scenario_names[scenario_id]] = m
        print(f'\n  [{scenario_names[scenario_id]}]  n={mask.sum()}')
        print(f'    RMSE: {m["RMSE"]:.4f}  MAE: {m["MAE"]:.4f}  '
              f'R²: {m["R2"]:.4f}  MAPE: {m["MAPE"]:.1f}%')

    # 保存
    save_path = os.path.join(RESULTS_DIR, 'scenario_results.json')
    serializable = {k: {kk: float(vv) for kk, vv in v.items()}
                    for k, v in scenario_results.items()}
    serializable['distribution'] = {scenario_names[i]: int(counts[i])
                                     for i in range(3)}
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f'\n  Results saved: {save_path}')
    print('Done.')


if __name__ == '__main__':
    main()