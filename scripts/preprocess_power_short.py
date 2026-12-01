import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

# -*- coding: utf-8 -*-
"""短期预测路线预处理: 为 Station1 重建 horizon=16 (4h) 的滑动窗口 (MDPI 数据集版)

短期路线特征: 仅用预报量 (irradiance_fcst, wind_speed, temperature, humidity, wind_dir),
共 5 列, 不使用 irradiance_obs (未来实测不可得)。
旧 7 特征版为 6 列 (含 pressure); MDPI 无 pressure, 降为 5 列。

切分方式与超短期一致 (按时间顺序 70/15/15), 保证两条路线可比。
数据源: data_raw/pv_power_mdpi/apw_features.csv (单站全量)。
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
import numpy as np
import os
import pickle
from sklearn.preprocessing import StandardScaler

BASE_DIR = _ROOT
DATA_RAW = os.path.join(BASE_DIR, 'data_raw', 'pv_power_mdpi')
DATA_FEATURES = os.path.join(BASE_DIR, 'data', 'features')

STATION_ID = 1
LOOKBACK = 96      # 24h
HORIZON = 16       # 4h (16 x 15min)
# 5 列: 无 irradiance_obs, 无 pressure
FEATURE_COLS = ['irradiance_fcst', 'wind_speed', 'temperature',
                'humidity', 'wind_dir']
TARGET_COL = 'power'


def load_and_clean(station_id):
    csv_path = os.path.join(DATA_RAW, 'apw_features.csv')
    train = pd.read_csv(csv_path)
    train['time'] = pd.to_datetime(train['time'])
    train = train.sort_values('time').reset_index(drop=True)
    # 夜间哨兵值 -1 -> 0 (MDPI 数据无 -1, 保留防御)
    n = (train['irradiance_fcst'] == -1.0).sum()
    train.loc[train['irradiance_fcst'] == -1.0, 'irradiance_fcst'] = 0.0
    print(f'  night sentinel replaced: {n}')
    # 缺失值兜底
    if train[FEATURE_COLS + [TARGET_COL]].isnull().sum().sum() > 0:
        train[FEATURE_COLS + [TARGET_COL]] = (
            train[FEATURE_COLS + [TARGET_COL]].ffill().bfill())
    return train


def make_windows(data, feature_cols, target_col, lookback, horizon):
    features = data[feature_cols].values
    targets = data[target_col].values
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(features[i:i + lookback])
        y.append(targets[i + lookback:i + lookback + horizon])
    return np.array(X), np.array(y)


def main():
    print('Short-term windows (horizon=16, 5 features) for Station 1 (MDPI)')
    df = load_and_clean(STATION_ID)
    print(f'  rows: {len(df)}, range: {df["time"].iloc[0]} ~ {df["time"].iloc[-1]}')

    # 标准化器: 仅训练部分 (70%)
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    train_part = df.iloc[:train_end]
    scalers = {}
    for col in FEATURE_COLS + [TARGET_COL]:
        sc = StandardScaler()
        sc.fit(train_part[[col]].values)
        scalers[col] = sc
    for col, sc in scalers.items():
        df[col] = sc.transform(df[[col]].values).ravel()

    train_set, val_set, test_set = df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]

    X_train, y_train = make_windows(train_set, FEATURE_COLS, TARGET_COL, LOOKBACK, HORIZON)
    X_val, y_val = make_windows(val_set, FEATURE_COLS, TARGET_COL, LOOKBACK, HORIZON)
    X_test, y_test = make_windows(test_set, FEATURE_COLS, TARGET_COL, LOOKBACK, HORIZON)

    print(f'  X_train {X_train.shape}  y_train {y_train.shape}')
    print(f'  X_val   {X_val.shape}  y_val   {y_val.shape}')
    print(f'  X_test  {X_test.shape}  y_test  {y_test.shape}')
    assert X_train.shape[2] == len(FEATURE_COLS) == 5, \
        f'X_train.shape[2]={X_train.shape[2]} != 5'

    result = {
        'station_id': STATION_ID,
        'horizon': HORIZON,
        'feature_cols': FEATURE_COLS,
        'scalers': scalers,
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val, 'y_val': y_val,
        'X_test': X_test, 'y_test': y_test,
        'train_time': (train_set['time'].iloc[0], train_set['time'].iloc[-1]),
        'val_time': (val_set['time'].iloc[0], val_set['time'].iloc[-1]),
        'test_time': (test_set['time'].iloc[0], test_set['time'].iloc[-1]),
    }
    out = os.path.join(DATA_FEATURES, f'station{STATION_ID}_windows_short.pkl')
    with open(out, 'wb') as f:
        pickle.dump(result, f)
    print(f'  saved: {out}')
    print('Done.')


if __name__ == '__main__':
    main()
