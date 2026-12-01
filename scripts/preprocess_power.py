"""PV Power 数据预处理脚本 (MDPI 数据集版)
数据源: data_raw/pv_power_mdpi/apw_features.csv
        (土耳其 Çanakkale 1MW 电站, 15min, 2022-08-01 ~ 2024-08-03, 单站 station_id=1)

相对旧 4 站国能日新数据的变化:
- 单站全量序列 (不再分 pv_train_stationN.csv / pv_test_stationN.csv)
- 特征由 7 个降为 6 个: MDPI 无气压(pressure)列, 删除 pressure
  NORM_COLS = irradiance_fcst, wind_speed, temperature, humidity
  RAW_COLS  = wind_dir, irradiance_obs

完成:
1. 时间解析与排序
2. 夜间哨兵值 (-1) 替换为 0 (MDPI 夜间辐照=0, 无 -1, 保留逻辑防御)
3. 缺失兜底 (ffill/bfill)
4. 仅在训练段 (前 70%) 上拟合逐列 StandardScaler
5. 训练/验证/测试按时间顺序 70/15/15 切分
6. lookback=96 / horizon=4 滑动窗口构造
7. 输出 data/features/station1_windows.pkl 与 scaler_meta_station1.json
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
import numpy as np
import os
import json
import pickle
from sklearn.preprocessing import StandardScaler
from typing import Dict, Tuple, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(BASE_DIR, 'data_raw', 'pv_power_mdpi')
DATA_PROCESSED = os.path.join(BASE_DIR, 'data', 'processed')
DATA_FEATURES = os.path.join(BASE_DIR, 'data', 'features')
os.makedirs(DATA_PROCESSED, exist_ok=True)
os.makedirs(DATA_FEATURES, exist_ok=True)

# 特征列定义 (6 特征, 已去 pressure)
NORM_COLS = ['irradiance_fcst', 'wind_speed', 'temperature', 'humidity']
RAW_COLS = ['wind_dir', 'irradiance_obs']
TARGET_COL = 'power'
ALL_FEATURE_COLS = NORM_COLS + RAW_COLS   # 共 6 个模型特征

RANDOM_SEED = 42


def load_station_data(station_id: int = 1) -> pd.DataFrame:
    """加载 MDPI 单站全量序列 (apw_features.csv, 不再分 train/test 文件)"""
    csv_path = os.path.join(DATA_RAW, 'apw_features.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'MDPI features csv not found: {csv_path} '
                                f'(请先运行 scripts/convert_mdpi_xlsx.py)')
    df = pd.read_csv(csv_path)
    return df


def preprocess_time(df: pd.DataFrame) -> pd.DataFrame:
    """解析时间列并排序"""
    df = df.copy()
    df['time'] = pd.to_datetime(df['time'])
    df = df.sort_values('time').reset_index(drop=True)
    return df


def handle_night_sentinel(df: pd.DataFrame) -> pd.DataFrame:
    """处理 irradiance_fcst 夜间哨兵值 -1 → 0 (MDPI 数据无 -1, 保留与旧脚本一致的防御逻辑)"""
    df = df.copy()
    mask = df['irradiance_fcst'] == -1.0
    n_replaced = mask.sum()
    df.loc[mask, 'irradiance_fcst'] = 0.0
    if n_replaced > 0:
        print(f'    [Night Sentinel] Replaced {n_replaced} values (-1 -> 0) '
              f'({100*n_replaced/len(df):.1f}%)')
    else:
        print('    [Night Sentinel] no -1 sentinel found (MDPI night irradiance=0)')
    return df


def fit_scalers(train: pd.DataFrame) -> Dict[str, StandardScaler]:
    """为每个特征列 (及 target) 拟合 StandardScaler, 仅用训练段"""
    scalers = {}
    for col in ALL_FEATURE_COLS + [TARGET_COL]:
        scaler = StandardScaler()
        scaler.fit(train[[col]].values)
        scalers[col] = scaler
    return scalers


def apply_scalers(df: pd.DataFrame, scalers: Dict[str, StandardScaler]) -> pd.DataFrame:
    """应用已拟合的 StandardScaler"""
    df = df.copy()
    for col, scaler in scalers.items():
        if col in df.columns:
            df[col] = scaler.transform(df[[col]].values).ravel()
    return df


def temporal_split(df: pd.DataFrame,
                   train_ratio: float = 0.7,
                   val_ratio: float = 0.15) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按时间顺序切分训练/验证/测试集"""
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()

    print(f'    Split: train={len(train)}, val={len(val)}, test={len(test)}')
    return train, val, test


def create_sliding_windows(data: pd.DataFrame,
                           feature_cols: list,
                           target_col: str,
                           lookback: int,
                           horizon: int) -> Tuple[np.ndarray, np.ndarray]:
    """构造滑动窗口 (X: [samples, lookback, features], y: [samples, horizon])"""
    features = data[feature_cols].values
    targets = data[target_col].values

    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(features[i:i + lookback])
        y.append(targets[i + lookback:i + lookback + horizon])

    return np.array(X), np.array(y)


def save_scaler_meta(scalers: Dict[str, StandardScaler], station_id: int):
    """导出 scaler 元数据 (供 Web 端特征引擎/反标准化使用)
    结构与旧 scaler_meta_station1.json 保持一致: 6 特征 + power + _feature_order"""
    meta = {
        'station_id': station_id,
        'scaler': {},
    }
    for col in ALL_FEATURE_COLS + [TARGET_COL]:
        sc = scalers[col]
        meta['scaler'][col] = {
            'mean': float(sc.mean_[0]),
            'std': float(sc.scale_[0]),
        }
    meta['scaler']['_feature_order'] = list(ALL_FEATURE_COLS)
    out = os.path.join(DATA_FEATURES, f'scaler_meta_station{station_id}.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f'  Saved scaler meta: {out}  (features={ALL_FEATURE_COLS})')


def process_station(station_id: int = 1,
                    lookback: int = 96,
                    horizon: int = 4,
                    save: bool = True) -> dict:
    """完整处理 MDPI 单站: 加载 → 清洗 → 切分 → 训练段拟合标准化 → 窗口"""
    print(f'\n{"="*55}')
    print(f'Processing Station {station_id} (MDPI Canakkale 1MW)')
    print(f'{"="*55}')

    # 1. 加载 & 时间解析
    df = load_station_data(station_id)
    df = preprocess_time(df)
    print(f'  Data: {df.shape}, {df["time"].iloc[0]} ~ {df["time"].iloc[-1]}')

    # 2. 夜间哨兵值处理
    df = handle_night_sentinel(df)

    # 3. 缺失兜底
    missing = df[ALL_FEATURE_COLS + [TARGET_COL]].isnull().sum()
    if missing.sum() > 0:
        print(f'  [WARN] Missing values:\n{missing[missing > 0]}')
        df[ALL_FEATURE_COLS + [TARGET_COL]] = (
            df[ALL_FEATURE_COLS + [TARGET_COL]].ffill().bfill())
    else:
        print('  No missing values in feature/target columns')

    # 4. 先按时间 70/15/15 切分原始数据, 再仅在训练段上拟合 scaler
    train_raw, val_raw, test_raw = temporal_split(df)
    scalers = fit_scalers(train_raw)

    # 5. 用训练段拟合的 scaler 标准化全部数据
    train_set = apply_scalers(train_raw, scalers)
    val_set = apply_scalers(val_raw, scalers)
    test_set = apply_scalers(test_raw, scalers)

    # 6. 构造滑动窗口
    print(f'  Building windows: lookback={lookback}, horizon={horizon}, '
          f'features={len(ALL_FEATURE_COLS)}...')
    X_train, y_train = create_sliding_windows(
        train_set, ALL_FEATURE_COLS, TARGET_COL, lookback, horizon)
    X_val, y_val = create_sliding_windows(
        val_set, ALL_FEATURE_COLS, TARGET_COL, lookback, horizon)
    X_test, y_test = create_sliding_windows(
        test_set, ALL_FEATURE_COLS, TARGET_COL, lookback, horizon)

    print(f'  X_train: {X_train.shape}, y_train: {y_train.shape}')
    print(f'  X_val:   {X_val.shape}, y_val:   {y_val.shape}')
    print(f'  X_test:  {X_test.shape}, y_test:  {y_test.shape}')

    assert X_train.shape[2] == len(ALL_FEATURE_COLS) == 6, \
        f'X_train.shape[2]={X_train.shape[2]} != 6'

    result = {
        'station_id': station_id,
        'scalers': scalers,
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val, 'y_val': y_val,
        'X_test': X_test, 'y_test': y_test,
        'train_time': (train_set['time'].iloc[0], train_set['time'].iloc[-1]),
        'val_time': (val_set['time'].iloc[0], val_set['time'].iloc[-1]),
        'test_time': (test_set['time'].iloc[0], test_set['time'].iloc[-1]),
    }

    if save:
        out_path = os.path.join(DATA_FEATURES, f'station{station_id}_windows.pkl')
        with open(out_path, 'wb') as f:
            pickle.dump(result, f)
        print(f'  Saved to {out_path}')
        save_scaler_meta(scalers, station_id)

    return result


def main():
    """主入口: MDPI 为单站, 一律按 station_id=1 处理"""
    print('PV Power Data Preprocessing (MDPI Canakkale)')
    print(f'Random seed: {RANDOM_SEED}')
    np.random.seed(RANDOM_SEED)

    lookback = 96   # 24h
    horizon = 4     # 1h (超短期)

    # MDPI 仅单站, stations 2/3/4 无数据, 不再伪造
    result = process_station(1, lookback=lookback, horizon=horizon)

    print(f'\n{"="*55}')
    print('Summary')
    print(f'{"="*55}')
    print(f'  Station 1: '
          f'train={result["X_train"].shape[0]}, '
          f'val={result["X_val"].shape[0]}, '
          f'test={result["X_test"].shape[0]}, '
          f'features={result["X_train"].shape[2]}')
    print('Done.')


if __name__ == '__main__':
    main()
