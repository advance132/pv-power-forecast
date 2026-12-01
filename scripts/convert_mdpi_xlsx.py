# -*- coding: utf-8 -*-
"""MDPI (土耳其 Çanakkale 1MW) 数据集 xlsx -> csv 转换脚本

输入: data_raw/mdpi_canakkale_pv/apw.xlsx (单 sheet 'apw', 70,386 行 x 50 列)
输出:
  1. data_raw/pv_power_mdpi/apw_full.csv     : 全部 50 列 (原字段名, 不做改动)
  2. data_raw/pv_power_mdpi/apw_features.csv : 建模用 8 列
       time, irradiance_fcst, wind_speed, temperature, humidity,
       wind_dir, irradiance_obs, power

字段映射 (依据 data_raw/mdpi_canakkale_pv/数据集评估说明.md):
  irradiance_fcst <- shortwave_radiation   (再分析辐照, 替代旧"预报辐照")
  wind_speed      <- wind_speed_10m
  temperature     <- temperature_2m
  humidity        <- relative_humidity_2m
  wind_dir        <- wind_direction_10m
  irradiance_obs  <- Irrediance           (实测辐射, 注意原表拼写)
  power           <- AP                   (有功功率, kW)
  pressure        <- 无对应列, 旧 7 特征降级为 6 特征, 不再产出

注意: 本数据集无 pressure 列, 也无夜间哨兵 -1 (夜间 shortwave_radiation=0)。
lightning_potential 100% 缺失 (弃用); snowfall_height 20.5% 缺失 (不在建模列内, 忽略)。
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_XLSX = os.path.join(BASE_DIR, 'data_raw', 'mdpi_canakkale_pv', 'apw.xlsx')
OUT_DIR = os.path.join(BASE_DIR, 'data_raw', 'pv_power_mdpi')
os.makedirs(OUT_DIR, exist_ok=True)

# MDPI 原列名 -> 建模列名
COL_MAP = {
    'shortwave_radiation': 'irradiance_fcst',
    'wind_speed_10m': 'wind_speed',
    'temperature_2m': 'temperature',
    'relative_humidity_2m': 'humidity',
    'wind_direction_10m': 'wind_dir',
    'Irrediance': 'irradiance_obs',
    'AP': 'power',
}
# 建模特征顺序 = NORM_COLS + RAW_COLS + power (与 feature_engine.FEATURE_COLS 一致)
FEATURE_ORDER = ['irradiance_fcst', 'wind_speed', 'temperature',
                 'humidity', 'wind_dir', 'irradiance_obs', 'power']


def main():
    print('Reading xlsx:', SRC_XLSX)
    df = pd.read_excel(SRC_XLSX, sheet_name='apw')
    print(f'  raw shape: {df.shape}')
    print(f'  time range: {df["Time"].iloc[0]} ~ {df["Time"].iloc[-1]}')

    # ---- 输出 1: 全量 50 列 (原字段名) ----
    full_path = os.path.join(OUT_DIR, 'apw_full.csv')
    df.to_csv(full_path, index=False, encoding='utf-8')
    print(f'[ok] full csv -> {full_path}  ({os.path.getsize(full_path)/1e6:.1f} MB)')

    # ---- 输出 2: 建模特征 8 列 ----
    missing_src = [c for c in ['Time'] + list(COL_MAP.keys()) if c not in df.columns]
    if missing_src:
        raise KeyError(f'源表缺少列: {missing_src}')

    feat = pd.DataFrame({'time': pd.to_datetime(df['Time'])})
    for src, dst in COL_MAP.items():
        feat[dst] = pd.to_numeric(df[src], errors='coerce')
    feat = feat[['time'] + FEATURE_ORDER]

    # 缺失兜底 (ffill/bfill, 与旧预处理脚本风格一致)
    nan_before = feat.isnull().sum()
    if nan_before.sum() > 0:
        print(f'[warn] NaN before fill:\n{nan_before[nan_before > 0]}')
        feat[FEATURE_ORDER] = feat[FEATURE_ORDER].ffill().bfill()
        nan_after = feat.isnull().sum().sum()
        print(f'  after ffill/bfill remaining NaN: {nan_after}')
    else:
        print('  no NaN in feature columns')

    # 时间格式与旧数据一致: 'YYYY-MM-DD HH:MM'
    feat['time'] = feat['time'].dt.strftime('%Y-%m-%d %H:%M')
    feat_path = os.path.join(OUT_DIR, 'apw_features.csv')
    feat.to_csv(feat_path, index=False, encoding='utf-8')
    print(f'[ok] features csv -> {feat_path}  shape={feat.shape}')
    print(f'  columns: {list(feat.columns)}')
    print(f'  head:\n{feat.head(2).to_string()}')
    print('Done.')


if __name__ == '__main__':
    main()
