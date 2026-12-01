"""数据文件可读性验证脚本
验证 PV Power CSV 数据和 PV Fault .mat 数据均可正常读取
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
import numpy as np
from scipy.io import loadmat
import os

BASE = r'data_raw'

# ===== 1. PV Power CSV Data (MDPI Canakkale) =====
print('=' * 60)
print('1. PV Power CSV Data Verification (MDPI)')
print('=' * 60)
power_dir = os.path.join(BASE, 'pv_power_mdpi')

for f in ['apw_full.csv', 'apw_features.csv']:
    path = os.path.join(power_dir, f)
    df = pd.read_csv(path)
    print(f'  {f}: shape={df.shape}, cols={list(df.columns)}')
    print(f'    time range: {df.iloc[0, 0]} ~ {df.iloc[-1, 0]}')

# 建模特征表: 必须为 8 列, 列序固定
feat = pd.read_csv(os.path.join(power_dir, 'apw_features.csv'))
expected_cols = ['time', 'irradiance_fcst', 'wind_speed', 'temperature',
                 'humidity', 'wind_dir', 'irradiance_obs', 'power']
assert list(feat.columns) == expected_cols, \
    f'apw_features.csv 列序不符: {list(feat.columns)}'
assert 'pressure' not in feat.columns, 'MDPI 数据不应含 pressure 列'
print(f'  apw_features.csv: header OK (8 列, 无 pressure), '
      f'power range=[{feat["power"].min():.3f}, {feat["power"].max():.3f}]')

# ===== 2. PV Fault .mat Data =====
print()
print('=' * 60)
print('2. PV Fault .mat Data Verification')
print('=' * 60)
fault_dir = os.path.join(BASE, 'pv_fault')

amb = loadmat(os.path.join(fault_dir, 'dataset_amb.mat'))
print('  dataset_amb.mat keys:', [k for k in amb.keys() if not k.startswith('__')])
for k in ['f_nv', 'irr', 'pvt']:
    if k in amb:
        arr = amb[k].ravel()
        print(f'    {k}: shape={amb[k].shape}, min={arr.min():.3f}, max={arr.max():.3f}')

elec = loadmat(os.path.join(fault_dir, 'dataset_elec.mat'))
print('  dataset_elec.mat keys:', [k for k in elec.keys() if not k.startswith('__')])
for k in ['vdc1', 'vdc2', 'idc1', 'idc2']:
    if k in elec:
        arr = elec[k].ravel()
        print(f'    {k}: shape={elec[k].shape}, min={arr.min():.3f}, max={arr.max():.3f}')

# Verify alignment (note: amb arrays are column vectors, elec are row vectors)
n_amb = amb['f_nv'].size
n_elec = elec['vdc1'].size
print(f'  Amb elements: {n_amb}, Elec elements: {n_elec}')
assert n_amb == n_elec, f'SIZE MISMATCH: {n_amb} vs {n_elec}!'
print('  Element count aligned: OK')

# Label distribution
labels, counts = np.unique(amb['f_nv'].ravel(), return_counts=True)
print('  Label distribution:')
label_names = {0: 'Normal', 1: 'Short-Circuit', 2: 'Degradation',
                3: 'Open-Circuit', 4: 'Shadowing'}
for l, c in zip(labels, counts):
    name = label_names.get(int(l), 'Unknown')
    pct = 100 * c / n_amb
    print(f'    Class {int(l)} ({name}): {c} ({pct:.2f}%)')

print()
print('=' * 60)
print('All data files verified successfully!')
print('=' * 60)