# -*- coding: utf-8 -*-
"""MDPI 数据链路数据库重建与历史回填 (station1)

背景: 数据源由国能日新 4 站切换为 MDPI 土耳其 Çanakkale 1MW 单站。
本脚本:
1. 备份现有 data/pv_decision.db 到 data/backup/
2. 重建 predictions / alerts / system_status 三张表 (schema 与旧版一致,
   pressure 列保留, 可空; 新数据无 pressure, 回填时写 NULL)
3. 把 data_raw/pv_power_mdpi/apw_features.csv 的 station1 全量历史序列
   (70,386 行, 2022-08-01 ~ 2024-08-03, 15min) 作为 record_type='history' 写入

station 2/3/4 在 MDPI 数据集中不存在, 不伪造; 不再回填。

注意: predictions 表 schema 故意保留 pressure 列 (存储层不变),
仅本次回填不提供该列取值 (NULL)。建表语句与旧 reset_and_backfill_db.py 完全一致。
"""
import sys, os, shutil, sqlite3
from datetime import datetime

sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE, 'data', 'pv_decision.db')
CSV_PATH = os.path.join(BASE, 'data_raw', 'pv_power_mdpi', 'apw_features.csv')

# ---------- 1. 备份 ----------
backup_dir = os.path.join(BASE, 'data', 'backup')
os.makedirs(backup_dir, exist_ok=True)
ts = datetime.now().strftime('%Y%m%d_%H%M%S')
backup_path = os.path.join(backup_dir, f'pv_decision_backup_{ts}.db')
if os.path.exists(DB_PATH):
    shutil.copy2(DB_PATH, backup_path)
    print(f'[Backup] {DB_PATH} -> {backup_path}')
else:
    print('[Backup] no existing db, skip backup')

# ---------- 2. 重建表 (schema 与旧版一致, pressure 列保留可空) ----------
con = sqlite3.connect(DB_PATH)
cur = con.cursor()
cur.executescript('''
DROP TABLE IF EXISTS predictions;
DROP TABLE IF EXISTS alerts;
DROP TABLE IF EXISTS system_status;

CREATE TABLE predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    station_id INTEGER NOT NULL,
    timestamp DATETIME NOT NULL,
    predicted_power FLOAT NOT NULL DEFAULT 0,
    actual_power FLOAT NULL,
    irradiance_obs FLOAT NULL,
    forecast_horizon INTEGER DEFAULT 4,
    irradiance_fcst FLOAT NULL,
    wind_speed FLOAT NULL,
    wind_dir FLOAT NULL,
    temperature FLOAT NULL,
    pressure FLOAT NULL,
    humidity FLOAT NULL,
    power FLOAT NULL,
    record_type TEXT DEFAULT 'prediction',
    created_at DATETIME,
    updated_at DATETIME
);
CREATE INDEX idx_predictions_station_ts ON predictions (station_id, timestamp);
CREATE TABLE alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_type VARCHAR(50) NOT NULL,
    severity VARCHAR(20) NOT NULL,
    message TEXT NOT NULL,
    source VARCHAR(100),
    related_prediction_id INTEGER NULL,
    created_at DATETIME,
    updated_at DATETIME
);
CREATE TABLE system_status (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    last_heartbeat DATETIME,
    uptime_seconds FLOAT,
    active_requests INTEGER DEFAULT 0,
    created_at DATETIME,
    updated_at DATETIME
);
''')
con.commit()
print('[Schema] predictions/alerts/system_status 已重建 (pressure 列保留, 可空)')

# ---------- 3. 回填 station1 (MDPI) ----------
df = pd.read_csv(CSV_PATH)
df['time'] = pd.to_datetime(df['time'])
df = df.sort_values('time').reset_index(drop=True)
print(f'[Backfill] loaded {len(df)} rows from {CSV_PATH}')


def f(v):
    return float(v) if pd.notna(v) else 0.0


rows = []
for _, r in df.iterrows():
    rows.append((
        1,                                # station_id (MDPI 单站)
        r['time'].to_pydatetime(),        # timestamp
        f(r['power']),                    # predicted_power (回填历史功率)
        None,                             # actual_power
        f(r['irradiance_obs']),
        4,                                # forecast_horizon
        f(r['irradiance_fcst']),
        f(r['wind_speed']),
        f(r['wind_dir']),
        f(r['temperature']),
        None,                             # pressure: MDPI 无此列, 写 NULL
        f(r['humidity']),
        f(r['power']),
        'history',
        datetime.utcnow(), datetime.utcnow(),
    ))

cur.executemany('''
INSERT INTO predictions (station_id, timestamp, predicted_power, actual_power,
    irradiance_obs, forecast_horizon, irradiance_fcst, wind_speed, wind_dir,
    temperature, pressure, humidity, power, record_type, created_at, updated_at)
VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
''', rows)
con.commit()
print(f'[Backfill] station1 (MDPI) 历史数据 {len(rows)} 行已入库 (pressure=NULL)')

for t in ['predictions', 'alerts', 'system_status']:
    cur.execute(f'SELECT COUNT(*) FROM {t}')
    print(f'  {t}: {cur.fetchone()[0]} 行')

cur.execute('SELECT MIN(timestamp), MAX(timestamp) FROM predictions WHERE record_type="history"')
print('  history 时间范围:', cur.fetchone())
cur.execute('SELECT COUNT(*) FROM predictions WHERE pressure IS NULL AND record_type="history"')
print('  pressure 为 NULL 的 history 行数:', cur.fetchone()[0])
cur.close()
print('Done.')
