# -*- coding: utf-8 -*-
"""数据库重置与历史数据回填 — 阶段三数据层修复
审计问题: predictions 表仅含测试期填充的重复记录 (15016 条同值), 且缺真实特征列,
导致特征窗口 / 历史曲线 / 预测链路无真实数据可用。

做法:
1. 备份现有 DB 到 data/backup/
2. 重建三张表, predictions 扩展真实特征列 (irradiance_fcst/wind_speed/temperature/
   pressure/humidity/wind_dir/power/record_type)
3. 回填 station1 训练 CSV (66,859 行真实时间序列) 作为历史数据源

[2026-10-25 已弃用] 数据源已切换为 MDPI (scripts/convert_mdpi_xlsx.py 产物
data_raw/pv_power_mdpi/apw_features.csv), 改用 scripts/backfill_mdpi_db.py 重建与回填。
本脚本保留仅作历史参考, 其旧 4 站 CSV 路径已失效, 请勿再运行。
"""
import sys, os, shutil, sqlite3
from datetime import datetime

sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE, 'data', 'pv_decision.db')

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

# ---------- 2. 重建表 ----------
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
print('[Schema] predictions/alerts/system_status 已重建, predictions 含真实特征列 + record_type')

# ---------- 3. 回填 station1 训练数据 ----------
csv_path = os.path.join(BASE, 'data_raw', 'pv_power', 'pv_train_station1.csv')
df = pd.read_csv(csv_path)
df['time'] = pd.to_datetime(df['time'])
df = df.sort_values('time').reset_index(drop=True)

rows = []
for _, r in df.iterrows():
    rows.append((
        1,                                # station_id
        r['time'].to_pydatetime(),        # timestamp
        float(r['power']) if pd.notna(r['power']) else 0.0,   # predicted_power(回填历史功率)
        None,                             # actual_power
        float(r['irradiance_obs']) if pd.notna(r['irradiance_obs']) else 0.0,
        4,                                # forecast_horizon
        float(r['irradiance_fcst']) if pd.notna(r['irradiance_fcst']) else 0.0,
        float(r['wind_speed']) if pd.notna(r['wind_speed']) else 0.0,
        float(r['wind_dir']) if pd.notna(r['wind_dir']) else 0.0,
        float(r['temperature']) if pd.notna(r['temperature']) else 0.0,
        float(r['pressure']) if pd.notna(r['pressure']) else 0.0,
        float(r['humidity']) if pd.notna(r['humidity']) else 0.0,
        float(r['power']) if pd.notna(r['power']) else 0.0,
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
print(f'[Backfill] station1 历史数据 {len(rows)} 行已入库')

for t in ['predictions', 'alerts', 'system_status']:
    cur.execute(f'SELECT COUNT(*) FROM {t}')
    print(f'  {t}: {cur.fetchone()[0]} 行')

cur.execute('SELECT MIN(timestamp), MAX(timestamp) FROM predictions WHERE record_type="history"')
print('  history 时间范围:', cur.fetchone())
con.close()
print('Done.')
