import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

# -*- coding: utf-8 -*-
"""增量回填 station2/3/4 历史数据到 pv_decision.db (predictions 表, record_type='history')
仅插入缺失站点, 不触碰 station1 与既有实时预测/告警记录

[2026-10-25 已弃用] MDPI 数据集为单站 (土耳其 Çanakkale 1MW), 不存在 station2/3/4,
不得伪造这三个站的数据。本脚本保留仅作历史参考, 请勿再运行;
新数据链路的 DB 重建与回填统一使用 scripts/backfill_mdpi_db.py。
"""
import os
import sys
import sqlite3
from datetime import datetime

sys.stdout.reconfigure(encoding='utf-8')

BASE = _ROOT
DB = os.path.join(BASE, 'data', 'pv_decision.db')
RAW = os.path.join(BASE, 'data_raw', 'pv_power')

STATIONS = [2, 3, 4]
FEATURE_COLS = ['irradiance_fcst', 'wind_speed', 'wind_dir', 'temperature',
                'pressure', 'humidity', 'irradiance_obs', 'power']


def main():
    con = sqlite3.connect(DB)
    total = 0
    for sid in STATIONS:
        # 已回填检查
        has = con.execute(
            "SELECT COUNT(*) FROM predictions WHERE station_id=? AND record_type='history'",
            (sid,)).fetchone()[0]
        if has > 0:
            print(f'station{sid}: 已有 {has} 行历史, 跳过')
            continue

        csv_path = os.path.join(RAW, f'pv_train_station{sid}.csv')
        with open(csv_path, 'r', encoding='utf-8') as f:
            header = f.readline().strip().split(',')
        col_idx = {c: header.index(c) for c in ['time'] + FEATURE_COLS}

        rows = []
        with open(csv_path, 'r', encoding='utf-8') as f:
            next(f)
            for line in f:
                parts = line.rstrip('\n').split(',')
                ts = datetime.strptime(parts[col_idx['time']], '%Y-%m-%d %H:%M')
                vals = {c: float(parts[col_idx[c]]) for c in FEATURE_COLS}
                now = datetime.now()
                # 列序与 SQL 语句 16 个 ? 对应: station_id, timestamp, predicted_power,
                # actual_power, irradiance_obs, forecast_horizon, irradiance_fcst, wind_speed,
                # wind_dir, temperature, pressure, humidity, power, record_type, created_at, updated_at
                rec = (sid, ts, 0.0, None, vals['irradiance_obs'], 4,
                       vals['irradiance_fcst'], vals['wind_speed'], vals['wind_dir'],
                       vals['temperature'], vals['pressure'], vals['humidity'], vals['power'],
                       'history', now, now)
                rows.append(rec)

        sql = ("INSERT INTO predictions (station_id, timestamp, predicted_power, actual_power, "
               "irradiance_obs, forecast_horizon, irradiance_fcst, wind_speed, wind_dir, "
               "temperature, pressure, humidity, power, record_type, created_at, updated_at) "
               "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)")
        con.executemany(sql, rows)
        con.commit()
        print(f'station{sid}: 回填 {len(rows)} 行 ({rows[0][1]} -> {rows[-1][1]})')
        total += len(rows)

    # 汇总
    dist = con.execute(
        "SELECT station_id, record_type, COUNT(*) FROM predictions GROUP BY station_id, record_type"
    ).fetchall()
    print('--- 数据库分布 ---')
    for d in dist:
        print(f'  station{d[0]} {d[1]}: {d[2]} 行')
    con.close()
    print(f'本次新增: {total} 行')


if __name__ == '__main__':
    main()
