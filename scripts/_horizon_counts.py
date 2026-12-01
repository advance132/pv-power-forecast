# -*- coding: utf-8 -*-
import sqlite3, json, os
DB = r'data\pv_decision.db'
out = r'outputs\logs\_horizon_counts.txt'
os.makedirs(os.path.dirname(out), exist_ok=True)
c = sqlite3.connect(DB)
data = {
    'by_horizon': c.execute('SELECT forecast_horizon, COUNT(*) FROM predictions GROUP BY forecast_horizon').fetchall(),
    'total_pred': c.execute('SELECT COUNT(*) FROM predictions').fetchone()[0],
    'alerts': c.execute('SELECT COUNT(*) FROM alerts').fetchone()[0],
    'sys_status': c.execute('SELECT COUNT(*) FROM system_status').fetchone()[0],
    'recent_h4': c.execute('SELECT COUNT(*) FROM predictions WHERE forecast_horizon=4 AND created_at >= datetime("now","-15 minutes")').fetchone()[0],
    'recent_h16': c.execute('SELECT COUNT(*) FROM predictions WHERE forecast_horizon=16 AND created_at >= datetime("now","-15 minutes")').fetchone()[0],
}
c.close()
with open(out, 'w', encoding='utf-8') as f:
    f.write(json.dumps(data, ensure_ascii=False, indent=2))
print(json.dumps(data, ensure_ascii=False))
