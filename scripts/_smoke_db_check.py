# -*- coding: utf-8 -*-
import sys
sys.stdout.reconfigure(encoding='utf-8')
import sqlite3
con = sqlite3.connect(r'data\pv_decision.db')
print('station/record_type distribution:',
      con.execute('SELECT station_id, record_type, COUNT(*) FROM predictions GROUP BY station_id, record_type').fetchall())
print('history range:', con.execute(
    "SELECT MIN(timestamp), MAX(timestamp) FROM predictions WHERE record_type='history'").fetchone())
print('pressure NULL history rows:', con.execute(
    "SELECT COUNT(*) FROM predictions WHERE pressure IS NULL AND record_type='history'").fetchone())
con.close()
