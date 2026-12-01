import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

"""Debug sync_from_db to identify why it returns 0 samples"""
import sys
sys.path.insert(0, _ROOT)

from datetime import datetime
from sqlalchemy import create_engine, select, desc
from src.web.app import app, PredictionResult as PR

print("=" * 60)
print("Debug sync_from_db")
print("=" * 60)

db_uri = app.config['SQLALCHEMY_DATABASE_URI']
engine = create_engine(db_uri)
tbl = PR.__table__

# Test query with hours_back=None (fetch all history)
station_id = 1
hours_back = None

if hours_back is None:
    cutoff = datetime.min
else:
    if hours_back > 65700:
        hours_back = 65700
    cutoff = datetime.utcnow() - __import__('datetime').timedelta(hours=hours_back)

print(f"\nCutoff datetime: {cutoff}")
print(f"Station ID: {station_id}")

with engine.connect() as conn:
    # Build the exact same query as in sync_from_db
    query_stmt = select(tbl).where(
        tbl.c.station_id == station_id,
        tbl.c.timestamp >= cutoff
    ).order_by(desc(tbl.c.timestamp))
    
    print(f"\nExecuting query...")
    rows = conn.execute(query_stmt).fetchall()
    print(f"Rows returned: {len(rows)}")
    
    if rows:
        print(f"\nFirst row type: {type(rows[0])}")
        print(f"First row keys (if hasattr): {hasattr(rows[0], 'keys')}")
        
        # Try to access by column index
        col_names = list(tbl.columns.keys())
        print(f"\nColumn names from table definition:")
        for i, col in enumerate(col_names[:3]):  # Show first 3
            print(f"  [{i}] {col}: {rows[0][i]}")
        
        # Count matching FEATURE_COLS (MDPI 6 特征, 已去 pressure)
        FEATURE_COLS = [
            'time', 'irradiance_fcst', 'wind_speed', 'wind_dir',
            'temperature', 'humidity', 'irradiance_obs', 'power'
        ]
        matched_count = 0
        for row in rows[:5]:  # Check first 5 rows
            record = {}
            for i, key in enumerate(col_names):
                if key in FEATURE_COLS:
                    matched_count += 1
                    val = row[i]
                    record[key] = val
            
        print(f"\nSuccessfully extracted {matched_count} feature columns from first 5 rows")
        print(f"This suggests sync_from_db SHOULD return ~{len(rows)} samples")
    else:
        print("\n⚠️ NO ROWS RETURNED! Query condition might be too restrictive.")
        # Try querying without timestamp filter
        stmt_no_ts = select(tbl).where(tbl.c.station_id == station_id).limit(5)
        rows_no_ts = conn.execute(stmt_no_ts).fetchall()
        print(f"Records with station_id={station_id} only: {len(rows_no_ts)}")
        if rows_no_ts:
            print(f"Timestamps range: min={rows_no_ts[-1].timestamp}, max={rows_no_ts[0].timestamp}")

print("\n" + "=" * 60)
print("Debug complete")
print("=" * 60)
