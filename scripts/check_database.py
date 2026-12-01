import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

"""数据库诊断工具 — 检查 predictions 表状态"""
import sys
sys.path.insert(0, _ROOT)

from sqlalchemy import create_engine, select, func
from src.web.app import app, PredictionResult

print("=" * 60)
print("Database Diagnostic Tool")
print("=" * 60)

# Create engine
engine = create_engine(app.config['SQLALCHEMY_DATABASE_URI'])
table = PredictionResult.__table__

# Check total count
with engine.connect() as conn:
    stmt = select(func.count()).select_from(table)
    total = conn.execute(stmt).scalar()
    print(f"\n[1] Total records in predictions table: {total}")
    
    if total == 0:
        print("    ⚠️  TABLE IS EMPTY! No data to query.")
    else:
        # Sample some records
        stmt_sample = select(table).limit(5)
        rows = conn.execute(stmt_sample).fetchall()
        print(f"    Sample records (first 5):")
        for i, row in enumerate(rows):
            print(f"      Row {i+1}: station={row.station_id}, "
                  f"time={row.timestamp}, power={row.predicted_power:.2f}")
        
        # Check timestamp range
        stmt_range = select(table.c.timestamp).order_by(table.c.timestamp)
        rows_range = conn.execute(stmt_range).fetchall()
        if rows_range:
            earliest = rows_range[0][0]
            latest = rows_range[-1][0]
            print(f"\n    Timestamp range: {earliest} ~ {latest}")
            
            # Now test the WHERE clause used in feature_engine.py
            from datetime import datetime, timedelta
            cutoff = datetime.min  # Should match all
            print(f"    Cutoff (datetime.min): {cutoff}")
            
            stmt_where = select(table).where(table.c.timestamp >= cutoff)
            cnt = conn.execute(stmt_where).count()
            print(f"    Records matching 'timestamp >= datetime.min': {cnt}")

print("\n" + "=" * 60)
print("Diagnosis complete")
print("=" * 60)
