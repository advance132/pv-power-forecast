import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

"""Test FeaturePipeline directly to bypass Flask routing"""
import sys
sys.path.insert(0, _ROOT)

from src.data.feature_engine import FeaturePipeline

db_uri = 'sqlite:///data/pv_decision.db'
pipe = FeaturePipeline(db_uri)

print("=" * 60)
print("Direct FeaturePipeline Test")
print("=" * 60)

print("\nTesting sync_from_db with hours_back=None...")
n_synced = pipe.window_mgr.sync_from_db(station_id=1, hours_back=None)
print(f"Synced {n_synced} samples")

if n_synced > 0:
    print("SUCCESS!")
    print(f"Buffer size: {pipe.window_mgr.size(1)}")
    window = pipe.window_mgr.get_window(1)
    if window is not None:
        print(f"Window shape: {window.shape}")
    else:
        print("WARNING: Window too small (< 96)")
else:
    print("ERROR: sync returned 0!")
    
    # Debug SQL query
    from datetime import datetime
    from sqlalchemy import create_engine, select, desc
    from src.web.app import PredictionResult
    
    engine = create_engine(db_uri)
    tbl = PredictionResult.__table__
    
    col_names = list(tbl.columns.keys())
    print(f"\nTable columns: {col_names[:5]}")
    
    cutoff = datetime.min
    with engine.connect() as conn:
        stmt = select(tbl).where(
            tbl.c.station_id == 1,
            tbl.c.timestamp >= cutoff
        )
        rows = conn.execute(stmt).fetchall()
        print(f"Raw SQL returned {len(rows)} rows")
        
        if rows:
            row0 = rows[0]
            print(f"Row type: {type(row0).__name__}")
            
            # Check first few values by index
            for i in range(min(3, len(col_names))):
                val = row0[i] if i < len(row0._mapping) else "N/A"
                print(f"  [{i}] {col_names[i]}: {val}")