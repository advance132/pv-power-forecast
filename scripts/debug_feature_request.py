import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

"""Debug Flask feature route to identify why sync returns 0"""
import sys
sys.path.insert(0, _ROOT)

from flask import Flask, request
app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///data/pv_decision.db'

from src.data.feature_engine import init_feature_pipeline, get_feature_pipeline
init_feature_pipeline(app.config)

print("=" * 60)
print("Debug Feature Route")
print("=" * 60)

with app.test_request_context('/api/features/get/1'):
    print(f"\nRequest URL path: {request.path}")
    print(f"Request args: {dict(request.args)}")
    
    hours_back_str = request.args.get('hours_back')
    print(f"hours_back_str from request: {repr(hours_back_str)} (type={type(hours_back_str).__name__})")
    print(f"Is None?: {hours_back_str is None}")
    
    # Simulate the route logic
    if hours_back_str is None:
        hours_back = None
    else:
        hours_back = int(hours_back_str)
    
    print(f"\nComputed hours_back: {repr(hours_back)}")
    
    pipe = get_feature_pipeline()
    
    print(f"\nCalling sync_from_db(station_id=1, hours_back={repr(hours_back)})...")
    n_synced = pipe.window_mgr.sync_from_db(1, hours_back=hours_back)
    print(f"sync_from_db returned: {n_synced} samples")
    
    if n_synced == 0:
        print("\n⚠️  BUG FOUND: sync_from_db returned 0!")
        # Verify database connectivity separately
        from sqlalchemy import create_engine, select, func
        engine = create_engine(app.config['SQLALCHEMY_DATABASE_URI'])
        from src.web.app import PredictionResult as PR
        
        with engine.connect() as conn:
            cnt = conn.execute(select(func.count()).select_from(PR.__table__)).scalar()
            print(f"Total records in predictions table: {cnt}")
            
            cutoff = __import__('datetime').datetime.min if hours_back is None else __import__('datetime').datetime.utcnow() - __import__('datetime').timedelta(hours=hours_back)
            stmt = select(PR.__table__).where(
                PR.__table__.c.station_id == 1,
                PR.__table__.c.timestamp >= cutoff
            )
            rows = conn.execute(stmt).fetchall()
            print(f"Records matching WHERE clause: {len(rows)}")
            if rows:
                print(f"First row timestamp: {rows[0].timestamp}")
                print(f"Cutoff datetime: {cutoff}")
    else:
        print("\n✓ sync_from_db worked correctly!")
        window = pipe.window_mgr.get_window(1)
        if window:
            print(f"Window shape: {window.shape}")
