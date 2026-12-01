import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

"""End-to-end demo test for PV Decision System Stage 3"""
import sys
sys.path.insert(0, _ROOT)

from flask import Flask
app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///data/pv_decision.db'

# Initialize all components as in app.py startup
from src.data.feature_engine import init_feature_pipeline
init_feature_pipeline(app.config)

from src.data.routes import data_bp
app.register_blueprint(data_bp, url_prefix='/api/data')

from src.data.feature_routes import feature_bp
app.register_blueprint(feature_bp, url_prefix='/api/features')

from src.web.app import PredictionResult, AlertRecord, db
db.init_app(app)

print("=" * 60)
print("Stage 3 End-to-End Demo Test")
print("=" * 60)

with app.test_client() as client:
    print("\n[Step 1] Testing /status...")
    r = client.get('/status')
    if r.status_code == 200:
        print(f"✓ OK (HTTP {r.status_code})")
    else:
        print(f"✗ Failed with status {r.status_code}")
    
    print("\n[Step 2] Testing /api/data/recent/1 (DB query)...")
    r = client.get('/api/data/recent/1?hours=8760&limit=5')
    if r.status_code == 200:
        import json
        j = json.loads(r.data)
        print(f"✓ Found {j['count']} records")
    else:
        print(f"✗ Query failed: {r.data.decode()}")
    
    print("\n[Step 3] Testing /api/features/get/1 (Feature pipeline)...")
    r = client.get('/api/features/get/1')
    if r.status_code == 200:
        j = json.loads(r.data)
        if j.get('success'):
            meta = j.get('metadata', {})
            print(f"✓ SUCCESS!")
            print(f"   Synced samples: {meta.get('synced_samples')}")
            print(f"   Window shape: [{len(j['X'])} x {len(j['X'][0])}]")
            print(f"   Weather scenario: {meta.get('weather_scenario')}")
        else:
            print(f"✗ Feature extraction failed: {j.get('error')}")
    else:
        print(f"✗ Request failed with status {r.status_code}")
    
    print("\n[Step 4] Testing frontend (/)...")
    r = client.get('/')
    if r.status_code == 200:
        size = len(r.data)
        if b'chart.js' in r.data and b'predictNow' in r.data:
            print(f"✓ Frontend served successfully ({size} bytes)")
        else:
            print(f"✗ Frontend missing key elements")
    else:
        print(f"✗ Frontend loading failed with status {r.status_code}")
    
    print("\n" + "=" * 60)
    print("Demo Test Complete")
    print("=" * 60)
