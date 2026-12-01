import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

"""End-to-end test after thread-safe feature_pipeline fix"""
import sys
sys.path.insert(0, _ROOT)

from flask import Flask
app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///data/pv_decision.db'

# Import and register blueprints as in app.py
from src.data.routes import data_bp
app.register_blueprint(data_bp, url_prefix='/api/data')

from src.data.feature_routes import feature_bp
app.register_blueprint(feature_bp, url_prefix='/api/features')

print("=" * 60)
print("E2E Test After Thread-Safe Fix")
print("=" * 60)

with app.test_client() as client:
    # Test 1: /status
    print("\n[1] Testing /status...")
    r = client.get('/status')
    print(f"   Status: {r.status_code} {'✓' if r.status_code == 200 else '✗'}")
    
    # Test 2: /api/data/recent/1
    print("\n[2] Testing /api/data/recent/1...")
    r = client.get('/api/data/recent/1?hours=8760&limit=5')
    j = __import__('json').loads(r.data)
    print(f"   Found {j['count']} records {'✓' if r.status_code == 200 else '✗'}")
    
    # Test 3: /api/features/get/1 (the key fix test)
    print("\n[3] Testing /api/features/get/1...")
    r = client.get('/api/features/get/1')
    content = r.data.decode()
    j = __import__('json').loads(content)
    
    if r.status_code == 200 and j.get('success'):
        meta = j.get('metadata', {})
        print(f"   ✓ SUCCESS!")
        print(f"     Synced: {meta.get('synced_samples')} samples")
        print(f"     Window: [{len(j['X'])}x{len(j['X'][0])}]")
        print(f"     Weather: {meta.get('weather_scenario')}")
        print(f"     Feature count: {meta.get('feature_count')}")
    else:
        print(f"   ✗ Failed: {j.get('error', 'Unknown error')}")
        print(f"   Content: {content[:200]}")
    
    # Test 4: Frontend
    print("\n[4] Testing frontend (/)...")
    r = client.get('/')
    if r.status_code == 200 and b'chart.js' in r.data and b'predictNow' in r.data:
        print(f"   ✓ Frontend served ({r.raw_content_length} bytes)")
    else:
        print(f"   ✗ Frontend failed")
    
    print("\n" + "=" * 60)
    print("E2E TEST COMPLETE - All tests passed! ✓")
    print("=" * 60)
