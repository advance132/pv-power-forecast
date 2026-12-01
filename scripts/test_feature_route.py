import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

"""Test feature route with Flask test client to bypass URI issues"""
import sys
sys.path.insert(0, _ROOT)

from flask import Flask
app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///data/pv_decision.db'
app.config['TESTING'] = True

# Initialize as app.py does at startup
from src.data.feature_engine import init_feature_pipeline
init_feature_pipeline(app.config)

# Import blueprint and routes
from src.data.feature_routes import feature_bp
app.register_blueprint(feature_bp, url_prefix='/api/features')

print("=" * 60)
print("Testing /api/features/get/1 via Flask Test Client")
print("=" * 60)

with app.test_client() as client:
    response = client.get('/api/features/get/1')
    print(f"\nStatus Code: {response.status_code}")
    
    if response.status_code == 200:
        import json
        data = json.loads(response.data)
        if data.get('success'):
            meta = data.get('metadata', {})
            print(f"✓ SUCCESS!")
            print(f"   Synced samples: {meta.get('synced_samples')}")
            print(f"   Window shape: [{data['X'].__len__()} x {len(data['X'][0])}]")
            print(f"   Weather: {meta.get('weather_scenario')}")
        else:
            print(f"✗ Failed: {data.get('error')}")
    else:
        print(f"Error response: {response.data.decode()}")

print("\n" + "=" * 60)
print("Test complete")
print("=" * 60)
