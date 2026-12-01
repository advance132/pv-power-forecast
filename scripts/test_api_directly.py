import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

"""Test feature API by calling route function directly (bypass Flask request context)"""
import sys
sys.path.insert(0, _ROOT)

from flask import Flask
from src.data.feature_engine import init_feature_pipeline, get_feature_pipeline

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///data/pv_decision.db'

# Initialize pipeline (same as app.py does at startup)
init_feature_pipeline(app.config)
pipe = get_feature_pipeline()

print("=" * 60)
print("Testing feature engine WITHOUT Flask request context")
print("=" * 60)

# Call sync from_db
n_synced = pipe.window_mgr.sync_from_db(station_id=1, hours_back=None)
print(f"\nSynced: {n_synced} samples")

if n_synced == 0:
    print("ERROR: Sync returned 0!")
else:
    window = pipe.window_mgr.get_window(1)
    if window is None:
        print("WARNING: Window too small")
    else:
        print(f"Window shape: {window.shape}")
        
        # Test converting to list for JSON serialization
        try:
            X_list = window.tolist()
            print(f"Converted to list: {len(X_list)} rows x {len(X_list[0])} cols")
            
            # Test metadata construction
            metadata = {
                'synced_samples': n_synced,
                'window_length': len(window),
                'feature_count': window.shape[1],
                'timestamp': '2026-10-24',
                'elapsed_s': 0.1,
            }
            
            from src.data.feature_engine import PhysicalFeatureCalculator, WeatherClassifier
            phys_calc = PhysicalFeatureCalculator()
            weather_cls = WeatherClassifier()
            
            irr_data = window[:, 6].copy()  # irradiance_obs (8 列窗口, 列号 6)
            weather_idx = weather_cls.classify_by_variance(irr_data)
            weather_names = {0: 'Sunny', 1: 'Cloudy', 2: 'Rainy'}
            metadata['weather_scenario'] = weather_names.get(weather_idx, 'Unknown')
            
            trend_info = phys_calc.analyze_irradiance_trend(window.tolist())
            metadata['irradiance_trend'] = trend_info
            
            print(f"\nFull metadata: {metadata}")
            print("\n✓ ALL TESTS PASSED!")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"\n✗ Error in JSON conversion: {e}")
