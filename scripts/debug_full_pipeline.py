import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

"""Full pipeline debug to identify where feature route fails"""
import sys
sys.path.insert(0, _ROOT)

from flask import Flask, request, jsonify
app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///data/pv_decision.db'

from src.data.feature_engine import init_feature_pipeline, get_feature_pipeline
init_feature_pipeline(app.config)

print("=" * 60)
print("Full Feature Route Pipeline Debug")
print("=" * 60)

with app.test_request_context('/api/features/get/1'):
    print("\n1. Extracting hours_back from request args...")
    hours_back_str = request.args.get('hours_back')
    print(f"   hours_back_str={repr(hours_back_str)}")
    
    hours_back = None if hours_back_str is None else int(hours_back_str)
    print(f"   Computed hours_back={repr(hours_back)}")
    
    print("\n2. Getting feature pipeline...")
    pipe = get_feature_pipeline()
    print("   Pipeline retrieved successfully")
    
    print("\n3. Syncing data from database...")
    n_synced = pipe.window_mgr.sync_from_db(station_id=1, hours_back=hours_back)
    print(f"   sync_from_db returned: {n_synced} samples")
    
    if n_synced == 0:
        print("   ✗ FAILED: No samples synced!")
        print("\n   === DEBUG END — FAILURE ===")
        sys.exit(1)
    else:
        print("   ✓ Sync successful")
    
    print("\n4. Getting model input (window + metadata)...")
    input_data = pipe.get_model_input(station_id=1)
    
    if 'error' in input_data:
        print(f"   ✗ ERROR from get_model_input: {input_data['error']}")
        print("\n   === DEBUG END — FAILURE ===")
        sys.exit(1)
    else:
        print("   ✓ get_model_input succeeded")
        
        X = input_data['X']
        meta = input_data['metadata']
        print(f"   X shape: {X.shape}")
        print(f"   Meta keys: {list(meta.keys())}")
        
        print("\n5. Converting X to list for JSON serialization...")
        try:
            X_list = X.tolist()
            print(f"   ✓ Converted to list of {len(X_list)} rows")
            print(f"   First row (sample): length={len(X_list[0])}")
            
            print("\n6. Building response dictionary...")
            response_dict = {
                'success': True,
                'X': X_list,
                'metadata': meta,
            }
            print(f"   Response dict created with keys: {list(response_dict.keys())}")
            
            print("\n7. Calling jsonify()...")
            resp_json = jsonify(response_dict)
            print(f"   ✓ jsonify returned: type={type(resp_json)}, content_type={resp_json.content_type}")
            print(f"   Data length: {len(resp_json.data)} bytes")
            
            print("\n8. Serializing to string...")
            json_str = resp_json.get_data(as_text=True)
            import json as json_module
            parsed = json_module.loads(json_str)
            print(f"   ✓ Parsed back successfully")
            print(f"   Parsed success flag: {parsed['success']}")
            print(f"   X length in parsed: {len(parsed['X'])}")
            print(f"   Weather scenario: {parsed['metadata']['weather_scenario']}")
            
            print("\n=== ALL STEPS PASSED ===")
            
        except Exception as e:
            import traceback
            print(f"\n   ✗ Failed at step 5/6/7/8: {e}")
            traceback.print_exc()
            sys.exit(1)
