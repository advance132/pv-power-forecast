import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

# -*- coding: utf-8 -*-
"""临时自检: Web 特征管道从新 MDPI DB 端到端读 6 特征窗口 (自检后可删)"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, _ROOT)
from src.data.feature_engine import FeaturePipeline

pipe = FeaturePipeline('sqlite:///data/pv_decision.db')
n = pipe.window_mgr.sync_from_db(1, hours_back=None)
print('synced rows:', n)

res = pipe.get_model_input(1)
if 'error' in res:
    print('ERROR:', res['error'])
else:
    X = res['X']
    print('X shape:', X.shape, '(expect [1,96,6])')
    md = res['metadata']
    print('weather:', md.get('weather_scenario'), '| window_end:', md.get('window_end_time'))
    print('raw_irradiance points:', len(md.get('raw_irradiance', [])),
          '| raw_power points:', len(md.get('raw_power', [])))
    print('irradiance_obs(last):', md.get('irradiance_obs'))
