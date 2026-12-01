# -*- coding: utf-8 -*-
import torch
p = r"models\saved\station1_CNN-BiLSTM_ultra_short.pt"
obj = torch.load(p, map_location="cpu", weights_only=False)
print("top type:", type(obj))
if isinstance(obj, dict):
    for k, v in obj.items():
        print(f"  key={k!r}  type={type(v)}")
        if isinstance(v, dict):
            items = list(v.items())
            print(f"    dict len={len(items)}, first 6 entries:")
            for kk, vv in items[:6]:
                print(f"      {kk!r} -> {type(vv)} {getattr(vv, 'shape', '')}")
