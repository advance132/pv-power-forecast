# -*- coding: utf-8 -*-
"""
A5: 按 MDPI 切换后的特征口径重新计算 5 模型 x 2 路线的可训练参数量。
- 超短期路线: input_size=6, horizon=4
- 短期路线:   input_size=5, horizon=16
并加载 models\\saved\\ 下 10 个 checkpoint, strict=True 校验 state_dict 形状。
"""
import os
import sys
import torch

sys.path.insert(0, r"src")
sys.path.insert(0, r"src\models")

from cnn_bilstm import build_model, MODEL_REGISTRY  # noqa: E402

# 旧审计参数量 (7 特征输入)
OLD_PARAMS_7FEAT = {
    "CNN-BiLSTM": 702276,
    "BiLSTM": 552260,
    "CNN-LSTM": 298820,
    "LSTM": 210756,
    "GRU": 160196,
}

ROUTES = [
    ("ultra_short", "超短期", 6, 4),
    ("short_term", "短期", 5, 16),
]

SAVED_DIR = r"models\saved"


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    print("=" * 90)
    print(f"torch version: {torch.__version__}")
    print("=" * 90)

    results = []  # rows: (model, route_cn, input_size, horizon, new_params, old_params, ckpt_ok)

    for model_name in MODEL_REGISTRY.keys():
        for route_key, route_cn, input_size, horizon in ROUTES:
            model = build_model(model_name, input_size=input_size, horizon=horizon)
            new_params = count_params(model)

            ckpt_path = os.path.join(SAVED_DIR, f"station1_{model_name}_{route_key}.pt")
            ckpt_ok = False
            sd_params = None
            load_err = ""
            try:
                obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if isinstance(obj, dict) and "model_state_dict" in obj:
                    sd = obj["model_state_dict"]
                elif isinstance(obj, dict) and "state_dict" in obj:
                    sd = obj["state_dict"]
                else:
                    sd = obj
                # 去掉可能的 module. 前缀
                sd_clean = {}
                for k, v in sd.items():
                    nk = k[len("module."):] if k.startswith("module.") else k
                    sd_clean[nk] = v
                missing, unexpected = model.load_state_dict(sd_clean, strict=False)
                # 严格比对
                strict_ok = (len(missing) == 0 and len(unexpected) == 0)
                ckpt_ok = strict_ok
                sd_params = sum(v.numel() for v in sd_clean.values())
                if not strict_ok:
                    load_err = f"missing={len(missing)}, unexpected={len(unexpected)}"
                    print(f"  [STRICT FAIL] {model_name}/{route_key}: {load_err}")
                    print(f"    missing[:5]={missing[:5]}")
                    print(f"    unexpected[:5]={unexpected[:5]}")
            except Exception as e:
                load_err = f"EXC: {e!r}"
                print(f"  [LOAD EXC] {model_name}/{route_key}: {load_err}")

            old = OLD_PARAMS_7FEAT[model_name]
            diff = new_params - old
            results.append((model_name, route_cn, input_size, horizon,
                            new_params, old, diff, ckpt_ok, sd_params, load_err))
            print(f"{model_name:12s} | {route_cn:4s} | in={input_size} h={horizon} "
                  f"| new={new_params:>9,d} | old={old:>9,d} | diff={diff:>+8,d} "
                  f"| strict={ckpt_ok} | sd_sum={sd_params}")

    print("=" * 90)
    n_pass = sum(1 for r in results if r[7])
    print(f"STRICT LOAD SUMMARY: {n_pass}/10 passed")
    return results


if __name__ == "__main__":
    main()
