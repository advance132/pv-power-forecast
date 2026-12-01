import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

# -*- coding: utf-8 -*-
"""MDPI 6 特征管线 — 本地小样本冒烟训练 (端到端自检)

目的 (本机不做全量训练, 全量训练在 Kaggle GPU 云端执行):
从 data/features/station1_windows.pkl 采样 (train 2000 / val 500 / test 500),
用与正式训练一致的超参 (batch=128, lr=1e-3, weight_decay=1e-5, patience=8, seed=42)
训练 CNN-BiLSTM 与 GRU 各 2 个 epoch, 走 src/utils/trainer + src/utils/metrics,
并验证:
  1. X 特征数 == 6
  2. 模型按正式保存格式 (trainer.save: {'model_state_dict': ...}) 可存
  3. 按 src/data/predict_service.py 的加载方式 (从 checkpoint 首卷积权重推导 in_ch) 可载
  4. 测试集 RMSE/MAE 为合理数值

模型存到 models/saved/smoke/ (不占用正式模型名 station1_*_ultra_short.pt)。
"""
import sys, os, pickle
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import torch
import torch.nn as nn

BASE = _ROOT
sys.path.insert(0, BASE)
from src.models.cnn_bilstm import build_model
from src.utils.trainer import Trainer
from src.utils.metrics import compute_all_metrics

LOG = os.path.join(BASE, 'outputs', 'logs', 'smoke_train_mdpi.log')
SAVE_DIR = os.path.join(BASE, 'models', 'saved', 'smoke')
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LOG), exist_ok=True)

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(4)


class Tee:
    def __init__(self, *files):
        self.files = files
    def write(self, data):
        for f in self.files:
            f.write(data); f.flush()
    def flush(self):
        for f in self.files:
            f.flush()


log_f = open(LOG, 'w', encoding='utf-8')
sys.stdout = Tee(sys.stdout, log_f)


def sample_arr(a, n, seed=SEED):
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(a), min(n, len(a)), replace=False)
    return a[idx].astype(np.float32)


def main():
    print('=' * 64)
    print('Smoke train (MDPI 6 features) — local end-to-end sanity check')
    print('=' * 64)

    # ---- 1. 加载窗口数据并采样 ----
    with open(os.path.join(BASE, 'data', 'features',
                           'station1_windows.pkl'), 'rb') as f:
        data = pickle.load(f)
    scaler_power = data['scalers']['power']

    Xtr = sample_arr(data['X_train'], 2000)
    ytr = sample_arr(data['y_train'][:, :4], 2000)
    Xva = sample_arr(data['X_val'], 500)
    yva = sample_arr(data['y_val'][:, :4], 500)
    Xte = sample_arr(data['X_test'], 500)
    yte = sample_arr(data['y_test'][:, :4], 500)

    # ---- 2. 断言特征数 == 6 ----
    n_feat = Xtr.shape[2]
    print(f'  X_train sample: {Xtr.shape}, X_val: {Xva.shape}, X_test: {Xte.shape}')
    assert n_feat == 6, f'FATAL: X 特征数={n_feat}, 期望 6'
    print(f'  [ASSERT] X.shape[2] == {n_feat} == 6  OK')

    results = {}
    for name in ['CNN-BiLSTM', 'GRU']:
        print(f'\n{"─"*64}')
        print(f'  [{name}] smoke train (epochs=2, batch=128, lr=1e-3, '
              f'weight_decay=1e-5, patience=8)')
        print(f'{"─"*64}')
        model = build_model(name, input_size=n_feat, horizon=4)
        n_params = sum(p.numel() for p in model.parameters())
        print(f'  params: {n_params:,}')

        trainer = Trainer(model, device='cpu', save_dir=SAVE_DIR,
                          random_seed=SEED)
        trainer.train(Xtr, ytr, Xva, yva,
                      batch_size=128, epochs=2, lr=1e-3,
                      weight_decay=1e-5, patience=8,
                      loss_fn=nn.MSELoss(), step_verbose=1)

        # 评估 (标准化空间指标)
        evals_scaled, _, _ = trainer.evaluate(Xte, yte, scaler=None)
        print(f'  test (scaled space): RMSE={evals_scaled["overall"]["RMSE"]:.4f} '
              f'MAE={evals_scaled["overall"]["MAE"]:.4f} '
              f'R2={evals_scaled["overall"]["R2"]:.4f}')

        # 物理量纲指标 (按 power scaler 手工反标准化, 与 trainer 反标准化等价)
        pm, ps = float(scaler_power.mean_[0]), float(scaler_power.scale_[0])
        evals, y_true, y_pred = trainer.evaluate(Xte, yte, scaler=None)
        phys = compute_all_metrics(y_true * ps + pm, y_pred * ps + pm)
        print(f'  test (physical kW):  RMSE={phys["RMSE"]:.2f} '
              f'MAE={phys["MAE"]:.2f} R2={phys["R2"]:.4f} MAPE={phys["MAPE"]:.2f}%')
        assert phys['RMSE'] > 0 and not np.isnan(phys['RMSE']), 'RMSE 异常'

        # ---- 3. 按正式格式保存 ----
        ckpt_name = f'smoke_{name}_ultra_short.pt'
        save_path = trainer.save(ckpt_name)
        print(f'  saved: {save_path}')

        # ---- 4. 按 predict_service.load_model 方式回载 (从 checkpoint 推导 in_ch) ----
        # predict_service 从首卷积权重 [out, in, kernel] 推导 in_ch (CNN 模型);
        # 纯 GRU/LSTM 无卷积层, 回退到 weight_ih_l0 [gates*hidden, input_size] 推导
        ckpt = torch.load(save_path, map_location='cpu', weights_only=True)
        state_dict = ckpt['model_state_dict']
        first_conv = None
        for k in state_dict.keys():
            if 'weight' in k and len(state_dict[k].shape) == 3:
                first_conv = state_dict[k]
                break
        if first_conv is not None:
            out_ch, in_ch, _ = first_conv.shape
        else:
            in_ch = state_dict['gru.weight_ih_l0'].shape[1]
        assert in_ch == n_feat == 6, f'checkpoint in_ch={in_ch} != 6'
        reloaded = build_model(name, input_size=in_ch, horizon=4)
        reloaded.load_state_dict(state_dict)
        reloaded.eval()
        with torch.no_grad():
            out = reloaded(torch.FloatTensor(Xte[:1]))
        print(f'  reload OK: in_ch={in_ch} (from checkpoint), '
              f'forward output shape={tuple(out.shape)}')

        results[name] = {'rmse_phys': phys['RMSE'], 'mae_phys': phys['MAE'],
                         'r2': phys['R2'], 'ckpt': save_path}

    print(f'\n{"="*64}')
    print('SMOKE TRAIN PASSED')
    print(f'{"="*64}')
    for k, v in results.items():
        print(f'  {k}: RMSE={v["rmse_phys"]:.2f} kW, MAE={v["mae_phys"]:.2f} kW, '
              f'R2={v["r2"]:.4f}')
    log_f.close()


if __name__ == '__main__':
    main()
