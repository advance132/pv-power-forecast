import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

# -*- coding: utf-8 -*-
"""阶段二全量训练: 超短期 + 短期两条路线, 全量窗口 (不再随机采样)

超短期 (ultra_short): horizon=4 (1h), 6 特征 (含 irradiance_obs, MDPI 已去 pressure)
短期   (short_term):  horizon=16 (4h), 5 特征 (仅预报量, 无 irradiance_obs)

输出:
- models/saved/station1_<model>_ultra_short.pt / _short_term.pt
- outputs/results/station1_ultra_short_results.json / station1_short_term_results.json
- outputs/logs/phase2_full.log
"""
import sys, os, json, time, argparse
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import torch

BASE = _ROOT
sys.path.insert(0, BASE)
from src.models.cnn_bilstm import build_model
from src.utils.trainer import Trainer

MODELS = ['CNN-BiLSTM', 'LSTM', 'BiLSTM', 'CNN-LSTM', 'GRU']
SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--routes', nargs='+', default=['ultra', 'short'])
    ap.add_argument('--epochs-ultra', type=int, default=30)
    ap.add_argument('--epochs-short', type=int, default=24)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--models', type=str, default='',
                    help='逗号分隔的模型名子集, 缺省时训练全部 5 个')
    args = ap.parse_args()

    model_list = (MODELS if not args.models.strip()
                  else [m.strip() for m in args.models.split(',')])

    threads = args.threads if args.threads > 0 else os.cpu_count() or 8
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f'[config] threads={threads} batch={args.batch} lr={args.lr} '
          f'patience={args.patience} models={model_list}')

    LOG = os.path.join(BASE, 'outputs', 'logs', 'phase2_full.log')
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    os.makedirs(os.path.join(BASE, 'models', 'saved'), exist_ok=True)
    os.makedirs(os.path.join(BASE, 'outputs', 'results'), exist_ok=True)
    log_f = open(LOG, 'w', encoding='utf-8')

    def log(msg, tee=True):
        log_f.write(str(msg) + '\n')
        log_f.flush()
        if tee:
            print(msg)

    routes = {
        'ultra': {
            'pkl': 'station1_windows.pkl',
            'horizon': 4,
            'epochs': args.epochs_ultra,
            'tag': 'ultra_short',
            'label': '超短期 (1h, 含实测辐照度)',
        },
        'short': {
            'pkl': 'station1_windows_short.pkl',
            'horizon': 16,
            'epochs': args.epochs_short,
            'tag': 'short_term',
            'label': '短期 (4h, 仅预报量)',
        },
    }

    all_results = {}
    for route_name in args.routes:
        cfg = routes[route_name]
        log(f'\n{"="*70}\nROUTE: {cfg["label"]}  (horizon={cfg["horizon"]})\n{"="*70}')
        pkl = os.path.join(BASE, 'data', 'features', cfg['pkl'])
        with open(pkl, 'rb') as f:
            data = pickle_load(f)
        scaler = data['scalers']['power']
        Xtr = data['X_train'].astype(np.float32)
        ytr = data['y_train'][:, :cfg['horizon']].astype(np.float32)
        Xva = data['X_val'].astype(np.float32)
        yva = data['y_val'][:, :cfg['horizon']].astype(np.float32)
        Xte = data['X_test'].astype(np.float32)
        yte = data['y_test'][:, :cfg['horizon']].astype(np.float32)
        log(f'data: train={Xtr.shape} val={Xva.shape} test={Xte.shape} '
            f'input={Xtr.shape[2]}')

        route_results = {}
        for name in model_list:
            log(f'\n  [{name}] training (full data, up to {cfg["epochs"]} epochs)...')
            t0 = time.time()
            m = build_model(name, input_size=Xtr.shape[2], horizon=cfg['horizon'])
            trainer = Trainer(m, device='cpu',
                              save_dir=os.path.join(BASE, 'models', 'saved'),
                              random_seed=SEED)
            trainer.train(Xtr, ytr, Xva, yva,
                          batch_size=args.batch, epochs=cfg['epochs'],
                          lr=args.lr, weight_decay=1e-5,
                          patience=args.patience, step_verbose=5)
            dt = time.time() - t0
            evals, _, _ = trainer.evaluate(Xte, yte, scaler=scaler)
            o = evals['overall']
            log(f'    [{name}] {dt/60:.1f}min | best_epoch={trainer.best_epoch} | '
                f'RMSE={o["RMSE"]:.4f} MAE={o["MAE"]:.4f} R2={o["R2"]:.4f} '
                f'MAPE={o["MAPE"]:.2f}%')
            ckpt = os.path.join(BASE, 'models', 'saved',
                                f'station1_{name}_{cfg["tag"]}.pt')
            trainer.save(ckpt)
            log(f'    saved: {ckpt}')
            route_results[name] = {
                'overall': {k: float(v) for k, v in o.items()},
                'best_epoch': int(trainer.best_epoch),
                'best_val_loss': float(trainer.best_val_loss),
                'train_time_min': round(dt / 60, 1),
            }
            if 'stepwise' in evals:
                route_results[name]['stepwise'] = [
                    {k: float(v) for k, v in sm.items()}
                    for sm in evals['stepwise']]

        res_path = os.path.join(BASE, 'outputs', 'results',
                                f'station1_{cfg["tag"]}_results.json')
        with open(res_path, 'w', encoding='utf-8') as f:
            json.dump(route_results, f, indent=2, ensure_ascii=False)
        log(f'\n  saved results: {res_path}')
        all_results[route_name] = route_results

    # 汇总对比表
    log('\n' + '=' * 70)
    log('FINAL COMPARISON (全量训练)')
    log('=' * 70)
    for route_name in args.routes:
        cfg = routes[route_name]
        log(f'\n[{cfg["label"]}]')
        log(f'  {"Model":<15s} {"RMSE":>10s} {"MAE":>10s} {"R2":>10s} {"MAPE":>10s}')
        for name in model_list:
            m = all_results[route_name][name]['overall']
            log(f'  {name:<15s} {m["RMSE"]:>10.4f} {m["MAE"]:>10.4f} '
                f'{m["R2"]:>10.4f} {m["MAPE"]:>10.2f}')

    log('\nPhase 2 full training complete.')
    log_f.close()


def pickle_load(f):
    import pickle
    return pickle.load(f)


if __name__ == '__main__':
    main()
