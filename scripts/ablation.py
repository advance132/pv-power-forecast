"""消融实验: 去 CNN、去双向
评估 CNN 模块和双向结构的独立贡献
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import pickle
import json
import numpy as np
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.models.cnn_bilstm import (CNNBiLSTM, BiLSTMModel, CNNLSTMModel,
                                    build_model)
from src.utils.trainer import Trainer
from src.utils.metrics import compute_all_metrics, print_metrics

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_DIR = os.path.join(BASE_DIR, 'data', 'features')
MODELS_DIR = os.path.join(BASE_DIR, 'models', 'saved')
RESULTS_DIR = os.path.join(BASE_DIR, 'outputs', 'results')
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

RANDOM_SEED = 42
DEVICE = 'cpu'
STATION_ID = 1

TRAIN_CONFIG = {
    'batch_size': 64, 'epochs': 100, 'lr': 1e-3,
    'weight_decay': 1e-5, 'patience': 15,
}


def main():
    print('=' * 60)
    print('Phase 2: Ablation Study')
    print('=' * 60)

    # 加载数据
    data_path = os.path.join(FEATURES_DIR, f'station{STATION_ID}_windows.pkl')
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    scaler = data['scalers']['power']

    X_train = data['X_train'].astype(np.float32)
    y_train = data['y_train'][:, :4].astype(np.float32)  # horizon=4
    X_val = data['X_val'].astype(np.float32)
    y_val = data['y_val'][:, :4].astype(np.float32)
    X_test = data['X_test'].astype(np.float32)
    y_test = data['y_test'][:, :4].astype(np.float32)

    print(f'Data: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}')

    # ---- 消融实验定义 ----
    # 1. 完整 CNN-BiLSTM (基准)
    # 2. 去 CNN (纯 BiLSTM)
    # 3. 去双向 (CNN-LSTM)
    # 4. LSTM (全去)

    ablation_configs = {
        'CNN-BiLSTM': {
            'desc': '完整模型 (基准)',
            'model': build_model('CNN-BiLSTM', input_size=6, horizon=4),
        },
        'BiLSTM (-CNN)': {
            'desc': '去除 CNN 模块, 仅保留 BiLSTM',
            'model': build_model('BiLSTM', input_size=6, horizon=4),
        },
        'CNN-LSTM (-Bi)': {
            'desc': '去除双向结构, 仅保留 CNN + 单向 LSTM',
            'model': build_model('CNN-LSTM', input_size=6, horizon=4),
        },
        'LSTM (-ALL)': {
            'desc': '去除 CNN 与双向, 纯 LSTM 基线',
            'model': build_model('LSTM', input_size=6, horizon=4),
        },
    }

    results = {}
    print(f'\n{"="*60}')
    print('Training ablation models...')
    print(f'{"="*60}')

    for name, cfg in ablation_configs.items():
        print(f'\n  [{name}] {cfg["desc"]}')
        n_params = sum(p.numel() for p in cfg['model'].parameters())
        print(f'  Parameters: {n_params:,}')

        trainer = Trainer(cfg['model'], device=DEVICE,
                          save_dir=MODELS_DIR, random_seed=RANDOM_SEED)

        trainer.train(X_train, y_train, X_val, y_val,
                      batch_size=TRAIN_CONFIG['batch_size'],
                      epochs=TRAIN_CONFIG['epochs'],
                      lr=TRAIN_CONFIG['lr'],
                      weight_decay=TRAIN_CONFIG['weight_decay'],
                      patience=TRAIN_CONFIG['patience'])

        # 评估
        evals, yt, yp = trainer.evaluate(X_test, y_test, scaler=scaler)
        results[name] = {
            'desc': cfg['desc'],
            'params': n_params,
            'metrics': evals,
            'best_epoch': trainer.best_epoch,
            'best_val_loss': float(trainer.best_val_loss),
        }

        trainer.save(f'ablation_{name}.pt')

    # ---- 输出消融对比表 ----
    print(f'\n{"="*60}')
    print('ABLATION RESULTS')
    print(f'{"="*60}')
    print(f'  {"Model":<20s} {"RMSE":>10s} {"MAE":>10s} '
          f'{"R²":>10s} {"Params":>10s}')
    print(f'  {"─"*20} {"─"*10} {"─"*10} {"─"*10} {"─"*10}')

    baseline_rmse = results['CNN-BiLSTM']['metrics']['overall']['RMSE']

    for name, r in results.items():
        m = r['metrics']['overall']
        delta_rmse = m['RMSE'] - baseline_rmse
        delta_str = f'+{delta_rmse:.4f}' if delta_rmse > 0 else f'{delta_rmse:.4f}'
        print(f'  {name:<20s} {m["RMSE"]:>10.4f} {m["MAE"]:>10.4f} '
              f'{m["R2"]:>10.4f} {r["params"]:>10,}')

    # 计算贡献
    print(f'\n  Contribution Analysis:')
    cnn_r = results['BiLSTM (-CNN)']['metrics']['overall']
    bilstm_r = results['CNN-LSTM (-Bi)']['metrics']['overall']
    full_r = results['CNN-BiLSTM']['metrics']['overall']

    cnn_gain = cnn_r['RMSE'] - full_r['RMSE']
    bi_gain = bilstm_r['RMSE'] - full_r['RMSE']
    print(f'    CNN contribution (ΔRMSE):      {cnn_gain:.4f} ')
    print(f'    Bidirectional contribution:     {bi_gain:.4f} ')
    print(f'    Combined improvement:           {cnn_gain + bi_gain:.4f}')

    # 保存
    save_path = os.path.join(RESULTS_DIR, 'ablation_results.json')
    serializable = {}
    for name, r in results.items():
        serializable[name] = {
            'desc': r['desc'],
            'params': r['params'],
            'best_epoch': r['best_epoch'],
            'best_val_loss': r['best_val_loss'],
            'metrics': {k: float(v) for k, v in r['metrics']['overall'].items()},
        }
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f'\n  Results saved: {save_path}')
    print('Done.')


if __name__ == '__main__':
    main()