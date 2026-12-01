"""功率预测模型训练与基线对比
训练 CNN-BiLSTM 主模型 + LSTM / BiLSTM / CNN-LSTM / GRU 四个基线
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import pickle
import json
import time
import numpy as np
import torch
import torch.nn as nn

# 添加 src 到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.models.cnn_bilstm import build_model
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
STATION_ID = 1  # 主场站

# 训练参数
TRAIN_CONFIG = {
    'batch_size': 64,
    'epochs': 100,
    'lr': 1e-3,
    'weight_decay': 1e-5,
    'patience': 15,
}

# 预测路线 (MDPI 6 特征, 已去 pressure; 列序与 pkl 窗口一致:
#  NORM=[irradiance_fcst, wind_speed, temperature, humidity] + RAW=[wind_dir, irradiance_obs])
ROUTES = {
    'ultra_short': {
        'horizon': 4,       # 1h (4 x 15min)
        'feature_cols': ['irradiance_fcst', 'wind_speed', 'temperature',
                         'humidity', 'wind_dir', 'irradiance_obs'],
    },
    'short_term': {
        'horizon': 16,      # 4h (16 x 15min)
        'feature_cols': ['irradiance_fcst', 'wind_speed', 'temperature',
                         'humidity', 'wind_dir'],
        # 短期不可用 irradiance_obs (未来实测不可得); MDPI 无 pressure
    },
}


def load_station_data(station_id):
    """加载预处理后的窗口数据"""
    path = os.path.join(FEATURES_DIR, f'station{station_id}_windows.pkl')
    with open(path, 'rb') as f:
        data = pickle.load(f)
    return data


def train_single_model(model_name, X_train, y_train, X_val, y_val,
                       model_dir, config, route_name='ultra_short'):
    """训练单个模型"""
    print(f'\n  {"─"*45}')
    print(f'  Model: {model_name}  |  Route: {route_name}')
    print(f'  {"─"*45}')

    input_size = X_train.shape[2]
    horizon = y_train.shape[1]
    model = build_model(model_name, input_size=input_size, horizon=horizon)

    trainer = Trainer(model, device=DEVICE,
                      save_dir=model_dir, random_seed=RANDOM_SEED)

    result = trainer.train(
        X_train, y_train, X_val, y_val,
        batch_size=config['batch_size'],
        epochs=config['epochs'],
        lr=config['lr'],
        weight_decay=config['weight_decay'],
        patience=config['patience'],
        loss_fn=nn.MSELoss(),
    )

    # 保存模型
    save_path = trainer.save(f'{model_name}_{route_name}.pt')
    print(f'  Best epoch: {trainer.best_epoch}, '
          f'Best val loss: {trainer.best_val_loss:.6f}')
    print(f'  Model saved: {save_path}')

    return trainer, result


def evaluate_all_models(trainers, data, route_name, scaler):
    """对所有模型统一评估"""
    X_test = data['X_test']
    y_test = data['y_test']

    # 只使用该路线需要的特征列
    feature_idx = ROUTES[route_name]['feature_idx']

    results = {}
    print(f'\n{"="*60}')
    print(f'Evaluation: {route_name}  (Station {STATION_ID})')
    print(f'{"="*60}')

    for name, trainer in trainers.items():
        evals, y_true, y_pred = trainer.evaluate(
            X_test[..., feature_idx], y_test, scaler=scaler)
        results[name] = evals

        print(f'\n  [{name}]')
        print_metrics(evals['overall'], prefix='    ')
        if 'stepwise' in evals:
            for h, sm in enumerate(evals['stepwise']):
                print(f'    ── Step {h+1} (t+{(h+1)*15}min) ──')
                print_metrics(sm, prefix='      ')

    return results


def main():
    print('=' * 60)
    print('Phase 2: PV Power Prediction — Model Training & Comparison')
    print('=' * 60)

    # 加载数据
    print(f'\nLoading Station {STATION_ID} data...')
    data = load_station_data(STATION_ID)
    scaler = data['scalers']['power']
    print(f'  X_train: {data["X_train"].shape}')
    print(f'  X_val:   {data["X_val"].shape}')
    print(f'  X_test:  {data["X_test"].shape}')

    model_names = ['CNN-BiLSTM', 'LSTM', 'BiLSTM', 'CNN-LSTM', 'GRU']
    all_results = {}

    for route_name, route_cfg in ROUTES.items():
        print(f'\n{"#"*60}')
        print(f'# Route: {route_name.upper()}  '
              f'(horizon={route_cfg["horizon"]} steps = '
              f'{route_cfg["horizon"]*15}min)')
        print(f'# Features: {route_cfg["feature_cols"]}')
        print(f'{"#"*60}')

        # 确定特征列索引 (与 pkl 窗口列序一致: NORM+RAW, 6 特征)
        all_cols = ['irradiance_fcst', 'wind_speed', 'temperature',
                    'humidity', 'wind_dir', 'irradiance_obs']
        feature_idx = [all_cols.index(c) for c in route_cfg['feature_cols']]
        ROUTES[route_name]['feature_idx'] = feature_idx

        # 选取特征子集 + 对应 horizon
        horizon = route_cfg['horizon']
        X_train = data['X_train'][..., feature_idx].astype(np.float32)
        y_train = data['y_train'][:, :horizon].astype(np.float32)
        X_val = data['X_val'][..., feature_idx].astype(np.float32)
        y_val = data['y_val'][:, :horizon].astype(np.float32)

        print(f'  X_train: {X_train.shape}, y_train: {y_train.shape}')

        # 训练所有模型
        route_dir = os.path.join(MODELS_DIR, f'station{STATION_ID}_{route_name}')
        os.makedirs(route_dir, exist_ok=True)
        trainers = {}

        for name in model_names:
            trainer, train_result = train_single_model(
                name, X_train, y_train, X_val, y_val,
                route_dir, TRAIN_CONFIG, route_name)
            trainers[name] = trainer

        # 统一评估
        results = evaluate_all_models(trainers, data, route_name, scaler)
        all_results[route_name] = results

        # 保存数值结果
        res_path = os.path.join(RESULTS_DIR,
                                f'station{STATION_ID}_{route_name}_results.json')
        # 转换 numpy → float
        serializable = {}
        for model_name, evals in results.items():
            serializable[model_name] = {
                'overall': {k: float(v) if hasattr(v, 'item') else v
                            for k, v in evals['overall'].items()}
            }
            if 'stepwise' in evals:
                serializable[model_name]['stepwise'] = [
                    {k: float(v) if hasattr(v, 'item') else v
                     for k, v in sm.items()}
                    for sm in evals['stepwise']
                ]
        with open(res_path, 'w', encoding='utf-8') as f:
            json.dump(serializable, f, indent=2, ensure_ascii=False)
        print(f'\n  Results saved: {res_path}')

    # 汇总对比表
    print(f'\n{"="*60}')
    print('FINAL COMPARISON TABLE')
    print(f'{"="*60}')

    for route_name in ROUTES:
        print(f'\n  [{route_name.upper()}]')
        print(f'  {"Model":<15s} {"RMSE":>10s} {"MAE":>10s} {"R²":>10s} {"MAPE":>10s}')
        print(f'  {"─"*15} {"─"*10} {"─"*10} {"─"*10} {"─"*10}')
        for name in model_names:
            m = all_results[route_name][name]['overall']
            print(f'  {name:<15s} {m["RMSE"]:>10.4f} {m["MAE"]:>10.4f} '
                  f'{m["R2"]:>10.4f} {m["MAPE"]:>10.1f}')

    print('\nDone. Phase 2 training complete.')


if __name__ == '__main__':
    main()