"""第二阶段: 完整实验脚本 (优化版)
- 使用 Station3 (最小数据集, ~20K 训练窗口)
- CNN-BiLSTM + 4 基线对比
- 消融实验
- 故障分类实验
- 全部在 30 epoch 内完成, early stopping
"""
import sys
import os, pickle, json, time

# 同时写日志文件
LOG_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'outputs', 'logs', 'phase2.log')


class Tee:
    def __init__(self, *files):
        self.files = files
    def write(self, data):
        for f in self.files:
            f.write(data)
            f.flush()
    def flush(self):
        for f in self.files:
            f.flush()

log_f = open(LOG_FILE, 'w', encoding='utf-8')  # 'w' = overwrite
sys.stdout = Tee(sys.stdout, log_f)
import numpy as np
import torch
import torch.nn as nn

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from src.models.cnn_bilstm import build_model, MODEL_REGISTRY
from src.utils.trainer import Trainer

os.makedirs(os.path.join(BASE, 'models', 'saved'), exist_ok=True)
os.makedirs(os.path.join(BASE, 'outputs', 'results'), exist_ok=True)

CONFIG = {
    'station_id': 1,        # Station 1 (最大数据集, 但会采样)
    'batch_size': 128,
    'epochs': 15,
    'lr': 1e-3,
    'weight_decay': 1e-5,
    'patience': 7,
    'seed': 42,
    'max_train_samples': 3000,   # 采样 3000 条训练
    'max_val_samples': 1000,     # 采样 1000 条验证
    'max_test_samples': 1000,    # 采样 1000 条测试
}

torch.set_num_threads(8)  # 限制 CPU 线程


def load_data(station_id=1, max_train=None, max_val=None, max_test=None):
    """加载预处理数据, 可选采样"""
    path = os.path.join(BASE, 'data', 'features',
                        f'station{station_id}_windows.pkl')
    with open(path, 'rb') as f:
        d = pickle.load(f)

    Xt = d['X_train'].astype(np.float32)
    yt_full = d['y_train'].astype(np.float32)
    Xv = d['X_val'].astype(np.float32)
    yv_full = d['y_val'].astype(np.float32)
    Xe = d['X_test'].astype(np.float32)
    ye_full = d['y_test'].astype(np.float32)
    scaler = d['scalers']['power']

    # 可选采样加速
    np.random.seed(CONFIG['seed'])
    if max_train and max_train < len(Xt):
        idx = np.random.choice(len(Xt), max_train, replace=False)
        Xt, yt_full = Xt[idx], yt_full[idx]
    if max_val and max_val < len(Xv):
        idx = np.random.choice(len(Xv), max_val, replace=False)
        Xv, yv_full = Xv[idx], yv_full[idx]
    if max_test and max_test < len(Xe):
        idx = np.random.choice(len(Xe), max_test, replace=False)
        Xe, ye_full = Xe[idx], ye_full[idx]

    print(f'  Station {station_id}: '
          f'train={Xt.shape}, val={Xv.shape}, test={Xe.shape}')
    return Xt, yt_full, Xv, yv_full, Xe, ye_full, scaler


def run_experiments():
    """执行所有实验"""
    results = {}
    t_total = time.time()

    # ================================================================
    # 1. 主模型训练 + 基线对比 (超短期, horizon=4)
    # ================================================================
    print('=' * 60)
    print('EXPERIMENT 1: Main Model + Baselines (ultra-short, horizon=4)')
    print('=' * 60)

    Xt, yt_full, Xv, yv_full, Xe, ye_full, scaler = load_data(
        CONFIG['station_id'],
        CONFIG['max_train_samples'],
        CONFIG['max_val_samples'],
        CONFIG['max_test_samples'])
    yt = yt_full[:, :4].copy()
    yv = yv_full[:, :4].copy()
    ye = ye_full[:, :4].copy()

    model_names = ['CNN-BiLSTM', 'LSTM', 'BiLSTM', 'CNN-LSTM', 'GRU']
    power_trainers = {}
    power_results = {}

    for name in model_names:
        print(f'\n  [{name}] Training...')
        t0 = time.time()
        m = build_model(name, input_size=6, horizon=4)  # MDPI 6 特征 (去 pressure)
        trainer = Trainer(m, device='cpu',
                          save_dir=os.path.join(BASE, 'models', 'saved'),
                          random_seed=CONFIG['seed'])

        trainer.train(Xt, yt, Xv, yv,
                      batch_size=CONFIG['batch_size'],
                      epochs=CONFIG['epochs'],
                      lr=CONFIG['lr'],
                      weight_decay=CONFIG['weight_decay'],
                      patience=CONFIG['patience'],
                      step_verbose=5)

        elapsed = time.time() - t0
        evals, _, _ = trainer.evaluate(Xe, ye, scaler=scaler)
        power_trainers[name] = trainer
        power_results[name] = evals['overall']

        print(f'    Time: {elapsed:.1f}s | Best epoch: {trainer.best_epoch} | '
              f'RMSE: {evals["overall"]["RMSE"]:.4f} | '
              f'MAE: {evals["overall"]["MAE"]:.4f} | '
              f'R²: {evals["overall"]["R2"]:.4f}')

        trainer.save(f'station{CONFIG["station_id"]}_{name}_ultra_short.pt')

    results['power_baselines'] = {k: {kk: float(vv) for kk, vv in v.items()}
                                   for k, v in power_results.items()}

    # ================================================================
    # 2. 消融实验 (已有: CNN-BiLSTM, BiLSTM(-CNN), CNN-LSTM(-Bi), LSTM(-ALL))
    # ================================================================
    print('\n' + '=' * 60)
    print('EXPERIMENT 2: Ablation Study')
    print('=' * 60)

    ablation_map = {
        'CNN-BiLSTM':    'Full model (baseline)',
        'BiLSTM (-CNN)':  'Remove CNN, keep bidirectional',
        'CNN-LSTM (-Bi)': 'Remove bidirectional, keep CNN',
        'LSTM (-ALL)':    'Remove both CNN and bidirectional',
    }

    # 重用已有的结果
    ablation_results = {}
    for alias_name, model_key in [('CNN-BiLSTM', 'CNN-BiLSTM'),
                                    ('BiLSTM (-CNN)', 'BiLSTM'),
                                    ('CNN-LSTM (-Bi)', 'CNN-LSTM'),
                                    ('LSTM (-ALL)', 'LSTM')]:
        m = power_results[model_key]
        ablation_results[alias_name] = {
            'desc': ablation_map[alias_name],
            **{k: float(v) for k, v in m.items()}
        }
        print(f'  {alias_name:<18s} '
              f'RMSE={m["RMSE"]:.4f}  R²={m["R2"]:.4f}')

    # 贡献分析
    full_rmse = ablation_results['CNN-BiLSTM']['RMSE']
    cnn_contrib = ablation_results['BiLSTM (-CNN)']['RMSE'] - full_rmse
    bi_contrib = ablation_results['CNN-LSTM (-Bi)']['RMSE'] - full_rmse
    print(f'\n  CNN contribution (ΔRMSE):       {cnn_contrib:+.4f}')
    print(f'  Bidirectional contribution:      {bi_contrib:+.4f}')

    results['ablation'] = ablation_results

    # ================================================================
    # 3. 短期预测 (horizon=16, 不可用 irradiance_obs)
    # ================================================================
    print('\n' + '=' * 60)
    print('EXPERIMENT 3: Short-term Prediction (horizon=16, no irradiance_obs)')
    print('=' * 60)

    # 短期: 只用 5 个特征 (排除最后一列 irradiance_obs; MDPI 已去 pressure)
    # 6 特征窗口列序: [irr_fcst(0), wind_speed(1), temperature(2), humidity(3),
    #                 wind_dir(4), irradiance_obs(5)]
    # 注意: 预处理时 horizon=4, 所以只能预测 4 步
    short_feat_idx = [0, 1, 2, 3, 4]  # 前 5 列
    Xt_s = Xt[..., short_feat_idx].copy()
    Xv_s = Xv[..., short_feat_idx].copy()
    Xe_s = Xe[..., short_feat_idx].copy()
    # 短期 horizon 取可用步数 (min(16, yt_full.shape[1]))
    short_horizon = min(16, yt_full.shape[1])
    yt_s = yt_full[:, :short_horizon].copy()
    yv_s = yv_full[:, :short_horizon].copy()
    ye_s = ye_full[:, :short_horizon].copy()
    print(f'  Short-term horizon: {short_horizon} steps (no irradiance_obs)')

    short_results = {}
    for name in ['CNN-BiLSTM', 'LSTM']:  # 只训练两个代表性模型
        print(f'\n  [{name}] Training short-term...')
        t0 = time.time()
        m = build_model(name, input_size=5, horizon=short_horizon)  # 短期 5 特征
        trainer = Trainer(m, device='cpu',
                          save_dir=os.path.join(BASE, 'models', 'saved'),
                          random_seed=CONFIG['seed'])
        trainer.train(Xt_s, yt_s, Xv_s, yv_s,
                      batch_size=CONFIG['batch_size'],
                      epochs=CONFIG['epochs'],
                      lr=CONFIG['lr'],
                      weight_decay=CONFIG['weight_decay'],
                      patience=CONFIG['patience'],
                      step_verbose=5)
        elapsed = time.time() - t0
        evals, _, _ = trainer.evaluate(Xe_s, ye_s, scaler=scaler)
        short_results[name] = evals['overall']
        print(f'    Time: {elapsed:.1f}s | '
              f'RMSE: {evals["overall"]["RMSE"]:.4f} | '
              f'R²: {evals["overall"]["R2"]:.4f}')

        trainer.save(f'station{CONFIG["station_id"]}_{name}_short_term.pt')

    results['short_term'] = {k: {kk: float(vv) for kk, vv in v.items()}
                              for k, v in short_results.items()}

    # ================================================================
    # 4. 故障分类实验 (简化版, 仅验证可行性)
    # ================================================================
    print('\n' + '=' * 60)
    print('EXPERIMENT 4: Fault Classification')
    print('=' * 60)

    fault_path = os.path.join(BASE, 'data', 'features', 'fault_data.pkl')
    with open(fault_path, 'rb') as f:
        fd = pickle.load(f)

    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (f1_score, recall_score, classification_report)

    # 使用精简特征: 物理导出量 (电流差、电压比等)
    feat_names = fd['feature_names']
    # 取物理导出特征 (最后几个)
    derived_start = feat_names.index('voltage_ratio')
    use_indices = list(range(derived_start, len(feat_names)))
    print(f'  Using derived features: {[feat_names[i] for i in use_indices]}')

    X_fault_tr = fd['X_train'][:, use_indices]
    X_fault_te = fd['X_test'][:, use_indices]
    y_fault_tr = fd['y_train']
    y_fault_te = fd['y_test']

    scaler_f = StandardScaler()
    X_fault_tr = scaler_f.fit_transform(X_fault_tr)
    X_fault_te = scaler_f.transform(X_fault_te)

    # 辐照度过滤: 仅 irr >= 600
    irr_idx_feat = feat_names.index('irr')
    irr_tr = fd['X_train'][:, irr_idx_feat]
    irr_te = fd['X_test'][:, irr_idx_feat]

    mask_tr = irr_tr >= 600
    mask_te = irr_te >= 600
    X_fault_tr600 = X_fault_tr[mask_tr]
    y_fault_tr600 = y_fault_tr[mask_tr]
    X_fault_te600 = X_fault_te[mask_te]
    y_fault_te600 = y_fault_te[mask_te]
    print(f'  irr>=600: train={len(X_fault_tr600)}, test={len(X_fault_te600)}')

    # 训练 (采样加速)
    n_sample = min(50000, len(X_fault_tr600))
    if n_sample < len(X_fault_tr600):
        idx = np.random.choice(len(X_fault_tr600), n_sample, replace=False)
        X_sample, y_sample = X_fault_tr600[idx], y_fault_tr600[idx]
    else:
        X_sample, y_sample = X_fault_tr600, y_fault_tr600

    clf = LogisticRegression(max_iter=2000, class_weight='balanced',
                              random_state=42)
    clf.fit(X_sample, y_sample)
    y_pred = clf.predict(X_fault_te600)

    macro_f1 = f1_score(y_fault_te600, y_pred, average='macro')
    weighted_f1 = f1_score(y_fault_te600, y_pred, average='weighted')
    per_recall = recall_score(y_fault_te600, y_pred, average=None)

    label_names = {0: 'Normal', 1: 'Short', 2: 'Degrad', 3: 'Open', 4: 'Shadow'}
    fault_results = {
        'macro_f1': float(macro_f1),
        'weighted_f1': float(weighted_f1),
        'accuracy': float((y_pred == y_fault_te600).mean()),
        'per_class_recall': {label_names.get(i, str(i)): float(r)
                              for i, r in enumerate(per_recall)},
    }
    results['fault_classification'] = fault_results

    print(f'  Macro F1: {macro_f1:.4f}')
    print(f'  Per-class recall:')
    for i, r in enumerate(per_recall):
        print(f'    {label_names[i]:>10s}: {r:.4f}')

    # ================================================================
    # 最终汇总
    # ================================================================
    print('\n' + '=' * 60)
    print('FINAL SUMMARY')
    print('=' * 60)

    print('\n  [Power Prediction — Ultra-short (1h)]')
    print(f'  {"Model":<15s} {"RMSE":>10s} {"MAE":>10s} {"R²":>10s}')
    print(f'  {"─"*15} {"─"*10} {"─"*10} {"─"*10}')
    for name, m in power_results.items():
        print(f'  {name:<15s} {m["RMSE"]:>10.4f} {m["MAE"]:>10.4f} '
              f'{m["R2"]:>10.4f}')

    print('\n  [Short-term Prediction (4h)]')
    print(f'  {"Model":<15s} {"RMSE":>10s} {"MAE":>10s} {"R²":>10s}')
    for name, m in short_results.items():
        print(f'  {name:<15s} {m["RMSE"]:>10.4f} {m["MAE"]:>10.4f} '
              f'{m["R2"]:>10.4f}')

    print(f'\n  [Ablation Contribution]')
    print(f'  CNN contribution:      {cnn_contrib:+.4f} ΔRMSE')
    print(f'  Bidirectional contrib:  {bi_contrib:+.4f} ΔRMSE')

    print(f'\n  [Fault Classification (irr>=600)]')
    print(f'  Macro F1: {macro_f1:.4f}')

    # 保存
    total_elapsed = time.time() - t_total
    results['total_time_s'] = total_elapsed
    results['config'] = CONFIG

    save_path = os.path.join(BASE, 'outputs', 'results',
                             'phase2_all_results.json')
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f'\n  Results saved: {save_path}')
    print(f'  Total time: {total_elapsed:.1f}s ({total_elapsed/60:.1f}min)')
    print('Phase 2 complete!')
    log_f.close()


if __name__ == '__main__':
    try:
        run_experiments()
    finally:
        log_f.close()