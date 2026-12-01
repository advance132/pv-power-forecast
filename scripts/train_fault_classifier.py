"""故障分类可行性实验
- 阻断辐照度捷径 (仅 irr >= 600 子集评估)
- 类别权重处理不均衡
- 报告宏平均 F1 + 每类召回
- 阴影遮挡单独分析
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import pickle
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.metrics import (classification_report, f1_score, recall_score,
                              precision_score, confusion_matrix)
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_DIR = os.path.join(BASE_DIR, 'data', 'features')
MODELS_DIR = os.path.join(BASE_DIR, 'models', 'saved')
RESULTS_DIR = os.path.join(BASE_DIR, 'outputs', 'results')
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

RANDOM_SEED = 42
DEVICE = 'cpu'
LABEL_NAMES = {0: 'Normal', 1: 'Short-Circuit', 2: 'Degradation',
                3: 'Open-Circuit', 4: 'Shadowing'}


class FaultClassifier(nn.Module):
    """故障分类器: MLP + 批归一化"""
    def __init__(self, input_dim, num_classes=5, hidden_dims=None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        layers = []
        in_dim = input_dim
        for hd in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hd),
                nn.BatchNorm1d(hd),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            in_dim = hd
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def load_fault_data():
    """加载预处理后的故障数据"""
    path = os.path.join(FEATURES_DIR, 'fault_data.pkl')
    with open(path, 'rb') as f:
        data = pickle.load(f)
    return data


def prepare_features(data, irradiance_threshold=None):
    """准备特征矩阵, 可选辐照度过滤"""
    X_train = data['X_train']
    y_train = data['y_train']
    X_test = data['X_test']
    y_test = data['y_test']
    feature_names = data['feature_names']

    # 特征列索引
    irr_idx = feature_names.index('irr')

    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 辐照度捷径阻断: 只在 irr >= threshold 上评估
    if irradiance_threshold is not None:
        train_mask = X_train[:, irr_idx] >= irradiance_threshold
        test_mask = X_test[:, irr_idx] >= irradiance_threshold

        X_train_scaled = X_train_scaled[train_mask]
        y_train = y_train[train_mask]
        X_test_scaled = X_test_scaled[test_mask]
        y_test = y_test[test_mask]

        print(f'  Irradiance >= {irradiance_threshold}: '
              f'train={len(X_train_scaled)}, test={len(X_test_scaled)}')

    # 排除 irr 特征 (防捷径) — 保留作为对照实验
    return (X_train_scaled, y_train, X_test_scaled, y_test,
            feature_names, scaler, irr_idx)


def compute_class_weights(y):
    """计算类别权重 (逆频率)"""
    classes, counts = np.unique(y, return_counts=True)
    weights = 1.0 / counts
    weights = weights / weights.sum() * len(classes)
    return dict(zip(classes, weights))


def train_classifier(X_train, y_train, X_val, y_val,
                     input_dim, num_classes=5,
                     class_weights_dict=None,
                     epochs=50, batch_size=256, lr=1e-3):
    """训练故障分类器"""
    torch.manual_seed(RANDOM_SEED)

    Xt = torch.FloatTensor(X_train)
    yt = torch.LongTensor(y_train)
    Xv = torch.FloatTensor(X_val)
    yv = torch.LongTensor(y_val)

    # 加权采样 (处理不均衡)
    if class_weights_dict is not None:
        sample_weights = np.array([class_weights_dict[int(c)] for c in y_train])
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights),
                                        replacement=True)
        train_loader = DataLoader(TensorDataset(Xt, yt),
                                  batch_size=batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(TensorDataset(Xt, yt),
                                  batch_size=batch_size, shuffle=True)

    val_loader = DataLoader(TensorDataset(Xv, yv),
                            batch_size=batch_size, shuffle=False)

    model = FaultClassifier(input_dim, num_classes)
    model.to(DEVICE)

    # 类别权重损失
    if class_weights_dict is not None:
        ce_weights = torch.FloatTensor(
            [class_weights_dict.get(c, 1.0) for c in range(num_classes)])
    else:
        ce_weights = None
    criterion = nn.CrossEntropyLoss(weight=ce_weights)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5)

    best_val_loss = float('inf')
    best_state = None
    patience = 10
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for Xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(Xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * Xb.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for Xb, yb in val_loader:
                logits = model(Xb)
                loss = criterion(logits, yb)
                val_loss += loss.item() * Xb.size(0)
        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return model


def evaluate_classifier(model, X_test, y_test):
    """评估分类模型"""
    model.eval()
    Xt = torch.FloatTensor(X_test)
    with torch.no_grad():
        logits = model(Xt)
        y_pred = logits.argmax(dim=1).numpy()

    y_true = y_test

    # 整体指标
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    weighted_f1 = f1_score(y_true, y_pred, average='weighted')
    accuracy = (y_pred == y_true).mean()

    # 每类指标
    per_class = {}
    for lbl in sorted(np.unique(y_true)):
        mask_true = y_true == lbl
        mask_pred = y_pred == lbl
        per_class[lbl] = {
            'name': LABEL_NAMES.get(lbl, f'Class_{lbl}'),
            'precision': precision_score(y_true, y_pred, labels=[lbl],
                                          average=None, zero_division=0)[0],
            'recall': recall_score(y_true, y_pred, labels=[lbl],
                                    average=None, zero_division=0)[0],
            'support': int(mask_true.sum()),
        }

    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred)

    return {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'per_class': per_class,
        'confusion_matrix': cm.tolist(),
        'y_pred': y_pred,
    }


def main():
    print('=' * 60)
    print('Phase 2: Fault Classification Feasibility Experiment')
    print('=' * 60)
    np.random.seed(RANDOM_SEED)

    # 加载数据
    data = load_fault_data()
    print(f'Loaded: {data["n_total"]} samples, '
          f'train={len(data["y_train"])}, test={len(data["y_test"])}')
    print(f'Features: {data["feature_names"]}')

    all_results = {}

    # ---- 实验 1: 完整特征 (含 irr) — 展示捷径风险 ----
    print(f'\n{"="*60}')
    print('Experiment 1: ALL features (含 irr) — 展示辐照度捷径')
    print(f'{"="*60}')
    X_tr, y_tr, X_te, y_te, feat_names, scaler, irr_idx = prepare_features(data)

    # 用训练集内部切分验证
    n_train = int(0.8 * len(X_tr))
    X_tr_sub, X_val_sub = X_tr[:n_train], X_tr[n_train:]
    y_tr_sub, y_val_sub = y_tr[:n_train], y_tr[n_train:]

    model1 = train_classifier(X_tr_sub, y_tr_sub, X_val_sub, y_val_sub,
                              input_dim=X_tr.shape[1], class_weights_dict=None)
    result1 = evaluate_classifier(model1, X_te, y_te)
    all_results['all_features'] = result1

    print(f'\n  Accuracy: {result1["accuracy"]:.4f}')
    print(f'  Macro F1: {result1["macro_f1"]:.4f}')
    print(f'  Per-class recall:')
    for lbl, info in result1['per_class'].items():
        print(f'    Class {lbl} ({info["name"]:>15s}): '
              f'recall={info["recall"]:.4f}, support={info["support"]}')

    # ---- 实验 2: 阻断辐照度捷径 (irr >= 600) ----
    print(f'\n{"="*60}')
    print('Experiment 2: irr >= 600 (阻断辐照度捷径)')
    print(f'{"="*60}')
    X_tr2, y_tr2, X_te2, y_te2, _, _, _ = prepare_features(data,
                                                             irradiance_threshold=600)

    n_train2 = int(0.8 * len(X_tr2))
    X_tr_sub2, X_val_sub2 = X_tr2[:n_train2], X_tr2[n_train2:]
    y_tr_sub2, y_val_sub2 = y_tr2[:n_train2], y_tr2[n_train2:]

    # 计算类别权重
    class_weights = compute_class_weights(y_tr_sub2)
    print(f'  Class weights: {class_weights}')

    model2 = train_classifier(X_tr_sub2, y_tr_sub2, X_val_sub2, y_val_sub2,
                              input_dim=X_tr2.shape[1],
                              class_weights_dict=class_weights)
    result2 = evaluate_classifier(model2, X_te2, y_te2)
    all_results['irr_ge_600'] = result2

    print(f'\n  Accuracy: {result2["accuracy"]:.4f}')
    print(f'  Macro F1: {result2["macro_f1"]:.4f}')
    print(f'  Per-class recall:')
    for lbl, info in result2['per_class'].items():
        print(f'    Class {lbl} ({info["name"]:>15s}): '
              f'recall={info["recall"]:.4f}, support={info["support"]}')

    # ---- 实验 3: 排除 irr 特征 ----
    print(f'\n{"="*60}')
    print('Experiment 3: 移除 irr 特征 (全部子集)')
    print(f'{"="*60}')
    non_irr_indices = [i for i, name in enumerate(feat_names) if name != 'irr']
    X_tr3 = data['X_train'][:, non_irr_indices]
    y_tr3 = data['y_train']
    X_te3 = data['X_test'][:, non_irr_indices]
    y_te3 = data['y_test']

    scaler3 = StandardScaler()
    X_tr3 = scaler3.fit_transform(X_tr3)
    X_te3 = scaler3.transform(X_te3)

    n_train3 = int(0.8 * len(X_tr3))
    X_tr_sub3, X_val_sub3 = X_tr3[:n_train3], X_tr3[n_train3:]
    y_tr_sub3, y_val_sub3 = y_tr3[:n_train3], y_tr3[n_train3:]

    cw3 = compute_class_weights(y_tr_sub3)
    model3 = train_classifier(X_tr_sub3, y_tr_sub3, X_val_sub3, y_val_sub3,
                              input_dim=X_tr3.shape[1],
                              class_weights_dict=cw3)
    result3 = evaluate_classifier(model3, X_te3, y_te3)
    all_results['no_irr'] = result3

    print(f'\n  Accuracy: {result3["accuracy"]:.4f}')
    print(f'  Macro F1: {result3["macro_f1"]:.4f}')
    print(f'  Per-class recall:')
    for lbl, info in result3['per_class'].items():
        print(f'    Class {lbl} ({info["name"]:>15s}): '
              f'recall={info["recall"]:.4f}, support={info["support"]}')

    # ---- 汇总对比 ----
    print(f'\n{"="*60}')
    print('FAULT CLASSIFICATION SUMMARY')
    print(f'{"="*60}')
    print(f'  {"Experiment":<25s} {"Acc":>8s} {"Macro-F1":>10s} '
          f'{"W-F1":>10s}')
    print(f'  {"─"*25} {"─"*8} {"─"*10} {"─"*10}')
    for exp_name, r in all_results.items():
        print(f'  {exp_name:<25s} {r["accuracy"]:>8.4f} '
              f'{r["macro_f1"]:>10.4f} {r["weighted_f1"]:>10.4f}')

    # 阴影遮挡单独说明
    print(f'\n  Shadowing (Class 4) — separate analysis:')
    for exp_name, r in all_results.items():
        if 4 in r['per_class']:
            s = r['per_class'][4]
            print(f'    {exp_name:<25s} recall={s["recall"]:.4f} '
                  f'support={s["support"]}')

    # 保存
    save_path = os.path.join(RESULTS_DIR, 'fault_classification_results.json')
    serializable = {}
    for exp_name, r in all_results.items():
        serializable[exp_name] = {
            'accuracy': float(r['accuracy']),
            'macro_f1': float(r['macro_f1']),
            'weighted_f1': float(r['weighted_f1']),
            'per_class': {str(k): {kk: (float(vv) if not isinstance(vv, int)
                                        else vv)
                                    for kk, vv in v.items()}
                           for k, v in r['per_class'].items()},
            'confusion_matrix': r['confusion_matrix'],
        }
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f'\n  Results saved: {save_path}')
    print('Done.')


if __name__ == '__main__':
    main()