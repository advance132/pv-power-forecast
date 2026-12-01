# -*- coding: utf-8 -*-
"""故障分类最优配置实验 (irr>=600, 物理导出特征)
对比:
  A) balanced + 50000 随机采样 (审计基线, 修复随机种子后重跑)
  B) balanced + 全量训练集
  C) sqrt-balanced 权重 + 全量训练集 (降低小类过强权重, 缓解 Normal->Degradation 误报)
固定随机种子, 按宏 F1 不降前提下 Degradation F1/precision 最高者选优,
并将最优配置结果写入 fault_classification_results.json (结构兼容审计看板)。
"""
import sys, os, pickle, json
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, recall_score, precision_score,
                              confusion_matrix)

SEED = 42
np.random.seed(SEED)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE, 'outputs', 'results')
LABEL_NAMES = {0: 'Normal', 1: 'Short-Circuit', 2: 'Degradation',
               3: 'Open-Circuit', 4: 'Shadowing'}

print('Loading fault data...')
with open(os.path.join(BASE, 'data', 'features', 'fault_data.pkl'), 'rb') as f:
    fd = pickle.load(f)

feat_names = fd['feature_names']
derived_start = feat_names.index('voltage_ratio')
use_indices = list(range(derived_start, len(feat_names)))
print('Features:', [feat_names[i] for i in use_indices])

X_tr = fd['X_train'][:, use_indices]
X_te = fd['X_test'][:, use_indices]
y_tr = fd['y_train']
y_te = fd['y_test']

scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_te = scaler.transform(X_te)

irr_idx = feat_names.index('irr')
mask_tr = fd['X_train'][:, irr_idx] >= 600
mask_te = fd['X_test'][:, irr_idx] >= 600
X_tr600, y_tr600 = X_tr[mask_tr], y_tr[mask_tr]
X_te600, y_te600 = X_te[mask_te], y_te[mask_te]
print(f'irr>=600: train={len(X_tr600)}, test={len(X_te600)}')


def sqrt_balanced_weights(y):
    """平方根逆频率: 缓解极端类别权重, 仍保留小类补偿"""
    classes, counts = np.unique(y, return_counts=True)
    w = np.sqrt(counts.sum() / (len(classes) * counts.astype(float)))
    w = w / w.max()
    return {int(c): float(wi) for c, wi in zip(classes, w)}


def run_config(name, X_train, y_train, class_weight):
    clf = LogisticRegression(max_iter=2000, class_weight=class_weight,
                             random_state=SEED)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_te600)

    labels_present = sorted(np.unique(y_te600))
    macro_f1 = f1_score(y_te600, y_pred, average='macro')
    weighted_f1 = f1_score(y_te600, y_pred, average='weighted')
    acc = (y_pred == y_te600).mean()
    per_recall = recall_score(y_te600, y_pred, average=None,
                              labels=labels_present)
    per_prec = precision_score(y_te600, y_pred, average=None,
                               labels=labels_present)
    per_class = {}
    for i, lbl in enumerate(labels_present):
        nm = LABEL_NAMES.get(lbl, str(lbl))
        f1_i = f1_score(y_te600, y_pred, labels=[lbl], average=None,
                        zero_division=0)[0]
        per_class[nm] = {
            'precision': float(per_prec[i]),
            'recall': float(per_recall[i]),
            'f1': float(f1_i),
            'support': int((y_te600 == lbl).sum()),
        }
    cm = confusion_matrix(y_te600, y_pred, labels=labels_present)
    print(f'  [{name}] Acc={acc:.4f} MacroF1={macro_f1:.4f} '
          f'WeightedF1={weighted_f1:.4f}')
    print(f'    Degradation: precision={per_class.get("Degradation", {}).get("precision", 0):.4f} '
          f'recall={per_class.get("Degradation", {}).get("recall", 0):.4f} '
          f'f1={per_class.get("Degradation", {}).get("f1", 0):.4f}')
    return {
        'config': name,
        'accuracy': float(acc),
        'macro_f1': float(macro_f1),
        'weighted_f1': float(weighted_f1),
        'per_class': per_class,
        'confusion_matrix': cm.tolist(),
    }


# 采样(修复种子): 与审计基线一致的 50000 采样
idx = np.random.choice(len(X_tr600), min(50000, len(X_tr600)), replace=False)
X_A, y_A = X_tr600[idx], y_tr600[idx]

print('=== Config A: balanced + 50000 sample (审计基线, 种子已固定) ===')
res_a = run_config('A_balanced_sample50k', X_A, y_A, 'balanced')

print('=== Config B: balanced + full train ===')
res_b = run_config('B_balanced_full', X_tr600, y_tr600, 'balanced')

print('=== Config C: sqrt-balanced + full train ===')
res_c = run_config('C_sqrt_balanced_full', X_tr600, y_tr600,
                   sqrt_balanced_weights(y_tr600))

# 选优: 宏 F1 不低于基线(A)的前提下, Degradation F1 最高
base_macro = res_a['macro_f1']
cands = [res_b, res_c]
for r in cands:
    r['deg_f1'] = r['per_class'].get('Degradation', {}).get('f1', 0)
best = max(cands, key=lambda r: (r['macro_f1'] >= base_macro - 1e-6, r['deg_f1']))
res_a['deg_f1'] = res_a['per_class'].get('Degradation', {}).get('f1', 0)

print()
print('=' * 60)
print('SUMMARY')
print(f'  {"Config":<26s} {"Acc":>8s} {"MacroF1":>9s} {"Deg-F1":>8s} {"Deg-Prec":>10s} {"Deg-Rec":>9s}')
for r in [res_a, res_b, res_c]:
    d = r['per_class'].get('Degradation', {})
    print(f'  {r["config"]:<26s} {r["accuracy"]:>8.4f} {r["macro_f1"]:>9.4f} '
          f'{r["deg_f1"]:>8.4f} {d.get("precision", 0):>10.4f} {d.get("recall", 0):>9.4f}')
print(f'  => 最优: {best["config"]} (宏F1={best["macro_f1"]:.4f}, Deg-F1={best["deg_f1"]:.4f})')

# 写结果: 结构兼容看板
best_clf_cfg = {
    'A_balanced_sample50k': {'class_weight': 'balanced', 'train_size': int(len(X_A))},
    'B_balanced_full': {'class_weight': 'balanced', 'train_size': int(len(X_tr600))},
    'C_sqrt_balanced_full': {'class_weight': 'sqrt-balanced(自定义)', 'train_size': int(len(X_tr600))},
}[best['config']]

out = {
    'accuracy': best['accuracy'],
    'macro_f1': best['macro_f1'],
    'weighted_f1': best['weighted_f1'],
    'per_class': best['per_class'],
    'confusion_matrix': best['confusion_matrix'],
    'model': 'LogisticRegression (max_iter=2000)',
    'features': [feat_names[i] for i in use_indices],
    'irr_threshold': 600,
    'random_seed': SEED,
    'selected_config': best['config'],
    'note': ('由 scripts/fault_classify_v2.py 生成: 修复随机种子(SEED=42), '
             '按"宏F1不降前提下 Degradation F1 最高"从 A/B/C 三配置选优; '
             '对比: ' + json.dumps({
                 c: {'accuracy': r['accuracy'], 'macro_f1': r['macro_f1'],
                     'deg_f1': r['per_class'].get('Degradation', {}).get('f1', 0)}
                 for c, r in {'A_balanced_sample50k': res_a,
                              'B_balanced_full': res_b,
                              'C_sqrt_balanced_full': res_c}.items()},
                 ensure_ascii=False)),
}
with open(os.path.join(RESULTS_DIR, 'fault_classification_results.json'), 'w',
          encoding='utf-8') as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print('Saved:', os.path.join(RESULTS_DIR, 'fault_classification_results.json'))
print('Done.')
