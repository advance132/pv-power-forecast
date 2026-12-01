"""仅运行故障分类实验 (补丁)"""
import sys, os, pickle, json
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, recall_score, precision_score,
                              confusion_matrix, classification_report)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE, 'outputs', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

print('Loading fault data...')
with open(os.path.join(BASE, 'data', 'features', 'fault_data.pkl'), 'rb') as f:
    fd = pickle.load(f)

feat_names = fd['feature_names']
derived_start = feat_names.index('voltage_ratio')
use_indices = list(range(derived_start, len(feat_names)))
print(f'Features: {[feat_names[i] for i in use_indices]}')

X_tr = fd['X_train'][:, use_indices]
X_te = fd['X_test'][:, use_indices]
y_tr = fd['y_train']
y_te = fd['y_test']

scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_te = scaler.transform(X_te)

# irr >= 600
irr_idx = feat_names.index('irr')
irr_tr = fd['X_train'][:, irr_idx]
irr_te = fd['X_test'][:, irr_idx]
mask_tr = irr_tr >= 600
mask_te = irr_te >= 600

X_tr600 = X_tr[mask_tr];  y_tr600 = y_tr[mask_tr]
X_te600 = X_te[mask_te];  y_te600 = y_te[mask_te]
print(f'irr>=600: train={len(X_tr600)}, test={len(X_te600)}')

# Sample for speed
n_sample = min(50000, len(X_tr600))
idx = np.random.choice(len(X_tr600), n_sample, replace=False)
X_sample, y_sample = X_tr600[idx], y_tr600[idx]

# Train
print('Training...')
clf = LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42)
clf.fit(X_sample, y_sample)
y_pred = clf.predict(X_te600)

# Metrics
labels_present = sorted(np.unique(y_te600))
label_names = {0: 'Normal', 1: 'Short-Circuit', 2: 'Degradation',
                3: 'Open-Circuit', 4: 'Shadowing'}

macro_f1 = f1_score(y_te600, y_pred, average='macro')
weighted_f1 = f1_score(y_te600, y_pred, average='weighted')
acc = (y_pred == y_te600).mean()
per_recall = recall_score(y_te600, y_pred, average=None, labels=labels_present)
per_prec = precision_score(y_te600, y_pred, average=None, labels=labels_present)

print(f'\n{"="*50}')
print('FAULT CLASSIFICATION RESULTS (irr >= 600)')
print(f'{"="*50}')
print(f'Accuracy:    {acc:.4f}')
print(f'Macro F1:    {macro_f1:.4f}')
print(f'Weighted F1: {weighted_f1:.4f}')
print(f'\nPer-class results:')
print(f'  {"Class":<20s} {"Precision":>10s} {"Recall":>10s} {"Support":>10s}')
for i, lbl in enumerate(labels_present):
    name = label_names.get(lbl, f'Class_{lbl}')
    count = (y_te600 == lbl).sum()
    print(f'  {name:<20s} {per_prec[i]:>10.4f} {per_recall[i]:>10.4f} '
          f'{count:>10d}')

# Confusion matrix
cm = confusion_matrix(y_te600, y_pred, labels=labels_present)
print(f'\nConfusion Matrix:')
header = '     ' + ''.join(f'{label_names.get(l,str(l)):>8s}' for l in labels_present)
print(header)
for i, lbl in enumerate(labels_present):
    row = f'{label_names.get(lbl,str(lbl)):>4s} ' + ''.join(f'{cm[i,j]:>8d}' for j in range(len(labels_present)))
    print(row)

# Shadowing separate analysis
if 4 in labels_present:
    idx4 = labels_present.index(4)
    print(f'\nShadowing (Class 4) separate:')
    print(f'  Recall: {per_recall[idx4]:.4f}')
    print(f'  Precision: {per_prec[idx4]:.4f}')
    print(f'  Support: {(y_te600==4).sum()}')

# Save
results = {
    'accuracy': float(acc),
    'macro_f1': float(macro_f1),
    'weighted_f1': float(weighted_f1),
    'per_class': {
        label_names.get(lbl, str(lbl)): {
            'precision': float(per_prec[i]),
            'recall': float(per_recall[i]),
            'support': int((y_te600 == lbl).sum())
        } for i, lbl in enumerate(labels_present)
    },
    'confusion_matrix': cm.tolist(),
}
with open(os.path.join(RESULTS_DIR, 'fault_classification_results.json'), 'w') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f'\nSaved to fault_classification_results.json')
print('Done.')