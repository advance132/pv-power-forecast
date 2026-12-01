"""快速训练测试 — 验证训练链路能跑通"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os, pickle, time, json
import numpy as np
import torch
import torch.nn as nn

base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, base)

from src.models.cnn_bilstm import build_model
from src.utils.trainer import Trainer
from src.utils.metrics import compute_all_metrics

DATA_DIR = os.path.join(base, 'data', 'features')
SAVE_DIR = os.path.join(base, 'models', 'saved', 'station1_ultra_short')
os.makedirs(SAVE_DIR, exist_ok=True)

print('Loading data...')
with open(os.path.join(DATA_DIR, 'station1_windows.pkl'), 'rb') as f:
    data = pickle.load(f)

X_train = data['X_train'].astype(np.float32)
y_train = data['y_train'][:, :4].astype(np.float32)
X_val = data['X_val'].astype(np.float32)
y_val = data['y_val'][:, :4].astype(np.float32)
X_test = data['X_test'].astype(np.float32)
y_test = data['y_test'][:, :4].astype(np.float32)
scaler = data['scalers']['power']

print(f'Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}')

model = build_model('CNN-BiLSTM', input_size=6, horizon=4)  # MDPI 6 特征
trainer = Trainer(model, device='cpu', save_dir=SAVE_DIR, random_seed=42)

print('Training...')
t0 = time.time()
result = trainer.train(X_train, y_train, X_val, y_val,
                       batch_size=64, epochs=10, lr=1e-3,
                       weight_decay=1e-5, patience=15,
                       loss_fn=nn.MSELoss(), step_verbose=2)
elapsed = time.time() - t0
print(f'Training time: {elapsed:.1f}s, Best epoch: {trainer.best_epoch}')

print()
print('Evaluating...')
evals, yt, yp = trainer.evaluate(X_test, y_test, scaler=scaler)
from src.utils.metrics import print_metrics
print_metrics(evals['overall'], prefix='  ')

print()
print('PASSED: Training pipeline works!')