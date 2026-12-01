"""训练工具 — Trainer
封装 PyTorch 训练循环, 支持早停、学习率调度、日志记录
"""
import sys
import torch
import torch.nn as nn
import numpy as np
import time
import os
import json
from copy import deepcopy
from torch.utils.data import DataLoader, TensorDataset

from .metrics import compute_all_metrics, compute_stepwise_metrics, print_metrics


class EarlyStopping:
    """早停: 监控验证损失, patience 轮不下降则停止"""
    def __init__(self, patience=15, min_delta=1e-5, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = None
        self.counter = 0
        self.best_epoch = 0
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = 0
            return False

        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return True


class Trainer:
    """通用训练器"""
    def __init__(self, model, device='cpu', save_dir=None, random_seed=42):
        self.model = model.to(device)
        self.device = device
        self.save_dir = save_dir or '.'
        self.random_seed = random_seed
        os.makedirs(self.save_dir, exist_ok=True)

        self.history = {'train_loss': [], 'val_loss': [],
                        'train_metrics': [], 'val_metrics': []}
        self.best_model_state = None
        self.best_val_loss = float('inf')

    def _to_tensor(self, X, y):
        return (torch.FloatTensor(X).to(self.device),
                torch.FloatTensor(y).to(self.device))

    def train(self, X_train, y_train, X_val, y_val,
              batch_size=64, epochs=100, lr=1e-3,
              weight_decay=1e-5, patience=15,
              loss_fn=None, optimizer_name='adam',
              verbose=True, step_verbose=10):
        """完整训练流程"""
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)

        # DataLoader
        train_ds = TensorDataset(*self._to_tensor(X_train, y_train))
        val_ds = TensorDataset(*self._to_tensor(X_val, y_val))
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        # Loss & Optimizer
        if loss_fn is None:
            loss_fn = nn.MSELoss()
        optimizer = self._build_optimizer(optimizer_name, lr, weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5)
        early_stop = EarlyStopping(patience=patience)

        t0 = time.time()
        for epoch in range(epochs):
            # ---- Train ----
            self.model.train()
            train_loss = 0.0
            for Xb, yb in train_loader:
                optimizer.zero_grad()
                pred = self.model(Xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item() * Xb.size(0)
            train_loss /= len(train_loader.dataset)
            self.history['train_loss'].append(train_loss)

            # ---- Val ----
            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for Xb, yb in val_loader:
                    pred = self.model(Xb)
                    loss = loss_fn(pred, yb)
                    val_loss += loss.item() * Xb.size(0)
            val_loss /= len(val_loader.dataset)
            self.history['val_loss'].append(val_loss)
            scheduler.step(val_loss)

            # Checkpoint
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = deepcopy(self.model.state_dict())
                self.best_epoch = epoch + 1

            # Early stop
            early_stop(val_loss)

            # Log
            if verbose and (epoch % step_verbose == 0 or epoch == epochs - 1):
                lr_now = optimizer.param_groups[0]['lr']
                print(f'  Epoch {epoch+1:3d}/{epochs} | '
                      f'Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | '
                      f'LR: {lr_now:.2e}')

            if early_stop.early_stop:
                if verbose:
                    print(f'  Early stopping at epoch {epoch+1}')
                break

        train_time = time.time() - t0

        # Restore best
        self.model.load_state_dict(self.best_model_state)
        return {'best_epoch': self.best_epoch,
                'best_val_loss': self.best_val_loss,
                'train_time_s': train_time}

    def evaluate(self, X, y, scaler=None, stepwise=True):
        """评估模型, 可选反标准化"""
        self.model.eval()
        Xt, yt = self._to_tensor(X, y)
        with torch.no_grad():
            y_pred = self.model(Xt).cpu().numpy()
        y_true = yt.cpu().numpy()

        # 反标准化
        if scaler is not None:
            y_true = scaler.inverse_transform(y_true)
            y_pred = scaler.inverse_transform(y_pred)

        overall = compute_all_metrics(y_true, y_pred)
        results = {'overall': overall}
        if stepwise and y_true.shape[1] > 1:
            results['stepwise'] = compute_stepwise_metrics(y_true, y_pred)

        return results, y_true, y_pred

    def _build_optimizer(self, name, lr, wd):
        if name.lower() == 'adam':
            return torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        elif name.lower() == 'adamw':
            return torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        elif name.lower() == 'sgd':
            return torch.optim.SGD(self.model.parameters(), lr=lr,
                                   momentum=0.9, weight_decay=wd)
        else:
            raise ValueError(f'Unknown optimizer: {name}')

    def save(self, name='best_model.pt'):
        path = os.path.join(self.save_dir, name)
        torch.save({
            'model_state_dict': self.best_model_state,
            'best_val_loss': self.best_val_loss,
            'best_epoch': self.best_epoch,
            'history': self.history,
        }, path)
        return path

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        return ckpt