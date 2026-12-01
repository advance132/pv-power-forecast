"""训练工具 — Metrics"""
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)


def r2(y_true, y_pred):
    return r2_score(y_true, y_pred)


def mape(y_true, y_pred, eps=1e-8):
    """MAPE, 跳过真值接近 0 的样本"""
    mask = np.abs(y_true) > eps
    if mask.sum() == 0:
        return float('nan')
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def smape(y_true, y_pred, eps=1e-8):
    """sMAPE"""
    denom = np.abs(y_true) + np.abs(y_pred) + eps
    return np.mean(2.0 * np.abs(y_true - y_pred) / denom) * 100


def compute_all_metrics(y_true, y_pred):
    """计算所有回归指标"""
    y_t = y_true.ravel()
    y_p = y_pred.ravel()
    return {
        'RMSE': rmse(y_t, y_p),
        'MAE': mae(y_t, y_p),
        'R2': r2(y_t, y_p),
        'MAPE': mape(y_t, y_p),
        'sMAPE': smape(y_t, y_p),
    }


def compute_stepwise_metrics(y_true, y_pred):
    """逐步计算指标 (horizon 维度)"""
    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
        y_pred = y_pred.reshape(-1, 1)
    horizon = y_true.shape[1]
    step_metrics = []
    for h in range(horizon):
        step_metrics.append(compute_all_metrics(y_true[:, h], y_pred[:, h]))
    return step_metrics


def print_metrics(metrics_dict, prefix=''):
    """格式化打印指标"""
    for k, v in metrics_dict.items():
        if isinstance(v, float):
            print(f'{prefix}{k}: {v:.4f}')
        else:
            print(f'{prefix}{k}: {v}')