"""CNN-BiLSTM 模型定义
用于光伏发电功率预测的 CNN-BiLSTM 混合模型
"""
import torch
import torch.nn as nn
from typing import List, Optional


class CNNBiLSTM(nn.Module):
    """CNN-BiLSTM 混合时序预测模型

    CNN 模块: 沿时间维度做 1D 卷积, 提取局部短时模式
    BiLSTM 模块: 前向 + 后向 LSTM 捕获双向时序上下文
    FC 模块: 全连接层输出多步预测

    Args:
        input_size: 输入特征数 (默认 6: 4 气象 + 风向 + 实测辐照度; MDPI 无气压, 已去 pressure)
        hidden_size: LSTM 隐层大小
        num_layers: LSTM 层数
        cnn_channels: CNN 各层输出通道数
        kernel_size: 卷积核大小
        horizon: 预测步长 (输出维度)
        dropout: Dropout 比例
    """
    def __init__(self,
                 input_size: int = 6,
                 hidden_size: int = 128,
                 num_layers: int = 2,
                 cnn_channels: List[int] = None,
                 kernel_size: int = 3,
                 horizon: int = 4,
                 dropout: float = 0.3):
        super().__init__()

        if cnn_channels is None:
            cnn_channels = [64, 128]

        # ---- CNN Block ----
        cnn_layers = []
        in_ch = input_size
        for oc in cnn_channels:
            cnn_layers.extend([
                nn.Conv1d(in_ch, oc, kernel_size, padding='same'),
                nn.ReLU(),
                nn.Dropout(dropout * 0.7)  # slightly less dropout in CNN
            ])
            in_ch = oc
        self.cnn = nn.Sequential(*cnn_layers)
        self.cnn_out_channels = cnn_channels[-1]

        # ---- BiLSTM Block ----
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.bilstm = nn.LSTM(
            input_size=self.cnn_out_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=lstm_dropout
        )

        # ---- FC Block ----
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, horizon)
        )

        self._init_weights()

    def _init_weights(self):
        """Xavier 初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            x: (batch_size, seq_len, features)

        Returns:
            y: (batch_size, horizon)
        """
        # CNN: (batch, features, seq_len) -> (batch, cnn_out, seq_len)
        x = x.permute(0, 2, 1)
        x = self.cnn(x)

        # BiLSTM: (batch, seq_len, cnn_out) -> (batch, seq_len, hidden*2)
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.bilstm(x)

        # FC: take last timestep
        out = self.fc(lstm_out[:, -1, :])
        return out


# ---- 基线模型 ----

class LSTMModel(nn.Module):
    """纯 LSTM 基线"""
    def __init__(self, input_size=6, hidden_size=128, num_layers=2, horizon=4, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, horizon))

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])


class BiLSTMModel(nn.Module):
    """纯 BiLSTM 基线"""
    def __init__(self, input_size=6, hidden_size=128, num_layers=2, horizon=4, dropout=0.3):
        super().__init__()
        self.bilstm = nn.LSTM(input_size, hidden_size, num_layers,
                              bidirectional=True, batch_first=True,
                              dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, horizon))

    def forward(self, x):
        lstm_out, _ = self.bilstm(x)
        return self.fc(lstm_out[:, -1, :])


class CNNLSTMModel(nn.Module):
    """CNN-LSTM 基线 (单向)"""
    def __init__(self, input_size=6, hidden_size=128, num_layers=2,
                 cnn_channels=None, kernel_size=3, horizon=4, dropout=0.3):
        super().__init__()
        if cnn_channels is None:
            cnn_channels = [64, 128]
        cnn_layers = []
        in_ch = input_size
        for oc in cnn_channels:
            cnn_layers.extend([
                nn.Conv1d(in_ch, oc, kernel_size, padding='same'),
                nn.ReLU(), nn.Dropout(dropout * 0.7)])
            in_ch = oc
        self.cnn = nn.Sequential(*cnn_layers)
        self.lstm = nn.LSTM(cnn_channels[-1], hidden_size, num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, horizon))

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])


class GRUModel(nn.Module):
    """GRU 基线"""
    def __init__(self, input_size=6, hidden_size=128, num_layers=2, horizon=4, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers,
                          batch_first=True,
                          dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, horizon))

    def forward(self, x):
        gru_out, _ = self.gru(x)
        return self.fc(gru_out[:, -1, :])


# 模型工厂
MODEL_REGISTRY = {
    'CNN-BiLSTM': CNNBiLSTM,
    'LSTM': LSTMModel,
    'BiLSTM': BiLSTMModel,
    'CNN-LSTM': CNNLSTMModel,
    'GRU': GRUModel,
}


def build_model(model_name: str, **kwargs) -> nn.Module:
    """根据名称构建模型"""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. "
                         f"Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[model_name](**kwargs)


# 快速测试
if __name__ == '__main__':
    print("Model Registry Test")
    for name in MODEL_REGISTRY:
        model = build_model(name, input_size=6, horizon=4)
        x = torch.randn(4, 96, 6)
        y = model(x)
        n = sum(p.numel() for p in model.parameters())
        print(f"  {name:15s}  input: {list(x.shape)}  ->  "
              f"output: {list(y.shape)}  params: {n:,}")