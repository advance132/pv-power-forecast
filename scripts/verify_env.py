"""环境验证脚本 — 测试所有关键依赖和数据处理链路"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os

print('=' * 60)
print('Environment Verification')
print('=' * 60)

# 1. Python
print(f'\n1. Python: {sys.version}')

# 2. Core packages
print('\n2. Core Packages:')
pkgs = ['numpy', 'pandas', 'scipy', 'matplotlib', 'sklearn',
        'torch', 'flask', 'h5py', 'sqlalchemy', 'joblib']
for p in pkgs:
    try:
        mod = __import__(p)
        ver = getattr(mod, '__version__', '?')
        print(f'   [OK] {p}=={ver}')
    except ImportError:
        print(f'   [MISS] {p}')

# 3. PyTorch details
import torch
print(f'\n3. PyTorch:')
print(f'   Version: {torch.__version__}')
print(f'   CUDA: {torch.cuda.is_available()}')
print(f'   CPU cores: {os.cpu_count()}')

# 4. Data files
print('\n4. Data Files:')
base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_raw = os.path.join(base, 'data_raw')

for sub in ['pv_power', 'pv_fault']:
    d = os.path.join(data_raw, sub)
    files = os.listdir(d)
    print(f'   {sub}/: {len(files)} files')
    for f in sorted(files):
        size_mb = os.path.getsize(os.path.join(d, f)) / (1024*1024)
        print(f'      {f}  ({size_mb:.1f} MB)')

# 5. Processed data
print('\n5. Processed Data:')
features_dir = os.path.join(base, 'data', 'features')
if os.path.exists(features_dir):
    for f in os.listdir(features_dir):
        fpath = os.path.join(features_dir, f)
        size_mb = os.path.getsize(fpath) / (1024*1024)
        print(f'   {f}  ({size_mb:.1f} MB)')

# 6. Quick model test
print('\n6. Model Quick Test (CNN-BiLSTM):')
import torch.nn as nn

class CNNBiLSTM(nn.Module):
    """CNN-BiLSTM 混合模型: CNN 提取局部时序特征, BiLSTM 双向建模"""
    def __init__(self, input_size=6, hidden_size=128, num_layers=2,
                 cnn_channels=[64, 128], kernel_size=3, horizon=4):
        super().__init__()
        # CNN: Conv1d over time dimension
        # Input: (batch, features, seq_len)
        cnn_layers = []
        in_ch = input_size
        for oc in cnn_channels:
            cnn_layers.extend([
                nn.Conv1d(in_ch, oc, kernel_size, padding='same'),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            in_ch = oc
        self.cnn = nn.Sequential(*cnn_layers)
        self.cnn_out_channels = cnn_channels[-1]

        # BiLSTM
        self.bilstm = nn.LSTM(
            input_size=self.cnn_out_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0.0
        )

        # FC
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, horizon)
        )

    def forward(self, x):
        # x: (batch, seq_len, features)
        x = x.permute(0, 2, 1)        # (batch, features=6, seq_len=96)
        x = self.cnn(x)                # (batch, 128, seq_len=96)
        x = x.permute(0, 2, 1)         # (batch, seq_len=96, 128)
        lstm_out, _ = self.bilstm(x)   # (batch, seq_len, 256)
        out = self.fc(lstm_out[:, -1, :])  # last timestep → (batch, 4)
        return out

model = CNNBiLSTM()
x = torch.randn(4, 96, 6)  # batch=4, lookback=96, features=6 (MDPI)
y = model(x)
print(f'   Input:  {x.shape}')
print(f'   Output: {y.shape}')
n_params = sum(p.numel() for p in model.parameters())
print(f'   Parameters: {n_params:,}')

# 7. Disk usage
print('\n7. Project Size:')
total = 0
for root, dirs, files in os.walk(base):
    for f in files:
        total += os.path.getsize(os.path.join(root, f))
print(f'   Total: {total/(1024*1024):.1f} MB')

print(f'\n{"="*60}')
print('Environment verification complete!')
print('=' * 60)