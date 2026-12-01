"""PV Fault 数据预处理脚本
读取光伏组件故障 .mat 数据, 完成:
1. 数据加载与对齐 (amb + elec)
2. 伪时间轴建立 (按 1 Hz + 日周期)
3. 物理导出特征构造
4. 故障段识别与事件切分
5. 按事件切分训练/测试集 (防标签泄漏)
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from scipy.io import loadmat
import os
import pickle
from typing import Dict, Tuple, List
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(BASE_DIR, 'data_raw', 'pv_fault')
DATA_PROCESSED = os.path.join(BASE_DIR, 'data', 'processed')
DATA_FEATURES = os.path.join(BASE_DIR, 'data', 'features')
os.makedirs(DATA_PROCESSED, exist_ok=True)
os.makedirs(DATA_FEATURES, exist_ok=True)

RANDOM_SEED = 42
SAMPLING_RATE = 1  # Hz
SECONDS_PER_DAY = 86400

LABEL_NAMES = {0: 'Normal', 1: 'Short-Circuit', 2: 'Degradation',
                3: 'Open-Circuit', 4: 'Shadowing'}


def load_raw_data() -> Dict[str, np.ndarray]:
    """加载 .mat 文件, 对齐并返回扁平化数组"""
    print('Loading .mat files...')
    amb = loadmat(os.path.join(DATA_RAW, 'dataset_amb.mat'))
    elec = loadmat(os.path.join(DATA_RAW, 'dataset_elec.mat'))

    data = {}
    # 环境数据: 转为 1D
    for key in ['f_nv', 'irr', 'pvt']:
        data[key] = amb[key].ravel().astype(np.float64)

    # 电气数据: 转为 1D
    for key in ['vdc1', 'vdc2', 'idc1', 'idc2']:
        data[key] = elec[key].ravel().astype(np.float64)

    n = len(data['f_nv'])
    print(f'  Total samples: {n}')
    return data


def build_pseudo_timeline(n_samples: int) -> np.ndarray:
    """建立伪时间轴: 第 0 秒 = 第 1 天 00:00:00, 按 1 Hz 递增"""
    seconds = np.arange(n_samples, dtype=np.float64) / SAMPLING_RATE
    return seconds


def compute_derived_features(data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """计算物理导出特征"""
    derived = {}

    irr = data['irr']
    vdc1, vdc2 = data['vdc1'], data['vdc2']
    idc1, idc2 = data['idc1'], data['idc2']

    # 1. 组串电压比
    derived['voltage_ratio'] = np.divide(vdc1, vdc2,
                                         out=np.ones_like(vdc1),
                                         where=(vdc2 != 0))

    # 2. 组串电流差绝对值
    derived['current_diff'] = np.abs(idc1 - idc2)

    # 3. 组串电压差绝对值
    derived['voltage_diff'] = np.abs(vdc1 - vdc2)

    # 4. 单位辐照度电流 (irr > 0 时有效)
    total_current = idc1 + idc2
    derived['current_per_irradiance'] = np.divide(total_current, irr,
                                                   out=np.zeros_like(total_current),
                                                   where=(irr > 1e-6))

    # 5. 总功率
    power = vdc1 * idc1 + vdc2 * idc2
    derived['total_power'] = power

    # 6. 性能比 (简化版: power / irr, irr > 10)
    derived['performance_ratio'] = np.divide(power, irr,
                                              out=np.zeros_like(power),
                                              where=(irr > 10))

    print(f'  Derived features: {list(derived.keys())}')
    return derived


def identify_fault_segments(labels: np.ndarray) -> List[Dict]:
    """识别故障段: 连续相同非零标签的区间"""
    segments = []
    i = 0
    n = len(labels)
    while i < n:
        if labels[i] != 0:
            start = i
            current_label = labels[i]
            while i < n and labels[i] == current_label:
                i += 1
            end = i
            segments.append({
                'label': int(current_label),
                'name': LABEL_NAMES.get(int(current_label), 'Unknown'),
                'start': start,
                'end': end,
                'length': end - start
            })
        else:
            i += 1
    return segments


def print_fault_statistics(segments: List[Dict], labels: np.ndarray):
    """打印故障段统计"""
    print('\n  Fault Segment Statistics:')
    by_label = defaultdict(list)
    for seg in segments:
        by_label[seg['label']].append(seg['length'])

    for lbl in sorted(by_label.keys()):
        lengths = by_label[lbl]
        name = LABEL_NAMES.get(lbl, 'Unknown')
        print(f'    Class {lbl} ({name}): '
              f'{len(lengths)} segments, '
              f'median_len={np.median(lengths):.0f}s, '
              f'max_len={np.max(lengths)}s')


def event_based_split(segments: List[Dict],
                      normal_indices: np.ndarray,
                      train_ratio: float = 0.7) -> Tuple[np.ndarray, np.ndarray]:
    """按事件切分训练/测试索引, 防标签泄漏"""
    np.random.seed(RANDOM_SEED)
    n_segments = len(segments)

    # 随机排列故障段
    perm = np.random.permutation(n_segments)
    n_train_seg = int(n_segments * train_ratio)

    train_indices = []
    test_indices = []

    # 训练集故障段
    for idx in perm[:n_train_seg]:
        seg = segments[idx]
        train_indices.extend(range(seg['start'], seg['end']))

    # 测试集故障段
    for idx in perm[n_train_seg:]:
        seg = segments[idx]
        test_indices.extend(range(seg['start'], seg['end']))

    # 正常样本按比例分配
    np.random.shuffle(normal_indices)
    normal_train = int(len(normal_indices) * train_ratio)
    train_indices.extend(normal_indices[:normal_train].tolist())
    test_indices.extend(normal_indices[normal_train:].tolist())

    train_idx = np.array(sorted(train_indices))
    test_idx = np.array(sorted(test_indices))

    print(f'\n  Event-based split:')
    print(f'    Train: {len(train_idx)} samples')
    print(f'    Test:  {len(test_idx)} samples')

    # 验证无泄漏
    train_set = set(train_idx)
    test_set = set(test_idx)
    overlap = train_set & test_set
    assert len(overlap) == 0, f'Leakage detected: {len(overlap)} overlapping indices!'
    print(f'    No leakage: OK')

    return train_idx, test_idx


def main():
    """主入口"""
    print('PV Fault Data Preprocessing')
    print(f'Random seed: {RANDOM_SEED}')
    np.random.seed(RANDOM_SEED)

    # 1. 加载原始数据
    data = load_raw_data()
    n = len(data['f_nv'])
    labels = data['f_nv'].astype(int)

    # 2. 建立伪时间轴
    timeline = build_pseudo_timeline(n)
    data['pseudo_time'] = timeline

    # 3. 计算物理导出特征
    derived = compute_derived_features(data)
    data.update(derived)

    # 4. 识别故障段
    segments = identify_fault_segments(labels)
    print_fault_statistics(segments, labels)

    # 5. 正常样本索引
    normal_idx = np.where(labels == 0)[0]

    # 6. 按事件切分
    train_idx, test_idx = event_based_split(segments, normal_idx)

    # 7. 拆分并保存
    print('\n  Saving processed data...')

    all_features = ['irr', 'pvt', 'vdc1', 'vdc2', 'idc1', 'idc2'] + list(derived.keys())
    feature_names = ['pseudo_time'] + all_features

    # 构建完整特征矩阵
    X_all = np.column_stack([data[k] for k in all_features])
    y_all = labels

    result = {
        'X_train': X_all[train_idx],
        'y_train': y_all[train_idx],
        'X_test': X_all[test_idx],
        'y_test': y_all[test_idx],
        'train_idx': train_idx,
        'test_idx': test_idx,
        'feature_names': all_features,
        'fault_segments': segments,
        'label_names': LABEL_NAMES,
        'n_total': n,
        'sampling_rate': SAMPLING_RATE,
    }

    out_path = os.path.join(DATA_FEATURES, 'fault_data.pkl')
    with open(out_path, 'wb') as f:
        pickle.dump(result, f)
    print(f'  Saved to {out_path}')

    # 8. 保存为 CSV 子集 (方便查看)
    csv_out = os.path.join(DATA_PROCESSED, 'fault_features_sample.csv')
    sample_n = min(50000, n)
    sample_idx = np.random.choice(n, sample_n, replace=False)
    sample_idx = np.sort(sample_idx)

    import pandas as pd
    df = pd.DataFrame(
        np.column_stack([timeline[sample_idx]] +
                        [data[k][sample_idx] for k in all_features]),
        columns=feature_names
    )
    df['label'] = labels[sample_idx]
    df.to_csv(csv_out, index=False)
    print(f'  Sample CSV saved to {csv_out} ({sample_n} rows)')

    print('\nDone.')


if __name__ == '__main__':
    main()