import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

"""数据集增强 — 低辐照度场景采样
[已弃用：MDPI 数据无需增强] 数据源切换为 MDPI apw_features.csv 后,
本脚本面向旧国能日新 pv_train_station*.csv, 重训流程 (phase2_full_run.py / Kaggle)
不再使用它。文件保留仅作历史参考, 请勿再运行。

从 pv_train_station*.csv 中筛选 irradiance_obs < 200 W/m² 的样本，
按不同阈值区间分层抽样，构建更均衡的天气场景训练集。

输出文件:
- augment_low_irr_<threshold>.csv : 低辐照度样本
- augment_all_train_combined.csv   : 合并后的增强训练集
"""
import sys
sys.path.insert(0, _ROOT)

import os
import pandas as pd
import numpy as np
from datetime import datetime

BASE_DIR = _ROOT
DATA_RAW = os.path.join(BASE_DIR, 'data_raw', 'pv_power')
DATA_PROCESSED = os.path.join(BASE_DIR, 'data_augmented')
os.makedirs(DATA_PROCESSED, exist_ok=True)

print("=" * 60)
print("数据集增强 — 低辐照度场景采样")
print("=" * 60)


def load_and_filter(station_id: int, threshold: float, min_samples: int = None):
    """加载指定场站数据并按辐照度阈值过滤"""
    csv_path = os.path.join(DATA_RAW, f'pv_train_station{station_id}.csv')
    df = pd.read_csv(csv_path)
    
    # 筛选条件
    mask_low = df['irradiance_obs'] < threshold
    
    df_filtered = df[mask_low].copy()
    
    # 统计原始分布
    n_total = len(df)
    n_low = len(df_filtered)
    pct = 100 * n_low / n_total if n_total > 0 else 0
    
    return {
        'path': csv_path,
        'total_rows': n_total,
        'filtered_rows': len(df_filtered),
        'percentage': round(100 * len(df_filtered) / n_total if n_total > 0 else 0, 2),
        'sample': df_filtered.tail(5) if len(df_filtered) >= 5 else df_filtered,
        'columns': list(df_filtered.columns),
        'mean_irradiance': float(df_filtered['irradiance_obs'].mean()) if len(df_filtered) > 0 else 0,
        'max_irradiance': float(df_filtered['irradiance_obs'].max()) if len(df_filtered) > 0 else 0,
        'min_irradiance': float(df_filtered['irradiance_obs'].min()) if len(df_filtered) > 0 else 0,
    }


def stratified_sampling(df: pd.DataFrame, n_target: int, irr_col='irradiance_obs'):
    """按辐照度分箱进行分层抽样，确保各梯度都有代表"""
    if len(df) == 0:
        return df
    
    # 定义分箱边界
    bins = [0, 20, 50, 100, 200]
    labels = ['near_zero', 'very_low', 'low', 'moderate']
    
    df_copy = df.copy()
    df_copy['irr_bin'] = pd.cut(df[irr_col], bins=bins, labels=labels)
    
    # 每箱抽取一定比例或固定数量
    samples_per_bin = max(n_target // len(labels), 100)
    sampled_dfs = []
    
    for bin_label in labels:
        bin_df = df_copy[df_copy['irr_bin'] == bin_label]
        if len(bin_df) == 0:
            continue
        
        # 如果某箱样本足够，按比例抽取；否则全取
        actual_sample = min(len(bin_df), samples_per_bin)
        sample_indices = np.random.choice(len(bin_df), min(actual_sample, len(bin_df)), replace=False)
        sampled_dfs.append(bin_df.iloc[sample_indices])
    
    result = pd.concat(sampled_dfs).drop(columns=['irr_bin']).reset_index(drop=True)
    return result


def main():
    print("\n[Phase 1] 分析各场站低辐照度样本分布...\n")
    
    # 定义多个阈值梯度
    thresholds = [
        {'name': 'very_weak', 'value': 20, 'label': '极弱光 (< 20 W/m²)'},
        {'name': 'weak', 'value': 50, 'label': '弱光 (< 50 W/m²)'},
        {'name': 'cloudy', 'value': 100, 'label': '阴天 (< 100 W/m²)'},
        {'name': 'overcast', 'value': 200, 'label': '阴云(< 200 W/m²)'},
    ]
    
    all_stats = {}
    
    for thresh_info in thresholds:
        print(f"=== 阈值: {thresh_info['label']} ===")
        
        station_results = []
        total_filtered = 0
        
        for sid in [1, 2, 3, 4]:
            stats = load_and_filter(sid, thresh_info['value'])
            station_results.append(stats)
            total_filtered += stats['filtered_rows']
            
            print(f"  Station {sid}: {stats['filtered_rows']:,} rows "
                  f"({stats['percentage']:.1f}%)"
                  f" | mean Irr={stats['mean_irradiance']:.1f}"
                  f" | range [{stats['min_irradiance']:.0f}, {stats['max_irradiance']:.0f}]")
        
        print(f"\n  Total across 4 stations: {total_filtered:,} rows\n")
        all_stats[thresh_info['name']] = station_results
    
    print("[Phase 2] 创建分层抽样增强集...")
    
    # 对每个场站做分层抽样
    enhanced_sets = []
    for sid in [1, 2, 3, 4]:
        csv_path = os.path.join(DATA_RAW, f'pv_train_station{sid}.csv')
        df_full = pd.read_csv(csv_path)
        
        # 仅取 irradiance_obs < 200 的部分
        df_low = df_full[df_full['irradiance_obs'] < 200].copy()
        
        if len(df_low) == 0:
            continue
        
        # 分层抽样（保留所有极弱光 + 少量阴天）
        samples_per_bin = max(5000, len(df_low) // 8)
        sampled = stratified_sampling(df_low, n_target=samples_per_bin)
        
        save_name = f'augment_station{sid}_enhanced_low.csv'
        sampled.to_csv(os.path.join(DATA_PROCESSED, save_name), index=False)
        print(f"  ✓ Station {sid}: {len(sampled)} rows saved to {save_name}")
        
        enhanced_sets.append(sampled)
    
    # 合并所有增强集
    if enhanced_sets:
        combined = pd.concat(enhanced_sets)
        combined_path = os.path.join(DATA_PROCESSED, 'augment_all_train_combined.csv')
        combined.to_csv(combined_path, index=False)
        print(f"\n[Phase 3] 增强集统计:")
        print(f"  Total rows: {len(combined):,}")
        print(f"  Mean irradiance: {combined['irradiance_obs'].mean():.1f}")
        print(f"  Min irradiance: {combined['irradiance_obs'].min():.0f}")
        print(f"  Max irradiance: {combined['irradiance_obs'].max():.0f}")
        
        # 场景分类统计
        bin_labels = pd.cut(combined['irradiance_obs'], bins=[0, 20, 50, 100, 200],
                           labels=['Near Zero (Night)', 'Very Low', 'Low Cloudy', 'Moderate'])
        dist = bin_labels.value_counts().sort_index()
        print(f"\n  Scene Distribution:")
        for label, count in dist.items():
            pct = 100 * count / len(combined)
            print(f"    {label}: {count:,} ({pct:.1f}%)")
        
        print(f"\n  Saved to: {combined_path}")
    else:
        print("No data available for augmentation!")
    
    print("\n" + "=" * 60)
    print("Dataset augmentation complete!")
    print("=" * 60)


if __name__ == '__main__':
    np.random.seed(42)  # Reproducibility
    main()
