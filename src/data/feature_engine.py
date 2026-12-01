"""实时特征管理引擎 — 阶段 3.3
提供:
1. 滑动窗口管理器 (SlidingWindowManager)
2. 物理特征计算器 (PhysicalFeatureCalculator)
3. 天气场景分类器 (WeatherClassifier)
4. 统一特征管道 (FeaturePipeline)

所有组件通过 /api/features/ 系列 REST 接口暴露。
"""
import time
import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import deque
from typing import Dict, List, Optional, Tuple

# Use SQLAlchemy Core to avoid Flask-SQLAlchemy session binding issues
from sqlalchemy import create_engine, select, desc, func, Table, MetaData


class SlidingWindowManager:
    """滑动窗口管理器
    
    维护每个场站最近 lookback=96 (24小时) 的物理层数据。
    使用双端队列实现高效的首尾插入删除操作。
    外部通过 SQLite 读取持久化数据并同步到内存缓冲区。
    """
    
    LOOKBACK = 96           # 回溯窗口数 (96 * 15min = 24h)
    # 列顺序与训练预处理一致 (preprocess_power.py: NORM_COLS + RAW_COLS + power)
    # MDPI 数据集无气压列, 已去 pressure, FEATURE_COLS 由 9 列降为 8 列
    FEATURE_COLS = [
        'time', 'irradiance_fcst', 'wind_speed', 'temperature',
        'humidity', 'wind_dir', 'irradiance_obs', 'power'
    ]
    # 模型输入 6 特征 (训练顺序), 对应 FEATURE_COLS 的 [1:7]
    MODEL_FEATURE_COLS = [
        'irradiance_fcst', 'wind_speed', 'temperature',
        'humidity', 'wind_dir', 'irradiance_obs'
    ]
    
    def __init__(self, db_uri: str):
        self.buffers = {}     # {station_id: deque}
        self.last_sync_time = {}
        self.engine = create_engine(db_uri)
    
    def sync_from_db(self, station_id: int, hours_back: int = None, max_rows: int = 1024,
                     end_time: datetime = None):
        """从 SQLite 同步历史记录到内存缓冲区

        Args:
            station_id: Station ID
            hours_back: How many hours back to fetch (None or omitted = fetch ALL history)
            max_rows: 最多同步最近 N 行 (窗口仅需最近 ~192 行, 默认 1024 控制内存与时延)
            end_time: 指定截止时间点 (None = 最新数据; 非 None 时缓冲区为该时间点及之前的最近记录,
                      用于演示选择历史日期窗口)
        """
        if hours_back is None:
            cutoff = datetime.min  # Fetch all history
        else:
            # Cap at ~7.5 years max (covers 2017-2024 data range)
            if hours_back > 65700:
                hours_back = 65700
            cutoff = datetime.utcnow() - timedelta(hours=hours_back)
        
        end_cutoff = None
        if end_time is not None:
            # 目标时间点之前的 90 天范围内取最近 max_rows 行 (覆盖窗口所需的 ~192 行)
            end_cutoff = end_time - timedelta(days=90)
            if cutoff < end_cutoff:
                cutoff = end_cutoff
        
        # Import table at query time (avoid circular imports with app context)
        from src.web.app import PredictionResult as PR
        from sqlalchemy import or_
        tbl = PR.__table__
        
        with self.engine.connect() as conn:
            q = select(tbl).where(
                tbl.c.station_id == station_id,
                # 特征窗口只基于真实历史数据, 排除实时预测记录 (record_type='prediction')
                or_(tbl.c.record_type == 'history', tbl.c.record_type.is_(None)),
                tbl.c.timestamp >= cutoff
            )
            if end_cutoff is not None:
                q = q.where(tbl.c.timestamp <= end_time)
            q = q.order_by(desc(tbl.c.timestamp)).limit(max_rows)
            rows = conn.execute(q).fetchall()
        
        # Convert to deque
        buf = deque()
        # Get column names from table definition (more reliable)
        col_names = list(tbl.columns.keys())
        
        for row in rows:
            record = {}
            for i, key in enumerate(col_names):
                if key == 'timestamp':
                    # 数据库列名 timestamp 映射到特征列名 time (epoch 秒, 供窗口时间轴/结束时间)
                    val = row[i]
                    record['time'] = val.timestamp() if hasattr(val, 'timestamp') else 0.0
                if key in self.FEATURE_COLS:
                    val = row[i]
                    if isinstance(val, str) and 'T' in val:
                        try:
                            record[key] = datetime.fromisoformat(val.replace('Z', ''))
                        except:
                            record[key] = val
                    else:
                        record[key] = val
            
            buf.appendleft(record)
        
        self.buffers[station_id] = buf
        self.last_sync_time[station_id] = time.time()
        
        return len(buf)
    
    def get_window(self, station_id: int, lookback: int = None) -> Optional[np.ndarray]:
        """获取完整的 lookback 窗口数据 (默认 LOOKBACK=96, 可传更大值回溯)"""
        if station_id not in self.buffers or len(self.buffers[station_id]) < self.LOOKBACK:
            return None
        
        n = lookback or self.LOOKBACK
        buf_list = list(self.buffers[station_id])[-n:]  # Get last N items
        
        # Pre-lookup column indices for efficiency
        col_indices = {col: i for i, col in enumerate(self.FEATURE_COLS)}
        
        window_data = []
        
        for record in buf_list:
            features = []
            for col in self.FEATURE_COLS:
                val = record.get(col, 0.0)
                try:
                    features.append(float(val))
                except (ValueError, TypeError):
                    features.append(0.0)
            window_data.append(features)
        
        return np.array(window_data)
    
    def size(self, station_id: int) -> int:
        """返回缓冲区内记录数"""
        return len(self.buffers.get(station_id, []))
    
    def status_all(self) -> Dict:
        """获取所有站点的缓冲区状态"""
        status = {}
        for sid in self.buffers:
            status[f'station_{sid}'] = {
                'current_size': self.size(sid),
                'lookback': self.LOOKBACK,
                'last_sync': self.last_sync_time.get(sid, 0),
                'ready': self.size(sid) >= self.LOOKBACK,
            }
        return status


class PhysicalFeatureCalculator:
    """物理特征计算器
    
    根据 PV 性能评估标准计算:
    1. 组串电压比 (vdc1/vdc2)
    2. 组串电流差 |idc1-idc2|
    3. 单位辐照度功率 (PR)
    4. 温度修正系数
    """
    
    @staticmethod
    def calculate_power_ratio(irradiance: float, temperature: float) -> float:
        """计算温度修正后的归一化性能比"""
        if irradiance <= 1e-6:
            return 0.0
        # STC: 1000 W/m², 25°C
        temp_correction = 1.0 - 0.004 * (temperature - 25)
        return irradiance * temp_correction
    
    @staticmethod
    def analyze_irradiance_trend(history_windows: List[List[float]]) -> Dict:
        """分析辐照度趋势变化"""
        # 窗口为 8 列: [time(0), 6 模型特征(1..6), power(7)]; irradiance_obs 现在是列号 6
        irr_values = [w[6] for w in history_windows if len(w) > 6 and w[6] > 10]
        
        if len(irr_values) < 10:
            return {'trend': 'insufficient_data'}
        
        # Simple linear regression for trend
        x = np.arange(len(irr_values))
        y = np.array(irr_values)
        slope = float(np.polyfit(x, y, 1)[0])
        
        variance = float(np.var(y))
        
        return {
            'trend_direction': 'rising' if slope > 1 else ('falling' if slope < -1 else 'stable'),
            'slope': slope,
            'variance': variance,
            'mean_irradiance': float(np.mean(y)),
            'max_irradiance': float(np.max(y)),
        }


class WeatherClassifier:
    """天气场景分类器
    
    基于辐照度波动方差将数据分为:
    - 晴天: 低波动, 日周期明显
    - 多云: 中波动
    - 阴雨: 高波动
    """
    
    def classify_by_variance(self, irradiance_series: np.ndarray) -> int:
        """
        根据日间辐照度序列的相对波动（变异系数 CV = std / mean）判断天气类型

        Returns: 0=sunny, 1=cloudy, 2=rainy

        说明: 原实现用"绝对方差"与"辐照度水平分位数×1.5"比较, 量纲错配
        (var 量级 1e4-1e5 W^2/m^4, 而 p67*1.5 仅数百 W/m^2), 导致所有日期
        均落入 Rainy 分支。修复为无量纲 CV, 阈值按 4 站 916 天统计标定:
        CV<=0.60 稳定(晴) / 0.60<CV<=0.75 中等波动(多云) / >0.75 剧烈波动(阴雨)
        """
        day_mask = irradiance_series > 10  # Only daytime samples
        day_vals = irradiance_series[day_mask]
        
        if len(day_vals) < 10:
            return 1  # Default to cloudy
        
        mean_val = float(np.mean(day_vals))
        if mean_val < 1e-6:
            return 1
        
        cv = float(np.std(day_vals) / mean_val)
        
        if cv <= 0.60:
            return 0  # Sunny
        elif cv <= 0.75:
            return 1  # Cloudy
        else:
            return 2  # Rainy
    
    def classify_batch(self, windows: np.ndarray) -> np.ndarray:
        """对一批窗口进行批量分类"""
        classifications = []
        for i in range(len(windows)):
            window_data = windows[i]
            irr_col_idx = 6  # irradiance_obs column (8 列窗口中为第 6 列, 0-based)
            irradiance_slice = window_data[:, irr_col_idx]
            
            cls = self.classify_by_variance(irradiance_slice)
            classifications.append(cls)
        
        return np.array(classifications)


class FeaturePipeline:
    """统一特征管道
    
    集成:
    1. 数据加载 (SQLite → Memory)
    2. 滑动窗口管理
    3. 物理特征计算
    4. 天气场景分类
    5. 特征格式化输出 (模型输入格式)
    """
    
    def __init__(self, db_uri: str):
        self.window_mgr = SlidingWindowManager(db_uri)
        self.phys_calc = PhysicalFeatureCalculator()
        self.weather_cls = WeatherClassifier()
        
        # Derived feature columns (physical formulas)
        self.DERIVED_COLS = [
            'power_ratio',           # Temperature-corrected power ratio
            'voltage_balance',       # Voltage imbalance index (0-1 scale)
            'irradiance_slope',      # Irradiance trend slope
            'weather_class',         # 0=Sunny, 1=Cloudy, 2=Rainy
        ]
    
    def get_model_input(self, station_id: int, end_time: datetime = None) -> Dict:
        """
        获取模型输入 (按训练顺序标准化后的窗口数据 + 元数据)

        Args:
            station_id: Station ID
            end_time: 指定窗口截止时间点 (None = 最新数据; 供演示选择历史日期)

        返回: {
            'X': np.ndarray [batch=1, seq_len=96, features=6],
            'metadata': {...}  // weather info, raw series, etc.
        }
        """
        t_start = time.time()

        # Sync from database (可指定截止时间, 使窗口落在目标历史日期)
        n_synced = self.window_mgr.sync_from_db(station_id, hours_back=None, end_time=end_time)

        # Get window data (多取一倍行, 供夜间末尾回退定位; 最终切片恒为 LOOKBACK=96 行)
        window = self.window_mgr.get_window(station_id, lookback=self.window_mgr.LOOKBACK * 2)

        if window is None or len(window) < 96:
            return {
                'error': f'Insufficient data: only {n_synced} samples synced',
                'n_samples_available': n_synced,
            }

        # 演示/决策友好: 若窗口末尾处于夜间/弱光 (末点之后超过 2 小时无显著白天),
        # 回退窗口结束点到最近显著白天段 (辐照度 ≥ 峰值50%); 否则以查询时刻为终点。
        # 两种情况下最终都严格取终点向前 LOOKBACK=96 行 —— 训练 96 步, 推理必须一致。
        irr_col_raw = window[:, 6]  # irradiance_obs 列 (8 列窗口, 0-based 列号 6)
        peak = float(irr_col_raw.max())
        day_idx = np.where(irr_col_raw > max(100.0, 0.5 * peak))[0]
        end_pt = len(window) - 1
        if len(day_idx) > 0 and (len(window) - 1 - day_idx[-1]) > 8:
            end_pt = day_idx[-1]  # 末尾 >2h 为夜间/弱光 -> 回退到最近显著白天点
        start_pt = max(0, end_pt - (self.window_mgr.LOOKBACK - 1))
        window = window[start_pt:end_pt + 1]
        # 防御性截断: 任何情况下窗口行数必须等于 LOOKBACK=96
        if len(window) > self.window_mgr.LOOKBACK:
            window = window[-self.window_mgr.LOOKBACK:]
        elif len(window) < self.window_mgr.LOOKBACK:
            return {
                'error': f'Insufficient data: window only {len(window)} rows (< 96)',
                'n_samples_available': n_synced,
            }

        # 原始物理列 (不含 time/power): 即训练特征顺序的 6 列
        raw_features = window[:, 1:7].astype(np.float32)

        # 夜间哨兵值 -1 -> 0 (与训练预处理一致)
        raw_features[raw_features == -1.0] = 0.0

        # 按训练 scaler 标准化
        import json
        # engine 指向 data/pv_decision.db, scaler 元数据在 data/features/
        project_data_dir = os.path.dirname(
            self.window_mgr.engine.url.database) if self.window_mgr.engine.url.database else '.'
        scaler_path = os.path.join(project_data_dir, 'features',
                                   f'scaler_meta_station{station_id}.json')
        if os.path.exists(scaler_path):
            with open(scaler_path, 'r', encoding='utf-8') as f:
                smeta = json.load(f)['scaler']
            X = np.zeros_like(raw_features, dtype=np.float32)
            for i, col in enumerate(self.window_mgr.MODEL_FEATURE_COLS):
                m = smeta[col]['mean']
                s = smeta[col]['std'] if smeta[col]['std'] > 1e-12 else 1.0
                X[:, i] = (raw_features[:, i] - m) / s
        else:
            # 无 scaler 元数据时原样输出 (不静默标准化错误)
            X = raw_features

        # Compute derived features
        metadata = {
            'synced_samples': n_synced,
            'window_length': len(window),
            'feature_count': X.shape[1],
            'feature_cols': list(self.window_mgr.MODEL_FEATURE_COLS),
            'timestamp': datetime.utcnow().isoformat(),
            'elapsed_s': round(time.time() - t_start, 4),
        }

        # Weather analysis (原始辐照度)
        irr_data = window[:, 6].copy()  # irradiance_obs (原始量纲 W/m²)
        weather_cls_idx = self.weather_cls.classify_by_variance(irr_data)
        weather_names = {0: 'Sunny', 1: 'Cloudy', 2: 'Rainy'}
        metadata['weather_scenario'] = weather_names.get(weather_cls_idx, 'Unknown')

        # 原始序列 (供前端曲线与规则引擎使用)
        metadata['raw_irradiance'] = irr_data.tolist()
        metadata['raw_power'] = window[:, 7].copy().tolist()
        metadata['irradiance_obs'] = float(irr_data[-1]) if len(irr_data) else 0.0
        # 窗口实际结束时间 (从 time 列的 epoch 值还原)
        try:
            last_ts = float(window[-1, 0])
            metadata['window_end_time'] = datetime.fromtimestamp(last_ts).strftime('%Y-%m-%d %H:%M') if last_ts > 1e9 else ''
        except Exception:
            metadata['window_end_time'] = ''

        # Irradiance trend analysis
        trend_info = self.phys_calc.analyze_irradiance_trend(window.tolist())
        metadata['irradiance_trend'] = trend_info

        return {
            'X': X,
            'metadata': metadata,
            'success': True,
        }
    
    def get_feature_report(self, station_id: int) -> Dict:
        """生成综合特征报告（含物理指标）"""
        input_data = self.get_model_input(station_id)
        
        if 'X' not in input_data:
            return input_data
        
        X = input_data['X']  # (96, 6) 标准化窗口 (注意: get_model_input 返回无 batch 维)
        md = input_data.get('metadata', {})

        # 列号按 MODEL_FEATURE_COLS 顺序: irradiance_fcst=0, wind_speed=1,
        # temperature=2, humidity=3, wind_dir=4, irradiance_obs=5
        cols = self.window_mgr.MODEL_FEATURE_COLS
        temp_idx = cols.index('temperature')
        obs_idx = cols.index('irradiance_obs')

        # 辐照度指标: 用物理量纲原始序列 (W/m²), 不能用标准化值 (>10 阈值对 z-score 无意义)
        irr_vals = np.array(md.get('raw_irradiance', []), dtype=float)
        if irr_vals.size != len(X):
            irr_vals = X[:, obs_idx]

        # 温度反标准化为物理量纲 (°C)
        temp_vals = X[:, temp_idx]
        try:
            import json as _json
            project_data_dir = os.path.dirname(
                self.window_mgr.engine.url.database) if self.window_mgr.engine.url.database else '.'
            scaler_path = os.path.join(project_data_dir, 'features',
                                       f'scaler_meta_station{station_id}.json')
            if os.path.exists(scaler_path):
                with open(scaler_path, 'r', encoding='utf-8') as f:
                    smeta = _json.load(f)['scaler']
                m_t = smeta['temperature']['mean']
                s_t = smeta['temperature']['std'] if smeta['temperature']['std'] > 1e-12 else 1.0
                temp_vals = temp_vals * s_t + m_t
        except Exception:
            pass  # 反标准化失败时保留标准化值

        phys_metrics = {
            'mean_irradiance': float(np.mean(irr_vals)),
            'std_irradiance': float(np.std(irr_vals)),
            'peak_irradiance': float(np.max(irr_vals)),
            'daytime_fraction': float(np.sum(irr_vals > 10) / len(irr_vals)),
            'temperature_stats': {
                'mean': float(np.mean(temp_vals)),
                'std': float(np.std(temp_vals)),
            },
        }
        
        report = {
            **input_data,
            'physical_metrics': phys_metrics,
            'status': 'ready_for_prediction',
        }
        
        return report


# Global instance management (thread-safe lazy initialization)
import threading
from flask import current_app

_feature_lock = threading.Lock()
_feature_instances = {}  # {db_uri_hash: FeaturePipeline}


def get_feature_pipeline():
    """Get or create FeaturePipeline for the current Flask context (dynamic URI, no global race)"""
    try:
        # Try to get URI from current Flask app context
        uri = current_app.config.get('SQLALCHEMY_DATABASE_URI', '')
        if not uri:
            raise RuntimeError("No SQLAlchemy URI found in current Flask app context")
        
        # Cache by URI to avoid recreating for same database
        uri_key = hash(uri)
        
        with _feature_lock:
            if uri_key not in _feature_instances:
                _feature_instances[uri_key] = FeaturePipeline(uri)
        
        return _feature_instances[uri_key]
    except Exception as e:
        raise RuntimeError(f"Cannot initialize feature pipeline: {e}. Make sure you're inside a Flask request context with valid SQLALCHEMY_DATABASE_URI.")


def init_feature_pipeline(app_config: dict):
    """兼容测试脚本: 等价于预初始化 get_feature_pipeline

    显式接收 Flask app.config (其中含 'SQLALCHEMY_DATABASE_URI'), 按 URI 预先
    创建并缓存 FeaturePipeline; 语义与 get_feature_pipeline 一致 (同一份缓存,
    同一把线程锁), 之后在请求上下文内调用 get_feature_pipeline 将直接命中缓存。
    供 test_feature_route.py / test_api_directly.py / debug_feature_request.py /
    debug_full_pipeline.py / e2e_demo_test.py 等测试脚本使用。
    """
    uri = (app_config or {}).get('SQLALCHEMY_DATABASE_URI', '')
    if not uri:
        raise RuntimeError("init_feature_pipeline: app_config 缺少 'SQLALCHEMY_DATABASE_URI'")
    uri_key = hash(uri)
    with _feature_lock:
        if uri_key not in _feature_instances:
            _feature_instances[uri_key] = FeaturePipeline(uri)
    return _feature_instances[uri_key]
