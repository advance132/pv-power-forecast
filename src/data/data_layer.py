"""数据接入与管理层 — 阶段 3.2
提供统一的數據存储、缓冲、质量检查接口
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE)


class DataQualityChecker:
    """数据质量检查器
    检测缺失值、异常值、边界违规等
    """
    
    # 字段正常范围配置
    # 注: 'pressure' 为数据质量检查配置 (非模型输入特征), MDPI 新 CSV 无 pressure 列,
    # run_full_check 按 `if col in df.columns` 自动跳过该列, 此处保留仅为旧数据兼容, 不影响 6 特征模型链路。
    EXPECTED_RANGES = {
        'irradiance_fcst': (-2.0, 2.0),      # 归一化后大致范围
        'wind_speed': (-2.0, 2.0),           # 归一化
        'wind_dir': (0.0, 360.0),            # 角度范围
        'temperature': (-2.0, 2.0),          # 归一化
        'pressure': (-2.0, 2.0),             # 归一化 (遗留 QC 配置, MDPI 数据无此列, 不参与模型)
        'humidity': (-2.0, 2.0),             # 归一化
        'irradiance_obs': (0.0, 1500.0),     # W/m², 实测辐照度
        'power': (-10.0, 100.0),             # 功率量纲（实际可能不同）
    }
    
    def check_missing_values(self, df: pd.DataFrame) -> Dict[str, int]:
        """统计每列的缺失值数量"""
        missing = df.isnull().sum()
        return missing[missing > 0].to_dict()
    
    def check_out_of_range(self, df: pd.DataFrame, col: str) -> List[int]:
        """检查某列超出预期范围的样本索引"""
        if col not in self.EXPECTED_RANGES:
            return []
        
        low, high = self.EXPECTED_RANGES[col]
        out_of_range = df[(df[col] < low) | (df[col] > high)].index.tolist()
        return out_of_range
    
    def check_irradiance_night_sentinel(self, df: pd.DataFrame) -> int:
        """检查夜间哨兵值 -1 是否已被正确替换为 0"""
        mask = df['irradiance_fcst'] == -1.0
        return mask.sum()
    
    def run_full_check(self, df: pd.DataFrame, station_id: int) -> Dict:
        """运行完整的数据质量检查"""
        results = {
            'station_id': station_id,
            'timestamp': datetime.utcnow().isoformat(),
            'n_samples': len(df),
            'missing_values': self.check_missing_values(df),
            'night_sentinel_remaining': self.check_irradiance_night_sentinel(df),
            'warnings': [],
        }
        
        # 检查各列范围
        for col in self.EXPECTED_RANGES:
            if col in df.columns:
                out_of_range = self.check_out_of_range(df, col)
                if out_of_range:
                    results['warnings'].append(
                        f"Column '{col}': {len(out_of_range)} samples out of range "
                        f"[{self.EXPECTED_RANGES[col]}]"
                    )
        
        return results


class SlidingWindowBuffer:
    """滑动窗口缓冲区
    维护 lookback=96 的历史数据队列，用于实时特征构造
    使用双端队列实现高效的首尾插入删除
    """
    from collections import deque
    
    def __init__(self, lookback: int = 96, feature_cols: List[str] = None):
        self.lookback = lookback
        # MDPI 6 特征: 已去 pressure (8 列 = time + 6 特征 + power)
        self.feature_cols = feature_cols or [
            'time', 'irradiance_fcst', 'wind_speed', 'wind_dir',
            'temperature', 'humidity', 'irradiance_obs', 'power'
        ]
        self.queue = self.deque()
        self.n_inserted = 0
        self.cache = {}  # cache by timestamp for O(1) lookup
    
    def add_sample(self, row: Dict) -> bool:
        """添加一个新样本到缓冲区"""
        ts_str = str(row['time'])
        
        if ts_str in self.cache:
            return False  # duplicate
        
        # Convert to dict with all expected columns
        sample = {col: row.get(col, 0.0) for col in self.feature_cols}
        self.queue.append(sample)
        self.cache[ts_str] = sample
        self.n_inserted += 1
        
        # Trim if exceeding lookback
        if len(self.queue) > self.lookback:
            old_sample = self.queue.popleft()
            old_ts = str(old_sample['time'])
            del self.cache[old_ts]
        
        return True
    
    def get_window(self) -> Optional[np.ndarray]:
        """获取完整的 lookback 窗口"""
        if len(self.queue) < self.lookback:
            return None
        
        window_data = []
        for sample in self.queue:
            features = [sample.get(col, 0.0) for col in self.feature_cols]
            window_data.append(features)
        
        return np.array(window_data)
    
    def clear(self):
        """清空缓冲区"""
        self.queue.clear()
        self.cache.clear()
        self.n_inserted = 0
    
    def size(self) -> int:
        return len(self.queue)


class DataAccessor:
    """统一的数据访问层
    提供 CSV 导入、SQLite 查询、缓存管理等功能
    """
    
    def __init__(self, db_uri: str):
        self.db_uri = db_uri
        self.qc = DataQualityChecker()
        self.buffers = {}  # per-station sliding window buffers
        
        # Import SQLAlchemy
        from flask_sqlalchemy import SQLAlchemy
        from flask import Flask
        
        self.app = Flask(__name__)
        self.app.config['SQLALCHEMY_DATABASE_URI'] = db_uri
        self.app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
        self.db = SQLAlchemy(self.app)
        
        # Lazy-loaded model references (set once via _bind_models())
        self._PredictionResult = None
        self._AlertRecord = None
    
    def _bind_models(self, PredictionResult_cls, AlertRecord_cls):
        """绑定模型类（由 app.py 调用以解决循环导入）"""
        self._PredictionResult = PredictionResult_cls
        self._AlertRecord = AlertRecord_cls
    
    @property
    def PredictionResult(self):
        if self._PredictionResult is None:
            raise RuntimeError("Models not bound. Call accessor._bind_models() first.")
        return self._PredictionResult
    
    @property
    def AlertRecord(self):
        if self._AlertRecord is None:
            raise RuntimeError("Models not bound. Call accessor._bind_models() first.")
        return self._AlertRecord
    
    def import_csv_batch(self, csv_path: str, station_id: int, 
                         dry_run: bool = False) -> Dict:
        """批量导入 CSV 数据到数据库
        
        Args:
            csv_path: CSV 文件路径
            station_id: 场站 ID
            dry_run: 如果为 True, 仅做质量检查不写入数据库
        
        Returns:
            包含导入统计和质量检查结果
        """
        import pandas as pd
        
        t_start = time.time()
        
        # Load CSV
        df = pd.read_csv(csv_path)
        df['time'] = pd.to_datetime(df['time'])
        
        results = {
            'csv_path': csv_path,
            'station_id': station_id,
            'total_rows': len(df),
            'imported': 0,
            'skipped_duplicates': 0,
            'quality_checks': {},
            'elapsed_s': 0,
        }
        
        # Run quality checks
        qc_results = self.qc.run_full_check(df, station_id)
        results['quality_checks'] = qc_results
        
        # Check for duplicates (simple version)
        existing_count = self._count_existing(station_id)
        
        if dry_run:
            results['status'] = 'dry_run_complete'
            return results
        
        try:
            with self.db.app_context():
                imported = 0
                skipped = 0
                
                for _, row in df.iterrows():
                    # Check if already exists (by timestamp)
                    ts_str = row['time'].isoformat()
                    exists = self.PredictionResult.query.filter_by(
                        station_id=station_id,
                        created_at=row['time']
                    ).first()
                    
                    if exists:
                        skipped += 1
                        continue
                    
                    # Insert
                    pred = self.PredictionResult(
                        station_id=station_id,
                        timestamp=row['time'],
                        predicted_power=float(row.get('power', 0)),
                        actual_power=None,  # will be updated later
                        irradiance_obs=float(row.get('irradiance_obs', 0)),
                        forecast_horizon=4,
                    )
                    self.db.session.add(pred)
                    imported += 1
                
                self.db.session.commit()
                
                results['imported'] = imported
                results['skipped_duplicates'] = skipped
                results['status'] = 'success'
                
        except Exception as e:
            self.db.session.rollback()
            results['status'] = f'error: {str(e)}'
        
        results['elapsed_s'] = time.time() - t_start
        return results
    
    def query_recent(self, station_id: int, hours: int = 24, limit: int = 100) -> List[Dict]:
        """查询最近 N 小时的记录。

        演示数据为历史时段，以库中该站点最新时刻为锚点回推，避免用当前
        UTC 时间做 cutoff 导致历史数据恒为空。
        """
        from flask import current_app
        from sqlalchemy import func as sa_func

        latest = self.PredictionResult.query.with_entities(
            sa_func.max(self.PredictionResult.timestamp)
        ).filter(self.PredictionResult.station_id == station_id).scalar()
        if latest is None:
            return []
        cutoff = latest - timedelta(hours=hours)

        predictions = self.PredictionResult.query.filter(
            self.PredictionResult.station_id == station_id,
            self.PredictionResult.timestamp >= cutoff
        ).order_by(
            self.PredictionResult.timestamp.desc()
        ).limit(limit).all()

        return [p.to_dict() for p in predictions]
    
    def get_sliding_buffer(self, station_id: int, feature_cols: List[str] = None) -> SlidingWindowBuffer:
        """获取或创建指定站点的滑动窗口缓冲区"""
        if station_id not in self.buffers:
            self.buffers[station_id] = SlidingWindowBuffer(
                lookback=96,
                feature_cols=feature_cols
            )
        return self.buffers[station_id]
    
    def log_alert(self, alert_type: str, severity: str, message: str,
                  source: str = 'data_layer', related_prediction_id: int = None):
        """记录一条告警"""
        alert = self.AlertRecord(
            alert_type=alert_type,
            severity=severity,
            message=message,
            source=source,
            related_prediction_id=related_prediction_id,
        )
        self.db.session.add(alert)
        self.db.session.commit()
    
    def _count_existing(self, station_id: int) -> int:
        """统计已存在的记录数（辅助函数）"""
        from flask import current_app
        return self.PredictionResult.query.filter_by(
            station_id=station_id
        ).count()


# Singleton instance
_DATA_ACCESSOR = None

def get_accessor(db_uri: str) -> DataAccessor:
    """获取或创建 DataAccessor 单例"""
    global _DATA_ACCESSOR
    if _DATA_ACCESSOR is None:
        _DATA_ACCESSOR = DataAccessor(db_uri)
    elif _DATA_ACCESSOR.db_uri != db_uri:
        _DATA_ACCESSOR = DataAccessor(db_uri)
    return _DATA_ACCESSOR


if __name__ == '__main__':
    # Quick test
    import os
    
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    DB_PATH = os.path.join(BASE_DIR, 'data', 'pv_decision.db')
    db_uri = f'sqlite:///{DB_PATH}'
    
    accessor = get_accessor(db_uri)
    
    print("=" * 60)
    print("Data Layer Test")
    print("=" * 60)
    
    # Test sliding buffer
    buf = accessor.get_sliding_buffer(1)
    test_row = {
        'time': datetime.now(),
        'irradiance_fcst': 0.5,
        'wind_speed': 0.3,
        'wind_dir': 180.0,
        'temperature': 0.2,
        'humidity': 0.4,
        'irradiance_obs': 500.0,
        'power': 1.5,
    }
    
    buf.add_sample(test_row)
    print(f"Buffer size after 1 insert: {buf.size()}")
    
    print("\nData layer test PASSED.")
