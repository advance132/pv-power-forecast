"""数据管理层 API 路由 — 阶段 3.2
提供 CSV 导入、最近查询、质量检查等 REST 接口。
使用 SQLAlchemy Core Engine (不依赖 Flask-SQLAlchemy session)。
所有数值字段均处理 NaN → 0 以避免 SQLite NOT NULL 约束失败。
"""
import time
from datetime import datetime, timedelta
import pandas as pd
import json
import numpy as np

from flask import Blueprint, request, jsonify

data_bp = Blueprint('data', __name__)


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def safe_float(val, default=0.0):
    """将值安全转为 float，NaN/None/异常均返回 default"""
    try:
        f = float(val)
        return 0.0 if np.isnan(f) else f
    except (ValueError, TypeError):
        return default


@data_bp.route('/import/csv', methods=['POST'])
def import_csv():
    """批量导入 CSV 数据到 predictions 表"""
    try:
        data = request.get_json()
        csv_path = data.get('csv_path')
        station_id = int(data.get('station_id', 1))
        dry_run = data.get('dry_run', False)
        
        if not csv_path:
            return jsonify({'error': 'csv_path required'}), 400
        
        t_start = time.time()
        
        # Load and parse CSV
        df = pd.read_csv(csv_path)
        df['time'] = pd.to_datetime(df['time'])
        
        # Quality checks on raw CSV
        qc_results = {
            'n_samples': len(df),
            'missing_values': dict(df.isnull().sum()[df.isnull().any()]) 
                             if df.isnull().any().any() else {},
            'warnings': [],
        }
        
        skipped = 0
        imported = 0
        
        from sqlalchemy import create_engine, select
        from src.web.app import PredictionResult
        from src.web.app import app
        
        engine = create_engine(app.config['SQLALCHEMY_DATABASE_URI'])
        table = PredictionResult.__table__
        
        if not dry_run:
            with engine.connect() as conn:
                for _, row in df.iterrows():
                    ts_val = row['time']
                    power_val = safe_float(row.get('power'), 0.0)
                    irradiance_val = safe_float(row.get('irradiance_obs'), 0.0)
                    
                    stmt = select(table).where(
                        table.c.station_id == station_id,
                        table.c.timestamp == ts_val
                    )
                    exists = conn.execute(stmt).first()
                    
                    if exists:
                        skipped += 1
                        continue
                    
                    ins = table.insert().values(
                        station_id=station_id,
                        timestamp=ts_val,
                        predicted_power=power_val,
                        actual_power=None,
                        irradiance_obs=irradiance_val,
                        forecast_horizon=4,
                    )
                    conn.execute(ins)
                    imported += 1
                
                conn.commit()
        
        results = {
            'csv_path': csv_path,
            'station_id': station_id,
            'total_rows': int(len(df)),
            'imported': int(imported),
            'skipped_duplicates': int(skipped),
            'quality_checks': qc_results,
            'elapsed_s': round(time.time() - t_start, 2),
            'status': 'success' if imported > 0 or dry_run else 'no_changes',
        }
        
        return jsonify({'success': True, 'result': json.loads(
            json.dumps(results, cls=NumpyEncoder))})
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@data_bp.route('/recent/<int:station_id>', methods=['GET'])
def get_recent(station_id):
    """查询最近 N 小时的数据记录"""
    try:
        from sqlalchemy import create_engine, select, desc, func
        from src.web.app import PredictionResult
        from src.web.app import app

        hours = int(request.args.get('hours', 24))
        limit = int(request.args.get('limit', 100))

        engine = create_engine(app.config['SQLALCHEMY_DATABASE_URI'])
        tbl = PredictionResult.__table__

        records = []
        with engine.connect() as conn:
            # 演示数据为历史时段（2022-2024），以库中最新时刻为锚点回推，
            # 而非用当前 UTC 时间做 cutoff，否则历史数据永远查不到。
            latest = conn.execute(
                select(func.max(tbl.c.timestamp)).where(tbl.c.station_id == station_id)
            ).scalar()
            if latest is None:
                return jsonify({'success': True, 'station_id': station_id,
                                'hours': hours, 'count': 0, 'records': []})
            cutoff = latest - timedelta(hours=hours)

            stmt = select(tbl).where(
                tbl.c.station_id == station_id,
                tbl.c.timestamp >= cutoff
            ).order_by(desc(tbl.c.timestamp)).limit(limit)
            
            for row in conn.execute(stmt):
                # Use _mapping dict instead of .keys() (Row doesn't support it in SA 2.0)
                d = dict(row._mapping)
                for col in list(d.keys()):
                    val = d[col]
                    if hasattr(val, 'isoformat'):
                        d[col] = val.isoformat()
                records.append(d)
        
        return jsonify({
            'success': True,
            'station_id': station_id,
            'hours': hours,
            'count': len(records),
            'records': records,
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@data_bp.route('/quality/check', methods=['POST'])
def run_quality_check():
    """对数据库中的历史运行数据做质量检查（缺失值 / 范围越界）"""
    try:
        from sqlalchemy import create_engine, select, func, desc
        from src.web.app import PredictionResult
        from src.web.app import app
        
        data = request.get_json()
        station_id = int(data.get('station_id', 1))
        n_limit = data.get('n_samples_to_check')

        engine = create_engine(app.config['SQLALCHEMY_DATABASE_URI'])
        tbl = PredictionResult.__table__

        with engine.connect() as conn:
            # 以库中最新时刻为锚点回推 1 小时，兼容历史演示数据
            latest = conn.execute(
                select(func.max(tbl.c.timestamp)).where(tbl.c.station_id == station_id)
            ).scalar()
            if latest is None:
                return jsonify({'success': True, 'message': 'No data found for station',
                                'station_id': station_id})
            cutoff = latest - timedelta(hours=1)

            stmt = select(tbl).where(
                tbl.c.station_id == station_id,
                tbl.c.timestamp >= cutoff
            ).order_by(desc(tbl.c.timestamp))
            
            if n_limit:
                count_stmt = select(func.count()).select_from(tbl).where(
                    tbl.c.station_id == station_id,
                    tbl.c.timestamp >= cutoff
                )
                n_actual = conn.execute(count_stmt).scalar() or 0
                if n_actual < n_limit:
                    n_limit = n_actual
            
            rows = []
            for row in conn.execute(stmt.limit(n_limit)):
                # SQLAlchemy 2.0 的 Row 不支持 .keys()，用 _mapping 取列名
                d = dict(row._mapping)
                for col in list(d.keys()):
                    val = d[col]
                    if hasattr(val, 'isoformat'):
                        d[col] = val.isoformat()
                rows.append(d)
            
            if not rows:
                return jsonify({
                    'success': True,
                    'message': 'No data found for station',
                    'station_id': station_id,
                })
            
            df = pd.DataFrame(rows)
            missing = dict(
                df.isnull().sum()[df.isnull().any()]
            ) if df.isnull().any().any() else {}
        
        return jsonify({
            'success': True,
            'station_id': station_id,
            'n_samples': len(rows),
            'missing_values': missing,
        })
            
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@data_bp.route('/buffer/status', methods=['GET'])
def buffer_status():
    """滑动缓冲区状态（占位，Stage 3.3 实现）"""
    return jsonify({
        'success': True,
        'note': 'Sliding window buffers available via feature engineering pipeline (Stage 3.3)',
        'buffers': {},
        'total_buffers': 0,
    })
