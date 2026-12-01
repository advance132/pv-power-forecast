"""特征工程 API 路由 — 阶段 3.3
提供滑动窗口查询、物理特征计算、天气场景分析等 REST 接口。
注册到 Flask Blueprint,在 app.py 启动时加载。
"""
from datetime import datetime, timedelta
import numpy as np
from flask import Blueprint, request, jsonify

# Create blueprint for feature engineering endpoints
feature_bp = Blueprint('features', __name__)


@feature_bp.route('/get/<int:station_id>', methods=['GET'])
def get_model_input(station_id):
    """获取模型输入 (标准化窗口数据 + 元数据)
    
    Query params: hours_back (default 24)
    Returns: {
        'X': np.ndarray [1, 96, 6],
        'metadata': {...}  // weather info, timestamps, etc.
    }
    """
    try:
        from src.data.feature_engine import get_feature_pipeline
        from datetime import datetime as dt
        
        hours_back_str = request.args.get('hours_back')
        # Default to full history (None/omitted) for demo purposes; 
        # only restrict if explicitly requested
        hours_back = int(hours_back_str) if hours_back_str is not None else None
        
        # 演示日期参数: time=YYYY-MM-DD 或 YYYY-MM-DD HH:MM (选中该时间点及其之前的窗口)
        end_time = None
        time_str = request.args.get('time')
        if time_str:
            for fmt in ('%Y-%m-%d %H:%M', '%Y-%m-%d %H:%M:%S', '%Y-%m-%d'):
                try:
                    end_time = dt.strptime(time_str, fmt)
                    if end_time.hour == 0 and end_time.minute == 0:
                        # 仅日期时取当日 23:45 (白天窗口最完整)
                        end_time = end_time.replace(hour=23, minute=45)
                    break
                except ValueError:
                    continue
            if end_time is None:
                return jsonify({'success': False, 'error': f'无法解析 time 参数: {time_str}'}), 400
        
        pipe = get_feature_pipeline()
        
        # Sync specific station (end_time 传递到窗口定位)
        n_synced = pipe.window_mgr.sync_from_db(station_id, hours_back=hours_back,
                                                end_time=end_time)
        
        input_data = pipe.get_model_input(station_id, end_time=end_time)
        
        if 'error' in input_data:
            return jsonify({
                'success': False,
                'error': input_data['error'],
            }), 400
        
        # Convert numpy arrays to lists for JSON serialization
        X = input_data['X'].tolist()

        return jsonify({
            'success': True,
            'X': X,
            'metadata': input_data['metadata'],
            # 6 特征名列表 (与训练顺序一致), 便于前端展示与验收核对
            'feature_cols': list(pipe.window_mgr.MODEL_FEATURE_COLS),
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@feature_bp.route('/report/<int:station_id>', methods=['GET'])
def feature_report(station_id):
    """生成综合特征报告 (含物理指标)
    
    Returns comprehensive analysis including physical metrics.
    """
    try:
        from src.data.feature_engine import get_feature_pipeline
        
        pipe = get_feature_pipeline()
        report = pipe.get_feature_report(station_id)

        if 'error' in report:
            return jsonify({'success': False, 'error': report['error']}), 400

        # X 为 ndarray, jsonify 前转 list (与 /get 路由一致)
        if 'X' in report:
            report['X'] = report['X'].tolist()

        return jsonify(report)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@feature_bp.route('/buffer/status', methods=['GET'])
def buffer_status():
    """查看各站点滑动缓冲区状态"""
    try:
        from src.data.feature_engine import get_feature_pipeline
        
        pipe = get_feature_pipeline()
        status = pipe.window_mgr.status_all()
        
        return jsonify({
            'success': True,
            'buffers': status,
            'total_buffers': len(status),
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@feature_bp.route('/weather/classify', methods=['POST'])
def classify_weather():
    """对指定站点的历史数据进行天气分类
    
    Request body:
    {
        "station_id": 1,
        "hours_back": 24
    }
    
    Returns: distribution of weather types with sample sizes.
    """
    try:
        from src.data.feature_engine import WeatherClassifier
        from sqlalchemy import create_engine, select, func
        from src.web.app import PredictionResult as PR
        from src.web.app import app
        
        data = request.get_json()
        station_id = int(data.get('station_id', 1))
        hours_back = int(data.get('hours_back', 24))
        
        classifier = WeatherClassifier()
        # timestamp 列是 DateTime，cutoff 必须是 datetime 而非浮点 epoch；
        # 且数据集为历史数据，以库中该站点最新时刻为锚点回推，避免用当前时间导致查空。
        engine = create_engine(app.config['SQLALCHEMY_DATABASE_URI'])
        tbl = PR.__table__
        with engine.connect() as conn:
            latest = conn.execute(
                select(func.max(tbl.c.timestamp)).where(tbl.c.station_id == station_id)
            ).scalar()
            if latest is None:
                return jsonify({
                    'success': True, 'station_id': station_id,
                    'sample_count': 0,
                    'classification_distribution': {'Sunny': 0, 'Cloudy': 0, 'Rainy': 0},
                    'message': 'No data for station',
                })
            cutoff = latest - timedelta(hours=hours_back)

            stmt = select(func.count()).where(
                tbl.c.station_id == station_id,
                tbl.c.timestamp >= cutoff
            )
            n_total = conn.execute(stmt).scalar() or 0

            # Sample subset for classification (max 1000 points)
            sample_size = min(n_total, 1000)
            stmt_sample = select(tbl.c.irradiance_obs).where(
                tbl.c.station_id == station_id,
                tbl.c.timestamp >= cutoff
            ).limit(sample_size)
            
            rows = conn.execute(stmt_sample).fetchall()
            irr_series = np.array([r[0] or 0.0 for r in rows])
            
            # Classify
            samples_per_window = 4  # Assume ~4 records per hour * 24h lookback
            n_windows = max(len(irr_series) // 4, 1)
            classifications = np.zeros(n_windows, dtype=int)
            
            for i in range(n_windows):
                start_idx = i * 4
                end_idx = min(start_idx + 4, len(irr_series))
                slice_irr = irr_series[start_idx:end_idx]
                
                cls = classifier.classify_by_variance(slice_irr)
                classifications[i] = cls
        
        # Count distribution
        dist = {
            'Sunny': int(np.sum(classifications == 0)),
            'Cloudy': int(np.sum(classifications == 1)),
            'Rainy': int(np.sum(classifications == 2)),
        }
        
        return jsonify({
            'success': True,
            'station_id': station_id,
            'sample_count': len(irr_series),
            'classification_distribution': dist,
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500
