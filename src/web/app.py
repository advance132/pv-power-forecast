"""基于 CNN-BiLSTM 的光伏发电决策系统 — 主应用入口
阶段 3.1 & 3.2: 基础设施 + 数据接入与管理层
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import json
import time
from datetime import datetime
import numpy as np
import torch

# 添加父目录到路径
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE)

from flask import Flask, jsonify, request
from flask_sqlalchemy import SQLAlchemy

app = Flask(__name__)

# Configure base directory for imports
app.config['BASE_DIR'] = BASE

# ============================================================
# 配置加载
# ============================================================
def load_config():
    """从 configs/config.yaml 加载配置"""
    config_path = os.path.join(BASE, 'configs', 'config.yaml')
    try:
        import yaml
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except ImportError:
        # 如果 PyYAML 未安装，使用简单解析
        config = {}
        with open(config_path, 'r', encoding='utf-8') as f:
            for line in f:
                if ':' in line and not line.strip().startswith('#'):
                    key, val = line.split(':', 1)
                    config[key.strip()] = val.strip()
        return config

CONFIG = load_config()
# Use absolute path for database to avoid working directory issues
DB_PATH = os.path.join(BASE, 'data', 'pv_decision.db')
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)  # Ensure data dir exists
DB_URI = f'sqlite:///{DB_PATH}'

# ============================================================
# 数据库初始化
# ============================================================
app.config['SQLALCHEMY_DATABASE_URI'] = DB_URI
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Register data layer blueprint (Phase 3.2) — lazy accessor
from src.data.routes import data_bp
app.register_blueprint(data_bp, url_prefix='/api/data')

# Register feature engineering blueprint (Phase 3.3) — lazy init via get_feature_pipeline()
from src.data.feature_routes import feature_bp
app.register_blueprint(feature_bp, url_prefix='/api/features')

# Initialize prediction service (Phase 3.4)
import os
MODEL_DIR = os.path.join(BASE, 'models', 'saved')
from src.data.predict_service import get_or_create_predict_svc
PREDICT_SERVICE = get_or_create_predict_svc(MODEL_DIR)
PREDICT_SERVICE._db = None  # Will be set on first access
PREDICT_SERVICE._PredictionResult = None

# Initialize rule engine (Phase 3.5)
from src.data.rule_engine import get_rule_engine
RULE_ENGINE = get_rule_engine()


class BaseModel(db.Model):
    """所有表的基类，包含创建/更新时间戳"""
    __abstract__ = True
    
    id = db.Column(db.Integer, primary_key=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


# --- 预测结果表 ---
class PredictionResult(BaseModel):
    """存储历史预测结果，用于回看和分析"""
    __tablename__ = 'predictions'
    
    station_id = db.Column(db.Integer, nullable=False, index=True)
    timestamp = db.Column(db.DateTime, nullable=False, index=True)
    predicted_power = db.Column(db.Float, nullable=False)
    actual_power = db.Column(db.Float, nullable=True)
    irradiance_obs = db.Column(db.Float, nullable=True)
    forecast_horizon = db.Column(db.Integer, default=4)
    # 历史回填的真实特征列 (与训练特征一致; 实时预测记录为 NULL)
    irradiance_fcst = db.Column(db.Float, nullable=True)
    wind_speed = db.Column(db.Float, nullable=True)
    wind_dir = db.Column(db.Float, nullable=True)
    temperature = db.Column(db.Float, nullable=True)
    pressure = db.Column(db.Float, nullable=True)
    humidity = db.Column(db.Float, nullable=True)
    power = db.Column(db.Float, nullable=True)
    record_type = db.Column(db.String(20), default='prediction')
    
    def to_dict(self):
        return {
            'id': self.id,
            'station_id': self.station_id,
            'timestamp': self.timestamp.isoformat(),
            'predicted_power': self.predicted_power,
            'actual_power': self.actual_power,
            'irradiance_obs': self.irradiance_obs,
            'forecast_horizon': self.forecast_horizon,
            'record_type': self.record_type or 'prediction',
        }


# --- 告警记录表 ---
class AlertRecord(BaseModel):
    """存储设备异常和偏差预警记录"""
    __tablename__ = 'alerts'
    
    alert_type = db.Column(db.String(50), nullable=False, index=True)
    severity = db.Column(db.String(20), nullable=False)  # info/warning/critical
    message = db.Column(db.Text, nullable=False)
    source = db.Column(db.String(100))  # 来源: power_pred/fault_detect/rule_engine
    related_prediction_id = db.Column(db.Integer, db.ForeignKey('predictions.id'), nullable=True)
    
    def to_dict(self):
        return {
            'id': self.id,
            'alert_type': self.alert_type,
            'severity': self.severity,
            'message': self.message,
            'source': self.source,
            'related_prediction_id': self.related_prediction_id,
            'created_at': self.created_at.isoformat(),
        }


# --- 系统状态表 ---
class SystemStatus(BaseModel):
    """轻量级心跳表，监控系统存活"""
    __tablename__ = 'system_status'
    
    last_heartbeat = db.Column(db.DateTime, default=datetime.utcnow)
    uptime_seconds = db.Column(db.Float)
    active_requests = db.Column(db.Integer, default=0)


# ============================================================
# 模型管理器（懒加载）
# ============================================================
class ModelManager:
    """延迟加载模型，避免启动时阻塞"""
    
    def __init__(self):
        self.cnn_bilstm = None
        self.loaded = False
        self.load_time_ms = None
    
    def load_model(self):
        """加载 CNN-BiLSTM 模型"""
        t0 = time.time()
        
        from src.models.cnn_bilstm import build_model
        
        model_dir = os.path.join(BASE, 'models', 'saved')
        model_path = os.path.join(model_dir, 'station1_CNN-BiLSTM_ultra_short.pt')
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # MDPI 6 特征 (无 pressure); 实际推理以 PREDICT_SERVICE 从 checkpoint 推导的 input_size 为准
        model = build_model('CNN-BiLSTM', input_size=6, horizon=4)
        ckpt = torch.load(model_path, map_location='cpu')
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
        
        self.cnn_bilstm = model
        self.loaded = True
        self.load_time_ms = (time.time() - t0) * 1000
        print(f"[ModelManager] Model loaded in {self.load_time_ms:.2f}ms")
        
        return self.cnn_bilstm
    
    def get_or_load(self):
        """获取模型，若未加载则先加载"""
        if not self.loaded:
            return self.load_model()
        return self.cnn_bilstm


MODEL_MANAGER = ModelManager()


# ============================================================
# 工具函数
# ============================================================
def preprocess_features(X_batch: np.ndarray) -> torch.Tensor:
    """标准化特征输入（根据训练时使用的 StandardScaler）"""
    # TODO: 这里需要保存每个站点的 scaler
    # 简化版：假设输入已经是归一化的
    import torch
    return torch.FloatTensor(X_batch).unsqueeze(0)  # add batch dimension


# ============================================================
# API 路由
# ============================================================

@app.route('/status', methods=['GET'])
def status():
    """服务健康检查接口"""
    t_start = time.time()
    
    uptime = time.time() - app.config.get('start_time', time.time())
    
    # 写心跳到 system_status (连续运行监控)
    try:
        from sqlalchemy import text
        with db.engine.connect() as conn:
            conn.execute(text(
                "INSERT INTO system_status (last_heartbeat, uptime_seconds, "
                "active_requests, created_at, updated_at) "
                "VALUES (:hb, :up, :ar, :ca, :ca)"
            ), {'hb': datetime.utcnow(), 'up': uptime, 'ar': 0,
                'ca': datetime.utcnow()})
            # 仅保留最近 1000 条心跳
            conn.execute(text(
                "DELETE FROM system_status WHERE id NOT IN "
                "(SELECT id FROM system_status ORDER BY id DESC LIMIT 1000)"))
            conn.commit()
    except Exception as e:
        print(f"[WARN] heartbeat write failed: {e}")
    
    status_info = {
        'service': 'PV Decision System',
        'version': '0.1.0',
        'timestamp': datetime.utcnow().isoformat(),
        'uptime': uptime,
        # 模型状态以实际推理服务为准 (懒加载, 首次 predict 后为 loaded)
        'model_loaded': bool(getattr(PREDICT_SERVICE, 'loaded', False)),
        'model_load_time_ms': getattr(PREDICT_SERVICE, 'load_time_ms', None),
        'database': 'connected',
        'response_time_ms': (time.time() - t_start) * 1000,
    }
    
    return jsonify(status_info)


@app.route('/api/rules', methods=['GET'])
def get_rules():
    """返回规则引擎当前生效的配置阈值 (可配置约束联调)"""
    return jsonify({
        'success': True,
        'rules': RULE_ENGINE.config.get('rules', {}),
        'alerts_enabled': RULE_ENGINE.config.get('alerts', {}),
        'config_source': 'configs/config.yaml',
    })


@app.route('/api/models', methods=['GET'])
def list_models():
    """列出 models/saved 下全部 checkpoint 及真实加载状态 (B1 修复: 不再硬编码)"""
    items = PREDICT_SERVICE.list_available_models()
    for m in items:
        # status 由 list_available_models 按多路缓存真实驻留状态给出
        m['loaded_in_memory'] = PREDICT_SERVICE.is_loaded(m['name'])

    return jsonify({
        'models': items,
        'count': len(items),
        'cached': PREDICT_SERVICE.loaded_models,
    })


@app.route('/', methods=['GET'])
def home():
    """Serve frontend dashboard"""
    from flask import send_from_directory
    return send_from_directory(app.template_folder, 'index.html')


def _run_prediction(features, station_id, metadata, model_name):
    """预测公共流程: 推理 -> 规则引擎 -> 告警入库 -> SLA 判定

    Args:
        features: np.ndarray [batch, seq, feat]
        station_id: 场站 ID
        metadata: 请求元数据
        model_name: PREDICT_SERVICE checkpoint 名 (超短期/短期)
    Returns:
        (response_dict, http_status)
    """
    t_start = time.time()

    # Ensure 3D: (batch, seq_len, features)
    if features.ndim == 2:
        features = features.reshape(1, *features.shape)

    # Use PredictService for inference (lazy load per route)
    result = PREDICT_SERVICE.predict(features,
                                     station_id=station_id,
                                     metadata=metadata,
                                     model_name=model_name)

    if not result.get('success'):
        return result, 500

    elapsed_ms = result['elapsed_ms']

    # Apply rule engine
    rule_result = RULE_ENGINE.apply_rules(result, station_id)
    result['recommendations'] = rule_result.get('recommendations', [])
    result['alerts'] = rule_result.get('alerts', [])

    # 持久化告警到 alerts 表 (预警列表数据源)
    if result['alerts']:
        try:
            from sqlalchemy import text
            # 优先用本次预测行的真实 id, 取不到时回退到 MAX(id)
            rid = result.get('prediction_id')
            with db.engine.connect() as conn:
                if rid is None:
                    rid = conn.execute(
                        text("SELECT MAX(id) FROM predictions")).scalar()
                for a in result['alerts']:
                    conn.execute(text(
                        "INSERT INTO alerts (alert_type, severity, message, "
                        "source, related_prediction_id, created_at, updated_at) "
                        "VALUES (:t, :s, :m, 'rule_engine', :rid, :ca, :ca)"
                    ), {'t': a.get('type', 'rule'), 's': a.get('severity', 'warning'),
                        'm': a.get('message', ''), 'rid': rid,
                        'ca': datetime.utcnow()})
                conn.commit()
        except Exception as e:
            print(f"[WARN] alert persist failed: {e}")

    # Check SLA
    result['timing_status'] = 'OK' if elapsed_ms <= 2000 else 'WARNING'
    if elapsed_ms > 2000:
        print(f"[WARN] Prediction latency: {elapsed_ms:.0f}ms exceeds 2s SLA")

    return result, 200


@app.route('/api/predict', methods=['POST'])
def predict():
    """超短期功率预测接口 (1h horizon, 4 步)

    Request body (JSON):
    {
        "station_id": 1,
        "features": [...],  // [96, 6] or [batch, 96, 6] (MDPI 6 特征)
        "metadata": {...}   // optional: time, weather data
    }

    Response includes prediction + rule engine recommendations + alerts
    """
    try:
        data = request.get_json()
        features = np.array(data['features'])
        metadata = data.get('metadata', {})
        station_id = int(metadata.get('station_id', data.get('station_id', 1)))

        result, status_code = _run_prediction(
            features, station_id, metadata, PREDICT_SERVICE.DEFAULT_MODEL)
        return jsonify(result), status_code

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e),
        }), 500


@app.route('/api/predict_short', methods=['POST'])
def predict_short():
    """短期功率预测接口 (4h horizon, 16 步 x 15min)

    Request body (JSON):
    {
        "station_id": 1,
        "features": [...],  // [96, 6] 时自动取前 5 列喂短期模型; 或直接传 [96, 5]
        "metadata": {...}
    }

    与 /api/predict 同构: 返回 success/prediction(16步)/prediction_scaled/
    horizon=16/elapsed_ms/timing_sla/recommendations/alerts; 预测入库
    forecast_horizon=16。
    """
    try:
        data = request.get_json()
        features = np.array(data['features'])
        metadata = data.get('metadata', {})
        station_id = int(metadata.get('station_id', data.get('station_id', 1)))

        result, status_code = _run_prediction(
            features, station_id, metadata, PREDICT_SERVICE.SHORT_MODEL)
        return jsonify(result), status_code

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e),
        }), 500


@app.route('/api/alerts', methods=['GET'])
def list_alerts():
    """查询最近告警记录"""
    limit = request.args.get('limit', 50, type=int)
    alerts = AlertRecord.query.order_by(AlertRecord.created_at.desc()).limit(limit).all()
    return jsonify({
        'alerts': [a.to_dict() for a in alerts],
        'count': len(alerts),
    })


@app.route('/api/predictions/recent', methods=['GET'])
def recent_predictions():
    """查询最近预测结果"""
    limit = request.args.get('limit', 100, type=int)
    station_id = request.args.get('station_id', None)
    
    query = PredictionResult.query
    if station_id:
        query = query.filter(PredictionResult.station_id == station_id)
    
    predictions = query.order_by(PredictionResult.timestamp.desc()).limit(limit).all()
    return jsonify({
        'success': True,
        'predictions': [p.to_dict() for p in predictions],
        'count': len(predictions),
    })


# ============================================================
# 启动与生命周期管理
# ============================================================
def init_db():
    """初始化数据库表结构"""
    with app.app_context():
        db.create_all()
        print("[InitDB] Database tables created successfully")


if __name__ == '__main__':
    # Record start time
    app.config['start_time'] = time.time()
    
    # Initialize database
    init_db()
    
    # Log startup
    print("=" * 60)
    print("Starting PV Decision System v0.1.0")
    print("=" * 60)
    print(f"Database: {DB_URI}")
    print(f"Config loaded: {len(CONFIG)} entries")
    print(f"Feature Pipeline: Initialized (Stage 3.3)")
    print(f"Predict Service: Lazy load from {MODEL_DIR}")
    print(f"Rule Engine: Initialized (Stage 3.5)")
    print(f"Frontend: templates/index.html")
    
    # Launch Flask (dev mode only — change for production)
    app.run(
        host=CONFIG.get('web', {}).get('host', '127.0.0.1'),
        port=CONFIG.get('web', {}).get('port', 5000),
        debug=CONFIG.get('web', {}).get('debug', True),
        use_reloader=False,  # disable reloader for cleaner logging
    )
