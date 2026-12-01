"""预测服务 — 阶段 3.4 / B2 短期路线接入
提供:
1. 多模型多路懒加载与推理接口 (超短期 ultra_short + 短期 short_term 同时驻留)
2. /api/predict (超短期 4 步) 与 /api/predict_short (短期 16 步) 的后端服务
3. 端到端时延监控 (要求 ≤2s)
4. 预测结果自动入库 (forecast_horizon 随模型自动取 4/16)

模型 checkpoint 命名: station1_<MODEL>_<route>.pt
  MODEL ∈ {CNN-BiLSTM, LSTM, BiLSTM, CNN-LSTM, GRU}
  route ∈ {ultra_short (horizon=4, 6特征), short_term (horizon=16, 5特征)}
输入维与输出步长均从 state_dict 自动推导, 不写死。
"""
import os
import time
import json
import numpy as np
import torch
from datetime import datetime

# Model imports
from src.models.cnn_bilstm import build_model, MODEL_REGISTRY


class PredictionService:
    """多路线预测服务

    职责:
    - 按 checkpoint 文件名 + state_dict 自动推导架构/输入维/输出步长并严格加载
    - 多路缓存 (dict): 超短期与短期模型可同时驻留内存
    - CPU 环境下优化推理速度
    - 记录预测时延并告警 (>2s)
    - 输出反标准化为物理功率 (kW; 训练 scaler 逆变换)
    - 自动保存预测结果到 SQLite
    """

    # 默认模型 (/api/predict 的回归行为不变, 日间 kW 量级已验证)
    DEFAULT_MODEL = 'station1_CNN-BiLSTM_ultra_short'
    # 短期路线默认模型 (4 小时, 16 步 x 15min; /api/predict_short)
    SHORT_MODEL = 'station1_CNN-BiLSTM_short_term'

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        # 多路缓存: {模型文件名(不含.pt): torch模型}
        self._cache = {}
        # 缓存元信息: {模型文件名: {arch, route, input_size, horizon}}
        self._cache_meta = {}
        self.load_time_ms = None
        self._scaler_meta = None

        # Import DB components from app context (lazy)
        self._db = None
        self._PredictionResult = None

    @property
    def loaded(self) -> bool:
        """是否已有任一模型驻留内存 (向后兼容 /status 与旧调用方)"""
        return len(self._cache) > 0

    def is_loaded(self, model_name: str) -> bool:
        """指定 checkpoint 是否已加载驻留"""
        return model_name in self._cache

    @property
    def loaded_models(self) -> list:
        """当前驻留的模型名列表"""
        return list(self._cache)

    def _load_scaler_meta(self, station_id: int = 1):
        """加载训练标准化参数 (mean/std), 用于特征标准化与预测反标准化"""
        if self._scaler_meta is not None:
            return self._scaler_meta
        # data/features/scaler_meta_station<id>.json (由 scripts/export_scaler_meta.py 生成)
        base = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        path = os.path.join(base, 'data', 'features',
                            f'scaler_meta_station{station_id}.json')
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                self._scaler_meta = json.load(f)['scaler']
        else:
            self._scaler_meta = None
        return self._scaler_meta

    def inverse_transform_power(self, scaled_pred: np.ndarray, station_id: int = 1) -> np.ndarray:
        """将标准化空间的预测值反标准化为物理功率 (kW)"""
        smeta = self._load_scaler_meta(station_id)
        if smeta and 'power' in smeta:
            mean = smeta['power']['mean']
            std = smeta['power']['std']
            return scaled_pred * std + mean
        return scaled_pred

    @property
    def db(self):
        """获取数据库引擎 (第一次调用时初始化)"""
        if self._db is None:
            from sqlalchemy import create_engine
            from src.web.app import app
            db_uri = app.config.get('SQLALCHEMY_DATABASE_URI', '')
            self._db = create_engine(db_uri)
        return self._db

    @property
    def PredictionResult(self):
        """获取模型类 (第一次调用时导入)"""
        if self._PredictionResult is None:
            from src.web.app import PredictionResult as PR
            self._PredictionResult = PR
        return self._PredictionResult

    @staticmethod
    def _parse_name(model_name: str):
        """从 checkpoint 文件名解析 (arch, route)

        命名: station1_<MODEL>_<route>, route ∈ {ultra_short, short_term}
        route 本身含下划线, 不能简单 rsplit('_', 1)。
        """
        rest = model_name[len('station1_'):] if model_name.startswith('station1_') else model_name
        for suffix, route in (('_ultra_short', 'ultra_short'),
                              ('_short_term', 'short_term')):
            if rest.endswith(suffix):
                return rest[:-len(suffix)], route
        raise ValueError(f"无法解析模型文件名: {model_name}")

    def load_model(self, model_name: str = None):
        """加载指定模型 (按 checkpoint 自动推导架构/输入维/输出步长)

        Args:
            model_name: 模型文件名 (不含 .pt 后缀), 命名格式 station1_<MODEL>_<route>

        Returns:
            torch.nn.Module: 加载的模型
        """
        if model_name is None:
            model_name = self.DEFAULT_MODEL
        t_start = time.time()

        if model_name in self._cache:
            return self._cache[model_name]  # Already loaded

        model_path = os.path.join(self.model_dir, f'{model_name}.pt')

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # ---- 1. 从文件名解析架构与路线 ----
        arch, route = self._parse_name(model_name)
        if arch not in MODEL_REGISTRY:
            raise ValueError(f"未知模型架构: {arch} (可用: {list(MODEL_REGISTRY.keys())})")
        if route not in ('ultra_short', 'short_term'):
            raise ValueError(f"未知路线: {route} (可用: ultra_short / short_term)")

        # ---- 2. 读 state_dict ----
        ckpt = torch.load(model_path, map_location='cpu', weights_only=True)
        state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt

        # ---- 3. 自动推导 input_size ----
        # 含卷积模型: 首个 Conv1d weight [out_ch, in_ch, k] 的 shape[1]
        input_size = None
        for key, val in state_dict.items():
            if val.ndim == 3 and key.endswith('.weight'):
                input_size = int(val.shape[1])
                break
        # 无卷积 (纯 LSTM/BiLSTM/GRU): 首层 weight_ih_l0 的 shape[1]
        if input_size is None:
            for prefix in ('lstm', 'bilstm', 'gru'):
                key = f'{prefix}.weight_ih_l0'
                if key in state_dict:
                    input_size = int(state_dict[key].shape[1])
                    break
        if input_size is None:
            raise ValueError(f"无法从 checkpoint 推导 input_size: {model_name}")

        # ---- 4. 自动推导 horizon (最后一个全连接层输出维) ----
        fc_weight_keys = [k for k in state_dict
                          if k.startswith('fc.') and k.endswith('.weight')
                          and state_dict[k].ndim == 2]
        if not fc_weight_keys:
            raise ValueError(f"无法从 checkpoint 推导 horizon: {model_name}")
        fc_weight_keys.sort(key=lambda k: int(k.split('.')[1]))
        horizon = int(state_dict[fc_weight_keys[-1]].shape[0])

        # 交叉校验: 路线与 horizon 应一致 (ultra_short=4 / short_term=16)
        expected_h = 16 if route == 'short_term' else 4
        if horizon != expected_h:
            print(f"[WARN] horizon 与路线不一致: {model_name} -> {horizon} (期望 {expected_h})")

        # 交叉校验: scaler 元数据特征数 (仅对 6 特征超短期模型)
        smeta = self._load_scaler_meta(station_id=1)
        if smeta is not None and route == 'ultra_short':
            n_feat_meta = len([k for k in smeta.keys() if k != 'power' and not k.startswith('_')])
            if n_feat_meta != input_size:
                print(f"[WARN] feature count mismatch: checkpoint={input_size}, "
                      f"scaler_meta={n_feat_meta}. 请确认模型已按 MDPI 6 特征重训。")

        # ---- 5. 构建对应架构并严格加载 ----
        kwargs = dict(input_size=input_size, hidden_size=128, num_layers=2, horizon=horizon)
        if arch in ('CNN-BiLSTM', 'CNN-LSTM'):
            kwargs['cnn_channels'] = [64, 128]
        model = build_model(arch, **kwargs)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        model.to('cpu')

        self._cache[model_name] = model
        self._cache_meta[model_name] = {
            'arch': arch, 'route': route,
            'input_size': input_size, 'horizon': horizon,
        }
        self.load_time_ms = round((time.time() - t_start) * 1000, 2)
        print(f"[PredictionService] Loaded '{model_name}' "
              f"({arch}/{route}, in={input_size}, horizon={horizon}) in {self.load_time_ms}ms")

        return self._cache[model_name]

    def predict(self, X_batch: np.ndarray, station_id: int,
                metadata: dict = None, model_name: str = None) -> dict:
        """执行单次预测

        Args:
            X_batch: [batch, seq_len, features] — 超短期 [1,96,6];
                     短期模型可收 [1,96,6] (自动取前 5 列) 或 [1,96,5]
            station_id: 场站 ID
            metadata: 可选元数据 (时间、天气等)
            model_name: 指定 checkpoint; 默认超短期 CNN-BiLSTM

        Returns:
            dict with prediction results including timing info
        """
        if model_name is None:
            model_name = self.DEFAULT_MODEL
        t_start = time.time()

        # Ensure model is loaded
        if model_name not in self._cache:
            self.load_model(model_name)
        model = self._cache[model_name]
        meta = self._cache_meta[model_name]

        X = np.asarray(X_batch, dtype=np.float32)
        # 短期路线 5 特征: 6 特征窗口去掉最后一列 irradiance_obs (取前 5 列预报量)
        if meta['route'] == 'short_term' and X.ndim == 3 and X.shape[2] == 6:
            X = X[:, :, :5]

        # Prepare tensor
        X_torch = torch.FloatTensor(X).to('cpu')

        # Inference
        with torch.no_grad():
            pred = model(X_torch).numpy()   # 标准化空间输出

        elapsed_ms = (time.time() - t_start) * 1000

        # 反标准化为物理功率 (kW)
        pred_phys = self.inverse_transform_power(pred, station_id)

        # Save to database (存物理功率; forecast_horizon 随模型自动 4/16)
        # 带 actual_power 的请求会把实测出力一并入库, 供偏差核查与告警溯源
        pred_id = self._save_prediction(X_batch, pred_phys, station_id, elapsed_ms, metadata)

        # Check timing SLA
        timing_status = "OK" if elapsed_ms <= 2000 else "WARNING"
        if elapsed_ms > 2000:
            print(f"[WARNING] Prediction took {elapsed_ms:.0f}ms (SLA: 2000ms)")

        result = {
            'success': True,
            # 物理功率序列 (kW), 扁平化 [horizon] 便于前端/测试直接使用
            'prediction': pred_phys[0].tolist() if pred_phys.ndim > 1 else [float(pred_phys)],
            'prediction_scaled': pred[0].tolist() if pred.ndim > 1 else [float(pred)],
            'horizon': pred_phys.shape[1] if pred_phys.ndim > 1 else 4,
            'elapsed_ms': round(elapsed_ms, 2),
            'timing_sla': timing_status,
            'model': model_name,
            'model_route': meta['route'],
            'model_loaded_ms': self.load_time_ms,
            'prediction_id': pred_id,
        }

        if metadata:
            result['metadata'] = metadata

        return result

    def _save_prediction(self, X_batch: np.ndarray, pred: np.ndarray,
                         station_id: int, elapsed_ms: float, metadata: dict = None):
        """保存预测结果到 SQLite (irradiance_obs 用物理量纲实测辐照度)

        metadata 若带 actual_power (调用方回传的实测出力), 一并落库,
        使「预测历史」表的实际功率列与偏差可查、告警有真实出处。
        Returns: 新插入记录 id (失败时 None)
        """
        tbl = self.PredictionResult.__table__

        # 与规则引擎口径对齐: 规则用预测序列末步 (prediction[-1]) 判偏差,
        # 因此落库也存末步值, 避免表里显示"均值 vs 实际"的偏差与告警数字打架。
        header_pred = float(np.mean(pred[0])) if pred.ndim > 1 else float(pred)
        last_pred = float(pred[0][-1]) if pred.ndim > 1 else float(pred)
        stored_pred = last_pred

        # 优先取特征管线返回的物理量纲实测辐照度 (W/m²)
        irr_obs = 0.0
        try:
            if metadata and metadata.get('irradiance_obs') is not None:
                irr_obs = float(metadata['irradiance_obs'])
            elif X_batch.ndim == 3 and X_batch.shape[2] >= 6:
                # 兜底: 无 metadata 时仅能取标准化近似值 (调试场景)
                # 6 特征模型空间: irradiance_obs 为最后一列, 索引 5
                irr_obs = float(np.mean(X_batch[-1, :, 5]))
        except Exception:
            irr_obs = 0.0

        # 调用方回传的实测出力 (可选); 无合法值则保持 NULL
        actual = None
        try:
            if metadata and metadata.get('actual_power') not in (None, ''):
                actual = float(metadata['actual_power'])
        except (TypeError, ValueError):
            actual = None

        ins = tbl.insert().values(
            station_id=station_id,
            timestamp=datetime.utcnow(),
            predicted_power=stored_pred,
            actual_power=actual,
            irradiance_obs=irr_obs,
            forecast_horizon=pred.shape[1] if pred.ndim > 1 else 4,
            record_type='prediction',
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        try:
            with self.db.connect() as conn:
                res = conn.execute(ins)
                conn.commit()
                return res.lastrowid
        except Exception as e:
            print(f"[WARN] Failed to save prediction: {e}")
            return None

    def list_available_models(self) -> list:
        """列出 models/saved 下全部 checkpoint (含真实加载状态)"""
        available = []
        if os.path.isdir(self.model_dir):
            for fname in sorted(os.listdir(self.model_dir)):
                if not fname.endswith('.pt'):
                    continue
                name = fname.replace('.pt', '')
                try:
                    arch, route = self._parse_name(name)
                except ValueError:
                    arch, route = name, None
                available.append({
                    'name': name,
                    'path': fname,
                    'arch': arch,
                    'route': route,
                    'horizon': 16 if route == 'short_term' else 4,
                    'status': 'loaded' if name in self._cache else 'available',
                })
        return available


# Singleton instance management
_predict_svc = None

def get_or_create_predict_svc(model_dir: str) -> PredictionService:
    """Get or create PredictionService singleton"""
    global _predict_svc
    if _predict_svc is None or _predict_svc.model_dir != model_dir:
        _predict_svc = PredictionService(model_dir)
    elif _predict_svc._db is None:
        _predict_svc._db = None  # Reset for re-initialization
    return _predict_svc


if __name__ == '__main__':
    print("=" * 60)
    print("Stage 3.4 / B2: Predict Service Quick Test")
    print("=" * 60)

    model_dir = r'models\saved'
    svc = get_or_create_predict_svc(model_dir)

    # List available models
    models = svc.list_available_models()
    print(f"\nAvailable models: {len(models)}")
    for m in models:
        print(f"  - {m}")

    # Try loading both routes
    try:
        model = svc.load_model('station1_CNN-BiLSTM_ultra_short')
        print(f"\n✓ ultra_short loaded, type: {type(model).__name__}")
        result = svc.predict(np.random.randn(1, 96, 6).astype(np.float32), station_id=1)
        print(f"  ultra_short pred len={len(result['prediction'])}, elapsed={result['elapsed_ms']}ms")

        model2 = svc.load_model('station1_CNN-BiLSTM_short_term')
        print(f"✓ short_term loaded, type: {type(model2).__name__}")
        result2 = svc.predict(np.random.randn(1, 96, 6).astype(np.float32), station_id=1)
        print(f"  short_term pred len={len(result2['prediction'])}, elapsed={result2['elapsed_ms']}ms")
        print(f"  cached models: {svc.loaded_models}")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\n✗ Error: {e}")

    print("\nDone!")
