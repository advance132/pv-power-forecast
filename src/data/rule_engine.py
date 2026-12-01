import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

"""规则引擎 — 阶段 3.5
基于预测功率生成运维决策建议。采用可配置规则引擎，将预测功率与逆变器容量、调度计划偏差阈值、储能运行约束放在一起比较。

Rule Types:
- POWER_DEVIATION: Predicted vs Actual deviation threshold
- STORAGE_CHARGE: SOC-based charge/discharge window  
- ANOMALY_DETECTION: Real power below expected curve
- MARGING_WARNING: Buffer threshold exceeded

Config loaded from YAML/JSON, evaluated per prediction request.
"""
import yaml
import json
import os


class RuleEngine:
    """规则引擎 — 计算并输出建议
    
    阈值从 configs/config.yaml 的 rule_engine 段加载 (可在不修改代码的前提下
    通过配置文件调整); 配置文件缺失或未定义时回退到 DEFAULT_CONFIG。
    """
    
    DEFAULT_CONFIG = {
        'rules': {
            'POWER_DEVIATION_THRESHOLD': 0.15,     # 偏差超过此值触发预警
            'STORAGE_SOC_LOW': 0.2,                 # SOC < 20% 开始充电
            'STORAGE_SOC_HIGH': 0.8,                # SOC > 80% 停止充电
            'FAULT_CONFIDENCE': 0.95,               # 故障置信度 > 95% 才报警
            'MAX_POWER_RATED': 1.0,                 # 逆变器容量 (pu)
        },
        'alerts': {
            'enable_power_deviation_alerts': True,
            'enable_storage_scheduling': True,
            'enable_anomaly_detection': True,
        }
    }
    
    def __init__(self, config_path: str = None):
        self.config = self._load_config(config_path)
        self.rules_applied = []
    
    def _load_config(self, config_path: str = None):
        """从 config.yaml 加载 rule_engine 段, 深合并到默认配置"""
        import copy
        cfg = copy.deepcopy(self.DEFAULT_CONFIG)
        if config_path is None:
            base = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))
            config_path = os.path.join(base, 'configs', 'config.yaml')
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                raw = yaml.safe_load(f) or {}
            re_cfg = raw.get('rule_engine', {})
            for k, v in re_cfg.get('rules', {}).items():
                cfg['rules'][k] = v
            for k, v in re_cfg.get('alerts', {}).items():
                cfg['alerts'][k] = v
            print(f"[RuleEngine] 阈值已从 {config_path} 加载: "
                  f"{cfg['rules']}")
        except Exception as e:
            print(f"[RuleEngine] 配置加载失败, 使用默认阈值: {e}")
        return cfg
    
    def apply_rules(self, prediction_data: dict, station_id: int) -> dict:
        """Apply all configured rules and return recommendations + alerts
        
        Args:
            prediction_data: Result from /api/predict
        
        Returns:
            dict with recommendations list and alerts list
        """
        recommendations = []
        alerts = []
        
        if not prediction_data.get('success'):
            return {'error': str(prediction_data.get('error', 'Invalid prediction'))}

        # 防御: 空/非数值预测序列时安全降级 (不触发规则)
        pred_list = prediction_data.get('prediction')
        if not isinstance(pred_list, list) or len(pred_list) == 0:
            return {'error': 'Empty prediction sequence'}
        try:
            pred_val = float(pred_list[-1])
        except (TypeError, ValueError):
            return {'error': 'Non-numeric prediction value'}
        metadata = prediction_data.get('metadata', {})

        # Apply each rule type
        self._check_power_deviation(pred_val, metadata, recommendations, alerts)
        self._check_storage_scheduling(pred_val, metadata, recommendations, alerts)
        self._check_anomaly_detection(pred_val, metadata, recommendations, alerts)
        
        return {
            'recommendations': recommendations,
            'alerts': alerts,
            'rule_count': len(recommendations) + len(alerts),
        }
    
    def _check_power_deviation(self, pred: float, meta: dict, 
                                rec_list: list, alert_list: list):
        """检查功率偏差是否超过阈值"""
        config = self.config['rules']
        threshold = config['POWER_DEVIATION_THRESHOLD']
        
        # If actual power is available, compare against predicted
        actual = meta.get('actual_power')
        if actual is None:
            return  # No actual data to compare
        try:
            actual = float(actual)
        except (TypeError, ValueError):
            return  # 非数值 actual 安全跳过
        if abs(actual) < 1e-6:
            return

        deviation = abs(actual - pred) / (abs(pred) + 1e-6)
        
        if deviation > threshold:
            alert_type = "CRITICAL" if deviation > threshold * 1.5 else "WARNING"
            alert_list.append({
                'type': 'power_deviation',
                'severity': alert_type,
                'message': f'功率偏差 {deviation:.1%} 超出阈值 {threshold:.0%}',
                'trigger': f'deviation={deviation:.4f}>thresh={threshold:.4f}',
            })
    
    def _check_storage_scheduling(self, pred: float, meta: dict,
                                    rec_list: list, alert_list: list):
        """根据预测和 SOC 给出充放电窗口"""
        soc = meta.get('storage_soc', None)
        if soc is None:
            return  # SOC not available in this context
        try:
            soc = float(soc)
        except (TypeError, ValueError):
            return  # 非数值 SOC 安全跳过
        
        low_limit = self.config['rules']['STORAGE_SOC_LOW']
        high_limit = self.config['rules']['STORAGE_SOC_HIGH']
        
        if soc <= low_limit:
            rec_list.append({
                'action': 'charge_battery',
                'reason': f'储能电量 SOC={soc:.0%} 低于下限 {low_limit:.0%}，建议充电',
                'priority': 'high' if soc < low_limit * 0.8 else 'medium',
            })
        elif soc >= high_limit:
            rec_list.append({
                'action': 'stop_charge_or_discharge',
                'reason': f'储能电量 SOC={soc:.0%} 高于上限 {high_limit:.0%}，建议停止充放电',
                'priority': 'medium',
            })
    
    def _check_anomaly_detection(self, pred: float, meta: dict,
                                  rec_list: list, alert_list: list):
        """检测异常：实际功率显著低于辐照度—功率基准曲线"""
        irradiance_obs = meta.get('irradiance_obs')
        if irradiance_obs is None:
            return  # No irradiance data
        try:
            irradiance_obs = float(irradiance_obs)
        except (TypeError, ValueError):
            return  # 非数值辐照度安全跳过
        if irradiance_obs < 100:
            return  # Low/no irradiance makes anomaly detection unreliable
        
        # Expected minimum power based on irradiance (simple linear model)
        # 装机 1MW: 1000 W/m² ≈ 950+ kW, 故 kW 线性系数 ≈ 0.95 kW / (W/m²)
        expected_min = irradiance_obs * 0.95

        actual = meta.get('actual_power')
        if actual is None:
            return
        try:
            actual = float(actual)
        except (TypeError, ValueError):
            return

        if actual < expected_min * 0.8:  # Below 80% of expected
            alert_list.append({
                'type': 'anomaly_detection',
                'severity': 'CRITICAL',
                'message': f'实际功率 {actual:.1f} kW 显著低于基准值 {expected_min:.1f} kW',
                'trigger': f'actual={actual:.4f}<{expected_min:.4f}*0.8',
                'advice': '建议检查逆变器运行状态与组件清洁度',
            })


# Global instance
_rule_engine = None

def get_rule_engine() -> RuleEngine:
    """Get singleton rule engine instance"""
    global _rule_engine
    if _rule_engine is None:
        _rule_engine = RuleEngine()
    return _rule_engine


if __name__ == '__main__':
    import sys; sys.path.insert(0, _ROOT)
    
    print("=" * 60)
    print("Stage 3.5: Rule Engine Test")
    print("=" * 60)
    
    engine = get_rule_engine()
    
    # Test case 1: Power deviation alert
    test_pred = {'success': True, 'prediction': [0.5], 'prediction_value': 0.5}
    result = engine.apply_rules(test_pred, 1)
    print(f"\nTest 1 (Deviation check): {len(result.get('alerts',[]))} alerts")
    
    # Test case 2: Storage scheduling
    test_pred_with_soc = {
        'success': True, 'prediction': [0.3],
        'metadata': {'storage_soc': 0.1}
    }
    result = engine.apply_rules(test_pred_with_soc, 1)
    print(f"Test 2 (Storage schedule): {len(result.get('recommendations',[]))} recs")
    
    print("\nDone!")
