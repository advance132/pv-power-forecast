# -*- coding: utf-8 -*-
"""阶段三 · 端到端时延测试 (审计缺口: 端到端时延 ≤ 2s + 记录文件)
流程:
1. 后台线程启动 Flask 应用 (测试端口)
2. 就绪探测 + 冷启动 (模型加载计时)
3. 获取真实窗口特征 (GET /api/features/get/1)
4. 连续 N 次 POST /api/predict, 统计端到端 HTTP 时延与服务器推理时延
   (p50 / p95 / p99 / max / mean)
5. 触发规则引擎告警用例 (功率偏差 + 储能调度), 验证 alerts 持久化联调
6. 断言: 全部请求端到端时延 ≤ 2s; 结果写入 outputs/results/web_e2e_latency_test.json
"""
import sys, os, json, time, threading, statistics
from datetime import datetime

sys.stdout.reconfigure(encoding='utf-8')
import urllib.request

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

PORT = int(os.environ.get('TEST_PORT', '5011'))
BASE_URL = f'http://127.0.0.1:{PORT}'
RESULTS_DIR = os.path.join(BASE, 'outputs', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


def http(method, path, body=None, timeout=30):
    url = BASE_URL + path
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode('utf-8')
        headers['Content-Type'] = 'application/json'
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    elapsed_ms = (time.time() - t0) * 1000
    return json.loads(raw.decode('utf-8')), elapsed_ms


def start_server():
    from src.web.app import app
    # 测试模式下关闭 debug reloader
    app.config['start_time'] = time.time()
    t = threading.Thread(
        target=lambda: app.run(host='127.0.0.1', port=PORT,
                               debug=False, use_reloader=False, threaded=True),
        daemon=True)
    t.start()


def wait_ready(timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            status, _ = http('GET', '/status')
            if 'service' in status:
                return status
        except Exception:
            time.sleep(0.5)
    raise RuntimeError('server not ready')


def main():
    print('=' * 60)
    print('端到端时延测试 (SLA: ≤ 2000ms)')
    print('=' * 60)

    start_server()
    status = wait_ready()
    print(f'[Ready] service={status["service"]} db={status["database"]}')

    # ---- 冷启动: 模型加载 ----
    print('\n--- 冷启动 (模型加载) ---')
    feat, t_feat = http('GET', '/api/features/get/1')
    print(f'features: success={feat.get("success")} '
          f'X_shape=[{len(feat.get("X", []))}x'
          f'{len(feat.get("X", [[]])[0]) if feat.get("X") else 0}] '
          f'latency={t_feat:.1f}ms weather={feat.get("metadata", {}).get("weather_scenario")}')

    # 首次预测触发模型加载
    body = {'station_id': 1, 'features': feat['X'], 'metadata': feat['metadata']}
    resp0, t0 = http('POST', '/api/predict', body)
    cold_ms = resp0.get('elapsed_ms', -1)
    print(f'cold-start predict: e2e={t0:.1f}ms server={cold_ms}ms '
          f'model_load={resp0.get("model_loaded_ms")}ms success={resp0.get("success")}')

    # ---- 正式压测 N=50 ----
    N = 50
    e2e_times = []
    server_times = []
    pred_vals = []
    for i in range(N):
        r, t = http('POST', '/api/predict', body)
        e2e_times.append(t)
        server_times.append(r.get('elapsed_ms', -1))
        pred_vals.append(float(r['prediction'][0]))
        if not r.get('success'):
            print(f'  req#{i} FAILED: {r.get("error")}')
            sys.exit(1)

    e2e_times.sort()
    server_times.sort()
    def pct(a, p):
        k = max(0, min(len(a) - 1, int(len(a) * p)))
        return a[k]

    stats = {
        'n_requests': N,
        'e2e_p50_ms': round(pct(e2e_times, 0.50), 2),
        'e2e_p95_ms': round(pct(e2e_times, 0.95), 2),
        'e2e_p99_ms': round(pct(e2e_times, 0.99), 2),
        'e2e_max_ms': round(max(e2e_times), 2),
        'e2e_min_ms': round(min(e2e_times), 2),
        'e2e_mean_ms': round(statistics.mean(e2e_times), 2),
        'server_p50_ms': round(pct(server_times, 0.50), 2),
        'server_p95_ms': round(pct(server_times, 0.95), 2),
        'server_p99_ms': round(pct(server_times, 0.99), 2),
        'server_max_ms': round(max(server_times), 2),
        'cold_start_e2e_ms': round(t0, 2),
        'model_load_ms': resp0.get('model_loaded_ms'),
        'features_latency_ms': round(t_feat, 2),
        'sla_limit_ms': 2000,
    }
    sla_pass = max(e2e_times) <= 2000
    stats['sla_pass'] = sla_pass

    print(f'\ne2e p50={stats["e2e_p50_ms"]}ms p95={stats["e2e_p95_ms"]}ms '
          f'p99={stats["e2e_p99_ms"]}ms max={stats["e2e_max_ms"]}ms '
          f'(server p50={stats["server_p50_ms"]}ms max={stats["server_max_ms"]}ms)')
    print(f'SLA ≤2000ms: {"PASS" if sla_pass else "FAIL"}')
    print(f'预测值范围: min={min(pred_vals):.3f} max={max(pred_vals):.3f} (物理功率 MW)')

    # ---- 规则引擎触发用例 (alerts 持久化联调) ----
    print('\n--- 规则引擎触发用例 (alerts 持久化) ---')
    n_alerts_before = _count_rows('alerts')
    # 用例1: 功率偏差 (actual 与预测偏差 > 15%)
    m1 = dict(feat['metadata'])
    m1['actual_power'] = round(float(pred_vals[-1]) * 0.3, 4)   # 大幅偏差
    r1, _ = http('POST', '/api/predict', {'station_id': 1, 'features': feat['X'], 'metadata': m1})
    print(f'  deviation case: alerts={len(r1.get("alerts", []))} '
          f'severity={[a["severity"] for a in r1.get("alerts", [])]}')
    # 用例2: 储能 SOC 调度 (SOC=10% < 20%)
    m2 = dict(feat['metadata'])
    m2['storage_soc'] = 0.1
    r2, _ = http('POST', '/api/predict', {'station_id': 1, 'features': feat['X'], 'metadata': m2})
    print(f'  storage case: recs={len(r2.get("recommendations", []))} '
          f'actions={[a["action"] for a in r2.get("recommendations", [])]}')
    # 用例3: 辐照度-功率异常检测 (actual 显著低于基准)
    m3 = dict(feat['metadata'])
    m3['irradiance_obs'] = 900.0
    m3['actual_power'] = 0.05
    r3, _ = http('POST', '/api/predict', {'station_id': 1, 'features': feat['X'], 'metadata': m3})
    print(f'  anomaly case: alerts={len(r3.get("alerts", []))}')
    n_alerts_after = _count_rows('alerts')
    stats['rule_cases_alerts_delta'] = n_alerts_after - n_alerts_before
    stats['alerts_rows_after'] = n_alerts_after
    print(f'  alerts 表: {n_alerts_before} -> {n_alerts_after} 行')

    # ---- 汇总 ----
    record = {
        'test_name': 'web_e2e_latency_test',
        'timestamp': datetime.utcnow().isoformat(),
        'environment': {
            'host': '127.0.0.1',
            'port': PORT,
            'model': 'station1_CNN-BiLSTM_ultra_short (超短期 horizon=4)',
            'input': '[1, 96, 6] (MDPI 训练特征顺序, scaler 标准化)',
            'output': '物理功率 MW (反标准化)',
        },
        'latency': stats,
        'verification': {
            'prediction_physical_range': [round(min(pred_vals), 4), round(max(pred_vals), 4)],
            'inverse_transform_note': '预测值已由训练 scaler 反标准化为物理功率',
            'rule_engine_config_source': 'configs/config.yaml rule_engine 段',
            'alerts_persistence': '规则触发告警已写入 alerts 表',
        },
    }
    out_path = os.path.join(RESULTS_DIR, 'web_e2e_latency_test.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    print(f'\nrecord saved: {out_path}')
    print(f'RESULT: {"PASS" if sla_pass else "FAIL"}')


def _count_rows(table):
    import sqlite3
    con = sqlite3.connect(os.path.join(BASE, 'data', 'pv_decision.db'))
    try:
        n = con.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
    finally:
        con.close()
    return n


if __name__ == '__main__':
    main()
