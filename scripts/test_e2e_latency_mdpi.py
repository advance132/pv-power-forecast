# -*- coding: utf-8 -*-
"""B3 · MDPI 新权重重跑 双端点端到端时延测试
====================================================================
基于 test_e2e_latency.py 扩展, 针对 B2 已上线的两个端点:
  - POST /api/predict        超短期 horizon=4  (station1_CNN-BiLSTM_ultra_short.pt)
  - POST /api/predict_short 短期   horizon=16 (station1_CNN-BiLSTM_short_term.pt)
流程:
  1. 后台线程启动 Flask (TEST_PORT, 默认 5011)
  2. 就绪探测; GET /api/features/get/1 取真实 96x6 窗口
  3. 冷启动: 各端点首次调用触发各自模型加载, 记录 cold-start e2e 与 model_loaded_ms
  4. 连续压测: /api/predict 50 次, /api/predict_short 30 次
     统计 e2e(HTTP 全链路) 与 server(elapsed_ms 服务端推理) 的
     p50 / p90 / p99 / min / max / mean
  5. SLA 判定: CPU 端到端 <= 2000ms, 两端点均须 PASS
  6. 结果写 outputs/results/web_e2e_latency_test.json (保持既有结构, 新增 short_term 块)
====================================================================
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

SLA_LIMIT_MS = 2000
N_PREDICT = 50        # /api/predict 超短期次数
N_SHORT = 30          # /api/predict_short 短期次数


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


def pct(a, p):
    """nearest-rank 百分位 (与既有脚本一致: k=int(len*p))"""
    s = sorted(a)
    k = max(0, min(len(s) - 1, int(len(s) * p)))
    return s[k]


def summarize(e2e_times, server_times):
    return {
        'e2e_p50_ms': round(pct(e2e_times, 0.50), 2),
        'e2e_p90_ms': round(pct(e2e_times, 0.90), 2),
        'e2e_p99_ms': round(pct(e2e_times, 0.99), 2),
        'e2e_min_ms': round(min(e2e_times), 2),
        'e2e_max_ms': round(max(e2e_times), 2),
        'e2e_mean_ms': round(statistics.mean(e2e_times), 2),
        'server_p50_ms': round(pct(server_times, 0.50), 2),
        'server_p90_ms': round(pct(server_times, 0.90), 2),
        'server_p99_ms': round(pct(server_times, 0.99), 2),
        'server_min_ms': round(min(server_times), 2),
        'server_max_ms': round(max(server_times), 2),
        'server_mean_ms': round(statistics.mean(server_times), 2),
        'sla_limit_ms': SLA_LIMIT_MS,
        'sla_pass': bool(max(e2e_times) <= SLA_LIMIT_MS),
    }


def run_endpoint(path, body, n, label):
    """冷启动 1 次 + 连续 n 次压测, 返回 (summary, cold_info, pred_values)"""
    print(f'\n--- {label}  ({path}, n={n}) ---')
    # 冷启动: 首次调用触发该端点模型加载
    resp0, t_cold = http('POST', path, body)
    if not resp0.get('success'):
        raise RuntimeError(f'{label} cold call failed: {resp0.get("error")}')
    cold = {
        'cold_start_e2e_ms': round(t_cold, 2),
        'cold_server_ms': resp0.get('elapsed_ms'),
        'model_loaded_ms': resp0.get('model_loaded_ms'),
        'horizon': resp0.get('horizon'),
        'model': resp0.get('model'),
    }
    print(f'  cold-start: e2e={t_cold:.1f}ms server={cold["cold_server_ms"]}ms '
          f'model_load={cold["model_loaded_ms"]}ms horizon={cold["horizon"]} '
          f'model={cold["model"]}')

    e2e_times, server_times, pred_vals = [], [], []
    for i in range(n):
        r, t = http('POST', path, body)
        if not r.get('success'):
            raise RuntimeError(f'{label} req#{i} failed: {r.get("error")}')
        e2e_times.append(t)
        server_times.append(r.get('elapsed_ms', -1))
        pred_vals.append(float(r['prediction'][0]))

    s = summarize(e2e_times, server_times)
    print(f'  e2e p50={s["e2e_p50_ms"]} p90={s["e2e_p90_ms"]} p99={s["e2e_p99_ms"]} '
          f'max={s["e2e_max_ms"]} mean={s["e2e_mean_ms"]}ms | '
          f'server p50={s["server_p50_ms"]} max={s["server_max_ms"]}ms | '
          f'SLA={"PASS" if s["sla_pass"] else "FAIL"}')
    return s, cold, pred_vals


def main():
    print('=' * 64)
    print('B3 · MDPI 新权重 双端点端到端时延测试 (SLA: e2e <= 2000ms)')
    print('=' * 64)

    start_server()
    status = wait_ready()
    print(f'[Ready] service={status["service"]} db={status["database"]}')

    # 真实窗口
    feat, t_feat = http('GET', '/api/features/get/1')
    X = feat['X']
    n_rows = len(X)
    n_cols = len(X[0]) if X else 0
    print(f'\n[features] success={feat.get("success")} X=[{n_rows}x{n_cols}] '
          f'latency={t_feat:.1f}ms weather={feat.get("metadata", {}).get("weather_scenario")}')
    if n_cols != 6:
        print(f'  [WARN] 期望 MDPI 6 特征窗口, 实际 {n_cols} 列')

    body = {'station_id': 1, 'features': X, 'metadata': feat['metadata']}

    # 超短期 /api/predict (horizon=4)
    s_pred, cold_pred, pv_pred = run_endpoint(
        '/api/predict', body, N_PREDICT, '超短期预测')

    # 短期 /api/predict_short (horizon=16, 同一 96x6 窗口, 端点内部取前 5 列)
    s_short, cold_short, pv_short = run_endpoint(
        '/api/predict_short', body, N_SHORT, '短期预测')

    overall_pass = bool(s_pred['sla_pass'] and s_short['sla_pass'])

    # ---- 汇总: 保持既有 latency 块结构 (超短期为主), 新增 short_term 块 ----
    latency = dict(s_pred)
    latency['n_requests'] = N_PREDICT
    latency['cold_start_e2e_ms'] = cold_pred['cold_start_e2e_ms']
    latency['model_loaded_ms'] = cold_pred['model_loaded_ms']
    latency['features_latency_ms'] = round(t_feat, 2)

    record = {
        'test_name': 'web_e2e_latency_test',
        'timestamp': datetime.utcnow().isoformat(),
        'test_date': '2026-10-27',
        'environment': {
            'host': '127.0.0.1',
            'port': PORT,
            'weights_retrained': 'MDPI 新权重 (Colab 重训, colab_mdpi_20261026)',
            'models': {
                'ultra_short': 'station1_CNN-BiLSTM_ultra_short.pt',
                'short_term': 'station1_CNN-BiLSTM_short_term.pt',
            },
            'endpoints': {
                '/api/predict': '超短期 horizon=4 (input 96x6)',
                '/api/predict_short': '短期 horizon=16 (同 96x6 窗口, 内部取前 5 列)',
            },
            'input': '[96, 6] MDPI 6 特征, scaler 标准化',
            'output': '物理功率 (反标准化)',
            'sla_limit_ms': SLA_LIMIT_MS,
        },
        # 既有主块: 超短期 /api/predict
        'latency': latency,
        'cold_start': {
            '/api/predict': cold_pred,
            '/api/predict_short': cold_short,
        },
        # 新增: 短期 /api/predict_short
        'short_term': {
            'endpoint': '/api/predict_short',
            'n_requests': N_SHORT,
            **s_short,
        },
        'overall_sla_pass': overall_pass,
        'verification': {
            'ultra_short_prediction_range_MW': [round(min(pv_pred), 4), round(max(pv_pred), 4)],
            'short_term_prediction_first_step_range_MW': [round(min(pv_short), 4), round(max(pv_short), 4)],
            'inverse_transform_note': '预测值已由训练 scaler 反标准化为物理功率',
            'both_endpoints_same_window': '同一 96x6 真实窗口; short 端点自动切片为 96x5',
        },
    }

    out_path = os.path.join(RESULTS_DIR, 'web_e2e_latency_test.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=2, ensure_ascii=False)

    print('\n' + '=' * 64)
    print(f'overall SLA (<=2000ms): {"PASS" if overall_pass else "FAIL"}')
    print(f'record saved: {out_path}')


if __name__ == '__main__':
    main()
