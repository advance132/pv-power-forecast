# -*- coding: utf-8 -*-
"""阶段三 · 连续运行测试 (审计缺口: 连续运行测试记录)
流程:
1. 后台线程启动 Flask 应用 (测试端口)
2. 就绪后按固定间隔 (默认 30s) 持续运行 duration (默认 600s):
   - GET /status (心跳写入 system_status)
   - POST /api/predict (真实窗口, 记录端到端时延)
   - 记录 predictions / alerts / system_status 行数变化与异常
3. 汇总: 运行时长 / 心跳数 / 预测数 / 最大时延 / 异常清单 / 时延趋势
4. 结果写入 outputs/results/web_continuous_run_test.json
"""
import sys, os, json, time, threading, sqlite3
from datetime import datetime

sys.stdout.reconfigure(encoding='utf-8')
import urllib.request

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

PORT = int(os.environ.get('RUN_PORT', '5012'))
BASE_URL = f'http://127.0.0.1:{PORT}'
RESULTS_DIR = os.path.join(BASE, 'outputs', 'results')
DB_PATH = os.path.join(BASE, 'data', 'pv_decision.db')

DURATION = int(os.environ.get('RUN_DURATION', '600'))   # 秒
INTERVAL = int(os.environ.get('RUN_INTERVAL', '30'))    # 秒
SLA_MS = 2000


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
    return json.loads(raw.decode('utf-8')), (time.time() - t0) * 1000


def count_rows(table):
    con = sqlite3.connect(DB_PATH)
    try:
        return con.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
    finally:
        con.close()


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
            s, _ = http('GET', '/status')
            if 'service' in s:
                return s
        except Exception:
            time.sleep(0.5)
    raise RuntimeError('server not ready')


def main():
    print('=' * 60)
    print(f'连续运行测试: duration={DURATION}s interval={INTERVAL}s')
    print('=' * 60)

    start_server()
    wait_ready()
    print('[Ready]')

    # 预热: 加载模型并获取真实窗口
    feat, _ = http('GET', '/api/features/get/1')
    assert feat.get('success'), feat
    body = {'station_id': 1, 'features': feat['X'], 'metadata': feat['metadata']}
    r0, t0 = http('POST', '/api/predict', body)
    print(f'[Warm-up] e2e={t0:.1f}ms model_load={r0.get("model_loaded_ms")}ms')

    # 基准行数
    base_p, base_a, base_s = count_rows('predictions'), count_rows('alerts'), count_rows('system_status')

    ticks = []
    anomalies = []
    start = time.time()
    tick_no = 0
    while time.time() - start < DURATION:
        tick_no += 1
        t_tick = time.time()
        # 1) 心跳 /status
        try:
            s, s_ms = http('GET', '/status')
            status_ok = s.get('service') == 'PV Decision System'
        except Exception as e:
            s_ms, status_ok = -1, False
            anomalies.append({'tick': tick_no, 'what': 'status', 'error': str(e)})
        # 2) 预测
        try:
            p, p_ms = http('POST', '/api/predict', body)
            pred_ok = p.get('success', False)
            server_ms = p.get('elapsed_ms', -1)
            if p_ms > SLA_MS:
                anomalies.append({'tick': tick_no, 'what': 'predict_latency',
                                  'e2e_ms': round(p_ms, 1), 'sla_ms': SLA_MS})
        except Exception as e:
            p_ms, server_ms, pred_ok = -1, -1, False
            anomalies.append({'tick': tick_no, 'what': 'predict', 'error': str(e)})

        p_rows, a_rows, s_rows = count_rows('predictions'), count_rows('alerts'), count_rows('system_status')
        ticks.append({
            'tick': tick_no,
            'elapsed_s': round(time.time() - start, 1),
            'status_ms': round(s_ms, 1), 'status_ok': status_ok,
            'predict_e2e_ms': round(p_ms, 1), 'predict_server_ms': round(server_ms, 1),
            'predict_ok': pred_ok,
            'rows': {'predictions': p_rows, 'alerts': a_rows, 'system_status': s_rows},
        })
        print(f"[tick {tick_no:>3}] t={ticks[-1]['elapsed_s']:>6.1f}s "
              f"status={s_ms:>6.1f}ms pred={p_ms:>6.1f}ms rows={p_rows}")
        # 等待下一 tick (对齐间隔)
        wait = INTERVAL - (time.time() - t_tick)
        if wait > 0:
            time.sleep(wait)

    elapsed_total = time.time() - start
    pred_ms = [t['predict_e2e_ms'] for t in ticks if t['predict_e2e_ms'] >= 0]
    status_ms = [t['status_ms'] for t in ticks if t['status_ms'] >= 0]

    summary = {
        'test_name': 'web_continuous_run_test',
        'timestamp': datetime.utcnow().isoformat(),
        'duration_s': round(elapsed_total, 1),
        'interval_s': INTERVAL,
        'ticks': len(ticks),
        'status_calls': len(status_ms),
        'predict_calls': len(pred_ms),
        'predict_p50_ms': round(sorted(pred_ms)[len(pred_ms)//2], 1) if pred_ms else None,
        'predict_max_ms': round(max(pred_ms), 1) if pred_ms else None,
        'status_p50_ms': round(sorted(status_ms)[len(status_ms)//2], 1) if status_ms else None,
        'sla_limit_ms': SLA_MS,
        'sla_pass': bool(pred_ms) and max(pred_ms) <= SLA_MS,
        'anomalies': anomalies,
        'row_delta': {
            'predictions': count_rows('predictions') - base_p,
            'alerts': count_rows('alerts') - base_a,
            'system_status': count_rows('system_status') - base_s,
        },
        'row_counts_final': {
            'predictions': count_rows('predictions'),
            'alerts': count_rows('alerts'),
            'system_status': count_rows('system_status'),
        },
        'ticks_detail': ticks,
    }
    out_path = os.path.join(RESULTS_DIR, 'web_continuous_run_test.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print('=' * 60)
    print(f'运行 {elapsed_total:.0f}s, {len(ticks)} ticks, 预测 {len(pred_ms)} 次')
    print(f'predict e2e: p50={summary["predict_p50_ms"]}ms max={summary["predict_max_ms"]}ms '
          f'SLA={"PASS" if summary["sla_pass"] else "FAIL"}')
    print(f'异常: {len(anomalies)} 条')
    print(f'行数变化: {summary["row_delta"]}')
    print(f'record saved: {out_path}')


if __name__ == '__main__':
    main()
