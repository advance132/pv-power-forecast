import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
def _root_path(rel):
    return _os.path.join(_ROOT, rel)

# -*- coding: utf-8 -*-
"""阶段二结果汇总: 从各路线结果 JSON 生成消融表与综合汇总

输出: outputs/results/power_prediction_results.json (UTF-8)
消融表直接由超短期 5 模型结果派生 (BiLSTM=-CNN, CNN-LSTM=-Bi, LSTM=-ALL),
与开题报告消融设计一致。
"""
import sys, os, json
sys.stdout.reconfigure(encoding='utf-8')

BASE = _ROOT
RESULTS = os.path.join(BASE, 'outputs', 'results')


def load(name):
    with open(os.path.join(RESULTS, name), 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    ultra = load('station1_ultra_short_results.json')
    short = load('station1_short_term_results.json')
    scenario = load('scenario_results.json')

    ultra_out = {k: v['overall'] for k, v in ultra.items()}
    short_out = {k: v['overall'] for k, v in short.items()}

    short_term = {}
    for k in ['CNN-BiLSTM', 'LSTM', 'BiLSTM', 'CNN-LSTM', 'GRU']:
        if k in short_out:
            short_term[k] = {**short_out[k],
                             'description': '无 irradiance_obs, 仅气象预报特征, 4h'}
    if len(short_term) < 5:
        short_term['note'] = ('仅训练了 ' + '、'.join(short_term.keys()) +
                              '；其余模型因本地 CPU 算力约束未纳入短期路线, '
                              '短期路线以验证 horizon=16 实现为主')

    full = ultra_out['CNN-BiLSTM']['RMSE']
    cnn_contrib = ultra_out['BiLSTM']['RMSE'] - full
    bi_contrib = ultra_out['CNN-LSTM']['RMSE'] - full

    power_results = {
        'ultra_short': {
            'CNN-BiLSTM': {**ultra_out['CNN-BiLSTM'],
                           'description': 'CNN + BiLSTM 混合模型'},
            'LSTM': {**ultra_out['LSTM'], 'description': '纯 LSTM 基线'},
            'BiLSTM': {**ultra_out['BiLSTM'],
                       'description': '纯 BiLSTM 基线 (双向, 无CNN)'},
            'CNN-LSTM': {**ultra_out['CNN-LSTM'],
                         'description': 'CNN + 单向 LSTM'},
            'GRU': {**ultra_out['GRU'], 'description': 'GRU 基线'},
        },
        'short_term': short_term,
        'ablation': {
            'CNN-BiLSTM (完整)': {'RMSE': full, 'R2': ultra_out['CNN-BiLSTM']['R2']},
            'BiLSTM (-CNN)': {'RMSE': ultra_out['BiLSTM']['RMSE'],
                              'R2': ultra_out['BiLSTM']['R2']},
            'CNN-LSTM (-Bi)': {'RMSE': ultra_out['CNN-LSTM']['RMSE'],
                               'R2': ultra_out['CNN-LSTM']['R2']},
            'LSTM (-ALL)': {'RMSE': ultra_out['LSTM']['RMSE'],
                            'R2': ultra_out['LSTM']['R2']},
            'CNN_contribution_ΔRMSE': round(cnn_contrib, 4),
            'Bidirectional_contribution_ΔRMSE': round(bi_contrib, 4),
        },
        'scenario': scenario.get('results', {}),
        'scenario_distribution': scenario.get('distribution', {}),
        'config': {
            'station_id': 1,
            'data_scale': 'full (46702 train windows, 无随机采样)',
            'epochs_cap_ultra': 12,
            'epochs_cap_short': 6,
            'patience': 4,
            'batch_size': 256,
            'threads': 8,
            'lr': 1e-3,
            'seed': 42,
            'short_models': ['CNN-BiLSTM', 'LSTM'],
            'note': '由 scripts/phase2_full_run.py 全量训练生成; '
                    '超短期 12epoch/patience4/threads8, '
                    '短期 6epoch/patience3/threads4 (本地 CPU 算力受限)',
        },
    }

    out = os.path.join(RESULTS, 'power_prediction_results.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(power_results, f, indent=2, ensure_ascii=False)
    print('saved:', out)
    print('CNN contribution ΔRMSE:', round(cnn_contrib, 4))
    print('Bidirectional contribution ΔRMSE:', round(bi_contrib, 4))
    print('Done.')


if __name__ == '__main__':
    main()
