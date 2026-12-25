"""Rebuild the calibrated result tables and paper figures from matched episodes."""
import json

import numpy as np

from eval_calibrated import EPISODES, OUT, SEEDS, verify_training
from plot_loads300 import figure, names, summarize
from plot_road_context import latency, semantic
from plot_road_final import training


def main():
    rows = json.loads((OUT / 'paired.json').read_text(encoding='utf8'))
    serial = json.loads((OUT / 'timing.json').read_text(encoding='utf8'))
    stats = summarize(rows, EPISODES, check_previous=False)
    text = ['# 校准后道路场景结果', '', f'验证集选中轮次（种子 0、1、2）{verify_training()}。', '',
            '| λ | 方法 | 丢包率 (%) | 语义加权完成率 (%) |',
            '|---:|---|---:|---:|']
    for load, methods in stats.items():
        for method, metric in methods.items():
            text.append(f"| {load} | {names[method] if method != 'Medium' else 'ρ = 0.5625'} | "
                        f"{metric['drop']:.2f} | {metric['wcr']:.2f} |")
    text += ['', '## 配对差值', '', '正差值表示 RSMA-PPO 降低丢包率或提高语义加权完成率。'
             '单位为百分点，括号给出以回合为单位的 95% bootstrap 区间。', '',
             '| λ | 对照 | 丢包率下降 | 语义加权完成率提升 |', '|---:|---|---:|---:|']
    for load, methods in stats.items():
        for method, metric in methods.items():
            if method == 'PPO':
                continue
            cells = [f'{g:+.2f} [{a:+.2f}, {b:+.2f}]'
                     for g, (a, b) in zip(metric['gain'], metric['ci'])]
            label = names[method] if method != 'Medium' else 'ρ = 0.5625'
            text.append(f'| {load} | {label} | {" | ".join(cells)} |')

    text += ['', '## 串行 CPU 决策耗时', '', '| λ | 方法 | P50 (ms) | P95 (ms) |',
             '|---:|---|---:|---:|']
    timings = {}
    for load in (12, 14):
        timings[str(load)] = {}
        for method in ('PPO', 'Heuristic', 'MaxWeight'):
            keys = [f'PPO{s}' for s in SEEDS] if method == 'PPO' else [method]
            ms = [t for l, _, r in serial if l == load for k in keys for t in r[k]['ms']]
            assert len(ms) == 6 * 40 * len(keys)
            pair = np.percentile(ms, [50, 95]).tolist()
            timings[str(load)][method] = {'decision_ms': pair}
            text.append(f'| {load} | {names[method]} | {pair[0]:.3f} | {pair[1]:.3f} |')

    text += ['', '## 公共流使用', '', '公共流使用率统计有正公共速率分配的时隙。'
             '均值覆盖全部采样时隙，比例以当时隙的可用通信功率为分母。', '',
             '| λ | 公共流使用率 (%) | 平均公共功率比例 (%) |', '|---:|---:|---:|']
    for load, methods in stats.items():
        ppo = [r[f'PPO{s}'] for l, _, r in rows if l == load for s in SEEDS]
        slots = 100 * np.mean([r['common_slots'] for r in ppo]) / 40
        power = 100 * np.mean([r['mean_common_power'] for r in ppo])
        methods['PPO'].update(common_usage=float(slots), mean_common_power_pct=float(power))
        text.append(f'| {load} | {slots:.2f} | {power:.2f} |')

    (OUT / 'summary.json').write_text(json.dumps(dict(loads=stats, timing=timings), indent=2),
                                     encoding='utf8')
    (OUT / 'metrics.md').write_text('\n'.join(text) + '\n', encoding='utf8')
    figure(stats, ['PPO', 'Heuristic', 'MaxWeight'], 'main', OUT)
    figure(stats, ['PPO', 'SDMA'], 'rsma', OUT)
    figure(stats, ['PPO', 'Fixed', 'Medium', 'Plain'], 'rho', OUT, medium_label='ρ = 0.5625')
    semantic(OUT, calibrated=True)
    latency(timings, OUT)
    training('calPPO', OUT)


if __name__ == '__main__':
    main()
