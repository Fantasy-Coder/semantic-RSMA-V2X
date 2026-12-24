"""Build the three-method results table from per-episode records."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


def main():
    data = json.loads(Path('results/comparison.json').read_text())
    lines = [
        '# RSMA-V2X 动态调度实验',
        '',
        '每档 48 个回合，λ=16 采用 96–143，λ=18 采用 144–191。每种方法使用相同回合。PPO 每档独立训练三个种子，按验证奖励选模，表中为种子均值。',
        '',
        '| λ | 方法 | 平均回合奖励 ↑ | 丢包率 ↓ | 精度加权完成率 ↑ | 最差用户丢包率 ↓ |',
        '|---|---|---:|---:|---:|---:|',
    ]
    notes = []
    for load, group in data.items():
        rewards = {}
        for key, name in [('MaxWeight','MaxWeight'), ('Heuristic','四候选启发式'), ('PPO','改进条件 PPO')]:
            a = np.asarray(group[key])
            assert a.shape == (3 if key == 'PPO' else 1,48,6)
            for run in a:
                np.testing.assert_array_equal(run[:,[0,2]],np.array(group['MaxWeight'][0])[:,[0,2]])
            rewards[key] = a[:,:,1].mean(0)
            drop = (a[:,:,3].sum(1)/a[:,:,2].sum(1)).mean()
            lines.append(f'| {load} | {name} | {rewards[key].mean():.4f} | {drop:.3%} | {a[:,:,4].mean():.4f} | {a[:,:,5].mean():.3%} |')
        for key in ['MaxWeight','Heuristic']:
            diff = rewards['PPO'] - rewards[key]
            half = t.ppf(.975,47)*diff.std(ddof=1)/np.sqrt(48)
            name = '四候选启发式' if key == 'Heuristic' else key
            notes.append(f'- λ={load}，相对 {name} 为 {diff.mean():+.4f}，区间 [{diff.mean()-half:+.4f}, {diff.mean()+half:+.4f}]。')
    lines += ['', '## PPO 相对基线的奖励差', ''] + notes + [
        '', '先按同一回合平均三个训练种子的奖励，再计算配对差值的 95% t 区间。区间仅反映这些固定模型的回合波动。回合已用于历史分析，比较属复核。区间跨零时无法判定优胜。',
        '', '丢包率按丢弃任务总数除以到达任务总数计算，包含超时和缓冲溢出。最差用户指标先在单回合中取最高用户丢包率再求平均。精度加权完成率按每轮完成任务的语义精度总和除以到达任务数后取平均。',
        '', '主表保留原基线的动作规则以便纵向核对。PPO 对仅使用公共流的用户固定 ρ=1。将相同处理应用于四候选启发式后，PPO 的奖励优势消失，详见[功率处理对照](power_check.md)。[在线决策时间与任务时延](latency.md)分开测量。',
        '', '[逐回合数据](comparison.json) 按负载、方法、种子、回合组织。每行依次为回合编号、奖励、到达数、丢弃数、精度加权完成率、最差用户丢包率。',
    ]
    Path('results/comparison.md').write_bytes(('\n'.join(lines)+'\n').encode())


if __name__ == '__main__':
    main()
