"""Summarize measured policy time separately from simulated task completion."""
import json
from pathlib import Path

import numpy as np


def main():
    data = json.loads(Path('results/latency.json').read_text())
    lines = ['# 在线调度与任务时延', '',
             '## 单次决策的墙钟耗时', '',
             '| λ | 方法 | 决策次数 | 均值 ms | 中位数 ms | P95 ms | 超过 5 ms |',
             '|---|---|---:|---:|---:|---:|---:|']
    tasks = ['## 已完成任务的仿真时延', '',
             '| λ | 方法 | 平均排队 ms | 平均完成 ms | 完成 P95 ms | 10 ms 内完成 / 全部到达 | 期末积压 / 全部到达 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for load, rows in data.items():
        for name,label in [('MaxWeight','MaxWeight'),('Heuristic','四候选启发式'),('PPO','改进条件 PPO')]:
            sample = [r for r in rows if r['method']==name]
            times = np.array([r['decision_ms'] for r in sample]).ravel()
            hist = np.sum([r['completed_by_slot'] for r in sample],axis=0)
            arrived = sum(r['arrived'] for r in sample)
            pending = sum(r['pending'] for r in sample)
            assert hist.sum()+pending+sum(r['dropped'] for r in sample)==arrived
            assert len(times)==(480 if name=='PPO' else 160)
            mean = np.average([5,10,15,20],weights=hist)
            tail = 5*(1+np.searchsorted(hist.cumsum(),.95*hist.sum()))
            lines.append(f'| {load} | {label} | {len(times)} | {times.mean():.3f} | {np.median(times):.3f} | {np.percentile(times,95):.3f} | {(times>5).mean():.2%} |')
            tasks.append(f'| {load} | {label} | {mean-5:.3f} | {mean:.3f} | {tail} | {hist[:2].sum()/arrived:.2%} | {pending/arrived:.2%} |')
    lines += ['',*tasks,'','## 口径和限制','',
        '每档从原 48 轮取第 1、7、13、19、25、31、37、43 轮，每轮 20 个时隙。PPO 三个训练种子分别单独运行，统计时汇总，部署时只需一个模型。重复种子共享同一到达序列。每轮奖励、到达量、丢弃量和加权完成率均与[主实验](comparison.md)核对。样本较小，耗时受硬件和系统调度影响。',
        '', '本机 CPU 串行测量，Torch 与常用 BLAS 线程数设为 1，每个策略预热一次，轮换执行次序。使用 perf_counter_ns 从调用策略到返回用户集合、压缩档和功率，含各自额外特征和候选搜索。排除模型加载、初始化、公共状态构造、环境推进、无线发送和接收端处理。5 ms 是整个时隙的长度，低于它仅说明有时间余量，不能保证端到端实时性。',
        '', '按各用户 FIFO 顺序回溯实际服务任务。假设时隙初到达、时隙末完成，排队时间为服务时隙与到达时隙之差乘 5 ms，完成时间再加一个时隙。均值和 P95 只统计已完成任务，丢弃和期末积压不计为成功。10 ms 内完成比例以全部到达为分母，受回合末尾截断影响。模型没有将真实计算时间扣入时隙，不能将两张表的数字相加，也不能据此声称端到端时延降低。',
        '', '[计时与 FIFO 直方图](latency.json) · [复现入口](../README.md)']
    Path('results/latency.md').write_bytes(('\n'.join(lines)+'\n').encode())


if __name__ == '__main__':
    main()
