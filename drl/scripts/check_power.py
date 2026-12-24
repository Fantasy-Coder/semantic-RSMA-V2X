"""Matched compression ablation. No optimization or checkpoint selection here."""
from latency import episode
from compare import environment, policy, heuristic
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t


def contrast(a,b):
    d = a-b
    half = t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
    return [d.mean(),d.mean()-half,d.mean()+half]


def main():
    torch.set_num_threads(1)
    report = {}
    for load in (18,16):
        env = environment(load)
        new = [policy(env,load,s) for s in range(3)]
        old = [policy(env,load,s,prefix='service') for s in range(3)]
        actors = {'rule':[heuristic(env)], 'rule_plain':[heuristic(env,idle_plain=True)],
                  'before':old, 'after':new}
        order = [(key,i,act) for key,group in actors.items() for i,act in enumerate(group)]
        for key,i,act in order:
            act(env.make_episode(0))
        records = {k:[] for k in actors}
        for i in range(48):
            shift = i%len(order)
            ref = None
            for key,seed,act in order[shift:]+order[:shift]:
                r = episode(env,act,384+i)
                if ref is None:
                    ref = r['arrived']
                assert r['arrived']==ref
                records[key].append(dict(seed=seed,**r))
        summary = {}
        rewards = {}
        for key,group in records.items():
            times = np.array([r['decision_ms'] for r in group])
            hist = np.array([r['completed_by_slot'] for r in group]).sum(0)
            rewards[key] = np.array([r['reward'] for r in group]).reshape(48,-1).mean(1)
            summary[key] = dict(reward=rewards[key].mean(),
                drop=sum(r['dropped'] for r in group)/sum(r['arrived'] for r in group),
                compute_w=np.mean([r['compute_w'] for r in group]),
                transmit_w=np.mean([r['transmit_w'] for r in group]),
                wcr=np.mean([r['wcr'] for r in group]), mean_ms=times.mean(),
                p95_ms=np.percentile(times,95), completion_ms=np.average([5,10,15,20],weights=hist))
        paired = {key:contrast(rewards['after'],v) for key,v in rewards.items() if key!='after'}
        report[load] = dict(summary=summary,paired=paired,records=records)
        print(load, json.dumps([summary,paired]),flush=True)
    Path('results/power_check.json').write_bytes((json.dumps(report,indent=1)+'\n').encode())


if __name__ == '__main__':
    main()
