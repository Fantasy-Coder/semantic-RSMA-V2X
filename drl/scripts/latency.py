"""Serial wall-clock profiling and FIFO completion times, without changing the simulator."""
import os
for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '1'

import json
from pathlib import Path
from time import perf_counter_ns

from compare import environment, policy, heuristic, maxweight, finalize_episode, torch, np


def episode(env, act, idx):
    ctx = env.make_episode(idx)
    times, steps = [], []
    hist = np.zeros(env.dyn.deadline_slots,dtype=int)
    total = 0.
    while True:
        slot = ctx['t']
        before = [[tuple(pair) for pair in dq] for dq in ctx['queues']]
        start = perf_counter_ns()
        action = act(ctx)
        times.append((perf_counter_ns()-start)/1e6)
        r,info,ctx,done = env.step_ctx_zf(ctx,**action)
        total += r
        steps.append(info)
        for queue, served in zip(before,info['served_tasks_vec']):
            left = int(served)
            for arrival,n in queue:
                age = slot-arrival
                if age >= len(hist):
                    continue
                assert age >= 0
                take = min(left,n)
                hist[age] += take
                left -= take
            assert left == 0
        if done:
            break
    ep = finalize_episode(env,ctx,steps,total)
    assert not ep['conservation_gap'] and hist.sum()==ep['completed_tasks']
    assert all(x['feasible'] for x in steps)
    active = np.concatenate([s["rho"][list(s["active_set"])] for s in steps])
    return dict(episode=idx,decision_ms=times,completed_by_slot=hist.tolist(),
                active_rho_counts=[int((active == r).sum()) for r in (.25,.30,.40,.55,.70,.85,1.)],
                common_slots=sum(bool(s["a_bps"].any()) for s in steps),
                common_power=float(np.mean([s["p_c"] for s in steps])),
                overflow=sum(s["overflow_dropped_tasks"] for s in steps),
                expired=sum(s["deadline_dropped_tasks"] for s in steps),
                compute_w=float(np.mean([s['P_comp_w'] for s in steps])),
                transmit_w=float(np.mean([s['tx_power_w'] for s in steps])),
                arrived=ep['arrived_tasks'],dropped=ep['dropped_tasks'],
                pending=ep['pending_tasks_end'],reward=total,
                wcr=ep['accuracy_weighted_completion_rate'])


def main():
    torch.set_num_threads(1)
    reference = json.loads(Path('results/comparison.json').read_text())
    output = {}
    for load, first in [(16,96),(18,144)]:
        env = environment(load)
        assert env.dyn.slot_ms == 5 and env.dyn.deadline_slots == 4
        models = [policy(env,load,s) for s in range(3)]
        methods = [('MaxWeight',0),('Heuristic',0)]+[('PPO',s) for s in range(3)]
        def get(name,seed):
            if name == 'PPO':
                return models[seed]
            return (maxweight if name=='MaxWeight' else heuristic)(env)
        for name,seed in methods:
            get(name,seed)(env.make_episode(0))
        rows = []
        for j in range(8):
            offset = 6*j
            for name,seed in methods[j%5:]+methods[:j%5]:
                row = episode(env,get(name,seed),first+offset)
                ref = reference[str(load)][name][seed][offset]
                np.testing.assert_allclose([row[k] for k in ['episode','reward','arrived','dropped','wcr']],ref[:5],rtol=1e-7)
                rows.append(dict(method=name,seed=seed,**row))
            print(load,first+offset,flush=True)
        output[load] = rows
    Path('results/latency.json').write_bytes((json.dumps(output,indent=1)+'\n').encode())


if __name__ == '__main__':
    main()
