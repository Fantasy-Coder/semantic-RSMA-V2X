"""Paired evaluation of learned and untrained conditional policies. Run in drl/."""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.task_baselines_zf import make_env_zf, load_cfg, make_queue_top4_factory
from hdrl.conditional_zf import ConditionalPolicy, observation
from hdrl.task_ppo_zf import pc_of_raw_np, pc_raw_of_target
from hdrl.task_env import finalize_episode


def policy(env, load, seed, variant="conditional"):
    path = Path(f'runs/{variant}{load}_s{seed or 0}')
    meta = json.loads((path / 'train_summary.json').read_text(encoding='utf8'))
    ck = torch.load(path / 'ckpt_best.pt', map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    assert ck['iter'] == meta['best_iter']
    assert cfg['dynamics']['arrival_mean_mbps'] == 5*load and cfg['ppo']['conditional']
    actor = ConditionalPolicy(env, cfg['ppo'])
    if seed is None:
        # Both discrete output layers start at zero, so the prior is seed invariant.
        with torch.no_grad():
            actor.pc.mu.weight.zero_()
            actor.pc.mu.bias.fill_(pc_raw_of_target(cfg['train']['init_pc_prior']))
    else:
        actor.load_state_dict(ck['model'])
    actor.eval()

    def act(ctx):
        state = torch.from_numpy(observation(env, ctx, cfg['ppo']))[None]
        idx, lv, raw = actor.sample(state, deterministic=True)
        return dict(set_idx=idx.item(), rho=lv[0].numpy(), p_c=pc_of_raw_np(raw.item()))
    return act


def evaluate(env, act, start, count=48):
    elapsed, rows = [], []
    for i in range(start, start+count):
        ctx = env.make_episode(i)
        steps, total = [], 0.
        while True:
            before = perf_counter()
            action = act(ctx)
            elapsed.append(1000*(perf_counter()-before))
            reward, info, ctx, done = env.step_ctx_zf(ctx, **action)
            total += reward
            steps.append(info)
            if done:
                break
        ep = finalize_episode(env, ctx, steps, total)
        assert ep['conservation_gap'] == 0 and all(s['feasible'] for s in steps)
        rows.append([i,total,ep['arrived_tasks'],ep['dropped_tasks'],
                     ep['accuracy_weighted_completion_rate'],ep['worst_user_drop_ratio']])
    a = np.asarray(rows)
    return dict(reward=a[:,1].mean(), drop=a[:,3].sum()/a[:,2].sum(),
                wcr=a[:,4].mean(), worst=a[:,5].mean(), mean_ms=np.mean(elapsed),
                p95_ms=np.percentile(elapsed,95), rows=rows)


def paired(a,b):
    delta = np.array(a)-np.array(b)
    half = t.ppf(.975,len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta))
    return [delta.mean(),delta.mean()-half,delta.mean()+half]


def main():
    torch.set_num_threads(1)
    out = {}
    for load, start, archive in [(18,144,'task_zf18_baseline_heldout144_191'),
                                 (16,96,'task_zf_strong_heldout96_143')]:
        env = make_env_zf(load_cfg(),load)
        assert env.lam_tasks_per_user == load and env.accuracy_source == 'new_v2x_domain'
        actors = {'queue':make_queue_top4_factory({})(env), 'prior':policy(env,load,None)}
        actors.update({f's{i}':policy(env,load,i) for i in range(3)})
        for first in [start,240]:
            results = {k:evaluate(env,act,first) for k,act in actors.items()}
            def rewards(key):
                return np.asarray(results[key]['rows'])[:,1]
            avg = np.mean([rewards(f's{i}') for i in range(3)],axis=0)
            summary = {k:np.mean([results[f's{i}'][k] for i in range(3)])
                       for k in ('reward','drop','wcr','worst','mean_ms','p95_ms')}
            summary['vs_prior'] = paired(avg,rewards('prior'))
            if first == start:
                data = json.loads(Path(f'results/{archive}.json').read_text(encoding='utf8'))
                mw = data['final']['policies']['maxweight_zf']['episodes']
                assert [x['episode_idx'] for x in mw] == list(range(first,first+48))
                assert [x['arrived_tasks'] for x in mw] == [r[2] for r in results['prior']['rows']]
                summary['vs_maxweight'] = paired(avg,[x['reward'] for x in mw])
            print(load,first,json.dumps(summary),flush=True)
            out[f'{load}_{first}'] = dict(summary=summary,results=results)
    Path('results/conditional_zf.json').write_text(json.dumps(out,indent=1),encoding='utf8')


if __name__ == '__main__':
    main()
