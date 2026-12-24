"""Evaluate frozen PPO scheduling with queue-aware compression. Run from drl/."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import task_baselines_zf as base
from task_baselines_zf_strong import _zf_terms, _fast_zf_beams, RHO_LEVELS
import torch
from hdrl.task_ppo_zf import TaskZFHybridPolicy, pc_of_raw_np
from hdrl.common import evaluate, semantic_solver


def load_policy(env, load, seed):
    tag = 'zf_final' if load == 16 else 'zf18'
    ck = torch.load(f'runs/task_drl_{tag}_s{seed}/ckpt_best.pt', map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    assert cfg['dynamics']['arrival_mean_mbps'] == load * 5
    net = TaskZFHybridPolicy(env.state_dim, env.K, env.n_active_sets,
                             n_levels=7, hidden=cfg['ppo']['hidden'])
    net.load_state_dict(ck['model'])
    return net.eval()


def match(env, ctx, group, q, pc):
    # At minimum rho the compute cost is maximal. Use private rates alone
    # to estimate the highest level that can clear each active queue.
    rho = np.full(env.K, .25)
    p = env.p
    tx = p.P_max - semantic_solver.pcomp_b(p, rho, 0., env.spec.rho_c)
    v = (np.sqrt(ctx['g0'])[:, None] * ctx['mrt']).sum(axis=0)
    w, _, _ = _fast_zf_beams(ctx['h'], ctx['g0'], ctx['mrt'], group, pc,
                              tx, env.waterfill, v / max(np.linalg.norm(v), 1e-30))
    rates = evaluate(ctx['h'], w, rho, p, env.spec)['r_p']
    limit = rates * env.dyn.slot_s / (env.task_sem_bits * np.maximum(q, 1))
    return np.maximum(0, np.searchsorted(RHO_LEVELS, limit, side='right') - 1)


def factory(mode, model):
    def build(env):
        if mode in ('guard','control'):
            from scipy.stats import poisson
            cap = env.dyn.queue_cap_tasks
            room = cap - np.arange(cap + 1)
            lam = env.lam_tasks_per_user
            risk = lam * poisson.sf(room - 1, lam) - room * poisson.sf(room, lam)
        @torch.inference_mode()
        def act(ctx):
            q, urgent, _ = base.queue_fields(env, ctx)
            order = np.argsort(-q, kind='stable')
            top = tuple(sorted(order[:4]))
            groups = [top]
            if model is not None:
                state = torch.as_tensor(ctx['state'], dtype=torch.float32)[None, :]
                idx, levels, raw = model.sample(state, deterministic=True)
                chosen = env.set_of(idx.item())
                if mode == 'ppo':
                    return dict(set_idx=chosen, rho=levels[0].numpy(), p_c=pc_of_raw_np(raw.item()))
                groups.append(chosen)
            if mode in ('swap','guard','control'):
                groups.append(tuple(sorted(order[[0, 1, 2, 4]])))
            if mode in ('guard','control'):
                groups.append(tuple(sorted(order[[0, 1, 3, 4]])))
            if mode == 'control':
                groups.append(tuple(sorted(order[[0, 1, 2, 5]])))
            best = -np.inf
            for group in dict.fromkeys(groups):
                pc = .05
                lv = match(env, ctx, group, q, pc)
                terms = _zf_terms(env, ctx, group, lv, pc, q, urgent)
                score = terms['score']
                if mode in ('guard','control') and ctx['t'] + 1 < env.dyn.T:
                    # Expected next-slot overflow under Poisson arrivals.
                    left = (q - terms['served']).astype(int)
                    score -= env.dyn.drop_penalty * risk[left].sum() / env.reward_norm_tasks
                if score > best:
                    best = score
                    action = dict(set_idx=group, rho=lv, p_c=pc)
            return action
        return act
    return build


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--load', type=int, choices=[16,18], required=True)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--count', type=int, default=48)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--out', required=True)
    parser.add_argument('--guard', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    env = base.make_env_zf(base.load_cfg(), args.load)
    assert env.lam_tasks_per_user == args.load and env.accuracy_source == 'new_v2x_domain'
    data = dict(config=vars(args), source=env.accuracy_source, results={})
    for mode in (['control', 'guard'] if args.guard else ['queue', 'match', 'swap', 'ppo', 'hybrid']):
        for seed in range(args.seeds if mode in ('ppo','hybrid','guard') else 1):
            net = load_policy(env,args.load,seed) if mode in ('ppo','hybrid','guard') else None
            fn = base.make_queue_top4_factory({}) if mode == 'queue' else factory(mode, net)
            rows, times = [], []
            for i in range(args.start, args.start + args.count):
                policy = fn(env)
                ctx = env.make_episode(i)
                reward = 0.
                steps = []
                while True:
                    t = perf_counter()
                    action = policy(ctx)
                    times.append(1000*(perf_counter()-t))
                    r, info, ctx, done = env.step_ctx_zf(ctx, **action)
                    reward += r
                    steps.append(info)
                    if done:
                        break
                from hdrl.task_env import finalize_episode
                ep = finalize_episode(env,ctx,steps,reward)
                assert ep['conservation_gap'] == 0
                rows.append([i,reward,ep['arrived_tasks'],ep['dropped_tasks'],
                             ep['accuracy_weighted_completion_rate'],ep['worst_user_drop_ratio'],
                             ep['completed_tasks'],sum(not x['feasible'] for x in steps)])
            a = np.array(rows)
            result = dict(reward=a[:,1].mean(), drop=a[:,3].sum()/a[:,2].sum(),
                          wcr=a[:,4].mean(), worst=a[:,5].mean(), completed=a[:,6].mean(),
                          infeasible=a[:,7].sum(), mean_ms=np.mean(times), p95_ms=np.percentile(times,95))
            key = f'{mode}_{seed}'
            print(key, *[round(float(x),5) for x in result.values()], flush=True)
            data['results'][key] = dict(**result, rows=rows)
    Path(args.out).write_text(json.dumps(data,indent=2),encoding='utf8')


if __name__ == '__main__':
    main()
