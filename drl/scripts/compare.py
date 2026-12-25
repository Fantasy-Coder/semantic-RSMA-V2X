"""Evaluate the three thesis methods on identical episodes, resetting virtual queues."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hdrl.baselines import heuristic, maxweight
from hdrl.common import CellSpec
from hdrl.task_env_zf import TaskZFEnv, TaskZFConfig, ZFConfig
from hdrl.conditional_zf import ConditionalPolicy, observation
from hdrl.task_ppo_zf import decode_power
from hdrl.task_env import finalize_episode


def environment(load, config='configs/service_zf.yaml'):
    cfg = yaml.safe_load(Path(config).read_text(encoding='utf8'))
    dyn = cfg['dynamics']
    dyn['arrival_mean_mbps'] = 5.*load
    dyn['arrival_tasks_per_slot'] = float(load)
    dyn['zf'] = ZFConfig(**dyn['zf'])
    env = TaskZFEnv.for_evaluation(spec=CellSpec(**cfg['cell']), dyn=TaskZFConfig(**dyn),
                                   speed_kmh=cfg.get('train',{}).get('speed_kmh',50.))
    assert env.lam_tasks_per_user == load and env.accuracy_source == 'new_v2x_domain'
    return env


def policy(env, load, seed, *, prefix="queueZF", latest=False):
    path = Path(f'runs/{prefix}{load}_s{seed}')
    meta = json.loads((path / 'train_summary.json').read_text(encoding='utf8'))
    ck = torch.load(path / ('ckpt_latest.pt' if latest else 'ckpt_best.pt'), map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    assert ck['iter'] == meta['iter_end' if latest else 'best_iter']
    assert cfg['dynamics']['arrival_mean_mbps'] == 5*load and cfg['ppo']['conditional']
    if cfg["dynamics"].get("csi_delay_ms") != env.dyn.csi_delay_ms:
        raise ValueError("Use a checkpoint trained with matching CSI delay")
    actor = ConditionalPolicy(env, cfg['ppo'])
    if bool(cfg['dynamics'].get('calibrated_road')) != env.calibrated:
        raise ValueError("Policy and road model use different calibrations")
    if not torch.equal(actor.rho, ck['model']['rho']):
        raise ValueError("Policy and environment use different compression levels")
    actor.load_state_dict(ck['model'])
    actor.eval()

    def act(ctx, fixed_level=None):
        state = torch.from_numpy(observation(env, ctx, cfg['ppo']))[None]
        idx, lv, raw = actor.sample(state, deterministic=True, fixed_level=fixed_level)
        return dict(set_idx=idx.item(), rho=lv[0].numpy(), p_c=decode_power(actor, raw.item()))
    return act


def evaluate(env, factory, start, count):
    rows = []
    for i in range(start, start+count):
        act = factory(env)
        ctx = env.make_episode(i)
        steps, total = [], 0.
        while True:
            action = act(ctx)
            reward, info, ctx, done = env.step_ctx_zf(ctx, **action)
            total += reward
            steps.append(info)
            if done:
                break
        ep = finalize_episode(env, ctx, steps, total)
        assert ep['conservation_gap'] == 0 and all(s['feasible'] for s in steps)
        rows.append([i,total,ep['arrived_tasks'],ep['dropped_tasks'],
                     ep['accuracy_weighted_completion_rate'],ep['worst_user_drop_ratio']])
    return rows


def mw_episode(args):
    load, idx = args
    torch.set_num_threads(1)
    return evaluate(environment(load), maxweight, idx, 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify', action='store_true', help='replay first episode at each load')
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--out', default='results/aged_comparison.json')
    ap.add_argument('--seeds', type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(1)
    output = {}
    for load, start in [(16,600),(18,648)]:
        env = environment(load)
        count = 1 if args.verify else 48
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                mw = list(pool.map(mw_episode, [(load,i) for i in range(start,start+count)]))
        else:
            mw = evaluate(env,maxweight,start,count)
        results = {'MaxWeight':[mw], 'Heuristic':[evaluate(env,heuristic,start,count)]}
        results['PPO'] = []
        for seed in range(args.seeds):
            act = policy(env,load,seed)
            results['PPO'].append(evaluate(env,lambda _:act,start,count))
        for runs in results.values():
            for run in runs:
                np.testing.assert_array_equal(np.asarray(run)[:,[0,2]], np.asarray(mw)[:,[0,2]])
        if args.verify:
            saved = json.loads(Path(args.out).read_text())[str(load)]
            for name, runs in results.items():
                np.testing.assert_allclose(runs,np.array(saved[name])[:,:1],atol=1e-6,rtol=1e-6)
        output[load] = results
        print(load, {key:np.mean(np.asarray(value)[:,:,1]) for key,value in results.items()},flush=True)
    if not args.verify:
        Path(args.out).write_bytes(json.dumps(output,indent=1).encode())


if __name__ == '__main__':
    main()
