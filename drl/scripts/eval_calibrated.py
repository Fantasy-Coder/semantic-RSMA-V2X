"""Frozen calibrated comparison. Run from drl after all six training runs finish."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
from time import perf_counter_ns

from supplement import cohort, environment, policy, heuristic, make_maxweight_zf_factory, torch
from compare import np, yaml
from hdrl.conditional_zf import POWER_LEVELS

CONFIG = Path('configs/road_calibrated.yaml')
OUT = Path('results/calibrated')
LOADS = (8,10,12,14,16,18)
EPISODES = range(41000,41030)
SEEDS = range(3)


def verify_training():
    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf8'))
    selected = {}
    for method in ('PPO','SDMA'):
        selected[method] = []
        for seed in SEEDS:
            folder = Path(f'runs/cal{method}16_s{seed}')
            trained = yaml.safe_load((folder/'config_used.yaml').read_text(encoding='utf8'))
            assert trained['ppo'].pop('sdma_only',False) == (method=='SDMA')
            assert trained == cfg
            meta = json.loads((folder/'train_summary.json').read_text())
            assert meta['seed']==seed and meta['iter_start']==0 and meta['iter_end']==300
            log = list(csv.DictReader((folder/'train_log.csv').read_text().splitlines()))
            assert len(log)==300 and not any(int(r['nan_skips']) for r in log)
            if method=='SDMA':
                assert all(float(r['mean_pc_action'])==0 for r in log)
            selected[method].append(meta['best_iter'])
    return selected


@lru_cache(maxsize=6)
def setup(load):
    torch.set_num_threads(1)
    env = environment(load, CONFIG)
    actors = {f'{method}{s}':policy(env,16,s,prefix='cal'+method)
              for method in ('PPO','SDMA') for s in SEEDS}
    return env, actors


def evaluate(job, timing=False):
    load,idx = job
    env,actors = setup(load)
    factory = make_maxweight_zf_factory(dict(cu=2.,ca=0.,cf=1.,virtual_queue_target=load,
                                             pc_grid=POWER_LEVELS))
    methods = {'MaxWeight':factory(env),'Heuristic':heuristic(env,power_levels=POWER_LEVELS)}
    for s in SEEDS:
        actor = actors[f'PPO{s}']
        methods[f'PPO{s}'] = actor
        if not timing:
            methods[f'SDMA{s}'] = actors[f'SDMA{s}']
            for tag,level in [('Fixed',0),('Medium',3),('Plain',6)]:
                methods[f'{tag}{s}'] = partial(actor,fixed_level=level)
    results = {}
    names = list(methods)
    shift = idx % len(names)
    for name in names[shift:]+names[:shift]:
        actor = methods[name]
        times, requests = [], []

        def act(ctx):
            start = perf_counter_ns()
            action = actor(ctx)
            times.append((perf_counter_ns()-start)/1e6)
            requests.append(action['p_c'])
            return action

        row = cohort(env,act,idx,40)
        if name.startswith('SDMA'):
            assert row['common_slots']==row['mean_common_power']==0 and not any(requests)
        if timing:
            row['ms'] = times[20:60]
        if name.startswith('PPO'):
            row['request90'] = requests[20:60].count(.9)
        results[name] = row
    assert len({r['arrived'] for r in results.values()})==1
    return load,idx,results


def write(name, data):
    target = OUT/name
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False),encoding='utf8')
    temp.replace(target)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    print(verify_training(),flush=True)
    jobs = [(l,i) for i in EPISODES for l in LOADS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = []
        for i,row in enumerate(pool.map(evaluate,jobs),1):
            rows.append(row)
            if i%12==0:
                print(i,len(jobs),flush=True)
    write('paired.json',sorted(rows))
    # Separate, serial CPU measurements. Repeat the same 6 episodes per main load.
    ref = {(l,i):r for l,i,r in rows}
    serial = []
    for load in (12,14):
        for idx in EPISODES[:6]:
            l,i,records = evaluate((load,idx),timing=True)
            for m,row in records.items():
                assert all(np.isclose(row[k],v) for k,v in ref[l,i][m].items())
            serial.append([l,i,records])
            print('serial',l,i,flush=True)
    write('timing.json',serial)
