"""Matched evaluation, fixed before observing episodes 288..383. Run from drl/."""
import json
from pathlib import Path

import numpy as np
import torch

from compare_conditional import evaluate, load_cfg, make_env_zf, paired, policy
from eval_ppo_match import factory


def run(load):
    env = make_env_zf(load_cfg(), load)
    assert env.lam_tasks_per_user == load and env.accuracy_source == 'new_v2x_domain'
    out = {}
    old_start = 96 if load == 16 else 144
    archive = 'task_zf_strong_heldout96_143' if load == 16 else 'task_zf18_baseline_heldout144_191'
    for start,count in [(288,96),(old_start,48)]:
        def test(act):
            return evaluate(env,act,start,count)
        if start == old_start:
            saved = json.loads(Path('results/conditional_zf.json').read_text())[f'{load}_{start}']['results']
            results = {'prior':saved['prior'], **{f'conditional{i}':saved[f's{i}'] for i in range(3)}}
            mw = json.loads(Path(f'results/{archive}.json').read_text(encoding='utf8'))['final']['policies']['maxweight_zf']['episodes']
            assert [e['episode_idx'] for e in mw] == list(range(start,start+count))
            assert [e['arrived_tasks'] for e in mw] == [r[2] for r in results['prior']['rows']]
        else:
            results = {'prior':test(policy(env,load,None)), 'rule':test(factory('control',None)(env))}
            results.update({f'conditional{i}':test(policy(env,load,i)) for i in range(3)})
        for i in range(3):
            results[f'service{i}'] = test(policy(env, load, i, 'service'))
        for r in results.values():
            np.testing.assert_array_equal(np.array(r['rows'])[:,[0,2]],
                                          np.array(results['prior']['rows'])[:,[0,2]])
        def rewards(k):
            return np.asarray(results[k]['rows'])[:,1]
        def mean_reward(name):
            return np.mean([rewards(f'{name}{i}') for i in range(3)],axis=0)
        a = mean_reward('service')
        comparisons = {'prior':paired(a,rewards('prior')), 'conditional':paired(a,mean_reward('conditional'))}
        if start == old_start:
            comparisons['maxweight'] = paired(a,[e['reward'] for e in mw])
        else:
            comparisons['rule'] = paired(a,rewards('rule'))
        out[str(start)] = dict(results=results,paired_reward=comparisons)
        print(load,start,a.mean(),comparisons,flush=True)
    return out


if __name__ == '__main__':
    torch.set_num_threads(1)
    data = {load:run(load) for load in [18,16]}
    Path('results/service_zf.json').write_bytes(json.dumps(data,indent=1).encode())
