"""Check conditioning, log probability, gradients and deterministic evaluation."""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.task_baselines_zf import load_cfg, make_env_zf
from hdrl.conditional_zf import ConditionalPolicy, observation


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    env = make_env_zf(load_cfg(), 18)
    cfg = yaml.safe_load(Path('configs/conditional_zf.yaml').read_text())['ppo']
    actor = ConditionalPolicy(env, cfg)
    contexts = [env.make_episode(i) for i in range(4)]
    x = torch.from_numpy(np.stack([observation(env,c,cfg) for c in contexts]))
    assert observation(env,contexts[0],{}) is contexts[0]['state']
    indices, levels, raw = actor.sample(x)
    dist,q,cap = actor.schedule(x)
    rho,mask = actor.compression(q,cap,indices)
    assert torch.all(mask.sum(1)==4)
    assert torch.allclose(dist.probs.sum(1),torch.ones(4))
    changed = actor.compression(q,cap,(indices+1)%70)[1]
    assert (changed!=mask).any(1).all()
    power = actor.power_input(x,mask,levels)
    assert not torch.equal(power, actor.power_input(x,mask,(levels+1)%7))
    lp = actor.joint_log_prob(x,indices,levels,raw)
    mu,sd = actor.pc(power)
    direct = dist.log_prob(indices)+rho.log_prob(levels).sum(1)
    direct += torch.distributions.Normal(mu,sd).log_prob(raw).sum(1)
    torch.testing.assert_close(lp,direct,atol=1e-5,rtol=1e-5)
    (-lp.mean()).backward()
    for head in (actor.rank,actor.compress,actor.pc):
        grads = [p.grad for p in head.parameters() if p.grad is not None]
        assert all(torch.isfinite(g).all() for g in grads) and any(g.abs().sum()>0 for g in grads)
    for a,b in zip(actor.sample(x,True),actor.sample(x,True)):
        torch.testing.assert_close(a,b)
    service_cfg = yaml.safe_load(Path('configs/service_zf.yaml').read_text())['ppo']
    torch.manual_seed(0)
    service = ConditionalPolicy(env, service_cfg)
    for a,b in zip(actor.sample(x,True),service.sample(x,True)):
        torch.testing.assert_close(a,b)
    torch.testing.assert_close(service.joint_log_prob(x,indices,levels,raw),lp)
    (-service.joint_log_prob(x,indices,levels,raw).mean()).backward()
    grad = service.service_weights.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    print('conditional and service PPO checks passed')


if __name__ == '__main__':
    main()
