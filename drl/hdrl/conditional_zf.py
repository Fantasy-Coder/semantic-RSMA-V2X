"""Conditional PPO for the K8M4 experiment. No future arrivals or solver labels."""
from functools import lru_cache

import numpy as np
from scipy.stats import poisson
import torch
from torch import nn
from torch.distributions import Categorical
from .agents import GaussianPolicy
from .semantic_accuracy import RHO_LEVELS

POWER_LEVELS = (0., .05, .1, .2, .35, .5, .7, .9)

@lru_cache(maxsize=32)
def overflow_table(load, capacity):
    room = capacity - np.arange(capacity + 1)
    return np.maximum(load * poisson.sf(room-1, load) - room * poisson.sf(room, load), 0.)


def observation(env, ctx, cfg):
    if not cfg.get('conditional', False):
        return ctx['state']
    # Instantaneous CSI, equal private power estimate. Actual step still uses water filling.
    groups = np.asarray(env.ACTIVE_SETS)
    h = ctx['h'][groups]
    try:
        inv = np.linalg.inv(h)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(h)
    gain = 1 / np.maximum(np.sum(abs(inv)**2, axis=1), 1e-30)
    p = env.p
    strong, plain = p.load(np.array([.25, 1.]))
    # Private-stream users retain the conservative compression reserve.
    idle = env.K - env.M if cfg.get('idle_plain', False) else 0
    tx = p.P_max - p.p0 * ((env.K-idle)*strong + idle*plain)
    if env.calibrated:
        tx = p.P_max - p.p0 * env.M * strong
    # Match the rate planner's mean CSI innovation power at the nominal split.
    corr2 = ctx['corr'] ** 2
    error = (1 - corr2) * ctx['g0'][groups] * max(tx, 0) / env.M
    cap = p.B_hz * np.log2(1 + corr2 * gain * max(tx, 0) * .9 / env.M / (1 + error))
    cap *= env.dyn.slot_s / env.task_sem_bits
    q = [sum(n for t,n in dq if ctx['t']-t < env.dyn.deadline_slots) for dq in ctx['queues']]
    parts = [ctx['state'], q, cap.ravel()]
    if cfg.get('overflow_feature'):
        parts.append(overflow_table(env.lam_tasks_per_user, env.dyn.queue_cap_tasks))
    if cfg.get('discrete_power'):
        beam = ctx['mrt'].sum(axis=0)
        beam /= max(np.linalg.norm(beam), 1e-30)
        common_gain = np.abs(ctx['h'].conj() @ beam)**2
        parts.append([corr2, np.log1p(corr2 * common_gain.min() * max(tx, 0))])
    return np.concatenate(parts).astype(np.float32)


class ConditionalPolicy(nn.Module):
    def __init__(self, env, cfg):
        super().__init__()
        self.dim = env.state_dim
        self.K = env.K
        self.overflow_weight = nn.Parameter(torch.zeros(())) if cfg.get("overflow_feature") else None
        self.idle_plain = cfg.get("idle_plain", False)
        self.register_buffer('groups', torch.tensor(env.ACTIVE_SETS, dtype=torch.long))
        self.register_buffer('rho', torch.tensor(env.rho_grid, dtype=torch.float32))
        # Zero coefficients preserve the old deterministic prior at iteration zero.
        if cfg.get('learn_service', False):
            self.service_weights = nn.Parameter(torch.zeros(3))
            self.register_buffer('quality', torch.tensor(
                env.accuracy_table.accuracy(env.rho_grid, 20.), dtype=torch.float32))
        self.rank = nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 1))
        self.compress = nn.Sequential(nn.Linear(6, 32), nn.Tanh(), nn.Linear(32, 7))
        for head in (self.rank, self.compress):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.discrete_power = cfg.get('discrete_power', False)
        self.power_levels = (0.,) if cfg.get('sdma_only') else POWER_LEVELS
        self.pc = (nn.Sequential(nn.Linear(self.dim + 2*self.K + 2*env.M + 2, cfg['hidden']),
                                 nn.Tanh(), nn.Linear(cfg['hidden'], len(self.power_levels)))
                   if self.discrete_power else
                   GaussianPolicy(self.dim + 2*self.K, 1, cfg['hidden'], cfg['pc_log_std_init']))

    def schedule(self, state, *, greedy=False):
        q = state[:, self.dim:self.dim+self.K]
        start = self.dim + self.K
        end = start + self.groups.numel()
        cap = state[:, start:end].reshape(-1, *self.groups.shape)
        backlog = q[:, self.groups]
        ratio = cap / backlog.clamp_min(1)
        fit = (ratio.unsqueeze(-1) >= self.rho).sum(-1).sub(1).clamp_min(0)
        shortage = (backlog - 4*cap).relu()
        features = torch.stack((backlog/20, cap/20, ratio.clamp_max(2),
                                fit/3, shortage/10), dim=-1)
        logits = (backlog*.45 + self.rank(features).squeeze(-1)).sum(-1)
        if hasattr(self, 'service_weights'):
            # Estimate service under the same equal-power approximation as the actor.
            served = torch.minimum(backlog, (cap / self.rho[fit]).floor())
            quality_gain = served * (self.quality[fit] - self.quality[0])
            missed = backlog - served
            slope, quality, loss = self.service_weights.unbind()
            logits = logits + (slope*backlog + 8*quality*quality_gain - 4*loss*missed).sum(-1)
        if self.overflow_weight is not None:
            # Difference from leaving the selected queues entirely unserved.
            served = torch.minimum(backlog, (cap / self.rho[fit]).floor())
            risk = state[:, end:-2] if self.discrete_power else state[:, end:]
            before = risk.gather(1, backlog.flatten(1).long()).reshape_as(backlog)
            after = risk.gather(1, (backlog-served).flatten(1).long()).reshape_as(backlog)
            logits = logits + self.overflow_weight * (before-after).sum(-1)
        return (logits.argmax(-1) if greedy else Categorical(logits=logits)), q, cap

    def compression(self, q, cap, idx, *, greedy=False):
        users = self.groups[idx]
        selected = cap[torch.arange(len(idx), device=q.device), idx]
        mask = torch.zeros_like(q).scatter(1, users, 1.)
        rate = torch.zeros_like(q).scatter(1, users, selected)
        ratio = rate / q.clamp_min(1)
        margin = ratio.unsqueeze(-1) - self.rho
        fit = (margin >= 0).sum(-1).sub(1).clamp_min(0)
        x = torch.stack((q/20, mask, rate/20, ratio.clamp_max(2), fit/3,
                         margin.gather(-1, fit[...,None]).squeeze(-1).clamp(-1,1)), -1)
        # Soft prior only. Every compression level retains positive probability.
        prior = -2.5 * (torch.arange(7,device=q.device) - fit[...,None]).abs()
        logits = self.compress(x) + prior
        if greedy:
            levels = logits.argmax(-1)
            if self.idle_plain:
                levels.masked_fill_(mask == 0, len(self.rho)-1)
            return levels, mask
        if self.idle_plain:
            # Fixed rho for common-only users. Exclude these deterministic
            # decisions from both stochastic exploration and PPO entropy.
            plain = torch.full_like(logits, -torch.inf)
            plain[..., -1] = 0.
            logits = torch.where(mask.bool().unsqueeze(-1), logits, plain)
        return Categorical(logits=logits), mask

    def power_input(self, state, mask, levels, cap=None, idx=None):
        parts = [state[:, :self.dim], mask, self.rho[levels]]
        if self.discrete_power:
            selected = cap[torch.arange(len(idx), device=idx.device), idx]
            units = selected / self.rho[levels.gather(1, self.groups[idx])]
            parts.extend((torch.log1p(selected), units.ceil() - units, state[:, -2:]))
        return torch.cat(parts, -1)

    def discrete_power_value(self, action):
        return self.power_levels[int(action)]

    @torch.no_grad()
    def sample(self, state, deterministic=False, fixed_level=None):
        # Greedy evaluation needs only argmax, not normalized distributions.
        dist, q, cap = self.schedule(state, greedy=deterministic)
        idx = dist if deterministic else dist.sample()
        rho, mask = self.compression(q, cap, idx, greedy=deterministic)
        levels = rho if deterministic else rho.sample()
        if fixed_level is not None:
            if not deterministic or not 0 <= fixed_level < len(self.rho):
                raise ValueError("Fixed compression requires deterministic evaluation and a valid level")
            levels = levels.masked_fill(mask.bool(), fixed_level)
        x = self.power_input(state, mask, levels, cap, idx)
        if self.discrete_power:
            logits = self.pc(x)
            action = logits.argmax(-1) if deterministic else Categorical(logits=logits).sample()
            return idx, levels, action[:, None].float()
        mu, sd = self.pc(x)
        return idx, levels, mu if deterministic else mu + sd*torch.randn_like(mu)

    def joint_log_prob(self, state, set_idx, levels, pc_raw):
        return self.log_prob_parts(state, set_idx, levels, pc_raw).sum(-1)

    def log_prob_parts(self, state, set_idx, levels, pc_raw):
        dist, q, cap = self.schedule(state)
        rho, mask = self.compression(q, cap, set_idx)
        x = self.power_input(state, mask, levels, cap, set_idx)
        power_lp = (Categorical(logits=self.pc(x)).log_prob(pc_raw.squeeze(-1).long())
                    if self.discrete_power else self.pc.log_prob_raw(x, pc_raw))
        return torch.stack((dist.log_prob(set_idx) + rho.log_prob(levels).sum(-1), power_lp), -1)

    def power_condition(self, state, set_idx, levels):
        _, _, cap = self.schedule(state, greedy=True)
        mask = torch.zeros_like(levels).scatter(1, self.groups[set_idx], 1)
        return self.power_input(state, mask, levels, cap, set_idx)

    def joint_entropy(self, state, set_idx, levels=None):
        dist, q, cap = self.schedule(state)
        rho, mask = self.compression(q, cap, set_idx)
        if self.discrete_power:
            x = self.power_input(state, mask, levels, cap, set_idx)
            power_entropy = Categorical(logits=self.pc(x)).entropy().mean()
        else:
            power_entropy = self.pc.entropy()
        return dist.entropy().mean(), rho.entropy().sum(-1).mean(), power_entropy
