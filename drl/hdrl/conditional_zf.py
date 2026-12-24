"""Conditional PPO for the K8M4 experiment. No future arrivals or solver labels."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from .agents import GaussianPolicy
from .semantic_accuracy import RHO_LEVELS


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
    # Other users still consume the full model cost at rho=1.
    idle = env.K - env.M if cfg.get('idle_plain', False) else 0
    tx = p.P_max - p.p0 * ((env.K-idle)*strong + idle*plain)
    cap = p.B_hz * np.log2(1 + gain * max(tx, 0) * .9 / env.M)
    cap *= env.dyn.slot_s / env.task_sem_bits
    q = [sum(n for t,n in dq if ctx['t']-t < env.dyn.deadline_slots) for dq in ctx['queues']]
    return np.concatenate((ctx['state'], q, cap.ravel())).astype(np.float32)


class ConditionalPolicy(nn.Module):
    def __init__(self, env, cfg):
        super().__init__()
        self.dim = env.state_dim
        self.K = env.K
        self.idle_plain = cfg.get("idle_plain", False)
        self.register_buffer('groups', torch.tensor(env.ACTIVE_SETS, dtype=torch.long))
        self.register_buffer('rho', torch.tensor(RHO_LEVELS, dtype=torch.float32))
        # Zero coefficients preserve the old deterministic prior at iteration zero.
        if cfg.get('learn_service', False):
            self.service_weights = nn.Parameter(torch.zeros(3))
            self.register_buffer('quality', torch.tensor(
                env.accuracy_table.accuracy(np.asarray(RHO_LEVELS), 20.), dtype=torch.float32))
        self.rank = nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 1))
        self.compress = nn.Sequential(nn.Linear(6, 32), nn.Tanh(), nn.Linear(32, 7))
        for head in (self.rank, self.compress):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.pc = GaussianPolicy(self.dim + 2*self.K, 1, cfg['hidden'], cfg['pc_log_std_init'])

    def schedule(self, state, *, greedy=False):
        q = state[:, self.dim:self.dim+self.K]
        cap = state[:, self.dim+self.K:].reshape(-1, *self.groups.shape)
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

    def power_input(self, state, mask, levels):
        return torch.cat((state[:, :self.dim], mask, self.rho[levels]), -1)

    @torch.no_grad()
    def sample(self, state, deterministic=False):
        # Greedy evaluation needs only argmax, not normalized distributions.
        dist, q, cap = self.schedule(state, greedy=deterministic)
        idx = dist if deterministic else dist.sample()
        rho, mask = self.compression(q, cap, idx, greedy=deterministic)
        levels = rho if deterministic else rho.sample()
        mu, sd = self.pc(self.power_input(state, mask, levels))
        return idx, levels, mu if deterministic else mu + sd*torch.randn_like(mu)

    def joint_log_prob(self, state, set_idx, levels, pc_raw):
        dist, q, cap = self.schedule(state)
        rho, mask = self.compression(q, cap, set_idx)
        x = self.power_input(state, mask, levels)
        return dist.log_prob(set_idx) + rho.log_prob(levels).sum(-1) + self.pc.log_prob_raw(x, pc_raw)

    def joint_entropy(self, state, set_idx):
        dist, q, cap = self.schedule(state)
        rho, _ = self.compression(q, cap, set_idx)
        return dist.entropy().mean(), rho.entropy().sum(-1).mean(), self.pc.entropy()
