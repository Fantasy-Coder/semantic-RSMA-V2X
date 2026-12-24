import numpy as np
import torch
from torch import nn

_LOG2PI = float(np.log(2*np.pi))

class GaussianPolicy(nn.Module):
    """对角高斯策略。"""

    def __init__(
        self, in_dim: int, out_dim: int, hidden: int = 128, log_std_init: float = -0.7
    ):
        super().__init__()
        self.out_dim = int(out_dim)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU()
        )
        self.mu = nn.Linear(hidden, out_dim)
        self.log_std = nn.Parameter(torch.full((int(out_dim),), float(log_std_init)))

    def forward(self, x):
        z = self.trunk(x)
        mu = self.mu(z)
        sd = torch.exp(self.log_std.clamp(-3.0, 1.0))
        return mu, sd

    def sample(self, x, deterministic: bool = False):
        mu, sd = self.forward(x)
        if deterministic:
            return mu
        return mu + sd * torch.randn_like(mu)

    def log_prob_raw(self, x, raw):
        """给定原始动作样本 raw，计算 log N(raw; μ(x), σ)。"""
        mu, sd = self.forward(x)
        z = (raw - mu) / sd
        return (-0.5 * z.pow(2) - torch.log(sd) - 0.5 * _LOG2PI).sum(dim=-1)

    def entropy(self):
        """对角高斯熵（state 无关）：Σ_i (log σ_i + 0.5(log 2π + 1))。

        返回**张量**（可对 log_std 求导）——2026-12-22 审查修复：
        此前经 .item() 返回 float 导致熵正则无梯度（等价于未启用）。
        """
        return (self.log_std.clamp(-3.0, 1.0) + 0.5 * (_LOG2PI + 1.0)).sum()


class CentralCritic(nn.Module):
    """集中 critic（CTDE：仅训练用）。"""

    def __init__(self, state_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)
