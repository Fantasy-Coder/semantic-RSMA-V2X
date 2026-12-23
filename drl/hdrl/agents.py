# -*- coding: utf-8 -*-
"""hdrl.agents —— 分层双智能体网络与集中 critic（CTDE）。

上层语义智能体：GaussianPolicy(state → K)          输出 ρ̃
下层通信智能体：GaussianPolicy(state⊕ρ → 1+3K)      条件于上层决策，输出下层原始动作
集中 critic    ：CentralCritic(state → V)          仅训练时使用

设计要点：
  · 两智能体均为对角高斯策略（state-dependent mean，state-independent std）；
  · 联合 log-prob = log π_u(ρ̃|s) + log π_l(u|s,ρ)（下层输入用**实际执行**的 ρ，
    即 rollout 时存储的变换后 ρ，更新时精确复现）；
  · 变换（sigmoid/softmax/线性缩放）是固定的参数无关映射，其 Jacobian 在
    PPO 新旧策略比值中精确相消，因此在原始动作空间算 log-prob 是精确的。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .env import upper_transform as _upper_transform_np

_LOG2PI = float(np.log(2.0 * np.pi))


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


class _AttentionEncoder(nn.Module):
    """用户 token 的自注意力编码器（可选架构；不改变环境/观测/动作空间）。

    输入：每用户 token [B,K,user_dim] 与全局上下文 [B,global_dim]。
    输出：CLS 全局向量 [B,d_model] 与每用户编码 [B,K,d_model]。
    自注意力让每个用户的表征可以直接聚合其他用户的信息（干扰结构），
    比纯 MLP 更适合跨用户的相对关系建模。
    """

    def __init__(
        self, user_dim: int, global_dim: int = 5, d_model: int = 64, n_heads: int = 4
    ):
        super().__init__()
        self.user_proj = nn.Linear(user_dim, d_model)
        self.global_proj = nn.Linear(global_dim, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model)
        )

    def forward(self, user_tokens, global_ctx):
        B = user_tokens.shape[0]
        z = self.user_proj(user_tokens) + self.global_proj(global_ctx).unsqueeze(1)
        seq = torch.cat([self.cls.expand(B, -1, -1), z], dim=1)
        out, _ = self.attn(seq, seq, seq, need_weights=False)
        seq = self.norm1(seq + out)
        seq = self.norm2(seq + self.ff(seq))
        return seq[:, 0], seq[:, 1:]


class AttentionGaussianPolicy(nn.Module):
    """注意力对角高斯策略（与 GaussianPolicy 同一套 sample/log_prob 接口）。

    输入观测布局与 MLP 版完全相同（不改变 env/特征维度）：
      上层 mode="upper": state = [每用户3特征(K×3), 全局5] → 均值 K
      下层 mode="lower": state⊕ρ = [每用户3特征(K×3), ρ(K), 全局5] → 均值 1+3K
    上层输出每用户一个 ρ̃；下层输出 p_c 的均值 + 每用户 β/α/γ 的均值。
    log_std 仍是 state-independent 的可学习向量，故熵/PPO 数学与 MLP 版一致。
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        K: int,
        mode: str,
        d_model: int = 64,
        n_heads: int = 4,
        log_std_init: float = -0.7,
    ):
        super().__init__()
        if mode not in ("upper", "lower"):
            raise ValueError(f"mode must be upper/lower, got {mode}")
        self.K = int(K)
        self.mode = mode
        self.out_dim = int(out_dim)
        # 从输入维度反推每用户特征维度（支持 v1=3 与 channel=3+2M 两种观测）
        # upper: in_dim = K*user_dim + 5
        # lower: in_dim = K*user_dim + K + 5
        self.user_dim = (int(in_dim) - 5) // self.K - (0 if mode == "upper" else 1)
        tok_dim = self.user_dim + (1 if mode == "lower" else 0)
        self.encoder = _AttentionEncoder(tok_dim, 5, d_model, n_heads)
        if mode == "upper":
            self.user_head = nn.Linear(d_model, 1)
        else:
            self.user_head = nn.Linear(d_model, 3)  # β/α/γ 每用户 logit
            self.pc_head = nn.Linear(d_model, 1)  # 公共流功率占比 logit
            # 可选复数残差输出：out_dim 超出 1+3K 的部分按 [公共 beam | K 个私有]
            # 各 2M 维（实部 M + 虚部 M）解码；无残差时维度为 0，行为与旧版一致。
            self.res_dims = int(out_dim) - (1 + 3 * self.K)
            if self.res_dims > 0:
                assert self.res_dims % (2 * (self.K + 1)) == 0
                self.M_res = self.res_dims // (2 * (self.K + 1))
                self.common_res_head = nn.Linear(d_model, 2 * self.M_res)
                self.priv_res_head = nn.Linear(d_model, 2 * self.M_res)
            else:
                self.M_res = 0
        self.log_std = nn.Parameter(torch.full((int(out_dim),), float(log_std_init)))
        if mode == "lower" and self.res_dims > 0:
            # 残差头零初始化：初始均值策略与旧动作空间逐位一致（base MRT/RZF），
            # 残差探索尺度也设小（避免开局噪声把可行解淹没）。
            nn.init.zeros_(self.common_res_head.weight)
            nn.init.zeros_(self.common_res_head.bias)
            nn.init.zeros_(self.priv_res_head.weight)
            nn.init.zeros_(self.priv_res_head.bias)
            with torch.no_grad():
                self.log_std[-self.res_dims :] = float(log_std_init) - 1.5

    def _encode(self, x):
        K = self.K
        ud = self.user_dim
        user = x[:, : K * ud].reshape(-1, K, ud)
        glob = x[:, K * ud : K * ud + 5]
        if self.mode == "upper":
            pass
        else:
            # env.lower_obs returns [state, rho] = [per-user state, global5, rho(K)].
            # The earlier code assumed [per-user state, rho, global5], which
            # misaligned the attention input; this is the corrected layout.
            rho = x[:, K * ud + 5 : K * ud + 5 + K].unsqueeze(-1)
            user = torch.cat([user, rho], dim=-1)
        return self.encoder(user, glob)

    def forward(self, x):
        cls, tok = self._encode(x)
        if self.mode == "upper":
            mu = self.user_head(tok).squeeze(-1)  # [B,K]
        else:
            per = self.user_head(tok)  # [B,K,3]
            pc = self.pc_head(cls)  # [B,1]
            parts = [pc, per.reshape(x.shape[0], 3 * self.K)]
            if self.res_dims > 0:
                B = x.shape[0]
                common_res = self.common_res_head(cls)  # [B,2M]
                priv_res = self.priv_res_head(tok).reshape(B, self.K * 2 * self.M_res)
                parts.extend([common_res, priv_res])
            mu = torch.cat(parts, dim=1)
        sd = torch.exp(self.log_std.clamp(-3.0, 1.0))
        return mu, sd

    def sample(self, x, deterministic: bool = False):
        mu, sd = self.forward(x)
        if deterministic:
            return mu
        return mu + sd * torch.randn_like(mu)

    def log_prob_raw(self, x, raw):
        mu, sd = self.forward(x)
        z = (raw - mu) / sd
        return (-0.5 * z.pow(2) - torch.log(sd) - 0.5 * _LOG2PI).sum(dim=-1)

    def entropy(self):
        """对角高斯熵张量（可对 log_std 求导），与 GaussianPolicy 一致。"""
        return (self.log_std.clamp(-3.0, 1.0) + 0.5 * (_LOG2PI + 1.0)).sum()


class HierarchicalRSMA(nn.Module):
    """分层双智能体策略（上：语义 ρ；下：通信功率，条件于上层决策）。"""

    def __init__(
        self,
        state_dim: int,
        K: int,
        hidden: int = 128,
        log_std_init: float = -0.7,
        arch: str = "mlp",
        attn_d_model: int = 64,
        attn_heads: int = 4,
        lower_dim: int | None = None,
    ):
        super().__init__()
        self.K = int(K)
        self.arch = arch
        self.lower_dim = int(lower_dim) if lower_dim is not None else 1 + 3 * self.K
        if arch == "attention":
            # 可选注意力架构：同样的观测/动作，不改变任何实验条件
            self.upper = AttentionGaussianPolicy(
                state_dim,
                self.K,
                self.K,
                "upper",
                d_model=attn_d_model,
                n_heads=attn_heads,
                log_std_init=log_std_init,
            )
            self.lower = AttentionGaussianPolicy(
                state_dim + self.K,
                self.lower_dim,
                self.K,
                "lower",
                d_model=attn_d_model,
                n_heads=attn_heads,
                log_std_init=log_std_init,
            )
        else:
            self.upper = GaussianPolicy(state_dim, self.K, hidden, log_std_init)
            self.lower = GaussianPolicy(
                state_dim + self.K, self.lower_dim, hidden, log_std_init
            )

    def forward_sample(self, state_t, rho_min: float, deterministic: bool = False):
        """顺序前向：上层 → 变换 ρ → 下层。返回 (rho_raw, u_raw)。"""
        rho_raw = self.upper.sample(state_t, deterministic)
        rho_np = _upper_transform_np(rho_raw.detach().cpu().numpy(), rho_min)
        rho_t = torch.as_tensor(rho_np, dtype=state_t.dtype)
        s_low = torch.cat([state_t, rho_t], dim=-1)
        u_raw = self.lower.sample(s_low, deterministic)
        return rho_raw, u_raw

    def joint_log_prob(self, state_t, rho_raw, rho_stored, u_raw):
        """更新时重算联合 log-prob（下层输入用存储的变换后 ρ）。"""
        lp_u = self.upper.log_prob_raw(state_t, rho_raw)
        s_low = torch.cat([state_t, rho_stored], dim=-1)
        lp_l = self.lower.log_prob_raw(s_low, u_raw)
        return lp_u + lp_l

    def joint_entropy(self):
        return self.upper.entropy() + self.lower.entropy()


def _upper_np(raw, rho_min: float) -> np.ndarray:
    """与 hdrl.env.upper_transform 保持一致（仿射 + 裁剪）。"""
    return _upper_transform_np(raw, rho_min)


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


def build_policy(
    state_dim: int, K: int, pcfg: dict, lower_dim: int | None = None
) -> HierarchicalRSMA:
    """按配置构造策略（默认 mlp 以兼容旧 checkpoint；新实验可设 arch=attention）。"""
    return HierarchicalRSMA(
        state_dim,
        K,
        hidden=int(pcfg.get("hidden", 128)),
        log_std_init=float(pcfg.get("log_std_init", -0.7)),
        arch=str(pcfg.get("arch", "mlp")),
        attn_d_model=int(pcfg.get("attn_d_model", 64)),
        attn_heads=int(pcfg.get("attn_heads", 4)),
        lower_dim=lower_dim,
    )
