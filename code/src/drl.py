"""
=====================================================================
  drl.py —— 轻量 DRL 智能体（PPO 为主，DDPG 备选），纯 CPU 友好
---------------------------------------------------------------------
  设计说明（答辩口径）：
    1) 动作空间：DRL 输出"与用户数 K 无关的固定长度向量"更好部署，
       但 K 会变（3/5/8/12），所以本文件里用 K=12 的上界，多余维度在
       环境里被忽略；这样同一套 weights 可跑不同 K。
    2) 但默认任务里 K 固定，因此 PPO 直接用 act_dim = 1+4K
       （ρ | κ | β | w | g̃，动作布局见 env.ACT_LAYOUT）。
    3) 动作经过 tanh，天然在 [-1,1]，再由 env.decode_action 映射到物理量，
       外层再套 _repair 层（数值卫生 + 越界截断），对应开题报告里
       "动作校验/修正模块"。

  网络结构（小网络，CPU 上 1 万步 1~2 分钟）：
       Actor : obs_dim → 128 → 128 → act_dim，输出均值 μ，std 用可学习参数
       Critic: obs_dim → 128 → 128 → 1

  为什么用 PPO 而不是 DDPG：
      对比实验里要换基线，PPO 的稳定性对环境尺度更鲁棒；
      DDPG 作为备选保留（见 DDPGAgent），便于在论文里做"算法对比"。

  参考：
      · 文献 [11] Zhao 2025 的"公共流+私有流联合分配用 DRL 求解"框架；
      · 文献 [8] Qiongwu/Shao 2024 的 DRL-based V2X 资源分配结构；
      · 文献 [2] Yang 2023 中"用策略梯度处理高维连续变量"的经验；
      · 标准 PPO (Schulman 2017) 与 DDPG (Lillicrap 2016) 实现。
=====================================================================
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------
# 通用网络
# ----------------------------------------------------------------------
class MLP(nn.Module):
    """两层隐层的小 MLP。"""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class ActorCritic(nn.Module):
    """PPO 用：高斯策略（对角协方差）+ 状态价值。

    out_scale：策略输出的"温度"缩放。末层权重用 U(-s, s) 初始化（s=1/√fan_in）
    时，观测标准化到 O(1) 后输出天然落在 O(1) 以内，而本任务的物理动作
    需要 |a|≈1~3（softmax 下 logit 差达到 2 才会明显偏向某个用户），
    过小的输出尺度会让策略长期困在"均分"这一个点上。乘上 out_scale 后，
    初始策略覆盖动作空间的 O(1) 量级，探索才有意义。
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128,
                 out_scale: float = 1.0, init_log_std: float = 0.0):
        super().__init__()
        self.actor = MLP(obs_dim, act_dim, hidden)
        self.critic = MLP(obs_dim, 1, hidden)
        self.out_scale = float(out_scale)
        # 可学习对数标准差；init_log_std=0 ⇒ 初始 std=1（覆盖 |a|≈1 的动作范围）
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

    def dist(self, obs):
        mu = self.actor(obs) * self.out_scale
        std = self.log_std.exp().expand_as(mu)
        return torch.distributions.Normal(mu, std)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False):
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        mu = self.actor(o) * self.out_scale
        if deterministic:
            return mu.squeeze(0).numpy(), 0.0, 0.0
        dist = torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))
        a = dist.sample()
        logp = dist.log_prob(a).sum(-1)
        v = self.value(o).item()
        return a.squeeze(0).numpy(), float(logp.item()), float(v)


# ----------------------------------------------------------------------
# PPO
# ----------------------------------------------------------------------
@dataclass
class PPOConfig:
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    epochs: int = 6
    batch_size: int = 128
    entropy_coef: float = 0.01
    hidden: int = 128
    max_grad_norm: float = 0.5
    out_scale: float = 1.0
    init_log_std: float = 0.0


class PPOAgent:
    """标准 on-policy PPO（clip 版），动作天然无界，由环境侧 decode 有界化。"""

    name = "PPO"

    def __init__(self, obs_dim: int, act_dim: int, cfg: Dict, seed: int = 0):
        c = cfg["rl"]
        self.pc = PPOConfig(
            lr_actor=float(c["lr_actor"]), lr_critic=float(c["lr_critic"]),
            gamma=float(c["gamma"]), gae_lambda=float(c["gae_lambda"]),
            clip_ratio=float(c["clip_ratio"]), epochs=int(c["epochs"]),
            batch_size=int(c["batch_size"]), entropy_coef=float(c["entropy_coef"]),
            hidden=int(c["hidden"]),
            out_scale=float(c.get("out_scale", 1.0)),
            init_log_std=float(c.get("init_log_std", 0.0)),
        )
        torch.manual_seed(seed)
        self.net = ActorCritic(obs_dim, act_dim, self.pc.hidden,
                               out_scale=self.pc.out_scale,
                               init_log_std=self.pc.init_log_std)
        self.opt = torch.optim.Adam([
            {"params": self.net.actor.parameters(), "lr": self.pc.lr_actor},
            {"params": [self.net.log_std], "lr": self.pc.lr_actor},
            {"params": self.net.critic.parameters(), "lr": self.pc.lr_critic},
        ])
        self.obs_dim, self.act_dim = obs_dim, act_dim

    # ------------------------------------------------------------------
    @torch.no_grad()
    def select(self, obs: np.ndarray, deterministic: bool = False):
        return self.net.act(obs, deterministic=deterministic)

    # ------------------------------------------------------------------
    def update(self, rollout: Dict[str, np.ndarray]) -> Dict[str, float]:
        """rollout 需含 obs / act / logp / rew / done / val。"""
        obs = torch.as_tensor(rollout["obs"], dtype=torch.float32)
        act = torch.as_tensor(rollout["act"], dtype=torch.float32)
        old_logp = torch.as_tensor(rollout["logp"], dtype=torch.float32)
        rew = rollout["rew"].astype(np.float32)
        done = rollout["done"].astype(np.float32)
        val = rollout["val"].astype(np.float32)

        # GAE：时序差分残差 + 指数加权，处理 episode 截断
        adv = np.zeros_like(rew)
        last = 0.0
        for t in reversed(range(len(rew))):
            next_v = val[t + 1] if t + 1 < len(val) else 0.0
            mask = 1.0 - done[t]
            delta = rew[t] + self.pc.gamma * next_v * mask - val[t]
            last = delta + self.pc.gamma * self.pc.gae_lambda * mask * last
            adv[t] = last
        ret = torch.as_tensor(adv + val[:len(rew)], dtype=torch.float32)
        adv_t = torch.as_tensor(adv, dtype=torch.float32)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        n = len(rew)
        stats = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0}
        for _ in range(self.pc.epochs):
            idx = np.random.permutation(n)
            for start in range(0, n, self.pc.batch_size):
                b = idx[start:start + self.pc.batch_size]
                dist = self.net.dist(obs[b])
                logp = dist.log_prob(act[b]).sum(-1)
                ratio = torch.exp(logp - old_logp[b])
                a = adv_t[b]
                s1 = ratio * a
                s2 = torch.clamp(ratio, 1 - self.pc.clip_ratio, 1 + self.pc.clip_ratio) * a
                pi_loss = -torch.min(s1, s2).mean()
                v_loss = F.mse_loss(self.net.value(obs[b]), ret[b])
                # 逐维熵取均值：让熵系数与动作维数（1+4K）解耦，
                # 否则 25 维求和的熵会把 0.01 的系数实际放大成 0.25。
                entropy = dist.entropy().mean()
                loss = pi_loss + 0.5 * v_loss - self.pc.entropy_coef * entropy

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.pc.max_grad_norm)
                self.opt.step()

                stats["pi_loss"] += float(pi_loss.detach())
                stats["v_loss"] += float(v_loss.detach())
                stats["entropy"] += float(entropy.detach())
        k = self.pc.epochs * max(1, int(np.ceil(n / self.pc.batch_size)))
        return {f"ppo/{key}": v / k for key, v in stats.items()}

    # ------------------------------------------------------------------
    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"net": self.net.state_dict(), "obs_dim": self.obs_dim, "act_dim": self.act_dim}, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location="cpu")
        self.net.load_state_dict(ckpt["net"])

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())


# ----------------------------------------------------------------------
# DDPG（备选，用于论文里做算法对比）
# ----------------------------------------------------------------------
class DDPGAgent:
    """简化 DDPG：确定性 actor + 双 critic + 目标网络 + 高斯探索噪声。

    只保留最基本要素，方便对照"on-policy vs off-policy"的收敛差异。
    """

    name = "DDPG"

    def __init__(self, obs_dim: int, act_dim: int, cfg: Dict, seed: int = 0):
        c = cfg["rl"]
        torch.manual_seed(seed)
        h = int(c["hidden"])
        self.out_scale = float(c.get("out_scale", 1.0))
        self.actor = MLP(obs_dim, act_dim, h)
        self.actor_t = MLP(obs_dim, act_dim, h)
        self.actor_t.load_state_dict(self.actor.state_dict())
        self.critic = MLP(obs_dim + act_dim, 1, h)
        self.critic_t = MLP(obs_dim + act_dim, 1, h)
        self.critic_t.load_state_dict(self.critic.state_dict())
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=float(c["lr_actor"]))
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=float(c["lr_critic"]))
        self.gamma = float(c["gamma"])
        self.tau = 0.005
        self.noise = float(c.get("ddpg_noise", 0.3))
        self.obs_dim, self.act_dim = obs_dim, act_dim

    def _pi(self, x):
        return self.actor(x) * self.out_scale

    @torch.no_grad()
    def select(self, obs: np.ndarray, deterministic: bool = False):
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        a = self._pi(o).squeeze(0).numpy()
        if not deterministic:
            a = a + np.random.normal(0, self.noise, size=a.shape)
        return a, 0.0, 0.0

    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        o = torch.as_tensor(batch["obs"], dtype=torch.float32)
        a = torch.as_tensor(batch["act"], dtype=torch.float32)
        r = torch.as_tensor(batch["rew"], dtype=torch.float32).unsqueeze(-1)
        o2 = torch.as_tensor(batch["obs2"], dtype=torch.float32)
        d = torch.as_tensor(batch["done"], dtype=torch.float32).unsqueeze(-1)

        with torch.no_grad():
            a2 = self.actor_t(o2)
            q2 = self.critic_t(torch.cat([o2, a2], -1))
            y = r + self.gamma * (1 - d) * q2
        q = self.critic(torch.cat([o, a], -1))
        c_loss = F.mse_loss(q, y)
        self.opt_c.zero_grad(); c_loss.backward(); self.opt_c.step()

        pi_a = self.actor(o)
        a_loss = -self.critic(torch.cat([o, pi_a], -1)).mean()
        self.opt_a.zero_grad(); a_loss.backward(); self.opt_a.step()

        for t, s in ((self.actor_t, self.actor), (self.critic_t, self.critic)):
            for pt, ps in zip(t.parameters(), s.parameters()):
                pt.data.mul_(1 - self.tau).add_(self.tau * ps.data)
        return {"ddpg/q_loss": float(c_loss), "ddpg/pi_loss": float(a_loss)}

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"actor": self.actor.state_dict(), "obs_dim": self.obs_dim, "act_dim": self.act_dim}, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location="cpu")
        self.actor.load_state_dict(ckpt["actor"])

    def n_params(self) -> int:
        return sum(p.numel() for p in self.actor.parameters()) + \
               sum(p.numel() for p in self.critic.parameters())


def build_agent(algo: str, obs_dim: int, act_dim: int, cfg: Dict, seed: int = 0):
    algo = algo.lower()
    if algo == "ppo":
        return PPOAgent(obs_dim, act_dim, cfg, seed)
    if algo == "ddpg":
        return DDPGAgent(obs_dim, act_dim, cfg, seed)
    raise ValueError(f"不支持的单智能体算法：{algo}")


# ----------------------------------------------------------------------
# 适配器：DRL 智能体 → BasePolicy 接口
# ----------------------------------------------------------------------
class AgentPolicy:
    """把 PPOAgent / DDPGAgent 包装成与 baselines 同名的接口
    （.act / .reset / .name），使 runner.evaluate_policy 可以像评估
    启发式基线一样评估训练好的 DRL 策略。

    刻意不继承 BasePolicy：drl.py 只依赖 torch，不引入 baselines → env
    的导入链，保持"算法层"与"环境层"解耦（鸭子类型即可）。
    """

    def __init__(self, agent, name: str = ""):
        self.agent = agent
        self.name = name or agent.name

    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray, env, deterministic: bool = True) -> np.ndarray:
        a, _, _ = self.agent.select(obs, deterministic=deterministic)
        return a
