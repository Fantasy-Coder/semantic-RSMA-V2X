"""
=====================================================================
  drl.py —— 轻量 DRL 智能体（PPO 为主，DDPG 备选），纯 CPU 友好
---------------------------------------------------------------------
  设计说明（答辩口径）：
    1) 动作空间：DRL 输出"与用户数 K 无关的固定长度向量"更好部署，
       但 K 会变（3/5/8/12），所以本文件里用 K=12 的上界，多余维度在
       环境里被忽略；这样同一套 weights 可跑不同 K。
    2) 但默认任务里 K 固定，因此 PPO 直接用 act_dim = 3+3K
       （ρ | κ均值 | κ逐用户偏差 | β | w | g_s，动作布局见 env.ACT_LAYOUT）。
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


class TanhActor(nn.Module):
    """DDPG / TD3 用的确定性 actor：输出 tanh 到 [-1,1]，再乘 out_scale。

    为什么必须加 tanh：环境的 decode_action 把动作当"logit / 原始量"用，
    sigmoid 反解 ρ、softmax 反解 β/w 都需要动作有界且不能把 logit 推到
    ±10 以上（否则 softmax 退化成硬 one-hot，梯度消失）。裸线性输出在
    DDPG 里会随 Q 值无界增长，正是 dd_test 里 ep_ret 上下翻的直接原因。

    per-dim 缩放（per_dim_scale）：动作向量各维的"合理量程"差别很大——
    ρ 与 g_s 是单个 sigmoid，±1.4 就覆盖全区间；κ 均值+偏差、β/w 的 logits
    在均分点附近只需 ±1 以内。整向量共用一个 out_scale 时，κ 偏差维被放大
    到 ±2 会直接把部分用户的 κ 顶到上下界（实测 dd_v3_s0：kap 偏差 std=1.70，
    β/w logits std 也到 1.6，等于每拍都在"极化分配"）。这里给每维一个缩放，
    默认 1.0，由 DDPGAgent 按 env.ACT_LAYOUT 注入。
    """

    def __init__(self, in_dim: int, out_dim: int, hidden: int, out_scale: float,
                 per_dim_scale: np.ndarray | None = None):
        super().__init__()
        self.body = MLP(in_dim, out_dim, hidden)
        self.out_scale = float(out_scale)
        s = np.ones(out_dim, dtype=np.float32) if per_dim_scale is None \
            else np.asarray(per_dim_scale, dtype=np.float32).reshape(-1)
        if s.size != out_dim:
            raise ValueError(f"per_dim_scale 长度 {s.size} ≠ out_dim {out_dim}")
        # register_buffer 让缩放随 state_dict 一起存取
        self.register_buffer("scale", torch.tensor(s))

    def forward(self, x):
        return torch.tanh(self.body(x)) * self.out_scale * self.scale


class StructActor(nn.Module):
    """按动作**语义分块**输出的 actor：a = a_base + tanh(body(x)) * scale，逐维。

    动机（2026-12-18，见 docs/实验记录 §6.7.3）：单层 Linear 输出 3+3K 维时，
    训练后实测 actor 在 ρ/κ/β/w 上近似**常数**（对观测的逐维敏感度 < 0.01），
    只有 g 维真的随 SNR 变。原因有两层：
      1. 17 个输出"共享一个隐层读出"，只要一条维（g）梯度大，其余维就被
         一起推向"输出均值附近"，等价于隐式正则掉了状态依赖；
      2. DDPG 目标 −Q(s,π(s)) 在 Q 尚未收敛时靠外推推动，常数值只要够好
         就不会被推开 —— 局部最优。
    对策是结构上的，而不是把动作删掉（删动作 = 削弱系统，不允许）：
      每个语义块（ρ / κ均值 / κ逐用户偏差 / β / w / g）从一个**独立的电流头**
      读取同一隐层表示 → 每条维都有自己的梯度通道，无法互相"抹平"；
      再加一个可学习偏置 a_base（初值 0），使网络可以从"恒等"起步慢慢
      学出状态依赖，而不是一上来就被 tanh 挤到饱和。

    保持动作维度与 decode_action 完全一致，评测与其他智能体接口不变。
    """

    # 块边界：(起始下标, 结束下标) 对应 env.ACT_LAYOUT 的 3+3K 布局
    def __init__(self, in_dim: int, out_dim: int, hidden: int, out_scale: float,
                 per_dim_scale: np.ndarray | None = None, n_heads: int | None = None):
        super().__init__()
        self.body = MLP(in_dim, hidden, hidden)
        self.out_scale = float(out_scale)
        s = np.ones(out_dim, dtype=np.float32) if per_dim_scale is None \
            else np.asarray(per_dim_scale, dtype=np.float32).reshape(-1)
        if s.size != out_dim:
            raise ValueError(f"per_dim_scale 长度 {s.size} ≠ out_dim {out_dim}")
        self.register_buffer("scale", torch.tensor(s))
        self.register_buffer("base", torch.zeros(out_dim))
        # 块划分：rho(1) | kappa_mu(1) | kappa_dev(K) | beta(K) | w(K) | share(1)
        k = (out_dim - 3) // 3 if out_dim >= 6 else 0
        if k > 0 and out_dim == 3 + 3 * k:
            spans = [(0, 1), (1, 2), (2, 2 + k), (2 + k, 2 + 2 * k),
                     (2 + 2 * k, 2 + 3 * k), (1 + 3 * k, 2 + 3 * k)]
            # κ 均值与 κ 偏差合成一头（它们本来就是"均值+偏差"的同一物理量），
            # 其余各块一头；6 块里合并 2 块 ⇒ 5 个头
            spans = [(0, 1), (1, 2 + k), (2 + k, 2 + 2 * k),
                     (2 + 2 * k, 2 + 3 * k), (1 + 3 * k, 2 + 3 * k)]
        else:
            spans = [(0, out_dim)]
        self.spans = spans
        self.heads = nn.ModuleList(
            [nn.Linear(hidden, b - a) for a, b in spans])

    def forward(self, x):
        h = self.body(x)
        outs = [head(h) for head in self.heads]
        z = torch.tanh(torch.cat(outs, dim=-1))
        return z * self.out_scale * self.scale + self.base


def _per_dim_scale(act_dim: int, cfg_rl: Dict) -> np.ndarray:
    """按 env.ACT_LAYOUT（rho | κ均值 | κ逐用户偏差 | β | w | g_s）给出逐维输出缩放。

    量程依据：decode_action 的 tanh→sigmoid/softmax 反解在均分点附近需要的
    原始动作幅度。ρ、g_s 单点 sigmoid 覆盖全区间约需 ±1.4；κ 偏差维的作用是
    "让各用户的 κ 略有差异"，偏差本身已被 env.KAPPA_DEV_SCALE 放大与中心化，
    因此不需要大输出；β/w 在均分点 logits 全 0，轻微偏移即能形成倾斜。
    """
    # 维数不足 3+3K 时（K 未知）整体回退为 1.0
    k = (act_dim - 3) // 3 if act_dim >= 6 else 0
    if k <= 0 or act_dim != 3 + 3 * k:
        return np.ones(act_dim, dtype=np.float32)
    s = np.ones(act_dim, dtype=np.float32)
    s[0] = float(cfg_rl.get("scale_rho", 0.6))
    s[1] = float(cfg_rl.get("scale_kappa_mu", 0.5))
    s[2:2 + k] = float(cfg_rl.get("scale_kappa_dev", 0.3))
    s[2 + k:2 + 2 * k] = float(cfg_rl.get("scale_beta", 0.5))
    s[2 + 2 * k:2 + 3 * k] = float(cfg_rl.get("scale_w", 0.5))
    # 与 env.g_index 对齐：last 口径下 g 独占末维，w 段保持纯 w 缩放
    g_idx = 2 + 3 * k if str(cfg_rl.get("g_dim_mode", "legacy")) == "last" else 1 + 3 * k
    s[g_idx] = float(cfg_rl.get("scale_share", 0.6))
    return s


class TwinCritic(nn.Module):
    """TD3 式双 Q：取 min 抑制过高估计（DDPG 在稀疏正奖励任务上常见病）。"""

    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.q1 = MLP(in_dim, 1, hidden)
        self.q2 = MLP(in_dim, 1, hidden)

    def forward(self, x, a):
        xa = torch.cat([x, a], -1)
        return self.q1(xa), self.q2(xa)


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
    """DDPG → TD3-lite：确定性 tanh actor + 双 Q 取小 + 目标网络 + 高斯探索噪声。

    ★ 2026-12-19 重写。第一版（线性 actor + 单一 critic + 无观测归一化）
      在 K=8 上跑不出东西：ep_ret 在 0.0 ~ 0.4 之间乱跳，多 seed 评测
      uok 只有 0.256，低于 Even 的 0.522。三条根因：
        (1) 无界的线性输出 —— decode_action 里的 softmax 会退化成 one-hot；
        (2) 单一 critic 在稀疏正奖励（大部分时隙 reward≈0）上系统性高估；
        (3) obs 含 snr_db 等量级到 1e2 的分量，未归一化时网络几乎只学这一维。
      现改为：tanh 有界输出、双 Q 取 min、按 2 阶矩在线标准化观测。

    与 PPO 的口径对齐：动作同样映射到 [-out_scale, out_scale]，因此
    EvenPolicy 的"均分动作"对两者是同一个点，对照公平。
    """

    name = "DDPG"

    def __init__(self, obs_dim: int, act_dim: int, cfg: Dict, seed: int = 0):
        c = cfg["rl"]
        self.rng = np.random.default_rng(seed)
        h = int(c["hidden"])
        self.out_scale = float(c.get("out_scale", 1.0))
        self.per_dim_scale = _per_dim_scale(act_dim, c)
        # actor 结构：plain = TanhActor（原版，整体 linear 读出）；
        #             struct = StructActor（分块电流头 + 可学习偏置，见类文档）
        self.actor_kind = str(c.get("actor", "plain")).lower()
        ActorCls = StructActor if self.actor_kind.startswith("s") else TanhActor
        self.actor = ActorCls(obs_dim, act_dim, h, self.out_scale, self.per_dim_scale)
        self.actor_t = ActorCls(obs_dim, act_dim, h, self.out_scale, self.per_dim_scale)
        self.actor_t.load_state_dict(self.actor.state_dict())
        self.critic = TwinCritic(obs_dim + act_dim, h)
        self.critic_t = TwinCritic(obs_dim + act_dim, h)
        self.critic_t.load_state_dict(self.critic.state_dict())
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=float(c["lr_actor"]))
        self.lr_a = float(c["lr_actor"])
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=float(c["lr_critic"]))
        self.gamma = float(c["gamma"])
        self.tau = float(c.get("ddpg_tau", 0.005))
        # actor 延迟更新（TD3 的 policy delay）：critic 先稳住再动 actor
        self.policy_delay = int(c.get("ddpg_policy_delay", 2))
        # 目标策略平滑：给 a2 加小噪声并截断，抑制 Q 在尖峰动作上过拟合
        self.tpol = float(c.get("ddpg_target_noise", 0.2))
        self.tpol_clip = float(c.get("ddpg_target_noise_clip", 0.5))
        # 探索噪声：σ 随训练步数**线性衰减**（σ0 → σ_end）。不衰减时后半程
        # 采样点仍以 O(σ0) 抖动，TD 目标一直在"噪声动作"的 Q 值上回归，
        # 奖励曲线会像 dd_test 那样上下翻（0.27 / 0.22 / 0.00 / 0.18 …）。
        self.noise0 = float(c.get("ddpg_noise", 0.3))
        self.noise_end = float(c.get("ddpg_noise_end", 0.08))
        self.decay_steps = int(c.get("ddpg_noise_decay_steps", 6000))
        self.noise = self.noise0
        self._t = 0
        self._upd = 0
        # 观测标准化：递推 2 阶矩（均值 + 方差），前 100 步只用均值、方差置 1，
        # 避免开头几步被单样本方差放大成极端值。
        self._on = np.zeros(obs_dim, dtype=np.float64)
        self._ov = np.ones(obs_dim, dtype=np.float64)
        self._oseen = 0
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.h = int(c.get("hidden", 64))
        # BC 正则系数（Fujimoto 2018 DDPG-BC）；0 即关闭
        self.bc_alpha = float(c.get("ddpg_bc_alpha", 0.0))
        # 角落诊断：把固定场景的一小批 (obs, act) 注册进来，定期打印
        self._diag = bool(c.get("diag", False))
        self._diag_o = None
        self._diag_a = None
        self.diag_stat: Dict[str, float] = {}
        self._a_dev = None

    # ---------------- 观测归一化 ----------------
    def _norm_obs(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)
        self._oseen += 1
        lr = max(1.0 / self._oseen, 1e-3)
        self._on += lr * (x - self._on)
        self._ov += lr * ((x - self._on) ** 2 - self._ov)
        std = np.sqrt(np.maximum(self._ov, 1e-6)) if self._oseen > 100 else np.ones_like(self._ov)
        return np.clip((x - self._on) / std, -10.0, 10.0).astype(np.float32)

    @torch.no_grad()
    def _norm_batch(self, obs: np.ndarray) -> torch.Tensor:
        std = np.sqrt(np.maximum(self._ov, 1e-6)) if self._oseen > 100 else np.ones_like(self._ov)
        z = np.clip((np.asarray(obs, dtype=np.float64) - self._on) / std, -10.0, 10.0)
        return torch.as_tensor(z, dtype=torch.float32)

    def set_progress(self, t: int) -> None:
        """由 runner 每步调用，用于探索噪声退火。"""
        self._t = int(t)
        frac = min(1.0, self._t / max(self.decay_steps, 1))
        self.noise = self.noise0 + (self.noise_end - self.noise0) * frac

    # ---------------- 动作 ----------------
    @torch.no_grad()
    def select(self, obs: np.ndarray, deterministic: bool = False):
        o = torch.as_tensor(self._norm_obs(obs), dtype=torch.float32).unsqueeze(0)
        a = self.actor(o).squeeze(0).numpy()
        if not deterministic:
            a = a + self.rng.normal(0, self.noise, size=a.shape)
            # 与训练分布保持一致：噪声后的动作也截断回 actor 的输出范围
            a = np.clip(a, -self.out_scale, self.out_scale)
        self._a_dev = a.astype(np.float32)    # 供 BC 正则读取"实际采样的动作"
        return a, 0.0, 0.0

    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        o = self._norm_batch(batch["obs"])
        o2 = self._norm_batch(batch["obs2"])
        a = torch.as_tensor(batch["act"], dtype=torch.float32)
        r = torch.as_tensor(batch["rew"], dtype=torch.float32).unsqueeze(-1)
        d = torch.as_tensor(batch["done"], dtype=torch.float32).unsqueeze(-1)

        with torch.no_grad():
            a2 = self.actor_t(o2)
            if self.tpol > 0:
                eps = torch.randn_like(a2) * self.tpol
                a2 = torch.clamp(a2 + eps, -self.out_scale, self.out_scale)
            q1t, q2t = self.critic_t(o2, a2)
            y = r + self.gamma * (1 - d) * torch.min(q1t, q2t)
        q1, q2 = self.critic(o, a)
        c_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_c.zero_grad(); c_loss.backward(); self.opt_c.step()
        self._upd += 1

        a_loss = torch.zeros(())
        if self._upd % max(self.policy_delay, 1) == 0:
            pi_a = self.actor(o)
            q1p, _ = self.critic(o, pi_a)
            a_loss = -q1p.mean()
            # ---- 行为克隆正则（DDPG-BC，Fujimoto 2018 "Addressing Function
            #   Approximation Error in Actor-Critic" 的做法）：π 的目标里加一项
            #   ‖π(s) − a_data‖²，把 actor 钉在"经验池里真有样本"的动作附近。
            #   作用是把 Q 的乐观外推（out-of-distribution 动作被高估）压住，
            #   而不是把策略引向某个预设解。系数 bc_alpha 缺省 0.5。
            if self.bc_alpha > 0:
                a_loss = a_loss + self.bc_alpha * F.mse_loss(pi_a, a)
            self.opt_a.zero_grad(); a_loss.backward(); self.opt_a.step()
            # 角落诊断（rl.diag 打开时）：ρ 维到底停在哪个极值、停在那个点上
            # 的 Q 是否真的高于均分点。只看第 0 维（ρ），起步用。
            if self._diag and self._diag_o is not None:
                with torch.no_grad():
                    pi0 = self.actor(self._diag_o)
                    o_c = pi0.clone(); o_c[:, 0] = 0.0    # ρ 取 raw=0（ρ=0.575）
                    with torch.no_grad():
                        self.diag_stat = dict(
                            rho_raw=float(pi0[:, 0].mean()),
                            q_pol=float(self.critic(self._diag_o, pi0)[0].mean()),
                            q_center=float(self.critic(self._diag_o, o_c)[0].mean()),
                            q_data=float(self.critic(self._diag_o, self._diag_a)[0].mean()))
            for t, s in ((self.actor_t, self.actor), (self.critic_t, self.critic)):
                for pt, ps in zip(t.parameters(), s.parameters()):
                    pt.data.mul_(1 - self.tau).add_(self.tau * ps.data)
        return {"ddpg/q_loss": float(c_loss.detach()), "ddpg/pi_loss": float(a_loss.detach())}

    def set_diag_batch(self, obs_n: np.ndarray, act: np.ndarray) -> None:
        """注册一个"角落诊断"小批（调用方给固定场景的动作与观测）。"""
        self._diag_o = torch.as_tensor(obs_n, dtype=torch.float32)
        self._diag_a = torch.as_tensor(act, dtype=torch.float32)

    def pretrain_actor(self, obs: np.ndarray, act: np.ndarray,
                       steps: int = 800, batch: int = 256,
                       lr: float | None = None) -> Dict[str, float]:
        """★ 监督预训练（2026-12-18）：用离线标签把 actor 拟合到 (s → a*)。

        与 update() 里的 `ddpg_bc_alpha` 正则**不是**一回事：
          · BC 正则是在 DDPG 目标里加一项，和 −Q 项**同时**下梯度，
            α=0.5 时两者互相拉扯，实测无效（实验记录 §6.7.6）；
          · 本方法是**纯监督**：只看 ‖π(s)−a*‖²，完全不看 critic。用来给定
            一个"值得模仿"的起点（标签来自 SCA-BCD 逐时隙解，见
            scripts/dd_sca_bc.py），之后照旧从第 0 步跑原版 DDPG 的交互与更新。
        评测口径与算法本身都没有任何改动，因此不构成"给 DRL 开后门"。

        观测归一化：先用标签自身统计量把 _on/_ov 初始化并冻结（否则前若干步
        的递推均值会把标签里的 obs 映射得与训练时不同）。
        """
        x = np.asarray(obs, dtype=np.float64)
        a = torch.as_tensor(np.asarray(act, dtype=np.float32))
        self._on = x.mean(0)
        self._ov = np.maximum(x.var(0), 1e-6)
        self._oseen = 10**9                      # 冻结归一化统计量
        o = self._norm_batch(x)
        n = o.shape[0]
        lr = float(self.lr_a if lr is None else lr)
        opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        last = 0.0
        for i in range(int(steps)):
            idx = torch.randint(0, n, (min(batch, n),))
            loss = F.mse_loss(self.actor(o[idx]), a[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            last = float(loss.detach())
            if (i + 1) % max(steps // 4, 1) == 0:
                print(f"    [BC] step {i + 1}/{steps} mse={last:.4f}", flush=True)
        # target 网络与 actor 同步（否则前若干步 TD 目标来自随机初值）
        self.actor_t.load_state_dict(self.actor.state_dict())
        self.critic_t.load_state_dict(self.critic.state_dict())
        return {"bc/mse": last}

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"actor": self.actor.state_dict(), "obs_dim": self.obs_dim,
                    "act_dim": self.act_dim,
                    # 记录 actor 结构，载入时按它重建（plain/struct 的权重不通用）；
                    # 旧 checkpoint 无此键 ⇒ 缺省 plain。
                    "actor_kind": self.actor_kind,
                    # 归一化统计量必须一起存，否则评测时相同的 obs 会被
                    # 映射成与训练时不同的输入，等于换了个策略
                    "obs_mean": self._on, "obs_var": self._ov}, path)

    def load(self, path: str):
        # ★ PyTorch ≥2.6 的 torch.load 默认 weights_only=True，而本 checkpoint
        #   里还存了 numpy 数组（观测归一化的均值/方差），会被"安全反序列化"
        #   拒收。文件是本机自己训练产出的，显式关掉即可（其余键仍是纯权重）。
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        # 结构与权重必须配对：struct checkpoint 载进 plain actor 会报
        # "Unexpected key(s) … heads.*"；这里按存档里记的结构重建 actor
        # （critic 不参与推理，照旧丢弃即可）。
        kind = str(ckpt.get("actor_kind", "plain")).lower()
        if kind != self.actor_kind:
            ActorCls = StructActor if kind.startswith("s") else TanhActor
            self.actor_kind = kind
            self.actor = ActorCls(self.obs_dim, self.act_dim, self.h,
                                  self.out_scale, self.per_dim_scale)
        self.actor.load_state_dict(ckpt["actor"])
        if "obs_mean" in ckpt:
            self._on = np.asarray(ckpt["obs_mean"], dtype=np.float64)
            self._ov = np.asarray(ckpt["obs_var"], dtype=np.float64)
            self._oseen = 10**9                     # 锁定统计量，评测时不再更新
        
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
