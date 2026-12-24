# -*- coding: utf-8 -*-
"""hdrl.task_ppo_zf —— 闭式 ZF 活跃集动作族的任务级分层 PPO（适配 TaskZFEnv）。

在 hdrl.task_ppo（MRT/RZF 下层动作族，task-mrtrz-final 口径，不可动）之上的 ZF
升级版。GAE/PPO-clip/cosine LR/熵退火/原子 checkpoint/容错 resume/CSV 追加日志/
val 选 best 机制**复制改造自 hdrl.task_ppo.TaskPPOTrainer**（来源注明；数学与
工程结构保持一致），动作空间按 TaskZFEnv 重新设计：

  * 集合头 set_net：70-way categorical（state→n_sets logits，零初始化头=均匀
    先验）；训练采样、评估 argmax；
  * ρ 头 rho_net：K×7 per-user categorical（与旧 task_ppo 约定一致，直接复用
    hdrl.task_ppo.CategoricalUpper，零初始化头=均匀先验）；
  * p_c 头 pc：1 维 Gaussian（GaussianPolicy(state,1)），raw 经 sigmoid 仿射
    映射 p_c = PC_MIN + (PC_MAX-PC_MIN)·sigmoid(raw) ∈ (0.05, 0.95)。
    sigmoid 仿射是固定参数无关映射，Jacobian 在 PPO 新旧策略比值中精确相消
    （与 hdrl/agents.py 高斯策略同一论证），log_prob 在 raw 空间精确。

joint log_prob = logP(set) + Σ_k logP(ρ_k) + logN(raw_p_c)；熵 = 三头之和
（set 熵 / ρ 熵 / Gaussian 熵，各自独立 ent_coef 退火）。

工程先验披露（红线条目）：train.init_pc_prior（默认 0.25）把 pc.mu 权重置零、
bias 置 raw=logit((prior-PC_MIN)/(PC_MAX-PC_MIN))，使初始确定性 p_c≈prior。
依据是 TaskZFEnv 冒烟容量网格最优 p_c≈0.2（私有 ZF 流远比公共流值钱）；这是
工程先验（非 SCA、非启发式标签），写入 config/run_meta/train_summary/ckpt，训
练照常由任务奖励学习状态依赖偏离。

红线遵守：纯任务环境奖励训练（无 SCA 标签/解、无 reward shaping）；不从旧
MRT/RZF checkpoint 热启动（动作空间不同，本文件不提供任何跨动作族 warmstart
入口）；评估种子 7000+/2700000+/3700000+ 只在最终评估使用（训练内 val 用
9000000+/9100000+/9200000+）。

新增文件，不修改既有 hdrl 文件。
"""

from __future__ import annotations

import csv
import glob
import math
import os
import random
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .conditional_zf import ConditionalPolicy, observation
from .agents import CentralCritic, GaussianPolicy
from .semantic_accuracy import RHO_LEVELS, load_accuracy_table
from .task_env import N_RHO_LEVELS
from .task_env_zf import PC_MAX, PC_MIN, ZFConfig, TaskZFConfig, TaskZFEnv
from .task_ppo import CategoricalUpper, atomic_torch_save, atomic_write_text


# ---------------------------------------------------------------------------
# p_c 映射（Gaussian raw → [PC_MIN, PC_MAX]）
# ---------------------------------------------------------------------------
def pc_of_raw(raw):
    """raw（torch 标量/张量）→ p_c∈(PC_MIN, PC_MAX)：sigmoid 仿射（可微）。"""
    return PC_MIN + (PC_MAX - PC_MIN) * torch.sigmoid(raw)


def pc_of_raw_np(raw) -> float:
    """numpy/float 版（数值稳定 sigmoid；用于把采样 raw 映射给 env）。"""
    x = float(raw)
    if x >= 0.0:
        return PC_MIN + (PC_MAX - PC_MIN) / (1.0 + math.exp(-x))
    e = math.exp(x)
    return PC_MIN + (PC_MAX - PC_MIN) * (e / (1.0 + e))


def pc_raw_of_target(p_c) -> float:
    """目标 p_c → raw（logit 仿射逆）；工程先验偏置初始化用。"""
    t = (float(p_c) - PC_MIN) / (PC_MAX - PC_MIN)
    t = min(max(t, 1e-6), 1.0 - 1e-6)
    return float(np.log(t / (1.0 - t)))


def hist_entropy(counts) -> float:
    """经验分布熵（自然对数；counts 为频次向量）。"""
    c = np.asarray(counts, dtype=np.float64)
    tot = float(c.sum())
    if tot <= 0.0:
        return 0.0
    p = c / tot
    nz = p > 0.0
    return float(-(p[nz] * np.log(p[nz])).sum())


# ---------------------------------------------------------------------------
# 策略：集合 categorical + per-user ρ categorical + p_c Gaussian
# ---------------------------------------------------------------------------
class SetCategorical(nn.Module):
    """state(77) → n_sets(70) logits（活跃集分类头；零初始化头=均匀先验）。"""

    def __init__(self, state_dim: int, n_sets: int, hidden: int = 128):
        super().__init__()
        self.n_sets = int(n_sets)
        self.trunk = nn.Sequential(
            nn.Linear(int(state_dim), int(hidden)),
            nn.ReLU(),
            nn.Linear(int(hidden), int(hidden)),
            nn.ReLU(),
        )
        self.head = nn.Linear(int(hidden), self.n_sets)
        # 零初始化 → 初始均匀分类先验（H=ln n_sets），不偏向任何活跃集
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.trunk(x))  # [B, n_sets]


class TaskZFHybridPolicy(nn.Module):
    """ZF 活跃集任务级分层策略（三头）。

    输入 state 布局与 TaskZFEnv.state_dim 一致（v1 obs_mode: 77 维）。
      sample(state, deterministic) →
        (set_idx Long[B], levels Long[B,K], pc_raw [B,1])
      deterministic=True: set=argmax(set logits), level=argmax(ρ logits),
        pc_raw=μ（→p_c=μ 的 sigmoid 映射）。
    """

    def __init__(
        self,
        state_dim: int,
        K: int,
        n_sets: int,
        n_levels: int = N_RHO_LEVELS,
        hidden: int = 128,
        pc_log_std_init: float = -1.5,
        rho_levels=RHO_LEVELS,
        set_temperature: float = 1.0,
        rho_temperature: float = 1.0,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.K = int(K)
        self.n_sets = int(n_sets)
        self.n_levels = int(n_levels)
        if len(rho_levels) != self.n_levels:
            raise ValueError("rho_levels length must equal n_levels")
        self.register_buffer(
            "rho_table",
            torch.tensor([float(x) for x in rho_levels], dtype=torch.float32),
        )
        self.set_net = SetCategorical(self.state_dim, self.n_sets, hidden)
        # ρ 头：与旧 task_ppo 完全同约定（复用 hdrl.task_ppo.CategoricalUpper）
        self.rho_net = CategoricalUpper(self.state_dim, self.K, self.n_levels, hidden)
        self.pc = GaussianPolicy(self.state_dim, 1, hidden, pc_log_std_init)
        for name, t in (("set_temperature", set_temperature), ("rho_temperature", rho_temperature)):
            if float(t) <= 0.0:
                raise ValueError(f"{name} must be > 0")
            setattr(self, name, float(t))

    # ------------------------------------------------------------ set head
    def set_logits(self, state):
        """[B, n_sets] logits（含训练温度）。"""
        return self.set_net(state) / self.set_temperature

    def set_log_prob(self, state, set_idx):
        """set_idx: LongTensor[B] → log π(set|state) [B]。"""
        return -F.cross_entropy(
            self.set_logits(state), set_idx.reshape(-1).long(), reduction="none"
        )

    def set_entropy(self, state):
        """每样本 H(Categorical(logits_set))，[B]（可对 logits 求导）。"""
        dist = torch.distributions.Categorical(logits=self.set_logits(state))
        return dist.entropy()

    # ------------------------------------------------------------ rho head
    def rho_logits(self, state):
        """[B, K, n_levels] logits（含训练温度；同旧 upper_logits 约定）。"""
        return self.rho_net(state) / self.rho_temperature

    def rho_log_prob(self, state, levels):
        """levels: LongTensor[B,K]，返回 Σ_k log π(level_k | state) [B]。"""
        lp = -F.cross_entropy(
            self.rho_logits(state).reshape(-1, self.n_levels),
            levels.reshape(-1).long(),
            reduction="none",
        ).reshape(-1, self.K)
        return lp.sum(dim=-1)

    def rho_entropy(self, state):
        """每样本 Σ_k H(Categorical(logits_k))，[B]（可对 logits 求导）。"""
        dist = torch.distributions.Categorical(
            logits=self.rho_logits(state).reshape(-1, self.n_levels)
        )
        return dist.entropy().reshape(-1, self.K).sum(dim=-1)

    # ------------------------------------------------------------- pc head
    def pc_mean_std(self, state):
        return self.pc.forward(state)  # (mu [B,1], sd [B,1])

    def pc_log_prob(self, state, pc_raw):
        """log N(pc_raw; μ(state), σ)（out_dim=1 → [B]）。"""
        return self.pc.log_prob_raw(state, pc_raw)

    def pc_entropy(self):
        """Gaussian 熵（state 无关标量张量；可对 log_std 求导）。"""
        return self.pc.entropy()

    # -------------------------------------------------------------- joint
    def sample(self, state, deterministic: bool = False):
        """顺序采样三头。返回 (set_idx Long[B], levels Long[B,K], pc_raw [B,1])。"""
        s_logits = self.set_logits(state)
        r_logits = self.rho_logits(state)
        if deterministic:
            sets = s_logits.argmax(dim=-1)
            levels = (
                r_logits.reshape(-1, self.n_levels).argmax(dim=-1).reshape(-1, self.K)
            )
            pc_raw = self.pc.forward(state)[0]
        else:
            sets = torch.distributions.Categorical(logits=s_logits).sample()
            levels = (
                torch.distributions.Categorical(
                    logits=r_logits.reshape(-1, self.n_levels)
                )
                .sample()
                .reshape(-1, self.K)
            )
            mu, sd = self.pc.forward(state)
            pc_raw = mu + sd * torch.randn_like(mu)
        return sets.long(), levels.long(), pc_raw

    def joint_log_prob(self, state, set_idx, levels, pc_raw):
        """log π(set, levels, pc_raw | state)
        = log Cat(set) + Σ_k log Cat_k(level_k) + log N(pc_raw)。"""
        return (
            self.set_log_prob(state, set_idx)
            + self.rho_log_prob(state, levels)
            + self.pc_log_prob(state, pc_raw)
        )

    def joint_entropy(self, state, set_idx=None):
        """返回 (ent_set_mean, ent_rho_mean, ent_pc)：batch 均值标量 + 高斯熵标量。"""
        ent_s = self.set_entropy(state).mean()
        ent_r = self.rho_entropy(state).mean()
        ent_p = self.pc_entropy()
        return ent_s, ent_r, ent_p


# ---------------------------------------------------------------------------
# 训练器（GAE/PPO/调度/原子 ckpt/容错 resume/CSV/val 选 best：
# 复制改造自 hdrl.task_ppo.TaskPPOTrainer，来源注明）
# ---------------------------------------------------------------------------
class TaskZFTrainer:
    """TaskZFEnv 上的三头 PPO 训练器（纯任务环境奖励；无 warmstart）。"""

    def __init__(self, spec, cfg: dict, run_dir: str, seed: int = 0, device: str = "cpu"):
        self.spec = spec
        self.cfg = cfg
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        random.seed(int(seed))
        self.seed = int(seed)
        self.device = device
        self.tcfg = cfg.get("train", {}) or {}
        self.pcfg = cfg["ppo"]
        dyn_kwargs = dict(cfg.get("dynamics", {}) or {})
        zf_kw = dict(dyn_kwargs.pop("zf", {}) or {})
        self.dyn = TaskZFConfig(zf=ZFConfig(**zf_kw), **dyn_kwargs)
        self.val_dyn = TaskZFConfig(zf=ZFConfig(**zf_kw), **dyn_kwargs)
        self.obs_mode = str(self.tcfg.get("obs_mode", "v1"))
        if self.obs_mode != "v1":
            raise ValueError(
                "TaskZFTrainer currently supports obs_mode='v1' only "
                f"(state_dim=77 for K=8); got {self.obs_mode!r}"
            )
        common = dict(speed_kmh=float(self.tcfg.get("speed_kmh", 50.0)), obs_mode=self.obs_mode)
        self.env = TaskZFEnv(
            spec,
            self.dyn,
            env_seed_base=int(self.tcfg.get("env_seed_base", 20000)),
            h_seed_base=int(self.tcfg.get("h_seed_base", 2100000)),
            arrival_seed_base=int(self.tcfg.get("arrival_seed_base", 3000000)),
            accuracy_path=self.dyn.accuracy_path,
            archive_accuracy_path=self.dyn.archive_accuracy_path,
            **common,
        )
        # 验证集种子：默认 9000000/9100000/9200000（与训练、最终 eval 7000/2700000/3700000 均不重叠）
        self.venv = TaskZFEnv(
            spec,
            self.val_dyn,
            env_seed_base=int(self.tcfg.get("val_env_seed_base", 9000000)),
            h_seed_base=int(self.tcfg.get("val_h_seed_base", 9100000)),
            arrival_seed_base=int(self.tcfg.get("val_arrival_seed_base", 9200000)),
            accuracy_path=self.val_dyn.accuracy_path,
            archive_accuracy_path=self.val_dyn.archive_accuracy_path,
            **common,
        )
        self.K = int(self.env.K)
        self.M = int(self.env.M)
        self.state_dim = int(self.env.state_dim)
        self.n_sets = int(self.env.n_active_sets)
        self.active_set_size = int(self.env.active_set_size)
        if self.env.K != spec.K or self.env.M != spec.M:
            raise RuntimeError("env K/M mismatch with spec")
        self.val_ids = list(range(int(self.pcfg.get("val_episodes", 24))))

        self.model = (ConditionalPolicy(self.env, self.pcfg) if self.pcfg.get("conditional") else TaskZFHybridPolicy(
            self.state_dim,
            self.K,
            self.n_sets,
            n_levels=N_RHO_LEVELS,
            hidden=int(self.pcfg.get("hidden", 128)),
            pc_log_std_init=float(self.pcfg.get("pc_log_std_init", -1.5)),
            set_temperature=float(self.pcfg.get("set_temperature", 1.0) or 1.0),
            rho_temperature=float(self.pcfg.get("rho_temperature", 1.0) or 1.0),
        )).to(device)
        self.critic = CentralCritic(self.state_dim, hidden=int(self.pcfg.get("hidden", 128))).to(device)

        # ---- 工程先验：pc 头均值初始化（披露；非 SCA/非启发式标签）----
        # train.init_pc_prior: p_c 目标（默认 0.25）→ mu 权重=0、bias=raw，
        # 初始确定性 p_c≈prior；之后照常由任务奖励学习状态依赖。
        self.pc_prior_info = None
        prior = self.tcfg.get("init_pc_prior")
        if prior is not None:
            if isinstance(prior, (int, float)):
                p_t = float(np.clip(float(prior), PC_MIN, PC_MAX))
            else:
                raise ValueError("train.init_pc_prior must be a number or null")
            raw = pc_raw_of_target(p_t)
            with torch.no_grad():
                self.model.pc.mu.weight.zero_()
                self.model.pc.mu.bias.fill_(raw)
            self.pc_prior_info = {
                "p_c": p_t,
                "raw_bias": raw,
                "init": "pc.mu weight=0, bias=raw_bias (engineering prior)",
                "disclosure": (
                    "Engineering prior from TaskZFEnv smoke capacity grid "
                    "(optimal p_c~0.2; private ZF streams dominate). Not SCA / "
                    "not heuristic labels; policy free to learn state-dependent "
                    "deviations from task reward."
                ),
            }

        self.opt_pi = torch.optim.Adam(
            self.model.parameters(), lr=float(self.pcfg.get("lr_policy", 3e-4))
        )
        self.opt_cr = torch.optim.Adam(
            self.critic.parameters(), lr=float(self.pcfg.get("lr_critic", 1e-3))
        )

        # ---- 选模（同旧 task_ppo）----
        sel = cfg.get("select", {}) or {}
        self.sel_metric = str(sel.get("metric", "reward"))
        self.sel_target = float(sel.get("drop_target", 0.015))
        self.sel_penalty = float(sel.get("drop_penalty", 200.0))

        self.iter = 0
        self.best_val = -np.inf
        self.best_val_reward = -np.inf
        self.best_iter = 0
        self.stale = 0
        self.early_stopped = False
        self.train_ep_counter = 0
        self.initial_val = None
        self.last_val = None
        self.last_val_iter = -1
        self.elapsed_total_s = 0.0
        self._csv_path = os.path.join(run_dir, "train_log.csv")
        self._write_header = (not os.path.exists(self._csv_path)) or (
            os.path.getsize(self._csv_path) == 0
        )

    # ------------------------------------------------------------- schedules
    def _anneal(self, base: float, final: float | None, it: int, n: int, start: int = 0) -> float:
        if final is None:
            return float(base)
        if n <= 0:
            return float(final)
        frac = min(1.0, max(0.0, (it - int(start) - 1) / float(n)))
        return float(base) + (float(final) - float(base)) * frac

    def _ent_coefs(self, it: int):
        p = self.pcfg
        n = int(p.get("ent_anneal_iters", p.get("iters", 0)) or 0)
        start = int(p.get("ent_anneal_start_iter", 0) or 0)
        ent_set = self._anneal(
            float(p.get("ent_coef_set", 3e-3)),
            p.get("ent_coef_set_final", None),
            it, n, start,
        )
        ent_rho = self._anneal(
            float(p.get("ent_coef_rho", p.get("ent_coef", 0.0))),
            p.get("ent_coef_rho_final", p.get("ent_coef_final", None)),
            it, n, start,
        )
        ent_pc = self._anneal(
            float(p.get("ent_coef_pc", 0.0)),
            p.get("ent_coef_pc_final", None),
            it, n, start,
        )
        return ent_set, ent_rho, ent_pc

    def _apply_lr(self, it: int) -> None:
        p = self.pcfg
        lp0, lr0 = float(p.get("lr_policy", 3e-4)), float(p.get("lr_critic", 1e-3))
        lp1 = float(p.get("lr_policy_final", lp0))
        lr1 = float(p.get("lr_critic_final", lr0))
        if lp1 == lp0 and lr1 == lr0:
            return
        n = int(p.get("lr_decay_iters", p.get("iters", 0)) or 0)
        if n <= 0:
            return
        start = int(p.get("lr_schedule_start_iter", 0) or 0)
        frac = min(1.0, max(0.0, (it - start - 1) / float(n)))
        if str(p.get("lr_schedule", "cosine")) == "cosine":
            frac = 0.5 * (1.0 - float(np.cos(np.pi * frac)))
        self.opt_pi.param_groups[0]["lr"] = lp0 + (lp1 - lp0) * frac
        self.opt_cr.param_groups[0]["lr"] = lr0 + (lr1 - lr0) * frac

    def _maybe_reload_accuracy(self):
        """探测精度表更新（路径+mtime+size 缓存键变化）；新表落地后自动切换。"""
        if not bool(self.tcfg.get("auto_reload_accuracy", True)):
            return None
        try:
            tbl = load_accuracy_table(
                path=self.env.accuracy_path,
                archive_path=self.env.archive_accuracy_path,
                allow_fallback=bool(self.dyn.allow_archive_fallback),
            )
        except Exception:
            return None
        if tbl is self.env.accuracy_table and tbl is self.venv.accuracy_table:
            return None
        for e in (self.env, self.venv):
            e.accuracy_table = tbl
            e.accuracy_meta = dict(tbl.meta)
        return dict(tbl.meta)

    # ------------------------------------------------------------- sampling
    @torch.no_grad()
    def collect(self, n: int):
        """纯任务环境奖励 rollout（无 reward shaping；红线条目）。"""
        ctxs = []
        for _ in range(int(n)):
            idx = int(self.train_ep_counter)
            self.train_ep_counter += 1
            ctxs.append(self.env.make_episode(idx))
        T = int(self.env.dyn.T)
        S_all, SET_all, LV_all, PC_all = [], [], [], []
        rew = np.zeros((T, n), dtype=np.float32)
        served_w = np.zeros((T, n))
        served_t = np.zeros((T, n))
        dropped_t = np.zeros((T, n))
        arrived_t = np.zeros((T, n))
        feas = np.zeros((T, n))
        rho_mean = np.zeros((T, n))
        pc_used = np.zeros((T, n))
        gam_gt0 = np.zeros((T, n))
        gam_db = np.zeros((T, n))
        acc_step = np.zeros((T, n))
        level_hist = np.zeros(N_RHO_LEVELS, dtype=np.float64)
        set_hist = np.zeros(self.n_sets, dtype=np.float64)
        for t in range(T):
            states = np.stack([observation(self.env, c, self.pcfg) for c in ctxs]).astype(np.float32)
            st = torch.as_tensor(states, dtype=torch.float32, device=self.device)
            sets_t, levels_t, pc_t = self.model.sample(st, deterministic=False)
            sets = sets_t.cpu().numpy().astype(np.int64)
            levels = levels_t.cpu().numpy().astype(np.int64)
            pc_raw = pc_t.cpu().numpy().astype(np.float64)
            S_all.append(states)
            SET_all.append(sets)
            LV_all.append(levels.astype(np.float32))
            PC_all.append(pc_raw.astype(np.float32))
            for i, c in enumerate(ctxs):
                p_c = pc_of_raw_np(pc_raw[i, 0])
                r, info, c2, done = self.env.step_ctx_zf(
                    c, int(sets[i]), levels[i], p_c
                )
                ctxs[i] = c2
                rew[t, i] = r
                served_w[t, i] = info["served_weighted"]
                served_t[t, i] = info["served_tasks"]
                dropped_t[t, i] = info["dropped_tasks"]
                arrived_t[t, i] = info["arrived_tasks"]
                feas[t, i] = float(info["feasible"])
                rho_mean[t, i] = float(np.mean(info["rho"]))
                pc_used[t, i] = float(info["p_c"])
                gam_gt0[t, i] = float(info["frac_gamma_gt_0dB_active"])
                gam_db[t, i] = float(np.mean(info["gamma_active_db"]))
                acc_step[t, i] = float(info["accuracy_mean"])
                set_hist[int(sets[i])] += 1.0
                lv = levels[i]
                for l in range(N_RHO_LEVELS):
                    level_hist[l] += float(np.sum(lv == l))
        S = torch.as_tensor(np.stack(S_all).reshape(T * n, -1), dtype=torch.float32, device=self.device)
        SET = torch.as_tensor(np.stack(SET_all).reshape(T * n), dtype=torch.float32, device=self.device).long()
        LV = torch.as_tensor(np.stack(LV_all).reshape(T * n, -1), dtype=torch.float32, device=self.device).long()
        PC = torch.as_tensor(np.stack(PC_all).reshape(T * n, -1), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            old_lp = self.model.joint_log_prob(S, SET, LV, PC)
            vals = self.critic(S[:, :self.state_dim]).reshape(T, n).cpu().numpy()
        gamma = float(self.pcfg.get("gamma", 0.95))
        gae_lam = float(self.pcfg.get("gae_lambda", 0.95))
        adv = np.zeros_like(vals, dtype=np.float32)
        last = np.zeros(n, dtype=np.float32)
        for t in reversed(range(T)):
            nv = vals[t + 1] if t < T - 1 else np.zeros(n, dtype=np.float32)
            nonterm = 1.0 if t < T - 1 else 0.0
            delta = rew[t] + gamma * nv * nonterm - vals[t]
            last = delta + gamma * gae_lam * nonterm * last
            adv[t] = last
        ret = adv + vals
        if self.pcfg.get("center_by_slot", False):
            # Remove the shared finite-horizon trend with a leave-one-out baseline.
            if n < 2:
                raise ValueError("center_by_slot requires at least two episodes")
            adv = (adv - adv.mean(axis=1, keepdims=True)) * (n / (n-1))
        roll = {
            "S": S.cpu().numpy(),
            "set_idx": SET.cpu().numpy(),
            "levels": LV.cpu().numpy(),
            "pc_raw": PC.cpu().numpy(),
            "old_lp": old_lp.cpu().numpy(),
            "rew": rew,
            "ret": ret.reshape(-1).astype(np.float32),
            "adv": adv.reshape(-1).astype(np.float32),
        }
        roll["logp_old_ok"] = bool(np.all(np.isfinite(roll["old_lp"])))

        # ---- 任务级统计（来自 episode 终态 ctx）+ ZF 专属 ----
        ep_reward = rew.sum(axis=0).astype(np.float64)
        arr = np.array([c["arrived_tasks_total"] for c in ctxs], dtype=np.float64)
        comp = np.array([c["served_tasks_total"] for c in ctxs], dtype=np.float64)
        drop = np.array([c["dropped_tasks_total"] for c in ctxs], dtype=np.float64)
        wgt = np.array([c["weighted_completed"] for c in ctxs], dtype=np.float64)
        pending = np.array([c["queue_total"] for c in ctxs], dtype=np.float64)
        wd = np.zeros(n, dtype=np.float64)
        for i, c in enumerate(ctxs):
            au = np.asarray(c["arrived_user"], dtype=np.float64)
            du = np.asarray(c["dropped_user"], dtype=np.float64)
            wd[i] = float(np.max(np.where(au > 0, du / np.maximum(au, 1e-12), 0.0)))
        tot = float(level_hist.sum())
        set_ent = hist_entropy(set_hist)
        stats = {
            "mean_reward": float(ep_reward.mean()),
            "std_reward": float(ep_reward.std()),
            "mean_weighted_completed": float(wgt.mean()),
            "completion_rate": float(comp.sum() / max(arr.sum(), 1.0)),
            "weighted_completion_rate": float(wgt.sum() / max(arr.sum(), 1.0)),
            "drop_ratio": float(drop.sum() / max(arr.sum(), 1.0)),
            "drop_ratio_ep": float(np.mean(drop / np.maximum(arr, 1.0))),
            "worst_user_drop": float(wd.mean()),
            "worst_user_drop_max": float(wd.max()),
            "feasible_rate": float(feas.mean()),
            "mean_accuracy_completed": float(wgt.sum() / max(comp.sum(), 1.0)),
            "mean_rho": float(rho_mean.mean()),
            "mean_level": float((level_hist * np.arange(N_RHO_LEVELS)).sum() / max(tot, 1.0)),
            "level_fracs": [float(x) for x in (level_hist / max(tot, 1.0))],
            # ---- ZF 专属 ----
            "mean_pc_action": float(pc_used.mean()),
            "frac_gamma_gt_0dB_active": float(gam_gt0.mean()),
            "mean_gamma_active_db": float(gam_db.mean()),
            "mean_accuracy_step": float(acc_step.mean()),
            "set_entropy": set_ent,
            "set_coverage": int((set_hist > 0).sum()),
            "set_top1_frac": float(set_hist.max() / max(set_hist.sum(), 1.0)),
            "mean_completed_tasks": float(comp.mean()),
            "mean_arrived_tasks": float(arr.mean()),
            "mean_dropped_tasks": float(drop.mean()),
            "mean_pending_end": float(pending.mean()),
            "accuracy_source": self.env.accuracy_source,
        }
        return roll, stats

    # ------------------------------------------------------------- PPO update
    def update(
        self,
        roll,
        ent_coef_set: float | None = None,
        ent_coef_rho: float | None = None,
        ent_coef_pc: float | None = None,
    ) -> dict:
        pcfg = self.pcfg
        if ent_coef_set is None:
            ent_coef_set = float(pcfg.get("ent_coef_set", 3e-3))
        if ent_coef_rho is None:
            ent_coef_rho = float(pcfg.get("ent_coef_rho", pcfg.get("ent_coef", 0.0)))
        if ent_coef_pc is None:
            ent_coef_pc = float(pcfg.get("ent_coef_pc", 0.0))
        adv = roll["adv"].astype(np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        S = torch.as_tensor(roll["S"], dtype=torch.float32, device=self.device)
        SET = torch.as_tensor(roll["set_idx"], dtype=torch.float32, device=self.device).long()
        LV = torch.as_tensor(roll["levels"], dtype=torch.float32, device=self.device).long()
        PC = torch.as_tensor(roll["pc_raw"], dtype=torch.float32, device=self.device)
        OLD = torch.as_tensor(roll["old_lp"], dtype=torch.float32, device=self.device)
        RET = torch.as_tensor(roll["ret"], dtype=torch.float32, device=self.device)
        ADV = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        n = S.shape[0]
        bs = min(int(pcfg.get("batch", 256)), n)
        eps = float(pcfg.get("clip", 0.2))
        target_kl = float(pcfg.get("target_kl", 0.0) or 0.0)
        vloss_coef = float(pcfg.get("vloss_coef", 0.5))
        max_gn = float(pcfg.get("max_grad_norm", 0.5))
        agg = {
            "pi_loss": 0.0, "v_loss": 0.0, "kl": 0.0, "clipfrac": 0.0,
            "ent_set": 0.0, "ent_rho": 0.0, "ent_pc": 0.0, "grad_norm": 0.0,
            "nb": 0, "nan_skips": 0,
        }
        epochs_done = 0
        self.model.train()
        for _ep in range(int(pcfg.get("epochs", 4))):
            perm = torch.randperm(n, device=self.device)
            ep_kl = 0.0
            ep_nb = 0
            for i0 in range(0, n, bs):
                idx = perm[i0 : i0 + bs]
                lp_new = self.model.joint_log_prob(S[idx], SET[idx], LV[idx], PC[idx])
                log_ratio = lp_new - OLD[idx]
                ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
                a = ADV[idx]
                pi_loss = -torch.min(
                    ratio * a, torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * a
                ).mean()
                v = self.critic(S[idx, :self.state_dim])
                v_loss = torch.mean((v - RET[idx]) ** 2)
                ent_s, ent_r, ent_p = self.model.joint_entropy(S[idx], SET[idx])
                loss = (
                    pi_loss
                    + vloss_coef * v_loss
                    - ent_coef_set * ent_s
                    - ent_coef_rho * ent_r
                    - ent_coef_pc * ent_p
                )
                if not torch.isfinite(loss):
                    agg["nan_skips"] += 1
                    self.opt_pi.zero_grad(set_to_none=True)
                    self.opt_cr.zero_grad(set_to_none=True)
                    continue
                self.opt_pi.zero_grad(set_to_none=True)
                self.opt_cr.zero_grad(set_to_none=True)
                loss.backward()
                grads_ok = all(
                    torch.isfinite(p.grad).all().item()
                    for p in self.model.parameters()
                    if p.grad is not None
                ) and all(
                    torch.isfinite(p.grad).all().item()
                    for p in self.critic.parameters()
                    if p.grad is not None
                )
                if not grads_ok:
                    agg["nan_skips"] += 1
                    self.opt_pi.zero_grad(set_to_none=True)
                    self.opt_cr.zero_grad(set_to_none=True)
                    continue
                gn = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_gn).item())
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_gn)
                self.opt_pi.step()
                self.opt_cr.step()
                with torch.no_grad():
                    approx_kl = float((ratio - 1.0 - log_ratio).mean().item())
                    clipfrac = float(((ratio - 1.0).abs() > eps).float().mean().item())
                    ep_kl += approx_kl
                    ep_nb += 1
                agg["pi_loss"] += float(pi_loss.item())
                agg["v_loss"] += float(v_loss.item())
                agg["kl"] += approx_kl
                agg["clipfrac"] += clipfrac
                agg["ent_set"] += float(ent_s.item())
                agg["ent_rho"] += float(ent_r.item())
                agg["ent_pc"] += float(ent_p.item())
                agg["grad_norm"] += gn
                agg["nb"] += 1
            epochs_done += 1
            if target_kl > 0.0 and ep_nb > 0 and (ep_kl / ep_nb) > 1.5 * target_kl:
                break
        out = {
            k: (v / max(agg["nb"], 1) if k not in ("nb", "nan_skips") else v)
            for k, v in agg.items()
        }
        out["epochs_done"] = epochs_done
        return out

    # ------------------------------------------------------------- validation
    @torch.no_grad()
    def validate(self) -> dict:
        self.model.eval()
        rows = []
        level_counts = np.zeros(N_RHO_LEVELS, dtype=np.float64)
        set_counts = np.zeros(self.n_sets, dtype=np.float64)
        pc_means, gam_means, acc_means = [], [], []
        try:
            for idx in self.val_ids:
                ctx = self.venv.make_episode(int(idx))
                total = 0.0
                feas = 0
                n_steps = 0
                weighted = 0.0
                rho_m = []
                gam_m = []
                while True:
                    st = torch.as_tensor(observation(self.venv, ctx, self.pcfg)[None], dtype=torch.float32, device=self.device)
                    sets_t, levels_t, pc_t = self.model.sample(st, deterministic=True)
                    set_i = int(sets_t.cpu().numpy()[0])
                    levels = levels_t.cpu().numpy()[0].astype(np.int64)
                    p_c = pc_of_raw_np(float(pc_t.cpu().numpy()[0, 0]))
                    r, info, ctx, done = self.venv.step_ctx_zf(ctx, set_i, levels, p_c)
                    total += r
                    feas += int(bool(info["feasible"]))
                    n_steps += 1
                    weighted += float(info["served_weighted"])
                    rho_m.append(float(np.mean(info["rho"])))
                    pc_means.append(float(info["p_c"]))
                    gam_means.append(float(info["frac_gamma_gt_0dB_active"]))
                    acc_means.append(float(info["accuracy_mean"]))
                    for l in range(N_RHO_LEVELS):
                        level_counts[l] += float(np.sum(levels == l))
                    set_counts[set_i] += 1.0
                    if done:
                        break
                au = np.asarray(ctx["arrived_user"], dtype=np.float64)
                du = np.asarray(ctx["dropped_user"], dtype=np.float64)
                wd = float(np.max(np.where(au > 0, du / np.maximum(au, 1e-12), 0.0)))
                arr = float(ctx["arrived_tasks_total"])
                comp = float(ctx["served_tasks_total"])
                drop = float(ctx["dropped_tasks_total"])
                pend = float(ctx["queue_total"])
                rows.append({
                    "arrived": arr, "completed": comp, "dropped": drop, "pending": pend,
                    "weighted": weighted, "reward": float(total),
                    "feasible_rate": feas / max(n_steps, 1), "worst_user_drop": wd,
                    "mean_rho": float(np.mean(rho_m)) if rho_m else float("nan"),
                    "drop_ratio": drop / max(arr, 1.0),
                })
        finally:
            self.model.train()
        arr_s = sum(r["arrived"] for r in rows)
        comp_s = sum(r["completed"] for r in rows)
        drop_s = sum(r["dropped"] for r in rows)
        wgt_s = sum(r["weighted"] for r in rows)
        tot_lv = max(float(level_counts.sum()), 1.0)
        out = {
            "val_reward": float(np.mean([r["reward"] for r in rows])) if rows else float("nan"),
            "val_reward_std": float(np.std([r["reward"] for r in rows])) if rows else float("nan"),
            "val_weighted_completed": float(wgt_s / max(len(rows), 1)),
            "val_completion_rate": float(comp_s / max(arr_s, 1.0)),
            "val_weighted_completion_rate": float(wgt_s / max(arr_s, 1.0)),
            "val_drop_ratio": float(drop_s / max(arr_s, 1.0)),
            "val_worst_user_drop_ratio": float(np.mean([r["worst_user_drop"] for r in rows])) if rows else float("nan"),
            "val_feasible_rate": float(np.mean([r["feasible_rate"] for r in rows])) if rows else float("nan"),
            "val_mean_accuracy_completed": float(wgt_s / max(comp_s, 1.0)),
            "val_mean_rho": float(np.mean([r["mean_rho"] for r in rows])) if rows else float("nan"),
            "val_mean_level": float((level_counts * np.arange(N_RHO_LEVELS)).sum() / tot_lv),
            "val_level_fracs": [float(x) for x in (level_counts / tot_lv)],
            # ---- ZF 专属 ----
            "val_mean_pc": float(np.mean(pc_means)) if pc_means else float("nan"),
            "val_frac_gamma_gt_0dB_active": float(np.mean(gam_means)) if gam_means else float("nan"),
            "val_mean_accuracy_step": float(np.mean(acc_means)) if acc_means else float("nan"),
            "val_set_entropy": hist_entropy(set_counts),
            "val_set_coverage": int((set_counts > 0).sum()),
            "val_set_top1_frac": float(set_counts.max() / max(set_counts.sum(), 1.0)),
            "val_set_hist": [int(x) for x in set_counts],
            "val_mean_completed_tasks": float(comp_s / max(len(rows), 1)),
            "val_accuracy_source": self.venv.accuracy_source,
        }
        return out

    def _val_score(self, val: dict) -> float:
        metric = self.sel_metric
        if metric == "reward":
            return float(val["val_reward"])
        if metric == "constrained":
            excess = max(0.0, float(val["val_drop_ratio"]) - self.sel_target)
            return float(val["val_reward"]) - self.sel_penalty * excess
        if metric == "weighted_completion":
            return float(val["val_weighted_completion_rate"])
        if metric == "completion":
            return float(val["val_completion_rate"])
        raise ValueError(f"unknown select.metric: {metric}")

    def _select_best(self, val: dict) -> float:
        score = self._val_score(val)
        val["val_score"] = score
        if val["val_reward"] > self.best_val_reward + 1e-9 and np.isfinite(val["val_reward"]):
            self.best_val_reward = float(val["val_reward"])
            self.save("ckpt_best_reward.pt")
        if score > self.best_val + 1e-9 and np.isfinite(score):
            self.best_val = float(score)
            self.best_iter = int(self.iter)
            self.stale = 0
            self.save("ckpt_best.pt")
        else:
            self.stale += 1
        return score

    # ------------------------------------------------------------- train loop
    def train(self, iters: int):
        f = open(self._csv_path, "a", encoding="utf-8", newline="")
        writer = csv.writer(f)
        header = [
            "iter", "elapsed_s", "iter_s", "mean_reward", "std_reward",
            "mean_weighted_completed", "completion_rate", "weighted_completion_rate",
            "drop_ratio", "drop_ratio_ep", "worst_user_drop", "worst_user_drop_max",
            "feasible_rate", "mean_accuracy_completed", "mean_rho", "mean_level",
            "mean_pc_action", "frac_gamma_gt_0dB_active", "mean_gamma_active_db",
            "set_entropy", "set_coverage", "set_top1_frac",
        ] + [f"level_frac_{l}" for l in range(N_RHO_LEVELS)] + [
            "pi_loss", "v_loss", "kl", "clipfrac", "ent_set", "ent_rho", "ent_pc",
            "ent_coef_set", "ent_coef_rho", "ent_coef_pc",
            "lr_policy", "lr_critic", "epochs_done", "grad_norm", "nan_skips",
            "val_reward", "val_weighted_completion_rate", "val_completion_rate",
            "val_drop_ratio", "val_worst_user_drop_ratio", "val_feasible_rate",
            "val_mean_rho", "val_mean_pc", "val_frac_gamma_gt_0dB_active",
            "val_set_entropy", "val_set_coverage", "val_score", "best_val",
            "best_iter", "accuracy_source",
        ]
        if self._write_header:
            writer.writerow(header)
            f.flush()
            self._write_header = False
        t0 = time.time()
        patience = int(self.pcfg.get("early_stop_patience", 0) or 0)
        min_iters = int(self.pcfg.get("early_stop_min_iters", 0) or 0)
        val_every = int(self.pcfg.get("val_every", 10))
        save_every = int(self.pcfg.get("save_every", 10) or 0)
        print_every = int(self.pcfg.get("print_every", 5) or 5)
        self.early_stopped = False
        try:
            for k in range(int(iters)):
                self.iter += 1
                it_t0 = time.time()
                ent_s, ent_r, ent_p = self._ent_coefs(self.iter)
                self._apply_lr(self.iter)
                reload_info = self._maybe_reload_accuracy()
                roll, st = self.collect(int(self.pcfg.get("rollout", 40)))
                upd = self.update(roll, ent_coef_set=ent_s, ent_coef_rho=ent_r, ent_coef_pc=ent_p)
                do_val = (self.iter % val_every == 0) or (self.iter == 1)
                val = {}
                if do_val:
                    val = self.validate()
                    score = self._select_best(val)
                    val["val_score"] = score
                    self.last_val = dict(val)
                    self.last_val_iter = int(self.iter)
                    self.model.train()
                self.save("ckpt_latest.pt")
                if save_every > 0 and self.iter % save_every == 0:
                    self.save(f"ckpt_iter_{self.iter:04d}.pt")
                iter_s = time.time() - it_t0
                self.elapsed_total_s += float(iter_s)
                row = [
                    self.iter, round(time.time() - t0, 2), round(iter_s, 3),
                    round(st["mean_reward"], 5), round(st["std_reward"], 5),
                    round(st["mean_weighted_completed"], 4),
                    round(st["completion_rate"], 5), round(st["weighted_completion_rate"], 5),
                    round(st["drop_ratio"], 5), round(st["drop_ratio_ep"], 5),
                    round(st["worst_user_drop"], 5), round(st["worst_user_drop_max"], 5),
                    round(st["feasible_rate"], 5), round(st["mean_accuracy_completed"], 5),
                    round(st["mean_rho"], 5), round(st["mean_level"], 5),
                    round(st["mean_pc_action"], 5), round(st["frac_gamma_gt_0dB_active"], 5),
                    round(st["mean_gamma_active_db"], 4),
                    round(st["set_entropy"], 5), st["set_coverage"],
                    round(st["set_top1_frac"], 5),
                ] + [round(x, 5) for x in st["level_fracs"]] + [
                    round(upd["pi_loss"], 6), round(upd["v_loss"], 6), round(upd["kl"], 6),
                    round(upd["clipfrac"], 5), round(upd["ent_set"], 5),
                    round(upd["ent_rho"], 5), round(upd["ent_pc"], 5),
                    round(ent_s, 6), round(ent_r, 6), round(ent_p, 6),
                    float(self.opt_pi.param_groups[0]["lr"]), float(self.opt_cr.param_groups[0]["lr"]),
                    upd.get("epochs_done", ""), round(upd["grad_norm"], 5), upd["nan_skips"],
                    round(val.get("val_reward", float("nan")), 5) if val else "",
                    round(val.get("val_weighted_completion_rate", float("nan")), 5) if val else "",
                    round(val.get("val_completion_rate", float("nan")), 5) if val else "",
                    round(val.get("val_drop_ratio", float("nan")), 5) if val else "",
                    round(val.get("val_worst_user_drop_ratio", float("nan")), 5) if val else "",
                    round(val.get("val_feasible_rate", float("nan")), 5) if val else "",
                    round(val.get("val_mean_rho", float("nan")), 5) if val else "",
                    round(val.get("val_mean_pc", float("nan")), 5) if val else "",
                    round(val.get("val_frac_gamma_gt_0dB_active", float("nan")), 5) if val else "",
                    round(val.get("val_set_entropy", float("nan")), 5) if val else "",
                    val.get("val_set_coverage", "") if val else "",
                    round(val.get("val_score", float("nan")), 5) if val else "",
                    round(self.best_val, 5), self.best_iter, st["accuracy_source"],
                ]
                writer.writerow(row)
                f.flush()
                if (k % max(print_every, 1) == 0) or val:
                    extra = ""
                    if val:
                        extra = (
                            f" | val_r={val['val_reward']:.3f} "
                            f"val_wc={val['val_weighted_completion_rate']:.4f} "
                            f"val_drop={val['val_drop_ratio']:.4f} "
                            f"val_wd={val['val_worst_user_drop_ratio']:.4f} "
                            f"val_rho={val['val_mean_rho']:.3f} "
                            f"val_pc={val['val_mean_pc']:.3f} "
                            f"val_setH={val['val_set_entropy']:.2f} "
                            f"val_setCov={val['val_set_coverage']}"
                        )
                    if reload_info is not None:
                        extra += f" | ACC={reload_info.get('source')}"
                    print(
                        f"[iter {self.iter:4d} {iter_s:5.2f}s] "
                        f"r={st['mean_reward']:.3f} "
                        f"comp={st['completion_rate']:.3f} "
                        f"wc={st['weighted_completion_rate']:.3f} drop={st['drop_ratio']:.4f} "
                        f"wd={st['worst_user_drop']:.3f} feas={st['feasible_rate']:.3f} "
                        f"rho={st['mean_rho']:.3f} lvl={st['mean_level']:.2f} "
                        f"pc={st['mean_pc_action']:.3f} g>0={st['frac_gamma_gt_0dB_active']:.3f} "
                        f"setH={st['set_entropy']:.2f} setCov={st['set_coverage']} "
                        f"entS={upd['ent_set']:.2f} entR={upd['ent_rho']:.2f} "
                        f"kl={upd['kl']:.4f} nan={upd['nan_skips']}"
                        + extra,
                        flush=True,
                    )
                if patience > 0 and self.iter >= min_iters and self.stale >= patience:
                    self.early_stopped = True
                    print(f"[early-stop] iter={self.iter} best_iter={self.best_iter}", flush=True)
                    break
        finally:
            f.close()

    # ------------------------------------------------------------- checkpoints
    def _ckpt_state(self) -> dict:
        return {
            "iter": int(self.iter),
            "cfg": self.cfg,
            "spec": dict(self.spec.__dict__),
            "model": self.model.state_dict(),
            "critic": self.critic.state_dict(),
            "opt_pi": self.opt_pi.state_dict(),
            "opt_cr": self.opt_cr.state_dict(),
            "best_val": float(self.best_val),
            "best_val_reward": float(self.best_val_reward),
            "best_iter": int(self.best_iter),
            "stale": int(self.stale),
            "early_stopped": bool(self.early_stopped),
            "seed": int(self.seed),
            "trainer": "task_ppo_zf",
            "train_ep_counter": int(self.train_ep_counter),
            "rng": {
                "torch": torch.get_rng_state(),
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
            "dims": {
                "state_dim": self.state_dim,
                "K": self.K,
                "M": self.M,
                "n_active_sets": self.n_sets,
                "active_set_size": self.active_set_size,
                "n_rho_levels": N_RHO_LEVELS,
            },
            "accuracy_source": self.env.accuracy_source,
            "accuracy_meta": dict(self.env.accuracy_meta),
            "pc_prior": self.pc_prior_info,
            "initial_val": self.initial_val,
            "last_val": self.last_val,
            "last_val_iter": int(self.last_val_iter),
            "elapsed_total_s": float(self.elapsed_total_s),
        }

    def save(self, name: str = "ckpt_latest.pt") -> str:
        path = os.path.join(self.run_dir, name)
        atomic_torch_save(self._ckpt_state(), path)
        return path

    def load(self, path: str) -> int:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ck, dict) or "model" not in ck:
            raise ValueError(f"not a task_ppo_zf checkpoint: {path}")
        self.model.load_state_dict(ck["model"])
        self.critic.load_state_dict(ck["critic"])
        for opt, key in ((self.opt_pi, "opt_pi"), (self.opt_cr, "opt_cr")):
            if ck.get(key):
                try:
                    opt.load_state_dict(ck[key])
                except Exception as e:  # 架构/超参变更时保留新优化器
                    print(f"[task_ppo_zf] WARN: skip optimizer state {key}: {type(e).__name__}: {e}", flush=True)
        self.iter = int(ck.get("iter", 0))
        self.best_val = float(ck.get("best_val", -np.inf))
        self.best_val_reward = float(ck.get("best_val_reward", -np.inf))
        self.best_iter = int(ck.get("best_iter", 0))
        self.stale = int(ck.get("stale", 0))
        self.early_stopped = bool(ck.get("early_stopped", False))
        self.train_ep_counter = int(ck.get("train_ep_counter", 0))
        self.initial_val = ck.get("initial_val", None)
        self.last_val = ck.get("last_val", None)
        self.last_val_iter = int(ck.get("last_val_iter", -1))
        self.elapsed_total_s = float(ck.get("elapsed_total_s", 0.0))
        rng = ck.get("rng")
        if isinstance(rng, dict):
            try:
                torch.set_rng_state(rng["torch"].cpu())
                np.random.set_state(rng["numpy"])
                random.setstate(rng["python"])
            except Exception as e:
                print(f"[task_ppo_zf] WARN: skip rng restore: {type(e).__name__}: {e}", flush=True)
        return self.iter

    def load_latest(self, run_dir: str | None = None):
        """读 ckpt_latest.pt；损坏时回退最近 ckpt_iter_*.pt。返回 (iter, path)。"""
        d = run_dir or self.run_dir
        cands = []
        latest = os.path.join(d, "ckpt_latest.pt")
        if os.path.exists(latest):
            cands.append(latest)
        iters = glob.glob(os.path.join(d, "ckpt_iter_*.pt"))
        def _num(p):
            m = re.search(r"ckpt_iter_(\d+)\.pt$", os.path.basename(p))
            return int(m.group(1)) if m else -1
        cands += sorted(iters, key=_num, reverse=True)
        if not cands:
            raise FileNotFoundError(f"no checkpoint found in {d}")
        errors = []
        for p in cands:
            try:
                it = self.load(p)
                if p != latest:
                    print(f"[task_ppo_zf] WARN: ckpt_latest.pt unusable, fell back to {os.path.basename(p)}", flush=True)
                return it, p
            except Exception as e:
                errors.append(f"{os.path.basename(p)}: {type(e).__name__}: {e}")
        raise RuntimeError("all checkpoints failed to load: " + "; ".join(errors))


__all__ = [
    "pc_of_raw",
    "pc_of_raw_np",
    "pc_raw_of_target",
    "hist_entropy",
    "SetCategorical",
    "TaskZFHybridPolicy",
    "TaskZFTrainer",
]
