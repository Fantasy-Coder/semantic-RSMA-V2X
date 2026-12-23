# -*- coding: utf-8 -*-
"""hdrl.task_ppo —— 任务级离散档位分层 PPO（适配 TaskDynamicEnv）。

与既有 DynamicPPOTrainerV2 的区别：
  * 环境：TaskDynamicEnv（整任务语义队列、7 档离散 rho、真实语义精度表）。
  * 上层策略：**真正离散**的 per-user 7 档 categorical（TaskHybridPolicy.upper），
    训练按 categorical 采样 level index，评估 argmax；log_prob 用采样 level 的
    categorical 精确计算（非 Gaussian+rounding）。
  * 下层策略：GaussianPolicy(state_dim+K → 1+3K)，输入 [state(77), rho_values(8)]，
    经 lower_transform 解码为 p_c / beta / alpha_mix / mix；可从纯奖励静态策略
    runs/ordinary_static/ckpt_best.pt 热启动（只迁移 lower 全网络与 upper 的
    state trunk；不迁移任何 SCA 标签/解；upper 分类头零初始化=均匀先验）。
  * 统计/日志/验证/选模均为任务级指标（completed / weighted completion /
    drop / worst-user drop / reward / feasible）。
  * checkpoint 写入：同目录唯一临时文件 → flush/fsync → os.replace 原子替换；
    --resume 读取 ckpt_latest.pt，损坏时回退最近 ckpt_iter_*.pt。
  * 精度表：每 iter 用 load_accuracy_table 的非强制加载探测新表（cached by
    path+mtime+size）；一旦新表出现，训练/验证 env 自动切换到新表并记日志。

新增文件，不修改既有 hdrl 文件。
"""

from __future__ import annotations

import csv
import glob
import os
import random
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .agents import CentralCritic, GaussianPolicy
from .env import PC_CENTER, PC_MAX, PC_SCALE, lower_transform
from .semantic_accuracy import RHO_LEVELS, load_accuracy_table
from .task_env import N_RHO_LEVELS, TaskDynamicConfig, TaskDynamicEnv

_DRL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# 原子写 / 读
# ---------------------------------------------------------------------------
def atomic_torch_save(obj, path: str, retries: int = 5) -> None:
    """同目录临时文件 + fsync + os.replace 原子替换（Windows 权限瞬时占用重试）。"""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = os.path.join(
        directory,
        f".{os.path.basename(path)}.tmp.{os.getpid()}.{time.time_ns()}",
    )
    try:
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        last_err = None
        for attempt in range(max(1, int(retries))):
            try:
                os.replace(tmp, path)
                last_err = None
                break
            except PermissionError as e:  # 杀毒/索引器瞬时占用
                last_err = e
                time.sleep(0.05 * (attempt + 1))
        if last_err is not None:
            raise last_err
    finally:
        # 仅清理本次调用产生的临时文件；正常 replace 后 tmp 已不存在
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def atomic_write_text(text: str, path: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = os.path.join(
        directory,
        f".{os.path.basename(path)}.tmp.{os.getpid()}.{time.time_ns()}",
    )
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# 策略：离散 categorical 上层 + 高斯下层
# ---------------------------------------------------------------------------
class CategoricalUpper(nn.Module):
    """state(77) → K×7 logits（每用户一个 7 档分类）。"""

    def __init__(self, state_dim: int, K: int, n_levels: int, hidden: int = 128):
        super().__init__()
        self.K = int(K)
        self.n_levels = int(n_levels)
        self.trunk = nn.Sequential(
            nn.Linear(int(state_dim), int(hidden)),
            nn.ReLU(),
            nn.Linear(int(hidden), int(hidden)),
            nn.ReLU(),
        )
        self.head = nn.Linear(int(hidden), self.K * self.n_levels)
        # 零初始化 → 初始均匀分类先验（最大熵），不偏向任何 rho 档位
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        logits = self.head(self.trunk(x))
        return logits.reshape(x.shape[0], self.K, self.n_levels)


class TaskHybridPolicy(nn.Module):
    """任务级分层策略：上层 per-user 7 档 categorical；下层 Gaussian。

    输入 state 布局与 TaskDynamicEnv.state_dim 一致（v1 obs_mode: 77 维）。
    下层输入 = [state, rho_values]（rho_values 为采样 level 对应的实际 rho，
    与 env.lower_obs(ctx, snapped_rho) 的拼接口径一致）。
    """

    def __init__(
        self,
        state_dim: int,
        K: int,
        n_levels: int = N_RHO_LEVELS,
        hidden: int = 128,
        log_std_init: float = -0.7,
        lower_dim: int | None = None,
        rho_levels=RHO_LEVELS,
        lower_log_std_init: float | None = None,
        lower_log_std_blocks: dict | None = None,
        upper_temperature: float = 1.0,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.K = int(K)
        self.n_levels = int(n_levels)
        if len(rho_levels) != self.n_levels:
            raise ValueError("rho_levels length must equal n_levels")
        self.lower_dim = int(lower_dim) if lower_dim is not None else 1 + 3 * self.K
        self.register_buffer(
            "rho_table",
            torch.tensor([float(x) for x in rho_levels], dtype=torch.float32),
        )
        self.upper = CategoricalUpper(self.state_dim, self.K, self.n_levels, hidden)
        self.lower = GaussianPolicy(
            self.state_dim + self.K, self.lower_dim, hidden, log_std_init
        )
        # 训练探索温度（仅影响训练采样/log_prob/熵；eval 的 argmax 与温度无关）。
        # τ>1 → logits/τ，软化已饱和的 categorical、允许上层探索更高 rho 档位。
        self.upper_temperature = float(upper_temperature)
        if self.upper_temperature <= 0.0:
            raise ValueError("upper_temperature must be > 0")
        # 可选：lower 探索噪声初始化（工程先验；与 upper 解耦）。默认沿用 log_std_init。
        if lower_log_std_init is not None:
            with torch.no_grad():
                self.lower.log_std.fill_(float(lower_log_std_init))
        if lower_log_std_blocks:
            with torch.no_grad():
                ls = self.lower.log_std
                for key, span in (
                    ("pc", (0, 1)),
                    ("beta", (1, 1 + self.K)),
                    ("alpha", (1 + self.K, 1 + 2 * self.K)),
                    ("mix", (1 + 2 * self.K, 1 + 3 * self.K)),
                ):
                    if key in lower_log_std_blocks and lower_log_std_blocks[key] is not None:
                        ls[span[0] : span[1]] = float(lower_log_std_blocks[key])

    # ---- 上层 ----
    def upper_logits(self, state):
        return self.upper(state) / self.upper_temperature

    def upper_log_prob(self, state, levels):
        """levels: LongTensor[B,K]，返回 Σ_k log π(level_k | state)。"""
        logits = self.upper_logits(state)
        lp = -F.cross_entropy(
            logits.reshape(-1, self.n_levels),
            levels.reshape(-1).long(),
            reduction="none",
        ).reshape(-1, self.K)
        return lp.sum(dim=-1)

    def upper_entropy(self, state):
        """每样本 Σ_k H(Categorical(logits_k))，返回 [B]（可对 logits 求导）。"""
        logits = self.upper_logits(state)
        dist = torch.distributions.Categorical(
            logits=logits.reshape(-1, self.n_levels)
        )
        return dist.entropy().reshape(-1, self.K).sum(dim=-1)

    # ---- 下层 ----
    def lower_inputs(self, state, rho_values):
        return torch.cat([state, rho_values], dim=-1)

    def lower_mean_std(self, state, rho_values):
        return self.lower.forward(self.lower_inputs(state, rho_values))

    def lower_log_prob(self, state, rho_values, u_raw):
        return self.lower.log_prob_raw(self.lower_inputs(state, rho_values), u_raw)

    # ---- 联合 ----
    def sample(self, state, deterministic: bool = False):
        """顺序采样：上层 categorical → rho 值 → 下层 Gaussian。

        返回 (levels Long[B,K], rho_values [B,K], u_raw [B,lower_dim])。
        deterministic=True: level=argmax(logits), u_raw=mu_lower。
        """
        logits = self.upper_logits(state)
        flat = logits.reshape(-1, self.n_levels)
        if deterministic:
            levels = flat.argmax(dim=-1)
        else:
            levels = torch.distributions.Categorical(logits=flat).sample()
        levels = levels.reshape(-1, self.K)
        rho_values = self.rho_table.to(device=state.device, dtype=state.dtype)[levels]
        s_low = torch.cat([state, rho_values], dim=-1)
        mu, sd = self.lower.forward(s_low)
        if deterministic:
            u_raw = mu
        else:
            u_raw = mu + sd * torch.randn_like(mu)
        return levels, rho_values, u_raw

    def joint_log_prob(self, state, levels, u_raw):
        """log π(levels, u_raw | state) = Σ_k log Cat_k(level_k) + log N(u; μ_l, σ_l)。

        下层输入用**采样 level 对应的 rho 值**（rho_table[levels]），因此 log_prob
        与 rollout 时实际执行层面一致。
        """
        levels_long = levels.long()
        lp_u = self.upper_log_prob(state, levels_long)
        rho_values = self.rho_table.to(device=state.device, dtype=state.dtype)[
            levels_long
        ]
        lp_l = self.lower_log_prob(state, rho_values, u_raw)
        return lp_u + lp_l

    def joint_entropy(self, state):
        """返回 (upper_entropy_scalar_mean, lower_entropy_scalar)。"""
        ent_u = self.upper_entropy(state).mean()
        ent_l = self.lower.entropy()
        return ent_u, ent_l


# ---------------------------------------------------------------------------
# 训练器
# ---------------------------------------------------------------------------
class TaskPPOTrainer:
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
        self.dyn = TaskDynamicConfig(**dyn_kwargs)
        self.val_dyn = TaskDynamicConfig(**dyn_kwargs)
        self.obs_mode = str(self.tcfg.get("obs_mode", "v1"))
        if self.obs_mode != "v1":
            raise ValueError(
                "TaskPPOTrainer currently supports obs_mode='v1' only "
                f"(state_dim=77 for K=8); got {self.obs_mode!r}"
            )
        common = dict(speed_kmh=float(self.tcfg.get("speed_kmh", 50.0)), obs_mode=self.obs_mode)
        self.env = TaskDynamicEnv(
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
        self.venv = TaskDynamicEnv(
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
        self.lower_dim = int(self.env.lower_dim)
        self.lower_in_dim = int(self.env.lower_in_dim)
        if self.env.K != spec.K or self.env.M != spec.M:
            raise RuntimeError("env K/M mismatch with spec")
        self.val_ids = list(range(int(self.pcfg.get("val_episodes", 24))))

        self.model = TaskHybridPolicy(
            self.state_dim,
            self.K,
            N_RHO_LEVELS,
            hidden=int(self.pcfg.get("hidden", 128)),
            log_std_init=float(self.pcfg.get("log_std_init", -0.7)),
            lower_dim=self.lower_dim,
            lower_log_std_init=self.pcfg.get("lower_log_std_init", None),
            lower_log_std_blocks=self.pcfg.get("lower_log_std_blocks", None),
            upper_temperature=float(self.pcfg.get("upper_temperature", 1.0) or 1.0),
        ).to(device)
        self.critic = CentralCritic(self.state_dim, hidden=int(self.pcfg.get("hidden", 128))).to(device)

        # ---- 可选：通用工程先验初始化 lower 均值（非 SCA / 非启发式标签）----
        # train.init_lower_prior: {p_c: 0.8, mix: 0.0, beta_logit: 0.0, alpha_logit: 0.0}
        # 令 lower.mu 权重=0、bias=对应 raw 动作 → 初始确定性动作恰为
        # (p_c=0.8, beta/alpha uniform, mix≈0)，之后照常由任务奖励学习状态依赖。
        self.lower_prior_info = None
        prior = self.tcfg.get("init_lower_prior")
        if prior:
            if not isinstance(prior, dict):
                raise ValueError("train.init_lower_prior must be a mapping or null")
            p_c_t = float(np.clip(float(prior.get("p_c", 0.8)), 0.0, PC_MAX))
            mix_t = float(prior.get("mix", 0.0))
            beta_l = float(prior.get("beta_logit", 0.0))
            alpha_l = float(prior.get("alpha_logit", 0.0))
            pc_raw = (p_c_t - PC_CENTER) / PC_SCALE
            if mix_t <= 0.0:
                mix_raw = -8.0
            elif mix_t >= 1.0:
                mix_raw = 8.0
            else:
                mix_raw = float(np.log(mix_t / (1.0 - mix_t)))
            bias = np.array(
                [pc_raw] + [beta_l] * self.K + [alpha_l] * self.K + [mix_raw] * self.K,
                dtype=np.float32,
            )
            if bias.size != self.lower_dim:
                raise ValueError("lower prior size mismatch")
            with torch.no_grad():
                self.model.lower.mu.weight.zero_()
                self.model.lower.mu.bias.copy_(torch.as_tensor(bias, dtype=torch.float32))
            self.lower_prior_info = {
                "p_c": p_c_t, "mix": mix_t, "beta_logit": beta_l, "alpha_logit": alpha_l,
                "pc_raw": pc_raw, "mix_raw": mix_raw,
                "decoded_p_c": float(PC_CENTER + PC_SCALE * pc_raw),
                "decoded_mix": float(1.0 / (1.0 + np.exp(-mix_raw))),
            }

        # ---- 可选 warm start（只从纯奖励静态策略）----
        self.warmstart_info = None
        init_from = self.tcfg.get("init_from_static")
        if init_from:
            path = init_from if os.path.isabs(str(init_from)) else os.path.join(_DRL_ROOT, str(init_from))
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"train.init_from_static not found: {path}. "
                    "Use --scratch or --set train.init_from_static=null to train from scratch."
                )
            parts = self.tcfg.get("warmstart", "lower+upper_trunk")
            if isinstance(parts, str):
                parts = [p.strip() for p in parts.split("+") if p.strip()]
            self.warmstart_info = self.warmstart(path, list(parts))

        # ---- 可选：从本任务纯奖励 DRL checkpoint 迁移 upper（如高负载旧 run 的 rho 分类头）----
        # 只拷贝 state_dict 中 "upper.*" 且形状一致的键；lower/critic 不迁移（保持先验初始化）。
        self.upper_init_info = None
        init_upper = self.tcfg.get("init_upper_from")
        if init_upper:
            upath = init_upper if os.path.isabs(str(init_upper)) else os.path.join(_DRL_ROOT, str(init_upper))
            if not os.path.isfile(upath):
                raise FileNotFoundError(f"train.init_upper_from not found: {upath}")
            ck_u = torch.load(upath, map_location="cpu", weights_only=False)
            sd_u = ck_u.get("model", ck_u) if isinstance(ck_u, dict) else ck_u
            new_sd = self.model.state_dict()
            copied_u = []
            for key in list(new_sd.keys()):
                if key.startswith("upper.") and key in sd_u and tuple(sd_u[key].shape) == tuple(new_sd[key].shape):
                    new_sd[key] = sd_u[key].detach().cpu().float().clone()
                    copied_u.append(key)
            if not copied_u:
                raise RuntimeError(f"no upper.* keys copied from {upath}")
            self.model.load_state_dict(new_sd)
            self.upper_init_info = {
                "path": upath, "copied": copied_u,
                "old_iter": (ck_u.get("iter", None) if isinstance(ck_u, dict) else None),
            }

        # ---- 可选：从任意纯奖励 DRL checkpoint 迁移整模型权重（全新 run、全新优化器/iter/best）----
        # 用途：新精度表落地后把 old-table 策略作为“权重初始化”在新表下从头计 iter 训练；
        # 该 run 的所有 rollout/val/选模均在当前精度表下完成（不是中途换表），但需在报告中注明初始化来源。
        self.model_init_info = None
        init_model = self.tcfg.get("init_model_from")
        if init_model:
            mpath = init_model if os.path.isabs(str(init_model)) else os.path.join(_DRL_ROOT, str(init_model))
            if not os.path.isfile(mpath):
                raise FileNotFoundError(f"train.init_model_from not found: {mpath}")
            ck_m = torch.load(mpath, map_location="cpu", weights_only=False)
            sd_m = ck_m.get("model", ck_m) if isinstance(ck_m, dict) else ck_m
            new_sd = self.model.state_dict()
            copied_m, skipped_m = [], []
            for key in list(new_sd.keys()):
                if key in sd_m and tuple(sd_m[key].shape) == tuple(new_sd[key].shape):
                    new_sd[key] = sd_m[key].detach().cpu().float().clone()
                    copied_m.append(key)
                else:
                    skipped_m.append(key)
            if not copied_m:
                raise RuntimeError(f"no model keys copied from {mpath}")
            self.model.load_state_dict(new_sd)
            self.model_init_info = {
                "path": mpath, "copied_keys": len(copied_m), "skipped_keys": skipped_m,
                "old_iter": (ck_m.get("iter", None) if isinstance(ck_m, dict) else None),
                "old_accuracy_source": (ck_m.get("accuracy_source", None) if isinstance(ck_m, dict) else None),
            }

        # 可选：直接平移 lower 均值输出的 pre-clip raw p_c（bias[0] += shift）。
        # 仅作为“把 p_c 从 .95 饱和区移开”的变体初始化；后续训练照常由奖励/正则塑形。
        # 例：shift=-0.8 → raw p_c 从 ~3.59 移到 ~2.79 → p_c≈0.898（非 SCA/非启发式标签）。
        self.pc_shift_info = None
        pc_shift = float(self.tcfg.get("lower_pc_raw_shift", 0.0) or 0.0)
        if pc_shift != 0.0:
            with torch.no_grad():
                before = float(self.model.lower.mu.bias[0].item())
                self.model.lower.mu.bias[0] += pc_shift
                after = float(self.model.lower.mu.bias[0].item())
            self.pc_shift_info = {
                "lower_pc_raw_shift": pc_shift, "bias_pc_before": before, "bias_pc_after": after,
            }

        self.opt_pi = torch.optim.Adam(
            self.model.parameters(), lr=float(self.pcfg.get("lr_policy", 3e-4))
        )
        self.opt_cr = torch.optim.Adam(
            self.critic.parameters(), lr=float(self.pcfg.get("lr_critic", 1e-3))
        )

        # ---- 选模 ----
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

    # ------------------------------------------------------------- warm start
    def warmstart(self, path: str, parts: list[str]) -> dict:
        """从纯奖励静态 actor (state_dim=29=K*3+5, lower_in=37) 迁移到 task policy。

        * lower: 全量迁移。trunk.0 的输入列按语义映射：
            old [user_k(3) | glob(5) | rho(K)] → new [user_k(9) | glob(5) | rho(K)]
          其中 user_k 的通道特征 3 列 → new 每用户前 3 列；队列 6 列零初始化；
          glob → new global 5 列；rho → new rho K 列。其余层同形直接拷贝。
        * upper_trunk: 仅迁移 upper.trunk（state 列同样映射）；新的 K×7 分类头
          保持零初始化（均匀先验，不把旧 Gaussian rho 均值当标签）。
        * critic 不迁移（输入含队列特征，旧 critic 无意义）。
        """
        ck = torch.load(path, map_location="cpu", weights_only=False)
        old = ck.get("model", ck)
        K = self.K
        old_ud, new_ud = 3, int(self.env.user_dim)
        new = self.model.state_dict()
        copied, skipped = [], []

        def _map_state_cols(Wold: np.ndarray, out_dim: int) -> np.ndarray:
            Wo = np.asarray(Wold, dtype=np.float32)
            if Wo.shape[1] != K * old_ud + 5:
                raise ValueError(
                    f"static ckpt first-layer in_dim {Wo.shape[1]} != expected {K * old_ud + 5}"
                )
            Wn = np.zeros((out_dim, K * new_ud + 5), dtype=np.float32)
            for k in range(K):
                Wn[:, k * new_ud : k * new_ud + old_ud] = Wo[:, k * old_ud : (k + 1) * old_ud]
            Wn[:, K * new_ud : K * new_ud + 5] = Wo[:, K * old_ud : K * old_ud + 5]
            return Wn

        def _try_copy(key: str):
            if key in old and key in new and tuple(old[key].shape) == tuple(new[key].shape):
                new[key] = old[key].detach().cpu().clone()
                copied.append(key)
                return True
            skipped.append(key)
            return False

        if "lower" in parts:
            key = "lower.trunk.0.weight"
            Wold = old[key].detach().cpu().numpy()
            Wo_shape = Wold.shape
            exp_in = K * old_ud + 5 + K
            if Wold.shape[0] != new[key].shape[0] or Wold.shape[1] != exp_in:
                skipped.append(key)
            else:
                state_part = _map_state_cols(Wold[:, : K * old_ud + 5], Wold.shape[0])
                rho_part = Wold[:, K * old_ud + 5 :]
                # 新布局：state(K*new_ud+5) 后接 rho(K)
                new[key] = torch.from_numpy(
                    np.concatenate([state_part, rho_part], axis=1).astype(np.float32)
                )
                copied.append(key)
            for sub in (
                "lower.trunk.0.bias",
                "lower.trunk.2.weight",
                "lower.trunk.2.bias",
                "lower.mu.weight",
                "lower.mu.bias",
                "lower.log_std",
            ):
                _try_copy(sub)

        if "upper_trunk" in parts or "upper" in parts:
            key = "upper.trunk.0.weight"
            if key in old:
                Wold = old[key].detach().cpu().numpy()
                if Wold.shape[0] != new[key].shape[0]:
                    skipped.append(key)
                else:
                    new[key] = torch.from_numpy(_map_state_cols(Wold, Wold.shape[0]))
                    copied.append(key)
            else:
                skipped.append(key)
            for sub in ("upper.trunk.0.bias", "upper.trunk.2.weight", "upper.trunk.2.bias"):
                _try_copy(sub)
            # 分类头保持自身初始化（零=均匀），不从旧 Gaussian 头迁移

        self.model.load_state_dict(new)
        info = {
            "path": path,
            "parts": list(parts),
            "copied": copied,
            "skipped": skipped,
            "old_iter": ck.get("iter", None) if isinstance(ck, dict) else None,
            "old_user_dim": old_ud,
            "new_user_dim": new_ud,
        }
        return info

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
        ent_u = self._anneal(
            float(p.get("ent_coef_upper", p.get("ent_coef", 0.0))),
            p.get("ent_coef_upper_final", p.get("ent_coef_final", None)),
            it,
            n,
            start,
        )
        ent_l = self._anneal(
            float(p.get("ent_coef_lower", p.get("ent_coef", 0.0))),
            p.get("ent_coef_lower_final", p.get("ent_coef_final", None)),
            it,
            n,
            start,
        )
        return ent_u, ent_l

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
        # 相位起点：支持续训时“重置/延长余弦”而不改 ckpt。fresh 默认 start=0。
        # 例：--resume 后在 iter400 续训 → --set ppo.lr_schedule_start_iter=400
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

    def _expiring_tasks(self, ctx: dict) -> int:
        """当前队列中将在下一时隙开始时超时的任务数（处于最后一个可服务时隙）。"""
        D = int(self.env.dyn.deadline_slots)
        now = int(ctx.get("t", 0))
        tot = 0
        for dq in ctx["queues"]:
            for arr_t, cnt in dq:
                rem = D - (now - int(arr_t))
                if rem <= 1:
                    tot += int(cnt)
        return tot

    # ------------------------------------------------------------- sampling
    @torch.no_grad()
    def collect(self, n: int):
        ctxs = []
        for _ in range(int(n)):
            idx = int(self.train_ep_counter)
            self.train_ep_counter += 1
            ctxs.append(self.env.make_episode(idx))
        T = int(self.env.dyn.T)
        K = self.K
        S_all, LV_all, U_all = [], [], []
        rew = np.zeros((T, n), dtype=np.float32)
        rew_env = np.zeros((T, n), dtype=np.float32)
        served_w = np.zeros((T, n))
        served_t = np.zeros((T, n))
        dropped_t = np.zeros((T, n))
        arrived_t = np.zeros((T, n))
        feas = np.zeros((T, n))
        pcf = np.zeros((T, n))
        rho_mean = np.zeros((T, n))
        level_hist = np.zeros(N_RHO_LEVELS, dtype=np.float64)
        # 可选训练期奖励塑形（仅作用于 GAE 目标；验证/评估仍用 env 原始 reward）。
        # 默认全 0 = 纯 env reward。需在结果中明示所用塑形系数。
        shape_cfg = self.tcfg.get("reward_shaping") or {}
        sh_drop = float(shape_cfg.get("extra_drop_penalty", 0.0))
        sh_backlog = float(shape_cfg.get("extra_backlog_penalty", 0.0))
        sh_expire = float(shape_cfg.get("extra_expiring_penalty", 0.0))
        sh_maxq = float(shape_cfg.get("extra_max_backlog_penalty", 0.0))
        # extra_served_weight: 训练期额外奖励 w_extra * served_weighted/N_arr（提升 accuracy 权重）
        sh_served = float(shape_cfg.get("extra_served_weight", 0.0))
        # p_c 正则（训练期软塑形，默认关闭）：train_r -= w * dev^2，
        # dev = p_c - target（hinge_only=True 时仅 p_c>target 计）；eval/val 仍为原 env reward。
        sh_pc_w = float(shape_cfg.get("pc_reg_weight", 0.0))
        sh_pc_target = float(shape_cfg.get("pc_reg_target", 0.85))
        sh_pc_hinge = bool(shape_cfg.get("pc_reg_hinge_only", True))
        # 针对 p_c 在 .95 上界饱和（clip 后对 raw 无梯度）的补充：先对 **pre-clip raw p_c**
        # 加同型正则（raw 单位；p_c=.85 ↔ raw=2.6 因 p_c=0.2+0.25*raw, cap .95 ↔ raw 3.0）。
        sh_raw_pc_w = float(shape_cfg.get("raw_pc_reg_weight", 0.0))
        sh_raw_pc_target = float(shape_cfg.get("raw_pc_reg_target", 2.6))
        sh_raw_pc_hinge = bool(shape_cfg.get("raw_pc_reg_hinge_only", True))
        shaping_on = any(abs(x) > 0.0 for x in (sh_drop, sh_backlog, sh_expire, sh_maxq, sh_served, sh_pc_w, sh_raw_pc_w))
        norm_r = float(self.env.reward_norm_tasks)
        for t in range(T):
            states = np.stack([c["state"] for c in ctxs]).astype(np.float32)
            st = torch.as_tensor(states, dtype=torch.float32, device=self.device)
            levels_t, rho_t, u_t = self.model.sample(st, deterministic=False)
            levels = levels_t.cpu().numpy().astype(np.int64)
            u_raw = u_t.cpu().numpy().astype(np.float64)
            S_all.append(states)
            LV_all.append(levels.astype(np.float32))
            U_all.append(u_raw.astype(np.float32))
            for i, c in enumerate(ctxs):
                p_c, beta, alpha, mix, _ = lower_transform(
                    u_raw[i], K, self.M, 0.0
                )
                r, info, c2, done = self.env.step_ctx_levels(
                    c, levels[i], p_c, beta, alpha, mix
                )
                ctxs[i] = c2
                rew_env[t, i] = r
                train_r = float(r)
                if shaping_on:
                    if sh_served != 0.0:
                        train_r += sh_served * float(info["served_weighted"]) / norm_r
                    if sh_drop != 0.0:
                        train_r -= sh_drop * float(info["dropped_tasks"]) / norm_r
                    if sh_backlog != 0.0:
                        train_r -= sh_backlog * float(info["queue_total_tasks"]) / norm_r
                    if sh_expire != 0.0 and not done:
                        train_r -= sh_expire * float(self._expiring_tasks(c2)) / norm_r
                    if sh_maxq != 0.0:
                        train_r -= sh_maxq * float(np.max(info["queue_vec_tasks"])) / norm_r
                    if sh_pc_w != 0.0:
                        pc_val = float(info.get("p_c_action", info.get("pcf_actual", 0.0)))
                        dev = pc_val - sh_pc_target
                        if sh_pc_hinge and dev < 0.0:
                            dev = 0.0
                        train_r -= sh_pc_w * dev * dev
                    if sh_raw_pc_w != 0.0:
                        dev_raw = float(u_raw[i][0]) - sh_raw_pc_target
                        if sh_raw_pc_hinge and dev_raw < 0.0:
                            dev_raw = 0.0
                        train_r -= sh_raw_pc_w * dev_raw * dev_raw
                rew[t, i] = train_r
                served_w[t, i] = info["served_weighted"]
                served_t[t, i] = info["served_tasks"]
                dropped_t[t, i] = info["dropped_tasks"]
                arrived_t[t, i] = info["arrived_tasks"]
                feas[t, i] = float(info["feasible"])
                pcf[t, i] = info["pcf_actual"]
                rho_mean[t, i] = float(np.mean(info["rho"]))
                lv = levels[i]
                for l in range(N_RHO_LEVELS):
                    level_hist[l] += float(np.sum(lv == l))
        S = torch.as_tensor(np.stack(S_all).reshape(T * n, -1), dtype=torch.float32, device=self.device)
        LV = torch.as_tensor(np.stack(LV_all).reshape(T * n, -1), dtype=torch.float32, device=self.device).long()
        U = torch.as_tensor(np.stack(U_all).reshape(T * n, -1), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            old_lp = self.model.joint_log_prob(S, LV, U)
            vals = self.critic(S).reshape(T, n).cpu().numpy()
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
        roll = {
            "S": S.cpu().numpy(),
            "levels": LV.cpu().numpy(),
            "u_raw": U.cpu().numpy(),
            "old_lp": old_lp.cpu().numpy(),
            "rew": rew,
            "ret": ret.reshape(-1).astype(np.float32),
            "adv": adv.reshape(-1).astype(np.float32),
        }
        roll["logp_old_ok"] = bool(np.all(np.isfinite(roll["old_lp"])))

        # ---- 任务级统计（来自 episode 终态 ctx）----
        ep_reward = rew_env.sum(axis=0).astype(np.float64)
        ep_train_reward = rew.sum(axis=0).astype(np.float64)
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
        stats = {
            "mean_reward": float(ep_reward.mean()),
            "std_reward": float(ep_reward.std()),
            "mean_train_reward": float(ep_train_reward.mean()),
            "shaping_on": bool(shaping_on),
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
            "mean_pcf": float(pcf.mean()),
            "mean_completed_tasks": float(comp.mean()),
            "mean_arrived_tasks": float(arr.mean()),
            "mean_dropped_tasks": float(drop.mean()),
            "mean_pending_end": float(pending.mean()),
            "accuracy_source": self.env.accuracy_source,
        }
        return roll, stats

    # ------------------------------------------------------------- PPO update
    def update(self, roll, ent_coef_upper: float | None = None, ent_coef_lower: float | None = None) -> dict:
        pcfg = self.pcfg
        if ent_coef_upper is None:
            ent_coef_upper = float(pcfg.get("ent_coef_upper", pcfg.get("ent_coef", 0.0)))
        if ent_coef_lower is None:
            ent_coef_lower = float(pcfg.get("ent_coef_lower", pcfg.get("ent_coef", 0.0)))
        adv = roll["adv"].astype(np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        S = torch.as_tensor(roll["S"], dtype=torch.float32, device=self.device)
        LV = torch.as_tensor(roll["levels"], dtype=torch.float32, device=self.device).long()
        U = torch.as_tensor(roll["u_raw"], dtype=torch.float32, device=self.device)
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
            "ent_upper": 0.0, "ent_lower": 0.0, "grad_norm": 0.0,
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
                lp_new = self.model.joint_log_prob(S[idx], LV[idx], U[idx])
                log_ratio = lp_new - OLD[idx]
                ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
                a = ADV[idx]
                pi_loss = -torch.min(
                    ratio * a, torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * a
                ).mean()
                v = self.critic(S[idx])
                v_loss = torch.mean((v - RET[idx]) ** 2)
                ent_u, ent_l = self.model.joint_entropy(S[idx])
                loss = (
                    pi_loss
                    + vloss_coef * v_loss
                    - ent_coef_upper * ent_u
                    - ent_coef_lower * ent_l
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
                agg["ent_upper"] += float(ent_u.item())
                agg["ent_lower"] += float(ent_l.item())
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
        K = self.K
        rows = []
        level_counts = np.zeros(N_RHO_LEVELS, dtype=np.float64)
        rho_means, pcf_means = [], []
        try:
            for idx in self.val_ids:
                ctx = self.venv.make_episode(int(idx))
                total = 0.0
                feas = 0
                n_steps = 0
                weighted = 0.0
                rho_m = []
                while True:
                    st = torch.as_tensor(ctx["state"][None], dtype=torch.float32, device=self.device)
                    levels_t, rho_t, u_t = self.model.sample(st, deterministic=True)
                    levels = levels_t.cpu().numpy()[0].astype(np.int64)
                    u_raw = u_t.cpu().numpy()[0].astype(np.float64)
                    p_c, beta, alpha, mix, _ = lower_transform(u_raw, K, self.M, 0.0)
                    r, info, ctx, done = self.venv.step_ctx_levels(
                        ctx, levels, p_c, beta, alpha, mix
                    )
                    total += r
                    feas += int(bool(info["feasible"]))
                    n_steps += 1
                    weighted += float(info["served_weighted"])
                    rho_m.append(float(np.mean(info["rho"])))
                    pcf_means.append(float(info["pcf_actual"]))
                    for l in range(N_RHO_LEVELS):
                        level_counts[l] += float(np.sum(levels == l))
                    if done:
                        break
                au = np.asarray(ctx["arrived_user"], dtype=np.float64)
                du = np.asarray(ctx["dropped_user"], dtype=np.float64)
                cu = np.asarray(ctx["served_user"], dtype=np.float64)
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
            "val_mean_pcf": float(np.mean(pcf_means)) if pcf_means else float("nan"),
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
            "iter", "elapsed_s", "iter_s", "mean_reward", "std_reward", "mean_train_reward",
            "mean_weighted_completed", "completion_rate", "weighted_completion_rate",
            "drop_ratio", "drop_ratio_ep", "worst_user_drop", "worst_user_drop_max",
            "feasible_rate", "mean_accuracy_completed", "mean_rho", "mean_level",
            "mean_pcf",
        ] + [f"level_frac_{l}" for l in range(N_RHO_LEVELS)] + [
            "pi_loss", "v_loss", "kl", "clipfrac", "ent_upper", "ent_lower",
            "ent_coef_upper", "ent_coef_lower", "lr_policy", "lr_critic",
            "epochs_done", "grad_norm", "nan_skips",
            "val_reward", "val_weighted_completion_rate", "val_completion_rate",
            "val_drop_ratio", "val_worst_user_drop_ratio", "val_feasible_rate",
            "val_mean_rho", "val_score", "best_val", "best_iter", "accuracy_source",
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
                ent_u, ent_l = self._ent_coefs(self.iter)
                self._apply_lr(self.iter)
                reload_info = self._maybe_reload_accuracy()
                roll, st = self.collect(int(self.pcfg.get("rollout", 40)))
                upd = self.update(roll, ent_coef_upper=ent_u, ent_coef_lower=ent_l)
                do_val = (self.iter % val_every == 0) or (self.iter == 1)
                val = {}
                if do_val:
                    val = self.validate()
                    score = self._select_best(val)
                    val["val_score"] = score
                    self.last_val = dict(val)
                    self.last_val_iter = int(self.iter)
                    # validate() switches model to train via finally; ensure train mode
                    self.model.train()
                self.save("ckpt_latest.pt")
                if save_every > 0 and self.iter % save_every == 0:
                    self.save(f"ckpt_iter_{self.iter:04d}.pt")
                iter_s = time.time() - it_t0
                self.elapsed_total_s += float(iter_s)
                row = [
                    self.iter, round(time.time() - t0, 2), round(iter_s, 3),
                    round(st["mean_reward"], 5), round(st["std_reward"], 5),
                    round(st.get("mean_train_reward", st["mean_reward"]), 5),
                    round(st["mean_weighted_completed"], 4),
                    round(st["completion_rate"], 5), round(st["weighted_completion_rate"], 5),
                    round(st["drop_ratio"], 5), round(st["drop_ratio_ep"], 5),
                    round(st["worst_user_drop"], 5), round(st["worst_user_drop_max"], 5),
                    round(st["feasible_rate"], 5), round(st["mean_accuracy_completed"], 5),
                    round(st["mean_rho"], 5), round(st["mean_level"], 5),
                    round(st["mean_pcf"], 5),
                ] + [round(x, 5) for x in st["level_fracs"]] + [
                    round(upd["pi_loss"], 6), round(upd["v_loss"], 6), round(upd["kl"], 6),
                    round(upd["clipfrac"], 5), round(upd["ent_upper"], 5),
                    round(upd["ent_lower"], 5), round(ent_u, 6), round(ent_l, 6),
                    float(self.opt_pi.param_groups[0]["lr"]), float(self.opt_cr.param_groups[0]["lr"]),
                    upd.get("epochs_done", ""), round(upd["grad_norm"], 5), upd["nan_skips"],
                    round(val.get("val_reward", float("nan")), 5) if val else "",
                    round(val.get("val_weighted_completion_rate", float("nan")), 5) if val else "",
                    round(val.get("val_completion_rate", float("nan")), 5) if val else "",
                    round(val.get("val_drop_ratio", float("nan")), 5) if val else "",
                    round(val.get("val_worst_user_drop_ratio", float("nan")), 5) if val else "",
                    round(val.get("val_feasible_rate", float("nan")), 5) if val else "",
                    round(val.get("val_mean_rho", float("nan")), 5) if val else "",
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
                            f"val_rho={val['val_mean_rho']:.3f}"
                        )
                    if reload_info is not None:
                        extra += f" | ACC={reload_info.get('source')}"
                    print(
                        f"[iter {self.iter:4d} {iter_s:5.2f}s] "
                        f"r={st['mean_reward']:.3f} "
                        + (f"tr={st.get('mean_train_reward', st['mean_reward']):.3f} " if st.get("shaping_on") else "")
                        + f"comp={st['completion_rate']:.3f} "
                        f"wc={st['weighted_completion_rate']:.3f} drop={st['drop_ratio']:.4f} "
                        f"wd={st['worst_user_drop']:.3f} feas={st['feasible_rate']:.3f} "
                        f"rho={st['mean_rho']:.3f} lvl={st['mean_level']:.2f} "
                        f"entU={upd['ent_upper']:.2f} entL={upd['ent_lower']:.2f} "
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
            "trainer": "task_ppo",
            "train_ep_counter": int(self.train_ep_counter),
            "rng": {
                "torch": torch.get_rng_state(),
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
            "dims": {
                "state_dim": self.state_dim,
                "lower_dim": self.lower_dim,
                "lower_in_dim": self.lower_in_dim,
                "upper_dim": self.K,
                "n_rho_levels": N_RHO_LEVELS,
            },
            "accuracy_source": self.env.accuracy_source,
            "accuracy_meta": dict(self.env.accuracy_meta),
            "warmstart": self.warmstart_info,
            "lower_prior": self.lower_prior_info,
            "upper_init": self.upper_init_info,
            "model_init": self.model_init_info,
            "pc_shift": self.pc_shift_info,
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
            raise ValueError(f"not a task_ppo checkpoint: {path}")
        self.model.load_state_dict(ck["model"])
        self.critic.load_state_dict(ck["critic"])
        for opt, key in ((self.opt_pi, "opt_pi"), (self.opt_cr, "opt_cr")):
            if ck.get(key):
                try:
                    opt.load_state_dict(ck[key])
                except Exception as e:  # 架构/超参变更时保留新优化器
                    print(f"[task_ppo] WARN: skip optimizer state {key}: {type(e).__name__}: {e}", flush=True)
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
                print(f"[task_ppo] WARN: skip rng restore: {type(e).__name__}: {e}", flush=True)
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
                    print(f"[task_ppo] WARN: ckpt_latest.pt unusable, fell back to {os.path.basename(p)}", flush=True)
                return it, p
            except Exception as e:
                errors.append(f"{os.path.basename(p)}: {type(e).__name__}: {e}")
        raise RuntimeError("all checkpoints failed to load: " + "; ".join(errors))


__all__ = [
    "atomic_torch_save",
    "atomic_write_text",
    "CategoricalUpper",
    "TaskHybridPolicy",
    "TaskPPOTrainer",
]
