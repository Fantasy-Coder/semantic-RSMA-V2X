# -*- coding: utf-8 -*-
"""hdrl.task_env —— 任务级、离散压缩档位、真实语义精度的动态 URLLC 环境。

面向普通 PSCom-RSMA（无共享语义，CellSpec.kappa=0）：
  * 每个时隙每用户 Poisson 到达整数个语义任务（每任务原始语义量 S_sem，
    默认 0.025 Mbit）；按到达时隙分桶存于 deque[[arrival_slot, count]]，
    截止期 deadline_slots（默认 4）时隙，超时整任务丢弃；
  * 每时隙可服务任务数 n_k = floor(c_k * slot_s / S_sem)，最多清空队列；
    只有完整任务才计完成，不存在部分任务；队列容量按任务数（每用户上限），
    溢出丢弃新到达任务并计入 drop；
  * 语义压缩比 rho 离散化为 7 档 RHO_LEVELS=(.25,.30,.40,.55,.70,.85,1.0)，
    动作可给整数 level index 0..6（升序 → rho），或连续 rho（四舍五入到
    最近档位）；下层 p_c/beta/alpha/mix 复用 hdrl.env.lower_transform 与
    common.build_W，MRT/RZF 混合，residual 暂不开放（beam_residual_scale=0）；
  * 真实语义精度 A(rho, gamma) 来自 hdrl.semantic_accuracy（新表优先，缺失
    回退旧归档，meta 明确标记）；gamma 默认用用户私有 SINR
    diag(S_priv)/(int_p+sigma2) = 2^(r_p/B)-1 的 dB 值（可配置 effective：
    2^((r_p+a)/B)-1）；A 用于给完成任务加权：served_tasks_k * A_k；
  * 功率/速率仍由只读 evaluate_rsma_b（kappa=0 → 标准 RSMA 精确评估）计算；
    任务级模型不强制每时隙 c_k >= c_min：使用 build_params 的副本并将
    c_min 置 0，因此 feasible 只反映公共流预算(a 存在)与功率约束；
  * 奖励（按名义到达量归一化）：
      r = Σ_k served_tasks_k*A_k / N_arr
          - drop_penalty * dropped_tasks / N_arr
          - backlog_penalty * backlog_tasks / N_arr
          (- comp_penalty * P_comp/P_max 可选)
          (- terminal_backlog_penalty * backlog_end/N_arr 可选)
          (- infeasible_penalty 可选，默认 0：不以可行硬罚替代任务级 drop)
    N_arr 默认 = K * E[arrival tasks/slot/user]（名义 arrival 率），可用
    arrival_norm_tasks 覆盖。

种子约定：训练 env_seed_base=20000 / h_seed_base=2100000 /
arrival_seed_base=3000000；评估用 TaskDynamicEnv.for_evaluation() →
7000 / 2700000 / 3700000（均以 base+i 取第 i 个 episode）。
"""

from __future__ import annotations

import copy
import os
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from .common import (
    CellSpec,
    build_params,
    evaluate,
    make_channel,
    semantic_solver,
    unit_directions,
)
from .env import build_W, feats_of, lower_transform
from .semantic_accuracy import (
    CODEC_RATIOS,
    ROAD_TABLE_PATH,
    RHO_LEVELS,
    SNR_GRID_DB,
    level_to_rho,
    load_accuracy_table,
    rho_to_level,
    sinr_to_db,
    snap_rho,
)

TRAIN_ENV_SEED_BASE = 20000
TRAIN_H_SEED_BASE = 2100000
TRAIN_ARRIVAL_SEED_BASE = 3000000
EVAL_ENV_SEED_BASE = 7000
EVAL_H_SEED_BASE = 2700000
EVAL_ARRIVAL_SEED_BASE = 3700000

N_RHO_LEVELS = len(RHO_LEVELS)


@dataclass
class TaskDynamicConfig:
    """任务级动态 URLLC 配置。

    单位说明：task_sem_mbit 为每个任务的原始语义量（Mbit）；slot_ms 为时隙
    长度（ms）；arrival_mean_mbps 为每用户名义到达语义速率（Mbps，按
    tasks/slot = arrival_mean_mbps*slot_s/task_sem_mbit 转为 Poisson 均值）；
    也可直接用 arrival_tasks_per_slot 指定每用户每时隙平均任务数。
    """

    # ---- episode / 信道 / 时隙 ----
    T: int = 20
    slot_ms: float = 5.0
    channel_rho: float = 0.8
    # ---- 任务队列 ----
    task_sem_mbit: float = 0.025
    deadline_slots: int = 4
    deadline_buckets: int = 4
    queue_cap_tasks: int = 40  # 每用户队列容量（任务数）；溢出丢新任务
    queue_scale_tasks: float = 8.0  # 状态 log1p(q/scale) 的归一化尺度
    # ---- 到达 ----
    arrival_mean_mbps: float = 14.0  # 每用户名义到达语义速率（Mbps）
    arrival_tasks_per_slot: float | None = None  # 若给定，直接作为每用户 Poisson 均值
    # ---- 奖励 ----
    drop_penalty: float = 2.0
    backlog_penalty: float = 0.02
    terminal_backlog_penalty: float = 0.0
    infeasible_penalty: float = 0.0  # 任务级不以可行硬罚为主；默认关
    comp_penalty: float = 0.0
    arrival_norm_tasks: float | None = None  # 奖励归一化；默认 K*名义到达 tasks/slot
    # ---- 其它 ----
    warmup_slots: int = 0  # >0 时前 warmup_slots 个时隙仅做预热，不计入评估指标
    gamma_mode: str = "private"  # "private": 私有 SINR；"effective": 2^((r_p+a)/B)-1
    accuracy_path: str | None = None
    archive_accuracy_path: str | None = None
    allow_archive_fallback: bool = True

    def __post_init__(self):
        if int(self.T) < 1:
            raise ValueError("T must be >= 1")
        if float(self.slot_ms) <= 0.0:
            raise ValueError("slot_ms must be > 0")
        if float(self.task_sem_mbit) <= 0.0:
            raise ValueError("task_sem_mbit must be > 0")
        if int(self.deadline_slots) < 1:
            raise ValueError("deadline_slots must be >= 1")
        if int(self.deadline_buckets) < 0:
            raise ValueError("deadline_buckets must be >= 0")
        if int(self.queue_cap_tasks) < 1:
            raise ValueError("queue_cap_tasks must be >= 1")
        if float(self.queue_scale_tasks) <= 0.0:
            raise ValueError("queue_scale_tasks must be > 0")
        if float(self.arrival_mean_mbps) < 0.0:
            raise ValueError("arrival_mean_mbps must be >= 0")
        if self.arrival_tasks_per_slot is not None and float(
            self.arrival_tasks_per_slot
        ) < 0.0:
            raise ValueError("arrival_tasks_per_slot must be >= 0")
        if not (0 <= int(self.warmup_slots) < int(self.T)):
            raise ValueError("warmup_slots must satisfy 0 <= warmup_slots < T")
        if self.gamma_mode not in ("private", "effective", "split"):
            raise ValueError("unknown gamma_mode")
        if self.arrival_norm_tasks is not None and float(self.arrival_norm_tasks) <= 0:
            raise ValueError("arrival_norm_tasks must be > 0 when given")

    @property
    def slot_s(self) -> float:
        return float(self.slot_ms) * 1.0e-3

    @property
    def task_sem_bits(self) -> float:
        return float(self.task_sem_mbit) * 1.0e6

    @property
    def nominal_tasks_per_slot_per_user(self) -> float:
        """每用户每时隙 Poisson 均值（tasks/slot/user）。"""
        if self.arrival_tasks_per_slot is not None:
            return float(self.arrival_tasks_per_slot)
        return float(self.arrival_mean_mbps) * self.slot_s / float(self.task_sem_mbit)


class TaskDynamicEnv:
    """任务级动态 URLLC 环境（ctx 为可变字典，单环境可串行/批量采样）。"""

    def __init__(
        self,
        spec: CellSpec | None = None,
        dyn: TaskDynamicConfig | None = None,
        speed_kmh: float = 50.0,
        env_seed_base: int = TRAIN_ENV_SEED_BASE,
        h_seed_base: int = TRAIN_H_SEED_BASE,
        arrival_seed_base: int = TRAIN_ARRIVAL_SEED_BASE,
        obs_mode: str = "v1",
        beam_residual_scale: float = 0.0,
        accuracy_path: str | None = None,
        archive_accuracy_path: str | None = None,
        force_reload_accuracy: bool = False,
    ):
        if spec is None:
            spec = CellSpec(kappa=0.0)
        if abs(float(spec.kappa)) > 1e-12:
            raise ValueError(
                "TaskDynamicEnv is for ordinary PSCom-RSMA with CellSpec.kappa=0; "
                f"got kappa={spec.kappa}"
            )
        if float(beam_residual_scale) != 0.0:
            raise ValueError(
                "beam_residual_scale != 0 is not enabled in TaskDynamicEnv; use 0.0"
            )
        self.spec = spec
        self.K = int(spec.K)
        self.M = int(spec.M)
        self.dyn = dyn or TaskDynamicConfig()
        self.speed = float(speed_kmh)
        self.env_seed_base = int(env_seed_base)
        self.h_seed_base = int(h_seed_base)
        self.arrival_seed_base = int(arrival_seed_base)
        self.obs_mode = str(obs_mode)
        self.beam_residual_scale = 0.0  # residual 暂不开放；恒为 0

        # build_params 复用；任务级不强制每时隙 c_k>=c_min → 副本 c_min=0
        self.p_base = build_params(spec)
        self.p = copy.copy(self.p_base)
        self.p.c_min = 0.0
        self.slot_s = float(self.dyn.slot_s)
        self.task_sem_bits = float(self.dyn.task_sem_bits)

        # ---- 真实语义精度表（新表优先，缺失回退旧归档；meta 明确标记）----
        self.accuracy_path = (
            accuracy_path if accuracy_path is not None else self.dyn.accuracy_path
        )
        self.archive_accuracy_path = (
            archive_accuracy_path
            if archive_accuracy_path is not None
            else self.dyn.archive_accuracy_path
        )
        self.calibrated = getattr(self.dyn, 'calibrated_road', False)
        if self.calibrated and not self.accuracy_path:
            self.accuracy_path = ROAD_TABLE_PATH
        self.rho_grid = np.asarray(CODEC_RATIOS if self.calibrated else RHO_LEVELS)
        self._load_accuracy(force=force_reload_accuracy)

        # ---- 到达率 / 奖励归一化 ----
        self.lam_tasks_per_user = float(self.dyn.nominal_tasks_per_slot_per_user)
        self.expected_arrivals_tasks = self.K * self.lam_tasks_per_user
        if self.dyn.arrival_norm_tasks is not None:
            self.reward_norm_tasks = float(self.dyn.arrival_norm_tasks)
        else:
            self.reward_norm_tasks = max(self.expected_arrivals_tasks, 1e-9)

        # ---- 观测/动作维度（与 dynamic_env 同布局）----
        base = feats_of(
            np.ones(self.K),
            np.ones((self.K, self.M), dtype=complex),
            np.eye(self.K, self.M),
            spec,
            self.obs_mode,
        )
        self.base_user_dim = (base.size - 5) // self.K
        self.deadline_buckets = max(int(self.dyn.deadline_buckets), 0)
        self.user_dim = self.base_user_dim + 2 + self.deadline_buckets
        self.state_dim = self.user_dim * self.K + 5
        self.lower_in_dim = self.state_dim + self.K
        self.upper_dim = self.K
        self.n_res_dims = 0
        self.lower_dim = 1 + 3 * self.K
        self._n = 0

    # ------------------------------------------------------------------ table
    def _load_accuracy(self, force: bool = False):
        table = load_accuracy_table(
            path=self.accuracy_path,
            archive_path=self.archive_accuracy_path,
            allow_fallback=bool(self.dyn.allow_archive_fallback),
            force_reload=force,
        )
        # 档位/SNR 网格需与动作空间/表口径一致
        if not np.allclose(table.rho_grid, self.rho_grid, atol=1e-6):
            raise ValueError(
                f"accuracy table rho levels {table.rho_grid.tolist()} != {self.rho_grid}"
            )
        grid = np.arange(-10, 31, 5) if self.calibrated else np.asarray(SNR_GRID_DB)
        if not np.array_equal(table.snr_grid, grid):
            raise ValueError(
                f"accuracy table SNR grid {table.snr_grid.tolist()} != {grid}"
            )
        self.accuracy_table = table
        self.accuracy_meta = dict(table.meta)

    def reload_accuracy(self):
        """强制重载精度表（例如新表生成后复用同一个 env 实例时）。"""
        self._load_accuracy(force=True)
        return self.accuracy_meta

    @property
    def accuracy_source(self) -> str:
        return self.accuracy_table.source

    # --------------------------------------------------------------- episodes
    def _evolve_channel(self, ctx):
        d = self.dyn
        rho_ar = float(d.channel_rho)
        g = np.asarray(ctx["h"], dtype=complex)
        scale = np.sqrt(np.maximum(ctx["g0"], 1e-30))
        u = g / scale[:, None]
        z = (
            ctx["rng"].normal(size=u.shape) + 1j * ctx["rng"].normal(size=u.shape)
        ) / np.sqrt(2.0)
        u = rho_ar * u + np.sqrt(max(1.0 - rho_ar * rho_ar, 0.0)) * z
        u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-30)
        ctx["h"] = (u * scale[:, None]).astype(complex)
        ctx["mrt"], ctx["rzf"] = unit_directions(ctx["h"])

    def _arrivals(self, ctx):
        """Poisson 整数任务到达（按用户），队尾溢出丢新任务并暂存 pending。"""
        d = self.dyn
        counts = ctx["rng"].poisson(self.lam_tasks_per_user, size=self.K).astype(np.int64)
        counts = np.maximum(counts, 0)
        t = int(ctx["t"])
        # Release expired buffer space before admitting this slot's arrivals.
        expired = np.zeros(self.K, dtype=np.int64)
        events = 0
        for k, queue in enumerate(ctx["queues"]):
            while queue and t - queue[0][0] >= d.deadline_slots:
                _, count = queue.popleft()
                expired[k] += count
                ctx["queue_total"] -= int(count)
                events += 1
        ctx["pending_expired"] = expired, events
        ctx["arrived_vec"] = counts.copy()
        ctx["arrived_user"] = ctx["arrived_user"] + counts
        ctx["arrived_tasks_total"] = int(ctx["arrived_tasks_total"]) + int(counts.sum())
        overflow_vec = np.zeros(self.K, dtype=np.int64)
        for k in range(self.K):
            c = int(counts[k])
            if c <= 0:
                continue
            dq = ctx["queues"][k]
            dq.append([t, c])
            ctx["queue_total"] = int(ctx["queue_total"]) + c
            # 每用户队列容量（任务数）：只可能从最新到达的队尾溢出
            q_len = sum(int(x[1]) for x in dq)
            if q_len > d.queue_cap_tasks:
                over = int(q_len - d.queue_cap_tasks)
                over = min(over, c)
                if over > 0:
                    dq[-1][1] = int(dq[-1][1]) - over
                    if dq[-1][1] <= 0:
                        dq.pop()
                    ctx["queue_total"] = int(ctx["queue_total"]) - over
                    overflow_vec[k] += over
        ctx["pending_overflow_vec"] = overflow_vec
        ctx["arrivals"].append((t, counts.copy()))

    def make_episode(self, idx: int) -> dict:
        i = int(idx)
        g0, h, _ = make_channel(
            self.env_seed_base + i, self.h_seed_base + i, self.spec, self.speed
        )
        mrt, rzf = unit_directions(h)
        ctx = {
            "idx": i,
            "t": 0,
            "g0": np.asarray(g0, dtype=float),
            "h": np.asarray(h, dtype=complex),
            "mrt": mrt,
            "rzf": rzf,
            "p": self.p,
            "rng": np.random.default_rng(self.arrival_seed_base + i),
            "queues": [deque() for _ in range(self.K)],
            "queue_total": 0,
            "arrivals": [],
            "arrived_vec": np.zeros(self.K, dtype=np.int64),
            "pending_overflow_vec": np.zeros(self.K, dtype=np.int64),
            "arrived_user": np.zeros(self.K, dtype=np.int64),
            "served_user": np.zeros(self.K, dtype=np.int64),
            "dropped_user": np.zeros(self.K, dtype=np.int64),
            "weighted_user": np.zeros(self.K, dtype=float),
            "arrived_tasks_total": 0,
            "served_tasks_total": 0,
            "dropped_tasks_total": 0,
            "deadline_dropped_total": 0,
            "overflow_dropped_total": 0,
            "weighted_completed": 0.0,
            "deadline_miss_events": 0,
            "overflow_events": 0,
            "feasible_steps": 0,
            "infeasible_steps": 0,
            "power_infeasible_steps": 0,
            "power_comp_sum": 0.0,
            "warmup_done": int(self.dyn.warmup_slots) <= 0,
            "last_rho": None,
            "last_accuracy_vec": None,
            "last_gamma_db": None,
            "last_gamma_private_db": None,
            "last_gamma_effective_db": None,
            "last_c_bps": None,
        }
        self._arrivals(ctx)
        ctx["state"] = self.state_of(ctx)
        return ctx

    def new_episode(self, idx: int | None = None) -> dict:
        if idx is None:
            idx = getattr(self, "_n", 0)
            self._n = idx + 1
        return self.make_episode(idx)

    @classmethod
    def for_evaluation(
        cls,
        spec: CellSpec | None = None,
        dyn: TaskDynamicConfig | None = None,
        **kwargs,
    ) -> "TaskDynamicEnv":
        """评估种子约定：env 7000+ / h 2700000+ / arrival 3700000+。"""
        kw = dict(
            env_seed_base=EVAL_ENV_SEED_BASE,
            h_seed_base=EVAL_H_SEED_BASE,
            arrival_seed_base=EVAL_ARRIVAL_SEED_BASE,
        )
        kw.update(kwargs)
        return cls(spec=spec, dyn=dyn, **kw)

    # ------------------------------------------------------------------ state
    def _queue_counts(self, ctx):
        q = np.zeros(self.K, dtype=np.int64)
        age = np.zeros(self.K, dtype=float)
        for k in range(self.K):
            dq = ctx["queues"][k]
            q[k] = sum(int(x[1]) for x in dq)
            if dq:
                age[k] = float(ctx["t"] - int(dq[0][0]))
        return q, age

    def state_of(self, ctx) -> np.ndarray:
        base = feats_of(ctx["g0"], ctx["h"], ctx["mrt"], self.spec, self.obs_mode)
        raw = base[: self.K * self.base_user_dim].reshape(self.K, self.base_user_dim)
        q, age = self._queue_counts(ctx)
        scale = max(float(self.dyn.queue_scale_tasks), 1e-12)
        qn = np.log1p(q.astype(float) / scale)[:, None]
        an = np.clip(age / max(float(self.dyn.deadline_slots), 1.0), 0.0, 1.0)[:, None]
        parts = [raw, qn, an]
        if self.deadline_buckets > 0:
            D = self.deadline_buckets
            buckets = np.zeros((self.K, D), dtype=float)
            for k in range(self.K):
                for arr_t, cnt in ctx["queues"][k]:
                    rem = D - (int(ctx["t"]) - int(arr_t))
                    if rem >= 1:
                        buckets[k, min(rem, D) - 1] += float(cnt)
            parts.append(np.log1p(buckets / scale))
        state = np.concatenate(
            [np.concatenate(parts, axis=1).reshape(-1), base[-5:]]
        ).astype(np.float32)
        if state.size != self.state_dim:
            raise RuntimeError(f"state size {state.size} != state_dim {self.state_dim}")
        return state

    def lower_obs(self, ctx, rho) -> np.ndarray:
        return np.concatenate(
            [ctx["state"], np.asarray(rho, dtype=np.float32).reshape(-1)]
        ).astype(np.float32)

    # ----------------------------------------------------------------- action
    def resolve_rho_levels(self, rho_action):
        """动作 → (rho_level int (K,), rho float (K,))。

        * 整数 dtype（或整数标量/列表）→ 视为 level index 0..6（0=.25, 6=1.0）；
        * 浮点 dtype → 视为连续 rho∈(0,1]，四舍五入到最近档位。
        """
        arr = np.asarray(rho_action)
        if arr.ndim == 0:
            arr = np.full((self.K,), arr.item())
        arr = np.asarray(arr).reshape(-1)
        if arr.size != self.K:
            raise ValueError(f"rho_action size {arr.size} != K={self.K}")
        if np.issubdtype(arr.dtype, np.integer):
            lv = arr.astype(np.int64)
            if np.any((lv < 0) | (lv >= N_RHO_LEVELS)):
                raise ValueError(
                    f"rho level index out of range 0..{N_RHO_LEVELS - 1}: {lv.tolist()}"
                )
        elif np.issubdtype(arr.dtype, np.floating):
            if not np.all(np.isfinite(arr)):
                raise ValueError("rho action contains non-finite values")
            if np.any(arr <= 0.0):
                raise ValueError("continuous rho action must be in (0, 1]")
            lv = np.argmin(abs(arr[:, None] - self.rho_grid), axis=1)
        else:
            raise ValueError(f"unsupported rho action dtype {arr.dtype}")
        return lv.astype(np.int64), self.rho_grid[lv]

    def snap_rho_action(self, rho_action) -> np.ndarray:
        """动作 → 实际执行的离散 rho 值（K,）。"""
        return self.resolve_rho_levels(rho_action)[1]

    def rho_levels_for(self, rho_action) -> np.ndarray:
        return self.resolve_rho_levels(rho_action)[0]

    def step_ctx(
        self,
        ctx: dict,
        rho,
        p_c,
        beta,
        alpha_mix,
        mix,
        residual=None,
    ):
        """执行一步。rho 为整数 level index 0..6（K,）或连续 rho（K,，自动取整档）。"""
        if residual is not None:
            raise ValueError("residual is not enabled in TaskDynamicEnv")
        spec, p = self.spec, self.p
        rho_level, rho_vals = self.resolve_rho_levels(rho)
        Pcomp = semantic_solver.pcomp_b(
            p, rho_vals, float(spec.kappa), float(spec.rho_c)
        )
        Ptx = max(float(p.P_max) - float(Pcomp), 1e-9)
        W = build_W(
            ctx["mrt"],
            ctx["rzf"],
            p_c,
            beta,
            alpha_mix,
            mix,
            Ptx,
            residual=None,
            residual_scale=0.0,
        )
        ev = evaluate(ctx["h"], W, rho_vals, p, spec)
        return self._finish_ctx(
            ctx, rho_level, rho_vals, float(Pcomp), W, ev, p_c_action=float(p_c)
        )

    def step_ctx_levels(self, ctx: dict, rho_level, p_c, beta, alpha_mix, mix):
        """显式 level index 动作接口（rho_level ∈ {0..6}^K）。"""
        lv = np.asarray(rho_level)
        if lv.ndim == 0:
            lv = np.full((self.K,), lv.item())
        lv = lv.reshape(-1)
        if not np.issubdtype(lv.dtype, np.integer):
            if np.all(np.equal(np.mod(lv.astype(float), 1.0), 0.0)):
                lv = lv.astype(np.int64)
            else:
                raise ValueError("rho_level must be integer indices 0..6")
        rho = level_to_rho(lv.astype(np.int64))
        return self.step_ctx(ctx, rho, p_c, beta, alpha_mix, mix)

    def step_ctx_rho(self, ctx: dict, rho, p_c, beta, alpha_mix, mix):
        """显式连续 rho 动作接口（自动四舍五入到最近档位）。"""
        return self.step_ctx(
            ctx,
            np.asarray(rho, dtype=float).reshape(-1),
            p_c,
            beta,
            alpha_mix,
            mix,
        )

    def act(self, ctx: dict, rho_action, u_raw):
        """便捷接口：rho 离散动作 + 下层原始动作 u_raw(1+3K,) → step。"""
        if ctx is None:
            ctx = self.new_episode()
        p_c, beta, alpha, mix, _ = lower_transform(
            u_raw, self.K, self.M, self.beam_residual_scale
        )
        return self.step_ctx(ctx, rho_action, p_c, beta, alpha, mix)

    # ------------------------------------------------------------------- step
    def split_quality(self, rho, private_db, common_db, private_rate, common_rate):
        """Bit-share weighted quality proxy, identical for prediction and delivery."""
        total = private_rate + common_rate
        share = common_rate / np.maximum(total, 1e-30)
        private, common = self.accuracy_table.accuracy(rho, np.stack((private_db, common_db)))
        return private + share * (common - private)

    def _finish_ctx(
        self, ctx, rho_level, rho_vals, Pcomp, W, ev, p_c_action=None
    ):
        d, p, K = self.dyn, self.p, self.K
        t = int(ctx["t"])
        B = float(p.B_hz)
        zeros = np.zeros(K, dtype=float)

        c_bps = np.maximum(np.asarray(ev.get("c", zeros), dtype=float), 0.0)
        r_p = np.asarray(ev.get("r_p", zeros), dtype=float)
        a_vec = np.asarray(ev.get("a", zeros), dtype=float)
        power_ok = bool(ev.get("power_ok", False))
        a_feasible = bool(ev.get("a_feasible", False))
        cmin_ok = bool(ev.get("c_min_ok", True))
        feasible = bool(ev.get("feasible", False))
        serve_enabled = bool(power_ok and a_feasible)

        # ---- gamma：私有 SINR 或含公共流的 effective SINR（线性→dB）----
        sinr_priv = np.maximum(np.exp2(ev.get("physical_private", r_p) / B) - 1.0, 0.0)
        sinr_eff = np.maximum(np.exp2((r_p + a_vec) / B) - 1.0, 0.0)
        gamma_priv_db = sinr_to_db(sinr_priv)
        gamma_eff_db = sinr_to_db(sinr_eff)
        if d.gamma_mode in ("private", "split"):
            gamma_db = np.where((r_p == 0) & (a_vec > 0), ev.get("common_db", gamma_priv_db), gamma_priv_db)
        else:
            gamma_db = gamma_eff_db
        # ---- 真实语义精度 A(rho_k, gamma_k) ----
        if d.gamma_mode == "split":
            common_db = ev.get("common_db")
            if common_db is None:
                common_db = sinr_to_db(np.expm1(np.log(2.0) * ev["r_c"] / self.p.B_hz))
            acc_vec = self.split_quality(rho_vals, gamma_priv_db, common_db, r_p, a_vec)
        else:
            acc_vec = self.accuracy_table.accuracy(rho_vals, gamma_db)
        if acc_vec.size != K:
            raise RuntimeError("accuracy vector size mismatch")

        # ---- 1) 超时：到达于 t0 的任务只能在 t0..t0+D-1 内服务 ----
        deadline_drop_vec, miss_events = ctx.pop("pending_expired")

        # ---- 2) 本时隙到达任务的队尾溢出（丢新任务）----
        overflow_vec = np.asarray(
            ctx.pop("pending_overflow_vec", np.zeros(K, dtype=np.int64)),
            dtype=np.int64,
        ).copy()

        # ---- 3) 整数任务服务：n_k = floor(c_k*slot_s/S_sem) ----
        served_vec = np.zeros(K, dtype=np.int64)
        cap_tasks = np.zeros(K, dtype=np.int64)
        if serve_enabled:
            raw_cap = c_bps * float(d.slot_s) / float(self.task_sem_bits)
            cap_tasks = np.maximum(
                np.floor(raw_cap + 1e-9).astype(np.int64), 0
            )
            for k in range(K):
                remaining = int(cap_tasks[k])
                dq = ctx["queues"][k]
                while remaining > 0 and dq:
                    cnt = int(dq[0][1])
                    take = min(cnt, remaining)
                    served_vec[k] += take
                    remaining -= take
                    ctx["queue_total"] = int(ctx["queue_total"]) - take
                    if take >= cnt:
                        dq.popleft()
                    else:
                        dq[0][1] = int(cnt - take)
                        break

        # ---- 指标累计（整任务，无部分任务）----
        dropped_vec = deadline_drop_vec + overflow_vec
        served_slot = int(served_vec.sum())
        dropped_slot = int(dropped_vec.sum())
        deadline_dropped_slot = int(deadline_drop_vec.sum())
        overflow_dropped_slot = int(overflow_vec.sum())
        arrived_slot = int(np.sum(ctx["arrived_vec"]))
        weighted_slot = float(np.dot(served_vec.astype(float), acc_vec))
        if int(ctx["queue_total"]) < 0:
            raise RuntimeError("queue_total became negative")

        ctx["served_user"] = ctx["served_user"] + served_vec
        ctx["dropped_user"] = ctx["dropped_user"] + dropped_vec
        ctx["weighted_user"] = ctx["weighted_user"] + served_vec.astype(float) * acc_vec
        ctx["served_tasks_total"] = int(ctx["served_tasks_total"]) + served_slot
        ctx["dropped_tasks_total"] = int(ctx["dropped_tasks_total"]) + dropped_slot
        ctx["deadline_dropped_total"] = int(ctx["deadline_dropped_total"]) + deadline_dropped_slot
        ctx["overflow_dropped_total"] = int(ctx["overflow_dropped_total"]) + overflow_dropped_slot
        ctx["weighted_completed"] = float(ctx["weighted_completed"]) + weighted_slot
        ctx["deadline_miss_events"] = int(ctx["deadline_miss_events"]) + miss_events
        ctx["overflow_events"] = int(ctx["overflow_events"]) + int((overflow_vec > 0).sum())
        ctx["feasible_steps"] = int(ctx["feasible_steps"]) + int(feasible)
        ctx["infeasible_steps"] = int(ctx["infeasible_steps"]) + int(not serve_enabled)
        ctx["power_infeasible_steps"] = int(ctx["power_infeasible_steps"]) + int(
            not power_ok
        )
        ctx["power_comp_sum"] = float(ctx["power_comp_sum"]) + float(Pcomp)

        # ---- 奖励（按名义到达量归一化）----
        norm = float(self.reward_norm_tasks)
        r = weighted_slot / norm
        r -= float(d.drop_penalty) * float(dropped_slot) / norm
        r -= float(d.backlog_penalty) * float(ctx["queue_total"]) / norm
        if not serve_enabled:
            r -= float(d.infeasible_penalty)
        r -= float(d.comp_penalty) * float(Pcomp) / max(float(p.P_max), 1e-30)
        done = (t + 1) >= int(d.T)
        if done:
            r -= (
                float(d.terminal_backlog_penalty)
                * float(ctx["queue_total"])
                / norm
            )
        r = float(r)

        # ---- 可选 warmup：前 W 时隙只跑动态，评估累计量清零；队列保留并
        #      把当前在队任务记作测量窗口期初库存（保持 arrived=done+drop+backlog）----
        in_warmup = t < int(d.warmup_slots)
        if int(d.warmup_slots) > 0 and (t + 1) == int(d.warmup_slots):
            q_now, _ = self._queue_counts(ctx)
            ctx["arrived_user"] = q_now.astype(np.int64).copy()
            ctx["served_user"] = np.zeros(K, dtype=np.int64)
            ctx["dropped_user"] = np.zeros(K, dtype=np.int64)
            ctx["weighted_user"] = np.zeros(K, dtype=float)
            ctx["arrived_tasks_total"] = int(q_now.sum())
            ctx["served_tasks_total"] = 0
            ctx["dropped_tasks_total"] = 0
            ctx["deadline_dropped_total"] = 0
            ctx["overflow_dropped_total"] = 0
            ctx["weighted_completed"] = 0.0
            ctx["deadline_miss_events"] = 0
            ctx["overflow_events"] = 0
            ctx["feasible_steps"] = 0
            ctx["infeasible_steps"] = 0
            ctx["power_infeasible_steps"] = 0
            ctx["power_comp_sum"] = 0.0
            ctx["warmup_done"] = True

        q_now, age_now = self._queue_counts(ctx)
        p_c_act = float(ev.get("p_c", 0.0))
        tx_power = float(ev.get("tx_power", 0.0))
        info = {
            # ---- 本时隙任务事件 ----
            "arrived_tasks": arrived_slot,
            "arrived_tasks_vec": ctx["arrived_vec"].astype(np.float64).copy(),
            "served_tasks": served_slot,
            "served_tasks_vec": served_vec.astype(np.float64).copy(),
            "dropped_tasks": dropped_slot,
            "dropped_tasks_vec": dropped_vec.astype(np.float64).copy(),
            "deadline_dropped_tasks": deadline_dropped_slot,
            "deadline_dropped_vec": deadline_drop_vec.astype(np.float64).copy(),
            "overflow_dropped_tasks": overflow_dropped_slot,
            "overflow_dropped_vec": overflow_vec.astype(np.float64).copy(),
            "served_weighted": weighted_slot,
            # ---- 语义精度 / gamma ----
            "accuracy_vec": acc_vec.copy(),
            "accuracy_mean": float(np.mean(acc_vec)),
            "accuracy_source": self.accuracy_source,
            "gamma_mode": d.gamma_mode,
            "gamma_db": gamma_db.copy(),
            "gamma_private_db": gamma_priv_db.copy(),
            "gamma_effective_db": gamma_eff_db.copy(),
            # ---- 动作 / 物理层 ----
            "rho": rho_vals.copy(),
            "rho_level": rho_level.astype(np.int64).copy(),
            "c_bps": c_bps.copy(),
            "c_mbps": c_bps / 1.0e6,
            "r_p_bps": r_p.copy(),
            "a_bps": a_vec.copy(),
            "service_cap_tasks": cap_tasks.copy(),
            "feasible": feasible,
            "power_ok": power_ok,
            "a_feasible": a_feasible,
            "c_min_ok": cmin_ok,
            "serve_enabled": serve_enabled,
            "p_c_action": p_c_action,
            "p_c_actual": p_c_act,
            "pcf_actual": p_c_act / max(tx_power, 1e-30),
            "P_comp_w": float(Pcomp),
            "tx_power_w": tx_power,
            "power_used_w": float(ev.get("power_used", tx_power + float(Pcomp))),
            "a_violation": float(ev.get("a_violation", 0.0)),
            "beam_residual_scale": self.beam_residual_scale,
            # ---- 队列 / 累计 ----
            "queue_total_tasks": int(ctx["queue_total"]),
            "queue_vec_tasks": q_now.astype(np.float64).copy(),
            "queue_head_age": age_now.copy(),
            "arrived_tasks_cum": int(ctx["arrived_tasks_total"]),
            "completed_tasks_cum": int(ctx["served_tasks_total"]),
            "dropped_tasks_cum": int(ctx["dropped_tasks_total"]),
            "weighted_completed_cum": float(ctx["weighted_completed"]),
            "completed_tasks_user_cum": ctx["served_user"].astype(np.float64).copy(),
            "dropped_tasks_user_cum": ctx["dropped_user"].astype(np.float64).copy(),
            "arrived_tasks_user_cum": ctx["arrived_user"].astype(np.float64).copy(),
            "weighted_user_cum": ctx["weighted_user"].astype(np.float64).copy(),
            "reward": r,
            "in_warmup": bool(in_warmup),
            "done": bool(done),
        }
        ctx["last_rho"] = rho_vals.copy()
        ctx["last_accuracy_vec"] = acc_vec.copy()
        ctx["last_gamma_db"] = gamma_db.copy()
        ctx["last_gamma_private_db"] = gamma_priv_db.copy()
        ctx["last_gamma_effective_db"] = gamma_eff_db.copy()
        ctx["last_c_bps"] = c_bps.copy()

        ctx["t"] = t + 1
        if not done:
            self._evolve_channel(ctx)
            self._arrivals(ctx)
            ctx["state"] = self.state_of(ctx)
        return r, info, ctx, done

    # ---------------------------------------------------------------- describe
    def describe(self) -> dict:
        return {
            "K": self.K,
            "M": self.M,
            "kappa": float(self.spec.kappa),
            "s_bar": float(self.spec.s_bar),
            "eta": float(self.spec.eta),
            "p0": float(self.p.p0),
            "P_max": float(self.p.P_max),
            "B_hz": float(self.p.B_hz),
            "c_min_effective": float(self.p.c_min),
            "c_min_original": float(self.p_base.c_min),
            "base_user_dim": int(self.base_user_dim),
            "deadline_buckets": int(self.deadline_buckets),
            "user_dim": int(self.user_dim),
            "state_dim": int(self.state_dim),
            "upper_dim": int(self.upper_dim),
            "lower_in_dim": int(self.lower_in_dim),
            "lower_dim": int(self.lower_dim),
            "n_res_dims": int(self.n_res_dims),
            "beam_residual_scale": float(self.beam_residual_scale),
            "rho_levels_asc": self.rho_grid.tolist(),
            "rho_action": "int level index 0..6 per user (0=.25 ... 6=1.0) or float rho (snapped to nearest level)",
            "lower_action": "p_c, beta(K), alpha_mix(K), mix(K) from lower_transform; MRT/RZF hybrid; no residual",
            "gamma_mode": self.dyn.gamma_mode,
            "lam_tasks_per_slot_per_user": float(self.lam_tasks_per_user),
            "expected_arrivals_tasks_per_slot": float(self.expected_arrivals_tasks),
            "reward_norm_tasks": float(self.reward_norm_tasks),
            "env_seed_base": int(self.env_seed_base),
            "h_seed_base": int(self.h_seed_base),
            "arrival_seed_base": int(self.arrival_seed_base),
            "accuracy_meta": dict(self.accuracy_meta),
            "config": asdict(self.dyn),
        }


# --------------------------------------------------------------------------
# 评估辅助
# --------------------------------------------------------------------------
def collect_episode(env: TaskDynamicEnv, ctx: dict, policy_fn):
    """跑完一个 episode。policy_fn(ctx) -> 解码动作 dict（rho,p_c,beta,alpha_mix,mix）。"""
    total_r = 0.0
    rows = []
    while True:
        act = policy_fn(ctx)
        r, info, ctx, done = env.step_ctx(ctx, **act)
        total_r += r
        rows.append(info)
        if done:
            break
    return finalize_episode(env, ctx, rows, total_r)


def finalize_episode(env: TaskDynamicEnv, ctx: dict, rows: list, total_r: float) -> dict:
    K = env.K
    arrived_tasks = int(ctx["arrived_tasks_total"])
    completed_tasks = int(ctx["served_tasks_total"])
    dropped_tasks = int(ctx["dropped_tasks_total"])
    pending_tasks = int(ctx["queue_total"])
    weighted = float(ctx["weighted_completed"])
    arrived_user = ctx["arrived_user"].astype(float)
    completed_user = ctx["served_user"].astype(float)
    dropped_user = ctx["dropped_user"].astype(float)
    weighted_user = ctx["weighted_user"].astype(float)
    safe_arr = np.maximum(arrived_user, 1e-12)
    user_drop = np.where(arrived_user > 0, dropped_user / safe_arr, 0.0)
    user_completion = np.where(arrived_user > 0, completed_user / safe_arr, 0.0)
    user_weighted = np.where(arrived_user > 0, weighted_user / safe_arr, 0.0)
    meas_rows = [x for x in rows if not x["in_warmup"]]
    denom = max(arrived_tasks, 1)
    return {
        "reward": float(total_r),
        "reward_measured": float(sum(x["reward"] for x in meas_rows)),
        # ---- 整任务计数 ----
        "arrived_tasks": arrived_tasks,
        "completed_tasks": completed_tasks,
        "dropped_tasks": dropped_tasks,
        "deadline_dropped_tasks": int(ctx["deadline_dropped_total"]),
        "overflow_dropped_tasks": int(ctx["overflow_dropped_total"]),
        "pending_tasks_end": pending_tasks,
        "conservation_gap": int(
            arrived_tasks - completed_tasks - dropped_tasks - pending_tasks
        ),
        # ---- 比率 ----
        "completion_rate": float(completed_tasks / denom),
        "delivered_ratio": float(completed_tasks / denom),
        "drop_ratio": float(dropped_tasks / denom),
        "accuracy_weighted_completion_rate": float(weighted / denom),
        "mean_accuracy_completed": float(
            weighted / max(completed_tasks, 1)
        ),
        "worst_user_drop_ratio": float(np.max(user_drop)) if K else 0.0,
        "mean_user_drop_ratio": float(np.mean(user_drop)) if K else 0.0,
        "worst_user_completion_rate": float(np.min(user_completion)) if K else 0.0,
        # ---- 语义价值 ----
        "weighted_completed": weighted,
        # ---- 每用户 ----
        "user_arrived_tasks": arrived_user.tolist(),
        "user_completed_tasks": completed_user.tolist(),
        "user_dropped_tasks": dropped_user.tolist(),
        "user_weighted_completed": weighted_user.tolist(),
        "user_drop_ratio": user_drop.tolist(),
        "user_completion_rate": user_completion.tolist(),
        "user_weighted_completion_rate": user_weighted.tolist(),
        # ---- 队列 / 物理层 ----
        "mean_queue_tasks": float(np.mean([x["queue_total_tasks"] for x in meas_rows]))
        if meas_rows
        else 0.0,
        "max_queue_tasks": int(
            max([x["queue_total_tasks"] for x in meas_rows], default=0)
        ),
        "steps": int(len(rows)),
        "steps_measured": int(len(meas_rows)),
        "T": int(env.dyn.T),
        "feasible_steps": int(sum(1 for x in meas_rows if x["feasible"])),
        "infeasible_steps": int(sum(1 for x in meas_rows if not x["serve_enabled"])),
        "power_infeasible_steps": int(sum(1 for x in meas_rows if not x["power_ok"])),
        "mean_P_comp_w": float(
            np.mean([x["P_comp_w"] for x in meas_rows]) if meas_rows else 0.0
        ),
        "beam_residual_scale": float(env.beam_residual_scale),
        "accuracy_source": env.accuracy_source,
        "accuracy_meta": dict(env.accuracy_meta),
        "gamma_mode": env.dyn.gamma_mode,
        "rows": rows,
    }


def _strip_rows(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "rows"}


def evaluate_fixed_action(
    env: TaskDynamicEnv,
    rho_action,
    u_raw=None,
    indices=None,
    keep_rows: bool = False,
):
    """固定动作评估：rho_action=level index 或 rho；u_raw 默认全 0（经 lower_transform）。

    返回 (results, summary)。u_raw=None → p_c=0.20, beta/alpha uniform, mix=0.5。
    """
    if u_raw is None:
        u_raw = np.zeros(env.lower_dim, dtype=float)
    if indices is None:
        indices = [0]
    p_c, beta, alpha, mix, _ = lower_transform(
        u_raw, env.K, env.M, env.beam_residual_scale
    )

    def _policy(_ctx):
        return dict(rho=rho_action, p_c=p_c, beta=beta, alpha_mix=alpha, mix=mix)

    results = []
    for i in indices:
        ctx = env.make_episode(i)
        res = collect_episode(env, ctx, _policy)
        if not keep_rows:
            res = _strip_rows(res)
        results.append(res)
    return results, summarize_episodes(results)


def summarize_episodes(results: list[dict]) -> dict:
    """多样本汇总：整任务 drop、accuracy 加权完成率、最差用户 drop、<=1% 比例。"""
    if not results:
        return {"n_episodes": 0}
    n = len(results)
    arr = np.array([r["arrived_tasks"] for r in results], dtype=float)
    comp = np.array([r["completed_tasks"] for r in results], dtype=float)
    drop = np.array([r["dropped_tasks"] for r in results], dtype=float)
    wgt = np.array([r["weighted_completed"] for r in results], dtype=float)
    rew = np.array([r["reward"] for r in results], dtype=float)
    dr = np.array([r["drop_ratio"] for r in results], dtype=float)
    wd = np.array([r["worst_user_drop_ratio"] for r in results], dtype=float)
    cr = np.array([r["completion_rate"] for r in results], dtype=float)
    wcr = np.array(
        [r["accuracy_weighted_completion_rate"] for r in results], dtype=float
    )
    out = {
        "n_episodes": int(n),
        "total_arrived_tasks": int(arr.sum()),
        "total_completed_tasks": int(comp.sum()),
        "total_dropped_tasks": int(drop.sum()),
        "total_weighted_completed": float(wgt.sum()),
        "pooled_completion_rate": float(comp.sum() / max(arr.sum(), 1.0)),
        "pooled_drop_ratio": float(drop.sum() / max(arr.sum(), 1.0)),
        "pooled_accuracy_weighted_completion_rate": float(
            wgt.sum() / max(arr.sum(), 1.0)
        ),
        "mean_weighted_completed_per_episode": float(wgt.mean()),
        "mean_reward_per_episode": float(rew.mean()),
        "std_reward_per_episode": float(rew.std()),
        "mean_drop_ratio": float(dr.mean()),
        "max_drop_ratio": float(dr.max()),
        "mean_worst_user_drop_ratio": float(wd.mean()),
        "max_worst_user_drop_ratio": float(wd.max()),
        "mean_completion_rate": float(cr.mean()),
        "mean_accuracy_weighted_completion_rate": float(wcr.mean()),
        "frac_episodes_drop_le_1pct": float(np.mean(dr <= 0.01)),
        "frac_episodes_worst_user_drop_le_1pct": float(np.mean(wd <= 0.01)),
        "frac_episodes_drop_zero": float(np.mean(dr <= 0.0)),
        "mean_accuracy_completed_weighted": float(
            wgt.sum() / max(comp.sum(), 1.0)
        ),
    }
    return out


__all__ = [
    "TRAIN_ENV_SEED_BASE",
    "TRAIN_H_SEED_BASE",
    "TRAIN_ARRIVAL_SEED_BASE",
    "EVAL_ENV_SEED_BASE",
    "EVAL_H_SEED_BASE",
    "EVAL_ARRIVAL_SEED_BASE",
    "RHO_LEVELS",
    "TaskDynamicConfig",
    "TaskDynamicEnv",
    "collect_episode",
    "finalize_episode",
    "evaluate_fixed_action",
    "summarize_episodes",
]
