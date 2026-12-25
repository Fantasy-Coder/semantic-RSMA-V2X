# -*- coding: utf-8 -*-
"""hdrl.task_env_zf —— 闭式 ZF 活跃集动作族的任务级动态 URLLC 环境（κ=0）。

在 hdrl.task_env.TaskDynamicEnv（MRT/RZF 下层动作族）之上，把下层动作换成
**标准闭式 ZF 活跃集传输设计**（诊断结论：MRT/RZF 族私有 SINR 全部 <0 dB，
A(ρ,γ) 被裁剪在精度表 0 dB 行；ZF 把活跃用户 SINR 抬到 0 dB 以上，让 A 在
γ 维度上涨，同时容量约 3 倍）。

动作 = (set_idx, rho, p_c)：
  * set_idx ∈ {0..C(K,M)-1}：全部 M 用户活跃集的预计算表
    （itertools.combinations 字典序；默认 K=8, M=4 → 70 个）。
    env.ACTIVE_SETS（list of tuple）与 env.set_index(set_tuple) 暴露；
    set_idx 也接受 tuple/list 形式的活跃集（自动排序归一）。
  * rho：与 TaskDynamicEnv 完全同约定（整数 dtype=档位 0..6，浮点=取整
    最近档），全部用户的计算负载计入 P_comp。默认只有调度组参与公共流
    解码与分配。scheduled_common=False 可复现全体用户解码的旧模式。
  * p_c ∈ [0, 0.95]：公共流功率占比（浮点，clip）。

波束构造（闭式层，纯 numpy，无学习、无 cvxpy；见 build_zf_beams）：
  1. 活跃集 S（|S|=M），h_S=h[list(S)]（M×M）；W_priv_S = inv(h_S.conj()).T，
     逐行归一 → 活跃集内 h_j^H w_k = 0（j≠k，零干扰）；
  2. ZF 增益 g_k = |h_k^H w_k|²（σ²=1）；私有总功率 (1-p_c)·Ptx 闭式注水
     p_k = max(0, μ-1/g_k)，二分求 μ 使 Σp_k=(1-p_c)·Ptx（注水为 0 的用户
     保留 0；zf.waterfill=False 时均匀分配，仅诊断用）；
  3. plan_rates 在解码组的加权 MRT 和、等权和及单用户方向中选取
     最弱用户预测 SINR 最大的方向，无公共任务时将功率还给私有流；
  4. 非活跃用户私有波束行 = 全零；W 形状 (K+1, M)=(9,4)，行序
     [common; user_1..user_8]；
  5. P_comp = p0·Σ_k load(ρ_k)（校准版仅计调度集合，历史版计全部 K 用户），
     Ptx = P_max - P_comp（与 TaskDynamicEnv 同口径）；
  6. 用 hdrl.common.evaluate（κ=0 → evaluate_rsma）精确评估，**评估器零修改**；
     服务/队列/奖励/守恒逻辑全部复用 TaskDynamicEnv（子类化，仅替换动作→W）。

info 在 task_env 全部字段之上额外携带：
  active_set（tuple）、set_idx、p_c（clip 后实际占比）、gamma_active_db
  （活跃用户私有 SINR dB，M 维，活跃集顺序）、frac_gamma_gt_0dB_active、
  waterfill_powers（M 维，活跃集顺序）。

种子约定与 TaskDynamicEnv 相同：训练 20000/2100000/3000000；
TaskZFEnv.for_evaluation() → 7000/2700000/3700000（episode i 用 base+i）。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import combinations

import numpy as np

from .common import CellSpec, SemanticEnvironment, evaluate, load_v2_config, semantic_solver, unit_directions
from .task_env import (
    EVAL_ARRIVAL_SEED_BASE,
    EVAL_ENV_SEED_BASE,
    EVAL_H_SEED_BASE,
    TRAIN_ARRIVAL_SEED_BASE,
    TRAIN_ENV_SEED_BASE,
    TRAIN_H_SEED_BASE,
    TaskDynamicConfig,
    TaskDynamicEnv,
    finalize_episode,
    summarize_episodes,
)

__all__ = [
    "PC_MIN",
    "PC_MAX",
    "ZFConfig",
    "TaskZFConfig",
    "TaskZFEnv",
    "active_sets",
    "waterfill_powers",
    "build_zf_beams",
    "strongest_g0_set",
    "collect_episode_zf",
    "evaluate_fixed_action_zf",
]

PC_MIN = 0.0  # 允许策略选择纯私有流
PC_MAX = 0.95  # p_c 上限（clip）


# --------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------
@dataclass
class ZFConfig:
    """ZF 下层动作族配置（TaskZFConfig.zf）。"""

    active_set_size: int = 4  # 活跃集大小（必须等于 M）
    waterfill: bool = True  # True: 闭式注水；False: 均匀分配（诊断用）

    def __post_init__(self):
        if int(self.active_set_size) < 1:
            raise ValueError("zf.active_set_size must be >= 1")


@dataclass
class TaskZFConfig(TaskDynamicConfig):
    """TaskDynamicConfig 全部字段 + zf 子配置。"""

    csi_delay_ms: float = 0.1
    carrier_ghz: float = 5.9
    scheduled_common: bool = True
    road_los_db: float | None = None
    calibrated_road: bool = False
    rzf_regularization: float = 0.0
    zf: ZFConfig = field(default_factory=ZFConfig)


# --------------------------------------------------------------------------
# 活跃集表 / 注水 / 闭式波束
# --------------------------------------------------------------------------
def active_sets(K: int, size: int) -> list[tuple[int, ...]]:
    """全部 C(K,size) 个活跃集，itertools.combinations 字典序（升序 tuple）。"""
    return [
        tuple(int(k) for k in comb)
        for comb in combinations(range(int(K)), int(size))
    ]


def waterfill_powers(gains, total_power: float, n_bisect: int = 64) -> np.ndarray:
    """闭式注水：p_k = max(0, μ - 1/g_k)，二分求 μ 使 Σp_k = total_power。

    * gains：ZF 增益 g_k（σ²=1）；total_power：(1-p_c)·Ptx；
    * 注水为 0 的用户保留 0（不重排、不重选活跃集）；
    * 二分后对正功率用户做精确重标，使 Σp_k 逐位等于 total_power。
    """
    g = np.asarray(gains, dtype=float).reshape(-1)
    P = float(total_power)
    if g.size == 0:
        return np.zeros(0, dtype=float)
    if P <= 0.0:
        return np.zeros_like(g)
    inv = 1.0 / np.maximum(g, 1e-30)
    lo, hi = 0.0, float(inv.max()) + P  # μ=hi 时 Σ max(0,μ-1/g) ≥ P
    for _ in range(int(n_bisect)):
        mu = 0.5 * (lo + hi)
        if float(np.sum(np.maximum(0.0, mu - inv))) < P:
            lo = mu
        else:
            hi = mu
    mu = 0.5 * (lo + hi)
    p = np.maximum(0.0, mu - inv)
    pos = p > 0.0
    if bool(np.any(pos)):
        s = float(np.sum(p[pos]))
        if s > 0.0:
            p[pos] = p[pos] * (P / s)
    return p


def build_zf_beams(
    h,
    g0,
    mrt,
    active_set,
    p_c: float,
    Ptx: float,
    waterfill: bool = True,
    regularization: float = 0.0,
):
    """闭式 ZF 活跃集波束 → (W, extras)。

    纯数学层：不做 p_c clip、不改评估器；调用方（TaskZFEnv）负责 clip。
      W: (K+1, M) complex，行序 [common; user_1..user_K]，
         功率和精确等于 Ptx；非活跃用户私有波束行 = 0。
      extras: dict(active_set, zf_dirs (M,M) 单位行, zf_gains (M,),
                   waterfill_powers (M,), p_c, Ptx, waterfill)。
    """
    h = np.asarray(h, dtype=complex)
    g0 = np.asarray(g0, dtype=float).reshape(-1)
    mrt = np.asarray(mrt, dtype=complex)
    K, M = h.shape
    S = tuple(int(k) for k in sorted(int(x) for x in active_set))
    if len(S) != M or len(set(S)) != M or any((k < 0) or (k >= K) for k in S):
        raise ValueError(
            f"active_set {tuple(active_set)!r} invalid: need {M} distinct users "
            f"in 0..{K - 1} (got K={K}, M={M})"
        )
    # 1) ZF 波束：inv(h_S.conj()).T 逐行归一 → 活跃集内 h_j^H w_k = 0 (j≠k)
    h_S = h[list(S)]
    if regularization:
        if not np.isfinite(regularization) or regularization < 0:
            raise ValueError("RZF regularization must be finite and nonnegative")
        gram = h_S.conj() @ h_S.T
        penalty = regularization * np.trace(gram).real / M
        Wz = np.linalg.solve(gram + penalty * np.eye(M), h_S.conj()).conj()
    else:
        Wz = np.linalg.inv(h_S.conj()).T
    Wz = Wz / np.maximum(np.linalg.norm(Wz, axis=1, keepdims=True), 1e-30)
    # 2) ZF 增益与注水
    A_S = h_S.conj() @ Wz.T  # 理想 = diag(1/||row_k||)，非对角 ~0
    g = np.abs(np.diag(A_S)) ** 2  # g_k = |h_k^H w_k|^2（σ²=1）
    p_c = float(p_c)
    P_priv = max((1.0 - p_c) * float(Ptx), 0.0)
    if waterfill:
        pw = waterfill_powers(g, P_priv)
    else:
        pw = np.full(M, P_priv / float(M), dtype=float)
    # 4) 私有波束（非活跃用户行=0）
    Wpriv = np.zeros((K, M), dtype=complex)
    for i, k in enumerate(S):
        Wpriv[k] = np.sqrt(max(float(pw[i]), 0.0)) * Wz[i]
    # 3) 公共波束：g0 加权 MRT 和
    v0 = np.sum(np.sqrt(np.maximum(g0, 0.0))[:, None] * mrt, axis=0)
    n0 = float(np.linalg.norm(v0))
    v0 = v0 / max(n0, 1e-30)
    w0 = np.sqrt(max(p_c * float(Ptx), 0.0)) * v0
    W = np.vstack([w0[None, :], Wpriv])
    extras = {
        "active_set": S,
        "zf_dirs": Wz,
        "zf_gains": g,
        "waterfill_powers": pw,
        "p_c": p_c,
        "Ptx": float(Ptx),
        "waterfill": bool(waterfill),
    }
    return W, extras


def strongest_g0_set(g0, size: int) -> tuple[int, ...]:
    """启发式：取路径增益 g0 最强的 size 个用户为活跃集（升序 tuple）。"""
    g0 = np.asarray(g0, dtype=float).reshape(-1)
    order = np.argsort(-g0, kind="stable")
    return tuple(int(k) for k in sorted(order[: int(size)]))


# --------------------------------------------------------------------------
# 环境
# --------------------------------------------------------------------------
class TaskZFEnv(TaskDynamicEnv):
    """任务级动态 URLLC 环境，下层动作族 = 闭式 ZF 活跃集。

    与 TaskDynamicEnv 的唯一区别是动作→波束层：
      step_ctx_zf(ctx, set_idx, rho, p_c)
      step_ctx_set(ctx, set_idx, rho_levels, p_c)   # 显式整数档位
      act(ctx, set_action)  # set_action = dict(set_idx, rho, p_c)
    其余（状态/队列/到达/奖励/守恒/精度表/种子）全部继承。
    旧的 MRT/RZF 下层接口（step_ctx / step_ctx_levels / step_ctx_rho）在
    本类被禁用（raise NotImplementedError），防止误用动作族。
    """

    def __init__(
        self,
        spec: CellSpec | None = None,
        dyn: TaskZFConfig | TaskDynamicConfig | None = None,
        speed_kmh: float = 50.0,
        env_seed_base: int = TRAIN_ENV_SEED_BASE,
        h_seed_base: int = TRAIN_H_SEED_BASE,
        arrival_seed_base: int = TRAIN_ARRIVAL_SEED_BASE,
        obs_mode: str = "v1",
        accuracy_path: str | None = None,
        archive_accuracy_path: str | None = None,
        force_reload_accuracy: bool = False,
    ):
        if dyn is None:
            dyn = TaskZFConfig()
        elif not isinstance(dyn, TaskZFConfig):
            if isinstance(dyn, TaskDynamicConfig):
                # 普通 TaskDynamicConfig → 包装为 TaskZFConfig（zf 取默认）
                dyn = TaskZFConfig(**asdict(dyn))
            else:
                raise TypeError(
                    "dyn must be TaskZFConfig / TaskDynamicConfig / None, got "
                    f"{type(dyn).__name__}"
                )
        super().__init__(
            spec=spec,
            dyn=dyn,
            speed_kmh=speed_kmh,
            env_seed_base=env_seed_base,
            h_seed_base=h_seed_base,
            arrival_seed_base=arrival_seed_base,
            obs_mode=obs_mode,
            beam_residual_scale=0.0,
            accuracy_path=accuracy_path,
            archive_accuracy_path=archive_accuracy_path,
            force_reload_accuracy=force_reload_accuracy,
        )
        zf = self.dyn.zf
        if int(zf.active_set_size) != self.M:
            raise ValueError(
                "zf.active_set_size must equal M "
                f"(got active_set_size={zf.active_set_size}, M={self.M})"
            )
        if not (1 <= int(zf.active_set_size) <= self.K):
            raise ValueError(
                f"zf.active_set_size must be in 1..K={self.K}, "
                f"got {zf.active_set_size}"
            )
        self.active_set_size = int(zf.active_set_size)
        if self.calibrated and (self.spec.kappa != 0 or not self.dyn.scheduled_common
                                or self.dyn.road_los_db is None or self.dyn.gamma_mode != "split"):
            raise ValueError("Calibrated road requires scheduled RSMA, kappa=0 and split quality")
        self.waterfill = bool(zf.waterfill)
        self.ACTIVE_SETS = active_sets(self.K, self.active_set_size)
        self.n_active_sets = len(self.ACTIVE_SETS)
        self._set_index_map = {s: i for i, s in enumerate(self.ACTIVE_SETS)}

    # ------------------------------------------------------------- sets
    def set_index(self, set_tuple) -> int:
        """活跃集 tuple → 预计算表索引（自动排序；非法集合 raise ValueError）。"""
        try:
            S = tuple(int(k) for k in sorted(int(x) for x in set_tuple))
        except (TypeError, ValueError):
            raise ValueError(f"cannot parse active set from {set_tuple!r}")
        if (
            len(S) != self.active_set_size
            or len(set(S)) != self.active_set_size
            or any((k < 0) or (k >= self.K) for k in S)
        ):
            raise ValueError(
                f"active set {set_tuple!r} invalid: need "
                f"{self.active_set_size} distinct users in 0..{self.K - 1}"
            )
        i = self._set_index_map.get(S)
        if i is None:  # 理论不可达（所有升序去重组合都在表内）
            raise ValueError(f"active set {S!r} not in ACTIVE_SETS")
        return i

    def set_of(self, set_idx):
        """索引（或集合）→ 活跃集 tuple。"""
        return self.ACTIVE_SETS[self._resolve_set_idx(set_idx)]

    def _resolve_set_idx(self, set_idx) -> int:
        """set_idx：int 索引 / tuple,list 活跃集 → 合法索引 int（越界 raise）。"""
        if isinstance(set_idx, (tuple, list)):
            return self.set_index(tuple(set_idx))
        if isinstance(set_idx, np.ndarray):
            if set_idx.ndim != 1 or set_idx.size != self.active_set_size:
                raise ValueError("array set_idx must be a 1-D active set vector")
            return self.set_index(tuple(set_idx))
        if isinstance(set_idx, (int, np.integer)):
            i = int(set_idx)
        else:
            try:
                f = float(set_idx)
            except (TypeError, ValueError):
                raise ValueError(f"unsupported set_idx {set_idx!r}")
            if not float(f).is_integer():
                raise ValueError(
                    "set_idx must be an integer active-set index "
                    f"0..{self.n_active_sets - 1}, got {set_idx!r}"
                )
            i = int(f)
        if not (0 <= i < self.n_active_sets):
            raise ValueError(
                f"set_idx {i} out of range 0..{self.n_active_sets - 1} "
                f"(K={self.K}, M={self.M}, C({self.K},{self.M})="
                f"{self.n_active_sets})"
            )
        return i

    def _clip_p_c(self, p_c) -> float:
        try:
            f = float(p_c)
        except (TypeError, ValueError):
            raise ValueError(f"unsupported p_c {p_c!r}")
        if not np.isfinite(f):
            raise ValueError("p_c must be finite")
        return float(np.clip(f, PC_MIN, PC_MAX))

    # ---------------------------------------------------------- for_eval
    @classmethod
    def for_evaluation(
        cls,
        spec: CellSpec | None = None,
        dyn: TaskZFConfig | TaskDynamicConfig | None = None,
        **kwargs,
    ) -> "TaskZFEnv":
        """评估种子约定（与 TaskDynamicEnv 相同）：7000/2700000/3700000。"""
        kw = dict(
            env_seed_base=EVAL_ENV_SEED_BASE,
            h_seed_base=EVAL_H_SEED_BASE,
            arrival_seed_base=EVAL_ARRIVAL_SEED_BASE,
        )
        kw.update(kwargs)
        return cls(spec=spec, dyn=dyn, **kw)

    # ------------------------------------------------------------- step
    def correlation(self):
        from scipy.special import j0
        delay = self.dyn.csi_delay_ms
        if not 0 <= delay <= self.dyn.slot_ms or not self.dyn.carrier_ghz > 0:
            raise ValueError("Invalid CSI delay or carrier")
        doppler = self.speed / 3.6 * self.dyn.carrier_ghz * 1e9 / 299792458
        return float(j0(2 * np.pi * doppler * delay * 1e-3))

    def make_episode(self, idx):
        ctx = super().make_episode(idx)
        ctx["aging_rng"] = np.random.default_rng([self.h_seed_base + int(idx), 913])
        ctx["corr"] = self.correlation()
        if self.dyn.road_los_db is not None:
            geometry = SemanticEnvironment(load_v2_config(), seed=self.env_seed_base + int(idx))
            geometry.channel.reset(self.K, self.speed)
            ring = geometry.channel.pos
            distance = np.linalg.norm(ring, axis=1)
            lane_rng = np.random.default_rng([self.env_seed_base + int(idx), 93])
            lateral = lane_rng.choice((10., 13.5), size=self.K)
            longitudinal = np.copysign(np.sqrt(distance**2 - lateral**2 - 6.**2), ring[:, 0])
            direction = longitudinal / distance
            # Four-antenna default uses a half-wavelength ULA parallel to the road.
            phase = np.pi * direction[:, None] * np.arange(self.M)
            phase -= (2 * np.pi * self.dyn.carrier_ghz * 1e9 / 299792458) * distance[:, None]
            ctx["road_los"] = np.exp(1j * phase) / np.sqrt(self.M)
            if self.calibrated:
                # Stationary latent CN(0,I/M) scatter, independent of Poisson arrivals.
                ctx["scatter_rng"] = np.random.default_rng([self.h_seed_base + int(idx), 716])
                self._update_scatter(ctx, initial=True)
            self._apply_road_direction(ctx)
            ctx["state"] = self.state_of(ctx)
        return ctx

    def _apply_road_direction(self, ctx):
        ctx["scatter_h"] = ctx["h"]
        scatter = ctx["scatter_h"] / np.sqrt(ctx["g0"])[:, None]
        mixed = scatter + 10**(self.dyn.road_los_db / 20) * ctx["road_los"]
        norm = np.maximum(np.linalg.norm(mixed, axis=1, keepdims=True), 1e-30)
        ctx["h"] = np.sqrt(ctx["g0"])[:, None] * mixed / norm
        ctx["mrt"], ctx["rzf"] = unit_directions(ctx["h"])

    def _update_scatter(self, ctx, initial=False):
        rng = ctx["scatter_rng"]
        shape = (self.K, self.M)
        z = (rng.normal(size=shape) + 1j*rng.normal(size=shape)) / np.sqrt(2*self.M)
        if not initial:
            alpha = self.dyn.channel_rho
            z = alpha * ctx["latent_scatter"] + np.sqrt(1-alpha**2) * z
        ctx["latent_scatter"] = z
        ctx["h"] = z * np.sqrt(ctx["g0"])[:, None]

    def _evolve_channel(self, ctx):
        if self.calibrated:
            self._update_scatter(ctx)
            self._apply_road_direction(ctx)
            return
        if "road_los" in ctx:
            ctx["h"] = ctx["scatter_h"]
        super()._evolve_channel(ctx)
        if "road_los" in ctx:
            self._apply_road_direction(ctx)

    def processing_power(self, rho, active_set):
        if self.calibrated:
            return self.p.p0 * float(self.p.load(rho[list(active_set)]).sum())
        return semantic_solver.pcomp_b(self.p, rho, self.spec.kappa, self.spec.rho_c)

    def plan_rates(self, ctx, W, rho, active_set):
        """Finalize W's common beam in place and plan tasks from CSIT alone."""
        corr = ctx["corr"]
        error_variance = (1 - corr**2) * ctx["g0"] / self.M
        powers = np.sum(np.abs(W)**2, axis=1)
        predicted = corr * ctx["h"]
        common_noise = 1 + error_variance * powers.sum()
        private_noise = 1 + error_variance * powers[1:].sum()
        group = np.asarray(active_set, dtype=int) if self.dyn.scheduled_common else np.arange(self.K)
        members = np.zeros(self.K, dtype=bool)
        members[group] = True
        # Private beams and the reserved common power are identical for all.
        power = np.linalg.norm(W[0])
        if power > 0:
            mrt = ctx["mrt"][group]
            weighted = (np.sqrt(ctx["g0"][group])[:, None] * mrt).sum(axis=0)
            candidates = np.vstack((weighted, mrt.sum(axis=0), mrt))
            candidates /= np.maximum(np.linalg.norm(candidates, axis=1, keepdims=True), 1e-30)
            interference = common_noise + (np.abs(predicted.conj() @ W[1:].T)**2).sum(axis=1)
            gain = np.abs(predicted.conj() @ candidates.T)**2 / interference[:, None]
            W[0] = power * candidates[gain[group].min(axis=0).argmax()]
        gains = np.abs(predicted.conj() @ W.T)**2
        private_sum = gains[:, 1:].sum(axis=1)
        own = np.diag(gains[:, 1:])
        common_rates = self.p.B_hz * np.log2(1 + gains[:, 0] / (common_noise + private_sum))
        private_interference = np.maximum(private_sum - own, 0.)
        private = self.p.B_hz * np.log2(1 + own / (private_noise + private_interference))
        unit = rho * self.task_sem_bits / self.dyn.slot_s
        budget = float(common_rates[group].min())
        common = np.zeros(self.K)
        demand = np.zeros(self.K, dtype=int)
        urgent = np.zeros_like(demand)
        for k, queue in enumerate(ctx["queues"]):
            for arrival, count in queue:
                left = self.dyn.deadline_slots - (ctx["t"] - arrival)
                if left > 0:
                    demand[k] += count
                    if left == 1:
                        urgent[k] += count
        complete = np.floor(private / unit + 1e-9).astype(int)
        while budget > 0:
            gap = (complete + 1) * unit - private - common
            eligible = members & (complete < demand) & (gap <= budget)
            if not eligible.any():
                break
            priority = demand - complete + 2 * np.maximum(urgent - complete, 0)
            k = np.argmax(np.where(eligible, priority / gap, -1))
            common[k] += gap[k]
            budget -= gap[k]
            complete[k] += 1
        if power > 0 and not common.any():
            W[:], _ = build_zf_beams(
                ctx["h"], ctx["g0"], ctx["mrt"], active_set, 0.,
                float(powers.sum()), waterfill=self.waterfill,
                regularization=self.dyn.rzf_regularization,
            )
            return self.plan_rates(ctx, W, rho, active_set)
        # Encode only the private bits needed by the scheduled complete tasks.
        planned_private = np.maximum(np.minimum(complete, demand) * unit - common, 0.)
        ev = dict(a=common, r_p=planned_private, predicted_private=private,
                  r_c=common_rates, r_0c=float(common_rates[group].min()), members=members,
                  c=(planned_private + common) / rho)
        # Planning metadata used by the candidate scoring path.
        power_ok = powers.sum() + self.processing_power(rho, active_set) <= self.p.P_max + 1e-9
        ev.update(power_ok=bool(power_ok), a_feasible=True, feasible=bool(power_ok),
                  sum_c_mbps=float(ev["c"].sum() / 1e6))
        return ev

    def deliver(self, ctx, W, rho, active_set):
        plan = self.plan_rates(ctx, W, rho, active_set)
        corr = ctx["corr"]
        rng = ctx["aging_rng"]
        noise = rng.normal(size=W[1:].shape) + 1j * rng.normal(size=W[1:].shape)
        scale = np.sqrt((1 - corr**2) * ctx["g0"] / (2 * self.M))
        actual = corr * ctx["h"] + scale[:, None] * noise
        ev = evaluate(actual, W, rho, self.p, self.spec)
        if self.calibrated:
            # The static evaluator charges all users; only scheduled codecs run here.
            comp = self.processing_power(rho, active_set)
            total = comp + ev["tx_power"]
            ok = total <= self.p.P_max + 1e-9
            ev.update(P_comp=comp, power_used=total, power_ok=ok, feasible=ok and ev["a_feasible"])
        ev["physical_private"] = ev["r_p"]
        ev["common_db"] = 10 * np.log10(np.maximum(np.exp2(ev["r_c"] / self.p.B_hz) - 1, 1e-12))
        # Common codeword must be decoded locally before SIC.
        planned = plan["a"].sum()
        members = plan["members"]
        ev["r_0c"] = float(ev["r_c"][members].min())
        sic = ~members | (ev["r_c"] + 1e-6 >= planned)
        ev["plan"] = plan
        ev["sic"] = sic
        ok = sic & (ev["r_p"] + 1e-6 >= plan["r_p"])
        ev["r_p"] = np.where(ok, plan["r_p"], 0.)
        ev["a"] = np.where(sic, plan["a"], 0.)
        ev["c"] = (ev["r_p"] + ev["a"]) / rho
        return ev

    def step_ctx_zf(self, ctx: dict, set_idx, rho, p_c):
        """执行一步（核心动作接口）。

        set_idx：int 0..n_active_sets-1 或 tuple/list 活跃集；
        rho：整数档位 0..6（K,）或连续 rho（K,，自动取整档），作用于全部
             K 个用户（同 TaskDynamicEnv 约定）；
        p_c：公共流功率占比，clip 到 [0, 0.95]。
        """
        spec, p = self.spec, self.p
        S = self.ACTIVE_SETS[self._resolve_set_idx(set_idx)]
        rho_level, rho_vals = self.resolve_rho_levels(rho)
        Pcomp = self.processing_power(rho_vals, S)
        Ptx = max(float(p.P_max) - float(Pcomp), 1e-9)
        p_c_used = self._clip_p_c(p_c)
        W, _ = build_zf_beams(
            ctx["h"],
            ctx["g0"],
            ctx["mrt"],
            S,
            p_c_used,
            Ptx,
            waterfill=self.waterfill,
            regularization=self.dyn.rzf_regularization,
        )
        ev = self.deliver(ctx, W, rho_vals, S)
        r, info, ctx, done = self._finish_ctx(
            ctx, rho_level, rho_vals, float(Pcomp), W, ev, p_c_action=p_c_used
        )
        # ---- ZF 专属 info 字段（在 task_env 全部字段之上）----
        act_idx = list(S)
        gamma_active_db = np.asarray(info["gamma_private_db"], dtype=float)[
            act_idx
        ].copy()
        info.update(
            {
                "active_set": tuple(S),
                "set_idx": self._set_index_map[tuple(S)],
                "p_c": float(info["pcf_actual"]),
                "gamma_active_db": gamma_active_db,
                "frac_gamma_gt_0dB_active": float(
                    np.mean(gamma_active_db > 0.0)
                ),
                "waterfill_powers": np.sum(np.abs(W[1 + np.asarray(S)])**2, axis=1),
            }
        )
        return r, info, ctx, done

    def step_ctx_set(self, ctx: dict, set_idx, rho_levels, p_c):
        """显式整数档位接口（rho_level ∈ {0..6}^K，标量广播到全部用户）。"""
        lv = np.asarray(rho_levels)
        if lv.ndim == 0:
            lv = np.full((self.K,), lv.item())
        lv = lv.reshape(-1)
        if lv.size != self.K:
            raise ValueError(f"rho_levels size {lv.size} != K={self.K}")
        if not np.issubdtype(lv.dtype, np.integer):
            if np.all(np.equal(np.mod(lv.astype(float), 1.0), 0.0)):
                lv = lv.astype(np.int64)
            else:
                raise ValueError("rho_levels must be integer indices 0..6")
        return self.step_ctx_zf(ctx, set_idx, lv.astype(np.int64), p_c)

    def act(self, ctx: dict | None, set_action: dict):
        """便捷接口：set_action = dict(set_idx=..., rho=..., p_c=...)。

        set_idx 必填；rho 缺省 0（全部用户档位 0）；p_c 缺省 0.2。
        ctx=None 时自动开新 episode。
        """
        if ctx is None:
            ctx = self.new_episode()
        if not isinstance(set_action, dict):
            raise TypeError(
                "set_action must be a dict with keys set_idx / rho / p_c, got "
                f"{type(set_action).__name__}"
            )
        if "set_idx" not in set_action:
            raise ValueError("set_action must contain 'set_idx'")
        set_idx = set_action["set_idx"]
        rho = set_action.get("rho", 0)
        p_c = set_action.get("p_c", 0.2)
        return self.step_ctx_zf(ctx, set_idx, rho, p_c)

    # ---- 旧 MRT/RZF 下层接口禁用（防误用动作族）----
    def step_ctx(self, ctx, rho, p_c, beta, alpha_mix, mix, residual=None):
        raise NotImplementedError(
            "TaskZFEnv uses closed-form ZF active-set beams; use "
            "step_ctx_zf(ctx, set_idx, rho, p_c) / step_ctx_set / act"
        )

    def step_ctx_levels(self, ctx, rho_level, p_c, beta, alpha_mix, mix):
        raise NotImplementedError(
            "TaskZFEnv uses closed-form ZF active-set beams; use "
            "step_ctx_set(ctx, set_idx, rho_levels, p_c)"
        )

    def step_ctx_rho(self, ctx, rho, p_c, beta, alpha_mix, mix):
        raise NotImplementedError(
            "TaskZFEnv uses closed-form ZF active-set beams; use "
            "step_ctx_zf(ctx, set_idx, rho, p_c)"
        )

    # ---------------------------------------------------------- describe
    def describe(self) -> dict:
        d = super().describe()
        d.update(
            {
                "env_type": "TaskZFEnv",
                "lower_action": (
                    "closed-form ZF active set: set_idx (0..n_active_sets-1) "
                    "+ p_c in [0, 0.95]; rho shared with TaskDynamicEnv "
                    "(int level 0..6 or continuous snapped), applied to all "
                    "K users"
                ),
                "n_active_sets": int(self.n_active_sets),
                "active_set_size": int(self.active_set_size),
                "waterfill": bool(self.waterfill),
                "p_c_range": [PC_MIN, PC_MAX],
                "active_sets": [list(s) for s in self.ACTIVE_SETS],
            }
        )
        return d


# --------------------------------------------------------------------------
# 评估辅助（与 task_env 的 collect_episode / evaluate_fixed_action 同构）
# --------------------------------------------------------------------------
def collect_episode_zf(env: TaskZFEnv, ctx: dict, policy_fn):
    """跑完一个 episode。policy_fn(ctx) -> dict(set_idx=..., rho=..., p_c=...)。"""
    total_r = 0.0
    rows = []
    while True:
        actd = policy_fn(ctx)
        r, info, ctx, done = env.step_ctx_zf(
            ctx, actd["set_idx"], actd["rho"], actd["p_c"]
        )
        total_r += r
        rows.append(info)
        if done:
            break
    return finalize_episode(env, ctx, rows, total_r)


def evaluate_fixed_action_zf(
    env: TaskZFEnv,
    set_idx,
    rho_action,
    p_c: float = 0.2,
    indices=None,
    keep_rows: bool = False,
):
    """固定动作评估：set_idx（索引或集合）+ rho（档位或连续）+ p_c。

    返回 (results, summary)，口径与 task_env.evaluate_fixed_action 相同。
    """
    if indices is None:
        indices = [0]

    def _policy(_ctx):
        return {"set_idx": set_idx, "rho": rho_action, "p_c": p_c}

    results = []
    for i in indices:
        ctx = env.make_episode(i)
        res = collect_episode_zf(env, ctx, _policy)
        if not keep_rows:
            res = {k: v for k, v in res.items() if k != "rows"}
        results.append(res)
    return results, summarize_episodes(results)
