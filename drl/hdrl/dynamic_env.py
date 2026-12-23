# -*- coding: utf-8 -*-
"""hdrl.dynamic_env —— 多时隙语义 URLLC 动态环境。

在原有单时隙 RSMA-B 模型上只增加三件事：
  1. 时隙长度 slot_ms，episode 长度 T；
  2. 时变信道：信道方向按一阶 AR(1) 演化，大尺度 g0 在一个 episode 内固定；
  3. 每用户随机到达、有限队列与截止期：到达按 slot 粒度 Poisson 生成，
     队首按 FIFO 服务，超过 deadline_slots 仍未送完的剩余量记为超时丢弃。

语义容量仍由只读的 code/src 语义求解器（RSMA-B）精确计算；每一步的
$(\rho,p_c,\beta,\alpha,\gamma)$ 仍使用 hdrl.env 中的固定可微变换。
奖励为
    served_rate/1000 − drop_penalty*dropped_rate/1000 − infeasible_penalty
    − backlog_penalty*queue_Mbit（含终止时队尾）
本文件不做 SCA 精修；所有策略（DRL 或启发式）都直接产生动作。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .common import (
    CellSpec,
    build_params,
    evaluate,
    make_channel,
    semantic_solver,
    unit_directions,
)
from .env import build_W, feats_of


@dataclass
class DynamicConfig:
    T: int = 20
    slot_ms: float = 0.5
    channel_rho: float = 0.8
    arrival_mean_mbps: float = 160.0
    arrival_granularity_mbit: float = 0.001
    deadline_slots: int = 4
    queue_cap_mbit: float = 2.0
    queue_scale_mbit: float = 0.25
    served_scale_mbps: float = 1000.0
    drop_penalty: float = 2.0
    infeasible_penalty: float = 0.75
    backlog_penalty: float = 0.02
    terminal_backlog_penalty: float = 0.05
    comp_penalty: float = 0.0
    deadline_buckets: int = 0
    weights: dict = field(default_factory=dict)

    @property
    def slot_s(self) -> float:
        return float(self.slot_ms) * 1.0e-3

    @property
    def arrival_mean_mbit(self) -> float:
        return float(self.arrival_mean_mbps) * self.slot_s


class DynamicURLLCEnv:
    """无状态接口（context 为可变字典），便于批量并行采样多个 episode。"""

    def __init__(
        self,
        spec: CellSpec,
        dyn: DynamicConfig | None = None,
        speed_kmh: float = 50.0,
        env_seed_base: int = 20000,
        h_seed_base: int = 2100000,
        arrival_seed_base: int = 3000000,
        obs_mode: str = "v1",
        beam_residual_scale: float = 0.0,
    ):
        self.spec = spec
        self.K = int(spec.K)
        self.M = int(spec.M)
        self.dyn = dyn or DynamicConfig()
        self.speed = float(speed_kmh)
        self.env_seed_base = int(env_seed_base)
        self.h_seed_base = int(h_seed_base)
        self.arrival_seed_base = int(arrival_seed_base)
        self.obs_mode = obs_mode
        self.beam_residual_scale = float(beam_residual_scale)
        self.p = build_params(spec)
        base = feats_of(
            np.ones(spec.K), np.ones((spec.K, spec.M), complex), np.eye(spec.K, spec.M),
            spec, obs_mode,
        )
        self.base_user_dim = (base.size - 5) // spec.K
        self.deadline_buckets = max(int(self.dyn.deadline_buckets), 0)
        self.user_dim = self.base_user_dim + 2 + self.deadline_buckets
        self.state_dim = self.user_dim * spec.K + 5
        self.lower_in_dim = self.state_dim + spec.K
        self.upper_dim = spec.K
        self.n_res_dims = (
            2 * (spec.K + 1) * spec.M if self.beam_residual_scale != 0.0 else 0
        )
        self.lower_dim = 1 + 3 * spec.K + self.n_res_dims

    # ---------------- episode ----------------
    def _arrivals(self, ctx):
        d = self.dyn
        mean_mbit = d.arrival_mean_mbit
        gran = float(d.arrival_granularity_mbit)
        lam = max(mean_mbit / max(gran, 1e-12), 0.0)
        samples = ctx["rng"].poisson(lam, size=self.spec.K).astype(float) * gran
        ctx["arrived_mbit"] = float(np.sum(samples))
        ctx["arrived_vec"] = samples.copy()
        ctx["arrived_user"] += samples
        ctx["arrivals"].append(samples)
        for k in range(self.spec.K):
            if samples[k] > 0:
                ctx["queues"][k].append([ctx["t"], float(samples[k])])
            ctx["queue_total"] += float(samples[k])
        # 队列容量上限：超出部分从最新到达的尾部丢弃并计为溢出
        if ctx["queue_total"] > d.queue_cap_mbit:
            overflow = ctx["queue_total"] - d.queue_cap_mbit
            ctx["queue_total"] -= overflow
            remain = overflow
            for k in range(self.spec.K - 1, -1, -1):
                dq = ctx["queues"][k]
                while remain > 1e-15 and dq:
                    age, amount = dq[-1]
                    take = min(amount, remain)
                    amount -= take
                    remain -= take
                    ctx["pending_drop_vec"][k] += take
                    if amount <= 1e-15:
                        dq.pop()
                    else:
                        dq[-1][1] = amount
                        break

    def _evolve_channel(self, ctx):
        d = self.dyn
        rho = float(d.channel_rho)
        g = np.asarray(ctx["h"], dtype=complex)
        scale = np.sqrt(np.maximum(ctx["g0"], 1e-30))
        u = g / scale[:, None]
        z = (ctx["rng"].normal(size=u.shape) + 1j * ctx["rng"].normal(size=u.shape)) / np.sqrt(2.0)
        u = rho * u + np.sqrt(max(1.0 - rho * rho, 0.0)) * z
        u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-30)
        ctx["h"] = (u * scale[:, None]).astype(complex)
        ctx["mrt"], ctx["rzf"] = unit_directions(ctx["h"])

    def make_episode(self, idx: int) -> dict:
        i = int(idx)
        g0, h, p = make_channel(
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
            "p": p,
            "rng": np.random.default_rng(self.arrival_seed_base + i),
            "queues": [deque() for _ in range(self.spec.K)],
            "queue_total": 0.0,
            "arrivals": [],
            "arrived_mbit": 0.0,
            "served_mbit": 0.0,
            "dropped_mbit": 0.0,
            "arrived_vec": np.zeros(self.spec.K, dtype=float),
            "arrived_user": np.zeros(self.spec.K, dtype=float),
            "served_user": np.zeros(self.spec.K, dtype=float),
            "dropped_user": np.zeros(self.spec.K, dtype=float),
            "pending_drop_vec": np.zeros(self.spec.K, dtype=float),
            "feasible_steps": 0,
            "infeasible_steps": 0,
            "deadline_miss_events": 0,
            "power_comp_sum": 0.0,
        }
        self._arrivals(ctx)
        ctx["state"] = self.state_of(ctx)
        return ctx

    def new_episode(self, idx: int | None = None) -> dict:
        if idx is None:
            idx = getattr(self, "_n", 0)
            self._n = idx + 1
        return self.make_episode(idx)

    # ---------------- state ----------------
    def _age_and_queue(self, ctx):
        d = self.dyn
        q = np.zeros(self.spec.K, dtype=float)
        age = np.zeros(self.spec.K, dtype=float)
        for k in range(self.spec.K):
            dq = ctx["queues"][k]
            q[k] = sum(float(x[1]) for x in dq)
            if dq:
                age[k] = float(ctx["t"] - dq[0][0])
        return q, age

    def state_of(self, ctx) -> np.ndarray:
        base = feats_of(ctx["g0"], ctx["h"], ctx["mrt"], self.spec, self.obs_mode)
        raw = base[: self.spec.K * self.base_user_dim].reshape(
            self.spec.K, self.base_user_dim
        )
        q, age = self._age_and_queue(ctx)
        qn = np.log1p(q / max(float(self.dyn.queue_scale_mbit), 1e-12))[:, None]
        an = np.clip(age / max(float(self.dyn.deadline_slots), 1.0), 0.0, 1.0)[:, None]
        parts = [raw, qn, an]
        if self.deadline_buckets > 0:
            D = self.deadline_buckets
            buckets = np.zeros((self.spec.K, D), dtype=float)
            for k in range(self.spec.K):
                for arr_t, amount in ctx["queues"][k]:
                    rem = D - (ctx["t"] - int(arr_t))
                    if rem >= 1:
                        buckets[k, min(rem, D) - 1] += float(amount)
            bn = np.log1p(buckets / max(float(self.dyn.queue_scale_mbit), 1e-12))
            parts.append(bn)
        return np.concatenate(
            [np.concatenate(parts, axis=1).reshape(-1), base[-5:]]
        ).astype(np.float32)

    def lower_obs(self, ctx, rho) -> np.ndarray:
        return np.concatenate([ctx["state"], np.asarray(rho, dtype=np.float32)]).astype(
            np.float32
        )

    # ---------------- execute action ----------------
    def step_ctx(self, ctx: dict, rho, p_c, beta, alpha_mix, mix, residual=None):
        spec, p, d = self.spec, self.p, self.dyn
        rho = np.asarray(rho, dtype=float).reshape(-1)
        Pcomp = semantic_solver.pcomp_b(p, rho, float(spec.kappa), float(spec.rho_c))
        Ptx = max(float(p.P_max) - float(Pcomp), 1e-9)
        W = build_W(
            ctx["mrt"], ctx["rzf"], p_c, beta, alpha_mix, mix, Ptx,
            residual=residual, residual_scale=self.beam_residual_scale,
        )
        ev = evaluate(ctx["h"], W, rho, p, spec)
        return self._finish_ctx(ctx, rho, float(Pcomp), W, ev)

    def step_ctx_w(self, ctx: dict, rho, W):
        """Evaluate an arbitrary-beam solution (e.g. per-slot myopic SCA)."""
        spec = self.spec
        rho = np.asarray(rho, dtype=float).reshape(-1)
        W = np.asarray(W, dtype=complex)
        Pcomp = float(semantic_solver.pcomp_b(self.p, rho, float(spec.kappa), float(spec.rho_c)))
        ev = evaluate(ctx["h"], W, rho, self.p, spec)
        return self._finish_ctx(ctx, rho, Pcomp, W, ev)

    def _finish_ctx(self, ctx: dict, rho, Pcomp, W, ev):
        spec, p, d = self.spec, self.p, self.dyn
        feasible = bool(ev.get("feasible", False))
        c_vec = np.maximum(np.asarray(ev.get("c", np.zeros(spec.K)), dtype=float), 0.0)
        served_vec = np.zeros(spec.K, dtype=float)
        served_mbit = 0.0
        dropped_vec = ctx["pending_drop_vec"].copy()
        ctx["pending_drop_vec"][:] = 0.0
        dropped_mbit = float(np.sum(dropped_vec))
        miss_events = 0
        # 超时：到达于 t0 的包只能在 t0,...,t0+D-1 内服务；在第 t0+D
        # 时隙开始前若仍未完成，则剩余部分丢弃并记一次超时。
        for k in range(spec.K):
            dq = ctx["queues"][k]
            while dq and (ctx["t"] - dq[0][0]) >= d.deadline_slots:
                _, amount = dq.popleft()
                dropped_vec[k] += float(amount)
                dropped_mbit += float(amount)
                ctx["queue_total"] -= float(amount)
                miss_events += 1
        if feasible:
            ctx["feasible_steps"] += 1
            cap_all = c_vec * d.slot_s / 1.0e6  # Mbps * s = Mbit
            for k in range(spec.K):
                cap = float(cap_all[k])
                dq = ctx["queues"][k]
                while cap > 1e-15 and dq:
                    age, amount = dq[0]
                    take = min(float(amount), cap)
                    amount -= take
                    cap -= take
                    served_mbit += take
                    served_vec[k] += take
                    ctx["queue_total"] -= take
                    if amount <= 1e-15:
                        dq.popleft()
                    else:
                        dq[0][1] = amount
                        break
        else:
            ctx["infeasible_steps"] += 1
        if ctx["queue_total"] < 0 and ctx["queue_total"] > -1e-9:
            ctx["queue_total"] = 0.0
        ctx["served_mbit"] += served_mbit
        ctx["dropped_mbit"] += dropped_mbit
        ctx["served_user"] += served_vec
        ctx["dropped_user"] += dropped_vec
        ctx["deadline_miss_events"] += miss_events
        ctx["power_comp_sum"] += float(Pcomp)

        served_rate = served_mbit / d.slot_s
        dropped_rate = dropped_mbit / d.slot_s
        r = served_rate / d.served_scale_mbps
        r -= d.drop_penalty * dropped_rate / d.served_scale_mbps
        if not feasible:
            r -= d.infeasible_penalty
        r -= d.backlog_penalty * ctx["queue_total"]
        r -= float(d.comp_penalty) * float(Pcomp) / max(float(p.P_max), 1e-30)
        done = (ctx["t"] + 1) >= int(d.T)
        if done:
            r -= d.terminal_backlog_penalty * ctx["queue_total"]

        info = {
            "served_mbit": served_mbit,
            "served_rate_mbps": served_rate,
            "dropped_mbit": dropped_mbit,
            "dropped_rate_mbps": dropped_rate,
            "served_vec_mbit": served_vec,
            "dropped_vec_mbit": dropped_vec,
            "arrived_vec_mbit": ctx["arrived_vec"].copy(),
            "feasible": feasible,
            "pcf": float(ev.get("p_c", 0.0)) / max(float(ev.get("tx_power", 1e-30)), 1e-30),
            "rho_mean": float(np.mean(rho)),
            "P_comp_w": float(Pcomp),
            "queue_total": float(ctx["queue_total"]),
            "queue_vec_mbit": np.array([sum(x[1] for x in dq) for dq in ctx["queues"]]),
            "deadline_miss_events": int(miss_events),
            "arrived_mbit": ctx["arrived_mbit"],
        }
        ctx["t"] += 1
        if not done:
            self._evolve_channel(ctx)
            self._arrivals(ctx)
            ctx["state"] = self.state_of(ctx)
        return float(r), info, ctx, done


def collect_episode(env: DynamicURLLCEnv, ctx: dict, policy_fn):
    """Run one episode with policy_fn(ctx) -> decoded action dict. Returns metrics."""
    total_r = 0.0
    rows = []
    while True:
        act = policy_fn(ctx)
        r, info, ctx, done = env.step_ctx(ctx, **act)
        total_r += r
        rows.append(info)
        if done:
            break
    arrived = sum(x["arrived_mbit"] for x in rows)
    served = sum(x["served_mbit"] for x in rows)
    dropped = sum(x["dropped_mbit"] for x in rows)
    arrived_user = np.sum([x["arrived_vec_mbit"] for x in rows], axis=0)
    dropped_user = np.sum([x["dropped_vec_mbit"] for x in rows], axis=0)
    drop_user = dropped_user / np.maximum(arrived_user, 1e-12)
    return {
        "reward": float(total_r),
        "served_mbps": float(served / (env.dyn.T * env.dyn.slot_s)),
        "dropped_mbps": float(dropped / (env.dyn.T * env.dyn.slot_s)),
        "delivered_ratio": float(served / max(arrived, 1e-12)),
        "drop_ratio": float(dropped / max(arrived, 1e-12)),
        "drop_ratio_max_user": float(np.max(drop_user)) if len(drop_user) else 0.0,
        "drop_ratio_users": [float(v) for v in drop_user],
        "mean_queue": float(np.mean([x["queue_total"] for x in rows])),
        "feasible_steps": int(sum(1 for x in rows if x["feasible"])),
        "T": int(env.dyn.T),
        "rows": rows,
    }
