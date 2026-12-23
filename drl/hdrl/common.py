# -*- coding: utf-8 -*-
"""hdrl.common —— DRL 侧与 v2的只读桥接层。

原则（用户要求）：**零修改复用** code/src 的模型与评估器，本包只 import、不写。
所有模型参数（f_PG 分段、η_max 参数化、c_min、κ/s̄ 口径）与信道生成协议
均与 code/scripts/exp_kappa.py 逐位一致，保证 DRL 与 SCA 专家同口径可比。

评估信道协议（与 exp_kappa._run_seed 完全一致）：
    cfg = load_config("configs/v2x_los.yaml"); cfg.scenario.n_antennas = M
    env = SemanticEnvironment(cfg, seed=seed); env.p = p; env.reset(K, 50.0)
    g0 = env.channel.snr_linear(1.0)
    h  = make_channel(g0, rng=default_rng(H_SEED_BASE + seed*100 + K*10 + M), M=M)
"""

from __future__ import annotations

import copy
import os
import sys
from dataclasses import dataclass

import numpy as np

# ---- 只读挂载 v2的 code/（不写 v2任何文件）----
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CODE = os.path.join(_ROOT, "code")
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from src import load_config  # noqa: E402  (v2code/src)
from src.model import SystemParams  # noqa: E402
from src.environment import SemanticEnvironment  # noqa: E402
from src import beamforming  # noqa: E402
from src import semantic_solver  # noqa: E402
from src.solver_common import PG_C, PG_A, PC_INITS, RZF_REG  # noqa: E402

CONFIG_NAME = "configs/v2x_los.yaml"
C_MIN = 5.0e6  # 与 v2一致
H_SEED_BASE = 20261220  # 评估信道 h 种子基数（exp_kappa 同款）
TRAIN_ENV_SEED_BASE = 5000  # 训练 env 种子（避开评估 3000-3023 / holdout 4000-4023）
TRAIN_H_SEED_BASE = 710000  # 训练 h 种子（完全独立的种子空间）
VAL_ENV_SEED_BASE = 6000  # 验证 env 种子
VAL_H_SEED_BASE = 800000  # 验证 h 种子
RHO_C_FIXED = 0.25  # 共享流压缩比（v2固定值，不学习）

_CFG_CACHE = None


def load_v2_config():
    global _CFG_CACHE
    if _CFG_CACHE is None:
        _CFG_CACHE = load_config(CONFIG_NAME)
    return _CFG_CACHE


@dataclass
class CellSpec:
    """一个实验格（与 v2exp_kappa 的任务定义一致）。"""

    K: int = 8
    M: int = 4
    eta: float = 0.6
    kappa: float = 0.5
    s_bar: float = 5.0e7
    rho_c: float = RHO_C_FIXED

    @property
    def tag(self) -> str:
        return (
            f"K{self.K}M{self.M}eta{self.eta:g}k{self.kappa:g}"
            f"s{int(round(self.s_bar / 1e6))}M"
        )


def build_params(spec: CellSpec) -> SystemParams:
    """η_max 参数化（与 exp_kappa._run_seed 相同的 SystemParams 构造）。"""
    f_min = float(
        SystemParams(C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=spec.M).load(
            np.array([0.25])
        )[0]
    )
    p0 = float(spec.eta) / (spec.K * f_min)
    return SystemParams(p0=p0, C=PG_C, A=PG_A, rho_min=0.25, c_min=C_MIN, M=spec.M)


def make_channel(env_seed: int, h_seed: int, spec: CellSpec, speed_kmh: float = 50.0):
    """按 v2协议生成一次信道。"""
    cfg = copy.deepcopy(load_v2_config())
    cfg["scenario"]["n_antennas"] = int(spec.M)
    p = build_params(spec)
    env = SemanticEnvironment(cfg, seed=int(env_seed))
    env.p = p
    env.reset(int(spec.K), float(speed_kmh))
    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
    h = beamforming.make_channel(g0, rng=np.random.default_rng(int(h_seed)), M=spec.M)
    return g0, h, p


def eval_channel(seed: int, spec: CellSpec, speed_kmh: float = 50.0):
    """评估信道：与 exp_kappa._run_seed 逐位一致（同 env seed、同 h 种子公式）。"""
    h_seed = H_SEED_BASE + int(seed) * 100 + spec.K * 10 + spec.M
    return make_channel(int(seed), h_seed, spec, speed_kmh)


def unit_directions(h: np.ndarray):
    """(mrt, rzf)：每行归一的 MRT 方向与 RZF 方向，形状 (K,M)。

    RZF 与 v2的 _rzf_priv 同正则（RZF_REG、迹归一）。
    """
    h = np.asarray(h, dtype=complex)
    K = h.shape[0]
    hn = np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-30)
    mrt = h / hn
    G = h @ h.conj().T + RZF_REG * np.trace(h @ h.conj().T).real / K * np.eye(K)
    V = h.conj().T @ np.linalg.inv(G)
    rzf = V.T
    rzf = rzf / np.maximum(np.linalg.norm(rzf, axis=1, keepdims=True), 1e-30)
    return mrt, rzf


def build_W(
    mrt, rzf, p_c, beta, alpha_mix, mix, Ptx, residual=None, residual_scale: float = 0.0
):
    """动作 → 波束 (K+1, M)。

    p_c       ∈ [0, 0.95]  公共流功率占比
    beta      (K,) softmax 私有流功率分配（和为 1）
    alpha_mix (K,) softmax 公共波束 MRT 方向凸组合权重
    mix       (K,) sigmoid  每用户 MRT↔RZF 方向插值
    residual  (K+1,M) complex 可选：对每个归一化方向的复数残差修正
              （2026-12-22 下午扩展：动作空间由 MRT/RZF 混合子空间逐步放开；
               初始/旧配置 residual=None 时与旧实现逐位一致）
    residual_scale  float：残差幅度；0 或 residual=None 时不生效
    功率和**精确**等于 Ptx（发射+计算功率约束按构造满足）。
    """
    mrt = np.asarray(mrt, dtype=complex)
    rzf = np.asarray(rzf, dtype=complex)
    v0 = np.asarray(alpha_mix, dtype=float) @ mrt
    n0 = np.linalg.norm(v0)
    v0 = v0 / max(float(n0), 1e-30)
    if residual is not None and residual_scale != 0.0:
        residual = np.asarray(residual, dtype=complex)
        v0 = v0 + float(residual_scale) * residual[0]
        v0 = v0 / max(float(np.linalg.norm(v0)), 1e-30)
    w0 = np.sqrt(max(float(p_c), 0.0) * float(Ptx)) * v0
    t = np.clip(np.asarray(mix, dtype=float), 0.0, 1.0)[:, None]
    dirn = t * rzf + (1.0 - t) * mrt
    dirn = dirn / np.maximum(np.linalg.norm(dirn, axis=1, keepdims=True), 1e-30)
    if residual is not None and residual_scale != 0.0:
        dirn = dirn + float(residual_scale) * residual[1:]
        dirn = dirn / np.maximum(np.linalg.norm(dirn, axis=1, keepdims=True), 1e-30)
    pw = (
        np.maximum(np.asarray(beta, dtype=float), 0.0) * (1.0 - float(p_c)) * float(Ptx)
    )
    Wpriv = np.sqrt(np.maximum(pw, 0.0))[:, None] * dirn
    return np.vstack([w0[None, :], Wpriv])


def evaluate(h, W, rho, p, spec: CellSpec):
    """v2的 B 口径精确评估（只读复用 evaluate_rsma_b，含闭式 a）。"""
    return semantic_solver.evaluate_rsma_b(
        h, W, rho, p, float(spec.kappa), float(spec.s_bar), float(spec.rho_c)
    )
