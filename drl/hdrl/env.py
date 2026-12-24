"""Shared channel features and action transformations."""
from __future__ import annotations
import numpy as np
from .common import CellSpec, build_W

PC_CENTER = 0.20
PC_SCALE = 0.25
PC_MAX = 0.95


def _sigmoid(x):
    x = np.clip(np.asarray(x, dtype=float), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x):
    x = np.asarray(x, dtype=float)
    x = x - np.max(x)
    e = np.exp(x)
    return e / max(float(np.sum(e)), 1e-30)


def lower_transform(
    raw, K: int, M: int | None = None, beam_residual_scale: float = 0.0
):
    """下层原始动作 → (p_c, beta, alpha_mix, mrt_rzf_mix, residual)。

    p_c = clip(0.20 + 0.25·raw, 0, 0.95)   公共流功率占比（居中专家区间）
    β   = softmax(·)                        私有流功率分配
    α   = softmax(·)                        公共波束 MRT 方向混合
    γ   = sigmoid(·)                        每用户 MRT↔RZF 方向插值（内点最优，sigmoid 无碍）
    若 beam_residual_scale>0，末尾追加 2*(K+1)*M 维残差原始动作，
    解码为 (K+1,M) 复数方向修正（共用现有功率/归一化，不增功率）。
    默认 0 → 与旧动作空间完全一致，residual=None。
    """
    K = int(K)
    raw = np.asarray(raw, dtype=float).reshape(-1)
    base_dim = 1 + 3 * K
    use_res = float(beam_residual_scale) != 0.0
    if use_res:
        if M is None:
            raise ValueError("M required when beam_residual_scale>0")
        n_res = 2 * (K + 1) * int(M)
        if raw.size != base_dim + n_res:
            raise ValueError(f"lower raw size {raw.size} != {base_dim + n_res}")
    elif raw.size != base_dim:
        raise ValueError(f"lower raw size {raw.size} != {base_dim}")
    p_c = float(np.clip(PC_CENTER + PC_SCALE * raw[0], 0.0, PC_MAX))
    beta = _softmax(raw[1 : 1 + K])
    alpha = _softmax(raw[1 + K : 1 + 2 * K])
    mix = _sigmoid(raw[1 + 2 * K : 1 + 3 * K])
    residual = None
    if use_res:
        r = raw[base_dim:].reshape(K + 1, 2, int(M))
        residual = r[:, 0, :] + 1j * r[:, 1, :]
    return p_c, beta, alpha, mix, residual


def feats_of(g0, h, mrt, spec: CellSpec, obs_mode: str = "v1") -> np.ndarray:
    """观测特征（与用户顺序对齐；K 固定时维度固定）。

    每用户 3 维：log10(γ0)/10（信道强弱）、mean/max |⟨ĥ_i,ĥ_k⟩|²（干扰结构）；
    全局 5 维：κ、s̄/50M、η、K/12、M/8。
    obs_mode="channel"（2026-12-22 下午新增，可选）：每用户再拼接归一化复数
    信道方向的实部/虚部（2M 维）——让网络能看到相位/方向结构，而不仅是
    幅度和相关性；默认 "v1" 与旧结果逐位一致。
    """
    Gm = np.abs(mrt @ mrt.conj().T) ** 2
    off = Gm - np.diag(np.diag(Gm))
    per_k = np.stack(
        [
            np.log10(np.maximum(g0, 1e-12)) / 10.0,
            off.mean(axis=1),
            off.max(axis=1),
        ],
        axis=1,
    )
    if obs_mode == "channel":
        per_k = np.concatenate([per_k, mrt.real, mrt.imag], axis=1)
    elif obs_mode != "v1":
        raise ValueError(f"unknown obs_mode: {obs_mode}")
    scal = np.array(
        [spec.kappa, spec.s_bar / 5.0e7, spec.eta, spec.K / 12.0, spec.M / 8.0],
        dtype=np.float64,
    )
    return np.concatenate([per_k.reshape(-1), scal]).astype(np.float32)
