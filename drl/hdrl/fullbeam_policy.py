# -*- coding: utf-8 -*-
"""hdrl.fullbeam_policy —— 直接输出完整复波束 W 的可学习策略（新文件，只读复用 common/expert）。

设计要点
--------
* 输入：当前信道 (g0, h) 的规范特征 —— 每用户归一化方向 ĥ_k=h_k/||h_k|| 的实/虚部、
  log10(g0)/10、cell 标量。逐用户相位规范化（canonicalize_h）不改变任何速率，
  但消除了相位自由度，使监督目标 W* 成为信道的确定函数。
* 输出：完整复波束 W ∈ C^{(K+1)×M}（公共流 + K 个私有流）与 ρ ∈ [ρ_min,1]^K。
  两种解码：
    - "share" ：每个流输出方向 d_j（复数，行内归一化）与功率 logit，功率占比
                softmax(logit)，总功率 Ptx = P_max − P_comp(ρ)；W_j=sqrt(p_j) d̂_j。
    - "direct"：直接输出 (K+1,M) 复数实虚部，再整矩阵归一化到总功率 Ptx。
  总发射功率按构造精确等于 P_max − P_comp(ρ)，不做任何 SCA 推理。
* 训练目标：
    - imitation_loss：逐行相位不变的复 MSE（等价于 |<w_j,w*_j>| 最大化）+ ρ 回归；
    - rate_objective：evaluate_rsma_b 的可微等价（torch），用于可选的速率微调；
    - 相位规范化使"每用户信道相位旋转"成为精确的对称性（W* 不变）。
* 注意：power_ok 在 float32 下可能因 1e-7 量级误差触发 1e-9 容差，故 numpy 推断后
  提供 normalize_W_np：用 float64 重新精确归一化总功率到 Ptx(ρ)。
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .common import CellSpec, build_params, semantic_solver


# ---------------------------------------------------------------------------
# 信道规范化与特征
# ---------------------------------------------------------------------------
def canonicalize_h(h: np.ndarray) -> np.ndarray:
    """逐用户相位规范化：把每行模最大元素的相位旋到 0（不改变任何 |h_k^H w|）。"""
    h = np.asarray(h, dtype=complex)
    idx = np.argmax(np.abs(h), axis=1)
    ref = h[np.arange(h.shape[0]), idx]
    ph = ref / np.maximum(np.abs(ref), 1e-30)
    return h * ph.conj()[:, None]


def channel_features(g0, h, spec: CellSpec) -> np.ndarray:
    """(g0,h) → 定长 float32 特征（与 hdrl.env.feats_of 的 channel 模式信息一致）。

    维数 = 2*K*M (每用户 mrt 实/虚) + K (log10 g0 / 10) + 5 (κ, s̄/5e7, η, K/12, M/8)。
    """
    h = np.asarray(h, dtype=complex)
    K, M = h.shape
    mrt = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-30)
    lg = np.log10(np.maximum(np.asarray(g0, dtype=float), 1e-12)) / 10.0
    scal = np.array(
        [spec.kappa, spec.s_bar / 5.0e7, spec.eta, spec.K / 12.0, spec.M / 8.0],
        dtype=np.float64,
    )
    return np.concatenate(
        [mrt.real.reshape(-1), mrt.imag.reshape(-1), lg.reshape(-1), scal]
    ).astype(np.float32)


def feature_dim(spec: CellSpec) -> int:
    return 2 * int(spec.K) * int(spec.M) + int(spec.K) + 5


# ---------------------------------------------------------------------------
# torch 侧的可微评估与功率
# ---------------------------------------------------------------------------
def _load_torch(rho: torch.Tensor, A_seg, B_seg, C):
    """SystemParams.load 的 torch 分段线性等价（C=(1,0.7,0.4,0.25)）。"""
    f = A_seg[2] * rho + B_seg[2]
    f = torch.where(rho > C[2], A_seg[1] * rho + B_seg[1], f)
    f = torch.where(rho > C[1], A_seg[0] * rho + B_seg[0], f)
    return f


def rate_objective(W, rho, h, spec: CellSpec, p):
    """evaluate_rsma_b 的 torch 可微等价（单精度）；返回 (sum_c_mbps, short_mbps)。

    sum_c_mbps 在可行时等于 evaluate_rsma_b 的 sum_c_mbps；不可行时用
    a_lo 的有效和并配合 short_mbps = relu(sum(a_lo) − budget) 作罚项。
    """
    K = int(spec.K)
    B = float(p.B_hz)
    u_sh = float(spec.kappa) * float(spec.s_bar)
    rc0 = u_sh * float(spec.rho_c)
    c_min = float(p.c_min)
    A = torch.einsum("bkm,bjm->bkj", h.conj(), W)
    S = A.real ** 2 + A.imag ** 2
    r_c = B * torch.log2(1.0 + S[:, :, 0] / (S[:, :, 1:].sum(dim=-1) + 1.0))
    diag = torch.diagonal(S[:, :, 1:], dim1=1, dim2=2)
    int_p = S[:, :, 1:].sum(dim=-1) - diag
    r_p = B * torch.log2(1.0 + diag / (int_p + 1.0))
    r0c = r_c.min(dim=1).values
    a_lo = torch.relu((c_min - u_sh) * rho - r_p)
    budget = r0c - rc0
    extra = budget - a_lo.sum(dim=-1)
    kbest = rho.argmin(dim=-1)
    r_best = rho.gather(1, kbest[:, None]).squeeze(1)
    rate_bps = (
        K * u_sh
        + (r_p / rho).sum(dim=-1)
        + (a_lo / rho).sum(dim=-1)
        + torch.clamp(extra, min=0.0) / r_best
    )
    return rate_bps / 1.0e6, torch.clamp(-extra, min=0.0) / 1.0e6


# ---------------------------------------------------------------------------
# 策略网络
# ---------------------------------------------------------------------------
class FullBeamPolicy(nn.Module):
    """小型 MLP：信道特征 → 完整复波束 W 与 ρ。

    参数
    ----
    spec, p : CellSpec / SystemParams（只读借用 A、B_seg、C、p0、P_max、c_min 等）
    hidden  : 隐藏层宽度元组
    dropout : 隐藏层 dropout
    param   : "share"（功率 softmax + 单位方向）或 "direct"（直接复矩阵后整体归一化）
    """

    def __init__(self, spec: CellSpec, p=None, hidden=(256, 256), dropout: float = 0.0,
                 param: str = "share"):
        super().__init__()
        self.spec = spec
        self.K = int(spec.K)
        self.M = int(spec.M)
        p = p if p is not None else build_params(spec)
        self.param = str(param)
        if self.param not in ("share", "direct"):
            raise ValueError(f"unknown param mode: {self.param}")
        self.feat_dim = feature_dim(spec)
        self.rho_min = float(p.rho_min)
        self.P_max = float(p.P_max)
        self.p0 = float(p.p0)
        self.kappa = float(spec.kappa)
        self.rho_c = float(spec.rho_c)
        self.s_bar = float(spec.s_bar)
        self.c_min = float(p.c_min)
        self.B_hz = float(p.B_hz)
        self.register_buffer("A_seg", torch.tensor(np.asarray(p.A, dtype=np.float32)))
        self.register_buffer("B_seg", torch.tensor(np.asarray(p.B_seg, dtype=np.float32)))
        self.register_buffer("C_seg", torch.tensor(np.asarray(p.C, dtype=np.float32)))
        self.register_buffer("feat_mean", torch.zeros(self.feat_dim))
        self.register_buffer("feat_std", torch.ones(self.feat_dim))
        self._fc_const = float(p.load(np.array([self.rho_c]))[0])

        layers = []
        d_in = self.feat_dim
        for d_out in hidden:
            layers += [
                nn.Linear(d_in, int(d_out)),
                nn.LayerNorm(int(d_out)),
                nn.SiLU(),
                nn.Dropout(float(dropout)),
            ]
            d_in = int(d_out)
        self.trunk = nn.Sequential(*layers)
        n_w = 2 * (self.K + 1) * self.M
        self.head_w = nn.Linear(d_in, n_w)
        self.head_p = nn.Linear(d_in, self.K + 1) if self.param == "share" else None
        self.head_rho = nn.Linear(d_in, self.K)

    # ---- 功率/解码 ----
    def pcomp(self, rho: torch.Tensor) -> torch.Tensor:
        f = _load_torch(rho, self.A_seg, self.B_seg, self.C_seg)
        return self.p0 * (self.kappa * self._fc_const + (1.0 - self.kappa) * f.sum(dim=-1))

    def forward(self, x: torch.Tensor) -> dict:
        z = self.trunk(x)
        wraw = self.head_w(z).view(-1, self.K + 1, 2, self.M)
        d = torch.complex(wraw[:, :, 0, :], wraw[:, :, 1, :])  # (B,K+1,M)
        rho_raw = self.head_rho(z)
        rho = torch.clamp(self.rho_min + 0.30 * rho_raw, self.rho_min, 1.0)
        pcomp = self.pcomp(rho)
        ptx = torch.clamp(self.P_max - pcomp, min=1e-9) * (1.0 - 1e-12)
        if self.param == "share":
            logits = self.head_p(z)
            shares = torch.softmax(logits, dim=-1)
            p = shares * ptx[:, None]
            dn = torch.sqrt((d.real ** 2 + d.imag ** 2).sum(dim=-1, keepdim=True) + 1e-12)
            dirs = d / dn
            W = torch.sqrt(p)[:, :, None] * dirs
        else:
            power = (d.real ** 2 + d.imag ** 2).sum(dim=(1, 2))
            scale = torch.sqrt(ptx / (power + 1e-12))
            W = d * scale[:, None, None]
            p = (W.real ** 2 + W.imag ** 2).sum(dim=-1)
            shares = p / ptx[:, None]
        return {"W": W, "rho": rho, "p": p, "ptx": ptx, "pcomp": pcomp, "shares": shares}

    # ---- 标准化 ----
    def set_feat_stats(self, mean: np.ndarray, std: np.ndarray):
        self.feat_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.feat_std.copy_(torch.as_tensor(np.maximum(std, 1e-6), dtype=torch.float32))

    def normalize_feats(self, x: np.ndarray) -> torch.Tensor:
        x = np.asarray(x, dtype=np.float32)
        z = (x - self.feat_mean.numpy()) / self.feat_std.numpy()
        return torch.as_tensor(z, dtype=torch.float32)


# ---------------------------------------------------------------------------
# 损失
# ---------------------------------------------------------------------------
def imitation_loss(out: dict, Wt: torch.Tensor, rho_t: torch.Tensor,
                   w_rho: float = 1.0):
    """逐行相位不变的复 MSE（按目标总功率归一化）+ ρ MSE。"""
    W = out["W"]
    rho = out["rho"]
    pr = (W.real ** 2 + W.imag ** 2).sum(dim=-1)  # (B,S)
    tr = (Wt.real ** 2 + Wt.imag ** 2).sum(dim=-1)
    re = (W.real * Wt.real + W.imag * Wt.imag).sum(dim=-1)
    im = (W.real * Wt.imag - W.imag * Wt.real).sum(dim=-1)
    ip = torch.sqrt(re ** 2 + im ** 2 + 1e-18)
    err = (pr + tr - 2.0 * ip).sum(dim=-1) / tr.sum(dim=-1).clamp_min(1e-12)
    loss_w = err.mean()
    loss_rho = ((rho - rho_t) ** 2).mean()
    return loss_w + w_rho * loss_rho, loss_w.detach(), loss_rho.detach()


# ---------------------------------------------------------------------------
# numpy 推断辅助（评估脚本使用）
# ---------------------------------------------------------------------------
@torch.no_grad()
def policy_forward_np(model: FullBeamPolicy, g0, h, spec: CellSpec):
    """给定 (g0,h) 输出 (rho, W) 的 numpy 行为；W 用 float64 再精确归一化到 Ptx(ρ)。"""
    model.eval()
    hc = canonicalize_h(h)
    x = channel_features(g0, hc, spec)
    xt = model.normalize_feats(x[None, :])
    out = model(xt)
    rho = out["rho"][0].cpu().numpy().astype(np.float64)
    W = out["W"][0].cpu().numpy().astype(np.complex128)
    W = normalize_W_np(W, rho, spec)
    return rho, W


def normalize_W_np(W, rho, spec: CellSpec, p=None):
    """float64 精确重归一化总功率到 Ptx = Pmax − P_comp(ρ)（带 1e-12 安全余量）。"""
    p = p if p is not None else build_params(spec)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    ptx = float(p.P_max) - float(
        semantic_solver.pcomp_b(p, rho, float(spec.kappa), float(spec.rho_c))
    )
    tot = float(np.sum(np.abs(W) ** 2))
    return np.asarray(W, dtype=complex) * math.sqrt(max(ptx, 1e-12) / max(tot, 1e-30)) * (
        1.0 - 1e-12
    )
