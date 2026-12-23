# -*- coding: utf-8 -*-
"""hdrl.fullbeam_policy_ordinary —— 普通 PSCom-RSMA (kappa=0) 的完整复波束策略。

与 ``hdrl.fullbeam_policy``（kappa=0.5 共享语义版本）的差别
------------------------------------------------------------
* kappa=0 语义：无共享内容 u_sh=0、无共享内容预留 R_{c,0}=0；公共流只做干扰管理/
  私有消息速率分配，私有 QoS 下界为 c_min*rho_k。
* 计算功耗按普通公式 P_comp = p0 * sum_k f(rho_k)（不含 kappa*f(rho_c) 项），
  总发射功率 P_tx = P_max - P_comp(rho)。
* ``rate_objective`` 为 evaluate_rsma_b(kappa=0) 的 torch 可微等价：
      a_lo_k = max(0, c_min*rho_k - r_p_k),  extra = r_0c - sum a_lo
      sum_c  = sum_k (r_p_k + a_lo_k)/rho_k + max(extra,0)/rho_{argmin rho}
      short  = max(-extra, 0)   （不可行罚项，Mbps）
* 策略网络支持两种结构：
    - arch="mlp"  ：与 kappa=.5 版相同的全局 MLP（param="share" 或 "direct"）；
    - arch="equiv"：结构化的逐用户共享参数策略（每用户方向向量 + 功率系数）。
      输入为逐用户特征 u_k = [mrt_k 实虚, rzf_k 实虚, log10(g0_k)/10, 相对 log10(g0)]
      （mrt/rzf 由模型内部从 77 维信道特征可微重建），共享编码器 e_k=Enc(u_k)，
      置换不变上下文 c=MLP([mean e, max e, 全局统计])，逐用户解码器输出
      方向残差（以 MRT 为基准）与功率 logit、rho 原始值；公共流方向由
      c 解码器输出（以 sqrt(g0) 加权的 MRT 和为基准）；功率占比对所有 K+1 个流做
      softmax，总功率 = P_tx(rho)。该结构对用户置换等变，参数量小，适合小样本。
* 所有输出 W 的总功率按构造精确等于 P_tx(rho)；numpy 推断后再用 float64 归一化并留
  1e-12 安全余量。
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
    """(g0,h) -> 定长 float32 特征；布局与 hdrl.fullbeam_policy 相同 (77 维)。

    [mrt.re (K*M), mrt.im (K*M), log10(g0)/10 (K), kappa, s_bar/5e7, eta, K/12, M/8]
    这里 mrt_k = h_k/||h_k||（h 先做 canonicalize_h）。kappa=0 时 scal[0]=0。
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
# torch 侧的可微评估与功率（kappa=0）
# ---------------------------------------------------------------------------
def _load_torch(rho: torch.Tensor, A_seg, B_seg, C):
    """SystemParams.load 的 torch 分段线性等价（C=(1,0.7,0.4,0.25)）。"""
    f = A_seg[2] * rho + B_seg[2]
    f = torch.where(rho > C[2], A_seg[1] * rho + B_seg[1], f)
    f = torch.where(rho > C[1], A_seg[0] * rho + B_seg[0], f)
    return f


def rate_objective(W, rho, h, spec: CellSpec, p, return_slack: bool = False):
    """evaluate_rsma_b(kappa=0) 的 torch 可微等价（单精度）。

    返回 (sum_c_mbps, short_mbps)；sum_c 在可行时等于 evaluate_rsma_b 的
    sum_c_mbps；不可行时使用 a_lo 的有效和并配合 short = relu(sum a_lo - r_0c)。
    若 return_slack=True 额外返回 extra = r_0c - sum a_lo（Mbps，>0 为可行余量）。
    """
    K = int(spec.K)
    B = float(p.B_hz)
    c_min = float(p.c_min)
    # kappa=0: u_sh=0, rc0=0
    A = torch.einsum("bkm,bjm->bkj", h.conj(), W)
    S = A.real ** 2 + A.imag ** 2
    r_c = B * torch.log2(1.0 + S[:, :, 0] / (S[:, :, 1:].sum(dim=-1) + 1.0))
    diag = torch.diagonal(S[:, :, 1:], dim1=1, dim2=2)
    int_p = S[:, :, 1:].sum(dim=-1) - diag
    r_p = B * torch.log2(1.0 + diag / (int_p + 1.0))
    r0c = r_c.min(dim=1).values
    a_lo = torch.relu(c_min * rho - r_p)
    budget = r0c
    extra = budget - a_lo.sum(dim=-1)
    kbest = rho.argmin(dim=-1)
    r_best = rho.gather(1, kbest[:, None]).squeeze(1)
    rate_bps = (
        (r_p / rho).sum(dim=-1)
        + (a_lo / rho).sum(dim=-1)
        + torch.clamp(extra, min=0.0) / r_best
    )
    rate_mbps = rate_bps / 1.0e6
    short_mbps = torch.clamp(-extra, min=0.0) / 1.0e6
    if return_slack:
        return rate_mbps, short_mbps, extra / 1.0e6
    return rate_mbps, short_mbps


# ---------------------------------------------------------------------------
# 策略网络
# ---------------------------------------------------------------------------
class FullBeamPolicyOrdinary(nn.Module):
    """kappa=0 完整复波束策略：信道特征 -> (rho, W in C^{(K+1)xM})。

    参数
    ----
    spec, p : CellSpec / SystemParams
    hidden  : 隐藏层宽度元组；arch="mlp" 时为各层宽度，arch="equiv" 时只用
              hidden[0] 作为逐用户嵌入维度（若给出多个宽度则作为编码器层宽）。
    dropout : 隐藏层 dropout（equiv 仅用于解码器隐藏层）
    param   : "share"（功率 softmax + 单位方向）/"direct"（整体归一化）
              arch="equiv" 时固定为结构化的 share 形式。
    arch    : "mlp" 或 "equiv"（逐用户置换等变结构）。
    """

    def __init__(self, spec: CellSpec, p=None, hidden=(256, 256), dropout: float = 0.0,
                 param: str = "share", arch: str = "mlp", topk: int = 4,
                 pc_min: float = 0.05, pc_max: float = 0.60):
        super().__init__()
        self.spec = spec
        self.K = int(spec.K)
        self.M = int(spec.M)
        p = p if p is not None else build_params(spec)
        self.arch = str(arch)
        self.param = str(param)
        if self.arch not in ("mlp", "equiv", "equiv_topk"):
            raise ValueError(f"unknown arch: {self.arch}")
        if self.arch == "mlp" and self.param not in ("share", "direct"):
            raise ValueError(f"unknown param mode: {self.param}")
        self.feat_dim = feature_dim(spec)
        self.topk = int(topk)
        self.pc_min = float(pc_min)
        self.pc_max = float(pc_max)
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
        # kappa=0 时该项不参与 pcomp；保留以兼容一般 kappa
        self._fc_const = float(p.load(np.array([self.rho_c]))[0])

        if self.arch == "mlp":
            d_in = self.feat_dim
            layers = []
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
        else:
            self._build_equiv(hidden, float(dropout))

    # ---- 结构化（逐用户共享参数）网络 ----
    def _build_equiv(self, hidden, dropout):
        K, M = self.K, self.M
        widths = [int(v) for v in hidden] if len(hidden) > 0 else [64]
        D = widths[0]
        self.embed_dim = D
        u_dim = 4 * M + 2
        self.u_dim = u_dim
        # per-user encoder
        enc = []
        d_in = u_dim
        for j, d_out in enumerate(widths):
            enc += [nn.Linear(d_in, d_out), nn.LayerNorm(d_out), nn.SiLU()]
            if j < len(widths) - 1 and dropout > 0:
                enc += [nn.Dropout(dropout)]
            d_in = d_out
        self.enc = nn.Sequential(*enc)
        # global context: [mean e, max e, 5 globals, mean lg, max lg, min lg]
        c_in = 2 * D + 5 + 3
        self.ctx = nn.Sequential(
            nn.Linear(c_in, D), nn.LayerNorm(D), nn.SiLU(),
            nn.Linear(D, D), nn.SiLU(),
        )
        # private decoder: [e_k, c, u_k] -> delta_dir(2M) + power logit + rho raw
        self.dec_priv = nn.Sequential(
            nn.Linear(2 * D + u_dim, D), nn.LayerNorm(D), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(D, D), nn.SiLU(),
            nn.Linear(D, 2 * M + 2),
        )
        # common decoder: c -> delta_dir0(2M) + power logit0
        self.dec_common = nn.Sequential(
            nn.Linear(D, D), nn.SiLU(),
            nn.Linear(D, D), nn.SiLU(),
            nn.Linear(D, 2 * M + 1),
        )
        self.rzf_reg = 1e-2
        # 小初始化：初始时 private 方向=MRT、common 方向=加权 MRT 和、rho=rho_min、
        # 功率接近均匀（common logit 偏置略正）。
        for head, idx in ((self.dec_priv, -1), (self.dec_common, -1)):
            last = head[idx]
            nn.init.normal_(last.weight, mean=0.0, std=0.01)
            nn.init.zeros_(last.bias)
        with torch.no_grad():
            self.dec_common[-1].bias[2 * M] = 0.35  # common logit 偏置
        # topk 变体的公共流功率占比头：sigmoid -> [pc_min, pc_max]
        self.head_pc = nn.Linear(D, 1)
        with torch.no_grad():
            self.head_pc.weight.mul_(0.1)
            # sigmoid(-0.6)≈0.354 -> pc_share≈0.05+0.55*0.354≈0.245
            self.head_pc.bias.fill_(-0.6)

    def pcomp(self, rho: torch.Tensor) -> torch.Tensor:
        f = _load_torch(rho, self.A_seg, self.B_seg, self.C_seg)
        if self.kappa == 0.0:
            return self.p0 * f.sum(dim=-1)
        return self.p0 * (self.kappa * self._fc_const + (1.0 - self.kappa) * f.sum(dim=-1))

    # ---- 特征标准化 ----
    def set_feat_stats(self, mean: np.ndarray, std: np.ndarray):
        self.feat_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.feat_std.copy_(torch.as_tensor(np.maximum(std, 1e-6), dtype=torch.float32))

    def normalize_feats(self, x) -> torch.Tensor:
        x = torch.as_tensor(x, dtype=torch.float32) if not torch.is_tensor(x) else x.float()
        return (x - self.feat_mean) / self.feat_std

    # ---- 结构化前向 ----
    def _equiv_forward(self, x: torch.Tensor, topk_mode: bool = False) -> dict:
        B = x.shape[0]
        K, M = self.K, self.M
        hhat = torch.complex(
            x[:, : K * M].reshape(B, K, M), x[:, K * M: 2 * K * M].reshape(B, K, M)
        )
        hhat = hhat / torch.sqrt((hhat.real ** 2 + hhat.imag ** 2).sum(dim=-1, keepdim=True) + 1e-12)
        lg = x[:, 2 * K * M: 2 * K * M + K]  # (B,K) = log10(g0)/10
        scal = x[:, 2 * K * M + K:]          # (B,5)
        lg_mean = lg.mean(dim=1, keepdim=True)
        # 相对大尺度增益（消除整体尺度，避免数值溢出）
        g0_rel = torch.pow(10.0, 10.0 * (lg - lg_mean).clamp(-3.0, 3.0))
        # RZF 方向（与 hdrl.common.unit_directions 同式，可微）
        H = hhat * torch.sqrt(g0_rel.clamp_min(1e-8))[:, :, None]
        G = torch.matmul(H, H.conj().transpose(1, 2))
        tr = torch.diagonal(G, dim1=1, dim2=2).real.sum(dim=1)
        eye = torch.eye(K, dtype=G.dtype, device=G.device)
        G = G + (self.rzf_reg * tr / K)[:, None, None] * eye
        V = torch.matmul(H.conj().transpose(1, 2), torch.linalg.inv(G))
        rzf = V.transpose(1, 2)
        rzf = rzf / torch.sqrt((rzf.real ** 2 + rzf.imag ** 2).sum(dim=-1, keepdim=True) + 1e-12)
        u = torch.cat(
            [hhat.real, hhat.imag, rzf.real, rzf.imag, lg.unsqueeze(-1), (lg - lg_mean).unsqueeze(-1)],
            dim=-1,
        )  # (B,K,4M+2)
        e = self.enc(u.reshape(B * K, -1)).view(B, K, self.embed_dim)
        c_mean = e.mean(dim=1)
        c_max = e.max(dim=1).values
        ctx_in = torch.cat(
            [
                c_mean, c_max, scal,
                lg_mean, lg.max(dim=1, keepdim=True).values, lg.min(dim=1, keepdim=True).values,
            ],
            dim=-1,
        )
        c = self.ctx(ctx_in)  # (B,D)
        c_exp = c.unsqueeze(1).expand(B, K, self.embed_dim)
        out = self.dec_priv(torch.cat([e, c_exp, u], dim=-1))  # (B,K,2M+2)
        delta = torch.complex(out[:, :, :M], out[:, :, M: 2 * M])
        logit_p = out[:, :, 2 * M]
        raw_rho = out[:, :, 2 * M + 1]
        d_priv_raw = hhat + delta
        out0 = self.dec_common(c)  # (B,2M+1)
        delta0 = torch.complex(out0[:, :M], out0[:, M: 2 * M])
        logit_0 = out0[:, 2 * M]
        # 公共流参考方向：sqrt(g0) 加权 MRT 和
        wref = torch.sqrt(g0_rel.clamp_min(1e-8))
        v_ref = (hhat * wref[:, :, None]).sum(dim=1)
        v_ref = v_ref / torch.sqrt(
            (v_ref.real ** 2 + v_ref.imag ** 2).sum(dim=-1, keepdim=True) + 1e-12
        )
        d_common_raw = v_ref + delta0
        rho_raw = raw_rho
        rho = torch.clamp(self.rho_min + 0.30 * rho_raw, self.rho_min, 1.0)
        pcomp = self.pcomp(rho)
        ptx = torch.clamp(self.P_max - pcomp, min=1e-9) * (1.0 - 1e-12)
        if topk_mode:
            # 结构化 top-M 调度：只给 g0 最大的 topk 个用户分配私有流；
            # 公共流功率占比 = sigmoid -> [pc_min, pc_max]，其余功率在活跃私有流间
            # softmax 分配。这样避免了"公共流吃掉全部功率"的退化解，也消除了
            # 教师活跃集任意选择带来的监督歧义。
            k = min(self.topk, K)
            dn_priv = torch.sqrt((d_priv_raw.real ** 2 + d_priv_raw.imag ** 2).sum(dim=-1, keepdim=True) + 1e-12)
            dirs_priv = d_priv_raw / dn_priv
            dn0 = torch.sqrt((d_common_raw.real ** 2 + d_common_raw.imag ** 2).sum(dim=-1, keepdim=True) + 1e-12)
            dir0 = d_common_raw / dn0
            idx = torch.topk(g0_rel, k, dim=1).indices  # (B,k)
            mask = torch.zeros(B, K, dtype=x.dtype, device=x.device)
            mask.scatter_(1, idx, 1.0)
            pc_share = self.pc_min + (self.pc_max - self.pc_min) * torch.sigmoid(
                self.head_pc(c).squeeze(-1)
            )  # (B,)
            logits_masked = logit_p * mask + (-1e9) * (1.0 - mask)
            priv_shares = torch.softmax(logits_masked, dim=-1) * mask  # (B,K), sum=1
            p_common = pc_share * ptx
            p_priv = (1.0 - pc_share)[:, None] * ptx[:, None] * priv_shares
            common_row = torch.sqrt(p_common)[:, None] * dir0  # (B,M)
            # clamp: inactive rows have p_priv=0; sqrt'(0)=inf would yield NaN grads
            priv_rows = torch.sqrt(p_priv.clamp_min(1e-18))[:, :, None] * dirs_priv  # (B,K,M)
            W = torch.cat([common_row.unsqueeze(1), priv_rows], dim=1)
            p = torch.cat([p_common.unsqueeze(1), p_priv], dim=1)
            shares = torch.cat([pc_share.unsqueeze(1), priv_shares], dim=1)
            return {"W": W, "rho": rho, "p": p, "ptx": ptx, "pcomp": pcomp, "shares": shares}
        dirs_raw = torch.cat([d_common_raw.unsqueeze(1), d_priv_raw], dim=1)  # (B,K+1,M)
        dn = torch.sqrt(((dirs_raw.real ** 2 + dirs_raw.imag ** 2).sum(dim=-1, keepdim=True)) + 1e-12)
        dirs = dirs_raw / dn
        logits = torch.cat([logit_0.unsqueeze(1), logit_p], dim=1)  # (B,K+1)
        shares = torch.softmax(logits, dim=-1)
        p = shares * ptx[:, None]
        W = torch.sqrt(p)[:, :, None] * dirs
        return {"W": W, "rho": rho, "p": p, "ptx": ptx, "pcomp": pcomp, "shares": shares}

    def forward(self, x: torch.Tensor) -> dict:
        x = torch.as_tensor(x, dtype=torch.float32) if not torch.is_tensor(x) else x.float()
        if self.arch == "equiv":
            return self._equiv_forward(x, topk_mode=False)
        if self.arch == "equiv_topk":
            return self._equiv_forward(x, topk_mode=True)
        z = self.normalize_feats(x)
        h = self.trunk(z)
        wraw = self.head_w(h).view(-1, self.K + 1, 2, self.M)
        d = torch.complex(wraw[:, :, 0, :], wraw[:, :, 1, :])  # (B,K+1,M)
        rho_raw = self.head_rho(h)
        rho = torch.clamp(self.rho_min + 0.30 * rho_raw, self.rho_min, 1.0)
        pcomp = self.pcomp(rho)
        ptx = torch.clamp(self.P_max - pcomp, min=1e-9) * (1.0 - 1e-12)
        if self.param == "share":
            logits = self.head_p(h)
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


# ---------------------------------------------------------------------------
# 损失
# ---------------------------------------------------------------------------
def imitation_loss(out: dict, Wt: torch.Tensor, rho_t: torch.Tensor,
                   w_rho: float = 1.0):
    """逐行相位不变的复 MSE（按目标总功率归一化）+ rho MSE。"""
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
def policy_forward_np(model: FullBeamPolicyOrdinary, g0, h, spec: CellSpec):
    """给定 (g0,h) 输出 (rho, W) 的 numpy 行为；W 用 float64 再精确归一化到 Ptx(rho)。"""
    model.eval()
    hc = canonicalize_h(h)
    x = channel_features(g0, hc, spec)
    xt = torch.as_tensor(x[None, :], dtype=torch.float32)
    out = model(xt)
    rho = out["rho"][0].cpu().numpy().astype(np.float64)
    W = out["W"][0].cpu().numpy().astype(np.complex128)
    W = normalize_W_np(W, rho, spec)
    return rho, W


def normalize_W_np(W, rho, spec: CellSpec, p=None):
    """float64 精确重归一化总功率到 Ptx = Pmax - P_comp(rho)（带 1e-12 安全余量）。"""
    p = p if p is not None else build_params(spec)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    ptx = float(p.P_max) - float(
        semantic_solver.pcomp_b(p, rho, float(spec.kappa), float(spec.rho_c))
    )
    tot = float(np.sum(np.abs(W) ** 2))
    return np.asarray(W, dtype=complex) * math.sqrt(max(ptx, 1e-12) / max(tot, 1e-30)) * (
        1.0 - 1e-12
    )
