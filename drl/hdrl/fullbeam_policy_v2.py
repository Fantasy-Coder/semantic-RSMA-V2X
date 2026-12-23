# -*- coding: utf-8 -*-
"""fullbeam_policy_v2 —— 普通 PSCom-RSMA (kappa=0) 的结构化全通道基波束策略。

与 ordinary.equiv_v1 的差别（不改任何旧文件）：
* 每个流的方向不再是"MRT + 任意复残差"，而是对**全部 2K 个信道自适应基方向**
  {mrt_j, rzf_j}_{j=1..K} 的复线性组合再单位化：d_s = normalize(sum_j a_sj mrt_j + b_sj rzf_j)。
  系数由置换等变的注意力式双线性映射给出（private 流 k 的 query 来自 e_k，key 来自 e_j；
  common 的 query 来自置换不变上下文 c），初始化时 private_k 精确等于 mrt_k、
  common 等于 sqrt(g0) 加权 MRT 和。
* 功率两个独立头：公共流占比 pc = pc_min+(pc_max-pc_min)*sigmoid(a0)，
  私有流占比 = (1-pc)*softmax(logits/temperature)；总功率 = P_tx(rho) 按构造精确归一。
  这避免了 K+1 路 softmax 的"公共流吃掉全部功率"角点，也允许任意活跃私有流数。
* rho 由 sigmoid 自由学习：rho = rho_min + (0.6-rho_min)*sigmoid(raw)，初值贴近 rho_min。
* 可微目标直接采用 ordinary.rate_objective（kappa=0 精确可微等价）+ 可行性 slack 罚项。
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .common import CellSpec, build_params
from .fullbeam_policy_ordinary import (
    canonicalize_h, channel_features, feature_dim, normalize_W_np, rate_objective,
)


class FullBeamPolicyV2(nn.Module):
    """信道特征 -> (rho, W)：全通道 MRT/RZF 基的复线性组合方向 + 解耦功率头。"""

    def __init__(self, spec: CellSpec, p=None, hid: int = 48, dropout: float = 0.0,
                 pc_min: float = 0.05, pc_max: float = 0.60, rho_max: float = 0.60,
                 temp: float = 1.0, rzf_reg: float = 1e-2):
        super().__init__()
        self.spec = spec
        self.K = int(spec.K)
        self.M = int(spec.M)
        p = p if p is not None else build_params(spec)
        self.feat_dim = feature_dim(spec)
        self.hid = int(hid)
        self.pc_min = float(pc_min)
        self.pc_max = float(pc_max)
        self.rho_min = float(p.rho_min)
        self.rho_max = float(rho_max)
        self.temp = float(temp)
        self.P_max = float(p.P_max)
        self.p0 = float(p.p0)
        self.kappa = float(spec.kappa)
        self.rho_c = float(spec.rho_c)
        self.c_min = float(p.c_min)
        self.rzf_reg = float(rzf_reg)
        self.register_buffer("A_seg", torch.tensor(np.asarray(p.A, dtype=np.float32)))
        self.register_buffer("B_seg", torch.tensor(np.asarray(p.B_seg, dtype=np.float32)))
        self.register_buffer("C_seg", torch.tensor(np.asarray(p.C, dtype=np.float32)))
        self.register_buffer("feat_mean", torch.zeros(self.feat_dim))
        self.register_buffer("feat_std", torch.ones(self.feat_dim))
        self._fc_const = float(p.load(np.array([self.rho_c]))[0])
        D = self.hid
        u_dim = 4 * self.M + 2
        self.u_dim = u_dim
        self.enc = nn.Sequential(
            nn.Linear(u_dim, D), nn.LayerNorm(D), nn.SiLU(),
            nn.Linear(D, D), nn.LayerNorm(D), nn.SiLU(),
        )
        c_in = 2 * D + 5 + 3
        self.ctx = nn.Sequential(
            nn.Linear(c_in, D), nn.LayerNorm(D), nn.SiLU(),
            nn.Linear(D, D), nn.SiLU(),
        )
        # 基方向 key（实/虚各一个），MRT 与 RZF 分开
        self.key_mre = nn.Linear(D, D, bias=False)
        self.key_mim = nn.Linear(D, D, bias=False)
        self.key_zre = nn.Linear(D, D, bias=False)
        self.key_zim = nn.Linear(D, D, bias=False)
        # private 流 query（输入 [e_k, c]）与公共流 query（输入 c）
        self.q_priv = nn.Sequential(nn.Linear(2 * D, D), nn.SiLU(), nn.Linear(D, D))
        self.q_common = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, D))
        # 功率/rho 头（置换等变：输入 [e_k, c]）
        self.power_head = nn.Sequential(nn.Linear(2 * D, D), nn.SiLU(), nn.Linear(D, 1))
        self.rho_head = nn.Sequential(nn.Linear(2 * D, D), nn.SiLU(), nn.Linear(D, 1))
        self.pc_head = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, 1))
        # 小初始化 query 末层 => 初始方向几乎纯基（private=mrt_k, common=加权MRT和）
        for head in (self.q_priv, self.q_common):
            nn.init.normal_(head[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(head[-1].bias)
        with torch.no_grad():
            self.pc_head[-1].weight.mul_(0.1)
            # sigmoid(-0.75)=0.3208 -> pc ≈ 0.05+0.55*0.3208 ≈ 0.226
            self.pc_head[-1].bias.fill_(-0.75)
            self.power_head[-1].weight.mul_(0.05)
            self.power_head[-1].bias.zero_()
            self.rho_head[-1].weight.mul_(0.05)
            self.rho_head[-1].bias.fill_(-4.0)  # rho≈0.2501

    def pcomp(self, rho):
        f = self.A_seg[2] * rho + self.B_seg[2]
        f = torch.where(rho > self.C_seg[2], self.A_seg[1] * rho + self.B_seg[1], f)
        f = torch.where(rho > self.C_seg[1], self.A_seg[0] * rho + self.B_seg[0], f)
        if self.kappa == 0.0:
            return self.p0 * f.sum(dim=-1)
        return self.p0 * (self.kappa * self._fc_const + (1.0 - self.kappa) * f.sum(dim=-1))

    def set_feat_stats(self, mean, std):
        self.feat_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.feat_std.copy_(torch.as_tensor(np.maximum(std, 1e-6), dtype=torch.float32))

    def forward(self, x):
        x = torch.as_tensor(x, dtype=torch.float32) if not torch.is_tensor(x) else x.float()
        B = x.shape[0]
        K, M, D = self.K, self.M, self.hid
        hhat = torch.complex(
            x[:, : K * M].reshape(B, K, M), x[:, K * M: 2 * K * M].reshape(B, K, M)
        )
        hhat = hhat / torch.sqrt((hhat.real ** 2 + hhat.imag ** 2).sum(dim=-1, keepdim=True) + 1e-12)
        lg = x[:, 2 * K * M: 2 * K * M + K]
        scal = x[:, 2 * K * M + K:]
        lg_mean = lg.mean(dim=1, keepdim=True)
        g0_rel = torch.pow(10.0, (10.0 * (lg - lg_mean)).clamp(-3.0, 3.0))
        # RZF 基（与 hdrl.common.unit_directions 同式，可微）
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
        )
        e = self.enc(u.reshape(B * K, -1)).view(B, K, D)
        c = self.ctx(torch.cat(
            [e.mean(dim=1), e.max(dim=1).values, scal, lg_mean,
             lg.max(dim=1, keepdim=True).values, lg.min(dim=1, keepdim=True).values], dim=-1,
        ))
        ce = c.unsqueeze(1).expand(B, K, D)
        # basis keys
        kmre, kmim = self.key_mre(e), self.key_mim(e)
        kzre, kzim = self.key_zre(e), self.key_zim(e)
        # private queries
        qp = self.q_priv(torch.cat([e, ce], dim=-1))  # (B,K,D)
        sc = 1.0 / math.sqrt(D)
        a_re = torch.matmul(qp, kmre.transpose(1, 2)) * sc
        a_im = torch.matmul(qp, kmim.transpose(1, 2)) * sc
        b_re = torch.matmul(qp, kzre.transpose(1, 2)) * sc
        b_im = torch.matmul(qp, kzim.transpose(1, 2)) * sc
        # 初始化恒等：private stream k 的 mrt_k 系数 +1
        eye_k = torch.eye(K, device=x.device, dtype=x.dtype).unsqueeze(0)
        a_re = a_re + eye_k
        alpha = torch.complex(a_re, a_im)
        beta = torch.complex(b_re, b_im)
        dir_priv_raw = torch.einsum("bkj,bjm->bkm", alpha, hhat) + torch.einsum("bkj,bjm->bkm", beta, rzf)
        # common query from context c
        q0 = self.q_common(c)  # (B,D)
        a0_re = torch.einsum("bd,bjd->bj", q0, kmre) * sc
        a0_im = torch.einsum("bd,bjd->bj", q0, kmim) * sc
        b0_re = torch.einsum("bd,bjd->bj", q0, kzre) * sc
        b0_im = torch.einsum("bd,bjd->bj", q0, kzim) * sc
        w0 = torch.sqrt(g0_rel.clamp_min(1e-12))
        w0 = w0 / torch.sqrt(w0.pow(2).mean(dim=1, keepdim=True) + 1e-12)
        alpha0 = torch.complex(a0_re + w0, a0_im)
        beta0 = torch.complex(b0_re, b0_im)
        dir0_raw = torch.einsum("bj,bjm->bm", alpha0, hhat) + torch.einsum("bj,bjm->bm", beta0, rzf)
        # normalize directions
        dn = torch.sqrt((dir_priv_raw.real ** 2 + dir_priv_raw.imag ** 2).sum(dim=-1, keepdim=True) + 1e-12)
        dirs_priv = dir_priv_raw / dn
        dn0 = torch.sqrt((dir0_raw.real ** 2 + dir0_raw.imag ** 2).sum(dim=-1, keepdim=True) + 1e-12)
        dir0 = dir0_raw / dn0
        # rho (sigmoid, free within [rho_min, rho_max])
        rho_raw = self.rho_head(torch.cat([e, ce], dim=-1)).squeeze(-1)
        rho = self.rho_min + (self.rho_max - self.rho_min) * torch.sigmoid(rho_raw)
        pcomp = self.pcomp(rho)
        ptx = torch.clamp(self.P_max - pcomp, min=1e-9) * (1.0 - 1e-12)
        # power heads
        pc = self.pc_min + (self.pc_max - self.pc_min) * torch.sigmoid(self.pc_head(c).squeeze(-1))
        logits = self.power_head(torch.cat([e, ce], dim=-1)).squeeze(-1)  # (B,K)
        priv_shares = torch.softmax(logits / self.temp, dim=-1)
        p_common = pc * ptx
        p_priv = (1.0 - pc)[:, None] * ptx[:, None] * priv_shares
        W = torch.cat(
            [torch.sqrt(p_common.clamp_min(1e-18))[:, None, None] * dir0.unsqueeze(1),
             torch.sqrt(p_priv.clamp_min(1e-18))[:, :, None] * dirs_priv], dim=1,
        )
        shares = torch.cat([pc.unsqueeze(1), (1.0 - pc)[:, None] * priv_shares], dim=1)
        return {"W": W, "rho": rho, "p": torch.cat([p_common.unsqueeze(1), p_priv], dim=1),
                "ptx": ptx, "pcomp": pcomp, "shares": shares, "logits": logits,
                "alpha": alpha, "beta": beta, "alpha0": alpha0, "beta0": beta0}


@torch.no_grad()
def policy_forward_v2_np(model: FullBeamPolicyV2, g0, h, spec: CellSpec):
    model.eval()
    hc = canonicalize_h(h)
    x = channel_features(g0, hc, spec)
    out = model(torch.as_tensor(x[None, :], dtype=torch.float32))
    rho = out["rho"][0].cpu().numpy().astype(np.float64)
    W = out["W"][0].cpu().numpy().astype(np.complex128)
    W = normalize_W_np(W, rho, spec)
    return rho, W


# ===========================================================================
# 结构化 ZF 活跃集族（由教师解结构反推得到的闭式参数化）
# ===========================================================================
def _subsets(K, M):
    import itertools
    return np.array(list(itertools.combinations(range(int(K)), int(M))), dtype=np.int64)


def zf_candidate_tables(h, g0, spec: CellSpec, p=None, margin_mbps: float = 0.02):
    """对全部 C(K,M)=70 个 M-用户活跃集，构造闭式 ZF 私有波束族并打分。

    结构（r=rho_min 固定，教师 100% 落在 rho_min）：
      * 活跃集 S (|S|=M)：私有波束 W_S = inv(h_S^H)^T 行归一（对 S 内其余用户精确零干扰）；
      * 私有功率：对 g_k=|h_k^H d_k|^2 做闭式注水（最大化 sum_k log2(1+p_k g_k)）；
      * 公共波束：sqrt(g0) 加权 MRT 和（单位化）；公共功率占比 pc 取满足
        r0c >= sum_k a_lo_k 的最小值（非活跃用户 a_lo=c_min*rho=1.25 Mbps；活跃用户
        a_lo=max(0,1.25-r_pk)），即公共流"刚好"覆盖私有 QoS 缺口的可行边界；
      * 在该可行边界上 sum_c = (sum_k r_pk + r0c)/rho。
    返回 dict：scores(70,)、pc(70,)（不可行为 nan）、以及重建单个候选所需数据。
    """
    import itertools

    from .common import unit_directions

    p = p if p is not None else build_params(spec)
    h = np.asarray(h, dtype=np.complex128)
    g0 = np.asarray(g0, dtype=np.float64)
    K, M = h.shape
    rho = float(p.rho_min)
    B = float(p.B_hz)
    cmin_mbps = float(p.c_min) * rho / 1.0e6
    Ptx = float(p.P_max) - float(p.p0) * float(np.sum(p.load(np.full(K, rho))))
    C = _subsets(K, M)
    nS = len(C)
    hs = h[C]                                    # (nS,M,M)
    R = np.linalg.inv(hs.conj())                 # Wp^T = inv(hs^H)
    Wp = np.transpose(R, (0, 2, 1))              # (nS,M,M) rows = private beams
    Wp = Wp / np.maximum(np.linalg.norm(Wp, axis=-1, keepdims=True), 1e-30)
    g = np.abs(np.einsum("sim,sim->si", hs.conj(), Wp)) ** 2   # (nS,M) |h_k^H d_k|^2
    mrt, _ = unit_directions(h)
    v0 = (np.sqrt(np.maximum(g0, 1e-12))[:, None] * mrt).sum(axis=0)
    v0 = v0 / max(np.linalg.norm(v0), 1e-30)
    h0g = np.abs(h @ v0.conj()) ** 2             # (K,) |h_k^H d0|^2
    G = np.abs(np.einsum("km,sjm->skj", h.conj(), Wp)) ** 2    # (nS,K,M)
    inactive_alo = (K - M) * cmin_mbps

    def wf_and_rates(pc):
        Ppriv = (1.0 - pc) * Ptx
        lo = np.full(nS, 1e-10)
        hi = np.full(nS, 1e6)
        for _ in range(45):
            lam = np.sqrt(lo * hi)
            s = np.maximum(0.0, 1.0 / lam[:, None] - 1.0 / np.maximum(g, 1e-30)).sum(axis=1)
            lo = np.where(s > Ppriv, lam, lo)
            hi = np.where(s > Ppriv, hi, lam)
        lam = np.sqrt(lo * hi)
        pk = np.maximum(0.0, 1.0 / lam[:, None] - 1.0 / np.maximum(g, 1e-30))
        rp = B * np.log2(1.0 + pk * g) / 1.0e6      # (nS,M) Mbps
        need = inactive_alo + np.maximum(0.0, cmin_mbps - rp).sum(axis=1)
        I = np.einsum("sj,skj->sk", pk, G)          # (nS,K) interference from private beams
        pc_arr = np.asarray(pc, dtype=np.float64)
        pc_col = pc_arr[:, None] if pc_arr.ndim > 0 else float(pc_arr)
        rc = B * np.log2(1.0 + (pc_col * Ptx) * h0g[None, :] / (I + 1.0)) / 1.0e6
        r0c = rc.min(axis=1)
        return pk, rp, need, r0c

    lo = np.zeros(nS)
    hi = np.full(nS, 0.99)
    # 先用统一初值判断每个候选是否在 pc<=0.99 下可行
    _, _, need_hi, r0c_hi = wf_and_rates(0.99)
    ok = r0c_hi >= need_hi + float(margin_mbps)
    hi = np.where(ok, hi, 0.0)
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        _, _, need, r0c = wf_and_rates(mid)
        good = r0c >= need + float(margin_mbps)
        hi = np.where(good & ok, mid, hi)
        lo = np.where(good & ok, lo, mid)
    pk, rp, need, r0c = wf_and_rates(hi)
    feas = ok & (r0c >= need + 0.5 * float(margin_mbps)) & (hi <= 0.99)
    score = 4.0 * (rp.sum(axis=1) + r0c)
    score = np.where(feas, score, -1.0)
    return {"scores": score, "pc": hi, "pk": pk, "feas": feas, "C": C, "Wp": Wp,
            "v0": v0, "Ptx": Ptx, "rho": rho}


def zf_build_W(tab, idx, K, M):
    """由 candidate_tables 重建第 idx 个候选的 (rho, W)。"""
    C = tab["C"][idx]
    W = np.zeros((K + 1, M), dtype=np.complex128)
    W[0] = np.sqrt(max(tab["pc"][idx] * tab["Ptx"], 0.0)) * tab["v0"]
    pks = tab["pk"][idx]
    for j, k in enumerate(C):
        if pks[j] > 0:
            W[1 + int(k)] = np.sqrt(pks[j]) * tab["Wp"][idx][j]
    return np.full(K, tab["rho"], dtype=np.float64), W


def zf_oracle_np(h, g0, spec: CellSpec, p=None):
    """解析枚举最优候选（oracle over 70 structured ZF candidates）。"""
    tab = zf_candidate_tables(h, g0, spec, p)
    idx = int(np.argmax(tab["scores"]))
    rho, W = zf_build_W(tab, idx, int(spec.K), int(spec.M))
    return rho, W, idx, float(tab["scores"][idx]), tab


def candidate_features(h, g0, spec: CellSpec):
    """选择器输入：77 维全局信道特征（canonical h）。"""
    import torch
    from .fullbeam_policy_ordinary import canonicalize_h

    hc = canonicalize_h(h)
    return channel_features(g0, hc, spec)


class SubsetSelectorMLP(nn.Module):
    """学习式活跃集选择器：77 维信道特征 -> 70 个候选子集的打分（nS 由 spec 决定）。"""

    def __init__(self, spec: CellSpec, n_cand: int = 70, hidden=(128, 128)):
        super().__init__()
        self.spec = spec
        self.feat_dim = feature_dim(spec)
        layers = []
        d_in = self.feat_dim
        for d in hidden:
            layers += [nn.Linear(d_in, int(d)), nn.LayerNorm(int(d)), nn.SiLU()]
            d_in = int(d)
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(d_in, int(n_cand))
        self.register_buffer("feat_mean", torch.zeros(self.feat_dim))
        self.register_buffer("feat_std", torch.ones(self.feat_dim))

    def set_feat_stats(self, mean, std):
        self.feat_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.feat_std.copy_(torch.as_tensor(np.maximum(std, 1e-6), dtype=torch.float32))

    def forward(self, x):
        x = torch.as_tensor(x, dtype=torch.float32) if not torch.is_tensor(x) else x.float()
        return self.head(self.trunk((x - self.feat_mean) / self.feat_std))


def selector_policy_np(model, h, g0, spec: CellSpec, p=None):
    """学习选择器 + 闭式 ZF/注水/公共功率层：输出 (rho,W,idx,score)。"""
    import torch

    model.eval()
    x = candidate_features(h, g0, spec)
    with torch.no_grad():
        logits = model(torch.as_tensor(x[None, :], dtype=torch.float32))[0].cpu().numpy()
    tab = zf_candidate_tables(h, g0, spec, p)
    idx = int(np.argmax(logits))
    rho, W = zf_build_W(tab, idx, int(spec.K), int(spec.M))
    return rho, W, idx, float(tab["scores"][idx]), float(logits[idx])
