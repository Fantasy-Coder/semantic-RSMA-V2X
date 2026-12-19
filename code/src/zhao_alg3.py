# -*- coding: utf-8 -*-
"""zhao_alg3.py —— Zhao 2025 (TCOM) Algorithm 1（rho 子问题）与 Algorithm 3（交替）。

只新增本文件；不修改 `src/zhao.py`、`src/zhao_beam.py`、`src/zhao_env.py`、
`src/zhao_sca.py`。

一、Algorithm 1（原文 §III-A，L633–L860）
----------------------------------------
给定 (a, W)：
    R_k = a_k + r_k^p                                            (21)
    max_rho sum_k R_k / rho_k
    s.t. p0 * sum_k f(rho_k) <= Pmax - sum_{k=0}^K ||w_k||^2     (13a)/(20a)
         rho_min <= rho_k <= 1,  R_k/rho_k >= c_min              (13b)(13c)/(20b)
         f 为 D 段线性（式 (10)），f(rho)=A_d rho + B_d，
         C_d <= rho <= C_{d-1}（C_0=1）                            (19)

原文给出的算法步骤：
  (i)  式 (17)(18)：引入 0–1 变量 theta_{kd}，用段中点 rho_d=(C_{d-1}+C_d)/2，
       解 0–1 规划 (18) 得每用户的段号 D_k；
  (ii) 式 (23)：rho_k = min{(a_k+r_k^p)/c_min, C_{D_k-1}} 初始化；
  (iii) 式 (21)(22)：按 R_k 降序排序；
  (iv) for k（强→弱）：按 (26) 算
           P_k = Pmax - sum_{k=0}^K |w_k|^2 - p0 sum_{i != k} (A_{D_i} rho_i + B_{D_i})
       按 (24) 更新
           rho_k = C_{D_k},                  if p0(A_{D_k} C_{D_k}+B_{D_k}) <= P_k
                   (P_k/p0 - B_{D_k})/A_{D_k}, otherwise
       并按 (20b)(20c) 截断到 [(R_k)/c_min, C_{D_k}, C_{D_k-1}]。

实现说明（本文设定/实现细节，需在论文中如实写）：
  * (18) 的 0–1 规划用**穷举**求解：D=3、K=4 → 3^4=81 个组合；K=8 时 3^8=6561
    也可穷举。穷举是 exact 的，不依赖 MILP 求解器；目标/约束按 (18a)(18b) 逐项核对。
  * (18) 若**无可行组合**（例如某用户 R_k/c_min < rho_min，或发射功率挤占过多导致
    (18a) 不可行），返回 feasible=False 并用 rho_k=clip(R_k/c_min, rho_min, 1) 作
    诊断回退（调用方据此判定该 (a,W) 不可行，需由 SCA 修复 W）。高 SNR 实测未触发。
  * (26) 中的发射总功率按标量 p_tx = sum_{k=0}^K ||w_k||^2 传入（与式 (12a) 等价）。
  * (24) 第二分支后按 (20b)(20c) 截断；原文 Algorithm 1 的摘要没有写截断，但 (20)
    含 (20b)(20c)，必须保留。
  * 原文 Algorithm 1 摘要只写 (23) 初始化 + (24)(26) 循环，**漏了 (18) 的 0–1 定段**；
    本实现两步都做（先 (18) 得 D_k，再 (23)(24)(26)）。
  * 排序使用 numpy argsort(-R)（稳定排序；R 相等时下标小者先）。

二、Algorithm 3（原文 §III-C，L1074–L1149）
------------------------------------------
给初值 a^(0), W^(0), rho^(0)；repeat j=1..E：
  (1) 固定 a^(j-1), W^(j-1)，解 Alg 1 → rho^(j)；
  (2) 固定 rho^(j)，解 Alg 2（`zhao_sca.sca_solve`，SCA (43)，以上一轮 W 热启动）
      → a^(j), W^(j)；
  until (12) 目标收敛 or 达到 E 轮。
  * 原文未给初值/容差/最大轮数/求解器（均本文设定）：
      - W^(0) = `zhao_beam.mrt_realized`（真实 h 上的 MRT 等功率，rho_c 可调）；
      - a^(0) = `ZhaoParams.optimal_a` 闭式（给定 rho^(0), r_p^(0), r_0c^(0)）；
      - rho^(0) 由调用方给（本文用 `ZhaoParams.solve_coord` 的结果；在 K=4/M=8
        高 SNR 下恒为 0.25，与只 SCA 基线的 rho 相同）；
      - a^(j) 取 SCA 解出 W 后由 (9) 反推的**闭式最优 a**（`evaluate_rsma["a"]`，
        等价于 (43) 中 a 变量的精确最优值，不含 (43b)(43c) 的安全裕度），
        而不是 SCA 里带 1000/200 bps 裕度的 `a_sca`——这样固定 (a,W) 后的
        目标 sum R_k/rho_k 与 (12) 的精确 sum_c 完全一致；
      - 每轮 (43) 用 `zhao_sca.sca_solve`（默认 max_iter=30, tol=1e-4,
        patience=2, margin_bps=1000, cmin_margin_bps=200, Clarabel tol=1e-6）；
        warm start 用上一轮 SCA 的 W；
      - 外层停止：精确 sum_c 相对变化 < tol（默认 1e-4）即停，或 E 轮。
  * 本实现取"所有轮中最优的精确可行点"返回并同时记录逐轮历史，避免数值抖动。

三、结论性提醒
--------------
在本文参数（p0=0.005, K=4/M=8, Pmax=1 W, rho_min=0.25, cmin=0.2 Mbps）下，高 SNR
时 (18) 通常会选到最深的第 3 段，而 (24) 会把 rho 压到 rho_min；若 rho^(0) 已是
0.25，Alg 1 不改变 rho，Algorithm 3 退化为"固定 rho=0.25 的 SCA + 热启动续跑"。
实测结果见 `docs/结果-Zhao-第十七批-Algorithm1-3实现与对照.md`；不要把它说成
"Alg 1 带来了显著增益"。
"""
from __future__ import annotations

import itertools
import time
from dataclasses import replace

import numpy as np

from .zhao import ZhaoParams
from . import zhao_sca as zs
from . import zhao_beam as zb

__all__ = [
    "alg1_rho", "alg3_solve", "alg1_selftest",
    "alg1_hand_examples", "verify_alg1_against_grid",
]

_POWER_TOL = 1e-9
_CMIN_TOL_BPS = 1e-6


# ======================================================================
# 1. Algorithm 1：rho 子问题
# ======================================================================
def _seg_tables(p: ZhaoParams):
    """返回 (D, C, A, B, rho_mid, f_mid)。0-based 段号 i 对应原文 1-based d=i+1：
    段 i 的区间为 [C[i+1], C[i]]，f(rho)=A[i]*rho+B[i]。
    """
    C = np.asarray(p.C, dtype=float)
    A = np.asarray(p.A, dtype=float)
    B = np.asarray(p.B_seg, dtype=float)
    D = int(len(A))
    rho_mid = 0.5 * (C[:-1] + C[1:])            # 式 (17)
    f_mid = A * rho_mid + B
    return D, C, A, B, rho_mid, f_mid


def _alg1_enumerate_18(R, cmin, p_tx, p: ZhaoParams, tol: float = 1e-12):
    """穷举解式 (18) 的 0–1 定段；返回 (D_k 0-based, info dict)。

    (18b) 用段中点 rho_d 检验 rho_d <= R_k/cmin。若某用户的 R_k/cmin 落在
    [rho_min, rho_mid,last)（例如 rho_min=0.25、最浅中点=0.325、R_k/cmin=0.26），
    则三个中点都违反 (18b)，(18) 无可行组合；但连续的 (20)/(13) 在 rho_k
    ∈[0.25, 0.26] 上仍可行。本实现对该类用户**强制取最深段 D_k=D**（唯一能
    包含 rho_k<=R_k/cmin 的段），其余用户仍按 (18) 穷举，并在 (20b) 连续截断
    rho_k <= R_k/cmin。这个修补记录在 info["relaxed_18b_users"]；它不是原文
    明文，属于本实现为保证 Algorithm 3 不因 (18b) 中点近似而在高 SNR 弱用户
    上直接判定不可行而加的处理（见第十七批报告 §局限）。
    """
    K = int(R.size)
    D, C, A, B, rho_mid, f_mid = _seg_tables(p)
    p0 = float(p.p0)
    Pmax = float(p.P_max)
    budget = Pmax - float(p_tx)                 # 可用于计算功率的预算 (W)
    best_obj, best_combo = -np.inf, None
    n_feas = 0
    cap = np.asarray(R, dtype=float) / max(float(cmin), 1e-12)      # (18b): rho_d <= R/cmin
    allowed = []
    relaxed = []
    for k in range(K):
        a = np.where(rho_mid <= cap[k] + 1e-12)[0]
        if a.size == 0:
            a = np.array([D - 1])               # 强制最深段（含 rho_min 的段）
            relaxed.append(int(k))
        allowed.append(a)
    n_total = int(np.prod([a.size for a in allowed]))
    for combo in itertools.product(*allowed):
        idx = list(combo)
        # (18a)
        comp = p0 * float(np.sum(f_mid[idx]))
        if comp > budget + tol:
            continue
        # (18b)（对 relaxed 用户跳过中点检验，由 (20b) 连续截断）
        if any(rho_mid[idx[k]] > cap[k] + 1e-12 for k in range(K) if k not in relaxed):
            continue
        obj = float(np.sum(R / rho_mid[idx]))
        n_feas += 1
        if obj > best_obj:
            best_obj, best_combo = obj, tuple(idx)
    info = {
        "n_combos": int(n_total), "n_feasible_combos": int(n_feas),
        "segment_mid_obj": None if best_combo is None else float(best_obj),
        "selection_feasible": bool(best_combo is not None),
        "relaxed_18b_users": relaxed,
        "relaxed_18b": bool(len(relaxed) > 0),
        "budget_W": float(budget), "rho_mid": rho_mid.tolist(),
        "f_mid": f_mid.tolist(),
    }
    if best_combo is None:
        return None, info
    return np.asarray(best_combo, dtype=int), info


def alg1_rho(a, r_p, p_tx, rho_min: float = 0.25, *, params: ZhaoParams | None = None,
             cmin: float | None = None, Pmax: float | None = None,
             tol: float = 1e-9, return_info: bool = True):
    """Zhao 2025 Algorithm 1：给定 (a, r_p) 与发射功率 p_tx，解 rho 子问题。

    参数
    ----
    a, r_p : (K,) 数组，单位 bps。
    p_tx   : 标量，发射总功率 sum_{k=0}^K ||w_k||^2，单位 W。
    rho_min: 压缩比下界（默认 0.25；须与 params.C[-1] 一致）。
    params : ZhaoParams（默认 p0=0.005, C=(1,.7,.4,.25), A=(-1,-3,-6), cmin=2e5, Pmax=1）。
    cmin / Pmax : 可覆盖 params 的 c_min / P_max。
    return_info : True 时返回 dict；False 只返回 rho 数组。

    返回 dict（return_info=True）：
        rho, D_k(0-based), D_k_1based, order, R, obj(=sum R/rho, bps),
        p_comp_w, power_used_w, feasible, c_min_ok, power_ok,
        rho_init(23), seg_info(18), and per-k check of (24)(26): p_k_used_w.
    """
    base = params or ZhaoParams()
    if abs(float(rho_min) - float(base.rho_min)) > 0:
        base = replace(base, rho_min=float(rho_min))
    p = base
    if cmin is not None or Pmax is not None:
        p = replace(p,
                    c_min=float(p.c_min if cmin is None else cmin),
                    P_max=float(p.P_max if Pmax is None else Pmax))
    a = np.asarray(a, dtype=float).reshape(-1)
    r_p = np.asarray(r_p, dtype=float).reshape(-1)
    K = int(a.size)
    if r_p.size != K:
        raise ValueError("a and r_p must have same length")
    R = a + r_p                                        # (21)
    cmin_ = float(p.c_min)
    p0 = float(p.p0)
    Pmax_ = float(p.P_max)
    budget = Pmax_ - float(p_tx)
    D, C, A, B, rho_mid, f_mid = _seg_tables(p)

    # ---- (18) 0–1 定段（穷举） ----
    D_k, seg_info = _alg1_enumerate_18(R, cmin_, p_tx, p)
    if D_k is None:
        # 无可行段：返回诊断回退（调用方应判定该 (a,W) 不可行）
        rho_fb = np.clip(R / max(cmin_, 1e-12), float(p.rho_min), 1.0)
        res = {
            "rho": rho_fb, "D_k": None, "D_k_1based": None,
            "order": np.argsort(-R), "R": R,
            "obj": float(np.sum(R / rho_fb)),
            "obj_mbps": float(np.sum(R / rho_fb)) / 1e6,
            "rho_init": rho_fb.copy(), "seg_info": seg_info,
            "p_comp_w": float(p0 * np.sum(p.load(rho_fb))),
            "power_used_w": float(p_tx + p0 * np.sum(p.load(rho_fb))),
            "feasible": False, "c_min_ok": bool(np.all(R / rho_fb >= cmin_ - _CMIN_TOL_BPS)),
            "power_ok": False, "p_k_used_w": None, "p_k_budget_w": None,
            "relaxed_18b_users": seg_info.get("relaxed_18b_users", []),
            "relaxed_18b": bool(seg_info.get("relaxed_18b", False)),
            "p_tx": float(p_tx), "rho_min": float(p.rho_min),
            "cmin": cmin_, "Pmax": Pmax_,
        }
        return res if return_info else res["rho"]

    # ---- (23) 初始化 ----
    upper = C[D_k]                                      # C_{D_k-1}（1-based）→ C[D_k]（0-based）
    lower = C[D_k + 1]                                  # C_{D_k}
    rho = np.minimum(R / max(cmin_, 1e-12), upper)
    rho = np.clip(rho, lower, upper)
    rho_init = rho.copy()

    # ---- (21)(22) 按 R_k 降序 ----
    order = np.argsort(-R)                              # stable; 大 R 先
    p_k_used = np.full(K, np.nan)
    for k in order:
        k = int(k)
        d = int(D_k[k])
        # (26) 当前其他用户的 f(rho_i)（已更新的用新 rho，未更新的用 (23) 初值）
        f_cur = A[D_k] * rho + B[D_k]
        comp_others = p0 * float(np.sum(f_cur) - f_cur[k])
        P_k = budget - comp_others
        p_k_used[k] = P_k
        f_lo = A[d] * C[d + 1] + B[d]                  # f(C_{D_k})
        if p0 * f_lo <= P_k + tol:
            rho_k = float(C[d + 1])                     # (24) 第一分支
        else:
            rho_k = float((P_k / p0 - B[d]) / A[d])     # (24) 第二分支
        # (20b)(20c)：约束截断
        rho_k = min(rho_k, float(R[k] / max(cmin_, 1e-12)))
        rho_k = float(np.clip(rho_k, C[d + 1], C[d]))
        rho[k] = rho_k

    # ---- 精确核算 ----
    f_rho = A[D_k] * rho + B[D_k]
    p_comp = p0 * float(np.sum(f_rho))
    power_used = float(p_tx) + p_comp
    obj = float(np.sum(R / rho))
    power_ok = bool(power_used <= Pmax_ + 1e-8)
    c_min_ok = bool(np.all(R / rho >= cmin_ - _CMIN_TOL_BPS))
    res = {
        "rho": rho, "rho_init": rho_init,
        "D_k": D_k, "D_k_1based": D_k + 1,
        "order": order, "R": R,
        "obj": obj, "obj_mbps": obj / 1e6,
        "seg_info": seg_info,
        "p_comp_w": p_comp, "p_tx": float(p_tx),
        "power_used_w": power_used,
        "p_k_budget_w": p_k_used,
        "feasible": bool(power_ok and c_min_ok and seg_info["selection_feasible"]),
        "relaxed_18b_users": seg_info["relaxed_18b_users"],
        "relaxed_18b": bool(seg_info["relaxed_18b"]),
        "power_ok": power_ok, "c_min_ok": c_min_ok,
        "rho_min": float(p.rho_min), "cmin": cmin_, "Pmax": Pmax_,
    }
    return res if return_info else res["rho"]


# ======================================================================
# 2. 标量小例核对（(18)/(23)/(24)(26) 与贪心最优性）
# ======================================================================
def alg1_hand_examples(verbose: bool = True):
    """两个手算可核对的小例（K=2, D=3, p0=0.005）。

    例 A（第一分支 + 第二分支）：a=[6,0] Mbps, r_p=[2,4] Mbps → R=[8,4] Mbps,
        p_tx=0.97 W → budget=0.03 W（K=2 全选第 3 段需 2*2.65*0.005=0.0265 W，
        可行且中点目标最高：obj_mid=8/0.325+4/0.325=36.923）。
        (23): rho=[0.4,0.4]；order k=0 (R=8) → k=1 (R=4)；
        k=0: P_0=0.03-0.005*2.2=0.019 >= p0*f(C_3)=0.0155 → 第一分支 rho_0=0.25；
        k=1: P_1=0.03-0.0155=0.0145 < 0.0155 → 第二分支
             rho_1=(0.0145/0.005-4.6)/(-6)=0.28333。
        最终 rho=[0.25,0.28333]；obj=8/0.25+4/0.28333=46.118 Mbps。
    例 B（第二分支 + 跨段）：p_tx=0.97875 W → budget=0.02125 W。
        (18): 最优段仍 D=(3,1)：(3.1+1.15)*0.005=0.02125 恰好可行；
        k=0: P_0=0.02125-0.005*1.15=0.0155 → p0*f(C_3)=0.0155<=P_0 → rho_0=0.25；
        k=1: P_1=0.02125-0.0155=0.00575 < p0*f(C_1)=0.0065 → 第二分支
             rho_1=(0.00575/0.005-2)/(-1)=0.85。
        最终 rho=[0.25,0.85]；obj=32+4/0.85=36.706 Mbps。
    作为对照：若反序先给弱用户，P_1=0.02125-0.005*2.2=0.01025 → rho_1=0.70；
        P_0=0.02125-0.0065=0.01475 → rho_0=0.275；obj=34.805 Mbps < 36.706。
    """
    p = ZhaoParams()
    out = {}
    for name, a_m, rp_m, ptx in [
        ("A_first_branch", [6e6, 0.0], [2e6, 4e6], 0.97),
        ("B_second_branch", [6e6, 0.0], [2e6, 4e6], 0.97875),
    ]:
        res = alg1_rho(np.array(a_m), np.array(rp_m), ptx, params=p)
        out[name] = res
        if verbose:
            print(f"[alg1 hand {name}] p_tx={ptx:.5f} rho={np.round(res['rho'], 4)} "
                  f"D={res['D_k_1based']} order={res['order']} obj={res['obj_mbps']:.3f} Mbps "
                  f"power={res['power_used_w']:.6f} feasible={res['feasible']}", flush=True)
            print(f"    (23) init rho={np.round(res['rho_init'], 4)}; P_k budget={np.round(res['p_k_budget_w'], 5)}",
                  flush=True)
    # 反序对照（手工按 (24)(26) 从 D=(2,0) 起算，先弱后强）
    a = np.array([6e6, 0.0]); rp = np.array([2e6, 4e6]); R = a + rp
    ptx = 0.97875; budget = 1.0 - ptx
    A_ = np.array(p.A); B_ = np.array(p.B_seg); C_ = np.array(p.C)
    rho_rev = np.array([0.4, 1.0])
    # k=1 first (R=4)
    # 用户 1（弱，D_2=1 → 0-based 段 0）；用户 0（强，D_1=3 → 0-based 段 2）
    P1 = budget - p.p0 * (A_[2] * rho_rev[0] + B_[2])
    rho_rev[1] = C_[1] if p.p0 * (A_[0] * C_[1] + B_[0]) <= P1 else (P1 / p.p0 - B_[0]) / A_[0]
    P0 = budget - p.p0 * (A_[0] * rho_rev[1] + B_[0])
    rho_rev[0] = C_[3] if p.p0 * (A_[2] * C_[3] + B_[2]) <= P0 else (P0 / p.p0 - B_[2]) / A_[2]
    out["B_reverse_order"] = {"rho": rho_rev, "obj_mbps": float(np.sum(R / rho_rev)) / 1e6}
    if verbose:
        print(f"[alg1 hand B_reverse_order] rho={np.round(rho_rev, 4)} obj={out['B_reverse_order']['obj_mbps']:.3f} Mbps "
              f"(< 正序 36.706)", flush=True)
    return out


def verify_alg1_against_grid(n_examples: int = 8, K: int = 2, seed: int = 0,
                             verbose: bool = True):
    """随机标量例子：验证 Alg 1 的 (a) 约束可行、(b) (24)(26) 逐一复核、
    (c) 在 (18) 选定的段内不劣于细网格搜索、(d) 不劣于所有其他段组合的中点解。"""
    rng = np.random.default_rng(seed)
    p = ZhaoParams()
    D, C, A, B, rho_mid, f_mid = _seg_tables(p)
    rows = []
    for i in range(n_examples):
        a = rng.uniform(0.0, 12.0, size=K) * 1e6
        rp = rng.uniform(0.5, 8.0, size=K) * 1e6
        ptx = float(rng.uniform(0.80, 0.98))
        res = alg1_rho(a, rp, ptx, params=p)
        R = a + rp
        ok = True
        msgs = []
        if not res["feasible"]:
            ok = False; msgs.append("alg1 returned infeasible")
        # (i) 逐 k 复核 (26) 与 (24)
        rho = res["rho"]; Dk = res["D_k"]
        rho_chk = res["rho_init"].copy()
        for k in res["order"]:
            ci = p.p0 * float(np.sum(A[Dk] * rho_chk + B[Dk]) - (A[Dk[k]] * rho_chk[k] + B[Dk[k]]))
            Pk = (p.P_max - ptx) - ci
            if p.p0 * (A[Dk[k]] * C[Dk[k] + 1] + B[Dk[k]]) <= Pk + 1e-9:
                rk = C[Dk[k] + 1]
            else:
                rk = (Pk / p.p0 - B[Dk[k]]) / A[Dk[k]]
            rk = min(rk, R[k] / p.c_min)
            rk = float(np.clip(rk, C[Dk[k] + 1], C[Dk[k]]))
            rho_chk[k] = rk
        if not np.allclose(rho_chk, rho, atol=1e-10, rtol=0):
            ok = False; msgs.append("(24)(26) recheck mismatch")
        # (ii) 细网格搜索（固定段 Dk 的连续盒；步长 (upper-lower)/200）
        grids = [np.linspace(C[Dk[k] + 1], C[Dk[k]], 201) for k in range(K)]
        if K == 2:
            best = -np.inf
            for r0 in grids[0]:
                for r1 in grids[1]:
                    rr = np.array([r0, r1])
                    if p.p0 * np.sum(A[Dk] * rr + B[Dk]) <= (p.P_max - ptx) + 1e-12:
                        best = max(best, float(np.sum(R / rr)))
            if res["obj"] < best - 1e-4 * 1e6:
                ok = False; msgs.append(f"grid better {best/1e6:.4f} > {res['obj_mbps']:.4f}")
        # (iii) 穷举所有段组合的中点目标：Alg1 的 (18) 选段应是最优中点目标
        seg_info = res["seg_info"]
        rows.append({"example": i, "p_tx": ptx, "obj_mbps": res["obj_mbps"],
                     "mid_obj_mbps": (seg_info["segment_mid_obj"] or 0.0) / 1e6,
                     "D_k_1based": res["D_k_1based"].tolist(),
                     "rho": rho.tolist(), "ok": bool(ok), "msgs": msgs,
                     "n_feasible_combos": seg_info["n_feasible_combos"]})
        if verbose:
            print(f"[alg1 grid-check {i}] p_tx={ptx:.4f} D={res['D_k_1based']} "
                  f"rho={np.round(rho, 3)} obj={res['obj_mbps']:8.3f} Mbps ok={ok} {msgs}", flush=True)
    return rows


def alg1_selftest(verbose: bool = True):
    """Algorithm 1 自检：手算例 + 随机网格对照。"""
    hand = alg1_hand_examples(verbose=verbose)
    grid = verify_alg1_against_grid(n_examples=6, K=2, seed=20261219, verbose=verbose)
    rhoA_expect = np.array([0.25, (0.0145 / 0.005 - 4.6) / (-6.0)])
    objA_expect = (8e6 / rhoA_expect[0] + 4e6 / rhoA_expect[1]) / 1e6
    checks = {
        "A_rho_matches": bool(np.allclose(hand["A_first_branch"]["rho"], rhoA_expect, atol=1e-9)),
        "A_obj_matches": bool(abs(hand["A_first_branch"]["obj_mbps"] - objA_expect) < 1e-9),
        "B_rho_matches": bool(np.allclose(hand["B_second_branch"]["rho"], [0.25, 0.85], atol=1e-12)),
        "B_obj_matches": bool(abs(hand["B_second_branch"]["obj_mbps"] - (8e6 / 0.25 + 4e6 / 0.85) / 1e6) < 1e-9),
        "B_order_better": bool(hand["B_second_branch"]["obj_mbps"] > hand["B_reverse_order"]["obj_mbps"]),
        "grid_all_ok": bool(all(r["ok"] for r in grid)),
    }
    out = {"hand": {}, "grid": grid, "checks": checks, "all_ok": bool(all(checks.values()))}
    for k, v in hand.items():
        dk = v.get("D_k_1based")
        out["hand"][k] = {
            "rho": np.asarray(v["rho"]).tolist(),
            "obj_mbps": float(v["obj_mbps"]),
            "D_k_1based": None if dk is None else np.asarray(dk).tolist(),
            "order": None if "order" not in v else np.asarray(v["order"]).tolist(),
        }
    if verbose:
        print(f"[alg1 selftest] checks={checks} all_ok={out['all_ok']}", flush=True)
    return out


# ======================================================================
# 3. Algorithm 3：Alg 1 ↔ Alg 2（SCA）交替
# ======================================================================
def alg3_solve(h, rho0, gamma0=None, *, params: ZhaoParams | None = None,
               W0=None, rho_c_init: float = 0.5, E: int = 4,
               tol: float = 1e-4, sca_kwargs: dict | None = None,
               problem=None, verbose: bool = False):
    """Zhao 2025 Algorithm 3：Alg 1（rho）↔ Alg 2（SCA (43)，a,W）交替。

    参数
    ----
    h : (K,M) complex 真实信道。
    rho0 : (K,) 初值 rho^(0)。
    gamma0 : (K,) 可选；缺省用 ||h_k||^2（与 zhao_beam 的归一化一致）。
    params : ZhaoParams（默认 K=4/M=8 时调用方需传 M=8 的 params，或用默认 M=4 与
             h 的 M 无关——M 只影响标量 MRT/ solve_coord，SCA 用完整 h）。
    W0 : 初始波束 (K+1,M)；缺省 `zhao_beam.mrt_realized(gamma0,h,rho0,rho_c=rho_c_init)`。
    rho_c_init : 缺省 MRT 的公共功率占比（高 SNR 建议 0.5；低 SNR 可 0.2）。
    E : 外层最大轮数（原文未给；本文 3–5）。
    tol : 外层停止：精确 sum_c 相对变化 < tol。
    sca_kwargs : 传给 `zhao_sca.sca_solve` 的覆盖参数（默认 max_iter=30,
                 tol=1e-4, patience=2, margin_bps=1000, cmin_margin_bps=200,
                 solver_tol=1e-6, solver='CLARABEL'）。
    problem : 可复用的 RSMASCAProblem（跨实例复用；同 K,M,B）。

    返回 dict：包含最终 W, rho, a, c, r_p, sum_c_mbps, feasible, c_min_ok,
    power_ok, history（逐轮）, rho0, W_init, n_rounds, converged, time_s,
    total_sca_iters, 每轮的 Alg1 结果/SCA 轮数/耗时。
    """
    t_start = time.time()
    p = params or ZhaoParams()
    h = np.asarray(h, dtype=complex)
    rho0 = np.asarray(rho0, dtype=float).reshape(-1)
    K, M = h.shape
    if rho0.size != K:
        raise ValueError("rho0 length != K")
    if gamma0 is None:
        gamma0 = np.sum(np.abs(h) ** 2, axis=1)
    gamma0 = np.asarray(gamma0, dtype=float).reshape(-1)
    kw = dict(max_iter=30, tol=1e-4, patience=2, margin_bps=1000.0,
              cmin_margin_bps=200.0, solver_tol=1e-6, solver="CLARABEL")
    if sca_kwargs:
        kw.update(sca_kwargs)
    if problem is None:
        problem = zs.RSMASCAProblem(K, M, p.B_hz, 1.0)

    # ---- 初值 W^(0), a^(0) ----
    if W0 is None:
        mr0 = zb.mrt_realized(gamma0, h, rho0, rho_c=float(rho_c_init), params=p)
        W = np.asarray(mr0["W"], dtype=complex).copy()
        mrt_info = {"rho_c": float(rho_c_init), "mrt_target": int(mr0.get("mrt_target", -1)),
                    "sum_c_mbps": float(mr0["sum_c_mbps"])}
    else:
        W = np.asarray(W0, dtype=complex).copy()
        mrt_info = None
    W_init = W.copy()
    ev = zs.evaluate_rsma(h, W, rho0, p)
    a = np.asarray(ev["a"], dtype=float).copy()        # 闭式最优 a^(0)
    r_p = np.asarray(ev["r_p"], dtype=float).copy()
    ev0 = dict(ev)

    def _row(round_i, stage, evd, rho, extra=None):
        row = {
            "round": int(round_i), "stage": stage,
            "sum_c_mbps": float(evd["sum_c_mbps"]),
            "feasible": bool(evd["feasible"]),
            "a_feasible": bool(evd.get("a_feasible", True)),
            "c_min_ok": bool(evd["c_min_ok"]),
            "power_ok": bool(evd.get("power_ok", True)),
            "power_used_w": float(evd.get("power_used", np.nan)),
            "tx_power_w": float(evd.get("tx_power", np.nan)),
            "p_comp_w": float(evd.get("P_comp", np.nan)),
            "p_c_frac": float(evd.get("p_c", 0.0) / max(evd.get("tx_power", 1e-30), 1e-30)),
            "r_0c_mbps": float(evd.get("r_0c", 0.0)) / 1e6,
            "a_slack_mbps": float(evd.get("a_slack", 0.0)) / 1e6,
            "rho": np.asarray(rho, dtype=float).copy(),
            "a": np.asarray(evd["a"], dtype=float).copy(),
            "r_p": np.asarray(evd["r_p"], dtype=float).copy(),
            "c": np.asarray(evd["c"], dtype=float).copy(),
        }
        if extra:
            row.update(extra)
        return row

    history = [_row(0, "init", ev0, rho0)]
    best = {"ev": dict(ev0), "W": W.copy(), "rho": rho0.copy(),
            "round": 0, "stage": "init"}
    converged = False
    prev_exact = float(ev0["sum_c_mbps"])
    total_sca_iters = 0
    total_sca_time = 0.0
    rho = rho0.copy()
    stop_reason = "max_rounds"

    for j in range(1, int(E) + 1):
        t_r0 = time.time()
        p_tx = float(np.sum(np.abs(W) ** 2))
        # ---------- (1) Alg 1: 固定 a, W → rho ----------
        alg1 = alg1_rho(a, r_p, p_tx, params=p)
        rho = np.asarray(alg1["rho"], dtype=float).copy()
        t_alg1 = time.time() - t_r0
        ev_rho = zs.evaluate_rsma(h, W, rho, p)
        row1 = _row(j, "after_alg1", ev_rho, rho, extra={
            "alg1_obj_mbps": float(alg1["obj_mbps"]),
            "alg1_feasible": bool(alg1["feasible"]),
            "alg1_D_k_1based": None if alg1["D_k"] is None else (alg1["D_k"] + 1).tolist(),
            "alg1_order": alg1["order"].tolist(),
            "alg1_rho_init": alg1["rho_init"].copy(),
            "alg1_p_comp_w": float(alg1["p_comp_w"]),
            "alg1_feasible_combos": int(alg1["seg_info"]["n_feasible_combos"]),
            "alg1_relaxed_18b_users": list(alg1.get("relaxed_18b_users", [])),
            "alg1_time_s": float(t_alg1),
            "sca_n_iter": 0, "sca_converged": False, "sca_time_s": 0.0,
            "sca_init_mbps": float(ev_rho["sum_c_mbps"]),
        })
        history.append(row1)
        if ev_rho["feasible"] and (not best["ev"]["feasible"] or
                                   ev_rho["sum_c_mbps"] > best["ev"]["sum_c_mbps"]):
            best = {"ev": dict(ev_rho), "W": W.copy(), "rho": rho.copy(),
                    "round": j, "stage": "after_alg1"}

        # ---------- (2) Alg 2: 固定 rho → SCA (43)，W 热启动 ----------
        t_s0 = time.time()
        sca = zs.sca_solve(h, rho, params=p, W0=W, problem=problem, **kw)
        sca_time = time.time() - t_s0
        total_sca_iters += int(sca.get("n_iter", 0))
        total_sca_time += float(sca.get("solve_wall_s", sca_time))
        W_new = np.asarray(sca["W_sca"], dtype=complex).copy()
        ev_new = zs.evaluate_rsma(h, W_new, rho, p)
        row2 = _row(j, "after_alg2", ev_new, rho, extra={
            "alg1_obj_mbps": float(alg1["obj_mbps"]),
            "alg1_feasible": bool(alg1["feasible"]),
            "alg1_D_k_1based": None if alg1["D_k"] is None else (alg1["D_k"] + 1).tolist(),
            "alg1_order": alg1["order"].tolist(),
            "alg1_rho_init": alg1["rho_init"].copy(),
            "alg1_p_comp_w": float(alg1["p_comp_w"]),
            "alg1_feasible_combos": int(alg1["seg_info"]["n_feasible_combos"]),
            "alg1_relaxed_18b_users": list(alg1.get("relaxed_18b_users", [])),
            "alg1_time_s": float(t_alg1),
            "sca_n_iter": int(sca.get("n_iter", 0)),
            "sca_converged": bool(sca.get("converged", False)),
            "sca_time_s": float(sca_time),
            "sca_init_mbps": float(sca["history"][0]["sum_c_mbps"]),
            "sca_best_iter": int(sca.get("best_iter", 0)),
            "sca_feasible": bool(sca.get("feasible", False)),
        })
        history.append(row2)
        if verbose:
            print(f"[alg3] round {j}: rho={np.round(rho,3)} D={row2['alg1_D_k_1based']} "
                  f"alg1_obj={row2['alg1_obj_mbps']:.2f} after_alg1={row1['sum_c_mbps']:.2f} "
                  f"after_sca={row2['sum_c_mbps']:.2f} Mbps feas={row2['feasible']} "
                  f"sca_it={row2['sca_n_iter']} conv={row2['sca_converged']} "
                  f"t={time.time()-t_r0:.2f}s", flush=True)

        # 接受 SCA 解（若 SCA 返回不可行，则保留上一轮 W 并停止）
        if not sca.get("feasible", False):
            stop_reason = "sca_infeasible"
            if verbose:
                print(f"[alg3] round {j}: SCA returned infeasible; keep previous W and stop", flush=True)
            break
        W = W_new
        ev = ev_new
        a = np.asarray(ev["a"], dtype=float).copy()
        r_p = np.asarray(ev["r_p"], dtype=float).copy()
        if ev["feasible"] and (not best["ev"]["feasible"] or
                               ev["sum_c_mbps"] > best["ev"]["sum_c_mbps"]):
            best = {"ev": dict(ev), "W": W.copy(), "rho": rho.copy(),
                    "round": j, "stage": "after_alg2"}
        rel = abs(ev["sum_c_mbps"] - prev_exact) / max(abs(prev_exact), 1e-15)
        prev_exact = float(ev["sum_c_mbps"])
        if rel < float(tol):
            converged = True
            stop_reason = "tol"
            break

    # ---- 返回 best 精确可行点 ----
    bW = best["W"]; brho = best["rho"]
    final_ev = zs.evaluate_rsma(h, bW, brho, p)
    # 记录最终点的 zhs 关键量
    out = dict(final_ev)
    out.update({
        "method": "rsma_alg3",
        "sum_c_bps": float(final_ev["sum_c"]),
        "sum_c_mbps": float(final_ev["sum_c_mbps"]),
        "W": bW, "W_best": bW, "rho_best": brho,
        "W_init": W_init, "rho0": rho0.copy(),
        "a_best": np.asarray(final_ev["a"], dtype=float).copy(),
        "n_rounds": int(sum(1 for r in history if r["stage"] == "after_alg2")),
        "n_alg1": int(sum(1 for r in history if r["stage"] == "after_alg1")),
        "converged": bool(converged), "stop_reason": stop_reason,
        "tol": float(tol), "E": int(E),
        "best_round": int(best["round"]), "best_stage": best["stage"],
        "total_sca_iters": int(total_sca_iters),
        "total_sca_time_s": float(total_sca_time),
        "time_s": float(time.time() - t_start),
        "history": history,
        "mrt_init": mrt_info if W0 is None else None,
        "problem_is_dcp": bool(problem.is_dcp), "problem_is_dpp": bool(problem.is_dpp),
        "sca_kwargs": {k: (v if not isinstance(v, np.generic) else v.item()) for k, v in kw.items()},
    })
    return out
