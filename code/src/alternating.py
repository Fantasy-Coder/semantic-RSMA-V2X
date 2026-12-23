"""Alternating algorithms: greedy compression-ratio allocation and outer SCA iterations."""

from __future__ import annotations
import itertools
import time
from dataclasses import replace
import numpy as np
from .model import SystemParams
from . import sca_solver as sca_solver
from . import beamforming as beamforming

__all__ = [
    "alg1_rho",
    "alg3_solve",
    "alg1_selftest",
    "alg1_hand_examples",
    "verify_alg1_against_grid",
]
_POWER_TOL = 1e-09
_CMIN_TOL_BPS = 1e-06


def _seg_tables(p: SystemParams):
    """Return segment tables for the piecewise computation load."""
    C = np.asarray(p.C, dtype=float)
    A = np.asarray(p.A, dtype=float)
    B = np.asarray(p.B_seg, dtype=float)
    D = int(len(A))
    rho_mid = 0.5 * (C[:-1] + C[1:])
    f_mid = A * rho_mid + B
    return (D, C, A, B, rho_mid, f_mid)


def _alg1_enumerate_18(R, cmin, p_tx, p: SystemParams, tol: float = 1e-12):
    """Enumerate segment assignments for the compression-ratio subproblem."""
    K = int(R.size)
    D, C, A, B, rho_mid, f_mid = _seg_tables(p)
    p0 = float(p.p0)
    Pmax = float(p.P_max)
    budget = Pmax - float(p_tx)
    best_obj, best_combo = (-np.inf, None)
    n_feas = 0
    cap = np.asarray(R, dtype=float) / max(float(cmin), 1e-12)
    allowed = []
    relaxed = []
    for k in range(K):
        a = np.where(rho_mid <= cap[k] + 1e-12)[0]
        if a.size == 0:
            a = np.array([D - 1])
            relaxed.append(int(k))
        allowed.append(a)
    n_total = int(np.prod([a.size for a in allowed]))
    for combo in itertools.product(*allowed):
        idx = list(combo)
        comp = p0 * float(np.sum(f_mid[idx]))
        if comp > budget + tol:
            continue
        if any(
            (rho_mid[idx[k]] > cap[k] + 1e-12 for k in range(K) if k not in relaxed)
        ):
            continue
        obj = float(np.sum(R / rho_mid[idx]))
        n_feas += 1
        if obj > best_obj:
            best_obj, best_combo = (obj, tuple(idx))
    info = {
        "n_combos": int(n_total),
        "n_feasible_combos": int(n_feas),
        "segment_mid_obj": None if best_combo is None else float(best_obj),
        "selection_feasible": bool(best_combo is not None),
        "relaxed_18b_users": relaxed,
        "relaxed_18b": bool(len(relaxed) > 0),
        "budget_W": float(budget),
        "rho_mid": rho_mid.tolist(),
        "f_mid": f_mid.tolist(),
    }
    if best_combo is None:
        return (None, info)
    return (np.asarray(best_combo, dtype=int), info)


def alg1_rho(
    a,
    r_p,
    p_tx,
    rho_min: float = 0.25,
    *,
    params: SystemParams | None = None,
    cmin: float | None = None,
    Pmax: float | None = None,
    tol: float = 1e-09,
    return_info: bool = True,
):
    """Solve the compression-ratio subproblem for given common allocations and private rates."""
    base = params or SystemParams()
    if abs(float(rho_min) - float(base.rho_min)) > 0:
        base = replace(base, rho_min=float(rho_min))
    p = base
    if cmin is not None or Pmax is not None:
        p = replace(
            p,
            c_min=float(p.c_min if cmin is None else cmin),
            P_max=float(p.P_max if Pmax is None else Pmax),
        )
    a = np.asarray(a, dtype=float).reshape(-1)
    r_p = np.asarray(r_p, dtype=float).reshape(-1)
    K = int(a.size)
    if r_p.size != K:
        raise ValueError("a and r_p must have same length")
    R = a + r_p
    cmin_ = float(p.c_min)
    p0 = float(p.p0)
    Pmax_ = float(p.P_max)
    budget = Pmax_ - float(p_tx)
    D, C, A, B, rho_mid, f_mid = _seg_tables(p)
    D_k, seg_info = _alg1_enumerate_18(R, cmin_, p_tx, p)
    if D_k is None:
        rho_fb = np.clip(R / max(cmin_, 1e-12), float(p.rho_min), 1.0)
        res = {
            "rho": rho_fb,
            "D_k": None,
            "D_k_1based": None,
            "order": np.argsort(-R),
            "R": R,
            "obj": float(np.sum(R / rho_fb)),
            "obj_mbps": float(np.sum(R / rho_fb)) / 1000000.0,
            "rho_init": rho_fb.copy(),
            "seg_info": seg_info,
            "p_comp_w": float(p0 * np.sum(p.load(rho_fb))),
            "power_used_w": float(p_tx + p0 * np.sum(p.load(rho_fb))),
            "feasible": False,
            "c_min_ok": bool(np.all(R / rho_fb >= cmin_ - _CMIN_TOL_BPS)),
            "power_ok": False,
            "p_k_used_w": None,
            "p_k_budget_w": None,
            "relaxed_18b_users": seg_info.get("relaxed_18b_users", []),
            "relaxed_18b": bool(seg_info.get("relaxed_18b", False)),
            "p_tx": float(p_tx),
            "rho_min": float(p.rho_min),
            "cmin": cmin_,
            "Pmax": Pmax_,
        }
        return res if return_info else res["rho"]
    upper = C[D_k]
    lower = C[D_k + 1]
    rho = np.minimum(R / max(cmin_, 1e-12), upper)
    rho = np.clip(rho, lower, upper)
    rho_init = rho.copy()
    order = np.argsort(-R)
    p_k_used = np.full(K, np.nan)
    for k in order:
        k = int(k)
        d = int(D_k[k])
        f_cur = A[D_k] * rho + B[D_k]
        comp_others = p0 * float(np.sum(f_cur) - f_cur[k])
        P_k = budget - comp_others
        p_k_used[k] = P_k
        f_lo = A[d] * C[d + 1] + B[d]
        if p0 * f_lo <= P_k + tol:
            rho_k = float(C[d + 1])
        else:
            rho_k = float((P_k / p0 - B[d]) / A[d])
        rho_k = min(rho_k, float(R[k] / max(cmin_, 1e-12)))
        rho_k = float(np.clip(rho_k, C[d + 1], C[d]))
        rho[k] = rho_k
    f_rho = A[D_k] * rho + B[D_k]
    p_comp = p0 * float(np.sum(f_rho))
    power_used = float(p_tx) + p_comp
    obj = float(np.sum(R / rho))
    power_ok = bool(power_used <= Pmax_ + 1e-08)
    c_min_ok = bool(np.all(R / rho >= cmin_ - _CMIN_TOL_BPS))
    res = {
        "rho": rho,
        "rho_init": rho_init,
        "D_k": D_k,
        "D_k_1based": D_k + 1,
        "order": order,
        "R": R,
        "obj": obj,
        "obj_mbps": obj / 1000000.0,
        "seg_info": seg_info,
        "p_comp_w": p_comp,
        "p_tx": float(p_tx),
        "power_used_w": power_used,
        "p_k_budget_w": p_k_used,
        "feasible": bool(power_ok and c_min_ok and seg_info["selection_feasible"]),
        "relaxed_18b_users": seg_info["relaxed_18b_users"],
        "relaxed_18b": bool(seg_info["relaxed_18b"]),
        "power_ok": power_ok,
        "c_min_ok": c_min_ok,
        "rho_min": float(p.rho_min),
        "cmin": cmin_,
        "Pmax": Pmax_,
    }
    return res if return_info else res["rho"]


def alg1_hand_examples(verbose: bool = True):
    """Return small hand-checkable examples for the greedy rho algorithm."""
    p = SystemParams()
    out = {}
    for name, a_m, rp_m, ptx in [
        ("A_first_branch", [6000000.0, 0.0], [2000000.0, 4000000.0], 0.97),
        ("B_second_branch", [6000000.0, 0.0], [2000000.0, 4000000.0], 0.97875),
    ]:
        res = alg1_rho(np.array(a_m), np.array(rp_m), ptx, params=p)
        out[name] = res
        if verbose:
            print(
                f"[alg1 hand {name}] p_tx={ptx:.5f} rho={np.round(res['rho'], 4)} D={res['D_k_1based']} order={res['order']} obj={res['obj_mbps']:.3f} Mbps power={res['power_used_w']:.6f} feasible={res['feasible']}",
                flush=True,
            )
            print(
                f"    (23) init rho={np.round(res['rho_init'], 4)}; P_k budget={np.round(res['p_k_budget_w'], 5)}",
                flush=True,
            )
    a = np.array([6000000.0, 0.0])
    rp = np.array([2000000.0, 4000000.0])
    R = a + rp
    ptx = 0.97875
    budget = 1.0 - ptx
    A_ = np.array(p.A)
    B_ = np.array(p.B_seg)
    C_ = np.array(p.C)
    rho_rev = np.array([0.4, 1.0])
    P1 = budget - p.p0 * (A_[2] * rho_rev[0] + B_[2])
    rho_rev[1] = (
        C_[1] if p.p0 * (A_[0] * C_[1] + B_[0]) <= P1 else (P1 / p.p0 - B_[0]) / A_[0]
    )
    P0 = budget - p.p0 * (A_[0] * rho_rev[1] + B_[0])
    rho_rev[0] = (
        C_[3] if p.p0 * (A_[2] * C_[3] + B_[2]) <= P0 else (P0 / p.p0 - B_[2]) / A_[2]
    )
    out["B_reverse_order"] = {
        "rho": rho_rev,
        "obj_mbps": float(np.sum(R / rho_rev)) / 1000000.0,
    }
    if verbose:
        print(
            f"[alg1 hand B_reverse_order] rho={np.round(rho_rev, 4)} obj={out['B_reverse_order']['obj_mbps']:.3f} Mbps (< ascending-order baseline 36.706)",
            flush=True,
        )
    return out


def verify_alg1_against_grid(
    n_examples: int = 8, K: int = 2, seed: int = 0, verbose: bool = True
):
    """Cross-check the greedy rho update against a dense scalar grid."""
    rng = np.random.default_rng(seed)
    p = SystemParams()
    D, C, A, B, rho_mid, f_mid = _seg_tables(p)
    rows = []
    for i in range(n_examples):
        a = rng.uniform(0.0, 12.0, size=K) * 1000000.0
        rp = rng.uniform(0.5, 8.0, size=K) * 1000000.0
        ptx = float(rng.uniform(0.8, 0.98))
        res = alg1_rho(a, rp, ptx, params=p)
        R = a + rp
        ok = True
        msgs = []
        if not res["feasible"]:
            ok = False
            msgs.append("alg1 returned infeasible")
        rho = res["rho"]
        Dk = res["D_k"]
        rho_chk = res["rho_init"].copy()
        for k in res["order"]:
            ci = p.p0 * float(
                np.sum(A[Dk] * rho_chk + B[Dk]) - (A[Dk[k]] * rho_chk[k] + B[Dk[k]])
            )
            Pk = p.P_max - ptx - ci
            if p.p0 * (A[Dk[k]] * C[Dk[k] + 1] + B[Dk[k]]) <= Pk + 1e-09:
                rk = C[Dk[k] + 1]
            else:
                rk = (Pk / p.p0 - B[Dk[k]]) / A[Dk[k]]
            rk = min(rk, R[k] / p.c_min)
            rk = float(np.clip(rk, C[Dk[k] + 1], C[Dk[k]]))
            rho_chk[k] = rk
        if not np.allclose(rho_chk, rho, atol=1e-10, rtol=0):
            ok = False
            msgs.append("(24)(26) recheck mismatch")
        grids = [np.linspace(C[Dk[k] + 1], C[Dk[k]], 201) for k in range(K)]
        if K == 2:
            best = -np.inf
            for r0 in grids[0]:
                for r1 in grids[1]:
                    rr = np.array([r0, r1])
                    if p.p0 * np.sum(A[Dk] * rr + B[Dk]) <= p.P_max - ptx + 1e-12:
                        best = max(best, float(np.sum(R / rr)))
            if res["obj"] < best - 0.0001 * 1000000.0:
                ok = False
                msgs.append(
                    f"grid better {best / 1000000.0:.4f} > {res['obj_mbps']:.4f}"
                )
        seg_info = res["seg_info"]
        rows.append(
            {
                "example": i,
                "p_tx": ptx,
                "obj_mbps": res["obj_mbps"],
                "mid_obj_mbps": (seg_info["segment_mid_obj"] or 0.0) / 1000000.0,
                "D_k_1based": res["D_k_1based"].tolist(),
                "rho": rho.tolist(),
                "ok": bool(ok),
                "msgs": msgs,
                "n_feasible_combos": seg_info["n_feasible_combos"],
            }
        )
        if verbose:
            print(
                f"[alg1 grid-check {i}] p_tx={ptx:.4f} D={res['D_k_1based']} rho={np.round(rho, 3)} obj={res['obj_mbps']:8.3f} Mbps ok={ok} {msgs}",
                flush=True,
            )
    return rows


def alg1_selftest(verbose: bool = True):
    """Run built-in self-tests for the greedy rho algorithm."""
    hand = alg1_hand_examples(verbose=verbose)
    grid = verify_alg1_against_grid(n_examples=6, K=2, seed=20261219, verbose=verbose)
    rhoA_expect = np.array([0.25, (0.0145 / 0.005 - 4.6) / -6.0])
    objA_expect = (8000000.0 / rhoA_expect[0] + 4000000.0 / rhoA_expect[1]) / 1000000.0
    checks = {
        "A_rho_matches": bool(
            np.allclose(hand["A_first_branch"]["rho"], rhoA_expect, atol=1e-09)
        ),
        "A_obj_matches": bool(
            abs(hand["A_first_branch"]["obj_mbps"] - objA_expect) < 1e-09
        ),
        "B_rho_matches": bool(
            np.allclose(hand["B_second_branch"]["rho"], [0.25, 0.85], atol=1e-12)
        ),
        "B_obj_matches": bool(
            abs(
                hand["B_second_branch"]["obj_mbps"]
                - (8000000.0 / 0.25 + 4000000.0 / 0.85) / 1000000.0
            )
            < 1e-09
        ),
        "B_order_better": bool(
            hand["B_second_branch"]["obj_mbps"] > hand["B_reverse_order"]["obj_mbps"]
        ),
        "grid_all_ok": bool(all((r["ok"] for r in grid))),
    }
    out = {
        "hand": {},
        "grid": grid,
        "checks": checks,
        "all_ok": bool(all(checks.values())),
    }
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


def alg3_solve(
    h,
    rho0,
    gamma0=None,
    *,
    params: SystemParams | None = None,
    W0=None,
    rho_c_init: float = 0.5,
    E: int = 4,
    tol: float = 0.0001,
    sca_kwargs: dict | None = None,
    problem=None,
    verbose: bool = False,
):
    """Alternate greedy rho updates with the SCA beamforming and rate solver."""
    t_start = time.time()
    p = params or SystemParams()
    h = np.asarray(h, dtype=complex)
    rho0 = np.asarray(rho0, dtype=float).reshape(-1)
    K, M = h.shape
    if rho0.size != K:
        raise ValueError("rho0 length != K")
    if gamma0 is None:
        gamma0 = np.sum(np.abs(h) ** 2, axis=1)
    gamma0 = np.asarray(gamma0, dtype=float).reshape(-1)
    kw = dict(
        max_iter=30,
        tol=0.0001,
        patience=2,
        margin_bps=1000.0,
        cmin_margin_bps=200.0,
        solver_tol=1e-06,
        solver="CLARABEL",
    )
    if sca_kwargs:
        kw.update(sca_kwargs)
    if problem is None:
        problem = sca_solver.RSMASCAProblem(K, M, p.B_hz, 1.0)
    if W0 is None:
        mr0 = beamforming.mrt_realized(
            gamma0, h, rho0, rho_c=float(rho_c_init), params=p
        )
        W = np.asarray(mr0["W"], dtype=complex).copy()
        mrt_info = {
            "rho_c": float(rho_c_init),
            "mrt_target": int(mr0.get("mrt_target", -1)),
            "sum_c_mbps": float(mr0["sum_c_mbps"]),
        }
    else:
        W = np.asarray(W0, dtype=complex).copy()
        mrt_info = None
    W_init = W.copy()
    ev = sca_solver.evaluate_rsma(h, W, rho0, p)
    a = np.asarray(ev["a"], dtype=float).copy()
    r_p = np.asarray(ev["r_p"], dtype=float).copy()
    ev0 = dict(ev)

    def _row(round_i, stage, evd, rho, extra=None):
        row = {
            "round": int(round_i),
            "stage": stage,
            "sum_c_mbps": float(evd["sum_c_mbps"]),
            "feasible": bool(evd["feasible"]),
            "a_feasible": bool(evd.get("a_feasible", True)),
            "c_min_ok": bool(evd["c_min_ok"]),
            "power_ok": bool(evd.get("power_ok", True)),
            "power_used_w": float(evd.get("power_used", np.nan)),
            "tx_power_w": float(evd.get("tx_power", np.nan)),
            "p_comp_w": float(evd.get("P_comp", np.nan)),
            "p_c_frac": float(
                evd.get("p_c", 0.0) / max(evd.get("tx_power", 1e-30), 1e-30)
            ),
            "r_0c_mbps": float(evd.get("r_0c", 0.0)) / 1000000.0,
            "a_slack_mbps": float(evd.get("a_slack", 0.0)) / 1000000.0,
            "rho": np.asarray(rho, dtype=float).copy(),
            "a": np.asarray(evd["a"], dtype=float).copy(),
            "r_p": np.asarray(evd["r_p"], dtype=float).copy(),
            "c": np.asarray(evd["c"], dtype=float).copy(),
        }
        if extra:
            row.update(extra)
        return row

    history = [_row(0, "init", ev0, rho0)]
    best = {
        "ev": dict(ev0),
        "W": W.copy(),
        "rho": rho0.copy(),
        "round": 0,
        "stage": "init",
    }
    converged = False
    prev_exact = float(ev0["sum_c_mbps"])
    total_sca_iters = 0
    total_sca_time = 0.0
    rho = rho0.copy()
    stop_reason = "max_rounds"
    # Each outer round updates rho greedily, then re-optimizes beamformers by SCA.
    for j in range(1, int(E) + 1):
        t_r0 = time.time()
        p_tx = float(np.sum(np.abs(W) ** 2))
        alg1 = alg1_rho(a, r_p, p_tx, params=p)
        rho = np.asarray(alg1["rho"], dtype=float).copy()
        t_alg1 = time.time() - t_r0
        ev_rho = sca_solver.evaluate_rsma(h, W, rho, p)
        row1 = _row(
            j,
            "after_alg1",
            ev_rho,
            rho,
            extra={
                "alg1_obj_mbps": float(alg1["obj_mbps"]),
                "alg1_feasible": bool(alg1["feasible"]),
                "alg1_D_k_1based": (
                    None if alg1["D_k"] is None else (alg1["D_k"] + 1).tolist()
                ),
                "alg1_order": alg1["order"].tolist(),
                "alg1_rho_init": alg1["rho_init"].copy(),
                "alg1_p_comp_w": float(alg1["p_comp_w"]),
                "alg1_feasible_combos": int(alg1["seg_info"]["n_feasible_combos"]),
                "alg1_relaxed_18b_users": list(alg1.get("relaxed_18b_users", [])),
                "alg1_time_s": float(t_alg1),
                "sca_n_iter": 0,
                "sca_converged": False,
                "sca_time_s": 0.0,
                "sca_init_mbps": float(ev_rho["sum_c_mbps"]),
            },
        )
        history.append(row1)
        if ev_rho["feasible"] and (
            not best["ev"]["feasible"]
            or ev_rho["sum_c_mbps"] > best["ev"]["sum_c_mbps"]
        ):
            best = {
                "ev": dict(ev_rho),
                "W": W.copy(),
                "rho": rho.copy(),
                "round": j,
                "stage": "after_alg1",
            }
        t_s0 = time.time()
        sca = sca_solver.sca_solve(h, rho, params=p, W0=W, problem=problem, **kw)
        sca_time = time.time() - t_s0
        total_sca_iters += int(sca.get("n_iter", 0))
        total_sca_time += float(sca.get("solve_wall_s", sca_time))
        W_new = np.asarray(sca["W_sca"], dtype=complex).copy()
        ev_new = sca_solver.evaluate_rsma(h, W_new, rho, p)
        row2 = _row(
            j,
            "after_alg2",
            ev_new,
            rho,
            extra={
                "alg1_obj_mbps": float(alg1["obj_mbps"]),
                "alg1_feasible": bool(alg1["feasible"]),
                "alg1_D_k_1based": (
                    None if alg1["D_k"] is None else (alg1["D_k"] + 1).tolist()
                ),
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
            },
        )
        history.append(row2)
        if verbose:
            print(
                f"[alg3] round {j}: rho={np.round(rho, 3)} D={row2['alg1_D_k_1based']} alg1_obj={row2['alg1_obj_mbps']:.2f} after_alg1={row1['sum_c_mbps']:.2f} after_sca={row2['sum_c_mbps']:.2f} Mbps feas={row2['feasible']} sca_it={row2['sca_n_iter']} conv={row2['sca_converged']} t={time.time() - t_r0:.2f}s",
                flush=True,
            )
        if not sca.get("feasible", False):
            stop_reason = "sca_infeasible"
            if verbose:
                print(
                    f"[alg3] round {j}: SCA returned infeasible; keep previous W and stop",
                    flush=True,
                )
            break
        W = W_new
        ev = ev_new
        a = np.asarray(ev["a"], dtype=float).copy()
        r_p = np.asarray(ev["r_p"], dtype=float).copy()
        if ev["feasible"] and (
            not best["ev"]["feasible"] or ev["sum_c_mbps"] > best["ev"]["sum_c_mbps"]
        ):
            best = {
                "ev": dict(ev),
                "W": W.copy(),
                "rho": rho.copy(),
                "round": j,
                "stage": "after_alg2",
            }
        rel = abs(ev["sum_c_mbps"] - prev_exact) / max(abs(prev_exact), 1e-15)
        prev_exact = float(ev["sum_c_mbps"])
        # Stop once the exact sum rate stabilizes between outer rounds.
        if rel < float(tol):
            converged = True
            stop_reason = "tol"
            break
    bW = best["W"]
    brho = best["rho"]
    final_ev = sca_solver.evaluate_rsma(h, bW, brho, p)
    out = dict(final_ev)
    out.update(
        {
            "method": "rsma_alg3",
            "sum_c_bps": float(final_ev["sum_c"]),
            "sum_c_mbps": float(final_ev["sum_c_mbps"]),
            "W": bW,
            "W_best": bW,
            "rho_best": brho,
            "W_init": W_init,
            "rho0": rho0.copy(),
            "a_best": np.asarray(final_ev["a"], dtype=float).copy(),
            "n_rounds": int(sum((1 for r in history if r["stage"] == "after_alg2"))),
            "n_alg1": int(sum((1 for r in history if r["stage"] == "after_alg1"))),
            "converged": bool(converged),
            "stop_reason": stop_reason,
            "tol": float(tol),
            "E": int(E),
            "best_round": int(best["round"]),
            "best_stage": best["stage"],
            "total_sca_iters": int(total_sca_iters),
            "total_sca_time_s": float(total_sca_time),
            "time_s": float(time.time() - t_start),
            "history": history,
            "mrt_init": mrt_info if W0 is None else None,
            "problem_is_dcp": bool(problem.is_dcp),
            "problem_is_dpp": bool(problem.is_dpp),
            "sca_kwargs": {
                k: v if not isinstance(v, np.generic) else v.item()
                for (k, v) in kw.items()
            },
        }
    )
    return out
