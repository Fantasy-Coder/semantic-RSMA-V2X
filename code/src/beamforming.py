"""Beamforming utilities: full-channel generation, exact rate evaluation, MRT/RZF starts, and W optimization."""

from __future__ import annotations
import time
import numpy as np
from .model import SystemParams

_TORCH = None


def _torch():
    """Import torch lazily for gradient-based optimization."""
    global _TORCH
    if _TORCH is None:
        import torch

        _TORCH = torch
        torch.set_num_threads(1)
    return _TORCH


def make_channel(gamma0, rng=None, seed=0, M: int = 4, normalize: bool = True):
    """Generate the full complex channel matrix with M antennas per user."""
    g = np.asarray(gamma0, dtype=float).reshape(-1)
    if rng is None:
        rng = np.random.default_rng(seed)
    u = (
        rng.standard_normal((g.size, M)) + 1j * rng.standard_normal((g.size, M))
    ) / np.sqrt(2.0)
    if normalize:
        norm = np.linalg.norm(u, axis=1, keepdims=True)
        direction = u / np.maximum(norm, 1e-30)
        return np.sqrt(np.maximum(g, 0.0))[:, None] * direction
    return np.sqrt(np.maximum(g, 0.0) / M)[:, None] * u


def _rates_from_W(h, W, params):
    """Compute exact common and private rates from h and W."""
    h = np.asarray(h, dtype=complex)
    W = np.asarray(W, dtype=complex)
    A = h.conj() @ W.T
    S = np.abs(A) ** 2
    B = params.B_hz
    # Common stream is decoded first; private streams are decoded after cancellation.
    r_c = B * np.log2(1.0 + S[:, 0] / (S[:, 1:].sum(axis=1) + 1.0))
    diag = np.diag(S[:, 1:]).copy()
    int_p = S[:, 1:].sum(axis=1) - diag
    r_p = B * np.log2(1.0 + diag / (int_p + 1.0))
    return (r_c, r_p)


def evaluate_W(gamma0, h, W, rho, params: SystemParams | None = None) -> dict:
    """Evaluate a beamforming matrix exactly and report rate, feasibility, and power."""
    p = params or SystemParams()
    gamma0 = np.asarray(gamma0, dtype=float).reshape(-1)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    h = np.asarray(h, dtype=complex)
    W = np.asarray(W, dtype=complex)
    K = h.shape[0]
    if W.shape != (K + 1, h.shape[1]):
        raise ValueError(f"Expected W shape {(K + 1, h.shape[1])}, got {W.shape}")
    if rho.size != K or gamma0.size != K:
        raise ValueError("gamma0 and rho must have length K")
    r_c, r_p = _rates_from_W(h, W, p)
    r_0c = float(np.min(r_c))
    a_lo = np.maximum(0.0, p.c_min * rho - r_p)
    sum_alo = float(np.sum(a_lo))
    a = p.optimal_a(rho, r_p, r_0c)
    a_feasible = a is not None
    if not a_feasible:
        a = a_lo.copy()
    c = (a + r_p) / rho
    p_vec = np.sum(np.abs(W) ** 2, axis=1)
    tx_power = float(np.sum(p_vec))
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    power_used = tx_power + P_comp
    power_ok = bool(power_used <= p.P_max + 1e-09)
    c_min_ok = bool(np.all(c >= p.c_min - 1e-06))
    slack = r_0c - sum_alo
    feasible = bool(a_feasible and c_min_ok and power_ok)
    out = {
        "sum_c": float(np.sum(c)),
        "sum_c_mbps": float(np.sum(c)) / 1000000.0,
        "W": W,
        "p": p_vec,
        "p_c": float(p_vec[0]),
        "p_k": p_vec[1:].copy(),
        "rho": rho.copy(),
        "r_c": r_c,
        "r_p": r_p,
        "r_0c": r_0c,
        "a": a,
        "c": c,
        "a_lo": a_lo,
        "sum_a_lo": sum_alo,
        "a_slack": float(slack),
        "a_violation": float(max(0.0, -slack)),
        "a_feasible": bool(a_feasible),
        "c_min_ok": c_min_ok,
        "c_min": float(np.min(c)),
        "P_comp": P_comp,
        "P_tx_max": float(p.P_max - P_comp),
        "tx_power": tx_power,
        "power_used": power_used,
        "power_ok": power_ok,
        "feasible": feasible,
    }
    return out


def _is_better(cand: dict, best: dict | None) -> bool:
    """Order candidates by feasibility, sum rate, and constraint violation."""
    if best is None:
        return True
    if cand["feasible"] != best["feasible"]:
        return bool(cand["feasible"])
    if cand["feasible"]:
        return cand["sum_c"] > best["sum_c"]
    if abs(cand["a_violation"] - best["a_violation"]) > 1e-09:
        return cand["a_violation"] < best["a_violation"]
    return cand["sum_c"] > best["sum_c"]


def mrt_legacy(
    gamma0, rho, rho_c: float = 0.2, params: SystemParams | None = None
) -> dict:
    """Return the legacy scalar-gain MRT allocation with equal private powers."""
    p = params or SystemParams()
    g = np.asarray(gamma0, dtype=float).reshape(-1)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K = g.size
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    P_tx = max(p.P_max - P_comp, 1e-09)
    p_c = float(rho_c) * P_tx
    p_k = np.full(K, (P_tx - p_c) / K)
    r_c, r_p, r_0c = p.rsma_rates(g, p_c, p_k)
    a = p.optimal_a(rho, r_p, r_0c)
    feasible = a is not None
    if a is None:
        a_lo = np.maximum(0.0, p.c_min * rho - r_p)
        a = a_lo.copy()
        a_violation = max(0.0, float(np.sum(a_lo) - r_0c))
    else:
        a_violation = 0.0
    c = (a + r_p) / rho
    p_vec = np.concatenate([[p_c], p_k])
    return {
        "sum_c": float(np.sum(c)),
        "sum_c_mbps": float(np.sum(c)) / 1000000.0,
        "p": p_vec,
        "p_c": p_c,
        "p_k": p_k,
        "rho": rho.copy(),
        "r_c": r_c,
        "r_p": r_p,
        "r_0c": r_0c,
        "a": a,
        "c": c,
        "a_violation": a_violation,
        "a_feasible": bool(feasible),
        "c_min_ok": bool(np.all(c >= p.c_min - 1e-06)),
        "P_comp": P_comp,
        "tx_power": float(np.sum(p_vec)),
        "power_used": P_comp + float(np.sum(p_vec)),
        "power_ok": bool(P_comp + float(np.sum(p_vec)) <= p.P_max + 1e-09),
        "feasible": bool(feasible and np.all(c >= p.c_min - 1e-06)),
        "interference_exact": bool(getattr(p, "interference_exact", True)),
        "method": "mrt_legacy",
    }


def mrt_realized(
    gamma0, h, rho, rho_c: float = 0.2, params: SystemParams | None = None
) -> dict:
    """Return a realized-channel MRT beamformer with equal private powers."""
    p = params or SystemParams()
    g = np.asarray(gamma0, dtype=float).reshape(-1)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    h = np.asarray(h, dtype=complex)
    K = h.shape[0]
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    P_tx = max(p.P_max - P_comp, 1e-09)
    p_c = float(rho_c) * P_tx
    p_k = np.full(K, (P_tx - p_c) / K)
    hnorm = np.linalg.norm(h, axis=1, keepdims=True)
    Wpriv = np.sqrt(p_k)[:, None] * h / np.maximum(hnorm, 1e-30)
    best, target = (None, -1)
    for j in range(K):
        w0 = np.sqrt(p_c) * h[j] / max(float(np.linalg.norm(h[j])), 1e-30)
        W = np.vstack([w0[None, :], Wpriv])
        ev = evaluate_W(g, h, W, rho, p)
        if _is_better(ev, best):
            best, target = (ev, j)
    best = dict(best)
    best["mrt_target"] = int(target)
    best["method"] = "mrt_realized"
    return best


def _init_batch(gamma0, h, rho, params, rho_c, n_restarts, seed, W_init=None):
    """Construct a batch of initial beamforming matrices."""
    p = params
    K, M = h.shape
    P_comp = p.p0 * float(np.sum(p.load(rho)))
    P_tx = max(p.P_max - P_comp, 1e-09)
    inits = []
    if W_init is not None:
        inits.append(np.asarray(W_init, dtype=complex).copy())
    mrt = mrt_realized(gamma0, h, rho, rho_c=rho_c, params=p)
    inits.append(np.asarray(mrt["W"]).copy())
    rng = np.random.default_rng(int(seed) + 104729)
    lo = max(float(getattr(p, "rho_c_min", 0.02)), 0.01)
    hi = max(float(getattr(p, "rho_c_max", 0.6)), lo + 0.01)
    while len(inits) < n_restarts:
        W = (
            rng.standard_normal((K + 1, M)) + 1j * rng.standard_normal((K + 1, M))
        ) / np.sqrt(2.0)
        frac = float(10.0 ** rng.uniform(np.log10(lo), np.log10(hi)))
        scale = np.ones(K + 1)
        scale[0] = np.sqrt(frac / max(1.0 - frac, 1e-09) * K)
        W = W * scale[:, None]
        W = W * np.sqrt(P_tx / max(float(np.sum(np.abs(W) ** 2)), 1e-30))
        inits.append(W)
    return np.stack(inits[:n_restarts])


def _run_batch(
    h,
    rho_batch,
    W_init_batch,
    params,
    *,
    fixed_rho_c: bool = False,
    rho_c: float = 0.2,
    n_iter: int = 600,
    lr: float = 0.02,
    pen: float = 300.0,
    margin: float = 0.0002,
    verbose: bool = False,
):
    """Optimize a batch of candidates and return evaluations and beamformers."""
    torch = _torch()
    h = np.asarray(h, dtype=complex)
    rho_batch = np.asarray(rho_batch, dtype=float)
    W_init_batch = np.asarray(W_init_batch, dtype=complex)
    Bn, Kp1, M = W_init_batch.shape
    K = Kp1 - 1
    assert h.shape == (K, M) and rho_batch.shape == (Bn, K)
    rho_np = rho_batch
    P_comp = params.p0 * np.array([float(np.sum(params.load(r))) for r in rho_np])
    P_tx = np.maximum(params.P_max - P_comp, 1e-09)
    Bmhz = params.B_hz / 1000000.0
    cm = params.c_min / 1000000.0
    kb = np.argmax(1.0 / rho_np, axis=1)
    H = torch.tensor(h, dtype=torch.complex128)
    rho_t = torch.tensor(rho_np, dtype=torch.float64)
    P_tx_t = torch.tensor(P_tx, dtype=torch.float64)
    kb_t = torch.tensor(kb, dtype=torch.long)
    x0 = np.concatenate([W_init_batch.real, W_init_batch.imag], axis=2).astype(
        np.float64
    )
    x = torch.tensor(x0, dtype=torch.float64, requires_grad=True)

    def forward(xx):
        Wc = torch.complex(xx[:, :, :M], xx[:, :, M:])
        if fixed_rho_c:
            n0 = torch.sqrt(
                (Wc[:, 0, :].real ** 2 + Wc[:, 0, :].imag ** 2).sum(dim=1) + 1e-30
            )
            npriv = torch.sqrt(
                (Wc[:, 1:, :].real ** 2 + Wc[:, 1:, :].imag ** 2).sum(dim=(1, 2))
                + 1e-30
            )
            w0 = Wc[:, 0:1, :] * (torch.sqrt(rho_c * P_tx_t) / n0)[:, None, None]
            wp = (
                Wc[:, 1:, :]
                * (torch.sqrt((1.0 - rho_c) * P_tx_t) / npriv)[:, None, None]
            )
            Wc = torch.cat([w0, wp], dim=1)
        else:
            pw = (Wc.real**2 + Wc.imag**2).sum(dim=(1, 2))
            Wc = Wc * torch.sqrt(P_tx_t / (pw + 1e-30))[:, None, None]
        A = torch.einsum("km,bim->bki", H.conj(), Wc)
        S = A.real**2 + A.imag**2
        sig_c = S[:, :, 0]
        int_c = S[:, :, 1:].sum(dim=2)
        r_c = Bmhz * torch.log2(1.0 + sig_c / (int_c + 1.0))
        diag = torch.diagonal(S[:, :, 1:], dim1=1, dim2=2)
        int_p = S[:, :, 1:].sum(dim=2) - diag
        r_p = Bmhz * torch.log2(1.0 + diag / (int_p + 1.0))
        r0c = r_c.min(dim=1).values
        a_lo = torch.clamp(cm * rho_t - r_p, min=0.0)
        sum_alo = a_lo.sum(dim=1)
        extra = r0c - sum_alo
        rho_kb = rho_t.gather(1, kb_t[:, None]).squeeze(1)
        sum_c = ((a_lo + r_p) / rho_t).sum(dim=1) + extra / rho_kb
        viol = torch.clamp(sum_alo - (r0c - margin), min=0.0)
        return (sum_c, viol, r0c, r_p, r_c)

    opt = torch.optim.Adam([x], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=n_iter, eta_min=lr * 0.02
    )
    for _ in range(n_iter):
        opt.zero_grad()
        sum_c, viol, _, _, _ = forward(x)
        loss = (-sum_c + pen * viol).sum()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        _, _, _, _, _ = forward(x)
        xx = x.detach()
        Wc = torch.complex(xx[:, :, :M], xx[:, :, M:])
        if fixed_rho_c:
            n0 = torch.sqrt(
                (Wc[:, 0, :].real ** 2 + Wc[:, 0, :].imag ** 2).sum(dim=1) + 1e-30
            )
            npriv = torch.sqrt(
                (Wc[:, 1:, :].real ** 2 + Wc[:, 1:, :].imag ** 2).sum(dim=(1, 2))
                + 1e-30
            )
            w0 = Wc[:, 0:1, :] * (torch.sqrt(rho_c * P_tx_t) / n0)[:, None, None]
            wp = (
                Wc[:, 1:, :]
                * (torch.sqrt((1.0 - rho_c) * P_tx_t) / npriv)[:, None, None]
            )
            Wc = torch.cat([w0, wp], dim=1)
        else:
            pw = (Wc.real**2 + Wc.imag**2).sum(dim=(1, 2))
            Wc = Wc * torch.sqrt(P_tx_t / (pw + 1e-30))[:, None, None]
    Ws = Wc.numpy().astype(np.complex128)
    g_eval = np.sum(np.abs(h) ** 2, axis=1)
    evals = [evaluate_W(g_eval, h, Ws[i], rho_np[i], params) for i in range(Bn)]
    if verbose:
        for i, ev in enumerate(evals):
            print(
                f"    cand {i}: sum_c={ev['sum_c_mbps']:.4f} Mbps feasible={ev['feasible']} viol={ev['a_violation']:.4g} bps"
            )
    return (evals, Ws, P_tx)


def optimize(
    gamma0,
    rho,
    rho_c: float = 0.2,
    *,
    params: SystemParams | None = None,
    h=None,
    rng=None,
    seed: int = 0,
    n_restarts: int = 8,
    n_iter: int = 600,
    lr: float = 0.02,
    pen: float = 300.0,
    margin: float = 0.0002,
    fixed_rho_c: bool = False,
    W_init=None,
    repair: bool = True,
    verbose: bool = False,
) -> dict:
    """Optimize beamformers for a fixed rho vector."""
    t0 = time.time()
    p = params or SystemParams()
    g = np.asarray(gamma0, dtype=float).reshape(-1)
    rho = np.asarray(rho, dtype=float).reshape(-1)
    K = g.size
    if h is None:
        h = make_channel(g, rng=rng, seed=seed, M=int(getattr(p, "M", 4)))
    h = np.asarray(h, dtype=complex)
    if h.shape[0] != K:
        raise ValueError("h and gamma0 disagree on the number of users")
    inits = _init_batch(g, h, rho, p, rho_c, n_restarts, seed, W_init=W_init)
    rho_batch = np.tile(rho, (inits.shape[0], 1))
    evals, Ws, _ = _run_batch(
        h,
        rho_batch,
        inits,
        p,
        fixed_rho_c=fixed_rho_c,
        rho_c=rho_c,
        n_iter=n_iter,
        lr=lr,
        pen=pen,
        margin=margin,
        verbose=False,
    )
    best_idx = 0
    for i in range(1, len(evals)):
        if _is_better(evals[i], evals[best_idx]):
            best_idx = i
    used_repair = False
    if repair and (not evals[best_idx]["feasible"]):
        used_repair = True
        inits2 = np.stack([e["W"] for e in evals])
        rho_batch2 = np.tile(rho, (inits2.shape[0], 1))
        ev2, Ws2, _ = _run_batch(
            h,
            rho_batch2,
            inits2,
            p,
            fixed_rho_c=fixed_rho_c,
            rho_c=rho_c,
            n_iter=max(300, n_iter // 2),
            lr=max(lr * 0.3, 0.002),
            pen=max(pen * 20.0, 5000.0),
            margin=margin,
            verbose=False,
        )
        evals = evals + ev2
        Ws = np.concatenate([Ws, Ws2], axis=0)
        best_idx = 0
        for i in range(1, len(evals)):
            if _is_better(evals[i], evals[best_idx]):
                best_idx = i
    best = dict(evals[best_idx])
    best.update(
        {
            "method": "w_opt_fixed_rhoc" if fixed_rho_c else "w_opt",
            "rho_c_init": float(rho_c),
            "fixed_rho_c": bool(fixed_rho_c),
            "n_restarts": int(inits.shape[0]),
            "n_iter": int(n_iter),
            "seed": int(seed),
            "repair_used": bool(used_repair),
            "all_feasible": [bool(e["feasible"]) for e in evals],
            "all_sum_c": [float(e["sum_c"]) for e in evals],
            "time_s": float(time.time() - t0),
            "channel_model": "h_k=sqrt(gamma0_k)*u_k/||u_k||, u_k~CN(0,I_M)",
        }
    )
    if verbose:
        print(
            f"[optimize] sum_c={best['sum_c_mbps']:.4f} Mbps feasible={best['feasible']} rho_c_init={rho_c} fixed={fixed_rho_c} time={best['time_s']:.2f}s"
        )
    return best


def optimize_rho_coord(
    gamma0,
    rho_init=None,
    rho_c: float = 0.2,
    *,
    params: SystemParams | None = None,
    h=None,
    seed: int = 0,
    rng=None,
    grid=(1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25),
    n_pass: int = 1,
    n_restarts: int = 8,
    n_iter: int = 600,
    n_iter_coord: int = 250,
    lr: float = 0.02,
    lr_coord: float = 0.015,
    pen: float = 300.0,
    margin: float = 0.0002,
    fixed_rho_c: bool = False,
    init_result: dict | None = None,
    verbose: bool = True,
) -> dict:
    """Optimize rho coordinates with inner beamformer optimization."""
    t0 = time.time()
    p = params or SystemParams()
    g = np.asarray(gamma0, dtype=float).reshape(-1)
    K = g.size
    if h is None:
        h = make_channel(g, rng=rng, seed=seed, M=int(getattr(p, "M", 4)))
    h = np.asarray(h, dtype=complex)
    legacy = p.solve_coord(g, rho_c=rho_c)
    if rho_init is None:
        rho_init = legacy["rho"].copy() if legacy is not None else np.full(K, p.rho_min)
    rho_init = np.asarray(rho_init, dtype=float).copy()
    legacy_sum = None if legacy is None else float(legacy["sum_c"])
    if init_result is not None:
        best = dict(init_result)
    else:
        best = optimize(
            g,
            rho_init,
            rho_c=rho_c,
            params=p,
            h=h,
            seed=seed,
            n_restarts=n_restarts,
            n_iter=n_iter,
            lr=lr,
            pen=pen,
            margin=margin,
            fixed_rho_c=fixed_rho_c,
        )
    sum_c_at_rho_init = best["sum_c"]
    best_rho = rho_init.copy()
    history = [{"pass": 0, "k": -1, "rho_k": None, "sum_c": best["sum_c"]}]
    for pa in range(n_pass):
        improved_any = False
        for k in range(K):
            cand_vals = [float(r) for r in grid if abs(float(r) - best_rho[k]) > 1e-09]
            if not cand_vals:
                continue
            rows = np.tile(best_rho, (len(cand_vals), 1))
            for r, row in zip(cand_vals, rows):
                row[k] = r
            W_b = np.tile(best["W"], (len(cand_vals), 1, 1))
            ev_c, _, _ = _run_batch(
                h,
                rows,
                W_b,
                p,
                fixed_rho_c=fixed_rho_c,
                rho_c=rho_c,
                n_iter=n_iter_coord,
                lr=lr_coord,
                pen=pen,
                margin=margin,
                verbose=False,
            )
            cur_ev, _, _ = _run_batch(
                h,
                best_rho[None, :],
                best["W"][None, :, :],
                p,
                fixed_rho_c=fixed_rho_c,
                rho_c=rho_c,
                n_iter=n_iter_coord,
                lr=lr_coord,
                pen=pen,
                margin=margin,
                verbose=False,
            )
            if (
                _is_better(cur_ev[0], best)
                and cur_ev[0]["sum_c"] > best["sum_c"] + 1e-09
            ):
                best = dict(cur_ev[0])
                history.append(
                    {
                        "pass": pa + 1,
                        "k": int(k),
                        "rho_k": float(best_rho[k]),
                        "sum_c": best["sum_c"],
                        "note": "warm refresh",
                    }
                )
            bi = -1
            for i, ev in enumerate(ev_c):
                if _is_better(ev, best) and ev["sum_c"] > best["sum_c"] + 1e-09:
                    if bi < 0 or _is_better(ev, ev_c[bi]):
                        bi = i
            if bi >= 0:
                best = dict(ev_c[bi])
                best_rho = rows[bi].copy()
                improved_any = True
                history.append(
                    {
                        "pass": pa + 1,
                        "k": int(k),
                        "rho_k": float(best_rho[k]),
                        "sum_c": best["sum_c"],
                    }
                )
                if verbose:
                    print(
                        f"  [rho-coord] pass {pa + 1} k={k} -> rho_k={best_rho[k]:.2f} sum_c={best['sum_c'] / 1000000.0:.4f} Mbps",
                        flush=True,
                    )
        if not improved_any:
            break
    final = optimize(
        g,
        best_rho,
        rho_c=rho_c,
        params=p,
        h=h,
        seed=seed,
        n_restarts=n_restarts,
        n_iter=n_iter,
        lr=lr,
        pen=pen,
        margin=margin,
        fixed_rho_c=fixed_rho_c,
        W_init=best["W"],
    )
    final = dict(final)
    final.update(
        {
            "method": "w_opt_rho_coord",
            "rho_init": rho_init.copy(),
            "rho_final": best_rho.copy(),
            "sum_c_rho_init_wopt": float(sum_c_at_rho_init),
            "sum_c_rho_coord_warm": float(best["sum_c"]),
            "legacy_solve_coord_sum_c": legacy_sum,
            "coordinate_history": history,
            "n_pass": int(n_pass),
            "grid": tuple((float(x) for x in grid)),
            "n_rho_changed": int(
                np.sum(np.abs(np.asarray(best_rho) - np.asarray(rho_init)) > 1e-09)
            ),
            "time_s_total": float(time.time() - t0),
        }
    )
    if verbose:
        print(
            f"[optimize_rho_coord] sum_c={final['sum_c_mbps']:.4f} Mbps rho_init={np.round(rho_init, 2)} -> rho_final={np.round(best_rho, 2)} time={final['time_s_total']:.2f}s"
        )
    return final
