# -*- coding: utf-8 -*-
"""Quick κ=0 raw action-space probe for the ordinary static RSMA task.

Not part of training; used only to sanity-check what the MRT/RZF subspace
can attain without SCA (so we can judge DRL_raw against E1 honestly).
Run from drl/:  ..\\envs\\rsma_sem\\python.exe scripts\\train_ordinary_static_probe.py
"""
from __future__ import annotations

import os
import sys

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

import numpy as np  # noqa: E402

from hdrl.common import CellSpec, build_params, eval_channel, evaluate  # noqa: E402
from hdrl.env import HybridRSMAEnv, lower_transform, upper_transform  # noqa: E402

SPEC = CellSpec(K=8, M=4, eta=0.6, kappa=0.0, s_bar=5e7, rho_c=0.25)
SEEDS = list(range(3000, 3008))


def make_raw(p_c, rho_v, mix_v, beta_v=None, alpha_v=None):
    K = int(SPEC.K)
    lower = np.zeros(1 + 3 * K)
    lower[0] = (p_c - 0.20) / 0.25
    if beta_v is not None:
        lower[1 : 1 + K] = beta_v
    if alpha_v is not None:
        lower[1 + K : 1 + 2 * K] = alpha_v
    m = np.clip(mix_v, 1e-4, 1 - 1e-4)
    lower[1 + 2 * K : 1 + 3 * K] = np.log(m / (1 - m))
    rho_raw = np.full(K, (rho_v - 0.25) / 0.30)
    return rho_raw, lower


def eval_action(env, ctx, h, p, raw_rho, raw_lower):
    rho = upper_transform(raw_rho, float(p.rho_min))
    p_c, beta, alpha, mix, _ = lower_transform(raw_lower, int(SPEC.K), int(SPEC.M))
    W_env = None
    Pcomp = float(p.p0 * np.sum(p.load(rho)))
    Ptx = max(float(p.P_max) - Pcomp, 1e-9)
    from hdrl.common import build_W

    W = build_W(ctx["mrt"], ctx["rzf"], p_c, beta, alpha, mix, Ptx)
    ev = evaluate(h, W, rho, p, SPEC)
    # penalty as in HybridRSMAEnv (κ=0 branch needs rc0 := 0)
    reward = ev["sum_c_mbps"] / 1000.0
    if not ev["feasible"]:
        budget = float(ev["r_0c"])
        short_a = max(0.0, float(np.sum(np.maximum(ev["a"], 0.0))) - budget) / 1e6
        short_c = float(np.sum(np.maximum(p.c_min - ev["c"], 0.0))) / 1e6
        reward -= 0.5 + 0.02 * min(short_a + short_c, 50.0)
    return reward, ev


def main():
    p = build_params(SPEC)
    env = HybridRSMAEnv(SPEC)
    ctxs = []
    for sd in SEEDS:
        g0, h, _ = eval_channel(sd, SPEC)
        ctxs.append((env.ctx_from_channel(g0, h), h))

    def report(name, p_c, rho_v, mix_v, beta_v=None, alpha_v=None):
        raw_rho, raw_l = make_raw(p_c, rho_v, mix_v, beta_v, alpha_v)
        vals, feas, pcf = [], [], []
        for ctx, h in ctxs:
            _, ev = eval_action(env, ctx, h, p, raw_rho, raw_l)
            vals.append(ev["sum_c_mbps"])
            feas.append(ev["feasible"])
            pcf.append(float(ev["p_c"]) / max(float(ev["tx_power"]), 1e-30))
        print(
            f"{name:44s} sum_c mean={np.mean(vals):7.1f} min={np.min(vals):7.1f} "
            f"max={np.max(vals):7.1f} feas={np.mean(feas):.2f} pcf={np.mean(pcf):.3f}",
            flush=True,
        )

    for rv in (0.25, 0.30, 0.40, 0.55, 0.70, 1.0):
        for pcv in (0.5, 0.7, 0.85, 0.95):
            report(f"rho={rv:.2f} p_c={pcv:.2f} mix=0 beta=unif alpha=unif",
                   pcv, rv, 0.0)
    print("--- mix sweep at rho=0.25, p_c=0.95 ---", flush=True)
    for mv in (0.0, 0.25, 0.5, 0.75, 1.0):
        report(f"mix={mv:.2f}", 0.95, 0.25, mv)
    print("--- beta: one-hot on strongest/weakest user at rho=0.25,p_c=0.95 ---", flush=True)
    for which in ("strong", "weak"):
        vals_ev = []
        for ctx, h in ctxs:
            g = np.abs(h) ** 2
            gains = g.sum(axis=1) if False else np.linalg.norm(h, axis=1) ** 2
            k = int(np.argmax(gains) if which == "strong" else np.argmin(gains))
            b = np.zeros(SPEC.K)
            b[k] = 8.0
            raw_rho, raw_l = make_raw(0.95, 0.25, 0.0, beta_v=b)
            _, ev = eval_action(env, ctx, h, p, raw_rho, raw_l)
            vals_ev.append(ev["sum_c_mbps"])
            # feasibility diagnostics
        print(f"beta onehot {which}: sum_c mean={np.mean(vals_ev):.1f}", flush=True)
    print("--- feasibility diagnostics for uniform p_c=0.2 rho=0.25 mix=1 ---", flush=True)
    raw_rho, raw_l = make_raw(0.2, 0.25, 1.0)
    for ctx, h in ctxs:
        _, ev = eval_action(env, ctx, h, p, raw_rho, raw_l)
        print(
            f"  feas={ev['feasible']} a_feas={ev['a_feasible']} cmin_ok={ev['c_min_ok']} "
            f"power_ok={ev['power_ok']} sum_a_lo={ev.get('sum_a_lo', float('nan'))/1e6:.2f}M "
            f"r_0c={ev['r_0c']/1e6:.2f}M rho={np.round(ev['rho'],2)} c_min={ev['c_min']/1e6:.2f}M",
            flush=True,
        )


if __name__ == "__main__":
    main()
