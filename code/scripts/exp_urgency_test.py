# -*- coding: utf-8 -*-
"""exp_urgency_test.py v2 —— 方案 C 建模方向的 24-seed 判生死实验（v2：非抢占单信道）。

模型修正（v1 的 bug：特征大小 >> 时隙容量导致零交付）：
- 每时隙只能传 1 个特征（非抢占），传输需 ceil(b_i / C_base) 个时隙；
- 正在传输的特征若中途过期（age > 300ms），传输作废、损失按 v_i 计；
- 调度决策点 = 当前传输完成、信道空闲时，从 pending 选下一个。

其余协议不变：时隙 1ms [F1]、到达周期 100ms [F2]、时效门限 300ms [F3]。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np


def gen_batch(rng, n, t_ms):
    """一批 n 条特征（周期到达 [F2]）。重要性幂律、大小均匀 100–1000 bits。"""
    feats = []
    for _ in range(n):
        r = rng.random()
        if r < 0.80:
            v = rng.uniform(0.1, 0.3)
        elif r < 0.95:
            v = rng.uniform(0.3, 0.7)
        else:
            v = rng.uniform(0.7, 1.0)
        b = rng.uniform(100, 1000)
        feats.append({"v": v, "b": b, "gen": t_ms})
    return feats


def urgency(v, age_ms, alpha, lam):
    """u = v * (1 + α(1 - e^{-λ·age}))；age > 300ms 返回 -1。"""
    if age_ms > 300:
        return -1.0
    return v * (1.0 + alpha * (1.0 - math.exp(-lam * age_ms)))


def run_strategy(feats_log, C_base, mode, alpha, lam, total_ms=10000, batch_period=100):
    """非抢占单信道调度仿真。返回交付/过期/时延指标。"""
    pending = []
    cur = None          # 正在传输的特征
    cur_remaining = 0   # 剩余 bits
    cur_start = 0       # 开始传输的时隙
    delivered_v = 0.0
    expired_v = 0.0
    n_sent = n_exp = 0
    latencies = []

    for t in range(total_ms):
        # 1. 到达
        if t % batch_period == 0 and t // batch_period < len(feats_log):
            pending.extend(feats_log[t // batch_period])
        # 2. 过期清扫
        alive = []
        for f in pending:
            if t - f["gen"] > 300:
                expired_v += f["v"]
                n_exp += 1
            else:
                alive.append(f)
        pending = alive
        # 正在传的特征过期 → 传输作废
        if cur and t - cur["gen"] > 300:
            expired_v += cur["v"]
            n_exp += 1
            cur = None
            cur_remaining = 0
        # 3. 信道空闲时选下一个
        if cur is None and pending:
            if mode == "U":
                best = max(pending, key=lambda f: urgency(f["v"], t - f["gen"], alpha, lam))
                u = urgency(best["v"], t - best["gen"], alpha, lam)
                if u <= 0:
                    best = None
            else:
                best = max(pending, key=lambda f: f["v"])
            if best is not None:
                cur = best
                cur_remaining = best["b"]
                cur_start = t
                pending.remove(best)
        # 4. 传输
        if cur:
            cur_remaining -= C_base
            if cur_remaining <= 0:
                delivered_v += cur["v"]
                n_sent += 1
                latencies.append(t - cur["gen"])
                cur = None

    return {
        "delivered_v": delivered_v, "expired_v": expired_v,
        "n_sent": n_sent, "n_expired": n_exp,
        "mean_lat": float(np.mean(latencies)) if latencies else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", default="1,3,5")
    ap.add_argument("--lambdas", default="0.005,0.01,0.02")
    ap.add_argument("--cbases", default="5,8,12")
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--out", default="results/exp_urgency_test")
    args = ap.parse_args()

    alphas = [float(x) for x in args.alphas.split(",")]
    lambdas = [float(x) for x in args.lambdas.split(",")]
    cbases = [float(x) for x in args.cbases.split(",")]
    n_seeds = args.seeds
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    results = []

    # 预生成所有 seed 的特征流（配对实验共享）
    feat_streams = {}
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        feat_streams[seed] = [gen_batch(rng, args.batch, i * 100) for i in range(100)]

    for C_base in cbases:
        # I 基线
        i_results = [run_strategy(feat_streams[s], C_base, "I", 0, 0) for s in range(n_seeds)]
        i_deliv = np.array([r["delivered_v"] for r in i_results])
        i_expir = np.array([r["expired_v"] for r in i_results])

        for alpha in alphas:
            for lam in lambdas:
                u_results = [run_strategy(feat_streams[s], C_base, "U", alpha, lam)
                             for s in range(n_seeds)]
                u_deliv = np.array([r["delivered_v"] for r in u_results])
                u_expir = np.array([r["expired_v"] for r in u_results])

                d_deliv = u_deliv - i_deliv
                rng_bs = np.random.default_rng(1)
                bs = np.array([rng_bs.choice(d_deliv, len(d_deliv), replace=True).mean()
                               for _ in range(5000)])
                ci_lo, ci_hi = np.percentile(bs, [2.5, 97.5])

                row = {
                    "C_base": C_base, "alpha": alpha, "lambda": lam,
                    "U_deliv": float(u_deliv.mean()), "I_deliv": float(i_deliv.mean()),
                    "d_deliv": float(d_deliv.mean()),
                    "d_deliv_ci": [float(ci_lo), float(ci_hi)],
                    "U_expir": float(u_expir.mean()), "I_expir": float(i_expir.mean()),
                    "d_expir": float((u_expir - i_expir).mean()),
                    "U_sent": int(np.mean([r["n_sent"] for r in u_results])),
                    "I_sent": int(np.mean([r["n_sent"] for r in i_results])),
                    "U_lat": float(np.mean([r["mean_lat"] for r in u_results])),
                    "I_lat": float(np.mean([r["mean_lat"] for r in i_results])),
                }
                results.append(row)
                sig = "★" if (ci_lo > 0 or ci_hi < 0) else " "
                print(f"C={C_base:.0f} α={alpha:.0f} λ={lam:.3f}: "
                      f"U={u_deliv.mean():.1f} I={i_deliv.mean():.1f} "
                      f"Δ={d_deliv.mean():+.2f} [{ci_lo:+.2f},{ci_hi:+.2f}]{sig} "
                      f"expU={u_expir.mean():.1f} expI={i_expir.mean():.1f} "
                      f"sent U/I={row['U_sent']}/{row['I_sent']}", flush=True)

    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"config": {"alphas": alphas, "lambdas": lambdas, "cbases": cbases,
                              "n_seeds": n_seeds, "batch": args.batch,
                              "note": "U vs I 配对实验（非抢占单信道）；24 seeds"},
                   "results": results}, f, ensure_ascii=False, indent=2)
    print(f"\nDONE {time.time()-t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
