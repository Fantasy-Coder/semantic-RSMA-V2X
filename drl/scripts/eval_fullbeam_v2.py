# -*- coding: utf-8 -*-
"""eval_fullbeam_v2.py —— 结构化 ZF 活跃集族 / 学习选择器的独立 held-out 真值评估。

每个 seed 直接 evaluate(h_raw, W, rho, p, spec)（kappa=0 同一评估器），不调用 SCA。
可选同时评估闭式候选枚举 oracle（nparams=0，同一结构化族的上界）。
产物仅写 results/ordinary_fullbeam_v2*。
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import argparse
import json
import sys
import time

import numpy as np

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

SPEC_KW = dict(K=8, M=4, eta=0.6, kappa=0.0, s_bar=5.0e7, rho_c=0.25)


def parse_seeds(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def _refs():
    e1 = {}
    c = json.load(open(os.path.join(_DRL, "results", "ordinary_capacity.json"), encoding="utf-8"))
    for r in c.get("records", c.get("per_seed", [])):
        e1[int(r["seed"])] = r
    th = {}
    tp = os.path.join(_DRL, "results", "ordinary_fullbeam_teacher_2start.json")
    if os.path.exists(tp):
        for r in json.load(open(tp, encoding="utf-8")):
            th[int(r["seed"])] = r
    return e1, th


def evaluate_seeds(seeds, mode, ckpt=None, tag="zfsel_v1"):
    import torch

    from hdrl.common import CellSpec, build_params, eval_channel, evaluate
    from hdrl.fullbeam_policy_ordinary import canonicalize_h
    from hdrl.fullbeam_policy_v2 import (
        SubsetSelectorMLP, zf_oracle_np, selector_policy_np,
    )

    spec = CellSpec(**SPEC_KW)
    p = build_params(spec)
    e1, th = _refs()
    model = None
    ck = None
    if mode == "selector":
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model = SubsetSelectorMLP(spec, n_cand=70, hidden=tuple(ck.get("sel_hidden", [128, 128])))
        model.load_state_dict(ck["selector"])
        model.eval()
    rows = []
    t0 = time.time()
    for sd in seeds:
        g0, h_raw, _ = eval_channel(int(sd), spec)
        hc = canonicalize_h(h_raw)
        if mode == "oracle":
            rho, W, idx, pred, tab = zf_oracle_np(hc, g0, spec, p)
            logit = pred
        else:
            rho, W, idx, pred, logit = selector_policy_np(model, hc, g0, spec, p)
        ev = evaluate(h_raw, W, rho, p, spec)
        P = np.sum(np.abs(W) ** 2, axis=1)
        e = e1.get(int(sd), {})
        t = th.get(int(sd), {})
        rows.append({
            "seed": int(sd), "raw_mbps": float(ev["sum_c_mbps"]), "feasible": bool(ev["feasible"]),
            "power_ok": bool(ev["power_ok"]), "a_feasible": bool(ev["a_feasible"]),
            "c_min_ok": bool(ev["c_min_ok"]), "cand_idx": int(idx), "cand_struct_score": float(pred),
            "selector_logit": float(logit), "pcf": float(P[0] / max(P.sum(), 1e-30)),
            "n_active_priv": int(np.sum(P[1:] > 0.02 * P.sum())), "rho_mean": float(rho.mean()),
            "a_slack_mbps": float(ev["a_slack"]) / 1e6,
            "r0c_mbps": float(ev["r_0c"]) / 1e6, "sum_a_lo_mbps": float(ev["sum_a_lo"]) / 1e6,
            "E1": e.get("E1"), "E2": e.get("E2"), "teacher_best": t.get("teacher_best"),
        })
    def mean(k, cond=lambda r: True):
        v = [r[k] for r in rows if cond(r) and r.get(k) is not None]
        return float(np.mean(v)) if v else None
    raw = np.array([r["raw_mbps"] for r in rows])
    feas = np.array([r["feasible"] for r in rows])
    e1v = np.array([r["E1"] for r in rows if r.get("E1")])
    paired_e1 = np.array([r["raw_mbps"] / r["E1"] for r in rows if r.get("E1")])
    paired_th = np.array([r["raw_mbps"] / r["teacher_best"] for r in rows if r.get("teacher_best")])
    summary = {
        "tag": tag, "mode": mode, "ckpt": ckpt, "seeds": [int(seeds[0]), int(seeds[-1])], "n": len(rows),
        "raw_mean_mbps": float(raw.mean()), "raw_std_mbps": float(raw.std(ddof=1)) if len(raw) > 1 else 0.0,
        "raw_median_mbps": float(np.median(raw)),
        "feasible_rate": float(feas.mean()), "n_feasible": int(feas.sum()),
        "power_ok_rate": float(np.mean([r["power_ok"] for r in rows])),
        "a_feasible_rate": float(np.mean([r["a_feasible"] for r in rows])),
        "c_min_ok_rate": float(np.mean([r["c_min_ok"] for r in rows])),
        "E1_mean_mbps": float(e1v.mean()) if len(e1v) else None,
        "ratio_to_E1_mean_of_paired": float(paired_e1.mean()) if len(paired_e1) else None,
        "raw_over_E1_ratio_of_means": (float(raw.mean() / e1v.mean()) if len(e1v) else None),
        "teacher_mean_mbps": mean("teacher_best"),
        "ratio_to_teacher_mean_of_paired": float(paired_th.mean()) if len(paired_th) else None,
        "pcf_mean": float(np.mean([r["pcf"] for r in rows])),
        "n_active_priv_mean": float(np.mean([r["n_active_priv"] for r in rows])),
        "rho_mean": float(np.mean([r["rho_mean"] for r in rows])),
        "a_slack_mbps_mean": float(np.mean([r["a_slack_mbps"] for r in rows])),
        "elapsed_s": round(time.time() - t0, 1),
    }
    return {"summary": summary, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(_DRL, "runs", "ordinary_fullbeam_v2_zfsel_v1", "ckpt_best.pt"))
    ap.add_argument("--tag", default="zfsel_v1")
    ap.add_argument("--seeds", default="3000-3023")
    ap.add_argument("--out-dir", default=os.path.join(_DRL, "results"))
    ap.add_argument("--oracle-only", action="store_true")
    ap.add_argument("--with-oracle", action="store_true", default=True)
    ap.add_argument("--no-oracle", dest="with_oracle", action="store_false")
    args = ap.parse_args()
    seeds = parse_seeds(args.seeds)
    os.makedirs(args.out_dir, exist_ok=True)
    out = {}
    if not args.oracle_only:
        rep = evaluate_seeds(seeds, "selector", args.ckpt, "v2_zfsel_" + args.tag)
        s = rep["summary"]
        print(f"[selector {args.tag}] n={s['n']} raw={s['raw_mean_mbps']:.1f} feas={s['feasible_rate']:.3f} "
              f"E1={s['E1_mean_mbps']:.1f} ratio_E1={s['ratio_to_E1_mean_of_paired']:.4f} "
              f"teacher={s['teacher_mean_mbps']:.1f} ratio_teacher={s['ratio_to_teacher_mean_of_paired']:.4f} "
              f"pcf={s['pcf_mean']:.3f} nact={s['n_active_priv_mean']:.2f} rho={s['rho_mean']:.4f}", flush=True)
        pth = os.path.join(args.out_dir, f"ordinary_fullbeam_v2_static_{args.tag}.json")
        json.dump(rep, open(pth, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        out["selector"] = {"report": pth, "summary": s}
    if args.with_oracle or args.oracle_only:
        rep = evaluate_seeds(seeds, "oracle", None, "v2_zf_oracle")
        s = rep["summary"]
        print(f"[oracle zf] n={s['n']} raw={s['raw_mean_mbps']:.1f} feas={s['feasible_rate']:.3f} "
              f"E1={s['E1_mean_mbps']:.1f} ratio_E1={s['ratio_to_E1_mean_of_paired']:.4f} "
              f"teacher={s['teacher_mean_mbps']:.1f} ratio_teacher={s['ratio_to_teacher_mean_of_paired']:.4f} "
              f"pcf={s['pcf_mean']:.3f} nact={s['n_active_priv_mean']:.2f} rho={s['rho_mean']:.4f}", flush=True)
        pth = os.path.join(args.out_dir, "ordinary_fullbeam_v2_static_zforacle.json")
        json.dump(rep, open(pth, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        out["oracle"] = {"report": pth, "summary": s}
    spth = os.path.join(args.out_dir, f"ordinary_fullbeam_v2_eval_{args.tag}.json")
    json.dump(out, open(spth, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[eval] -> {spth}", flush=True)


if __name__ == "__main__":
    main()
