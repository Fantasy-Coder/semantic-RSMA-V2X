# -*- coding: utf-8 -*-
"""evaluate.py —— DRL vs SCA 专家同 seed 同口径对比评估。

用法（在 drl/ 下）：
    ..\envs\rsma_sem\python.exe scripts\evaluate.py --cfg configs\drl_default.yaml
    ..\envs\rsma_sem\python.exe scripts\evaluate.py --cfg configs\drl_default.yaml --no-refine
产物：results/eval_<tag>.json、figures/eval_<tag>_scatter.png、figures/train_curve_<tag>.png

对比口径（全部同 seed 3000-3023、同信道、同 B 模型评估器 evaluate_rsma_b）：
    E1        多起点 Alg1↔SCA-B 专家（v2求解器，12 起点）
    E2        12 起始 W 原始评估最优（与 DRL 原始策略同子空间的公平对照）
    DRL_raw   分层策略确定性前向（无 SCA）
    DRL+SCA   DRL (ρ,W) 单起点 → 同款 Alg1↔SCA-B lineage 精修
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

import numpy as np  # noqa: E402
import yaml  # noqa: E402
import torch  # noqa: E402

from hdrl.common import CellSpec, eval_channel, build_params, evaluate  # noqa: E402
from hdrl.env import HybridRSMAEnv, lower_transform  # noqa: E402
from hdrl.agents import build_policy  # noqa: E402
from hdrl.ppo import batch_act  # noqa: E402
from hdrl.expert import expert_cache, expert_cache_single, drl_refine  # noqa: E402


def parse_seeds(s: str):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def _mean_ci(vals, n_boot=2000, seed=42):
    v = np.asarray([x for x in vals if x is not None], dtype=float)
    if v.size == 0:
        return None, None, None, 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    m = v[idx].mean(axis=1)
    return (
        float(v.mean()),
        float(np.percentile(m, 2.5)),
        float(np.percentile(m, 97.5)),
        int(v.size),
    )


def _fmt(v, spec=".1f"):
    return "None" if v is None else format(v, spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=os.path.join(_DRL, "configs", "drl_default.yaml"))
    ap.add_argument("--ckpt", default=None, help="默认 runs/<tag>/ckpt_best.pt")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--force-cache", action="store_true")
    ap.add_argument(
        "--n-starts",
        type=int,
        default=1,
        help=">1 时从策略采样 K 个起点各跑 lineage 取最优"
        "（best-of-K 学习型多起点，对照 E1 的 12 固定起点）",
    )
    ap.add_argument("--out-suffix", default="", help="输出文件名后缀（如 _n3）")
    args = ap.parse_args()

    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    spec = CellSpec(**cfg["cell"])
    tag = cfg.get("tag") or spec.tag
    seeds = parse_seeds(
        args.seeds or f"{cfg['eval']['seed_start']}-{cfg['eval']['seed_end'] - 1}"
    )
    ckpt_path = args.ckpt or os.path.join(_DRL, "runs", tag, "ckpt_best.pt")
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(_DRL, "runs", tag, "ckpt_latest.pt")
    assert os.path.exists(ckpt_path), f"checkpoint 不存在: {ckpt_path}"

    tcfg = cfg["train"]
    env = HybridRSMAEnv(
        spec,
        reward_cfg=cfg.get("reward"),
        obs_mode=str(tcfg.get("obs_mode", "v1")),
        beam_residual_scale=float(tcfg.get("beam_residual_scale", 0.0)),
    )
    model = build_policy(env.state_dim, spec.K, cfg["ppo"], lower_dim=env.lower_dim)
    ck = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ck["model"])
    model.eval()
    it_train = int(ck.get("iter", -1))
    print(
        f"[eval] spec={spec.tag} ckpt={ckpt_path} (iter {it_train}) "
        f"seeds={seeds[0]}..{seeds[-1]}",
        flush=True,
    )

    # ---- 专家缓存（文件名含 seed 范围，防止 holdout 评估错拿主 seed 缓存） ----
    seed_tag = f"{seeds[0]}_{seeds[-1]}"
    cache_path = os.path.join(
        _DRL, "results", f"expert_cache_{spec.tag}_{seed_tag}.json"
    )
    experts = expert_cache(spec, seeds, cache_path, force=args.force_cache)
    E1 = {r["seed"]: r["E1"] for r in experts}
    E2 = {r["seed"]: r["E2"] for r in experts}
    single_path = os.path.join(
        _DRL, "results", f"expert_cache_single_{spec.tag}_{seed_tag}.json"
    )
    singles = expert_cache_single(spec, seeds, single_path)
    E1S = {r["seed"]: r["E1_single"] for r in singles}

    p = build_params(spec)
    rows = []
    t0 = time.time()
    for sd in seeds:
        g0, h, _ = eval_channel(int(sd), spec)
        ctx = env.ctx_from_channel(g0, h)
        # ---- 生成 DRL 候选起点 ----
        torch.manual_seed(10000 + int(sd))  # 随机起点可复现
        cands = []  # (sum_c, feas, rho, W)
        for j in range(max(1, int(args.n_starts))):
            rho, u_raw, _ = batch_act(model, env, [ctx], deterministic=(j == 0))
            p_c, beta, alpha, mix, residual = lower_transform(
                u_raw[0], spec.K, env.M, env.beam_residual_scale
            )
            _, info = env.step_ctx(ctx, rho[0], p_c, beta, alpha, mix, residual)
            cands.append(
                (info["sum_c_mbps"], info["feasible"], rho[0].copy(), info["W"])
            )
        ok = [c for c in cands if c[1]] or cands
        raw_val, raw_feas, rho_best, W_best = max(ok, key=lambda c: c[0])
        # ---- 精修：单起点 or best-of-K（每个候选各跑一条 lineage 取最优）----
        ref_val, ref_feas = None, None
        if not args.no_refine:
            if int(args.n_starts) <= 1:
                lineages = [drl_refine(h, rho_best, W_best, p, spec)]
            else:
                lineages = [drl_refine(h, c[2], c[3], p, spec) for c in cands]
            vals = [float(b["value"]) for b in lineages if b is not None]
            if vals:
                ref_val = max(vals)
                ref_feas = True
        # 重算所选解的 pcf / rho_mean（信息记录用）
        ev_sel = evaluate(h, W_best, rho_best, p, spec)
        rows.append(
            {
                "seed": int(sd),
                "E1": E1[int(sd)],
                "E1_single": E1S[int(sd)],
                "E2": E2[int(sd)],
                "DRL_raw": float(raw_val),
                "DRL_raw_feas": bool(raw_feas),
                "DRL_SCA": ref_val,
                "DRL_SCA_feas": ref_feas,
                "pcf": float(ev_sel["p_c"]) / max(float(ev_sel["tx_power"]), 1e-30),
                "rho_mean": float(np.mean(rho_best)),
                "n_starts": int(args.n_starts),
            }
        )
        print(
            f"[eval {len(rows)}/{len(seeds)}] seed={sd} E1={_fmt(E1[int(sd)])} "
            f"E1s={_fmt(E1S[int(sd)])} E2={_fmt(E2[int(sd)])} "
            f"raw={raw_val:.1f}({raw_feas}) "
            f"ref={_fmt(ref_val)}",
            flush=True,
        )

    # ---- 统计 ----
    def _series(key):
        if key == "DRL_raw":
            # 与 E1/E2 口径对齐：只对可行 episode 求均值（审查修复；
            # 不可行 episode 的 sum_c 无可比性，feas_rate 单列）
            return [r[key] for r in rows if r["DRL_raw_feas"]]
        return [r[key] for r in rows]

    def _paired_ratio(a, b):
        out = []
        for r in rows:
            if r[a] is not None and r[b] is not None:
                out.append(r[a] / r[b])
        return out

    stats = {}
    for key in ("E1", "E1_single", "E2", "DRL_raw", "DRL_SCA"):
        m, lo, hi, n = _mean_ci(_series(key))
        stats[key] = {"mean": m, "ci": [lo, hi], "n": n}
    ratios = {
        "DRL_raw_over_E2": _mean_ci(_paired_ratio("DRL_raw", "E2")),
        "DRL_raw_over_E1": _mean_ci(_paired_ratio("DRL_raw", "E1")),
        "DRL_SCA_over_E1": _mean_ci(_paired_ratio("DRL_SCA", "E1")),
        "DRL_SCA_over_E1_single": _mean_ci(_paired_ratio("DRL_SCA", "E1_single")),
        "E1_single_over_E1": _mean_ci(_paired_ratio("E1_single", "E1")),
        "DRL_SCA_over_E2": _mean_ci(_paired_ratio("DRL_SCA", "E2")),
    }
    feas_rate = {
        "DRL_raw": sum(r["DRL_raw_feas"] for r in rows) / len(rows),
        "DRL_SCA": (sum(1 for r in rows if r["DRL_SCA"] is not None) / len(rows)),
        "E1": sum(1 for r in rows if r["E1"] is not None) / len(rows),
        "E1_single": sum(1 for r in rows if r["E1_single"] is not None) / len(rows),
        "E2": sum(1 for r in rows if r["E2"] is not None) / len(rows),
    }
    r_ref = ratios["DRL_SCA_over_E1"][0]
    verdict = (
        "PASS：DRL+SCA 达到专家 E1 的 95% 门槛"
        if (r_ref is not None and r_ref >= 0.95)
        else "FAIL：未达专家 95% 门槛（如实报告，见 README 止损条款）"
    )

    report = {
        "spec": spec.tag,
        "ckpt": ckpt_path,
        "iter": it_train,
        "n_seeds": len(rows),
        "elapsed_s": round(time.time() - t0, 1),
        "stats": stats,
        "ratios": ratios,
        "feas_rate": feas_rate,
        "verdict": verdict,
        "rows": rows,
    }
    os.makedirs(os.path.join(_DRL, "results"), exist_ok=True)
    out_json = os.path.join(_DRL, "results", f"eval_{tag}{args.out_suffix}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)

    print("\n===== 评估汇总 =====")
    for key in ("E1", "E1_single", "E2", "DRL_raw", "DRL_SCA"):
        s = stats[key]
        if s["mean"] is None:
            print(f"{key:9s} mean=None（无可行样本，不参与对比）")
            continue
        print(
            f"{key:9s} mean={s['mean']:.1f} Mbps  CI95=[{s['ci'][0]:.1f},"
            f"{s['ci'][1]:.1f}]  feas={feas_rate[key] * 100:.0f}%"
        )
    for key, v in ratios.items():
        if v[0] is not None:
            print(f"{key:18s} mean={v[0]:.4f} CI95=[{v[1]:.4f},{v[2]:.4f}]")
    print(f"可行率：{feas_rate}")
    print(f"结论：{verdict}")
    print(f"报告已写入 {out_json}")


if __name__ == "__main__":
    main()
