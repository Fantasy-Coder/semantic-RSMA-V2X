# -*- coding: utf-8 -*-
"""zhao_orig_fixed.py —— Zhao 2025 §IV 原设置下，**修复后实现**的标量 MRT 五线 +
同 h / 同 ρ / 同 P_tx 的 W-opt 公平对照 + 真-h MRT-realized（+ 可选标量扫描）。

与旧 `zhao_orig_repro.py`（第八批，旧编码口径）的区别（全部是修复后的新代码）：
  * `src/zhao_env.py::decode_action` 的 logit clip 已从 ±3 放宽到 ±8；
  * `src/zhao_rsmaplus.py::PSComRSMAPlusPolicy` 的 p_c 网格扩到 24 点
    （{0,.05,.10,.20,...,.95,.97,.98,.99,.995,.998,.999,1}，含 0/1 两个端点，
    端点通过 pin env.rho_c_min/max 精确表示）；
  * `zhao_baselines.py` 的 SDMA/NOMA/NonSem 走同一 `_encode_solver_action`，
    clip ±8 后 ρ=0.25/1.0 与 a 的 one-hot 都能精确表示（不再是 0.2856/0.9644）；
  * RSMA+ 不再需要"宽 pc 诊断"：24 点网格已覆盖 ~0.9–0.95 的最优 p_c。

本脚本做四件事（结果全部落盘 `code/results/zhao_orig_fixed/`）：
  A. 标量 MRT 五线（**实际 env rollout**，480 步 = 4 seeds 2000–2003 × 4 ep × 30 步，
     repair_cmin=True；同 seed 同 γ0 序列）：
        PSCom-RSMA+ (24 点 p_c 网格 × ρ 坐标搜索)
        PSCom-RSMA(0.2) (固定 p_c=0.2, ZhaoCoordPolicy)
        PSCom-SDMA / PSCom-NOMA / Non-semantic-RSMA (zhao_baselines 同名策略)
     同时记录 solver **规划值**（cache），用来量化 env 编码保留率。
  B. 同 h / 同 ρ / 同 P_tx 的 **W-opt**（3 方案：RSMA+、SDMA、NOMA；可选 NonSem 未做）：
      - 每拍完整信道 h (K=4, M=8)：h_k = sqrt(γ0_k) u_k/||u_k||，u_k~CN(0,I_8)；
        γ0 来自 `ZhaoChannel.snr_linear(1.0)`（已含 M=8 阵增益）；
      - 每方案 ρ 取**自己**标量 solver 的解：
          RSMA+   : 24 点 p_c 网格选出的 ρ（及选中的 p_c）
          RSMA(0.2): solve_coord(pc=0.2) 的 ρ（仅标量/MRT-realized 表，不做 W-opt）
          SDMA    : solve_sdma 的 ρ；NOMA : solve_noma 的 ρ
      - W-opt 预算与 `zhao_beam_fair.py` 相同：4 restarts × 300 Adam（1 个 MRT 初值 +
        3 个复高斯随机方向，余弦退火 lr=0.02→0.0004，pen=300；全不可行时罚权 20×
        再修一轮）；同一 `ZhaoParams(M=8)`，同一 h；总发射功率 P_tx=Pmax−P_comp(ρ)。
      - NOMA 另做 W-opt 后的 ρ 坐标搜索（`noma_rho_coord`，免费诊断，同 fair 脚本）。
  C. 真-h MRT-realized：同 h、同 ρ、同 P_tx 的 MRT 等功率（RSMA+ 的 w0 在 K 个
     MRT 目标中取最优；SDMA 等功率私有 MRT；NOMA 单波束 MRT 对准最优用户）。
  D. 可选：`--stage scan` 用同一修复后策略跑 zhao_orig_repro 的 p0/Pmax/bandwidth/noise
     扫描（标量 MRT，480 步/点/线），用于辅助 V5/V6/V7 判断（默认 `bandwidth,noise`）。

不改 `src/zhao.py` / `src/zhao_env.py` / `src/zhao_sca.py` / `zhao_beam*.py` 等既有文件；
只新建本脚本，不 commit。

用法（在 code/ 下）：
  $env:PYTHONIOENCODING='utf-8'
  python scripts/zhao_orig_fixed.py --stage prep
  python scripts/zhao_orig_fixed.py --stage rollout
  python scripts/zhao_orig_fixed.py --stage run --workers 12 --chunk 20 --n-restarts 4 --n-iter 300
  python scripts/zhao_orig_fixed.py --stage summarize
  python scripts/zhao_orig_fixed.py --stage scan --scans bandwidth,noise --workers 12
  # smoke:
  python scripts/zhao_orig_fixed.py --stage all --seeds 2 --episodes 2 --max-steps 16 --tag zhao_orig_fixed_smoke
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src import load_config  # noqa: E402
from src.zhao import ZhaoParams  # noqa: E402
from src import zhao_beam as zb  # noqa: E402
from src import zhao_beam_baselines as zbb  # noqa: E402
from src import zhao_baselines as zbl  # noqa: E402
from src.zhao_rsmaplus import PC_FRAC_GRID_RSMAPLUS, PSComRSMAPlusPolicy  # noqa: E402
from src.zhao_channel import (  # noqa: E402
    ZHAO_K, ZHAO_M, ZHAO_B_HZ, ZHAO_PMAX_W,
    ZHAO_D_MIN_M, ZHAO_D_MAX_M, ZHAO_SHADOW_STD_DB,
    ZHAO_PL_CONST_DB, ZHAO_PL_SLOPE_DB,
)
from zhao_bench import ZhaoCoordPolicy  # noqa: E402
from zhao_orig_repro import (  # noqa: E402
    _new_env_zhao, evaluate_policy_zhao,
    _pc_choice_from_policy, gamma0_diag, SCAN_SPECS, POLICY_ORDER, DEFAULT_SEEDS,
)
import zhao_sweep_zhao as sw  # noqa: E402

H_SEED_BASE = 20261218          # 与 zhao_beam_fair.py 相同：h 只依赖 (seed, ep) 的独立流
WOPT_METHODS = ("rsma_wopt_plus", "sdma_wopt", "noma_wopt")
METHOD_LABEL = {
    "rsma_wopt_plus": "PSCom-RSMA+ W-opt (rho & pc from 24-pc scalar grid)",
    "sdma_wopt": "PSCom-SDMA W-opt (p_c=0, K private beams)",
    "noma_wopt": "PSCom-NOMA W-opt (p_k=0, one common beam)",
}
# 标量 MRT 五线 -> 规划值在 cache.npz 中的键
PLAN_KEYS = {
    "PSCom-RSMA+": "sum_rsmaplus_scalar_bps",
    "PSCom-RSMA(0.2)": "sum_rsma02_scalar_bps",
    "PSCom-SDMA": "sum_sdma_scalar_bps",
    "PSCom-NOMA": "sum_noma_scalar_bps",
    "Non-semantic-RSMA": "sum_nonsem_scalar_bps",
}
RHO_KEYS = {
    "PSCom-RSMA+": "rho_rsmaplus",
    "PSCom-RSMA(0.2)": "rho_rsma02",
    "PSCom-SDMA": "rho_sdma",
    "PSCom-NOMA": "rho_noma",
}
SCALAR_FIELDS = ["policy", "n", "sum_c_mean", "sum_c_seed_std", "sum_c_min", "sum_c_max",
                 "c_min_ok", "c_min_ok_seed_std", "reward", "power_mean",
                 "p_comp_share_mean", "n_seeds"]


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _make_policy(label):
    """修复后策略工厂：RSMA+ 用 24 点网格的 `PSComRSMAPlusPolicy`（含 0/1 端点 pin）。

    注意不要用 `zhao_orig_repro._make_policy`：那里是旧的
    `PSComRSMAPlusBoundaryPolicy`，只对 pc=0 做 pin，对 24 点网格的 pc=1 端点
    不能精确表示（会被解码为 0.999665 而非 1.0）。
    """
    if label == "PSCom-RSMA+":
        return PSComRSMAPlusPolicy()
    if label == "PSCom-RSMA(0.2)":
        return ZhaoCoordPolicy()
    if label == "PSCom-SDMA":
        return zbl.PSComSDMAPolicy()
    if label == "PSCom-NOMA":
        return zbl.PSComNOMAPolicy()
    if label == "Non-semantic-RSMA":
        return zbl.NonSemanticRSMAPolicy()
    raise ValueError(label)


def _write_csv(path, rows, fieldnames=None):
    if not rows:
        return
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _stats(vals):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size), "mean": float(np.mean(v)),
        "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v)),
        "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
    }


def _load_cache(cache_path):
    global _CACHE
    d = np.load(cache_path, allow_pickle=False)
    _CACHE = {k: d[k] for k in d.files}


def _out_dir(args):
    return os.path.join(ROOT, "results", args.tag)


# ---------------------------------------------------------------------------
# A. prep：480 步 γ0 / h / 各方案规划值、ρ、p_c
# ---------------------------------------------------------------------------
def stage_prep(args):
    t0 = time.time()
    out_dir = _out_dir(args)
    os.makedirs(out_dir, exist_ok=True)
    cfg = load_config()
    p = ZhaoParams(M=int(ZHAO_M))          # 必须 M=8：与 env.p.M 及 γ0 的阵增益一致
    seeds = [args.seed_base + i for i in range(args.seeds)]
    K = int(ZHAO_K)
    keys = [
        "step", "seed", "episode", "t", "gamma0", "h",
        "rho_rsmaplus", "pc_rsmaplus", "sum_rsmaplus_scalar_bps",
        "rho_rsma02", "sum_rsma02_scalar_bps",
        "rho_sdma", "sum_sdma_scalar_bps",
        "rho_noma", "sum_noma_scalar_bps",
        "rho_nonsem", "pc_nonsem", "sum_nonsem_scalar_bps",
    ]
    arr = {k: [] for k in keys}
    step = 0
    for seed in seeds:
        env = _new_env_zhao(cfg, seed, {}, None, None, True)
        for ep in range(args.episodes):
            env.reset(K, 0.0)
            h_rng = np.random.default_rng(H_SEED_BASE + seed * 100 + ep)
            for t in range(env.episode_len):
                g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
                h = zb.make_channel(g0, rng=h_rng, M=int(p.M))
                # --- PSCom-RSMA+：24 点 p_c 网格 × solve_coord ---
                best = None
                for pc in PC_FRAC_GRID_RSMAPLUS:
                    sol = p.solve_coord(g0, rho_c=float(pc))
                    if sol is not None and (best is None or float(sol["sum_c"]) > best[0]):
                        best = (float(sol["sum_c"]), float(pc), sol)
                if best is None:
                    raise RuntimeError(f"RSMA+ infeasible at step {step} seed={seed} ep={ep} t={t}")
                # --- PSCom-RSMA(0.2) ---
                s02 = p.solve_coord(g0, rho_c=0.2)
                if s02 is None:
                    raise RuntimeError(f"RSMA(0.2) infeasible at step {step}")
                # --- SDMA / NOMA / NonSem（各自标量 solver）---
                sd = zbl.solve_sdma(p, g0)
                nm = zbl.solve_noma(p, g0)
                ns = zbl.solve_nonsemantic(p, g0)

                arr["step"].append(step)
                arr["seed"].append(seed); arr["episode"].append(ep); arr["t"].append(t)
                arr["gamma0"].append(g0); arr["h"].append(h)
                arr["rho_rsmaplus"].append(np.asarray(best[2]["rho"], dtype=float))
                arr["pc_rsmaplus"].append(best[1])
                arr["sum_rsmaplus_scalar_bps"].append(best[0])
                arr["rho_rsma02"].append(np.asarray(s02["rho"], dtype=float))
                arr["sum_rsma02_scalar_bps"].append(float(s02["sum_c"]))
                arr["rho_sdma"].append(np.asarray(sd["rho"], dtype=float))
                arr["sum_sdma_scalar_bps"].append(float(sd["sum_c"]))
                arr["rho_noma"].append(np.asarray(nm["rho"], dtype=float))
                arr["sum_noma_scalar_bps"].append(float(nm["sum_c"]))
                arr["rho_nonsem"].append(np.asarray(ns["rho"], dtype=float))
                arr["pc_nonsem"].append(float(ns["p_c_frac"]))
                arr["sum_nonsem_scalar_bps"].append(float(ns["sum_c"]))
                env.channel.step(env.slot_s)
                step += 1
                if (step % 60 == 0) or step == 1:
                    print(f"[prep {step:3d}] seed={seed} ep={ep} t={t} "
                          f"RSMA+={best[0]/1e6:8.2f} pc*={best[1]:.3f} "
                          f"RSMA02={s02['sum_c']/1e6:7.2f} SDMA={sd['sum_c']/1e6:7.2f} "
                          f"NOMA={nm['sum_c']/1e6:7.2f} NonSem={ns['sum_c']/1e6:6.2f}", flush=True)
    for k in keys:
        arr[k] = np.asarray(arr[k])
    cache_path = os.path.join(out_dir, "cache.npz")
    np.savez_compressed(cache_path, **arr)
    print(f"[prep] saved {cache_path} n={step} elapsed={time.time()-t0:.1f}s", flush=True)

    # ---- sanity: h 范数 / 交叉干扰（与 zhao_beam_fair 相同口径）----
    g = arr["gamma0"]; h = arr["h"]
    norm_err = float(np.max(np.abs(np.sum(np.abs(h) ** 2, axis=(1, 2)) / g.sum(axis=1) - 1.0)))
    u = h / np.maximum(np.linalg.norm(h, axis=2, keepdims=True), 1e-30)
    cross_vals = []
    for i in range(0, len(h), max(1, len(h) // 120)):
        S = np.abs(h[i].conj() @ u[i].T) ** 2 / g[i][:, None]
        K_ = h.shape[1]
        cross_vals.append(S[~np.eye(K_, dtype=bool)])
    cross = np.concatenate(cross_vals)
    sanity = {
        "n_steps": int(step),
        "n_cross_samples": int(cross.size),
        "h_norm_max_abs_rel_err": norm_err,
        "cross_interference_mean_over_gamma0": float(np.mean(cross)),
        "cross_interference_std_over_gamma0": float(np.std(cross)),
        "expected_1_over_M": 1.0 / float(p.M),
        "MRT_signal_gain_over_gamma0": 1.0,
        "note": "h_k=sqrt(gamma0_k)u_k/||u_k||, u_k~CN(0,I_8); ||h_k||^2=gamma0_k（gamma0 已含 M=8 阵增益）；"
                "非目标 MRT 交叉干扰的 E|h_k^H u_i|^2/gamma0_k=1/M=0.125。",
    }

    # ---- 标量规划值汇总 ----
    plan_summary = []
    for key in ("sum_rsmaplus_scalar_bps", "sum_rsma02_scalar_bps", "sum_sdma_scalar_bps",
                "sum_noma_scalar_bps", "sum_nonsem_scalar_bps"):
        st = _stats(arr[key])
        plan_summary.append({"key": key, "n": st["n"], "mean_bps": st["mean"],
                             "std_bps": st["std"], "mean_mbps": st["mean"] / 1e6,
                             "std_mbps": st["std"] / 1e6})
    _write_csv(os.path.join(out_dir, "scalar_planning_summary.csv"), plan_summary)
    pc_counts = {str(float(v)): int(np.sum(arr["pc_rsmaplus"] == v))
                 for v in np.unique(arr["pc_rsmaplus"])}
    rho_stats = {}
    for key in ["rho_rsmaplus", "rho_rsma02", "rho_sdma", "rho_noma", "rho_nonsem"]:
        vals, cnts = np.unique(np.round(arr[key], 5), return_counts=True)
        rho_stats[key] = {str(float(v)): int(c) for v, c in zip(vals, cnts)}
    # 每方案 P_comp / P_tx 均值（同 ρ ⇒ scalar / MRT-realized / W-opt 同一 P_tx）
    pcomp = {}
    for label, key in RHO_KEYS.items():
        rr = np.asarray(arr[key], dtype=float)
        load_flat = p.load(rr.reshape(-1)).reshape(rr.shape)
        pc_arr = p.p0 * np.sum(load_flat, axis=1)
        pcomp[label] = {"P_comp_mean_w": float(pc_arr.mean()),
                        "P_comp_share_mean": float(pc_arr.mean() / p.P_max),
                        "P_tx_mean_w": float((p.P_max - pc_arr).mean())}
    info = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": "configs/default.yaml (仅噪声 N0/NF 取自 cfg；信道='ZhaoChannel')",
        "K": K, "M": int(ZHAO_M), "Pmax_W": float(ZHAO_PMAX_W), "B_hz": float(ZHAO_B_HZ),
        "PL": f"{ZHAO_PL_CONST_DB}+{ZHAO_PL_SLOPE_DB}*log10(d_km)",
        "shadow_std_db": float(ZHAO_SHADOW_STD_DB),
        "d_min_m": float(ZHAO_D_MIN_M), "d_max_m": float(ZHAO_D_MAX_M),
        "seeds": seeds, "episodes": args.episodes, "episode_len": int(arr["seed"].size // (len(seeds) * args.episodes)),
        "n_steps": int(step), "elapsed_s": float(time.time() - t0),
        "h_seed_base": H_SEED_BASE,
        "pc_grid_rsmaplus": [float(x) for x in PC_FRAC_GRID_RSMAPLUS],
        "pc_rsmaplus_counts": pc_counts,
        "rho_stats": rho_stats,
        "pcomp_by_scheme": pcomp,
        "sanity": sanity,
        "scalar_planning_summary": plan_summary,
        "note": "h 每拍独立抽（同 seed/ep 一个独立 Generator）；γ0 在 episode 内静态（ZhaoChannel）；"
                "规划值为 p.solve_coord / solve_sdma / solve_noma / solve_nonsemantic 未经 env 编码的值。",
    }
    with open(os.path.join(out_dir, "prep_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print("[prep] scalar planning means (Mbps):")
    for row in plan_summary:
        print(f"  {row['key']:<32s} {row['mean_mbps']:9.2f}")
    print(f"[prep] pc counts={pc_counts}")
    print(f"[prep] rho stats={rho_stats}")
    print(f"[prep] sanity={sanity}", flush=True)

    # ---- γ0 分布（复用 zhao_orig_repro.gamma0_diag：同 seeds/episodes/信道路径）----
    g_rows, gamma = gamma0_diag(cfg, seeds, args.episodes)
    if g_rows:
        _write_csv(os.path.join(out_dir, "gamma0_per_episode.csv"), g_rows)
    with open(os.path.join(out_dir, "gamma0_summary.json"), "w", encoding="utf-8") as f:
        json.dump(gamma, f, ensure_ascii=False, indent=2)
    # 与 cache 中的 γ0 对齐校验（同一 seed 序列应一致）
    cache_g = arr["gamma0"]
    g_err = None
    try:
        g_rows2 = g_rows
        if g_rows2:
            cs = []
            i = 0
            for row in g_rows2:
                for k in range(K):
                    cs.append(row[f"g0_db_k{k}"])
            cs = np.asarray(cs)
            # g_rows 顺序是 seed -> ep -> user；cache 顺序是 seed -> ep -> t -> user
            # 只比较每 episode 的第一拍即可（30 拍相同）
            per_ep_cache = cache_g.reshape(len(seeds), args.episodes, -1, K)[:, :, 0, :]
            per_ep_cache_db = 10 * np.log10(per_ep_cache.reshape(-1, K))
            g_err = float(np.max(np.abs(cs.reshape(-1, K) - per_ep_cache_db)))
    except Exception as e:  # pragma: no cover
        g_err = f"compare failed: {e}"
    info["gamma0_vs_cache_max_abs_db"] = g_err
    with open(os.path.join(out_dir, "prep_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"[prep] gamma0: user dB p5={gamma['user_gamma0']['db_p5']:.2f} "
          f"p50={gamma['user_gamma0']['db_p50']:.2f} p95={gamma['user_gamma0']['db_p95']:.2f}; "
          f"episode-min dB p50={gamma['episode_min_gamma0']['db_p50']:.2f}; "
          f"vs cache max|Δ|={g_err} dB", flush=True)
    return cache_path


# ---------------------------------------------------------------------------
# B. rollout：修复后 5 条标量 MRT 策略在 env 中实际跑 480 步
# ---------------------------------------------------------------------------
def _rollout_worker(task):
    label, seeds, episodes = task
    cfg = load_config()
    pol = _make_policy(label)
    rows = []
    step = 0
    for seed in seeds:
        env = _new_env_zhao(cfg, seed, {}, None, None, True)
        for ep in range(episodes):
            obs = env.reset(int(ZHAO_K), 0.0)
            pol.reset()
            while True:
                a = pol.act(obs, env)
                obs, r, done, info = env.step(a)
                rho = np.asarray(info["rho"], dtype=float)
                p_comp = float(env.p.p0) * float(np.sum(env.p.load(rho)))
                rows.append({
                    "policy": label, "step": step, "seed": int(seed),
                    "episode": int(ep), "t": int(env.t - 1),
                    "gamma0_min": float(np.min(env.channel.snr_linear(1.0))),
                    "sum_c": float(info["sum_c"]),
                    "c_min": float(info["c_min"]),
                    "c_min_ok": int(bool(info["c_min_ok"])),
                    "reward": float(info["reward"]),
                    "power": float(info["power"]),
                    "p_comp_w": float(p_comp),
                    "p_comp_share": float(p_comp / max(float(env.p.P_max), 1e-12)),
                    "p_c_frac": float(info["p_c_frac"]),
                    "r_0c": float(info["r_0c"]),
                    "rho_json": json.dumps([float(x) for x in rho]),
                })
                step += 1
                if done:
                    break
    diag = None
    if label == "PSCom-RSMA+":
        diag = _pc_choice_from_policy(pol)
    return label, rows, diag


def stage_rollout(args):
    t0 = time.time()
    out_dir = _out_dir(args)
    seeds = [args.seed_base + i for i in range(args.seeds)]
    tasks = [(lab, seeds, args.episodes) for lab in POLICY_ORDER]
    all_rows, diags = [], {}
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=min(len(tasks), args.workers)) as ex:
            for label, rows, diag in ex.map(_rollout_worker, tasks):
                all_rows.extend(rows); diags[label] = diag
                print(f"[rollout] {label:<20s} n={len(rows)} "
                      f"mean={np.mean([r['sum_c'] for r in rows])/1e6:.2f} Mbps "
                      f"({time.time()-t0:.1f}s)", flush=True)
    else:
        for task in tasks:
            label, rows, diag = _rollout_worker(task)
            all_rows.extend(rows); diags[label] = diag
            print(f"[rollout] {label:<20s} n={len(rows)} "
                  f"mean={np.mean([r['sum_c'] for r in rows])/1e6:.2f} Mbps "
                  f"({time.time()-t0:.1f}s)", flush=True)
    order = {lab: i for i, lab in enumerate(POLICY_ORDER)}
    all_rows.sort(key=lambda r: (order[r["policy"]], r["step"]))
    _write_csv(os.path.join(out_dir, "scalar_mrt_steps.csv"), all_rows)

    # ---- per-seed / summary ----
    cache = dict(np.load(os.path.join(out_dir, "cache.npz")))
    per_seed_rows, summary_rows, retention_rows = [], [], []
    for label in POLICY_ORDER:
        sub = [r for r in all_rows if r["policy"] == label]
        for sd in seeds:
            ss = [r for r in sub if r["seed"] == sd]
            per_seed_rows.append({
                "policy": label, "seed": sd, "n_steps": len(ss),
                "sum_c_mean": float(np.mean([r["sum_c"] for r in ss])),
                "c_min_ok": float(np.mean([r["c_min_ok"] for r in ss])),
                "reward": float(np.mean([r["reward"] for r in ss])),
                "power_mean": float(np.mean([r["power"] for r in ss])),
                "p_comp_share_mean": float(np.mean([r["p_comp_share"] for r in ss])),
            })
        seed_means = np.array([p["sum_c_mean"] for p in per_seed_rows if p["policy"] == label])
        seed_oks = np.array([p["c_min_ok"] for p in per_seed_rows if p["policy"] == label])
        sums = np.array([r["sum_c"] for r in sub])
        plan = np.asarray(cache[PLAN_KEYS[label]], dtype=float)
        ratio = sums / np.maximum(plan, 1e-12)
        retention_rows.append({
            "policy": label, "planning_mean_bps": float(plan.mean()),
            "realized_mean_bps": float(sums.mean()),
            "retention_mean": float(ratio.mean()),
            "retention_min": float(ratio.min()), "retention_max": float(ratio.max()),
            "abs_diff_mean_bps": float((sums - plan).mean()),
        })
        summary_rows.append({
            "policy": label, "n": int(len(sub)),
            "sum_c_mean": float(sums.mean()),
            "sum_c_seed_std": float(np.std(seed_means, ddof=1)) if seed_means.size > 1 else 0.0,
            "sum_c_min": float(sums.min()), "sum_c_max": float(sums.max()),
            "c_min_ok": float(np.mean([r["c_min_ok"] for r in sub])),
            "c_min_ok_seed_std": float(np.std(seed_oks, ddof=1)) if seed_oks.size > 1 else 0.0,
            "reward": float(np.mean([r["reward"] for r in sub])),
            "power_mean": float(np.mean([r["power"] for r in sub])),
            "p_comp_share_mean": float(np.mean([r["p_comp_share"] for r in sub])),
            "n_seeds": int(len(seeds)),
        })
    _write_csv(os.path.join(out_dir, "scalar_mrt_per_seed.csv"), per_seed_rows)
    _write_csv(os.path.join(out_dir, "scalar_mrt_summary.csv"), summary_rows, SCALAR_FIELDS)
    _write_csv(os.path.join(out_dir, "scalar_mrt_retention.csv"), retention_rows)

    # ---- 与 cache 的 γ0 顺序对齐检查（rollout 每拍 gamma0_min 线性 vs cache）----
    cache_gmin = np.asarray(cache["gamma0"], dtype=float).min(axis=1)
    diffs = []
    for label in POLICY_ORDER:
        sub = [r for r in all_rows if r["policy"] == label]
        diffs.append(np.max(np.abs(np.array([r["gamma0_min"] for r in sub]) - cache_gmin)))
    g_align = float(np.max(diffs))

    if diags.get("PSCom-RSMA+"):
        dc = diags["PSCom-RSMA+"]
        _write_csv(os.path.join(out_dir, "rsmaplus_pc_choice.csv"),
                   [{"n_steps": dc["n_steps"], "fallback_count": dc["fallback_count"],
                     **{k: dc[k] for k in dc if k.startswith("n_pc")},
                     "mean_feasible_pc": dc["mean_feasible_pc"]}])
        with open(os.path.join(out_dir, "rsmaplus_pc_choice.json"), "w", encoding="utf-8") as f:
            json.dump(dc, f, ensure_ascii=False, indent=2)

    info = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": "480 steps = 4 seeds (2000-2003) × 4 episodes × 30 steps; each seed new env; "
                    "repair_cmin=True; same gamma0 sequence as prep (checked); "
                    "main table = env-decoded rollout (repaired clip ±8, 24-pc grid).",
        "gamma0_alignment_max_abs_db": g_align,
        "summary": summary_rows,
        "retention": retention_rows,
        "pc_choice_rsmaplus": diags.get("PSCom-RSMA+"),
        "elapsed_s": float(time.time() - t0),
    }
    with open(os.path.join(out_dir, "rollout_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"[rollout] gamma0 alignment max|Δ|={g_align:.3e} dB; elapsed={time.time()-t0:.1f}s")
    for row in summary_rows:
        print(f"  {row['policy']:<20s} {row['sum_c_mean']/1e7:8.4f} ± {row['sum_c_seed_std']/1e7:7.4f} ×1e7  "
              f"ok={row['c_min_ok']:.4f}  pcomp={row['p_comp_share_mean']*100:.2f}%", flush=True)
    for row in retention_rows:
        print(f"  retention {row['policy']:<20s} {row['retention_mean']:.5f} "
              f"(min {row['retention_min']:.4f}, max {row['retention_max']:.4f})")
    return summary_rows


# ---------------------------------------------------------------------------
# C. W-opt：同 h / 同 ρ（各方案自己的 ρ）/ 同 P_tx
# ---------------------------------------------------------------------------
_CACHE = None


def _worker(task):
    method, indices, n_restarts, n_iter = task
    p = ZhaoParams(M=int(ZHAO_M))
    out = []
    for i in indices:
        i = int(i)
        g = np.asarray(_CACHE["gamma0"][i], dtype=float)
        h = np.asarray(_CACHE["h"][i], dtype=complex)
        seed = int(_CACHE["seed"][i]); ep = int(_CACHE["episode"][i]); t = int(_CACHE["t"][i])
        opt_seed = 1000 + seed * 100 + ep + 100000 * t
        row = {"method": method, "step": i, "seed": seed, "episode": ep, "t": t}
        t0 = time.time()
        if method == "rsma_wopt_plus":
            rho = np.asarray(_CACHE["rho_rsmaplus"][i], dtype=float)
            rho_c = float(_CACHE["pc_rsmaplus"][i])
            scalar = float(_CACHE["sum_rsmaplus_scalar_bps"][i])
            mrt = zb.mrt_realized(g, h, rho, rho_c=rho_c, params=p)
            opt = zb.optimize(g, rho, rho_c=rho_c, params=p, h=h, seed=opt_seed,
                              n_restarts=n_restarts, n_iter=n_iter)
        elif method == "sdma_wopt":
            rho = np.asarray(_CACHE["rho_sdma"][i], dtype=float)
            rho_c = 0.0
            scalar = float(_CACHE["sum_sdma_scalar_bps"][i])
            mrt = zbb.mrt_sdma(g, h, rho, params=p)
            opt = zbb.optimize_sdma(g, rho, params=p, h=h, seed=opt_seed,
                                    n_restarts=n_restarts, n_iter=n_iter)
        elif method == "noma_wopt":
            rho = np.asarray(_CACHE["rho_noma"][i], dtype=float)
            rho_c = 1.0
            scalar = float(_CACHE["sum_noma_scalar_bps"][i])
            mrt = zbb.mrt_noma(g, h, rho, params=p)
            opt = zbb.optimize_noma(g, rho, params=p, h=h, seed=opt_seed,
                                    n_restarts=n_restarts, n_iter=n_iter)
        else:
            raise ValueError(method)
        row.update({
            "rho_c_init": rho_c,
            "rho_json": json.dumps([float(x) for x in rho]),
            "scalar_sum_c_bps": scalar,
            "mrt_realized_sum_c_bps": float(mrt["sum_c"]),
            "mrt_realized_feasible": bool(mrt["feasible"]),
            "mrt_realized_c_min_ok": bool(mrt["c_min_ok"]),
            "mrt_target": int(mrt.get("mrt_target", -1)),
            "mrt_p_c_w": float(mrt.get("p_c", 0.0)),
            "mrt_power_w": float(mrt.get("power_used", 0.0)),
            "wopt_sum_c_bps": float(opt["sum_c"]),
            "wopt_feasible": bool(opt["feasible"]),
            "wopt_c_min_ok": bool(opt["c_min_ok"]),
            "wopt_min_c_bps": float(opt["c_min"]),
            "wopt_r0c_bps": float(opt["r_0c"]),
            "wopt_p_c_w": float(opt["p_c"]),
            "wopt_p_c_frac": float(opt["p_c"] / max(opt["tx_power"], 1e-12)),
            "wopt_power_w": float(opt["power_used"]),
            "wopt_tx_power_w": float(opt["tx_power"]),
            "wopt_p_comp_w": float(opt["P_comp"]),
            "wopt_repair_used": bool(opt["repair_used"]),
            "wopt_time_s": float(opt["time_s"]),
        })
        if method == "noma_wopt":
            opt_rho = zbb.noma_rho_coord(p, h, opt["unit_dir"])
            row.update({
                "wopt_rho_sum_c_bps": float(opt_rho["sum_c"]),
                "wopt_rho_feasible": bool(opt_rho["feasible"]),
                "wopt_rho_c_min_ok": bool(opt_rho["c_min_ok"]),
                "wopt_rho_min_c_bps": float(opt_rho["c_min"]),
                "wopt_rho_p_c_w": float(opt_rho["p_c"]),
                "wopt_rho_json": json.dumps([float(x) for x in opt_rho["rho"]]),
            })
        row["worker_elapsed_s"] = float(time.time() - t0)
        out.append(row)
    return method, out


def stage_run(args):
    out_dir = _out_dir(args)
    cache_path = os.path.join(out_dir, "cache.npz")
    if not os.path.exists(cache_path):
        raise SystemExit("cache.npz missing; run --stage prep first")
    with np.load(cache_path) as d:
        n_total = int(d["gamma0"].shape[0])
    n_run = n_total if args.max_steps <= 0 else min(args.max_steps, n_total)
    methods = [m for m in args.methods.split(",") if m]
    tasks = []
    for m in methods:
        for st in range(0, n_run, args.chunk):
            tasks.append((m, list(range(st, min(st + args.chunk, n_run))),
                          args.n_restarts, args.n_iter))
    print(f"[run] {len(tasks)} tasks methods={methods} steps={n_run} workers={args.workers} "
          f"budget={args.n_restarts}x{args.n_iter}", flush=True)
    rows = []
    done_items = 0
    t_run = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_load_cache,
                             initargs=(cache_path,)) as ex:
        futs = [ex.submit(_worker, task) for task in tasks]
        for fut in as_completed(futs):
            method, out = fut.result()
            rows.extend(out)
            done_items += len(out)
            print(f"[run] {done_items}/{n_run * len(methods)} rows (last {method} n={len(out)}) "
                  f"elapsed={time.time()-t_run:.1f}s", flush=True)
    rows.sort(key=lambda r: (r["method"], r["step"]))
    bench_path = os.path.join(out_dir, "bench.csv")
    _write_csv(bench_path, rows)
    print(f"[run] saved {bench_path} ({len(rows)} rows) elapsed={time.time()-t_run:.1f}s", flush=True)
    return rows


# ---------------------------------------------------------------------------
# D. 汇总
# ---------------------------------------------------------------------------
def _read_bench(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("step", "seed", "episode", "t", "mrt_target"):
            r[k] = int(float(r.get(k, -1) or -1))
        for k in list(r.keys()):
            if k in ("method", "wopt_rho_json", "rho_json") or r[k] in ("True", "False", ""):
                continue
            try:
                r[k] = float(r[k])
            except Exception:
                pass
    return rows


def _as_bool(x):
    return x in (True, "True", 1, "1", 1.0)


def _paired_t(a, b):
    """per-seed paired t (n=#seeds)；返回 mean diff、相对、t、p。"""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    d = a - b
    out = {"n_seeds": int(d.size), "mean_diff_bps": float(d.mean()),
           "rel_diff_pct": float((a.mean() / b.mean() - 1.0) * 100.0) if b.mean() else float("nan")}
    if d.size >= 2 and float(np.std(d, ddof=1)) > 0:
        try:
            from scipy import stats
            tt = stats.ttest_rel(a, b)
            out["t"] = float(tt.statistic); out["p"] = float(tt.pvalue)
        except Exception as e:  # pragma: no cover
            out["t"] = float(d.mean() / (np.std(d, ddof=1) / np.sqrt(d.size)))
            out["p"] = float("nan")
    else:
        out["t"] = float("nan"); out["p"] = float("nan")
    return out


def stage_summarize(args):
    out_dir = _out_dir(args)
    bench_path = os.path.join(out_dir, "bench.csv")
    rows = _read_bench(bench_path) if os.path.exists(bench_path) else []
    with open(os.path.join(out_dir, "scalar_mrt_summary.csv"), "r", encoding="utf-8-sig", newline="") as f:
        scalar_rows = list(csv.DictReader(f))
    for r in scalar_rows:
        for k in ("n", "n_seeds"):
            r[k] = int(float(r[k]))
        for k in ("sum_c_mean", "sum_c_seed_std", "sum_c_min", "sum_c_max", "c_min_ok",
                  "c_min_ok_seed_std", "reward", "power_mean", "p_comp_share_mean"):
            r[k] = float(r[k])
    ret_path = os.path.join(out_dir, "scalar_mrt_retention.csv")
    retention_rows = []
    if os.path.exists(ret_path):
        with open(ret_path, "r", encoding="utf-8-sig", newline="") as f:
            retention_rows = list(csv.DictReader(f))
        for r in retention_rows:
            for k in list(r.keys()):
                if k != "policy":
                    r[k] = float(r[k])

    methods = [m for m in WOPT_METHODS if any(r["method"] == m for r in rows)]
    summary, paired, by_seed, scheme = [], [], [], []
    for m in methods:
        sub = sorted([r for r in rows if r["method"] == m], key=lambda r: r["step"])
        n = len(sub)
        sc = np.array([float(r["scalar_sum_c_bps"]) for r in sub])
        mrt = np.array([float(r["mrt_realized_sum_c_bps"]) for r in sub])
        wo = np.array([float(r["wopt_sum_c_bps"]) for r in sub])
        _seeds = sorted(set(int(r["seed"]) for r in sub))
        _sc_seed = [float(np.mean([float(r["scalar_sum_c_bps"]) for r in sub if int(r["seed"]) == sd])) for sd in _seeds]
        _mrt_seed = [float(np.mean([float(r["mrt_realized_sum_c_bps"]) for r in sub if int(r["seed"]) == sd])) for sd in _seeds]
        _wo_seed = [float(np.mean([float(r["wopt_sum_c_bps"]) for r in sub if int(r["seed"]) == sd])) for sd in _seeds]
        rec = {
            "method": m, "label": METHOD_LABEL[m], "n": n,
            "scalar_mean_bps": float(sc.mean()), "scalar_std_bps": float(sc.std(ddof=1)),
            "scalar_seed_std_bps": float(np.std(_sc_seed, ddof=1)) if len(_sc_seed) > 1 else 0.0,
            "mrt_realized_mean_bps": float(mrt.mean()), "mrt_realized_std_bps": float(mrt.std(ddof=1)),
            "mrt_realized_seed_std_bps": float(np.std(_mrt_seed, ddof=1)) if len(_mrt_seed) > 1 else 0.0,
            "mrt_realized_feasible_rate": float(np.mean([_as_bool(r["mrt_realized_feasible"]) for r in sub])),
            "mrt_realized_c_min_ok_rate": float(np.mean([_as_bool(r["mrt_realized_c_min_ok"]) for r in sub])),
            "wopt_mean_bps": float(wo.mean()), "wopt_std_bps": float(wo.std(ddof=1)),
            "wopt_seed_std_bps": float(np.std(_wo_seed, ddof=1)) if len(_wo_seed) > 1 else 0.0,
            "wopt_median_bps": float(np.median(wo)), "wopt_min_bps": float(wo.min()),
            "wopt_max_bps": float(wo.max()),
            "wopt_feasible_rate": float(np.mean([_as_bool(r["wopt_feasible"]) for r in sub])),
            "wopt_c_min_ok_rate": float(np.mean([_as_bool(r["wopt_c_min_ok"]) for r in sub])),
            "wopt_repair_count": int(sum(1 for r in sub if _as_bool(r["wopt_repair_used"]))),
            "wopt_mean_time_s": float(np.mean([r["wopt_time_s"] for r in sub])),
            "wopt_mean_power_w": float(np.mean([r["wopt_power_w"] for r in sub])),
            "wopt_mean_p_c_frac": float(np.mean([r["wopt_p_c_frac"] for r in sub])),
            "ratio_wopt_over_scalar": float(wo.mean() / sc.mean()),
            "ratio_wopt_over_mrt_realized": float(wo.mean() / mrt.mean()),
            "gain_pct_vs_scalar": float((wo.mean() / sc.mean() - 1.0) * 100.0),
            "gain_pct_vs_mrt_realized": float((wo.mean() / mrt.mean() - 1.0) * 100.0),
            "ratio_mrt_realized_over_scalar": float(mrt.mean() / sc.mean()),
        }
        if m == "noma_wopt":
            wr = np.array([float(r["wopt_rho_sum_c_bps"]) for r in sub])
            rec.update({
                "wopt_rho_mean_bps": float(wr.mean()), "wopt_rho_std_bps": float(wr.std(ddof=1)),
                "wopt_rho_feasible_rate": float(np.mean([_as_bool(r["wopt_rho_feasible"]) for r in sub])),
                "wopt_rho_c_min_ok_rate": float(np.mean([_as_bool(r["wopt_rho_c_min_ok"]) for r in sub])),
                "ratio_wopt_rho_over_scalar": float(wr.mean() / sc.mean()),
                "ratio_wopt_rho_over_mrt_realized": float(wr.mean() / mrt.mean()),
            })
        summary.append(rec)

        diff = {
            "method": m, "n": n,
            "wopt_minus_scalar_mean_mbps": float((wo - sc).mean() / 1e6),
            "wopt_minus_scalar_std_mbps": float((wo - sc).std(ddof=1) / 1e6),
            "n_improved_vs_scalar": int(np.sum(wo > sc)), "n_degraded_vs_scalar": int(np.sum(wo < sc)),
            "wopt_minus_mrt_realized_mean_mbps": float((wo - mrt).mean() / 1e6),
            "wopt_minus_mrt_realized_std_mbps": float((wo - mrt).std(ddof=1) / 1e6),
            "n_improved_vs_mrt_realized": int(np.sum(wo > mrt)),
            "n_degraded_vs_mrt_realized": int(np.sum(wo < mrt)),
            "ratio_of_means_wopt_over_scalar": float(wo.mean() / sc.mean()),
            "ratio_of_means_wopt_over_mrt_realized": float(wo.mean() / mrt.mean()),
        }
        paired.append(diff)

        for sd in sorted(set(int(r["seed"]) for r in sub)):
            ss = [r for r in sub if int(r["seed"]) == sd]
            rec2 = {"method": m, "seed": sd, "n": len(ss),
                    "scalar_mean_mbps": float(np.mean([float(r["scalar_sum_c_bps"]) for r in ss]) / 1e6),
                    "mrt_realized_mean_mbps": float(np.mean([float(r["mrt_realized_sum_c_bps"]) for r in ss]) / 1e6),
                    "wopt_mean_mbps": float(np.mean([float(r["wopt_sum_c_bps"]) for r in ss]) / 1e6),
                    "wopt_std_mbps": float(np.std([float(r["wopt_sum_c_bps"]) for r in ss], ddof=1) / 1e6)}
            if m == "noma_wopt":
                rec2["wopt_rho_mean_mbps"] = float(np.mean([float(r["wopt_rho_sum_c_bps"]) for r in ss]) / 1e6)
            by_seed.append(rec2)

    _write_csv(os.path.join(out_dir, "summary.csv"), summary)
    _write_csv(os.path.join(out_dir, "paired_diff.csv"), paired)
    _write_csv(os.path.join(out_dir, "summary_by_seed.csv"), by_seed)

    # ---- 方案间对比（同 480 步配对）----
    by = {m: {int(r["step"]): r for r in rows if r["method"] == m} for m in methods}
    pairs = [("rsma_wopt_plus", "sdma_wopt"), ("rsma_wopt_plus", "noma_wopt"),
             ("noma_wopt", "sdma_wopt")]
    for a, b in pairs:
        if a not in by or b not in by:
            continue
        steps = sorted(set(by[a]) & set(by[b]))
        va = np.array([float(by[a][s]["wopt_sum_c_bps"]) for s in steps])
        vb = np.array([float(by[b][s]["wopt_sum_c_bps"]) for s in steps])
        sa = np.array([float(by[a][s]["scalar_sum_c_bps"]) for s in steps])
        sb = np.array([float(by[b][s]["scalar_sum_c_bps"]) for s in steps])
        ma = np.array([float(by[a][s]["mrt_realized_sum_c_bps"]) for s in steps])
        mb = np.array([float(by[b][s]["mrt_realized_sum_c_bps"]) for s in steps])
        scheme.append({
            "comparison": f"{a} vs {b}", "n": len(steps),
            "a_wopt_mean_mbps": float(va.mean() / 1e6), "b_wopt_mean_mbps": float(vb.mean() / 1e6),
            "wopt_ratio_a_over_b": float(va.mean() / vb.mean()),
            "wopt_gap_pct_a_over_b": float((va.mean() / vb.mean() - 1.0) * 100.0),
            "wopt_a_higher_steps": int(np.sum(va > vb)), "wopt_a_lower_steps": int(np.sum(va < vb)),
            "a_scalar_mean_mbps": float(sa.mean() / 1e6), "b_scalar_mean_mbps": float(sb.mean() / 1e6),
            "scalar_ratio_a_over_b": float(sa.mean() / sb.mean()),
            "scalar_gap_pct_a_over_b": float((sa.mean() / sb.mean() - 1.0) * 100.0),
            "a_mrt_realized_mean_mbps": float(ma.mean() / 1e6),
            "b_mrt_realized_mean_mbps": float(mb.mean() / 1e6),
            "mrt_realized_ratio_a_over_b": float(ma.mean() / mb.mean()),
            "mrt_realized_gap_pct_a_over_b": float((ma.mean() / mb.mean() - 1.0) * 100.0),
        })
    _write_csv(os.path.join(out_dir, "scheme_compare.csv"), scheme)

    # ---- 排序 + per-seed paired t（n=4 seeds）----
    ranking = {}
    scalar_by = {r["policy"]: r for r in scalar_rows}
    ranking["scalar_mrt"] = [r["policy"] for r in sorted(scalar_rows, key=lambda r: -r["sum_c_mean"])]
    if summary:
        ranking["mrt_realized"] = [METHOD_LABEL[s["method"]].split(" W-opt")[0]
                                   for s in sorted(summary, key=lambda r: -r["mrt_realized_mean_bps"])]
        ranking["wopt"] = [METHOD_LABEL[s["method"]].split(" W-opt")[0]
                           for s in sorted(summary, key=lambda r: -r["wopt_mean_bps"])]
    # per-seed pivots
    seed_pivot = {}
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        seed_pivot[m] = {sd: {"scalar": float(np.mean([float(r["scalar_sum_c_bps"]) for r in sub if int(r["seed"]) == sd])),
                              "mrt": float(np.mean([float(r["mrt_realized_sum_c_bps"]) for r in sub if int(r["seed"]) == sd])),
                              "wopt": float(np.mean([float(r["wopt_sum_c_bps"]) for r in sub if int(r["seed"]) == sd]))}
                         for sd in sorted(set(int(r["seed"]) for r in sub))}
    # scalar per-seed from scalar_mrt_per_seed.csv
    with open(os.path.join(out_dir, "scalar_mrt_per_seed.csv"), "r", encoding="utf-8-sig", newline="") as f:
        ps_rows = list(csv.DictReader(f))
    scalar_seed = {}
    for lab in POLICY_ORDER:
        scalar_seed[lab] = {int(float(r["seed"])): float(r["sum_c_mean"]) for r in ps_rows if r["policy"] == lab}
    # scalar comparisons: RSMA+ vs NOMA, RSMA+ vs SDMA, NOMA vs SDMA, RSMA+ vs RSMA(0.2)
    scalar_tests = []
    for a, b in [("PSCom-RSMA+", "PSCom-NOMA"), ("PSCom-RSMA+", "PSCom-SDMA"),
                 ("PSCom-NOMA", "PSCom-SDMA"), ("PSCom-RSMA+", "PSCom-RSMA(0.2)"),
                 ("PSCom-RSMA+", "Non-semantic-RSMA")]:
        sds = sorted(set(scalar_seed[a]) & set(scalar_seed[b]))
        r = _paired_t([scalar_seed[a][s] for s in sds], [scalar_seed[b][s] for s in sds])
        scalar_tests.append({"metric": "scalar_mrt", "a": a, "b": b, **r})
    # wopt/mrt comparisons using seed means
    wopt_tests = []
    for a, b in [("rsma_wopt_plus", "sdma_wopt"), ("rsma_wopt_plus", "noma_wopt"),
                 ("noma_wopt", "sdma_wopt")]:
        for metric in ("mrt", "wopt"):
            sds = sorted(set(seed_pivot[a]) & set(seed_pivot[b]))
            r = _paired_t([seed_pivot[a][s][metric] for s in sds], [seed_pivot[b][s][metric] for s in sds])
            wopt_tests.append({"metric": metric, "a": a, "b": b, **r})
    all_tests = scalar_tests + wopt_tests
    _write_csv(os.path.join(out_dir, "paired_tests.csv"), all_tests)

    tag = args.tag
    info = {
        "tag": tag,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": "Zhao §IV setting; K=4, M=8, Pmax=1 W (30 dBm), B=10 MHz; "
                    "PL=128.1+37.6log10(d_km), shadow 4 dB, d~U(50,500) m, static block fading; "
                    "N0=-174 dBm/Hz, NF=7 dB; semantic params = ZhaoParams defaults (本文设定; p0=0.005, "
                    "c_min=2e5, rho_min=0.25, C=(1,.7,.4,.25), A=(-1,-3,-6)); "
                    "seeds 2000-2003, 4 episodes × 30 steps = 480/方案; repair_cmin=True; "
                    "scalar table = env-decoded rollout of repaired policies (clip ±8, 24-pc grid); "
                    "h_k=sqrt(gamma0_k)u_k/||u_k||, u_k~CN(0,I_8) fresh per step (rng seeded by seed,ep); "
                    "W-opt budget 4 restarts × 300 Adam, same optimizer as zhao_beam_fair; "
                    "each scheme uses its own rho from its scalar solver; P_tx=Pmax-Pcomp(rho).",
        "scalar_mrt": scalar_rows,
        "ranking": ranking,
        "summary": summary,
        "paired_diff": paired,
        "scheme_compare": scheme,
        "paired_tests_seed_level": all_tests,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    # ---- auto summary.md ----
    L = []
    L.append("# Zhao 原设置 · 修复后实现重跑 —— 自动汇总\n")
    L.append(f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}")
    L.append("- 设置：K=4，M=8，Pmax=30 dBm=1 W，B=10 MHz，PL=128.1+37.6log10(d_km)，"
             "shadow σ=4 dB，d~U(50,500) m，静态 block fading；N0=−174 dBm/Hz、NF=7 dB")
    L.append("- 修复后编码：decode logit clip ±8；RSMA+ 24 点 p_c 网格（含 0/1 端点）；"
             "SDMA/NOMA/NonSem 同一 `_encode_solver_action`；repair_cmin=True")
    L.append("- 协议：seeds 2000–2003 × 4 episode × 30 step = 480 步/方案；"
             "标量主表 = env 实际 rollout（解码后）；规划值见 scalar_planning_summary.csv\n")
    L.append("## 1. 标量 MRT 五线（env rollout，均值 ± seed std，n=4；×10⁷ bps）\n")
    L.append("| 排名 | 策略 | Σc (×10⁷ bps) | Σc (bps) | c_min_ok | reward | p_comp share |")
    L.append("|---:|---|---:|---:|---:|---:|---:|")
    for i, r in enumerate(sorted(scalar_rows, key=lambda r: -r["sum_c_mean"]), 1):
        L.append(f"| {i} | {r['policy']} | {r['sum_c_mean']/1e7:.4f} ± {r['sum_c_seed_std']/1e7:.4f} | "
                 f"{r['sum_c_mean']:.1f} | {r['c_min_ok']:.4f} | {r['reward']:+.4f} | "
                 f"{r['p_comp_share_mean']*100:.2f}% |")
    L.append("")
    if retention_rows:
        L.append("**规划值（未编码）→ env 实现保留率**\n")
        L.append("| 策略 | 规划均值 (×10⁷) | 实现均值 (×10⁷) | 保留率 mean | min | max |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for r in retention_rows:
            L.append(f"| {r['policy']} | {r['planning_mean_bps']/1e7:.4f} | {r['realized_mean_bps']/1e7:.4f} | "
                     f"{r['retention_mean']:.5f} | {r['retention_min']:.4f} | {r['retention_max']:.4f} |")
        L.append("")
    if summary:
        L.append("## 2. W-opt（4×300，同 h / 各方案自己的 ρ / 同 P_tx）与真-h MRT-realized\n")
        L.append("| 方案 | 标量 MRT (Mbps) | 真-h MRT-realized (Mbps) | W-opt (Mbps) | W-opt / MRT-realized | W-opt / 标量 | feasible | c_min_ok | repair |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s in summary:
            L.append(f"| {METHOD_LABEL[s['method']].split(' W-opt')[0]} | {s['scalar_mean_bps']/1e6:.2f} | "
                     f"{s['mrt_realized_mean_bps']/1e6:.2f} ± {s['mrt_realized_seed_std_bps']/1e6:.2f} | "
                     f"{s['wopt_mean_bps']/1e6:.2f} ± {s['wopt_seed_std_bps']/1e6:.2f} | "
                     f"{s['ratio_wopt_over_mrt_realized']:.3f}× | {s['ratio_wopt_over_scalar']:.3f}× | "
                     f"{s['wopt_feasible_rate']:.3f} | {s['wopt_c_min_ok_rate']:.3f} | {s['wopt_repair_count']} |")
        L.append("")
        L.append("**方案间对比（480 步配对）**\n")
        L.append("| 对比 | W-opt 均值比 | W-opt 差% | W-opt a>b 步数 | 标量比 | MRT-realized 比 |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for s in scheme:
            L.append(f"| {s['comparison']} | {s['wopt_ratio_a_over_b']:.3f}× | {s['wopt_gap_pct_a_over_b']:+.1f}% | "
                     f"{s['wopt_a_higher_steps']}/{s['n']} | {s['scalar_ratio_a_over_b']:.3f}× | "
                     f"{s['mrt_realized_ratio_a_over_b']:.3f}× |")
        L.append("")
        L.append("**排名**\n")
        for k, v in ranking.items():
            L.append(f"- {k}: " + " > ".join(v))
        L.append("")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    return info


# ---------------------------------------------------------------------------
# E. 可选：修复后实现下的标量 MRT 扫描（p0 / Pmax / bandwidth / noise）
# ---------------------------------------------------------------------------
def _scan_task(task):
    scan, val, label, seeds, episodes = task
    cfg = load_config()
    spec = SCAN_SPECS[scan]
    pol = _make_policy(label)
    t0 = time.time()
    agg, ps = evaluate_policy_zhao(pol, cfg, seeds, episodes,
                                   overrides=spec["overrides"](val),
                                   env_setup=spec["env_setup"], value=val)
    diag = _pc_choice_from_policy(pol) if label == "PSCom-RSMA+" else None
    return {"scan": scan, "param_value": float(val), "policy": label, "agg": agg,
            "per_seed": ps, "pc_choice": diag, "elapsed_s": float(time.time() - t0)}


def stage_scan(args):
    t0 = time.time()
    out_dir = _out_dir(args)
    seeds = [args.seed_base + i for i in range(args.seeds)]
    scans = [s.strip() for s in args.scans.split(",") if s.strip()]
    tasks = []
    for scan in scans:
        if scan not in SCAN_SPECS:
            raise SystemExit(f"unknown scan: {scan}")
        for val in SCAN_SPECS[scan]["values"]:
            for label in POLICY_ORDER:
                tasks.append((scan, val, label, seeds, args.episodes))
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_scan_task, tasks, chunksize=1):
            results.append(res)
            print(f"  [scan {res['scan']}={res['param_value']:.6g}] {res['policy']:<20s} "
                  f"sum_c={res['agg']['sum_c_mean']/1e7:8.4f}e7 ok={res['agg']['c_min_ok']:.4f} "
                  f"({res['elapsed_s']:.1f}s)", flush=True)
    print(f"[scan] {len(results)} tasks in {time.time()-t0:.1f}s", flush=True)
    for scan in scans:
        rows = [r for r in results if r["scan"] == scan]
        main_rows, summary_rows, per_seed_rows = [], [], []
        for r in rows:
            agg = r["agg"]
            main_rows.append({"param_value": r["param_value"], "policy": r["policy"],
                              "sum_c_mean": agg["sum_c_mean"], "c_min_ok": agg["c_min_ok"],
                              "reward": agg["reward"], "n_steps": agg["n_steps"]})
            summary_rows.append({"param_value": r["param_value"], "policy": r["policy"], **agg})
            for ps in r["per_seed"]:
                per_seed_rows.append({"param_value": r["param_value"], "policy": r["policy"], **ps})
        for rows_ in (main_rows, summary_rows, per_seed_rows):
            rows_.sort(key=lambda x: (x["param_value"], POLICY_ORDER.index(x["policy"])))
        _write_csv(os.path.join(out_dir, f"sweep_{scan}.csv"), main_rows,
                   ["param_value", "policy", "sum_c_mean", "c_min_ok", "reward", "n_steps"])
        _write_csv(os.path.join(out_dir, f"sweep_{scan}_summary.csv"), summary_rows)
        _write_csv(os.path.join(out_dir, f"sweep_{scan}_per_seed.csv"), per_seed_rows)
        # 每点排序
        rank_rows = []
        for val in SCAN_SPECS[scan]["values"]:
            rs = sorted([r for r in rows if abs(r["param_value"] - val) < 1e-12],
                        key=lambda r: -r["agg"]["sum_c_mean"])
            rank_rows.append({"param_value": val,
                              "ranking": " > ".join(r["policy"] for r in rs),
                              "rsma_plus_over_sdma_pct": float(
                                  next(r["agg"]["sum_c_mean"] for r in rs if r["policy"] == "PSCom-RSMA+") /
                                  next(r["agg"]["sum_c_mean"] for r in rs if r["policy"] == "PSCom-SDMA") * 100 - 100),
                              "noma_over_sdma_pct": float(
                                  next(r["agg"]["sum_c_mean"] for r in rs if r["policy"] == "PSCom-NOMA") /
                                  next(r["agg"]["sum_c_mean"] for r in rs if r["policy"] == "PSCom-SDMA") * 100 - 100)})
        _write_csv(os.path.join(out_dir, f"sweep_{scan}_ranking.csv"), rank_rows)
        print(f"[scan] {scan}:")
        for rr in rank_rows:
            print(f"  {rr['param_value']:.6g}: {rr['ranking']}  "
                  f"(R+/SDMA {rr['rsma_plus_over_sdma_pct']:+.2f}%, NOMA/SDMA {rr['noma_over_sdma_pct']:+.2f}%)")
        if scan == "bandwidth":
            # 默认 B=10 与 rollout 一致性
            pass
    with open(os.path.join(out_dir, "scan_info.json"), "w", encoding="utf-8") as f:
        json.dump({"scans": scans, "seeds": seeds, "episodes": args.episodes,
                   "n_tasks": len(tasks), "elapsed_s": float(time.time() - t0),
                   "note": "修复后策略的标量 MRT 扫描（env rollout，480 步/点/线）；"
                           "带宽扫描同时改 env.p.B_hz 与 channel.bw_hz；噪声扫描乘 channel.n0_w_per_hz。"},
                  f, ensure_ascii=False, indent=2)
    return results


# ---------------------------------------------------------------------------
# E2. 补：PSCom-RSMA(0.2) 的真-h MRT-realized（同 h / 同 ρ / 同 P_tx；无 W-opt）
# ---------------------------------------------------------------------------
def stage_mrt_extra(args):
    out_dir = _out_dir(args)
    cache_path = os.path.join(out_dir, "cache.npz")
    d = dict(np.load(cache_path))
    p = ZhaoParams(M=int(ZHAO_M))
    rows = []
    for i in range(len(d["gamma0"])):
        g = np.asarray(d["gamma0"][i], dtype=float)
        h = np.asarray(d["h"][i], dtype=complex)
        rho = np.asarray(d["rho_rsma02"][i], dtype=float)
        m = zb.mrt_realized(g, h, rho, rho_c=0.2, params=p)
        rows.append({"policy": "PSCom-RSMA(0.2)", "step": int(d["step"][i]),
                     "seed": int(d["seed"][i]), "episode": int(d["episode"][i]),
                     "t": int(d["t"][i]),
                     "scalar_sum_c_bps": float(d["sum_rsma02_scalar_bps"][i]),
                     "mrt_realized_sum_c_bps": float(m["sum_c"]),
                     "mrt_realized_feasible": bool(m["feasible"]),
                     "mrt_realized_c_min_ok": bool(m["c_min_ok"]),
                     "mrt_target": int(m.get("mrt_target", -1)),
                     "mrt_p_c_w": float(m.get("p_c", 0.0)),
                     "mrt_power_w": float(m.get("power_used", 0.0))})
    _write_csv(os.path.join(out_dir, "mrt_realized_rsma02_steps.csv"), rows)
    mrt = np.array([r["mrt_realized_sum_c_bps"] for r in rows])
    sc = np.array([r["scalar_sum_c_bps"] for r in rows])
    seeds = sorted(set(r["seed"] for r in rows))
    seed_means = [float(np.mean([r["mrt_realized_sum_c_bps"] for r in rows if r["seed"] == sd])) for sd in seeds]
    print(f"[mrt_extra] PSCom-RSMA(0.2) MRT-realized mean={mrt.mean()/1e6:.2f} Mbps "
          f"± seed std {np.std(seed_means, ddof=1)/1e6:.2f}; "
          f"feasible={np.mean([r['mrt_realized_feasible'] for r in rows]):.3f}; "
          f"cmin_ok={np.mean([r['mrt_realized_c_min_ok'] for r in rows]):.3f}; "
          f"ratio/MRT-realized over scalar={mrt.mean()/sc.mean():.4f}")
    with open(os.path.join(out_dir, "mrt_realized_rsma02_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"n": len(rows), "mean_bps": float(mrt.mean()),
                   "seed_std_bps": float(np.std(seed_means, ddof=1)),
                   "feasible_rate": float(np.mean([r["mrt_realized_feasible"] for r in rows])),
                   "c_min_ok_rate": float(np.mean([r["mrt_realized_c_min_ok"] for r in rows])),
                   "ratio_over_scalar": float(mrt.mean() / sc.mean())},
                  f, ensure_ascii=False, indent=2)
    return rows


# ---------------------------------------------------------------------------
# F. 小预算核对：4×300 主结果 vs 8×600（均匀抽样 8 步，三方案）
# ---------------------------------------------------------------------------
def stage_budget(args):
    out_dir = _out_dir(args)
    cache_path = os.path.join(out_dir, "cache.npz")
    bench_path = os.path.join(out_dir, "bench.csv")
    bench = _read_bench(bench_path)
    with np.load(cache_path) as d:
        n_total = int(d["gamma0"].shape[0])
    n = int(args.budget_n)
    sel = sorted(set(int(round(i * (n_total - 1) / max(n - 1, 1))) for i in range(n)))
    methods = [m for m in args.methods.split(",") if m]
    tasks = [(m, [st], args.budget_restarts, args.budget_iters)
             for m in methods for st in sel]
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_load_cache,
                             initargs=(cache_path,)) as ex:
        for method, out in ex.map(_worker, tasks):
            rows.extend(out)
    rec = {(r["method"], int(r["step"])): r for r in bench}
    out_rows = []
    for r in rows:
        m = r["method"]; st = int(r["step"])
        rr = rec.get((m, st))
        if rr is None:
            continue
        out_rows.append({
            "method": m, "step": st, "seed": r["seed"],
            "recorded_4x300_bps": float(rr["wopt_sum_c_bps"]),
            "full_8x600_bps": float(r["wopt_sum_c_bps"]),
            "ratio_full_over_recorded": float(r["wopt_sum_c_bps"]) / float(rr["wopt_sum_c_bps"]),
            "rel_diff": (float(r["wopt_sum_c_bps"]) - float(rr["wopt_sum_c_bps"])) / float(rr["wopt_sum_c_bps"]),
            "recorded_feasible": bool(rr["wopt_feasible"]), "full_feasible": bool(r["wopt_feasible"]),
            "recorded_c_min_ok": bool(rr["wopt_c_min_ok"]), "full_c_min_ok": bool(r["wopt_c_min_ok"]),
        })
    out_rows.sort(key=lambda x: (x["method"], x["step"]))
    _write_csv(os.path.join(out_dir, "budget_check.csv"), out_rows)
    print(f"[budget] n={len(out_rows)} steps={sel} elapsed={time.time()-t0:.1f}s")
    for m in methods:
        sub = [r for r in out_rows if r["method"] == m]
        if not sub:
            continue
        ratio = np.array([r["ratio_full_over_recorded"] for r in sub])
        rel = np.array([r["rel_diff"] for r in sub])
        print(f"  {m:<18s} full/recorded mean={ratio.mean():.4f} min={ratio.min():.4f} "
              f"max={ratio.max():.4f} mean_abs_rel={np.mean(np.abs(rel)):.4f}")
    with open(os.path.join(out_dir, "budget_info.json"), "w", encoding="utf-8") as f:
        json.dump({"steps": sel, "recorded_budget": "4x300",
                   "full_budget": f"{args.budget_restarts}x{args.budget_iters}",
                   "per_method": {m: {"n": len([r for r in out_rows if r["method"] == m]),
                                      "mean_ratio": float(np.mean([r["ratio_full_over_recorded"] for r in out_rows if r["method"] == m])),
                                      "min_ratio": float(np.min([r["ratio_full_over_recorded"] for r in out_rows if r["method"] == m])),
                                      "max_ratio": float(np.max([r["ratio_full_over_recorded"] for r in out_rows if r["method"] == m]))}
                                   for m in methods}},
                  f, ensure_ascii=False, indent=2)
    return out_rows


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prep", "rollout", "run", "summarize", "scan", "budget", "mrt_extra", "all"],
                    default="all")
    ap.add_argument("--tag", default="zhao_orig_fixed")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--n-restarts", type=int, default=4)
    ap.add_argument("--n-iter", type=int, default=300)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--methods", default=",".join(WOPT_METHODS))
    ap.add_argument("--scans", default="bandwidth,noise")
    ap.add_argument("--budget-n", type=int, default=8)
    ap.add_argument("--budget-restarts", type=int, default=8)
    ap.add_argument("--budget-iters", type=int, default=600)
    args = ap.parse_args()
    os.makedirs(_out_dir(args), exist_ok=True)
    t0 = time.time()
    if args.stage in ("prep", "all"):
        stage_prep(args)
    if args.stage in ("rollout", "all"):
        stage_rollout(args)
    if args.stage in ("run", "all"):
        stage_run(args)
    if args.stage in ("summarize", "all"):
        stage_summarize(args)
    if args.stage == "scan":
        stage_scan(args)
    if args.stage == "budget":
        stage_budget(args)
    if args.stage == "mrt_extra":
        stage_mrt_extra(args)
    print(f"[done] stage={args.stage} total elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
