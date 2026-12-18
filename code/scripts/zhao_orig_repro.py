# -*- coding: utf-8 -*-
"""zhao_orig_repro.py —— 在 Zhao 2025 §IV 原仿真设置下复跑 4 类单变量扫描。

目的：回答"把信道换成 Zhao 原文设置（K=4、M=8、Pmax=30 dBm、B=10 MHz、
128.1+37.6·lg d、阴影 4 dB、d~U(50,500) m、静态 block fading）后，我们的
实现能否复现原文 Fig.8 的排序 PSCom-RSMA > PSCom-NOMA > PSCom-SDMA？"

与 `zhao_sweep_zhao.py` 的机制逐项相同（只换信道 + K/M/Pmax）：
    · 4 seeds（2000–2003）× 4 episodes × 30 step = 480 step/策略/点；
    · repair_cmin=True（解析线）；每条线每 seed 新建 env（同 seed 同信道实现，
      跨策略配对）；episode 内连续 step，episode 间 reset 重新撒点；
    · 单变量扫描：
        p0         {0.001,0.002,0.005,0.01,0.02,0.05} W（默认 0.005）
        Pmax       10–40 dBm，5 dBm 步长 → {0.01,...,10} W（默认 1 W = 30 dBm）
        bandwidth  {5,10,20,40} MHz（默认 10；同时改 env.p.B_hz 与 channel.bw_hz）
        noise      {0.5,1,2,4} × 默认噪声（默认 1；乘 channel.n0_w_per_hz）
    · 5 条可运行线（DDPG-24k 因 K=8→4 维度不兼容，zero-shot 不可用，省略并记证）：
        PSCom-RSMA+        = PSComRSMAPlusBoundaryPolicy（候选 pc ∈ {0, .05,.1,.2,.3,.4,.5}，
                             明确**含 p_c=0 边界**；选中 pc=0 时按 SDMA 同法 pin env 映射）
        PSCom-RSMA(0.2)    = zhao_bench.ZhaoCoordPolicy（固定 pc=0.2）
        PSCom-SDMA         = src.zhao_baselines.PSComSDMAPolicy
        PSCom-NOMA         = src.zhao_baselines.PSComNOMAPolicy
        Non-semantic-RSMA  = src.zhao_baselines.NonSemanticRSMAPolicy
    · 额外诊断（不进入 5 线主表）：
        - gamma0_summary.json / gamma0_per_episode.csv：γ0 分布（64 用户抽 & 16 次
          episode 的最小 γ0）；
        - boundary_pc_choice.csv：RSMA+ 每点 480 拍选中的 pc 计数/回退；
        - pc_profile_default.csv：默认点逐 episode 的 solve_coord 规划值 vs pc
          （pc∈{0,.05,...,.9,.95,.99,1}，规划口径，不编码）；
        - wide_pc_diag.csv：默认点"宽 pc + 选中后 pin env 映射"诊断线（pc 候选到 .95），
          用于量化主 RSMA+ 被 pc 网格/动作空间上限 0.5/0.5725 截断的损失；
        - default_consistency.json：默认点在 4 个扫描中应逐位一致；
        - ddpg_probe.json：全部 DDPG ckpt 的 obs_dim/act_dim 与 K=4 需求对照。

用法（在 code/ 下）：
    python scripts/zhao_orig_repro.py --workers 8
    python scripts/zhao_orig_repro.py --scans p0 --seeds 1 --episodes 1 \
        --tag zhao_orig_setting_smoke --no-wide-diag     # smoke
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src import load_config  # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
from src.zhao_channel import (  # noqa: E402
    ZhaoChannel, ZHAO_K, ZHAO_M, ZHAO_B_HZ, ZHAO_PMAX_W,
    ZHAO_D_MIN_M, ZHAO_D_MAX_M, ZHAO_SHADOW_STD_DB,
    ZHAO_PL_CONST_DB, ZHAO_PL_SLOPE_DB,
)
from src.zhao_baselines import (  # noqa: E402
    NonSemanticRSMAPolicy, PSComNOMAPolicy, PSComSDMAPolicy,
)
from src.zhao_rsmaplus import PSComRSMAPlusBoundaryPolicy  # noqa: E402
from zhao_bench import ZhaoCoordPolicy, EvenPolicy, _encode_solver_action  # noqa: E402
import zhao_sweep_zhao as sw  # noqa: E402

# 主表 5 线（DDPG-24k 不可用，详见 ddpg_probe.json；在报告中写清）
POLICY_ORDER = [
    "PSCom-RSMA+", "PSCom-RSMA(0.2)", "PSCom-SDMA", "PSCom-NOMA",
    "Non-semantic-RSMA",
]
REQUIRED_FIELDS = ["param_value", "policy", "sum_c_mean", "c_min_ok", "reward", "n_steps"]
DEFAULT_SEEDS = [2000, 2001, 2002, 2003]
DEFAULT_EPISODES = 4
DEFAULT_EPISODE_LEN = 30
SPEED_KMH = 0.0                      # 静态 block fading；speed 被 ZhaoChannel 忽略

# Pmax：10–40 dBm，5 dBm 步长（0.01–10 W；默认 30 dBm=1 W）
PMAX_DBM = [10, 15, 20, 25, 30, 35, 40]
PMAX_VALUES = [float(10.0 ** (x / 10.0) / 1000.0) for x in PMAX_DBM]

SCAN_SPECS = {
    "p0": {
        "values": [0.001, 0.002, 0.005, 0.01, 0.02, 0.05],
        "default": 0.005,
        "overrides": lambda v: {"p0": float(v)},
        "env_setup": None,
        "unit": "W",
    },
    "pmax": {
        "values": PMAX_VALUES,
        "default": 1.0,
        "overrides": lambda v: {"P_max": float(v)},
        "env_setup": None,
        "unit": "W",
    },
    "bandwidth": {
        "values": [5.0, 10.0, 20.0, 40.0],
        "default": 10.0,
        "overrides": lambda v: {"B_hz": float(v) * 1e6},
        "env_setup": "bandwidth",
        "unit": "MHz",
    },
    "noise": {
        "values": [0.5, 1.0, 2.0, 4.0],
        "default": 1.0,
        "overrides": lambda v: {},
        "env_setup": "noise",
        "unit": "x",
    },
}


# ---------------------------------------------------------------------------
# 环境构造（唯一的差别：ZhaoChannel + env.p.M=8 + Pmax/B 默认取 Zhao 原设置）
# ---------------------------------------------------------------------------
def _new_env_zhao(cfg, seed, overrides, env_setup, value, repair_cmin):
    env = ZhaoSemanticEnv(cfg, seed=seed)            # 建骨架 + 取 rng
    env.channel = ZhaoChannel(cfg, env.rng)          # 换 Zhao §IV 信道（同一 rng）
    env.p.M = int(ZHAO_M)                            # 1/M 干扰口径与 MRT 阵增益同为 8
    env.p.B_hz = float(ZHAO_B_HZ)                    # 10 MHz（Zhao 原文默认）
    env.p.P_max = float(ZHAO_PMAX_W)                 # 30 dBm = 1 W
    env.p.repair_cmin = bool(repair_cmin)
    for k, v in (overrides or {}).items():
        setattr(env.p, k, v)
    env.p.M = int(ZHAO_M)                            # 防止 override 覆盖 M
    if env_setup == "bandwidth":
        env.channel.bw_hz = float(value) * 1e6
        env.channel.noise_w = env.channel.n0_w_per_hz * env.channel.bw_hz
    elif env_setup == "noise":
        env.channel.n0_w_per_hz = env.channel.n0_w_per_hz * float(value)
        env.channel.noise_w = env.channel.n0_w_per_hz * env.channel.bw_hz
    return env


def evaluate_policy_zhao(policy, cfg, seeds, episodes, overrides,
                         env_setup=None, value=None):
    """与 zhao_sweep_zhao.evaluate_policy 同循环（复用其 _new_rec/_collect_step/_finish_rec）。"""
    all_rec = sw._new_rec()
    per_seed_rows = []
    for seed in seeds:
        env = _new_env_zhao(cfg, seed, overrides, env_setup, value, repair_cmin=True)
        rec = sw._new_rec()
        for _ in range(episodes):
            obs = env.reset(ZHAO_K, SPEED_KMH)
            policy.reset()
            while True:
                a = policy.act(obs, env)
                obs, r, done, info = env.step(a)
                sw._collect_step(env, info, rec)
                sw._collect_step(env, info, all_rec)
                if done:
                    break
        per_seed_rows.append({
            "seed": int(seed),
            "sum_c_mean": float(np.mean(rec["sums"])),
            "c_min_ok": float(np.mean(rec["oks"])),
            "reward": float(np.mean(rec["rews"])),
            "n_steps": int(len(rec["sums"])),
            "power_mean": float(np.mean(rec["pows"])),
            "p_comp_share_mean": float(np.mean(rec["pshares"])),
        })
    agg = sw._finish_rec(all_rec, len(all_rec["sums"]), len(seeds), per_seed_rows)
    return agg, per_seed_rows


def _make_policy(label):
    if label == "PSCom-RSMA+":
        return PSComRSMAPlusBoundaryPolicy()          # 含 p_c=0 边界
    if label == "PSCom-RSMA(0.2)":
        return ZhaoCoordPolicy()                      # 固定 p_c=0.2
    if label == "PSCom-SDMA":
        return PSComSDMAPolicy()
    if label == "PSCom-NOMA":
        return PSComNOMAPolicy()
    if label == "Non-semantic-RSMA":
        return NonSemanticRSMAPolicy()
    raise ValueError(label)


# ---------------------------------------------------------------------------
# 诊断：RSMA+ 选中 pc 的计数
# ---------------------------------------------------------------------------
PC_GRID_ALL = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]


def _pc_choice_from_policy(pol):
    sel = [None if x is None else float(x) for x in pol.pc_selected]
    cnt = collections.Counter(sel)
    out = {"n_steps": len(sel), "fallback_count": int(pol.fallback_count)}
    for g in PC_GRID_ALL:
        key = "n_pc%03d" % int(round(g * 100))
        out[key] = int(cnt.get(g, 0))
    out["n_none"] = int(cnt.get(None, 0))
    fc = getattr(pol, "feasible_pc_counts", [])
    out["mean_feasible_pc"] = float(np.mean(fc)) if len(fc) else float("nan")
    out["pc0_selected"] = int(getattr(pol, "pc0_selected", 0))
    # 通用直方图（含宽 pc 诊断里 >0.5 的取值）；CSV 只取上面固定列，JSON 保留它
    out["selected_hist"] = {
        ("None" if k is None else f"{k:g}"): int(v)
        for k, v in sorted(cnt.items(), key=lambda kv: (kv[0] is None, kv[0] or 0.0))
    }
    return out


# ---------------------------------------------------------------------------
# 诊断：宽 pc 候选 + 任意 pc 都能精确编码（选中后 pin env 映射）
# ---------------------------------------------------------------------------
WIDE_PC_GRID = tuple(round(0.05 * i, 2) for i in range(1, 20))   # 0.05 … 0.95


class WidePCPSComRSMAPolicy(PSComRSMAPlusBoundaryPolicy):
    """默认点诊断线：pc 网格扩到 {0, .05, …, .95}，选中后把 env p_c 映射
    pin 到 target±1e-4（与 SDMA/NOMA 同一做法），从而绕开默认动作空间
    [0.0475,0.5725] 与 RSMA+ 网格 ≤0.5 的限制。仅用于回答 'p_c 最优是多少'。"""

    name = "PSCom-RSMA+(宽p_c诊断)"

    def __init__(self, pc_grid=WIDE_PC_GRID):
        super().__init__(pc_grid=pc_grid)

    def act(self, obs, env):
        if not hasattr(env, "_zhao_rsmaplus_orig_pc"):
            env._zhao_rsmaplus_orig_pc = (float(env.rho_c_min), float(env.rho_c_max))
        g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
        best = None
        best_pc = None
        n_feasible = 0
        for pc in (0.0,) + self.pc_grid:
            sol = env.p.solve_coord(g0, rho_c=float(pc))
            if sol is None:
                continue
            n_feasible += 1
            if best is None or float(sol["sum_c"]) > float(best["sum_c"]):
                best = sol
                best_pc = float(pc)
        self.feasible_pc_counts.append(n_feasible)
        if best is None:
            env.rho_c_min, env.rho_c_max = env._zhao_rsmaplus_orig_pc
            self.fallback_count += 1
            self.pc_selected.append(None)
            return EvenPolicy().act(obs, env)
        env.rho_c_min = best_pc - 1e-4
        env.rho_c_max = best_pc + 1e-4
        if best_pc == 0.0:
            self.pc0_selected += 1
        sol = dict(best)
        sol["p_c_frac"] = float(best_pc)
        self.pc_selected.append(float(best_pc))
        return _encode_solver_action(env, sol, rho_c=float(best_pc))


# ---------------------------------------------------------------------------
# 诊断：γ0 分布（4 seed × 4 episode × K=4；与评测同 seed 序列 → 同一批信道）
# ---------------------------------------------------------------------------
def gamma0_diag(cfg, seeds, episodes):
    rows = []
    vals, mins = [], []
    for seed in seeds:
        env = _new_env_zhao(cfg, seed, {}, None, None, True)
        for ep in range(episodes):
            env.reset(ZHAO_K, SPEED_KMH)
            g = env.channel.snr_linear(1.0)
            d = np.linalg.norm(env.channel.pos, axis=1)
            vals.extend(g.tolist())
            mins.append(float(np.min(g)))
            rows.append({
                "seed": int(seed), "episode": int(ep),
                "g0_db_mean": float(10 * np.log10(np.mean(g))),
                "g0_db_min": float(10 * np.log10(np.min(g))),
                "g0_db_max": float(10 * np.log10(np.max(g))),
                **{f"g0_db_k{k}": float(10 * np.log10(g[k])) for k in range(ZHAO_K)},
                **{f"d_m_k{k}": float(d[k]) for k in range(ZHAO_K)},
                **{f"shadow_db_k{k}": float(env.channel.shadow_db[k]) for k in range(ZHAO_K)},
            })
    vals = np.asarray(vals, dtype=float)
    mins = np.asarray(mins, dtype=float)
    qs = [0, 5, 25, 50, 75, 95, 100]

    def _stats(a):
        db = 10 * np.log10(a)
        out = {"n": int(len(a)), "linear_min": float(np.min(a)),
               "linear_mean": float(np.mean(a)), "linear_max": float(np.max(a)),
               "db_mean_linear": float(10 * np.log10(np.mean(a))),
               "db_geo_mean": float(np.mean(db))}
        for q in qs:
            out[f"db_p{q}"] = float(np.percentile(db, q))
        return out

    return rows, {"user_gamma0": _stats(vals), "episode_min_gamma0": _stats(mins)}


# ---------------------------------------------------------------------------
# 诊断：默认点 pc 规划剖面（solve_coord 规划值，不经过 env 编码）
# ---------------------------------------------------------------------------
PC_PROFILE = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70,
              0.80, 0.90, 0.95, 0.99, 1.0]


def pc_profile_diag(cfg, seeds, episodes):
    rows = []
    for seed in seeds:
        env = _new_env_zhao(cfg, seed, {}, None, None, True)
        for ep in range(episodes):
            env.reset(ZHAO_K, SPEED_KMH)
            g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
            sums = []
            for pc in PC_PROFILE:
                sol = env.p.solve_coord(g0, rho_c=float(pc))
                sums.append(float("nan") if sol is None else float(sol["sum_c"]))
            arr = np.asarray(sums, dtype=float)
            best_i = int(np.nanargmax(arr))
            row = {"seed": int(seed), "episode": int(ep),
                   "g0_db_min": float(10 * np.log10(np.min(g0))),
                   "best_pc_profile": float(PC_PROFILE[best_i]),
                   "best_sum_c_profile": float(arr[best_i])}
            for pc, s in zip(PC_PROFILE, sums):
                row[f"sum_c_pc{int(round(pc * 100)):03d}"] = float(s)
            rows.append(row)
    # 汇总：每个 pc 的均值；最优 pc 的直方图
    arr = np.array([[r[f"sum_c_pc{int(round(pc * 100)):03d}"] for pc in PC_PROFILE]
                    for r in rows], dtype=float)
    mean_by_pc = {f"{pc:.2f}": float(np.nanmean(arr[:, i])) for i, pc in enumerate(PC_PROFILE)}
    best_pcs = [r["best_pc_profile"] for r in rows]
    hist = {f"{pc:.2f}": int(best_pcs.count(pc)) for pc in PC_PROFILE}
    summary = {
        "n_episodes": len(rows),
        "profile_pc": PC_PROFILE,
        "mean_sum_c_by_pc": mean_by_pc,
        "best_pc_hist": hist,
        "mean_best_sum_c": float(np.mean([r["best_sum_c_profile"] for r in rows])),
        "mean_sum_c_at_pc0": float(np.nanmean(arr[:, 0])),
        "mean_sum_c_at_pc050": float(np.nanmean(arr[:, PC_PROFILE.index(0.50)])),
        "mean_sum_c_at_pc090": float(np.nanmean(arr[:, PC_PROFILE.index(0.90)])),
        "mean_sum_c_at_pc100": float(np.nanmean(arr[:, PC_PROFILE.index(1.0)])),
    }
    return rows, summary


# ---------------------------------------------------------------------------
# 诊断：DDPG ckpt 维度探测（K=8 权重对 K=4 不可 zero-shot）
# ---------------------------------------------------------------------------
def ddpg_probe():
    try:
        import torch
    except Exception as e:  # pragma: no cover
        return {"included": False, "reason": f"torch import failed: {e}"}
    ckpts = sorted(glob.glob(os.path.join(ROOT, "checkpoints", "zhao_ddpg*", "agent.pt")))
    rows = []
    for c in ckpts:
        try:
            sd = torch.load(c, map_location="cpu", weights_only=False)
            rows.append({"ckpt": os.path.relpath(c, ROOT),
                         "obs_dim": int(sd.get("obs_dim", -1)),
                         "act_dim": int(sd.get("act_dim", -1))})
        except Exception as e:
            rows.append({"ckpt": os.path.relpath(c, ROOT), "error": str(e)})
    need_obs, need_act = 3 * ZHAO_K + 3, 2 * ZHAO_K + 1
    compatible = [r for r in rows if r.get("obs_dim") == need_obs and r.get("act_dim") == need_act]
    return {
        "included": bool(compatible),
        "reason": ("无可用的 K=4 zero-shot 权重：全部 DDPG ckpt 的 obs_dim=27/act_dim=17 "
                   "或 25（K=8 训练），K=4 需 obs_dim=15/act_dim=9；且信道/γ0 分布已变。"
                   if not compatible else "发现 K=4 兼容 ckpt（需人工确认来源）"),
        "needed_for_K4": {"obs_dim": need_obs, "act_dim": need_act},
        "n_ckpts": len(rows),
        "ckpts": rows,
    }


# ---------------------------------------------------------------------------
# 单个 (scan, value, label) 任务
# ---------------------------------------------------------------------------
def _run_task(task):
    scan, val, label, seeds, episodes = task
    spec = SCAN_SPECS[scan]
    cfg = load_config()
    pol = _make_policy(label)
    t0 = time.time()
    agg, ps = evaluate_policy_zhao(pol, cfg, seeds, episodes,
                                   overrides=spec["overrides"](val),
                                   env_setup=spec["env_setup"], value=val)
    diag = _pc_choice_from_policy(pol) if isinstance(pol, PSComRSMAPlusBoundaryPolicy) else None
    return {"scan": scan, "param_value": float(val), "policy": label,
            "agg": agg, "per_seed": ps, "pc_choice": diag,
            "elapsed_s": float(time.time() - t0)}


def _run_wide_diag(task):
    seeds, episodes = task
    cfg = load_config()
    pol = WidePCPSComRSMAPolicy()
    t0 = time.time()
    agg, ps = evaluate_policy_zhao(pol, cfg, seeds, episodes,
                                   overrides={}, env_setup=None, value=None)
    return {"agg": agg, "per_seed": ps, "pc_choice": _pc_choice_from_policy(pol),
            "elapsed_s": float(time.time() - t0),
            "pc_grid": [0.0] + list(WIDE_PC_GRID)}


# ---------------------------------------------------------------------------
# 落盘工具
# ---------------------------------------------------------------------------
def _write_csv(path, fields, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _fmt(v, nd=4):
    try:
        x = float(v)
    except Exception:
        return str(v)
    if not np.isfinite(x):
        return "nan"
    return f"{x:.{nd}f}"


def write_summary_md(out_dir, scan_rows, scans, seeds, episodes, gamma, pc_profile,
                     wide, ddpg_info, consistency):
    """生成 results/<tag>/summary.md（自动表；正式文档另见 docs/）。"""
    L = []
    L.append("# Zhao 原设置复现 —— 结果 summary（自动生成）\n")
    L.append(f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    L.append(f"- 设置：K={ZHAO_K}，M={ZHAO_M}，Pmax=30 dBm=1 W，B=10 MHz，"
             f"PL=128.1+37.6·log10(d_km)，shadow σ=4 dB，d~U(50,500) m，静态 block fading")
    _n0b = 10.0 ** ((-174 + 7 - 30) / 10.0) * 10e6
    L.append(f"- 噪声：N0=−174 dBm/Hz、NF=7 dB；B=10 MHz 时 N0B={_n0b:.3e} W")
    L.append(f"- 协议：seeds={seeds}，{episodes} episode/seed，30 step/episode，repair_cmin=True；"
             f"每点 {len(seeds)*episodes*DEFAULT_EPISODE_LEN} step/策略。")
    L.append(f"- 线：{', '.join(POLICY_ORDER)}（DDPG-24k 省略：{ddpg_info.get('reason','')}）\n")

    # default point consistency
    L.append("## 0. 默认点跨扫描一致性\n")
    L.append(f"`default_consistency.json`: status = **{consistency['status']}**，"
             f"max_abs_diff = {consistency.get('max_abs_diff', float('nan')):.3e}\n")

    # default ranking (take the first scan's default point)
    base_scan = scans[0]
    base_default = SCAN_SPECS[base_scan]["default"]
    L.append(f"## 1. 默认点排序（取 `{base_scan}` 扫描的默认点；4 扫描默认点应一致）\n")
    L.append("| 排名 | 策略 | Σc (bps) | Σc (×10⁷) | c_min_ok | reward |")
    L.append("|---:|---|---:|---:|---:|---:|")
    rows0 = [r for r in scan_rows[base_scan] if abs(r["param_value"] - base_default) < 1e-12]
    rows0 = sorted(rows0, key=lambda r: -r["sum_c_mean"])
    for i, r in enumerate(rows0, 1):
        L.append(f"| {i} | {r['policy']} | {r['sum_c_mean']:.3f} | {r['sum_c_mean']/1e7:.4f} | "
                 f"{r['c_min_ok']:.4f} | {r['reward']:+.4f} |")
    L.append("")

    # per scan tables
    for si, scan in enumerate(scans, 2):
        spec = SCAN_SPECS[scan]
        L.append(f"## {si}. 扫描 `{scan}`（单位 {spec['unit']}）\n")
        vals = spec["values"]
        pols = POLICY_ORDER
        L.append("**Σc（×10⁷ bps，均值 ± seed std，n=%d）**\n" % len(seeds))
        L.append("| " + scan + " | " + " | ".join(pols) + " |")
        L.append("|---:|" + "---:|" * len(pols))
        for v in vals:
            cells = []
            for p in pols:
                hit = [r for r in scan_rows[scan]
                       if abs(r["param_value"] - v) < 1e-12 and r["policy"] == p]
                cells.append(f"{hit[0]['sum_c_mean']/1e7:.4f} ± {hit[0]['sum_c_seed_std']/1e7:.4f}"
                             if hit else "—")
            label = f"{v:.4g}"
            if sub := (f"（{10*np.log10(1000*v):.0f} dBm）" if scan == "pmax" else ""):
                label += sub
            L.append(f"| {label} | " + " | ".join(cells) + " |")
        L.append("")
        L.append("**每点排序（Σc 降序）**\n")
        L.append("| " + scan + " | 排序（Σc 降序） |")
        L.append("|---:|---|")
        for v in vals:
            rs = [r for r in scan_rows[scan] if abs(r["param_value"] - v) < 1e-12]
            rs = sorted(rs, key=lambda r: -r["sum_c_mean"])
            L.append(f"| {v:.4g} | " + " > ".join(r["policy"] for r in rs) + " |")
        L.append("")

    # pc choice
    L.append("## 6. RSMA+（含 p_c=0 边界）每点 pc 选择\n")
    L.append("| scan | param_value | 选 pc=0 | pc=0.05 | 0.10 | 0.20 | 0.30 | 0.40 | 0.50 | 回退 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for scan in scans:
        for v in SCAN_SPECS[scan]["values"]:
            hit = [r for r in scan_rows[scan]
                   if abs(r["param_value"] - v) < 1e-12 and r["policy"] == "PSCom-RSMA+"]
            if not hit or not hit[0].get("pc_choice"):
                continue
            d = hit[0]["pc_choice"]
            L.append(f"| {scan} | {v:.4g} | {d['n_pc000']} | {d['n_pc005']} | {d['n_pc010']} | "
                     f"{d['n_pc020']} | {d['n_pc030']} | {d['n_pc040']} | {d['n_pc050']} | "
                     f"{d['fallback_count']} |")
    L.append("")

    # gamma0
    u, m = gamma["user_gamma0"], gamma["episode_min_gamma0"]
    L.append("## 7. γ0 分布（1 W、独占全带宽口径）\n")
    L.append("| 对象 | n | min | p5 | p25 | p50 | p75 | p95 | max |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, s in (("全部用户 γ0 (dB)", u), ("每 episode 最弱用户 γ0 (dB)", m)):
        L.append(f"| {name} | {s['n']} | {s['db_p0']:.2f} | {s['db_p5']:.2f} | {s['db_p25']:.2f} | "
                 f"{s['db_p50']:.2f} | {s['db_p75']:.2f} | {s['db_p95']:.2f} | {s['db_p100']:.2f} |")
    L.append("")
    L.append(f"线性 γ0：用户 min={u['linear_min']:.3g}, mean={u['linear_mean']:.3g}, "
             f"max={u['linear_max']:.3g}；每 episode 最小 γ0 的线性均值={m['linear_mean']:.3g}。\n")

    # pc profile + wide diag
    L.append("## 8. 默认点 p_c 规划剖面 & 宽 p_c 诊断\n")
    L.append(f"- 规划剖面（{pc_profile['n_episodes']} 个 episode，`solve_coord` 未编码值）："
             f"最优 pc 均值 {pc_profile['mean_best_sum_c']/1e7:.4f}×10⁷；"
             f"pc=0 时 {pc_profile['mean_sum_c_at_pc0']/1e7:.4f}×10⁷；"
             f"pc=0.5 时 {pc_profile['mean_sum_c_at_pc050']/1e7:.4f}×10⁷；"
             f"pc=0.9 时 {pc_profile['mean_sum_c_at_pc090']/1e7:.4f}×10⁷；"
             f"pc=1.0 时 {pc_profile['mean_sum_c_at_pc100']/1e7:.4f}×10⁷。")
    L.append(f"- 最优 pc（剖面网格）直方图：{pc_profile['best_pc_hist']}")
    if wide:
        w = wide["agg"]
        L.append(f"- 宽 pc 诊断线（pc∈{{0,.05,…,95}} 且选中后 pin env 映射，zero-shot 无 repair 差异）："
                 f"Σc={w['sum_c_mean']:.1f}（{w['sum_c_mean']/1e7:.4f}×10⁷），"
                 f"c_min_ok={w['c_min_ok']:.4f}；pc 选择直方图：{wide['pc_choice'].get('selected_hist')}")
        plus0 = [r for r in rows0 if r["policy"] == "PSCom-RSMA+"]
        if plus0:
            L.append("  - 对比：同一默认点主 RSMA+（pc≤0.5）="
                     f"{plus0[0]['sum_c_mean']:.1f}。")
    L.append("")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=2000)
    ap.add_argument("--scans", default="p0,pmax,bandwidth,noise")
    ap.add_argument("--tag", default="zhao_orig_setting")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--no-wide-diag", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    seeds = [args.seed_base + i for i in range(args.seeds)]
    episodes = int(args.episodes)
    scans = [s.strip() for s in args.scans.split(",") if s.strip()]
    for s in scans:
        if s not in SCAN_SPECS:
            raise SystemExit(f"unknown scan: {s}")
    out_dir = os.path.join(ROOT, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    print(f"[zhao_orig] tag={args.tag} K={ZHAO_K} M={ZHAO_M} Pmax=30dBm B=10MHz "
          f"d~U({ZHAO_D_MIN_M:.0f},{ZHAO_D_MAX_M:.0f})m shadow={ZHAO_SHADOW_STD_DB:.0f}dB "
          f"seeds={seeds} episodes={episodes} repair=ON workers={args.workers}", flush=True)

    # ---- 任务列表（按 scan → value → policy 顺序）----
    tasks = []
    for scan in scans:
        for val in SCAN_SPECS[scan]["values"]:
            for label in POLICY_ORDER:
                tasks.append((scan, val, label, seeds, episodes))
    t0 = time.time()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(_run_task, tasks, chunksize=1))
    else:
        results = [_run_task(t) for t in tasks]
    print(f"[zhao_orig] main tasks {len(tasks)} done in {time.time()-t0:.1f}s", flush=True)

    # ---- 聚合/落盘 ----
    by_scan = {s: [] for s in scans}
    pc_rows = []
    for res in results:
        scan, val, label = res["scan"], res["param_value"], res["policy"]
        agg = res["agg"]
        main_row = {"param_value": val, "policy": label,
                    "sum_c_mean": agg["sum_c_mean"], "c_min_ok": agg["c_min_ok"],
                    "reward": agg["reward"], "n_steps": agg["n_steps"]}
        summary_row = {"param_value": val, "policy": label, **agg}
        pc_choice = res.get("pc_choice")
        if pc_choice:
            main_row["pc_choice"] = pc_choice
            summary_row["pc_choice"] = pc_choice
        by_scan[scan].append({**main_row, "_summary": summary_row,
                              "_per_seed": res["per_seed"], "_elapsed_s": res["elapsed_s"]})
        if pc_choice:
            pc_rows.append({"scan": scan, "param_value": val, **pc_choice})
        print(f"  [{scan}={val:.6g}] {label:19s} sum_c={agg['sum_c_mean']:.5e} "
              f"ok={agg['c_min_ok']:.4f} rew={agg['reward']:+.4f} "
              f"pcomp%={agg['p_comp_share_mean']:.4f} n={agg['n_steps']} ({res['elapsed_s']:.1f}s)", flush=True)

    scan_rows_main = {}
    for scan in scans:
        rows = by_scan[scan]
        main_rows = [{k: r[k] for k in REQUIRED_FIELDS} for r in rows]
        summary_rows = [r["_summary"] for r in rows]
        per_seed_rows = []
        for r in rows:
            for ps in r["_per_seed"]:
                per_seed_rows.append({"param_value": r["param_value"], "policy": r["policy"], **ps})
        _write_csv(os.path.join(out_dir, f"sweep_{scan}.csv"), REQUIRED_FIELDS, main_rows)
        _write_csv(os.path.join(out_dir, f"sweep_{scan}_per_seed.csv"),
                   ["param_value", "policy", "seed", "sum_c_mean", "c_min_ok", "reward",
                    "n_steps", "power_mean", "p_comp_share_mean"], per_seed_rows)
        _write_csv(os.path.join(out_dir, f"sweep_{scan}_summary.csv"),
                   ["param_value", "policy", "sum_c_mean", "sum_c_seed_std", "c_min_ok",
                    "c_min_ok_seed_std", "reward", "reward_seed_std", "power_mean",
                    "p_comp_share_mean", "n_steps", "n_seeds"], summary_rows)
        scan_rows_main[scan] = summary_rows
        print(f"[zhao_orig] wrote sweep_{scan}.csv ({len(main_rows)} rows)", flush=True)

    if pc_rows:
        fields = ["scan", "param_value", "n_steps", "fallback_count", "n_pc000", "n_pc005",
                  "n_pc010", "n_pc020", "n_pc030", "n_pc040", "n_pc050", "n_none",
                  "mean_feasible_pc", "pc0_selected"]
        _write_csv(os.path.join(out_dir, "boundary_pc_choice.csv"), fields, pc_rows)

    # ---- 默认点跨扫描一致性 ----
    consistency = {"status": "SKIP", "checks": []}
    defaults = {s: SCAN_SPECS[s]["default"] for s in scans}
    if len(scans) >= 2:
        max_diff = 0.0
        ok = True
        per_pol = {}
        for label in POLICY_ORDER:
            vals = []
            for s in scans:
                hit = [r for r in scan_rows_main[s]
                       if r["policy"] == label and abs(r["param_value"] - defaults[s]) < 1e-12]
                if hit:
                    vals.append(hit[0]["sum_c_mean"])
            if len(vals) >= 2:
                d = float(max(vals) - min(vals))
                per_pol[label] = d
                max_diff = max(max_diff, d)
                ok = ok and (d <= 1e-6 * max(1.0, abs(vals[0])))
        consistency = {"status": "PASS" if ok else "FAIL",
                       "max_abs_diff": max_diff, "per_policy_abs_diff": per_pol,
                       "defaults": {s: defaults[s] for s in scans}}
    with open(os.path.join(out_dir, "default_consistency.json"), "w", encoding="utf-8") as f:
        json.dump(consistency, f, ensure_ascii=False, indent=2)

    # ---- γ0 诊断 ----
    g_rows, gamma = gamma0_diag(cfg, seeds, episodes)
    if g_rows:
        g_fields = list(g_rows[0].keys())
        _write_csv(os.path.join(out_dir, "gamma0_per_episode.csv"), g_fields, g_rows)
    with open(os.path.join(out_dir, "gamma0_summary.json"), "w", encoding="utf-8") as f:
        json.dump(gamma, f, ensure_ascii=False, indent=2)
    print(f"[zhao_orig] gamma0: user dB p5={gamma['user_gamma0']['db_p5']:.2f} "
          f"p50={gamma['user_gamma0']['db_p50']:.2f} p95={gamma['user_gamma0']['db_p95']:.2f}; "
          f"episode-min dB p50={gamma['episode_min_gamma0']['db_p50']:.2f}", flush=True)

    # ---- 默认点 p_c 规划剖面 ----
    prof_rows, prof_summary = pc_profile_diag(cfg, seeds, episodes)
    if prof_rows:
        _write_csv(os.path.join(out_dir, "pc_profile_default.csv"),
                   list(prof_rows[0].keys()), prof_rows)
    with open(os.path.join(out_dir, "pc_profile_default_summary.json"), "w", encoding="utf-8") as f:
        json.dump(prof_summary, f, ensure_ascii=False, indent=2)
    print(f"[zhao_orig] pc profile: mean best sum={prof_summary['mean_best_sum_c']:.4e} "
          f"best_pc_hist={prof_summary['best_pc_hist']}", flush=True)

    # ---- 宽 pc 诊断（默认点）----
    wide = None
    if not args.no_wide_diag:
        t0 = time.time()
        wd = _run_wide_diag((seeds, episodes))
        wide = wd
        _write_csv(os.path.join(out_dir, "wide_pc_diag_per_seed.csv"),
                   ["seed", "sum_c_mean", "c_min_ok", "reward", "n_steps", "power_mean",
                    "p_comp_share_mean"], wd["per_seed"])
        wide_row = {"policy": "PSCom-RSMA+(宽pc诊断)", "pc_grid": ",".join(
                        f"{x:g}" for x in wd["pc_grid"]), **wd["agg"],
                    **{k: v for k, v in wd["pc_choice"].items() if k != "selected_hist"}}
        _write_csv(os.path.join(out_dir, "wide_pc_diag.csv"), list(wide_row.keys()), [wide_row])
        with open(os.path.join(out_dir, "wide_pc_diag_hist.json"), "w", encoding="utf-8") as f:
            json.dump(wd["pc_choice"]["selected_hist"], f, ensure_ascii=False, indent=2)
        _write_csv(os.path.join(out_dir, "wide_pc_diag_pc_choice.csv"),
                   ["policy"] + [k for k in wd["pc_choice"].keys() if k != "selected_hist"],
                   [{"policy": "PSCom-RSMA+(宽pc诊断)",
                     **{k: v for k, v in wd["pc_choice"].items() if k != "selected_hist"}}])
        print(f"[zhao_orig] wide-pc diag: sum_c={wd['agg']['sum_c_mean']:.5e} "
              f"ok={wd['agg']['c_min_ok']:.4f} pc_choice="
              f"{wd['pc_choice']['selected_hist']} "
              f"({time.time()-t0:.1f}s)", flush=True)

    # ---- DDPG 探测 ----
    ddpg_info = ddpg_probe()
    with open(os.path.join(out_dir, "ddpg_probe.json"), "w", encoding="utf-8") as f:
        json.dump(ddpg_info, f, ensure_ascii=False, indent=2)
    print(f"[zhao_orig] DDPG included={ddpg_info['included']}: {ddpg_info['reason']}", flush=True)

    # ---- 自动 summary.md / summary.json ----
    write_summary_md(out_dir, scan_rows_main, scans, seeds, episodes, gamma, prof_summary,
                     wide, ddpg_info, consistency)

    _base_scan = scans[0]
    _base_default = SCAN_SPECS[_base_scan]["default"]
    default_rank = sorted([r for r in scan_rows_main[_base_scan]
                           if abs(r["param_value"] - _base_default) < 1e-12],
                          key=lambda r: -r["sum_c_mean"])
    summary_json = {
        "tag": args.tag,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "setting": {
            "K": ZHAO_K, "M": ZHAO_M, "Pmax_W": ZHAO_PMAX_W, "B_hz": ZHAO_B_HZ,
            "PL": f"{ZHAO_PL_CONST_DB}+{ZHAO_PL_SLOPE_DB}*log10(d_km)",
            "shadow_std_db": ZHAO_SHADOW_STD_DB, "d_min_m": ZHAO_D_MIN_M,
            "d_max_m": ZHAO_D_MAX_M, "noise_psd_dbm_hz": -174, "noise_figure_db": 7,
            "block_fading": "static per episode; reset(K, speed) ignores speed",
            "semantic_params": "ZhaoParams defaults (p0=0.005, c_min=2e5, rho_min=0.25, "
                                "C=(1,.7,.4,.25), A=(-1,-3,-6)); Zhao only says 'same as [23]'",
            "MRT": "equal private power; env.p.M=8 and channel.n_ant=8; no SCA beamforming",
        },
        "protocol": {"seeds": seeds, "episodes_per_seed": episodes,
                     "episode_len": DEFAULT_EPISODE_LEN, "repair_cmin": True,
                     "n_steps_per_policy_per_point": len(seeds) * episodes * DEFAULT_EPISODE_LEN},
        "policies": POLICY_ORDER,
        "rsmaplus": {"impl": "PSComRSMAPlusBoundaryPolicy",
                     "pc_grid": PC_GRID_ALL,
                     "note": "含 p_c=0 边界；选中 0 时 pin env rho_c 映射 [-1e-4,1e-4]"},
        "scans": {s: {"values": SCAN_SPECS[s]["values"], "default": SCAN_SPECS[s]["default"],
                      "unit": SCAN_SPECS[s]["unit"]} for s in scans},
        "pmax_dbm": PMAX_DBM,
        "default_consistency": consistency,
        "gamma0": gamma,
        "pc_profile_default": prof_summary,
        "wide_pc_diag": ({"agg": wide["agg"], "pc_choice": wide["pc_choice"],
                          "pc_grid": wide["pc_grid"]} if wide else None),
        "ddpg": ddpg_info,
        "default_ranking": [{"policy": r["policy"], "sum_c_mean": r["sum_c_mean"],
                             "c_min_ok": r["c_min_ok"]} for r in default_rank],
        "elapsed_s": float(time.time() - t_start),
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, ensure_ascii=False, indent=2)

    manifest = {
        "tag": args.tag, "K": ZHAO_K, "M": ZHAO_M, "Pmax_W": ZHAO_PMAX_W,
        "speed_kmh": "ignored (static block fading)", "seeds": seeds,
        "episodes_per_seed": episodes, "episode_len": DEFAULT_EPISODE_LEN,
        "repair_cmin": True, "policies": POLICY_ORDER,
        "ddpg": {"included": ddpg_info["included"], "reason": ddpg_info["reason"]},
        "scans": {s: {"values": SCAN_SPECS[s]["values"], "default": SCAN_SPECS[s]["default"]}
                  for s in scans},
        "files": sorted(os.listdir(out_dir)),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[zhao_orig] ALL DONE in {time.time()-t_start:.1f}s → {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
