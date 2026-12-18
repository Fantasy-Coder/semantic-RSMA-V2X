# -*- coding: utf-8 -*-
"""zhao_sweep_zhao.py —— 与 Zhao 2025 §IV 同构的单变量扫描（Fig.6–9 口径）。

协议与 `results/zhao_bench_K8_fixed_repair` 完全一致：
    K=8, v=50 km/h, seeds=2000..2003 × 4 episode × 30 step = 480 step/策略/点,
    repair_cmin=True（除 DDPG-24k 为无 repair 权重 zero-shot，按定义 repair=False）。
每点 6 条线（2026-12-18 补线 RSMA+ 后）：
    PSCom-RSMA+        = p_c_frac 小网格 {0.05,...,0.50} × solve_coord（proposed；src/zhao_rsmaplus.py）
    PSCom-RSMA(0.2)    = zhao_bench.ZhaoCoordPolicy（旧 Ref+：固定 p_c_frac=0.2，保留作对照）
    PSCom-NOMA         = src.zhao_baselines.PSComNOMAPolicy
    PSCom-SDMA         = src.zhao_baselines.PSComSDMAPolicy
    Non-semantic-RSMA  = src.zhao_baselines.NonSemanticRSMAPolicy
    DDPG-24k           = checkpoints/zhao_ddpg_M24_s*/agent.pt，4 ckpt × 480 step，
                         zero-shot、无 repair（每次重载，复现 zhao_evalrepair 口径）

扫描（输出 results/<tag>/sweep_<name>.csv）：
    p0        ∈ {0.001,0.002,0.005,0.01,0.02,0.05}        (默认 0.005 W)
    pmax      ∈ {0.25,0.5,1,2,4}                           (默认 1 W)
    bandwidth ∈ {5,10,20,40} MHz                            (默认 10)
        同时设 env.p.B_hz 与 env.channel.bw_hz=B*1e6（reset 不重建 channel）
    noise     ∈ {0.5,1,2,4} × 默认噪声功率                  (默认 1)
        乘 env.channel.n0_w_per_hz（reset 不重建 channel）
    计算功率占比（Zhao Fig.10）：本模型中是内生的 p0·Σf(ρ)/P_max，不是独立外生参数；
        在默认 p0 下 Ref+ 的 ρ 被 ρ_min 边界顶住，占比只在窄带内变动。故不单独设第 5 个
        扫描点，p0 扫描的 summary 里另记 p_comp_share_mean（realized），详见结果文档 §5。

用法（在 code/ 下）：
    python scripts/zhao_sweep_zhao.py                         # 全部扫描 + DDPG
    python scripts/zhao_sweep_zhao.py --no-ddpg               # 只跑 4 条解析线
    python scripts/zhao_sweep_zhao.py --seeds 1 --episodes 1 --scans p0 \
        --tag zhao_zhao_style_smoke                           # smoke
    python scripts/zhao_sweep_zhao.py --scans p0,pmax,bandwidth,noise
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src import load_config  # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
from src.zhao_baselines import (  # noqa: E402
    NonSemanticRSMAPolicy,
    PSComNOMAPolicy,
    PSComSDMAPolicy,
)
from src.zhao_rsmaplus import PSComRSMAPlusPolicy  # noqa: E402
from zhao_bench import ZhaoCoordPolicy  # noqa: E402

POLICY_ORDER = ["PSCom-RSMA+", "PSCom-RSMA(0.2)", "PSCom-NOMA", "PSCom-SDMA",
                "Non-semantic-RSMA", "DDPG-24k"]
REQUIRED_FIELDS = ["param_value", "policy", "sum_c_mean", "c_min_ok", "reward", "n_steps"]

# 扫描定义：values / default / p 覆盖 / env 侧设置
SCAN_SPECS = {
    "p0": {
        "values": [0.001, 0.002, 0.005, 0.01, 0.02, 0.05],
        "default": 0.005,
        "overrides": lambda v: {"p0": float(v)},
        "env_setup": None,
    },
    "pmax": {
        "values": [0.25, 0.5, 1.0, 2.0, 4.0],
        "default": 1.0,
        "overrides": lambda v: {"P_max": float(v)},
        "env_setup": None,
    },
    "bandwidth": {
        "values": [5.0, 10.0, 20.0, 40.0],
        "default": 10.0,
        "overrides": lambda v: {"B_hz": float(v) * 1e6},
        "env_setup": "bandwidth",
    },
    "noise": {
        "values": [0.5, 1.0, 2.0, 4.0],
        "default": 1.0,
        "overrides": lambda v: {},
        "env_setup": "noise",
    },
}


# ---------------------------------------------------------------------------
# 环境构造 / 单点评测
# ---------------------------------------------------------------------------
def _new_env(cfg, seed, overrides, env_setup, value, repair_cmin):
    env = ZhaoSemanticEnv(cfg, seed=seed)
    env.p.repair_cmin = bool(repair_cmin)
    for k, v in (overrides or {}).items():
        setattr(env.p, k, v)
    if env_setup == "bandwidth":
        env.channel.bw_hz = float(value) * 1e6
        env.channel.noise_w = env.channel.n0_w_per_hz * env.channel.bw_hz
    elif env_setup == "noise":
        env.channel.n0_w_per_hz = env.channel.n0_w_per_hz * float(value)
        env.channel.noise_w = env.channel.n0_w_per_hz * env.channel.bw_hz
    return env


def _mean_std(arr):
    a = np.asarray(arr, dtype=float)
    mean = float(np.mean(a)) if len(a) else float("nan")
    std = float(np.std(a, ddof=1)) if len(a) > 1 else float("nan")
    return mean, std


def _collect_step(env, info, rec):
    """收一步的指标；另从 info['rho'] 算 realized p_comp/P_max（诊断用）。"""
    rec["sums"].append(float(info["sum_c"]))
    rec["oks"].append(1.0 if info["c_min_ok"] else 0.0)
    rec["rews"].append(float(info["reward"]))
    rec["pows"].append(float(info["power"]))
    rho = np.asarray(info["rho"], dtype=float)
    p_comp = float(env.p.p0) * float(np.sum(env.p.load(rho)))
    rec["pshares"].append(p_comp / max(float(env.p.P_max), 1e-12))


def _new_rec():
    return {"sums": [], "oks": [], "rews": [], "pows": [], "pshares": []}


def _finish_rec(rec, n_steps, n_seeds, per_seed):
    sums = rec["sums"]
    seed_sum = [r["sum_c_mean"] for r in per_seed]
    seed_ok = [r["c_min_ok"] for r in per_seed]
    seed_rew = [r["reward"] for r in per_seed]
    _, sstd = _mean_std(seed_sum)
    _, ostd = _mean_std(seed_ok)
    _, rstd = _mean_std(seed_rew)
    return {
        "sum_c_mean": float(np.mean(sums)) if sums else float("nan"),
        "sum_c_seed_std": sstd,
        "c_min_ok": float(np.mean(rec["oks"])) if rec["oks"] else float("nan"),
        "c_min_ok_seed_std": ostd,
        "reward": float(np.mean(rec["rews"])) if rec["rews"] else float("nan"),
        "reward_seed_std": rstd,
        "power_mean": float(np.mean(rec["pows"])) if rec["pows"] else float("nan"),
        "p_comp_share_mean": float(np.mean(rec["pshares"])) if rec["pshares"] else float("nan"),
        "n_steps": int(n_steps),
        "n_seeds": int(n_seeds),
    }


def evaluate_policy(policy, cfg, K, speed, seeds, episodes, overrides,
                    env_setup=None, value=None, repair_cmin=True):
    """与 zhao_bench.evaluate 同循环：每个 seed 新建 env，episode 内连续 step。"""
    all_rec = _new_rec()
    per_seed_rows = []
    for seed in seeds:
        env = _new_env(cfg, seed, overrides, env_setup, value, repair_cmin)
        rec = _new_rec()
        for _ in range(episodes):
            obs = env.reset(K, speed)
            policy.reset()
            while True:
                a = policy.act(obs, env)
                obs, r, done, info = env.step(a)
                _collect_step(env, info, rec)
                _collect_step(env, info, all_rec)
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
    agg = _finish_rec(all_rec, len(all_rec["sums"]), len(seeds), per_seed_rows)
    return agg, per_seed_rows


def _load_ddpg_ckpts():
    return sorted(glob.glob(os.path.join(ROOT, "checkpoints", "zhao_ddpg_M24_s*", "agent.pt")))


def evaluate_ddpg(cfg, K, speed, seeds, episodes, overrides, env_setup=None,
                  value=None, ckpts=None):
    """DDPG-24k zero-shot（无 repair）：4 ckpt，每 ckpt 重载后各评 seeds×episodes。

    与 zhao_evalrepair.py 同口径：每个 ckpt 都重新 DDPGAgent + load（避免 _norm_obs
    在线统计量跨 ckpt 漂移），每个 seed 新建 env，rollout 连续。汇总 n_steps=ckpt×480。
    """
    from src.drl import DDPGAgent

    ckpts = list(ckpts or _load_ddpg_ckpts())
    if not ckpts:
        raise RuntimeError("找不到 checkpoints/zhao_ddpg_M24_s*/agent.pt")
    obs_dim = 3 * K + 3
    act_dim = 2 * K + 1
    all_rec = _new_rec()
    per_seed_acc = {int(s): _new_rec() for s in seeds}
    for ckpt in ckpts:
        agent = DDPGAgent(obs_dim, act_dim, cfg, seed=0)
        agent.load(ckpt)
        for seed in seeds:
            env = _new_env(cfg, seed, overrides, env_setup, value, repair_cmin=False)
            rec = per_seed_acc[int(seed)]
            for _ in range(episodes):
                obs = env.reset(K, speed)
                while True:
                    a = agent.select(obs, deterministic=True)[0]
                    obs, r, done, info = env.step(a)
                    _collect_step(env, info, rec)
                    _collect_step(env, info, all_rec)
                    if done:
                        break
    per_seed_rows = []
    for seed in seeds:
        rec = per_seed_acc[int(seed)]
        per_seed_rows.append({
            "seed": int(seed),
            "sum_c_mean": float(np.mean(rec["sums"])),
            "c_min_ok": float(np.mean(rec["oks"])),
            "reward": float(np.mean(rec["rews"])),
            "n_steps": int(len(rec["sums"])),
            "power_mean": float(np.mean(rec["pows"])),
            "p_comp_share_mean": float(np.mean(rec["pshares"])),
        })
    agg = _finish_rec(all_rec, len(all_rec["sums"]), len(seeds), per_seed_rows)
    return agg, per_seed_rows


def _make_policy(label):
    if label == "PSCom-RSMA+":
        return PSComRSMAPlusPolicy()
    if label == "PSCom-RSMA(0.2)":
        return ZhaoCoordPolicy()          # name 属性为 Zhao-Ref+，输出按标签记
    if label == "PSCom-NOMA":
        return PSComNOMAPolicy()
    if label == "PSCom-SDMA":
        return PSComSDMAPolicy()
    if label == "Non-semantic-RSMA":
        return NonSemanticRSMAPolicy()
    raise ValueError(label)


# ---------------------------------------------------------------------------
# 落盘
# ---------------------------------------------------------------------------
def _write_csv(path, fields, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def verify_anchor(out_dir, scans, ddpg_included, seeds, episodes):
    """默认点：PSCom-RSMA(0.2) 与 zhao_bench_K8_fixed_repair 逐位对账；
    并确认 PSCom-RSMA+ 默认点 ≥ 锚点（proposed 至少包含 pc=0.2 这个候选）。"""
    ref_path = os.path.join(ROOT, "results", "zhao_bench_K8_fixed_repair", "bench.csv")
    if not os.path.exists(ref_path):
        return {"status": "reference_missing"}
    with open(ref_path, encoding="utf-8-sig") as f:
        ref = {r["policy"]: r for r in csv.DictReader(f)}
    if "Zhao-Ref+" not in ref:
        return {"status": "reference_key_missing"}
    checks = []
    for scan in scans:
        spec = SCAN_SPECS[scan]
        p = os.path.join(out_dir, f"sweep_{scan}.csv")
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        hit = [r for r in rows if r["policy"] == "PSCom-RSMA(0.2)"
               and abs(float(r["param_value"]) - float(spec["default"])) < 1e-12]
        if not hit:
            continue
        r = hit[0]
        ds = abs(float(r["sum_c_mean"]) - float(ref["Zhao-Ref+"]["sum_c_mean"]))
        dk = abs(float(r["c_min_ok"]) - float(ref["Zhao-Ref+"]["c_min_ok_rate"]))
        dr = abs(float(r["reward"]) - float(ref["Zhao-Ref+"]["reward_mean"]))
        ok = bool(ds <= 1e-6 * max(1.0, abs(float(ref["Zhao-Ref+"]["sum_c_mean"])))
                  and dk <= 1e-12 and dr <= 1e-9)
        # PSCom-RSMA+ 默认点：应 ≥ 锚点（proposed 的候选集包含 pc=0.2）
        hitp = [r for r in rows if r["policy"] == "PSCom-RSMA+"
                and abs(float(r["param_value"]) - float(spec["default"])) < 1e-12]
        plus = None
        if hitp:
            sp = float(hitp[0]["sum_c_mean"])
            ref_s = float(ref["Zhao-Ref+"]["sum_c_mean"])
            plus = {"sum_c_mean": sp, "delta_vs_anchor": sp - ref_s,
                    "pass": bool(sp >= ref_s - 1e-9)}
        checks.append({"scan": scan, "default": float(spec["default"]),
                       "sum_c_mean": float(r["sum_c_mean"]),
                       "ref_sum_c_mean": float(ref["Zhao-Ref+"]["sum_c_mean"]),
                       "max_abs_diff": ds, "c_min_ok_diff": dk, "reward_diff": dr,
                       "pass": ok, "rsmaplus": plus})
    plus_ok = all((c.get("rsmaplus") or {}).get("pass", True) for c in checks)
    result = {"status": "PASS" if checks and all(c["pass"] for c in checks) and plus_ok else "FAIL",
              "checks": checks}
    # DDPG 锚点：与 4 个 zhao_ddpg_M24_s*/eval_quick.csv 的 DDPG 行均值对账
    if ddpg_included:
        vals = []
        for fp in sorted(glob.glob(os.path.join(ROOT, "results", "zhao_ddpg_M24_s*", "eval_quick.csv"))):
            with open(fp, encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    if row.get("policy") == "DDPG":
                        vals.append(float(row["sum_c_mean"]))
        p0file = os.path.join(out_dir, "sweep_p0.csv")
        if vals and os.path.exists(p0file):
            with open(p0file, encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            hit = [r for r in rows if r["policy"] == "DDPG-24k"
                   and abs(float(r["param_value"]) - 0.005) < 1e-12]
            if hit:
                ref_ddpg = float(np.mean(vals))
                got = float(hit[0]["sum_c_mean"])
                diff = abs(got - ref_ddpg)
                result["ddpg_anchor"] = {"sum_c_mean": got, "ref_eval_quick_mean": ref_ddpg,
                                         "abs_diff": diff,
                                         "pass": bool(diff <= 1e-6 * max(1.0, ref_ddpg)),
                                         "n_ckpt": len(vals)}
    if isinstance(result.get("ddpg_anchor"), dict) and not result["ddpg_anchor"].get("pass", True):
        result["status"] = "FAIL"
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=2000)
    ap.add_argument("--scans", default="p0,pmax,bandwidth,noise")
    ap.add_argument("--tag", default="zhao_zhao_style")
    ap.add_argument("--no-ddpg", action="store_true", help="不跑 DDPG-24k zero-shot 线")
    ap.add_argument("--no-anchor-check", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml",
                    help="场景配置（V2X highway-LOS: configs/v2x_los.yaml）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seeds = [args.seed_base + i for i in range(args.seeds)]
    scans = [s.strip() for s in args.scans.split(",") if s.strip()]
    for s in scans:
        if s not in SCAN_SPECS:
            raise SystemExit(f"unknown scan: {s}")
    out_dir = os.path.join(ROOT, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    ckpts = [] if args.no_ddpg else _load_ddpg_ckpts()
    ddpg_on = bool(ckpts) and not args.no_ddpg
    if not args.no_ddpg and not ckpts:
        print("[warn] 找不到 DDPG ckpt，自动跳过 DDPG 线", flush=True)

    print(f"[sweep] tag={args.tag} K={args.K} v={args.speed} seeds={seeds} "
          f"episodes={args.episodes} repair=ON (DDPG zero-shot repair=OFF) "
          f"DDPG={'ON(' + str(len(ckpts)) + ' ckpt)' if ddpg_on else 'OFF'}", flush=True)

    for scan in scans:
        spec = SCAN_SPECS[scan]
        t0 = time.time()
        main_rows, seed_rows, summary_rows = [], [], []
        for val in spec["values"]:
            overrides = spec["overrides"](val)
            for label in POLICY_ORDER:
                if label == "DDPG-24k":
                    if not ddpg_on:
                        continue
                    agg, ps = evaluate_ddpg(cfg, args.K, args.speed, seeds, args.episodes,
                                            overrides=overrides, env_setup=spec["env_setup"],
                                            value=val, ckpts=ckpts)
                else:
                    pol = _make_policy(label)
                    agg, ps = evaluate_policy(pol, cfg, args.K, args.speed, seeds,
                                              args.episodes, overrides=overrides,
                                              env_setup=spec["env_setup"], value=val,
                                              repair_cmin=True)
                main_rows.append({
                    "param_value": val, "policy": label,
                    "sum_c_mean": agg["sum_c_mean"], "c_min_ok": agg["c_min_ok"],
                    "reward": agg["reward"], "n_steps": agg["n_steps"],
                })
                for r in ps:
                    seed_rows.append({"param_value": val, "policy": label, **r})
                summary_rows.append({"param_value": val, "policy": label, **agg})
                print(f"  [{scan}={val}] {label:19s} sum_c={agg['sum_c_mean']:.5e} "
                      f"ok={agg['c_min_ok']:.4f} rew={agg['reward']:+.4f} "
                      f"pcomp%={agg['p_comp_share_mean']:.3f} n={agg['n_steps']}", flush=True)
        _write_csv(os.path.join(out_dir, f"sweep_{scan}.csv"), REQUIRED_FIELDS, main_rows)
        _write_csv(os.path.join(out_dir, f"sweep_{scan}_per_seed.csv"),
                   ["param_value", "policy", "seed", "sum_c_mean", "c_min_ok", "reward",
                    "n_steps", "power_mean", "p_comp_share_mean"], seed_rows)
        _write_csv(os.path.join(out_dir, f"sweep_{scan}_summary.csv"),
                   ["param_value", "policy", "sum_c_mean", "sum_c_seed_std", "c_min_ok",
                    "c_min_ok_seed_std", "reward", "reward_seed_std", "power_mean",
                    "p_comp_share_mean", "n_steps", "n_seeds"], summary_rows)
        print(f"[sweep] {scan}: {len(main_rows)} rows, {time.time() - t0:.1f}s → "
              f"{os.path.join(out_dir, 'sweep_' + scan + '.csv')}", flush=True)

    anchor = None
    if not args.no_anchor_check and args.seeds >= 4 and args.episodes >= 4:
        anchor = verify_anchor(out_dir, scans, ddpg_on, seeds, args.episodes)
        print(f"[anchor] {anchor['status']} {anchor.get('checks', '')}", flush=True)
        if "ddpg_anchor" in anchor:
            print(f"[anchor] DDPG {anchor['ddpg_anchor']}", flush=True)
        with open(os.path.join(out_dir, "anchor_check.json"), "w", encoding="utf-8") as f:
            json.dump(anchor, f, ensure_ascii=False, indent=2)

    manifest = {
        "tag": args.tag, "K": args.K, "speed_kmh": args.speed,
        "seeds": seeds, "episodes_per_seed": args.episodes,
        "episode_len": 30, "repair_cmin": True,
        "ddpg": {"included": ddpg_on, "repair_cmin": False,
                 "checkpoints": [os.path.relpath(c, ROOT) for c in ckpts]},
        "scans": {s: {"values": SCAN_SPECS[s]["values"],
                      "default": SCAN_SPECS[s]["default"]} for s in scans},
        "policies": POLICY_ORDER if ddpg_on else POLICY_ORDER[:-1],
        "anchor_check": anchor,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
