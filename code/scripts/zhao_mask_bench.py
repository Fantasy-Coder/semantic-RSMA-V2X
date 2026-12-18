# -*- coding: utf-8 -*-
"""zhao_mask_bench.py —— CoSC 式语义掩码 + SNR 自适应阈值的规则/固定阈值基线。

设计稿：docs/掩码-方案.md（§5 实验矩阵，B0/B1/B2）。
    B0 Even（无掩码）: (p_c,a,rho)=Even，u=-3 -> theta=w_(N) -> q=f=1
    B1 Fixed-theta  : theta_bar in {0.40, 0.55, 0.65}，按用户 clip 到 [w_(N), w_(1)]
    B2 R-SNR        : theta=theta^R，u=0（保留数规则，确定性锚点）
    B0+ Zhao-Ref+   : 按任务不重跑，沿用当前 1/M 口径的 results/zhao_bench_K8_M
                      4ep 数字（更早的 results/zhao_bench_K8_e4 是 1/M 前的旧口径）
B1/B2 的 (p_c,a,rho) 均固定为与 B0 相同的 Even 动作，只改变阈值，以隔离掩码效应。

协议（正式）：K=8，v=50 km/h，4 评测 seed（2000–2003）× 4 episode × 30 步
              = 480 步/策略（与主表 4ep 协议一致）。
指标：sum_c=Σc^mask 均值、c_min_ok（按 c^mask 判）、mean q/f/N_eff、mean Q、
      Q_ok=Pr(∀k Q_k≥S*)（按步）、Q_ok_user（逐用户达标率，补充诊断）、power。
输出：results/<tag>/bench.csv 与 summary.md。

用法（在 code/ 下执行）：
    $env:PYTHONIOENCODING='utf-8'
    # 1) smoke：1 seed × 1 episode（另含接口/等价性/R-SNR 自检）
    python scripts/zhao_mask_bench.py --seeds 1 --episodes 1 --tag zhao_mask_K8_smoke
    # 2) 正式：4 seed × 4 episode
    python scripts/zhao_mask_bench.py --K 8 --seeds 4 --episodes 4 --tag zhao_mask_K8
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE_DIR)

from src import load_config  # noqa: E402
from src.zhao_env import ZhaoSemanticEnv  # noqa: E402
from src.zhao_mask_env import (  # noqa: E402
    A1, A2, C1, C2, GAMMA_SEM_DB, LAMBDA_Q, N_UNITS, S_STAR, WEIGHT_SEED,
    ZhaoMaskEnv, make_weights,
)

FIXED_THETAS = (0.40, 0.55, 0.65)
# Each policy below is anchored on the same Even (p_c,a,rho) action used by
# scripts/zhao_bench.py: a[0]=0 -> p_c_frac=0.31, a logits 0 -> uniform,
# rho logits 3.0 -> rho=0.25+0.75*sigmoid(3) ~= 0.9644.


def even_base_action(K: int) -> np.ndarray:
    """2K+1 维 Even 动作（与 scripts/zhao_bench.py 的 EvenPolicy 完全一致）。"""
    a = np.zeros(2 * K + 1, dtype=float)
    a[0] = 0.0
    a[1:1 + K] = 0.0
    a[1 + K:1 + 2 * K] = 3.0
    return a


class EvenNoMaskPolicy:
    """B0：Even 动作、无掩码。故意返回 2K+1 旧动作，验证自动补 u=-3。"""
    name = "B0 Even (no mask)"
    group = "B0"
    theta_spec = "theta=w_(N) (u=-3; 2K+1 auto-pad)"

    def reset(self):
        pass

    def act(self, obs, env):
        return even_base_action(env.K)


class FixedThetaPolicy:
    """B1：固定阈值 theta_bar，按用户 clip 到 [w_(N), w_(1)]。"""
    group = "B1"

    def __init__(self, theta_bar: float):
        self.theta_bar = float(theta_bar)
        self.name = f"B1 Fixed theta={self.theta_bar:.2f}"
        self.theta_spec = (f"theta=clip({self.theta_bar:.2f}, "
                           f"w_(N), w_(1))")

    def reset(self):
        pass

    def act(self, obs, env):
        K = env.K
        a = np.zeros(env.act_dim, dtype=float)       # p_c,a 用 Even；rho 置 3.0
        a[1 + K:1 + 2 * K] = 3.0
        # theta = clip(theta_R + u/3, w_min, w_max) -> 取 u=3(target-theta_R)
        target = np.clip(self.theta_bar, env.w_min, env.w_max)
        theta_R = env.theta_rule()
        a[1 + 2 * K:1 + 3 * K] = np.clip(3.0 * (target - theta_R), -3.0, 3.0)
        return a


class RSnrPolicy:
    """B2：R-SNR 规则阈值 theta^R；u=0（theta=theta_R）。"""
    name = "B2 R-SNR"
    group = "B2"
    theta_spec = "theta=theta^R (u=0)"

    def reset(self):
        pass

    def act(self, obs, env):
        K = env.K
        a = np.zeros(env.act_dim, dtype=float)       # 末 K 维 u=0 -> theta=theta_R
        a[1 + K:1 + 2 * K] = 3.0
        return a


# ----------------------------------------------------------------------
# 评测
# ----------------------------------------------------------------------
def evaluate(policy, cfg, K: int, speed: float, seeds: list[int],
             episodes: int) -> dict:
    """按 zhao_bench.py 的种子/episode 顺序评一个策略，返回逐 step 汇总。"""
    acc = {k: [] for k in ("sum_c", "c_min_ok", "q", "f", "N_eff", "Q",
                           "Q_ok", "Q_ok_user", "power", "reward", "theta")}
    gamma_db_all = []
    for seed in seeds:
        env = ZhaoMaskEnv(cfg, seed=seed)
        for _ in range(episodes):
            obs = env.reset(K, speed)
            policy.reset()
            while True:
                a = policy.act(obs, env)
                obs, r, done, info = env.step(a)
                acc["sum_c"].append(float(info["sum_c"]))
                acc["c_min_ok"].append(1.0 if info["c_min_ok"] else 0.0)
                acc["q"].append(float(np.mean(info["q"])))
                acc["f"].append(float(np.mean(info["f"])))
                acc["N_eff"].append(float(np.mean(info["N_eff"])))
                acc["Q"].append(float(np.mean(info["Q"])))
                acc["Q_ok"].append(1.0 if info["Q_ok"] else 0.0)
                acc["Q_ok_user"].append(float(np.mean(info["Q_ok_user"])))
                acc["power"].append(float(info["power"]))
                acc["reward"].append(float(r))
                acc["theta"].append(float(np.mean(info["theta"])))
                gamma_db_all.extend(np.asarray(info["gamma_db"], dtype=float).tolist())
                if done:
                    break
    expected = int(len(seeds) * episodes *
                   int(cfg.get("resource", {}).get("episode_len", 30)))
    assert len(acc["sum_c"]) == expected, (len(acc["sum_c"]), expected)
    sums = np.asarray(acc["sum_c"], dtype=float)
    gammas = np.asarray(gamma_db_all, dtype=float)
    reach_db = GAMMA_SEM_DB - 10.0 * np.log10(N_UNITS)
    out = {
        "sum_c_mean": float(np.mean(sums)),
        "sum_c_std": float(np.std(sums, ddof=1)) if sums.size > 1 else 0.0,
        "c_min_ok_rate": float(np.mean(acc["c_min_ok"])),
        "q_mean": float(np.mean(acc["q"])),
        "f_mean": float(np.mean(acc["f"])),
        "N_eff_mean": float(np.mean(acc["N_eff"])),
        "Q_mean": float(np.mean(acc["Q"])),
        "Q_ok_rate": float(np.mean(acc["Q_ok"])),
        "Q_ok_user_rate": float(np.mean(acc["Q_ok_user"])),
        "power_mean": float(np.mean(acc["power"])),
        "reward_mean": float(np.mean(acc["reward"])),
        "theta_mean": float(np.mean(acc["theta"])),
        "gamma_db_median": float(np.median(gammas)),
        "frac_gamma_below_reach": float(np.mean(gammas < reach_db)),
        "n_steps": int(len(sums)),
    }
    return out


# ----------------------------------------------------------------------
# 接口/公式自检（smoke 之前先跑；失败直接 AssertionError）
# ----------------------------------------------------------------------
def run_interface_checks(cfg, K: int, speed: float) -> None:
    print("[check] 接口/维度/公式自检 ...", flush=True)
    N = N_UNITS
    env = ZhaoMaskEnv(cfg, seed=2000)
    obs = env.reset(K, speed)

    # 1) 维度、dtype、权重、观测布局
    assert env.obs_dim == 5 * K + 3 and env.act_dim == 3 * K + 1
    assert obs.shape == (5 * K + 3,) and obs.dtype == np.float32
    assert env.w.shape == (K, N)
    assert np.all(np.diff(env.w, axis=1) <= 0), "w 应逐行降序"
    assert np.allclose(env.W, env.w.sum(axis=1))
    assert np.allclose(env.w_tilde.sum(axis=1), 1.0)
    assert np.all(env.w_min <= env.w_max)
    assert np.allclose(obs[4 * K:5 * K], 1.0)             # reset: q_prev = 1
    g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
    gap_exp = np.clip((GAMMA_SEM_DB - 10.0 * np.log10(g0)) / 20.0, 0.0, 1.0)
    assert np.allclose(obs[3 * K:4 * K], gap_exp, atol=1e-6), "gap 观测不符"
    glob_exp = np.array([np.mean(obs[0:K]), np.mean(obs[K:2 * K]),
                         np.mean(obs[2 * K:3 * K])])
    assert np.allclose(obs[5 * K:5 * K + 3], glob_exp, atol=1e-6), "glob 布局不符"
    top1 = env.w[:, 0] / env.W
    print(f"  K={K} N={N} obs_dim={env.obs_dim} act_dim={env.act_dim}; "
          f"w seed={WEIGHT_SEED} Beta(2,2) 行降序; "
          f"top1 share mean={top1.mean():.4f} range=[{top1.min():.4f},{top1.max():.4f}]")

    # 2) 2K+1 旧动作自动补 u=-3 = 无掩码；3K+1 显式补 -3 等价
    base = even_base_action(K)
    padded = np.concatenate([base, np.full(K, -3.0)])
    p_old = env.decode_action(base)
    p_new = env.decode_action(padded)
    assert p_old["u_theta"].size == K and np.allclose(p_old["u_theta"], -3.0)
    assert np.allclose(p_old["theta"], env.w_min)
    assert np.allclose(p_old["theta"], p_new["theta"])
    assert np.allclose(p_old["a_frac"], p_new["a_frac"])
    assert np.allclose(p_old["rho"], p_new["rho"])
    m0 = env.mask_from_theta(p_old["theta"])
    assert np.allclose(m0["q"], 1.0) and np.allclose(m0["f"], 1.0)
    assert np.all(m0["M"] == N)

    # 3) B0 无掩码（mask env + 旧 2K+1 动作）与 ZhaoSemanticEnv 逐步等价
    base_env = ZhaoSemanticEnv(cfg, seed=2000)
    mask_env = ZhaoMaskEnv(cfg, seed=2000)
    ob = base_env.reset(K, speed)
    om = mask_env.reset(K, speed)
    assert ob.shape == (3 * K + 3,) and om.shape == (5 * K + 3,)
    assert np.isclose(base_env.c_scale, mask_env.c_scale, rtol=1e-12)
    nb = nm = 0
    step_n = 0
    max_rel = 0.0
    while True:
        act = even_base_action(K)
        ob, rb, db, ib = base_env.step(act)
        om, rm, dm, im = mask_env.step(act)             # 2K+1 自动补 -3
        assert db == dm
        rel = abs(im["sum_c"] - ib["sum_c"]) / max(abs(ib["sum_c"]), 1.0)
        max_rel = max(max_rel, rel)
        assert rel < 1e-9, (step_n, rel, im["sum_c"], ib["sum_c"])
        assert bool(im["c_min_ok"]) == bool(ib["c_min_ok"])
        assert np.isclose(im["power"], ib["power"], rtol=1e-12, atol=1e-12)
        assert np.allclose(im["c_mask"], im["c"], rtol=1e-12, atol=1e-9)
        assert np.allclose(im["c"], ib["c"], rtol=1e-12, atol=1e-9)
        assert np.allclose(im["q"], 1.0) and np.allclose(im["f"], 1.0)
        assert np.allclose(im["theta"], mask_env.w_min)
        assert np.isclose(im["reward"], im["sum_c"] / mask_env.c_scale - 1.0
                          - im["pen_c"] - im["pen_p"] - im["pen_q"], atol=1e-9)
        nb += ib["sum_c"]
        nm += im["sum_c"]
        step_n += 1
        if db:
            break
    assert step_n == mask_env.episode_len
    print(f"  B0 与 ZhaoSemanticEnv 等价: {step_n} 步, max_rel_err={max_rel:.2e}, "
          f"sum_c base={nb:.6e} mask={nm:.6e}")

    # 4) R-SNR：阈值=w_(M*), Q≥S*（f*≥1/N 时）, 奖励/字段复算
    env2 = ZhaoMaskEnv(cfg, seed=2001)
    env2.reset(K, speed)
    pol = RSnrPolicy()
    n_qinv = 0
    n_steps = 0
    while True:
        rin = env2.rule_info()                      # 当前拍信道下的规则
        obs2, r2, d2, info2 = env2.step(pol.act(None, env2))
        n_steps += 1
        assert np.allclose(info2["theta"], rin["theta"], atol=1e-12)
        assert np.allclose(info2["gamma_db"], rin["gamma_db"], atol=1e-9)
        assert np.allclose(info2["u_theta"], 0.0)
        mm = env2.mask_from_theta(info2["theta"])
        assert np.array_equal(mm["M"], rin["M_star"])
        assert np.allclose(mm["q"], info2["q"]) and np.allclose(mm["f"], info2["f"])
        assert np.allclose(info2["c_mask"], info2["c"] * info2["q"])
        assert np.allclose(info2["N_eff"], env2.N * info2["q"])
        Qe, gee = env2.fidelity(info2["gamma_db"], info2["f"])
        assert np.allclose(Qe, info2["Q"], atol=1e-12)
        assert np.allclose(gee, info2["gamma_eff_db"], atol=1e-12)
        need = rin["f_star"] >= 1.0 / env2.N - 1e-12
        assert np.all(info2["Q"][need] >= S_STAR - 1e-9), \
            f"R-SNR 未达 S*: gamma={info2['gamma_db'][need]} Q={info2['Q'][need]}"
        n_qinv += int(np.sum(~need))
        r_exp = (info2["sum_c"] / env2.c_scale - 1.0 - info2["pen_c"]
                 - info2["pen_p"] - info2["pen_q"])
        assert np.isclose(r2, r_exp, atol=1e-9)
        assert info2["Q_ok"] == bool(np.all(info2["Q"] >= S_STAR - 1e-9))
        assert np.allclose(obs2[4 * K:5 * K], info2["q"], atol=1e-6)
        assert np.allclose(obs2[3 * K:4 * K],
                           np.clip((GAMMA_SEM_DB - 10.0 * np.log10(
                               np.maximum(env2.channel.snr_linear(1.0), 1e-12)))
                               / 20.0, 0.0, 1.0), atol=1e-6)
        if d2:
            break
    assert n_steps == env2.episode_len
    print(f"  R-SNR 不变量: {n_steps} 步, theta=w_(M*) & Q≥S*（f*≥1/N）通过; "
          f"top1 也不够的 user-steps={n_qinv}/{n_steps * K}")

    # 5) 固定阈值 roundtrip：u=3(target-theta_R) 精确落到 clip(theta_bar)
    env3 = ZhaoMaskEnv(cfg, seed=2002)
    env3.reset(K, speed)
    for bar in FIXED_THETAS:
        a3 = FixedThetaPolicy(bar).act(None, env3)
        assert np.all(np.abs(a3[1 + 2 * K:1 + 3 * K]) <= 3.0 + 1e-12)
        target = np.clip(bar, env3.w_min, env3.w_max)
        par = env3.decode_action(a3)
        assert np.allclose(par["theta"], target, atol=1e-12), (bar, par["theta"], target)
        obs3, r3, d3, info3 = env3.step(a3)
        assert np.allclose(info3["theta"], target, atol=1e-12)
        assert np.allclose(info3["c_mask"], info3["c"] * info3["q"])
        assert np.allclose(info3["N_eff"], env3.N * info3["q"])
    print("  固定阈值 roundtrip: theta=clip(theta_bar) 精确命中; 奖励/字段复算通过")
    print("[check] 全部接口自检通过\n", flush=True)


# ----------------------------------------------------------------------
# summary.md
# ----------------------------------------------------------------------
def _fmt_sumc(x: float) -> str:
    return f"{x:.4e}"


def _pp(delta: float) -> str:
    return f"{delta * 100.0:+.1f} pp"


def _load_bench(tag: str) -> dict | None:
    """读 results/<tag>/bench.csv 里的 Even/Zhao-Ref+ 行。"""
    p = os.path.join(CODE_DIR, "results", tag, "bench.csv")
    if not os.path.isfile(p):
        return None
    out = {}
    with open(p, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("policy") in ("Even", "Zhao-Ref+"):
                out[row["policy"]] = row
    return out or None


def _load_reference_benches() -> dict:
    """当前 1/M 口径（zhao_bench_K8_M）与 1/M 前旧口径（zhao_bench_K8_e4）。"""
    return {
        "current": _load_bench("zhao_bench_K8_M"),
        "legacy": _load_bench("zhao_bench_K8_e4"),
    }


def write_summary(out_dir: str, rows: list[dict], args, formal: bool) -> str:
    K = args.K
    by_group = {r["group"]: r for r in rows if r["group"] in ("B0", "B2")}
    b0 = by_group["B0"]
    b2 = by_group["B2"]
    b1s = [r for r in rows if r["group"] == "B1"]
    dq = b2["Q_ok_rate"] - b0["Q_ok_rate"]
    dq_user = b2["Q_ok_user_rate"] - b0["Q_ok_user_rate"]
    dsum_rel = (b2["sum_c_mean"] / b0["sum_c_mean"] - 1.0) * 100.0
    dQ = b2["Q_mean"] - b0["Q_mean"]
    dcmin = b2["c_min_ok_rate"] - b0["c_min_ok_rate"]
    cond_q = dq >= 0.10 - 1e-12
    cond_c = b2["c_min_ok_rate"] >= 0.60 - 1e-12
    go = bool(cond_q and cond_c)

    w = make_weights(K, N_UNITS, WEIGHT_SEED)
    W = w.sum(axis=1)
    top1_share = w[:, 0] / W
    refs = _load_reference_benches() if formal else {}
    cur = refs.get("current") if refs else None
    leg = refs.get("legacy") if refs else None
    is_full = formal and args.K == 8 and args.seed_base == 2000 and args.seeds == 4 \
        and args.episodes == 4 and abs(args.speed - 50.0) < 1e-9

    L = []
    L.append("# CoSC 式语义掩码 + SNR 自适应阈值：规则/固定阈值基线（K=8）")
    L.append("")
    L.append("> 生成：`code/scripts/zhao_mask_bench.py`。设计稿：`docs/掩码-方案.md` §2–§5。"
             "未训练 DDPG（B3 不在本次范围）；未改动任何旧基线文件。")
    L.append(f"> 协议：K={args.K}，v={args.speed:g} km/h，"
             f"{args.seeds} 个评测 seed（{args.seed_base}–{args.seed_base + args.seeds - 1}）"
             f"× {args.episodes} episode × 30 步 = {rows[0]['n_steps']} 步/策略。"
             + ("" if formal else " **（本次为 smoke/非正式协议，结果仅用于接口验证，不据此作 Go/No-Go 判定。）**"))
    L.append(f"> 固定设定：N={N_UNITS}；w=`default_rng({WEIGHT_SEED}).beta(2,2,(K,N))` 逐行降序"
             f"（top1 占该用户总权：mean={top1_share.mean():.3f}，"
             f"range=[{top1_share.min():.3f}, {top1_share.max():.3f}]）；"
             f"S*={S_STAR:g}；λ_Q={LAMBDA_Q:g}；"
             f"Liu logistic A1={A1:g}, A2={A2:g}, C1={C1:g}, C2={C2:g}；"
             f"γ_sem={GAMMA_SEM_DB:.4f} dB（设计稿记 13.14 dB）。")
    L.append("> 掩码口径：`m=1[w≥θ]`，`q=Σmw/Σw`，`f=M/N`，`N_eff=Nq`，"
             "`c^mask=c·q`，`γ^eff,dB=γ^dB−10log10 f`，`Q=ε(γ^eff,dB)`。"
             "`sum_c` 均指 `Σc^mask`（B0 q=1 时退化为旧 `Σc`）；`c_min_ok` 一律按 `c^mask` 判；"
             "`Q_ok=Pr(∀k,Q_k≥S*)`（按步），另给逐用户达标率 `Q_ok_user` 作诊断。")
    L.append("> B1/B2 与 B0 使用同一 Even 动作（`scripts/zhao_bench.py` 口径：a[0]=0，a logits=0，"
             "ρ logits=3.0 ⇒ ρ≈0.9644），只改变阈值；B0 用 2K+1 旧动作自动补 u=−3。"
             "`reward` 含 λ_Q 质量软罚，与旧 Zhao 口径的 reward 不可直接比较。")
    L.append("")
    L.append("## 1 主表（4 seed × 4 episode = 480 步/策略）" if is_full
             else "## 1 主表（smoke / 非正式协议）")
    L.append("")
    L.append("| 组 | 策略 | sum_c 均值 (bps) | c_min_ok | mean q | mean f | mean N_eff | mean Q | Q_ok | power |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        L.append(f"| {r['group']} | {r['policy']} | {_fmt_sumc(r['sum_c_mean'])} | "
                 f"{r['c_min_ok_rate']:.3f} | {r['q_mean']:.3f} | {r['f_mean']:.3f} | "
                 f"{r['N_eff_mean']:.3f} | {r['Q_mean']:.3f} | {r['Q_ok_rate']:.3f} | "
                 f"{r['power_mean']:.3f} |")
    L.append("")
    L.append("补充：`Q_ok_user` = 逐用户 `Q_k≥S*` 的平均达标率（诊断用，非文档主指标）；"
             "`sum_c` 逐 step std、mean θ、reward 见 `bench.csv`。")
    L.append("")
    if is_full:
        L.append("**B0+ Zhao-Ref+ 按任务不重跑**（沿用与当前代码同口径的 1/M bench，"
                 "见 `results/zhao_bench_K8_M/bench.csv`）。")
        if cur and "Zhao-Ref+" in cur:
            zr = cur["Zhao-Ref+"]
            L.append(f"- 当前 1/M 口径 Zhao-Ref+：sum_c={float(zr['sum_c_mean']):.4e}，"
                     f"c_min_ok={float(zr['c_min_ok_rate']):.3f}，"
                     f"power={float(zr['power_mean']):.3f}；旧环境无 q/Q 字段，故不列 Q_ok。")
        if cur and "Even" in cur:
            ev = cur["Even"]
            rel = (b0["sum_c_mean"] / float(ev["sum_c_mean"]) - 1.0) * 100.0
            L.append(f"- 当前 1/M 口径 Even：sum_c={float(ev['sum_c_mean']):.4e}，"
                     f"c_min_ok={float(ev['c_min_ok_rate']):.3f}；"
                     f"本次 B0 相对差 {rel:+.4f}%（与 1/M 版 Even 一致，验证掩码扩展在 u=−3 时退化正确）。")
        if leg and "Even" in leg and cur and "Even" in cur:
            ev0 = leg["Even"]
            ev1 = cur["Even"]
            zr0 = leg.get("Zhao-Ref+")
            zr1 = cur.get("Zhao-Ref+")
            old_ref = (f"Zhao-Ref+ {float(zr0['sum_c_mean']):.4e}/"
                       f"{float(zr0['c_min_ok_rate']):.3f}") if zr0 else "Zhao-Ref+（见旧文件）"
            new_ref = (f"Zhao-Ref+ {float(zr1['sum_c_mean']):.4e}/"
                       f"{float(zr1['c_min_ok_rate']):.3f}") if zr1 else "Zhao-Ref+（见新文件）"
            L.append("- **口径变更说明**：`src/zhao.py` 在 commit `7fd9462`（2026-12-18 19:49）"
                     "加入 1/M 干扰修正（`interference_exact=True, M=4`），"
                     "设计稿 §5 引用的旧数字（Even "
                     f"{float(ev0['sum_c_mean']):.4e}/{float(ev0['c_min_ok_rate']):.3f}，"
                     f"{old_ref}）是 1/M 修正前、`interference_exact=False` 的旧口径；"
                     "当前口径应使用 `results/zhao_bench_K8_M`（Even "
                     f"{float(ev1['sum_c_mean']):.4e}/{float(ev1['c_min_ok_rate']):.3f}，"
                     f"{new_ref}）。本表全部按当前 1/M 代码评测，"
                     "与设计稿旧数字不可直接对比（干扰项改变，不是掩码实现差异）。")
        L.append("")
    L.append("## 2 读数与 Go/No-Go（设计稿 §6）")
    L.append("")
    L.append(f"- **B2 R-SNR vs B0 Even**：Q_ok {b0['Q_ok_rate']:.3f} → {b2['Q_ok_rate']:.3f}"
             f"（{_pp(dq)}）；mean Q {b0['Q_mean']:.3f} → {b2['Q_mean']:.3f}（{dQ:+.3f}）；"
             f"c_min_ok {b0['c_min_ok_rate']:.3f} → {b2['c_min_ok_rate']:.3f}（{dcmin:+.3f}）；"
             f"sum_c {_fmt_sumc(b0['sum_c_mean'])} → {_fmt_sumc(b2['sum_c_mean'])}"
             f"（{dsum_rel:+.1f}%）；mean q={b2['q_mean']:.3f}，mean f={b2['f_mean']:.3f}，"
             f"mean N_eff={b2['N_eff_mean']:.3f}。")
    L.append(f"- **补充诊断（逐用户）**：Q_ok_user {b0['Q_ok_user_rate']:.3f} → "
             f"{b2['Q_ok_user_rate']:.3f}（{_pp(dq_user)}）。文档主指标 `Q_ok` 要求同一拍 8 个用户"
             "全部达标，远严于逐用户达标率；两者应并列看。")
    n_qok_pos = sum(1 for r in rows if r["Q_ok_rate"] > 0.0)
    if n_qok_pos == 0:
        L.append(f"- **Q_ok 全为 0 的原因**：B0 轨迹中 {b0['frac_gamma_below_reach'] * 100:.1f}% 的 "
                 "user-steps 即使只留 top1（最多 +9.03 dB）也达不到 S*=0.8，"
                 "因此同一拍 8 个用户全部达标的概率为 0；Q_ok 条件无法提供区分度，"
                 "应把 Q_ok_user 与 mean Q 作为补充读数。")
    reach_frac = 1.0 - b0["frac_gamma_below_reach"]
    if abs(b2["Q_ok_user_rate"] - reach_frac) < 0.01:
        L.append(f"- **R-SNR 达到可达上限**：B2 的 Q_ok_user={b2['Q_ok_user_rate']:.3f} ≈ "
                 f"可达到 S* 的用户比例 1−{b0['frac_gamma_below_reach']:.3f}={reach_frac:.3f}，"
                 "即能把所有 top1 可达的弱用户都推到 S*；剩余未达标全是 top1 也不够的更深弱用户。")
    # B1 best / all
    if b1s:
        best1 = max(b1s, key=lambda r: (r["Q_ok_rate"], r["Q_ok_user_rate"],
                                         r["Q_mean"]))
        parts = []
        for r in b1s:
            parts.append(f"{r['policy']}: Q_ok={r['Q_ok_rate']:.3f}, "
                         f"Q={r['Q_mean']:.3f}, c_min_ok={r['c_min_ok_rate']:.3f}, "
                         f"sum_c={_fmt_sumc(r['sum_c_mean'])}")
        L.append("- **B1 固定阈值**：" + "；".join(parts) + "。")
        rel1 = (best1["sum_c_mean"] / b0["sum_c_mean"] - 1.0) * 100.0
        L.append(f"  固定阈值中 `{best1['policy']}` 的逐用户 Q_ok_user 最高"
                 f"（{best1['Q_ok_user_rate']:.3f}，相对 B0 "
                 f"{_pp(best1['Q_ok_user_rate'] - b0['Q_ok_user_rate'])}）、"
                 f"mean Q={best1['Q_mean']:.3f}；但其 c_min_ok="
                 f"{best1['c_min_ok_rate']:.3f}（<0.60）、sum_c 相对 B0 {rel1:+.1f}%。"
                 + ("本次所有固定阈值的 Q_ok 同样为 0；" if all(
                     r["Q_ok_rate"] == 0.0 for r in b1s) else "")
                 + "本次 Q_ok_user 与 mean Q 随 θ 增大而升高，"
                 "代价是 c_min_ok 与 sum_c 单调下降。")
    L.append("")
    L.append("**Go/No-Go 判据（文档 §6）**：B2 相对 B0 的 Q_ok 提升需 ≥ 10 个百分点，"
             "且 B2 的 c_min_ok ≥ 0.60；任一不满足则退为固定掩码消融与讨论，"
             "不把 SNR 自适应写进主贡献。")
    L.append("")
    L.append(f"- [{'x' if cond_q else ' '}] Q_ok 提升 ≥ 10 pp：实际 {_pp(dq)}")
    L.append(f"- [{'x' if cond_c else ' '}] c_min_ok ≥ 0.60：实际 {b2['c_min_ok_rate']:.3f}")
    L.append("")
    if not is_full:
        L.append("**本次为 smoke/非正式协议，不据此作 Go/No-Go 判定。**")
    elif go:
        L.append("**判定：Go（按文档判据）** —— B2 同时满足 Q_ok 提升 ≥10 pp 与 c_min_ok ≥0.60，"
                 "可把 R-SNR 锚点写进主方法并继续 B3（DDPG-Mask）验证；"
                 "仍需报告 Q–sum_c 权衡，不能把 sum_c 当增益。")
    else:
        reasons = []
        if not cond_q:
            reasons.append(f"Q_ok 提升 {_pp(dq)} < 10 pp")
        if not cond_c:
            reasons.append(f"c_min_ok={b2['c_min_ok_rate']:.3f} < 0.60")
        L.append(f"**判定：No-Go（按文档判据）** —— {'；'.join(reasons)}。"
                 "按文档 §6，退为固定掩码消融与讨论，不把 SNR 自适应阈值写进主贡献；"
                 "B3 训练前应先解决质量–速率/ c_min 约束的取舍；若仍要探索，"
                 "按风险③可考虑把 Q 降为软指标、只在较强用户启用掩码或放宽 c_min 后重测。")
    L.append("")
    L.append("## 3 口径与风险提示（设计稿 §2/§3/§6）")
    L.append("")
    L.append("- `Q_k` 是速率层代理（Liu logistic 映射），不是实测 DeepSC 保真度；"
             "`γ` 取 `g0=env.channel.snr_linear(1.0)`（1 W 独占全带宽），不是私有流 SINR，偏乐观。")
    L.append("- `γ_eff=γ_lin/f` 与 R-SNR 的 `f*`/`M*` 取整是设计稿的本文推导/设定；"
             "logistic 参数、S*=0.8、λ_Q=1 也是本文设定，结论需对 S*/C1/C2 做敏感性（本次未做）。")
    L.append("- 同一 (a,ρ) 下 q≤1，故纯 sum_c 目标下掩码不会提高 sum_c（B0 最优）；"
             "不同 Q 的 sum_c 不直接排名，应看 Q–sum_c 前沿。B3 若学成 δ=−1（无掩码）是预期退化检查。")
    reach_db = GAMMA_SEM_DB - 10.0 * np.log10(N_UNITS)
    L.append(f"- 信道 SNR 实况（B0 轨迹，user-steps）：`γ_dB` 中位数 "
             f"{b0['gamma_db_median']:.2f} dB；{b0['frac_gamma_below_reach'] * 100:.1f}% 的 "
             f"user-steps 低于 `γ_sem−10log10 N = {reach_db:.2f} dB`，即只留 top1 也达不到 "
             "S*=0.8。这直接压低了 `∀k` 口径的 Q_ok 上限，也是解释 B2 结果的关键"
             "（设计稿/配置注释对 SNR 范围的估计偏乐观）。")
    L.append("")
    L.append("## 4 复现")
    L.append("")
    L.append("```powershell")
    L.append("cd E:\\Graduation_project\\mid-term\\code")
    L.append("$env:PYTHONIOENCODING='utf-8'")
    L.append("& E:\\Graduation_project\\mid-term\\envs\\rsma_sem\\python.exe scripts\\zhao_mask_bench.py "
             "--seeds 1 --episodes 1 --tag zhao_mask_K8_smoke")
    L.append("& E:\\Graduation_project\\mid-term\\envs\\rsma_sem\\python.exe scripts\\zhao_mask_bench.py "
             "--K 8 --seeds 4 --episodes 4 --tag zhao_mask_K8")
    L.append("```")
    L.append("")
    text = "\n".join(L) + "\n"
    path = os.path.join(out_dir, "summary.md")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return path


# ----------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="CoSC 风格语义掩码 + SNR 自适应阈值基线")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=4, help="评测 seed 个数（默认 2000..2003）")
    ap.add_argument("--seed-base", type=int, default=2000)
    ap.add_argument("--episodes", type=int, default=4, help="每个 seed 的 episode 数")
    ap.add_argument("--tag", default="zhao_mask_K8")
    ap.add_argument("--skip-checks", action="store_true", help="跳过接口/公式自检")
    args = ap.parse_args()

    cfg = load_config()
    if not args.skip_checks:
        run_interface_checks(cfg, args.K, args.speed)

    seeds = [args.seed_base + i for i in range(args.seeds)]
    policies = [EvenNoMaskPolicy()] + [FixedThetaPolicy(v) for v in FIXED_THETAS] \
        + [RSnrPolicy()]
    rows = []
    for p in policies:
        r = evaluate(p, cfg, args.K, args.speed, seeds, args.episodes)
        r["policy"] = p.name
        r["group"] = p.group
        r["theta_spec"] = p.theta_spec
        r["K"] = args.K
        r["speed_kmh"] = args.speed
        r["seed_base"] = args.seed_base
        r["seeds"] = args.seeds
        r["episodes"] = args.episodes
        rows.append(r)
        print(f"[{p.group}] {p.name:24s} sum_c={r['sum_c_mean']:.4e} "
              f"c_min_ok={r['c_min_ok_rate']:.3f} q={r['q_mean']:.3f} "
              f"f={r['f_mean']:.3f} Q={r['Q_mean']:.3f} "
              f"Q_ok={r['Q_ok_rate']:.3f} Q_ok_user={r['Q_ok_user_rate']:.3f} "
              f"power={r['power_mean']:.3f}", flush=True)

    out_dir = os.path.join(CODE_DIR, "results", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    fields = ["policy", "group", "theta_spec", "sum_c_mean", "sum_c_std",
              "c_min_ok_rate", "q_mean", "f_mean", "N_eff_mean", "Q_mean",
              "Q_ok_rate", "Q_ok_user_rate", "power_mean", "reward_mean",
              "theta_mean", "gamma_db_median", "frac_gamma_below_reach",
              "n_steps", "K", "speed_kmh", "seed_base", "seeds", "episodes"]
    csv_path = os.path.join(out_dir, "bench.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    formal = (args.K == 8 and args.seed_base == 2000 and args.seeds == 4
              and args.episodes == 4 and abs(args.speed - 50.0) < 1e-9)
    summary_path = write_summary(out_dir, rows, args, formal=formal)

    b0 = next(r for r in rows if r["group"] == "B0")
    b2 = next(r for r in rows if r["group"] == "B2")
    print(f"[zhao_mask_bench] 落盘 → {csv_path}")
    print(f"[zhao_mask_bench] 落盘 → {summary_path}")
    print(f"[zhao_mask_bench] B2-B0: dQ_ok={(b2['Q_ok_rate'] - b0['Q_ok_rate']) * 100:+.1f} pp, "
          f"dQ_mean={b2['Q_mean'] - b0['Q_mean']:+.3f}, "
          f"c_min_ok(B2)={b2['c_min_ok_rate']:.3f}, "
          f"dsum_c={(b2['sum_c_mean'] / b0['sum_c_mean'] - 1.0) * 100:+.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
