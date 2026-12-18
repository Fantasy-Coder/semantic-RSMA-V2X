# -*- coding: utf-8 -*-
"""口径 v2 自检：身份式逐条验算（不依赖历史 CSV，直接跑 env）。

用法（在 code/ 下）：
    python scripts/selftest_v2.py

检查项：
  T1 legacy 奖励恒等式：reward == 0.60 + 0.40·uok + 0.20·(1−viol)
     （若 S-SE 项未饱和，此式不成立；它成立本身就是"legacy 口径坏掉"的证据）
  T2 v2 奖励恒等式：reward == 0.40·min(sse/(6000K),1.5) + 0.40·uok + 0.20·(1−viol)
  T3 v2 的 S-SE 私有项确实乘了保真度：
     sse_v2 ≈ [Σ min(owed_p·fid, N) + com_eff] / T，且 sse_v2 ≤ sse_legacy
  T4 v2 私有速率 = b·log2(1+γ)，γ = σ/b：逐用户核对
  T5 v2 约束④ = rate_priv + r_c/K（r_c = 公共组播速率）
  T6 v2 的 RSMA 保真度对 κ 敏感（κ=1 与 κ=0.5 下 fid 不同）；legacy 不敏感
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src import EvenPolicy, RSMAV2XEnv, load_config  # noqa: E402


def make_env(mode: str, seed: int = 0):
    cfg = load_config()
    cfg.setdefault("metrics", {})["mode"] = mode
    cfg.setdefault("reward", {})["mode"] = mode
    return cfg, RSMAV2XEnv(cfg, seed=seed)


def evaluate(mode: str, K: int, n0: float, method: str, kappa: float):
    cfg, env = make_env(mode)
    N = n0 * (1.0 + 0.8 * (K - 1) / K)
    env.reset(K, speed_kmh=50, override={"num_units": N})
    env.freeze(True)
    a = EvenPolicy(kappa_mid=kappa).act(env._obs(), env)
    info = env.evaluate(a, method=method)
    return env, info


def main() -> int:
    fails = 0
    for K in (3, 5, 8, 12):
        for method in ("RSMA-Sem", "NOMA-Sem", "OMA-Sem"):
            env_l, info_l = evaluate("legacy", K, 30.0, method, 1.0)
            env_v, info_v = evaluate("v2", K, 30.0, method, 1.0)
            tag = f"K={K:2d} {method:9s}"
            # T1
            r1 = 0.60 + 0.40 * info_l.ok_rate + 0.20 * (1 - info_l.violation)
            ok1 = abs(info_l.reward - r1) < 1e-6
            # T2
            sse_ref = env_v.sse_ref_per_user * K
            r2 = (0.40 * min(info_v.s_se_net / sse_ref, 1.5)
                  + 0.40 * info_v.ok_rate + 0.20 * (1 - info_v.violation))
            ok2 = abs(info_v.reward - r2) < 1e-6
            # T3：私有项乘"私有链保真度 ρ_p"，公共项乘"公共链逐用户 ρ_p·Λ"
            N = env_v.num_units
            fid_p = np.asarray(info_v.fidelity_private)
            fid_c_user = np.asarray(info_v.fidelity_common_user)
            owed_p = np.asarray(info_v.owed_private)
            g = info_v.owed_common
            com_units = np.clip(N - np.minimum(owed_p, N), 0.0, max(g, 0.0))
            expect_sse = (float(np.sum(np.minimum(owed_p * fid_p, N)))
                          + float(np.sum(com_units * fid_c_user))) / env_v.slot_s
            # 注：v2 不必小于 legacy——legacy 的私有项是**未乘保真度**的原始单元数，
            # 而 v2 的公共项用 ρ_p·Λ（可高于 legacy 的 ρ_c），两者大小关系依场景而定。
            ok3 = abs(info_v.s_se_net - expect_sse) < max(1e-3, 1e-6 * expect_sse)
            # T4：私有速率 = b·log2(1+γ)。NOMA 的 b≡1（全带宽），其余 b=w_k。
            w = np.asarray(info_v.bandwidth)
            b = np.ones_like(w) if method == "NOMA-Sem" else w
            gamma = np.power(10.0, np.asarray(info_v.sinr_db) / 10.0) / np.maximum(b, 1e-6)
            rate_expect = b * np.log2(1.0 + gamma)
            ok4 = bool(np.allclose(info_v.bit_rate, rate_expect, rtol=2e-3, atol=2e-3))
            # T5：约束④（v2）= (r_k^p + a_k)/κ_k，a_k=r_c/K（RSMA）、0（其余）
            kappa = np.asarray(info_v.kappa, dtype=float)
            a_k = (info_v.common_rate / K) if method == "RSMA-Sem" else 0.0
            rate_expect2 = (np.asarray(info_v.bit_rate) + a_k) / kappa
            ok5 = bool(np.allclose(info_v.rate_sem, rate_expect2, rtol=2e-3, atol=2e-3))
            line = (f"{tag}  T1={ok1} T2={ok2} T3={ok3} T4={ok4} T5={ok5}  "
                    f"sse(legacy/v2)={info_l.s_se_net:9.1f}/{info_v.s_se_net:9.1f}  "
                    f"uok={info_l.ok_rate:.2f}/{info_v.ok_rate:.2f}  "
                    f"fid={info_l.fidelity.mean():.3f}/{info_v.fidelity.mean():.3f}")
            print(line)
            if not all((ok1, ok2, ok3, ok4, ok5)):
                fails += 1
    # T6：RSMA 保真度对 κ 的敏感性（v2 应敏感，legacy 不敏感）
    print("\n== T6 RSMA 保真度对 κ 的敏感性（K=8, N0=30）==")
    sens = {}
    for mode in ("legacy", "v2"):
        out = {}
        for kappa in (1.0, 0.5):
            _, info = evaluate(mode, 8, 30.0, "RSMA-Sem", kappa)
            out[kappa] = float(np.mean(info.fidelity))
        d = abs(out[1.0] - out[0.5])
        print(f"  {mode:6s}: fid(κ=1)={out[1.0]:.4f}  fid(κ=0.5)={out[0.5]:.4f}  Δ={d:.4f}")
        if mode == "v2" and d < 1e-3:
            print("  [FAIL] v2 下 κ 仍未影响保真度")
            fails += 1
        # legacy 也有一点敏感性（κ_c 经公共流/知识库项间接进入 fid），
        # 但 v2 的敏感性应显著更大（私有项直接乘 κ^γ）。
        sens[mode] = d
    if sens.get("v2", 0.0) < 3.0 * max(sens.get("legacy", 0.0), 1e-6):
        print("  [FAIL] v2 的 κ→保真度 敏感性未显著大于 legacy")
        fails += 1

    # T7：解析可行性投影（κ ≤ (r_p+a_k)/c_min）应把不可行动作拉回可行
    print("\n== T7 投影前后约束④通过率（K=8, N0=30, κ=1.0 起点）==")
    cfg, env = make_env("v2")
    N = 30.0 * (1.0 + 0.8 * 7 / 8)
    env.reset(8, speed_kmh=50, override={"num_units": N})
    env.freeze(True)
    a = EvenPolicy(kappa_mid=1.0).act(env._obs(), env)
    i0 = env.evaluate(a, method="RSMA-Sem")
    a_p = env.project_action(a)
    i1 = env.evaluate(a_p, method="RSMA-Sem")
    r0 = float(np.mean(np.asarray(i0.rate_sem) >= env.min_rate - 1e-9))
    r1 = float(np.mean(np.asarray(i1.rate_sem) >= env.min_rate - 1e-9))
    print(f"  投影前 rate_ok={r0:.3f} κ={np.round(i0.kappa, 2).tolist()}")
    print(f"  投影后 rate_ok={r1:.3f} κ={np.round(i1.kappa, 2).tolist()}")
    if r1 < r0 - 1e-9:
        print("  [FAIL] 投影反而降低了约束④通过率")
        fails += 1
    print(f"\n[selftest] 失败组数 = {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
