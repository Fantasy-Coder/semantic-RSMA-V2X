# -*- coding: utf-8 -*-
"""
zz_sem_sse_probe.py —— S-SE 对「压缩比 κ」的敏感性探针 v3
================================================================================
背景
  当前仿真里 "κ 自适应" 实际上是空转的：
    · κ 只影响 ① 包大小 payload ∝ κ → 传输时延/搬运量；
              ② 保真度 ρ_eff = ρ_snr(SNR)·κ^{γ(SNR)}；
              ③ 计算功耗 p0+p1(1/κ−1) 与编码时延。
  K=8、ρ=0.5、w∝1/γ0 这样的配置下，私有块速率远超需求，
  κ<1 带来的"搬运量增加"全被 num_units 截断吃掉，
  于是 κ 只剩下"降保真 + 费电"两个副作用 → 最优 κ 恒为 1。
  探针 v1/v2 已经证实：三个口径（bit-carrier / sem-broadcast / 纯语义比）
  下 κ 扫描都单调，κ=1 最优。

本探针要回答的问题
  "如果 KS 收益真实存在（压缩确实让同一块带宽装更多语义），
   它会不会改变 κ 的最优值、并在什么 SNR 区间起作用？"

做法
  不改 env，只把 ρ_eff 里的 κ 指数从"固定 γ"换成符合 KS 文献叙事的形式：
      γ_KS(SNR) = c_low                                  , SNR < S_lo
                 c_high · σ((SNR − S_mid)/W)             , 中间过渡
                 c_high                                 , SNR > S_hi
      ⇒ 弱用户（低 SNR）压缩"几乎不掉保真"（先把内容传回去）
      ⇒ 强用户（高 SNR）压缩代价显著（不压）
  对比三种 (c_low, c_high)：
      (0.00, 1.00)  完全 KS 口径（弱用户无压缩损失）
      (0.20, 1.00)  温和 KS
      (1.00, 1.00)  = 现在的固定 γ=1（对照组）
  扫描 S-SE 与 uok 随 κ 的变化，输出 results/sem_sse_probe/sem_sse_ks.csv。

用途
  · 若 KS 口径下最优 κ < 1 —— 说明 "κ 自适应" 值得做，只是当前保真度
    模型太严；论文讨论节可以据此说明口径假设对结论的影响。
  · 若到 κ_min 仍单调 —— 说明问题在"截断"，需要 K 更大/SNR 更低才会看到
    KS 的好处；中期答辩可以把 κ 观察窗口限定在"kappa_min 的止损作用"。
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import RSMAV2XEnv, TiltedEvenPolicy, load_config, results_dir
from src.baselines import _inv_kappa

SEEDS = (1000, 1234, 2024, 777)
KAPPA_GRID = (0.25, 0.35, 0.45, 0.55, 0.70, 0.85, 1.00)
NSTEPS = 120
PROFILES = {
    "fixed_g1": (1.0, 1.0),      # 对照：现状
    "mild_ks": (0.2, 1.0),       # 温和 KS
    "full_ks": (0.0, 1.0),       # 完全 KS
}


def kappa_exp_ks(snr_db: np.ndarray, c_low: float, c_high: float,
                 s_mid: float = 12.0, width: float = 6.0) -> np.ndarray:
    z = (np.asarray(snr_db, dtype=float) - s_mid) / max(width, 1e-6)
    sig = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
    return c_low + (c_high - c_low) * sig


def run(profile: str, kappa: float, seeds=SEEDS, K: int = 8):
    cfg = load_config()
    c_lo, c_hi = PROFILES[profile]
    env0 = RSMAV2XEnv(cfg, seed=seeds[0])
    N = env0.num_units
    sse_cap = N * K / env0.slot_s
    acc = []
    for s in seeds:
        env = RSMAV2XEnv(cfg, seed=s)
        env.reset(K, 50.0)
        env.freeze(True)
        pol = TiltedEvenPolicy(rho_mid=0.50, kappa_mid=kappa)
        for _ in range(NSTEPS):
            a = pol.act(env._obs(), env)
            a[1:1 + K] = _inv_kappa(np.full(K, kappa), env.kappa_min, env.kappa_max)
            # 走一遍 env 拿原始 info
            _, _, _, info = env.step(a, method=env.METHOD_RSMA_SEM)
            # 事后重算：把 ρ_eff 的 κ 指数换成 KS 口径，其余量不变
            snr_db = 10.0 * np.log10(np.maximum(env._to_band(
                info.sinr_db_to_lin() if hasattr(info, "sinr_db_to_lin") else
                np.power(10.0, info.sinr_db / 10.0), info.bandwidth), 1e-12))
            snr_db = info.sinr_db          # 私有块 SINR（dB），env 已算好
            g_new = kappa_exp_ks(snr_db, c_lo, c_hi)
            g_old = env.sem.kappa_exponent(snr_db)
            fid_new = np.clip(env.sem.fidelity(snr_db)
                              * np.power(info.kappa, g_new), 0.0, 1.0)
            fid_old = np.clip(env.sem.fidelity(snr_db)
                              * np.power(info.kappa, g_old), 0.0, 1.0)
            ratio = np.where(fid_old > 1e-9, fid_new / fid_old, 1.0)
            fid = np.clip(info.fidelity * ratio, 0.0, 1.0)
            owed = np.minimum(info.owed_units, N)
            ok = info.user_ok.astype(float)
            acc.append((np.sum(owed * fid * ok) / env.slot_s,
                        float(np.mean(ok)), float(np.mean(fid))))
            if env.t >= env.episode_len:
                env.reset(K, 50.0)
                env.freeze(True)
                pol.reset()
    m = np.mean(np.array(acc), axis=0)
    return {"profile": profile, "kappa": kappa,
            "norm": float(m[0]) / sse_cap, "uok": float(m[1]),
            "fid": float(m[2])}


def main():
    rows = [run(p, k) for p in PROFILES for k in KAPPA_GRID]
    out = results_dir(load_config(), "sem_sse_probe")
    path = os.path.join(out, "sem_sse_ks.csv")
    keys = ["profile", "kappa", "norm", "uok", "fid"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{'profile':9s} {'kappa':>5s} {'S-SE norm':>10s} {'uok':>6s} {'fid':>6s}")
    for p in PROFILES:
        sub = [r for r in rows if r["profile"] == p]
        for r in sub:
            mark = "  <-- best" if r is max(sub, key=lambda x: x["norm"]) else ""
            print(f"{p:9s} {r['kappa']:5.2f} {r['norm']:10.4f} "
                  f"{r['uok']:6.3f} {r['fid']:6.3f}{mark}")
    print(f"→ {path}")


if __name__ == "__main__":
    main()
