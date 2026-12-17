"""
  s1_smoke.py —— 回归测试：口径修复后的物理一致性断言（全自动判定）
---------------------------------------------------------------------
  与 smoke_test.py（打印数值、人工核对）互补。本脚本只断言"结构与
  物理口径"，不绑定具体数值，换机器 / 换随机种子都应全绿：

    T1  rsma_sinr 解析恒等式
        a) p_c=0 锚点：σ_p ≡ oma_sinr（关公共流后 RSMA 严格退化 OMA）
        b) SIC 残余公式：σ_p ≡ p_k·γ0/(1 + β_sic·p_c·γ0_k)
        c) σ_p 与带宽份额 w 无关（"全带宽口径"契约）
    T2  四方法 × EvenPolicy × K∈{3,5,8} × 3 时隙：跑通 + 全程有限
    T3  基线策略（Random / SNR-Greedy / ModelBased）act + evaluate 合法
    T4  A/B 消融：common_block_share=0 ⇒ RSMA-Sem ≡ OMA-Sem 逐字段恒等
        （含 rate_sem / user_ok / reward）；默认开关 ⇒ common_rate > 0
    T5  同 seed 可复现：两个 env 实例 reset 出逐位相同的信道（A/B 前提）
    T6  NOMA SIC 解析核对（K=2 / K=3，含乱序输入）+ 弱用户优先功率纪律
    T7  user_ok 蕴含约束④：达标用户必有 rate_sem ≥ min_rate

  运行：python scripts/s1_smoke.py   （退出码 0=全过，1=有失败）
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import (EvenPolicy, ModelBasedPolicy, RandomPolicy, RSMAV2XEnv,
                 SNRGreedyPolicy, load_config)
from src.rsma import noma_power_from_beta, noma_sinr, oma_sinr, rsma_sinr

_N_PASS = 0
_N_FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    """单条断言：真记 PASS，假记 FAIL 并带细节。"""
    global _N_PASS, _N_FAIL
    if cond:
        _N_PASS += 1
        print(f"  [PASS] {name}")
    else:
        _N_FAIL += 1
        print(f"  [FAIL] {name}  {detail}")


# ----------------------------------------------------------------------
# T1：rsma_sinr 解析恒等式（随机信道，单位功率 SNR 跨度约 50 dB）
# ----------------------------------------------------------------------
def t1() -> None:
    print("=" * 70)
    print("T1) rsma_sinr 解析恒等式")
    rng = np.random.default_rng(7)
    sic_db = -60.0
    beta_sic = 10.0 ** (sic_db / 10.0)
    p_c = 0.3
    for K in (3, 5, 8):
        g = 10.0 ** rng.uniform(-3.0, 2.0, K)     # 单位功率 SNR
        p = rng.uniform(0.02, 1.0, K)             # 私有流功率
        w = rng.uniform(0.05, 0.5, K)
        w = w / w.sum()

        # a) p_c=0 锚点：SIC 残余与泄漏都消失，σ_p 退化为 P_k·γ0_k
        _, sig_p0 = rsma_sinr(g, 0.0, p, w, leakage=0.0, sic_imperfection_db=sic_db)
        ref0 = oma_sinr(g, p)
        check(f"T1a p_c=0 锚点 σ_p≡oma_sinr (K={K})",
              np.allclose(sig_p0, ref0, rtol=1e-9, atol=1e-15),
              f"max|Δ|={np.max(np.abs(sig_p0 - ref0)):.3e}")

        # b) SIC 残余公式：σ_p = p_k·γ0_k / (1 + β_sic·p_c·γ0_k)
        _, sig_p = rsma_sinr(g, p_c, p, w, leakage=0.0, sic_imperfection_db=sic_db)
        ref_p = p * g / (1.0 + beta_sic * p_c * g)
        check(f"T1b SIC 残余公式 σ_p≡p·g/(1+β·p_c·g) (K={K})",
              np.allclose(sig_p, ref_p, rtol=1e-9, atol=1e-15),
              f"max|Δ|={np.max(np.abs(sig_p - ref_p)):.3e}")

        # c) σ_p 与带宽份额 w 无关（leakage=0 时严格成立）
        w2 = rng.uniform(0.05, 0.5, K)
        w2 = w2 / w2.sum()
        _, sig_p2 = rsma_sinr(g, p_c, p, w2, leakage=0.0, sic_imperfection_db=sic_db)
        check(f"T1c σ_p 与带宽份额 w 无关 (K={K})",
              np.allclose(sig_p, sig_p2, rtol=1e-9, atol=1e-15),
              f"max|Δ|={np.max(np.abs(sig_p - sig_p2)):.3e}")


# ----------------------------------------------------------------------
# T2：四方法 × EvenPolicy × K∈{3,5,8} × 3 时隙
# ----------------------------------------------------------------------
def t2(cfg) -> None:
    print("=" * 70)
    print("T2) 四方法 × EvenPolicy × K∈{3,5,8} × 3 时隙（跑通 + 有限）")
    env = RSMAV2XEnv(cfg, seed=0)
    pol = EvenPolicy()
    for K in (3, 5, 8):
        obs = env.reset(K, speed_kmh=50)
        check(f"T2 obs 维度 = 3K+3 (K={K})", obs.shape == (3 * K + 3,))
        check(f"T2 act_dim = 1+3K (K={K})", env.act_dim == 1 + 3 * K)
        for method in RSMAV2XEnv.ALL_METHODS:
            ok_all = True
            for _ in range(3):
                a = pol.act(obs, env)
                obs, r, done, info = env.step(a, method=method)
                ok_all &= (np.isfinite(r)
                           and np.all(np.isfinite(info.owed_units))
                           and np.all(np.isfinite(info.delay_ms))
                           and np.all(np.isfinite(info.rate_sem))
                           and np.all(info.owed_units >= -1e-9)
                           and info.method == method)
            check(f"T2 {method:10s} K={K} 3 步跑通且数值有限", ok_all)


# ----------------------------------------------------------------------
# T3：基线策略 act + env.evaluate（K=5）
# ----------------------------------------------------------------------
def t3(cfg) -> None:
    print("=" * 70)
    print("T3) 基线策略 act + evaluate（K=5）")
    env = RSMAV2XEnv(cfg, seed=3)
    obs = env.reset(5, speed_kmh=50)
    pols = [RandomPolicy(seed=11, scale=2.0),
            SNRGreedyPolicy(),
            ModelBasedPolicy(pop=12, n_gen=6, seed=11)]
    for pol in pols:
        tag = getattr(pol, "name", pol.__class__.__name__)
        a = pol.act(obs, env)
        check(f"T3 {tag:11s} 动作维度合法且有限",
              a.shape == (env.act_dim,) and bool(np.all(np.isfinite(a))))
        info = env.evaluate(a)
        check(f"T3 {tag:11s} evaluate 账目有限",
              np.isfinite(info.reward)
              and bool(np.all(np.isfinite(info.owed_units)))
              and bool(np.all(np.isfinite(info.rate_sem))))


# ----------------------------------------------------------------------
# T4：A/B 消融 —— common_block_share=0 时 RSMA-Sem ≡ OMA-Sem
# ----------------------------------------------------------------------
def t4(cfg) -> None:
    print("=" * 70)
    print("T4) A/B 消融：公共流关 ⇒ RSMA-Sem ≡ OMA-Sem；默认开 ⇒ common_rate>0")
    # A 组：关闭公共流（b_c_share=0 ⇒ rsma_on=False ⇒ p_c≡0 走 OMA 口径）
    env = RSMAV2XEnv(cfg, seed=5)
    env.reset(5, speed_kmh=50, override={"common_block_share": 0})
    env.freeze(True)
    a = EvenPolicy().act(env._obs(), env)
    i_rsma = env.evaluate(a, method=RSMAV2XEnv.METHOD_RSMA_SEM)
    i_oma = env.evaluate(a, method=RSMAV2XEnv.METHOD_OMA_SEM)

    # 数组字段逐元素恒等（口径修复的核心回归点：rate_sem 也必须恒等）
    arr_fields = ("owed_units", "fidelity", "success_prob", "delay_ms",
                  "user_ok", "rate_sem", "bit_rate", "satisfaction",
                  "semantic_rate", "s_se")
    for f in arr_fields:
        x, y = np.asarray(getattr(i_rsma, f)), np.asarray(getattr(i_oma, f))
        check(f"T4 关公共流 {f:13s} ≡ OMA",
              np.allclose(x, y, rtol=1e-9, atol=1e-12),
              f"max|Δ|={np.max(np.abs(x.astype(float) - y.astype(float))):.3e}")
    # 标量字段恒等
    for f in ("reward", "s_se_net", "violation", "ok_rate", "common_rate"):
        check(f"T4 关公共流 {f:13s} ≡ OMA",
              abs(getattr(i_rsma, f) - getattr(i_oma, f)) < 1e-12)
    # 公共流账目清零
    check("T4 关公共流 p_public=0", float(i_rsma.p_public) == 0.0)

    # B 组：同 seed 新实例（默认公共开）——开关灵敏度
    env_b = RSMAV2XEnv(cfg, seed=5)
    env_b.reset(5, speed_kmh=50)
    env_b.freeze(True)
    check("T4 同 seed 信道逐位一致（A/B 可比前提）",
          np.array_equal(env.channel.snr_linear(1.0), env_b.channel.snr_linear(1.0)))
    i_on = env_b.evaluate(a, method=RSMAV2XEnv.METHOD_RSMA_SEM)
    check("T4 默认开公共流 common_rate>0 且 p_public>0",
          i_on.common_rate > 0.0 and float(i_on.p_public) > 0.0,
          f"common_rate={i_on.common_rate:.4f}")


# ----------------------------------------------------------------------
# T5：同 seed 可复现（A/B 消融的物理前提）
# ----------------------------------------------------------------------
def t5(cfg) -> None:
    print("=" * 70)
    print("T5) 同 seed 可复现")
    ea = RSMAV2XEnv(cfg, seed=99)
    eb = RSMAV2XEnv(cfg, seed=99)
    oa = ea.reset(5, speed_kmh=50)
    ob = eb.reset(5, speed_kmh=50)
    check("T5 同 seed 信道逐位一致",
          np.array_equal(ea.channel.snr_linear(1.0), eb.channel.snr_linear(1.0)))
    check("T5 同 seed 观测逐位一致", np.array_equal(oa, ob))
    ec = RSMAV2XEnv(cfg, seed=100)
    ec.reset(5, speed_kmh=50)
    check("T5 异 seed 信道不同（防退化）",
          not np.allclose(ea.channel.snr_linear(1.0), ec.channel.snr_linear(1.0)))


# ----------------------------------------------------------------------
# T6：NOMA SIC 解析核对 + 弱用户优先功率纪律
# ----------------------------------------------------------------------
def t6() -> None:
    print("=" * 70)
    print("T6) NOMA SIC 解析核对")
    # K=2：弱用户 SIC 前承受强用户干扰（按受害用户信道衰减），
    #      强用户解完所有流后只剩噪声
    g = np.array([1e-3, 10.0])              # [弱, 强]
    p = np.array([0.6, 0.4])
    out = noma_sinr(g, p)
    ref = np.array([p[0] * g[0] / (p[1] * g[0] + 1.0),   # 弱：p_w·g_w/(p_s·g_w+1)
                    p[1] * g[1]])                        # 强：p_s·g_s
    check("T6 K=2 SIC 解析（弱受强干扰 / 强只看噪声）",
          np.allclose(out, ref, rtol=1e-12, atol=1e-15),
          f"out={out}  ref={ref}")

    # K=3 乱序输入：order=argsort(γ0) 由弱到强，逐级剥离
    g3 = np.array([10.0, 1e-3, 0.1])        # [强, 弱, 中]（故意乱序）
    p3 = np.array([0.2, 0.5, 0.3])
    out3 = noma_sinr(g3, p3)
    ref3 = np.array([                                     # 按数组下标排列
        p3[0] * g3[0],                                    # 用户0 最强：无干扰
        p3[1] * g3[1] / ((p3[0] + p3[2]) * g3[1] + 1.0),  # 用户1 最弱：受 {0,2} 干扰
        p3[2] * g3[2] / (p3[0] * g3[2] + 1.0),            # 用户2 中等：只受 {0} 干扰
    ])
    check("T6 K=3 乱序输入 SIC 解析",
          np.allclose(out3, ref3, rtol=1e-12, atol=1e-15),
          f"out={out3}  ref={ref3}")

    # 弱用户优先功率纪律：同份额下弱信道分更多功率、且 Σp = p_tx
    pw = noma_power_from_beta(np.array([0.5, 0.5]), g, 1.0)
    check("T6 弱用户分更多功率 且 Σp=p_tx",
          pw[0] > pw[1] and abs(pw.sum() - 1.0) < 1e-12,
          f"p_weak={pw[0]:.3f} p_strong={pw[1]:.3f}")


# ----------------------------------------------------------------------
# T7：user_ok 蕴含约束④（rate_sem ≥ min_rate）
# ----------------------------------------------------------------------
def t7(cfg) -> None:
    print("=" * 70)
    print("T7) user_ok 蕴含约束④：达标用户必有 rate_sem ≥ min_rate")
    env = RSMAV2XEnv(cfg, seed=7)
    env.reset(5, speed_kmh=50)
    rng = np.random.default_rng(13)
    for method in RSMAV2XEnv.ALL_METHODS:
        a = rng.normal(0.0, 2.0, env.act_dim)   # 极端动作制造多样化 rate_sem
        info = env.evaluate(a, method=method)
        ok = np.asarray(info.user_ok, dtype=bool)
        if ok.any():
            lo = float(np.min(np.asarray(info.rate_sem)[ok]))
            check(f"T7 {method:10s} 达标 ⇒ rate_sem≥min_rate",
                  lo >= env.min_rate - 1e-9,
                  f"min(rate_sem|ok)={lo:.4f} < min_rate={env.min_rate}")
        else:
            check(f"T7 {method:10s} 达标 ⇒ rate_sem≥min_rate", True,
                  "(无达标用户，跳过)")


def main() -> None:
    cfg = load_config()
    t1()
    t2(cfg)
    t3(cfg)
    t4(cfg)
    t5(cfg)
    t6()
    t7(cfg)
    print("=" * 70)
    print(f"回归结果：{_N_PASS} 通过 / {_N_FAIL} 失败")
    sys.exit(1 if _N_FAIL else 0)


if __name__ == "__main__":
    main()
