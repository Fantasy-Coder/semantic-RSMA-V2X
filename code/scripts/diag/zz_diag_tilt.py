# -*- coding: utf-8 -*-
"""带宽倾斜扫描：把 w 往组播最弱成员倾斜，能否抬高 r_c / S-SE？

公共流 r_c = min_k C_c,k 由最弱成员决定。三方法同分 Σw=1，所以
"给弱用户多分带宽"是**合法的**资源分配决策（不是改指标），
只要它在 S-SE 上真有收益，就应当交给策略学出来。

实现方式：在 env.step 之外包一层，把 EvenPolicy 的动作里的 w 维重写为
    w_k ∝ w_k^base · exp(λ · max(−SNR_k, 0)/10)，再归一化
（w 维在动作里是 sigmoid 后的相对权重，env 只会再归一化一次，
 故直接覆盖该维即可，不触碰任何记账规则）。

★ 会计更正（2026-12-18，第 7 条）：本项目**不存在**"固定分母重计"这回事。
   S-SE 的定义就是 Σ_k (有效单元)_k / (Σ_k w_k·T)，Σ_k w_k = 1 恒成立，
   ⇒ 分母恒为 1 份 T、与 w 怎么分**无关**。旧版脚本另外减了一次 w_k
   （`/ (w_k·T)`）再把"再除以 T"当修正 —— 那是凭空多除一个 w_k，
   g=0 时甚至除以 0 打出 0.00。现统一：S-SE 直接读 info.s_se_net，
   另列"总有效单元数 eff"作分子口径，便于分辨"搬多了"与"解准了"。

本脚本对 g∈{0, 0.25, 0.5, 0.75} × tilt λ∈{0, 0.5, 1, 2, 4, 8} 做多 seed 扫描。
"""
import _bootstrap  # noqa: F401  (把 code/ 放进 sys.path 并切工作目录)
import numpy as np
from src.env import RSMAV2XEnv
from src.config import load_config
from src.baselines import EvenPolicy

K = 8
N_SEED = 6
STEPS = 60
CFG = load_config("configs/default.yaml")


def _tilt_act(pol, obs, env, tilt):
    """取基准动作，再把 w 维按"弱用户多分"倾斜（tilt=None 表示不动）。"""
    a = np.array(pol.act(obs, env, deterministic=True), dtype=float)
    if tilt is None:
        return a
    s_db = 10.0 * np.log10(np.maximum(env.channel.snr_linear(1.0), 1e-12))
    boost = np.exp(float(tilt) * np.clip(-s_db, 0.0, None) / 10.0)
    base_w = np.maximum(np.array(env.decode_action(a)["w"], dtype=float), 1e-9)
    tgt = base_w * boost
    tgt = tgt / np.sum(tgt)
    # ★ w 的编码是 w = w_floor/K + (1−w_floor)·softmax(a)，必须先减掉下界、
    #   再取 logit，否则 softmax(logit(p)) = p 只在 p 已归一化时才成立，
    #   下界那一项会让倾斜几乎被冲掉（曾因此得到"倾斜完全无效"的假象）。
    fl = env.w_floor / K
    r = np.clip((tgt - fl) / max(1.0 - env.w_floor, 1e-9), 1e-4, None)
    r = r / np.sum(r)
    i0 = 1 + 2 * K
    a[i0:i0 + K] = np.log(r)
    return a


def probe(g, rho, tilt, seeds):
    env = RSMAV2XEnv(CFG, seed=0)
    pol = EvenPolicy(rho_mid=rho, g_mid=g)
    acc = dict(sse=0.0, eff=0.0, ok=0.0, satm=0.0, rc=0.0, fidc=0.0, satp=0.0,
               satc=0.0, wmin=0.0, n=0)
    for sd in seeds:
        env.seed = sd
        obs = env.reset(K, speed_kmh=50, override={"fixed_share": g})
        pol.reset()
        for _ in range(STEPS):
            a = _tilt_act(pol, obs, env, tilt)
            obs, r, done, info = env.step(a, method=RSMAV2XEnv.METHOD_RSMA_SEM)
            # 分母恒为 1 份 T（Σ_k w_k = 1），故 s_se_net 本身与 w 无关地可比。
            acc["sse"] += info.s_se_net
            # 分子口径：Σ_k 有效单元（私有已含 ρ_k，公共按 ρ_c 计）。
            acc["eff"] += float(np.sum(env._dbg_prv * np.clip(info.fidelity, 0, 1))
                                + np.sum(env._dbg_com * float(env._dbg_fid_c)))
            acc["ok"] += info.ok_rate
            acc["satm"] += info.mean_sat
            acc["rc"] += float(info.common_rate)
            acc["fidc"] += float(env._dbg_fid_c)
            acc["satp"] += float(np.mean(env._dbg_ok))     # 达标口径（s_se_net 不乘掩膜）
            acc["satc"] += float(min(env._dbg_owed_c, env.G_shared) / max(env.G_shared, 1e-9)) \
                if env.G_shared > 1e-9 else 0.0
            acc["wmin"] += float(np.min(info.bandwidth))
            acc["n"] += 1
            if done:
                break
    for k in acc:
        if k != "n":
            acc[k] /= acc["n"]
    return acc


def main():
    seeds = list(range(N_SEED))
    print(f"K={K} seeds={seeds} steps={STEPS} rho=0.4 (EvenPolicy + 外部倾斜 w)")
    print("S-SE = s_se_net（分母恒为 1 份 T，与 w 分配无关）；eff = 每拍总有效语义单元")
    print(f"{'g':>5} {'tilt':>5} | {'S-SE':>9} {'eff':>8} {'uok':>6} {'sat_m':>6} "
          f"{'r_c':>6} {'fid_c':>6} {'sat_c':>6} {'w_min':>6}")
    for g in (0.0, 0.25, 0.5, 0.75):
        for tilt in (None, 0.5, 1.0, 2.0, 4.0, 8.0):
            a = probe(g, 0.4, tilt, seeds)
            t = "-" if tilt is None else f"{tilt:.1f}"
            print(f"{g:5.2f} {t:>5} | {a['sse']:9.2f} {a['eff']:8.3f} {a['ok']:6.3f} "
                  f"{a['satm']:6.3f} {a['rc']:6.3f} {a['fidc']:6.3f} {a['satc']:6.3f} "
                  f"{a['wmin']:6.3f}")
        print()


if __name__ == "__main__":
    main()
