# -*- coding: utf-8 -*-
"""SCA/BCD 备用方案：以"环境本身"为 oracle 的逐时隙静态优化器。

背景（docs/实验记录 §6.7）：DDPG 在这一环境里追不平 Even 基线，瓶颈是
"提出好动作"（actor 找到的 ρ/κ/g 点本身不够好，而 critic 在 1.2 万步里
没有把动作→奖励的映射学到可用的精度）。按开题时的设计，DRL 是主方法，
数学迭代是**备用手段**——先保证方法可行（有下界），再谈端到端。

做法（BCD：块坐标 + 差分进化）：
  · 码本预演：先用若干个 Even 候选策略（ρ,κ,g 三档网格）在**同一批**信道
    轨迹上各滚一遍，按 (seed, t) 得到最好的初始点 a0。这一步只读环境，
    不修改基线，评测时基线照旧独立跑。
  · 块结构：A = (ρ, κ̄, g)  连续全局块（3 维）
            B = 逐用户 (κ 偏差, β, w)，在 A 固定后按"用户相对信噪比"排序
                做**对称**参数化：强用户给更多功率/带宽、更弱保真度要求，
                只用一个倾斜量 λ 描述（K 大时把 3K 维降到 1 维）。
  · 外层：对 (ρ, κ̄, g, λ) 做差分进化（population 12，6 代，局部种子 = a0）+
    最后一轮坐标半宽减半的局部精修。
  · 每一步都是对 env.evaluate(·) 的**真实调用**（30 次/时隙量级），
    奖励取环境自己的奖励函数，与 DRL 完全同一口径 ⇒ 不作弊、不弱化基线。

动作空间的两个硬事实（env.decode_action，act_dim = 3+3K）：
  · κ 偏差维会被中心化后乘 KAPPA_DEV_SCALE=0.5，而且是 sigmoid 的**输入**
    的一部分，所以整个偏差向量平移任何常数都等价 ⇒ κ 与均值维锁死在
    **一维**（K 个 κ 只能同增同减）。Σ-exp 之和是自由的，只是整段平移
    任意实数（含 |平移|>3，因为_repair 截断后的和依然是在 R 内任取）。
  · 下标 1+3K 同时是 g_s 的输入和 w 段（下标 2+2K…2+3K−1）的**最后一维**
    ⇒ g 与第 K 个用户的带宽 logit 共用一维，不可能同时精确。

用法：python dd_sca.py [--K 8] [--speed 50] [--seeds 4] [--steps 100] [--tag dd_sca1]
"""
import os, sys, argparse, time
from pathlib import Path

# 路径锚定在本文件上：scripts/ 的上一级就是 code/。
# 这样仓库整体迁移（盘符、上级目录改名）都不用改脚本。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src import RSMAV2XEnv, build_cfg_from_args, get_parser, results_dir

KAPPA_DEV_SCALE = 0.5      # 与 env.KAPPA_DEV_SCALE 保持一致（decode 里用）
ACT_CLIP = 3.0             # 与 env._repair 的截断界保持一致


def _lgt(v):
    """标量 logit（夹到 [1e-4, 1-1e-4]）。"""
    p = float(np.clip(v, 1e-4, 1 - 1e-4))
    return float(np.log(p / (1.0 - p)))


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def _softmax(x):
    x = np.asarray(x, float) - float(np.max(x))
    e = np.exp(x)
    return e / e.sum()


def _center_clip(dev, bound=ACT_CLIP):
    """去均值后再按 max-min 等比压缩到 [-bound, bound]（保持去均值）。"""
    dev = np.asarray(dev, float)
    dev = dev - dev.mean()
    span = float(np.max(dev) - np.min(dev))
    if span > 2 * bound:
        dev = dev * (2 * bound / span)
    return dev


def _act_from_par(env, rho, kmu, g, kap, beta, w):
    """物理参数 → 原始动作向量（decode_action 的**精确逆**，每段单独定标）。

    动作布局（act_dim = 3+3K）：
        [0]            ρ 的 logit
        [1]            κ 公共均值 logit（κ_k = κ_min+Δκ·σ(mu + 0.5·(dev−mean(dev)))）
        [2 : 2+K]      κ 逐用户偏差（中心化）
        [2+K : 2+2K]   β logits（softmax）
        [2+2K : 2+3K]  w logits（softmax），K 维
        [1+3K]         g_s 的 logit —— 与 w 段最后一维（下标 2+3K−1）**共用**。

    由于最后一个下标被 g 占用，w 段的软段只剩 K−1 个自由 logit z_1..z_{K−1}，
    第 K 个份额由 g 的 logit c 与它们共同决定：
        softmax([z_1..z_{K−1}, c])。
    因此**任何 w 目标都不可能精确**（这是动作空间的固有缺陷，见模块说明），
    本函数对 w 的处理是：保持前 K−1 维的**两两比例**（形状）不变，选一个
    公共平移 c₁，使第 K 维尽量接近目标（损失被压到最小的一侧）。
    softmax 对整段平移不变 ⇒ 只需让"z 段"与"c"的相对高低对。

    κ 段：目标 κ_k ⇒ z_k = logit((κ_k−κ_min)/Δκ)，需 dev_k−mean(dev)=2(z_k−mu)。
    """
    K = env.K
    a = np.zeros(env.act_dim, np.float64)
    a[0] = float(np.clip(_lgt((rho - env.rho_min) / (env.rho_max - env.rho_min)),
                         -ACT_CLIP, ACT_CLIP))
    mu = float(np.clip(_lgt((kmu - env.kappa_min) / (env.kappa_max - env.kappa_min)),
                       -ACT_CLIP, ACT_CLIP))
    a[1] = mu
    pk = np.clip((np.asarray(kap, float) - env.kappa_min) / (env.kappa_max - env.kappa_min),
                 1e-4, 1 - 1e-4)
    zk = np.log(pk / (1 - pk))
    a[2:2 + K] = _center_clip(2.0 * (zk - mu))
    # β：log 后整体平移使 max=0（softmax 不变），再夹到 ±3（只有极端分布才有损失）
    lb = np.log(np.maximum(np.asarray(beta, float), 1e-12))
    a[2 + K:2 + 2 * K] = np.clip(lb - np.max(lb), -ACT_CLIP, ACT_CLIP)
    # w：软段 soft = (w − w_floor/K) 归一化；log soft 的前 K−1 维保持比例
    floor = env.w_floor / K
    ww = np.maximum(np.asarray(w, float), floor + 1e-9)
    soft = ww - floor
    soft = np.maximum(soft, 1e-9)
    soft = soft / soft.sum()
    lw = np.log(soft)                          # 目标 logit（可整体平移）
    c_g = float(np.clip(_lgt((g - env.g_min) / (env.g_max - env.g_min)), -ACT_CLIP, ACT_CLIP))
    a[env.g_index] = c_g
    if env.g_dim_mode == "last":
        # 修正口径：g 独占 a[2+3K]，w 的 K 个 logit 全部自由 ⇒ 目标份额可精确表达，
        # 不需要下面的"顶掉一维"折衷（那段只服务 legacy 口径）。
        a[2 + 2 * K:2 + 3 * K] = np.clip(lw - np.max(lw), -ACT_CLIP, ACT_CLIP)
        return a
    # legacy 口径：w 段尾维被 g 占用 ⇒ 只剩 K−1 个自由 logit。第 k 个自由 logit 配给
    # **目标份额最小的 K−1 个用户**（被 g 顶掉的那一份误差落在"本来就很小"的
    # 用户身上）；自由段相对 c_g 平移，使 softmax 里自由段总概率与目标一致。
    order = np.argsort(ww, kind="stable")[:K - 1]
    head = lw[order]
    pmax = float(np.exp(lw - np.max(lw)).sum())            # 目标 softmax 总质量
    r_free = float(soft[order].sum())                      # 目标自由段总份额
    p_free = float(np.exp(lw[order] - np.max(lw)).sum()) / pmax
    sh = float(np.log(max(r_free, 1e-6)) - np.log(max(p_free, 1e-6)))
    head = head + float(np.clip(sh, -2 * ACT_CLIP, 2 * ACT_CLIP))
    head = head - float(np.mean(head)) + c_g
    lo, hi = -ACT_CLIP - float(np.min(head)), ACT_CLIP - float(np.max(head))
    if lo <= hi:
        head = head + float(np.clip(0.0, lo, hi))
    else:
        head = c_g + _center_clip(head - c_g, ACT_CLIP)
    a[2 + 2 * K:2 + 3 * K - 1] = head
    return a


def _w_from_act(env, a):
    """与 decode 同口径地算出 w（供诊断第 K 个用户的耦合误差）。"""
    K = env.K
    w_raw = _softmax(np.asarray(a, float)[2 + 2 * K:2 + 3 * K])
    return env.w_floor / K + (1.0 - env.w_floor) * w_raw


def _w_basis(env, w):
    """把目标 w 换成"动作空间里能精确表达"的一组 w logits（K 维）。

    w = w_floor/K + (1−w_floor)·softmax(z)，z 平移不变。
    先把 w 投影到可行域 [w_floor/K, 1] 并重新归一化，再取 z = log 比例，
    最后整体平移到 max(z)=0（softmax 不变，数值稳）。返回的 z 是"期望"的
    softmax 输入；实际解码时最后一维会被 g 的 logit 顶掉（见模块说明）。
    """
    K = env.K
    floor = env.w_floor / K
    w = np.maximum(np.asarray(w, float), floor + 1e-9)
    w = w / w.sum()
    # 把超出 w_floor/K 的部分重新归一化，得到"软段"份额 soft（Σsoft=1）
    soft = w - floor
    soft = soft / soft.sum()
    z = np.log(soft)                      # softmax(log soft) = soft
    z = np.where(np.isfinite(z), z, 0.0)
    return z - z.max()


def _clone_act(act, env):
    """真值拷贝并补齐长度（act_dim 依赖 K，换用户数时不够就截/补）。"""
    a = np.array(act, float).reshape(-1)
    if a.size == env.act_dim:
        return a.copy()
    out = np.zeros(env.act_dim)
    m = min(a.size, out.size)
    out[:m] = a[:m]
    return out


def _act_from_core(env, core, tilt, act=None, w_tilt=None, beta_tilt=None, kb_tilt=None):
    """核心决策 (ρ, κ̄, g, λ) → 动作向量。逐用户块围绕 act 的 β/w 对称倾斜。

    act 为 None 时以"均分"（β=1/K，w=1/K）为底。
    λ>0：强用户多分功率与带宽、κ 要求放宽（弱用户信号差，压得越狠越搬不动）。
    s_k = 标准化的相对信噪比（0 = 群体均值）。
    kb_tilt：κ 逐用户偏差的倾斜系数（单独于 λ；正 = 强用户要求更高 κ）。

    内部：先算出 β/w 的**目标物理份额**，再交给 `_act_from_par` 做精确反解
    （w 段的尾维耦合误差由反解统一处理，不再在这里硬塞 logit）。
    """
    rho, kmu, g, lam = core
    lam = 0.0 if tilt is None else float(tilt)
    K = env.K
    if act is None:
        act = np.zeros(env.act_dim)
    a = _clone_act(act, env)
    a[0] = float(np.clip(_lgt((rho - env.rho_min) / (env.rho_max - env.rho_min)),
                         -ACT_CLIP, ACT_CLIP))
    a[1] = float(np.clip(_lgt((kmu - env.kappa_min) / (env.kappa_max - env.kappa_min)),
                         -ACT_CLIP, ACT_CLIP))
    g_lin = env.channel.snr_linear(1.0)
    ls = np.log(np.maximum(g_lin[:K], 1e-12))
    s = np.clip((ls - ls.mean()) / max(ls.std(), 1e-6), -2.0, 2.0)
    s = s - s.mean()
    # 目标份额：β_k ∝ exp((b̃+λ)·s_k)，w_k ∝ exp(−(w̃+λ)·s_k)
    #   · λ>0：κ 要求与功率向强用户倾斜（β 跟着 s 走）、带宽向弱用户倾斜（w 逆向）
    #   · λ=0 且两侧系数均为 0 ⇒ β=w=1/K（Element-wise Even 的退化情形）
    beta = _softmax((0.0 if beta_tilt is None else float(beta_tilt) + lam) * s)
    w = _softmax(-(0.0 if w_tilt is None else float(w_tilt) + lam) * s)
    # κ 逐用户：κ_k = κ_min + Δκ·σ(mu + 0.5·dev_k)，dev 中心化 ⇒ κ_k 均值≈κ̄。
    # 用 logit 空间的对称倾斜：z_k = logit(p̄) + c·s_k，dev_k = 2(z_k − z̄)。
    kk = 0.0 if kb_tilt is None else float(kb_tilt)
    if abs(kk) < 1e-9:
        kap = np.full(K, kmu)
    else:
        pb = np.clip((kmu - env.kappa_min) / (env.kappa_max - env.kappa_min), 1e-4, 1 - 1e-4)
        zk = np.log(pb / (1 - pb)) + kk * s
        pk = 1.0 / (1.0 + np.exp(-zk))
        kap = env.kappa_min + (env.kappa_max - env.kappa_min) * pk
    return _act_from_par(env, rho, kmu, g, kap, beta, w)


def _w_full(env, s, lam):
    """自由布局下 w 的目标份额（与 `_act_from_par` 的耦合近似解耦后的理想值）。

    原布局里 w 的 K 维 logit 有一维被 g 顶掉，`_act_from_par` 只能保住
    前 K−1 个份额的次序；这里直接给出"带宽向弱用户倾斜"的完整 K 维结果，
    供诊断"布局耦合到底吃掉多少 reward"。
    """
    return _softmax(-lam * s)


def _act_from_par_free(env, rho, kmu, g, kap, beta, w):
    """自由布局的动作：在 act_dim 之外多留一维给 g，w 用完整 K 维 logit。

    动作布局（act_dim_free = 4+3K = 原 act_dim + 1）：
        [0 .. 3K+1]  与 `_act_from_par` 前缀完全一致，但 w 段是完整 K 维；
        [3K+2]       g_s 的独立 logit（不再与 w 末维共用）。
    """
    K = env.K
    a = np.zeros(env.act_dim + 1, np.float64)
    a[:env.act_dim] = _act_from_par(env, rho, kmu, g, kap, beta,
                                    _softmax(np.log(np.maximum(w, 1e-12))))
    # 覆盖 w 段：完整 K 维
    floor = env.w_floor / K
    soft = np.maximum(np.asarray(w, float) - floor, 1e-12)
    soft = soft / soft.sum()
    lw = np.log(soft)
    a[2 + 2 * K:2 + 3 * K] = np.clip(lw - lw.max(), -ACT_CLIP, ACT_CLIP)
    # g 独立一维
    a[3 * K + 2] = float(np.clip(_lgt((g - env.g_min) / (env.g_max - env.g_min)),
                                 -ACT_CLIP, ACT_CLIP))
    return a


def _decode_free(env, a_raw):
    """`env.decode_action` 的自由版：w 取完整 K 维 logit，g 取独立一维。"""
    from src.env import _sigmoid, _softmax as _sm
    a = env._repair(np.asarray(a_raw, float)[:env.act_dim])
    K = env.K
    rho = env.rho_min + (env.rho_max - env.rho_min) * _sigmoid(a[0])
    kap_dev = a[2:2 + K]
    kap_dev = kap_dev - float(np.mean(kap_dev))
    kappa = env.kappa_min + (env.kappa_max - env.kappa_min) * _sigmoid(
        a[1] + env.KAPPA_DEV_SCALE * kap_dev)
    beta = _sm(a[2 + K:2 + 2 * K])
    w_raw = _sm(a[2 + 2 * K:3 + 2 * K])
    w = env.w_floor / K + (1.0 - env.w_floor) * w_raw
    g_lin = float(np.clip(np.asarray(a_raw, float)[3 * K + 2], -ACT_CLIP, ACT_CLIP))
    g_s = env.g_min + (env.g_max - env.g_min) * _sigmoid(g_lin)
    return {"rho": float(rho), "kappa": kappa, "beta": beta, "w": w,
            "share": np.full(K, float(g_s)), "g_s": float(g_s)}


def _eval_free(env, a):
    """借用 env.evaluate 的评估链路，仅把 decode 换成自由版。"""
    orig = env.decode_action
    env.decode_action = lambda x: _decode_free(env, x)
    try:
        return env.evaluate(np.asarray(a, float)[:env.act_dim])
    finally:
        env.decode_action = orig


def _score_free(env, par):
    """自由布局下的同一组参数评估（与 `_score` 参数顺序一致）。"""
    rho, kmu, g, lam = par[:4]
    bt = 0.0 if len(par) < 5 else float(par[4])
    kb = 0.0 if len(par) < 6 else float(par[5])
    K = env.K
    g_lin = env.channel.snr_linear(1.0)
    ls = np.log(np.maximum(g_lin[:K], 1e-12))
    s = np.clip((ls - ls.mean()) / max(ls.std(), 1e-6), -2.0, 2.0)
    s = s - s.mean()
    beta = _softmax((bt + lam) * s)
    w = _softmax(-lam * s)
    if abs(kb) < 1e-9:
        kap = np.full(K, kmu)
    else:
        pb = np.clip((kmu - env.kappa_min) / (env.kappa_max - env.kappa_min), 1e-4, 1 - 1e-4)
        zk = np.log(pb / (1 - pb)) + kb * s
        kap = env.kappa_min + (env.kappa_max - env.kappa_min) / (1.0 + np.exp(-zk))
    return _eval_free(env, _act_from_par_free(env, rho, kmu, g, kap, beta, w)).reward


def _de_free(env, seed_par, half, n_pop=10, n_gen=5, seed=0):
    """与 `_de` 同结构，只是打分换成 `_score_free`。"""
    D = 6
    rng = np.random.default_rng(seed)
    lo0 = np.array([env.rho_min + 0.005, env.kappa_min + 0.005, env.g_min, -2.0, -2.0, -2.0])
    hi0 = np.array([env.rho_max - 0.005, env.kappa_max - 0.005, env.g_max, 2.0, 2.0, 2.0])
    half = np.broadcast_to(np.asarray(half, float), (D,))
    lo = np.maximum(lo0, np.asarray(seed_par, float) - half)
    hi = np.minimum(hi0, np.asarray(seed_par, float) + half)
    lo = np.minimum(lo, hi - 1e-3)
    pop = lo + (hi - lo) * rng.random((n_pop, D))
    pop[0] = np.clip(seed_par, lo, hi)
    fit = np.array([_score_free(env, p) for p in pop])
    for _ in range(n_gen):
        for i in range(n_pop):
            idx = rng.choice([j for j in range(n_pop) if j != i], 3, replace=False)
            F = 0.5 + 0.4 * rng.random()
            trial = pop[i] + F * (pop[idx[0]] - pop[idx[1]])
            cross = rng.random(D) < 0.7
            cross[rng.integers(D)] = True
            trial = np.where(cross, trial, pop[idx[2]])
            trial = np.clip(trial, lo, hi)
            f = _score_free(env, trial)
            if f > fit[i]:
                pop[i], fit[i] = trial, f
    j = int(np.argmax(fit))
    return pop[j], float(fit[j])


def policy_factory_free(env_proto, best_even, K, speed):
    """自由布局版的 SCA：逐时隙 DE，w 完整 K 维、g 独立。"""
    state = {"last": None}

    def policy(obs, env):
        seed = state["last"] if state["last"] is not None else \
            np.array([best_even[0], best_even[1], best_even[2], 0.0, 0.0, 0.0])
        n0 = int(getattr(env, "t", 0))
        par, _ = _de_free(env, seed, np.array([0.12, 0.10, 0.12, 0.5, 0.5, 0.5]),
                          n_pop=10, n_gen=5, seed=n0)
        state["last"] = par
        rho, kmu, g, lam, bt, kb = par
        kk = env.K
        gl = env.channel.snr_linear(1.0)
        ls = np.log(np.maximum(gl[:kk], 1e-12))
        s = np.clip((ls - ls.mean()) / max(ls.std(), 1e-6), -2.0, 2.0)
        s = s - s.mean()
        beta = _softmax((bt + lam) * s)
        w = _softmax(-lam * s)
        if abs(kb) < 1e-9:
            kap = np.full(kk, kmu)
        else:
            pb = np.clip((kmu - env.kappa_min) / (env.kappa_max - env.kappa_min), 1e-4, 1 - 1e-4)
            zk = np.log(pb / (1 - pb)) + kb * s
            kap = env.kappa_min + (env.kappa_max - env.kappa_min) / (1.0 + np.exp(-zk))
        return _act_from_par_free(env, rho, kmu, g, kap, beta, w)

    policy.name = "SCA-BCD-free"
    return policy


def _score(env, par, base_act):
    """评估一组 (ρ, κ̄, g, λ，β 倾斜系数, κ 偏差倾斜) → reward。"""
    a = _act_from_core(env, par[:4], par[3], base_act,
                       beta_tilt=par[4], kb_tilt=par[5])
    return env.evaluate(env._repair(a)).reward


def _de(env, base_act, seed_par, half, n_pop=14, n_gen=7, seed=0):
    """差分进化（DE/rand/1/bin），搜索盒 = seed_par ± half（再交物理边界）。

    参数向量 [ρ, κ̄, g, λ, b̃, k̃]：
      · λ  = s 的倾斜强度（κ 要求顺势、带宽逆势）；
      · b̃  = 额外给 β 的倾斜（不改变 λ 对带宽的逆向效果）；
      · k̃  = κ 逐用户偏差的倾斜（dbg_kdev 显示 dev=0.5s 略优于 0，弱增益）。
    """
    D = 6
    rng = np.random.default_rng(seed)
    lo0 = np.array([env.rho_min + 0.005, env.kappa_min + 0.005, env.g_min, -2.0, -2.0, -2.0])
    hi0 = np.array([env.rho_max - 0.005, env.kappa_max - 0.005, env.g_max, 2.0, 2.0, 2.0])
    half = np.broadcast_to(np.asarray(half, float), (D,))
    lo = np.maximum(lo0, np.asarray(seed_par, float) - half)
    hi = np.minimum(hi0, np.asarray(seed_par, float) + half)
    lo = np.minimum(lo, hi - 1e-3)
    pop = lo + (hi - lo) * rng.random((n_pop, D))
    pop[0] = np.clip(seed_par, lo, hi)
    fit = np.array([_score(env, p, base_act) for p in pop])
    for _ in range(n_gen):
        for i in range(n_pop):
            idx = rng.choice([j for j in range(n_pop) if j != i], 3, replace=False)
            F = 0.5 + 0.4 * rng.random()
            trial = pop[i] + F * (pop[idx[0]] - pop[idx[1]])
            cross = rng.random(D) < 0.7
            cross[rng.integers(D)] = True
            trial = np.where(cross, trial, pop[idx[2]])
            trial = np.clip(trial, lo, hi)
            f = _score(env, trial, base_act)
            if f > fit[i]:
                pop[i], fit[i] = trial, f
    j = int(np.argmax(fit))
    return pop[j], float(fit[j])


def policy_factory(env_proto, best_even, K, speed):
    """返回 policy(obs, env) -> action（逐时隙做 DE）。

    best_even: 码本阶段找到的 Even 候选 (rho_mid, kappa_mid, g_mid)。
    每一时隙以"上一时隙的解"为热启动种子，DE 在小盒内找一次。
    """
    state = {"base": None, "last": None}

    def _make_base(env):
        a = np.zeros(env.act_dim)
        rho, kmu, g = best_even
        a[0] = _lgt((rho - env.rho_min) / (env.rho_max - env.rho_min))
        a[1] = float(np.clip(_lgt((kmu - env.kappa_min) / (env.kappa_max - env.kappa_min)), -3, 3))
        a[2:2 + env.K] = 0.0                       # κ 逐用户：均分，仅均值维起作用
        a[2 + env.K:2 + 2 * env.K] = 0.0           # β 均分
        a[2 + 2 * env.K:2 + 3 * env.K - 1] = 0.0   # w 均分（相对值）
        a[1 + 3 * env.K] = float(np.clip(_lgt((g - env.g_min) / (env.g_max - env.g_min)), -3, 3))
        return a

    def policy(obs, env):
        if state["base"] is None or state["base"].size != env.act_dim:
            state["base"] = _make_base(env)
        seed = state["last"] if state["last"] is not None else \
            np.array([best_even[0], best_even[1], best_even[2], 0.0, 0.0, 0.0])
        half = np.array([0.12, 0.10, 0.12, 0.5, 0.5, 0.5])
        par, _ = _de(env, state["base"], seed, half, n_pop=10, n_gen=5,
                     seed=int(state.get("t", 0)))
        state["last"] = par
        state["t"] = int(state.get("t", 0)) + 1
        return _act_from_core(env, par[:4], par[3], state["base"],
                              beta_tilt=par[4], kb_tilt=par[5])

    policy.name = "SCA-BCD"
    return policy


def build_codebook(env_proto, seeds, steps, K, speed):
    """码本：Even 三档 × 若干 g，用**两批不同**的轨迹挑出全局最优 (ρ,κ,g)。

    第一批用于筛选，第二批用于确认（避免"同一批轨迹上挑最优"造成参照线上界虚高）。
    只读环境，不修改任何基线；评测时基线与 SCA 各自独立跑，且都用第 2000 号起的
    评测 seed（与训练/选参 seed 不重叠）。
    """
    from src.baselines import EvenPolicy
    cands = [(rm, km, gm) for rm in (0.3, 0.4, 0.5)
             for km in (0.5, 0.65, 0.8) for gm in (0.0, 0.2, 0.35, 0.5)]

    def score(c, sds):
        r = 0.0
        for sd in sds:
            env = RSMAV2XEnv(env_proto.cfg, seed=int(sd))
            env.reset(K, speed)
            p = EvenPolicy(*c)
            for _ in range(min(steps, env.episode_len)):
                a = p.act(env._obs(), env)
                r += env.evaluate(a).reward
                env.step(a)
        return r / (len(sds) * min(steps, env_proto.episode_len))

    sel = [score(c, seeds[:2]) for c in cands]
    top = np.argsort(sel)[::-1][:6]
    best, best_r = cands[0], -1e9
    for i in top:
        r = score(cands[i], seeds[2:4] + [seeds[0] + 500])
        if r > best_r:
            best, best_r = cands[i], r
    print(f"  [SCA] 码本最优 Even 候选 rho={best[0]} kappa={best[1]} g={best[2]}"
          f"  mean reward={best_r:.4f}", flush=True)
    return best


class FnPolicy:
    """把 policy(obs, env) 函数包成带 name/reset 的策略对象（SCA 用）。"""

    def __init__(self, fn, name="SCA-BCD"):
        self.fn = fn
        self.name = name

    def reset(self):
        pass

    def act(self, obs, env, deterministic=True):
        return self.fn(obs, env)


def eval_batch_free(policy, cfg, K, speed, seeds, method, steps):
    """自由布局的批评估：绕开 runner（runner 会调 env.decode_action）。"""
    from src.env import RSMAV2XEnv
    rows = []
    for sd in seeds:
        env = RSMAV2XEnv(cfg, seed=int(sd))
        obs = env.reset(K, speed)
        env.freeze(True)
        acc = {k: [] for k in ("sem", "sse", "ssenet", "viol", "delay", "succ", "rew",
                               "uok", "sseok", "fid", "crate", "minsat", "jain",
                               "psmin", "dmax", "lat")}
        for _ in range(steps):
            t0 = time.perf_counter()
            a = policy(obs, env)
            acc["lat"].append((time.perf_counter() - t0) * 1e3)
            info = _eval_free(env, a)
            sat = np.asarray(info.satisfaction, float)
            acc["sem"].append(float(np.mean(info.semantic_rate)))
            acc["sse"].append(float(np.mean(info.s_se)))
            acc["ssenet"].append(float(info.s_se_net))
            acc["viol"].append(info.violation)
            acc["delay"].append(float(np.mean(info.delay_ms)))
            acc["succ"].append(float(np.mean(info.success_prob)))
            acc["rew"].append(info.reward)
            acc["uok"].append(float(np.mean(info.user_ok)))
            acc["sseok"].append(info.s_se_ok)
            acc["fid"].append(float(np.mean(info.fidelity)))
            acc["crate"].append(float(info.common_rate))
            acc["minsat"].append(float(np.min(sat)))
            acc["jain"].append(float(sat.sum() ** 2 / max(len(sat) * (sat ** 2).sum(), 1e-9)))
            acc["psmin"].append(float(np.min(info.success_prob)))
            acc["dmax"].append(float(np.max(info.delay_ms)))
            obs, _, done, _ = env.step(env._repair(np.asarray(a, float)[:env.act_dim]))
            if done:
                obs = env.reset(K, speed)
        m = {k: float(np.mean(v)) for k, v in acc.items()}
        rows.append(dict(method=method, policy="SCA-BCD-free", K=K,
                         speed_kmh=float(speed), seed=int(sd),
                         sem_rate=m["sem"], s_se=m["sse"], s_se_net=m["ssenet"],
                         violation=m["viol"], delay_ms=m["delay"], success_prob=m["succ"],
                         reward=m["rew"], uok_rate=m["uok"], s_se_ok=m["sseok"],
                         fid=m["fid"], common_rate=m["crate"], min_sat=m["minsat"],
                         jain=m["jain"], psuc_min=m["psmin"], delay_max_ms=m["dmax"],
                         infer_ms=m["lat"]))
    out = {}
    for k in rows[0]:
        v = [r[k] for r in rows]
        out[k] = float(np.mean(v)) if isinstance(v[0], (int, float)) else v[0]
    return out


def eval_batch(policy, cfg, K, speed, seeds, method, steps, override=None):
    """多 seed 批评估：返回各指标的均值（与 dd_bench 完全同口径）。"""
    from src.runner import evaluate_policy
    rows = [evaluate_policy(policy, cfg, K, speed, method, steps=steps, seed=int(s),
                            freeze=True, override=override) for s in seeds]
    out = {}
    for k in rows[0]:
        v = [r[k] for r in rows]
        out[k] = float(np.mean(v)) if isinstance(v[0], (int, float)) else v[0]
    return out


def solve_even_grid(cfg, K, speed, seed_list, steps, fins=(0.3, 0.4, 0.5),
                    caps=(0.5, 0.65, 0.8),
                    gs=(0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65)):
    """Even 细网格全域搜索（参照线上界 + SCA 的初始点）。

    返回 (最佳 (rho,kappa,g), 最佳 reward, 全表列表)。
    """
    from src.baselines import EvenPolicy
    rows = []
    best, best_r = None, -1e9
    for rm in fins:
        for km in caps:
            for gm in gs:
                r = eval_batch(EvenPolicy(rm, km, gm), cfg, K, speed, seed_list,
                               "RSMA-Sem", steps, {"fixed_share": float(gm)})
                rows.append(dict(rho=rm, kappa=km, g=gm, **{
                    k: r[k] for k in ("reward", "uok_rate", "s_se_net", "min_sat",
                                      "jain", "fid", "violation")}))
                if r["reward"] > best_r:
                    best, best_r = (rm, km, gm), r["reward"]
    return best, best_r, rows


def main():
    ap = get_parser("RSMA-V2X：SCA/BCD 备用方案（逐时隙静态优化）")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--tag", default="dd_sca1")
    ap.add_argument("--mode", default="coupled", choices=("coupled", "free"),
                    help="coupled=原动作布局（已推送口径）；free=无 g/w 末维耦合的诊断布局")
    ap.add_argument("--sel-seed0", type=int, default=1500,
                    help="选参用的 seed 起点（与评测 seed 2000+ 严格不重叠）")
    args = ap.parse_args()
    cfg = build_cfg_from_args(args)
    K, speed, steps = args.K, args.speed, args.steps
    env0 = RSMAV2XEnv(cfg, seed=0)
    env0.reset(K, speed)
    sel_seeds = list(range(args.sel_seed0, args.sel_seed0 + max(args.seeds, 2)))

    from src.baselines import EvenPolicy, TiltedEvenPolicy, SNRGreedyPolicy, RandomPolicy
    from src.runner import write_rows_csv

    # 选参阶段：Even 细网格全域搜索（3×3×7=63 组），用**选参 seed**。
    even_best, even_best_r, even_rows = solve_even_grid(cfg, K, speed, sel_seeds, steps)
    print(f"  [SCA] 选参（seed {sel_seeds[0]}–{sel_seeds[-1]}，63 组 Even 网格）"
          f" 最优 (rho,kappa,g)={even_best}  reward={even_best_r:.4f}", flush=True)
    if args.tag == "codebook":
        return 0
    if args.mode == "free":
        pol = policy_factory_free(env0, even_best, K, speed)
    else:
        pol = FnPolicy(policy_factory(env0, even_best, K, speed))

    # 评测阶段：换一批**全新** seed 做对比（基线与 SCA 完全同口径、互不借用）。
    seed_list = list(range(2000, 2000 + args.seeds))

    def ev(p, ov=None):
        return eval_batch(p, cfg, K, speed, seed_list, "RSMA-Sem", steps, ov)

    def ev_free(p):
        return eval_batch_free(p, cfg, K, speed, seed_list, "RSMA-Sem", steps)

    # 参照线上界：Even* 的 (ρ,κ,g) 来自选参 seed，评测 seed 上**不重新挑**。
    rows = []
    pols = [("Even*", EvenPolicy(even_best[0], even_best[1], even_best[2]),
             {"fixed_share": float(even_best[2])}),
            ("Tilted-Even", TiltedEvenPolicy(), None),
            ("SNR-Greedy", SNRGreedyPolicy(), None),
            ("Random", RandomPolicy(seed=3), None),
            ("SCA-BCD", pol, None)]
    for nm, p, ov in pols:
        r = ev_free(p) if (nm == "SCA-BCD" and args.mode == "free") else ev(p, ov)
        r = dict(r); r["policy"] = nm
        r.setdefault("method", "RSMA-Sem"); r.setdefault("K", K)
        r.setdefault("speed_kmh", float(speed))
        rows.append(r)
        print(f"{nm:14s} reward {r['reward']:.4f}  uok {r['uok_rate']:.3f}  "
              f"sse {r['s_se_net']:.1f}  infer_ms {r['infer_ms']:.1f}", flush=True)
    d = results_dir(cfg, args.tag)
    write_rows_csv(os.path.join(d, "bench.csv"), rows)
    write_rows_csv(os.path.join(d, "even_grid_sel.csv"), even_rows)
    print("落盘", os.path.join(d, "bench.csv"))
    return 0


def _lgt(v):
    """标量 logit（夹到 [1e−4, 1−1e−4]）。"""
    p = float(np.clip(v, 1e-4, 1 - 1e-4))
    return float(np.log(p / (1.0 - p)))


if __name__ == "__main__":
    raise SystemExit(main())
