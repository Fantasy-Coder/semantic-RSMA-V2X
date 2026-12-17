"""
=====================================================================
  baselines.py —— DRL 之外的对照策略（同一环境、同一奖励）
---------------------------------------------------------------------
  DRL 只是"求解器"。要证明 DRL 好，需要几类对照：

    (1) RandomPolicy      随机分配：均匀随机输出动作。下界。
    (2) EvenPolicy        均匀分配：功率/带宽均分、κ 取中间值。经典启发式。
    (3) SNR-GreedyPolicy  按 SNR 做"注水式"分配：信道好的多给功率/带宽。
                          借鉴文献 [8] 中"按信道质量做资源优先级分配"的思路。
    (4) ModelBasedPolicy  在线无梯度优化（CMA-ES / 随机搜索）：
                          每个时隙对同一个 env.evaluate 做上百次采样取最优。
                          这是"模型已知"的离线迭代近似，计算代价极高，
                          对应开题里"贪婪 + 迭代优化"的对照方案。

  所有策略都输出"与 DRL 相同格式的动作向量"，因此可以原样喂给 env.step()。
  这样多址方式（method）与决策器（policy）两个维度可以自由组合。
=====================================================================
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from .env import RSMAV2XEnv
from .rsma import rsma_sinr


class BasePolicy:
    name = "Base"

    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray, env: RSMAV2XEnv, deterministic: bool = True) -> np.ndarray:
        raise NotImplementedError

    def train_update(self, *args, **kwargs) -> Dict[str, float]:
        return {}

    def after_step(self, info) -> None:
        pass


class RandomPolicy(BasePolicy):
    """完全随机的动作。"""

    name = "Random"

    def __init__(self, seed: int = 0, scale: float = 1.0):
        self.rng = np.random.default_rng(seed)
        self.scale = scale

    def act(self, obs, env, deterministic=True):
        return self.rng.normal(0, self.scale, size=env.act_dim)


class EvenPolicy(BasePolicy):
    """均匀分配：rho 取中间、κ 取中间、功率与带宽均分，共享比例取中值。"""

    name = "Even"

    def __init__(self, rho_mid: float = 0.15, kappa_mid: float = 1.0,
                 g_mid: float | None = None):
        # 反解 sigmoid 得到原始动作
        self.rho_raw = _inv_sigmoid(rho_mid)
        self.kappa_mid = float(np.clip(kappa_mid, 0.251, 0.999))
        self.kappa_raw = _inv_kappa(self.kappa_mid, 0.25, 1.0)
        self.g_mid = g_mid

    def act(self, obs, env, deterministic=True):
        K = env.K
        g_raw = _inv_share(self._g(env), env)
        # 布局 rho | κ 均值 | κ 逐用户偏差(K) | β logits(K) | w logits(K) | g_s
        # 均分 κ ⇒ 均值维取 kappa_raw、偏差维全 0；β/w 的 logits 全 0 ⇒ 1/K
        return np.concatenate([[self.rho_raw, self.kappa_raw],
                               np.zeros(K), np.zeros(2 * K), [g_raw]])

    def _g(self, env) -> float:
        """默认取动作窗口中点（= shared_ratio 的 YAML 默认值）。"""
        if self.g_mid is None:
            return 0.5 * (env.g_min + env.g_max)
        return float(np.clip(self.g_mid, env.g_min, env.g_max))


class TiltedEvenPolicy(BasePolicy):
    """"调校均匀"：均匀分配 + 带宽向弱用户倾斜。

    来源：scripts/zz_probe_reward.py 上的常数策略网格搜索（4 seed × 60 步，
    120 组 (rho, κ, β模式, w模式)）。网格最优为
         rho = 0.50, κ = 1.00, β 均匀, w ∝ 1/γ0（带宽偏弱用户）
    其平均 reward 0.5908，比 EvenPolicy 的 0.5165 高约 14%。

    两个结论值得在论文里写：
      · w ∝ 1/γ0 在所有格点上普遍优于均匀带宽 —— 弱用户带宽少、SINR 低，
        给它多分带宽比多分功率更划算（速率的对数-线性部分占主导）；
      · κ 越低 reward 越差 —— 在当前奖励下"主动压缩"不被鼓励。这是当前
        奖励设计的已知局限，不是物理结论（见论文讨论节）。

    与 EvenPolicy 接口完全一致，可原样喂给 env.step()。
    """

    name = "Tilted-Even"

    def __init__(self, rho_mid: float = 0.50, kappa_mid: float = 1.0,
                 tilt: float = 1.0, g_mid: float | None = None):
        self.rho_raw = _inv_sigmoid(rho_mid)
        self.kappa_mid = float(np.clip(kappa_mid, 0.251, 0.999))
        self.kappa_raw = _inv_kappa(self.kappa_mid, 0.25, 1.0)
        self.tilt = float(tilt)
        self.g_mid = g_mid

    def act(self, obs, env, deterministic=True):
        K = env.K
        snr0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
        # softmax(-tilt·ln γ0) = γ0^(-tilt) 归一化：tilt=1 即 w ∝ 1/γ0
        tilt_logits = -self.tilt * np.log(snr0)
        g = 0.5 * (env.g_min + env.g_max) if self.g_mid is None \
            else float(np.clip(self.g_mid, env.g_min, env.g_max))
        g_raw = _inv_share(g, env)
        # 布局 rho | κ 均值 | κ 逐用户偏差(K) | β logits(K) | w logits(K) | g_s
        # κ 均分 ⇒ 偏差维全 0；w 的 logits = −tilt·ln γ0 ⇒ softmax 后 ∝ γ0^(−tilt)
        return np.concatenate([[self.rho_raw, self.kappa_raw],
                               np.zeros(K), tilt_logits, np.zeros(K), [g_raw]])


class SNRGreedyPolicy(BasePolicy):
    """按单位功率 SNR 做注水式分配（物理方向正确的经典启发式）。

    步骤（每一步都对应一条物理含义）：
      1) 带宽-功率联合注水（Ouyang & Sinha 的经典结果，OMA 下的"时频-功率"注水）：
              p_k + w_k = max(ν − 1/γ0_k, 0)
         即"扔掉"最弱用户：总功率只分给 γ0_k > 1/ν 的强用户，弱用户
         直接放弃。这正是 NOMA/RSMA 相对 OMA 的经典增益来源——OMA 会
         浪费功率在注定失败的用户上，NOMA/RSMA 把弱用户塞进公共流。
      2) 公共流比例 ρ 按"弱用户能否靠公共流吃饭"确定：
              ρ = P_c*/P，P_c* = argmax_{P_c} min_k R_c,k
         公共流要让最弱用户也能拿到基本速率，弱用户越多 ρ 越大。
      3) κ：强用户不压缩（保真度最高），只有传不完的弱用户才压缩到
              κ_k = clip(L_req / (R_k·B·T_slot), 0.25, 1)
    """

    name = "SNR-Greedy"

    def act(self, obs, env, deterministic=True):
        snr0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
        K = env.K
        P = env.p_max * 0.98                       # 预留一点给计算功耗

        # 1) 注水：二分找水位 ν，使 Σ(p_k + w_k) = P
        inv = 1.0 / snr0
        lo_v, hi_v = float(np.min(inv)), float(np.max(inv) + P + 1.0)
        nu = hi_v
        for _ in range(60):
            nu = 0.5 * (lo_v + hi_v)
            if np.sum(np.maximum(nu - inv, 0.0)) > P:
                hi_v = nu
            else:
                lo_v = nu
        alloc = np.maximum(nu - inv, 0.0)
        active = alloc > 1e-9
        if np.sum(active) == 0:                    # 兜底：全均分
            alloc = np.ones(K) / K * P
            active = np.ones(K, bool)
        # 按注水结果的相对比例拆成 (功率, 带宽)，弱用户多给带宽、强用户多给功率
        ratio_w = np.where(active, np.sqrt(inv / np.maximum(nu - inv, 1e-9)), 0.0)
        ratio_w = ratio_w / max(ratio_w.sum(), 1e-9)
        # 带宽下界与 env.decode_action 一致：w_k ≥ w_floor/K，避免"极小带宽退化"
        fl = float(getattr(env, "w_floor", 0.2)) / K
        w = fl + (1.0 - fl * K) * ratio_w if fl * K < 1.0 else np.ones(K) / K
        w = np.clip(w / w.sum(), 1e-6, None)
        w = w / w.sum()
        beta = np.where(active, alloc / np.sum(alloc), 0.0)
        beta = np.clip(beta, 1e-6, None)
        beta = beta / beta.sum()

        # 2) 公共流比例：对几个候选 ρ 穷举，取"最小用户速率最好"的那个
        #    各用户只看自己资源块内的公共流 SINR（子带 SINR 按 1/w 抬高，
        #    但公共流速率取 min，因此共享公共流时最弱用户决定公共流速率）。
        best_rho, best_score = 0.1, -1.0
        for rho in np.linspace(0.02, 0.85, 40):
            p_c = rho * P
            p_p = (1.0 - rho) * P * beta
            # rsma_sinr 契约（叠加式）：第 4 参 w = 带宽份额，
            # 返回全带宽口径 (σ_c, σ_p)，块内 SINR = σ/w
            sinr_c, sinr_p = rsma_sinr(snr0, p_c, p_p, w,
                                       sic_imperfection_db=getattr(env, "sic_db", -60.0))
            g_c = sinr_c / w                     # 逐用户块内公共流 SINR
            g_p = sinr_p / w                     # 子带上的私有流 SINR
            # 与 env 公共流账目同口径：r_c_k = w·log2(1+γ_in) + (1-w)·log2(1+p_c·γ0)
            # （自有块 + 外块两份贡献；组播速率 r_c = min_k r_c_k）
            r_c_k = (w * np.log2(1.0 + g_c)
                     + (1.0 - w) * np.log2(1.0 + p_c * snr0))
            r_c = float(np.min(r_c_k))           # 组播速率由最慢接收者决定（与 env 同口径）
            r_p = w * np.log2(1.0 + g_p)
            score = float(np.min(r_p) + r_c)     # 最弱用户私有谱效 + 全组公共谱效
            if score > best_score:
                best_rho, best_score = float(rho), score

        # 3) κ：按"送达量 vs 保真度"做一维格点搜索
        #    · R(κ) ≈ w·log2(1+γ_p) 基本与 κ 无关（只有计算功耗挤占发射功率使其略降）；
        #    · 送达的原始单元 owed(κ) ∝ 1/κ（被 N 截断），保真度 fid ∝ κ^γ；
        #    · 因此要在 κ∈[κ_min,1] 上最大化"有效语义量 owed·fid"，
        #      而不是盲目按 need/cap 裁剪——这正是 Zhao 2025 里压缩比的意义所在：
        #      只有当不受约束时压缩才划算，保真度损失会抵消压缩收益。
        p_p = (1.0 - best_rho) * P * beta
        sinr_p = rsma_sinr(snr0, best_rho * P, p_p, w,
                           sic_imperfection_db=getattr(env, "sic_db", -60.0))[1] / w
        cap = w * np.log2(1.0 + sinr_p)                      # bps/Hz（已含 w）
        kappa = np.empty(K)
        grid = np.linspace(env.kappa_min, env.kappa_max, 16)
        for i in range(K):
            best_k, best_u = 1.0, -1.0
            for k in grid:
                k = float(np.clip(k, env.kappa_min, env.kappa_max))
                enc = float(env.sem.encoding_delay_s(np.array([k]))[0])
                usable = max(env.slot_s - enc, 0.0)
                owed = min(env.num_units,
                           cap[i] * env.channel.bw_hz * usable / (env.bits_per_unit * k))
                fid = float(env.sem.fidelity(
                    10.0 * np.log10(max(sinr_p[i], 1e-12)))) * k ** env.sem.p.kappa_fidelity_exp
                # 未搬满时按比例惩罚；搬满后只有保真度起作用
                util = min(owed / max(env.num_units, 1e-9), 1.0)
                score = util * fid
                if score > best_u:
                    best_u, best_k = score, k
            kappa[i] = best_k

        logits_w = np.log(np.maximum(w, 1e-9))
        logits_b = np.log(np.maximum(beta, 1e-9))
        rho = float(np.clip(best_rho, 0.05, 0.90))
        # 4) 共享比例：g_s 影响的是"公共流搬几个基座单元"，与 ρ/β/w 的
        #    瞬时有界动作不同，这里在窗口内做一维格点搜索，直接问环境
        #    "哪个 g 让本状态回报最高"（公共流越弱，最优 g 越小）。
        #    布局：rho | κ均值 | κ逐用户偏差(K) | β logits(K) | w logits(K) | g_s
        #    κ 均值取逐用户 κ 的均值、偏差取中心化后的 κ_raw，经 KAPPA_DEV_SCALE
        #    折算后 decode_action 能复现同一组逐用户 κ。
        kap_raw = np.asarray(_inv_kappa(kappa, env.kappa_min, env.kappa_max), dtype=float)
        dev = (kap_raw - float(np.mean(kap_raw))) / max(env.KAPPA_DEV_SCALE, 1e-9)
        head = np.concatenate([[float(_inv_sigmoid(rho)), float(np.mean(kap_raw))],
                               dev, logits_b, logits_w])
        best_g, best_r = env.g_min, -1e18
        for g in np.linspace(env.g_min, env.g_max, 7):
            cand = np.concatenate([head, [_inv_share(g, env)]])
            r_val = env.evaluate(cand).reward
            if r_val > best_r:
                best_g, best_r = float(g), float(r_val)
        return np.concatenate([head, [_inv_share(best_g, env)]])


class ModelBasedPolicy(BasePolicy):
    """在线"模型已知"上界近似：CMA-ES 风格的进化策略搜索。

    比纯随机搜索强得多：初代用注水/均分解做种子（domain knowledge），
    之后每代保留 top-λ 样本，用其加权均值与协方差产生下一代
    （(μ/μ_w, λ)-ES）。每步约 n_gen×pop 次 env.evaluate，
    计算量约为 DRL 的 1000 倍以上，用来展示"性能上界 vs 在线推理时延"。
    """

    name = "Model-Based"

    def __init__(self, pop: int = 24, n_gen: int = 12, seed: int = 0, sigma0: float = 1.2):
        self.pop = pop
        self.n_gen = n_gen
        self.rng = np.random.default_rng(seed)
        self.sigma0 = sigma0
        self._seed_pols = None
        self._seed_k = None

    def act(self, obs, env, deterministic=True):
        D = env.act_dim
        # 种子动作缓存按 K 区分：dd_bench 会在同一进程里换 K 复评，若缓存跨 K
        # 复用，动作长度与 env.act_dim 对不上（27 vs 20）。
        if self._seed_k != env.K or self._seed_pols is None:
            self._seed_k = env.K
            self._seed_pols = [SNRGreedyPolicy(), EvenPolicy(),
                               EvenPolicy(rho_mid=0.3, kappa_mid=0.6),
                               EvenPolicy(rho_mid=0.5, kappa_mid=0.4)]
        # 起点：种子线性组合的均值 + 几个"均分带宽、均分功率"的显式起点
        # （κ=0.5 / 0.7 / 1.0 三点，覆盖"压缩换吞吐"与"不压缩保保真度"两端）
        seed_acts = [s.act(obs, env) for s in self._seed_pols]
        g_mid_raw = _inv_share(0.5 * (env.g_min + env.g_max), env)

        def _pack(r0: float, k0) -> np.ndarray:
            """按 rho | κ均值 | κ偏差(K) | β | w | g_s 组装动作；k0 可为标量或逐用户数组。"""
            k = np.clip(np.broadcast_to(np.asarray(k0, dtype=float), (env.K,)),
                        env.kappa_min + 1e-6, env.kappa_max - 1e-6)
            kr = _inv_kappa(k, env.kappa_min, env.kappa_max)
            dev = (kr - np.mean(kr)) / max(env.KAPPA_DEV_SCALE, 1e-9)
            return np.concatenate([[float(_inv_sigmoid(r0)), float(np.mean(kr))],
                                   dev, np.zeros(2 * env.K), [g_mid_raw]])

        for k0, r0 in ((1.0, 0.1), (0.7, 0.2), (0.5, 0.3)):
            seed_acts.append(_pack(r0, k0))
        # "注水带宽 + 不压缩"的起点：让 RSMA 的公共流起作用
        seed_acts.append(_pack(0.35, 1.0 - 1e-6))
        # 两个极端 g 的起点：不分流（≈OMA）与高共享（看公共流扛不扛得住）
        for g0 in (env.g_min, env.g_max):
            base = _pack(0.35, 1.0 - 1e-6)
            base[-1] = _inv_share(g0, env)
            seed_acts.append(base)
        centers = seed_acts + [np.mean(seed_acts, axis=0)]
        # 先在种子里挑最好的做起点，避免均值点本身不可行
        best_idx = int(np.argmax([env.evaluate(c).reward for c in centers]))
        mu = centers[best_idx].copy()
        sigma = self.sigma0
        n_elite = max(2, self.pop // 4)
        best, best_r = mu.copy(), env.evaluate(mu).reward
        for _ in range(self.n_gen):
            cands = mu + self.rng.normal(0, sigma, size=(self.pop, D))
            # 带宽下界：软剪裁动作，把 w 的 logits 限制在合理范围（w≥w_floor/K）
            cands = np.clip(cands, -3.0, 3.0)
            rew = np.array([env.evaluate(c).reward for c in cands])
            idx = np.argsort(-rew)[:n_elite]
            if rew[idx[0]] > best_r:
                best, best_r = cands[idx[0]].copy(), float(rew[idx[0]])
            wts = np.exp((rew[idx] - rew[idx[0]]) * 2.0)
            wts = wts / max(wts.sum(), 1e-9)
            mu = wts @ cands[idx]
            sigma = max(sigma * 0.7, 0.05)
        if env.evaluate(mu).reward > best_r:
            best = mu
        return best


def _inv_sigmoid(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return float(np.log(p / (1 - p)))


def _inv_kappa(kappa, lo: float = 0.25, hi: float = 1.0):
    """κ 在 env.decode_action 里是 lo + (hi−lo)·sigmoid(a)，
    这里反解出能精确命中目标 κ 的原始动作 a。"""
    k = np.clip(np.asarray(kappa, dtype=float), lo + 1e-6, hi - 1e-6)
    s = (k - lo) / (hi - lo)
    return np.log(s / (1.0 - s))


def _inv_share(g: float, env) -> float:
    """g_s 候选在 decode_action 里是 g_min + (g_max−g_min)·sigmoid(a)，
    反解出命中目标 g 的原始动作（策略输出逐用户候选，env 再取 min）。"""
    lo, hi = float(env.g_min), float(env.g_max)
    v = float(np.clip(g, lo + 1e-6, hi - 1e-6))
    s = (v - lo) / max(hi - lo, 1e-9)
    return float(np.log(s / (1.0 - s)))
