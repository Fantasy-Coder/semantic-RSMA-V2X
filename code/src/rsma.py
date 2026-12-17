"""
=====================================================================
  rsma.py —— 多址方式的 SINR / 速率公式（RSMA / NOMA / OMA）
--------------------------------------------------------------------
  这里只放"教科书级别的物理层公式"，不掺任何优化与学习逻辑，
  方便对照开题报告里的系统模型逐条检查。

  ★ 统一口径（全工程一致，务必牢记）：
     资源块 = 时间片 × 频率块。时隙等分给 K 个用户（每片 T_b = T_slot/K），
     第 j 个时间片内整段带宽 B 被用户 j 独占；频率维度上再按 w_k 分块。
     于是任意两个用户的资源块（时间片 OR 频带）互不重叠，用户间没有
     "整段重叠"的自干扰：
       · RSMA：公共流 + 自己的私有流叠加在自己的资源块内 → 块内自干扰；
       · NOMA：用户间 SIC 叠加 → 弱用户承受强用户干扰；
       · OMA ：各传各的 → 无干扰。
     跨块之间只保留一个**泄漏因子** ε（加窗/滤波器不理想带来的邻块
     干扰），由配置 rsma.cross_block_leakage 控制，ε=0 即理想正交。
     平均带宽份额 w̄_k 定义为占用资源占总时频资源的比例 = w_k/K。

     γ0_k = |h_k|²·G_beam / (N0B · B)   —— "发射 1 W、独占全带宽 B"的 SNR
             （N0B 为每 Hz 噪声功率，B 为系统总带宽，单位：线性）

     用户 k 只占 w_k 的带宽份额，噪声功率随带宽线性缩放：
         N_k = w_k · (N0B·B)  ⇒  SNR_k = P_k·γ0_k / w_k

     · RSMA（1-layer）：公共流与所有私有流同时发给 K 个用户，在用户 k
       的块内，公共流和 k 的私有流同频叠加；外用户私有流叠加时按 ε 泄漏，
       再加上 SIC 后公共流的残余 β_sic·P_c：
         γ_c,k = P_c·γ0_k / (1 + γ0_k·(P_k + ε·Σ_{j≠k} P_j))
         γ_p,k = P_k·γ0_k / (1 + γ0_k·(ε·Σ_{j≠k} P_j + β_sic·P_c))
       （用户先译公共流，此时自己的私有流是干扰；SIC 掉公共流后
        译私有流，只剩泄漏 + SIC 残余。β_sic 由 rsma.sic_imperfection_db
        决定，默认理想 SIC ⇒ γ_p,k 与 OMA 同口径。）
       env 里再除以 w_k 得到子带上的实际 SINR。
     · NOMA（下行 SIC，按 γ0 由弱到强）：各用户在**同一块**上叠加，
       弱用户此时把强用户的信号当干扰：
         γ_k = P_k·γ0_k / (1 + γ0_k·Σ_{j: γ0_j>γ0_k} P_j)
       env 里同样除以 w_k。
     · OMA：各用户独占一块，用户间无干扰：
         SINR_k = P_k·γ0_k / w_k，R_k = w_k·log2(1+SINR_k)。
=====================================================================
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def rsma_sinr(snr0: np.ndarray, p_c: float, p_p: np.ndarray,
              leakage: float = 0.0,
              sic_imperfection_db: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """1-layer RSMA：返回 (公共流 SINR, 私有流 SINR)，形状均为 (K,)，线性值。

    参数
      snr0    : (K,) 单位功率、占满带宽时的 SNR（线性），即 γ0
      p_c     : 公共流发射功率（W）
      p_p     : (K,) 各用户私有流发射功率（W）
      leakage : 跨块泄漏因子 ε，外用户私有流只按 ε 倍功率进干扰（0=理想正交）
      sic_imperfection_db : SIC 残余干扰系数 β_sic 的 dB 值。默认 0 dB ⇒
                β_sic = 1，即"公共流完全没被擦掉"这一最保守口径；
                若想刻画理想 SIC，传一个很小的 dB 值（如 -60 dB ⇒ β_sic≈1e-6），
                此时 γ_p,k 退化为与 OMA 同口径。env 从
                rsma.sic_imperfection_db 读取本参数。

    译码顺序（用户 k 侧）：
      ① 先把公共流当有用信号、自己的私有流当干扰：
             γ_c,k = P_c·γ0_k / (1 + γ0_k·(P_k + ε·Σ_{j≠k} P_j))
      ② SIC 掉公共流后译私有流，干扰是公共流擦除后的残余 β_sic·P_c
          加上外用户泄漏：
             γ_p,k = P_k·γ0_k / (1 + γ0_k·(ε·Σ_{j≠k} P_j + β_sic·P_c))
    """
    g = np.asarray(snr0, dtype=float)
    p_p = np.asarray(p_p, dtype=float)
    total = float(np.sum(p_p))
    own = p_p
    others = np.maximum(total - own, 0.0)
    leak = float(leakage) * others * g          # 外用户私有流的泄漏
    beta_sic = 10.0 ** (float(sic_imperfection_db) / 10.0)
    residual = beta_sic * float(p_c) * g        # SIC 后公共流的残余
    # ① 公共流：自己的私有流全部当干扰
    sinr_c = p_c * g / (own * g + leak + 1.0)
    # ② 私有流：SIC 掉公共流后，只剩泄漏 + SIC 残余
    sinr_p = own * g / (leak + residual + 1.0)
    return np.maximum(sinr_c, 1e-12), np.maximum(sinr_p, 1e-12)


def water_filling(snr0: np.ndarray, w: np.ndarray, p_tx: float,
                  p_floor_frac: float = 0.10, max_ratio: float = 4.0) -> np.ndarray:
    """带"公平上限"的注水式功率分配（fair water-filling）。

    ★ 为什么不能用教科书上的纯注水：
      纯注水的解是 P_k = max(0, 1/λ − w_k/γ0_k)，均匀带宽下就是 max(0, λ' − 1/γ0_k)。
      本场景 γ0 跨度可达 30 dB（1e-4 ~ 1e2），于是"1/λ − 1/γ0_k"对除最弱用户外的
      所有人都几乎等于 1/λ —— 纯注水退化成"均分 = (1−ρ)P/(K−1)"，最低效；
      若再引入功率上下限，最弱用户被彻底断供。两种情况都不是我们想要的。

    ★ 本实现的做法（与文献里常用的 fractional power control 同族）：
      1) 先按 ν_k ∝ γ0_k^η 给出提案，η = 0.5 ⇒ 信道强 10 dB 多分约 3.16 倍；
      2) 再用 max_ratio 把最大/最小功率比钳住（默认 4 倍，6 dB），
         防止强用户把功率全吃掉（V2X 里弱用户被"饿死"直接掉线）；
      3) 用 p_floor_frac 给每个用户留底（默认 10% 均值）。
      这套规则 kappa/beta 仍由智能体决定，功率规则本身是"标准答案"的对比项。
    """
    g = np.maximum(np.asarray(snr0, dtype=float), 1e-12)
    w = np.maximum(np.asarray(w, dtype=float), 1e-6)
    n = g.size
    nu = np.power(g, 0.5)
    # 压到 [μ/max_ratio, μ] 区间（μ = 平均提案），再归一化
    mu = float(np.mean(nu))
    nu = np.clip(nu, mu / max_ratio, mu * max_ratio)
    share = nu / np.sum(nu)
    floor = p_floor_frac / n * p_tx
    return self_normalize(share, p_tx, floor, n)


def self_normalize(share: np.ndarray, p_tx: float, floor: float, n: int) -> np.ndarray:
    """把相对份额 + 保底值拼成满足 ΣP = p_tx 的绝对功率。"""
    p = floor + share * max(p_tx - floor * n, 0.0)
    return p / np.sum(p) * p_tx


def noma_power_from_beta(beta: np.ndarray, snr0: np.ndarray, p_tx: float,
                         order: str = "weak_first") -> np.ndarray:
    """把智能体输出的"归一化功率份额 β_k"翻译成 NOMA 的真实功率配比。

    ★ 为什么要单独做这一步（NOMA 的"配对纪律"）：
      在 NOMA 里，SIC 解码顺序由**信道增益**决定，而不是由功率份额决定。
      若直接用 p_k = P·β_k（β 由 softmax 给出、与实际 SNR 无关），弱用户的
      接收功率会被强用户"淹掉"，K≥3 时整条 SIC 链崩溃，达标率掉到 1/K
      ——这是"分配逻辑与协议不匹配"，不是 NOMA 本身不行。
      RSMA 没这个问题：它的公共流本来就能照顾弱用户，所以 RSMA 用 β 直接配
      私有流功率是自洽的。

    本函数采用"弱用户优先"的经典 NOMA 功率控制（fractional power control）：
        β̃_k = β_k · (1/γ0_k)^δ / Σ_j β_j · (1/γ0_j)^δ
    其中 δ = 0.5 是半补偿指数：信道差 10 dB ⇒ 多分约 3.16 倍功率。
    这样 β 仍然表达"智能体希望谁多拿功率"的偏好，但物理上保证
      远处弱用户分到更多功率 → SIC 链（先解弱用户再解强者）能走通。
    """
    b = np.clip(np.asarray(beta, dtype=float), 1e-9, None)
    g = np.maximum(np.asarray(snr0, dtype=float), 1e-12)
    frac = (1.0 / g) ** 0.5                    # fractional power control 权重
    share = b * frac
    share = share / np.sum(share)
    return p_tx * share


def noma_sinr(snr0: np.ndarray, p: np.ndarray) -> np.ndarray:
    """NOMA（下行，SIC）：按 γ0 由弱到强排序。

    弱用户 SIC 的时候还没轮到强用户解码，所以弱用户的 SINR 里
    要承受"所有比自己强的用户"的干扰；最强用户解完其他所有流后
    只看噪声。
    """
    g = np.asarray(snr0, dtype=float)
    p = np.asarray(p, dtype=float)
    K = len(g)
    order = np.argsort(g)                    # 由弱到强
    out = np.zeros(K)
    for rank, k in enumerate(order):
        stronger = order[rank + 1:]
        inter = float(np.sum(p[stronger] * g[stronger])) if len(stronger) else 0.0
        out[k] = p[k] * g[k] / (inter + 1.0)
    return np.maximum(out, 1e-12)


def oma_sinr(snr0: np.ndarray, p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """OMA（OFDMA 分带宽）：返回 P_k·γ0_k / w_k，用户之间无干扰。

    env 里再用 R_k = w_k·log2(1 + P_kγ0_k/w_k) 得到 bps/Hz，
    等价于 Shannon 容量 w_k·B·log2(1 + P_k|h_k|²/(N0·w_k·B))。
    """
    g = np.asarray(snr0, dtype=float)
    p = np.asarray(p, dtype=float)
    w = np.maximum(np.asarray(w, dtype=float), 1e-6)
    return np.maximum(p * g / w, 1e-12)
