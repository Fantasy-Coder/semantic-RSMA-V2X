"""
=====================================================================
  semantic.py —— 语义通信代理模型（压缩比 ↔ 保真度 ↔ 语义速率 ↔ 时延）
--------------------------------------------------------------------
  设计思路（借鉴了以下几篇论文，详细对应见 docs/论文借鉴清单.md）：
    1. Yan 2022 (WCL) "Resource Allocation for Text Semantic Communications"
       定义语义频谱效率 S-SE = 每 Hz·秒 送达的"有效语义量"。
       -> 本模块 `semantic_efficiency()` 采用这一"有效收益 / 时频开销"骨架。
    2. Zhao 2025 (TCOM) "Compression Ratio Allocation for Probabilistic
       Semantic Communication with RSMA"
       压缩比 κ 越小 → 语义数据包越小，但语义计算功耗越大；
       并把"计算功耗 + 发射功率"放进同一个功率预算。
       -> 本模块 `compute_power()` 与 `encoding_delay_s()` 来自这里。
    3. Cai 2025 (IEEE IoT-J) "Semantic Importance-Aware Image Transmission
       in V2X Networks"
       用"内容均衡采样 + 广义 Logistic 拟合"把神经网络黑盒变成解析代理函数。
       -> 本模块 `fidelity()` 就是这种饱和型拟合曲线。
    4. Zhang 2026 (TVT) "Bit and Semantic Joint Transmission in V2X"
       用有限块长（短包）公式刻画 URLLC 解码成功概率。
       -> 本模块 `decode_success_prob()` 使用有限块长高斯近似。

  ★ 单位约定（全代码统一，务必牢记）：
      · κ        : 压缩比，κ=1 不压缩，κ=0.25 表示数据量压到 1/4；
      · N        : 每用户每时隙需要送达的"原始语义单元数"（如 12 个 token）；
      · β_bit    : 每个原始语义单元的比特数（如 64 bit）→ 压缩后包大小
                   L(κ) = N · β_bit · κ  （bit）
      · R (bps/Hz): 户可在其子带上达到的频谱效率（不含带宽份额 w）；
                  算法内部用 w_k·log2(1+γ_k) 得到实际谱效。
      · T_tx (s) : 传输时长 = L(κ) / (w_k·B·R)
      · S-SE     : 语义单元 / slot / Hz，见 semantic_efficiency()。
=====================================================================
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy.special import erf


@dataclass
class SemanticParams:
    """从 config['semantic'] 抽取出来的语义模型参数（可被 YAML 覆盖）。"""
    fam_a: float = 0.30
    fam_k: float = 2.0
    family_scale_db: float = 10.0
    kappa_min: float = 0.25
    kappa_max: float = 1.0
    comp_p0_w: float = 0.02
    comp_p1_w: float = 0.10
    kappa_fidelity_exp: float = 1.0   # 高 SNR 时的压缩失真指数上限 γ_hi
    # 信道相关失真（Adaptable Semantic Compression 的核心思想）：
    #   ρ_eff = ρ_snr(SNR) · κ^γ(SNR)，  γ(SNR) = γ_hi · σ( (SNR−S_γ)/W_γ )
    #   · 低 SNR：γ→0，压缩几乎不掉保真度（本来就传不清楚，先传完更要紧）
    #   · 高 SNR：γ→γ_hi，压缩代价明显（本来就传得清，压了纯亏）
    #   ⇒ κ 成为逐用户自适应变量，热力图上呈现"差信道才压"的斜带。
    fid_exp_snr_mid_db: float = 12.0  # γ 从 0 升到 γ_hi 的中点 SNR (dB)
    fid_exp_snr_width_db: float = 6.0 # γ 过渡带的宽度 (dB)
    enc_delay_min_ms: float = 1.0     # κ=1（不压缩）时的编码时延
    enc_delay_max_ms: float = 4.0     # κ=κ_min（压到最狠）时的编码时延

    @classmethod
    def from_cfg(cls, cfg: Dict) -> "SemanticParams":
        s = cfg["semantic"]
        return cls(
            fam_a=float(s["fam_a"]),
            fam_k=float(s["fam_k"]),
            family_scale_db=float(s.get("family_scale_db", 10.0)),
            kappa_min=float(s["kappa_min"]),
            kappa_max=float(s["kappa_max"]),
            comp_p0_w=float(s.get("comp_p0_w", 0.02)),
            comp_p1_w=float(s.get("comp_p1_w", 0.10)),
            kappa_fidelity_exp=float(s.get("kappa_fidelity_exp", 2.0)),
            fid_exp_snr_mid_db=float(s.get("fid_exp_snr_mid_db", 12.0)),
            fid_exp_snr_width_db=float(s.get("fid_exp_snr_width_db", 6.0)),
            enc_delay_min_ms=float(s.get("enc_delay_min_ms", 1.0)),
            enc_delay_max_ms=float(s.get("enc_delay_max_ms", 4.0)),
        )


class SemanticModel:
    """语义代理模型。所有函数都接受 numpy 数组 / 标量，返回形状相同的数组。"""

    def __init__(self, cfg: Dict):
        self.p = SemanticParams.from_cfg(cfg)
        res = cfg["resource"]
        self.deadline_s = float(res["deadline_ms"]) / 1000.0
        self.slot_s = float(res["slot_ms"]) / 1000.0
        self.blk_symbols = float(res["blk_len_symbols"])
        self.bw_hz = float(cfg["scenario"]["bandwidth_mhz"]) * 1e6
        self.num_units = float(res.get("semantic_units_per_slot", 12.0))
        self.n_ref = float(res.get("semantic_units_ref", 12.0))
        self.bits_per_unit = float(res.get("bits_per_semantic_unit", 64.0))

    # ------------------------------------------------------------------
    # 1) 语义保真度 ρ(SNR_dB)
    #        ρ = a + (1−a)·[1 − exp(−k·SNR_dB / S)]
    #    含义：SNR 极低时仍有 a 的底子（语义模型对噪声的鲁棒特征），
    #    随 SNR 单调爬升，在 SNR ≈ 3·S/k 之后基本饱和到 1。
    #    文献里 DeepSC 的 BLEU/SSIM 就是这种饱和型曲线（Cai 2025 的广义
    #    Logistic 拟合 / Adaptable Semantic Compression 的解析拟合），
    #    因此用单边饱和的指数形式，参数少、可解释。
    #      · S = family_scale_db，控制"饱和发生在多少 dB"
    #      · k = fam_k，控制爬升斜率
    # ------------------------------------------------------------------
    def fidelity(self, snr_db: np.ndarray) -> np.ndarray:
        x = np.maximum(np.asarray(snr_db, dtype=float), 0.0)
        a = self.p.fam_a
        return a + (1.0 - a) * (1.0 - np.exp(-self.p.fam_k * x / self.p.family_scale_db))

    # ------------------------------------------------------------------
    # 1b) 压缩失真指数 γ(SNR) 与"压缩后有效保真度"
    #        γ(SNR) = γ_hi · σ( (SNR − S_γ) / W_γ )
    #        ρ_eff  = ρ_snr(SNR) · κ^γ(SNR)
    #    物理含义（这是"语义压缩比要自适应"的根）：
    #      · SNR 差（< S_γ）：γ≈0 → 压狠了也不掉保真度。既然本来就传不清，
    #        不如把包压小、先保证"传得完"；这是压缩在弱信道上的救援作用。
    #      · SNR 好（> S_γ）：γ→γ_hi → 压狠了保真度明显下降。既然本来能传清，
    #        压了纯亏，最优就是不压（κ=1）。
    #    若 γ 与 SNR 无关（旧的线性折算），带宽一旦充裕，κ 就永远只能是 1，
    #    压缩比这个决策变量也就失去了存在的意义。
    # ------------------------------------------------------------------
    def kappa_exponent(self, snr_db: np.ndarray) -> np.ndarray:
        x = np.asarray(snr_db, dtype=float)
        z = (x - self.p.fid_exp_snr_mid_db) / max(self.p.fid_exp_snr_width_db, 1e-6)
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        return self.p.kappa_fidelity_exp * sig

    def effective_fidelity(self, snr_db: np.ndarray, kappa: np.ndarray) -> np.ndarray:
        """ρ_eff = ρ_snr(SNR) · κ^{γ(SNR)}，SNR 用该用户实际子带 SINR（dB）。"""
        k = np.clip(np.asarray(kappa, dtype=float), self.p.kappa_min, self.p.kappa_max)
        gam = self.kappa_exponent(snr_db)
        return np.clip(self.fidelity(snr_db) * np.power(k, gam), 0.0, 1.0)

    # ------------------------------------------------------------------
    # 2) 压缩后数据包大小（bit）：L(κ) = N · β_bit · κ
    # ------------------------------------------------------------------
    def payload_bits(self, kappa: np.ndarray) -> np.ndarray:
        k = np.clip(np.asarray(kappa, dtype=float), self.p.kappa_min, self.p.kappa_max)
        return self.num_units * self.bits_per_unit * k

    # ------------------------------------------------------------------
    # 3) 压缩计算功耗（Zhao 2025 的"计算-通信功率挤占"）
    #    P_comp(κ) = p0 + p1 * (1/κ - 1)      （每用户、全带宽口径）
    #    · 二次形式 (1/κ-1)^2 在 κ=0.25 时高达 3.65 W，远超 1 W 预算，
    #      任何压缩都直接违约，“压缩省时延”的收益被完全抹掉；
    #    · 线性形式在 κ=0.25 时 0.02+0.10×3 = 0.32 W，与正文给出的
    #      “压缩越狠越费电、但不至于吃掉整条链路”的定性结论一致。
    #    实际计入预算时再乘以带宽份额 w_k（见 env.evaluate）。
    # ------------------------------------------------------------------
    def compute_power(self, kappa: np.ndarray) -> np.ndarray:
        k = np.clip(np.asarray(kappa, dtype=float), self.p.kappa_min, self.p.kappa_max)
        return self.p.comp_p0_w + self.p.comp_p1_w * (1.0 / k - 1.0)

    # ------------------------------------------------------------------
    # 4) 语义编码时延（s）：κ 越小，压缩计算越久
    # ------------------------------------------------------------------
    def encoding_delay_s(self, kappa: np.ndarray) -> np.ndarray:
        k = np.clip(np.asarray(kappa, dtype=float), self.p.kappa_min, self.p.kappa_max)
        tmin, tmax = self.p.enc_delay_min_ms, self.p.enc_delay_max_ms
        x = (1.0 / k - 1.0) / (1.0 / self.p.kappa_min - 1.0)      # 0(κ=1) → 1(κ=κ_min)
        return (tmin + (tmax - tmin) * x) * 1e-3

    # ------------------------------------------------------------------
    # 5) 传输时延（s）：T_tx = L(κ) / (B · R)
    #    R 为“已含带宽分配 w”的每 Hz 谱效，故 B·R 就是用户实际可用的 bit/s。
    # ------------------------------------------------------------------
    def transmission_delay_s(self, kappa: np.ndarray, rate_bps_hz: np.ndarray) -> np.ndarray:
        L = self.payload_bits(kappa)
        r = np.maximum(np.asarray(rate_bps_hz, dtype=float), 1e-6) * self.bw_hz
        return L / r

    # ------------------------------------------------------------------
    # 5a) 子带谱效（bps/Hz，已含带宽份额）
    #     r_k = b_k · log2(1 + σ_k / b_k)，σ_k 为"占满带宽"口径的 SINR。
    #     等价于 Shannon 容量 w_k·B·log2(1 + P_k|h_k|²/(N0·w_k·B)) / B。
    # ------------------------------------------------------------------
    def bit_rate_bps_hz(self, sinr_band: np.ndarray, b_k: np.ndarray) -> np.ndarray:
        b = np.clip(np.asarray(b_k, dtype=float), 1e-6, 1.0)
        s = np.maximum(np.asarray(sinr_band, dtype=float), 1e-12)
        return b * np.log2(1.0 + s)

    # ------------------------------------------------------------------
    # 5b) 一个时隙内可送达的原始语义单元数
    #     delivered = min( R·b·B·(T_slot − T_enc) / (β_bit·κ) , N )
    #     其中 R·b 已经是地面速率（含带宽份额），可用时长要扣掉卸载计算耗时 T_enc。
    # ------------------------------------------------------------------
    def delivered_units(self, kappa: np.ndarray, rate_bps_hz: np.ndarray,
                        enc_delay_s: np.ndarray | None = None) -> np.ndarray:
        k = np.clip(np.asarray(kappa, dtype=float), self.p.kappa_min, self.p.kappa_max)
        enc = self.encoding_delay_s(k) if enc_delay_s is None else np.asarray(enc_delay_s, dtype=float)
        usable = np.maximum(self.slot_s - enc, 0.0)
        bits = np.maximum(np.asarray(rate_bps_hz, dtype=float), 0.0) * self.bw_hz * usable
        units = bits / (self.bits_per_unit * k)
        return np.minimum(units, self.num_units)

    # ------------------------------------------------------------------
    # 5c) 实际传输码率（bps/Hz）：L(κ) 在一个时隙内传完所需的谱效
    #     R_req = L(κ) / (B · T_slot)   —— 与有限块长公式对照（诊断用）
    # ------------------------------------------------------------------
    def required_rate_bps_hz(self, kappa: np.ndarray) -> np.ndarray:
        L = self.payload_bits(kappa)
        return L / (self.bw_hz * self.slot_s)

    # ------------------------------------------------------------------
    # 6) 有限块长下的解码成功概率（URLLC）
    #    高斯近似：ε ≈ Q( (C − R_req)·sqrt(n / V) )，C=log2(1+γ)，V=1−1/(1+γ)²
    #    n 取“该用户分到的带宽份额 × 整个时隙”的符号数（Hz·s = 符号数）。
    # ------------------------------------------------------------------
    def decode_success_prob(self, sinr_linear: np.ndarray, rate_bps_hz: np.ndarray,
                            blk_len: float | None = None,
                            w: np.ndarray | None = None) -> np.ndarray:
        n = float(self.blk_symbols) if blk_len is None else float(blk_len)
        if w is not None:
            n = self.bw_hz * np.clip(np.asarray(w, dtype=float), 1e-6, 1.0) * self.slot_s
        g = np.maximum(np.asarray(sinr_linear, dtype=float), 1e-9)
        r = np.maximum(np.asarray(rate_bps_hz, dtype=float), 1e-9)
        cap = np.log2(1.0 + g)
        v = 1.0 - 1.0 / (1.0 + g) ** 2
        gap = (cap - r) * np.sqrt(n / np.maximum(v, 1e-6))
        eps = 0.5 * (1.0 - erf(gap / np.sqrt(2.0)))
        return 1.0 - np.clip(eps, 1e-12, 1.0)

    # ------------------------------------------------------------------
    # 7) 语义频谱效率 S-SE（单位：原始语义单元 / s / Hz）
    #
    #        S_k = (owed_k / N_ref) · fid_k / (b_k · T_slot)
    #        owed_k = min(N, R_k·b_k·B·(T_slot−T_enc)/(β_bit·κ_k))
    #
    #    · owed_k : 资源在数学上“能搬动”的原始语义单元数（含压缩收益 1/κ）
    #    · N_ref  : 归一化参考业务量（semantic_units_ref，默认 12 个/slot），
    #               使“刚好搬满 N_ref、fid=1、独占全带宽”时 S-SE = N_ref/T_slot = 2400；
    #               **不除 B** 是我们自己的口径（详见论文“指标说明”）：
    #               除以 B 后数值落到 1e-4 量级，图上分不清方法优劣。
    #    · b_k    : 该用户私有占用的时频块份额 b_p,k = w_k（私有块 = 带宽份额；公共流功率域叠加、不占额外频谱）
    #               （适用口径：全网时频恒为 1·T_slot，见 env.evaluate 的时频结构说明）
    #    · fid_k  : 有效保真度 ρ(SNR)·κ^γ（压缩代价）
    #
    #    ★ 关键性质（答辩要讲）：
    #      ① 分母 ∝ w_k ⇒ 用户越“省带宽”，S-SE 越高，资源分配才有意义；
    #      ② 同一用户改 κ：R 基本不变，owed ∝ 1/κ 而上限 N 截断，
    #         分子最大约 N·κ^γ，γ=1 时为常量 ⇒ 饱和后 κ 在 [κ*，1] 内
    #         对 S-SE 无差别，只差在计算功耗与时延上（这正是 Zhao 2025
    #         的结论：压缩比的意义由资源/时延约束决定）；
    #      ③ 每用户自成一个 S-SE，整网指标取均值 ⇒ 多用户下略有“重复计算
    #         种子”的效应，用 owed 截断到 N 来抑制。
    # ------------------------------------------------------------------
    def semantic_efficiency(self, delivered_units: np.ndarray, b_used: np.ndarray,
                            kappa: np.ndarray | None = None,
                            fidelity: np.ndarray | None = None) -> np.ndarray:
        """b_used 为该用户实际占用的时频块份额 b_p,k = w_k（见上方口径说明）。"""
        w = np.clip(np.asarray(b_used, dtype=float), 1e-6, 1.0)
        eff = np.asarray(delivered_units, dtype=float) / max(self.n_ref, 1e-6)
        if fidelity is not None:
            eff = eff * np.clip(np.asarray(fidelity, dtype=float), 0.0, 1.0)
        return np.maximum(eff, 0.0) / (w * self.slot_s)
