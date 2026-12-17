"""
=====================================================================
  env.py —— RSMA-V2X 语义通信环境（Gym 风格，自写，不依赖 gym 包）
--------------------------------------------------------------------
  这是整个仿真实验的"考场"：每个时隙给智能体一个状态，
  智能体给出 {压缩比、公共流功率占比、私有功率分配、带宽分配}，
  环境算 SINR → 语义保真度 → 语义速率 → 时延/可靠性 → 奖励。

  ┌─────────────────────────────────────────────────────────────────┐
  │ 状态 s_t（每用户 3 维 + 全局 3 维）                             │
  │   per-user : 归一化距离、阴影、速度                             │
  │   global   : 上一步满足率、时隙进度、平均单位功率 SNR            │
  │ 动作 a_t（先经 sigmoid/softmax 压到合法区间）                   │
  │   a[0]        → rho    公共流占总发射功率比例 ∈ [0.05,0.9]      │
  │   a[1:1+K]    → kappa  每用户语义压缩比 ∈ [κ_min,1]             │
  │   a[1+K:1+2K] → beta   私有功率分配（softmax）                  │
  │   a[1+2K:1+3K]→ w      带宽分配（softmax，含 w_floor 下界）      │
  │ 奖励 r_t = 平均满足率(达标用户上) − 违约惩罚 − 超功率惩罚        │
  └─────────────────────────────────────────────────────────────────┘

  ★ 资源块口径（与 rsma.py 一致）
       资源块 = 时间片 × 频带。每用户分到 1/K 的时间片（整段带宽 B）
       和 w_k 比例的频带（整时隙），两用户之间的块互不重叠；
       平均带宽份额 w̄_k = w_k/K 用于折算噪声与 S-SE 分母。

  ★ 一. 每个时隙的业务需求（"三档要求"）
       每用户每时隙需要送达 N 个语义单元（N 随用户数 K 增长，模拟拥塞）。
       要想让某个用户合格，必须同时满足三条硬约束：
        (1) 吞吐：   一个时隙内可搬的语义单元 m_k ≥ N，即
                      R_k·B·(T_slot − T_enc) / (β_bit·κ_k) ≥ N；
        (2) 时延：   T_enc(κ) + T_tx ≤ deadline（如 20 ms）；
        (3) 可靠性： 有限块长解码成功概率 ≥ stop_prob（如 0.90）。
       三条逐用户判定，达标用户记为 user_ok=True。

  ★ 二. 每个用户的满足率 s_k ∈ [0,1]（策略梯度用的稠密信号）
         s_k = min(1, m_k / N)
         m_k = R_k·B·(T_slot − T_enc)/(β_bit·κ)
         · 多址增益、功率/带宽分配、语义压缩 κ 全部体现在 R_k 与 m_k 上。

  ★ 三. 奖励
         r = mean( s_k·1[合格] ) − λ_v·违约率 − λ_p·超功率

  ★ 四. S-SE 口径（已修正"极小带宽退化"问题）
         原写法 S_k = 送达量/(w_k·T_slot)，w_k→0 时分母→0，出现
         "给 0.1% 带宽换 10000 倍 S-SE"的假最优。本版改为
         "总语义吞吐 / 总资源"口径，并对带宽设下界：

             S = Σ_k [ m_k·fid_k ] / (B·Σ_k w_k·T_slot)          ← 全网聚合
             s_se_k = m_k·fid_k / (N_ref·w_k·T_slot)   （用户级，仅作图）

         连续变量下二者只差一个常数因子（Σw_k = 1），但聚合口径更符合
         Yan 2022 "网络级语义频谱效率"的定义，并且不会因单个 w_k→0
         而发散。配置 rl.w_floor 给 w 设下界（w_k ≥ w_floor/K），
         使"把带宽压到零"不再是可行解。

  ★ 五. RSMA 公共流截面（"公共流对所有用户都可用"）
         1-layer RSMA 的公共流面向全小区，因此即使某用户自己的资源块
         很窄，只要公共流功率足够，公共流就能顶上。本版按
         "共享公共流": R_c 取所有用户公共流速率的均值再乘各自带宽份额，
         并单独记录 common_rate 用于可视化。
=====================================================================
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np

from .channel import V2XChannel
from .rsma import noma_power_from_beta, noma_sinr, oma_sinr, rsma_sinr
from .semantic import SemanticModel


@dataclass
class StepInfo:
    """一次决策的完整"现场信息"，用于画图与 CSV 记录。"""
    snr_db: np.ndarray = field(default_factory=lambda: np.zeros(0))
    sinr_db: np.ndarray = field(default_factory=lambda: np.zeros(0))
    kappa: np.ndarray = field(default_factory=lambda: np.zeros(0))
    rho: float = 0.0
    p_private: np.ndarray = field(default_factory=lambda: np.zeros(0))
    p_public: float = 0.0
    comp_power: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tx_power_total: float = 0.0
    bandwidth: np.ndarray = field(default_factory=lambda: np.zeros(0))
    common_rate: float = 0.0
    bit_rate: np.ndarray = field(default_factory=lambda: np.zeros(0))
    owed_units: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fidelity: np.ndarray = field(default_factory=lambda: np.zeros(0))
    semantic_rate: np.ndarray = field(default_factory=lambda: np.zeros(0))
    s_se: np.ndarray = field(default_factory=lambda: np.zeros(0))
    s_se_net: float = 0.0
    s_se_ok: float = 0.0          # 达标用户人均 S-SE（横向比较用，避免 K 维放大）
    ok_rate: float = 0.0          # 达标率 = 1 − violation
    satisfaction: np.ndarray = field(default_factory=lambda: np.zeros(0))
    delay_ms: np.ndarray = field(default_factory=lambda: np.zeros(0))
    success_prob: np.ndarray = field(default_factory=lambda: np.zeros(0))
    user_ok: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    violation: float = 0.0
    reward: float = 0.0
    method: str = "RSMA-Sem"


class RSMAV2XEnv:
    """RSMA-V2X 下行语义通信环境。

    使用方法：
        env = RSMAV2XEnv(cfg)
        obs = env.reset(num_users=5, speed_kmh=50)
        for _ in range(T):
            obs, r, done, info = env.step(action, method="RSMA-Sem")
        # 想换基线只改 method：RSMA-Bit / NOMA-Sem / OMA-Sem
    """

    METHOD_RSMA_SEM = "RSMA-Sem"
    METHOD_RSMA_BIT = "RSMA-Bit"
    METHOD_NOMA_SEM = "NOMA-Sem"
    METHOD_OMA_SEM = "OMA-Sem"
    ALL_METHODS = (METHOD_RSMA_SEM, METHOD_RSMA_BIT, METHOD_NOMA_SEM, METHOD_OMA_SEM)
    SEMANTIC_METHODS = (METHOD_RSMA_SEM, METHOD_NOMA_SEM, METHOD_OMA_SEM)

    def __init__(self, cfg: Dict, seed: int | None = None):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.get("seed", 0) if seed is None else seed)
        self.channel = V2XChannel(cfg, self.rng)
        self.sem = SemanticModel(cfg)

        res = cfg["resource"]
        self.p_max = float(res["total_power_w"])
        self.min_rate = float(res["min_rate_bps_hz"])     # 语义频谱效率下限
        self.deadline_s = float(res["deadline_ms"]) / 1e3
        self.slot_s = float(res["slot_ms"]) / 1e3
        self.stop_prob = float(res.get("stop_prob", res.get("target_success", 0.90)))
        self.num_units = self.sem.num_units
        self.bits_per_unit = self.sem.bits_per_unit
        self.penalty_viol = float(res.get("penalty_violation", 1.0))
        self.penalty_power = float(res.get("penalty_power", 5.0))
        self.comp_scale_by_bw = bool(res.get("comp_power_scale_by_bandwidth", True))
        # 跨块泄漏因子 ε：外用户私有流在别人资源块上的残余干扰（0=理想正交）
        self.leakage = float(cfg.get("rsma", {}).get("cross_block_leakage", 0.0))
        # SIC 残余：默认 -60 dB（理想 SIC），见 rsma.rsma_sinr
        self.sic_db = float(cfg.get("rsma", {}).get("sic_imperfection_db", -60.0))

        self.gamma = float(cfg["rl"]["gamma"])
        self.use_repair = bool(cfg["rl"]["use_action_repair"])
        self.action_space_mode = str(cfg["rl"].get("action_space", "grouped"))
        # 带宽下界系数：w_k ≥ w_floor/K（softmax 后重新归一化到和为 1）
        # 公共（广播）块占比：RSMA 的公共流占全网时频的 b_c 份额，
        # 其余 1−b_c 由 K 个用户的私有块瓜分。取 1/K 对应"第 K 块留作广播"，
        # 也可整段带宽内频分（频域 RSMA），二者在本文模型里等价。
        self.b_c_share = float(res.get("common_block_share", 0.0))
        self.w_floor = float(cfg["rl"].get("w_floor", 0.05))

        self.kappa_min = self.sem.p.kappa_min
        self.kappa_max = self.sem.p.kappa_max
        self.rho_min, self.rho_max = 0.05, 0.90
        self.episode_len = int(cfg["resource"].get("episode_len", 30))

        self.K = 0
        self.t = 0
        self.speed_kmh: float | None = None
        self.prev_satisfaction = 0.0
        self._frozen = False

    # ------------------------------------------------------------------
    # 维度
    # ------------------------------------------------------------------
    @property
    def obs_dim(self) -> int:
        return 3 * self.K + 3

    @property
    def act_dim(self) -> int:
        return 1 + 3 * self.K

    # ------------------------------------------------------------------
    # 重置 / 推进
    # ------------------------------------------------------------------
    def reset(self, num_users: int | None = None, speed_kmh: float | None = None,
              override: Dict | None = None) -> np.ndarray:
        K = int(num_users if num_users is not None else self.cfg["experiment"]["num_users_default"])
        self.K = K
        self.t = 0
        self.prev_satisfaction = 0.0
        # 每个用户每时隙的业务量随用户数增大（V2X 拥塞场景）
        base_n = float(self.cfg["resource"].get("semantic_units_per_slot", 12.0))
        load_gain = float(self.cfg["resource"].get("load_gain", 0.0))
        self.num_units = base_n * (1.0 + load_gain * (K - 1) / float(K))
        # 公共块占比默认 = 1/K（第 K 块留作广播），允许在 reset 时覆盖做消融
        self.b_c_share = 1.0 / float(K)
        if override:
            if "num_units" in override:
                self.num_units = float(override["num_units"])
            if "speed_kmh" in override:
                speed_kmh = override["speed_kmh"]
            if "common_block_share" in override:
                self.b_c_share = float(override["common_block_share"])
        self.sem.num_units = self.num_units
        self.channel.reset(K, speed_kmh, override=override)
        self.speed_kmh = self.channel.target_speed
        return self._obs()

    def step(self, action: np.ndarray, method: str = METHOD_RSMA_SEM) -> Tuple[np.ndarray, float, bool, StepInfo]:
        a = self._repair(action)
        info = self.evaluate(a, method=method)
        if not self._frozen:
            self.channel.step(self.slot_s)
        self.t += 1
        self.prev_satisfaction = float(np.mean(info.satisfaction))
        done = self.t >= self.episode_len
        return self._obs(), info.reward, done, info

    def freeze(self, flag: bool = True) -> None:
        """冻结车辆位置/阴影，让不同方法在完全相同的信道上比。"""
        self._frozen = bool(flag)

    # ------------------------------------------------------------------
    # 动作解析 / 校验
    # ------------------------------------------------------------------
    def decode_action(self, a_raw: np.ndarray) -> Dict[str, np.ndarray]:
        """把动作向量解包成物理参数。使用 sigmoid / softmax，天然有界。

        · rho  = rho_min + (rho_max−rho_min)·sigmoid(a[0])       ∈ [0.05,0.90]
        · κ_k  = κ_min   + (κ_max−κ_min)  ·sigmoid(a[1+k])       ∈ [0.25,1.0]
        · β    = softmax(a[1+K : 1+2K])                           Σβ=1
        · w    = w_floor/K + (1−w_floor)·softmax(a[1+2K : 1+3K])  Σw=1，w_k≥w_floor/K
          带宽下界的物理意义：任何用户至少分到均分份额的 w_floor 倍，
          防止"把带宽压到近乎 0、却因分母极小而抬高 S-SE"的退化解。
        """
        a = np.asarray(a_raw, dtype=float).reshape(-1)
        K = self.K
        rho = self.rho_min + (self.rho_max - self.rho_min) * _sigmoid(a[0])
        kappa = self.kappa_min + (self.kappa_max - self.kappa_min) * _sigmoid(a[1:1 + K])
        beta = _softmax(a[1 + K:1 + 2 * K])
        w_raw = _softmax(a[1 + 2 * K:1 + 3 * K])
        w = self.w_floor / K + (1.0 - self.w_floor) * w_raw
        return {"rho": float(rho), "kappa": kappa, "beta": beta, "w": w}

    def _repair(self, a_raw: np.ndarray) -> np.ndarray:
        """动作校验层：数值卫生 + 软边界压缩。"""
        a = np.nan_to_num(np.asarray(a_raw, dtype=float).reshape(-1),
                          nan=0.0, posinf=3.0, neginf=-3.0)
        if a.size != self.act_dim:
            raise ValueError(f"动作维度应为 {self.act_dim}，收到 {a.size}")
        return np.clip(a, -3.0, 3.0) if self.use_repair else a

    @staticmethod
    def _to_band(sinr: np.ndarray, w: np.ndarray) -> np.ndarray:
        """把"全带宽口径"的 SINR 折算到带宽份额 w 的子带上（噪声同比例缩小）。"""
        return np.maximum(np.asarray(sinr, dtype=float), 1e-12) / np.maximum(np.asarray(w, dtype=float), 1e-6)

    # ------------------------------------------------------------------
    # 私有工具：单用户"给定 σ_k 与带宽 b_k，能搬多少原始语义单元、保真度多少"
    #   这里把"带宽 → 速率 → 送达量 / 保真度"的链条集中成一函数，
    #   使 evaluate() 中的主链路与"公共流搬运"两条路径共用同一套语义模型。
    # ------------------------------------------------------------------
    def _block(self, kappa: np.ndarray, sigma: np.ndarray, b_k: np.ndarray,
               p_comp: np.ndarray):
        """给定用户子带 SINR σ_k（全带宽口径）与带宽份额 b_k，返回
        (送达的原始单元 owed, 保真度 fid, 解码成功概率 p_succ, 传输时延 t_tx)。

        · 子带谱效  r_k   = b_k · log2(1 + σ_k/b_k)         （σ/b = 子带 SINR）
        · 送达单元  owed  = min(N, r_k·B·(T−T_enc) / (β_bit·κ))
        · 保真度    fid   = f(SNR_dB) · κ^γ，SNR 取子带 SINR
        · 成功率    p_suc = 有限块长高斯近似，块长 n = B·b_k·T_slot
        """
        snr = self._to_band(sigma, b_k)
        rate = self.sem.bit_rate_bps_hz(snr, b_k)                       # 每用户谱效 (K,)
        t_enc = self.sem.encoding_delay_s(kappa)
        owed = self.sem.delivered_units(kappa, rate, t_enc)
        t_tx = self.sem.transmission_delay_s(kappa, np.maximum(rate, 1e-9))
        snr_db = 10.0 * np.log10(np.maximum(snr, 1e-12))
        fid = self.sem.effective_fidelity(snr_db, kappa)
        p_suc = self.sem.decode_success_prob(snr, self.sem.required_rate_bps_hz(kappa),
                                             w=b_k)
        return owed, fid, p_suc, t_tx, t_enc

    # ------------------------------------------------------------------
    # 核心：给定动作，计算性能与奖励（不推进时间）
    # ------------------------------------------------------------------
    def evaluate(self, a_raw: np.ndarray, method: str = METHOD_RSMA_SEM) -> StepInfo:
        """① 资源块：每用户独占"1/K 时隙 × 整段带宽"，块内按功率 w_k·P_tx 发私有流；
           ② RSMA 的公共流是**广播**：所有用户在自己的接收块内都能解出同一条公共流，
              速率取 min_k，即公共流承担的语义量对所有用户通用；
           ③ 私有流与公共流叠加后由 SIC 分离，最终按"私有块 + 公共流"合计语义量。
        """
        K = self.K
        par = self.decode_action(a_raw)
        kappa = par["kappa"].copy()
        beta = par["beta"].copy()
        w = np.maximum(par["w"].copy(), 1e-9)
        w = w / np.sum(w)

        # RSMA-Bit：纯比特 RSMA，不允许语义压缩（κ 恒为 1）
        if method == self.METHOD_RSMA_BIT:
            kappa = np.ones(K)

        # --- 时频结构（全方法统一，这是"公平比较"的地基）---
        #   T_slot 切出 b_c 份额给公共/广播块，其余 (1−b_c) 平分给 K 个用户的私有块。
        #   · RSMA      : 公共块有内容（广播），私有块 (1−b_c)/K
        #   · OMA / NOMA: 没有公共流 → b_c 份额**空闲**（各自占的比 RSMA 少，吃亏）
        #   带宽份额 w_k 只决定"私有那部分怎么分"：b_p,k = w_k·(1−b_c)。
        #   全网时频恒为 1·T_slot，故 S-SE 的分母恒定，可与方法/K 横向比较。
        b_c = self.b_c_share
        b_p = w * (1.0 - b_c)
        b_cpu = b_c + b_p                                   # 公共块由全体接收 → 人均摊一份

        # --- 计算功耗与发射功率共享总功率（Zhao 2025：压缩耗电挤占发射功率） ---
        p_enc = self.sem.compute_power(kappa)
        p_comp = p_enc * w if self.comp_scale_by_bw else p_enc
        p_comp_total = float(np.sum(p_comp))
        p_tx_total = max(self.p_max - p_comp_total, 1e-4)

        snr0 = self.channel.snr_linear(1.0)
        snr_db = 10.0 * np.log10(np.maximum(snr0, 1e-12))     # 单位功率 SNR（作图用）

        rho = float(par["rho"])
        if method in (self.METHOD_RSMA_SEM, self.METHOD_RSMA_BIT):
            # ---- RSMA：私有流功率 = (1−ρ)·P_tx·β，公共流 = ρ·P_tx ----
            p_c = rho * p_tx_total
            p_p = (1.0 - rho) * p_tx_total * beta
            sinr_c, sinr_p = rsma_sinr(snr0, p_c, p_p, leakage=self.leakage,
                                       sic_imperfection_db=self.sic_db)
            # ① 私有流：只在自己的时隙块里发，块内带宽 b_p,k
            owed_p, fid_p, psuc_p, t_tx_p, t_enc = self._block(
                kappa, sinr_p, b_p, p_comp)
            # ② 公共流：广播给所有用户，速率取"所有用户都能解"的最小值。
            #    一个包广播给 K 个人只占一次传输 → 资源 b_c（不是 K 次），
            #    但搬动的语义量对每个用户都有效（这就是广播增益）。
            sinr_c_b = self._to_band(sinr_c, np.full(K, b_c))
            r_c = float(np.min(self.sem.bit_rate_bps_hz(sinr_c_b, np.full(K, b_c))))
            owed_c = self.sem.delivered_units(kappa, np.full(K, r_c), t_enc)
            owed = np.minimum(owed_p + owed_c, self.num_units)
            # 保真度：私有块与公共块按"时频占比"加权，各自用各自子带 SNR 的 κ 失真
            fid_c = float(self.sem.effective_fidelity(
                10.0 * np.log10(np.maximum(sinr_c_b, 1e-12))[0], kappa[0]))
            fid = (1.0 - b_c) * fid_p + b_c * fid_c
            # 可靠性：私有块与公共流块都要达到 stop_prob
            psuc = np.minimum(psuc_p, self.sem.decode_success_prob(
                sinr_c_b, np.full(K, r_c), w=np.full(K, b_c)))
            # 时延：两块串行，各自传输时间相加
            t_tx = t_tx_p + self.sem.transmission_delay_s(kappa, np.full(K, r_c))
            common_rate = r_c
            p_public = float(p_c)
        elif method == self.METHOD_NOMA_SEM:
            # NOMA：SIC 顺序由信道强弱决定，因此功率必须按"弱用户优先"配比，
            # 不能直接把 softmax 份额当功率用（否则弱用户被强用户淹掉，SIC 链崩溃）。
            # NOMA 把 K 个用户叠加在同一个正交块里 → 全部私有数据挤进 (K−1)/K 时频。
            p_p = noma_power_from_beta(beta, snr0, p_tx_total)
            p_public = 0.0
            common_rate = 0.0
            sinr_p = noma_sinr(snr0, p_p)
            owed, fid, psuc, t_tx, t_enc = self._block(kappa, sinr_p, b_p, p_comp)
        elif method == self.METHOD_OMA_SEM:
            p_p = p_tx_total * beta
            p_public = 0.0
            common_rate = 0.0
            sinr_p = oma_sinr(snr0, p_p, b_p)
            owed, fid, psuc, t_tx, t_enc = self._block(kappa, sinr_p, b_p, p_comp)
        else:
            raise ValueError(f"未知方法：{method}")

        owed = np.minimum(owed, self.num_units)                        # 单用户最多搬 N 个
        sat = np.clip(owed / max(self.num_units, 1e-9), 0.0, 1.0)

        # --- 时延：若一个时隙没能搬完，接下来的时隙里在自己的专属块上继续补发 ---
        #   用户每时隙最多搬 owed（本块能搬的量），故补发轮数 = ceil(N/owed) − 1。
        #   公共流块是广播，一次发全体受益，不按用户重复占用，故不计入补发轮数。
        rounds = np.clip(np.ceil(self.num_units / np.maximum(owed, 1e-6)) - 1.0, 0.0, 20.0)
        delay_s = t_enc + t_tx + rounds * self.slot_s
        delay_ok = delay_s <= self.deadline_s
        rel_ok = psuc >= self.stop_prob
        user_ok = (sat >= 1.0 - 1e-6) & delay_ok & rel_ok
        violation = float(np.mean(np.maximum(1.0 - sat, 0.0)))

        # --- S-SE（语义频谱效率）：有效语义量 = min(送达, N)·fid·1[合格] ---
        #    分母 = 全网实际占用的时频 = (Σ_k b_p,k + b_c)·T_slot = 1·T_slot，
        #    因为时频结构固定（私有块 (K−1)/K + 公共块 1/K），分母恒定。
        #    于是 S-SE 的横向比较等价于"同一 T_slot 内搬了多少有效语义单元"，
        #    不同方法 / 不同 K 之间可直接对比。
        eff_units = owed * np.clip(fid, 0.0, 1.0) * user_ok.astype(float)
        s_se = self.sem.semantic_efficiency(eff_units, b_p)           # 用户级，仅作图
        # 公共块对每个用户都送达一份，故分子含 K 份广播收益，分母是共用的一次时频
        used_res = (float(np.sum(b_p)) + b_c) * self.slot_s
        s_se_net = float(np.sum(eff_units)) / max(used_res * 1.0, 1e-12)

        power_violation = max(0.0, (p_comp_total + p_tx_total) - self.p_max) / self.p_max
        # ------------------------------------------------------------------
        # 奖励（答辩要能讲清楚"为什么这么设计"）：
        #   ① 有效语义吞吐 sse_norm：本题的目标函数就是 S-SE，直接按它给主奖励；
        #      归一化基准 = "全部达标 + fid=1 + 独占全网" 时的 S-SE，故落在 (0,1]。
        #      ⇒ 这一项对 κ 敏感：压太狠 fid↓、送达量虽 1/κ↑ 但被 N 截断，
        #        只有"够用就够、保真优先"的 κ 才是最优，κ 因此才可学。
        #   ② 达标率：避免智能体只顾"多搬"而不顾"搬完"，防止退化解。
        #   ③ 违约惩罚 + 功耗惩罚：软约束。
        # ------------------------------------------------------------------
        sse_cap = self.num_units * self.K / (self.slot_s * 1.0)   # 上界（fid=1、全达标）
        sse_norm = float(s_se_net) / max(sse_cap, 1e-9)
        reward = (0.55 * min(sse_norm, 1.0)
                  + 0.35 * float(np.mean(user_ok))
                  - 0.10 * violation
                  - self.penalty_power * power_violation)
        # 达标用户人均 S-SE：不同 K 下 S-SE 总量随用户数线性增长，
        # 横向比方法时要看"每个用户平均搬了多少"，故单列一项。
        s_se_ok = float(np.sum(s_se * user_ok)) / max(float(np.sum(user_ok)), 1.0)

        return StepInfo(
            snr_db=snr_db,
            sinr_db=10.0 * np.log10(np.maximum(sinr_p, 1e-12)),
            kappa=kappa,
            rho=rho,
            p_private=p_p,
            p_public=p_public,
            comp_power=p_comp,
            tx_power_total=float(p_tx_total),
            bandwidth=w,
            common_rate=common_rate,
            bit_rate=self.sem.bit_rate_bps_hz(self._to_band(sinr_p, b_p), b_p),
            owed_units=owed,
            fidelity=fid,
            semantic_rate=owed * fid * user_ok * self.channel.bw_hz / self.slot_s,
            s_se=s_se,
            s_se_net=s_se_net,
            s_se_ok=s_se_ok,
            ok_rate=1.0 - violation,
            satisfaction=sat,
            delay_ms=delay_s * 1e3,
            success_prob=psuc,
            user_ok=user_ok,
            violation=violation,
            reward=reward,
            method=method,
        )

    # ------------------------------------------------------------------
    # 观测
    # ------------------------------------------------------------------
    def _obs(self) -> np.ndarray:
        feat = self.channel.state_features().reshape(-1)      # K*3
        g = self.channel.snr_linear(1.0)
        mean_snr_db = float(np.mean(10 * np.log10(np.maximum(g, 1e-12))))
        global_feat = np.array([
            self.prev_satisfaction,
            self.t / float(self.episode_len),
            float(np.clip(mean_snr_db / 40.0, -1.5, 1.5)),
        ])
        return np.clip(np.concatenate([feat, global_feat]), -10.0, 10.0).astype(np.float32)


# ----------------------------------------------------------------------
# 内部工具函数
# ----------------------------------------------------------------------
def _sigmoid(x) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def _softmax(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)
