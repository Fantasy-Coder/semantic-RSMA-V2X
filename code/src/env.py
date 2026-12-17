"""
=====================================================================
  env.py —— RSMA-V2X 语义通信环境（Gym 风格，自写，不依赖 gym 包）
---------------------------------------------------------------------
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

  ★ 资源块口径（与 rsma.py 完全一致）
       资源 = 时隙 T_slot × 全带宽 B，下行 FDMA：用户 k **全时段**
       占用 w_k·B 的频率块（Σw_k = 1），私有流功率 p_k 全部集中
       在这块上：
         · OMA ：各传各的 → 块内无干扰；
         · NOMA：K 个用户同块 SIC 叠加 → 弱用户承受强用户干扰；
         · RSMA：公共流功率 p_c **均匀铺满全带宽 B**，与每个用户
           的私有块功率域叠加（不额外占频谱），详见"五."。
       S-SE 分母 = 全网时频 = Σw_k·T_slot = 1·T_slot（恒定），
       跨方法、跨 K 均可直接对比。

  ★ 一. 每个时隙的业务需求（"三档要求"）
       每用户每时隙需要送达 N 个语义单元（N 随用户数 K 增长，模拟拥塞）。
        要想让某个用户合格，必须同时满足四条硬约束：
        (1) 吞吐：   一个时隙内可搬的语义单元 m_k ≥ N，即
                      R_k·B·(T_slot − T_enc) / (β_bit·κ_k) ≥ N；
        (2) 时延：   T_enc(κ) + T_tx ≤ deadline（如 20 ms）；
        (3) 可靠性： 有限块长解码成功概率 ≥ stop_prob（如 0.90）。
         (4) 谱效：   语义频谱效率（私有块+公共流加成）≥ min_rate。
        四条逐用户判定，达标用户记为 user_ok=True。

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

  ★ 五. RSMA 公共流截面（叠加式 1-layer，"公共流对所有用户都可用"）
         公共流是**组播/广播**流（Clerckx 标准 1-layer RSMA + V2X 协作
         感知叙事）：同一条消息以功率 p_c 均匀铺满全带宽 B，每个用户
         在自己的私有块上与私有流**一起**收到它（功率域叠加，先解
         公共流、SIC 擦除、再解私有流，公式见 rsma.py）。
         · κ_c = min κ   （组播按最弱成员编码：包最小、最稳传）；
         · R_c = min_k w_k·log2(1+γ_c,k)（速率由最慢接收者决定）；
         · 合成账目：owed = owed_p + owed_c；保真度按搬运量加权；
           可靠性 psuc = psuc_p·psuc_c（两次独立解码事件）；时延取
           并行 max（公共/私有同时编码、同时发射）；
         · b_c_share 仅作**开关**：≤0 时强制 p_c ≡ 0，RSMA 严格
           退化成 OMA 账目（A/B 消融：
           env.reset(..., override={"common_block_share": 0})）。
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
    rate_sem: np.ndarray = field(default_factory=lambda: np.zeros(0))  # 约束④口径谱效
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
        # 公共流**开关**：b_c_share > 0 启用叠加式 RSMA 公共流；≤ 0 时
        # 强制 p_c ≡ 0，RSMA 严格退化成 OMA 式（A/B 消融用）。数值本身
        # 无物理含义——叠加式公共流不占频谱，只占功率域。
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
        self._traj_pos: np.ndarray | None = None
        self._traj_shadow: np.ndarray | None = None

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
        # 公共流开关默认置"开"（1/K > 0，数值无物理含义，仅表启用）；
        # 消融时 override common_block_share=0 关闭（RSMA 退化成 OMA 式）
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
        self._build_traj()
        return self._obs()

    def step(self, action: np.ndarray, method: str = METHOD_RSMA_SEM) -> Tuple[np.ndarray, float, bool, StepInfo]:
        a = self._repair(action)
        info = self.evaluate(a, method=method)
        self.t += 1
        if self._traj_pos is not None:
            self._apply_traj(self.t)
        else:
            self.channel.step(self.slot_s)
        self.prev_satisfaction = float(np.mean(info.satisfaction))
        done = self.t >= self.episode_len
        return self._obs(), info.reward, done, info

    def freeze(self, flag: bool = True) -> None:
        """兼容旧接口：冻结与否**都不再影响**信道演化。

        2026-12 之前，freeze=True 会整段跳过 channel.step()，而
        evaluate_policy() 默认 freeze=True，于是"车速"在**所有**评估里
        完全不生效（v=20/50/100 km/h 结果逐位相同）。现在信道由 reset()
        时按 seed 预生成的整段轨迹驱动（见 _build_traj），撒点与轨迹只由
        seed 决定、与动作无关，所以所有方法天然在同一串信道上比，时变
        随车速保留，结果完全可复现。本函数保留为空操作，仅为不破坏现有
        调用方。
        """
        self._frozen = bool(flag)

    def _build_traj(self) -> None:
        """预生成整段 episode 的信道轨迹（只依赖 seed 与场景参数）。

        为什么预生成：位置/阴影的演化只由撒点、车速、dt 和 RNG 决定，
        与策略动作**无关**。把它一次性算出来，之后每个时隙按 t 索引，
        就天然满足"所有方法在同一信道上比"，也避免了"freeze 时整段跳过
        channel.step 导致车速失效"的老 bug（见 freeze() 注释）。
        """
        n = self.episode_len + 1
        pos = np.empty((n,) + self.channel.pos.shape)
        shadow = np.empty((n,) + self.channel.shadow_db.shape)
        pos[0] = self.channel.pos
        shadow[0] = self.channel.shadow_db
        snap0 = self.channel.snapshot()
        for i in range(1, n):
            self.channel.step(self.slot_s)
            pos[i] = self.channel.pos
            shadow[i] = self.channel.shadow_db
        # 轨迹算完把信道拨回 t=0 的状态，保证 reset 后的观测/信道一致
        self.channel.restore(snap0)
        self.channel.rng.bit_generator.state = snap0["rng_state"]
        self._traj_pos, self._traj_shadow = pos, shadow

    def _apply_traj(self, t: int) -> None:
        """把信道切到轨迹第 t 个时隙。"""
        i = min(int(t), len(self._traj_pos) - 1)
        self.channel.pos = self._traj_pos[i].copy()
        self.channel.shadow_db = self._traj_shadow[i].copy()
        self.channel.time = i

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
        # t_tx 按"本时隙实际搬运量"折算（owed ≤ N）：传得动的用户付满包
        # 时间，传不动的用户只付"占满一个时隙"的时间，剩余量走补发轮数
        # （rounds·T_slot）。避免"满包时延 + 补发"双重计费把慢用户的
        # 时延无端放大到违约。物理口径：送达 N 个单元共需
        # ceil(N/owed) 个时隙 ⇒ delay ≈ t_enc + ceil(N/owed)·T_slot。
        t_tx = self.sem.transmission_delay_s(kappa, np.maximum(rate, 1e-9)) \
            * np.clip(owed / max(self.num_units, 1e-9), 0.0, 1.0)
        snr_db = 10.0 * np.log10(np.maximum(snr, 1e-12))
        fid = self.sem.effective_fidelity(snr_db, kappa)
        p_suc = self.sem.decode_success_prob(snr, self.sem.required_rate_bps_hz(kappa),
                                             w=b_k)
        return owed, fid, p_suc, t_tx, t_enc

    # ------------------------------------------------------------------
    # 核心：给定动作，计算性能与奖励（不推进时间）
    # ------------------------------------------------------------------
    def evaluate(self, a_raw: np.ndarray, method: str = METHOD_RSMA_SEM) -> StepInfo:
        """① 私有流：用户 k 全时段独占 w_k·B 频块，功率 p_k 全部集中其上；
           ② 公共流（RSMA 叠加式）：功率 p_c 铺满全带宽 B、与各私有块
              功率域叠加，组播消息全体可解，速率 R_c = min_k C_c,k；
               C_c,k = w_k·log2(1+γ_in,k) + (1−w_k)·log2(1+p_c·γ0_k)，含外块主项（码字铺满全带宽）
           ③ 合成账目：语义量相加（owed_p + owed_c）、保真度按搬运量加权、
              可靠性取两事件级联（psuc_p·psuc_c）、时延取并行 max；
              b_c_share ≤ 0 时 p_c ≡ 0，全部账目退化为 OMA 口径。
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
        #   下行 FDMA：用户 k **全时段**独占 w_k·B 频率块（Σw_k=1），
        #   私有流功率 p_k 全部集中在这块上：
        #       b_p,k = w_k        （私有块 = 带宽份额）
        #   RSMA 公共流是**功率域叠加**（1-layer，Clerckx 标准模型）：
        #   p_c 均匀铺满全带宽 B，落到用户 k 块上的功率是 p_c·w_k，与
        #   块噪声相除后 w_k 消掉（见 rsma.py）⇒ 公共流**不占额外频谱**，
        #   代价全在功率域（ρ 切走总功率），收益是 K 份广播语义量。
        #   因此 RSMA / NOMA / OMA 的时频口径完全一致（都只花 Σw·T_slot）。
        #
        #   b_c_share 只作**开关**（数值无物理含义）：
        #     > 0 ：启用公共流（reset 默认 1/K，恒为正）；
        #     ≤ 0 ：强制 p_c ≡ 0，RSMA 严格退化成 OMA（A/B 消融：
        #            env.reset(..., override={"common_block_share": 0})）。
        rsma_on = (method in (self.METHOD_RSMA_SEM, self.METHOD_RSMA_BIT)
                   and self.b_c_share > 0.0)
        b_p = w

        # --- 计算功耗与发射功率共享总功率（Zhao 2025：压缩耗电挤占发射功率） ---
        p_enc = self.sem.compute_power(kappa)
        p_comp = p_enc * w if self.comp_scale_by_bw else p_enc
        p_comp_total = float(np.sum(p_comp))
        p_tx_total = max(self.p_max - p_comp_total, 1e-4)

        snr0 = self.channel.snr_linear(1.0)
        snr_db = 10.0 * np.log10(np.maximum(snr0, 1e-12))     # 单位功率 SNR（作图用）

        rho = float(par["rho"])
        if method in (self.METHOD_RSMA_SEM, self.METHOD_RSMA_BIT):
            # ---- RSMA（1-layer 叠加式）：功率切分 ρ ----
            #   ★ 注意：p_max 是 **gNB 全网总功率**，不是每用户功率。
            #     ρ 从总预算切出公共流功率 p_c = ρ·P_tx（铺满全带宽 B，
            #     功率域叠加、不占额外频谱）；其余 (1−ρ)·P_tx 按 β 分给
            #     K 个私有流（Σβ=1）⇒ 实际发射总功率恒为 P_tx。
            #     K 越大每用户分到的功率越小，这正是多用户下的功率拥挤；
            #     若按"每人一个 p_p"配功率，总功率会随 K 线性膨胀，不成立。
            #   消融（b_c_share ≤ 0）：p_c ≡ 0、p_p = P_tx·β，由
            #   rsma_sinr 的"p_c=0 锚点"σ_p ≡ oma_sinr，严格退化 OMA。
            if not rsma_on:
                rho = 0.0                        # 生效比例归零（记录口径）
            p_c = rho * p_tx_total
            p_p = (p_tx_total - p_c) * beta
            # 全带宽口径 SINR（第 4 参 w 为带宽份额，契约见 rsma.py）
            sinr_c, sinr_p = rsma_sinr(snr0, p_c, p_p, w,
                                       leakage=self.leakage,
                                       sic_imperfection_db=self.sic_db)
            # ① 私有流：用户 k 在自己的 w_k·B 块上，SIC 擦掉公共流后解码
            owed_p, fid_p, psuc_p, t_tx_p, t_enc_p = self._block(
                kappa, sinr_p, b_p, p_comp)
            rate_priv = self.sem.bit_rate_bps_hz(self._to_band(sinr_p, b_p), b_p)
            rate_sem = rate_priv
            # ② 公共流（组播）：κ_c 按最弱成员编码（min κ → 包最小、
            #    最稳传）；速率 R_c = min_k C_c,k（逐用户全带宽公共谱效，
            #    含自有块与外块两份贡献，公式见下方代码注释）；一次广播
            #    对全体用户送达同一份语义量（广播增益）。
            if rsma_on:
                kappa_c = float(np.min(kappa))
                # 公共流铺满全带宽 B（功率域叠加、不占额外频谱），用户 k
                # 在每个频块上都收得到这同一个码字：
                #   自有块 k：信号 p_c·w_k·g_k，受自己私有流干扰 →
                #     块内 SINR γ_in,k = σ_c,k / w_k（rsma.py 契约）；
                #   外块 j≠k：ε=0 无跨块干扰，信号 p_c·w_j·g_k 与噪声
                #     w_j·N0 同比例缩 → 块内 SINR γ_out,k = p_c·γ0_k。
                # 逐用户全带宽公共流谱效（bps/Hz）：
                #   C_c,k = w_k·log2(1+γ_in,k) + (1−w_k)·log2(1+γ_out,k)
                # 旧实现只记自有块一项，漏掉外块主项，量级差约 K 倍，
                # 正是 common_rate≈0.01–0.03、RSMA rel_ok 全灭的根因。
                gamma_in = self._to_band(sinr_c, w)               # 自有块公共流 SINR
                gamma_out = p_c * snr0                            # 外块公共流 SINR
                r_c_k = (self.sem.bit_rate_bps_hz(gamma_in, w)
                         + (1.0 - w) * np.log2(1.0 + np.maximum(gamma_out, 0.0)))
                r_c = float(np.min(r_c_k))                        # 组播由最慢接收者决定
                # 约束④口径谱效：私有块谱效 + 公共流组播谱效（逐用户）
                rate_sem = rate_priv + r_c_k
                # 容量等效 SINR：γ_eff,k = 2^{C_c,k} − 1，把铺满全带宽的
                # 单个组播码字折成用户 k 上的等效 AWGN 信道，
                # 保真度与可靠性统一参考这一口径
                gamma_eff = np.power(2.0, r_c_k) - 1.0
                t_enc_c = float(self.sem.encoding_delay_s(kappa_c))
                owed_c = float(self.sem.delivered_units(kappa_c, r_c, t_enc_c))
                # t_tx_c 同 _block 口径：按实际搬运量折算。组播速率由最慢
                # 接收者决定（r_c 可能很小），满包口径会把时延无端放大到
                # 违约；折算后公共流只付占满一个时隙的时间，剩余量并入
                # 补发轮数统一折算。
                t_tx_c = float(self.sem.transmission_delay_s(kappa_c, max(r_c, 1e-9))
                              * min(owed_c, self.num_units) / max(self.num_units, 1e-9))
                # 保真度：私有/公共两部分按各自搬运量占比加权混合；
                # 公共部分用容量等效 SINR（全带宽码字口径，逐用户不同）
                fid_c = self.sem.effective_fidelity(
                    10.0 * np.log10(np.maximum(gamma_eff, 1e-12)), kappa_c)
                lam_c = owed_c / np.maximum(owed_p + owed_c, 1e-9)
                fid = lam_c * fid_c + (1.0 - lam_c) * fid_p
                # 可靠性：私有、公共两包独立解码，成功概率级联相乘。
                # 公共码字铺满全带宽 → 块长 = B·T_slot（旧实现在此处
                # 误用 w_k·B·T_slot，把码字缩短了约 K 倍）
                psuc_c = self.sem.decode_success_prob(
                    gamma_eff, float(self.sem.required_rate_bps_hz(kappa_c)),
                    blk_len=self.sem.bw_hz * self.sem.slot_s)
                psuc = psuc_p * psuc_c
                # 时延：两流并行编码、并行发射（功率域叠加本就同时）→ 取 max
                t_enc = np.maximum(t_enc_p, t_enc_c)
                t_tx = np.maximum(t_tx_p, t_tx_c)
                owed = np.minimum(owed_p + owed_c, self.num_units)
                common_rate = r_c
            else:
                # 公共流关闭：全部账目退化为私有流（≡ OMA 口径）
                owed, fid, psuc = owed_p, fid_p, psuc_p
                t_enc, t_tx = t_enc_p, t_tx_p
                common_rate = 0.0
            p_public = float(p_c)
        elif method == self.METHOD_NOMA_SEM:
            # NOMA：SIC 顺序由信道强弱决定，因此功率必须按"弱用户优先"配比，
            # 不能直接把 softmax 份额当功率用（否则弱用户被强用户淹掉，SIC 链崩溃）。
            # K 个用户的私有流全部**功率域叠加**在全带宽 B 上（共享频谱），
            # 弱用户在 SIC 前承受强用户干扰，干扰功率按受害用户 k 自己
            # 的信道衰减计算（见 rsma.noma_sinr：Σ_j p_j·γ0_k）；SINR 为全带宽口径。
            p_p = noma_power_from_beta(beta, snr0, p_tx_total)
            p_public = 0.0
            common_rate = 0.0
            sinr_p = noma_sinr(snr0, p_p)
            # NOMA 链路按全带宽 b_k=1 计算：γ 已是整块频谱上的 SINR，
            # 传 ones 避免 _block 再做 w_k 折算（与 rsma.noma_sinr 口径
            # 一致；资源记账 used_res 仍按名义份额 w，不矛盾）。
            owed, fid, psuc, t_tx, t_enc = self._block(
                kappa, sinr_p, np.ones_like(b_p), p_comp)
            rate_priv = np.log2(1.0 + np.maximum(sinr_p, 1e-12))
            rate_sem = rate_priv
        elif method == self.METHOD_OMA_SEM:
            p_p = p_tx_total * beta
            p_public = 0.0
            common_rate = 0.0
            sinr_p = oma_sinr(snr0, p_p)
            owed, fid, psuc, t_tx, t_enc = self._block(kappa, sinr_p, b_p, p_comp)
            rate_priv = self.sem.bit_rate_bps_hz(self._to_band(sinr_p, b_p), b_p)
            rate_sem = rate_priv
        else:
            raise ValueError(f"未知方法：{method}")

        owed = np.minimum(owed, self.num_units)                        # 单用户最多搬 N 个
        sat = np.clip(owed / max(self.num_units, 1e-9), 0.0, 1.0)

        # --- 时延：若一个时隙没能搬完，接下来的时隙里在自己的专属块上继续补发 ---
        #   用户每时隙最多搬 owed（本块能搬的量），故补发轮数 = ceil(N/owed) − 1。
        #   公共流是广播（一次发射全体受益、不额外占频谱），其搬运量已并入
        #   owed，补发轮数按"总搬运量"统一折算。
        rounds = np.clip(np.ceil(self.num_units / np.maximum(owed, 1e-6)) - 1.0, 0.0, 20.0)
        delay_s = t_enc + t_tx + rounds * self.slot_s
        delay_ok = delay_s <= self.deadline_s
        rel_ok = psuc >= self.stop_prob
        # 约束④：语义频谱效率（私有块 + RSMA 公共流加成）≥ min_rate。
        # rate_sem 口径见各方法分支（NOMA 为全带宽 log2(1+γ_k)）。
        rate_ok = rate_sem >= self.min_rate - 1e-9
        user_ok = (sat >= 1.0 - 1e-6) & delay_ok & rel_ok & rate_ok
        violation = float(np.mean(np.maximum(1.0 - sat, 0.0)))

        # --- S-SE（语义频谱效率）：有效语义量 = min(送达, N)·fid·1[合格] ---
        #    分母 = 全网实际占用时频 = Σ_k w_k·T_slot = 1·T_slot（恒定）：
        #    叠加式 RSMA 公共流不占额外频谱（功率域叠加），三种方法的
        #    时频开销完全一致，S-SE 跨方法、跨 K 可直接对比；公共流对
        #    每个用户送达一份（owed 已含 owed_c），分子自动含 K 份广播
        #    收益，分母仍是共用的一次时频。
        eff_units = owed * np.clip(fid, 0.0, 1.0) * user_ok.astype(float)
        s_se = self.sem.semantic_efficiency(eff_units, b_p)           # 用户级，仅作图
        used_res = float(np.sum(b_p)) * self.slot_s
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
            bit_rate=rate_priv,   # 逐方法正确链路谱效（RSMA/OMA=私有块, NOMA=全带宽）
            rate_sem=rate_sem,   # 约束④口径谱效（user_ok 第四条硬约束用）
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
