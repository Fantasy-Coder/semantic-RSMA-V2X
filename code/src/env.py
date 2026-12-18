"""
=====================================================================
  env.py —— RSMA-V2X 语义通信环境（Gym 风格，自写，不依赖 gym 包）
---------------------------------------------------------------------
  这是整个仿真实验的"考场"：每个时隙给智能体一个状态，
  智能体给出 {压缩比、公共流功率占比、私有功率分配、带宽分配}，
  环境算 SINR → 语义保真度 → 语义速率 → 时延/可靠性 → 奖励。

  ┌─────────────────────────────────────────────────────────────────┐
  │ 状态 s_t（每用户 3 维 + 全局 4 维）                             │
  │   per-user : 归一化距离、阴影、速度                             │
  │   global   : 上一步满足率、时隙进度、平均单位功率 SNR、上一拍的 g_s │
  │ 动作 a_t（先经 sigmoid/softmax 压到合法区间）                   │
  │   a[0]        → rho    公共流占总发射功率比例 ∈ [0.05,0.9]      │
  │   a[1:1+K]    → kappa  每用户语义压缩比 ∈ [κ_min,1]             │
  │   a[1+K:1+2K] → beta   私有功率分配（softmax）                  │
  │   a[1+2K:1+3K]→ w      带宽分配（softmax，含 w_floor 下界）      │
  │   a[1+3K:1+4K]→ g̃      每用户共享候选，取 g_s = min_k g̃_k       │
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
    g_s: float = 0.0              # 本时隙生效的共享比例（基座覆盖率 G/N）
    p_private: np.ndarray = field(default_factory=lambda: np.zeros(0))
    p_public: float = 0.0
    comp_power: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tx_power_total: float = 0.0
    bandwidth: np.ndarray = field(default_factory=lambda: np.zeros(0))
    common_rate: float = 0.0
    bit_rate: np.ndarray = field(default_factory=lambda: np.zeros(0))
    rate_sem: np.ndarray = field(default_factory=lambda: np.zeros(0))  # 约束④口径谱效
    owed_units: np.ndarray = field(default_factory=lambda: np.zeros(0))
    owed_private: np.ndarray = field(default_factory=lambda: np.zeros(0))  # 私有流本拍送达的增量单元数（补发记账口径）
    fidelity: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # v2 口径的"分链保真度"：私有链 ρ_p（逐用户）与公共链 ρ_p·Λ（逐用户）。
    # 二者用于 S-SE 的分子记账，也方便自检脚本逐项复算（见 scripts/selftest_v2.py）。
    fidelity_private: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fidelity_common_user: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fidelity_common: float = 0.0  # 公共码字保真度 ρ_c（已乘 psuc_c）；G=0 时为 0
    owed_common: float = 0.0      # 公共流本拍送达的基座单元数（≤G）
    semantic_rate: np.ndarray = field(default_factory=lambda: np.zeros(0))
    s_se: np.ndarray = field(default_factory=lambda: np.zeros(0))
    s_se_net: float = 0.0
    s_se_ok: float = 0.0          # 达标用户人均 S-SE（横向比较用，避免 K 维放大）
    ok_rate: float = 0.0          # 逐用户达标率 = mean(user_ok)（四条硬约束全过）
    mean_sat: float = 0.0         # 平均饱和率 = 1 − violation（平均搬完了多少，≠达标率）
    satisfaction: np.ndarray = field(default_factory=lambda: np.zeros(0))
    delay_ms: np.ndarray = field(default_factory=lambda: np.zeros(0))
    success_prob: np.ndarray = field(default_factory=lambda: np.zeros(0))
    user_ok: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    violation: float = 0.0
    reward: float = 0.0
    method: str = "RSMA-Sem"
    # 发射码率诊断（每 Hz）：私有流 R_lo/R_hi、公共流 R_c（组播可达）与
    # R_hi（整包服务码率，可靠性按它判）。论文写"码率 vs 容量"时直接引用。
    rate_tx_lo: np.ndarray = field(default_factory=lambda: np.zeros(0))
    rate_tx_hi: np.ndarray = field(default_factory=lambda: np.zeros(0))
    rate_common_tx: float = 0.0
    rate_common_hi: float = 0.0
    common_capacity_db: float = 0.0   # 最弱成员 γ_eff（dB），公共流能跑多快的上限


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
        # ★ 交付口径（写论文时必须明说）：sat/合格判定用"每用户 N 个单元"，
        #   因为业务模型就是"每时隙给每辆车 N 个原始语义单元"；公共流送来
        #   的基座算作该用户**已交付的一部分**（不重复计数、不凭空多给），
        #   私有流因此只搬增量、时延与功率省在前一维。见 evaluate() 的 S-SE 段。
        self.sat = True
        self.num_units = self.sem.num_units
        self.bits_per_unit = self.sem.bits_per_unit
        self.penalty_viol = float(res.get("penalty_violation", 1.0))
        self.penalty_power = float(res.get("penalty_power", 5.0))
        self.comp_scale_by_bw = bool(res.get("comp_power_scale_by_bandwidth", True))
        # 跨块泄漏因子 ε：外用户私有流在别人资源块上的残余干扰（0=理想正交）
        self.leakage = float(cfg.get("rsma", {}).get("cross_block_leakage", 0.0))
        # SIC 残余：默认 -60 dB（理想 SIC），见 rsma.rsma_sinr
        self.sic_db = float(cfg.get("rsma", {}).get("sic_imperfection_db", -60.0))

        # ------------------------------------------------------------------
        # 口径开关（2026-12-19 新增；缺省 legacy 冻结全部历史结果）
        #   metrics.mode = legacy | v2
        #     legacy：保留中期口径（S-SE 私有项不乘保真度、RSMA 私有保真度不含 κ、
        #             私有速率按 b·log2(1+σ) 少除一次带宽、约束④计入逐用户公共容量）
        #     v2    ：修正后口径
        #             (a) S-SE 私有项乘用户级保真度 ρ_k（论文 §2.5 的原意）
        #             (b) RSMA 私有保真度改用 ρ_snr·κ^γ（论文 §2.2.2 的原意）
        #             (c) 私有速率按 b·log2(1+γ)、γ=σ/b（契约见 semantic.py:273）
        #             (d) 约束④的公共流分量改为「组播速率均分」r_c/K（Σa_k=r_c），
        #                 而不是逐用户自身容量 C_c,k（后者不是实际可达速率）
        #   reward.mode = legacy | v2
        #     legacy：sse_ref = 6.0·K（单位错 1000 倍 ⇒ S-SE 项恒饱和）
        #     v2    ：sse_ref = reward.sse_ref_per_user·K，缺省 6000/用户
        # ------------------------------------------------------------------
        met = cfg.get("metrics", {}) or {}
        self.metrics_mode = str(met.get("mode", "legacy")).lower()
        if self.metrics_mode not in ("legacy", "v2"):
            raise ValueError(f"metrics.mode 只能取 legacy/v2，收到 {self.metrics_mode!r}")
        rcfg = cfg.get("reward", {}) or {}
        self.reward_mode = str(rcfg.get("mode", "legacy")).lower()
        if self.reward_mode not in ("legacy", "v2"):
            raise ValueError(f"reward.mode 只能取 legacy/v2，收到 {self.reward_mode!r}")
        # S-SE 的奖励归一化基准（单元/s）：
        #   legacy 用中期口径 6.0/用户（冻结历史，保持可复现）；
        #   v2 用 reward.sse_ref_per_user_v2（缺省 6000/用户），
        #   与 docs/实验记录 §6.6.2 的标定本意（K=8 ⇒ 4.8 万）一致。
        legacy_ref = float(rcfg.get("sse_ref_per_user", 6.0))
        v2_ref = float(rcfg.get("sse_ref_per_user_v2", 6000.0))
        self.sse_ref_per_user = v2_ref if self.reward_mode == "v2" else legacy_ref
        # 注意：K 在 reset 时才确定，故 sse_ref 用属性在 evaluate 内按 K 现算

        self.gamma = float(cfg["rl"]["gamma"])
        self.use_repair = bool(cfg["rl"]["use_action_repair"])
        self.action_space_mode = str(cfg["rl"].get("action_space", "grouped"))
        # g_s 的动作槽位（2026-12-18 修 off-by-one，见 docs/实验记录 §7.2）：
        #   旧口径 "legacy" 里 g 读 a[1+3K]，而那一维同时是 w 的第 K 个 logit
        #   （w 切片 a[2+2K:2+3K] 的末位），于是 a[2+3K] 成了没人读的死维、
        #   第 K 个用户的 w 与 g 共用一个 logit。全部历史结果与 ckpt 都是这个
        #   口径，故 "legacy" 原样保留以逐位复现；新实验一律用 "last"。
        self.g_dim_mode = str((cfg.get("rl", {}) or {}).get("g_dim_mode", "legacy"))
        if self.g_dim_mode not in ("legacy", "last"):
            raise ValueError(
                f"rl.g_dim_mode 只能取 legacy/last，收到 {self.g_dim_mode!r}")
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
        # 共享基座 / 私有增量的单元数（reset 后按当次 K 下的 N 重算）
        self.shared_ratio = float(self.sem.p.shared_ratio)
        self.G_shared = float(self.sem.shared_units(self.num_units, self.shared_ratio))
        self.N_private = max(self.num_units - self.G_shared, 0.0)
        self.speed_kmh: float | None = None
        self.prev_satisfaction = 0.0
        self._frozen = False
        self._traj_pos: np.ndarray | None = None
        self._traj_shadow: np.ndarray | None = None
        # 上一时隙生效的共享比例（进观测，见 _obs）
        self._last_gs = 0.0
        # 上一拍反馈（进观测；见 reset() 中同名常量的说明）
        self._prev_fid = 0.5
        self._prev_ok = 0.0
        self._prev_deliv = 0.5
        # 可靠性诊断钩子：置为 dict 时由 _block 写入 (r_emit, 块长, 包长)
        self._dbg_psuc: dict | None = None
        # v2 的 S-SE 公共项逐用户保真度 ρ_p·Λ（RSMA 分支写入；其余为空）
        self._sse_com_fid = np.zeros(0)
        self._sse_priv_fid = np.zeros(0)

    # ------------------------------------------------------------------
    # 维度
    # ------------------------------------------------------------------
    @property
    def obs_dim(self) -> int:
        # 逐用户 3 维（距离/阴影/速度）+ 全局 6 维：
        #   平均饱和、平均 SNR、上一拍 g_s、上一拍保真度、上一拍达标率、
        #   上一拍交付比。后三项是“动作后果”的闭环反馈（见 _obs / step）。
        #   t/episode_len 已移除（详见 docs/实验记录 §7）。
        return 3 * self.K + 6

    @property
    def act_dim(self) -> int:
        # 1(ρ) + 1(κ 公共均值) + K(κ 逐用户偏差) + K(β) + K(w) + 1(共享比例 g_s)
        # 注：g_s 是**全小区一个**组播决策，故只占 1 维（见 decode_action）。
        return 3 + 3 * self.K

    @property
    def g_index(self) -> int:
        """g_s 在动作向量里的下标。

        last   ⇒ 2+3K，动作向量的最后一维，g 与 w 互不干扰（正确口径）；
        legacy ⇒ 1+3K，与 w 第 K 个 logit 重叠（历史 bug，只为复现保留）。
        """
        return 2 + 3 * self.K if self.g_dim_mode == "last" else 1 + 3 * self.K

    # ------------------------------------------------------------------
    # 重置 / 推进
    # ------------------------------------------------------------------
    def reset(self, num_users: int | None = None, speed_kmh: float | None = None,
              override: Dict | None = None) -> np.ndarray:
        K = int(num_users if num_users is not None else self.cfg["experiment"]["num_users_default"])
        self.K = K
        # 每次 reset 清掉"ρ 外生"的诊断钩子，避免上一次扫描的残留
        self.public_weight = None
        self._last_gs = 0.0
        self.t = 0
        self.prev_satisfaction = 0.0
        # 观测里的"上一拍反馈"（见 _obs 与 docs/实验记录 §7）：
        #   _prev_fid   上一拍私人流平均保真度（ρ 律的负载信号）
        #   _prev_ok    上一拍达标率
        #   _prev_deliv 上一拍私有流交付比（1 视为达标；<1 表示没搬完）
        # 初值取"中性略差"（fid=0.5、大步长），让第一拍先走"稳"的动作，
        # 不要给成 0 触发"反正都是坏的"的取向。
        self._prev_fid = 0.5
        self._prev_ok = 0.0
        self._prev_deliv = 0.5
        # 每个用户每时隙的业务量随用户数增大（V2X 拥塞场景）
        base_n = float(self.cfg["resource"].get("semantic_units_per_slot", 12.0))
        load_gain = float(self.cfg["resource"].get("load_gain", 0.0))
        self.num_units = base_n * (1.0 + load_gain * (K - 1) / float(K))
        # 公共流开关默认置"开"（1/K > 0，数值无物理含义，仅表启用）；
        # 消融时 override common_block_share=0 关闭（RSMA 退化成 OMA 式）
        self.b_c_share = 1.0 / float(K)
        # 共享语义基座比例 g_s（**策略决策变量**，见 decode_action）：
        #   公共流只广播 G = round(g_s·N) 个"基座"单元，私有流只搬 N−G 个
        #   "增量"单元，见 env._partition()。g_s 从策略输出的 g̃_k 取 min；
        #   g_s=0 时退化成"人人自扫门前雪"的旧模型（公共流无内容可播）。
        #   fixed_share（None=可学；给定值=外生消融，如 g∈{0,0.25,0.5,0.75}）。
        self.g_min = float(self.sem.p.shared_ratio_min)
        self.g_max = float(self.sem.p.shared_ratio_max)
        self.fixed_share: float | None = None
        self.shared_ratio = float(np.clip(self.sem.p.shared_ratio,
                                          self.g_min, self.g_max))
        # 公共流功率名义占比：None ⇒ 由策略输出的 ρ 决定（训练/评估的正常口径）。
        # 诊断脚本可设成固定值做"ρ 外生"扫描；reset() 会复位成 None，
        # 必须**在 reset 之后**赋值。
        self.public_weight: float | None = None
        # 诊断钩子：把 w 按"组播最弱成员"加权拉宽的强度 λ（None=不动）。
        #   w ∝ softmax_original · exp(λ·relu(−snr_db + 阈值))，再归一化。
        self.dbg_tilt_weak: float | None = None   # 已废弃（见 evaluate 中的注释），保留字段防旧脚本引用
        # ★ 公共流一旦分走功率、就得真的搬基座——否则切过去的功率纯属扔掉。
        #   因此生产路径**不允许**"G_s>0 但公共流关闭"这种组合：关公共流
        #   （common_block_share=0）只会让 g_s 的实际生效值回到 0，模型退化为
        #   "人人自扫门前雪"的旧形态，三方法仍可同口径比较。
        self.no_split_fail = False
        if override:
            if override.get("common_block_share") is not None:
                self.b_c_share = float(override["common_block_share"])
            if override.get("fixed_share") is not None:
                self.fixed_share = float(override["fixed_share"])
        # 公共流关闭 ⇒ 基座无处承载，g_s 实际生效值归零（见上）
        if self.b_c_share <= 1e-12:
            self.fixed_share = 0.0
        if override:
            if override.get("num_units") is not None:
                self.num_units = float(override["num_units"])
            if "speed_kmh" in override:
                speed_kmh = override["speed_kmh"]
        if self.fixed_share is not None:
            self.shared_ratio = float(np.clip(self.fixed_share, 0.0, 1.0))
        self.sem.num_units = self.num_units
        self.G_shared, self.N_private = self._partition()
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
        # ★ 上一拍反馈进观测（2026-12-18 修，见 docs/实验记录 §7）：
        #   旧观测只有「设施状态（距离/阴影/速度）+ t/30 + 平均饱和」，
        #   **没有任何“我上次那个动作的后果”**。actor 于是学出一条与状态
        #   无关的时间表：dbg_actor.py 实锤 ρ 维只对 obs_t 敏感（t=0.1 →
        #   a_ρ≈+1.1；t=0.9 → a_ρ≈−1.18），同一 obs 换 g_s 只动 ±0.05。
        #   同一条时间表在 100 步 rollout 里把 ρ 一路压到 0.247、κ 压到
        #   0.47、uok 归零 ⇒ 不是 g_s 反馈导致的正反馈，而是缺反馈导致的
        #   “开环脚本化”。这三项是物理量而非 t 的函数，给出后 actor 才有
        #   条件把 ρ/κ 学成状态反馈律。
        self._prev_fid = float(np.mean(info.fidelity))
        self._prev_ok = float(info.ok_rate)
        # 私有流交付比（= 饱和率 sat，≥1 视为搬完），与评价口径同源
        self._prev_deliv = float(info.mean_sat)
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
    # 共享基座 / 私有增量 的拆分（docs/文献考证-语义分流耦合.md §2.1、§2.2）
    #
    #   语义消息 = 共享语义基座 S（G 个单元，全体用户轮流共有：同一幅地图、
    #   同一段交通事件上下文……）+ 用户专属增量 I_k（N−G 个单元：本车航向、
    #   局部障碍物细节……）。
    #     · 公共流：一次广播 S（组播码字），G 个单元只算一次组播开销，
    #       但每个用户都白白得到 G 个单位的语义量 ⇒ 这是 RSMA 的结构收益。
    #     · 私有流：k 只传自己的 N−G 个增量，包长随之缩短 ⇒ 私有流更易传完；
    #       代价是 S 必须靠公共流，公共流弱（p_c 小 / 最弱用户差）时全体
    #       用户的还原质量一起掉（条件解码，见 semantic.conditional_fidelity）。
    #   两流**并行发射**（功率域叠加），各自被 N−G / G 截断。
    # ------------------------------------------------------------------
    def _partition(self) -> Tuple[float, float]:
        g = self.sem.shared_units(self.num_units, self.shared_ratio)
        g = float(np.clip(g, 0.0, self.num_units))
        return g, float(max(self.num_units - g, 0.0))

    # ------------------------------------------------------------------
    # 动作解析 / 校验
    # ------------------------------------------------------------------
    # ★ 动作空间设计（中期重构，动作维 1+4K）：
    #   语义分流里"公共流要承载多少共享语义"本身就是决策变量：共享单元
    #   越多，公共流越省私有流带宽，但组播由最弱成员决定 → 共享部分传
    #   不动就成了所有人的知识空洞（见文档 §2.4）。故每个用户给一个策略
    #   输出的共享候选 g̃_k，取 g_s = min_k g̃_k —— 与 1-layer RSMA 把
    #   公共码字速率取 min_k C_{c,k}（Yang 2023 式 (5)）同一逻辑：
    #   公共部分必须**所有接收者都能解出来**，否则该用户还原不了。
    ACT_LAYOUT = "rho|kappa(K)|beta(K)|w(K)|share(1)"

    # κ 维的"逐用户"输出改成"公共均值 + 逐用户偏差"：当 K 较大时，纯 K 维
    # 各自独立输出会退化成 one-hot（softmax 类饱和），实测 κ 卡在 ±out_scale
    # 两端、每个用户取值分化到极值，奖励反而比均分更差。拆成
    #   a_kappa = mean + dev_k,  dev_k 减均值 ⇒ 各自有界、整体可控
    KAPPA_DEV_SCALE = 0.5

    def decode_action(self, a_raw: np.ndarray) -> Dict[str, np.ndarray]:
        """把动作向量解包成物理参数。使用 sigmoid / softmax，天然有界。

        · rho     = rho_min + (rho_max−rho_min)·sigmoid(a[0])      ∈ [0.05,0.90]
        · κ_k     = κ_min   + (κ_max−κ_min)  ·sigmoid(a[1+k])      ∈ [0.25,1.0]
                    （见 KAPPA_DEV_SCALE：第 1 维是公共均值，其后 K 维是偏差）
        · β       = softmax(a[1+K : 1+2K])                         Σβ=1
        · w       = w_floor/K + (1−w_floor)·softmax(a[1+2K : 1+3K]) Σw=1，w_k≥w_floor/K
        · g̃       = g_s_min+(g_s_max−g_s_min)·sigmoid(a[g_index])  ∈ [g_s_min, g_s_max]
          g_index 见属性 g_index：last ⇒ 2+3K（独占末维），legacy ⇒ 1+3K（与 w 末位重叠）。
          共享语义基座比例 g_s 是**全小区一个**组播决策（公共流只广播一份），
          而不是逐用户 K 个候选各取 min —— 后者只要有一个用户输出偏低就把
          全体拉残（实测 g_s=min_k g̃_k 在 actor 学偏时塌到 0.02，而均分
          g=0.4 时 reward 高 4 倍）。K 个"候选"里取 min 也没有物理含义：
          基座是所有接收者共同解码的那一份内容。
          带宽下界的物理意义：任何用户至少分到均分份额的 w_floor 倍，
          防止"把带宽压到近乎 0、却因分母极小而抬高 S-SE"的退化解。
        """
        a = np.asarray(a_raw, dtype=float).reshape(-1)
        K = self.K
        rho = self.rho_min + (self.rho_max - self.rho_min) * _sigmoid(a[0])
        kap_mu = a[1]
        kap_dev = a[2:2 + K]
        kap_dev = kap_dev - float(np.mean(kap_dev))       # 中心化：均值维管整体、偏差维管分散
        kappa = self.kappa_min + (self.kappa_max - self.kappa_min) * _sigmoid(
            kap_mu + self.KAPPA_DEV_SCALE * kap_dev)
        beta = _softmax(a[2 + K:2 + 2 * K])
        w_raw = _softmax(a[2 + 2 * K:2 + 3 * K])
        w = self.w_floor / K + (1.0 - self.w_floor) * w_raw
        g_s = self.g_min + (self.g_max - self.g_min) * _sigmoid(a[self.g_index])
        return {"rho": float(rho), "kappa": kappa, "beta": beta, "w": w,
                "share": np.full(K, float(g_s)), "g_s": float(g_s)}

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

    def _private_rate(self, sinr_full: np.ndarray, b: np.ndarray) -> np.ndarray:
        """私有块谱效（bps/Hz）。

        legacy：直接把全带宽口径 σ 交给 bit_rate_bps_hz ⇒ b·log2(1+σ)，
                少除了一次带宽（历史口径，冻结用）。
        v2    ：先还原块内 SINR γ=σ/b 再乘 b ⇒ b·log2(1+γ)，与
                semantic.py:273 的契约一致。
        """
        if self.metrics_mode == "v2":
            return self.sem.bit_rate_bps_hz(self._to_band(sinr_full, b), b)
        return self.sem.bit_rate_bps_hz(sinr_full, b)

    def project_action(self, a_raw: np.ndarray) -> np.ndarray:
        """解析可行性投影（v2 专用；消融开关 train.projection=kappa）。

        依据 Zhao 2025 式(9)(13c)：语义速率
            c_k = (a_k + r_k^p) / κ_k ≥ c_min
          ⇔ κ_k ≤ (a_k + r_k^p) / c_min           （闭式上界）
        对 κ 段做**整体下移**（保持逐用户偏差），直到最紧的用户可行；
        若连 κ_min 都不可行，则取 κ_min（剩余违约交给对偶 λ）。
        不改变 ρ/β/w/g 的语义，也不替代任何约束判定（判定仍走 evaluate）。
        """
        if self.metrics_mode != "v2":
            return np.asarray(a_raw, dtype=float).copy()
        a = np.asarray(a_raw, dtype=float).copy()
        info = self.evaluate(a, method=self.METHOD_RSMA_SEM)
        rate_p = np.asarray(info.bit_rate, dtype=float)
        kappa = np.asarray(info.kappa, dtype=float)
        common_share = float(info.common_rate) / float(max(self.K, 1))
        k_hi = np.clip((rate_p + common_share) / max(self.min_rate, 1e-9),
                       self.kappa_min, self.kappa_max)
        span = max(self.kappa_max - self.kappa_min, 1e-9)
        # decode_action 的 κ 由 raw = mu + KAPPA_DEV_SCALE·dev 过 sigmoid 得到；
        # 逐用户把 raw 夹到 raw_hi，再重算 mu/dev，可保持逐用户可分（不是整体平移）。
        dev = np.asarray(a[2:2 + self.K], dtype=float)
        dev = dev - float(np.mean(dev))
        raw = np.asarray(a[1], dtype=float) + self.KAPPA_DEV_SCALE * dev
        t_hi = np.clip((k_hi - self.kappa_min) / span, 1e-4, 1 - 1e-4)
        raw_hi = np.log(t_hi / (1.0 - t_hi))
        raw_new = np.minimum(raw, raw_hi)
        a[1] = float(np.clip(np.mean(raw_new), -3.0, 3.0))
        a[2:2 + self.K] = np.clip(
            (raw_new - a[1]) / self.KAPPA_DEV_SCALE, -3.0, 3.0)
        return a

    # ------------------------------------------------------------------
    # 私有工具：语义层耦合（用户级合成保真度）
    #   ρ_k = ρ_p · [ g_s·Λ_k + (1−g_s) ]
    #     ρ_p = f(γ_p,k)·κ_k^γ          —— 私有流独立解码（只跟自身 SNR 有关）
    #     Λ_k = [ω + (1−ω)·ρ_c]·ρ_kb    —— 被共享基座覆盖的那部分吃条件解码折扣
    #     g_s = G/N                     —— 基座覆盖率：只有它需要基座才能解码
    #   没有公共流 / 公共流不搬东西（G=0）时 ρ_c≈0、ρ_kb=1，Λ→ω：
    #   被覆盖部分只剩语义底子 ω，其余部分照常独立解码。
    # ------------------------------------------------------------------
    def _synth_fid(self, fid_private: np.ndarray, fid_common: np.ndarray) -> np.ndarray:
        fid_private = np.asarray(fid_private, dtype=float)
        rc = np.clip(np.asarray(fid_common, dtype=float) * np.ones_like(fid_private), 0.0, 1.0)
        om = float(np.clip(self.sem.p.base_floor, 0.0, 1.0))
        _, n_p = self._partition()
        g_cover = float(np.clip(1.0 - n_p / max(self.num_units, 1e-9), 0.0, 1.0))
        lam = om + (1.0 - om) * rc                     # ρ_kb=1（无知识库约束）
        return np.clip(fid_private * (g_cover * lam + (1.0 - g_cover)), 0.0, 1.0)

    # ------------------------------------------------------------------
    # 私有工具：单用户"给定 σ_k 与带宽 b_k，能搬多少原始语义单元、保真度多少"
    #   这里把"带宽 → 速率 → 送达量 / 保真度"的链条集中成一函数，
    #   使 evaluate() 中的主链路与"公共流搬运"两条路径共用同一套语义模型。
    # ------------------------------------------------------------------
    def _block(self, kappa: np.ndarray, sigma: np.ndarray, b_k: np.ndarray,
               p_comp: np.ndarray, n_units: float | None = None,
               num_units: float | None = None):
        """给定用户子带 SINR σ_k（全带宽口径）与带宽份额 b_k，返回
        (送达的原始单元 owed, 保真度 fid, 解码成功概率 p_succ, 传输时延 t_tx, t_enc)。

        · 子带谱效  r_k   = b_k · log2(1 + σ_k/b_k)         （σ/b = 子带 SINR）
        · 送达单元  owed  = min(n_units, r_k·B·(T−T_enc) / (β_bit·κ))
        · 保真度    fid   = f(SNR_dB) · κ^γ，SNR 取子带 SINR
        · 成功率    p_suc = 有限块长高斯近似，块长 n = B·b_k·T_slot

        n_units 只决定"本时隙这条流最多能送达多少个"（截断上限），
        **不**参与"传完要多久"的计算：时间永远付在 rate 上——传不动
        就是传不动，不能因为上限设小了就凭空变快。时延与补发轮数
        统一在 evaluate() 里按 total_units（私有 N−G + 基座 G = N）折算：
          delay = t_enc + ceil(N/owed)·T_slot，
        这样"私有流只搬 N−G 个"缩短的是每用户要搬的量与包长，而不是
        假装链路变快了。
        """
        n_units = self.num_units if n_units is None else float(n_units)
        cap = min(n_units, self.num_units) if num_units is None else float(num_units)
        snr = self._to_band(sigma, b_k)                                # 子带 SINR = σ/b
        # r_k = b·log2(1+σ/b) = b·log2(1+snr)：b 只能乘一次。
        # ★ 历史坑（2026-12-18 查 psuc 恒 0.5 时揪出）：此处曾写成
        #   bit_rate_bps_hz(snr, b_k)，而该函数内部还要再乘一次 b（它接的是
        #   **全带宽口径**的 σ），于是 r_k 被多缩了 w_k 倍；再被
        #   transmission_delay_s 取倒数，时延虚高 1/w_k，owed 被压到 0。
        rate = self.sem.bit_rate_bps_hz(sigma, b_k)                     # 每用户谱效 (K,)
        # b_k 是**私有流拿到的那一块**的带宽份额。逐用户私有块：b_k = w_k，
        # 块长 = B·w_k·T；NOMA 分支整块共享：b_k ≡ 1，块长 = B·T。
        # 记录私有码字真实占用的块长，供 psuc 使用（见下）。
        blk_n_priv = self.sem.bw_hz * np.clip(np.asarray(b_k, dtype=float), 1e-6, 1.0) \
            * self.sem.slot_s
        t_enc = self.sem.encoding_delay_s(kappa)
        # 送达量：发送端只编"本流自己那几个单元"的包（私有 N−G / 公共 G），
        # 所以包长按 cap 算；但一个时隙能搬多少由链路速率决定，再被 cap
        # 截断。若按 n_units 算包长，cap<n_units 时包被"缩水"，速率也
        # 跟着虚高——那等于拆分基座本身免费提速，属于必须堵掉的漏洞。
        owed = self.sem.delivered_units(kappa, rate, t_enc, n_units=cap)
        # t_tx 按"本时隙实际搬运量 owed"的比特数折算：owed 是这一拍真正送到
        # 的语义单元，时长 = L(owed, κ)/(rate·B)。传不完的部分由 evaluate 里的
        # 补发轮数 rounds·T_slot 记账，两处不重复计时延。
        # ★ 历史坑（2026-12-18 OMA 消融时揪出）：旧式写成
        #   transmission_delay_s(n_units=cap) × clip(owed/cap)，
        #   而 L ∝ n ⇒ 该式恒等于 L(owed)/(rate·B) 只当 owed=cap；
        #   owed<cap 时系数 owed/cap 随 cap 缩小而放大，于是"私有包从 51 缩到
        #   38（分流后本该更快）时延反而从 2.75ms 涨到 7.31ms"。
        #   物理上 cap 只在"本拍最多送多少"的截断里出现（delivered_units 已处理），
        #   不该再进时延。
        t_tx = self.sem.transmission_delay_s(
            kappa, np.maximum(rate, 1e-9), n_units=owed)
        snr_db = 10.0 * np.log10(np.maximum(snr, 1e-12))
        fid = self.sem.effective_fidelity(snr_db, kappa)
        # 可靠性：URLLC 是"本时隙能不能把这一个包解对"，不是"够不够快"。
        #   ★ 不能拿 required_rate(L(κ)/(B·T)) 当码率输入：那是"一个时隙
        #     传完 cap 个单元所需的最小谱效"，传不动的用户必 γ<γ_req ⇒
        #     psuc≡0；更要命的是 cap=N−G≪N 时 γ_req 会掉到 −13.5 dB，
        #     连最弱用户都轻松超过 ⇒ 公共流参与的方案 psuc 恒 1，
        #     等于凭空送了一道可靠性加成（zz_diag_psuc.py 实测）。
        #   ★ 也不能拿"本拍送达的那个量"折算码率：送达量是按可用时长折算的
        #     (owed = R·(T−T_enc)/(βκ))，折回去必然得到 r_emit ≈ R，psuc 就
        #     成了恒 1 的代数恒等式（第一次改口径时踩的坑）。
        #   物理口径：一个时隙只发**一帧**，帧长 = 该流整包的比特数
        #     L(cap, κ) = cap·β·κ，块长 = 该码字真实占用的符号数（私有流
        #     B·w_k·T，NOMA/公共流 B·T）；送不完的欠账靠后续帧补发（时延与
        #     饱和率已经单独记账），所以这里只看"这一帧能不能解对"。
        bits_frame = float(cap) * float(self.sem.bits_per_unit) * np.clip(
            np.asarray(kappa, dtype=float), self.sem.p.kappa_min, self.sem.p.kappa_max)
        # 码率 R_emit = L / n，**分子分母用同一个块**：n = B·b_k·T（本码字
        # 真实占用的符号/Hz·s）。噪声只占该块的 b_k·N0，故其容量恰为
        # log2(1 + σ/b_k) = log2(1 + 子带 SINR)——与 snr 同一口径。
        # ★ 历史坑（第 3 轮才合上）：分母曾写成 B·(T−T_enc)（全带宽），
        #   而块长写 B·w_k·T ⇒ R_emit 被低估 1/w_k ≈ K 倍，K=8 时 psuc 恒 0.5。
        usable = np.maximum(self.sem.slot_s - t_enc, 1e-9)
        r_emit = bits_frame / np.maximum(blk_n_priv, 1e-9)             # bps/Hz（本块口径）
        if self._dbg_psuc is not None:
            self._dbg_psuc.update(r_emit=r_emit, blk=blk_n_priv, cap=cap, usable=usable)
        p_suc = self.sem.decode_success_prob(snr, np.maximum(r_emit, 1e-9),
                                            blk_len=blk_n_priv)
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
        # （曾在此试过"按 −SNR 分布把带宽倾斜给弱成员"的诊断钩子 dbg_tilt_weak：
        #   zz_diag_tilt.py 证实 r_c 逐位不变——公共码字铺满全带宽，组播速率由
        #   各用户自身的 γ0 决定，w 怎么分都改不了最弱成员。故已删除。）
        # --- 共享比例 g_s：策略决策变量（D2D 式"每用户提一个共享候选、取最弱）---
        #   本时隙生效的 g_s 决定公共流搬几个基座单元；fixed_share 只用于外生
        #   消融（g∈{0,0.25,0.5,0.75}），生产路径一律取策略输出。
        if self.fixed_share is None:
            self.shared_ratio = float(np.clip(par["g_s"], 0.0, 1.0))
        else:
            self.shared_ratio = float(np.clip(self.fixed_share, 0.0, 1.0))
        self._last_gs = self.shared_ratio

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
        # 消融：public_weight 置为固定值（覆盖策略输出的 ρ），None 表示交给策略
        if self.public_weight is not None and rsma_on:
            par["rho"] = float(self.public_weight)

        # --- 计算功耗与发射功率共享总功率（Zhao 2025：压缩耗电挤占发射功率） ---
        #   ★ 2026-12-18 修（"压缩太狠反而拿满发射功率"的退化解）：κ 越小，
        #     编码器要保留的信息越多、算力功耗越大 ⇒ 可发功率越小。旧版把
        #     压缩功耗**加**进总功耗后才截断（p_tx = p_max − p_comp，且
        #     power_violation = (p_comp + p_tx − p_max)/p_max ≡ 0），κ→0.25
        #     时空出的功率全给了私有流，智能体可以靠"一切压到最狠"白拿 SINR。
        #     现按**同一预算**核算：总功耗 p_comp + p_tx 恒等于 p_max（p_tx 已被
        #     截断成 p_max − p_comp），越预算只可能来自 p_comp 自身，此时
        #     p_tx 只剩 p_max (1−ε) 的余量，power_violation 如实记录。
        p_enc = self.sem.compute_power(kappa)
        p_comp = p_enc * w if self.comp_scale_by_bw else p_enc
        p_comp_total = float(np.sum(p_comp))
        p_tx_budget = max(self.p_max - p_comp_total, 0.0)
        p_tx_total = max(p_tx_budget, 1e-4)

        snr0 = self.channel.snr_linear(1.0)
        snr_db = 10.0 * np.log10(np.maximum(snr0, 1e-12))     # 单位功率 SNR（作图用）

        rho = float(par["rho"])
        # NOMA/OMA 没有公共流：ρ（及其带来的功率切分）对它们不生效。
        #   ★ 2026-12-18 修：旧版把策略给的 ρ 原样留在 par 里，NOMA 的
        #     `noma_power_from_beta(beta, …)` 与 OMA 的 `p_tx_total*beta` 都
        #     不认识 ρ，可约束④却拿 `rate_sem`（= 全量私有块谱效）去比阈值——
        #     于是"私有流吃满功率"的基线被判了一笔它没花的账。ρ 对没有
        #     公共流的方法必须是恒 0（口径与 `rsma_on=False` 的 RSMA 一致）。
        if not method.startswith("RSMA"):
            rho = 0.0
        fid_c = 0.0
        owed_c = 0.0
        fid_p = np.zeros(self.K)      # 非 RSMA 分支也会走 _dbg_fid（统一初始化）
        common_rate = 0.0
        rate_tx_lo = np.zeros(self.K)
        rate_tx_hi = np.zeros(self.K)
        r_c_tx_lo = 0.0
        r_c_tx_hi = 0.0
        _r_c_emit = 0.0
        gamma_min_db = 0.0
        G_s, N_p = self._partition()          # 共享基座 G 个 / 私有增量 N−G 个
        # 每拍清零分链保真度缓存，避免上一拍残留（v2 的 S-SE 记账用）
        self._sse_priv_fid = np.zeros(self.K)
        self._sse_com_fid = np.zeros(self.K)
        # 共享基座 G=0：整个"分流"结构不存在，私有流必须自己搬全部 N 个
        # （否则 G=0 会变成"每人只搬 N 个里的 0 个"这种荒谬的免费午餐）。
        if G_s <= 1e-9:
            N_p = float(self.num_units)
        if getattr(self, "no_split_fail", False):
            N_p = float(self.num_units)   # 诊断：不按基座收缩私有包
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
            if G_s <= 1e-9:
                rho = 0.0        # 没有基座却还切功率给公共流 = 白扔功率
            p_c = rho * p_tx_total
            p_p = (p_tx_total - p_c) * beta
            # 全带宽口径 SINR（第 4 参 w 为带宽份额，契约见 rsma.py）
            sinr_c, sinr_p = rsma_sinr(snr0, p_c, p_p, w,
                                       leakage=self.leakage,
                                       sic_imperfection_db=self.sic_db)
            # ① 私有流：只搬用户专属增量 I_k（N−G 个单元），用户 k 在自己的
            #    w_k·B 块上，SIC 擦掉公共流后解码
            owed_p, fid_p, psuc_p, t_tx_p, t_enc_p = self._block(
                kappa, sinr_p, b_p, p_comp, n_units=N_p, num_units=N_p)
            rate_priv = self._private_rate(sinr_p, b_p)   # v2: b·log2(1+σ/b)
            rate_sem = (rate_priv / np.clip(kappa, 1e-9, None)
                        if self.metrics_mode == "v2" else rate_priv)
            # ② 公共流（组播）：只搬共享基座 S（G 个单元）；κ_c 按最弱成员
            #    编码（min κ → 包最小、最稳传）；速率 R_c = min_k C_c,k
            #    （逐用户全带宽公共谱效，含自有块与外块两份贡献）。
            if rsma_on:
                kappa_c = float(self.sem.aggregate_kappa_c(kappa))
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
                beta = rate_priv
                self._dbg_delay_ok_c = True
                gamma_in = self._to_band(sinr_c, w)               # 自有块公共流 SINR
                gamma_out = p_c * snr0                            # 外块公共流 SINR
                # bit_rate_bps_hz 接全带宽口径 σ（内部乘 w），故自有块项直接
                # 传 sinr_c；若传 gamma_in 会再乘一次 w（2026-12-18 修正）。
                r_c_k = (self.sem.bit_rate_bps_hz(sinr_c, w)
                         + (1.0 - w) * np.log2(1.0 + np.maximum(gamma_out, 0.0)))
                r_c = float(np.min(r_c_k))                        # 组播由最慢接收者决定
                # 约束④口径「语义速率」。三种口径并列，v2 采用与 Zhao 2025
                # 式(9)(13c) 一致的**源速率**定义：
                #   c_k = (a_k + r_k^p) / κ_k ，a_k 为公共流分给 k 的速率
                #   ⇒ 约束 c_k ≥ c_min 等价于 κ_k ≤ (a_k+r_k^p)/c_min（闭式上界）
                # 这样 κ 既受保真度（目标）、编码时延（约束）牵制，又被语义速率
                # 约束向下压，才构成真正的三方权衡；中期口径只是把私有块谱效
                # 与逐用户自身公共容量相加，没有任何物理含义。
                a_k = r_c / float(max(self.K, 1))          # Σ_k a_k = r_c
                if self.metrics_mode == "v2":
                    rate_sem = (rate_priv + a_k) / np.clip(kappa, 1e-9, None)
                else:
                    rate_sem = rate_priv + r_c_k
                rate_tx_lo = rate_priv
                rate_tx_hi = rate_priv
                # 容量等效 SINR：γ_eff,k = 2^{C_c,k} − 1，把铺满全带宽的
                # 单个组播码字折成用户 k 上的等效 AWGN 信道，
                # 保真度与可靠性统一参考这一口径
                gamma_eff = np.power(2.0, r_c_k) - 1.0
                t_enc_c = float(self.sem.encoding_delay_s(kappa_c))
                owed_c = float(self.sem.delivered_units(kappa_c, r_c, t_enc_c,
                                                       n_units=G_s)) if rsma_on else 0.0
                # 公共流可靠性：同一帧口径 —— 一帧 = 整包 G 个单元的比特数
                # L(G,κ_c) = G·β·κ_c，块长 = 铺满全带宽的 B·T_slot。
                # 码率必须与块长同口径：R_c_emit = L(G,κ_c)/(B·T_slot)（见下）。
                # 补发轮数与饱和率在 evaluate 里单独记账，不在此处重复罚。
                _usable_c = max(self.sem.slot_s - t_enc_c, 1e-9)
                _k_bits_c = float(self.sem.bits_per_unit) * float(np.clip(
                    kappa_c, self.sem.p.kappa_min, self.sem.p.kappa_max))
                r_c_tx_lo = float(owed_c) * _k_bits_c / self.sem.bw_hz / _usable_c
                r_c_tx_hi = float(G_s) * _k_bits_c / self.sem.bw_hz / _usable_c
                # t_tx_c 同 _block 口径：按实际搬运量折算。组播速率由最慢
                # 接收者决定（r_c 可能很小），满包口径会把时延无端放大到
                # 违约；折算后公共流只付占满一个时隙的时间，剩余量并入
                # 补发轮数统一折算。
                t_tx_c = float(self.sem.transmission_delay_s(kappa_c, max(r_c, 1e-9), n_units=G_s)
                              * min(owed_c, G_s) / max(G_s, 1e-9))
                # 诊断钩子：公共流单独看 "补发后能否在 deadline 内到"（不含私有流）
                self._dbg_delay_ok_c = bool(t_enc_c + t_tx_c
                                            + max(np.ceil(G_s / max(owed_c, 1e-6)) - 1.0, 0.0)
                                            * self.slot_s <= self.deadline_s)
                # --- ③ 语义层耦合：条件解码保真度 ρ_k = ρ_p·[ω+(1−ω)ρ_c]·ρ_kb(r₀) ---
                #     · ρ_c：共享基座的组播保真度，γ_c = min_k γ_c,k（最弱成员
                #       解码公共流都吃力时，所有人的基座一起糊）；
                #     · ρ_kb(r₀)：公共流里给知识库更新留的速率
                #       r₀ = min(C_c, kb_rate_share·C_c) = kb_rate_share·r_c，
                #       还要与私有速率取 min（公共流挤不出这个速率就对齐不了）；
                #     · g_s=0（G=0）时没有基座可言：公共流不搬任何东西、
                #       也不扣保真度，全程退化为"每用户自搬 N 个"。
                fid_p_snr = None          # 仅 G>0 分支给"私有链保真度"赋值
                if G_s > 1e-9:
                    gamma_c_min = float(np.min(gamma_eff))
                    fid_c = float(self.sem.effective_fidelity(
                        10.0 * np.log10(max(gamma_c_min, 1e-12)), kappa_c))
                    # 公共流有限块长成功率（组播：最弱成员决定）——条件解码的前提。
                    #   公共码字铺满全带宽且功率域叠加，与私有流同时发射，故
                    #   块长 = B·T_slot；码率按同一块算 R_c_emit = L(G,κ_c)/(B·T_slot)。
                    #   （旧实现把长度 K 的 gamma_eff 丢给标量 float()，TypeError。）
                    _blk_c = self.sem.bw_hz * self.sem.slot_s
                    _r_c_emit = float(G_s) * _k_bits_c / _blk_c
                    psuc_c_min = float(np.min(self.sem.decode_success_prob(
                        gamma_eff, max(_r_c_emit, 1e-9), blk_len=_blk_c)))
                    # ρ_eff,k = ρ_c · p_suc,c ：能认出基座、且这包确实解对了
                    fid_c = fid_c * psuc_c_min
                    r0 = min(self.sem.p.kb_rate_share * max(r_c, 0.0),
                             float(np.min(rate_priv)))
                    kb_base = self.sem.kb_fidelity(r0)
                    # 修正 1：用户级保真度只合成一次。
                    # conditional_fidelity 是**用户级**合成式，fid_p 必须是
                    # "只跟自身 SNR 有关"的私有保真度 f(γ_p,k)·κ_k^γ；
                    # 若拿已经乘过 κ 的 fid_p 再合成，κ 就从保真度里消失了。
                    # 修正 2：未被公共流覆盖的单元占 1−g_s，它们靠私有流独立
                    # 解码、不需要基座；被覆盖的 G/N=g_s 个单元才吃条件解码
                    # 折扣。故 ρ_k = ρ_p·[g_s·Λ + (1−g_s)]，Λ=[ω+(1−ω)ρ_c]·ρ_kb。
                    gamma_p_db = 10.0 * np.log10(np.maximum(self._to_band(sinr_p, b_p), 1e-12))
                    # ★ v2（2026-12-19）：论文 §2.2.2 的 ρ_eff = ρ_snr·κ^γ 必须在
                    #   RSMA 支路也生效；历史口径只乘了 ρ_snr，κ 没有保真度代价。
                    fid_p_snr = (self.sem.effective_fidelity(gamma_p_db, kappa)
                                 if self.metrics_mode == "v2"
                                 else self.sem.fidelity(gamma_p_db))
                    lambda_c = float(np.clip(
                        self.sem.conditional_fidelity(np.array([1.0]), fid_c,
                                                      kb_base)[0], 0.0, 1.0))
                    g_cover = min(G_s / max(self.num_units, 1e-9), 1.0)
                    fid = np.clip(fid_p_snr * (g_cover * lambda_c + (1.0 - g_cover)), 0.0, 1.0)
                    # v2 的 S-SE 要按"每个单元由哪条链送达"分开记保真度：
                    #   私有流送的是**未被基座覆盖**的 (1−g) 部分，保真度就是 ρ_p；
                    #   公共流送的 g 部分走条件解码，保真度是 ρ_p·Λ。
                    # 这样 Σ(单元×保真度) 与用户级合成式 ρ_p(1−g+gΛ) 完全等价，
                    # 且不会把公共流的折扣重复算到私有单元头上。
                    self._sse_com_fid = np.clip(fid_p_snr * lambda_c, 0.0, 1.0)
                    self._sse_priv_fid = np.clip(fid_p_snr, 0.0, 1.0)
                else:
                    # G=0：没有基座可言，公共流不搬任何东西、也不扣保真度，
                    # 退化为"每人自搬 N 个、κ 与 SNR 共同决定保真度"。
                    fid_c = 0.0
                    kb_base = 1.0
                    owed_c = 0.0
                    fid = self.sem.effective_fidelity(
                        10.0 * np.log10(np.maximum(self._to_band(sinr_p, b_p), 1e-12)),
                        kappa)
                # 可靠性：私有、公共两包独立解码，成功概率级联相乘。
                # 公共码字铺满全带宽 → 块长 = B·T_slot，码率 L(G,κ_c)/(B·T_slot)。
                #   ★ 历史坑（2026-12-18 消融时揪出）：G=0 时上面走 else 分支，
                #     gamma_eff 从未赋值，这里却无条件调用 decode_success_prob
                #     （_r_c_emit 顶部初值 0.0 ⇒ 被 max(·,1e-9) 钳成"极低码率"）。
                #     结果 G=0 的 RSMA 被乘了一个源自**上一拍残留 sinr** 的
                #     psuc_c，uok 被压到 0，而 OMA 分支根本不走这里 ⇒ 同为
                #     "无公共流"，RSMA 的 uok=0.000、OMA 的 uok=0.042，且两者
                #     S-SE 完全相同，自相矛盾。G=0 时公共流不发射 ⇒ psuc_c≡1，
                #     时延也只看私有流（t_enc_c/t_tx_c 同样不该参与 max）。见 L744 起的 else。
                if G_s > 1e-9:
                    psuc_c = self.sem.decode_success_prob(
                        gamma_eff, max(_r_c_emit, 1e-9),
                        blk_len=self.sem.bw_hz * self.sem.slot_s)
                else:
                    psuc_c = np.ones_like(np.asarray(psuc_p, dtype=float))
                psuc = psuc_p * psuc_c
                # 时延：两流并行编码、并行发射（功率域叠加本就同时）→ 取 max
                t_enc = np.maximum(t_enc_p, t_enc_c)
                t_tx = np.maximum(t_tx_p, t_tx_c)
                owed = np.minimum(owed_p + owed_c, self.num_units)   # 仅合成口径，供 StepInfo 记录
                common_rate = r_c
                # 私有流承载 N−G 个增量、公共流承载 G 个基座：S-SE 的分子是
                # "实际运到的语义单元"，因此有效量 = Σ_k(私有有效量 + 基座有效量)。
                # 公共流只占一次时频（与私有流功率域叠加，不额外占频谱），
                # 却对 K 个用户各送达一份基座 ⇒ 分母仍为 Σ_k w_k·T，分子含 K 份，
                # 这正是 RSMA 在多用户广播上的结构增益；OLD 口径只把 G 算在
                # 那个用户头上，相当于"基座至少要满 N 个才有交付"，会把
                # 公共流的广播收益整个抹掉。
                # 注：user_ok 在方法分支之后才由时延/可靠性/速率算得，故这里只
                # 先记"物理有效量"，user_ok 的掩膜统一在 S-SE 处乘（见下）。
                #   ★ 注意 fid_p 是"私有流自己解出来"的保真度（不含基座覆盖），
                #     用户最终看到的是合成后的 fid（含公共流基座）。若在此乘
                #     fid_p，S-SE 区又用合成 fid，等于把保真度算了两遍。故这里
                #     只记"私有流本拍送达的原始单元数"，保真度统一在 S-SE 区乘。
                # ★ v2（2026-12-19）：S-SE 私有项乘该链自己的保真度 ρ_p（不是
                #   用户级合成值；合成值把基座折扣也摊到私有单元上，重复扣分）。
                #   legacy 只记原始单元数（论文 §2.5 声称乘了，历史实现没乘）。
                _fid_priv_chain = fid_p_snr if fid_p_snr is not None else fid
                eff_private = (owed_p * np.clip(_fid_priv_chain, 0.0, 1.0)
                               if self.metrics_mode == "v2" else owed_p.copy())
                eff_common = owed_c * np.clip(fid_c, 0.0, 1.0)
            else:
                # 公共流关闭：全部账目退化为私有流（≡ OMA 口径）
                owed, fid, psuc = owed_p, fid_p, psuc_p
                t_enc, t_tx = t_enc_p, t_tx_p
                common_rate = 0.0
                eff_private = (owed * np.clip(fid, 0.0, 1.0)
                               if self.metrics_mode == "v2" else owed.copy())
                eff_common = np.zeros_like(eff_private)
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
            # 与 RSMA g_s>0 时同口径：私有流只搬增量 N−G；NOMA 无公共流，
            # 共享基座 S 只能由各用户在自己的私有流里重复传一遍（这就是
            # "没有公共流承载共享语义"的代价），故这里仍搬满 N 个。
            # ★ 包长口径必须与 RSMA 分支一致：cap = N_p（G=0 时 N_p=N），
            #   否则 sat 分母写 N_p、分子却被 N 截断，g>0 时 NOMA 白拿分。
            owed, fid_p, psuc, t_tx, t_enc = self._block(
                kappa, sinr_p, np.ones_like(b_p), p_comp, n_units=N_p, num_units=N_p)
            # 私有流本拍送达量：NOMA 只有一条私有链路，owed 即 owed_p
            owed_p = owed
            fid = fid_p
            rate_priv = np.log2(1.0 + np.maximum(sinr_p, 1e-12))
            # v2：无公共流 ⇒ a_k=0，语义速率 c_k = r_k^p/κ_k（Zhao 式(9)）
            rate_sem = (rate_priv / np.clip(kappa, 1e-9, None)
                        if self.metrics_mode == "v2" else rate_priv)
            # 条件解码口径：NOMA 没有公共流 ⇒ 基座完全缺席，被基座覆盖的那
            # 部分单元只能靠 ω 底子还原，其余 (1−g_s) 部分仍靠私有流独立解码。
            # ρ_k = ρ_p·[g_s·ω + (1−g_s)]
            fid = self._synth_fid(fid, np.zeros_like(fid))
            eff_private = (owed * np.clip(fid, 0.0, 1.0)
                           if self.metrics_mode == "v2" else owed.copy())
            eff_common = np.zeros_like(eff_private)
        elif method == self.METHOD_OMA_SEM:
            p_p = p_tx_total * beta
            p_public = 0.0
            common_rate = 0.0
            sinr_p = oma_sinr(snr0, p_p)
            #   ★ 公平对照（2026-12-18 消融时修正）：OMA 没有公共流，但"共享
            #     基座占掉 G 个单元"这一**语义划分**必须与 RSMA 同构——否则
            #     OMA 私有流搬满 N 个、RSMA 私有流只搬 N−G 个，两边的"包长"
            #     不同，吞吐与饱和率根本不可比（旧版漏传 n_units，OMA 的
            #     S-SE 恒定在 54605.83 不随 g 变，正是这个漏参导致的）。
            #     OMA 的代价落在别处：它没有公共流去**送达**这 G 个基座单元，
            #     所以 G 个单元只能靠 ρ_k = ρ_p·[g_s·ω + (1−g_s)] 里的 ω 底子
            #     勉强还原（`_synth_fid` 传 fid_common=0 即为此），利用率天然更低。
            owed, fid_p, psuc, t_tx, t_enc = self._block(
                kappa, sinr_p, b_p, p_comp, n_units=N_p, num_units=N_p)
            owed_p = owed        # OMA 只有一条私有链路，owed 即 owed_p
            fid = fid_p
            rate_priv = self._private_rate(sinr_p, b_p)   # v2: b·log2(1+σ/b)
            rate_sem = (rate_priv / np.clip(kappa, 1e-9, None)
                        if self.metrics_mode == "v2" else rate_priv)
            # 同上：OMA 无公共流承载共享基座 ⇒ 全体用户 ρ_c=0
            fid = self._synth_fid(fid, np.zeros_like(fid))
            eff_private = (owed * np.clip(fid, 0.0, 1.0)
                           if self.metrics_mode == "v2" else owed.copy())
            eff_common = np.zeros_like(eff_private)
        else:
            raise ValueError(f"未知方法：{method}")

        # v2：非分流分支（G=0 / NOMA / OMA）的单元全由私有链送达，
        #     分链保真度就是用户级合成保真度；公共链恒为 0。
        if self.metrics_mode == "v2" and not np.any(self._sse_priv_fid):
            self._sse_priv_fid = np.clip(np.asarray(fid, dtype=float), 0.0, 1.0)
            self._sse_com_fid = np.zeros(self.K)

        # --- 分流转发记账：私有流与公共流是**两条并行链路**，各有包长与补发 ---
        #   · 私有流包长 N_p = N−G（`_block` 已按 cap=N_p 截断交付量），
        #     故其饱和率分母是 N_p 而不是 N。原先用 owed/N 判"搬完"，会让
        #     开公共流的用户集体不达标——错在分母，不是策略差。
        #   · 公共流包长 G（功率域叠加、不占额外频谱，与私有流同时发射）。
        #   · 欠账在后续时隙继续补发（私有流回自己专属块、公共流继续广播）：
        #       rounds = ceil((包长 − 本拍搬到)/本拍搬到)
        #   · 业务包要**两流都到齐**才算送达 ⇒ sat 取两流饱和率的较小者。
        #   · G=0（含 NOMA/OMA）时 N_p=N、无公共链路 ⇒ 严格退化为单流口径。
        #   ★ 私有流**包长**恒为 N_p（这正是 `_block` 里 cap=N_p 的意义：
        #     分流后发送端只编 N−G 个增量单元的包）。旧版写成
        #     `n_pk = N_p if split_on else N`，把"有没有公共流"与"私有包多长"
        #     混为一谈：OMA 在 g>0 时私有流只送 N_p=38 个单元，却被要求
        #     补足 N=51 个 ⇒ rounds=ceil(13/38)=1 ⇒ 时延白加 5 ms，uok 恒 0。
        #     分清两件事：包长看 N_p；"缺口由谁补"看 split_on。
        #       · split_on：基座 G 个单元由公共流并行送达（rounds_c 单独记）
        #       · 否则（OMA/NOMA）：那 G 个单元没有公共流搬运，靠 g_s·ω 的
        #         保真度底子还原，**不构成私有流的补发欠账**
        #         （欠账只针对私有流自己该搬的 N−G 个）。
        split_on = bool(rsma_on and G_s > 1e-9)
        n_pk = float(N_p)
        #   ★ 私有流补发记账口径（2026-12-18 修）：`owed` 在 RSMA 分支被合成成
        #     min(owed_p+owed_c, N)，用它当"私有流本拍送达量"会把公共流搬的
        #     基座单元算进私有饱和率（高 ρ·大 G 时私有流明明只送了几个增量，
        #     却被记成"私有流快搬完了"），奖励函数里的 violation 因此失真。
        #     私有饱和率只看 owed_p（`StepInfo.owed_private` 单列暴露）。
        owed_p = owed_p                       # 本拍私有流实际搬运量（各分支均已赋值）
        sat_p = np.clip(owed_p / max(n_pk, 1e-9), 0.0, 1.0)
        rounds_p = np.clip(np.ceil(np.maximum(n_pk - owed_p, 0.0) / np.maximum(owed_p, 1e-9)),
                           0.0, 20.0)
        delay_s = t_enc + t_tx + rounds_p * self.slot_s
        sat = sat_p
        if split_on:
            # 公共流：最弱成员决定的一拍交付量 owed_c（≤G），欠账继续广播
            sat_c = float(np.clip(min(owed_c, G_s) / max(G_s, 1e-9), 0.0, 1.0))
            rounds_c = float(np.clip(np.ceil(max(G_s - owed_c, 0.0) / max(owed_c, 1e-9)),
                                     0.0, 20.0))
            delay_s = np.maximum(delay_s, t_enc + t_tx + rounds_c * self.slot_s)
            sat = np.minimum(sat_p, sat_c)
        delay_ok = delay_s <= self.deadline_s
        rel_ok = psuc >= self.stop_prob
        # 约束④：语义频谱效率（私有块 + RSMA 公共流加成）≥ min_rate。
        # rate_sem 口径见各方法分支（NOMA 为全带宽 log2(1+γ_k)）。
        rate_ok = rate_sem >= self.min_rate - 1e-9
        user_ok = (sat >= 1.0 - 1e-6) & delay_ok & rel_ok & rate_ok
        violation = float(np.mean(np.maximum(1.0 - sat, 0.0)))

        # --- S-SE（语义频谱效率）：分子 = 实际送达的**有效**语义量，分母 = 占用时频 ---
        #   ★ 第 7 条会计错误（2026-12-18 修）：旧写法把两份流按"单元个数"相加
        #     (`prv_units + com_units`，即 owed_p + min(owed_c,G))，完全没乘
        #     保真度 —— 于是 "fid=0.15 的即时解码" 和 "fid=0.9 的知识库辅助解码"
        #     记成一样多，"语义"就只剩带宽功放了。现改为
        #         S-SE = [ Σ_k owed_p,k·ρ_k  +  Σ_k owed_c,k·ρ_c ] / (T)
        #     私有项用**用户级合成保真度 ρ_k**（已含 κ、条件解码与基座覆盖），
        #     公共项用**公共码字自身**的保真度 ρ_c。两流各有各的保真度，物理上
        #     本来就该分开记（公共码字在弱成员那里解得更糊）。
        #   · ★ eff_private 本身就是 owed_p·ρ_k（各分支里已乘过 fid），这里
        #     只能截断、**不能再乘一次 fid**，否则保真度被平方。
        #   · ★ 不再乘 user_ok：主指标应连续反映"搬了多远、解得多准"，
        #     硬掩膜会让误差非零的平板区整段归零、惩罚不到"差一点"。达标
        #     信息单独由 uok 报告（runner 用 user_ok 统计），不混进 S-SE。
        #   · 分流不额外占时频：私有流只搬 N−G 个、公共流搬 G 个，二者功率域
        #     叠加、同一时隙并行发射，故分母恒为 1 份 T。
        #   · 每用户需求 U_k = N（私有增量 + 共享基座），有效量按 N 截断防重复计数。
        total_need = self.num_units
        prv_units = np.minimum(eff_private, total_need)          # = owed_p·ρ_k
        prv_raw = np.minimum(owed_p, total_need)                 # 私有流本拍送达的增量单元数
        com_units = np.zeros_like(prv_units)                     # 每用户实际吃到的公共量
        com_eff = np.zeros_like(prv_units)                       # = com_units·ρ_c
        if split_on:
            # 基座是"真正的公共码字运输量"：最弱成员决定本拍最多搬 owed_c 个，
            # 且每用户只要补到 N 为止（防重复计数）。
            com_units = np.clip(total_need - prv_raw, 0.0, max(float(owed_c), 0.0))
            if self.metrics_mode == "v2" and np.size(self._sse_com_fid) == com_units.size:
                # v2：公共单元按"私有链保真度 × 条件解码折扣"记（见 RSMA 分支）
                com_eff = com_units * np.clip(self._sse_com_fid, 0.0, 1.0)
            else:
                com_eff = com_units * float(np.clip(fid_c, 0.0, 1.0))
        # 诊断钩子（仅 scripts/zz_diag_*.py 读取，不参与决策）
        self._dbg_prv, self._dbg_com = prv_raw, com_units
        self._dbg_ok = user_ok.astype(float)
        self._dbg_R_c = float(split_on)
        if not hasattr(self, "_dbg_owed_c"):
            self._dbg_owed_c = 0.0
        self._dbg_owed_c = float(owed_c) if split_on else 0.0
        self._dbg_fid, self._dbg_fid_c = fid.copy(), float(fid_c)
        ba_private = float(np.sum(prv_units))                    # 私有流有效单元（已含 ρ_k）
        ba_common = float(np.sum(com_eff))
        #   用户级 S-SE 仅作图（StepInfo.s_se 字段保留 MBA 兼容，非论文口径）。
        #   ★ 分母是 w_k·T：Σ_k 1/(w_k·T) ≠ 1/T，倾斜 w 会让它虚高，
        #     故跨方法/跨策略比较一律用 s_se_net（分母恒 1 份 T）。
        s_se = (prv_raw * np.clip(fid, 0.0, 1.0) + com_eff) * user_ok.astype(float) \
            / (b_p * self.slot_s)
        slot_t = self.slot_s
        res_private = float(np.sum(b_p)) * slot_t                      # Σw_k·T = T（恒为 1 份）
        # 公共流是**功率域叠加**：p_c 铺满全带宽但不额外占频谱（rsma.py 契约），
        # 它落进的是各个私有块 w_k 里、已经在 res_private 记过账。
        # 故分母恒为 1 份 T —— 若再记一份"全带宽"，RSMA 就会被罚双倍时频，
        # 与 NOMA/OMA 不同口径，对比不成立。功率代价由 ρ 在 SINR 里体现。
        s_se_net = float(ba_private + ba_common) / max(res_private, 1e-12)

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
        sse_norm = float(s_se_net) / max(sse_cap, 1e-9)   # 仅保留供诊断，不参与奖励
        # ------------------------------------------------------------------
        # 奖励（2026-12-18 复盘后重写，答辩要能讲清楚"为什么这么设计"）：
        #   旧式 0.55·min(sse_norm,1) + 0.35·uok − 0.10·viol 有两个结构性毛病：
        #     ① sse_norm 的归一基准不对（sse_cap 是"单元数/s"、s_se_net 是
        #        "有效单元数/T"，两者量纲差了一整个 N），实测恒 >1 被截到 1，
        #        ⇒ 该项常年拿满 0.55，梯度全部来自 uok，奖励退化成一维；
        #     ② 三项权重不归一，violation 只值 0.10，与 uok 每格 0.35/8≈0.044
        #        相比不足以约束"为了吞吐不送达"。
        #   现改成三个都落在 [0,1] 的相对量、权重之和为 1：
        #     sse_rel = s_se_net / reward.sse_ref  （截到 1.5，保留超标的正梯度）
        #     ok      = mean(user_ok)
        #     load    = 1 − violation（平均送达率）
        #   sse_ref 的标定见 docs/实验记录 §6.6（取自 Even 网格上包络量级，
        #   不是"最优解"），换工况时按 K 线性缩放，见 cfg 里的 sse_ref_per_user。
        # ------------------------------------------------------------------
        rcfg = self.cfg.get("reward", {}) or {}
        sse_ref = float(self.sse_ref_per_user) * float(self.K)
        w_sse = float(rcfg.get("w_sse", 0.40))
        w_ok = float(rcfg.get("w_ok", 0.40))
        w_load = float(rcfg.get("w_load", 0.20))
        sse_rel = min(float(s_se_net) / max(sse_ref, 1e-9), 1.5)
        reward = (w_sse * sse_rel
                  + w_ok * float(np.mean(user_ok))
                  + w_load * (1.0 - violation)
                  - self.penalty_power * power_violation)
        # 达标用户人均 S-SE：不同 K 下 S-SE 总量随用户数线性增长，
        # 横向比方法时要看"每个用户平均搬了多少"，故单列一项。
        s_se_ok = float(np.sum(s_se * user_ok)) / max(float(np.sum(user_ok)), 1.0)

        return StepInfo(
            snr_db=snr_db,
            sinr_db=10.0 * np.log10(np.maximum(sinr_p, 1e-12)),
            kappa=kappa,
            rho=rho,
            g_s=float(self.shared_ratio),
            p_private=p_p,
            p_public=p_public,
            comp_power=p_comp,
            tx_power_total=float(p_tx_total),
            bandwidth=w,
            common_rate=common_rate,
            bit_rate=rate_priv,   # 逐方法正确链路谱效（RSMA/OMA=私有块, NOMA=全带宽）
            rate_sem=rate_sem,   # 约束④口径谱效（user_ok 第四条硬约束用）
            owed_units=owed,
            owed_private=owed_p,
            fidelity=fid,
            fidelity_private=np.asarray(self._sse_priv_fid, dtype=float),
            fidelity_common_user=np.asarray(self._sse_com_fid, dtype=float),
            fidelity_common=float(fid_c),
            owed_common=float(owed_c),
            semantic_rate=(prv_raw * np.clip(fid, 0.0, 1.0) + com_eff) * user_ok
            * self.channel.bw_hz / self.slot_s,
            s_se=s_se,
            s_se_net=s_se_net,
            s_se_ok=s_se_ok,
            ok_rate=float(np.mean(user_ok)),
            mean_sat=1.0 - violation,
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
        #    ★ 2026-12-18：**t/episode_len 不再进观测**。dbg_actor.py 实锤
        #      它原本是 ρ 的**唯一**决定量（actor 把 ρ 学成了“进度条函数”，
        #      与信道、与自己的动作都无关，见 docs/实验记录 §7）。删掉后
        #      actor 只能靠信噪比与上一拍后果做决策；episode 长度对
        #      “每拍独立达标”的目标本来也不该有信息。
        global_feat = np.array([
            self.prev_satisfaction,
            float(np.clip(mean_snr_db / 40.0, -1.5, 1.5)),
            # 上一时隙生效的共享比例 g_s（0 = 不分流 / 全靠私有流）
            float(np.clip(self._last_gs, 0.0, 1.0)),
            # 上一拍的动作后果（闭环反馈，见 step()）
            float(np.clip(self._prev_fid, 0.0, 1.0)),
            float(np.clip(self._prev_ok, 0.0, 1.0)),
            float(np.clip(self._prev_deliv, 0.0, 1.0)),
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
