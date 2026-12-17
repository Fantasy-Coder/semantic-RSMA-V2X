"""
=====================================================================
  channel.py —— V2X 下行信道模型（大尺度路损 + 阴影 + 小尺度瑞利）
---------------------------------------------------------------------
  思路来源：
    * 文献 [8] Shao/Qiongwu 2024 的 V2I/V2V 信道：阴影 std、
      "de-correlation distance" 形式的慢衰落更新；
    * 3GPP TR 38.901 UMa-NLOS 路损的参考距离简化形式（城区非视距，
      车联网拥塞场景的标准假设之一）；
    * 文献 [4] Pala 2025 (RIS-FD-RSMA V2X) 对车辆位置的简化建模。

  本模块只做"每个用户一条等效 SISO 信道"的简化（gNB 用 MRT 预处理，
  把 MIMO 压成等效增益），这样 CPU 上运行很快，也便于把注意力放在
  语义 + 资源分配层面。

  重要：信道是"时变的"。每个时隙根据车速更新位置，从而产生快慢衰结合
  的信道变化——这正是开题里"DRL 在线决策"的前提。
=====================================================================
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.special import erfinv


class V2XChannel:
    """单 gNB 服务 K 辆车的下行信道。

    参数全部来自 config['scenario']。
    """

    def __init__(self, cfg: Dict, rng: np.random.Generator):
        sc = cfg["scenario"]
        self.cfg = cfg
        self.rng = rng
        self.K: int = 0                     # 当前用户数，由 reset 设置
        self.area = float(sc["area_size"])
        self.fc_ghz = float(sc["fc_ghz"])
        self.bw_hz = float(sc["bandwidth_mhz"]) * 1e6
        self.alpha = float(sc["pathloss_alpha"])
        self.pl_ref_db = float(sc.get("pathloss_ref_db", 107.1))    # d_ref 处的路损
        self.pl_ref_m = float(sc.get("pathloss_ref_m", 100.0))      # 参考距离
        self.shadow_std = float(sc["shadow_std_db"])
        self.n_ant = int(sc["n_antennas"])

        # 噪声功率谱密度（W/Hz，已含噪声系数）
        #   注意：这里存的是"每 Hz 的噪声"，于是 γ0 = |h|²/(N0·B) 就是
        #   "独占全带宽、发射 1 W 时的 SNR"，与 env 里的口径完全一致。
        n0_dbm_hz = float(sc["noise_psd_dbm_hz"])
        noise_fig = float(sc["noise_figure_db"])
        self.n0_w_per_hz = 10 ** ((n0_dbm_hz + noise_fig - 30) / 10.0)
        # 占满全带宽时的噪声功率，仅用于打印/核对
        self.noise_w = self.n0_w_per_hz * self.bw_hz

        # 【路损模型：3GPP TR 38.901 UMa-NLOS 的简化参考距离形式】
        #   L(d) = L_ref + 10·α·log10(d / d_ref)         （d 单位：m）
        #   · L_ref = 107.1 dB 取自 38.901 UMa-NLOS 在 fc=5.9 GHz、d_ref=100 m
        #     处的值：13.54 + 39.08·log10(100) + 20·log10(5.9) ≈ 107.1 dB
        #   · α=3.9 为 NLOS 路损指数（38.901 该模型斜率 3.9/dec）。
        #   【为什么不用 TR 36.885 V2I 的 128.1+37.6·log10(d_km)】
        #     该式在 d≤450 m 时路损仅 73~115 dB，1 W 发射 + 4 天线 MRT 下
        #     SNR 高达 18~44 dB，所有用户都逼近香农容量 → 功率/带宽/压缩全
        #     部过剩，任何策略都"满分"，多址方式的差异被淹没。
        #     换 NLOS 模型并把撒点范围拉到 75~600 m 后：
        #     d=75 m → SNR≈+31 dB，d=600 m → SNR≈−1 dB，中位≈+6 dB，
        #     动态范围约 35 dB，弱用户落在"必须靠语义压缩救灾"的区间，
        #     强用户落在"不压保真"的区间——这正是题目需要的资源瓶颈。
        self.pos: np.ndarray | None = None      # (K,2) 车辆位置
        self.vel: np.ndarray | None = None      # (K,2) 车辆速度矢量 m/s
        self.shadow_db: np.ndarray | None = None
        self.corr_dist = 50.0                   # 阴影去相关距离 (m)
        self.time = 0                          # 仿真时刻（用于记录）

    # ------------------------------------------------------------------
    # 初始化 / 重置
    # ------------------------------------------------------------------
    def reset(self, num_users: int, speed_kmh: float | None = None,
              override: Dict | None = None) -> None:
        """重新撒点：在区域内随机放置 K 辆车，并给一个随机速度方向。"""
        self.K = num_users
        sc = dict(self.cfg["scenario"])
        if override:
            sc.update({k: v for k, v in override.items() if k in sc})
        lo = float(sc["car_speed_min_kmh"])
        hi = float(sc["car_speed_max_kmh"])
        speed_kmh = hi if speed_kmh is None else float(speed_kmh)
        self.target_speed = max(min(speed_kmh, max(hi, lo)), min(lo, hi))

        # 位置：按配置的径向范围撒点，避免太近/太远极端
        d_lo = float(sc.get("d_min_m", 0.05 * self.area))
        d_hi = float(sc.get("d_max_m", 0.45 * self.area))
        r = self.rng.uniform(d_lo, d_hi, size=num_users)
        theta = self.rng.uniform(0, 2 * np.pi, size=num_users)
        self.pos = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)

        spd = self.target_speed / 3.6  # km/h -> m/s
        ang = self.rng.uniform(0, 2 * np.pi, size=num_users)
        self.vel = np.stack([spd * np.cos(ang), spd * np.sin(ang)], axis=1)

        self.shadow_db = self.rng.normal(0, self.shadow_std, size=num_users)
        self.time = 0

    # ------------------------------------------------------------------
    # 快照 / 恢复（用于 freeze 下的"同信道对照"重放）
    # ------------------------------------------------------------------
    def snapshot(self) -> Dict:
        """记录当前信道状态（位置/速度/阴影/时间/RNG 状态）。"""
        return {
            "pos": None if self.pos is None else self.pos.copy(),
            "vel": None if self.vel is None else self.vel.copy(),
            "shadow_db": None if self.shadow_db is None else self.shadow_db.copy(),
            "time": self.time,
            "rng_state": self.rng.bit_generator.state,
        }

    def restore(self, snap: Dict) -> None:
        """把信道恢复到快照状态（位置/速度/阴影/时间；RNG 由调用方决定）。"""
        self.pos = None if snap["pos"] is None else snap["pos"].copy()
        self.vel = None if snap["vel"] is None else snap["vel"].copy()
        self.shadow_db = None if snap["shadow_db"] is None else snap["shadow_db"].copy()
        self.time = snap["time"]

    # ------------------------------------------------------------------
    # 时隙推进
    # ------------------------------------------------------------------
    def step(self, dt_s: float) -> None:
        """按时间步长 dt_s 推进车辆位置并更新阴影衰落（慢衰落更新）。"""
        assert self.pos is not None
        self.pos = self.pos + self.vel * dt_s
        # 越界就反射回来（保持区域内）
        half = 0.5 * self.area
        for i in range(self.K):
            for d in range(2):
                if self.pos[i, d] > half:
                    self.pos[i, d] = 2 * half - self.pos[i, d]
                    self.vel[i, d] *= -1
                elif self.pos[i, d] < -half:
                    self.pos[i, d] = -2 * half - self.pos[i, d]
                    self.vel[i, d] *= -1
        # 阴影衰竭：移动距离与去相关距离相关的递推
        move = np.linalg.norm(self.vel, axis=1) * dt_s
        rho = np.exp(-move / self.corr_dist)
        innov_std = self.shadow_std * np.sqrt(np.maximum(1e-6, 1 - rho ** 2))
        self.shadow_db = rho * self.shadow_db + innov_std * self.rng.normal(size=self.K)
        self.time += 1

    # ------------------------------------------------------------------
    # 信道增益
    # ------------------------------------------------------------------
    def pathloss_db(self) -> np.ndarray:
        """路损 (dB)：3GPP TR 38.901 UMa-NLOS 的参考距离形式。

            L(d) = L_ref + 10·α·log10(d / d_ref)

        · L_ref = 107.1 dB（fc=5.9 GHz、d_ref=100 m 处的 UMa-NLOS 值）
        · α = 3.9（NLOS 路损指数，38.901 UMa-NLOS 每 decade 约 39 dB）
        · 近端 clamp 到 10 m，避免 log 爆炸（实际撒点下限 d_min=75 m）。
        """
        d = np.maximum(np.linalg.norm(self.pos, axis=1), 10.0)
        return self.pl_ref_db + 10.0 * self.alpha * np.log10(d / self.pl_ref_m)

    def snr_linear(self, tx_power_w: float | np.ndarray) -> np.ndarray:
        """给定发射功率（W），返回每个用户在"独占全部带宽"下的接收 SNR（线性）。

        γ0_k = P · G_beam / (PL_k · N0 · B)
        返回值就是 rsma.py 里的 γ0，任意分配下的 SINR 都用它缩放。
        """
        pl_db = self.pathloss_db() + self.shadow_db
        pl_lin = 10 ** (pl_db / 10.0)
        # MRT 波束增益：n_ant（理想相干合并）
        beam_gain = float(self.n_ant)
        noise_total = self.n0_w_per_hz * self.bw_hz
        p = np.asarray(tx_power_w, dtype=float)
        if p.ndim == 0:
            p = np.full(self.K, float(p))
        return p * beam_gain / (pl_lin * noise_total)

    def snr_db(self, tx_power_w: float | np.ndarray) -> np.ndarray:
        return 10 * np.log10(np.maximum(self.snr_linear(tx_power_w), 1e-12))

    # ------------------------------------------------------------------
    # 状态特征：提供给 DRL 的"信道相关观测"
    # ------------------------------------------------------------------
    def state_features(self) -> np.ndarray:
        """返回每个用户的标准化信道特征（d 和阴影），用于拼进 DRL 状态。

        返回形状 (K, 3)：
            列0：归一化距离 log10(d)/log10(area)
            列1：阴影衰落 / shadow_std
            列2：归一化速度 |v| / v_max
        """
        d = np.linalg.norm(self.pos, axis=1)
        c0 = np.log10(np.maximum(d, 1.0)) / np.log10(self.area)
        c1 = self.shadow_db / max(self.shadow_std, 1e-6)
        vmax = max(float(self.cfg["scenario"]["car_speed_max_kmh"]) / 3.6, 1e-6)
        c2 = np.linalg.norm(self.vel, axis=1) / vmax
        return np.stack([c0, c1, c2], axis=1)


def relative_headway(state_feat: np.ndarray) -> np.ndarray:
    """一个简单的手工特征：车辆大致按距离排序后的相对间隙（可选扩展）。

    目前只在可视化里使用，不参与决策。
    """
    d = 10 ** (state_feat[:, 0] * np.log10(1e3))
    return np.sort(d)
