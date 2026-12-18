# -*- coding: utf-8 -*-
"""zhao_channel.py —— Zhao 2025 (TCOM) §IV 原仿真设置信道（K=4/M=8/Pmax=30 dBm）。

对应原文 §IV（`Zhao2025_CR_RSMA.txt` L1150–1169）：
    · K=4 用户、BS 配备 M=8 天线（L1152–1153）；
    · 路损 128.1 + 37.6·lg d，d 单位 km（L1154–1156）；
    · 阴影衰落标准差 4 dB（L1155–1156）；
    · 默认带宽 10 MHz、最大功率 30 dBm = 1 W（L1156–1158）。

原文**未给**的数值（本文件显式取定，写进第八批结果文档）：
    · 用户距离：d ~ U(50, 500) m（径向距离；角度 U(0,2π) 均匀撒点）——本文设定；
    · 噪声：沿用 cfg 的 N0=−174 dBm/Hz、NF=7 dB（与 V2XChannel 一致）：
          n0_w_per_hz = 10^((N0_dBmHz + NF − 30)/10) W/Hz；
      B=10 MHz 时噪声功率 N0·B ≈ 1.995e-13 W（−127 dBW）。
    · 小尺度瑞利：按 E|h|²=1 平均，MRT 相干阵增益 M=8 已并入接收增益，即
          γ0_k = P · M / (PL_k · N0 · B)       （P=1 W、独占全带宽时的线性 SNR）
      与现有 V2XChannel 的口径一致（不逐 episode 抽指数衰落；否则 γ0 不等于上式）。
    · 移动性：Zhao 原文未提；本实现为**静态 block fading**，episode 内 γ0 不变。
      `reset(K, speed_kmh)` 忽略 speed；`step(dt_s)` 只推进 time，不改 pos/shadow。
    · 干扰：`ZhaoParams.rsma_rates` 中 M 用于 1/M 干扰期望修正；使用本信道时
      必须同时把 `env.p.M` 设为 8（runner 的 `make_zhao_env` 已做），否则
      γ0 的阵增益是 8 而干扰归一仍是 4，口径不一致。

接口与 `channel.V2XChannel` 对齐：reset / step / pathloss_db / snr_linear / snr_db /
state_features / snapshot / restore；属性 bw_hz、n0_w_per_hz、noise_w、n_ant 等，
zhao_sweep 的带宽/噪声扫描只改 `env.channel.bw_hz` 或 `env.channel.n0_w_per_hz`
（reset 不重建 channel），`snr_linear` 每次实时读取它们，故扫描生效。
"""
from __future__ import annotations

from typing import Dict

import numpy as np

# ---- Zhao §IV (L1152–1158) 的原文数值 ----
ZHAO_K = 4
ZHAO_M = 8
ZHAO_B_HZ = 10.0e6
ZHAO_PMAX_W = 1.0                     # 30 dBm
ZHAO_PL_CONST_DB = 128.1              # 128.1 + 37.6·lg d_km
ZHAO_PL_SLOPE_DB = 37.6
ZHAO_SHADOW_STD_DB = 4.0
# ---- 原文未给、本文设定 ----
ZHAO_D_MIN_M = 50.0
ZHAO_D_MAX_M = 500.0
ZHAO_DEFAULT_SPEED_KMH = 0.0          # 静态（忽略 speed）


class ZhaoChannel:
    """Zhao 2025 §IV 原设置信道：128.1+37.6lg d_km + 阴影 4 dB + MRT 阵增益 M=8。"""

    def __init__(self, cfg: Dict, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.K: int = 0
        sc = cfg["scenario"]
        # 噪声：与现有环境一致（N0、NF 从 cfg 读）
        self.fc_ghz = float(sc.get("fc_ghz", 5.9))
        n0_dbm_hz = float(sc["noise_psd_dbm_hz"])
        noise_fig = float(sc["noise_figure_db"])
        self.n0_w_per_hz = 10.0 ** ((n0_dbm_hz + noise_fig - 30.0) / 10.0)
        # 带宽：Zhao 默认 10 MHz（bandwidth 扫描会直接改 self.bw_hz）
        self.bw_hz = float(ZHAO_B_HZ)
        self.noise_w = self.n0_w_per_hz * self.bw_hz

        # 天线/MRT 增益与路损模型（Zhao 原文）
        self.n_ant = int(ZHAO_M)
        self.pl_const_db = float(ZHAO_PL_CONST_DB)
        self.pl_slope_db = float(ZHAO_PL_SLOPE_DB)
        self.alpha = self.pl_slope_db / 10.0      # 仅接口兼容（=3.76）
        self.pl_ref_db = float(ZHAO_PL_CONST_DB)
        self.pl_ref_m = 1000.0                    # 1 km 处 = 128.1 dB
        self.shadow_std = float(ZHAO_SHADOW_STD_DB)
        self.d_min_m = float(ZHAO_D_MIN_M)
        self.d_max_m = float(ZHAO_D_MAX_M)

        # 接口兼容属性
        self.area = float(sc.get("area_size", 1000.0))
        self.corr_dist = float("inf")             # 静态：无阴影去相关
        self.target_speed = 0.0
        self.pos: np.ndarray | None = None
        self.vel: np.ndarray | None = None
        self.shadow_db: np.ndarray | None = None
        self.time = 0

    # ------------------------------------------------------------------
    # 初始化 / 重置
    # ------------------------------------------------------------------
    def reset(self, num_users: int, speed_kmh: float | None = None,
              override: Dict | None = None) -> None:
        """按 Zhao 原设置撒点：d~U(50,500) m，角度 U(0,2π)，阴影 N(0,4 dB)。

        `speed_kmh` 被忽略（原文未提移动性；本实现为静态 block fading）。
        `override` 与 V2XChannel 同接口，仅支持 d_min_m/d_max_m/shadow_std_db。
        """
        self.K = int(num_users)
        d_lo, d_hi = self.d_min_m, self.d_max_m
        if override:
            d_lo = float(override.get("d_min_m", d_lo))
            d_hi = float(override.get("d_max_m", d_hi))
            if "shadow_std_db" in override:
                self.shadow_std = float(override["shadow_std_db"])
        r = self.rng.uniform(d_lo, d_hi, size=self.K)
        theta = self.rng.uniform(0.0, 2.0 * np.pi, size=self.K)
        self.pos = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
        self.vel = np.zeros((self.K, 2), dtype=float)      # 静态
        self.shadow_db = self.rng.normal(0.0, self.shadow_std, size=self.K)
        self.time = 0
        self.target_speed = 0.0

    # ------------------------------------------------------------------
    # 快照 / 恢复（接口兼容；静态信道下也保留 rng 状态）
    # ------------------------------------------------------------------
    def snapshot(self) -> Dict:
        return {
            "pos": None if self.pos is None else self.pos.copy(),
            "vel": None if self.vel is None else self.vel.copy(),
            "shadow_db": None if self.shadow_db is None else self.shadow_db.copy(),
            "time": self.time,
            "rng_state": self.rng.bit_generator.state,
        }

    def restore(self, snap: Dict) -> None:
        self.pos = None if snap["pos"] is None else snap["pos"].copy()
        self.vel = None if snap["vel"] is None else snap["vel"].copy()
        self.shadow_db = None if snap["shadow_db"] is None else snap["shadow_db"].copy()
        self.time = snap["time"]

    # ------------------------------------------------------------------
    # 时隙推进：静态 block fading，信道在 episode 内不变
    # ------------------------------------------------------------------
    def step(self, dt_s: float) -> None:
        if self.pos is None:
            raise AssertionError("reset() 之后才能 step()")
        # Zhao 原文未提移动性：不移动、不更新阴影、不做小尺度快衰。
        self.time += 1

    # ------------------------------------------------------------------
    # 信道增益
    # ------------------------------------------------------------------
    def pathloss_db(self) -> np.ndarray:
        """L(d) = 128.1 + 37.6·log10(d_km) dB（d 单位 km；d<1 m 时截到 1 m）。"""
        d_m = np.maximum(np.linalg.norm(self.pos, axis=1), 1.0)
        d_km = d_m / 1000.0
        return self.pl_const_db + self.pl_slope_db * np.log10(d_km)

    def snr_linear(self, tx_power_w: float | np.ndarray) -> np.ndarray:
        """γ0_k = P · M / (PL_k · N0 · B)：1 W/独占全带宽口径的线性 SNR。

        PL 含阴影（dB）；小尺度瑞利已按 E|h|²=1 平均；MRT 阵增益 M=8。
        实时读取 self.n0_w_per_hz / self.bw_hz，故噪声/带宽扫描生效。
        """
        pl_db = self.pathloss_db() + self.shadow_db
        pl_lin = 10.0 ** (pl_db / 10.0)
        noise_total = self.n0_w_per_hz * self.bw_hz
        p = np.asarray(tx_power_w, dtype=float)
        if p.ndim == 0:
            p = np.full(self.K, float(p))
        return p * float(self.n_ant) / (pl_lin * noise_total)

    def snr_db(self, tx_power_w: float | np.ndarray) -> np.ndarray:
        return 10.0 * np.log10(np.maximum(self.snr_linear(tx_power_w), 1e-12))

    # ------------------------------------------------------------------
    # 状态特征（接口兼容；zhao_env 不调用）
    # ------------------------------------------------------------------
    def state_features(self) -> np.ndarray:
        d = np.linalg.norm(self.pos, axis=1)
        c0 = np.log10(np.maximum(d, 1.0)) / np.log10(max(self.area, 10.0))
        c1 = self.shadow_db / max(self.shadow_std, 1e-6)
        vmax = max(float(self.cfg["scenario"].get("car_speed_max_kmh", 100.0)) / 3.6, 1e-6)
        c2 = np.linalg.norm(self.vel, axis=1) / vmax
        return np.stack([c0, c1, c2], axis=1)


__all__ = [
    "ZhaoChannel",
    "ZHAO_K", "ZHAO_M", "ZHAO_B_HZ", "ZHAO_PMAX_W",
    "ZHAO_PL_CONST_DB", "ZHAO_PL_SLOPE_DB", "ZHAO_SHADOW_STD_DB",
    "ZHAO_D_MIN_M", "ZHAO_D_MAX_M", "ZHAO_DEFAULT_SPEED_KMH",
]
