# results/zhao_orig_setting —— Zhao 原文 §IV 设置（K=4, M=8, Pmax=30 dBm）下的复现

> 正式分析见 `docs/结果-Zhao-第八批-Zhao原设置复现.md`；自动表见 `summary.md` / `summary.json`。
> 生成：2026-12-18，`scripts/zhao_orig_repro.py --workers 10`（主任务 74 s，全 104 s）。
> 设置：K=4、M=8、Pmax=30 dBm=1 W、B=10 MHz、PL=128.1+37.6·log10(d_km)、shadow σ=4 dB、
> d~U(50,500) m（本文设定）、N0=−174 dBm/Hz + NF=7 dB、静态 block fading（忽略 speed）。
> 协议：seeds 2000–2003 × 4 episode × 30 step = 480 step/策略/点；repair_cmin=True。
> 5 条线：PSCom-RSMA+（含 pc=0 边界，pc∈{0,.05,.1,.2,.3,.4,.5}）、PSCom-RSMA(0.2)、
> PSCom-SDMA、PSCom-NOMA、Non-semantic-RSMA。**DDPG-24k 省略**：全部 21 个 ckpt 是 K=8
> （obs_dim=27 / act_dim=17 或 25），K=4 需 15/9，不能 zero-shot（`ddpg_probe.json`）。

## 关键数字（×10⁷ bps）

默认点（p0=.005、Pmax=1 W、B=10 MHz、noise×1）：

| 策略 | Σc | c_min_ok | reward |
|---|---:|---:|---:|
| PSCom-RSMA+ | 35.9705 ± 0.4035 | 1.0000 | +2.4344 |
| PSCom-RSMA(0.2) | 30.9885 ± 0.2466 | 1.0000 | +1.9596 |
| PSCom-SDMA | 25.8073 ± 0.1231 | 1.0000 | +1.4653 |
| PSCom-NOMA | 25.0253 ± 0.9785 | 1.0000 | +1.3789 |
| Non-semantic-RSMA | 9.8480 ± 0.0941 | 1.0000 | −0.0596 |

- 默认排序：**RSMA+ > RSMA(0.2) > SDMA > NOMA > NonSem**；RSMA+−SDMA = +1.016e8（p<.0001），
  RSMA+−NOMA = +1.095e8（p=.0001），NOMA−SDMA = −0.782e7（p=.178，ns）。
- 全 21 点：RSMA+ 在 20 个可行点中 19 个最高（例外：40 dBm 时 NOMA 38.94 > RSMA+ 37.20，
  主 RSMA+ 的 pc 网格上限 0.5 被顶住；10 dBm 时 PSCom 计算功率不可行、仅 NonSem 可行）。
- NOMA>SDMA 只在 6/21：p0=.001/.002、B=5、noise×0.5、Pmax=3.16/10 W；完整
  RSMA+ > NOMA > SDMA 只在 5/21（去掉 Pmax=10 W）。默认 B=10 不复现 NOMA 第二。
- γ0：64 个用户中位 31.74 dB；每 episode 最弱 γ0 中位 23.25 dB（min 14.25 dB）；
  对比上一批 V2X 最弱中位 −7.1 dB → 本设置高 ~30 dB，c_min 全程松。
- **p_c 最优 ≈0.9–0.95**（默认点 16 episode `solve_coord` 规划：0.95 8/16、0.9 4/16、
  0.99 3/16、0.8 1/16）。主 RSMA+ 有 19/20 可行点 480/480 拍选 pc=0.5（网格上限）；
  pc=0 只在 Pmax=15 dBm 被选 60/480 拍，默认点 0/480。宽 pc 诊断（pc≤.95、pin env 映射）
  得 4.3812e8，比主 RSMA+ +21.8%；选 pc 0.85:60 / 0.90:90 / 0.95:330。
- NOMA 默认略低于 SDMA 主要是编码损失：NOMA 自动选非均匀 ρ（3 用户 .7 + 1 用户 .25），
  但 a 的 logit ±3 clip 把残余平摊 → solver 规划 3.096e8 → 实际 2.503e8（保留 80.8%）；
  SDMA/RSMA+ 保留 87.55%（=0.25/0.28557 的 ρ 端点 clip）。
  **NOMA 统一 ρ=0.25 诊断 = 2.7077e8 > SDMA 2.5807e8** → 修好 NOMA 编码/固定 ρ 即恢复
  RSMA+ > NOMA > SDMA。
- Pmax=10 dBm（0.01 W）时：p0=.005 下 PSCom 最小 p_comp≥0.022 W（RSMA+ 回退 Even）/
  0.0577 W（SDMA/NOMA）> Pmax，4 条 PSCom 线 c_min_ok=0；NonSem 是唯一可行线（5.24e7）。
  15 dBm 时 p_comp 已占 88% Pmax。

## 文件

- 主表：`sweep_{p0,pmax,bandwidth,noise}.csv`；明细 `sweep_*_per_seed.csv`、`sweep_*_summary.csv`。
- 汇总：`summary.md`、`summary.json`、`manifest.json`、`run_log.txt`、`default_consistency.json`。
- 诊断：`boundary_pc_choice.csv`、`gamma0_per_episode.csv`、`gamma0_summary.json`、
  `pc_profile_default.csv`、`pc_profile_default_summary.json`、`wide_pc_diag*.csv/json`、
  `noma_uniform_rho_diag.csv`、`paired_tests.csv`、`ddpg_probe.json`。
- 代码：`code/src/zhao_channel.py`、`code/scripts/zhao_orig_repro.py`。
- 文档：`docs/结果-Zhao-第八批-Zhao原设置复现.md`。

未 commit。未改 `zhao.py` / `zhao_env.py` / `zhao_bench.py` / `zhao_baselines.py` / `zhao_rsmaplus.py`；
runner 仅在 env 实例上替换 `env.channel`、置 `env.p.M=8`、默认 `Pmax=1 W/B=10 MHz`。
