# 第十一轮：24-seed 统计（v2 主表）+ 逐用户 ρ 精修（v3）

> 2026-12-20 02:45。接第十轮（修功率容差 + 200 轮 → v2 主表 1054.5 / 706.9 / 293.7，1.492×）。

## 一、扩种子：20 个新 seed（2004–2023）

- prep：`v2x_expand_seed_prep.py`（20 seed × 4 ep × 30 步 = 2400 状态；同 recipe，h/gamma0 可复现原 4 seed；
  重校准标量解同法重算）→ `results/zhao_expand_seeds/`（20 npz + `cache_expand_2004_2023.npz`）。
  - gamma0 均值 44.29 dB（原 4 seed 43.48）；标量解均值 RSMA+ 493.1 / SDMA 202.7 / NOMA-B 553.1 Mbps。
- joint ρ SCA：**候选集精简为 {scalar, u0.30, u0.35}**（`--uniforms 0.30,0.35`）。依据：v2 480 状态主表中
  被选候选 100% 落在 {scalar, u0.30, u0.35}（RSMA）/ {u0.30, scalar}（SDMA）/ {scalar}（NOMA），
  且在 480 状态上逐状态验证「只用这 3 个候选」与 9 候选结果**完全一致（0 个不一致）**。
  2400 状态 × 3 候选 × 3 方案；6 分片；29.4 min。→ `results/zhao_expand_joint_rho/`。
- 扩展种子结果：RSMA 1083.1±133.2（seed std 46.4） / SDMA 724.2±87.2（26.2） / NOMA 302.8±31.9（9.4）；
  ratio_of_means 1.4955；2399/2400 状态 >1（min 0.989）；RSMA converged 90.3%、SDMA 100%。

## 二、24-seed 统计（2880 状态；统计单元 = seed）

`v2x_stats_24seed.py` → `results/zhao_stats_24seed/{summary.json, seed_means.csv}`。

| 方案 | seed 级均值 | seed SD | 95% CI (t, df=23) |
|---|---:|---:|---|
| RSMA-SCA | 1078.3 | 44.5 | [1059.5, 1097.1] |
| SDMA-SCA | 721.3 | 25.2 | [710.7, 731.9] |
| NOMA-MRT | 301.3 | 9.5 | [297.3, 305.3] |

- 配对差 RSMA−SDMA = **357.0 Mbps**（seed SD 25.2；95% CI [346.3, 367.6]；t=69.3, p=3.3e-28，n=24）
- **比值 1.4949**（seed 均值比的 SD 0.029；95% CI [1.4826, 1.5071]；**seed-block bootstrap** 20000 次 CI
  [1.4837, 1.5065]；**episode-block bootstrap**（96 episode 块）[1.4847, 1.5044]）
- 24/24 个 seed 的比值 >1（最小 seed 比值 1.43）。
- 与 4-seed 对比：1054.5→1078.3（RSMA）、706.9→721.3（SDMA）——新种子 SNR 略高（44.29 vs 43.48 dB），
  比值由 1.492→1.495（几乎不变）；**24-seed 的 CI 宽度 ±14 / ±11 Mbps 比步级 std 可信得多**。
- 已废除旧口径：不再用 480/2880 相关步当 n 做 t 检验（旧 t=39.18 作废）。

## 三、逐用户 ρ 精修（v3，480 状态）

`v2x_recal_refine.py`：从 v2 每状态最优 ρ 出发做 **Alg1 ↔ SCA 交替**（RSMA 用 alg1_rho(a, r_p, p_tx)；
SDMA 用 a=0 的同一 Alg1 步）；MAX_ROUNDS=4、同 SCA_KW=200 轮；取整条轨迹 feasible 最优。
→ `results/zhao_recal_refine_v3/`（6 分片 470 s）。

| 方案 | v2 | v3 | 提升 | 改进状态数 | ρ 唯一值均值（v3） |
|---|---:|---:|---:|---:|---:|
| RSMA | 1054.5 | **1101.8** | +4.49% | 397/480 | 3.09 |
| SDMA | 706.9 | **803.3** | +13.65% | 465/480 | 3.28 |

- **v3 ratio_of_means = 1.3716×**（mean_of_ratio 1.381、median 1.358、min 1.0004、max 2.133、480/480 >1）← 从 v2 的 1.492 降下来
- 平均精修轮数：RSMA 1.57、SDMA 1.93 轮（到不动点）。
- 读法：逐用户非均匀 ρ 精修对两方案都有用、对 SDMA 更明显（+13.7% vs +4.5%）→ 差距缩小。
  **这是同一套精修规则（同轮数、同停止、同 SCA）下 RSMA 对 SDMA 的公平领先**。
- 仍未做：24-seed 的 v3 精修（目前 v3 只有 4 seed/480 状态）；W-opt 在 v3 ρ 下的对账。

## 四、现在该用什么数字（汇总）

| 口径 | RSMA | SDMA | NOMA | 比值 | 统计 |
|---|---:|---:|---:|---:|---|
| v2 主表（480 状态，multi-start 9 候选） | 1054.5 | 706.9 | 293.7(MRT) | 1.492× | 4 seed |
| **v2 · 24 seed（2880 状态）** | **1078.3** | **721.3** | 301.3 | **1.495×** | 24 seed，CI [1.483,1.507] |
| v3 精修（480 状态，Alg1↔SCA） | 1101.8 | 803.3 | — | **1.372×** | 4 seed |
| W-opt 同 ρ 交叉验证（480 状态） | 929.1 | 681.0 | 342.5 | 1.364× | 4 seed |

**建议论文主表用 24-seed 的 v2 口径（1.495×，CI 有）；v3 精修 1.372× 作稳健性下界；W-opt 1.364× 交叉验证。**

## 五、仍未做 / 风险

- v3 精修只 4 seed；扩展种子的 v3 未跑（需 ~40 min）。
- CSIT 探针（`csit_main_setting` / `csit_pc_sweep`）是**旧主表口径（p0=0.005）**下做的，与 v2 主表（p0=0.04）不再同口径；
  新的 CSIT 工作应在 v2 标定下重做（并做 expected-rate 鲁棒设计）。
- `cmin_pc` / `maxmin_rsma` 是 W-opt、ρ=0.4、p0=0.04 口径（与主表 SCA 不同 solver）——需说明或重做。
- `sem_rsma_fusion` 等创新模块的标定/ρ 口径需与 v2 对齐。
- per-user ρ 精修只在 v2 best 上做；未做「精修 + 多起点联合」的全量搜索（可能还能涨）。
