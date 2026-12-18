# Zhao 口径第八批：Zhao 原文仿真设置下的复现（K=4、M=8、Pmax=30 dBm、3GPP 128.1+37.6·lg d）

> 2026-12-18。未 commit；未改 `src/zhao.py`、`src/zhao_env.py`、`scripts/zhao_bench.py`、`src/zhao_baselines.py`、`src/zhao_rsmaplus.py`。
> 本批只新建 `src/zhao_channel.py`、`scripts/zhao_orig_repro.py`，落盘 `results/zhao_orig_setting/` 与本文件。
>
> **一句话结论：默认点（B=10 MHz）5 线排序为 PSCom-RSMA+ 35.97 > PSCom-RSMA(0.2) 30.99 > PSCom-SDMA 25.81 > PSCom-NOMA 25.03 > Non-semantic 9.85（×10⁷ bps）。"RSMA 最高"复现；"NOMA 第二、SDMA 第三"在默认点没有复现（SDMA 高 3.0%，配对 p=0.178，不显著）。全 21 点中，20 个可行点里 RSMA+ 在 19 个最高；NOMA>SDMA 只在 6/21 点成立；完整 "RSMA+ > NOMA > SDMA" 只在 5/21 点成立（p0=0.001/0.002、B=5 MHz、噪声×0.5、Pmax=3.16 W）。**
>
> 根因不是 `p_c→0`：Zhao 设置下 γ0 整体比我们的 V2X 高约 30 dB，`p_c` 最优约 **0.9–0.95**（规划剖面），主 RSMA+ 因为候选网格上限 0.5 / 动作空间上限 0.5725 被截断（16 个可行扫描点全部选 0.5；宽 p_c 诊断 4.381×10⁸，+21.8%）。NOMA 默认点略低于 SDMA 主要是**实现/编码损失**：NOMA 求解器选非均匀 ρ（3 用户 0.7、1 用户 0.25）再加 `a` 的 logit ±3 clip，实际只保留规划值的 80.8%（SDMA 87.5%）；把 NOMA 固定为全用户 ρ=0.25 的诊断线是 **2.708×10⁸ > SDMA 2.581×10⁸**，立即恢复 "NOMA 第二"。另外 **DDPG-24k 无法 zero-shot**（K=8→4 网络维度 27/17 vs 15/9，全 21 个 ckpt 均不兼容），本批 5 条可运行线，DDPG-24k 省略并留证。

---

## 0. 产物、设置与口径

### 0.1 新增/落盘文件

| 文件 | 内容 |
|---|---|
| `src/zhao_channel.py` | **新**：`ZhaoChannel`，与 `V2XChannel` 同接口（reset/step/pathloss_db/snr_linear/snr_db/snapshot/restore/state_features）。Zhao §IV 信道；`reset(K, speed)` 忽略 speed（静态 block fading）。 |
| `scripts/zhao_orig_repro.py` | **新**：Zhao 原设置 runner。复用 `zhao_sweep_zhao` 的 `_new_rec/_collect_step/_finish_rec` 与同一评测循环（每 seed 新建 env、episode 内连续 step、repair 开）；只换 env 构造（`ZhaoChannel` + `env.p.M=8` + 默认 `Pmax=1 W/B=10 MHz`）。 |
| `results/zhao_orig_setting/sweep_{p0,pmax,bandwidth,noise}.csv` | 主表（`param_value,policy,sum_c_mean,c_min_ok,reward,n_steps`，5 线；p0 30 行 / pmax 35 行 / B 20 行 / noise 20 行）。 |
| `.../sweep_<scan>_per_seed.csv` / `_summary.csv` | 每 seed 明细与含 seed std、power、p_comp share 的汇总（4 seed × 4 episode × 30 step = 480 step/策略/点）。 |
| `.../boundary_pc_choice.csv` | RSMA+ 每点 480 拍的 pc 选择计数/回退/平均可行 pc 数。 |
| `.../gamma0_per_episode.csv` / `gamma0_summary.json` | 16 次观测的 γ0 分布（64 个用户抽；每 episode 最弱 γ0）。 |
| `.../pc_profile_default.csv` / `pc_profile_default_summary.json` | 默认点 16 个 episode 的 `solve_coord` **规划值**随 pc（0–1）剖面（不编码）。 |
| `.../wide_pc_diag*.csv/json` | 默认点宽 pc 诊断：候选 pc∈{0,.05,…,.95}、选中后 pin env 映射（仅诊断，不进主表）。 |
| `.../noma_uniform_rho_diag.csv` | 默认点诊断：NOMA 固定全用户 ρ=0.25（同 SDMA 压缩口径）。 |
| `.../paired_tests.csv` | 21 点 × 3 组同 seed 配对 t（n=4 seed：R+−NOMA、R+−SDMA、NOMA−SDMA）。 |
| `.../default_consistency.json` / `ddpg_probe.json` / `summary.json` / `summary.md` / `manifest.json` / `run_log.txt` | 默认点跨扫描逐位一致性、DDPG 维度探测、自动 summary、清单、运行日志。 |
| `docs/结果-Zhao-第八批-Zhao原设置复现.md` | 本文件。 |

### 0.2 设置（Zhao §IV L1150–1169 + 原文未给者的显式取值）

| 项 | 取值 | 来源 |
|---|---|---|
| K / M | **4 / 8** | Zhao L1152–1153 |
| Pmax | **30 dBm = 1 W** 默认 | Zhao L1157–1158 |
| B | **10 MHz** 默认 | Zhao L1156–1157 |
| 路损 | **128.1 + 37.6·log10(d_km) dB** | Zhao L1154–1156 |
| 阴影 | **N(0, 4 dB)** | Zhao L1155–1156 |
| 用户距离 | **d ~ U(50, 500) m**（径向距离；角度 U(0,2π)） | **本文设定**（原文未给；可注） |
| 噪声 | cfg：N0=−174 dBm/Hz、NF=7 dB ⇒ N0_w=1.995e−20 W/Hz；B=10 MHz 时 N0·B=**1.995e−13 W**（−127 dBW） | 与现有环境一致；原文未给 |
| 小尺度/波束 | 瑞利小尺度按 E\|h\|²=1 平均；MRT 阵增益 **M=8** 并入 γ0：**γ0_k = P·8/(PL_k·N0·B)**；同时 `env.p.M=8` 使 `rsma_rates` 的 1/M 干扰归一与 MRT 增益同为 8 | 本文实现（Zhao 用 SCA 波束，未照抄） |
| 移动性 | **静态 block fading**：episode 内 γ0 不变；`reset(K, speed)` 忽略 speed；`step(dt_s)` 只推进 time | 本文设定（原文未提） |
| 语义参数 | 沿用 `ZhaoParams` 默认：p0=0.005 W、c_min=2×10⁵、rho_min=0.25、C=(1,.7,.4,.25)、A=(−1,−3,−6) | Zhao 只说 "same as in [23]"；这些是**我们上一批的本文设定，不是原文数值** |
| 协议 | seeds 2000–2003，每 seed 4 episode × 30 step = **480 step/策略/点**；每 seed 新建 env；repair_cmin=True | 与 `zhao_sweep_zhao` 同机制 |
| 几何/路径 | 发射 1 W、独占 10 MHz 时：d=50 m → PL=79.2 dB、γ0≈56.9 dB；d=500 m → PL=116.8 dB、γ0≈19.3 dB（均未计阴影） | 见 `zhao_channel.py` |

**显式的实现限制（与上一批相同 + 本批新增）**：

1. **MRT 等私有功率、不做 Zhao 的 SCA 波束优化**；`W` 未优化。本批只换信道与 K/M/Pmax，仍是我们实现的 RSMA 速率模型。
2. **动作编码端点 clip**（未改 env）：`rho=0.25` 编码后被 clip 到 **0.28557**（实际压缩倍数 ≈3.50 而非 4），`rho=1.0` 被 clip 到 0.96443。所有 PSCom 线（RSMA+、RSMA(0.2)、SDMA、NOMA）都受同一 0.25→0.2856 影响，因此相对比较一致；绝对数值约少 12.5%。SDMA 规划 2.948e8 × (0.25/0.2856)=2.580e8，与实际 2.5807e8 一致，验证了这一点。
3. **`p_c` 动作空间**：默认 `p_c_frac` 的 logit ±3 ⇒ 可表示 [0.0475, 0.5725]；RSMA+ 的候选网格是 **{0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50}**（`PSComRSMAPlusBoundaryPolicy` 原样，**含 p_c=0 边界**）。`p_c=0` 或 >0.5725 的候选只有像 SDMA/NOMA 那样 pin env 的 `rho_c_min/max` 才能精确执行；主 RSMA+ 只对 pc=0 做 pin，pc>0.5725 未纳入。
4. **NOMA 的 `a` logit ±3 clip**：它理想上把公共流残余全给最低 ρ 的用户，但编码后 `a_frac` 被压平到 [~0.047, ~0.86]，对**非均匀 ρ** 的 NOMA 会损失 Σc；RSMA+/SDMA 全部用户同 ρ，总和 Σa/ρ 不受影响。§5.2 给出诊断。
5. 未做 Fig.10 的独立 "计算功率占比" 扫描（同第七批，p_comp 是内生量，可跳过；p0 扫描的 realized share 见 `sweep_p0_summary.csv` 的 `p_comp_share_mean`）。

### 0.3 6 条线 → 实际 5 条；DDPG-24k 为什么省略

要求的第 6 条 DDPG-24k zero-shot **不可用**：全部 21 个 `checkpoints/zhao_ddpg*/agent.pt` 都是 **K=8 训练**（`obs_dim=27`，`act_dim=17` 或 25；`ddpg_probe.json`）。K=4 要求 `obs_dim=3K+3=15`、`act_dim=2K+1=9`，线性层维度完全对不上；且观测/信道分布已变，不能当 zero-shot 用。本批**未重训**，故 5 条线，CSV 也只含 5 行/点。不拿 K=8 权重做任何填充或"近似 zero-shot"，避免虚假结果。

### 0.4 默认点跨扫描一致性（PASS）

4 个扫描的默认点（p0=0.005、Pmax=1 W、B=10 MHz、noise×1）逐位相同：5 条线的主指标 max_abs_diff = **0.0**（`default_consistency.json`）。即每 seed 的撒点顺序/信道/评测完全可复现；`sweep_*` 的默认行可直接互相对账。

---

## 1. γ0 分布：为什么本设置与我们的 V2X 完全相反

`gamma0_summary.json`（4 seed × 4 episode = 16 次信道实现 × K=4 = **64 个用户抽**；γ0 为 1 W、独占全带宽口径，线性；dB 分位数）：

| 对象 | n | min | p5 | p25 | p50 | p75 | p95 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 全部用户 γ0 (dB) | 64 | 14.25 | 19.43 | 25.40 | **31.74** | 39.71 | 48.74 | 59.82 |
| 每 episode 最弱用户 γ0 (dB) | 16 | 14.25 | 16.17 | 20.51 | **23.25** | 26.46 | 32.77 | 34.55 |

- 线性 γ0：用户 min=26.6、mean=3.25×10⁴、max=9.59×10⁵；每 episode 最弱 γ0 的线性均值=485。
- 对比上一批 V2X（K=8/M=4/UMa-NLOS/d∈75–600 m，第七批 §6）：默认点逐拍最弱 γ0 中位 **−7.1 dB**、30.8% 拍 <−10 dB、min −13.9 dB（约 0.05 量级）。本批最弱用户的**中位**是 **23.25 dB**（约 211 倍线性），整体高 ~30 dB；**没有任何一次实现的最弱 γ0 <14.25 dB**。
- 结论：本批所有用户都落在高 SNR/干扰受限区，`c_min=2×10⁵ bps` 对每用户 10⁷–10⁸ bps 的速率是松约束 → 所有可行点 `c_min_ok=1.0000`，repair 无机会触发（只有 Pmax=10 dBm 的 4 条 PSCom 线因功率不可行而 `c_min_ok=0`，见 §3.2）。这正是与 V2X 结果相反的最主要原因：V2X 里弱用户 0.05、c_min 绑定、功率/压缩都要"救灾"，最优 p_c→0；本设置里功率充足、干扰受限，最优 p_c 反而很高（§5.1）。

---

## 2. 默认点结果与排序

默认点：p0=0.005 W、Pmax=30 dBm=1 W、B=10 MHz、noise×1、d~U(50,500) m、shadow 4 dB、M=8、K=4、static。Σc 单位 ×10⁷ bps（均值 ± seed std，n=4；`sweep_p0.csv` 的 0.005 行）。

| 排名 | 策略 | Σc (×10⁷ bps) | Σc (bps) | c_min_ok | reward | p_comp share |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **PSCom-RSMA+（含 pc=0 边界）** | **35.9705 ± 0.4035** | 359,705,309.9 | 1.0000 | +2.4344 | 5.77% |
| 2 | PSCom-RSMA(0.2)（固定 pc=0.2） | 30.9885 ± 0.2466 | 309,885,463.2 | 1.0000 | +1.9596 | 5.77% |
| 3 | PSCom-SDMA | 25.8073 ± 0.1231 | 258,073,027.8 | 1.0000 | +1.4653 | 5.77% |
| 4 | PSCom-NOMA | 25.0253 ± 0.9785 | 250,253,208.4 | 1.0000 | +1.3789 | 3.39% |
| 5 | Non-semantic-RSMA | 9.8480 ± 0.0941 | 98,479,965.0 | 1.0000 | −0.0596 | 0.00% |
| — | DDPG-24k | 省略 | — | — | — | K=8→4 维度不兼容（§0.3） |

**同 seed 配对 t（n=4，df=3；`paired_tests.csv`）**：

| 对照 | 差值 mean (×10⁷) | 相对 | t | p（未校正） | 判断 |
|---|---:|---:|---:|---:|---|
| RSMA+ − NOMA | +10.9452 | +43.7% | 10.63 | **0.0001** | 显著高 |
| RSMA+ − SDMA | +10.1632 | +39.4% | 14.49 | **<0.0001** | 显著高 |
| NOMA − SDMA | −0.7820 | −3.0% | −1.75 | **0.178** | 不显著；点估计 SDMA 高 |

**默认点判断**：
- **PSCom-RSMA+ 最高，显著**（比旧固定 0.2 高 +16.1%；比 SDMA 高 +39.4%；比 NOMA 高 +43.7%）。"RSMA 最高"复现。
- **NOMA 第二没有复现**：默认 5 线是 RSMA+ > RSMA(0.2) > **SDMA** > **NOMA** > Non-semantic；NOMA 比 SDMA 低 3.0%，且不显著。**Non-semantic 最低**。
- 注意：固定 p_c=0.2 的旧线 30.99 仍高于 SDMA/NOMA，但它不是 proposed；proposed（含 pc=0 边界的网格搜索）更高。与第七批 V2X 相反，这里 **pc=0 在默认点 0/480 拍被选中**（见 §5.1）。

---

## 3. 四类单变量扫描

所有点为 480 step（4 seed × 4 episode × 30 step）、repair 开、5 条线；`reward` 对 p0/Pmax 敏感的归一化基准（Even），跨点只以 Σc 为主（尤其 Pmax=10 dBm 时 c_scale 退化，NonSem reward=1109 无比较意义）。`c_min_ok`：除 Pmax=10 dBm 的 PSCom 线为 0、NonSem=1 外，**其余 20 个点 × 5 线全部 = 1.0000**（不再逐表重复）。

### 3.1 p0 扫描（Zhao Fig.6）

`p0 ∈ {0.001,0.002,0.005,0.01,0.02,0.05} W`；默认 0.005。`sweep_p0.csv`（30 行）。

**表 3-1 Σc（×10⁷ bps，mean ± seed std，n=4）**

| p0 (W) | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-SDMA | PSCom-NOMA | Non-semantic-RSMA |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 36.0268 ± 0.3905 | 31.0230 ± 0.2379 | 25.8266 ± 0.1185 | 27.3170 ± 1.0605 | 9.8480 ± 0.0941 |
| 0.002 | 36.0132 ± 0.3937 | 31.0147 ± 0.2400 | 25.8219 ± 0.1197 | 27.2581 ± 1.0603 | 9.8480 ± 0.0941 |
| 0.005（默认） | 35.9705 ± 0.4035 | 30.9885 ± 0.2466 | 25.8073 ± 0.1231 | 25.0253 ± 0.9785 | 9.8480 ± 0.0941 |
| 0.01 | 35.8929 ± 0.4211 | 30.9409 ± 0.2586 | 25.7806 ± 0.1293 | 24.8600 ± 0.9780 | 9.8480 ± 0.0941 |
| 0.02 | 35.7077 ± 0.4612 | 30.8267 ± 0.2863 | 25.7163 ± 0.1438 | 24.1513 ± 0.9617 | 9.8480 ± 0.0941 |
| 0.05 | 34.6751 ± 0.6423 | 30.1750 ± 0.4200 | 25.3436 ± 0.2165 | 23.1135 ± 0.9576 | 9.8480 ± 0.0941 |

**发现**：
- PSCom-RSMA+ 随 p0 仅**缓降 −3.8%**（36.03→34.68；旧 0.2 −2.7%、SDMA −1.9%）；Non-sem 恒 9.8480（平）。**"PSCom 随 p0 降、Non-sem 持平且最低"复现**（NonSem 在所有 6 点最低）。
- **RSMA+ > SDMA 在全部 6 点成立**（显著，配对 p 全 <0.001）。**完整 "RSMA+ > NOMA > SDMA" 在 p0=0.001/0.002 成立**（NOMA 27.32/27.26 > SDMA 25.83/25.82；配对 p=0.055/0.060，边缘），**p0≥0.005 起 SDMA > NOMA**（p0=0.005 p=0.178，p0=0.02/0.05 显著）。
- NOMA 降得最快（−15.4%），因为它把公共流全压在弱用户上，p0↑ 时它选择更高 ρ 换发射功率（p_comp share：默认 3.39% vs 其他 PSCom 5.77%；p0=0.05 时 29.97% vs 57.73%），但得不偿失；SDMA/RSMA+ 始终压到 ρ_min（decoded 0.2856）。
- 因此 **p0 是 NOMA/SDMA 排序的敏感旋钮**：p0≤0.002 时 NOMA 第二；默认 p0=0.005 时 SDMA 第二。Zhao 的 p0 来自 [23]，未给；我们的默认 0.005 可能不是他们的值。

### 3.2 Pmax 扫描（Zhao Fig.7）

`Pmax = 10,15,20,25,30,35,40 dBm`（5 dBm 步长）即 `{0.01, 0.0316, 0.1, 0.316, 1, 3.16, 10} W`；默认 1 W=30 dBm。`sweep_pmax.csv`（35 行）。

**表 3-2 Σc（×10⁷ bps）与 c_min_ok**

| Pmax (dBm / W) | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-SDMA | PSCom-NOMA | Non-semantic-RSMA | c_min_ok (PSCom 4 线 / NonSem) |
|---:|---:|---:|---:|---:|---:|---|
| 10 dBm / 0.01 | 0.0334 ± 0.0268 | 0.0334 ± 0.0268 | 0.1468 ± 0.1160 | 0.0024 ± 0.0012 | 5.2415 ± 0.1317 | **0 / 1**（PSCom 不可行） |
| 15 dBm / 0.0316 | 7.7708 ± 0.2464 | 7.3129 ± 0.0826 | 6.8668 ± 0.1782 | 2.9637 ± 0.3454 | 6.9109 ± 0.1539 | 1 / 1 |
| 20 dBm / 0.1 | 26.0841 ± 0.6632 | 24.1336 ± 0.5439 | 21.5008 ± 0.3669 | 12.9834 ± 0.8178 | 8.3793 ± 0.2316 | 1 / 1 |
| 25 dBm / 0.316 | 33.4843 ± 0.7768 | 29.3977 ± 0.5330 | 24.8866 ± 0.2828 | 19.0839 ± 0.9299 | 9.3506 ± 0.1843 | 1 / 1 |
| 30 dBm / 1 | 35.9705 ± 0.4035 | 30.9885 ± 0.2466 | 25.8073 ± 0.1231 | 25.0253 ± 0.9785 | 9.8480 ± 0.0941 | 1 / 1 |
| 35 dBm / 3.162 | 36.8883 ± 0.1573 | 31.5378 ± 0.0902 | 26.1108 ± 0.0440 | 33.0697 ± 1.0715 | 10.0528 ± 0.0366 | 1 / 1 |
| 40 dBm / 10 | 37.2044 ± 0.0537 | 31.7200 ± 0.0300 | 26.2096 ± 0.0145 | 38.9405 ± 1.0751 | 10.1256 ± 0.0125 | 1 / 1 |

**发现**：
- 所有线在可行区随 Pmax↑ 而↑：15→40 dBm RSMA+ ×4.79、SDMA ×3.82、NOMA ×13.1、NonSem ×1.465。**"PSCom 增长快于 Non-sem"复现**（RSMA+/SDMA 的 ×4.8/×3.8 vs NonSem ×1.47）。RSMA+/SDMA 近似饱和（干扰受限），NOMA 仍近似对数上升。
- **RSMA+ 在 15–35 dBm 的 5 个点最高**；**40 dBm 时 NOMA 38.94 > RSMA+ 37.20**（配对 p=0.0435）→ "RSMA 最高"在 40 dBm 失效。这是主 RSMA+ 的 pc 网格上限 0.5 被顶住：宽 pc 诊断（默认点）本可 +21.8%（§5.1），Zhao 的优化 p_c 本来就会随 Pmax 变化。**这是实现上限，不是 RSMA 模型本身输给 NOMA**（至少在默认点宽 pc 线 4.381e8 > 该点 NOMA 3.894e8；40 dBm 的宽 pc 未单独实测，别外推）。
- **10 dBm 是"计算功率不可行"点**：p0=0.005 下，即使 ρ 压到最小，PSCom 的 p_comp 也 ≥0.022 W（RSMA+ 回退 Even 的 0.022 W；SDMA/NOMA 为 0.0577 W）> Pmax=0.01 W，故 4 条 PSCom 线 `c_min_ok=0`、`power_mean` 0.022/0.0577 W 超 Pmax，Σc 塌到 10³–10⁶；**NonSem 无计算功耗，是此点唯一可行线**（5.24e7）。**15 dBm 时 p_comp 已占 88% Pmax**，PSCom 仍可行但 NonSem 6.911e7 ≈ SDMA 6.867e7（几乎打平）。所以 10–15 dBm 端的现象高度依赖我们未知的 p0/f(ρ)；不能当作"Zhao 的原设置结果"。
- 40 dBm 的排序：NOMA > RSMA+ > RSMA(0.2) > SDMA > NonSem。图 7 原文没点名 NOMA；"PSCom 增长快于 NonSem"仍成立，但 NOMA 反超 RSMA+ 是新现象。

### 3.3 带宽 B 扫描（Zhao Fig.8）

`B = 5,10,20,40 MHz`；默认 10。同时设 `env.p.B_hz` 与 `env.channel.bw_hz`（γ0 ∝ 1/B，与现有机制一致）；`sweep_bandwidth.csv`（20 行）。全部 c_min_ok=1.0000。

**表 3-3 Σc（×10⁷ bps）**

| B (MHz) | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-SDMA | PSCom-NOMA | Non-semantic-RSMA |
|---:|---:|---:|---:|---:|---:|
| 5 | 18.3052 ± 0.1199 | 15.6872 ± 0.0703 | 13.0107 ± 0.0345 | 14.7138 ± 0.5143 | 4.9972 ± 0.0272 |
| 10（默认） | 35.9705 ± 0.4035 | 30.9885 ± 0.2466 | 25.8073 ± 0.1231 | 25.0253 ± 0.9785 | 9.8480 ± 0.0941 |
| 20 | 69.7879 ± 1.2190 | 60.6300 ± 0.7891 | 50.8490 ± 0.4046 | 43.7494 ± 1.9277 | 19.1927 ± 0.2945 |
| 40 | 132.8821 ± 3.1904 | 116.8886 ± 2.2097 | 99.1270 ± 1.1801 | 73.7985 ± 3.6877 | 36.7811 ± 0.8051 |

**发现**：
- **B=5：RSMA+ > RSMA(0.2) > NOMA > SDMA > NonSem，完整排序复现且显著**（RSMA+−NOMA p=0.0004，NOMA−SDMA p=0.0061，RSMA+−SDMA p<0.0001）。
- **B=10/20/40：SDMA > NOMA**（差值 −0.78 / −7.10 / −25.33 ×10⁷，p=.178 / .0035 / .0005）。**Fig.8 的 "RSMA > NOMA > SDMA consistently" 没有复现**；只有 B=5 一个点匹配。
- 增长：B 从 5→40 MHz（×8），RSMA+ ×7.26、SDMA ×7.62、NonSem ×7.36（近似线性，略亚线性）；**NOMA ×5.02（显著亚线性）**。原因：γ0∝1/B，NOMA 的 r_0c=B·log2(1+Pγ0_min)=B·log2(1+c/B) 随 B 饱和；SDMA 是干扰受限，谱效率近似不随 B 变，故近线性。"all schemes linear" 对 NOMA 不成立。
- RSMA+ 在全部 4 点最高且显著（RSMA+−SDMA p≤0.0001）；RSMA(0.2) 次之。B 越大 SDMA 与 NOMA 的差距越大（3%→26%）。

### 3.4 噪声功率倍数扫描（Zhao Fig.9）

默认噪声功率 × {0.5,1,2,4}（乘 `channel.n0_w_per_hz`）；`sweep_noise.csv`（20 行）。全部 c_min_ok=1.0000。

**表 3-4 Σc（×10⁷ bps）**

| 噪声倍数 | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-SDMA | PSCom-NOMA | Non-semantic-RSMA |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 36.6104 ± 0.2398 | 31.3744 ± 0.1405 | 26.0214 ± 0.0690 | 28.2375 ± 0.9861 | 9.9944 ± 0.0545 |
| 1（默认） | 35.9705 ± 0.4035 | 30.9885 ± 0.2466 | 25.8073 ± 0.1231 | 25.0253 ± 0.9785 | 9.8480 ± 0.0941 |
| 2 | 34.8940 ± 0.6095 | 30.3150 ± 0.3945 | 25.4245 ± 0.2023 | 21.8327 ± 0.9639 | 9.5963 ± 0.1473 |
| 4 | 33.2205 ± 0.7976 | 29.2224 ± 0.5524 | 24.7818 ± 0.2950 | 18.7029 ± 0.9026 | 9.1953 ± 0.2013 |

**发现**：
- 所有线随噪声↑降；RSMA+ −9.3%、SDMA −4.8%、NOMA −33.8%、NonSem −8.0%。**RSMA+ > SDMA 全点显著**（配对 p≤0.0001）。
- **RSMA 相对 SDMA 的优势随噪声升高而收窄**：RSMA+/SDMA = 1.407 (0.5×) → 1.394 (1×) → 1.372 (2×) → 1.340 (4×)；绝对差 10.59→10.16→9.47→8.44 ×10⁷。**Zhao Fig.9 的 "低噪声优势更明显、高噪声收窄" 方向复现**。
- **NOMA>SDMA 只在 0.5× 成立**（28.24 > 26.02，p=0.018）；1× 起 SDMA 高于 NOMA（2× 差 −3.59e7 p=.0033；4× −6.08e7 p=.0005）。NOMA 对噪声最敏感（弱用户全功率公共流被噪声拖累）；SDMA 干扰受限，几乎不随噪声变。

---

## 4. 与 Zhao 原文 Fig.6–9 的逐项对照

> 原文的 "NOMA 第二、SDMA 紧随" 只出现在 **Fig.8 段**（L1220–1227："PSCom-RSMA consistently ranks as highest, with PSCom-NOMA exhibiting a slight lag, and PSCom-SDMA following closely behind"）。Fig.6/7/9 段只点名 RSMA/SDMA/Non-sem（NOMA 未点名）。因此"复现原文排序"主要对照 Fig.8。

| 原文图与定性结论 | 本批文件 | 本批观测 | 判断 |
|---|---|---|---|
| **Fig.6** p0↑：PSCom 两线降；Non-sem 持平且最低；RSMA > SDMA | `sweep_p0.csv` | PSCom 3 线均小幅降（RSMA+ −3.8%、SDMA −1.9%）；NonSem 恒 9.848 且 6/6 点最低；RSMA+ > SDMA 6/6 显著。p0≤.002 时 NOMA 第二，p0≥.005 SDMA 第二 | **复现**（RSMA+ 最高、NonSem 最低、RSMA>SDMA、趋势均对）；NOMA 名次随 p0 翻转 |
| **Fig.7** Pmax↑：均升；PSCom 增长快于 NonSem；PSCom 系（RSMA 等） | `sweep_pmax.csv` | 可行区均升；15→40 dBm PSCom ×4.79/×3.82 vs NonSem ×1.47；RSMA+ 15–35 dBm 最高。**40 dBm 时 NOMA 38.94 > RSMA+ 37.20**（rsma+ pc 网格上限）；**10 dBm 时 4 条 PSCom 计算功率不可行**，仅 NonSem 可行 | **部分复现**：增长趋势/PSCom 增长更快 对；RSMA 最高在 40 dBm 失效；10 dBm 不可行是本文 p0 造成 |
| **Fig.8** B↑：all 近似线性；**RSMA consistently highest，NOMA 略低，SDMA 紧随** | `sweep_bandwidth.csv` | RSMA+ 全 4 点最高；**仅 B=5 有 RSMA+ > NOMA > SDMA**；B=10/20/40 为 RSMA+ > RSMA(0.2) > SDMA > NOMA；RSMA+/SDMA/NonSem 近似线性（×7.3–7.6），**NOMA 亚线性 ×5.0** | **未复现**（排序只在 B=5 成立；B≥10 NOMA 低于 SDMA；NOMA 不近似线性） |
| **Fig.9** 噪声↑：均降；RSMA 优势低噪声更明显、高噪声收窄 | `sweep_noise.csv` | 均降；RSMA+ > SDMA 全点显著；RSMA+/SDMA 1.407→1.340，绝对差 10.59→8.44×10⁷；NOMA>SDMA 仅 0.5× | **复现**（方向、RSMA 优势收窄均对） |
| **Fig.10** 计算功率占比 vs Σc 凹形（仅 RSMA） | 未做（同第七批允许跳过） | p0 扫描的 realized p_comp share 1.15%→57.7%（RSMA+），Σc 单调降，无凹形 | 未复现/未做（p_comp 内生，非独立外生扫描） |

---

## 5. 为什么排序变成这样？——三项诊断

### 5.1 p_c 最优是多少？——**不是 0，而是 ~0.9–0.95；主 RSMA+ 被网格/动作空间上限截断**

**(a) 主 RSMA+（含 pc=0 边界）的选中分布**（`boundary_pc_choice.csv`；每点 480 拍）：
- **20 个可行点中，除 Pmax=15 dBm 外，其余 19 点的 480/480 拍全部选中 pc=0.5**（网格最大值）；**pc=0 在默认点 0/480 拍被选中**，全 21 点只有 Pmax=15 dBm 选了 60/480 拍 pc=0。
- Pmax=15 dBm：pc=0 60、0.10 30、0.20 90、0.30 60、0.40 90、0.50 150（分布散开，接近功率可行性边界）。
- Pmax=10 dBm：480 拍全部 fallback 到 Even（所有 pc 候选均不可行/编码范围退化）。
- 即：**"含 p_c=0 边界"在这个设置里几乎没被用到**；主 RSMA+ 的最优解一直顶在候选网格上限 0.5。这与 V2X 设置（462/480 拍选下界 0.05、最优 pc→0）**完全相反**。

**(b) 默认点规划剖面 `solve_coord(g0, rho_c=pc)`（未编码规划值；16 个 episode 平均，×10⁷ bps）**（`pc_profile_default_summary.json`）：

| pc | 0.00 | 0.05 | 0.10 | 0.20 | 0.30 | 0.40 | 0.50 | 0.60 | 0.70 | 0.80 | 0.90 | 0.95 | 0.99 | 1.00 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Σc plan | 29.477 | 31.366 | 32.903 | 35.394 | 37.462 | 39.319 | 41.082 | 42.836 | 44.663 | 46.652 | 48.855 | **49.762** | 47.784 | 30.958 |

- 逐 episode 最优点：pc=0.95 **8/16**、0.90 **4/16**、0.99 **3/16**、0.80 1/16 ⇒ **pc* ≈ 0.9–0.95**（0.95 峰值；pc=0 与 pc=1 都差很多，pc=1 仅 30.96e7，接近 NOMA 的 30.96e7 规划值）。这是干扰受限下的典型：公共流在高 SNR 时与私有流"共存"，私有流等比例缩功率后 SINR 比不变（仍 ~M/(K−1)），公共流是净增。例默认均值：pc=0.2 时 r0c=1.51e7、私和=7.34e7；pc=0.5 时 r0c=3.01e7、私和=7.26e7（只掉 1.1%），总/ρ（×3.5）从 30.99e8→35.97e8；pc=0.95 时 r0c≈6.2e7、私和≈6.2e7，更大。
- **主 RSMA+ 实际 35.9705e8 仅为规划最优 50.6649e8 的 71.0%**。分解：pc=0.5 的规划值 41.0821e8 → 实际 35.9705e8，保留 87.5%（正好 =0.25/0.2856，ρ 端点 clip）；pc 上限把规划值从 50.6649e8 压到 41.0821e8（−18.9%）。**其余损失全部是 pc 候选上限 0.5 与可表示区间上限 0.5725 截断。**

**(c) 宽 pc 诊断（仅默认点，480 步；`wide_pc_diag.csv`）**：候选 pc∈{0,.05,…,0.95}，选中后 pin env `rho_c_min/max = selected±1e-4`（与 SDMA/NOMA 同法，使任意 pc 可精确解码）。结果 **Σc=43.8121×10⁷（438,120,847）**，c_min_ok=1.0000，比主 RSMA+ **+21.8%**；选中 pc：0.85 **60** 拍、0.90 **90** 拍、0.95 **330** 拍（没有 0）。→ 证实 pc 网格是 binding；主 RSMA+ 不是"模型输给 NOMA/SDMA"，而是候选集/动作空间上限。**若正文采用"含 pc=0 边界的 RSMA+"，仍建议把 pc 网格扩到 0.95 并像基线一样 pin 映射；否则 40 dBm 的 NOMA>RSMA+ 是纯截断假象。**

### 5.2 NOMA 与 SDMA 的数值为什么这么接近？为什么默认点 NOMA 略低？

**(a) 闭式解释（高 SNR/干扰受限）**：
- **SDMA**：p_c=0、等功率私有流 p_k=P_tx/K、a=0；r_p,k = B·log2(1+ p_k γ0_k/(1+ (P_tx−p_k)γ0_k/M))。高 SNR 时每用户 SINR→M/(K−1)=8/3=2.667，谱效率上限 log2(3.667)=1.87 bps/Hz，Σ≈4×1.87=7.49 bps/Hz；再 ×1/ρ(decoded 0.2856) ≈×3.50 → 上限 ≈2.625e8（B=10 MHz）。实际 2.5807e8，与用 γ0 实算 2.5805e8 **吻合到 4 位**。→ SDMA 的值被 **M/(K−1) 的干扰天花板**锁死，增加功率/降噪几乎无收益（这正是本设置下它是第三的原因之一，也是它对噪声不敏感的原因）。
- **NOMA**：p_k=0、p_c=P_tx、a 全给公共流；r_0c=min_k B·log2(1+P_tx γ0_k)=B·log2(1+P_tx γ0_min)。默认 16 个 episode 的 γ0_min 中位 23.25 dB（线性 211）；P_tx≈0.94–0.97 时 r_0c 均值 ≈7.77×10⁷ bps，即 **均值 7.77 bps/Hz（逐 episode 4.74–11.43）**。若**所有用户统一 ρ=0.25（decoded 0.2856）**，Σc≈r_0c/0.2856≈**2.7077e8**——已经 > SDMA 2.5807e8 +4.9%。**主 NOMA 实际只有 2.5025e8 < SDMA**，差在 ρ 非均匀 + a 编码（见 b）。
- **RSMA+**：pc=0.5 时 r_0c≈3.01e7 + 私和≈7.26e7 → (3.01+7.26)/0.2856=3.597e8，和实际 3.5971e8 一致。即：**高 SNR 下 SDMA 的私有流天花板 ≈7.37 bps/Hz，NOMA 的弱用户全功率率均值 ≈7.77 bps/Hz（逐 episode 4.74–11.43；两者同量级，谁赢看 γ0_min 抽到多少）；RSMA 用 pc>0 在私有流几乎不掉的情况下白得一段公共流，能到 10–12 bps/Hz（plan）→ 所以 RSMA 最高。** 这正是 3GPP 路径损耗/距离设定把系统推到"干扰受限"后的自然结果，和 V2X 的"低 SNR 弱用户+功率/压缩救灾"完全两种机制。

**(b) 默认点 NOMA 略低于 SDMA 的实现原因（非模型原因）**：
- `solve_noma` 在默认 p0=0.005 下会选择**非均匀 ρ**：例如 seed2000/ep0 解是 `ρ=[0.7,0.7,0.7,0.25]`（3 个只拿 c_min 的用户提高 ρ 以省计算功耗；把残余 a 全给 1 个低 ρ 用户）。solver 内部 Σc=3.3777e8；但 env 的 `decode_action`：
  1. ρ=0.25 → clip 成 0.28557（×0.875）；
  2. `a_frac` 来自 `softmax(log(a/sum a))`，非接收者的 logit 被 `clip(-3,3)` → 残余 a 无法集中给低 ρ 用户，被平摊到高 ρ 用户 → 对非均匀 ρ，Σa_k/ρ_k 比规划的 Σc 再掉一截。
- 数字：首 channel `solve_noma` 规划 3.3777e8 → 实际 env 一步 `sum_c` **2.7303e8**；PASS 到 16 episode 平均：NOMA 规划（ρ 剖面 pc=1.0）**3.0958e8**，实际 **2.5025e8**，保留 **80.8%**；SDMA 规划（pc=0）2.9477e8，实际 2.5807e8，保留 **87.55%**（=0.25/0.2856，纯 ρ clip）。**NOMA 额外损失 ~7.7% 来自非均匀 ρ + a logit clip**；RSMA+ 也保留 87.5%（同 ρ、同 uniform，a 分配不影响总和）。
- **诊断验证**：把 NOMA 固定为全用户 ρ=0.25（同 SDMA 的压缩口径，`noma_uniform_rho_diag.csv`，480 步）：**Σc=2.7077e8 > SDMA 2.5807e8（+4.9%）**，c_min_ok=1.0000。→ 如果修正 NOMA 的 ρ/a 编码（或 NOMA 统一用 ρ_min），默认点立刻恢复 **RSMA+ 35.97 > NOMA 27.08 > SDMA 25.81**。所以默认点 "NOMA 第四" 主要是**我们实现中 NOMA 的非均匀 ρ/a 编码损失**，不是 NOMA 在该信道下必然输给 SDMA。
- 同理，p0=0.001/0.002 时 NOMA 仍与大家一样用统一低 ρ（p_comp share 同 1.15%/2.31%），NOMA > SDMA；p0≥0.005 时切到非均匀 ρ，NOMA 掉到 SDMA 之下。**p0 不只是算力成本，也是触发 NOMA 非均匀 ρ 编码损失的开关**。

**(c) 其他扫描点的 NOMA 结论**：
- NOMA > SDMA 的 6 个点：p0=0.001/0.002、B=5 MHz、噪声×0.5、Pmax=3.16 W、Pmax=10 W（40 dBm）。前 5 个点恰好是 γ0_min 更高 / NOMA 的弱用户全功率谱效率更高的地方（低 B/低噪/低 p0 或高 Pmax）；40 dBm 则高到 NOMA 都超过 pc 网格被截断的 RSMA+。
- **完整 "RSMA+ > NOMA > SDMA" 仅 5/21**：p0=0.001/0.002（NOMA−SDMA p=.055/.060 边缘）、B=5（p=.006）、噪声×0.5（p=.018）、Pmax=3.16 W（p=.0009）。默认点不在此列（NOMA−SDMA p=.178，点估计 SDMA 高 3%）。
- 这 6 个 NOMA>SDMA 点之外的 15 个点，SDMA 都在 NOMA 前面（多数显著，见 `paired_tests.csv`）。

### 5.3 γ0 分布 + K/M 的对比（为什么上一批 p_c→0、这一批 p_c→0.95）

| 维度 | 上一批 V2X（K=8/M=4） | 本批 Zhao 原设置（K=4/M=8） |
|---|---|---|
| γ0（1W、全带宽） | 用户中位 ~6 dB；每拍最弱中位 **−7.1 dB**，30.8% 拍 <−10 dB，min −13.9 dB | 用户中位 **31.74 dB**；每 episode 最弱中位 **23.25 dB**，min 14.25 dB，p5 16.17 dB |
| 弱用户 γ0（线性） | ~0.05 量级 | 26.6–485（线性）；最弱中位 211 |
| c_min=2e5 | 绑定/紧（repair 重要；c_min_ok<1 常见） | 松（可行点全 1.0000；repair 不触发） |
| 干扰归一 M/(K−1) | 4/7=0.571 → SDMA 私有谱效率上限 log2(1.571)=0.65 bps/Hz | 8/3=2.667 → 上限 1.87 bps/Hz（强 3.9×） |
| 最优 p_c | →0（默认点 96% 选 0.05 网格下界；加 pc=0 后 450/480 选 0） | **≈0.9–0.95**（规划）；主网格顶在 0.5（20 个可行点中 19 个 480/480 选 0.5，另 1 个 15 dBm 混合） |
| RSMA+ vs SDMA | 默认 87.88 < 88.60（−0.82%，pc 边界缺失） | 默认 359.71 > 258.07（+39.4%，显著；pc 网格上限 0.5 仍低于真最优 438.12） |
| NOMA | 1.04e7，最低（弱用户锁死 r_0c） | 2.50e8，与 SDMA 同量级（弱用户仍锁 r_0c，但 γ0_min 23 dB 足够高；且默认被自己非均匀 ρ+编码损失拖到 SDMA 之下） |

**K/M 与路损模型的作用**：M=8/K=4 让 SDMA 的干扰天花板从 0.65 提到 1.87 bps/Hz（×2.9）；128.1+37.6·lg d 在 50–500 m 只给 79–117 dB 路损，1 W 下 γ0 20–57 dB；这是"高 SNR 干扰受限"的直接原因。d~U(50,500) 是我们的设定（原文未给），NOMA 的 r_0c 直接由 γ0_min 决定，所以**若 d 分布更远/阴影更大，NOMA 会最先掉下去**；该假设对 "NOMA 第二" 的结论高度敏感。p0（[23] 未给）同样敏感：p0≤0.002 时默认点完整排序成立。**因此不能把本批的 NOMA/SDMA 名次当成 Zhao 原文的"错"；它是"我们的语义参数默认 + 我们的 NOMA 编码实现 + 我们的 d 假设"共同结果。**

---

## 6. 结论（给主线的判断）

1. **"在 Zhao 原设置下 RSMA 最高"：复现了。** 默认点 PSCom-RSMA+（含 pc=0 边界、pc≤0.5）35.97×10⁷，比 SDMA 高 **+39.4%**、比 NOMA 高 **+43.7%**，均显著。全 21 点中，除 10 dBm（PSCom 计算功率不可行）与 40 dBm（NOMA 38.94 > RSMA+ 37.20，因 pc 网格/动作空间上限 0.5 被顶住）以外，RSMA+ 在其余 19 个可行点全部最高。**这与我们 K=8/M=4 V2X 的 "SDMA≈RSMA+ > NOMA" 完全不同**——换成 Zhao 的 K/M/Pmax/PL/d 设置后，排序确实反过来了。
2. **"PSCom-RSMA > PSCom-NOMA > PSCom-SDMA" 全序：默认点没有复现，只在 5/21 点成立。** 默认 B=10 MHz 是 **RSMA+ > RSMA(0.2) > SDMA > NOMA > NonSem**；NOMA 比 SDMA 低 3.0%（p=.178，不显著）。B 扫描只有 **B=5 MHz** 复现完整全序（且显著）；B≥10 MHz 是 SDMA > NOMA。p0=0.001/0.002、噪声×0.5、Pmax=3.16 W 也复现（部分边缘）。原文 "NOMA 略高于 SDMA" 只在 Fig.8 段点名；本批在多数 B 点反着。
3. **为什么 NOMA 在默认点略低？不是弱用户模型不够（那才是 V2X 的 1.04e7），而是实现细节。** 默认 NOMA 的求解器选非均匀 ρ（3 用户 .7 + 1 用户 .25）省计算，但 env 的 `a` logit ±3 clip 把它"残余全给低 ρ 用户"的最优分配平摊了：规划 3.096e8 → 实际 2.503e8（保留 80.8%；SDMA/RSMA+ 保留 87.55%，精确等于 0.25→0.28557 的 ρ clip）。**NOMA 统一 ρ=0.25 的诊断线 = 2.7077e8 > SDMA 2.5807e8**；修好 NOMA 的 ρ/a 编码（或统一用 ρ_min），默认点就是 RSMA+ > NOMA > SDMA。**建议：若正文用此设置，优先修 `zhao_baselines.noma` 的编码/或固定 ρ；否则主表只能如实写 RSMA > SDMA > NOMA。**
4. **p_c 最优不是 0，而是 ≈0.9–0.95（规划），主 RSMA+ 受 pc 网格上限 0.5 和动作区间 0.5725 截断。** 默认点含 pc=0 边界后，pc=0 被选 0/480；20 个可行点中 19 个 480/480 都选 0.5（另一个 15 dBm 混合）；宽 pc 诊断 4.381×10⁸（+21.8%）且 0.95 被选 330/480。**"含 pc=0 边界"是对的，但在这个高 SNR 设置里边界不用；真正 binding 的是上界。** 若要让 proposed 代表 RSMA 可行集，应把 pc 候选扩到 ~0.95 并 pin env 映射（诊断做法），否则 40 dBm 的 NOMA>RSMA+ 是截断假象。
5. **γ0 分布整体高 ~30 dB 是根本原因。** 本批 64 个用户 γ0 中位 31.74 dB、每 episode 最弱中位 23.25 dB（对比 V2X −7.1 dB）；c_min 全程松、repair 无触发机会；SDMA 受 M/(K−1)=8/3 干扰天花板（约 7.4 bps/Hz），NOMA 受 γ0_min 全功率率（均值 7.77 bps/Hz，逐 episode 4.74–11.43）——两者天然同量级、互有胜负；RSMA 能在私有流几乎不掉的情况下叠公共流，所以最高。**K=4/M=8 + 3GPP 128.1+37.6·lg d + d~U(50,500) m + Pmax=30 dBm 把系统推入干扰受限区，与我们原 V2X 的低 SNR 弱用户机制是两种 regime。**
6. **混叠因素/局限必须写清**：
   - Zhao 未给 p0、c_min、f(ρ)、ρ_min、C/A、用户距离、噪声底、重复次数/种子；我们沿用上一批本文默认（p0=.005、c_min=2e5、ρ_min=.25 等）和本文噪声 N0/NF 与 d~U(50,500)。**p0 极敏感**：p0≤.002 时默认点全序复现；p0=.005 时 NOMA 落到 SDMA 下；p0 也决定 10–15 dBm 是否可行（p0=.005 下最小 p_comp 0.0577 W > Pmax=0.01 W）。
   - 未做 SCA 波束（MRT 等功率）、未做移动性（静态 block fading）、小尺度瑞利按 E|h|²=1 平均；ρ 端点 0.25→0.2856 / 1.0→0.9644 的编码 clip 对所有 PSCom 线同影响；NOMA 非均匀 ρ 的 a-clip 损失是额外的实现问题。
   - DDPG-24k 省略（K=8 权重 vs K=4 维度不兼容；未重训）。
   - 原文并未说每张图都同一排序：明确 "RSMA > NOMA > SDMA" 只在 Fig.8 段；本批在 Fig.6/9 的定性结论、PSCom 随 p0 降、NonSem 最低、RSMA>SDMA、噪声优势收窄上复现较好；Fig.8 全序和 Fig.7 高端/低端不成立。
7. **对"为什么我们 V2X 下排序不一致"的回答**：不是我们的 RSMA 实现"坏了"，而是**信道/系统参数 regime 改变**。同一实现：V2X（K=8/M=4、UMa-NLOS、75–600 m、弱 γ0~0.05、c_min 绑定）→ p_c*→0、RSMA+≈SDMA、NOMA 崩塌；Zhao 设置（K=4/M=8、128.1+37.6·lg d、50–500 m、弱 γ0 中位 23 dB、c_min 松）→ p_c*≈0.9–0.95、RSMA 显著最高、NOMA 与 SDMA 同量级互有胜负。Default 点 NOMA 略低于 SDMA 还有一层 NOMA 自己的 ρ/a 编码损失（统一 ρ 诊断即可恢复 NOMA 第二）。**因此 "p_c→0" 不是普适现象，而是低 SNR/弱用户/功率&压缩稀缺 regime 的产物；Zhao 原设置下确实能复现 "RSMA 最高" 和多数定性趋势，但 NOMA>SDMA 只在 6/21 点成立（低 p0、B=5、低噪声、高 Pmax），完整 "RSMA+ > NOMA > SDMA" 只在 5/21 点（默认点不成立）。**

---

## 7. 复现与关键产物

```powershell
cd E:\Graduation_project\mid-term\code
$env:PYTHONIOENCODING='utf-8'
# 全量：4 扫描 + 宽 pc 诊断 + γ0/剖面诊断 + summary（10 workers 约 104 s）
& 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe' scripts\zhao_orig_repro.py --workers 10
# smoke（1 seed×1 ep，p0）
& 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe' scripts\zhao_orig_repro.py --scans p0 --seeds 1 --episodes 1 --workers 1 --no-wide-diag --tag zhao_orig_setting_smoke
```

- 主表：`results/zhao_orig_setting/sweep_{p0,pmax,bandwidth,noise}.csv`；明细 `*_per_seed.csv`、`*_summary.csv`。
- 自动汇总：`results/zhao_orig_setting/summary.md`、`summary.json`（含 setting、protocol、default_ranking、gamma0、pc_profile、wide 诊断、DDPG 探测、consistency）。
- 诊断：`boundary_pc_choice.csv`、`gamma0_per_episode.csv`、`gamma0_summary.json`、`pc_profile_default.csv`、`pc_profile_default_summary.json`、`wide_pc_diag*.csv/json`、`noma_uniform_rho_diag.csv`、`paired_tests.csv`、`default_consistency.json`、`ddpg_probe.json`、`run_log.txt`。
- 全部默认点跨扫描 max_abs_diff=0.0；每点 `n_steps=480`；DDPG 未包含（5 线/点）。
