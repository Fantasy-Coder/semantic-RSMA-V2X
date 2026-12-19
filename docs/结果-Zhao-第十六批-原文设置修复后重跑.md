# 结果-Zhao-第十六批：原文 §IV 设置下**修复后实现**重跑（标量 MRT 五线 + W-opt 公平对照 + 真-h MRT-realized）

> 2026-12-19。本轮只新建 `code/scripts/zhao_orig_fixed.py`、落盘 `code/results/zhao_orig_fixed/` 与本文件；未改 `src/zhao.py`、`src/zhao_env.py`、`src/zhao_sca.py`、`src/zhao_beam*.py`、`src/zhao_baselines.py`、`src/zhao_rsmaplus.py` 等既有文件；**未 commit**。
> 权威口径：`docs/Zhao2025-精读-可执行规格.md`（§3.4 V1/V4/V6/V7；§3.3 Fig.6–9）。旧口径对照：`docs/结果-Zhao-第八批-Zhao原设置复现.md`（已从工作树删除，本文引用 git `33426ff` 版本；下文简称"第八批"）。
> 只跑了**标量 MRT** 的 p0/Pmax/B/noise 扫描（修复后策略，480 步/点/线）；未跑 Fig.10、未跑 SCA/Algorithm 3、未跑 DDPG。

---

## 0. 一句话结论（诚实版）

1. **修复编码后，默认点（K=4、M=8、30 dBm、10 MHz、p0=0.005 W、noise×1）的标量 MRT 五线排序变为：`PSCom-RSMA+ 50.7509 > PSCom-RSMA(0.2) 35.3582 > PSCom-NOMA 30.8200 > PSCom-SDMA 29.4474 > Non-semantic-RSMA 9.8480`（×10⁷ bps；均值 ± seed std；480 步；全部 `c_min_ok=1.0000`）。** 也就是 **`RSMA+ > NOMA > SDMA` 在标量 MRT 口径下首次复现**（NOMA 比 SDMA 高 **+4.66%**，4/4 seed 同向；seed 级配对 p=0.090，边缘不显著）。**但** RSMA+ 比 NOMA 高 **+64.7%**，不是"略低/slight lag"量级；只有 NOMA–SDMA 的 4.66% 算"紧随"。
2. **修复的收益完全来自编码/候选集，不来自模型**：新规划值（未编码）与第八批几乎逐位相同（RSMA+ 50.8017 vs 50.6649；RSMA(0.2) 35.3937 vs 35.394；SDMA 29.4770 vs 29.477；NOMA 30.9582 vs 30.958；NonSem 9.8480 vs 9.848），但 enc→env 保留率从第八批的 71.0% / 87.5% / 87.55% / 80.8% / 100% 提升到 **99.90% / 99.90% / 99.90% / 99.54% / 100%**。旧"SDMA > NOMA（NOMA 第四）"确系 `±3` clip 下 NOMA 非均匀 ρ + `a` one-hot 泄漏造成的编码伪象。
3. **W-opt 公平对照（同 h、各方案自己的 ρ、同 P_tx，4×300）推翻了标量排序**：`RSMA+ W-opt 1286.62 ≈ SDMA W-opt 1279.70（仅 +0.54%，254/480 拍 RSMA+ 更高；median ratio 1.0000）>> NOMA W-opt 295.94（SDMA 的 0.231×，−76.9%）`。**W-opt 口径 V6（RSMA > NOMA > SDMA）FAIL**。W-opt 下 RSMA+ 的平均公共功率占比只有 **0.71%**（median 0），解几乎退化为 SDMA；NOMA 单公共波束的 W-opt 仅 295.94 Mbps（甚至低于自身标量 309.58，0.956×）。
4. **真-h MRT-realized（同 h、同 ρ、同 P_tx；不做 W-opt）**：`RSMA+ 364.37 > RSMA(0.2) 322.58 ≈ SDMA 320.61 > NOMA 224.26` Mbps。**NOMA 掉到 SDMA 之下（−30.1%）**；RSMA+ 仍最高（+13.6% vs SDMA）。真-h 口径下"RSMA 最高"成立，但 **"NOMA 略低、SDMA 紧随"FAIL**。
5. **V6 判定**：默认点**标量 MRT** 的排序 **PASS**（RSMA+ 最高、NOMA 次之、SDMA 紧随）；但 (a) 跨 Fig.8 的 B 扫描只在 **B=5、10 MHz（2/4）** 全序成立，B=20/40 MHz 是 SDMA > NOMA；(b) **W-opt 口径 FAIL**；(c) **真-h MRT-realized 口径 FAIL**。因此**不能写"V6 复现成功"**，只能写"标量 MRT 默认点排序复现；对 W 优化/真实信道不稳健"。
6. **V7 判定：PASS**（修复后标量 MRT 的噪声扫描）。noise×0.5→×4：所有线随噪声↓；RSMA+/SDMA 由 **1.848× → 1.723× → 1.604× → 1.490×**（绝对差 25.19→21.30→17.51→13.87 ×10⁷），"高噪声时 RSMA 对 SDMA 的优势收窄"成立。
7. **RSMA+ 最高是稳健的**：修复后标量 MRT 全部 **20 个 PSCom 可行扫描点**（p0 6 点、Pmax 15–40 dBm 6 点、B 4 点、noise 4 点）RSMA+ 都是第一；W-opt 下 RSMA+ 与 SDMA 打平（仍并列最高）；真-h MRT-realized 下 RSMA+ 也最高。**"NOMA 紧随"只在标量 MRT 的少数点成立，不稳健。**

---

## 1. 本轮新增产物与口径

### 1.1 新增文件

| 文件 | 内容 |
|---|---|
| `code/scripts/zhao_orig_fixed.py` | **新**：本轮 runner。A) prep（480 步 γ0/h/各方案规划值、ρ、p_c）；B) rollout（修复后 5 条标量 MRT 策略实际在 env 里跑 480 步）；C) W-opt（3 方案 × 480 步，并行）；D) summarize；E) 可选标量扫描；F) 8×600 预算核对；E2) RSMA(0.2) 真-h MRT-realized。 |
| `code/results/zhao_orig_fixed/cache.npz` | 480 步的 γ0、h（4×8 complex）、各方案 ρ、p_c、规划 Σc；W-opt 与 MRT-realized 都由同一 cache 取 h/ρ。 |
| `.../scalar_mrt_steps.csv` / `scalar_mrt_per_seed.csv` / `scalar_mrt_summary.csv` | 标量 MRT 五线主表：每步明细、每 seed、汇总（含 seed std、c_min_ok、reward、power、p_comp share）。 |
| `.../scalar_planning_summary.csv` / `scalar_mrt_retention.csv` | 规划值汇总、env 实现/规划保留率。 |
| `.../rsmaplus_pc_choice.csv/json` | RSMA+ 480 拍选中 p_c 计数（24 点网格）、回退数。 |
| `.../bench.csv`（1440 行 = 3 方法 × 480） | W-opt / MRT-realized 每步：scalar、mrt_realized、wopt、可行性、min c、p_c、功率、repair、耗时、NOMA 的 ρ 坐标搜索结果。 |
| `.../summary.csv` / `paired_diff.csv` / `summary_by_seed.csv` / `scheme_compare.csv` / `paired_tests.csv` | W-opt 汇总、配对差、按 seed、方案间对比（480 步配对）、seed 级配对 t（n=4）。 |
| `.../budget_check.csv` / `budget_info.json` | 4×300 对照 8×600：均匀抽 8 步 × 3 方案。 |
| `.../mrt_realized_rsma02_steps.csv` / `_summary.json` | 补：PSCom-RSMA(0.2) 的真-h MRT-realized（同 h/ρ/P_tx）。 |
| `.../sweep_{p0,pmax,bandwidth,noise}{,_summary,_per_seed,_ranking}.csv`、`scan_info.json`、`scan_default_consistency.json` | 修复后标量 MRT 的 4 类扫描（每点 480 步 × 5 线），用于 Fig.6–9 / V5 / V6 / V7 判断。 |
| `.../prep_info.json`、`rollout_info.json`、`gamma0_summary.json`、`gamma0_per_episode.csv`、`summary.md`、`summary.json` | 设置、sanity、γ0 分布、自动汇总。 |
| `docs/结果-Zhao-第十六批-原文设置修复后重跑.md` | 本文件。 |

### 1.2 设置（与第八批相同；原文未给的仍是"本文设定"）

| 项 | 取值 | 来源 |
|---|---|---|
| K / M | **4 / 8** | Zhao §IV（规格 §3.1；L1152–1153） |
| Pmax / B | **30 dBm = 1 W / 10 MHz** | 原文 L1156–1158 |
| 路损 / 阴影 | **128.1 + 37.6·log10(d_km) dB / N(0, 4 dB)** | 原文 L1154–1156 |
| 用户距离 | **d ~ U(50, 500) m**，角度 U(0, 2π) | **本文设定**（原文未给） |
| 噪声 | cfg：N0=−174 dBm/Hz、NF=7 dB ⇒ n0=1.995e−20 W/Hz；B=10 MHz 时 N0B=1.995e−13 W | 与既有环境一致（原文未给） |
| γ0（标量 MRT 基准） | **γ0_k = P·M/(PL_k·N0·B)**，P=1 W 独占全带；**M=8 的阵增益已在 γ0 里** | `src/zhao_channel.py::snr_linear`；本轮 `ZhaoParams(M=8)`，与 `env.p.M=8` 一致 |
| 小尺度/波束 | 标量 MRT：等私有功率、`interference_exact=True`（干扰按 1/M 期望）；真-h / W-opt：`h_k=sqrt(γ0_k)·u_k/‖u_k‖`，u_k~CN(0,I_8)，**每拍独立抽** | 本文实现（Zhao 用 SCA 波束，未照抄） |
| 移动性 | 静态 block fading：episode 内 γ0 不变；`reset(K, speed=0)` 忽略 speed | 本文设定（原文未提） |
| 语义参数 | 沿用 `ZhaoParams` 默认：**p0=0.005 W、c_min=2×10⁵ bps、ρ_min=0.25、C=(1,.70,.40,.25)、A=(−1,−3,−6)** ⇒ f(0.25)=3.1、f(1)=1；p_comp=p0·Σf(ρ) | 原文只说 "same parameters as in [23]"；**这些是本文设定** |
| 协议 | seeds **2000–2003** × 4 episode × 30 step = **480 步/方案**；每 seed 新建 env；`repair_cmin=True`；episode 内连续 step | 与第八批/`zhao_sweep_zhao` 同机制 |

**γ0 含 M=8 的核对**：`ZhaoChannel.snr_linear(1.0)` 用 `p*n_ant/(PL_lin*noise_total)`，`n_ant=ZHAO_M=8`；`env.p.M=8`；本轮所有标量 solver / W-opt 均用 `ZhaoParams(M=8)`。因此标量 `rsma_rates` 的干扰 1/M 与 γ0 的阵增益 M 同源，不会出现"γ0 用 8、干扰用 4"的错配。h 的 sanity：`‖h_k‖²/γ0_k` 最大相对误差 **6.66e−16**；非目标 MRT 交叉干扰 `E|h_k^H u_i|²/γ0_k` 实测 **0.12247**（std 0.1106；理论 1/M=0.125）——与 `interference_exact=True` 一致。

**γ0 分布（与第八批逐位一致，`gamma0_summary.json`；64 个用户抽 / 16 次 episode 最小）**：全部用户 dB：min 14.25、p5 19.43、p25 25.40、**p50 31.74**、p75 39.71、p95 48.74、max 59.82；每 episode 最弱用户：min 14.25、p5 16.17、p50 **23.25**、p95 32.77。**c_min=0.2 Mbps 全程松约束**（所有 480 步、所有 5 线 `c_min_ok=1.0000`，没有回退/不可行）。γ0 与 cache 的 episode 首拍对齐误差 **0.0 dB**；rollout 与 cache 的逐拍 γ0_min 对齐误差 **0.0**。

### 1.3 "修复后实现"到底修了什么

1. `src/zhao_env.py::decode_action`：动作 logit clip **±3 → ±8**（可表示 ρ 从 [0.28557, 0.96443] 扩到 [0.25025, 0.99975]、`a_frac` 的 one-hot 泄漏从 3.7% 降到 0.034%）。
2. `src/zhao_rsmaplus.py::PSComRSMAPlusPolicy`：p_c 候选 **24 点** `{0, .05, .10, .20, .30, .40, .45, .50, .55, .60, .65, .70, .75, .80, .85, .90, .95, .97, .98, .99, .995, .998, .999, 1.0}`；**含 0/1 端点**（选中端点时 pin env.rho_c_min/max=target±1e−4，精确解码）。本轮用的就是它（不是旧的 `BoundaryPolicy`——后者只 pin pc=0，对 24 点网格的 pc=1 会解成 0.999665）。
3. SDMA / NOMA / NonSem 仍走 `zhao_baselines.py` + 同一个 `_encode_solver_action`；clip ±8 后 NOMA 的非均匀 ρ (`[0.7,0.7,0.7,0.25]`) 与 `a` 的集中分配都能精确表达。
4. 主表 = **env 实际 rollout**（解码后）；同时保留 solver **规划值**做 retention 对照。W-opt / 真-h 用同一 `ZhaoParams(M=8)`、同一 h、同方案自己的 ρ、同一 P_tx。

---

## 2. 标量 MRT 五线主表（480 步，env rollout）

**表 2-1　Σc（均值 ± seed std，n=4 seeds；每 seed 120 步；单位 ×10⁷ bps）**

| 排名 | 策略 | Σc (×10⁷ bps) | Σc (bps) | c_min_ok | reward | p_comp share |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **PSCom-RSMA+**（24 点 p_c 网格） | **50.7509 ± 1.0889** | 507,508,753 | 1.0000 | +3.8360 | 6.20% |
| 2 | PSCom-RSMA(0.2)（固定 p_c=0.2） | 35.3582 ± 0.2824 | 353,581,655 | 1.0000 | +2.3769 | 6.20% |
| 3 | **PSCom-NOMA** | 30.8200 ± 1.2097 | 308,200,235 | 1.0000 | +1.9296 | 3.50% |
| 4 | **PSCom-SDMA** | 29.4474 ± 0.1410 | 294,473,588 | 1.0000 | +1.8130 | 6.20% |
| 5 | Non-semantic-RSMA | 9.8480 ± 0.0941 | 98,479,960 | 1.0000 | −0.0596 | 0.00% |

- `c_min_ok` 五线均 **480/480 = 1.0000**；`reward` = Σc/Σc_Even − 1（c_scale=Even 基准，跨线同口径）。
- **排序：RSMA+ > RSMA(0.2) > NOMA > SDMA > Non-semantic**。
- **RSMA+ > NOMA > SDMA 全序成立**：NOMA 比 SDMA 高 **+4.66%**；RSMA+ 比 NOMA 高 **+64.67%**、比 SDMA 高 **+72.34%**。
- P_comp / P_tx（由各方案 ρ 决定，标量/MRT-realized/W-opt 对同一方案逐拍相同）：RSMA+、RSMA(0.2)、SDMA 均 ρ=0.25 ⇒ p_comp=0.062 W（6.20%），**P_tx=0.938 W**；NOMA ρ=[0.7,0.7,0.7,0.25] ⇒ p_comp=0.035 W（3.50%），**P_tx=0.965 W**；NonSem p_comp=0，P_tx=1.0 W。三者 W-opt 后的平均总功率 `power_used` 均 1.000 W。

**表 2-2　每 seed 均值（×10⁷ bps；480=4×120）**

| seed | PSCom-RSMA+ | PSCom-RSMA(0.2) | PSCom-NOMA | PSCom-SDMA | Non-semantic-RSMA |
|---:|---:|---:|---:|---:|---:|
| 2000 | 49.4981 | 35.1381 | 29.5779 | 29.3426 | 9.7753 |
| 2001 | 50.1805 | 35.0903 | 30.3511 | 29.3106 | 9.7583 |
| 2002 | 51.6823 | 35.5943 | 32.4381 | 29.5490 | 9.9280 |
| 2003 | 51.6425 | 35.6099 | 30.9130 | 29.5874 | 9.9304 |
| **均值±std** | **50.7509 ± 1.0889** | 35.3582 ± 0.2824 | 30.8200 ± 1.2097 | 29.4474 ± 0.1410 | 9.8480 ± 0.0941 |

NOMA 的 seed 间 std 最大（±1.21×10⁷，12.1 Mbps），因为它由每 episode 最弱用户 γ0_min 决定；SDMA 最稳（±0.14×10⁷）。

**表 2-3　seed 级配对 t（n=4 seeds, df=3；`paired_tests.csv`）**

| 对照 | 差值 mean (×10⁷) | 相对 | t | p（未校正） | 判断 |
|---|---:|---:|---:|---:|---|
| RSMA+ − NOMA | +19.9309 | **+64.67%** | 65.25 | 7.9e−6 | 显著高 |
| RSMA+ − SDMA | +21.3035 | **+72.34%** | 44.43 | 2.5e−5 | 显著高 |
| **NOMA − SDMA** | **+1.3727** | **+4.66%** | **2.47** | **0.090** | **4/4 seed 同向，边缘不显著** |
| RSMA+ − RSMA(0.2) | +15.3927 | +43.53% | 37.23 | 4.3e−5 | 显著高 |
| RSMA+ − NonSem | +40.9029 | +415.34% | 81.76 | 4.0e−6 | 显著高 |
| RSMA(0.2) − SDMA | +5.9108 | +20.07% | 82.88 | 3.9e−6 | 显著高 |
| RSMA(0.2) − NOMA | +4.5381 | +14.72% | 9.05 | 0.0029 | 显著高 |

**RSMA+ 的 p_c 选择（`rsmaplus_pc_choice.json`；480 拍）**：`{0.85: 60, 0.90: 90, 0.95: 150, 0.97: 60, 0.98: 60, 0.99: 30, 0.995: 30}`；均值 **0.9397**；**回退 0 拍、每拍 24/24 候选可行**；**pc=0 与 pc=1 均 0 拍被选中**（网格含端点但最优点在 0.85–0.995）。ρ：RSMA+ / RSMA(0.2) / SDMA 全 480 拍 = 0.25；NOMA 全 480 拍 = `[0.7,0.7,0.7,0.25]`；NonSem = 1.0。

**表 2-4　规划值（solver 未编码）→ env 实现保留率（`scalar_mrt_retention.csv`）**

| 策略 | 规划均值 (×10⁷) | 实现均值 (×10⁷) | 保留率 mean | min | max |
|---|---:|---:|---:|---:|---:|
| PSCom-RSMA+ | 50.8017 | 50.7509 | **0.99900** | 0.9990 | 0.9990 |
| PSCom-RSMA(0.2) | 35.3937 | 35.3582 | **0.99900** | 0.9990 | 0.9990 |
| PSCom-SDMA | 29.4770 | 29.4474 | **0.99900** | 0.9990 | 0.9990 |
| PSCom-NOMA | 30.9582 | 30.8200 | **0.99535** | 0.9933 | 0.9966 |
| Non-semantic-RSMA | 9.8480 | 9.8480 | **1.00000** | 1.0000 | 1.0000 |

保留率 0.99900 = 0.25/0.250251（ρ=0.25 经 ±8 clip 解成 0.250251）；RSMA+/RSMA(0.2)/SDMA 完全由这一项决定。NOMA 的 0.99535 来自 `a` 的 logit ±8 仍把 0.7 用户上的 `a_lo` 与剩余分配留了少量泄漏（0.46%），已远好于旧口径的 19.2% 损失。

---

## 3. 与旧口径（第八批，git `33426ff`）对照

**表 3-1　默认点标量 MRT 五线：旧（±3/13 点/宽 0–0.5 主 + 宽诊断）vs 新（±8/24 点）**

| 策略 | 第八批主表 (×10⁷) | 本轮主表 (×10⁷) | 变化 | 第八批规划 (×10⁷) | 本轮规划 (×10⁷) | 旧保留率 | 新保留率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PSCom-RSMA+ | 35.9705 ± 0.4035 | **50.7509 ± 1.0889** | **+41.09%** | 50.6649（剖面最优） | 50.8017（24 点网格） | 71.0% | **99.90%** |
| PSCom-RSMA(0.2) | 30.9885 ± 0.2466 | **35.3582 ± 0.2824** | **+14.10%** | 35.394 | 35.3937 | 87.55% | **99.90%** |
| PSCom-SDMA | 25.8073 ± 0.1231 | **29.4474 ± 0.1410** | **+14.10%** | 29.477 | 29.4770 | 87.55% | **99.90%** |
| PSCom-NOMA | 25.0253 ± 0.9785 | **30.8200 ± 1.2097** | **+23.16%** | 30.958 | 30.9582 | 80.8% | **99.54%** |
| Non-semantic-RSMA | 9.8480 ± 0.0941 | 9.8480 ± 0.0941 | 0.00% | 9.848 | 9.8480 | 100% | 100% |

- **旧排序**：RSMA+ > RSMA(0.2) > **SDMA > NOMA** > NonSem（NOMA 低 SDMA 3.0%，p=0.178）；旧结论"RSMA 最高复现，但 NOMA 第二没复现"。
- **新排序**：RSMA+ > RSMA(0.2) > **NOMA > SDMA** > NonSem（NOMA 高 SDMA 4.66%，p=0.090）。**旧"NOMA 第四"确系编码伪象，本轮修复后消失。**
- **规划值几乎逐位相同**（RSMA+ 的 +0.27% 差异只因 24 点网格更密，最优 pc 0.9397 落在 0.95 附近）。因此差异**全部**来自：① `±3→±8`（ρ/a 可精确表达）；② p_c 网格从旧主 `{0,.05,...,.5}` 扩到 24 点（含 0.85–1.0）。第八批"宽 p_c 诊断"（pc∈{0,.05,…,0.95} + pin 映射，但仍是 ±3 ρ）给 43.8121×10⁷ = 规划的 86.5%；本轮 50.7509×10⁷ = 规划的 99.9%，比旧宽诊断再高 **+15.84%**。
- **旧 ρ/p_c 行为 vs 新**：旧主 RSMA+ 在默认点 480/480 选 pc=0.50（网格顶格，pc=0 选 0 拍）；旧宽诊断选 0.95 330/480、0.90 90/480。新 24 点网格分布 0.85–0.995（均值 0.9397，见 §2）；旧 NOMA 规划虽 30.958 但实现 25.025（80.8%），新 NOMA 实现 30.820（99.54%）。
- **旧 Fig.7 40 dBm 的 NOMA 反超 RSMA+ 消失**：新 Pmax=10 W 时 RSMA+ 64.59 > NOMA 44.43 > RSMA(0.2) 36.20 > SDMA 29.91 > NonSem 10.13（×10⁷）；因为 24 点网格含 0.97–1.0，RSMA+ 可把 pc 推到近 NOMA 端并叠私有流。旧 40 dBm 的"NOMA > RSMA+"是 pc 网格上限 0.5 的截断假象。
- **旧 Fig.8 只有 B=5 全序；新 B=5、10 全序（2/4）**，B=20/40 仍是 SDMA > NOMA（见 §6）。
- 第八批**没有 W-opt**（明确写"MRT 等功率、不做 SCA 波束优化"）；本轮补了 W-opt 与真-h MRT-realized，见 §4–5。

---

## 4. W-opt 公平对照（同 h / 同 ρ（各方案自己的）/ 同 P_tx；4×300）

### 4.1 做法与公平性

- 复用 `zhao_beam_fair.py` 的同一套优化器接口与预算：**4 restarts × 300 Adam**（1 个 MRT 初值 + 3 个复高斯随机方向；lr=0.02 余弦退火到 0.0004；pen=300；全起点不可行才用 20× 罚权 repair 一轮）；返回的对外数字由 numpy 精确重算。本轮 **repair 全部 0 次**（3 方案 × 480 步全部首轮即可行）。
- 调用：RSMA+ → `zhao_beam.optimize(g, rho, rho_c=pc_selected, params=ZhaoParams(M=8), h=h, ...)`；SDMA → `zhao_beam_baselines.optimize_sdma(...)`；NOMA → `zhao_beam_baselines.optimize_noma(...)`（+ `noma_rho_coord` 免费诊断）。**同一 h、同一 `ZhaoParams(M=8)`**。
- **同 h**：每拍 h 由 `make_channel(g0, rng=h_rng, M=8)` 生成；`h_rng = default_rng(20261218 + seed*100 + ep)`，每 seed/ep 一个独立流，30 拍各抽一次（480 个不同 h 实现）；`opt_seed = 1000 + seed*100 + ep + 100000*t`（与 fair 脚本同式）。γ0 序列与标量表 rollout 逐拍一致（对齐误差 0.0）。
- **同 ρ**：RSMA+ 用 24 点网格选出的 ρ（全为 0.25）与该拍选中的 pc（0.85–0.995）；SDMA 用 `solve_sdma` 的 ρ=0.25；NOMA 用 `solve_noma` 的 ρ=`[0.7,0.7,0.7,0.25]`。RSMA(0.2) 的 W-opt 未做（lead 只要求 RSMA+/SDMA/NOMA；其真-h MRT-realized 补在 §5）。
- **同 P_tx**：对同一方案，标量 MRT / MRT-realized / W-opt 都使用 `P_tx = Pmax − p_comp(ρ)`（W-opt forward 内把总发射功率归一化到该值，严格满足功率约束）。跨方案因各自 ρ 不同，P_tx 为 0.938 W（RSMA+/SDMA）或 0.965 W（NOMA）；这是"各自自己的 ρ"的必然结果（与 `zhao_beam_fair.py` 同口径）。
- 耗时：12 workers、chunk 20，全部 1440 行 **77.4 s**；平均每步 W-opt 时间 RSMA+ 0.728 s、SDMA 0.489 s、NOMA 0.455 s。

### 4.2 表 4-1　W-opt / 真-h MRT-realized 总表（Mbps；W-opt 与 MRT-realized 为 480 步均值 ± seed std，n=4）

| 方案 | 标量 MRT（规划） | 标量 MRT（rollout） | 真-h MRT-realized | **W-opt (4×300)** | W-opt / MRT-realized | W-opt / 标量规划 | feasible | c_min_ok | repair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PSCom-RSMA+** | 508.02 | 507.51 | **364.37 ± 7.96** | **1286.62 ± 22.86** | 3.531× | 2.533× | 1.000 | 1.000 | 0 |
| PSCom-RSMA(0.2) | 353.94 | 353.58 | **322.58 ± 4.24** | —（未做） | — | — | — | — | — |
| **PSCom-SDMA** | 294.77 | 294.47 | **320.61 ± 4.29** | **1279.70 ± 26.13** | 3.991× | 4.341× | 1.000 | 1.000 | 0 |
| **PSCom-NOMA** | 309.58 | 308.20 | **224.26 ± 9.76** | **295.94 ± 10.42** | 1.320× | 0.956× | 1.000 | 1.000 | 0 |

- W-opt 的均值±std 为 **seed std**（4 个 seed 均值之 std）；步级 std（跨 480 拍）分别为 217.72 / 219.82 / 63.12 Mbps（`summary.csv` 的 `wopt_std_bps`）。
- 三方案 W-opt `feasible` 与 `c_min_ok` 均 **480/480**；`power_used` 均值 1.000 W（用满功率）；`wopt_min_c` 均 ≥ c_min=0.2 Mbps。NOMA 的 `noma_rho_coord` 结果与固定 ρ 完全相同（295.94；ρ 仍 `[0.7,0.7,0.7,0.25]` 480/480）。
- **W-opt 排序：RSMA+ 1286.62 ≈ SDMA 1279.70 >> NOMA 295.94**。**RSMA+ 仅高 SDMA +0.54%**；**NOMA 只有 SDMA 的 23.1%（−76.9%）**。

### 4.3 表 4-2　W-opt 方案间对比（480 步配对）与 seed 级配对 t

| 对比 | W-opt 均值比 / 差% | W-opt a 更高步数 | 标量规划比 / 差% | MRT-realized 比 / 差% | seed 级配对 t（W-opt） | p |
|---|---:|---:|---:|---:|---:|---:|
| RSMA+ vs SDMA | 1.0054× / **+0.54%** | **254 / 480** | 1.723× / +72.34% | 1.136× / +13.65% | 4.21 | **0.024** |
| RSMA+ vs NOMA | 4.348× / **+334.8%** | 480 / 480 | 1.641× / +64.10% | 1.625× / +62.48% | 62.22 | 9.1e−6 |
| NOMA vs SDMA | 0.231× / **−76.9%** | 0 / 480 | 1.050× / +5.02% | 0.699× / −30.05% | −56.11 | 1.2e−5 |

- **RSMA+ vs SDMA 是"打平"而不是"显著高"**：均值差 +6.92 Mbps（+0.54%）；逐拍比值中位数 **1.0000**、p5 0.9941、p95 1.0625、min 0.9211、max 1.4176；步级配对 t=3.83、p=1.5e−4，但效应量只有 0.54%。seed 级 4 个 seed 全部 RSMA+ 略高（+5.01、+4.14、+11.51、+7.04 Mbps），t=4.21、p=0.024。
- **预算核对（`budget_check.csv`，均匀抽 8 步 = step 0,68,137,205,274,342,411,479；4×300 → 8×600）**：full/recorded 均值 RSMA+ **1.0032**（min 1.0000，max 1.0143）、SDMA **1.0137**（min 1.0002，max 1.0869）、NOMA **1.0001**（max 1.0005）。8 个抽样步上 4×300 的 RSMA+/SDMA = 1323.61/1292.93 = +2.37%，8×600 = 1327.83/1309.32 = **+1.41%**（step 0 的 SDMA 从 1136.29 升到 1234.99 是主要差异；其余步差 <0.2%）。**结论：RSMA+ 与 SDMA 的 W-opt 差距在预算噪声内，应报"打平"；加大预算不会恢复"NOMA 紧随"。** 4×300 对 SDMA 略低估（约 1%/8 步抽样均值 1.4%），对 NOMA 几乎无影响。
- **W-opt 下的功率分配（重要机制）**：RSMA+ 的公共功率占比均值 **0.71%**（median 0.0000；p95 4.89%；max 19.4%；<1% 的拍 **417/480**，<5% 的拍 456/480；没有一拍正好 0）。即 **W-opt 把 RSMA+ 的公共流几乎关掉**，解退化为"SDMA + 极小公共流"，所以 RSMA+ ≈ SDMA。作为对照，标量 MRT 的 RSMA+ 选的是 pc≈0.94（公共功率 0.88 W）。SDMA 没有公共流；NOMA 的公共功率占比恒 1.0。
- **NOMA 的 W-opt 为何反而低于标量（0.956×）**：标量 NOMA 假设一个 w0 能对所有 k 同时达到 `|h_k^H w0|² = P_c·γ0_k`（等增益、min 速率=全功率对准最弱用户的 γ0_min），真实 h 下单个 w0 不可能对 4 个独立方向同时对齐；单波束 max-min 的 W-opt 只能到 295.94 Mbps（−4.4% vs 标量 309.58）。W-opt 后 ρ 坐标搜索没有改进（仍是 `[0.7,0.7,0.7,0.25]`），说明 NOMA 的瓶颈是波束自由度而不是 ρ。

### 4.4 表 4-3　W-opt 按 seed（Mbps；`summary_by_seed.csv`）

| seed | RSMA+ W-opt | SDMA W-opt | NOMA W-opt | RSMA+ MRT-realized | SDMA MRT-realized | NOMA MRT-realized |
|---:|---:|---:|---:|---:|---:|---:|
| 2000 | 1298.59 | 1293.58 | 283.43 | 353.10 | 323.30 | 215.50 |
| 2001 | 1308.43 | 1304.29 | 291.44 | 369.92 | 315.00 | 227.90 |
| 2002 | 1255.98 | 1244.47 | 305.86 | 364.41 | 319.59 | 217.26 |
| 2003 | 1283.49 | 1276.45 | 303.04 | 370.04 | 324.55 | 236.37 |
| 均值±std | **1286.62 ± 22.86** | **1279.70 ± 26.13** | **295.94 ± 10.42** | **364.37 ± 7.96** | **320.61 ± 4.29** | **224.26 ± 9.76** |

---

## 5. 真-h MRT-realized 四线对照（同 h、同 ρ、同 P_tx；不做 W-opt）

> 覆盖 4 条 PSCom 线（RSMA+、RSMA(0.2)、SDMA、NOMA）；**Non-semantic-RSMA 不参与**（ρ=1、p_comp=0、无压缩；其标量 9.85×10⁷ 仅作参考，未做 W-opt / 真-h）。W-opt 只做了 RSMA+/SDMA/NOMA 三方案；RSMA(0.2) 的 MRT-realized 由 `mrt_realized_rsma02_steps.csv` 单独补算。

**表 5-1**（Mbps；480 步均值 ± seed std；全部 feasible=1.0、c_min_ok=1.0）

| 策略 | 标量 MRT rollout | 真-h MRT-realized | realized / scalar | 相对排序 |
|---|---:|---:|---:|---|
| **PSCom-RSMA+** | 507.51 | **364.37 ± 7.96** | **0.717×（−28.3%）** | 1 |
| PSCom-RSMA(0.2) | 353.58 | **322.58 ± 4.24** | **0.911×（−8.9%）** | 2（与 SDMA 几乎并列） |
| PSCom-SDMA | 294.47 | **320.61 ± 4.29** | **1.088×（+8.8%）** | 2（与 RSMA(0.2) 差 +0.61%） |
| PSCom-NOMA | 308.20 | **224.26 ± 9.76** | **0.724×（−27.6%）** | 4（−30.1% vs SDMA） |

- **真-h MRT-realized 排序：`RSMA+ 364.37 > RSMA(0.2) 322.58 ≈ SDMA 320.61 > NOMA 224.26`**。
- **RSMA 最高成立**（RSMA+ 比 SDMA +13.65%，seed 级 t=8.43 p=0.0035；比 NOMA +62.48%）。
- **NOMA 低于 SDMA −30.05%**；RSMA(0.2) 与 SDMA 只差 +0.61% → "NOMA 略低、SDMA 紧随"**不成立**。
- 解释：标量模型的公共流速率 `r_c = B log2(1 + p_c γ0/(Σp_k γ0/M +1))` 隐含"一个 w0 对所有 k 同时达到 `|h_k^H w0|²=p_c γ0_k`"；真实 h 下 w0 只能 MRT 对准一个用户，公共流 `r_0c=min_k r_k^c` 被其他用户拖垮。NOMA 的 `r_p=0`、全部速率靠 `r_0c`，损失最大（−27.6%）；RSMA+ 的私有流仍在（+公共流残余）所以realized 364.37；SDMA 无公共流，标量 1/M 期望与真-h MRT 的随机干扰同量级（Jensen：E log2(1+S/I) ≥ log2(1+S/E I)，+8.8% 来自随机干扰的凸性与 1/M 样本均值 0.1225<0.125）；RSMA(0.2) 里 p_c=0.2 小，公共流占比低，故 −8.9%。

---

## 6. 逐条对照原文 Fig.6–9（修复后标量 MRT 扫描；480 步/点/线）与 V6 / V7

> 扫描用同一修复后 5 条策略（`_make_policy` → `PSComRSMAPlusPolicy` 24 点等），与主表同协议、同 seeds/episodes；4 个扫描的默认点（p0=0.005、Pmax=1 W、B=10 MHz、noise×1）与主表逐位一致（`scan_default_consistency.json`: max_abs_diff=0.0，PASS）。所有点的可行线与不可行线 `c_min_ok` 见表；除 Pmax=10 dBm（PSCom 因 p_comp≥0.035 W>0.01 W 不可行）外，**全部 20 个 PSCom 可行点 × 5 线 c_min_ok=1.0000**。

**表 6-1　Fig.6 对照：p0 扫描（W；Σc ×10⁷ bps，mean ± seed std）**

| p0 (W) | RSMA+ | RSMA(0.2) | SDMA | NOMA | NonSem | 排序（降序） |
|---:|---:|---:|---:|---:|---:|---|
| 0.001 | 51.0626±1.0860 | 35.4006±0.2716 | 29.4711±0.1354 | 31.1673±1.2101 | 9.8480±0.0941 | R+ > R(0.2) > NOMA > SDMA > NS |
| 0.002 | 50.9864±1.0866 | 35.3903±0.2742 | 29.4654±0.1367 | 31.0951±1.2099 | 9.8480±0.0941 | 同上 |
| **0.005** | **50.7509±1.0889** | 35.3582±0.2824 | 29.4474±0.1410 | 30.8200±1.2097 | 9.8480±0.0941 | 同上 |
| 0.01 | 50.3406±1.0973 | 35.2991±0.2972 | 29.4142±0.1487 | 30.6090±1.2090 | 9.8480±0.0941 | 同上 |
| 0.02 | 49.4179±1.0952 | 35.1551±0.3319 | 29.3332±0.1669 | 30.1375±1.2078 | 9.8480±0.0941 | 同上 |
| 0.05 | 45.2161±1.1151 | 34.2661±0.5077 | 28.8230±0.2632 | 28.8046±1.2024 | 9.8480±0.0941 | R+ > R(0.2) > SDMA ≈ NOMA > NS |

- **原文 Fig.6**（L1170–1186）：两 PSCom 线随 p0↑ 而降；NonSem 不变且始终最低；**PSCom-RSMA > PSCom-SDMA**。
- 观测：RSMA+ 随 p0 降 **−11.45%**（51.06→45.22），RSMA(0.2) −3.21%、SDMA −2.20%、NOMA −7.58%；**NonSem 恒 9.8480 且 6/6 点最低**；**RSMA+ > SDMA 6/6**（+73.3%→+56.9%）。**Fig.6：PASS**（RSMA 高于 SDMA、NonSem 平且最低、PSCom 随 p0 降的方向均成立；NOMA 在 p0≤0.02 也高于 SDMA，p0=0.05 与 SDMA 打平）。

**表 6-2　Fig.7 对照：Pmax 扫描（1 W=30 dBm；×10⁷ bps）**

| Pmax (dBm / W) | RSMA+ | RSMA(0.2) | SDMA | NOMA | NonSem | c_min_ok（PSCom / NS） |
|---:|---:|---:|---:|---:|---:|---|
| 10 / 0.01 | 0.0334±0.0268 | 0.0334±0.0268 | 0.1675±0.1324 | 0.0028±0.0014 | 5.2415±0.1317 | **0 / 1**（PSCom 不可行） |
| 15 / 0.0316 | 8.3206±0.3703 | 7.5254±0.1746 | 7.0169±0.1724 | 3.3551±0.4124 | 6.9109±0.1539 | 1 / 1 |
| 20 / 0.1 | 29.9649±0.6958 | 27.0694±0.5830 | 24.2036±0.4096 | 16.0864±1.0256 | 8.3793±0.2316 | 1 / 1 |
| 25 / 0.316 | 42.6598±1.0940 | 33.5118±0.6122 | 28.3781±0.3252 | 23.7766±1.1677 | 9.3506±0.1843 | 1 / 1 |
| **30 / 1** | **50.7509±1.0889** | 35.3582±0.2824 | 29.4474±0.1410 | 30.8200±1.2097 | 9.8480±0.0941 | 1 / 1 |
| 35 / 3.162 | 57.8332±1.0540 | 35.9883±0.1031 | 29.7956±0.0502 | 37.7290±1.2227 | 10.0528±0.0366 | 1 / 1 |
| 40 / 10 | 64.5882±1.0885 | 36.1966±0.0343 | 29.9085±0.0165 | 44.4337±1.2268 | 10.1256±0.0125 | 1 / 1 |

- **原文 Fig.7**（L1187–1207）：全部随 Pmax↑ 而升；NonSem 增长慢于 PSCom；PSCom 可把功率给语义压缩。
- 观测（15→40 dBm）：RSMA+ ×7.76、RSMA(0.2) ×4.81、SDMA ×4.26、NOMA ×13.24、NonSem ×1.465 → **所有线升、PSCom 增长快于 NonSem**；**RSMA+ 在全部 6 个 PSCom 可行点（15–40 dBm）最高**（旧 40 dBm 的 NOMA 反超已消失）。40 dBm 时 NOMA 44.43 > RSMA(0.2) 36.20 > SDMA 29.91，但仍低于 RSMA+ 64.59。**10 dBm：PSCom 全部不可行**（p_comp=0.062/0.035 W > Pmax=0.01 W），只有 NonSem 可行（5.24）——这是本文 p0=0.005 的设定造成，不能当原文数值。**Fig.7：PASS（趋势 + RSMA 最高）；10 dBm 低端不可行是本文设定局限。**

**表 6-3　Fig.8 对照：带宽 B 扫描（MHz；×10⁷ bps）**

| B (MHz) | RSMA+ | RSMA(0.2) | SDMA | NOMA | NonSem | 排序 | RSMA+/SDMA | NOMA/SDMA |
|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 5 | 27.4419±0.5460 | 17.9001±0.0805 | 14.8463±0.0395 | 17.3910±0.6095 | 4.9972±0.0272 | R+ > R(0.2) > **NOMA > SDMA** > NS | +84.84% | **+17.14%** |
| **10** | **50.7509±1.0889** | 35.3582±0.2824 | 29.4474±0.1410 | 30.8200±1.2097 | 9.8480±0.0941 | R+ > R(0.2) > **NOMA > SDMA** > NS | +72.34% | **+4.66%** |
| 20 | 93.0377±2.2479 | 69.1739±0.9028 | 58.0179±0.4630 | 53.9611±2.3831 | 19.1927±0.2945 | R+ > R(0.2) > **SDMA > NOMA** > NS | +60.36% | **−6.99%** |
| 40 | 168.5624±4.3708 | 133.3461±2.5258 | 113.0928±1.3494 | 92.4960±4.6316 | 36.7811±0.8051 | R+ > R(0.2) > **SDMA > NOMA** > NS | +49.05% | **−18.21%** |

- **原文 Fig.8**（L1208–1227）：所有线随 B 近似线性增长；**"PSCom-RSMA consistently ranks as the highest, with PSCom-NOMA exhibiting a slight lag, and PSCom-SDMA following closely behind"**（L1220–1227）。
- 观测：**RSMA+ 4/4 点最高**（+84.8%→+49.0% vs SDMA）；**完整 `RSMA+ > NOMA > SDMA` 只在 B=5、10（2/4）成立**，B=20/40 是 SDMA > NOMA（−7.0%、−18.2%）。增长：B 5→40（×8）：RSMA+ ×6.14（亚线性）、RSMA(0.2) ×7.45、SDMA ×7.62、NOMA ×5.32（明显亚线性）、NonSem ×7.36。**Fig.8：部分 PASS（RSMA 最高、B=5/10 全序）；"consistently" 的 NOMA>SDMA 在 B≥20 不成立、NOMA 非"线性"——V6 在 B 扫描上只有 2/4 PASS。**

**表 6-4　Fig.9 对照：噪声倍数扫描（×默认噪声；×10⁷ bps）**

| noise× | RSMA+ | RSMA(0.2) | SDMA | NOMA | NonSem | RSMA+/SDMA | 绝对差 (×10⁷) | NOMA/SDMA | 排序 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.5 | 54.8838±1.0921 | 35.8001±0.1610 | 29.6926±0.0790 | 34.7910±1.2191 | 9.9944±0.0545 | **1.848×** | 25.19 | +17.17% | R+ > R(0.2) > NOMA > SDMA > NS |
| **1** | 50.7509±1.0889 | 35.3582±0.2824 | 29.4474±0.1410 | 30.8200±1.2097 | 9.8480±0.0941 | **1.723×** | 21.30 | +4.66% | 同上 |
| 2 | 46.5188±1.1240 | 34.5870±0.4514 | 29.0090±0.2315 | 26.8733±1.1915 | 9.5963±0.1473 | **1.604×** | 17.51 | −7.36% | R+ > R(0.2) > SDMA > NOMA > NS |
| 4 | 42.1406±1.0927 | 33.3365±0.6314 | 28.2732±0.3373 | 22.9776±1.1514 | 9.1953±0.2013 | **1.490×** | 13.87 | −18.73% | 同上 |

- **原文 Fig.9**（L1228–1236）：全部随噪声↑而降；**高噪声时 PSCom-RSMA 对 SDMA 的优势收窄，低噪声时更明显**。
- 观测：noise×0.5→×4：RSMA+ −23.22%、RSMA(0.2) −6.88%、SDMA −4.78%、NOMA −33.96%、NonSem −7.99% → **全部降**；**RSMA+/SDMA 1.848×→1.723×→1.604×→1.490×，绝对差 25.19→13.87×10⁷ → 优势随噪声升高单调收窄**。NOMA 对噪声最敏感、SDMA 最钝（干扰受限）。**Fig.9：PASS；V7：PASS。**
- 附注：带宽 B 与噪声倍数都只通过"γ0 ∝ 1/(B·noise)"进入标量模型（B 另乘速率），所以 B=5/10/20/40 与 noise×2/1/0.5/0.25 的 RSMA+/SDMA、NOMA/SDMA 比值逐位相同（见表 6-3/6-4），互为一致性核对。

**表 6-5　Fig.6–9 与 V6/V7 判定汇总**

| 项 | 原文要点（L） | 本轮修复后标量 MRT 观测 | 判断 |
|---|---|---|---|
| Fig.6 p0 | PSCom 随 p0 降；NonSem 平且最低；RSMA > SDMA（L1170–1186） | 三 PSCom 线均降；NonSem 6/6 最低且恒 9.8480；RSMA+ > SDMA 6/6（+73%→+57%） | **PASS** |
| Fig.7 Pmax | 均升；NonSem 增长慢于 PSCom（L1187–1207） | 15–40 dBm 均升；PSCom 增长 ×4.3–13.2 vs NonSem ×1.47；RSMA+ 6/6 可行点最高 | **PASS**（10 dBm PSCom 不可行=本文 p0 设定） |
| Fig.8 B | 均近似线性；RSMA 最高、NOMA 略低、SDMA 紧随（L1208–1227） | RSMA+ 4/4 最高；**完整全序仅 B=5、10（2/4）**；B=20/40 SDMA > NOMA；NOMA 亚线性 ×5.32 | **部分 PASS**（RSMA 最高 PASS；全序 2/4、NOMA 线性 FAIL） |
| Fig.9 noise | 均降；高噪声时 RSMA 对 SDMA 优势收窄（L1228–1236） | 均降；RSMA+/SDMA 1.848→1.490，绝对差 25.19→13.87×10⁷ | **PASS** |
| **V6 排序（默认点，标量 MRT）** | RSMA 最高、NOMA 略低、SDMA 紧随 | `R+ 50.75 > NOMA 30.82 > SDMA 29.45`；NOMA/SDMA +4.66%，4/4 seed 同向（p=.090）；RSMA+ 比 NOMA +64.7% | **PASS（排序）**；"slight"量级不符；p=.090 边缘 |
| **V6 排序（B 扫描，"consistently"）** | 同上，Fig.8 语境 | 全序 B=5/10 成立，B=20/40 不成立（SDMA > NOMA）；RSMA+ 4/4 最高 | **FAIL（consistently）** |
| **V6 排序（W-opt 公平口径）** | 同上 | R+ 1286.62 ≈ SDMA 1279.70（+0.54%）>> NOMA 295.94（−76.9%） | **FAIL** |
| **V6 排序（真-h MRT-realized）** | 同上 | R+ 364.37 > RSMA(0.2) 322.58 ≈ SDMA 320.61 > NOMA 224.26（−30.1%） | **FAIL**（RSMA 最高仍成立） |
| **V7** | 高噪声 → RSMA 对 SDMA 优势收窄（L1228–1236） | RSMA+/SDMA 1.848→1.723→1.604→1.490；绝对差 25.19→13.87×10⁷ | **PASS** |
| Fig.10 | 计算功率占比 vs Σc 凹形（L1237–1262） | 本轮未做 | 未检验 |
| V4 | 三基线 W 都优化、ρ 各自优化 | 本轮 W-opt 与真-h 对照：RSMA+/SDMA/NOMA 同 h、同预算、各自 ρ 与 P_tx；RSMA(0.2) 未做 W-opt；未做 Alg 1 联合 ρ 重优化 | 部分（W-opt 公平对照做了；ρ 固定为各自标量解） |

**V6 总判定：不能整体 PASS。** 修复后**标量 MRT 默认点**的"RSMA 最高、NOMA 略低、SDMA 紧随"排序第一次复现；但原文的 "consistently" 跨 B 不成立（2/4），且**一旦给三个方案相同的 W 优化自由度，或改用真实 h 的 MRT-realized，NOMA 就掉到 SDMA 之下**。按规格 §3.4 "任何一条没 PASS 就不许说复现成功"：**本轮不写"V6 复现成功"**，只写"标量 MRT 默认点排序复现；W-opt / 真-h 下未复现"。**V7 PASS。**

---

## 7. 机制：为什么标量排序与 W-opt/真-h 排序相反

1. **标量 MRT 的公共流是"等增益"假设**：`r_k^c = B log2(1 + p_c γ0_k / (Σ_i p_i γ0_k/M + 1))`，`r_0c = min_k r_k^c`。它假设一个 w0 同时给所有用户 `|h_k^H w0|² = p_c γ0_k`。真实 h 下单个 w0 只能对准一个方向 → 公共流 `r_0c` 被未对准用户拖垮（§5：NOMA 标量 308.20 → 真-h 224.26，−27.6%；RSMA+ 508→364，−28.3%）。
2. **标量 NOMA 的优势本来就只是 5.0%**：规划 NOMA 309.58 vs SDMA 294.77（+5.0%）。NOMA 受每 episode 最弱 γ0_min 限制（episode-min p50 23.25 dB、线性均值 485）；SDMA 受 `M/(K−1)=8/3` 的干扰天花板限制（每用户谱效率上限 log2(1+8/3)=1.87 bps/Hz；×4 用户 ×B / ρ）。两者同量级、互有胜负；本轮 16 个 episode 抽样的平均让 NOMA 略胜，但 NOMA 的 seed 间 std（±12.1 Mbps）远大于 SDMA（±1.4 Mbps）→ seed 级 p=0.090。**第八批"NOMA 第四"不是 NOMA 模型输给 SDMA，而是 ±3 clip 的编码损失（规划 30.958→实现 25.025，80.8%）把它压到 SDMA（87.55% 保留）之下**；本轮 ±8 把 NOMA 保留率提到 99.54%，规划排序直接兑现。
3. **修复只改变"可表示性"，不改变规划**：两轮规划值逐位相同（表 3-1）。修复后 RSMA+ 的收益最大（+41.09%）：pc 网格从 ≤0.5 扩到 0.85–0.995（规划从 41.08 提到 50.80）且 ρ/a 不再被 ±3 截断（保留 71%→99.9%）；RSMA(0.2)/SDMA 各 +14.10%（几乎正好是 0.25/0.28557=87.55%→99.9%）；NOMA +23.16%（80.8%→99.54%）。
4. **W-opt 下为什么 RSMA+ 几乎变成 SDMA**：固定 ρ（全 0.25）后，W-opt 可自由重分配公共/私有功率；真实 h 下公共流对最小速率的贡献远小于私有波束的干扰抑制收益 → RSMA+ W-opt 平均只留 **0.71%** 公共功率（median 0，417/480 拍 <1%），4 条私有波束+近似零公共流 ⇒ 与 SDMA 的 4 私有波束问题几乎相同，故 1286.62 vs 1279.70（+0.54%，统计上微小、budget 内）。RSMA+ 的 W-opt 增益 2.533×、SDMA 4.341×——标量 RSMA+ 起点高（pc≈0.94，靠等增益公共流），W-opt 把它"打回"近乎 SDMA，所以 RSMA+/SDMA 差距从 +72.34% 收窄到 +0.54%（与 V2X-LOS 的 fair 对照结论方向一致：V2X 下 +191.3%→+20.6%；本轮 Zhao 设置 +72.3%→+0.5%，RSMA/SDMA 基本打平）。
5. **NOMA 的 W-opt 反而略低于标量**：标量 NOMA 的 `r_0c` 是"全功率对准最弱用户、且所有用户都拿到 `P_c γ0_k`"的等增益上限；真实单波束 max-min 只能到 295.94（−4.4%）。NOMA 的波束自由度只有 1（公共波束），RSMA+/SDMA 有 4–5 条波束（M=8）→ W-opt 下 NOMA 被远远甩开（−76.9%）。
6. **为什么"RSMA 最高"稳健（以及这一点的"构造性"）**：RSMA 可行集包含 SDMA（pc=0）与 NOMA（pc=1）端点（24 点网格含 0/1），标量下同一个 `solve_coord` 在 pc=0 时退化为 SDMA、pc=1 时退化为 NOMA，所以 **RSMA+ 在标量规划上≥ max(SDMA, NOMA) 几乎是构造保证的**；本轮扫描 20/20 可行点 RSMA+ 第一不构成独立证据。W-opt 下 RSMA+ 与 SDMA 并列第一（多一条公共波束，+0.54% 属预算内）；真-h MRT-realized 下也第一（+13.65%）。**"NOMA 紧随"只在标量 MRT、且 γ0_min 较高/带宽较低（B≤10、noise≤1、p0≤0.02 等）时成立；它依赖等增益公共流假设，不稳健。**

---

## 8. 局限与诚实声明

1. **语义参数是本文设定，不是 Zhao 原文数值**：p0=0.005 W、c_min=2e5、ρ_min=0.25、C/A 等全部沿用 `ZhaoParams` 默认；原文只说 "same parameters as in [23]"。上一批已显示结果对 p0 敏感：本轮 p0=0.05 时 NOMA−SDMA = −0.06%（打平），p0≤0.02 时 NOMA > SDMA；p0=0.005 的默认点结论不能外推为"Zhao 原文的排序"。
2. **d~U(50,500) m、N0/NF、静态 block fading、小尺度处理均为本文设定**；W-opt/真-h 的 `h_k=sqrt(γ0_k)u_k/‖u_k‖` 是匹配 γ0 的合成 Rayleigh 信道（逐实现 ‖h_k‖²=γ0_k），不是实测/3GPP 小尺度，也不含 LoS 分量。W-opt 是完整 CSI oracle。
3. **W-opt 预算为 4×300**（与 `zhao_beam_fair.py` 同；未降到 4×200），8×600 预算核对只做了 8 个均匀抽样步：RSMA+ 平均 +0.32%、SDMA +1.37%（单步最大 +8.7%）、NOMA +0.01%；抽样步上 RSMA+/SDMA 优势从 +2.37% 缩到 +1.42%。**"RSMA+ ≈ SDMA、NOMA 远低"的结论不受预算影响；"+0.54%" 不应解读为 RSMA+ 显著优于 SDMA。**
4. **W-opt 未联合重优化 ρ**：各方案 ρ 固定为自身标量 solver 的解（RSMA+/SDMA 0.25、NOMA [0.7,0.7,0.7,0.25]）；只对 NOMA 做了 W-opt 后的 ρ 坐标搜索（无变化）。RSMA(0.2) 的 W-opt 未做（lead 只要求 RSMA+/SDMA/NOMA）；NonSem 的 W-opt/真-h 未做（ρ=1、p_comp=0，无压缩；其标量 9.85 仅作参考）。
5. **W-opt 用的是 torch Adam 多起点数值优化（与 `zhao_beam_fair.py` 同），不是原文 Algorithm 2 的 cvxpy/SCA 与 Algorithm 3 的外层交替**；因此这是"同预算数值 W 优化公平对照"，不是"照抄 Algorithm 2/3"。原文的 SCA 在 V2X 设置做过（第十四批），Zhao 设置下的 SCA 未在本轮跑。
6. **基线公式是本文显式化**：Zhao 原文只点名 PSCom-NOMA / PSCom-SDMA / Non-semantic-RSMA，未给公式；本轮的 NOMA（p_k=0、全公共流、a 闭式）、SDMA（p_c=0、等功率私有流）、NonSem（ρ=1、p_c∈{0.1,0.2,0.3,0.4} 网格）沿用 `zhao_baselines.py` 的标准特例定义。Original 的 "NOMA 略低" 可能来自不同的 NOMA 定义（例如 NOMA 的 SIC/功率分配定义），**不能把本轮 NOMA 的数值当作原文 NOMA 的数值**。
7. **统计功效**：4 seeds（n=4）的 seed 级配对 t 功效低；NOMA−SDMA 标量 p=0.090 不显著（尽管 4/4 seed 同向 +2.35/+10.4/+28.9/+13.3 Mbps）；W-opt RSMA+−SDMA p=0.024 但效应量仅 +0.54%。步级（480）配对 t 有伪重复问题，本文只作辅助。
8. **Fig.10 未做**；DDPG 未包含（lead 只要 5 条标量线）；未做 p0/Pmax 扫描的 W-opt（W-opt 只在默认点 480 步）。
9. **10 dBm 不可行**是本文 p0=0.005 下 p_comp>Pmax 造成，不是原文结论；原文 Fig.7 的 10 dBm 左右数值未知。
10. **"略低/slight"的量级不符**：标量 MRT 下 RSMA+ 比 NOMA 高 64.7%（不是略高）；W-opt 与真-h 下 NOMA 反而远低于 SDMA。只有"NOMA 比 SDMA 高 4.66%–17%"时才符合"SDMA 紧随"。

---

## 9. 复现命令与关键文件

在 `E:\Graduation_project\mid-term\code` 下（`$env:PYTHONIOENCODING='utf-8'`）：

```powershell
$py = 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe'
& $py scripts\zhao_orig_fixed.py --stage prep                 # 480 步 cache（≈39 s）
& $py scripts\zhao_orig_fixed.py --stage rollout --workers 5  # 标量 MRT 五线 env rollout（≈40 s）
& $py scripts\zhao_orig_fixed.py --stage run --workers 12 --chunk 20 --n-restarts 4 --n-iter 300   # W-opt（≈77 s）
& $py scripts\zhao_orig_fixed.py --stage summarize
& $py scripts\zhao_orig_fixed.py --stage mrt_extra            # RSMA(0.2) 真-h MRT-realized
& $py scripts\zhao_orig_fixed.py --stage budget --workers 8 --budget-n 8 --budget-restarts 8 --budget-iters 600
& $py scripts\zhao_orig_fixed.py --stage scan --scans p0,pmax,bandwidth,noise --workers 14        # ≈176 s
# smoke（已跑过）：--stage all --seeds 2 --episodes 2 --max-steps 6 --tag zhao_orig_fixed_smoke
```

**关键数字出处**：
- 标量主表：`results/zhao_orig_fixed/scalar_mrt_summary.csv`（+ `_per_seed.csv`、`_steps.csv`、`scalar_mrt_retention.csv`）。
- W-opt / 真-h：`results/zhao_orig_fixed/summary.csv`、`bench.csv`、`scheme_compare.csv`、`paired_tests.csv`、`summary_by_seed.csv`；预算 `budget_check.csv`；RSMA(0.2) 真-h `mrt_realized_rsma02_summary.json`。
- Fig.6–9：`results/zhao_orig_fixed/sweep_{p0,pmax,bandwidth,noise}{,_summary,_ranking}.csv`；默认点一致性 `scan_default_consistency.json`（PASS，max_abs_diff=0.0）；sanity/γ0 `prep_info.json`、`gamma0_summary.json`。
- 旧口径对照：`git show 33426ff:docs/结果-Zhao-第八批-Zhao原设置复现.md`（主表、规划剖面、宽 pc 诊断、NOMA 统一 ρ 诊断）。
- 附：`zhao_orig_fixed_smoke/` 是 2 seed×2 ep×120 步的 smoke 落盘（非正式结果）。
