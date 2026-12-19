# 面向 RSMA-V2X 网络的语义通信策略研究（以 Zhao 2025 为起点的 V2X highway-LOS 数值研究）

> **最终主线（2026-12-19；基础复核修复 + 公平对照 + 原设置复现 + Algorithm 1–3）**：以 Zhao 2025 (IEEE TCOM) 的模型与仿真结构（式 (2)–(12) + Algorithm 1–3 + 3 个文献基线 + 4 类单变量扫描）为起点，主场景为 **V2X highway LOS（3GPP TR 37.885，自设 K=8/M=4）**，另按 Zhao 原文 §IV 设置（K=4、M=8、30 dBm、10 MHz、128.1+37.6log10 d_km、4 dB 阴影）做修复后复跑与 V1–V8 验收；用 DDPG 作为学习法对照。
> 动作编码 logit 截断已由 ±3 放宽到 **±8**；PSCom-RSMA+ 的 $p_c$ 网格扩为 **24 点**（含 0.99/0.995/0.998/0.999）；DDPG 另以 `out_scale=5` 重训（4 seed × 24k）。
> 本页数字均为修复后最终值；主表权威表：`docs/结果-Zhao-第十三批-基础复核总表.md`；公平对照权威表：`docs/结果-Zhao-第十五批-波束W优化公平对照与低SNR探针.md`、`docs/结果-Zhao-第十四批-SCA实现与对照.md`；原设置复现与 Algorithm 1–3 权威表：`docs/结果-Zhao-第十六批-原文设置修复后重跑.md`、`docs/结果-Zhao-第十七批-Algorithm1-3实现与对照.md`、`docs/结果-Zhao-第十八批-Fig10计算功率占比扫描.md`；验收：`docs/复现验收-V1-V8.md`。
> **主表 +191.3%/+25.21% 是固定 MRT 等功率、私有流等功率、1/M 期望干扰的标量口径**；W 优化后 RSMA+ 对 SDMA 仅 **+20.6%**、对 NOMA **+267.1%**；SCA 已按原文式 (43)+Algorithm 2 用 cvxpy/Clarabel 实现，另有低 SNR 对照与噪声探针。详见下文「W 优化 / SCA 公平对照（重要修正）」。
> 早前在 UMa-NLOS（600 m、6 dB 阴影）压力场景下的语义掩码、β 功率分配、K/车速扫描等只作**附录/历史**；旧 UMa-NLOS 批现另作低 SNR 的 SCA 对照与噪声探针（§5.8），不再概括为“RSMA 优势消失”。

> **复现状态（2026-12-19 更新）：① 原设置标量 MRT 排序复现**——在 Zhao 原文 §IV 设置（K=4、M=8、30 dBm、10 MHz、128.1+37.6log10 d_km、4 dB 阴影、d~U[50,500] m；p0/A/B/C/ρmin/cmin 仍本文设定）下，修复后标量 MRT 五线为 PSCom-RSMA+ **50.7509** > RSMA(0.2) 35.3582 > NOMA **30.8200** > SDMA **29.4474** > Non-semantic-RSMA 9.8480（×10^7 bps）；NOMA 仅高 SDMA 4.66%（4/4 seed 同向，p=0.090），RSMA+ 高 NOMA 64.67%——排序与原文一致，但幅度不是“slight lag”。**② 幅度/公平口径不一致**——W-opt 公平对照下 RSMA+ 1286.62≈SDMA 1279.70（+0.54%，254/480 步更高，预算核对属预算内、应报“打平”）>> NOMA 295.94 Mbps；真-h MRT-realized 下 NOMA 224.26 低于 SDMA 320.61（−30.1%），RSMA+ 364.37 最高；W-opt 下 RSMA+ 公共功率占比均值仅 0.71%。**③ V1–V8**——V1/V2/V3/V7 PASS，V5/V6 PARTIAL，V8（Fig.10）PARTIAL（简化扫描）。**④ 仍不能说“完全复现”**——完整 Algorithm 3 已实现（V3 PASS），但 Algorithm 1 未带来增益（`rho_changed=0/16`、0/480），且 ρ0 敏感（ep0：950.98/311.64 Mbps at ρ0=0.40/1.00）。本文主场景仍为自设 V2X highway-LOS（K=8、M=4）；原文 [23] 参数未得，p0/A/B/C/ρmin/cmin 为本文设定。详见 `docs/复现验收-V1-V8.md`、`docs/结果-Zhao-第十六批-原文设置修复后重跑.md`、`docs/结果-Zhao-第十七批-Algorithm1-3实现与对照.md` 与 `docs/原文口径对照表.md`。

> **关键反思（2026-12-19 下午，把三套口径的最优解放一起看）**：标量 MRT 口径下 RSMA+ 的最优 $p_c/P_{\rm tx}$ 为 0.85–0.999（Zhao 原设置均值 0.94；V2X-LOS 0.998–0.999）——公共流占 85–99.9% 功率，本质是“NOMA + 少量私有流”的退化边界解；公平 W 优化/SCA 口径下 RSMA 的 $p_c$ 占比仅 0.7–1.7%，几乎全私有流，RSMA 与 SDMA 打平（差 <1%）。**因此本文没有测到 RSMA 相对 SDMA/NOMA 的实质优势**：“RSMA 最高”只能读作“RSMA 至少不差”；标量 MRT 的 +191.3%/+25.2% 是 $p_c\to1$ 退化解、SDMA 被 MRT 等功率削弱与公共流标量假设三者叠加的产物。理论上，完美 CSI + 求和速率最大化下 SDMA 已达最优，RSMA 的优势需不完美 CSI 或公平性约束才出现（本文未做）。

## 主结果（K=8，v=50 km/h，p0=0.005 W，Pmax=1 W，B=10 MHz；解析线 4 seed × 4 episode = 480 步/线；DDPG 系 4 ckpt × 480 = 1920 步/线）

| # | 策略 | Σc_k (bps) | ± | reward | 说明 |
|---:|---|---:|---:|---:|---|
| 1 | **PSCom-RSMA+**（24 点 p_c × ρ 坐标搜索 × 闭式 a） | **6.0698e8** | 8.59e6 | +7.157 | proposed 数值解（标量口径）；比 NOMA 高 25.21% |
| 2 | **DDPG-A（os5，混合）** | **5.4948e8** | 19.16e6 | +6.384 | = RSMA+ 的 90.5%、NOMA 的 113.3% |
| 3 | PSCom-NOMA（仅公共流） | 4.8477e8 | 11.32e6 | +5.515 | RSMA+ 比它高 25.21%（p=4.36e−6，4/4 seed 均高） |
| 4 | DDPG+闭式a（os5） | 4.7494e8 | 30.37e6 | +5.383 | = RSMA+ 的 78.2%、NOMA 的 98.0% |
| 5 | DDPG-24k（os5，动作范围放宽） | 4.1680e8 | 42.95e6 | +4.601 | = RSMA+ 的 68.7%、NOMA 的 86.0%；比 os2 高 66.0% |
| 6 | DDPG-A（os2，混合） | 3.9898e8 | 7.15e6 | +4.362 | = RSMA+ 的 65.7%；p_c≤0.88 最优的 98.7% |
| 7 | DDPG+闭式a（os2） | 2.6812e8 | 6.30e6 | +2.603 | 较 DDPG(os2) +6.8% |
| 8 | DDPG-24k（os2，原始动作范围） | 2.5098e8 | 9.96e6 | +2.373 | = RSMA+ 的 41.3%、NOMA 的 51.8% |
| 9 | PSCom-RSMA(0.2)（固定 p_c=0.2） | 2.4830e8 | 0.019e6 | +2.337 | 固定公共功率消融 |
| 10 | PSCom-SDMA（仅私有流） | 2.0839e8 | 0.008e6 | +1.800 | 标量口径：RSMA+ 比它高 191.3%；NOMA 比它高 132.6% |
| 11 | Random | 1.3676e8 | — | +0.838 | |
| 12 | Even | 7.4413e7 | — | 0.000 | ρ=0.9 |
| 13 | Non-semantic-RSMA | 7.0872e7 | 0.007e6 | −0.048 | RSMA+ 比它高 756.4%（8.56 倍） |
| 14 | Zhao-Ref（Algorithm 1，MRT 等功率） | 6.2155e7 | — | −0.165 | 退化对照（0.835×Even） |

注：解析线 ± 为 4 个评测 seed 的 std；DDPG 系 6 行为 4 个 ckpt 的 std（ckpt std，反映训练随机性）；Random/Even 无 seed std。全部 `c_min_ok`=1.000、`power`=1.000。DDPG 系对应 seed std：os5 14.82/9.36/1.70e6，os2 2.43/1.71/5.55e6（顺序为 DDPG-24k、DDPG+闭式a、DDPG-A）。

**在该自设 V2X 主场景（K=8、M=4）中，排序与 Zhao 原文只在“RSMA 最高、非语义最低”上一致**：主表标量 MRT 口径为 RSMA+ > NOMA > RSMA(0.2) > SDMA > NonSem，NOMA 与 SDMA 的次序和 +132.6% 差距与原文“NOMA 略低、SDMA 紧随”不一致；W 优化公平口径（下节）为 RSMA+ > SDMA >> NOMA，NOMA/SDMA 次序同样不一致。+191.3%/+25.21% 是标量 MRT 口径，不能当作公平波束优化下的结构优势。**原文 §IV 设置（K=4、M=8）的修复后复跑见下文新节：标量 MRT 默认点排序复现（RSMA+ > NOMA > SDMA），但幅度与 W-opt/真-h 口径不一致，V6 只算 PARTIAL。**
**RSMA+ 对 NOMA +25.21%**（配对 t=79.63，p=4.36e−6，4/4 seed 均高）；对 RSMA(0.2) +144.5%、SDMA +191.3%、NonSem 8.56×、Random +343.8%、Even +715.7%、Zhao-Ref 9.765×。
默认点 p_c 选择：0.999×406 拍、0.998×74 拍（p_c=1.00 与 ≤0.98 均 0 拍）；8 户全取 ρ=0.25，p_comp=0.124 W（占 Pmax 12.39%）。p_c→1⁻ 时极小私有功率的 SINR 上界 M/(K−1)=4/7（约 6.5 Mbps/户），p_c=1 时严格为 0，故最优 p_c 在 0.998–0.999 而非 1。

## W 优化 / SCA 公平对照（重要修正）

> 2026-12-19 第十五批 + 第十四批。V2X-LOS 480 步（4 评测 seed × 4 episode），同 h、同 ρ、同 P_tx，四方案同一批 h；标量 MRT=表 5-1 主表口径，真-h=同 h 的 MRT-realized，W-opt=完整 CSI 下 4 起点×300 步 Adam，SCA=原文式 (43)/Algorithm 2 的 cvxpy/Clarabel 单起点 30 轮实现（ρ 外生；完整 Algorithm 1–3 见下文节）。单位 Mbps；SCA ± 为 480 步样本 std（ddof=1）。

| 方案 | 标量 MRT（主表口径） | 真-h MRT-realized | W-opt（4×300） | SCA（30 轮） |
|---|---:|---:|---:|---:|
| PSCom-RSMA+ | 606.98 | 493.07 | **1724.58** | **1750.21 ± 170.46** |
| PSCom-RSMA(0.2) | 248.30 | 228.35 | 1735.94 | — |
| PSCom-SDMA | 208.39 | 223.46 | **1430.24** | **1526.53 ± 115.01** |
| PSCom-NOMA | 484.77 | 410.33 | **469.74** | 421.04 ± 30.30† |

† NOMA-SCA 的 (43) 首解 480 步全部失败，421.04 是 best-MRT 退化值，不是有效 SCA 结果。RSMA(0.2) 与 RSMA+ 同 ρ=0.25，其 W-opt 实为同一问题（1735.94 vs 1724.58 差 0.66% 来自 Adam 局部最优噪声），SCA 未单列。数据：`code/results/zhao_beam_fair/`、`code/results/zhao_sca_K8_v2x/`；图 5-7：`code/figs/los/fig_fair.png`（双面板：左四方案×4 口径，右低 SNR 探针）。

- **主表口径与结论**：+191.3%（RSMA+ vs SDMA）、+25.21%（vs NOMA）是固定 MRT 等功率、私有流等功率、1/M 期望干扰的标量口径。W 优化后：RSMA+ 1724.58 > SDMA 1430.24 > NOMA 469.74 Mbps，RSMA+ 对 SDMA 仅 **+20.6%**（1724.58/1430.24=1.2058，SDMA=RSMA+ 的 82.9%，451/480 步 RSMA+ 更高），对 NOMA **+267.1%**（NOMA 仅 RSMA+ 的 27.2%，SDMA 反超 NOMA 3.04×，480/480 步）。
- **排序**：在本文 V2X 主场景中，W-opt/SCA 口径 **RSMA+ > SDMA >> NOMA**；主表 MRT 口径 RSMA+ > NOMA > RSMA(0.2) > SDMA。与 Zhao 原文“RSMA 最高、NOMA 略低、SDMA 紧随”**只保住“RSMA 最高”**；NOMA/SDMA 次序两种口径都不一致（原文设置的标量 MRT 复跑见下节，V6 仍只 PARTIAL）。
- **W 优化后 SDMA 大幅追近**：SDMA 208.39→1430.24（×6.86）、RSMA+ 606.98→1724.58（×2.84）、NOMA 484.77→469.74（−3.1%；相对直接标量式 487.75 为 ×0.963；单公共波束 max-min 受最弱用户限制，W-opt 收益小）。W-opt 是完整 CSI oracle（72 维）、4×300；32 步 8×600 抽查提示 RSMA+ +4.7%、SDMA +8.0%、NOMA +0.1%（按比例外推 RSMA+/SDMA 约 +17%，仍远低于 +191%）；解偏强用户（RSMA+ 平均 min c=0.205 Mbps ≈ c_min=0.2）。
- **SCA 与 W-opt 同量级**：RSMA-SCA 1750.21±170.46 vs W-opt 1724.58（均值 +1.49%、配对中位 −0.41%、230/480 步 SCA 更高）；SDMA-SCA 1526.53±115.01 vs W-opt 1430.24（+6.73%）；RSMA-SCA 对 SDMA-SCA **+14.65%**（465/480 步更高，中位比 1.152），对 NOMA-SCA 4.16×（NOMA 为退化值）；W-opt 多起点更稳，SCA 单起点存在 −84.6% 级坏点。
- **SCA 的 caveats**：式 (43)+Algorithm 2 由 `code/src/zhao_sca.py`、`code/scripts/zhao_sca_bench.py` 实现（cvxpy 1.7.5/Clarabel 0.11.1，`is_dcp()=True`、`is_dpp()=True`，每解 (43) 约 5–20 ms、单步 30 轮约 0.3 s）；式 (42) 按带系数 2 的一阶 Taylor。高 SNR 下 RSMA-SCA 用 p_c=0.2 MRT 初值时第 6 轮起失败，改 p_c=0.5 后 480/480 可行；单起点 30 轮仅 **13.8%** 达 1e-4 收敛（415/480 达上限）、p_c 占比均值 0.208（W-opt 为 0.0175），是**首次实测/下界**不是收敛值；NOMA-SCA 首解 480 步全失败（421.04 为 best-MRT 退化）；SDMA-SCA 480/480 可行、91.7% 收敛、无 (42)。表 5-3 的 SCA 为“式 (43)+Algorithm 2 的 SCA + 外生 ρ”（ρ 取自 24 点 p_c 网格解或 `solve_coord(pc=0.2)`）；完整 Algorithm 1 与 Algorithm 3 另按原文实现并见下文「Algorithm 1–3」节（V2、V3 PASS），但 Alg 1 未改变 ρ、Alg3 与只 SCA 实质相同。
- **标量 MRT 高 SNR 下偏高**：RSMA+ 标量 607.59 vs 真-h MRT-realized 493.07（+23.2%）；NOMA 487.75 vs 410.33（+18.9%）；RSMA(0.2) 248.55 vs 228.35（+8.9%）；SDMA 208.60 vs 223.46（−6.6%）。原因：单个 w0 不可能对全部用户同时达到 p_c γ0,k，1/M 只是私有干扰期望。
- **W-opt 的 ρ 与 p_c**：V2X-LOS 下 RSMA+ 与 RSMA(0.2) 的 ρ 全为 0.25，W-opt 是同一问题；1735.94 vs 1724.58 的 0.66% 差来自 Adam 局部最优噪声。RSMA+ W-opt 的 p_c 占比均值 0.0175（1.7%），与标量解 p_c≈0.999 完全不同，说明 W 优化后最优解以私有波束为主；SCA 的 p_c 占比 0.208。
- **低 SNR（旧 UMa-NLOS，γ0 均值 17.66 dB，480 步；与 V2X-LOS 不可横比）**：RSMA-SCA 372.28±125.66 ≈ W-opt 373.52±126.19（−0.29%、中位 −0.02、222/480 SCA 更好）> SDMA-SCA 320.53±145.16（RSMA 均值 +16.1%、中位 +2.69%、452/480 步）> NOMA-SCA 10.21±7.31；W-opt 8×600（12 步子集）只比 4×300 高 0.11%，SCA 从 W-opt8 热启动只 +0.01% → 低 SNR 下 SCA≈W-opt。数据：`code/results/zhao_sca_K8/`；单步 smoke（72.09→428.78 Mbps，30 轮）：`code/results/zhao_sca_smoke/`。
- **低 SNR 噪声探针（噪声×10/30/100/300；2 seed×2 ep=120 步/点；repair 开；MRT 标量口径；e8 bps）**：RSMA+ 4.610/3.972/3.256/2.579；NOMA 3.359/2.729/2.046/1.445；RSMA(0.2) 2.470/2.443/2.356/2.157；SDMA 2.077/2.062/2.013/1.894；NonSem 0.705/0.696/0.667/0.602。→ RSMA+ 仍最高（300× 比 SDMA +36.2%、比 NOMA +78.5%）；NOMA 在 300× 掉到 SDMA 之下（1.445<1.894<2.157，e8 bps）；RSMA+/SDMA 倍数 2.22→1.93→1.62→1.36 随噪声收窄（与 Zhao 原文方向一致）。**“RSMA 优势只在高 SNR”不成立**；在本文 V2X 主场景内“RSMA 最高”跨 SNR/口径稳健，但幅度及 NOMA/SDMA 次序是条件性的。
- **局限**：W-opt 为完整 CSI oracle、4×300 非全局最优且偏强用户；表 5-3 的 SCA 是式 (43)+Algorithm 2 的单起点 30 轮 + 外生 ρ（完整 Algorithm 1/3 见下文，Alg 1 无增益、初值敏感），高 SNR 下结果非收敛值；NOMA-SCA 高 SNR 退化；完整 h 为逐时隙 i.i.d. 瑞利方向，非真实 V2X 小尺度信道；W-opt/SCA 仅做默认点，未重做四类扫描；低 SNR 探针仅 120 步/点且只跑标量 MRT 线。

## 原设置复现（第十六批：K=4、M=8、30 dBm、10 MHz、128.1+37.6 log d_km、4 dB）

> 2026-12-19。回到 Zhao 原文 §IV 设置，用修复后编码（±8、24 点 p_c 网格）重跑；480 步 = 4 seed（2000–2003）× 4 episode × 30 步。p0=0.005 W、cmin=2e5、ρmin=0.25、C/A/B 仍是本文设定（[23] 数值未得）。数据：`code/results/zhao_orig_fixed/`；设置与全表：`docs/结果-Zhao-第十六批-原文设置修复后重跑.md`、`docs/复现验收-V1-V8.md`。

**标量 MRT 五线（env rollout；×10^7 bps；均值 ± seed std）**

| 排名 | 策略 | Σc | ± | c_min_ok | p_comp share | 保留率 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **PSCom-RSMA+** | **50.7509** | 1.0889 | 1.000 | 6.20% | 99.90% |
| 2 | PSCom-RSMA(0.2) | 35.3582 | 0.2824 | 1.000 | 6.20% | 99.90% |
| 3 | **PSCom-NOMA** | **30.8200** | 1.2097 | 1.000 | 3.50% | 99.54% |
| 4 | **PSCom-SDMA** | **29.4474** | 0.1410 | 1.000 | 6.20% | 99.90% |
| 5 | Non-semantic-RSMA | 9.8480 | 0.0941 | 1.000 | 0.00% | 100% |

- **排序复现**：RSMA+ > RSMA(0.2) > NOMA > SDMA > NonSem。NOMA 仅高 SDMA **+4.66%**（4/4 seed 同向，seed 级 p=0.090，边缘不显著）；RSMA+ 高 NOMA **+64.67%**、高 SDMA +72.34%——不是“略低/slight lag”。
- **修复收益来自编码**：规划值几乎逐位不变（RSMA+ 50.8017 vs 50.6649；NOMA 30.9582 vs 30.958），保留率由旧 ±3 clip 的 71.0/87.5/87.55/80.8/100% 升到 **99.90/99.90/99.90/99.54/100%**；旧“SDMA > NOMA（NOMA 第四）”是编码伪象。
- **W-opt 公平对照（同 h、各方案自己的 ρ、同 Ptx；4×300）**：RSMA+ **1286.62±22.86**、SDMA **1279.70±26.13**、NOMA **295.94±10.42** Mbps → **RSMA+ ≈ SDMA（+0.54%，254/480 步更高，中位比 1.0000；8×600 预算核对 +0.32%/+1.37%，属预算内，应报“打平”）>> NOMA**（NOMA 仅为 SDMA 的 23.1%，即 SDMA 约为 NOMA 的 4.32 倍；RSMA+ 为 NOMA 的 4.348 倍）；W-opt 下 RSMA+ 平均 p_c 占比仅 **0.71%**（median 0，几乎退化为 SDMA）；NOMA 的 W-opt 295.94 甚至低于自身标量 309.58（0.956×）。
- **真-h MRT-realized**：RSMA+ **364.37±7.96** > RSMA(0.2) 322.58±4.24 ≈ SDMA 320.61±4.29 > NOMA **224.26±9.76** Mbps → NOMA 掉到 SDMA 之下（−30.1%），RSMA+ 仍最高（+13.6% vs SDMA）。
- **扫描（标量 MRT，480 步/点/线）**：20/20 个 PSCom 可行点 RSMA+ 最高；Fig.6（p0）趋势 PASS（p0=0.05 时 SDMA≈NOMA）；Fig.7（Pmax 10–40 dBm）趋势 PASS，但 10 dBm 时 NonSem>SDMA>RSMA+（PSCom 不可行），≥30 dBm RSMA+ 第一；Fig.8（B）**部分**：RSMA+ 4/4 最高，但全序只在 B=5、10 为 NOMA>SDMA，B=20/40 为 SDMA>NOMA；Fig.9（noise）趋势 PASS：RSMA+/SDMA **1.848→1.723→1.604→1.490×**（绝对差 25.19→13.87×10^7），2×/4× 时 SDMA>NOMA；**Fig.10 已补做简化扫描（V8 PARTIAL）**。
- **V1–V8**：V1 PASS（p0/A/B/C/cmin 本文设定）；V2 PASS；V3 PASS（实现）；V4 PASS（第十九批补齐）；V5 PARTIAL（Fig.10 已补做简化扫描，V8 PARTIAL）；**V6 PARTIAL**（标量 MRT 默认点 PASS；W-opt/真-h FAIL；B 扫描仅 2/4）；V7 PASS；V8 PARTIAL。**不能写“完全复现”。**

## Algorithm 1–3（第十七批：按原文实现与对照）

> 2026-12-19。新增 `code/src/zhao_alg3.py`、`code/scripts/zhao_alg3_bench.py`；`docs/结果-Zhao-第十七批-Algorithm1-3实现与对照.md`。Algorithm 1：段中点 (17) 穷举 (18) 0–1 定段（K=4→81 组合；K=8→6561）→ (23) 初始化 → R_k 降序 (21)(22) → (24)(26) 逐用户更新；自检 6/6 通过。Algorithm 3：MRT-realized W0 + 闭式 a + solve_coord 的 ρ0，Alg 1 ↔ Alg 2（式 (43) SCA，热启动）E=4 轮、tol 1e-4。

**Zhao 原设置（K=4、M=8；16 个独立 episode×30 步=480 步；Mbps）**

| 方法 | 均值 ± std | 备注 |
|---|---:|---|
| MRT-realized（p_c=0.5） | 310.80 ± 50.84 | — |
| 只 SCA-30 | **1286.79 ± 231.97** | 16/16 收敛，均值 15.06 轮 |
| 只 SCA-120 | 1286.79 ± 231.97 | 与 SCA-30 逐 episode 相同 |
| **Alg3（E=4）** | **1287.07 ± 232.05** | +0.02%（+0.275 Mbps），14/16 更好、2 相等；`rho_changed=0/16` |

- **Alg 1 没有带来增益**：44/44 次调用得 D_k=[3,3,3,3]、ρ=[0.25×4]（(23) 初值 0.4 被 (24) 压回 0.25，初值 ρ0 本来就是 0.25）；Alg3 的 +0.02% 是 SCA 逐轮重新线性化/热启动的数值差异。
- **V2X-LOS（480 个不同 h，K=8、M=4）**：Alg3 **1782.83±140.39** vs SCA-30 1750.21±170.46（**+3.22%**，455/480 更好，中位 +1.19%），但 `rho_changed=0/480`，D_k 恒 [3×8]；增益来自 SCA 续跑（总轮数 90.2 vs 28.6）与热启动，不是 Alg 1；与单次 SCA-120 子集（1732.94；Alg3 1744.89）比中位 −0.46、14/24 更差。
- **初值敏感**：ρ0=0.4 → ep0/ep3 为 950.98/1055.43 Mbps（(18) 只能选混合段）；ρ0=1.0 → 311.64/304.05 Mbps（(18a) 中点无可行段→回退，ρ 保持 1）。
- **实现修补**：(18b) 弱用户中点松弛在 V2X 的 1299/1779 次 Alg 1 调用触发（原设置 0 次）；(18a) 在 ρ0=1.0 触发回退。V3 判 PASS（实现），但 Alg3≈只 SCA，不能称“Alg 3 优于只 SCA”。

## DDPG 两套动作范围与差距诊断

- **os2（原始 out_scale=2）**：p_c≤0.881、ρ∈[0.34,0.91]；4 seed × 24k 后 DDPG-24k = **2.5098e8 ± 9.96e6**（ckpt std），为 RSMA+ 的 41.3%、NOMA 的 51.8%，仅略高于 PSCom-RSMA(0.2)（+1.1%）。
- **os5（动作范围放宽，重训 out_scale=5）**：p_c≤0.9933、ρ∈[0.255,0.995]；DDPG-24k = **4.1680e8 ± 42.95e6**（ckpt std），为 RSMA+ 的 68.7%、NOMA 的 86.0%，比 os2 高 **+66.0%**。
- **差距归因**：os2 的差距 RSMA+−DDPG = 3.560e8 bps，其中 p_c 上界（p_c≤0.88 最优 4.0418e8）占 **57.0%**（2.028e8），给定 p_c 的 ρ/a 学习占 **43.0%**（1.532e8）；os5 的剩余差距 1.902e8 bps 主要来自 17 维动作的 ρ/a 学习（DDPG+闭式a(os5)=4.7494e8 → DDPG-A(os5)=5.4948e8）。
- 学习曲线（4 seed，图 5-5 `fig_learning.png`）：os5 由初期约 1.1–1.4e8 升至 4.4–4.7e8 量级，24k 评估 4 ckpt = 4.4483/4.5790/3.6393/4.0052e8；os2 对照 2.3666/2.5794/2.5171/2.5761e8，4 ckpt 聚合 2.5098e8。

## 小创新：学习—解析混合策略（DDPG-A）

保留 DDPG 对公共功率占比 $p_c$ 的输出（os5 actor 均值 0.988，动作上界 0.9933），把 $\rho$ 交给 7 点坐标搜索、$\mathbf a$ 交给闭式解（解析层）：
**4.1680e8 → 5.4948e8 bps（+31.8%）= PSCom-RSMA+ 的 90.5%、NOMA 的 113.3%（超过 NOMA）、DDPG(os5) 的 131.8%、DDPG(os2) 的 219.0%**（不额外重训，沿用 os5 的 4 ckpt；`code/scripts/zhao_hybrid_eval.py --ckpt-glob "zhao_ddpg_los_os5_s*"`、`code/figs/los/fig_hybrid.png`、图 5-6 / 表 5-2）。
中间变体 DDPG+闭式a(os5) = 4.7494e8（较 DDPG(os5) +13.9%）；os2 对照 DDPG-A = 3.9898e8（RSMA+ 的 65.7%、DDPG(os2) 的 159.0%、p_c≤0.88 最优的 98.7%）。
DDPG-A(os5) 与 RSMA+ 的剩余差距 5.75e7 bps（9.5%）来自 actor 的 p_c（均值 0.988）与最优 0.998–0.999 的差别。

## 4 类单变量扫描（图在 `code/figs/los/`）+ 学习曲线、混合图与公平对照图

| 图 | 内容 | 关键结论 |
|---|---|---|
| 图 5-1 `fig_p0.png` | Σc vs p0（0.001–0.05 W，6 点） | RSMA+ 6.126→4.797e8 单调 −21.7%；NOMA 4.920→4.445e8（−9.6%）；SDMA 2.084→1.486e8；NonSem 恒定 0.709e8；6/6 点 RSMA+ 最高 |
| 图 5-2 `fig_pmax.png` | Σc vs Pmax（0.25–4 W，5 点） | RSMA+ 4.958→6.624e8 单调 +33.6%；NOMA 3.922→5.715e8（+45.7%）；RSMA+ 领先 +26.40%/+26.65%/+25.21%/+21.32%/+15.91%，2/4 W 全选 0.999、不再与 NOMA 并列 |
| 图 5-3 `fig_bandwidth.png` | Σc vs B（5–40 MHz，4 点） | RSMA+ ×6.60（亚线性）、NOMA ×6.23（亚线性）、SDMA ×7.99、NonSem ×7.98；RSMA+ 严格满足 Σc(B)=(B/10)Σc(10,·)（与噪声同源）；4/4 点排序稳定 |
| 图 5-4 `fig_noise.png` | Σc vs 噪声倍数（0.5–4×，4 点） | RSMA+ 6.392→6.070→5.675→5.275e8 单调 −17.5%（旧非单调已消失）；NOMA 5.247→4.049e8（−22.8%）；pc 随噪声平滑下移（0.999→0.998/0.999→0.995/0.998/0.999→0.990/0.995/0.998）；4/4 点排序稳定 |
| 图 5-5 `fig_learning.png` | DDPG-24k（os5）学习曲线（4 seed 均值±std；灰虚线 os2 对照） | 24k 评估 4.168e8 ± 0.430e8（ckpt std）；低于 RSMA+/NOMA，高于其余线 |
| 图 5-6 `fig_hybrid.png` | 混合策略 6 条：RSMA+、DDPG-A(os5)、NOMA、DDPG+闭式a(os5)、DDPG(os5)、DDPG-A(os2) 对照 | DDPG-A(os5)=5.4948e8 = RSMA+ 90.5%、NOMA 113.3% |
| 图 5-7 `fig_fair.png` | W 优化 / SCA 公平对照与低 SNR 探针（双面板：左四方案×4 口径，右噪声×10–300 五线） | 见「W 优化 / SCA 公平对照（重要修正）」节；W-opt RSMA+ 1724.58 > SDMA 1430.24 > NOMA 469.74；SCA RSMA 1750.21 > SDMA 1526.53；低 SNR RSMA+ 仍最高 |
| 备用 `fig_main_bar.png` | 主表 10 条（不含 DDPG-A(os2)；Zhao-Ref 竖虚线 6.216e7） | 未进正文编号 |

四组扫描共 19/19 个点严格满足 RSMA+ > NOMA > PSCom-RSMA(0.2) > SDMA > NonSem；`c_min_ok` 全 1.000、`fallback`=0、每拍 24/24 候选可行。

## 文档（最终版）

- `docs/论文-第1章-Zhao口径.md`（绪论，已按修复后数字、公平对照、原设置复现与 Algorithm 1–3 更新）
- `docs/论文-第2章-Zhao口径.md`（系统模型，参数表 V2X highway LOS；模型未变）
- `docs/论文-第3-6章-V2X-LOS.md`（方法/仿真设置/结果/结论，约 1.73 万汉字 / 约 7.87 万字符，8 图 9 表；含 §5.9 原设置复现与 Algorithm 1–3）
- 合并稿：`paper/论文初稿-V2X-LOS.md`、`paper/论文初稿-V2X-LOS.docx`（需按本页数字重新合并）
- 结果：`docs/结果-Zhao-第十二批-编码修复后扫描A.md`、`...扫描B.md`、`docs/结果-Zhao-第十三批-基础复核总表.md`、`docs/结果-Zhao-第十四批-SCA实现与对照.md`、`docs/结果-Zhao-第十五批-波束W优化公平对照与低SNR探针.md`、`docs/结果-Zhao-第十六批-原文设置修复后重跑.md`、`docs/结果-Zhao-第十七批-Algorithm1-3实现与对照.md`、`docs/结果-Zhao-第十八批-Fig10计算功率占比扫描.md`、`docs/复现验收-V1-V8.md`、`docs/反思-我把复现做坏了.md`、`docs/原文口径对照表.md`、`docs/学习/09-Zhao原文结论vs我们结果-差异清单.md`
- 场景与诊断：`docs/学习/07-V2X信道RSMA退化诊断.md`、`docs/学习/06-V2X语义RSMA论文-设置与结论.md`、`docs/学习/00-学习总结与整改计划.md`
- 历史：早期批次的旧文档（第一~十一批等，含修复前旧 os2 混合）、旧 UMa-NLOS 场景稿、旧复核记录与掩码方案等已从工作区清理，**可在 git 历史回溯**；它们不是最终主线，本页不再列失效路径。

## 关键文件与命令

```powershell
$root='E:\Graduation_project\mid-term'; $py="$root\envs\rsma_sem\python.exe"
Set-Location "$root\code"; $env:PYTHONIOENCODING='utf-8'

# 场景配置：configs/v2x_los.yaml（主场景，out_scale=2） / configs/v2x_los_os5.yaml（DDPG 动作范围放宽 out_scale=5）
# 4 类扫描（修复后；5 条解析线；RSMA+ 24 点 p_c 网格、logit ±8；p0/Pmax 与 B/噪声 分两批 tag）
& $py scripts\zhao_sweep_zhao.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 --scans p0,pmax --tag zhao_los2_A --no-ddpg --no-anchor-check
& $py scripts\zhao_sweep_rsmaplus.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 --scans p0,pmax --tag zhao_los2_A --workers 8
& $py scripts\zhao_sweep_zhao.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 --scans bandwidth,noise --tag zhao_los2_B --no-ddpg --no-anchor-check
& $py scripts\zhao_sweep_rsmaplus.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 --scans bandwidth,noise --tag zhao_los2_B --workers 8 --no-anchor-check
# DDPG os2（原始 out_scale=2）与 os5（out_scale=5 重训），各 4 seed × 24k 步，repair 开
foreach ($s in 0..3) { & $py scripts\zhao_train.py --config configs\v2x_los.yaml --K 8 --speed 50 --seed $s --steps 24000 --repair-cmin --tag "zhao_ddpg_los_s$s" }
foreach ($s in 0..3) { & $py scripts\zhao_train.py --config configs\v2x_los_os5.yaml --K 8 --speed 50 --seed $s --steps 24000 --repair-cmin --tag "zhao_ddpg_los_os5_s$s" }
# 混合评估（os5 actor 为主；os2 对照另跑 --ckpt-glob "zhao_ddpg_los_s*" --tag zhao_hybrid_ddpg_los2）
& $py scripts\zhao_hybrid_eval.py --config configs/v2x_los.yaml --ckpt-glob "zhao_ddpg_los_os5_s*" --tag zhao_hybrid_ddpg_los_os5
# 公平对照（第十五批/第十四批）：四方案 W-opt 4×300 + 式(43)/Algorithm 2 SCA 30 轮 + 低 SNR 480 步
& $py scripts\zhao_beam_fair.py --stage all --workers 10 --tag zhao_beam_fair
& $py scripts\zhao_sca_bench.py smoke
& $py scripts\zhao_sca_bench.py bench --rerun-wopt --verify-wopt 12 --tag zhao_sca_K8
& $py scripts\zhao_sca_bench.py v2x --tag zhao_sca_K8_v2x
# Zhao 原设置（K=4、M=8）修复后复跑（第十六批）
& $py scripts\zhao_orig_fixed.py --stage prep
& $py scripts\zhao_orig_fixed.py --stage rollout --workers 5
& $py scripts\zhao_orig_fixed.py --stage run --workers 12 --chunk 20 --n-restarts 4 --n-iter 300
& $py scripts\zhao_orig_fixed.py --stage summarize
& $py scripts\zhao_orig_fixed.py --stage mrt_extra
& $py scripts\zhao_orig_fixed.py --stage budget --workers 8 --budget-n 8 --budget-restarts 8 --budget-iters 600
& $py scripts\zhao_orig_fixed.py --stage scan --scans p0,pmax,bandwidth,noise --workers 14
# Algorithm 1–3（第十七批）
& $py scripts\zhao_alg3_bench.py smoke
& $py scripts\zhao_alg3_bench.py orig --E 4
& $py scripts\zhao_alg3_bench.py sensitivity
& $py scripts\zhao_alg3_bench.py v2x --E 4 --long-subset 24
# 插图
& $py scripts\zhao_plot_los.py
& $py scripts\zhao_plot_hybrid.py
& $py scripts\zhao_plot_fair.py
```

## 主要代码文件

```
code/src/zhao.py             # Zhao 模型/式(2)-(12)/Algorithm 1/定理1/solve/solve_coord；p_c∈[0,1]；1/M 干扰
code/src/zhao_env.py         # MDP（动作 2K+1，观测 3K+3）；decode_action logit clip ±8
code/src/zhao_baselines.py   # PSCom-NOMA / PSCom-SDMA / Non-semantic-RSMA
code/src/zhao_rsmaplus.py    # PSCom-RSMA+（pc 网格 24 点含 0/1 端点 × ρ 坐标搜索）
code/src/zhao_channel.py     # Zhao 原设置信道（K=4,M=8,128.1+37.6log d）——修复后原设置复跑与 Alg1–3 用
code/src/zhao_sca.py         # 式(43)+Algorithm 2 SCA（cvxpy/Clarabel；is_dcp/is_dpp=True）
code/src/zhao_alg3.py        # Algorithm 1（(18)(23)(24)(26)）+ Algorithm 3（Alg1↔Alg2 交替、E=4）
code/src/zhao_beam_baselines.py # SDMA/NOMA W-opt 基线 + 共用 Adam 优化器
code/scripts/zhao_sweep_zhao.py / zhao_sweep_rsmaplus.py / zhao_bench.py / zhao_train.py / zhao_hybrid_eval.py / zhao_plot_los.py / zhao_plot_hybrid.py
code/scripts/zhao_beam_fair.py / zhao_sca_bench.py / zhao_plot_fair.py
code/scripts/zhao_orig_fixed.py # Zhao 原设置修复后复跑（标量 MRT/W-opt/真-h/Fig.6–9 扫描）
code/scripts/zhao_alg3_bench.py # Algorithm 1 自检 + Algorithm 3（K=4、V2X、初值敏感性）
code/configs/v2x_los.yaml    # 主场景：3GPP TR 37.885 highway LOS（86.2 dB@100 m, α=1.67, shadow 3 dB, d∈[30,300] m, K=8, M=4），out_scale=2
code/configs/v2x_los_os5.yaml# 同上，仅 rl.out_scale=5（DDPG 动作范围放宽重训）
code/results/zhao_los2_A,B/  # 修复后 4 类扫描（5 线）主表/逐 seed/summary
code/results/zhao_ddpg_los_os5_s0..3/  # DDPG-24k os5 重训 4 seed（eval_quick.csv + train_curve.csv）
code/results/zhao_ddpg_los_s0..3/      # DDPG-24k os2 原始动作范围（对照）
code/results/zhao_hybrid_ddpg_los_os5/ # DDPG-A 等混合 os5（bench.csv）
code/results/zhao_hybrid_ddpg_los2/    # DDPG-A 等混合 os2（bench.csv）
code/results/zhao_pccap_diag2/         # p_c≤0.88 最优 4.0418e8（差距归因用）
code/results/zhao_bench_los2_repair/   # Random / Even / Zhao-Ref / Zhao-Ref+（修复后）
code/results/zhao_beam_fair/           # W-opt 4×300 公平对照（同 h/ρ；bench.csv、summary.csv、cache.npz 等）
code/results/zhao_sca_K8_v2x/          # V2X-LOS SCA 480 步（RSMA/SDMA/NOMA；summary_v2x.csv 等）
code/results/zhao_sca_K8/              # 低 SNR（旧 UMa-NLOS）SCA 480 步 + W-opt 重算
code/results/zhao_sca_smoke/           # SCA 单步 smoke（72.09→428.78 Mbps）
code/results/zhao_orig_fixed/          # Zhao 原设置修复后复跑：标量 MRT 五线、W-opt、真-h、Fig.6–9 扫描
code/results/zhao_alg3_K4/             # Algorithm 1–3：Zhao 原设置（K=4、M=8，16 episode）
code/results/zhao_alg3_v2x/            # Algorithm 1–3：V2X-LOS 480 步
code/results/zhao_alg3_smoke/          # Algorithm 1 自检 + Alg3 smoke
code/figs/los/               # 最终 7 张正文图（PNG 300dpi + PDF，含图 5-7 fig_fair）+ 备用 fig_main_bar + README
```

## 已知局限（写入论文 §6）

- 主线表 5-1 是固定 MRT 等功率的标量口径；已补式 (43)+Algorithm 2 的 SCA（cvxpy）与完整 CSI 的 W 数值优化，作为 §5.8 公平对照。表 5-3 的 SCA 基线为单起点 30 轮、ρ 外生；完整 Algorithm 1 与 Algorithm 3 已在 §5.9 按原文实现（V2、V3 PASS），但 Algorithm 1 未改变 ρ（`rho_changed=0/16`、0/480）、Alg3 与只 SCA 实质相同且初值敏感（ep0 在 ρ0=0.40/1.00 时仅 950.98/311.64 Mbps）；V2X-LOS 高 SNR 下 RSMA-SCA 仅 13.8% 达 1e-4 收敛、初值敏感（p_c=0.2 第 6 轮起失败，改 0.5 后 480/480 可行），是首次实测/下界；NOMA-SCA 高 SNR 首解 480 步全失败，表中 421.04 为 best-MRT 退化值；W-opt 是完整 CSI oracle、4×300 非全局最优且偏向强用户（min c≈c_min）；W-opt/SCA 只做默认点，未重做四类扫描。
- **原设置复现只到 V6 PARTIAL**：V1/V2/V3/V7 PASS，V5/V6 PARTIAL，V8（Fig.10）PARTIAL（简化扫描）。V4 PASS（第十九批补齐）；V5 的 Fig.10 已补做简化扫描（V8 PARTIAL；Fig.6/7/9 趋势 PASS，Fig.8 仅部分，Pmax=10 dBm 时 PSCom 不可行）；V6 在 W-opt 下 RSMA+≈SDMA（+0.54%，预算内打平）>> NOMA，真-h 下 NOMA 224.26 低于 SDMA 320.61（−30.1%），只算标量 MRT 默认点 PASS。Algorithm 3 的 (18) 中点近似需两处修补（V2X 的 1299/1779 次 Alg 1 调用触发 (18b)；ρ0=1.0 触发 (18a) 回退），初值敏感（ρ0=0.4/1.0 → ep0 950.98/311.64 Mbps）；原设置 480 步只有 16 个独立 episode（静态 block fading），配对 n=16 功效低。[23] 的 p0/A/B/C/ρmin/cmin 数值未得，p0=0.005 W 等为本文设定；不能写“完全复现”。
- 口径条件性：+191.3%/+25.21% 是标量 MRT 口径；W 优化后为 +20.6%/+267.1%（SCA +14.65%），排序从 RSMA+ > NOMA > PSCom-RSMA(0.2) > SDMA 变为 RSMA+ > SDMA >> NOMA；“RSMA 最高”在本文 V2X 主场景内跨口径/跨 SNR 稳健，但幅度与 NOMA/SDMA 次序不稳健；低 SNR 的 300× 噪声下 NOMA 掉到 SDMA 之下；“RSMA 优势只在高 SNR”不成立。原设置（K=4、M=8）复跑见 §5.9：标量 MRT 默认点排序复现（RSMA+ > NOMA > SDMA，NOMA 仅高 4.66%），但 RSMA+ 高 NOMA 64.67% 非“略低”，W-opt/真-h 下 NOMA 掉到 SDMA 之下，V6 只算 PARTIAL。
- 经复核修正了编码截断：动作 logit 截断 ±3 → ±8（ρ 可执行 [0.2503,0.9997]）；a 的零分量仍有约 0.03%–0.12% softmax 残余；p_c 网格（24 点）与 ρ 网格（7 点）仍是离散集。
- DDPG 动作范围：os2 p_c≤0.881、ρ∈[0.34,0.91]；os5 p_c≤0.9933、ρ∈[0.255,0.995]，仍到不了 0.995–0.999 与 1.00。os2 差距中 p_c 上界占 57.0%、给定 p_c 的 ρ/a 学习占 43.0%；os5 剩余差距主要来自 ρ/a 学习；DDPG-A(os5) 剩余 5.75e7（9.5%）来自 actor 的 p_c（0.988）与 0.998–0.999 的差别。
- 噪声扫描的旧非单调已随编码修复（±8）与 24 点近 1 网格消除，现 RSMA+ 随噪声 0.5→4× 单调下降 6.392→6.070→5.675→5.275e8。
- 参数多为本文设定；单 K（8）、单速度（50 km/h）；A/B/C 等无文献标定，[23] 的 p0/A/B/C/ρmin/cmin 数值未得。
- 低 SNR（旧 UMa-NLOS，γ0 均值 17.66 dB）的 480 步 SCA 对照与噪声×10–300 探针见 §5.8：RSMA-SCA 372.28≈W-opt 373.52 > SDMA-SCA 320.53（+16.1%），探针下 RSMA+ 仍最高，但幅度小于高 SNR 主表；旧“UMa-NLOS 下 RSMA≈SDMA/优势消失”的概括不再适用。
