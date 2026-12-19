# 面向 RSMA-V2X 网络的语义通信策略研究（以 Zhao 2025 为起点的 V2X highway-LOS 数值研究）

> **最终主线（2026-12-19 基础复核修复后定稿；公平对照见第十五批）**：照抄 Zhao 2025 (IEEE TCOM) 的模型与仿真结构（式 (2)–(12) + Algorithm 1 + 3 个文献基线 +
> 4 类单变量扫描 + 7 张结果图），把信道换成 **V2X highway LOS（3GPP TR 37.885）**，用 DDPG 作为学习法对照。
> 动作编码 logit 截断已由 ±3 放宽到 **±8**；PSCom-RSMA+ 的 $p_c$ 网格扩为 **24 点**（含 0.99/0.995/0.998/0.999）；DDPG 另以 `out_scale=5` 重训（4 seed × 24k）。
> 本页数字均为修复后最终值；主表权威表：`docs/结果-Zhao-第十三批-基础复核总表.md`；公平对照权威表：`docs/结果-Zhao-第十五批-波束W优化公平对照与低SNR探针.md`、`docs/结果-Zhao-第十四批-SCA实现与对照.md`。
> **主表 +191.3%/+25.21% 是固定 MRT 等功率、私有流等功率、1/M 期望干扰的标量口径**；W 优化后 RSMA+ 对 SDMA 仅 **+20.6%**、对 NOMA **+267.1%**；SCA 已按原文式 (43)+Algorithm 2 用 cvxpy/Clarabel 实现，另有低 SNR 对照与噪声探针。详见下文「W 优化 / SCA 公平对照（重要修正）」。
> 早前在 UMa-NLOS（600 m、6 dB 阴影）压力场景下的语义掩码、β 功率分配、K/车速扫描等只作**附录/历史**；旧 UMa-NLOS 批现另作低 SNR 的 SCA 对照与噪声探针（§5.8），不再概括为“RSMA 优势消失”。

> **复现状态（2026-12-19 上午，诚实版）：还没有复现 Zhao 原文的结论。** 原文的排序「PSCom-RSMA 最高、PSCom-NOMA 略低、PSCom-SDMA 紧随其后」在我们的任何口径下都没有同时出现：标量 MRT 口径为 RSMA+ > NOMA >> SDMA，W-opt/SCA 口径为 RSMA+ > SDMA >> NOMA；只保住了「RSMA 最高、非语义最低」。且下文全部数字来自**本文自设的 V2X highway-LOS 标量 MRT 模型**（K=8、M=4、p0/A/B/C/cmin 等自设），不是原文的仿真设置（K=4、M=8、128.1+37.6log d、4 dB、[23] 参数）；完整 Algorithm 3（ρ 的 0–1 定段 + Alg 1 与 SCA 交替）也没做。详见 `docs/反思-我把复现做坏了.md` 与 `docs/原文口径对照表.md`。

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

**排序与 Zhao 原文只在“RSMA 最高、非语义最低”上一致**：主表标量 MRT 口径为 RSMA+ > NOMA > RSMA(0.2) > SDMA > NonSem，NOMA 与 SDMA 的次序和 +132.6% 差距与原文“NOMA 略低、SDMA 紧随”不一致；W 优化公平口径（下节）为 RSMA+ > SDMA >> NOMA，NOMA/SDMA 次序同样不一致。+191.3%/+25.21% 是标量 MRT 口径，不能当作公平波束优化下的结构优势。
**RSMA+ 对 NOMA +25.21%**（配对 t=79.63，p=4.36e−6，4/4 seed 均高）；对 RSMA(0.2) +144.5%、SDMA +191.3%、NonSem 8.56×、Random +343.8%、Even +715.7%、Zhao-Ref 9.765×。
默认点 p_c 选择：0.999×406 拍、0.998×74 拍（p_c=1.00 与 ≤0.98 均 0 拍）；8 户全取 ρ=0.25，p_comp=0.124 W（占 Pmax 12.39%）。p_c→1⁻ 时极小私有功率的 SINR 上界 M/(K−1)=4/7（约 6.5 Mbps/户），p_c=1 时严格为 0，故最优 p_c 在 0.998–0.999 而非 1。

## W 优化 / SCA 公平对照（重要修正）

> 2026-12-19 第十五批 + 第十四批。V2X-LOS 480 步（4 评测 seed × 4 episode），同 h、同 ρ、同 P_tx，四方案同一批 h；标量 MRT=表 5-1 主表口径，真-h=同 h 的 MRT-realized，W-opt=完整 CSI 下 4 起点×300 步 Adam，SCA=原文式 (43)/Algorithm 2 的 cvxpy/Clarabel 单起点 30 轮实现（ρ 外生；非完整 Algorithm 3）。单位 Mbps；SCA ± 为 480 步样本 std（ddof=1）。

| 方案 | 标量 MRT（主表口径） | 真-h MRT-realized | W-opt（4×300） | SCA（30 轮） |
|---|---:|---:|---:|---:|
| PSCom-RSMA+ | 606.98 | 493.07 | **1724.58** | **1750.21 ± 170.46** |
| PSCom-RSMA(0.2) | 248.30 | 228.35 | 1735.94 | — |
| PSCom-SDMA | 208.39 | 223.46 | **1430.24** | **1526.53 ± 115.01** |
| PSCom-NOMA | 484.77 | 410.33 | **469.74** | 421.04 ± 30.30† |

† NOMA-SCA 的 (43) 首解 480 步全部失败，421.04 是 best-MRT 退化值，不是有效 SCA 结果。RSMA(0.2) 与 RSMA+ 同 ρ=0.25，其 W-opt 实为同一问题（1735.94 vs 1724.58 差 0.66% 来自 Adam 局部最优噪声），SCA 未单列。数据：`code/results/zhao_beam_fair/`、`code/results/zhao_sca_K8_v2x/`；图 5-7：`code/figs/los/fig_fair.png`（双面板：左四方案×4 口径，右低 SNR 探针）。

- **主表口径与结论**：+191.3%（RSMA+ vs SDMA）、+25.21%（vs NOMA）是固定 MRT 等功率、私有流等功率、1/M 期望干扰的标量口径。W 优化后：RSMA+ 1724.58 > SDMA 1430.24 > NOMA 469.74 Mbps，RSMA+ 对 SDMA 仅 **+20.6%**（1724.58/1430.24=1.2058，SDMA=RSMA+ 的 82.9%，451/480 步 RSMA+ 更高），对 NOMA **+267.1%**（NOMA 仅 RSMA+ 的 27.2%，SDMA 反超 NOMA 3.04×，480/480 步）。
- **排序**：W-opt/SCA 口径 **RSMA+ > SDMA >> NOMA**；主表 MRT 口径 RSMA+ > NOMA > RSMA(0.2) > SDMA。与 Zhao 原文“RSMA 最高、NOMA 略低、SDMA 紧随”**只保住“RSMA 最高”**；NOMA/SDMA 次序两种口径都不一致。
- **W 优化后 SDMA 大幅追近**：SDMA 208.39→1430.24（×6.86）、RSMA+ 606.98→1724.58（×2.84）、NOMA 484.77→469.74（−3.1%；相对直接标量式 487.75 为 ×0.963；单公共波束 max-min 受最弱用户限制，W-opt 收益小）。W-opt 是完整 CSI oracle（72 维）、4×300；32 步 8×600 抽查提示 RSMA+ +4.7%、SDMA +8.0%、NOMA +0.1%（按比例外推 RSMA+/SDMA 约 +17%，仍远低于 +191%）；解偏强用户（RSMA+ 平均 min c=0.205 Mbps ≈ c_min=0.2）。
- **SCA 与 W-opt 同量级**：RSMA-SCA 1750.21±170.46 vs W-opt 1724.58（均值 +1.49%、配对中位 −0.41%、230/480 步 SCA 更高）；SDMA-SCA 1526.53±115.01 vs W-opt 1430.24（+6.73%）；RSMA-SCA 对 SDMA-SCA **+14.65%**（465/480 步更高，中位比 1.152），对 NOMA-SCA 4.16×（NOMA 为退化值）；W-opt 多起点更稳，SCA 单起点存在 −84.6% 级坏点。
- **SCA 的 caveats**：式 (43)+Algorithm 2 由 `code/src/zhao_sca.py`、`code/scripts/zhao_sca_bench.py` 实现（cvxpy 1.7.5/Clarabel 0.11.1，`is_dcp()=True`、`is_dpp()=True`，每解 (43) 约 5–20 ms、单步 30 轮约 0.3 s）；式 (42) 按带系数 2 的一阶 Taylor。高 SNR 下 RSMA-SCA 用 p_c=0.2 MRT 初值时第 6 轮起失败，改 p_c=0.5 后 480/480 可行；单起点 30 轮仅 **13.8%** 达 1e-4 收敛（415/480 达上限）、p_c 占比均值 0.208（W-opt 为 0.0175），是**首次实测/下界**不是收敛值；NOMA-SCA 首解 480 步全失败（421.04 为 best-MRT 退化）；SDMA-SCA 480/480 可行、91.7% 收敛、无 (42)。外层 Algorithm 3 的 ρ 子问题（(16)–(26) 0–1 定段 + Algorithm 1）未照抄，ρ 外生取自 24 点 p_c 网格解或 `solve_coord(pc=0.2)`，严格说只是“式 (43)+Algorithm 2 的 SCA + 外生 ρ”。
- **标量 MRT 高 SNR 下偏高**：RSMA+ 标量 607.59 vs 真-h MRT-realized 493.07（+23.2%）；NOMA 487.75 vs 410.33（+18.9%）；RSMA(0.2) 248.55 vs 228.35（+8.9%）；SDMA 208.60 vs 223.46（−6.6%）。原因：单个 w0 不可能对全部用户同时达到 p_c γ0,k，1/M 只是私有干扰期望。
- **W-opt 的 ρ 与 p_c**：V2X-LOS 下 RSMA+ 与 RSMA(0.2) 的 ρ 全为 0.25，W-opt 是同一问题；1735.94 vs 1724.58 的 0.66% 差来自 Adam 局部最优噪声。RSMA+ W-opt 的 p_c 占比均值 0.0175（1.7%），与标量解 p_c≈0.999 完全不同，说明 W 优化后最优解以私有波束为主；SCA 的 p_c 占比 0.208。
- **低 SNR（旧 UMa-NLOS，γ0 均值 17.66 dB，480 步；与 V2X-LOS 不可横比）**：RSMA-SCA 372.28±125.66 ≈ W-opt 373.52±126.19（−0.29%、中位 −0.02、222/480 SCA 更好）> SDMA-SCA 320.53±145.16（RSMA 均值 +16.1%、中位 +2.69%、452/480 步）> NOMA-SCA 10.21±7.31；W-opt 8×600（12 步子集）只比 4×300 高 0.11%，SCA 从 W-opt8 热启动只 +0.01% → 低 SNR 下 SCA≈W-opt。数据：`code/results/zhao_sca_K8/`；单步 smoke（72.09→428.78 Mbps，30 轮）：`code/results/zhao_sca_smoke/`。
- **低 SNR 噪声探针（噪声×10/30/100/300；2 seed×2 ep=120 步/点；repair 开；MRT 标量口径；e8 bps）**：RSMA+ 4.610/3.972/3.256/2.579；NOMA 3.359/2.729/2.046/1.445；RSMA(0.2) 2.470/2.443/2.356/2.157；SDMA 2.077/2.062/2.013/1.894；NonSem 0.705/0.696/0.667/0.602。→ RSMA+ 仍最高（300× 比 SDMA +36.2%、比 NOMA +78.5%）；NOMA 在 300× 掉到 SDMA 之下（1.445<1.894<2.157，e8 bps）；RSMA+/SDMA 倍数 2.22→1.93→1.62→1.36 随噪声收窄（与 Zhao 原文方向一致）。**“RSMA 优势只在高 SNR”不成立**；“RSMA 最高”跨 SNR/口径稳健，但幅度及 NOMA/SDMA 次序是条件性的。
- **局限**：W-opt 为完整 CSI oracle、4×300 非全局最优且偏强用户；SCA 是式 (43)+Algorithm 2 的单起点 30 轮 + 外生 ρ，未照抄完整 Algorithm 3 的 ρ 子问题，高 SNR 下结果非收敛值；NOMA-SCA 高 SNR 退化；完整 h 为逐时隙 i.i.d. 瑞利方向，非真实 V2X 小尺度信道；W-opt/SCA 仅做默认点，未重做四类扫描；低 SNR 探针仅 120 步/点且只跑标量 MRT 线。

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

- `docs/论文-第1章-Zhao口径.md`（绪论，已按复核修复后数字与公平对照更新）
- `docs/论文-第2章-Zhao口径.md`（系统模型，参数表 V2X highway LOS；模型未变）
- `docs/论文-第3-6章-V2X-LOS.md`（方法/仿真设置/结果/结论，13661 汉字 / 约 5.91 万字符，7 图 3 表）
- 合并稿：`paper/论文初稿-V2X-LOS.md`、`paper/论文初稿-V2X-LOS.docx`（需按本页数字重新合并）
- 结果：`docs/结果-Zhao-第十二批-编码修复后扫描A.md`、`...扫描B.md`、`docs/结果-Zhao-第十三批-基础复核总表.md`、`docs/结果-Zhao-第十四批-SCA实现与对照.md`、`docs/结果-Zhao-第十五批-波束W优化公平对照与低SNR探针.md`、`docs/学习/09-Zhao原文结论vs我们结果-差异清单.md`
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
code/src/zhao_channel.py     # Zhao 原设置信道（K=4,M=8,128.1+37.6log d）——一致性旁证用
code/src/zhao_sca.py         # 式(43)+Algorithm 2 SCA（cvxpy/Clarabel；is_dcp/is_dpp=True）
code/src/zhao_beam_baselines.py # SDMA/NOMA W-opt 基线 + 共用 Adam 优化器
code/scripts/zhao_sweep_zhao.py / zhao_sweep_rsmaplus.py / zhao_bench.py / zhao_train.py / zhao_hybrid_eval.py / zhao_plot_los.py / zhao_plot_hybrid.py
code/scripts/zhao_beam_fair.py / zhao_sca_bench.py / zhao_plot_fair.py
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
code/figs/los/               # 最终 7 张正文图（PNG 300dpi + PDF，含图 5-7 fig_fair）+ 备用 fig_main_bar + README
```

## 已知局限（写入论文 §6）

- 主线表 5-1 是固定 MRT 等功率的标量口径；已补式 (43)+Algorithm 2 的 SCA（cvxpy）与完整 CSI 的 W 数值优化，作为 §5.8 公平对照。但 SCA 为单起点 30 轮、ρ 外生（未复现完整 Algorithm 3 的 ρ 子问题）；V2X-LOS 高 SNR 下 RSMA-SCA 仅 13.8% 达 1e-4 收敛、初值敏感（p_c=0.2 第 6 轮起失败，改 0.5 后 480/480 可行），是首次实测/下界；NOMA-SCA 高 SNR 首解 480 步全失败，表中 421.04 为 best-MRT 退化值；W-opt 是完整 CSI oracle、4×300 非全局最优且偏向强用户（min c≈c_min）；W-opt/SCA 只做默认点，未重做四类扫描。
- 口径条件性：+191.3%/+25.21% 是标量 MRT 口径；W 优化后为 +20.6%/+267.1%（SCA +14.65%），排序从 RSMA+ > NOMA > PSCom-RSMA(0.2) > SDMA 变为 RSMA+ > SDMA >> NOMA；“RSMA 最高”跨口径/跨 SNR 稳健，但幅度与 NOMA/SDMA 次序不稳健；低 SNR 的 300× 噪声下 NOMA 掉到 SDMA 之下；“RSMA 优势只在高 SNR”不成立。
- 经复核修正了编码截断：动作 logit 截断 ±3 → ±8（ρ 可执行 [0.2503,0.9997]）；a 的零分量仍有约 0.03%–0.12% softmax 残余；p_c 网格（24 点）与 ρ 网格（7 点）仍是离散集。
- DDPG 动作范围：os2 p_c≤0.881、ρ∈[0.34,0.91]；os5 p_c≤0.9933、ρ∈[0.255,0.995]，仍到不了 0.995–0.999 与 1.00。os2 差距中 p_c 上界占 57.0%、给定 p_c 的 ρ/a 学习占 43.0%；os5 剩余差距主要来自 ρ/a 学习；DDPG-A(os5) 剩余 5.75e7（9.5%）来自 actor 的 p_c（0.988）与 0.998–0.999 的差别。
- 噪声扫描的旧非单调已随编码修复（±8）与 24 点近 1 网格消除，现 RSMA+ 随噪声 0.5→4× 单调下降 6.392→6.070→5.675→5.275e8。
- 参数多为本文设定；单 K（8）、单速度（50 km/h）；A/B/C 等无文献标定。
- 低 SNR（旧 UMa-NLOS，γ0 均值 17.66 dB）的 480 步 SCA 对照与噪声×10–300 探针见 §5.8：RSMA-SCA 372.28≈W-opt 373.52 > SDMA-SCA 320.53（+16.1%），探针下 RSMA+ 仍最高，但幅度小于高 SNR 主表；旧“UMa-NLOS 下 RSMA≈SDMA/优势消失”的概括不再适用。
