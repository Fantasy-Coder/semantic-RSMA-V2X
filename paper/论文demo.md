# 论文 DEMO（状态快照版）

> **性质**：DEMO——用当前已验证的模型与实验结果搭出的论文骨架，所有数字**定稿到 commit `e286665`**（2026-12-20 18:10）。
> 后续在此基础上扩写与润色；数字的唯一权威来源是 `code/results/*/summary.json` 与 `docs/00-唯一主线.md`。
> **当前状态快照**：主线无已知 bug（B1/B1b/B2/B3 已修）；已记录瑕疵：NonSem (8,4) 收敛率 0.79（值稳定）、NOMA 参考线不收敛、f 单版本（f_PG）、相图无独立 holdout（2×2 有）、c_min 从未绑定、1/ρ 放大为 Zhao 继承定义。

---

# 面向 RSMA-V2X 网络的语义通信压缩比与波束联合分配研究

**关键词**：速率分拆多址（RSMA）；语义通信；V2X；压缩比分配；计算功率；逐次凸逼近

## 摘要（草）

面向车联网（V2X）下行链路，本文研究 Zhao 等 2025 提出的概率语义通信—RSMA（PSCom-RSMA）模型中的压缩比 $\rho$、公共速率分配 $\mathbf a$ 与波束 $\mathbf W$ 的联合分配问题。模型中语义速率 $c_k=(a_k+r_k^p)/\rho_k$ 随压缩比放大，而计算功率 $p_0\sum_k f(\rho_k)$ 与发射功率共享总预算。本文完成三项工作：（1）**按概率图范式推导计算负载曲线 $f_{\rm PG}(\rho)$**（分段线性、断点 0.70/0.40/0.25），并以无量纲参数 $\eta_{\max}=Kp_0f(\rho_{\min})/P_{\max}$ 取代有量纲 $p_0$，解耦用户数并消除参数断崖；（2）**实现并执行原文 Algorithm 1–3**（压缩比 0–1 定段贪心 ↔ SCA 波束优化）并附加对称多起点数值协议（RSMA/SDMA 各 6 独立起点、每次求解新建问题、功率投影、SDMA 解计入 RSMA 候选以保证 $R\ge S$ 严格成立）；（3）在 V2X highway-LOS 场景下做 **4 臂（$(K,M)\in\{(4,8),(4,4),(8,4),(8,8)\}$）× 4 档 $\eta_{\max}$ 的受控全因子实验**（24 seeds/格）。**核心结论（条件性）**：公平优化下 RSMA 对 SDMA 的增益随过载比 $K/M$ 单调——$K<M$ 精确打平（R/S=1.0000）、$K=M$ 小增益（1.011–1.026，95% CI>1）、$K>M$ 增益约 19%（R/S≈1.19，23–24/24 seeds）；该结论对 $\eta_{\max}$（0.2–0.8）不敏感，最优压缩比落在 $\rho_{\min}$ 边界（Algorithm 1 实测确认），公共流功率占比从轻载 ≈0% 随过载上升至 23–27%。在原文原设置（$K{=}4,M{=}8$）下复现得 RSMA≈SDMA 打平（SCA 0.9996 / W-opt 1.0028），与"轻载+完美 CSIT 下公共流退化"的理论预期一致。本文同时给出实测语义精度曲线 $A(\rho)$（DeepSC 变维信道编解码，4×压缩降 20.4%）作为理想 $1/\rho$ 语义速率的上界修正，并如实报告全部协议瑕疵与参数设定依据。

**Abstract (draft).** This thesis studies the joint compression-ratio, common-rate and beam allocation of the probabilistic semantic communication RSMA (PSCom-RSMA) model of Zhao et al. (2025) on V2X downlinks. We (1) derive the computation-load curve $f_{\rm PG}(\rho)$ (piecewise-linear, breakpoints 0.70/0.40/0.25) from the probability-graph paradigm and replace the dimensional $p_0$ with a load factor $\eta_{\max}$; (2) implement Algorithms 1–3 with a symmetric multi-start protocol that guarantees $R\ge S$ per seed; and (3) run a controlled $4\times4$ factorial (four $(K,M)$ arms × four $\eta$ levels, 24 seeds each) on a V2X highway-LOS channel. The conditional finding: under fair optimization the RSMA gain over SDMA is monotone in the overload ratio $K/M$ — exactly zero for $K{<}M$, 1.1–2.6% (CI-greater-than-one) for $K{=}M$, and about 19% for $K{>}M$ — insensitive to $\eta_{\max}$, with the optimal compression ratio at the lower bound and the common-stream power share rising from ~0% to 23–27% with overload. Under the original paper's setting ($K{=}4,M{=}8$) we reproduce an RSMA–SDMA tie, consistent with theory.

---

## 第 1 章 绪论

### 1.1 背景
- V2X 下行：RSU 配 $M$ 天线服务 $K$ 个车辆；3GPP TR 37.885 highway-LOS，$B=10$ MHz，$P_{\max}=30$ dBm。
- 语义通信把目标从"传多少比特"改为"传多少语义"：压缩比 $\rho$ 是速率乘子（$1/\rho$ 放大）但消耗计算功率 $p_0 f(\rho)$。
- RSMA 以"公共流+私有流"分层，在多用户间兼顾速率与干扰管理；文献预期其增益集中在过载（$K>M$）与不完美 CSIT 区。

### 1.2 问题
Zhao 2025（IEEE TCOM 73(9):7305–7319）提出 PSCom-RSMA 与问题 (12)，但其 §IV 参数"same as [23]"（[23] 未给数值），且原文未给求解器的初值/起点/收敛标准；直接照抄会把实现自由度变成结论自由度。

### 1.3 本文工作与贡献（3 条，诚实口径）
- **C1 受控复现与评价**：实现 Algorithm 1–3 + 对称数值协议（每方法 6 独立起点、逐次新建问题、功率投影、SDMA 解计入 RSMA 候选集），在 4 臂 × 4 η 全因子上给出"**RSMA 增益由过载比 K/M 驱动**"的条件性结论，2×2 部分经独立 holdout seeds（4000–4023）复现。
- **C2 计算负载的推导与无量纲化**：按概率图范式（Zhao 2024 的 $l(E)$ 分段线性）推导 $f_{\rm PG}(\rho)$；定义 $\eta_{\max}=Kp_0f(\rho_{\min})/P_{\max}$ 消除有量纲 $p_0$ 的断崖（旧口径 $p_0$=0.04→0.05 撞破功率上限导致优势塌到 1.02）并解耦 $K$。
- **C3 机理刻画**：ρ 最优在 $\rho_{\min}$ 边界（Alg1↔SCA 实测，非假设）；公共流功率占比随过载上升（0→3%→25%）；不完美 CSIT 下最优 $p_c$ 0.85–0.99（纯比特域亦然，机理注记）；实测 $A(\rho)$ 修正理想 $1/\rho$ 上界。

### 1.4 论文结构
（第 2 章模型 → 第 3 章算法 → 第 4 章实验设计 → 第 5 章结果 → 第 6 章结论与局限。）

## 第 2 章 系统模型与问题建模

### 2.1 场景与信道
$\mathbf h_k=\sqrt{\gamma_{0,k}}\,\mathbf u_k/\lVert\mathbf u_k\rVert$，$\mathbf u_k\sim\mathcal{CN}(0,\mathbf I_M)$；$\gamma_{0,k}$ 为 V2X highway-LOS 链路预算（$f_c$=5.9 GHz、3 dB 阴影、$d\in[30,300]$ m、50 km/h）。两档负载：轻载 $(4,8)$（=原文设置）、过载 $(8,4)$；因子补充 $(4,4),(8,8)$。

### 2.2 1-layer RSMA 信号与速率（原文式 (2)–(7)）
$\mathbf W=[\mathbf w_0,\dots,\mathbf w_K]$；公共流 $r_k^c$（全用户译码、SIC）、私有流 $r_k^p$（其余私有流当噪声）；$r_0^c=\min_k r_k^c$，$\sum a_k\le r_0^c$。

### 2.3 语义速率（原文式 (8)(9)）
$c_k=(a_k+r_k^p)/\rho_k$，$\rho_k\in[\rho_{\min},1]$（$\rho_{\min}=0.25$，本文设定），QoS $c_k\ge c_{\min}$（$5\times10^6$ bps，本文设定）。

### 2.4 计算负载 $f_{\rm PG}(\rho)$（本文推导）
按 Zhao 2024 概率图的轮次比较负载 $l(E)$（$E_n$ 递归 (19)、分段线性 (20)，斜率 $1/q_1, E_1/q_2, E_2/q_3$），取 $\rho:=1-E/M$、$q=(0.3,3/7,0.375)$ 使断点 $\{0.70,0.40,0.25\}$ 对齐文献口径，归一化 $f(1)=1$：
$$f_{\rm PG}(\rho)=\begin{cases}1+3.33(1-\rho),&0.70\le\rho\le1\\ 2.0+0.7(0.70-\rho),&0.40\le\rho\le0.70\\ 2.21+0.8(0.40-\rho),&0.25\le\rho\le0.40\end{cases}\quad(f(0.25)=2.33)$$
**诚实标注**：$\rho\leftrightarrow E$ 映射与 $q$ 为本文选择（原文未给）；$f_{\rm PG}$ 是"按概率图范式推导的一种 $f(\rho)$"，非唯一曲线。$p^{\rm comp}=p_0\sum_k f(\rho_k)$（原文式 (11)）。

### 2.5 无量纲负载因子（本文）
$$\eta_{\max}:=\frac{K\,p_0\,f(\rho_{\min})}{P_{\max}}\iff p_0=\frac{\eta_{\max}P_{\max}}{K f(\rho_{\min})},\qquad \eta_{\max}\in\{0.20,0.40,0.60,0.80\}$$
动机：旧有量纲口径 $p_0{=}0.04\to0.05$ 使 $K{=}8$ 的计算功耗从 0.992 W 撞破 $P_{\max}$（优势塌到 1.02）；$\eta_{\max}$ 解耦 $K$ 并把"计算功耗占比"变成显式实验变量。

### 2.6 问题（原文式 (12)）
$$\textbf{P1}\ \max_{\mathbf a,\mathbf W,\boldsymbol\rho}\ \sum_k c_k\quad\text{s.t.}\ (12a)\text{–}(12e)\text{（功率（含 }p^{\rm comp}\text{）、公共速率、}\rho\text{ 域、QoS）}$$

### 2.7 语义链与 $A(\rho)$ 的定位（附录线）
DeepSC 变维链路（语义编码器→信道编码器 $k(\rho)=\lceil16\rho\rceil$ 维→AWGN→信道解码器→语义解码器；4 层/128 维/1.76M 参数）实测 $A(\rho)$：SNR 0–20 dB 平均 BLEU-1 从 0.753（ρ=1）降至 0.599（ρ=0.25，−20.4%）；BLEU-4 −51.8%。**定位**：证明理想 $c_k$ 的 $1/\rho$ 放大是上界（即使 $A(\rho)/\rho$ 仍随压缩放大），不作主线耦合（$A$ 为 AWGN 平均常数、与瞬时 SINR 解耦的局限如实记录）。

## 第 3 章 求解算法

### 3.1 Algorithm 1（压缩比子问题）
(17)(18) 段中点 0–1 定段（穷举）→ (23) 初始化 → 按 $R_k=a_k+r_k^p$ 降序 → (24)(26) 逐用户贪心；SDMA 用 $a\equiv0$ 的同一规则。

### 3.2 Algorithm 2（$(\mathbf a,\mathbf W)$ 子问题，SCA 式 (43)）
引 $\alpha,\beta,\gamma,\delta$、一阶 Taylor（式 (42) 系数取 2——抽取文本缺失，按 Taylor 展开补）；Clarabel 求解 SOCP；功率投影（解在 $[P_{\rm tx},1.0001P_{\rm tx}]$ 超界时整体缩回）。

### 3.3 Algorithm 3（交替）
Alg1 ↔ Alg2，$E{=}4$ 轮，ρ 不变即停；全程保留最优可行点。

### 3.4 本文数值协议（原文未给，全部显式声明）
- 起点：$\rho_0\in\{0.25,0.55,1.0\}$（自下/中/自上）；W 起点 RSMA=6（MRT×3 $\rho_c$ + RZF×3）、SDMA=6（MRT+RZF+随机×4）、NonSem=7（+同 ρ=1 的 SDMA 解置零公共流）；
- **每次 SCA 新建 Problem**（防 warm-start 串状态）；SCA `max_iter=600, tol=1e-4, patience=2, solver_tol=1e-6, margin=1000/200 bps`；
- **结构起点**：SDMA 最优解（$\mathbf w_0{=}0$）计入 RSMA 候选集（1-layer RSMA ⊇ SDMA）→ 逐 seed $R\ge S$ 严格成立；
- **NonSem 功率口径**：$p_{\rm comp}{=}0$（原文定义"全部功率给传输"、Fig.6 判据"NonSem 不随 $p_0$ 变"；本文曾误用 $p_{\rm comp}{=}Kp_0$，已修复并使 NS 逐臂恒定）。

## 第 4 章 实验设计

- **因子**：$(K,M)\in\{(4,8),(4,4),(8,4),(8,8)\}$ × $\eta_{\max}\in\{0.2,0.4,0.6,0.8\}$ = 16 格；24 seeds/格（3000–3023）；2×2 部分另有独立 holdout（4000–4023，未参与任何诊断）。
- **统计**：以 seed 为单元；R/S 报 mean-of-ratio 与 ratio-of-means、配对差、bootstrap 95% CI；可行率/收敛率/$p_c$/ρ 形态/最佳起点类型。
- **公平性三问的自答**：① 对手同等预算与起点数（6:6，家族对称；SDMA 的随机起点只会抬高对手，方向保守）；② 无外生锁死（ρ 由 Alg1 优化、$p_c$ 由 SCA 决定、结构起点保证 R≥S）；③ 统计单元=seed。

## 第 5 章 结果

### 5.1 主表（16 格全因子；R/S 为 seed 级 mean-of-ratio [bootstrap 95% CI]）

| (K,M) | K/M | η=.20 | .40 | .60 | .80 |
|---|---:|---:|---:|---:|---:|
| (4,8) | 0.5 | 1.0000 [1,1] | 1.0000 | 1.0000 | 1.0000 |
| (4,4) | 1 | 1.0221 [1.0039,1.0509] | 1.0230 [1.0045,1.0518] | 1.0249 [1.0058,1.0535] | 1.0261 [1.0073,1.0532] |
| (8,8) | 1 | 1.0113 [1.0030,1.0220] | 1.0115 [1.0031,1.0225] | 1.0147 [1.0055,1.0255] | 1.0216 [1.0119,1.0329] |
| (8,4) | 2 | **1.1900** [1.1517,1.2256] | 1.1910 [1.1554,1.2246] | 1.1959 [1.1598,1.2291] | 1.1921 [1.1542,1.2286] |

绝对值（η=.6）：(4,8) R=S=1895.1；(4,4) 1486.5/1457.4；(8,8) 2759.1/2720.2；(8,4) 1634.0/1371.1 Mbps。可行率全 1.0；RSMA/SDMA 收敛率全 1.0。

### 5.2 K/M 归因（核心结论）
R/S 随过载比单调：0.5→**1.0000**（24/24 精确平局，$p_c$≈0.02%，RSMA 解退化为 SDMA）；1→1.011–1.026（6–15/24 严格胜，其余平局）；2→**≈1.19**（23–24/24）。既非 K 单独（(8,8) 仅 1.1–2.2%）亦非 M 单独（(4,4) 仅 2.3%），与 RSMA 文献的过载结论一致（不称因果证明）。

### 5.3 η 稳健性
四档 η 的 R/S 变化 <0.5%（(8,4)：1.190→1.196→1.192）；绝对吞吐随 η 单调降（计算挤占发射），但比值不动——结论不是参数甜点。

### 5.4 ρ 的最优形态
Alg1↔SCA 实测：最优解在全员 ρ=ρ_min（轻载 24/24、过载 22–24/24）；仅 1–2 个过载 seed 有逐用户混合 ρ（+57~101 Mbps，均值 +0.2–0.4%）。原因：$f_{\rm PG}$ 第三段斜率仅 −0.8，抬 ρ 省下的计算功率（≈1.5% $P_{\max}$）远抵不上 $1/\rho$ 放大损失。

### 5.5 公共流功率占比
$p_c$：轻载 ≈0.02%（退化）；$K{=}M$ 1–4%；过载 23–27%——公共流随过载被激活，是真正的双层混合（非 NOMA 端）。

### 5.6 原文设置复核（$K{=}4,M{=}8$，修复后代码，24 seeds）
多起点 SCA：RSMA 1160.01 ≈ SDMA 1160.35（0.9996 [0.9990,1.0000]，$p_c$ 0.01%）；W-opt：1151.51 ≈ 1146.34（1.0028 [0.9947,1.0136]，$p_c$ 1.31%）；标量 MRT 五线排序复现（RSMA+ 475.06 > SDMA 291.51 > NOMA 272.82 > NonSem 96.42）。与"轻载+完美 CSIT 公共流退化"的理论预期一致。

### 5.7 独立 holdout（2×2，seeds 4000–4023）
过载 η=.30/.60：R/S **1.1937** [1.1456,1.2328]（23/24）/ **1.2171** [1.1868,1.2455]（24/24）；轻载 1.000025/1.000007（打平）。方向与幅度复现。

### 5.8 NonSem 基线（功率口径修复后）
逐臂恒定：(4,8) 526.6、(4,4) 419.3、(8,8) 784.8、(8,4) 338.3 Mbps，不随 η 变（论文 Fig.6 性质精确成立）；R/NS 随 η 降（(8,4)：5.22→4.39）——语义压缩在 η 高时"买回"功率的真实效应。

### 5.9 语义精度（附录）
$A(1.0)=0.753\to A(0.25)=0.599$（BLEU-1，−20.4%；BLEU-4 −51.8%、exact −67.3%）；精度感知分配（scalar-MRT 口径）258.6 Mbps = 基线 404.4 的 63.9%，最优 ρ 剖面内点（均值 0.306、贴下界 62.5%）。

### 5.10 不完美 CSIT 机理注记（非主线）
旧标定下的记录：σ²=.25 时固定 $p_c{=}0.99$ 的便宜基线 474.1 > SAA 期望速率设计 434.7 > 标称 278.9；纯比特域（去 $1/\rho$）最优 $p_c$ 仍 0.85–0.99 → 公共流高配比是"过载+高 SNR+恒定误差"的物理结果，非代码 bug；SAA 不再单列为贡献。

## 第 6 章 结论与局限

### 6.1 结论（条件性）
公平优化协议下，1-layer RSMA 对 SDMA 的增益由过载比 $K/M$ 驱动：轻载精确打平、过载 ~19%、对 $\eta$ 稳健、ρ 最优在边界、公共流占比随过载激活；原文原设置复现为打平。

### 6.2 局限（全部如实）
1. 启发式求解（SCA+多起点），无最优性证书；2. $f_{\rm PG}$ 的 $\rho\leftrightarrow E$ 映射与 $q$ 为本文设定（原文未给），未做手设形状的双版本敏感性；3. $c_{\min}$ 在全部已测参数化下不活跃（QoS 未构成实际张力）；4. $1/\rho$ 放大为 Zhao 继承定义（实测 $A(\rho)$ 表明即使加权仍放大，作上界处理）；5. NonSem (8,4) 最佳起点收敛率 0.79（值稳定无尾部）、NOMA 为 MRT 参考线（SCA 不收敛）；6. 相图（4 臂×4 η）未跑独立 holdout（2×2 有）；7. $A(\rho)$ 与瞬时 SINR 解耦（AWGN 平均常数）；8. 单小区、静态 block fading、无时延/新鲜度约束。

## 参考文献
见 `docs/论文-参考文献-Zhao口径.md`（Zhao 2025 TCOM、Zhao 2024 JFI/probability graph、Clerckx/Joudeh RSMA 系列、Xie DeepSC 等）。

## 附录 A 数据与代码地图
- 主表：`code/results/exp_phase_alg3_rho/{rows.csv,summary.json}`（16 格，4431s+654s）
- ρ 优化验证：`code/results/exp_2x2_alg3_rho/`；2×2 多起点与 holdout：`code/results/recheck_2x2_multistart_v2{,_holdout}/`
- 原设置复核：`code/results/recheck_k4m8_fair/`；公式审计与 p_c 机理：`code/results/audit_framework/`
- 语义：`code/results/sem_deepsc_big/`、`sem_rsma_fusion/`；f_PG：`code/results/v2x_f_from_pg/`、`v2x_pg_repro/`
- 代码：`code/src/`（14 模块）+ `code/scripts/`（13 个主线脚本）
