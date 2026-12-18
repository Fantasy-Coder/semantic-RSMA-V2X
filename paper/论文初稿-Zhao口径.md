# 第 1 章 绪论

## 1.1 研究背景

车联网（V2X）下行链路中，路侧单元（RSU）需要在有限时频与功率预算内同时服务多辆车。随着协同感知、编队行驶等业务普及，待传数据从"比特"上升为"语义"：同一路段的多辆车对同一场景的理解高度冗余，传输的价值不再由"收到多少比特"单独决定，而取决于"语义被还原到什么程度、还原了多少"。若仍用传统比特级通信的视角做资源分配，会出现两个矛盾：一方面，边缘用户信道弱、可传比特少，制约整体；另一方面，语义信息本身带有可压缩性与概率结构，压缩得越狠，计算代价越高，且可以换取更多的语义内容传输——通信与计算因此耦合。

速率分拆多址接入（Rate-Splitting Multiple Access, RSMA）把下行消息拆成公共部分与私有部分，公共流先被所有用户解码并经 SIC 擦除，私有流再各自解码，在"全干扰"与"全正交"之间给出连续过渡；与 NOMA、OMA 相比，它在高负载与信道差异大的场景下更能兼顾速率与公平性。把语义压缩比、公共速率分配与 RSMA 的波束/功率一起优化，是近年语义通信与多址技术交叉的一条主线。

## 1.2 国内外研究现状

**（1）RSMA 资源分配。** Mao 等与 Clerckx 等系统建立了 1-layer RSMA 的速率模型与预编码优化框架；Yang 等把 RSMA 用于能效优化，给出公共速率 `c_0=min_k c_k`、公共速率分配 `Σa_k≤c_0` 以及公共/私有并行的时间线，是本文公共流建模的直接依据。

**（2）概率图语义通信与压缩比。** Zhao 等（IEEE TCOM, 2025）提出概率语义通信（PSCom）与 RSMA 结合的 CR-RSMA 框架：用户与基站共享概率图，发送端用语义压缩比 `ρ_k` 省略概率图上可推断的关系，得到语义速率 `c_k=(a_k+r_k^p)/ρ_k` 与分段线性的计算负载 `f(ρ_k)`；问题是在总功率（含计算功率）、公共速率分配、压缩比与最小语义速率约束下最大化语义速率之和，并用「压缩比贪婪 + SCA 波束」的两层交替求解。本文即在这一主干上展开。

**（3）语义通信的其他路线。** Xie 等（DeepSC）用深度网络直接做端到端语义编解码，观察到语义相似度随 SNR 呈 S 形饱和；Liu 与 Clerckx 用逻辑斯蒂函数刻画语义相似度—SNR 关系，并反解达到目标保真度所需的 SNR 门限；CoSC 在多车协同感知中用置信度图 + 二值掩码决定"传哪些语义符号"，并以共享上下文做条件解码；Chen 等用逐 `M` 拟合的 sigmoid 语义质量映射处理语义—比特共存。Shao 等把 DeepSC 语义相似度与语义符号数用于 V2X 频谱共享与资源分配。

**（4）学习类资源分配。** 多篇工作用 DDPG、TD3、SAC 等连续动作 DRL 求解 RSMA 的功率/带宽/语义符号数分配；Zhang 等（2026）用 SAC 解上行 RSMA 并指出 DDPG/TD3 在连续高维动作下易退化。DRL 的优势是推理快、无需逐时隙求解非凸优化；其代价是训练预算与约束满足。

## 1.3 本文研究问题与贡献

本文以 Zhao 等（2025）的 PSCom-RSMA 模型为主干，把信道替换为 V2X 下行（3GPP UMa-NLOS、4 天线 MRT、时变车速），研究：

1. **用 DDPG 能否解 Zhao 的式 (12)**：与原文的 SCA 交替求解相比，学习法能否在同等评测下接近数值参照解？
2. **波束优化还有多大空间**：原文 §III-B 的 SCA 波束优化在本文的 MRT 等功率退化下被省略；补上数值 W 优化后语义速率能提升多少？
3. **能否借 CoSC 的语义掩码 / SNR 自适应**：在 Zhao 的压缩比模型上再加"传哪些语义单元"的掩码，能否带来语义质量—速率的收益？

主要工作：

- **复现 Zhao 2025 的主干**：式 (2)–(12)、Algorithm 1、定理 1 与式 (31)–(43) 在固定波束下的闭式退化；对独立瑞利 MRT 的干扰项做 1/M 期望修正；给出两套参照解（照抄的 Algorithm 1 与 ρ 坐标搜索参照解 Zhao-Ref+）。
- **DDPG 求解式 (12)**：动作 2K+1（公共功率占比、公共速率分配、压缩比），奖励相对 Even 归一；4 个训练 seed、24k 步后 Σc_k 约为数值参照解 Zhao-Ref+ 的三分之二（5.669e7 vs 8.522e7，66.5%），c_min 满足率 0.880 低于参照解的 0.912。开启 c_min 可行性投影并重训（DDPG-24k+repair）后为 5.920e7（69.5%）、c_min 满足率 0.994，但仍未追上参照解；同一 24k checkpoint 仅评测开投影只把 c_min 满足率抬到 0.9865，Σc 基本不变（5.672e7）。
- **补全 W 波束优化的数值实现**：在完整信道上用多起点数值优化 W，全 480 步协议下 Σc_k 从 97.06 提到 373.44 Mbps（均值之比 3.85×，480/480 步提升，配对差 +276.38 ± 118.27 Mbps），说明波束方向是剩余最大增益来源。
- **稳健性与负结果**：K=2–12 九点与车速 20–100 km/h 六点（均 8 seed×8 episode）扫描显示，K 间绝对差异不显著（ANOVA p=0.112）、车速无显著影响（p=0.786），仅相对排序稳定；把 CoSC 式置信度掩码与 Liu 的 SNR 反解门限接到 Zhao 模型上，`Q_ok` 全为 0、c_min 满足率跌到 0.060，判定 No-Go；另将 β 功率分配动作（3K+1 维）接入 DDPG 后，24k+repair 的 Σc 为 5.3401e7，比等功率动作的 5.920e7 低 9.8%，亦为负结果，不作主方法。

## 1.4 论文结构

第 2 章给出照抄 Zhao 2025 的系统模型与问题建模；第 3 章给出 DDPG 方法、参照解与 W/掩码扩展；第 4 章为实验设置；第 5 章为结果；第 6 章为结论与局限。

---

> 注：本章为 Zhao 口径重写版；原「共享语义基座 + 私有增量」模型（中期稿）已作废，仅保留在 git 历史与 `docs/口径-v2.md` 中。


---

# 第 2 章 系统模型与问题建模

> 本章模型、公式与算法均取自 Zhao 等 2025 年 IEEE TCOM 论文《Compression Ratio Allocation for Probabilistic Semantic Communication With RSMA》（T. Zhao et al., vol. 73, no. 9, pp. 7303–7316, Sept. 2025）。**公式编号沿用原文编号**，每式后注明对应关系与原文行号（行号指 `envs/tmp/pdftext/Zhao2025_CR_RSMA.txt`），便于逐条核对。本文只把原文的通用 MISO 下行信道换成 V2X 信道，并把波束固定为 MRT 等功率；模型本身不改。原文未给的数值在 2.7 节标注"本文设定"。

## 2.1 场景描述

考虑 V2X 下行链路：单个 RSU（路侧单元）配置 $M=4$ 根天线，工作于 5.9 GHz 车联网频段，带宽 $B=10$ MHz，同时服务 $K$ 辆单天线车辆，采用 1-layer RSMA 与 4 天线 MRT 等功率波束。RSU 与每辆车共享一份概率图作为语义知识库：RSU 把第 $k$ 辆车的原始数据 $D_k$ 压缩为语义数据 $C_k$（压缩比 $\rho_k$）后经 RSMA 下发；车辆用本地概率图做语义推理，恢复原始数据。车辆运动带来多普勒与时变快衰落，信道按 3GPP TR 38.901 UMa-NLOS 建模，记为 $\mathbf{h}_k\in\mathbb{C}^{M\times1}$。

Zhao 原文 §II 考虑"一个 $M$ 天线基站 + $K$ 个单天线用户"的通用 MISO 下行，未指定 $\mathbf{h}_k$ 的分布；本文只把 $\mathbf{h}_k$ 具体化为上述 V2X 信道（3GPP UMa-NLOS、车速、4 天线）。式 (2)–(12) 的 RSMA 信号模型、语义模型与优化问题与原文一致，差异仅在信道与波束取值，见 2.6 节与文末清单。

## 2.2 1-layer RSMA 信号与速率

**发射信号（式 (2)）**

$$
\mathbf{x}=\sum_{k=1}^{K}\mathbf{w}_k s_k+\mathbf{w}_0 s_0 \tag{2}
$$

其中 $\mathbf{w}_k\in\mathbb{C}^{M\times1}$ 为承载用户 $k$ 私有消息 $s_k$ 的波束，$\mathbf{w}_0\in\mathbb{C}^{M\times1}$ 为公共消息 $s_0$ 的波束；$s_k$ 与 $s_0$ 均已归一化为单位功率。对应 Zhao 式 (2)（原文 L440–443）。

**接收信号（式 (3)）**

$$
y_k=\mathbf{h}_k^{H}\mathbf{x}+n=\sum_{i=1}^{K}\mathbf{h}_k^{H}\mathbf{w}_i s_i+\mathbf{h}_k^{H}\mathbf{w}_0 s_0+n \tag{3}
$$

其中 $\mathbf{h}_k^{H}$ 为信道共轭转置，$n\sim\mathcal{CN}(0,\sigma^2)$ 为加性高斯白噪声，$\sigma^2$ 为噪声功率。对应 Zhao 式 (3)（原文 L450–457）。

**公共流速率（式 (4)）**

所有用户先解公共消息 $s_0$，此时把全部私有流当噪声：

$$
r_k^{c}=B\log_2\left(1+\frac{\left|\mathbf{h}_k^{H}\mathbf{w}_0\right|^2}{\sum_{i=1}^{K}\left|\mathbf{h}_k^{H}\mathbf{w}_i\right|^2+\sigma^2}\right) \tag{4}
$$

其中 $B$ 为带宽，$r_k^{c}$ 为用户 $k$ 解码公共流 $s_0$ 的可达速率。对应 Zhao 式 (4)（原文 L461–469）。

**私有流速率（式 (5)）**

1-layer RSMA 下，用户重构并消去公共流后再解自己的私有流，并把其余用户的私有流当噪声：

$$
r_k^{p}=B\log_2\left(1+\frac{\left|\mathbf{h}_k^{H}\mathbf{w}_k\right|^2}{\sum_{i=1,\,i\neq k}^{K}\left|\mathbf{h}_k^{H}\mathbf{w}_i\right|^2+\sigma^2}\right) \tag{5}
$$

其中 $r_k^{p}$ 为用户 $k$ 私有消息的可达速率；分母不含 $i=k$ 项，私有流之间不做 SIC，这是 1-layer RSMA 与多层 RSMA 的区别。对应 Zhao 式 (5)（原文 L479–487）。

**公共消息速率与公共速率分配（式 (6)(7)）**

公共消息由各用户消息中的公共部分汇聚而成，所有用户都必须能解出，故公共消息速率取各用户解码速率的最小值：

$$
r_0^{c}=\min_{k\in\mathcal{K}} r_k^{c} \tag{6}
$$

其中 $\mathcal{K}=\{1,\dots,K\}$ 为用户集合。对应 Zhao 式 (6)（原文 L490–492）。设公共消息中分配给用户 $k$ 的速率为 $a_k$，则必须满足

$$
\sum_{k=1}^{K}a_k\le r_0^{c} \tag{7}
$$

其中 $a_k\ge0$ 即后续优化变量之一。对应 Zhao 式 (7)（原文 L493–497）；式 (7) 保证任意用户都能完整解出公共消息，$a_k$ 在式 (9) 中计入用户 $k$ 的语义速率。

## 2.3 语义压缩比与语义速率

**语义压缩比（式 (8)）**

$$
\rho_k=\frac{\operatorname{size}(C_k)}{\operatorname{size}(D_k)} \tag{8}
$$

其中 $\operatorname{size}(\cdot)$ 以比特计，$D_k$ 为用户 $k$ 的原始数据，$C_k$ 为压缩后的语义数据，$\rho_k$ 为语义压缩比；$\rho_k=1$ 表示不压缩。对应 Zhao 式 (8)（原文 L503–506）。

**语义速率（式 (9)）**

$$
c_k=\frac{1}{\rho_k}\left(a_k+r_k^{p}\right) \tag{9}
$$

其中 $c_k$ 为用户 $k$ 的语义速率，即折算到原始数据上的等效传输速率。乘 $1/\rho_k$ 是因为压缩后单个比特承载的语义信息多于原始数据的一个比特；当 $\rho_k=1$ 时式 (9) 退化为常规速率 $a_k+r_k^{p}$。对应 Zhao 式 (9)（原文 L507–516）。公共部分 $a_k$ 与私有部分 $r_k^{p}$ 均计入用户 $k$，这是公共速率分配与压缩比耦合的来源。

## 2.4 计算负载与计算功率

**计算负载（式 (10)）**

RSU 基于概率图做语义压缩，压缩比越低，所需条件概率的维度越高，计算负载越大；原文将其建模为 $D$ 段分段线性函数：

$$
f(\rho)=
\begin{cases}
A_1\rho+B_1, & C_1<\rho\le 1,\\
A_2\rho+B_2, & C_2<\rho\le C_1,\\
\quad\vdots\\
A_D\rho+B_D, & C_D\le\rho\le C_{D-1},
\end{cases}\tag{10}
$$

其中 $A_d<0$ 为各段斜率，$B_d>0$ 为常数项（保证相邻段在边界处连续），$C_d$ 为段边界并规定 $C_0=1$，$f(\rho)$ 为压缩比 $\rho$ 对应的计算负载。因 $A_d<0$ 且越靠下的段斜率绝对值越大，$\rho$ 越小则 $f(\rho)$ 越大且增长越快。对应 Zhao 式 (10)（原文 L530–559，图示见原文 Fig. 4）。

**计算功率（式 (11)）**

$$
p_k^{c}=f(\rho_k)\,p_0 \tag{11}
$$

其中 $p_k^{c}$ 为用户 $k$ 语义压缩所需计算功率，$p_0>0$ 为与芯片架构有关的计算功率系数。对应 Zhao 式 (11)（原文 L560–565）。

## 2.5 优化问题

优化变量为公共速率分配 $\mathbf{a}=[a_1,\dots,a_K]^{T}$、波束矩阵 $\mathbf{W}=[\mathbf{w}_0;\mathbf{w}_1;\dots;\mathbf{w}_K]$ 与压缩比 $\boldsymbol{\rho}=[\rho_1,\dots,\rho_K]^{T}$。以最大化 $K$ 个用户的语义速率之和为目标：

$$
\max_{\mathbf{a},\mathbf{W},\boldsymbol{\rho}}\;\sum_{k=1}^{K}c_k \tag{12}
$$

约束为

$$
\sum_{k=0}^{K}\left\|\mathbf{w}_k\right\|^{2}+\sum_{k=1}^{K}p_k^{c}\le P^{\max} \tag{12a}
$$

$$
\sum_{k=1}^{K}a_k\le r_0^{c} \tag{12b}
$$

$$
a_k\ge 0,\quad\forall k\in\mathcal{K} \tag{12c}
$$

$$
\rho_k^{\min}\le\rho_k\le 1,\quad\forall k\in\mathcal{K} \tag{12d}
$$

$$
c_k\ge c_k^{\min},\quad\forall k\in\mathcal{K} \tag{12e}
$$

其中 $P^{\max}$ 为 RSU 总功率上限（发射与计算功率之和），$\rho_k^{\min}$ 为压缩比下限，$c_k^{\min}$ 为用户最小可接受语义速率。式 (12a) 为总功率约束，体现"压缩省通信功率、但增加计算功率"的折中；式 (12b) 同式 (7)，保证公共消息可被所有用户解码；式 (12c) 为非负约束；式 (12d) 限定压缩比范围；式 (12e) 为用户最低语义速率要求。以上对应 Zhao 式 (12)(12a)–(12e)（原文 L579–608）。

问题 (12) 中 $\mathbf{a}$、$\mathbf{W}$、$\boldsymbol{\rho}$ 三者耦合，目标与约束均非凸，且 $f(\rho)$ 分段不光滑，多项式时间内难以求得最优解，原文因此给出次优的交替迭代算法（原文 §III）。

## 2.6 求解思路

原文采用两层交替结构（原文 Algorithm 3）：固定 $(\mathbf{a},\mathbf{W})$ 求 $\boldsymbol{\rho}$ 的压缩比子问题；固定 $\boldsymbol{\rho}$ 求 $(\mathbf{a},\mathbf{W})$ 的速率分配与波束设计子问题；两层交替直至式 (12) 目标收敛。

**压缩比子问题（原文式 (13)–(28)、算法 1、定理 1）**

固定 $\mathbf{a}$ 与 $\mathbf{W}$ 后，子问题目标为 $\sum_k (a_k+r_k^{p})/\rho_k$，约束为式 (12a) 的计算功率部分、式 (12d) 与式 (12e)。为处理 $f(\rho)$ 的分段性，原文引入 0-1 变量 $\theta_{kd}$ 标记用户 $k$ 所在段（式 (14)(15)），用段中点 $\rho_d=(C_{d-1}+C_d)/2$（式 (17)）将其近似为 0-1 规划（式 (18)）；确定段号 $D_k$ 后，$f(\rho)$ 在段内为线性函数（式 (19)），子问题化为式 (20)。

定理 1（原文 L783–793）给出贪婪解。先按 $R_k=a_k+r_k^{p}$（式 (21)）从大到小排序，强用户在前；再依式 (23) 初始化

$$
\rho_k=\min\left\{\frac{a_k+r_k^{p}}{c_k^{\min}},\;C_{D_k-1}\right\} \tag{23}
$$

其中 $c_k^{\min}$ 为用户最小语义速率，$C_{D_k-1}$ 为第 $D_k$ 段的上边界。定理 1 给出用户 $k$ 的最优压缩比

$$
\rho_k=
\begin{cases}
C_{D_k}, & p_0\left(A_{D_k}C_{D_k}+B_{D_k}\right)\le P_k,\\[3pt]
\dfrac{P_k/p_0-B_{D_k}}{A_{D_k}}, & \text{否则},
\end{cases}\tag{24}
$$

其中 $P_k$ 为用户 $k$ 可用的计算功率（由式 (26) 给出），$D_k$ 为式 (18) 确定的段号。证明要点：式 (20) 的目标函数 $O(\boldsymbol{\rho})$ 对 $\rho_k$ 的偏导为

$$
\frac{\partial O(\boldsymbol{\rho})}{\partial\rho_k}=-\frac{a_k+r_k^{p}}{\rho_k^{2}}<0 \tag{25}
$$

恒为负，故 $\rho_k$ 越小目标越大，且强用户（$a_k+r_k^{p}$ 大）的边际增益更大，故算力优先给强用户。用户 $k$ 的剩余计算功率按式 (26) 计算

$$
P_k=P^{\max}-\sum_{k=0}^{K}\left\|\mathbf{w}_k\right\|^{2}-p_0\sum_{i=1,\,i\neq k}^{K}\left(A_{D_i}\rho_i+B_{D_i}\right) \tag{26}
$$

其中 $\sum_{k=0}^{K}\|\mathbf{w}_k\|^{2}$ 为发射功率，$p_0\sum_{i\neq k}(A_{D_i}\rho_i+B_{D_i})$ 为已分配给其他用户的计算功率。以上与原文式 (21)–(28) 一致；算法 1（原文 L853–860）照录如下。

```text
算法 1  压缩比贪婪算法（照录原文）
1: 按式 (23) 初始化 ρ
2: for k = 1 : K do
3:     按式 (26) 计算 P_k
4:     按式 (24) 更新 ρ_k
5: end for
6: 输出：优化后的压缩比 ρ
```

**速率分配子问题（原文式 (29)–(43)、算法 2）**

固定 $\boldsymbol{\rho}$ 后，原文引入辅助变量 $\hat{r}_k^{c}$、$\hat{r}_k^{p}$（式 (31)），再用松弛变量 $\gamma_k,\alpha_k,\beta_k,\delta_k$ 与一阶泰勒展开（式 (32)–(42)）将非凸约束化为凸约束，得到凸问题 (43)，用 SCA 迭代求解（原文 Algorithm 2）。本文不展开该推导，只采用其结论：$\mathbf{W}$ 固定时 $\mathbf{a}$ 子问题退化为线性规划。

**本文实现：MRT 等功率与 1/M 干扰修正**

本文在式 (4)(5) 的速率层把波束固定为归一化 MRT、私有流等功率，不做式 (31)–(43) 的 SCA 波束优化：

$$
\mathbf{w}_i=\sqrt{p_i}\,\frac{\mathbf{h}_i}{\left\|\mathbf{h}_i\right\|},\quad i=1,\dots,K;\qquad
\mathbf{w}_0=\sqrt{p_c}\,\frac{\mathbf{h}_0}{\left\|\mathbf{h}_0\right\|}
$$

其中 $p_i$ 为第 $i$ 条私有流功率，$p_c$ 为公共流功率。记 $\gamma_{0,k}=\|\mathbf{h}_k\|^{2}/\sigma^{2}$（本文取 $\sigma^{2}=1$ 归一化，$\gamma_{0,k}$ 已含 $M$ 天线阵增益）。对独立瑞利 $\mathbf{h}$，MRT 交叉项满足 $\mathbb{E}|\mathbf{h}_k^{H}\mathbf{h}_i|^{2}/\|\mathbf{h}_i\|^{2}=1$，故按 $\gamma_{0,k}$ 归一后其他用户的私有流干扰为 $p_i\gamma_{0,k}/M$；公共流译码时全部私有流干扰同样为 $\sum_i p_i\gamma_{0,k}/M$。于是式 (4)(5) 化为

$$
r_k^{c}=B\log_2\left(1+\frac{p_c\gamma_{0,k}}{\frac{1}{M}\sum_{i=1}^{K}p_i\gamma_{0,k}+1}\right),\qquad
r_k^{p}=B\log_2\left(1+\frac{p_k\gamma_{0,k}}{\frac{1}{M}\sum_{i=1,\,i\neq k}^{K}p_i\gamma_{0,k}+1}\right)
$$

即 $1/M$ 干扰修正（$M=4$；开关 `interference_exact=True` 为默认；设为 False 退回"等增益最坏假设" $p_i\gamma_{0,k}$ 作对照）。严格逐实现形式应保留交叉波束相关项 $|\mathbf{h}_k^{H}\mathbf{h}_i|^{2}/\|\mathbf{h}_i\|^{2}$，本文用其独立瑞利期望；完整 $\mathbf{h}$ 上的 W 数值优化见 3.4 节，原文 §III-B 的 SCA 未逐字复现。

功率按动作分配：$p_c=(p_c/P_{\rm tx})\cdot P_{\rm tx}$、$p_k=(P_{\rm tx}-p_c)/K$，其中 $P_{\rm tx}=\max(P^{\max}-p_0\sum_k f(\rho_k),10^{-6})$（剩余功率全部用于发射，式 (12a) 按构造取等）。

在此设定下，式 (31)–(43) 退化为关于 $\mathbf{a}$ 的线性规划：由式 (12e) 得 $a_k\ge\max\{0,\,c_k^{\min}\rho_k-r_k^{p}\}$，由式 (12b) 得 $\sum_k a_k\le r_0^{c}$，而目标 $\sum_k(a_k+r_k^{p})/\rho_k$ 中 $r_k^{p}$ 与 $\mathbf{a}$ 无关，故先以 $r_0^{c}$ 满足全部下界，再把余额全部分给 $1/\rho_k$ 最大的用户。两层交替为：固定 $\mathbf{W}$ → 算法 1 求 $\boldsymbol{\rho}$ → 闭式求 $\mathbf{a}$ → 重复至收敛。

## 2.7 参数表

下表照录自 `docs/zhao-照抄方案.md` §3；"来源/说明"列已逐行标注，凡写"本文设定"者均为原文未给、由本文设定。

| 参数 | 取值 | 来源/说明 |
|---|---|---|
| 天线 M | 4 | 本课题 V2X 配置（Zhao 用 M 天线，数值未给） |
| 带宽 B | 10 MHz | 本课题 C-V2X 典型值 |
| 载频 | 5.9 GHz | V2X 专用频段 |
| 信道 | 3GPP TR 38.901 UMa-NLOS + 4 天线 MRT | 本课题 V2X 场景；Zhao 用 h_k^H 通用信道，未指定 |
| 总功率 P_max | 1 W | 与中期一致（Zhao 未给数值） |
| 计算功率系数 p_0 | 0.005 W | 本文设定（Zhao 只写 p_0 > 0，未给；取 0.005 使 ρ=ρ_min 时计算功耗约 12% P_max） |
| 分段数 D | 3 | 本文设定（Zhao 图示 3 段，未给斜率和边界） |
| 段边界 C | (1.0, 0.70, 0.40, 0.25) | 本文设定（C_0=1；C_d 按"越低压缩比越费算力"取递减） |
| 段斜率 A | (−1, −3, −6) | 本文设定（A_d<0，\|A_d\| 递增，符合 Eq.(10) "越往下越陡"） |
| 段常数 B | 由连续性：B_1=2.0, B_2=3.4, B_3=4.6 | 由 f(1)=1、段间连续反解（与 Zhao 的 B_d>0 一致性） |
| ρ_min | 0.25 | 本文设定（Zhao 只写 ρ_min，未给） |
| c_min | 2×10^5 bps | 本文设定（Zhao 只写 c_k^min，未给） |
| 评测 | 4 评测 seed × 4 episode（480 步/策略），同一批信道 | 本文评测协议（Zhao 未给） |

说明：原文只给出符号 $M$、$B$、$P^{\max}$、$p_0$、$D$、$\{A_d,B_d,C_d\}$、$\rho_k^{\min}$、$c_k^{\min}$，未给具体数值；上表标注"本文设定""本课题配置""与中期一致"的行均为原文未给、由本文取定，不改变原文模型。

## 2.8 与原文的差异清单

1. **信道换成 V2X。** 原文用通用的 $\mathbf{h}_k$（通用 MISO 下行，未指定分布）；本文换成 3GPP TR 38.901 UMa-NLOS 的 V2X 信道（5.9 GHz、车速导致的多普勒与时变）。只替换 $\mathbf{h}_k$ 的生成方式，式 (2)–(12) 的结构不变。
2. **MRT 等功率替代 SCA 波束优化。** 原文用式 (31)–(43) 的 SCA 联合优化 $\mathbf{a}$ 与 $\mathbf{W}$；本文主线固定 $\mathbf{W}$ 为归一化 MRT 等功率波束，只优化 $\mathbf{a}$ 与 $\boldsymbol{\rho}$，交叉项用独立瑞利期望 $p_i\gamma_{0,k}/M$（3.4 节另用完整 $\mathbf{h}$ 做 W 的数值优化，属独立模型级实验，未接入 DRL 动作空间）。
3. **参数设定。** 原文只给符号与取值范围（$A_d<0$、$B_d>0$、$p_0>0$、$\rho_k^{\min}$、$c_k^{\min}$ 等），未给数值；本文按 2.7 节表格取 $M=4$、$B=10$ MHz、$P^{\max}=1$ W、$p_0=0.005$ W、$D=3$ 等，均为"本文设定"，后续应按实测概率图与芯片参数重新标定。


---

# 第 3 章 方法

> 本章及第 4–6 章沿用第 2 章的模型与式 (12) 编号。Zhao 原文未给数值标注为"本文设定"，非原文算法标注为"本文实现/数值参照"；结果数字照录 `docs/结果-Zhao-*.md`。受动作编码修复影响的基准、K/车速扫描与敏感性数字均为 `*_fixed` / `*_fix_*` 的重跑结果，旧编码下的数字已作废、不再引用；W、掩码与 DDPG 训练结果不受该编码错误影响。

## 3.1 为什么用 DDPG 解式 (12)

式 (12) 的决策变量为公共速率分配 $\mathbf a$、波束 $\mathbf W$ 与压缩比 $\boldsymbol\rho$；目标 $\sum_k c_k$ 经式 (4)(5)(9) 与三者耦合，$f(\rho)$ 又是分段线性非光滑函数，因此问题非凸。Zhao 原文用 Algorithm 3 做两层交替：一层以 Algorithm 2 的 SCA 解 $(\mathbf a,\mathbf W)$ 子问题，另一层以 Algorithm 1 的贪婪法解 $\boldsymbol\rho$ 子问题，逐时隙迭代至收敛；该路线需要逐时隙做凸近似与迭代，且只保证次优。

本文保留式 (12) 的问题、V2X 信道与"压缩比—计算功率—RSMA 速率"的耦合，不实现其 SCA 迭代，而把式 (12) 的逐时隙求解写成 MDP：离线用 DDPG 训练确定性策略，在线只做一次前向推理，直接输出 $(p_c,\mathbf a,\boldsymbol\rho)$。这是"学习替代 SCA"，不是提出新问题，方法基于既有 DDPG/TD3 框架；W 的优化在第 3.4 节作为独立数值实验补全。本文 DDPG 实现在标准 DDPG 上加入双 Q 取小、目标网络、延迟 actor 更新与目标策略平滑（TD3-lite 式实现，见 `src/drl.py`），动作经 tanh 有界；确定性 actor 适合连续动作，off-policy 回放便于复用逐时隙样本。

## 3.2 动作、状态与奖励

**动作（$2K+1$ 维）。** 记网络原始输出（经环境截断到 $[-3,3]$）为 $\tilde a^{(0)},\tilde{\mathbf z},\tilde{\mathbf u}$，则

$$
\frac{p_c}{P_{\rm tx}}=0.02+0.58\,\sigma(\tilde a^{(0)}),\qquad
a_k=r_0^c\,\frac{e^{\tilde z_k}}{\sum_j e^{\tilde z_j}},\qquad
\rho_k=0.25+0.75\,\sigma(\tilde u_k),
$$

其中 $\sigma(\cdot)$ 为 sigmoid。于是 $\sum_k a_k=r_0^c$、$a_k\ge0$、$\rho_k\in[0.25,1]$ 按构造满足，$p_c/P_{\rm tx}\in[0.02,0.60]$。功率不单独设动作：先由式 (11) 算 $p_{\rm comp}=p_0\sum_k f(\rho_k)$，令 $P_{\rm tx}=\max(P_{\max}-p_{\rm comp},10^{-6})$，公共流取 $p_c$，$K$ 条私有流等分 $P_{\rm tx}-p_c$，**剩余功率全部用于发射**，故式 (12a) 在常规动作下按构造取等（主表与掩码基线的功率均为 $1.000$ W）；奖励中的功率罚项只作数值兜底。

**状态（$3K+3$ 维）。** 观测为 $[\log_{10}\gamma_{0,k}/10\ (K),\ a_k^{\rm prev}/r_{0,c}^{\rm prev}\ (K),\ \rho_k^{\rm prev}\ (K),\ \bar x,\bar a,\bar\rho\ (3)]$，其中 $\gamma_{0,k}$ 为 1 W 独占全带（已含 $M$ 天线 MRT 阵增益）的线性 SNR，后三维为前三个 $K$ 维分块的均值。上一拍动作回灌使环境具有时隙间记忆；MRT 等功率下只需标量 $\gamma_{0,k}$。

**奖励。** 以同一 reset 初始信道下 Even 参考动作（$p_c/P_{\rm tx}=0.31$、$\mathbf a$ 均匀、$\rho=0.9$）的 $\sum_k c_{k,\rm Even}$ 为尺度 $c_{\rm scale}$，环境奖励为

$$
r=\frac{\sum_k c_k}{c_{\rm scale}}-1-\frac{5\,(c_{\min}-\min_k c_k)_+}{c_{\min}}-\frac{5\,(\text{power}-P_{\max})_+}{P_{\max}}.
$$

第一项对应"相对 Even 的提升"，后两项为式 (12e) 与 (12a) 的软罚。$c_{\min}$ 仅以罚项进入训练，未作硬投影，评测另报 `c_min_ok`。当前实现采用 $1/M$ 干扰修正：MRT 独立瑞利下交叉项期望为 $p_i\gamma_{0,k}/M$（$M=4$，`ZhaoParams.interference_exact=True`），取代第一批的等增益最坏假设。
**c_min 可行性投影（可选，本文实现，非 Zhao 原文）。** 开启 `repair_cmin` 后，对动作解码出的 $\mathbf a$ 做一次投影：记 $a_{{\rm lo},k}=[c_{\min}\rho_k-r_k^p]_+$，若 $\sum_k a_{{\rm lo},k}\le r_0^c$，令 $a_k=a_{{\rm lo},k}+(r_0^c-\sum_j a_{{\rm lo},j})\cdot a_k^{\rm frac}$，从而在 $\sum a_k=r_0^c$、$a_k\ge0$ 不变的前提下使式 (12e) 硬满足；若 $\sum a_{{\rm lo},k}>r_0^c$ 则该拍不可投影，保留原 $\mathbf a$ 并由罚项处理。它只改 $\mathbf a$ 的分配、不改模型；第 5.7 节给出有无投影的对照。

## 3.3 参照解：Zhao-Ref 与 Zhao-Ref+

固定 $\mathbf W$ 为归一化 MRT 等功率波束后，给定 $\boldsymbol\rho$ 的 $\mathbf a$ 子问题退化为线性规划：由式 (12e) 得 $a_k\ge[c_{\min}\rho_k-r_k^p]_+$，由 (12b) 得 $\sum_k a_k\le r_0^c$，目标中 $r_k^p$ 与 $\mathbf a$ 无关，故先满足各用户下界，再把余量全部给 $1/\rho_k$ 最大者。此闭式解以下记为"闭式 $\mathbf a$"，它是式 (31)–(43) 在固定 $\mathbf W$ 下的退化（第 2.6 节）。

- **Zhao-Ref**：照抄 Algorithm 1 的贪婪 $\boldsymbol\rho$（式 (23)(24)(26)）与闭式 $\mathbf a$，两层交替 8 次；$p_c/P_{\rm tx}$ 固定为 0.2。
- **Zhao-Ref+**：在网格 $\{1.00,0.85,0.70,0.55,0.40,0.30,0.25\}$ 上逐用户坐标搜索 $\rho$，每次换 $\rho$ 后重算闭式 $\mathbf a$，扫两遍；$p_c/P_{\rm tx}$ 仍固定为 0.2。它是本文的数值参照解，不是 Zhao 原文算法。

在 MRT 等功率的退化下，本文设定的 $p_0$ 与动作区间使 Algorithm 1 的贪婪压缩几乎不压缩：直接 `solve()` 的 480 步中约 98.6% 的 $\rho=1$、仅约 0.9% 为 0.7，故其效果接近未压缩的基线，Zhao-Ref 仅 $2.601\times10^7$，略低于 Even 的 $2.694\times10^7$（约 0.965×），故不宜作主参照。按环境动作映射正确编码后，Zhao-Ref+ 达 $8.522\times10^7$（repair 开时 `c_min_ok=1.000`，无 repair 时 0.912），是 Even 的 3.16×、Random 的 2.02×，明显高于 Random 与 Even，因此第 5 章以它为数值上界参照。Ref+ 只是固定 MRT、固定 $p_c/P_{\rm tx}=0.2$ 下的网格坐标解，不代表式 (12) 的全局最优。

> **审计修复说明**：早期基准脚本曾把 $p_c/P_{\rm tx}$、$\rho$ 的目标值直接当作 sigmoid logit，未反解环境 `decode_action` 的仿射映射，且旧 Even 取 $\rho\approx0.9644$；这使参照解被系统性低估、比较口径不一致。本稿受影响的参照、扫描与敏感性数字均为在 `zhao_bench.py` 加入 `_encode_solver_action()` 反解并把 Even 统一为 $\rho=0.9$ 后重跑的结果，旧数已作废、不再引用。

## 3.4 完整 Zhao 求解器的 W 波束优化（数值实现）

标量环境只保留 $\gamma_{0,k}$，无法优化波束方向。`src/zhao_beam.py` 按与 $\gamma_0$ 一致的尺度生成完整信道：$\mathbf h_k=\sqrt{\gamma_{0,k}}\,\mathbf u_k/\|\mathbf u_k\|$，$\mathbf u_k\sim\mathcal{CN}(\mathbf 0,\mathbf I_M)$，于是 $\|\mathbf h_k\|^2=\gamma_{0,k}$ 且交叉项满足 $\mathbb E|\mathbf h_k^H\mathbf w_i|^2=p_i\gamma_{0,k}/M$，与 $1/M$ 模型一致。

固定 $\rho$ 后，式 (29) 的子问题为

$$
\max_{\mathbf a,\mathbf W}\ \sum_k\frac{a_k+r_k^p}{\rho_k}
\quad\text{s.t.}\quad
\sum_{k=0}^{K}\|\mathbf w_k\|^2+p_0\sum_k f(\rho_k)\le P_{\max},\quad
\sum_k a_k\le r_0^c,\quad c_k\ge c_{\min}.
$$

此时 $p_{\rm comp}$ 为常数，令 $P_{\rm tx}=P_{\max}-p_{\rm comp}$，前向中把 $\mathbf W$ 归一化到 $P_{\rm tx}$ 以用满发射预算；内层 $\mathbf a$ 仍用闭式解。以 torch 自动微分对 $(K+1)$ 个复波束的实部/虚部做 8 起点 Adam（MRT 初值加随机复高斯初值，余弦退火，对 $\sum_k a_{{\rm lo},k}>r_0^c$ 的不可行度加罚并作修复），最后用 numpy 精确计算式 (4)(5) 并判可行。另做 `fixed_rho_c` 变体（固定 $\|\mathbf w_0\|^2=0.2P_{\rm tx}$，仅优化方向）与 $\rho$ 坐标搜索变体。该实现是固定 $\rho$ 的 W 数值优化，替代原文 §III-B 的 SCA 推导，并非逐字复现 SCA。

在 16 个样本（4 评测 seed × 4 个 episode 初态）上，MRT 等功率为 105.55 Mbps，W 优化为 422.76 Mbps，按均值之比为 4.005×（+300.5%；16/16 样本提升，逐样本相对增益 +135%～+497%）；固定公共功率占比 0.2、仅优化方向（b-fix）也达 403.13 Mbps，为 MRT 的 3.819×（+281.9%）；再叠 $\rho$ 坐标搜索仅到 424.10 Mbps（4.018×，较自由功率 W 优化再 +0.3%）。全 480 步协议（每步重做 W 优化，4 restart×300 步 Adam，0.58 s/步）：直接标量 MRT 97.06 Mbps → W-opt 373.44 Mbps（均值之比 3.848×，+284.8%；480/480 步提升，配对差 +276.38 ± 118.27 Mbps），与 16 样本结论一致（`docs/结果-Zhao-第四批-W全协议.md`）。需注意：W 解把公共功率平均压到 5.4%–7.8%，弱用户私有速率被压到 $c_{\min}$ 边界；这是在"$\sum_k c_k$ 最大 + 逐用户 $c_{\min}$"下的解，不代表所有用户都变好。W 优化目前独立于 DRL，未进入动作空间；全协议 MRT 97.06 用直接标量式，不等于主表 Ref+ 的 $8.522\times10^7$（后者经 env 动作参数化），两者不可混比。本文 W 增益统一按均值之比（ratio of means）表述；先逐样本/逐 step 求相对增益再平均是另一口径，不作为主表述。

## 3.5 掩码/SNR 自适应扩展（CoSC 式）

借 CoSC 的"置信度—二值选择—条件解码"骨架（仅借骨架；不实现扩散接收机，也不宣称复现 CoSC 的端到端增益），在 Zhao 口径上加入语义掩码。每用户 $N=8$ 个语义单元，权重 $w_{k,i}$ 由 `default_rng(2026).beta(2,2,(K,N))` 生成并逐行降序；阈值 $\theta_k$ 产生掩码 $m_{k,i}=\mathbf 1[w_{k,i}\ge\theta_k]$。定义保留质量与保留比例

$$
q_k=\frac{\sum_i m_{k,i}w_{k,i}}{\sum_i w_{k,i}},\qquad
f_k=\frac{1}{N}\sum_i m_{k,i},\qquad N_{{\rm eff},k}=Nq_k,
$$

并把语义速率改为 $c_k^{\rm mask}=c_kq_k$。以 Liu logistic 保真度代理度量语义质量：

$$
Q_k=\varepsilon(\gamma_k^{\rm eff,dB})=A_1+\frac{A_2-A_1}{1+e^{-(C_1\gamma_k^{\rm eff,dB}+C_2)}},\qquad
\gamma_k^{\rm eff,dB}=\gamma_k^{\rm dB}-10\log_{10}f_k,
$$

其中 $\gamma_k^{\rm dB}=10\log_{10}\gamma_{0,k}$，$A_1=0.2$、$A_2=1$、$C_1=0.35\ {\rm dB}^{-1}$、$C_2=-3.5$，目标 $S^*=0.8$，对应 $\gamma_{\rm sem}=13.14$ dB（这些均为本文设定/推导；$Q_k$ 是速率层代理，不是实测 DeepSC 保真度）。

R-SNR 规则为：令 $f_k^*=\min\{1,10^{(\gamma_k^{\rm dB}-\gamma_{\rm sem})/10}\}$，取 $M_k^*=\min\{N,\max\{1,\lfloor Nf_k^*\rfloor\}\}$，阈值 $\theta_k^R=w_{k,(M_k^*)}$；即 SNR 低于 $\gamma_{\rm sem}$ 时抬高阈值，只保留高置信单元，使有效 SNR 接近 $\gamma_{\rm sem}$，否则全保留。该规则是确定性锚点，不是学习动作。Go/No-Go 判据：相对 B0，B2 的 `Q_ok` 需提升至少 10 个百分点且 `c_min_ok` 不低于 0.60。按第 5.6 节，`Q_ok` 全为 0、B2 的 `c_min_ok=0.060`，故判定 No-Go：掩码只作质量—速率权衡的负结果/讨论，不进入主贡献；并且同一 $(a,\rho)$ 下 $q_k\le1$ 意味着 $c_k^{\rm mask}\le c_k$，纯 $\sum_k c_k$ 目标下掩码本就不可能增益。

# 第 4 章 实验设置

## 4.1 参数与场景

沿用第 2 章 V2X 下行场景：单 RSU、$M=4$ 天线 MRT 等功率、$K=8$ 辆单天线车、车速 $v=50$ km/h、载频 5.9 GHz、$B=10$ MHz、UMa-NLOS；每 episode 30 步，每步 5 ms。表 4-1 的参数凡 Zhao 原文未给者均为本文设定（原文只给符号与范围），并非原文仿真配置。Zhao 原文的仿真配置为 $K=4$、$M=8$、$P_{\max}=30$ dBm，与本文不同，故绝对数值不可直接横向比较。

**表 4-1 实验参数（K=8，v=50 km/h）**

| 参数 | 取值 | 来源/说明 |
|---|---|---|
| 总功率 $P_{\max}$ | 1 W | 与中期一致（本文设定） |
| 计算功率系数 $p_0$ | 0.005 W | 本文设定（Zhao 仅写 $p_0>0$） |
| 分段数 $D$ | 3 | 本文设定 |
| 段边界 $C$ | $(1.0,0.70,0.40,0.25)$ | 本文设定 |
| 段斜率 $A$ | $(-1,-3,-6)$ | 本文设定 |
| 段常数 $B$ | $(2.0,3.4,4.6)$ | 由 $f(1)=1$ 与连续性反解（本文设定） |
| 压缩比下界 $\rho_{\min}$ | 0.25 | 本文设定 |
| 最小语义速率 $c_{\min}$ | $2\times10^5$ bps | 本文设定 |
| 带宽 $B$ | 10 MHz | 本课题 C-V2X 配置 |
| 天线数 $M$ | 4 | 本课题 V2X 配置 |
| 用户数 $K$ | 8（主实验） | 主实验；K 扫描另设 2,3,4,5,6,7,8,10,12（9 点） |
| 车速 $v$ | 50 km/h | 主实验固定值；车速扫描另设 20,35,50,65,80,100 km/h（6 点） |
| 公共功率占比 $p_c/P_{\rm tx}$ | [0.02, 0.60] | 动作区间（本文设定） |

**表 4-1 数据来源：** `code/src/zhao.py` 的 `ZhaoParams`、`code/configs/default.yaml`、`docs/zhao-照抄方案.md` §3。

DDPG 训练采用 4 个 seed（0–3），分别训练 12k 与 24k 交互步；actor/critic 为 64×64 两层 tanh MLP，batch=128、warmup=800、UTD=2、$\gamma=0.99$，Adam 学习率 $3\times10^{-4}$/$10^{-3}$，软更新 $\tau=0.005$，actor 延迟 2，探索噪声 0.5→0.08（6000 步线性退火）；评测取确定性动作。完整配置见 `configs/default.yaml` 与 `scripts/zhao_train.py`。

## 4.2 评测协议与指标

主表（表 5-1）为 repair 关的 4 个评测 seed（2000–2003）× 4 个 episode × 30 步 = 480 步/策略；第 5.7 节的 repair 对照与 $p_0$、$c_{\min}$ 敏感性同样为 4 seed × 4 episode、repair 开（或按对照设置）。同一 seed、同一 episode 序号下各策略从相同初始信道出发并经历相同信道演化；DDPG 用确定性动作，Random 用固定种子，其余策略为确定性规则。所有均值按步统计。K 扫描（第 5.3 节）与车速扫描（第 5.4 节）的主表采用高精度协议：8 个评测 seed（2000–2007）× 8 个 episode × 30 步 = 1920 步/策略/点，repair 开；另有 4 seed × 4 episode 的低精度重跑作嵌套对照（同 seed 的前 4 个 episode）。掩码实验为 4 seed × 4 episode 的独立 mask env 协议（见 5.6 节）。W 实验采用 16 个样本（4 个 seed × 4 个 episode 的 reset 初态），固定由 Zhao-Ref+ 给出的 $\rho$，同一样本上各方法共用同一 $\gamma_0$ 与完整 $\mathbf h$，指标为 $\sum_k c_k$（Mbps）与可行率（$\mathbf a$ 可行、逐用户 $c_{\min}$ 满足且功率不超限）；全 480 步协议另见 5.5 节。

指标定义：$\sum_k c_k$ 为每步语义速率之和的均值；`c_min_ok` 为逐步示性 $\mathbf 1[\forall k,c_k\ge c_{\min}]$ 的均值；`reward` 为逐步环境奖励的均值；`power` 为逐步总功率均值。掩码实验另报 `Q_ok`（逐步 $\forall k,Q_k\ge S^*$ 的比例）、`Q_ok_user`（逐用户达标比例）、`mean q` 与 `mean Q`。修复后主表、K/车速扫描与敏感性所用的 Even 基线统一取 $p_c/P_{\rm tx}=0.31$、$\mathbf a$ 均匀、$\rho=0.9$（与 `zhao_train.even_action` 一致）；Random 在 $[-2,2]$ 均匀采样原始动作；Zhao-Ref、Zhao-Ref+ 见 3.3 节。掩码实验的 B0 Even 使用 mask env 自己的 Even（$\rho\approx0.9644$），与主表 Even（$\rho=0.9$）不是同一策略，不能互换或混比；详见 5.6 节。`reward` 为逐步环境奖励均值，Even 行也受 $c_{\min}$ 罚项等影响，不必为 0。

# 第 5 章 结果

本章数值均照录 `docs/结果-Zhao-*.md`；基准、K/车速扫描与敏感性数字为审计修复后 `*_fixed` / `*_fix_*` 的重跑结果（W 与掩码结果不受该编码修复影响）；除特别注明外，DDPG 行为 4 个训练 seed 的均值±标准差（标准差按 seed 均值计，ddof=1），其余行为同一评测集上的单策略均值。表 5-1 为 4 评测 seed × 4 episode（480 步/策略）、repair 关的主表；第 5.3–5.4 节的 K 与车速扫描为 8 seed × 8 episode（1920 步/策略/点）、repair 开的高精度结果；第 5.5–5.8 节各按小节口径，不同口径不可直接跨表比较。

## 5.1 K=8 主结果

**表 5-1 K=8 主结果（无 repair，4 评测 seed × 4 episode = 480 步/策略）**

| 策略 | $\sum_k c_k$（bps） | `c_min_ok` | reward | power（W） |
|---|---:|---:|---:|---:|
| Zhao-Ref+ | 8.522e7 | 0.912 | +2.321 | 1.000 |
| DDPG-24k | 5.669e7 ± 2.40e6 | 0.880 ± 0.049 | +1.070 ± 0.048 | 1.000 |
| DDPG-12k | 5.245e7 ± 4.79e6 | 0.832 ± 0.049 | +0.806 ± 0.166 | 1.000 |
| Random | 4.221e7 | 0.756 | +0.270 | 1.000 |
| Even | 2.694e7 | 0.658 | −0.491 | 1.000 |
| Zhao-Ref（Alg. 1） | 2.601e7 | 0.571 | −0.134 | 1.000 |

**表 5-1 数据来源：** `docs/结果-Zhao-勘误与修正后总表.md` §2–§3；`code/results/zhao_bench_K8_fixed/bench.csv`（Ref+、Random、Even、Zhao-Ref）；`code/results/zhao_ddpg_M24_s0..s3/eval_quick.csv`（DDPG-24k）；`code/results/zhao_ddpg_M_s0..s3/eval_quick.csv`（DDPG-12k）。均为审计修复后重跑值。

表 5-1 的排序为 Zhao-Ref+ > DDPG-24k > DDPG-12k > Random > Even > Zhao-Ref。DDPG-24k 的 $\sum_k c_k$ 为 Ref+ 的 66.5%，DDPG-12k 为 61.5%；DDPG-24k 的 `c_min_ok`（0.880）低于 Ref+ 的 0.912，reward（1.070）也明显低于 Ref+ 的 2.321，但仍是所有学习/启发式基线中的最高值。DDPG-24k 为 Even 的 2.10×、Random 的 1.34×，DDPG-12k 也为 Even 的 1.95×；Ref+ 为 Even 的 3.16×、Random 的 2.02×，Random 为 Even 的 1.57×。Zhao-Ref 仅 2.601e7、略低于 Even（约 0.965×），验证了 3.3 节关于 MRT 等功率下贪婪压缩几乎不压缩、退化为弱基线的判断。所有策略的功率均为 1.000 W；这是 $P_{\rm tx}=P_{\max}-p_{\rm comp}$ 的构造结果，不构成预算用尽的独立证据。

![图 5-1(a) K=8 主结果（无 repair，与表 5-1 同口径；误差棒为 DDPG 的 4 训练 seed 标准差，解析基线不绘）](../code/figs/zhao_v2/fig2b_main_norepair.png)

![图 5-1(b) K=8 主结果（repair 开，含重训的 DDPG-24k+repair，与表 5-6 同口径；误差棒=seed 标准差）](../code/figs/zhao_v2/fig2_main.png)

**图 5-1** K=8 主结果（4 评测 seed × 4 episode）：(a) repair 关（表 5-1 口径；误差棒为 4 个训练 seed 标准差，解析基线为确定性策略、不绘误差棒）；(b) repair 开（表 5-6 口径；误差棒为 seed 标准差，DDPG 为训练 seed、基线为评测 seed），DDPG 为训练+评测均开 repair 的 MR 重训模型。

## 5.2 训练步数：12k → 24k

将 DDPG 从 12k 步延长到 24k 步后，$\sum_k c_k$ 由 5.245e7 升至 5.669e7（+8.1%），seed 间标准差由 4.79e6 降至 2.40e6，`c_min_ok` 由 0.832 升至 0.880，reward 由 0.806 升至 1.070；24k 的 4 个 seed 为 5.914/5.338/5.705/5.719×10⁷。但 24k 的 5.669e7 仅为 Zhao-Ref+（8.522e7）的 66.5%，仍有 33.5% 的差距；且 `c_min_ok`（0.880）与 reward（1.070）均低于无 repair 的 Ref+（0.912、2.321）。因此，延长训练带来 8.1% 的增益，但训练步数不是差距的唯一原因：延长到 24k 后仍差 33.5%，不能把差距全部归因于训练步数不足。数据来源：`docs/结果-Zhao-勘误与修正后总表.md` §2；`code/results/zhao_ddpg_M_s*/eval_quick.csv`、`code/results/zhao_ddpg_M24_s*/eval_quick.csv`。

![图 5-2 DDPG-24k 学习曲线（4 个训练 seed，滚动均值±seed std 阴影；竖虚线=12k 检查点，星号=24k 评估点；基线为无 repair 的 Zhao-Ref+ 与 Even）](../code/figs/zhao_v2/fig1_learning.png)

**图 5-2** DDPG-24k 学习曲线（无 repair 训练口径）：4 个训练 seed 的滚动均值与 ±1 seed 标准差阴影带；竖虚线为 12k 检查点，星号为 24k 评估点（5.669±0.240×10⁷ bps、`c_min_ok` 0.880±0.049）；水平基线为无 repair 的 Zhao-Ref+（8.522e7）与 Even（2.694e7）。训练曲线末段滚动均值与独立评测值口径不同，正文以评估值为准。

## 5.3 K 扫描

**表 5-2 K 扫描（高精度：8 评测 seed × 8 episode = 1920 步/策略/点；v=50 km/h，repair 开；$\sum_k c_k$ 单位 ×10⁷ bps）**

| $K$ | Zhao-Ref+（均值±seed std） | Random | Even | Zhao-Ref（Alg. 1） | Ref+ `c_min_ok` | Ref+ 人均 $\sum c/K$ |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 10.143 ± 1.558 | 5.249 | 3.354 | 3.018 | 1.000 | 5.072 |
| 3 | 9.273 ± 1.114 | 4.742 | 2.999 | 2.768 | 1.000 | 3.091 |
| 4 | 8.922 ± 0.908 | 4.470 | 2.858 | 2.680 | 1.000 | 2.231 |
| 5 | 10.051 ± 0.845 | 5.012 | 3.221 | 3.029 | 1.000 | 2.010 |
| 6 | 9.325 ± 0.851 | 4.668 | 2.965 | 2.834 | 1.000 | 1.554 |
| 7 | 9.216 ± 0.911 | 4.600 | 2.946 | 2.838 | 0.992 | 1.317 |
| 8 | 9.071 ± 0.520 | 4.508 | 2.878 | 2.779 | 1.000 | 1.134 |
| 10 | 9.128 ± 0.960 | 4.554 | 2.912 | 2.860 | 0.988 | 0.913 |
| 12 | 9.019 ± 0.507 | 4.537 | 2.907 | 2.896 | 0.984 | 0.752 |

**表 5-2 数据来源：** `docs/结果-Zhao-第六批-Kv扫描-高精度.md` §1；`code/results/zhao_sweepK_hi_fix_{2,3,4,5,6,7,8,10,12}/bench.csv`、`per_seed.csv`、`seed_summary.csv`（`zhao_sweepK_hi_fix_anchor_K8` 与 4×4 锚点对账）。除 Ref+ 外各列仅列均值；四策略完整 seed std 与 `c_min_ok` 见结果报告附表 A2、A3，95% CI 见该报告 §2。

高精度 8×8 下 K 曲线仍非单调：Ref+ 的 9 个点依次为 10.143→9.273→8.922→10.051→9.325→9.216→9.071→9.128→9.019（×10⁷ bps），相邻段 2 升 6 降。但 K 间差异均在抽样噪声内：单因素 ANOVA F=1.72、p=0.112，Kruskal–Wallis p=0.164；与 K=8 的 8 个比较经 Holm 校正后全部不显著（未校正最小 p=0.0167，Holm 后 0.134）。因此**不能宣称任何 K 最优或最差**，K=8 也不再是谷底（K=8 为第 3 低，与最低的 K=4 差 0.149e7，Welch p=0.695）。K=2 的 seed std 仍最大（1.558e7，CV 15.4%，单点 seed 2001=13.2525e7）；去掉该点后均值由 10.143 降至 9.699e7（−4.4%），单点影响已较 4×4 低精度减弱。

排序在全部 9 个 K 上为 Zhao-Ref+ > Random > Even > Zhao-Ref。按同 seed 配对，相对优势稳定：Ref+/Even 为 3.028–3.152、Ref+/Random 为 1.940–2.012（K=8 分别为 3.152 与 2.012）。四策略的 K 均值曲线同形（Ref+ 与 Random/Even/Zhao-Ref 的 Pearson 相关 0.975/0.983/0.852）；四者均在 K=4 最低，Ref+/Random/Even 在 K=2 最高（Zhao-Ref 在 K=5 最高），说明绝对 Σc 的跨 K 涨落主要来自各 K 独立抽到的信道样本，不能把总 Σc 当效率读：Ref+ 人均 Σc/K 由 5.072 严格单调降至 0.752×10⁷ bps/用户（K=2→12）。Ref+ 的 `c_min_ok` 在 K=2–6、8 为 1.000，K=7 为 0.992、K=10 为 0.988、K=12 为 0.984。

低精度 4×4 的 9 点扫描（`zhao_sweepK_fix_*`）同样非单调：Ref+ 为 9.529/9.859/9.586/10.152/9.483/9.270/8.522/9.129/9.087×10⁷（依次对应 K=2…12），K=8 最低、K=5 最高；高低精度在 36 个（K,策略）单元上的 Welch 检验 0/36 显著（最小 p=0.150），故不能把低精度的峰谷当物理规律。高精度 K=8 的 9.071e7 较 4×4 锚点 8.522e7 高 6.44%（Welch p=0.217，嵌套样本、非独立）。该扫描与车速扫描只覆盖参照与启发式基线，未为其他 K/v 重训 DDPG；图 5-3 中 DDPG-24k+repair 仅为 K=8 锚点，不能外推 DDPG 的 K 泛化性。

![图 5-3 K 扫描（v=50 km/h，repair 开，8 seed×8 episode；误差棒=seed 标准差）：Σc_k 与 c_min 满足率随 K 的变化，星号为 K=8 的 DDPG-24k+repair 锚点](../code/figs/zhao_v2/fig3_k_sweep.png)

**图 5-3** K 扫描（K=2–12 共 9 点；v=50 km/h，repair 开，8 seed × 8 episode）：(a) $\sum_k c_k$ 与 (b) `c_min_ok` 随 K 的变化，误差棒为 seed 标准差；竖虚线为默认 K=8；星号为 K=8 的 DDPG-24k+repair 锚点（5.920e7、0.994）。曲线非单调且 K 间差异不显著，不能据此宣称最优 K；低精度 4×4 对照同样非单调。

## 5.4 车速扫描

**表 5-3 车速扫描（高精度：8 评测 seed × 8 episode = 1920 步/策略/点；K=8，repair 开；$\sum_k c_k$ 单位 ×10⁷ bps）**

| 车速 (km/h) | Zhao-Ref+（均值±seed std） | Random | Even | Zhao-Ref（Alg. 1） | Ref+ `c_min_ok` |
|---:|---:|---:|---:|---:|---:|
| 20 | 9.0673 ± 0.5301 | 4.5061 | 2.8765 | 2.7824 | 1.0000 |
| 35 | 9.0696 ± 0.5246 | 4.5074 | 2.8774 | 2.7786 | 1.0000 |
| 50 | 9.0711 ± 0.5200 | 4.5084 | 2.8780 | 2.7786 | 1.0000 |
| 65 | 9.0724 ± 0.5164 | 4.5092 | 2.8785 | 2.7773 | 1.0000 |
| 80 | 9.0734 ± 0.5134 | 4.5098 | 2.8790 | 2.7777 | 1.0000 |
| 100 | 9.0746 ± 0.5100 | 4.5104 | 2.8795 | 2.7778 | 1.0000 |

**表 5-3 数据来源：** `docs/结果-Zhao-第六批-车速扫描-高精度.md` §1；`code/results/zhao_sweepv_hi_fix_{20,35,50,65,80,100}/bench.csv`、`per_seed.csv`、`seed_summary.csv`。

在 20–100 km/h 内，Ref+ 的 $\sum_k c_k$ 仅由 9.0673e7 变为 9.0746e7（+0.081%，Δ=0.0073e7），远小于 seed std（0.510–0.530e7）与 95% CI 半宽（0.426–0.443e7）；同 seed 配对 100−20 的 t 检验 p=0.786，Friedman p=0.787。Random（4.5061→4.5104，+0.10%）、Even（2.8765→2.8795，+0.10%）同样仅微升，Zhao-Ref 为 2.7824→2.7778（−0.17%）；四策略变化均在噪声内（p=0.75–0.76，Friedman p=0.78–0.92）。因此**车速对 $\sum_k c_k$ 无显著影响**：5 ms 时隙内车辆移动 <0.14 m，多普勒与阴影去相关可忽略，不能写成"高速更优"。

六点排序全部为 Zhao-Ref+ > Random > Even > Zhao-Ref；Ref+/Even 3.152×、Ref+/Random 2.012×（按同 seed 配对），随车速几乎不变。Ref+ 的 `c_min_ok` 六点全为 1.0000。低精度 4×4 的 6 点扫描中 Ref+ 由 8.4706 升至 8.5768e7（+1.25%，p=0.038），但该 4×4 样本是 8×8 的嵌套子集（同 seed 的前 4 个 episode）且非独立；高精度下该斜率消失（+0.081%，p=0.786），故 4×4 下"随车速显著上升"只是小样本抽样所致。与 K 扫描相同，本扫描未重训 DDPG，图 5-4 中 DDPG-24k+repair 仅为 v=50 锚点。

![图 5-4 车速扫描（K=8，repair 开，8 seed×8 episode；误差棒=seed 标准差）：Σc_k 与 c_min 满足率随车速的变化，星号为 v=50 的 DDPG-24k+repair 锚点](../code/figs/zhao_v2/fig4_speed_sweep.png)

**图 5-4** 车速扫描（20–100 km/h 共 6 点；K=8，repair 开，8 seed × 8 episode）：(a) $\sum_k c_k$ 与 (b) `c_min_ok` 随 v 的变化，误差棒为 seed 标准差；竖虚线为 v=50 km/h；星号为 v=50 的 DDPG-24k+repair 锚点。四条曲线变化远小于 seed 间波动，应读作"对车速不敏感"。

## 5.5 W 优化结果

**表 5-4 W 数值优化（16 个样本：4 评测 seed × 4 个 episode 初态；d/e 为 480 步全协议）**

| 方法 | $\sum_k c_k$（Mbps） | 可行率 |
|---|---:|---:|
| a) MRT 等功率（当前标量模型，$\rho_c=0.2$） | 105.55 | 16/16 |
| a-old) MRT 等功率（旧"最坏等增益"干扰） | 43.00 | 16/16 |
| a′) 真实 $\mathbf h$、MRT 等功率 | 105.09 | 15/16 |
| b) W 数值优化（自由功率分配） | 422.76 | 16/16 |
| b-fix) W 优化（固定公共功率 0.2） | 403.13 | 16/16 |
| c) W 优化 + $\rho$ 坐标搜索 | 424.10 | 16/16 |
| d) MRT 标量式（480 步全协议，直接式） | 97.06 | 480/480 |
| e) W 优化（480 步全协议，每步优化） | **373.44** | 480/480 |

**表 5-4 数据来源：** `docs/结果-Zhao-第三批-W优化与24k.md` §2；`code/results/zhao_beam_K8/summary.csv`、`paired_gains.csv`；(d)(e) 行来自 `docs/结果-Zhao-第四批-W全协议.md`、`code/results/zhao_beam_K8_full/summary.csv`、`paired_diff.csv`；百分比口径见 `docs/结果-Zhao-勘误与修正后总表.md` §3。

固定同一 $\rho$、同一 $\gamma_0$ 与完整 $\mathbf h$，W 数值优化把 $\sum_k c_k$ 从 MRT 标量模型的 105.55 Mbps 提到 422.76 Mbps：按均值之比为 4.005×（+300.5%），16/16 样本均提升（逐样本相对增益 +135%～+497%）。固定公共功率占比 0.2、仅优化方向（b-fix）也达 403.13 Mbps，为 MRT 的 3.819×（+281.9%）；叠加 $\rho$ 坐标搜索为 424.10 Mbps（4.018×，较自由功率 W 优化再 +0.3%）。真实 $\mathbf h$ 上的 MRT（a′）为 105.09 Mbps，与标量模型仅差 0.44%（0.46 Mbps），说明 $1/M$ 修正后的标量模型与真实 $\mathbf h$ 的 MRT 一致；旧最坏干扰口径仅 43.00 Mbps。需注意：W 解极不对称，16 样本上公共功率平均仅 7.8%，弱用户私有速率被压到 $c_{\min}$ 边界；这是 $\sum_k c_k$ 最大意义下的解，不代表每个用户都变好。W 优化仍是独立模型级实验，未接入 DDPG 动作空间。

全 480 步协议（每步都做 W 优化）复核：MRT 标量式 97.06 Mbps → W-opt 373.44 Mbps，按均值之比为 3.848×（+284.8%），480/480 步提升（4/4 seed 均提升），配对差 +276.38 ± 118.27 Mbps；W-opt 可行率 480/480、`c_min_ok` 480/480、平均公共功率 5.39%。该 MRT 97.06 为直接标量式，与主表 Ref+ 的 8.522e7 口径不同（后者经 env 动作参数化、固定 $p_c/P_{\rm tx}=0.2$ 与 $\rho$ 坐标搜索），不可混比。本文 W 百分比统一按均值之比（ratio of means）计算；先对每个样本/step 求相对增益再取平均（mean of ratios）是另一口径，不作为主表述。

![图 5-5 W 波束优化 vs MRT（480 步全协议；右图为逐 step 配对差分布）](../code/figs/zhao_v2/fig5_w_opt.png)

**图 5-5** W 波束数值优化 vs MRT 等功率（480 步全协议，逐 step 配对同 $\gamma_0$、同 $\mathbf h$、同 $\rho$）：(a) 两种方法的 $\sum_k c_k$ 分布（背靠背直方图，虚线为均值）；(b) 逐 step 配对差直方图与 KDE（实线为均值 +276.38 Mbps，虚线为中位 +266.89 Mbps；480/480 步提升）。MRT 97.06 为直接标量式，与主表 Ref+ 的 8.522e7 不可混比。

## 5.6 掩码基线

**表 5-5 掩码/SNR 自适应基线（mask env；K=8，4 评测 seed × 4 episode = 480 步/策略）**

| 组 | 策略 | `Q_ok` | $\sum_k c_k$（bps） | `c_min_ok` | mean q | mean Q | `Q_ok_user` |
|---|---|---:|---:|---:|---:|---:|---:|
| B0 | Even 无掩码 | 0 | 2.516e7 | 0.629 | 1.000 | 0.482 | 0.249 |
| B1 | Fixed $\theta=0.40$ | 0 | 2.097e7 | 0.550 | 0.833 | 0.521 | 0.300 |
| B1 | Fixed $\theta=0.55$ | 0 | 1.567e7 | 0.490 | 0.622 | 0.570 | 0.356 |
| B1 | Fixed $\theta=0.65$ | 0 | 1.137e7 | 0.375 | 0.457 | 0.619 | 0.412 |
| B2 | R-SNR 规则 | 0 | 1.786e7 | 0.060 | 0.470 | 0.688 | 0.526 |

**表 5-5 数据来源：** `docs/结果-Zhao-第三批-W优化与24k.md` §3；`code/results/zhao_mask_K8/bench.csv`、`summary.md`。

表 5-5 为独立 mask env 的结果：B0 的 Even 是 mask env 的 Even（$\rho\approx0.9644$），其 $\sum_k c_k=2.516\times10^7$；它与主表 Even（$\rho=0.9$，$2.694\times10^7$）不是同一策略，不能跨表比较或互换。B1/B2 均在同一 mask env 内与 B0 比较，不受主表 Even 口径变化影响。

`Q_ok` 全为 0：B0 轨迹中 47.4% 的 user-step 连 top1 都不够（$\gamma$ 低于 $\gamma_{\rm sem}-10\log_{10}N=4.11$ dB），故"同一拍 8 个用户全部达标"的步数为 0。B2 将逐用户 `Q_ok_user` 由 0.249 提到 0.526（+27.7 pp）、mean Q 由 0.482 提到 0.688；但 $\sum_k c_k$ 由 2.516e7 降至 1.786e7（−29%），`c_min_ok` 由 0.629 跌到 0.060（mean q=0.470）。B1 的 mean Q 随 $\theta$ 增大而升，但 `c_min_ok` 与 $\sum_k c_k$ 单调下降，`Q_ok` 仍全为 0。按 Go/No-Go 判据：`Q_ok` 提升 0.0 pp < 10 pp，且 B2 的 `c_min_ok=0.060` < 0.60，判定 No-Go；B3（DDPG-Mask）未训练。掩码只保留为质量—速率权衡的负结果，不进入主贡献。

![图 5-6 掩码的质量–速率权衡（mask env；左：mean Q vs Σc_k；右：Q_ok_user vs c_min_ok）](../code/figs/zhao_v2/fig7_mask_tradeoff.png)

**图 5-6** 掩码的质量—速率权衡（mask env，B0/B1/B2）：(a) mean Q vs $\sum_k c_k$（横向误差棒为 480 步逐 step 标准差，非 seed std）；(b) `Q_ok_user` vs `c_min_ok`；点面积正比于 $N_{\rm eff}$。`Q_ok` 全为 0、B2 的 `c_min_ok` 仅 0.060，判定 No-Go。

## 5.7 c_min 可行性投影与敏感性

**表 5-6 repair 对照（K=8，4 评测 seed × 4 episode；解析策略为单策略均值，DDPG 为 4 个训练 seed 的均值±std）**

| 策略 / 设置 | $\sum_k c_k$（bps） | `c_min_ok` | reward |
|---|---:|---:|---:|
| Zhao-Ref+（repair 关） | 8.5224e7 | 0.9125 | +2.3211 |
| Zhao-Ref+（repair 开） | 8.5223e7 | 1.0000 | +2.3361 |
| Random（repair 关） | 4.2208e7 | 0.7563 | +0.2697 |
| Random（repair 开） | 4.2202e7 | 0.9938 | +0.6294 |
| Even（repair 关） | 2.6940e7 | 0.6583 | −0.4913 |
| Even（repair 开） | 2.6940e7 | 1.0000 | +0.0528 |
| Zhao-Ref（repair 关） | 2.6007e7 | 0.5708 | −0.1338 |
| Zhao-Ref（repair 开） | 2.6007e7 | 0.9854 | +0.0078 |
| DDPG-24k（repair 关） | 5.6691e7 ± 2.40e6 | 0.8797 ± 0.0489 | +1.0700 ± 0.0482 |
| **DDPG-24k（同一 M24 ckpt，仅评测开 repair）** | **5.6722e7 ± 2.47e6** | **0.9865 ± 0.0191** | **+1.1892 ± 0.0646** |
| **DDPG-24k+repair（MR，训练+评测开 repair，重训）** | **5.9201e7 ± 1.91e6** | **0.9938 ± 0.0054** | **+1.3137 ± 0.0674** |

**表 5-6 数据来源：** `docs/结果-Zhao-第五批-cmin投影与敏感性.md` §0–§5；`code/results/zhao_bench_K8_fixed/bench.csv`、`code/results/zhao_bench_K8_fixed_repair/bench.csv`、`code/results/zhao_ddpg_M24_s*/eval_quick.csv`、`code/results/zhao_evalrepair_M24/bench.csv`、`code/results/zhao_ddpg_MR_s*/eval_quick.csv`。

投影是动作层修复，不是新模型：它只在 $\sum_k a_{{\rm lo},k}\le r_0^c$ 时重分配 $\mathbf a$，不改 actor 与 $p_c$、$\boldsymbol\rho$，因此解析策略的 $\sum_k c_k$ 变化均 ≤0.02%，而 `c_min_ok` 大幅提升：Ref+ 0.9125→1.0000、Random 0.7563→0.9938、Even 0.6583→1.0000、Zhao-Ref 0.5708→0.9854；reward 也因罚项消失而上升（Ref+ +0.015、Random +0.360、Even +0.544、Zhao-Ref +0.142）。

对 DDPG 必须区分三种状态：无 repair 的 M24（5.6691e7、0.8797、+1.0700）；同一 M24 checkpoint 仅评测时开 repair（5.6722e7、0.9865、+1.1892），$\sum_k c_k$ 仅 +0.056%，但 `c_min_ok` +10.68 pp、reward +0.1192；以及训练+评测均开 repair 的重训（MR，5.9201e7、0.9938、+1.3137），$\sum_k c_k$ 较 M24 提升 4.43%（5.669→5.920e7），4 个 seed 为 6.017/6.139/5.793/5.732×10⁷。因此不能把 5.669→5.920 当作 repair 的收益：同 ckpt 的 eval-repair 只抬 `c_min_ok`/reward，$\sum_k c_k$ 的提升来自重训。

修正后，DDPG-24k+repair（MR）的 5.9201e7 为 Ref+（8.5223e7）的 69.5%；无 repair 的 M24 为 66.5%，eval-repair 为 66.6%。MR 是 Even（2.6940e7）的 2.20×、Random（4.2202e7）的 1.40×；无 repair 的 DDPG-24k 为 Even 的 2.10×。Ref+ 的 repair 开/关几乎不改变 $\sum_k c_k$（8.5223 vs 8.5224e7），只把 `c_min_ok` 由 0.9125 提到 1.0000。

**表 5-7 敏感性：$p_0$（repair 开，K=8，4 seed × 4 episode；$\sum_k c_k$ 单位 ×10⁷ bps）**

| $p_0$ (W) | Ref+ | Random | Even | Zhao-Ref | Ref+ `c_min_ok` | Random `c_min_ok` | Even `c_min_ok` | Zhao-Ref `c_min_ok` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.002 | 8.7251 | 4.2789 | 2.7182 | 2.6186 | 1.0000 | 0.9938 | 1.0000 | 0.9896 |
| 0.005（默认） | 8.5223 | 4.2202 | 2.6940 | 2.6007 | 1.0000 | 0.9938 | 1.0000 | 0.9854 |
| 0.010 | 8.1568 | 4.1173 | 2.6525 | 2.5717 | 1.0000 | 0.9875 | 1.0000 | 0.9750 |
| 0.020 | 7.3515 | 3.8898 | 2.5642 | 2.5238 | 1.0000 | 0.9813 | 0.9979 | 0.9313 |

**表 5-8 敏感性：$c_{\min}$（repair 开，K=8，4 seed × 4 episode；$\sum_k c_k$ 单位 ×10⁷ bps）**

| $c_{\min}$ (bps) | Ref+ | Random | Even | Zhao-Ref | Ref+ `c_min_ok` | Random `c_min_ok` | Even `c_min_ok` | Zhao-Ref `c_min_ok` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e5 | 8.5230 | 4.2207 | 2.6940 | 2.5875 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 2e5（默认） | 8.5223 | 4.2202 | 2.6940 | 2.6007 | 1.0000 | 0.9938 | 1.0000 | 0.9854 |
| 4e5 | 8.5222 | 4.2195 | 2.6940 | 2.8395 | 1.0000 | 0.9042 | 0.7729 | 0.6875 |
| 8e5 | 8.2233 | 4.2186 | 2.6940 | 2.9015 | 0.8938 | 0.6521 | 0.4813 | 0.5521 |

**表 5-7、5-8 数据来源：** `docs/结果-Zhao-第五批-cmin投影与敏感性.md` §0–§3、§5；`code/results/zhao_sens_p0_fix_{0.002,0.005,0.01,0.02}/bench.csv`、`code/results/zhao_sens_cmin_fix_{100000,200000,400000,800000}/bench.csv`。

- $p_0$ 从 0.002 增到 0.02 W：Ref+ 的 $\sum_k c_k$ 由 8.7251 降至 7.3515e7（−15.7%），Random −9.1%、Even −5.7%、Zhao-Ref −3.6%；排序始终为 Ref+ > Random > Even > Zhao-Ref。Ref+ 的 `c_min_ok` 四点全为 1.0000（旧版所谓 `c_min_ok` 随 $p_0$ 增大而下降是动作编码错误的假象，修复后消失）；仅 $p_0=0.02$ 时 Even 0.9979（1/480 步）、Random 0.9813（9/480 步）出现少量不可行。结论：$\sum_k c_k$ 随 $p_0$ 增大而下降，但排序与 Ref+ 的约束满足对 $p_0$ 稳健（0.002–0.02 W 内结论不变）。
- $c_{\min}$ ≤ 4e5 时 Ref+ 的 $\sum_k c_k$ 恒定 8.522e7、`c_min_ok`=1.0000（0 步不可行）；$c_{\min}=8e5$ 时才降至 8.2233e7（−3.5%）、`c_min_ok`=0.8938。基线更早被咬住：4e5 时 Even 0.7729、Random 0.9042、Zhao-Ref 0.6875；8e5 时分别为 0.4813、0.6521、0.5521。Even 的 $\sum_k c_k$ 恒为 2.6940e7（$\rho$ 全取 0.9，投影只改 $\mathbf a$ 的分配）；Random 仅 −0.04%；Zhao-Ref 的 $\sum_k c_k$ 随 $c_{\min}$ 升至 2.8395/2.9015e7（Algorithm 1 的 $\rho$ 随 $c_{\min}$ 改变，解本身变了）。
- 注：$c_{\min}=8\times10^5$ 的 Ref+ 行不是纯 Ref+：`solve_coord` 有 31/480 步（6.46%）候选全不可行而回退 `EvenPolicy`，同时有 51/480 步（10.6%）投影不可行；该行是回退与不可行步的混合结果（`c_min_ok`=429/480=0.8938），不能当作 Ref+ 在 $c_{\min}=8e5$ 的纯表现。4e5 行无回退。默认 $c_{\min}=2e5$ 时 Ref+ 与 Even 全满足、Random 0.9938，位于"约束开始咬住但还可满足"的合理区间。

![图 5-7 p0 / c_min 敏感性（repair 开，K=8，4 seed×4 episode）：(a) p0→Σc_k；(b) c_min→Σc_k；(c) p0→c_min_ok；(d) c_min→c_min_ok；竖虚线=默认值](../code/figs/zhao_v2/fig6_sensitivity.png)

**图 5-7** $p_0$ 与 $c_{\min}$ 敏感性（repair 开，K=8，4 seed × 4 episode；单因素扫描，无误差棒）：(a) $p_0$→$\sum_k c_k$；(b) $c_{\min}$→$\sum_k c_k$；(c) $p_0$→`c_min_ok`；(d) $c_{\min}$→`c_min_ok`。竖虚线为默认值（$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps）。

![图 5-8 c_min 可行性投影前后对照：(a)(b) 各策略 repair 关/开配对哑铃图；(c) DDPG-24k 无 repair / 仅评测 repair / 重训 repair（MR）三态](../code/figs/zhao_v2/fig8_repair_projection.png)

**图 5-8** c_min 可行性投影（repair）前后对照（K=8，v=50 km/h，4 seed × 4 episode；误差棒=seed 标准差）：(a) $\sum_k c_k$ 与 (b) `c_min_ok` 的 repair 关/开配对哑铃图（空心=repair 关，实心=repair 开）；(c) DDPG-24k 的三种状态：无 repair（5.669e7、0.880）、仅评测开 repair（5.672e7、0.986）、训练+评测均开 repair 重训（MR，5.920e7、0.994）。解析基线的 after 为同策略 repair 开；(a)(b) 中 DDPG 的 after 为 MR 重训模型，其 5.669→5.920e7 含重训效应，不能全部归因于投影；同 ckpt 仅评测开 repair 的对照见表 5-6。

## 5.8 β 功率分配动作扩展（负结果）

**表 5-9 β 功率分配动作扩展（K=8，24k 步，4 训练 seed，repair 开）**

| 模型 | 动作维数 | $\sum_k c_k$（bps） | `c_min_ok` | reward |
|---|---:|---:|---:|---:|
| DDPG-24k+repair（MR，等功率动作，对照） | $2K+1=17$ | 5.9201e7 ± 1.91e6 | 0.9938 ± 0.0054 | +1.3137 ± 0.0674 |
| DDPG-dist（β 功率分配动作） | $3K+1=25$ | 5.3401e7 ± 4.10e6 | 0.9802 | +1.0252 |

**表 5-9 数据来源：** `docs/结果-Zhao-勘误与修正后总表.md` §8；`code/results/zhao_ddpg_MRd_s0..s3/eval_quick.csv`；等功率对照 `code/results/zhao_ddpg_MR_s0..s3/eval_quick.csv`。

作为探索性消融，将动作从 $2K+1$ 维的 $(p_c$ 占比、$\mathbf a$、$\boldsymbol\rho)$ 扩展为 $3K+1$ 维：额外输出 $K$ 维 β 经 softmax 归一化为各用户私有功率份额（`ZhaoParams.dist_power=True`，K=8 时 25 维），其余训练设置不变（24k 步、4 seed、repair 开）。加 β 动作后 DDPG 的 $\sum_k c_k$ 为 5.3401e7±4.10e6，比等功率动作的 5.9201e7 低 9.8%（5.340 vs 5.920），`c_min_ok` 0.9802、reward 1.0252 也低于等功率对照。该负结果说明在当前训练预算下，动作维数增大（17→25）与探索噪声增加反而使学习变差；本文不将 β 动作作为主方法。4 个 seed 为 5.089/5.202/5.118/5.951×10⁷。

# 第 6 章 结论与局限

## 6.1 结论

1. **DDPG 能学到明显优于启发式基线的策略，但仅约为数值参照的三分之二，尚不能替代 SCA。** 在相同问题、$1/M$ 标量信道与 MRT 等功率动作下，无 repair 的 DDPG-24k 的 $\sum_k c_k$ 为 5.669e7，是数值参照 Zhao-Ref+（8.522e7）的 66.5%，DDPG-12k 为 61.5%；DDPG-24k 的 `c_min_ok` 0.880 低于 Ref+ 的 0.912，reward 1.070 也低于 2.321。但 DDPG-24k 已是 Even 的 2.10×、Random 的 1.34×，并高于照抄 Algorithm 1 的 Zhao-Ref（2.601e7）与 Even（2.694e7）；Ref+ 为 Even 的 3.16×、Random 的 2.02×，Random 为 Even 的 1.57×。延长训练 12k→24k 提升 8.1%，但离 Ref+ 仍有 33.5% 差距，训练步数不是唯一原因；**训练+评测均开 c_min 可行性投影重训后 DDPG-24k+repair（MR）达 5.920e7，为 Ref+ 的 69.5%（Even 的 2.20×），`c_min_ok` 0.994**（表 5-6），但同一 M24 checkpoint 仅评测开 repair 只把 `c_min_ok` 抬到 0.9865、$\sum_k c_k$ 仅 5.672e7，说明 5.669→5.920 的增益来自重训而非投影本身。
2. **W 优化是剩余最大增益来源。** 在 16 个样本上，MRT 等功率 105.55 Mbps → W 数值优化 422.76 Mbps（均值之比 4.005×，+300.5%，16/16 提升，逐样本 +135%～+497%）；全 480 步协议上 97.06 → 373.44 Mbps（3.848×，+284.8%，480/480 步提升，配对差 +276.38 ± 118.27 Mbps）；叠加 $\rho$ 坐标搜索为 424.10 Mbps（4.018×）；真实 $\mathbf h$ MRT 与标量模型仅差 0.44%。完整数值求解器约为 MRT 的 3.8–4.0 倍。该结果只说明在固定 $\rho$ 的 W 子问题上仍有很大空间；373.44 Mbps 为 480 步直接标量 MRT 97.06 的比值，与主表 Ref+ 的 8.522e7 口径不同，不可混比。
3. **K 与车速：相对排序稳定，绝对 K 差异不显著，车速不敏感。** 9 个 K（高精度 8×8，repair 开）上排序均为 Ref+ > Random > Even > Zhao-Ref，同 seed 配对 Ref+/Even 3.028–3.152、Ref+/Random 1.940–2.012；但 K 间绝对差异在噪声内（ANOVA p=0.112，Kruskal–Wallis p=0.164，Holm 校正后均不显著），不能宣称最优 K；Ref+ 人均 Σc/K 由 5.072 严格单调降至 0.752×10⁷ bps/用户。20–100 km/h 内 Ref+ 仅 +0.081%（p=0.786），四策略排序不变且 Ref+ 的 `c_min_ok` 全为 1.000。
4. **掩码/SNR 自适应为 No-Go。** mask env 下 `Q_ok` 全为 0，B2 的 `c_min_ok=0.060` < 0.60，$\sum_k c_k$ 由 B0 的 2.516e7 降至 1.786e7（−29%）；在 $q\le1$ 且目标为 $\sum_k c_k$ 时，掩码只能做质量—速率权衡，不能作为主贡献。（B0 的 Even 是 mask env 的 Even，$\rho\approx0.9644$，与主表 Even $\rho=0.9$、2.694e7 不是同一策略。）
5. **β 功率分配动作为负结果。** 将动作扩展为 $3K+1$ 维（增加 β softmax 私有功率份额）后，DDPG-dist 的 $\sum_k c_k$ 为 5.3401e7±4.10e6，比等功率动作 DDPG-MR 的 5.920e7 低 9.8%；`c_min_ok` 0.9802、reward 1.0252，均未超过等功率对照。当前训练预算下不将 β 动作作为主方法。

综上，在本文设定下，Zhao 式 (12) 可以用 DDPG 学到有效策略，但无 repair 的 24k 模型仅约为数值参照的三分之二，尚不能宣称"接近/替代 SCA"；训练步数、动作表示与 c_min 投影机制都会影响结果。W 是下一步最值得接入的增益来源；β 动作扩展与掩码扩展均为负结果。

## 6.2 局限

- **W 尚未接入 DRL 动作空间。** DDPG 动作仍为 $2K+1$ 维的 $(p_c$ 占比、$\mathbf a$、$\boldsymbol\rho)$，W 固定为 MRT 等功率；W 优化是独立模型级数值实验（16 样本 + 480 步全协议；全协议 MRT 97.06 为直接标量式，与主表 Ref+ 的 8.522e7 口径不同），不能与 DDPG 的 480 步结果拼成同一算法。W 优化需完整 CSI 向量 $\mathbf h$，是完整信道 oracle。
- **信道/干扰近似。** 标量环境只保留 $\gamma_{0,k}$ 与 $1/M$ 干扰期望（公共流仍按等增益处理），是等增益统计近似而非逐实现完整 $\mathbf h$；完整 $\mathbf h$ 只在 W 实验中使用（按 $\gamma_0$ 生成独立复高斯方向，并非实测 V2X 小尺度信道）。W 优化用多起点 Adam 数值解，非原文 SCA，也不保证全局最优。
- **参数为本文设定。** $p_0=0.005$ W、$c_{\min}=2\times10^5$、$C,A$、$\rho_{\min}$ 等 Zhao 未给；Zhao 原文仿真配置为 $K=4$、$M=8$、$P_{\max}=30$ dBm，与本文 $M=4$、$K=8$、$P_{\max}=1$ W 不同，绝对数值不可直接比较。本文已对 $p_0$、$c_{\min}$ 做单因素敏感性（表 5-7/5-8），但仅覆盖 $p_0\in[0.002,0.02]$ W、$c_{\min}\in[1,8]\times10^5$ bps，其他参数（$C,A$、$\rho_{\min}$、$B$、$M$ 等）未做敏感性。
- **场景覆盖有限。** 主表为单 $K=8$、单车速 $v=50$ km/h；K 扫描（9 点）与车速扫描（6 点）已做，但均只评估参照/启发式基线，未为其他 K/v 重训 DDPG；同一 K 下的绝对差异不显著（ANOVA p=0.112）、车速效应可忽略（p=0.786），尚不能给出 DDPG 的 K/v 泛化结论；未测真实 DeepSC 保真度；掩码的 $Q$ 是 logistic 代理，$w$、$S^*=0.8$、$\lambda_Q=1$ 亦为本文设定，No-Go 只对本设定成立；mask env 的 B0 Even 与主表 Even 口径不同。
- **软约束与样本量。** $c_{\min}$ 仅以奖励罚项软约束，无投影时 DDPG-24k 的满足率 0.880；训练+评测均开投影重训后提升到 0.994，但投影只在 $\sum_k a_{{\rm lo},k}\le r_0^c$ 时可用，$c_{\min}=8e5$ 时 Ref+ 有 31/480 步回退 Even、51/480 步投影不可行（表 5-8）；同 ckpt 仅评测开 repair 的 `c_min_ok` 为 0.9865、$\sum_k c_k$ 仅 5.672e7。训练与评测各只有 4 个 seed（K/v 高精度为 8 个评测 seed）；24k、repair 等变体是在同一 480 步测试集上比较后选出的，缺独立验证集；$p_0$、$c_{\min}$ 敏感性只做单因素扫描（表 5-7/5-8）。W 优化解把公共功率压到 7.8%（16 样本）/5.39%（480 步），弱用户压到 $c_{\min}$ 边界，$\sum_k c_k$ 最大不代表逐用户公平或均改善。

后续可把 W 纳入动作空间或采用"DRL + 波束子问题"的混合求解，对 $c_{\min}$ 引入硬约束/原始-对偶方法，并为多 K、多车速重训 DDPG、在实测语义模型上验证。


---

