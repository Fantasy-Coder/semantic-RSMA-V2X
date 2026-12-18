# 第 2 章 系统模型与问题建模

> 本章模型、公式与算法均取自 Zhao 等 2025 年 IEEE TCOM 论文《Compression Ratio Allocation for Probabilistic Semantic Communication With RSMA》（T. Zhao et al., vol. 73, no. 9, pp. 7303–7316, Sept. 2025）。**公式编号沿用原文编号**，每式后注明对应关系与原文行号（行号指 `envs/tmp/pdftext/Zhao2025_CR_RSMA.txt`），便于逐条核对。本文只把原文的通用 MISO 下行信道换成 3GPP TR 37.885 highway LOS 的 V2X 信道，并把波束固定为 MRT 等功率；模型本身不改。原文未给的数值在 2.7 节标注"本文设定"。

## 2.1 场景描述

考虑 V2X 下行链路：单个 RSU（路侧单元）配置 $M=4$ 根天线，工作于 5.9 GHz 车联网频段，带宽 $B=10$ MHz，同时服务 $K$ 辆单天线车辆，采用 1-layer RSMA 与 4 天线 MRT 等功率波束。RSU 与每辆车共享一份概率图作为语义知识库：RSU 把第 $k$ 辆车的原始数据 $D_k$ 压缩为语义数据 $C_k$（压缩比 $\rho_k$）后经 RSMA 下发；车辆用本地概率图做语义推理，恢复原始数据。车辆以 $v=50$ km/h 运动，位置与阴影随 5 ms 时隙更新（阴影去相关距离 50 m）；小尺度衰落按期望并入 MRT 阵增益。信道按 3GPP TR 37.885 highway LOS 建模：$\mathrm{PL}(d)=38.77+16.7\log_{10}(d_{\rm m})+18.2\log_{10}(f_{c,\rm GHz})$ dB，$f_c=5.9$ GHz 时 100 m 处为 86.2 dB（$\alpha=1.67$），阴影 $\mathcal N(0,3^2)$ dB，$d\in[30,300]$ m；记为 $\mathbf{h}_k\in\mathbb{C}^{M\times1}$。

Zhao 原文 §II 考虑"一个 $M$ 天线基站 + $K$ 个单天线用户"的通用 MISO 下行，未指定 $\mathbf{h}_k$ 的分布；本文只把 $\mathbf{h}_k$ 具体化为上述 V2X 信道（3GPP TR 37.885 highway LOS、5.9 GHz、4 天线、车速 50 km/h）。式 (2)–(12) 的 RSMA 信号模型、语义模型与优化问题与原文一致，差异仅在信道与波束取值，见 2.6 节与 2.8 节。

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

即 $1/M$ 干扰修正（$M=4$；开关 `interference_exact=True` 为默认；设为 False 退回"等增益最坏假设" $p_i\gamma_{0,k}$ 作对照）。严格逐实现形式应保留交叉波束相关项 $|\mathbf{h}_k^{H}\mathbf{h}_i|^{2}/\|\mathbf{h}_i\|^{2}$，本文用其独立瑞利期望；不实现原文 §III-B 的 SCA 波束优化，也不做完整 $\mathbf{h}$ 上的 W 数值优化，第 3 章的数值参照均在固定 MRT 等功率下求解。

功率按动作分配：$p_c=(p_c/P_{\rm tx})\cdot P_{\rm tx}$、$p_k=(P_{\rm tx}-p_c)/K$，其中 $P_{\rm tx}=\max(P^{\max}-p_0\sum_k f(\rho_k),10^{-6})$（剩余功率全部用于发射，式 (12a) 按构造取等）。

在此设定下，式 (31)–(43) 退化为关于 $\mathbf{a}$ 的线性规划：由式 (12e) 得 $a_k\ge\max\{0,\,c_k^{\min}\rho_k-r_k^{p}\}$，由式 (12b) 得 $\sum_k a_k\le r_0^{c}$，而目标 $\sum_k(a_k+r_k^{p})/\rho_k$ 中 $r_k^{p}$ 与 $\mathbf{a}$ 无关，故先以 $r_0^{c}$ 满足全部下界，再把余额全部分给 $1/\rho_k$ 最大的用户。若按原文 Algorithm 1 求 $\boldsymbol{\rho}$ 并与该闭式 $\mathbf{a}$ 交替，即得到第 3 章的 Zhao-Ref；第 3 章进一步用 $\rho$ 坐标搜索与 $p_c$ 网格构造 PSCom-RSMA+ 数值参照。

## 2.7 参数表

下表为 V2X highway LOS 主场景参数；"来源/说明"列按 Zhao 原文、3GPP TR 37.885 与本文设定逐行标注。凡写"本文设定"者均为原文未给、由本文取定。

| 参数 | 取值 | 来源/说明 |
|---|---|---|
| 用户数 K | 8 | 本文设定（Zhao 原文仿真为 K=4） |
| 天线数 M | 4（MRT 等功率） | 本文设定（Zhao 原文仿真为 M=8） |
| 带宽 B | 10 MHz | Zhao 原文 |
| 载频 | 5.9 GHz | 本文设定（V2X 频段） |
| 信道 | 3GPP TR 37.885 highway LOS + 4 天线 MRT | 3GPP TR 37.885；Zhao 用 h_k^H 通用信道，未指定 |
| 路损模型 | PL(d)=38.77+16.7 log10(d_m)+18.2 log10(fc_GHz) dB | 3GPP TR 37.885 highway LOS |
| 路损指数 α | 1.67 | 3GPP TR 37.885 highway LOS |
| 参考路损 | 86.2 dB @ 100 m（fc=5.9 GHz） | 3GPP TR 37.885（由路损式代入） |
| 阴影标准差 | 3 dB | 3GPP TR 37.885 |
| 覆盖距离 d | [30,300] m | 本文设定 |
| 车速 v | 50 km/h | 本文设定 |
| 总功率 P_max | 1 W（30 dBm） | Zhao 原文（30 dBm） |
| 公共功率占比 p_c/P_tx | [0,1] | 本文设定（Zhao 由 W 隐含） |
| 计算功率系数 p_0 | 0.005 W | 本文设定（Zhao 只写 p_0 > 0，未给；取 0.005 使 ρ=ρ_min 时计算功耗约 12% P_max） |
| 分段数 D | 3 | 本文设定（Zhao 图示 3 段，未给斜率和边界） |
| 段边界 C | (1.0, 0.70, 0.40, 0.25) | 本文设定（C_0=1；C_d 按"越低压缩比越费算力"取递减） |
| 段斜率 A | (−1, −3, −6) | 本文设定（A_d<0，\|A_d\| 递增，符合 Eq.(10) "越往下越陡"） |
| 段常数 B | 由连续性：B_1=2.0, B_2=3.4, B_3=4.6 | 由 f(1)=1、段间连续反解（与 Zhao 的 B_d>0 一致性） |
| ρ_min | 0.25 | 本文设定（Zhao 只写 ρ_min，未给） |
| c_min | 2×10^5 bps | 本文设定（Zhao 只写 c_k^min，未给） |
| 时隙 / episode | 5 ms × 30 步 | 本文设定 |
| 评测 | 4 评测 seed × 4 episode（480 步/策略），同一批信道；repair_cmin 开 | 本文评测协议（Zhao 未给） |

说明：原文只给出符号 $M$、$B$、$P^{\max}$、$p_0$、$D$、$\{A_d,B_d,C_d\}$、$\rho_k^{\min}$、$c_k^{\min}$，未给具体数值；上表标注"本文设定"的行均为原文未给、由本文取定，不改变原文模型。Zhao 原文 §IV 的仿真配置为 $K=4$、$M=8$、$P_{\max}=30$ dBm、$B=10$ MHz、路损 $128.1+37.6\log_{10}d_{\rm km}$、阴影 4 dB，与本文主场景不同，绝对数值不可直接比较（见 4.3 节）。

## 2.8 与原文的差异清单

1. **信道换成 V2X highway LOS。** 原文用通用的 $\mathbf{h}_k$（通用 MISO 下行，未指定分布）；本文换成 3GPP TR 37.885 highway LOS 的 V2X 信道（5.9 GHz、$\alpha=1.67$、86.2 dB@100 m、3 dB 阴影、$d\in[30,300]$ m、车速 50 km/h）。只替换 $\mathbf{h}_k$ 的生成方式，式 (2)–(12) 的结构不变。
2. **MRT 等功率替代 SCA 波束优化。** 原文用式 (31)–(43) 的 SCA 联合优化 $\mathbf{a}$ 与 $\mathbf{W}$；本文主线固定 $\mathbf{W}$ 为归一化 MRT 等功率波束，只优化 $\mathbf{a}$ 与 $\boldsymbol{\rho}$，交叉项用独立瑞利期望 $p_i\gamma_{0,k}/M$；第 3 章的数值参照用 $p_c$ 网格 × $\rho$ 坐标搜索 × 闭式 $\mathbf{a}$ 求解，不实现 SCA，也不做 $\mathbf{W}$ 的数值优化。
3. **参数设定。** 原文只给符号与取值范围（$A_d<0$、$B_d>0$、$p_0>0$、$\rho_k^{\min}$、$c_k^{\min}$ 等），未给数值；本文按 2.7 节表格取 $K=8$、$M=4$、$B=10$ MHz、$P^{\max}=1$ W、$p_0=0.005$ W、$D=3$ 等，均为"本文设定"，后续应按实测概率图与芯片参数重新标定。
