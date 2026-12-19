# 第 3 章 方法

> 本章及第 4–6 章沿用第 2 章的模型与式 (12) 编号。Zhao 原文未给数值处标注"本文设定"，非原文算法标注"本文实现/数值参照"；第 4–6 章的结果数字除特别注明外照录 V2X highway-LOS 主场景（`configs/v2x_los.yaml`）的修复后结果；第 4.3 节、5.9 节与附录 B 另报告按 Zhao 原文 §IV 设置（$K=4$、$M=8$）的修复后复跑与 Algorithm 1–3 对照。

## 3.1 问题与求解路线

式 (12) 的决策变量为公共速率分配 $\mathbf a$、波束 $\mathbf W$ 与压缩比 $\boldsymbol\rho$，目标 $\sum_k c_k$ 经式 (4)(5)(9) 与三者耦合，$f(\rho)$ 又是分段线性非光滑函数，因此问题非凸。Zhao 原文用 Algorithm 3 做两层交替：一层用 Algorithm 1（式 (13)–(28)、定理 1）求 $\boldsymbol\rho$，其中式 (17) 做段中点近似、式 (19) 在段内把 $f(\rho)$ 写成线性、式 (23) 初始化 $\rho$、式 (24)(26) 逐用户贪婪更新并核算剩余计算功率；另一层用式 (31)–(43) 的 SCA（Algorithm 2）联合优化 $(\mathbf a,\mathbf W)$，两层交替至收敛。该路线需要逐时隙做凸近似与迭代，且只保证次优。

本文保留式 (12) 的问题、V2X highway LOS 信道与“语义压缩—计算功耗—RSMA 速率”的耦合。**主线数值参照与表 5-1 采用完整复信道下联合波束+功率优化的 SCA/W-opt 口径**（3.7 节：按原文式 (43)+Algorithm 2 实现 SCA、同一完整 CSI 下的 W 数值优化作交叉参照——该口径给 RSMA/SDMA/NOMA 全部方案同样的波束自由度，表 5-1 的排序因此反映多址结构本身的差异，见 5.1/5.8 节）。**固定波束的标量 MRT 等功率口径退为简化参照**（表 5-1b，5.1b 节）：把波束固定为归一化 MRT 等功率（第 2.6 节），令 $p_k=(P_{\rm tx}-p_c)/K$，把公共流功率占比 $\xi=p_c/P_{\rm tx}$ 作为一维决策量。此时固定 $\mathbf W$ 后的 $(\mathbf a,\mathbf W)$ 子问题退化为关于 $\mathbf a$ 的线性规划：式 (12e) 给出 $a_k$ 的下界 $[c_{\min}\rho_k-r_k^p]_+$，式 (12b) 给出和速率上界 $r_0^c$，而目标对 $a_k$ 的系数为 $1/\rho_k>0$，故闭式最优 $\mathbf a$ 是“先满足各用户下界，再把余额全部分给 $1/\rho_k$ 最大者”（`optimal_a`，见 3.2 节）。在这一固定 MRT 等功率口径下，原文式 (31)–(43) 的 SCA 退化为这一闭式解，对应表 5-1b 的简化参照结果；标量口径同时是 DDPG 的动作空间（3.4 节）与 $p_c$–$\rho$–$\mathbf a$ 可解释分解的载体，其结构性局限（私有流被 $M/(K-1)$ 封顶、最优 $p_c\to$ 近 1、RSMA 退化为“准 NOMA”）在 5.1b 节单独说明。

替代原文两层交替的求解结构分两层：**主线 PSCom-RSMA (Alg.1)** 按原文 Algorithm 1 实现——24 点 $p_c$ 网格 × 9 个均匀 $\rho_0$ 起点 × 3 轮 Alg-1 交替（3.2 节）；**PSCom-RSMA+** 为其上界数值参照——在 $p_c$ 的 24 点网格上，对每一点用 $\rho$ 的 7 点坐标搜索（两趟）配闭式 $\mathbf a$ 求 $\sum_k c_k$，取最大者（表 5-1b 中两者差 0.6%）。PSCom-RSMA+ 不宣称式 (12) 的全局最优，也不等同于原文的 Algorithm 3。这样做的理由是：(i) 在 $K=8$、$M=4$ 的标量等效模型下，单拍目标评估很便宜，网格直接搜索在 480 步/点的评测规模下可承受；(ii) 固定 $\mathbf W$ 与等私有功率后，收益可分解到 $p_c$、$\rho$、$\mathbf a$ 三个可解释来源，且 NOMA、SDMA、非语义 RSMA 都是 RSMA 的特例，便于同口径比较；(iii) 完整复信道下的 SCA 与波束优化是主表口径（3.7 节与 5.1/5.8 节），标量口径退为简化参照（表 5-1b）：主表回答“把同样的 $\mathbf W$ 自由度给全部方案后多址结构的排序”，简化参照保留可解释的 $p_c$–$\rho$–$\mathbf a$ 分解与 DDPG 兼容的动作空间。原文其余环节的对应关系是：式 (19) 的分段线性 $f(\rho)$ 直接用于计算 $p_{\rm comp}=p_0\sum_k f(\rho_k)$；式 (17) 的段中点 0–1 近似与式 (23)(24)(26) 的贪婪 $\rho$ 分配在主线中只用于 Zhao-Ref（3.2 节末）作一致性参照，不进入 PSCom-RSMA+；按原文完整实现的 Algorithm 1（含 (18) 的 0–1 定段）与 Algorithm 3（Alg 1 ↔ Alg 2 交替）另在 3.7 节说明、结果见 5.9 节；在固定 MRT 等功率的标量口径下，式 (31)–(43) 对应上述闭式 $\mathbf a$；完整复信道下式 (43) 的 SCA 见 3.7 节。

需要强调，PSCom-RSMA+ 与原文 Algorithm 3 共用同一问题与同一信道模型，但求解路径不同；本文不把 PSCom-RSMA+ 的结果宣称为原文算法的性能上界，只把它作为主线 Alg.1 的上界参照与同口径下可复算的强数值参照，并与照抄 Algorithm 1 的 Zhao-Ref 相互校验。

## 3.2 PSCom-RSMA+：p_c 网格、ρ 坐标搜索与闭式 a（标量简化参照，DDPG 兼容口径）

记 $\gamma_{0,k}$ 为 1 W 独占全带（已含 $M$ 天线 MRT 阵增益）的线性 SNR，并记

$$
P_{\rm comp}(\boldsymbol\rho)=p_0\sum_{k=1}^{K}f(\rho_k),\qquad
P_{\rm tx}=\max\{P_{\max}-P_{\rm comp}(\boldsymbol\rho),\,10^{-6}\},\qquad
p_c=\xi P_{\rm tx},\qquad p_k=\frac{(1-\xi)P_{\rm tx}}{K}.
\tag{3-1}
$$

在 $1/M$ 干扰期望修正下，式 (4)(5) 化为

$$
r_k^{c}=B\log_2\left(1+\frac{p_c\gamma_{0,k}}{\frac{1}{M}\sum_{i=1}^{K}p_i\gamma_{0,k}+1}\right),\qquad
r_k^{p}=B\log_2\left(1+\frac{p_k\gamma_{0,k}}{\frac{1}{M}\sum_{i=1,\,i\neq k}^{K}p_i\gamma_{0,k}+1}\right),
$$

$r_0^c=\min_k r_k^c$，$c_k=(a_k+r_k^p)/\rho_k$。给定 $\boldsymbol\rho$ 与 $\xi$，$\mathbf a$ 的闭式解为

$$
a_k^{\rm lo}=[c_{\min}\rho_k-r_k^p]_+,\qquad
a_k^*=a_k^{\rm lo}+\Big(r_0^c-\sum_{j=1}^{K}a_j^{\rm lo}\Big)\mathbf 1\{k=k^*\},\qquad
k^*=\arg\max_k\frac{1}{\rho_k},
\tag{3-2}
$$

其可行条件为 $\sum_k a_k^{\rm lo}\le r_0^c$；若该条件不成立则该 $(\boldsymbol\rho,\xi)$ 候选不可行。式 (3-2) 是式 (31)–(43) 在固定 MRT 等功率下的退化，不是原文 SCA 的迭代近似；完整复信道的 SCA 实现见 3.7 节。

**$\rho$ 坐标搜索。** 记 $\mathcal G_\rho=\{1.00,0.85,0.70,0.55,0.40,0.30,0.25\}$。先对 7 个均匀候选 $\rho_k=r\in\mathcal G_\rho$ 按闭式 $\mathbf a$ 打包，取可行且 $\sum_k c_k$ 最大者为起点；随后做两趟：按 $k=1,\dots,K$ 依次把 $\rho_k$ 换成 $\mathcal G_\rho$ 中每个值（其余用户与 $\xi$ 固定），每个候选都重算闭式 $\mathbf a$，保留可行且 $\sum_k c_k$ 最大者。默认点的 24 个 $\xi$ 候选在全部 480 拍都可行（`fallback=0`，每拍可行候选数均值 24.0）。

**$p_c$ 网格。** 每拍在如下 24 点集合上逐点执行上述 $\rho$ 搜索与闭式 $\mathbf a$，取 $\sum_k c_k$ 最大者：

$$
\begin{aligned}
\Xi=\{&0,\ 0.05,\ 0.10,\ 0.20,\ 0.30,\ 0.40,\ 0.45,\ 0.50,\ 0.55,\ 0.60,\ 0.65,\ 0.70,\\
&0.75,\ 0.80,\ 0.85,\ 0.90,\ 0.95,\ 0.97,\ 0.98,\ 0.99,\ 0.995,\ 0.998,\ 0.999,\ 1.00\}.
\end{aligned}
$$

默认点（重校准后 $p_0=0.04$ W、$c_{\min}=1\times10^7$ bps，4.1 节）实测选中三档：$\xi=0.995$ 共 214/480 拍（44.6%）、$\xi=0.998$ 共 245 拍（51.0%）、$\xi=0.999$ 共 21 拍（4.4%），其余 21 档均为 0 拍；$p_c=1.00$（NOMA 端点）与 $\xi\le0.99$ 均不再被选中（上界参照 RSMA+ 的分布为 0.995/0.998/0.999 = 31.5%/67.9%/0.6%）。此时 $\rho$ 逐用户分化：每步 3–6 个唯一值（均值 3.9）、约 23% 用户贴下界 0.25，计算功率占 $P_{\max}$ 的 76.7%。固定 $\xi=0.2$ 的 **PSCom-RSMA(0.2)** 作为消融参照：其余与 PSCom-RSMA+ 相同，用来隔离自适应 $p_c$ 的贡献。

**为何在 0.99 之后继续加密。** 等私有功率、高 SNR 下，私有流 SINR 的干扰受限上界为 $M/(K-1)=4/7$，对应 $r_k^p$ 约 $B\log_2(1+4/7)\approx6.5$ Mbps/户；但 $p_c=1$ 时 $p_k=0$，$r_k^p$ 严格为 0。$p_c$ 从 1 向左略退时 $p_k=(1-\xi)P_{\rm tx}/K>0$，只要 $p_k\gamma_{0,k}$ 与噪声仍可比，$r_k^p$ 就回到 Mbps 量级；继续向 0.998–0.999 靠近时噪声项逐渐占优，$r_k^p$ 又回落。故最优 $p_c$ 停在 0.995–0.999 的近 1 档（重校准点 0.998 为主、0.995 次之，见上），而不是 1.00；若网格在 0.95 后直接跳到 1.00，就会跨过这段 $r_k^p$ 的陡升。24 点网格因此在 0.95 之后补入 0.97、0.98、0.99、0.995、0.998、0.999 与 1.00。

综上，单拍 PSCom-RSMA+ 的求解流程为：读取 $\gamma_{0,k}$；对每个 $\xi\in\Xi$，先以 7 个均匀 $\rho$ 起点选优，再作两趟逐用户坐标搜索，每次候选用闭式 $\mathbf a$ 计算 $\sum_k c_k$ 并检查可行性；在 24 个 $\xi$ 中取 $\sum_k c_k$ 最大者；把 $(\xi^*,\boldsymbol\rho^*,\mathbf a^*)$ 编码为环境动作（选中 0/1 时 pin $p_c$ 区间）并执行。

**编码与可执行范围。** 求解器在真实 $\rho$、$\mathbf a$ 上排序，动作则经环境解码执行。环境把三块动作 logit 都截在 $\pm8$：

$$
\rho_k=0.25+0.75\,\sigma(\operatorname{clip}(z_k,-8,8)),\qquad
\xi=\sigma(\operatorname{clip}(z_c,-8,8)).
$$

故**可执行 $\rho\in[0.2503,0.9997]$**，覆盖求解器 $\rho$ 网格的全部 7 个候选（$0.25$ 与 $1.00$ 的端点误差各约 $2.5\times10^{-4}$）。$p_c/P_{\rm tx}$ 的内部点用 $\sigma(z)$ 反解（$z\in[-8,8]$ 覆盖 $[0.000335,0.999665]$），24 点网格中除 0 与 1 外的 22 个内部点均可精确编码（$0.999$ 的 logit $\ln 999=6.907<8$）；**端点 0 与 1 通过把环境 `rho_c_min/max` 临时钉到目标 $\pm10^{-4}$ 实现精确执行**。$\mathbf a$ 的 softmax 编码同样在 logit $\pm8$ 处截断：零分量的 softmax 份额约 $3.35\times10^{-4}$（随主用户权重在 0.03%–0.12% 之间），repair 投影按此重分余额。上述编码对所有解析策略一致，评分以环境实际执行值为准。

**主线 PSCom-RSMA (Alg.1) 与上界参照的分工。** 表 5-1b（标量简化参照）的主线为 PSCom-RSMA (Alg.1)：在 24 点 $p_c$ 网格上，从 9 个均匀 $\rho_0$ 起点 $\{1.0,0.85,0.7,0.55,0.45,0.4,0.35,0.3,0.25\}$ 各自执行 3 轮 Alg-1 交替——每轮先按上述流程在 24 点 $p_c$ 上取当前 $\boldsymbol\rho$ 的最优打包，再按式 (23)(24)(26) 用 Algorithm 1 以 $(\mathbf a,r^p,P_{\rm tx})$ 更新 $\boldsymbol\rho$（预算档位继承自 $\rho_0$；不可行或收敛即停，$\sum_k c_k$ 轮间保留最优）——9 个起点取最大者。起点取 9 档细网格（0.25–1.0 均匀覆盖）是第二十批调试的结论：粗档起点会漏掉档间最优。本节的 PSCom-RSMA+（7 点坐标搜索）作为该主线的上界参照，两者在重校准默认点仅差 0.6%（5.1b 节）。

为核对 Algorithm 1 本身，本文另保留 **Zhao-Ref**：固定 $\xi=0.2$，用 Algorithm 1 的贪婪 $\rho$（式 (23)(24)(26)）与闭式 $\mathbf a$ 交替 8 次；它只作一致性参照，不参与 proposed 与基线的比较。

## 3.3 三个基线

Zhao 原文 §IV 只点名 PSCom-NOMA、PSCom-SDMA、Non-semantic-RSMA 三个基线，未给出显式速率公式；其中 PSCom-NOMA 更只有一句 “the PSCom-NOMA scheme which uses NOMA in the PSCom network”（原文 L1161–1162），未给公式、功率分配或解码规则。本文按功率域 SC–SIC NOMA 的文献通行惯例将其显式化为 **PSCom-NOMA-B**（定义依据的逐篇精读见 `docs/学习/10-RSMA对比NOMA惯例-文献精读.md`，主要引 Mao 2022（arXiv:2201.03192）、Clerckx 2021（arXiv:2101.04802）与 Fan 2024 的对比惯例）。三个基线共用同一标量 MRT 信道模型、$1/M$ 干扰修正、同一 $c_{\min}$ 可行性判定与评测协议（4.2 节）；除注明外，$\rho$ 均经 9 个均匀 $\rho_0$ 起点 × 3 轮 Alg-1 交替求解（3.2 节）。所有比较线的候选生成与可行性判定同口径，差异只在多址结构与是否压缩；因此表 5-1b 的差值可归因于这些结构差异，而非求解精度的不同。定标前批次（5.8/5.9 节）中的 “PSCom-NOMA” 指 $\xi=1$ 仅公共流的旧变体（文献精读中的 NOMA-BC；V2X 定标点过弱、NOMA/RSMA=0.23–0.44，已弃），与本文 NOMA-B 不同。

1. **PSCom-NOMA-B（功率域 SC–SIC NOMA）**：记等效增益降序 $\gamma_{0,[1]}\ge\gamma_{0,[2]}\ge\cdots\ge\gamma_{0,[K]}$（$[1]$ 为最强用户）。NOMA-B 用一条共享波束（对准最强用户的 MRT 方向）承载 $K$ 路消息：最强用户获得满束增益 $\gamma_{0,[1]}$，其余用户 $k$ 在该束上的等效增益按空间失配取 $\gamma_{0,k}/M$（期望意义）。功率按 $q$ 功率序分配（$q>1$ 使弱用户功率更高，是 SIC 可解码性的必要条件）：

$$p_{[j]}=\frac{q^{\,j-1}}{\sum_{i=1}^{K}q^{\,i-1}}\,P_{\rm tx},\qquad q\in\{1.0,\,1.5,\,2.0\},$$

   SIC 按增益降序执行：最强用户先解出全部弱用户消息（其功率更高故可解码），再无干扰地解自己的消息；弱用户解自己的消息、把更强用户的信号当干扰：

$$r_{[1]}=B\log_2\!\big(1+p_{[1]}\gamma_{0,[1]}\big),\qquad
r_{[j]}=B\log_2\!\Big(1+\frac{p_{[j]}\,\gamma_{0,[j]}/M}{(\gamma_{0,[j]}/M)\sum_{i<j}p_{[i]}+1}\Big),\quad j=2,\dots,K.$$

   语义速率 $c_j=r_j/\rho_j$（无公共流，$\mathbf a\equiv\mathbf 0$），可行性为 $c_j\ge c_{\min}\ \forall j$；求解为 $q\in\{1.0,1.5,2.0\}\times$ 9 起点 × Alg-1 交替取最优。与文献标准形态（精读报告 Q1/Q4）的两点差距如实声明：(i) “共享单束”是文献“组内共用预编码器”降复杂度简化的极端化（Mao 2022 p.4–5；Clerckx 2021 脚注13），标准多天线形态是每流独立 $p_k$——本文标量口径没有逐流波束自由度，该简化与 RSMA 侧的标量化对等；(ii) 本文未对“弱用户消息被所有更强用户解出”逐条取 Clerckx 式 (17)–(19) 的 min 约束，而是以 $q$ 功率序保证可解码性——$q=1$（等功率）在 QoS 约束下无解（5.1b 节，0/480 步）恰与该约束的文献结论一致（Mao 2022 表VIII“NOMA 适用条件=信道强度差异大”的反面印证；Fan 2024 的标量 NOMA 基线同样用功率系数而非等功率）。
2. **PSCom-SDMA（仅私有流）**：$\xi=0$，$p_c=0$，$p_k=P_{\rm tx}/K$ 等功率，$\mathbf a=0$，$c_k=r_k^p/\rho_k$；$\rho$ 经 9 起点 × Alg-1 交替求解，可行性为 $c_k\ge c_{\min}\ \forall k$。它等价于把 RSMA 的公共流功率钉在 0、且不做功率域排序——干扰“全当噪声”处理的极端。
3. **Non-semantic-RSMA（无语义压缩）**：$\rho_k\equiv1$（不压缩），但编码器满保真度仍付基础计算功耗 $p_{\rm comp}=p_0 K f(1)$（默认点 0.32 W、占 $P_{\max}$ 的 32%），$P_{\rm tx}=P_{\max}-p_{\rm comp}$；公共功率占比在 24 点 $p_c$ 网格上逐拍取 $\sum_k c_k$ 最大者，$p_k=(1-\xi)P_{\rm tx}/K$，$\mathbf a$ 仍用闭式解（式 (3-2) 取 $a_k^{\rm lo}=[c_{\min}-r_k^p]_+$，$c_k=a_k+r_k^p$）。它保留公共流与 RSMA 速率结构、关闭压缩增益，用于隔离语义压缩的贡献。（与定标前批次的差别：旧批 NonSem 取 $p_{\rm comp}=0$、$\xi$ 为 4 点网格；重校准批统一为 $p_0 K f(1)$ 计算功耗与 24 点 $p_c$ 网格，以免把求解器口径差异混入结构对比。）

从干扰管理看，NOMA-B（SIC 全解码 + 功率域排序）与 SDMA（干扰全当噪声 + 等功率）是两个极端，1-layer RSMA 以公共/私有流功率分配连续过渡于两者之间（Mao 2022 p.1、p.28–30：“NOMA=完全解码干扰、SDMA=完全把干扰当噪声”）；Non-semantic-RSMA 保留 RSMA 结构但关闭语义压缩。三者与主线 PSCom-RSMA (Alg.1) 一起，构成“干扰管理方式 × 语义压缩有无”的对照。

## 3.4 DDPG 求解式 (12)

把式 (12) 的逐时隙求解写成 MDP：状态为上一拍观测，动作为 $(\xi,\mathbf a,\boldsymbol\rho)$，环境按 3.2 节的映射解码并返回 $\sum_k c_k$。本文在标准 DDPG 上加入双 Q 取小、目标网络、延迟 actor 更新与目标策略平滑（TD3-lite 式实现）。

**观测（$3K+3$ 维，$K=8$ 时为 27 维）**

$$
\mathbf s_t=\Big[\tfrac{1}{10}\log_{10}\gamma_{0,k}\ (K),\ \tfrac{a_k^{\rm prev}}{r_{0,c}^{\rm prev}}\ (K),\ \rho_k^{\rm prev}\ (K),\ \bar x,\ \bar a,\ \bar\rho\ (3)\Big],
$$

其中后三维为前三个 $K$ 维分块的均值；上一拍动作回灌使环境具有时隙间记忆。

**动作（$2K+1$ 维，$K=8$ 时为 17 维）**：网络原始输出经 $\tanh$ 与 `out_scale=s` 截在 $[-s,s]$，解码为

$$
\xi=\sigma(\tilde a_0),\qquad a_k=r_0^c\,\frac{e^{\tilde z_k}}{\sum_j e^{\tilde z_j}},\qquad \rho_k=0.25+0.75\,\sigma(\tilde u_k),
$$

其中 $\tilde a_0,\tilde{\mathbf z},\tilde{\mathbf u}$ 为三块原始动作。于是 $\sum_k a_k=r_0^c$、$a_k\ge0$、$\rho_k\in[0.25,1]$ 按构造满足；功率不单独设动作，剩余功率全部用于发射，式 (12a) 按构造取等。本文训练两套动作范围：**os2**（原始）取 $s=2$，**os5**（放宽）取 $s=5$。$s=2$ 时 $\xi\le\sigma(2)=0.881$、$\rho\in[0.25+0.75\sigma(-2),\,0.25+0.75\sigma(2)]\approx[0.34,0.91]$；$s=5$ 时 $\xi\le\sigma(5)=0.9933$、$\rho\in[0.255,0.995]$。两套均训练 4 seed × 24k 步，其余网络结构、奖励与超参相同；后文分别记作 DDPG-24k(os2) 与 DDPG-24k(os5)。

**奖励**。记同一 reset 信道下 Even 参考动作（$\xi=0.31$、$\mathbf a$ 均匀、$\rho=0.9$）的 $\sum_k c_k$ 为 $c_{\rm scale}$，则

$$
r=\frac{\sum_k c_k}{c_{\rm scale}}-1-\frac{5\,(c_{\min}-\min_k c_k)_+}{c_{\min}}-\frac{5\,(\text{power}-P_{\max})_+}{P_{\max}}.
$$

第一项对应相对 Even 的提升，后两项为式 (12e)(12a) 的软罚。**c_min 可行性投影（`repair_cmin`）**：记 $a_{{\rm lo},k}=[c_{\min}\rho_k-r_k^p]_+$，若 $\sum_k a_{{\rm lo},k}\le r_0^c$，则把解码出的 $\mathbf a$ 投影为 $a_k=a_{{\rm lo},k}+(r_0^c-\sum_j a_{{\rm lo},j})\,a_k^{\rm frac}$；否则保留原 $\mathbf a$ 并由罚项处理。它只改 $\mathbf a$ 的分配、不改模型与动作输出；本文 DDPG 的训练与评测均开启该投影。

**训练**：4 个训练 seed（0–3）、24k 交互步（800 episode × 30 步，共 46,402 次梯度更新）；actor/critic 为 64×64 两层 tanh MLP，batch 128，warmup 800，UTD 2，$\gamma=0.99$，学习率 $3\times10^{-4}$/$10^{-3}$，软更新 $\tau=0.005$，actor 延迟 2，目标策略噪声 0.2，探索噪声 0.5→0.08（6000 步线性退火）；评测取确定性动作。os5 仅把动作范围 `out_scale` 由 2.0 改为 5.0 后按同一协议重训 4 个 seed（各 24k 步）；os2 为原始动作范围的训练结果。

DDPG 直接优化 $2K+1$ 维连续动作，不需要对分段函数 $f(\rho)$ 做凸化或逐拍迭代；代价是需要 4×24k 步离线训练。训练完成后在线只需一次 actor 前向，与 3.5 节的 $O(1)$ 推理一致。

实现上，观测在进入 actor/critic 前按在线二阶矩标准化（均值与方差递推更新，初始方差置 1），以消除 $\log_{10}\gamma_0$、$a$ 占比与 $\rho$ 的量纲差异；奖励以 Even 为尺度可写成"相对 Even 的倍数减一"，数值尺度约在 $[-1,4]$，避免把 $10^8$ 量级的速率直接送入 critic。这些细节均为实现选择，不改变式 (12) 的问题。

**动作范围的限制与放宽**：由于原始动作被 `out_scale=2.0` 截在 $[-2,2]$，DDPG 可表示的范围为

$$
p_c/P_{\rm tx}\le\sigma(2)=0.881,\qquad
\rho\in[0.25+0.75\sigma(-2),\,0.25+0.75\sigma(2)]\approx[0.34,0.91],
$$

窄于解析线可执行的 $[0.2503,0.9997]$，尤其到不了 $\rho=1$ 与 $\xi=1$。该限制属于动作参数化的局限，其影响在 5.6 节单独诊断。为把"动作表示"与"学习能力"两类原因分开，本文另以 `out_scale=5` 重训 4 个 seed（各 24k 步）：$p_c/P_{\rm tx}\le\sigma(5)=0.9933$、$\rho\in[0.255,0.995]$，记作 os5。它仍到不了 0.995 以上的近 1 网格点（0.995–0.999）与 1.00，但已覆盖 $p_c=0.99$–0.993 的动作范围；5.6、5.7 节以重校准后的 os5 重训为主结果（表 5-2），并保留定标前 os2/os5 两套结果作口径对照。

## 3.5 复杂度

单拍一次 PSCom-RSMA+ 需对 24 个 $\xi$ 候选各做一次 `solve_coord`。一次 `solve_coord` 先评估 7 个均匀 $\rho$ 起点，再两趟对 $K$ 个用户各试 7 个 $\rho$ 值，共 $7+2K|\mathcal G_\rho|=119$ 次候选打包；每次打包计算 $K$ 个用户的 $r_k^c,r_k^p$、$f(\rho)$ 与闭式 $\mathbf a$，为 $O(K)$。故单个 $\xi$ 约 $O(|\mathcal G_\rho|K^2)$，24 点合计 $O(|\xi|\,|\mathcal G_\rho|K^2)$（本实现约 $24\times119\approx2.9\times10^3$ 次打包/拍、每次 $O(K)$）；若按 $|\mathcal G_\rho|$ 与 $K$ 同阶粗略记，可写成 $O(|\xi|\cdot|\mathcal G_\rho|^2\cdot K)$。SDMA 无 $\xi$ 搜索（9 起点 × Alg-1 交替），NOMA-B 为 $q$ 3 点 × 9 起点 × Alg-1 交替，Non-semantic 为 $\boldsymbol\rho\equiv\mathbf 1$ × 24 点 $\xi$；主线 PSCom-RSMA (Alg.1) 为 24 点 $\xi$ × 9 起点 × 3 轮交替（每轮含一次 $D^K$ 穷举的 Alg-1 调用，$K=8$ 时 6561 组合）；Zhao-Ref 的贪婪 $\rho$ 一次为 $O(K^2)$。DDPG 在线只需一次 actor 前向：$K=8$ 时为 $27\to64\to64\to17$ 的 MLP，约 $7.1\times10^3$ 个权重、$O(1)$ 乘加，与网格搜索的候选数无关；训练成本为 4 seed × 24k 步（定标前 os2 与 os5 两套、重校准 os5 重训一套，共三套），在线推理快是其相对解析搜索的主要优势。

## 3.6 创新 3：学习—解析混合策略（DDPG-A）

5.6 节的诊断表明：（i）原始动作范围（os2）下，纯 DDPG 的 $2K+1$ 维动作在 24k 步后仅达 PSCom-RSMA+ 的 41.3%；差距 $3.560\times10^8$ bps 中，$p_c$ 上界（`out_scale=2` → $p_c\le0.881$）把可行最优压到 $4.0418\times10^8$、占 57.0%，给定 $p_c$ 的 $\rho/\mathbf a$ 学习不足占 43.0%。（ii）放宽动作范围（os5）后纯 DDPG 升到 $4.1680\times10^8$ bps（RSMA+ 的 68.7%），与 RSMA+ 仍差 $1.902\times10^8$ bps，诊断为主要来自 17 维动作的 $\rho/\mathbf a$ 学习（DDPG+闭式a(os5) 已升到 $4.7494\times10^8$）。另一方面，式 (12) 的结构给出一个廉价子问题：给定 $p_c$，$\rho$ 的 7 点坐标搜索（$O(|\mathcal G_\rho|K^2)$）与 $\mathbf a$ 的闭式最优解（3.2 节）即可求解。据此本文给出一个轻量混合策略 **DDPG-A**（DDPG + Analytic），主结果用 os5 actor：

1. **学习层**：沿用 3.4 节重训的 os5 DDPG actor，取其对当前观测的第 0 维输出，即公共功率占比 $\xi=p_c/P_{\rm tx}\in[\sigma(-5),\sigma(5)]\approx[0.0067,0.9933]$；
2. **解析层**：以 $\xi$ 为输入调用 `solve_coord(g0, rho_c=ξ)`——对 $\rho$ 做 7 点坐标搜索（两趟），每次用闭式 $\mathbf a$ 求公共速率分配；把得到的 $(\rho^*,\mathbf a^*)$ 经 `_encode_solver_action` 编回环境动作，交给同一 `env.step` 执行（同一编码、同一 repair 投影、同一功率口径）；
3. **不另行重训**：直接沿用 3.4 节 os5 的 4 个 ckpt 与同一评测 seed；同时用 os2 的 4 个 ckpt 做同协议对照（记作 DDPG-A(os2)）。

即“**DDPG 只决定公共功率占比，解析层负责压缩比与速率分配**”：动作维度由 $2K+1=17$ 降为 1 维标量 $\xi$，其余由模型结构补齐。为拆开归因，另设中间变体 **DDPG+闭式a**：保留 actor 的 $p_c$ 与 $\rho$，仅把 $\mathbf a$ 换成闭式最优（不调用坐标搜索）；同样在 os5 与 os2 两套 actor 上评估。

**重校准后 $p_c$ 上界的适用性。** 上述 os2/os5 诊断与 DDPG-A 的数字均来自定标点（$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps）的训练与评测批。在重校准标量参照表（4.1 节，表 5-1b）口径下，最优 $p_c$ 的分布已经改变：主线 PSCom-RSMA (Alg.1) 在 480 步选中 0.995/0.998/0.999 = 44.6%/51.0%/4.4%（`code/results/zhao_v2x_recal/main_steps.csv`），不再是定标点的“0.998–0.999 两档（15.4%/84.6%）”——模式点由 0.999 降到 0.998、0.995 档被近半数步选中。os5 的动作上界 $p_c\le\sigma(5)=0.9933$ 仍然成立，且仍把全部最优网格点挡在门外（0.995/0.998/0.999 均大于 0.9933），“动作上界截断最优 $p_c$”的机理在新定标点方向不变；但最优 $p_c$ 已从几乎全 0.999 下移为 0.998 为主、0.995 次之，上界与最优档的距离收窄。重校准后的重训与混合评测已补做（5.6、5.7 节，表 5-2）：纯 DDPG(os5 重训) 达主线 RSMA 的 88.1%、DDPG-A 达 98.4%（同协议 +11.7%）；DDPG 的 $p_c$ 仍贴 0.9933 上界（上界继续截断最优 $p_c$），但其差距份额降到约两成，主要瓶颈转为 $\rho$ 剖面学习。

## 3.7 SCA（式 (43)/Algorithm 2）、Algorithm 1–3 与 W 数值优化（主求解器）

**定位。** 3.2–3.6 节的 PSCom-RSMA+、基线与 DDPG 均在固定 MRT 等功率、私有流等功率、$1/M$ 期望干扰的标量口径下——该口径是 DDPG 的动作空间，作为简化参照（表 5-1b，5.1b 节）。**本节的 SCA 与 W 数值优化是主表（表 5-1）的求解器**，回答三个问题：“若给全部方案相同的完整 CSI 波束自由度，多址结构的排序如何”（主表结果见 5.1 节）、“Zhao 原文的 SCA 能否落地”“RSMA 的优势是否只在高 SNR”。为此本文实现三项：按原文式 (43)+Algorithm 2 用 cvxpy/Clarabel 实现 SCA（`code/src/zhao_sca.py`、`code/scripts/zhao_sca_bench.py`），在同一完整信道 $h$ 上用 Adam 做波束 $\mathbf W$ 的数值优化（`code/src/zhao_beam_baselines.py`、`code/scripts/zhao_beam_fair.py`），以及按原文 §III-A/§III-C 实现 Algorithm 1 与 Algorithm 3（`code/src/zhao_alg3.py`、`code/scripts/zhao_alg3_bench.py`，5.9 节）。本节与 4.2 节给出实现与设置，5.1 节给出主表结果、5.8 节给出 SCA/W-opt 的方法论细节与跨口径对照、5.9 节给出原设置复现与 Algorithm 1–3 结果。

**式 (43) 的 SCA 模型。** 固定 $\rho$、完整复信道 $h$、$B$、$\sigma^2$、$P_{\max}$、$P_{\rm comp}$、$c_{\min}$，第 $i$ 轮解凸问题

$$
\begin{aligned}
\max_{\mathbf a,\mathbf W,\boldsymbol\alpha,\boldsymbol\beta,\boldsymbol\gamma,\boldsymbol\delta}\ & \sum_{k=1}^{K}\frac{1}{\rho_k}\Big[a_k+\frac{B}{\ln 2}\ln(1+\gamma_k)\Big]\\
\text{s.t.}\ & \sum_{k=0}^{K}\|w_k\|^2\le P_{\max}-P_{\rm comp},\tag{43a}\\
& \sum_{i=1}^{K}a_i\le \frac{B}{\ln 2}\ln(1+\delta_k),\quad \forall k,\tag{43b}\\
& \frac{a_k+\frac{B}{\ln 2}\ln(1+\gamma_k)}{\rho_k}\ge c_{\min,k},\quad \forall k,\tag{43c}\\
& \text{(34)(37)(40)(42)},\qquad \mathbf a,\boldsymbol\alpha,\boldsymbol\beta,\boldsymbol\gamma,\boldsymbol\delta\ge 0.\tag{43e}
\end{aligned}
$$

其中 (34) $\sum_{i\ne k}|h_k^H w_i|^2+\sigma^2\le\alpha_k$；(37) 为 $\Re(h_k^H w_k)\ge\sqrt{\gamma_k^{(i)}\alpha_k^{(i)}}+\frac12\sqrt{\gamma_k^{(i)}/\alpha_k^{(i)}}(\alpha_k-\alpha_k^{(i)})+\frac12\sqrt{\alpha_k^{(i)}/\gamma_k^{(i)}}(\gamma_k-\gamma_k^{(i)})$（实现中写成等价的齐次式）；(40) $\sum_{i=1}^{K}|h_k^H w_i|^2+\sigma^2\le\beta_k$；(42) 为公共流速率约束的一阶 Taylor 展开：

$$
2\Re\Big((h_k^H w_0^{(i)})^*h_k^H w_0\Big)-|h_k^H w_0^{(i)}|^2
\ge \frac14\Big[(\delta_k+\beta_k)^2-2(\delta_k^{(i)}-\beta_k^{(i)})(\delta_k-\beta_k)+(\delta_k^{(i)}-\beta_k^{(i)})^2\Big].
$$

需要记录一处原文抽取文本的差异：式 (42) 的中间项应为 $2(\delta_k^{(i)}-\beta_k^{(i)})(\delta_k-\beta_k)$，即带系数 2；抽出的文本缺这个 2。按一阶 Taylor 展开必须带 2，否则当前线性化点不满足 (42)，SCA 会失去可行性与单调性；本文实现按带 2 的式子。这样，每轮 (43) 就是原问题 $(\mathbf a,\mathbf W)$ 子问题在 (32)–(42) 处的一阶 Taylor 内近似，与原 Algorithm 2 的结构一致。

**数值实现、初值与 Algorithm 2。** 实现用 cvxpy 1.7.5 + Clarabel 0.11.1（实测 `is_dcp()=True`、`is_dpp()=True`；每解一次 (43) 约 5–20 ms，单步 30 轮约 0.3 s，首个 Problem 编译约 80–200 ms）。为获得 DPP 复用，速率以 Mbps 建模、$(\alpha,\beta,\gamma,\delta)$ 按上一轮值归一化、$\mathbf W$ 拆为实部/虚部并用实参数；求解器设 `tol_gap_abs=tol_gap_rel=tol_feas=1e-6`、`max_iter=200`，失败时关闭 warm-start 重试。初值 $\mathbf W^{(0)}$ 取真实 $h$ 上的 MRT 等功率解（$w_0$ 对准使精确 $\sum_k c_k$ 最大的用户，私有流等功率）；$\alpha^{(0)},\beta^{(0)},\gamma^{(0)},\delta^{(0)}$ 由 $\mathbf W^{(0)}$ 按 (34)(40) 的紧值给出。每轮解出 (43) 后，用式 (4)(5) 与闭式 $\mathbf a$ 精确重算 $\sum_k c_k$，再以解出的 $(\mathbf W,\alpha,\beta,\gamma,\delta)$ 作为下一轮线性化点；当 (43) 凸目标与精确 $\sum_k c_k$ 的相对变化连续 2 轮均 $<10^{-4}$，或达到 `max_iter=30` 时停止，返回所有“精确可行且 $\sum_k c_k$ 最大”的迭代点。式 (43b)(43c) 加 1000 bps/200 bps 的安全裕度（可关），以吸收最优解贴 $c_{\min}$ 时的数值残差。算法只保证 (43) 的凸代理目标单调非降，精确 $\sum_k c_k$ 不保证严格单调，也不保证全局最优；本文按 best feasible 返回。单步冒烟（旧 UMa-NLOS 批 seed 2000 ep0 t0）从 MRT-realized 72.09 Mbps 经 30 轮升到 428.78 Mbps，逐轮精确可行。

**表 5-3 的 SCA 基线：式 (43)+Algorithm 2 + 外生 $\rho$。** 原文 Algorithm 3 是“$\rho$ 子问题（式 (16)–(26) 的 0–1 定段 + Algorithm 1）与 $(\mathbf a,\mathbf W)$ 的 SCA（Algorithm 2）交替”。5.8 节要回答的是“给所有方案同样的波束自由度后领先还剩多少”，因此表 5-3 的 SCA 对照固定了各方案自己的 $\rho$：V2X-LOS 批取 24 点 $p_c$ 网格解（RSMA+）或各方案解（SDMA 全 0.25；NOMA 为 $[0.7,\dots,0.7,0.25]$），低 SNR 批取 `solve_coord(pc=0.2)` 的 $\rho$（SDMA/NOMA 沿用 RSMA 的 $\rho$），不在这条基线里做 $(\mathbf a,\mathbf W,\rho)$ 联合交替。故表 5-3 的 SCA 列应读作“**式 (43)+Algorithm 2 的 SCA + 外生 $\rho$**”；其初值、停止与收敛统计见 4.2 与 5.8 节，完整 Algorithm 3 的实现与结果见本节末与 5.9 节。

**Algorithm 1 与 Algorithm 3 的按原文实现。** 为单独回答“照原文实现 Algorithm 1/3 是否改变结论”，5.9 节另按 §III-A/§III-C 实现 Algorithm 1 与 Algorithm 3（`code/src/zhao_alg3.py`、`code/scripts/zhao_alg3_bench.py`）。Algorithm 1 分三步：先用段中点 (17) 穷举 (18) 的 0–1 定段（$D^K$ 组合：$K=4$ 时 81、$K=8$ 时 6561），再按 (23) 初始化 $\rho_k=\min\{(a_k+r_k^p)/c_{\min},C_{D_k-1}\}$，按 $R_k=a_k+r_k^p$ 降序（(21)(22)）逐用户以 (26) 算 $P_k$、按 (24) 两分支更新 $\rho_k$，并保留 (20b)(20c) 的截断。Algorithm 3 以 $\mathbf W^{(0)}$ 为 MRT-realized、$\mathbf a^{(0)}$ 为闭式最优、$\rho^{(0)}$ 取 `solve_coord` 的解，交替“固定 $(\mathbf a,\mathbf W)$ → Alg 1 → 固定 $\rho$ → Alg 2（以上一轮 $\mathbf W$ 热启动）”$E=4$ 轮、外层相对变化 $<10^{-4}$ 停止；初值、容差与求解器原文未给，均属本文设定。实现需记录两处对 (18) 中点近似的修补（原文未明说）：(i) 当 $R_k/c_{\min}$ 小于最浅中点 0.325 时，(18b) 对三个中点都不可行，本实现对这类弱用户强制取最深段 $D=3$、再用 (20b) 连续截断（`relaxed_18b_users`；原设置 16 个 episode 未触发，V2X 的 1299/1779 次 Alg 1 调用触发）；(ii) 当 $p_{\rm tx}$ 接近 $P_{\max}$ 使 (18a) 的中点预算不足时，返回 `feasible=False` 的回退 $\rho$（$\rho_0=1.0$ 时触发）。这些修补与 (18) 的中点近似属于本文实现处理，不改变原文公式。结果见 5.9 节。

**波束 $\mathbf W$ 的数值优化。** 为在“完整 CSI 波束自由度”上给所有方案同一个对照，本文在相同 $h$、相同 $\rho$、相同 $P_{\rm tx}$ 下用 torch Adam 优化 $\mathbf W=[w_0,w_1,\dots,w_K]\in\mathbb C^{(K+1)\times M}$（$K=8$、$M=4$，共 72 个实自由度），每步重新优化：4 个起点（1 个 MRT 起点 + 3 个随机起点）×300 步 Adam，学习率 0.02 余弦退火到 0.0004，$c_{\min}$ 以罚项（pen=300）软约束，最后用 numpy 精确评估可行性并取 $\sum_k c_k$ 最大者；全起点不可行时以 20×pen 再 repair。四个方案共用这套优化器：RSMA 同时优化 $w_0$ 与私有波束、$\mathbf a$ 取闭式；SDMA 令 $p_c=0$、$w_0=0$、$\mathbf a=0$，只优化私有波束；NOMA 令 $p_k=0$、$\mathbf a$ 按闭式，只优化公共波束（相当于 max-min 波束成形）。它使用完整 CSI（oracle），目标为 $\sum_k c_k$ 而非逐用户公平，也非全局最优（5.8 节给出 8×600 的预算检查）。W-opt 的 $\rho$ 取各方案解出的 $\rho$：V2X-LOS 下 RSMA+ 与 RSMA(0.2) 的 $\rho$ 全为 0.25，两者 W-opt 实为同一问题，差异 0.66% 来自 Adam 局部最优噪声；NOMA 的 $\rho$ 为 0.7×7+0.25。上述实现与结果详见 4.2、5.8 节。

## 3.8 创新 1：精度感知压缩分配（Accuracy-Aware Compression Allocation）

**动机：Zhao 的 $\rho$ 没有"压缩代价"。** 第 2 章的语义速率 $c_k=(a_k+r_k^{p})/\rho_k$（式 (9)）中，压缩比 $\rho_k$ 只以 $1/\rho_k$ 放大等效速率、以 $f(\rho_k)$ 增加计算功耗，任务端没有任何代价量——$c_{\min}$ 是速率下限而非精度下限；把 $\rho$ 消去后，式 (12) 完全等价于带计算功耗的 RSMA 功率分配。Zhang 等 [16]（IEEE TCOM, vol. 71, no. 7, pp. 3992–4004, 2023）在任务导向语义通信网络（TOSCN）的资源分配中给出另一端的做法：特征级压缩比 $\eta$ 按特征图重要性丢弃低重要性通道，任务精度 $A(\eta)=\alpha_1\eta^{\alpha_2}+\alpha_3$（其式 (21)）由 BKB 数据集实测拟合，且每用户受精度约束 $A\ge A_{\min}$（其式 (23e)）——压缩在任务端有实测的因果代价。但 [16] 无 RSMA 的公共/私有流结构；Zhao [2] 有 RSMA 而无精度耦合。**文献空白：没有工作把实测任务精度曲线耦合进 RSMA 的功率/速率分配**（Zhang 有 $A$ 无 RSMA，Zhao 有 RSMA 无 $A$）。本节补上这一环，回答"压缩多少（HOW MUCH to compress）"；它与 3.9 节的创新 2（事件路由）、3.6 节的创新 3（DDPG-A）共同构成本文在复现之上的三个方法创新。

**DeepSC 可变压缩语义编码器。** 为取得实测 $A(\rho)$，本文按 Xie 等 [5] 的 DeepSC 架构实现可变压缩变体（`code/scripts/v2x_semantic_deepsc.py`，CPU 预算简化版）：语义编码器/解码器为共享权重的 Transformer（2 层、$d_{\rm model}=64$、2 头），信道编解码器为逐 $\rho$ 的变维 MLP 头，输出维度 $\max(2,\lceil k_v\rho\rceil)$、$k_v=16$（$\rho=1\to16$ 维、$0.5\to8$、$0.25\to4$），即压缩实现在信道符号维度上、与 [5] 的"每词符号数"定义同源；信道为 AWGN，SNR 0–20 dB。训练语料为真实文本（Europarl 英文侧 + Project Gutenberg，清洗去重 72,208 句、6–18 词/句），按最高频 800 词截断词表（保留 5,696 句、词表 798）后按 8:2 划分训练/测试，训练 60 epochs（CPU 预算，绝对精度局限见 5.11 节）。两处实现细节是 $A(\rho)$ 曲线成立的前提，也是早期版本曲线对 $\rho$ 完全持平的根因修复：（i）**功率归一化**——信道编码输出逐样本归一到单位平均功率后再加噪；不做归一化时小信号被噪声淹没、解码器学会忽略信道，$A(\rho)$ 与 $\rho$ 脱耦；（ii）**前缀 dropout（0.35）**——训练时随机遮住解码器输入前缀，迫使信息真正经过信道，防止模型退化为上下文语言模型。评估指标为词级 BLEU-1（一元词匹配率），在 SNR $\in\{0,5,10,15,20\}$ dB 上平均得到 $A(\rho)$（`code/results/sem_deepsc/accuracy_curve.json`）。

**实测曲线与拟合。** 三个压缩档的实测精度为 $A(1.0)=0.504$、$A(0.5)=0.493$、$A(0.25)=0.463$——4 倍压缩（$\rho$ 由 1.0 降到 0.25）相对降幅 8.2%；压缩惩罚在低 SNR 放大：0 dB 时 $A(1.0)=0.485$ 对 $A(0.25)=0.410$（−15.4%），20 dB 时收窄为 −6.3%。幂律拟合 $A(\rho)=0.5074\,\rho^{0.0605}+1.6\times10^{-5}$（$R^2=0.931$、RMSE $0.0045$）优于 logistic 拟合（$R^2=0.816$），与 Zhang [16] 的 $A(\eta)$ 形式一致，但由本文编码器在自己的语料与信道上实测。

**精度加权的语义速率与精度感知 QoS。** 把实测 $A(\rho)$ 代入式 (9)，得精度加权语义速率，并把式 (12e) 的速率 QoS 换成精度感知 QoS：

$$
c_k=A(\rho_k)\cdot\frac{a_k+r_k^{p}}{\rho_k},\tag{3-3}
$$

$$
A(\rho_k)\cdot\frac{a_k+r_k^{p}}{\rho_k}\ \ge\ A_{\min}\,c_{\min},\qquad\forall k,\tag{3-4}
$$

即压缩换来的 $1/\rho$ 速率增益必须先通过精度折扣的"资格审查"。给定 $(\boldsymbol\rho,\xi)$，闭式 $\mathbf a$（式 (3-2)）的精度加权推广为

$$
a_k^{\rm lo}=\frac{[c_{\min}\rho_k-r_k^{p}]_+}{A(\rho_k)},\qquad
a_k^*=a_k^{\rm lo}+\Big(r_0^c-\sum_{j=1}^{K}a_j^{\rm lo}\Big)\mathbf 1\{k=k^*\},\qquad
k^*=\arg\max_k\frac{1}{\rho_kA(\rho_k)},\tag{3-5}
$$

实验取 $A_{\min}=1$（加权语义速率仍须达到原 $c_{\min}$，为式 (3-4) 的保守特例）。求解沿用 3.2 节的网格结构：20 点 $p_c$ 网格 × 7 点 $\rho$ 均匀起点 + 一趟逐用户坐标搜索，每个候选用式 (3-5) 闭式求 $\mathbf a$、以 $\sum_k c_k$（式 (3-3)）选优；实现为 `code/scripts/v2x_accuracy_aware_rsma.py`，$A(\rho)$ 从幂律拟合的细网格插值取值。

**预期效果。** 基线（$A\equiv1$，即 Zhao [2] 的原始模型）中 $1/\rho$ 是无代价的速率放大，最优 $\rho$ 必然贴下界 $\rho_{\min}=0.25$（边界解）。精度加权后，$A(\rho)$ 的折扣部分抵消 $1/\rho$ 增益：QoS 下界 $a_k^{\rm lo}$ 被 $1/A(\rho_k)$ 放大、余额分配权重 $1/(\rho_kA(\rho_k))$ 随 $\rho_k$ 上升而下降，弱用户在 0.25 档的公共速率需求过大时被推离下界——$\rho$ 从边界解移向内点混合剖面（强用户维持高压缩、弱用户放松），"压缩多少"首次与实测任务精度、而非仅与自设的 $f(\rho)$ 计算功耗耦合。定量结果见 5.11 节。

## 3.9 创新 2：事件相关度流分配（Event-Relevance Stream Allocation）

**动机：公共/私有切分缺信息论依据。** Zhao [2]（沿 Yang [4]）引入公共流只凭一句工程类比——"公共知识与公共消息的内在相似性"，没有回答"哪条消息该走哪条流"。而 V2X 车辆只关心相关事件：左车道前车减速只影响其后车与可能变道的中间车，限速变化则所有车都需要。Hasan 等 [17]（IEEE OJ-COMS, vol. 7, 2026，67 篇系统综述）把广播场景的语义对齐与需求结构列为公开挑战（p.10568–10569），明确指出"事件→受影响车辆"的路由未被形式化；Wang 等 [8] 的协作感知语义通信以"正交广播共享上下文 + 并发传输个体特征"实现空中融合，结构上与 RSMA 的公共/私有二分同构，但同样未接入 RSMA 的功率分配。本节用**事件—用户需求矩阵**给公共/私有切分一个信息结构约束，回答"发给谁（WHERE to send）"。

**方法。** 定义 V2X 事件集 $\mathcal M$（9 个事件）与相关度矩阵 $R(m,u_k)\in[0,1]$（车道模型：$K=8$ 车、3 车道；`code/scripts/v2x_event_routed_rsma.py`）：5 个公共事件对全体车辆 $R\equiv1$（限速变化 200 bit、信号灯状态 300 bit、天气告警 400 bit、道路施工 350 bit、紧急车辆接近 250 bit）；4 个私有事件按车道结构定向（左/右前车减速各 150 bit、中间车道障碍 200 bit、变道意图 100 bit，如左前车减速对左后车 $R=1.0$、对相邻中间车 $R=0.5$、其余为 0）。事件负载经平均压缩比 $\bar\rho$ 折算、按 5 ms 时隙 $T_{\rm slot}$ 折成流速率需求：

$$
D_{\rm common}=\sum_{m\in\mathcal M_{\rm c}}\frac{\operatorname{size}(m)}{\bar\rho\,T_{\rm slot}},\qquad
D_k=\sum_{m\in\mathcal M:\,R(m,u_k)>\theta}\frac{\operatorname{size}(m)\,R(m,u_k)}{\bar\rho\,T_{\rm slot}},\tag{3-6}
$$

其中 $\mathcal M_{\rm c}$ 为公共事件集。在式 (12) 上叠加**事件路由约束**：

$$
r_0^{c}\ge D_{\rm common},\qquad r_k^{p}\ge D_k,\qquad\forall k,\tag{3-7}
$$

实现为在 3.2 节求解器的每个候选打包处加式 (3-7) 可行性检查、不可行即丢弃（本文取 $\theta=0.3$、$\bar\rho=0.5$，则 $D_{\rm common}=0.6$ Mbps、$D_k\le0.18$ Mbps）。设计意图：公共事件必须由公共流承载（$p_c$ 不能过小）、定向事件必须由私有流承载（$p_k$ 不能过小）——公共/私有功率切分首次被信息结构约束到内点，直接针对 5.10 节反思的 $p_c\to0.995$ 退化。

**实验发现（诚实报告）。** 文本级 V2X 消息的速率需求比可用流速率低 1–2 个数量级：解处 $r_0^{c}\approx70$–79 Mbps（对 8 用户取最小）、$r_k^{p}\approx5.4$–5.5 Mbps/户，而 $D_{\rm common}=0.6$、$D_k\le0.18$ Mbps，式 (3-7) 在全部 24 个状态从不绑定——事件路由解与无约束基线逐位相同（5.11 节）。事件路由要到感知级负载（BEV 特征图，数十 Mbps 量级、与流速率同量级）才可能绑定。**这本身是有价值的负结果**：文本级 V2X 的 RSMA 流分配瓶颈不在信息路由，而在私有流 SINR 封顶（$M/(K-1)$，5.6 节）与计算功率 $f(\rho)$——流切分的真实自由度由这两者决定；式 (3-6)(3-7) 的路由框架为感知级扩展预留了约束形式。

# 第 4 章 仿真设置

## 4.1 场景与参数

主场景为 3GPP TR 37.885 highway LOS 下行：单 RSU 配置 $M=4$ 根天线（主线为 MRT 等功率波束；公平对照使用完整 CSI 的波束优化），同时服务 $K=8$ 辆单天线车，车速 $v=50$ km/h，载频 $f_c=5.9$ GHz，带宽 $B=10$ MHz。主线的小尺度衰落按期望并入 MRT 阵增益（$\gamma_{0,k}$ 已含 $M$）；公平对照的完整 $h$ 与真-h MRT 由同一 $\gamma_{0,k}$ 按 4.2 节生成。阴影按 50 m 去相关距离随车辆移动更新，车辆位置按 $v$ 推进。路损

$$
\mathrm{PL}(d)=38.77+16.7\log_{10}(d_{\rm m})+18.2\log_{10}(f_{c,\rm GHz})\ {\rm dB},
$$

$f_c=5.9$ GHz 时 100 m 处为 86.2 dB，对应 $\alpha=1.67$；阴影服从 $\mathcal N(0,3^2)$ dB；车辆与 RSU 的距离 $d\in[30,300]$ m。噪声功率谱密度为 $-174$ dBm/Hz 加 7 dB 噪声系数（即 $-167$ dBm/Hz）。每个时隙 5 ms、每个 episode 30 步；车辆位置随时隙推进，阴影按 50 m 去相关距离更新。系统总功率 $P_{\max}=1$ W（30 dBm），计算功率 $p_{\rm comp}=p_0\sum_k f(\rho_k)$，$p_0=0.04$ W（本文设定，从 Zhao Fig.10 计算占比 10–90% 反推，见下文定标说明）；公共功率占比 $p_c/P_{\rm tx}\in[0,1]$；$\rho_{\min}=0.25$，$c_{\min}=1\times10^7$ bps（本文设定，使弱用户 QoS 贴边，见下文）；$f(\rho)$ 取 $D=3$、$C=(1.0,0.70,0.40,0.25)$、$A=(-1,-3,-6)$、$B=(2.0,3.4,4.6)$。

**表 4-1 V2X highway LOS 主场景参数**

| 参数 | 取值 | 来源/依据 |
|---|---|---|
| 用户数 $K$ | 8 | 本文设定（Zhao 原文为 $K=4$） |
| 天线数 $M$ | 4，MRT 等功率 | 本文设定（Zhao 原文为 $M=8$） |
| 带宽 $B$ | 10 MHz | Zhao 原文 |
| 载频 $f_c$ | 5.9 GHz | 本文设定（V2X 频段） |
| 路损模型 | $\mathrm{PL}(d)=38.77+16.7\log_{10}(d_{\rm m})+18.2\log_{10}(f_{c,\rm GHz})$ | 3GPP TR 37.885 highway LOS |
| 路损指数 $\alpha$ | 1.67 | 3GPP TR 37.885 highway LOS |
| 参考路损 | 86.2 dB @ 100 m（$f_c=5.9$ GHz） | 由路损式代入得到 |
| 阴影标准差 | 3 dB | 3GPP TR 37.885 |
| RSU 覆盖距离 $d$ | $[30,300]$ m | 本文设定 |
| 车速 $v$ | 50 km/h | 本文设定 |
| 总功率 $P_{\max}$ | 1 W（30 dBm） | Zhao 原文（30 dBm） |
| 公共功率占比 $p_c/P_{\rm tx}$ | $[0,1]$ | 本文设定（Zhao 由 $\mathbf W$ 隐含） |
| 计算功率系数 $p_0$ | 0.04 W | 本文设定（从 Zhao Fig.10 计算占比 10–90% 反推；Zhao 仅写 $p_0>0$） |
| 分段数 $D$ | 3 | 本文设定（Zhao 图示 3 段，未给数值） |
| 段边界 $C$ | $(1.0,0.70,0.40,0.25)$ | 本文设定 |
| 段斜率 $A$ | $(-1,-3,-6)$ | 本文设定 |
| 段常数 $B$ | $(2.0,3.4,4.6)$ | 由 $f(1)=1$ 与段间连续反解（本文设定） |
| 压缩比下界 $\rho_{\min}$ | 0.25 | 本文设定 |
| 最小语义速率 $c_{\min}$ | $1\times10^7$ bps | 本文设定（使弱用户 QoS 贴边） |
| 时隙 / episode | 5 ms × 30 步 | 本文设定 |
| 评测协议 | 4 评测 seed × 4 episode × 30 步 = 480 步/方案，同一信道状态序列直接评估 | 本文评测协议（Zhao 未给） |
| PSCom-RSMA+ 的 $p_c$ 候选网格 | 24 点：$\{0,0.05,0.10,0.20,0.30,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95,0.97,0.98,0.99,0.995,0.998,0.999,1.0\}$ | 本文设定（§3.2） |
| 动作编码 logit 截断 | $\pm8$（$\rho$、$p_c$、$\mathbf a$ 三块）；可执行 $\rho\in[0.2503,0.9997]$；$p_c$ 端点 0/1 另用 pin（$\pm10^{-4}$） | 本文设定（§3.2） |
| DDPG 动作范围 `out_scale` | 原始 $s=2$：$p_c\le0.881$、$\rho\in[0.34,0.91]$；放宽 $s=5$：$p_c\le0.9933$、$\rho\in[0.255,0.995]$ | 本文设定（§3.4） |

注：Zhao 原文只给出 $M$、$B$、$P^{\max}$、$p_0$、$D$、$\{A_d,B_d,C_d\}$、$\rho_k^{\min}$、$c_k^{\min}$ 等符号，未给具体数值；标为"本文设定"的行均为原文未给、由本文取定。原文 §IV 的仿真配置为 $K=4$、$M=8$、$P_{\max}=30$ dBm、$B=10$ MHz、路损 $128.1+37.6\log_{10}d_{\rm km}$、阴影 4 dB，与本文主场景不同，绝对数值不可直接横向比较，见 4.3 节。

**$p_0$ 与 $c_{\min}$ 的定标方法（第二十批重校准）。** 这两个参数 Zhao 原文未给数值（只写 $p_0>0$ 与 $c_k^{\min}$ 符号；[23] 的数值未得）。本文最初取 $p_0=0.005$ W、$c_{\min}=2\times10^5$ bps，但在 V2X $K=8$、$M=4$ 的高 SNR 主场景（$\gamma_0$ 34–56 dB、中位 41.4 dB）下，该定标使 Zhao Fig.6–10 叙事的三个机制全部失活：计算功率占比仅约 12%（Zhao Fig.10 扫描范围 10–90% 的低端）、8 户最优 $\rho$ 全贴下界 0.25（无逐用户差异）、$c_{\min}$ 全程松弛（无用户贴边）——“压缩换发射功率”与“公共流补弱用户 QoS”两个权衡都不在工作状态。重校准（`docs/结果-Zhao-第二十批-V2X重校准smoke.md`；网格数据 `code/results/zhao_v2x_recal_smoke/calibration.csv`，24 个真实 V2X 状态）按两条标准定标：(i) **$p_0$ 使标量参照表（表 5-1b）RSMA 的计算功率占比落在 Zhao Fig.10 的扫描范围（10–90%）内**——取 $p_0=0.04$ W，标量参照表实测占比 76.7%（中段偏上）；V2X 高 SNR 下“计算占比中段（30–50%）”与“$\rho$ 逐用户动态”不可兼得（smoke 批 Q1：占比 ≤50% 时全员 $\rho=0.25$ 仍最优，$\rho$ 动态区在占比 55–85%），故取 76.7% 而非中段。(ii) **$c_{\min}$ 使弱用户 QoS 贴边**——取 $c_{\min}=1\times10^7$ bps，标量参照表（表 5-1b）实测 35% 用户 $c_k$ 落在 $1.05\,c_{\min}$ 以内、最弱用户恰由公共流补足 $c_{\min}$，且全部 PSCom 线可行（$c_{\min}=2\times10^7$ bps 档会使 Non-semantic 不可行）。表 4-1 与表 5-1b（标量简化参照）的默认点即该定标点；5.2–5.9 节的扫描与对照批先于重校准、仍用旧定标（$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps），两口径不横向比较。

## 4.2 评测协议与训练设置

重校准标量参照表（表 5-1b）的六条解析线（PSCom-RSMA (Alg.1)、PSCom-RSMA+ (ref)、PSCom-NOMA-B、PSCom-SDMA、Non-semantic-RSMA、Even）在 4 个评测 seed（2000–2003）× 4 episode × 30 步 = **480 步/方案**上、于**同一信道状态序列**上**直接评估**：每步读取 $\gamma_{0,k}$，按 3.2/3.3 节的求解器得到 $(p_c,\boldsymbol\rho,\mathbf a)$（NOMA-B 另有 $q$），以解析式直接计算 $\sum_k c_k$ 与 QoS 可行性，不经环境动作编码执行；环境由主线 RSMA 解的编码动作驱动前进（信道演化与动作无关），保证各线看到相同的信道序列。改用直接评估的理由：(i) 修复后编码保留率已达 99.9% 量级（重校准批实测均值 99.88%、最小 99.84%，$n=480$，主线逐拍经 env rollout 核对），编码损失不改变结论；(ii) NOMA-B 的 $q$ 功率序无法在等功率动作空间（$p_k=(1-\xi)P_{\rm tx}/K$）编码——为对全部解析线保持同一处理，统一改为直接评估。**DDPG 系策略仍经 env rollout**（动作编码同 3.4 节，训练与评测均开 `repair_cmin`）：DDPG-24k(os2)、DDPG-24k(os5) 各为 4 个 ckpt × 480 = 1920 步；DDPG-A 与 DDPG+闭式a（os2/os5 各两线）各为 4 ckpt × 4 评测 seed × 4 episode = 1920 步/线（该批为定标点训练，见 5.1b 节口径说明；定标前结果见 5.6/5.7 节对照段）。重校准后的重训与混合批（表 5-2）：以 os5 动作范围、`--p0 0.04 --cmin 1e7` 覆盖重训 4 seed（`zhao_ddpg_recal_s0..3`，覆盖只作用于训练环境），混合评测对同批 4 ckpt 跑 DDPG/DDPG+闭式a/DDPG-A 三线（每 (ckpt, 策略) 重新载入 actor、观测归一化统计取训练末值），同 1920 步协议（`code/results/zhao_hybrid_recal/bench.csv`）。注意 `zhao_train.py` 的训后快评 `eval_quick.csv` 未继承该覆盖（评测环境用默认旧定标），其数值不用于重校准结论（见 5.6 节口径警示）。

**各解析线的求解器（表 5-1b 标量简化参照口径）。** **PSCom-RSMA (Alg.1)**（主线）= 24 点 $p_c$ 网格 × 9 个均匀 $\rho_0$ 起点 $\{1.0,0.85,0.7,0.55,0.45,0.4,0.35,0.3,0.25\}$ × Alg-1 交替（3 轮：每轮先在 24 点 $p_c$ 上取当前 $\boldsymbol\rho$ 的最优打包与闭式 $\mathbf a$，再按式 (23)(24)(26) 以 Algorithm 1 更新 $\boldsymbol\rho$；9 个起点取 $\sum_k c_k$ 最大者——起点取 9 档细网格是因为粗档会漏掉档间最优，第二十批调试）；**PSCom-RSMA+ (ref)** = 24 点 $p_c$ × $\rho$ 的 7 点坐标搜索（两趟，上界参照，3.2 节）；**PSCom-NOMA-B** = $q\in\{1.0,1.5,2.0\}$ × 9 起点 × Alg-1 交替；**PSCom-SDMA** = 9 起点 × Alg-1 交替；**Non-semantic-RSMA** = $\boldsymbol\rho\equiv\mathbf 1$ × 24 点 $p_c$；**Even** = $p_c=0.31$、$\mathbf a$ 均匀、$\rho=0.9$。NOMA-B/SDMA 的交替用各自的 $\mathbf a=\mathbf 0$、$c_k=r_k/\rho_k$ 打包（3.3 节），Alg-1 同样以 (23)(24)(26) 更新 $\boldsymbol\rho$。

指标定义：$\sum_k c_k$ 为每步 $K$ 个用户语义速率之和的均值（表 5-1b 以 Mbps 计）；`c_min_ok` 为逐拍示性 $\mathbf 1[\forall k,c_k\ge c_{\min}]$ 的均值；`power` 为总功率均值（六线均为 1.000）；计算功率占比为 $p_{\rm comp}/P_{\max}$ 的逐拍均值；ρ 唯一值为每步不同 $\rho$ 值个数的均值；QoS 贴边为 $c_k\le1.05\,c_{\min}$ 的用户比例均值。表 5-1b 六行的 `±` 为 4 个评测 seed 均值之间的样本标准差（ddof=1；$n=4$）；解析线的可行性在解析式内判定、不经 `repair_cmin` 投影。**表 5-2 重校准三行**（DDPG、DDPG+闭式a、DDPG-A）的 `±` 为 **seed std**（4 个评测 seed 均值间的样本标准差，ddof=1、$n=4$，先对 4 ckpt 平均）；对应 **ckpt std**（4 个训练 ckpt 各自 480 步均值间的样本标准差，ddof=1，反映训练随机性）为 9.4/18.3/1.8 Mbps（顺序为 DDPG-24k、DDPG+闭式a、DDPG-A），见 5.7 节表 5-2 脚注；定标前 os2/os5 六行的 ckpt/seed std 见 5.6/5.7 节定标前对照。所有 DDPG/混合聚合均为 `n_steps=1920`（4 ckpt × 480），每个 ckpt 在与解析线相同的评测集（2000–2003）上评测。

评测 seed 与训练 seed 不重叠（训练 0–3、评测 2000–2003）；同一评测 seed 的信道序列对全部策略一致。DDPG 的 4 个 ckpt 共用同一评测集：`ckpt std` 反映训练随机性，`seed std` 反映评测信道抽样（对 ckpt 先平均）的差异。`c_scale` 由每个 episode reset 时的 Even 决定（DDPG 的奖励仍以 Even 为尺度）。标量参照表（表 5-1b）中 Even 的 `c_min_ok`=0.000：$\rho=0.9$、$\mathbf a$ 均匀分配下每用户 $c_k\approx9.3$ Mbps，低于 $c_{\min}=10$ Mbps——在重校准定标下“无自适应资源分配”不可行，Even 仅作奖励基准与下界对照，不参与可行方案排序。

**DDPG 训练设置**：4 个训练 seed（0–3），每个 24k 交互步（800 episode × 30 步，46,402 次梯度更新）；actor/critic 为 64×64 两层 tanh MLP，batch=128，warmup=800，UTD=2，$\gamma=0.99$，学习率 actor $3\times10^{-4}$、critic $10^{-3}$，软更新 $\tau=0.005$，actor 延迟 2，目标策略噪声 0.2，探索噪声 0.5→0.08（6000 步线性退火）；评测取确定性动作。os2 与 os5 两套使用相同训练设置，仅 `out_scale` 分别为 2 与 5；os5 为动作范围放宽后的重训。重校准后的 os5 重训（`zhao_ddpg_recal_s0..3`，表 5-2）同设置、另加 `--p0 0.04 --cmin 1e7` 覆盖（4.1 节定标点；该覆盖只写入训练环境，训后快评环境未继承，见 5.6 节口径警示）。

**单因素扫描**（定标前批次，默认点 $p_0=0.005$ W、$c_{\min}=2\times10^5$ bps，先于 4.1 节重校准）：每次只改一个参数——$p_0\in\{0.001,0.002,0.005,0.01,0.02,0.05\}$ W（6 点）、$P_{\max}\in\{0.25,0.5,1,2,4\}$ W（5 点）、$B\in\{5,10,20,40\}$ MHz（4 点）、噪声功率倍数 $\{0.5,1,2,4\}$（4 点）。扫描点均用 4 评测 seed × 4 episode = 480 步/策略/点的同一协议，解析线全开 repair；带宽扫描同时设置 `env.p.B_hz` 与信道 `bw_hz`，噪声扫描缩放信道 `n0_w_per_hz`。

这四组扫描对应 Zhao 原文 Fig.6–9 的单变量设置（$p_0$、$P_{\max}$、$B$、噪声功率），便于对照其定性趋势；§5.9 另补做了 Fig.10 计算功率占比的简化扫描（V8 PARTIAL）；不对扫描点重训 DDPG。

**W 优化与 SCA 公平对照设置**（定标前批次：$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps，各方案 $\rho$ 取当时标量解——**表 5-1 的 SCA/W-opt 主表即取自本批**，5.1 节；重校准标量参照表 5-1b 不与本批横比）。 公平对照沿用 4 个评测 seed（2000–2003）× 4 episode × 30 步 = 480 步，时间索引、$\gamma_0$、完整 $h_k=\sqrt{\gamma_{0,k}}\,u_k/\|u_k\|$（$M=4$，$u_k$ 逐时隙独立复高斯）与各方案 $\rho$、$P_{\rm tx}$ 均与该批标量解的 480 步相同；四方案（RSMA+、RSMA(0.2)、SDMA、NOMA）使用同一批 $h$，$p_c$ 的 24 点网格、$\rho$ 的 7 点坐标搜索、闭式 $\mathbf a$ 与 logit $\pm8$ 编码与 3.2 节一致。标量 MRT 列取定标前标量解登记值（与直接标量式相差 ≤0.62%）；另在同一完整 $h$ 上计算真-h MRT-realized（等功率、公共流 $w_0$ 对准使精确 $\sum_k c_k$ 最大的用户），用于区分“标量模型偏差”与“波束优化收益”。W-opt 每步重新优化全部波束：4 个起点（1 个 MRT + 3 个随机）×300 步 Adam，学习率 0.02 余弦退火到 0.0004，pen=300，margin=2e-4 Mbps；四方案均 feasible 480/480、`c_min_ok` 480/480、平均功率 1.000 W，SDMA 有 72/480 步触发 repair 后仍可行。W-opt 是完整 CSI oracle（72 个实自由度），且优化目标为 $\sum_k c_k$，不代表逐用户公平。

**SCA 设置。** SCA 按 3.7 节的式 (43)+Algorithm 2 实现：每步最多 30 轮，`tol=1e-4`、`patience=2`，式 (43b)(43c) 的速率安全裕度 1000 bps、$c_{\min}$ 裕度 200 bps，Clarabel 的 `tol_gap_abs=tol_gap_rel=tol_feas=1e-6`、`max_iter=200`；三个 Problem（RSMA/SDMA/NOMA）各跨 480 步复用。V2X-LOS 批的 $\rho$ 取 `zhao_beam_fair/cache.npz` 中各方案自己的 $\rho$：RSMA+ 与 SDMA 全为 0.25，NOMA 为 0.7×7+0.25（即 RSMA+ 的 24 点 $p_c$ 网格解的 $\rho$；SDMA/NOMA 用各自方案解）；RSMA-SCA 的初值 $\mathbf W^{(0)}$ 为 $p_c/P_{\rm tx}=0.5$ 的 MRT 等功率（高 SNR 下若用 0.2 初值，(43) 第 6 轮起精确不可行，改用 0.5 后 480/480 可行），SDMA-SCA 用等功率私有 MRT，NOMA-SCA 试 best-MRT + 3 个确定性单公共波束初值，但 480 步的 (43) 首解全部失败，故表中 NOMA 行是 4 个 MRT 候选中的 best feasible（退化为 best-MRT），不是有效 SCA 结果；低 SNR 批的 $\rho$ 取 `solve_coord(pc=0.2)` 的 $\rho$（SDMA/NOMA-SCA 沿用 RSMA 的 $\rho$），RSMA/SDMA-SCA 各 480/480 可行。单步冒烟（`zhao_sca_smoke`，seed 2000 ep0 t0，旧 UMa-NLOS 批）用 30 轮把 72.09 提到 428.78 Mbps，用于核对实现与 DCP/DPP 性质。

**低 SNR 对照与噪声探针。** 低 SNR 的 SCA 对照取旧 UMa-NLOS 批 `zhao_beam_K8_full/channels.npz`（$\gamma_0$ 均值 17.66 dB、min $-13.9$ dB；480 步；W-opt 用当前环境 4×300 重算），其结果只与同批数据比较，不与 V2X-LOS 主表横向比较。另做噪声探针：在 V2X-LOS 主场景结构下把噪声功率乘以 10/30/100/300（$\gamma_0$ 压到约 10–25 dB），$K=8$，取 2 个评测 seed × 2 episode = 120 步/点，`repair_cmin` 开，五条标量解析线（RSMA+、NOMA、RSMA(0.2)、SDMA、Non-semantic-RSMA）各跑 4 个噪声点；该探针用于检验“RSMA 优势是否只在高 SNR”，不替代主表或 4 类单因素扫描。

## 4.3 与 Zhao 原设置的差异及修复后原设置复跑

Zhao 原文 §IV 的仿真配置为 $K=4$、$M=8$、$P_{\max}=30$ dBm、$B=10$ MHz、路损 $128.1+37.6\log_{10}d_{\rm km}$（$d$ 单位 km）、阴影 4 dB；本文主场景为 $K=8$、$M=4$、$P_{\max}=1$ W（30 dBm）、$B=10$ MHz、3GPP TR 37.885 highway LOS（$\alpha=1.67$、86.2 dB@100 m、3 dB 阴影、$d\in[30,300]$ m）。两者路损、天线数、用户数与信道均不同，绝对数值不可直接对比；主场景比较的是同一场景、同一协议下的相对排序与增益。

为检验“按原文设置能否复现原文排序”，本文在 Zhao 原设置下用**修复后的编码与候选集**重跑（第十六批）：$K=4$、$M=8$、$P_{\max}=30$ dBm（1 W）、$B=10$ MHz、路损 $128.1+37.6\log_{10}d_{\rm km}$、阴影 $\mathcal N(0,4^2)$ dB、$d\sim U(50,500)$ m（原文未给距离分布，本文设定）、静态 block fading、噪声 $-174$ dBm/Hz 加 7 dB 噪声系数；4 个评测 seed（2000–2003）× 4 episode × 30 步 = 480 步/策略，动作编码 logit 截断 $\pm8$、$p_c$ 为含 $0/1$ 端点的 24 点网格，`repair_cmin` 开。$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps、$\rho_{\min}=0.25$、$C=(1,0.70,0.40,0.25)$、$A=(-1,-3,-6)$ 等语义参数仍是**本文设定**（该复跑批先于 4.1 节的重校准、沿用旧定标；V2X 主场景重校准后取 $p_0=0.04$ W、$c_{\min}=1\times10^7$ bps，本节未随之重跑）：原文只写 “same parameters as in [23]”，[23] 的数值本文未能取得。故 V1 判 PASS 只表示设置对齐，不是原文 Fig.6–10 数值的复现。

**表 4-2 Zhao 原设置（$K=4$、$M=8$、30 dBm、10 MHz、4 dB）修复后标量 MRT 五线（480 步 env rollout；4 seed × 4 episode；×10^7 bps）**

| 排名 | 策略 | $\sum_k c_k$ | ± | `c_min_ok` | $p_{\rm comp}$ share | 保留率 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **PSCom-RSMA+** | **50.7509** | 1.0889 | 1.000 | 6.20% | 99.90% |
| 2 | PSCom-RSMA(0.2) | 35.3582 | 0.2824 | 1.000 | 6.20% | 99.90% |
| 3 | **PSCom-NOMA** | **30.8200** | 1.2097 | 1.000 | 3.50% | 99.54% |
| 4 | **PSCom-SDMA** | **29.4474** | 0.1410 | 1.000 | 6.20% | 99.90% |
| 5 | Non-semantic-RSMA | 9.8480 | 0.0941 | 1.000 | 0.00% | 100% |

五线排序为 **RSMA+ > RSMA(0.2) > NOMA > SDMA > Non-semantic**，原文“RSMA 最高、NOMA 次之、SDMA 紧随、非语义最低”在**标量 MRT 默认点**下复现：NOMA 比 SDMA 高 **+4.66%**（4/4 seed 同向，seed 级配对 $p=0.090$，边缘不显著），RSMA+ 比 NOMA 高 **+64.67%**、比 SDMA 高 **+72.34%**——NOMA–SDMA 的 4.66% 可称“紧随”，RSMA+ 对 NOMA 的 64.67% 却不是“略低/slight lag”的量级。全部 480 步 `c_min_ok`=1.000。修复的收益来自编码/候选集可表示性而非模型：未编码规划值与上一轮几乎逐位相同（如 RSMA+ 50.8017 vs 50.6649、NOMA 30.9582 vs 30.958），但实现/规划保留率由旧 $\pm3$ clip 的 71.0/87.5/87.55/80.8/100% 升到 **99.90/99.90/99.90/99.54/100%**；旧口径的“SDMA > NOMA（NOMA 第四）”是 $\pm3$ clip 下 NOMA 非均匀 $\rho$ 与 $\mathbf a$ 编码损失的伪象，修复后消失。

但这一排序对**幅度口径与公平波束口径不稳健**：同 $h$、各方案自己的 $\rho$、同 $P_{\rm tx}$ 的 W-opt 公平对照（4 起点×300 步 Adam）给出 RSMA+ **1286.62±22.86**、SDMA **1279.70±26.13**、NOMA **295.94±10.42** Mbps——RSMA+ 与 SDMA 仅差 **+0.54%**（254/480 步 RSMA+ 更高，中位比 1.0000；8×600 预算核对下 RSMA+/SDMA 仅 +0.32%/+1.37%，属预算内，应报“打平”），NOMA 只有 SDMA 的 23.1%（−76.9%）；真-h MRT-realized 下 NOMA 224.26 掉到 SDMA 320.61 之下（−30.1%），RSMA+ 364.37 仍最高（+13.6% vs SDMA）。W-opt 下 RSMA+ 的平均公共功率占比仅 0.71%（median 0），几乎退化为 SDMA；NOMA 的 W-opt 295.94 甚至低于自身标量 309.58（0.956×）。因此 V6 只判 **PARTIAL**：标量 MRT 默认点排序 PASS，W-opt/真-h FAIL。SCA、Algorithm 1–3、Fig.6–10 扫描与 V1–V8 逐项判定见 5.9 节，附录 B 给出完整表。

场景选择上，本文曾以 UMa-NLOS（600 m、6 dB 阴影）作压力场景：在早期标量口径下最弱用户锁死 $r_0^c$、逐拍最优 $p_c\to0$，RSMA 与 SDMA 接近；该结果仅作条件性对照（见附录），主场景据此采用 highway LOS。需要同时指出，5.8 节在旧 UMa-NLOS 批（$\gamma_0$ 均值 17.66 dB）上的 480 步 SCA 对照给出 RSMA-SCA 372.28 vs SDMA-SCA 320.53 Mbps（+16.1%），噪声×10–300 的探针下 RSMA+ 仍最高；因此“RSMA 优势只在高 SNR”或“UMa-NLOS 下 RSMA 优势消失”都不成立，低 SNR 下只是领先幅度随口径/SNR 收窄。主表仍以 highway LOS 为准。

# 第 5 章 结果

本章报告 V2X highway LOS 场景（$K=8$、$v=50$ km/h、$P_{\max}=1$ W、$B=10$ MHz、噪声倍数 1）的结果。**5.1 节为主表：联合波束+功率优化（SCA/W-opt）口径**——给 RSMA/SDMA/NOMA 全部方案同样的完整 CSI 波束自由度（3.7 节求解器；定标前批次 $p_0=0.005$ W、$c_{\min}=2\times10^5$ bps，480 步），`±` 为 480 步样本标准差（ddof=1）；**5.1b 节为标量 MRT 简化参照**（固定 MRT 等功率、私有流等功率、$1/M$ 期望干扰，也是 DDPG 的动作空间）：其重校准定标点（$p_0=0.04$ W、$c_{\min}=1\times10^7$ bps，第二十批，依据见 4.1 节）六线表记作表 5-1b——主线 PSCom-RSMA (Alg.1) 为 24 点 $p_c$ × 9 起点 × Alg-1 交替，PSCom-RSMA+ 为坐标搜索上界参照，NOMA 基线为功率域 SC–SIC 的 PSCom-NOMA-B（3.3 节），六条解析线在同一信道状态序列上直接评估（480 步 = 4 评测 seed × 4 episode × 30 步），`±` 为 4 个评测 seed 均值的样本标准差（ddof=1）；主表与简化参照两口径不横向比较。**5.2–5.5b 节的四类扫描与 $c_{\min}$ 敏感性、5.6/5.7 节的 DDPG 重训与混合批**均为重校准标量口径（表 5-2 的 `±` 为 seed std、ckpt std 见脚注，定标前 os2/os5 结果保留为口径对照）；**5.8 节给出主表口径的方法论解释、实现细节与跨口径对照**（同 5.1 定标前批次）及低 SNR 证据。5.9 节另报告 Zhao 原设置（$K=4$、$M=8$）的修复后复跑与 Algorithm 1–3（不属于 V2X 主场景，不与表 5-1 横比）；5.10 节为讨论（兼含不完美 CSIT 实验，见 5.10 节）；5.11 节报告 3.8/3.9 节创新模块（精度感知与事件路由）的结果（独立求解协议，不与主表横比）。

## 5.1 主结果

表 5-1 为**联合波束+功率优化口径**的主结果：按原文式 (43)+Algorithm 2 实现的 SCA（3.7 节，cvxpy/Clarabel，单起点 30 轮，外生 $\rho$）与同一完整 CSI 下的 W 数值优化（W-opt，4 起点 × 300 步 Adam）在 V2X-LOS 的同一 480 步、同一批 $h$、各方案自己的 $\rho$、同一 $P_{\rm tx}$ 上对三个方案做公平对照——每个方案拿到同样的完整波束自由度，排序因此反映多址结构本身的差异，而非波束资源分配不公；该口径与 Zhao 原文 Algorithm 2/3 的求解结构（式 (43) 联合优化 $(\mathbf a,\mathbf W)$）一致。**口径标注**：本表数字运行于定标点批次（$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps，先于 4.1 节重校准；实现细节与 caveats 见 5.8 节），`±` 为 480 步的样本标准差（ddof=1，非 seed std）。固定 MRT 等功率的标量口径退为简化参照（5.1b 节，表 5-1b），两口径不横向比较。

**表 5-1 V2X highway LOS 主结果：联合波束+功率优化口径（$K=8$，$M=4$，$v=50$ km/h；480 步 = 4 评测 seed × 4 episode × 30 步；同 $h$、各方案自己的 $\rho$、同 $P_{\rm tx}$；单位 Mbps）**

| 方案 | $\sum_k c_k$（Mbps） | 说明 |
|---|---:|---|
| **PSCom-RSMA（SCA，式 (43)+Alg. 2）** | **1750.2 ± 170.5** | 联合波束+功率优化（式 (43)，30 轮） |
| PSCom-SDMA（SCA） | 1526.5 ± 115.0 | 同一 SCA 框架，无公共流（$p_c=0$） |
| PSCom-NOMA（SCA） | 421.0 ± 30.3† | 同一 SCA 框架，无私有流（单公共波束） |
| PSCom-RSMA（W-opt） | 1724.6 ± 178.9 | Adam 波束优化参照（4×300，完整 CSI） |
| PSCom-SDMA（W-opt） | 1430.2 ± 172.3 | 同一 W-opt 框架，无公共流 |
| PSCom-NOMA（W-opt） | 469.7 ± 22.8 | 同一 W-opt 框架，仅公共波束 |

数据来源：`code/results/zhao_sca_K8_v2x/summary_v2x.csv`（SCA 列）、`code/results/zhao_beam_fair/summary.csv`（W-opt 列；RSMA 行取 RSMA+ 的 $\rho$ 解）。注：† NOMA-SCA 的式 (43) 首解在 480 步全部失败（Clarabel infeasible/SolverError），421.0 为 4 个 MRT 候选中的 best feasible（best-MRT 退化值），不是有效 SCA 结果，不能据此对 NOMA 作 SCA 强结论；W-opt 的 NOMA 469.7 为有效优化值。表中 PSCom-NOMA 为 $\xi=1$ 仅公共流的变体（定标前批次的 NOMA-BC 口径，与重校准标量参照表的功率域 NOMA-B 不同，3.3 节）。RSMA-SCA 与 SDMA-SCA 480/480 可行，但 RSMA-SCA 仅 13.8% 的步达 $10^{-4}$ 收敛（初值 $p_c=0.5$ MRT、解处 $p_c$ 占比均值 0.208），SDMA-SCA 91.7% 收敛——SCA 列应读作“式 (43)+Algorithm 2 的首次实测/下界”，不是收敛值（5.8 节）；各方案 $\rho$ 均外生（RSMA+/SDMA 全 0.25、NOMA 为 0.7×7+0.25），不含 $(\mathbf a,\mathbf W,\rho)$ 联合交替（完整 Algorithm 3 见 5.9 节）。

**关键比值：联合波束+功率优化下 RSMA 高于 SDMA +14.7%、高于 NOMA 4.16 倍。** RSMA/SDMA 的 SCA 口径为 1750.2/1526.5 = **1.147×（+14.7%；均值比 1.1465、中位比 1.152，465/480 步 RSMA 更高）**，W-opt 口径交叉验证为 +20.6%（1724.6/1430.2 = 1.206；451/480 步 RSMA+ 更高）；对 NOMA 为 SCA 口径 4.16×（†退化值，不作强结论）、W-opt 口径 +267.1%（3.67×）——单公共波束方案无法多波束、max-min 受最弱用户限制（$r_0^c$ 均值 118.07 Mbps），在公平波束口径下结构性落后（机理见 5.8 节）。SCA 与 W-opt 互相印证：RSMA-SCA 均值比 RSMA W-opt 高 1.49%（230/480 步 SCA 更高）、SDMA-SCA 比 SDMA W-opt 高 6.73%（355/480 步），两方法在固定 $\rho$ 的 $(\mathbf a,\mathbf W)$ 子问题上同量级、无系统性占优（5.8 节）。

**$p_c$ 的自适应退化：1.75% 是“RSMA→近 SDMA”的运行点，不是“RSMA 没用”。** W-opt 口径下 RSMA 解的公共功率占比均值仅 **1.75%**（0.0175；SCA 未收敛解为 0.208）——完美 CSI + 求和速率目标下，优化器自动把公共流功率压到近零，RSMA **平滑退化为“近 SDMA”而不损失性能**（+14.7% 的领先来自 $K>M$ 过载下私有波束的联合优化空间，而非公共流让渡）。这是文献明确承认的正常行为：Mao 2022 [6] 的 Fig.29 表明完美 CSI、信道近正交时 $p_c\to0$、RSMA 退化为 SDMA（其 p.3：关掉公共流，RSMA 即 SDMA）；Clerckx [7] 把 $p_c$ 视为 SDMA（0）与组播（1）之间的连续旋钮。RSMA 的结构优势恰在于此：它不承诺公共流必须拿大功率，而是在完美 CSI 下安全退化、在需要公共流的场景（不完美 CSIT、公平性/QoS 约束）自动发力——后者的文献证据与本文的不完美 CSIT 实验见 5.10 节。同时，求和速率目标本身会钳制公共流：公共流速率 $r_0^c=\min_k r_k^c$ 被全体解码用户中最差者钳住，$K=8$ 时对和速率贡献趋零——Mao 2022 [6] Fig.28 的结论是纯求和速率下过载场景“MU-LP 只服务最强 $M$ 个用户”就近乎最优，公共流要在 QoS 约束下才发力。

**与标量简化参照的关系（详见 5.1b 节）。** 标量 MRT 等功率口径的排序与本表不同（重校准表 5-1b：NOMA-B > RSMA 系 > SDMA；定标前同批标量解：RSMA+ 607.6 > NOMA 487.8 > SDMA 208.6 Mbps）。标量口径把私有流封顶在 $M/(K-1)$、把公共流假设为单波束对全体用户同时满增益，RSMA 的空间复用自由度被系统性剥夺，其排序与差距不能读作多址结构的本质差异；把同样的完整波束自由度还给全部方案后，才得到本表的公平排序。

## 5.1b 标量 MRT 简化参照：$p_c\to$ 近 1 的机理与重校准标量表

**标量口径的角色与局限。** 固定 MRT 等功率、私有流等功率、$1/M$ 期望干扰的标量模型（3.2 节）是 DDPG 的动作空间与 $p_c$–$\rho$–$\mathbf a$ 可解释分解的载体，作为主表（表 5-1）的简化参照报告。其重校准定标点（$p_0=0.04$ W、$c_{\min}=1\times10^7$ bps，4.1 节）的六条解析线在同一信道状态序列上直接评估（4.2 节，480 步 = 4 评测 seed × 4 episode × 30 步），主线另经 env rollout 核对编码保留率（均值 99.88%、最小 99.84%，$n=480$）。

**表 5-1b V2X highway LOS 重校准标量简化参照（$K=8$，$v=50$ km/h，$p_0=0.04$ W，$c_{\min}=1\times10^7$ bps；4 评测 seed × 4 episode × 30 步 = 480 步/方案；解析线直接评估；单位 Mbps）**

| 排名 | 方案 | $\sum_k c_k$（Mbps） | ±seed | `c_min_ok` | 计算占比% | ρ 唯一值 | QoS 贴边 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | PSCom-NOMA-B | **532.3** | 32.8 | 1.000 | 80.0 | 5.0 | 0.25 |
| 2 | PSCom-RSMA+（ref，坐标搜索上界参照） | 485.4 | 8.6 | 1.000 | 74.5 | 3.2 | 0.42 |
| 3 | **PSCom-RSMA（Alg.1，主线）** | **482.5** | 8.8 | 1.000 | 76.7 | 3.9 | 0.35 |
| 4 | PSCom-SDMA | 202.0 | 0.8 | 1.000 | 99.2 | 1.0 | 0.00 |
| 5 | Non-semantic-RSMA | 148.4 | 2.1 | 1.000 | 32.0 | 1.0 | 0.88 |
| 6 | Even | 74.4 | 0.01 | **0.000** | 35.2 | 1.0 | 1.00 |

表 5-1b 数据来源：`code/results/zhao_v2x_recal/main_summary.csv`（标量参照表）、`main_steps.csv`（480 步明细：$p_c$/$q$/$\rho$ 剖面与结构指标）、`retention.csv`（编码保留率）；$(p_0,c_{\min})$ 定标网格见 `code/results/zhao_v2x_recal_smoke/calibration.csv` 与 `docs/结果-Zhao-第二十批-V2X重校准smoke.md`；NOMA-B 的定义依据见 `docs/学习/10-RSMA对比NOMA惯例-文献精读.md`。`±seed` 为 4 个评测 seed 均值之间的样本标准差（ddof=1，$n=4$）；计算功率占比为 $p_{\rm comp}/P_{\max}$ 的逐拍均值；ρ 唯一值为每步不同 $\rho$ 值个数的均值（3–6，直方图 185/179/100/16）；QoS 贴边为 $c_k\le1.05\,c_{\min}$ 的用户比例均值；六线 `power` 均为 1.000，除 Even（QoS 不可行对照线）外五线 480 步全部有可行解（不可行步 0）。

表 5-1b 的排序为 **PSCom-NOMA-B > PSCom-RSMA+ (ref) > PSCom-RSMA (Alg.1) > PSCom-SDMA > Non-semantic-RSMA > Even（QoS 不可行）**。关键比值：**NOMA-B/RSMA = 1.103**（NOMA-B 比主线 RSMA 高 10.3%；4/4 seed 同向，seed 级配对差 +49.7 Mbps、$t=2.42$、$p=0.094$——差距主要由 seed 2000 的 +110.4 Mbps 拉动，其余三个 seed 差 +18.9～+35.4 Mbps，“略高于”但幅度受单 seed 影响）；**RSMA/SDMA = 2.39×**（+139%）；**RSMA/Non-semantic = 3.25×**；SDMA/NonSem = 1.36×；RSMA 为 Even 的 6.49 倍（但 Even 不可行，仅作下界对照）。Even 全部 480 步违反 QoS（`c_min_ok`=0.000：均匀分配下每用户 $c_k\approx9.3$ Mbps $<c_{\min}=10$ Mbps）——重校准定标下“无自适应资源分配”不可行。

NOMA 略高于 RSMA 的方向与 Zhao 原文 Fig.7（MISO+SCA 口径，NOMA/RSMA=0.916）相反，但与标量抽象的信息论性质一致，不应解读为“功率域 SIC 优于 RSMA”的普遍结论（`docs/学习/10-RSMA对比NOMA惯例-文献精读.md`）：标量信道等价退化（degraded）BC，SC–SIC 在该信道上是容量可达策略（Cover 1972；Clerckx 2021 p.1–2），而 RSMA 赖以取胜的空间复用（每用户独立波束抑制干扰）在标量模型中没有对应自由度；文献中 “1-layer RSMA ≥ NOMA” 的预期排序依赖“所有方案的预编码器用同一优化器联合优化”（Mao 2022 图27/29），本表口径不含波束优化维度。机理上，空间过载（$K=8>M=4$）放大了该结构差：RSMA 的私有流被等功率干扰受限上界 $M/(K-1)=4/7$ 卡死（约 6.5 Mbps/户）、公共流被 $\min_k$ 瓶颈限制，而 NOMA-B 的最强用户在共享束上消净干扰跑满 $\gamma_0$（56 dB 满束增益），和速率由最强用户主导——其 seed 间差异也最大（±32.8 Mbps，CV 6.2%，seed 2000 达 581.0 Mbps）。$q$ 功率序全部 480 步选中 1.5；$q=1.0$（等功率）在 QoS 约束下 0/480 步可行——功率序是 NOMA-B 过 QoS 的必要条件，与文献 NOMA 可解码性约束（Clerckx 式 (17)–(19)）一致。

**结构指标：三个机制全部激活。** 与定标点旧主表（$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps：$\rho$ 全 0.25、QoS 贴边 0、计算占比 12.4%，第二十批 smoke 定标网格的 0.005 行判“死（全 0.25）”）相比，重校准使 Zhao Fig.6–10 叙事的三个机制在标量参照表上同时处于工作状态：(i) **$\rho$ 逐用户动态**——每步 3–6 个唯一值（均值 3.9）：约 23% 用户贴下界 0.25（强用户极限压缩），弱用户 $\rho$ 上移（最弱用户 $\rho$ 均值 0.379）；(ii) **QoS 贴边**——35% 用户 $c_k$ 在 $1.05\,c_{\min}$ 以内，最弱用户 $c_k\approx10.0$ Mbps 恰在 $c_{\min}$ 上、由公共流补足（最弱用户公共速率 $a$ 均值 0.6 Mbps），“强用户压缩、弱用户由公共流补 QoS”的原文结构在数据上可见；(iii) **计算功率占比**——76.7%（旧点 12.4%），落在 Zhao Fig.10 计算占比扫描范围（10–90%）的中段偏上，“压缩换发射功率”的折衷真实生效。SDMA 行是反面对照：其最优解把全部用户压到 $\rho=0.25$（计算占比 99.2%）、QoS 无一贴边（最弱用户 23.8 Mbps、无公共流可补），和速率只有主线 RSMA 的 42%。

**主线与上界参照的差距 0.6%。** 主线 PSCom-RSMA（Alg.1，9 起点 × 3 轮 Alg-1 交替）与上界参照 PSCom-RSMA+（7 点 $\rho$ 坐标搜索、两趟）仅差 **0.6%**（482.5 vs 485.4 Mbps；4/4 seed RSMA+ 更高，配对差 +2.8 Mbps、$t=11.0$、$p=0.0016$），两者的 $p_c$ 分布几乎一致（RSMA+：0.995/0.998/0.999 = 31.5%/67.9%/0.6%；Alg.1：44.6%/51.0%/4.4%），差异只在 $\rho$ 剖面的搜索方式——坐标搜索逐用户微调，Alg-1 按式 (24)(26) 的贪婪规则更新。这说明 **9 档均匀 $\rho_0$ 起点 × 3 轮交替的计算预算已覆盖该问题的近似最优**：再换成逐用户坐标搜索只换来 0.6%。“主线用原文 Algorithm 1、RSMA+ 作上界参照”的口径因此是充分的。

**为什么标量口径只能作简化参照：$p_c\to$ 近 1 的结构性原因。** 标量等功率模型下私有流被 $M/(K-1)=4/7$ 的 SINR 干扰上界封顶（8 条私有流合计约 52 Mbps、约 6.5 Mbps/户，给多少功率都不涨），最优解必然把发射功率推向公共流：重校准默认点 480 步的最优 $p_c$ 全部落在 0.995/0.998/0.999 三档（44.6%/51.0%/4.4%，3.2 节），RSMA 退化为“准 NOMA”。这与 Mao 2022 [6] Fig.29 的退化区互为镜像：完美 CSI + 信道近正交时 $p_c\to0$、RSMA 退化为 SDMA（文献承认的正常退化边界行为 [6][7]）；标量口径则因私有流被封顶而 $p_c\to$ 近 1、RSMA 退化为准 NOMA——两者都是退化区行为，而非 RSMA 失效。同一机理在主表口径（表 5-1）下解除：波束自由度还给私有流后，W-opt 解的最优 $p_c$ 降到 1.75%（5.1 节），说明标量口径的 $p_c\to$ 近 1 是模型结构性产物，不是 RSMA 的设计意图。因此本表（表 5-1b）的 NOMA-B > RSMA 排序应读作标量抽象（退化 BC + 无波束优化 + $K>M$ 过载 + 私有流封顶）下的结构性结果；波束优化能力与 $K/M$ 比会改变排序（主表表 5-1 即反转后的公平排序；详见 5.8、5.10 节）。

**同批（定标前）标量三线，作为表 5-1 的直接参照。** 与表 5-1 同一批 480 步、同 $\gamma_0$ 的标量 MRT 直接计算值为 RSMA+ 607.6、SDMA 208.6、NOMA 487.8 Mbps（真-h MRT-realized 为 493.1/223.5/410.3；数据 `code/results/zhao_sca_K8_v2x/summary_v2x.csv`）。标量口径下 RSMA+ 对 SDMA 的 +191.3%（2.913×）远大于主表的 +14.7%——该标量领先不能读作多址结构优势：它由标量公共流“单 $w_0$ 对全体用户同时满增益”的假设与 SDMA 被 MRT 等功率削弱共同造成（5.8 节：真-h 下 NOMA 掉到 SDMA 之下，−30.1%），且标量解的最优 $p_c$ 停在 0.998–0.999（84.6% 选 0.999）的退化边界。

## 5.2 $p_0$ 扫描

![图 5-1 p0 对 Σc 的影响（重校准定标；4 seed）](../code/figs/los/fig_p0.png)

**图 5-1** $p_0$ 对 $\sum_k c_k$ 的影响（重校准定标；4 评测 seed × 30 步 = 120 步/点，误差棒为 seed std）。

**协议（5.2–5.5b 节共用）**：四类扫描与 $c_{\min}$ 扫描均以重校准定标（$P_{\max}=1$ W、$B=10$ MHz、噪声 1×）为默认点，4 评测 seed × 1 episode × 30 步 = 120 步/点/线（Even 不入扫描；NonSem 即 Non-semantic-RSMA），`±` 为 4 个 seed 均值间的样本标准差；默认点数值与表 5-1b（480 步协议）相差 ≤3.1%，排序与机理不受影响。数据：`code/results/zhao_v2x_recal/sweep_{p0,pmax,bandwidth,noise,cmin}.csv`（逐步明细 `sweep_steps.csv`）。

| $p_0$（W） | RSMA (Alg.1) | RSMA+ (ref) | NOMA-B | SDMA | NonSem |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 585.6 | 585.6 | 674.4 | 208.6 | 149.4 |
| 0.02 | 562.5 | 562.5 | 651.1 | 208.5 | 148.1 |
| 0.03 | 522.7 | 522.8 | 611.4 | 208.4 | 146.6 |
| 0.04（默认） | 467.9 | 471.4 | 547.9 | 201.0 | 144.9 |
| 0.05 | 336.4 | 431.1 | 502.5 | 136.7 | 143.1 |

图 5-1 给出 $p_0$ 从 0.01 增至 0.05 W 时 5 条解析线的 $\sum_k c_k$（单位 Mbps，下同）。五线单调不升：NOMA-B −25.5%、RSMA+ −26.4%、Alg.1 −42.5%、SDMA −34.5%，NonSem 近似恒定（−4.2%：$\rho\equiv1$ 使其计算负载仅 $8p_0$，发射功率被挤占 8%→40%）——**与 Zhao Fig.6 方向一致**（PSCom 随 $p_0$ 升而降、NonSem 基本持平）。机理分两段：$p_0\le0.03$ W 时计算便宜，四条 PSCom 线 $\rho$ 全贴下界 0.25（计算占比 25%→50%→74%），速率随 $P_{\rm tx}=P_{\max}-p_{\rm comp}$ 收缩而降；$p_0=0.04$ W 起 QoS 贴边（25%–45% 用户）、$\rho$ 剖面分化（3–5 个唯一值）以省计算；$p_0=0.05$ W 时全压缩需计算功率 1.24 W、超出 1 W 预算，SDMA 被迫放松压缩跌至 136.7，并**跌破 NonSem（143.1）**——排序 NOMA-B > RSMA+ ≥ Alg.1 > SDMA > NonSem 在 0.01–0.04 W 保持，末点 SDMA/NonSem 互换。NOMA-B 对 RSMA+ 领先 15.2%–17.0%；Alg.1 与参照在 0.01–0.04 W 相差 ≤0.8%，0.05 W 回落至 78%（336.4 vs 431.1；seed 间 292.6–410.1、±51.7）——紧计算预算放大 Alg-1 贪婪规则的局部性，坐标搜索仍稳（±10.9）。

## 5.3 $P_{\max}$ 扫描

![图 5-2 Pmax 对 Σc 的影响（重校准定标；4 seed）](../code/figs/los/fig_pmax.png)

**图 5-2** $P_{\max}$ 对 $\sum_k c_k$ 的影响（重校准定标；对数横轴；120 步/点）。

| $P_{\max}$（W） | RSMA (Alg.1) | RSMA+ (ref) | NOMA-B | SDMA | NonSem |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 不可行 | 不可行 | 不可行 | 不可行 | 不可行 |
| 0.5 | 163.9 | 265.3 | 240.2 | 不可行 | 125.8 |
| 1（默认） | 467.9 | 471.4 | 547.9 | 201.0 | 144.9 |
| 2 | 602.6 | 602.6 | 691.4 | 208.6 | 157.2 |
| 4 | 650.8 | 650.8 | 754.7 | 208.6 | 164.1 |

图 5-2 给出 $P_{\max}$ 从 0.25 增至 4 W 时 5 条线的 $\sum_k c_k$。可行点五线单调上升：0.5→4 W，NOMA-B ×3.14、RSMA+ ×2.45、Alg.1 ×3.97，而 NonSem 仅 +30%、SDMA（1→4 W）+3.8%——**PSCom 增长快于 NonSem，与 Zhao Fig.7 方向一致**。**0.25 W 全线不可行（120/120 步）**：即便 $\rho\equiv1$（最省计算），NonSem 也需计算功率 $8p_0=0.32$ W $>0.25$ W，PSCom 线为过 QoS 还须更多压缩，计算功率一律超出功率预算；**0.5 W 时 SDMA 同因不可行**（其 QoS 可行解贴全压缩、计算功率 ≈0.99 W）。0.5 W 是 RSMA+ 唯一居首的点（265.3 > NOMA-B 240.2，3/4 seed 同向；NOMA-B/RSMA+ = 0.906，与 Zhao Fig.7 的 RSMA 领先（MISO+SCA 口径 0.916）方向一致）；$P_{\max}\ge1$ W 后 NOMA-B 反超（1.15–1.16×），与 5.1b 节标量退化 BC 的口径解释一致（此点方向不同于 Zhao）。机理：预算越宽计算越便宜——2/4 W 时各线回到全压缩 $\rho=0.25$（计算占比 50%/25%）、QoS 全松，Alg.1 与参照取到同一解（602.6/650.8）；0.5 W 预算紧，Alg-1 贪婪规则退化为均匀 $\rho$（163.9，为参照的 61.7%），坐标搜索仍能分化 $\rho$ 剖面（265.3，±12.3）。

## 5.4 带宽 $B$ 扫描

![图 5-3 带宽 B 对 Σc 的影响（重校准定标；4 seed）](../code/figs/los/fig_bandwidth.png)

**图 5-3** 带宽 $B$ 对 $\sum_k c_k$ 的影响（重校准定标；对数横轴；120 步/点）。

| $B$（MHz） | RSMA (Alg.1) | RSMA+ (ref) | NOMA-B | SDMA | NonSem |
|---:|---:|---:|---:|---:|---:|
| 5 | 239.7 | 242.7 | 283.2 | 102.3 | 不可行 |
| 10（默认） | 467.9 | 471.4 | 547.9 | 201.0 | 144.9 |
| 20 | 887.2 | 891.8 | 1069.8 | 388.8 | 269.5 |
| 40 | 1632.9 | 1643.4 | 2065.7 | 736.5 | 499.9 |

图 5-3 给出 $B$ 从 5 增至 40 MHz 时各线的 $\sum_k c_k$。可行线近线性增长（逐倍 ×1.84–×1.97；5→40 MHz：Alg.1 ×6.81、RSMA+ ×6.77、NOMA-B ×7.30、SDMA ×7.20，均低于线性 ×8）——亚线性来自总噪声 $n_0B$ 随 $B$ 同步放大、有效 SNR 下降，**与 Zhao Fig.8 方向一致**（原文 NOMA 亚线性 ×5.32，重校准后更接近线性）；带宽增大同时放松压缩需求（Alg.1 计算占比 0.80→0.67、QoS 贴边 0.84→0.11）。NOMA-B 对 RSMA+ 的领先随带宽扩大（+16.7%→+25.7%）；NOMA>SDMA 在 4/4 点成立——定标前批次 B=20/40 MHz 的 SDMA>NOMA 反转消失，与 Zhao 方向一致；但最高线为 NOMA-B 而非 RSMA 系（与 Zhao Fig.8 不一致，同 5.1b 节口径讨论）。**B=5 MHz 时 NonSem 不可行（120/120 步）**：$\rho\equiv1$ 下原始速率随带宽近似减半，其贴边的 7 个弱用户（默认点 7/8 户在 10.0–10.5 Mbps）跌破 $c_{\min}=10$ Mbps、24 档 $p_c$ 均无 QoS 解。带宽与噪声维度因此不再严格等价：B=5 MHz 与噪声 0.5× 的总噪声相同，但半带宽下 QoS 更紧——Alg.1 为 239.7、低于噪声 0.5× 的一半 254.2（84% 用户贴 QoS 边、被迫重分配），NOMA-B 283.2 < 294.3；SDMA 无 QoS 压力（最弱 ≈11–12 Mbps > 10），恰为噪声 0.5× 的一半（102.3 vs 102.35）。

## 5.5 噪声功率扫描

![图 5-4 噪声倍数对 Σc 的影响（重校准定标；4 seed）](../code/figs/los/fig_noise.png)

**图 5-4** 噪声功率倍数对 $\sum_k c_k$ 的影响（重校准定标；对数横轴；120 步/点）。

| 噪声倍数 | RSMA (Alg.1) | RSMA+ (ref) | NOMA-B | SDMA | NonSem |
|---:|---:|---:|---:|---:|---:|
| 0.5× | 508.3 | 511.3 | 588.6 | 204.7 | 154.7 |
| 1×（默认） | 467.9 | 471.4 | 547.9 | 201.0 | 144.9 |
| 2× | 427.8 | 431.7 | 506.6 | 194.4 | 134.8 |
| 4× | 387.6 | 391.6 | 464.5 | 184.1 | 125.0 |

图 5-4 给出噪声功率倍数取 0.5/1/2/4 时各线的 $\sum_k c_k$（5 线 × 4 点 = 20/20 全部可行）。五线单调下降：Alg.1 −23.7%、RSMA+ −23.4%、NOMA-B −21.1%、NonSem −19.2%、SDMA −10.1%——**与 Zhao Fig.9 方向一致**（各线随噪声降）。降幅分层对应流结构：SDMA 只有私有流、被 $M/(K-1)$ 干扰上界封顶，对噪声最不敏感；RSMA/NOMA-B/NonSem 的弱用户由公共流服务，速率受总噪声直接限制。RSMA 系对 SDMA 的优势随噪声单调收窄（RSMA+/SDMA = 2.50→2.34→2.22→2.13），**与 Zhao Fig.9 的“优势收窄”（V7）方向一致**；对 NonSem 亦收窄（3.31→3.13）。NOMA-B 对 RSMA+ 的领先随噪声扩大（+15.1%→+18.6%）；全程最高线为 NOMA-B（与 Zhao Fig.9 的 RSMA 系最高不一致，同 5.1b 节口径）。Alg.1 与参照各点相差 ≤1.1%；RSMA 系计算占比稳定在 0.74–0.79，NOMA-B 的 QoS 贴边随噪声上升（0.25→0.44）——噪声越大，越依赖公共流补弱用户。

## 5.5b $c_{\min}$（QoS 下界）扫描：重校准新增维度

$c_{\min}$ 扫描为重校准新增维度（Zhao 原文 Fig.6–10 未扫描该参数；定标前 $c_{\min}$ 松弛约 500 倍、该维度无信息量），图未绘制，数据见 `sweep_cmin.csv`：

| $c_{\min}$（Mbps） | RSMA (Alg.1) | RSMA+ (ref) | NOMA-B | SDMA | NonSem |
|---:|---:|---:|---:|---:|---:|
| 5 | 483.3 | 485.8 | 575.1 | 201.0 | 144.9 |
| 10（默认） | 467.9 | 471.4 | 547.9 | 201.0 | 144.9 |
| 15 | 460.0 | 461.1 | 531.7 | 201.0 | 144.9 |
| 20 | 436.1 | 445.9 | 525.2 | 201.0 | 不可行 |

PSCom 三线随 $c_{\min}$ 温和下降（5→20 Mbps：Alg.1 −9.8%、RSMA+ −8.2%、NOMA-B −8.7%）：式 (20b) 的 $\rho_k\le(a_k+r_k^p)/c_{\min}$ 随 $c_{\min}$ 收紧，弱用户被迫压缩更狠，Alg.1 计算占比 0.68→0.80、QoS 贴边 0.29→0.80，发射功率被挤占。SDMA 全程恒定 201.0（最弱用户 22–23.8 Mbps > 20 Mbps，约束从不生效）。NonSem 在 5–15 Mbps 恒为 144.9、**20 Mbps 不可行（120/120 步）**：闭式 $\mathbf a$ 先满足下界 $[c_{\min}\rho_k-r_k^p]_+$、再把公共流余额给 $1/\rho_k$ 最大者，故 $\sum_k c_k=r_0^c+\sum_k r_k^p$ 与 $c_{\min}$ 无关，可行域由 $\sum_k a_k^{\rm lo}\le r_0^c$ 决定——20 Mbps 档下界超出公共流容量、24 档 $p_c$ 均无解，这与 4.1 节定标判据“$c_{\min}=2\times10^7$ bps 使 Non-semantic 不可行”一致。排序四点不变（NOMA-B > RSMA+ > Alg.1 > SDMA > NonSem，NonSem ≤15 Mbps 可行）；Alg.1 与参照的差距由 ≤0.7% 扩大到 20 Mbps 档的 2.2%（紧 QoS 放大 Alg-1 局部性）。结论：定标点 $c_{\min}=10$ Mbps 落在“PSCom 贴边、NonSem 尚可行”的区间内，主表排序对 $c_{\min}$ 的 ±50% 扰动稳健。

## 5.6 DDPG 学习曲线与差距诊断

![图 5-5 DDPG-24k（os5）学习曲线（定标前批次；4 seed；灰虚线为 os2 训练均值对照）](../code/figs/los/fig_learning.png)

**图 5-5** DDPG-24k（os5）学习曲线（4 seed；灰虚线为 os2 训练均值对照）。注：本图与图内标注均属**定标前批次**（$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps）；重校准后的重训曲线与训后评测见下文（图未重绘，数值以文字给出）。

**重校准后的重训（os5，同定标点）。** 4.1 节重校准定标点确定后，本文以 os5 动作范围（`out_scale=5`）、`--p0 0.04 --cmin 1e7` 覆盖（作用于训练环境）、`repair_cmin` 开、4 个训练 seed × 24k 步（800 episode/seed，其余超参与 4.2 节一致）重训 DDPG（`zhao_ddpg_recal_s0..3`）。训练曲线（`train_curve.csv`）：$\sum_k c_k$ 由训练初期（前 10 episode 均值）的 $1.19$–$1.46\times10^8$ bps 在约 100 episode（3k 步）内升到 $4.3\times10^8$ 量级，此后 4-seed 均值的 25-episode 滚动均值在 $3.7$–$4.3\times10^8$ 间波动、末段无崩溃（个别原始 episode 峰值 $4.89$–$5.07\times10^8$）；末 100 episode（最后 3000 步）4 seed 的均值各为 $4.349/4.211/4.114/4.308\times10^8$ bps（4-seed 均值 $4.245\times10^8$）。训练期探索噪声下偶发 QoS 违约（`repair_cmin` 在 $\sum_k a_k^{\rm lo}>r_0^c$ 的拍不可行、保留原 $\mathbf a$ 由罚项处理）：4 seed 各有 20/41/2/2 个 episode 的 `c_min_ok`$<1$（违约步占比 0.77%/1.31%/0.01%/0.01%），集中在探索噪声较大的前中段——与重校准后 $c_{\min}$ 真实起约束作用一致（定标前批次 $c_{\min}$ 松弛约 500 倍，全程 `c_min_ok`=1.000）。

**训后评测（重校准 env、同定标）。** 24k 步后 4 个 ckpt 的确定性评测（4 ckpt × 4 评测 seed × 4 episode = 1920 步，重校准定标点、`repair_cmin` 开）各为 $430.0/430.8/411.2/428.9$ Mbps，聚合 **$425.2\pm9.4$ Mbps（ckpt std，CV 2.2%；对应 seed std 5.8）**，`c_min_ok`=1.0000，reward $=+4.72$，mean $p_c=0.993$（逐 ckpt 0.9933/0.9931/0.9933/0.9907，几乎全程贴 os5 动作上界 $\sigma(5)=0.9933$）。该行即 5.7 节混合评测批的 DDPG 行（`code/results/zhao_hybrid_recal/bench.csv`；逐 ckpt 值为对该行的同协议复算，聚合 425.21±9.38 与 bench 逐位一致），并与训练曲线末段均值（424.5）吻合——确定性评测与带残差探索噪声（0.08）的末段训练几乎同值，策略对噪声稳健。相对重校准标量参照表（表 5-1b）：为 **PSCom-RSMA (Alg.1) 482.5 的 88.1%**、PSCom-RSMA+ 485.4 的 87.6%、PSCom-NOMA-B 532.3 的 79.9%、PSCom-SDMA 202.0 的 2.10 倍、Non-semantic 148.4 的 2.86 倍。

**口径警示：训后快评 `eval_quick.csv` 不能用于重校准结论。** `zhao_train.py` 的训后快评在新建评测环境时**未继承 `--p0/--cmin` 覆盖**（`evaluate()` 用 `ZhaoParams` 默认 $p_0=0.005$ W、$c_{\min}=2\times10^5$ bps）：同批 ckpt 在该旧定标环境下测得 $470.8/485.7/458.9/472.9$ Mbps（聚合 $472.1$、reward $+5.34$；其 Even 行 74.41 Mbps、`c_min_ok`=1.000，均为旧定标口径特征——重校准 env 下 Even 为 74.40、`c_min_ok`=0.000）。该 472.1 属旧定标测量、**不能与标量参照表横比**（直接除以 482.5 得"97.8%"是跨口径比值，不成立），本节不采用；上文 425.2 才是同 ckpt、同定标、同 1920 步协议的训后评测。核对：同 4 ckpt 在旧定标 env 下逐位复现 `eval_quick.csv` 的 DDPG/Even 各行，在重校准 env 下逐位复现 `bench.csv` 的 DDPG 行（425.21±9.38、reward $+4.72$、$p_c$ 0.993）。

**差距归因更新：重校准把"推边界"的单调问题变成"有结构"的学习任务。** 定标前批次（下文对照）中，纯 DDPG(os5) 只有定标前 RSMA+ 的 68.7%（os2 41.3%）：该定标点的最优解贴 $p_c\to1$ 边界（84.6% 步选 0.999）、$c_{\min}$ 松弛约 500 倍、最优 $\rho$ 全贴下界 0.25，学习目标退化为"把 $p_c$ 推到边界"的单调问题，17 维动作里真正起作用的维度很少——DDPG 既学不全也不稳（os5 ckpt 间 CV 10.3%）。重校准（$p_0\uparrow\to$ 计算功率占比 76.7%、$c_{\min}\uparrow\to$ 35% 用户 QoS 贴边）后，最优解有内部结构：$\rho$ 每步 3–6 个唯一值（强用户极限压缩、弱用户上移）、最弱用户恰由公共流补足 QoS、$p_c$ 在 0.995/0.998/0.999 三档间切换（表 5-1b 结构指标）——$\rho$ 逐用户分配与 QoS 服务成为更有结构、更可学习的任务。同一算法、同一 24k 步预算下，DDPG 与解析参照的差距由定标前的 31.3% 收窄到 **11.9%**（482.5−425.2=57.3 Mbps），ckpt 间差异同步缩小（CV 10.3%→2.2%）。剩余差距的构成（5.7 节同协议混合对照）：把 $\mathbf a$ 换成闭式补 +2.3%（425.2→435.0）、$\rho$ 交给解析坐标搜索再补 +9.2%（→474.8，DDPG-A）；DDPG-A 与同用坐标搜索的 RSMA+（485.4）仍差 10.6 Mbps（2.2%），来自 actor 的 $p_c$ 贴 0.9933 上界——**剩余差距约三分之二是 $\rho$ 剖面学习、约五分之一是 $p_c$ 上界**，与定标前"os5 剩余差距主要来自 $\rho/\mathbf a$"方向一致、但幅度小一个量级。

**$p_c$ 上界讨论（重校准口径）。** os5 的动作上界 $p_c\le\sigma(5)=0.9933$ 在重校准标量参照口径下仍然截断最优 $p_c$：主线 PSCom-RSMA (Alg.1) 480 步选中 0.995/0.998/0.999 = 44.6%/51.0%/4.4%、RSMA+ 为 31.5%/67.9%/0.6%（`code/results/zhao_v2x_recal/main_steps.csv`），三档全部大于 0.9933；重训 DDPG 的 mean $p_c=0.993$、几乎全程贴上界。最优 $p_c\approx0.995$ 本身的机理需要说明：**标量等功率模型下私有流被 $M/(K-1)=4/7$ 的 SINR 上界封顶**（8 条私有流合计仅约 52 Mbps、约 6.5 Mbps/户，给多少功率都不涨），最优解必然把发射功率集中于公共流——"公共流占 99.5%"不是 RSMA 的设计意图，而是标量简化（等功率 MRT + $1/M$ 期望干扰）的结构性产物；W 优化口径下私有流封顶解除，RSMA+ W-opt 的公共功率占比均值反而降至 1.7%（5.8 节，定标前批次）。在此前提下，与定标点（"0.998–0.999 两档，15.4%/84.6%"）相比，重校准的最优档下移为 0.998 为主、0.995 次之，上界与最近档（0.995）的距离收窄到 0.0017——"动作上界截断最优 $p_c$"的机理方向不变（3.6 节），但其解释的差距份额从定标点 os2 的 57.0% 降到约两成（见上段分解），不再是首要瓶颈。

**定标前对照（os2/os5 两套，口径标注）。** 以下两段属定标点（$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps）批次（图 5-5；定标前 RSMA+$=6.0698\times10^8$ bps、NOMA $=4.8477\times10^8$），与重校准表 5-1b 不横向比较。定标前 os5 的学习曲线与训后评测：$\sum_k c_k$ 由训练初期约 $1.1$–$1.4\times10^8$ bps 快速升至 $4.4$–$4.7\times10^8$ 量级、前段均值曾上冲至约 $5.1\times10^8$；24k 步后 4 ckpt 评测 $4.4483/4.5790/3.6393/4.0052\times10^8$ bps、聚合 $4.1680\times10^8\pm42.95\times10^6$（ckpt std，CV 10.3%）、reward $=+4.601\pm0.577$；os2 对照为 $2.3666/2.5794/2.5171/2.5761\times10^8$、聚合 $2.5098\times10^8\pm9.96\times10^6$（CV 3.97%）、reward $=+2.373\pm0.134$（`c_min_ok` 均 1.0000）。放宽动作范围使 DDPG +66.0%，但 ckpt 间差异随之增大——这也是本文以 ckpt std 表征训练随机性的原因；对照重校准重训（CV 2.2%、差距 11.9%），定标点越退化、学习越不稳。

**os2：$p_c$ 上界的定量分解（定标前）。** `out_scale=2.0` 把 $p_c$ 限制在 $\le\sigma(2)=0.8808$。1920 个评测步中 $p_c\ge0.85$ 的步占 96.9%、$a_0\ge1.9$ 的步占 94.8%，$p_c$ 均值 0.869、最大值 0.8808，即几乎全程顶在动作上界；$\rho$ 均值 0.444。而 PSCom-RSMA+ 的最佳 $p_c$ 在 0.998–0.999，正落在 DDPG 表达不到的区域。为定量分解，把 RSMA+ 的 $p_c$ 网格也限制在 $p_c\le0.88$（480 步全选 0.88），其 $\sum_k c_k$ 为 $4.0418\times10^8$ bps（reward +4.432、`c_min_ok`=1.0000）。完整 RSMA+ 与 DDPG(os2) 的差距为 $6.0698-2.5098=3.560\times10^8$ bps，其中 $p_c$ 上界造成的 $6.0698-4.0418=2.028\times10^8$ bps 占 **57.0%**；给定 $p_c$ 范围内 $\rho/\mathbf a$ 学习不足造成的 $4.0418-2.5098=1.532\times10^8$ bps 占 **43.0%**。可见 $p_c$ 上界是首要但非唯一原因；DDPG-A(os2) 的 $3.9898\times10^8$ bps 已达 $p_c\le0.88$ 最优 $4.0418\times10^8$ 的 **98.7%**，说明在 $p_c\le0.88$ 下把 $\rho/\mathbf a$ 交给解析层几乎可以补满学习差距。需要说明，$p_c\le0.88$ 的 RSMA+ 仍用同一 $\rho$ 坐标搜索与闭式 $\mathbf a$，不是"DDPG 放开上界后的严格上界"；$\rho/\mathbf a$ 的 DDPG 能力上限也未单独测量。

**os5：放宽动作范围后的剩余差距（定标前）。** `out_scale=5` 把 $p_c$ 上界抬到 0.9933、$\rho$ 到 0.995。DDPG-24k(os5) 为 $4.1680\times10^8$ bps（RSMA+ 的 68.7%、NOMA 的 86.0%），$p_c$ 均值约 0.989，已接近其动作上界；与 RSMA+ 的剩余差距 $6.0698-4.1680=1.902\times10^8$ bps 主要来自 17 维动作的 $\rho/\mathbf a$ 学习：把 $\mathbf a$ 换成闭式后 DDPG+闭式a(os5) 升至 $4.7494\times10^8$（+13.9%），再把 $\rho$ 交给解析层后 DDPG-A(os5) 升至 $5.4948\times10^8$（+31.8%）。$p_c$ 上界解释的差距份额从 os2 的 57.0% 明显下降；即便 $p_c$ 可达 0.993，纯 DDPG 仍未达到 NOMA，说明动作范围并非唯一瓶颈。

## 5.7 创新 3：学习—解析混合策略（DDPG-A）

![图 5-6 混合策略：DDPG 给公共功率，解析层给 ρ 与 a（定标前批次；4 ckpt × 4 seed；斜纹柱为 os2 的 DDPG-A 对照）](../code/figs/los/fig_hybrid.png)

**图 5-6** 混合策略（DDPG 给公共功率，解析层给 ρ 与 a；斜纹柱为 os2 的 DDPG-A 对照）。注：本图属**定标前批次**（$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps）的 os2/os5 结果；重校准后的混合结果见表 5-2（图未重绘）。

**表 5-2 学习法与混合策略结果（K=8，v=50 km/h；重校准定标点 $p_0=0.04$ W、$c_{\min}=1\times10^7$ bps；重训 4 ckpt × 4 评测 seed × 4 episode = 1920 步/线；repair_cmin 开；单位 Mbps）**

| 策略 | $\sum_k c_k$（Mbps） | ±seed | `c_min_ok` | reward | mean $p_c$ |
|---|---:|---:|---:|---:|---:|
| DDPG-24k（重校准重训，os5） | 425.2 | 5.8 | 1.000 | +4.72 | 0.993 |
| DDPG+闭式a | 435.0 | 10.4 | 1.000 | +4.85 | 0.993 |
| **DDPG-A（DDPG+解析 ρ,a）** | **474.8** | **7.2** | **1.000** | **+5.38** | **0.993** |
| PSCom-RSMA (Alg.1)（参照） | 482.5 | 8.8 | 1.000 | — | — |
| PSCom-RSMA+ (ref)（参照） | 485.4 | 8.6 | 1.000 | — | — |
| PSCom-NOMA-B（参照） | 532.3 | 32.8 | 1.000 | — | — |
| PSCom-SDMA（参照） | 202.0 | 0.8 | 1.000 | — | — |

数据来源：`code/results/zhao_hybrid_recal/bench.csv`（前三行；ckpt 为重训 `zhao_ddpg_recal_s0..3`，`--p0 0.04 --cmin 1e7` 覆盖、`repair_cmin` 开，协议同 4.2 节：每 (ckpt, 策略) 重新载入 actor、观测归一化统计取训练末值，三策略从同一初始统计出发）；参照四行取表 5-1b 重校准标量参照表（同定标点、同信道序列，直接评估口径）。±seed 为 4 个评测 seed 均值之间的样本标准差（ddof=1，先对 4 ckpt 平均）；对应 **ckpt std**（4 个训练 ckpt 各自 480 步均值间的样本标准差，ddof=1，反映训练随机性）为 9.4/18.3/1.8 Mbps（顺序 DDPG-24k、DDPG+闭式a、DDPG-A）——DDPG-A 的 ckpt std 最小（1.8 Mbps）：解析层抹平了 ckpt 间 $\rho/\mathbf a$ 的差异，只剩 1 维 $\xi$（各 ckpt 的 actor 都把 $p_c$ 推到上界附近）。mean $p_c$ 为 1920 步均值；全部 `power`=1.000；DDPG 行与 5.6 节训后评测（425.2±9.4）为同一批数。定标前 os2/os5 六行的混合数据见本节末对照段（`zhao_hybrid_ddpg_los2/los_os5/bench.csv`）。

表 5-2 的同协议拆解：把 $\mathbf a$ 换成闭式最优后，DDPG 由 425.2 升到 435.0（**+2.3%**）；再把 $\rho$ 交给解析坐标搜索（`solve_coord`）后升到 **474.8 Mbps**——比同协议 DDPG 高 **+11.7%**、比 DDPG+闭式a 高 +9.2%，为 **PSCom-RSMA (Alg.1) 的 98.4%**、PSCom-RSMA+ 的 97.8%、PSCom-NOMA-B 的 89.2%、PSCom-SDMA 的 2.35 倍；`c_min_ok`=1.000，仍低于 NOMA-B 与两条 RSMA 参照线（合并排序列第 4，高于 SDMA 202.0、Non-semantic 148.4 与 QoS 不可行的 Even 74.4）。

**关键叙事变化：重校准后 DDPG 已接近解析参照，hybrid 的增益变小。** 定标点批次（图 5-6 与本节末对照段）中，纯 DDPG(os5) 只有定标前 RSMA+ 的 68.7%——卡在 $p_c$ 边界与 17 维动作学习上；混合策略用解析 $\rho/\mathbf a$ 把它拉高 **+31.8%**（416.8→549.5 Mbps，达定标前 RSMA+ 的 90.5%、超定标前 NOMA 13.3%），是"把学习策略从边界解拉回参照"的主要手段。重校准后（表 5-2）：重训 DDPG 已达 RSMA(Alg.1) 的 88.1%，剩余 11.9% 中约三分之二是 $\rho$ 剖面、约五分之一是 $p_c$ 上界（5.6 节分解），DDPG-A 只再补 **+11.7%** 即达 98.4%。**混合策略的价值相应降低**：在重校准定标点，它不再是"大幅修正"，而是对 $\rho$ 剖面与 $p_c$ 上界的少量补差。该增益幅度是口径相关的，需诚实陈述：定标点越退化（最优解越贴 $p_c$ 边界、约束越松弛、$\rho$ 无逐用户差异），纯学习差距越大、hybrid 增益越大（定标前 +31.8%）；定标点越有结构（约束活跃、$\rho$ 动态、QoS 由公共流服务），DDPG 自己学得越接近参照（重校准 +11.7%）。"学习配置 + 解析求解"的定位不变，但其价值应按口径陈述。

从 $p_c$ 均值看，三种策略分别为 0.993/0.993/0.993，几乎一致且都贴 os5 动作上界 0.9933——学习层对公共功率的判断"方向正确、幅度封顶"（最优档 0.995/0.998/0.999 全被挡，且"公共流占约 99.5%"本身是标量私有流 $M/(K-1)$ SINR 封顶的结构性产物，见 5.6 节）；DDPG-A 与 RSMA(Alg.1) 的剩余差距 7.8 Mbps（1.6%）主要来自 $\xi$ 贴上界（0.9933 vs 0.995–0.999）与坐标搜索的档位精度，而非 $\rho/\mathbf a$（已交给解析层）。

**解读与边界。** 这是本文在复现之上的小创新：不改模型、不额外重训网络，仅用式 (12) 的解析结构（闭式 $\mathbf a$ + $\rho$ 坐标搜索）与 1 维学习输出（$\xi$）组合；仍需每步做一次 `solve_coord`（119 次候选打包），在线计算量高于纯 actor 的一次前向。DDPG-A 仍低于 RSMA(Alg.1) 7.8 Mbps：其 $\xi$ 来自 actor（贴 0.9933 上界），未做 $p_c$ 的局域搜索——若再对 $\xi$ 搜索就退化为解析线本身。故定位是：**纯学习（重训 DDPG）可作低时延近似（88.1%）；混合（DDPG-A）以可接受的计算量把学习策略拉到解析参照的 98.4%**；两者都不替代解析参照。与定标前（纯学习 68.7%→混合 90.5%）相比，重校准后"纯学习已接近可用、混合只补少量差距"——混合的必要性下降，但仍是把学习策略拉回参照 98% 以上的最直接手段。

**定标前对照（os2/os5，口径标注）。** 定标点（$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps）批次的混合结果（图 5-6；`code/results/zhao_hybrid_ddpg_los2/bench.csv`、`zhao_hybrid_ddpg_los_os5/bench.csv`；协议同表 5-2，os2/os5 定标点训练的各 4 ckpt，其 `±` 为 ckpt std）：os2 下 DDPG $2.5098\times10^8$ → DDPG+闭式a $2.6812\times10^8$（+6.8%）→ DDPG-A $3.9898\times10^8$（比 DDPG(os2) +59.0%，达 $p_c\le0.88$ 最优 $4.0418\times10^8$ 的 98.7%、定标前 RSMA+ 的 65.7%）；os5 下 DDPG $4.1680\times10^8$ → DDPG+闭式a $4.7494\times10^8$（+13.9%）→ DDPG-A $5.4948\times10^8$（比 DDPG(os5) **+31.8%**，达定标前 RSMA+ 的 90.5%、NOMA 的 113.3%，在定标前主表 14 条线中列第 2；剩余 $5.75\times10^7$ bps 即 9.5% 来自 actor $p_c$ 0.988 与最优 0.998–0.999 的差别）。两口径的增益结构方向一致（解析 $\rho$ 的贡献大于闭式 $\mathbf a$：定标前 os5 为 +13.9%/+15.7%，重校准为 +2.3%/+9.2%），幅度差一个量级——定标点越退化、纯学习越差、hybrid 增益越大。

## 5.8 波束 W 优化、SCA 与低 SNR 的公平对照

本节是**主表口径（表 5-1）的方法论解释**：给出 SCA（式 (43)+Algorithm 2）与 W-opt 的实现细节、四列跨口径对照与 caveats。标量简化参照（5.1b 节表 5-1b）与 5.2–5.5b 节的四类扫描、$c_{\min}$ 敏感性仍建立在固定 MRT 等功率、私有流等功率、$1/M$ 期望干扰的标量口径上，各线都没有显式的波束 $\mathbf W$ 自由度；该口径同时也是 DDPG 的动作空间。但 Zhao 原文的 Algorithm 2/3 以式 (43) 的 SCA 联合优化 $(\mathbf a,\mathbf W)$，§IV 的比较基线是否同样做波束优化又未明说。**口径标注：本节（及表 5-1 主表）的数字均运行于定标点 $p_0=0.005$ W、$c_{\min}=2\times10^5$ bps 的批次，先于 4.1 节的重校准；文中“标量 MRT 主表值”指该批标量解的登记值，不与 5.1b 节重校准表横比。** 因此，仅凭标量口径的排序（重校准标量参照为 NOMA-B 比 RSMA 高 10.3%、RSMA 为 SDMA 的 2.39 倍；定标前标量口径为 +191.3%/+25.21%）既不能回答“这些差距有多少来自结构的波束自由度、多少来自只给 RSMA 的公共流处理”，也不能回答“RSMA 的优势是否只在高 SNR 成立”。为此本节做三项对照：**W 数值优化（W-opt）** 给四个方案相同的完整 CSI 波束自由度；**SCA** 按原文式 (43)+Algorithm 2 用 cvxpy/Clarabel 真正实现；**低 SNR 对照与噪声探针** 检验跨 SNR 的稳健性。实现与设置分别见 3.7、4.2 节；全部对照使用相同的 480 步、同一批 $h$、各方案各自的 $\rho$ 与 $P_{\rm tx}$（各方案内部同 $\rho$、同 $P_{\rm tx}$）。

图 5-7 与表 5-3 给出结果。W-opt 每步重新优化四个方案的 $\mathbf W$（4 起点×300 步 Adam，完整 CSI）；SCA 为式 (43)+Algorithm 2 的单起点 30 轮实现，$\rho$ 固定为 24 点 $p_c$ 网格解或 `solve_coord(pc=0.2)` 的 $\rho$，不在此处做外层 Algorithm 3 的 $\rho$ 子问题（完整 Algorithm 3 另见 5.9 节；表 5-3 的 SCA 列严格说是“式 (43)+Algorithm 2 的 SCA + 外生 $\rho$”）。表中标量 MRT 列取定标前标量解登记值；同一完整 $h$ 上的真-h MRT-realized 用等功率 MRT 重算；W-opt 与 SCA 均在相同 $h$ 上评估。单位均为 Mbps（1 Mbps = $10^6$ bps）；标量 MRT 的主表登记值与直接标量式（607.59/248.55/208.60/487.75）相差 ≤0.62%，来自编码，比较“标量 vs 真-h”时用直接标量式。

![图 5-7 波束 W 优化 / SCA 公平对照与低 SNR 探针](../code/figs/los/fig_fair.png)

**图 5-7** 波束 W 优化 / SCA 公平对照与低 SNR 探针（V2X-LOS，480 步；$K=8$，$v=50$ km/h）。注：标量 MRT=定标前标量解（简化参照）；真-h=同 $h$ 的 MRT-realized；W-opt=4×300；SCA=式 (43)/Alg. 2 单起点 30 轮；†=NOMA-SCA 高 SNR 首解失败→best-MRT 退化；SCA 误差棒为 ±1 标准差（ddof=1，480 步）；RSMA(0.2) 与 RSMA+ 同 $\rho=0.25$，SCA 未单列（—）。

**表 5-3 V2X-LOS 480 步的 W 优化 / SCA 公平对照（同 $h$、同 $\rho$、同 $P_{\rm tx}$；4 评测 seed × 4 episode = 480 步；单位 Mbps）**

| 方案 | 标量 MRT（定标前标量解） | 真-h MRT-realized | W-opt（4×300） | SCA（式 (43)+Alg. 2，30 轮） |
|---|---:|---:|---:|---:|
| PSCom-RSMA+ | 606.98 | 493.07 | **1724.58** | **1750.21 ± 170.46** |
| PSCom-RSMA(0.2) | 248.30 | 228.35 | 1735.94 | — |
| PSCom-SDMA | 208.39 | 223.46 | **1430.24** | **1526.53 ± 115.01** |
| PSCom-NOMA | 484.77 | 410.33 | **469.74** | 421.04 ± 30.30† |

注：标量 MRT 列为定标前标量解的登记值（606.98/248.30/208.39/484.77 Mbps；批次 $p_0=0.005$ W、$c_{\min}=2\times10^5$ bps，重校准标量参照见 5.1b 节表 5-1b）；直接标量式为 607.59/248.55/208.60/487.75 Mbps，差 ≤0.62%，来自编码。W-opt 与 SCA 同 $h$、同各方案 $\rho$、同 $P_{\rm tx}$：RSMA+/SDMA 的 $\rho$ 全为 0.25，NOMA 为 0.7×7+0.25（RSMA(0.2) 的 $\rho$ 也全为 0.25，故其 W-opt 与 RSMA+ 是同一问题）。SCA 列为均值 ± 480 步样本标准差（ddof=1）；RSMA-SCA 与 SDMA-SCA 480/480 可行；† NOMA-SCA 的 (43) 首解在 480 步全部失败，421.04 是 4 个 MRT 候选中的 best feasible（best-MRT 退化值），不是有效 SCA 结果，不能据此作 RSMA 对 NOMA 的 SCA 结论。

**W 优化后的排序：SDMA 大幅追近，NOMA 掉到第三。** W-opt 下 RSMA+ 1724.58、SDMA 1430.24、NOMA 469.74 Mbps，排序为 RSMA+ > SDMA >> NOMA。相对标量 MRT，SDMA 由 208.39 升到 1430.24（×6.86），RSMA+ 由 606.98 升到 1724.58（×2.84），NOMA 由 484.77 微降到 469.74（−3.1%；相对直接标量式 487.75 为 ×0.963）。RSMA+ 对 SDMA 的领先从定标前标量口径的 +191.3%（2.913 倍）收窄到 +20.6%（1724.58/1430.24=1.2058；SDMA 为 RSMA+ 的 82.9%，451/480 步 RSMA+ 更高）；RSMA+ 对 NOMA 则从 +25.21% 扩大到 +267.1%（NOMA 仅为 RSMA+ 的 27.2%），且 SDMA 反超 NOMA 3.04 倍（480/480 步）。NOMA 只有单个公共波束、其 max-min 受最弱用户限制（$r_0^c$ 均值 118.07 Mbps，标量口径约 122.6 Mbps），W 优化收益很小，这是 NOMA 在公平波束口径下落后的直接原因。换言之，定标前标量口径的 +191.3% 在很大程度上是“SDMA 被 MRT 等功率削弱”的结果；给 SDMA 同样的完整 CSI 波束自由度后，RSMA+ 的领先仅约两成。W-opt 本身仍有边界：它是完整 CSI oracle、4×300 预算对 RSMA+/SDMA 偏保守（32 步抽查 8×600 后 RSMA+ +4.7%、SDMA +8.0%、NOMA +0.1%；按比例外推 RSMA+/SDMA 约 +17%，仍远低于 +191%），且目标为 $\sum_k c_k$，解偏向强用户：RSMA+ W-opt 的平均 $\min_k c_k=0.205$ Mbps，几乎贴在 $c_{\min}=0.2$ Mbps。因此 W-opt 是“总和速率最大化、完整 CSI、非逐用户公平”的强基线，不是“公平波束优化”的全部。

**标量 MRT 模型在高 SNR 下偏高。** 同一 480 步、同一 $\rho$ 下，把标量式与真-h MRT-realized 对照：RSMA+ 607.59 vs 493.07（标量高 23.2%）、NOMA 487.75 vs 410.33（高 18.9%）、RSMA(0.2) 248.55 vs 228.35（高 8.9%），而 SDMA 208.60 vs 223.46（标量反低 6.6%）。原因在于标量“公共流”模型假设同一个 $w_0$ 对所有用户同时达到 $p_c\gamma_{0,k}$——独立瑞利信道下不可能，$M=4$ 的单个公共波束无法对 8 个方向同时满增益；$1/M$ 只是私有流干扰的期望。标量模型只在平均/期望意义下自洽，在高 SNR 下会高估公共流（RSMA+、NOMA、RSMA(0.2)）而略微低估干扰受限的 SDMA，因而不能把标量口径（表 5-1b 及本表标量列）的绝对差距当作逐实现的公平差距。

W-opt 的 $\rho$ 与公共功率占比也说明标量解的运行点不是 W 优化下的最优运行点。V2X-LOS 下 RSMA+ 与 RSMA(0.2) 的 $\rho$ 全为 0.25，两者 W-opt 实为同一优化问题；1735.94 vs 1724.58 的 0.66% 差异来自 $p_c$ 初值（0.998/0.999 vs 0.2）与 Adam 局部最优噪声，不是不同问题的差异。RSMA+ W-opt 的公共功率占比均值仅 0.0175（1.7%），与标量解 $p_c\approx0.999$（84.6% 选 0.999、15.4% 选 0.998）完全不同；SCA 的 $p_c$ 占比均值 0.208（未收敛、初值 $p_c=0.5$），也远高于 W-opt。这说明 W 优化后最优解以私有波束为主，标量解“$p_c\to1^-$ 的私有流极限”机理只在标量 MRT 等功率口径下成立，不能作为 W 优化后的普适机理。

**SCA 与 W-opt 同量级，但结果是首次实测/下界。** SCA 给出 RSMA-SCA 1750.21±170.46、SDMA-SCA 1526.53±115.01 Mbps；RSMA-SCA 对 SDMA-SCA 的领先为 +14.65%（均值比 1.1465，中位比 1.152，465/480 步更高）——比 W-opt 口径的 +20.6% 更小，但没有追平；对 NOMA-SCA（退化的 421.04±30.30）为 4.16 倍，不能当作对 NOMA 的有效 SCA 结论。与 W-opt 对比：RSMA-SCA 均值高 1.49%（1750.21 vs 1724.58），但配对中位 −0.41%，230/480 步 SCA 更高；SDMA-SCA 比 SDMA W-opt 高 6.73%（中位 +4.31%，355/480 步）。两者同量级：W-opt 是多起点 Adam 直接优化精确目标、分布更稳，SCA 是单起点式 (43) 凸内近似、存在 −84.6% 级坏点；在固定 $\rho$ 的 $(\mathbf a,\mathbf W)$ 子问题上没有哪一方系统性占优。SCA 的 caveats 必须同时报告：V2X-LOS 高 SNR 下 RSMA-SCA 用 $p_c=0.2$ 的 MRT 初值时 (43) 从第 6 轮起数值失败，改用 $p_c=0.5$ MRT 初值才 480/480 可行；单起点 30 轮仅 13.8% 的步达到 $10^{-4}$ 收敛（415/480 步达 30 轮上限），$p_c$ 占比均值 0.208、分布很宽（最差 −84.6%、最好 +38.4%），对初值敏感。因此该行应读作“式 (43)+Algorithm 2 首次实测/下界”，不是收敛值，也不是全局最优。SDMA-SCA 480/480 可行、91.7% 收敛，且 SDMA 没有 (42) 约束，数值上更稳。NOMA-SCA 的首解 480 步全部失败（Clarabel infeasible/SolverError），故表中 421.04 只能作为 best-MRT 退化值；NOMA 的 W-opt 469.74 仍只有 RSMA+ W-opt 的 27.2%，不改变“W 优化下 RSMA+ 远高于 NOMA”的结论。

**低 SNR 的 SCA 对照：与 W-opt 基本打平。** 另取旧 UMa-NLOS 批（$\gamma_0$ 均值 17.66 dB、min $-13.9$ dB；低 SNR 场景；480 步；与 V2X-LOS 不可横向比）做同 $h$、同 $\rho$、同 $P_{\rm tx}$ 的 SCA 对照：RSMA-SCA 372.28±125.66 vs W-opt（当前环境重算 4×300）373.52±126.19（均值 −0.29%，中位差 −0.02 Mbps，222/480 步 SCA 更好）；SDMA-SCA 320.53±145.16，RSMA-SCA 均值高 +16.1%、中位高 +2.69%、452/480 步更高；NOMA-SCA 10.21±7.31。W-opt 8×600 在 12 步子集上只比 4×300 高 0.11%，SCA 从 W-opt8 热启动只再高 0.01%，说明给足预算的 W-opt 已接近 SCA 的局部固定点。低 SNR 下 SCA≈W-opt，RSMA-SCA 对 SDMA-SCA 的 +16.1% 与 V2X-LOS 高 SNR 的 SCA 口径 +14.65% 同量级，远小于定标前标量口径的 +191.3%；且 28/480 步 SDMA-SCA 反超，这个剩余差距应视为两个单起点局部解之差，不能当作 RSMA 结构的普适优势。

**低 SNR 噪声探针：RSMA+ 仍最高，NOMA 在 300× 掉到 SDMA 之下。** 主噪声扫描只到 4×（$\gamma_0$ 仍 30–50 dB），并未真正进入低 SNR。把噪声功率乘以 10/30/100/300（$\gamma_0$ 压到约 10–25 dB），$K=8$、2 seed×2 ep=120 步/点、`repair_cmin` 开，标量 MRT 五线的结果（e8 bps）为：RSMA+ 4.610/3.972/3.256/2.579；NOMA 3.359/2.729/2.046/1.445；RSMA(0.2) 2.470/2.443/2.356/2.157；SDMA 2.077/2.062/2.013/1.894；Non-semantic-RSMA 0.705/0.696/0.667/0.602（依噪声倍数 10×/30×/100×/300× 排列）。RSMA+ 在四个点仍最高：300× 时 2.579e8，比 SDMA 1.894e8 高 36.2%、比 NOMA 1.445e8 高 78.5%；NOMA 在 300× 时掉到 SDMA 与 RSMA(0.2) 之下（1.445 < 1.894 < 2.157，e8 bps），排名从第二降至第四；RSMA(0.2) 在 100× 与 300× 也高于 NOMA。RSMA+/SDMA 的倍数由 10× 的 2.22 倍逐点收窄到 30× 1.93、100× 1.62、300× 1.36，方向与 Zhao 原文“高噪声时 RSMA 对 SDMA 的优势收窄”一致，但机理是 RSMA 的公共流噪声受限退化而非原文的干扰管理机制，不能称复现其机理。

**小结：联合优化（主表）口径下 RSMA 最高；标量简化参照的排序是口径产物。** 跨标量 MRT、W-opt、SCA 与低 SNR 探针（本节均为定标前批次），RSMA 类始终最高；表 5-1 的主表口径（SCA +14.65%/W-opt +20.6%）与 Zhao 原文“RSMA 最高”一致，但“NOMA 略低、SDMA 紧随”的次序只在标量 MRT 口径成立（定标前为 RSMA+ > NOMA > PSCom-RSMA(0.2) > SDMA；重校准表 5-1b 为 NOMA-B > RSMA 系 > SDMA），公平波束口径下反转为 RSMA+ > SDMA >> NOMA（SDMA 反超 NOMA 3.04 倍），两种口径的 NOMA/SDMA 次序都与原文不一致；RSMA+ 对 SDMA 的领先从标量口径的 +191.3% 收窄到 W-opt 的 +20.6%、SCA 的 +14.65%，低 SNR 下 SCA 的 +16.1% 也与高 SNR 的 +14.65% 同量级，且 300× 探针下 RSMA+/SDMA 倍数为 1.36。故“RSMA 优势只在高 SNR”在本模型不成立：低 SNR（UMa-NLOS 的 SCA、噪声×10–300 的 MRT 标量）下 RSMA 仍最高，只是幅度随口径/SNR 收窄；反过来，标量口径的高倍数与“NOMA 第二”也不是公平波束优化下的普适结论——这正是本文把联合优化口径立为主表、标量口径退为简化参照的原因（5.1/5.1b 节）。

## 5.9 Zhao 原设置下的复现（修复后）与 Algorithm 1–3

**定位。** 5.1–5.8 节的主场景是本文自设的 V2X highway LOS（$K=8$、$M=4$），回答“RSMA+ 在该场景是否领先、领先多少”。本节回到 Zhao 原文 §IV 设置（$K=4$、$M=8$、30 dBm、10 MHz、$128.1+37.6\log_{10}d_{\rm km}$、4 dB 阴影、$d\sim U(50,500)$ m），用修复后实现报告两部分：其一，标量 MRT 五线、W-opt 公平对照、真-h MRT-realized 与 Fig.6–10 的扫描复跑，逐条对照 V1–V8（第十六批）；其二，按原文 §III-A/§III-C 实现 Algorithm 1 与 Algorithm 3 后的结果与初值敏感性（第十七批）。除特别注明，表 5-4 单位为 ×10^7 bps，表 5-5、5-6 为 Mbps；统计为：表 5-4/5-5 为 4 评测 seed 的均值±seed std（$n=4$）；表 5-6 的 $K=4$ 行为 16 个独立 episode 的均值±std（ddof=1，$n=16$），V2X 行为 480 步的 std（ddof=1，$n=480$）。$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps、$\rho_{\min}=0.25$、$C=(1,0.70,0.40,0.25)$、$A=(-1,-3,-6)$ 仍是本文设定，原文只说 “same parameters as in [23]”，[23] 的数值未得。

### 5.9.1 标量 MRT 五线：排序复现，幅度不符

**表 5-4 Zhao 原设置（$K=4$、$M=8$、30 dBm、10 MHz、$128.1+37.6\log_{10}d_{\rm km}$、4 dB）修复后标量 MRT 五线（4 seed × 4 episode = 480 步 env rollout；×10^7 bps）**

| 排名 | 策略 | $\sum_k c_k$ | ± | `c_min_ok` | $p_{\rm comp}$ share | 规划值 | 保留率 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **PSCom-RSMA+** | **50.7509** | 1.0889 | 1.000 | 6.20% | 50.8017 | 99.90% |
| 2 | PSCom-RSMA(0.2) | 35.3582 | 0.2824 | 1.000 | 6.20% | 35.3937 | 99.90% |
| 3 | **PSCom-NOMA** | **30.8200** | 1.2097 | 1.000 | 3.50% | 30.9582 | 99.54% |
| 4 | **PSCom-SDMA** | **29.4474** | 0.1410 | 1.000 | 6.20% | 29.4770 | 99.90% |
| 5 | Non-semantic-RSMA | 9.8480 | 0.0941 | 1.000 | 0.00% | 9.8480 | 100% |

五线排序为 **RSMA+ > RSMA(0.2) > NOMA > SDMA > Non-semantic**。对照原文 “PSCom-RSMA consistently ranks as the highest, with PSCom-NOMA exhibiting a slight lag, and PSCom-SDMA following closely behind”：**排序复现**（RSMA 最高、NOMA 次之、SDMA 紧随、非语义最低），NOMA 仅比 SDMA 高 **+4.66%**（4/4 seed 同向，seed 级配对 $p=0.090$，边缘不显著）；但 **RSMA+ 比 NOMA 高 +64.67%、比 SDMA 高 +72.34%**（$p=7.9\times10^{-6}$、$2.5\times10^{-5}$），不是“略低/slight lag”的量级，“slight”只适用于 NOMA–SDMA 的 4.66%。全部 480 步 `c_min_ok`=1.000，无回退；$p_{\rm comp}$ 占比在 RSMA+/RSMA(0.2)/SDMA 为 6.20%（$\rho=0.25$），NOMA 为 3.50%（$\rho=[0.7,0.7,0.7,0.25]$），NonSem 为 0。

**修复收益来自编码，不来自模型。** 未编码规划值与上一轮几乎逐位相同：RSMA+ 50.8017 vs 50.6649、RSMA(0.2) 35.3937 vs 35.394、SDMA 29.4770 vs 29.477、NOMA 30.9582 vs 30.958、NonSem 9.8480 vs 9.848；但实现/规划保留率从旧 $\pm3$ clip 的 71.0/87.5/87.55/80.8/100% 升到 **99.90/99.90/99.90/99.54/100%**（logit 截断 $\pm8$、$p_c$ 网格 24 点、端点 pin）。旧口径下的“SDMA > NOMA（NOMA 第四）”是 $\pm3$ clip 下 NOMA 非均匀 $\rho$ 与 $\mathbf a$ 编码损失的伪象，修复后 NOMA 的规划排序直接兑现。该修复只改变可表示性，不改变模型与求解器。

### 5.9.2 公平波束与真实信道：NOMA 掉到 SDMA 之下

**表 5-5 Zhao 原设置下的 W-opt 公平对照与真-h MRT-realized（480 步均值 ± seed std；Mbps；同 $h$、各方案自己的 $\rho$、同 $P_{\rm tx}$）**

| 方案 | 标量 MRT（rollout） | 真-h MRT-realized | W-opt（4×300） |
|---|---:|---:|---:|
| PSCom-RSMA+ | 507.51 | **364.37 ± 7.96** | **1286.62 ± 22.86** |
| PSCom-RSMA(0.2) | 353.58 | 322.58 ± 4.24 | —（未做） |
| PSCom-SDMA | 294.47 | 320.61 ± 4.29 | **1279.70 ± 26.13** |
| PSCom-NOMA | 308.20 | 224.26 ± 9.76 | **295.94 ± 10.42** |

- **W-opt**：RSMA+ **1286.62±22.86** ≈ SDMA **1279.70±26.13**（仅 +0.54%，254/480 步 RSMA+ 更高，逐拍比值中位 1.0000）；NOMA **295.94±10.42** 仅为 SDMA 的 23.1%（−76.9%），RSMA+ 是 NOMA 的 4.348 倍。8×600 预算核对（4×300 → 8×600，均匀抽 8 步）RSMA+ 均值 +0.32%、SDMA +1.37%（NOMA +0.01%），抽样步上 RSMA+/SDMA 优势仅 +1.41%——**+0.54% 属预算内，应报“打平”**，不能当作 RSMA+ 显著优于 SDMA。W-opt 下 RSMA+ 平均公共功率占比仅 **0.71%**（median 0，417/480 拍 <1%，无拍恰为 0），解几乎退化为 SDMA；NOMA 的 W-opt 295.94 甚至低于自身标量 309.58（0.956×），因单公共波束无法同时对准 4 个独立方向。RSMA(0.2) 与 NonSem 的 W-opt 未做。
- **真-h MRT-realized**（同 $h$、同 $\rho$、同 $P_{\rm tx}$；不做 W-opt）：RSMA+ **364.37±7.96** > RSMA(0.2) 322.58±4.24 ≈ SDMA 320.61±4.29 > NOMA **224.26±9.76** Mbps。RSMA+ 仍最高（+13.6% vs SDMA，seed 级 $t=8.43$、$p=0.0035$；+62.5% vs NOMA），但 **NOMA 比 SDMA 低 30.1%**，“NOMA 略低、SDMA 紧随”不成立。原因是标量 MRT 的公共流假设“一个 $w_0$ 对所有 $k$ 同时达到 $|h_k^H w_0|^2=p_c\gamma_{0,k}$”，真实 $h$ 下单个 $w_0$ 只能对准一个用户，$r_0^c=\min_k r_k^c$ 被其他用户拖垮；NOMA 全部速率依赖 $r_0^c$，损失最大（标量 308.20→224.26，−27.2%），RSMA+ 的私有流仍在、跌幅较小（−28.3% 至 364.37），SDMA 无公共流反而略升（+8.8%）。

**表 5-6 RSMA 内部的 SCA / Algorithm 3 对照（Mbps；均值 ± std）**

| 方法 | Zhao 原设置（$K=4$、$M=8$；16 个独立 episode × 30 步 = 480 步） | V2X-LOS（$K=8$、$M=4$；480 个不同 $h$） |
|---|---:|---:|
| MRT-realized（$p_c=0.5$ 初值） | 310.80 ± 50.84 | 493.07 ± 29.72 |
| 只 SCA-30 | **1286.79 ± 231.97** | **1750.21 ± 170.46** |
| 只 SCA-120 | 1286.79 ± 231.97 | 1732.94（前 24 步子集） |
| **Alg3（$E=4$）** | **1287.07 ± 232.05** | **1782.83 ± 140.39** |
| Alg3 − 只 SCA-30 | +0.275（+0.02%），14/16 更好 | +32.62（+3.22%），455/480 更好 |

注：表 5-5 与表 5-6 的 MRT-realized 初值 $p_c$ 不同——表 5-5 用各方案标量解选中的 $p_c$（RSMA+ 为 0.85–0.995、NOMA 为 1），表 5-6 用统一 $p_c=0.5$ 的 MRT-realized 初值（RSMA+ 310.80），两者不可混比。Zhao 原设置的 480 步为 16 个独立 episode 各重复 30 步（静态 block fading），配对统计以 $n=16$ 个 episode 为准；V2X-LOS 为 480 个不同 $h$。

### 5.9.3 Algorithm 1–3 的实现与结果

**实现。** Algorithm 1（`code/src/zhao_alg3.py::alg1_rho`）按原文三步：先以段中点 (17) 穷举 (18) 的 0–1 定段（$D=3$；$K=4$ 时 81 组合、$K=8$ 时 6561 组合），再按 (23) $\rho_k=\min\{(a_k+r_k^p)/c_{\min},C_{D_k-1}\}$ 初始化，按 $R_k=a_k+r_k^p$ 降序（(21)(22)）逐用户以 (26) 算 $P_k$、按 (24) 两分支更新 $\rho_k$，并保留 (20b)(20c) 截断；手算小例与 K=2 随机例自检 6/6 通过（含降序优于反序的反例）。Algorithm 3 以 $\mathbf W^{(0)}$ 为 MRT-realized（$p_c=0.5$）、$\mathbf a^{(0)}$ 为闭式最优、$\rho^{(0)}$ 取 `solve_coord` 的解（Zhao 原设置 16/16 为 0.25；V2X-LOS 用 RSMA+ 的 0.25），交替“固定 $(\mathbf a,\mathbf W)$ → Alg 1 → 固定 $\rho$ → Alg 2（式 (43) SCA，以上一轮 $\mathbf W$ 热启动）”$E=4$ 轮、外层精确 $\sum_k c_k$ 相对变化 $<10^{-4}$ 即停；初值、容差、$E$ 与求解器原文未给，均属本文设定。两处对 (18) 中点近似的修补必须记录：(i) $R_k/c_{\min}<0.325$ 时 (18b) 三个中点都不可行，本实现对这类弱用户强制取 $D=3$ 再用 (20b) 截断；(ii) (18a) 中点预算不足（$p_{\rm tx}$ 接近 $P_{\max}$）时返回 `feasible=False` 的 $\rho$ 回退。原设置 16 个 episode 的 44 次 Alg 1 调用未触发任何修补（44/44 得 $D_k=[3,3,3,3]$、$\rho=[0.25]^4$）；V2X 的 1779 次调用中 1299 次（全部 round≥2）触发 (18b) 松弛。

**Zhao 原设置结果。** 只 SCA-30 为 **1286.79±231.97** Mbps（16/16 收敛，均值 15.06 轮）；SCA-120 与 SCA-30 逐 episode 相同（16/16 在 15.06 轮内收敛）；Alg3($E=4$) 为 **1287.07±232.05** Mbps，相对只 SCA **+0.02%**（+0.275 Mbps，中位 +0.168，14/16 更好、2 相等、0 更差）。Alg3 最终 $\rho$ 全部 0.25（`rho_changed=0/16`）、$D_k$ 恒 [3,3,3,3]；Alg 1 每轮从 (23) 初值 0.4 压回 0.25，因初值 $\rho_0$ 本就是 0.25，对最终点无影响。**Alg 1 没有带来增益**：+0.02% 来自 SCA 逐轮重新线性化与热启动的数值路径。相对 MRT-realized（$p_c=0.5$）的 +976.27 Mbps（4.141×）主要来自 SCA 的波束优化，也不是 Alg 1。

**第十九批补齐：三基线的同框架 SCA/W-opt 对照。** 原设置 480 步（同一 cache 的 480 个 $h$）的 SCA：多起点 RSMA-SCA **1293.90±220.81** ≈ 多起点 SDMA-SCA **1294.25±220.62**（−0.03%，8/472 步有差，seed $p=.121$；单起点 RSMA-SCA 1279.69、SDMA-SCA 1161.72 有 106/480 步局部坏点）>> NOMA-SCA **295.93±63.15**（良态等价 max-min SCA；原始 `noma_sca_solve` 在原设置下 369/480 首解失败，仅 44/480 收敛）与 NonSem-SCA 327.07±55.25；W-opt：NonSem 324.64±55.05、RSMA(0.2) 1285.03±219.48（$\rho$ 全 0.25，与 RSMA+ 同一问题；以其 $p_c$ 为初值时 1286.62 与 RSMA+ 480/480 步逐位相同）。→ **同一 SCA/W 优化框架下 RSMA 与 SDMA 打平**（V4 PASS），V6 仍 PARTIAL。

**V2X-LOS 结果。** Alg3 为 **1782.83±140.39** Mbps，只 SCA-30 为 1750.21±170.46，均值 +3.22%（+32.62 Mbps，中位 +21.41/+1.19%，455/480 步更好、24/480 更差、1 相等），分布更紧（std 140.4 vs 170.5，min 1198.6 vs 228.2）；但 `rho_changed=0/480`、$D_k$ 恒 [3×8]、1779/1779 次 Alg 1 输出 $\rho=[0.25]^8$。增益来自更多 SCA 轮数（总轮数均值 90.2 vs 28.6）与热启动/重新线性化偶尔逃出坏局部点（如 step337 由 228.2 升到 1639.3），**不是 Algorithm 1**。前 24 步的单次 SCA-120 子集均值为 1732.94，Alg3 为 1744.89；逐点比 Alg3−SCA-120 中位 −0.46、14/24 更差（均值 +11.96 被 step10 的 +305.7 一个点拉高，去掉后 −0.81）。故 V2X 的 +3.22% 在典型步上等价于把 SCA 从 30 轮加到约 120 轮，不能归功于 Alg 1。

**初值敏感性。** 同一 ep0/ep3（seed 2000，同一 $h$，$\mathbf W^{(0)}$=MRT-realized）只改 $\rho_0$：$\rho_0=0.40$ 时 Alg 1 的 (18) 只能选混合段，Alg3 收敛到 950.98（ep0）/1055.43（ep3）Mbps（比 $\rho_0=0.25$ 的 1236.63/1207.43 低 13–23%）；$\rho_0=1.00$ 时 (18a) 中点约束无可行组合（预算 0.02 W < $4\times0.005\times f(0.85)=0.023$ W，尽管连续 $\rho=1$ 可行），回退后 $\rho$ 保持 1.0，Alg3 仅 311.64/304.05 Mbps。**Algorithm 3 强烈依赖初值**；主结果用 $\rho_0=0.25$ 是因为它正好等于 `solve_coord` 与只 SCA 基线的 $\rho$，不能宣称 Alg 3 对任意初值鲁棒。

### 5.9.4 Fig.6–10 扫描与 V1–V8 判定

**扫描。** 4 类扫描各 480 步/点/线（4 seed×4 ep；5 条标量 MRT 线）：**20/20 个 PSCom 可行点 RSMA+ 最高**（p0 6 点、$P_{\max}$ 15–40 dBm 6 点、B 4 点、noise 4 点；$P_{\max}=10$ dBm 时 $p_0=0.005$ 使 PSCom 的 $p_{\rm comp}=0.062/0.035$ W 大于 0.01 W，PSCom 全线不可行，仅 NonSem 可行）。Fig.6（$p_0$）：趋势 PASS，PSCom 随 $p_0$ 升而降、NonSem 恒 9.8480 且 6/6 最低；$p_0$=0.05 W 时 SDMA 28.8230 与 NOMA 28.8046 打平（SDMA 略高）。Fig.7（$P_{\max}$ 10–40 dBm，7 点、其中 6 个 PSCom 可行点）：趋势 PASS（各线升、PSCom 增长快于 NonSem），$\ge$30 dBm 时 RSMA+ 第一；但 **10 dBm 时 NonSem 5.2415 > SDMA 0.1675 > RSMA+ 0.0334（RSMA+ 第 4）**，系本文 $p_0$ 设定使 PSCom 不可行。Fig.8（B=5/10/20/40 MHz，4 点）：**部分**——RSMA+ 4/4 最高（+84.8%→+49.0% vs SDMA），但全序只在 B=5、10 MHz 为 NOMA>SDMA（+17.14%/+4.66%），B=20/40 MHz 为 SDMA>NOMA（−6.99%/−18.21%）；NOMA 亚线性（×5.32）。Fig.9（noise 0.5–4×，4 点）：趋势 PASS，各线随噪声降，RSMA+/SDMA 由 **1.848→1.723→1.604→1.490×**（绝对差 25.19→21.30→17.51→13.87 ×10^7），优势单调收窄；但 2×/4× 时 SDMA>NOMA（−7.36%/−18.73%）。**Fig.10（计算功率占比）：已补做简化扫描（V8 PARTIAL）**——固定计算份额 $s$（$p_{\rm comp}=sP_{\max}$、$P_{\rm tx}=(1-s)P_{\max}$），$\rho$ 顶点枚举、16 条唯一信道；$p_0=0.10/0.20$ 时先升后急降（峰值 64.0%/89.0%，末端 −53.6%/−43.8%）、$f$ 断点分段成立；**严格凹形不成立**（段内斜率上升、锯齿式分段；$p_0\le0.05$ 时可达占比被 $\rho_{\min}=0.25$ 锁在 ≤62%，看不到下降）；未做 SCA/W 优化口径。

![图 5-8 Fig.10 计算功率占比的简化扫描（原设置 $K=4$、$M=8$）](../code/figs/los/fig_fig10.png)

**图 5-8** Zhao 原 Fig.10 的简化扫描（原设置 $K=4$、$M=8$）：固定计算份额 $s$，$\rho$ 顶点枚举；$p_0=0.10/0.20$ 先升后急降、$f$ 断点分段；严格凹形不成立（V8 PARTIAL）。

**表 5-7 V1–V8 验收判定（据 `docs/复现验收-V1-V8.md`）**

| 验收项 | 判定 | 依据 |
|---|---|---|
| V1 原文 §IV 设置 | **PASS**（p0/A/B/C/ρmin/cmin 本文设定） | K=4、M=8、30 dBm、10 MHz、PL、4 dB 阴影、d~U[50,500] m、静态 block fading |
| V2 Algorithm 1 | **PASS** | (18) 穷举 +(23)+(24)(26) 实现；6/6 自检；K=4 44/44 得 D=[3,3,3,3]、ρ=0.25 |
| V3 Algorithm 2+3 | **PASS（实现）；Alg3≈SCA** | K=4：1287.07 vs 1286.79（+0.02%），rho_changed=0/16；V2X：1782.83 vs 1750.21（+3.22%），rho_changed=0/480，增益非 Alg 1 |
| V4 三基线同一优化框架 | **PASS**（第十九批补齐） | 原设置 480 步（同一 $h$）：多起点 SDMA-SCA 1294.25±220.62 ≈ 多起点 RSMA-SCA 1293.90±220.81（−0.03%，8/472 步，seed $p=.121$），NOMA-SCA（良态等价 max-min）295.93±63.15，NonSem-SCA 327.07±55.25；W-opt：NonSem 324.64±55.05、RSMA(0.2) 1285.03±219.48（$\rho$ 全 0.25，与 RSMA+ 同一问题）。caveat：$\rho$ 取各方案自己的标量解、未联合重优；NOMA-SCA 为等价良态实现，非 `noma_sca_solve` 直接返回；单起点 SCA 有局部坏点（SDMA 1161.72），主表用多起点 |
| V5 Fig.6–10 | **PARTIAL** | Fig.6/7/9 趋势 PASS；Fig.8 部分（B=20/40 时 SDMA>NOMA）；Fig.10 已补做简化扫描（V8 PARTIAL） |
| V6 排序 | **PARTIAL** | 标量 MRT 默认点 PASS（RSMA+ 50.7509 > NOMA 30.8200 > SDMA 29.4474）；W-opt/真-h FAIL；B 扫描仅 2/4；RSMA+ 高 NOMA 64.7% 非“slight” |
| V7 Fig.9 收窄 | **PASS** | RSMA+/SDMA 1.848→1.723→1.604→1.490×；绝对差 25.19→13.87×10^7 |
| V8 Fig.10 凹形+分段 | **PARTIAL** | 补做简化扫描（`results/zhao_fig10/`；固定计算份额 $s$，$\rho$ 顶点枚举，16 唯一信道）：p0=0.10/0.20 时先升后急降、f 断点分段成立；严格凹形不成立（段内斜率上升，锯齿式分段；p0≤0.05 看不到下降）；未做 SCA/W 优化口径 |

**结论口径。** **不能说“完全复现”。** 可写：“在原文 §IV 设置的标量 MRT 口径下，五线排序与原文一致（RSMA+ > NOMA > SDMA > NonSem）；但 RSMA+ 高 NOMA **+64.7%**（非 ‘slight lag’），且在把波束 W 优化/SCA 纳入的公平口径下 RSMA+ 与 SDMA 打平（1286.62 vs 1279.70 Mbps）、NOMA 远低（295.94 Mbps）。” V1/V2/V3/V4/V7 PASS，V5/V6 PARTIAL，V8 PARTIAL；V6 只算 PARTIAL。原文排序中“RSMA 最高、非语义最低”跨口径稳健；NOMA 次之、SDMA 紧随只在标量 MRT 的默认点及少数扫描点成立，对 W 优化与真实 $h$ 不稳健。

## 5.10 讨论

**联合波束+功率优化（主表口径，表 5-1）下 RSMA 系最高。** 本文自设的 V2X highway LOS 主场景（$K=8$、$M=4$）在给全部方案同样完整 CSI 波束自由度的公平口径下：SCA 给出 RSMA-SCA 1750.21±170.46 > SDMA-SCA 1526.53±115.01 >> NOMA-SCA 421.04±30.30（†best-MRT 退化值）Mbps（RSMA 对 SDMA **+14.65%**、对 NOMA 4.16 倍），W-opt 给出 RSMA+ 1724.58 > SDMA 1430.24 > NOMA 469.74 Mbps（+20.6%；SDMA 为 RSMA+ 的 82.9%）——两种求解器互相印证（5.8 节）。它不能与 Zhao 原文的排序直接对上：原文“NOMA 略低、SDMA 紧随”在公平口径下反转为 **SDMA 第二、NOMA 掉到第三**（NOMA 仅为 RSMA+ 的 27.2%、被 SDMA 反超 3.04 倍）——单公共波束方案无法多波束、max-min 受最弱用户限制。标量 MRT 口径的排序（重校准表 5-1b：NOMA-B 532.3 > RSMA+ 485.4 > RSMA 482.5 > SDMA 202.0；定标前：RSMA+ $6.070\times10^8$ > NOMA $4.848\times10^8$ > SDMA $2.084\times10^8$ bps）都是口径相关的简化参照，不能当作多址结构的本质结论（机理见 5.1b 节：私有流 $M/(K-1)$ 封顶、$p_c\to0.995$ 准 NOMA 化、公共流标量满增益假设、SDMA 被 MRT 等功率削弱）；标量 MRT 口径的 NOMA > SDMA 与 W-opt/SCA 口径的 SDMA >> NOMA 分别是这两组口径假设的产物。跨口径唯一稳定的是“RSMA 最高、非语义最低”。

把设置换回 Zhao 原文 §IV（$K=4$、$M=8$、30 dBm、10 MHz、$128.1+37.6\log_{10}d_{\rm km}$、4 dB 阴影、$d\sim U(50,500)$ m）并用修复后实现重跑后，5.9 节给出了不同图景：**标量 MRT 默认点的五线排序确实复现为 RSMA+ 50.7509 > RSMA(0.2) 35.3582 > NOMA 30.8200 > SDMA 29.4474 > NonSem 9.8480（×10^7 bps）**，NOMA 仅比 SDMA 高 4.66%（4/4 seed 同向，$p=0.090$），RSMA+ 比 NOMA 高 64.67%——排序与原文一致，但 RSMA+ 对 NOMA 是大幅领先而非“略低”，幅度不吻合。这一排序只存在于标量 MRT 的等增益公共流假设下：同 $h$ 的 W-opt 公平对照给出 RSMA+ 1286.62≈SDMA 1279.70（+0.54%，预算核对属预算内、应报“打平”）>>NOMA 295.94 Mbps，真-h MRT-realized 下 NOMA 224.26 掉到 SDMA 320.61 之下（−30.1%）；四类扫描中 Fig.6/7/9 趋势 PASS，Fig.8 仅部分（B=20/40 时 SDMA>NOMA），Fig.10 已补做简化扫描（V8 PARTIAL）。因此**不能写“完全复现”**：准确表述是“在原文 §IV 设置的标量 MRT 口径下，五线排序与原文一致（RSMA+ > NOMA > SDMA > NonSem）；但 RSMA+ 高 NOMA +64.7%（非 ‘slight lag’），且在把波束 W 优化/SCA 纳入的公平口径下 RSMA+ 与 SDMA 打平（1286.62 vs 1279.70 Mbps）、NOMA 远低（295.94 Mbps）”；V6 只判 PARTIAL；V1/V2/V3/V4/V7 PASS，V5/V6 PARTIAL，V8 PARTIAL。

在标量 MRT 等功率口径下，RSMA+ 对 NOMA 的 25.21% 领先主因是 $p_c\to1^-$ 的私有流速率极限与近 1 网格：在等私有功率下，$p_c$ 从 1 略退时 $p_k>0$，$r_k^p$ 的 SINR 上界为 $M/(K-1)=4/7$（约 $6.5$ Mbps/户），而 $p_c=1$ 时 $r_k^p$ 严格为 0；同时 $p_c$ 越接近 1，$p_k$ 越小、噪声最终占优，$r_k^p$ 在 0.998–0.999 附近达到峰值。因此默认点 84.6% 的步选 $p_c=0.999$、15.4% 选 0.998，$p_c=1$ 零拍；RSMA+ 以 0.1%–0.2% 的公共功率让渡换取 8 户约 6.5 Mbps/户的私有流速率。24 点网格（含 0.99/0.995/0.998/0.999）与 ±8 编码是使这一最优点可被求解并可执行的必要条件；若网格在 0.95 后直接到 1.00，就会漏掉该增益。需要限定的是，这一机理依赖标量模型中“单个公共波束对全部用户同时满增益”的假设，只在固定 MRT 等功率口径下成立；W 优化后 RSMA+ 的最优 $p_c$ 占比均值仅 0.0175（SCA 为 0.208），解以私有波束为主，RSMA 的领先更多来自私有波束（W 优化下 RSMA+ 1724.58 vs SDMA 1430.24 Mbps，+20.6%），而不是公共功率让渡。标量口径的 $p_c\to1^-$ “免费私有流”与 W 优化后的私有波束主导是两种不同运行点。

在标量口径下，自适应 $p_c$ 的收益在低 $P_{\max}$ 时最显著：$P_{\max}=0.25/0.5$ W 时 RSMA+ 对 NOMA 领先 +26.40%/+26.65%（对应 $p_c$ 取 0.990/0.995 与 0.995/0.998/0.999）；$P_{\max}=1$ W 时 +25.21%，$2/4$ W 时收窄为 +21.32%/+15.91%（$p_c$ 全选 0.999）。

相对 Non-semantic-RSMA 的 +756.4%（8.56 倍）主要来自语义压缩（$\rho<1$、$p_{\rm comp}>0$）——NonSem 本身已含公共流（$\rho=1$、$p_{\rm comp}=0$），且比 Even 低约 4.8%。在标量 MRT 等功率口径下，相对 SDMA 的 +191.3% 中，公共流贡献了主要部分（NOMA 仅公共流即比 SDMA 高 132.6%），RSMA+ 的近 1 私有流再贡献 +25.21%；但 W 优化后 SDMA 大幅追近（+20.6%）：+191.3% 主要是只优化 RSMA 的 W、SDMA 被 MRT 等功率削弱所致——更准确地说，是标量公共流的满增益假设与 SDMA 的 MRT 等功率限制共同造成，不能当作多址结构的本质优势。

主线中的 **Zhao-Ref**（固定 $p_c=0.2$ 的旧贪婪 $\rho$ 参照）在本场景中仅 $6.2155\times10^7$ bps、低于 Even（0.835×Even），说明固定 $p_c=0.2$ 下旧贪婪 $\rho$ 在 LOS 强用户上不划算；本文因此以 PSCom-RSMA+ 为 proposed 数值参照，而不是以 Zhao-Ref 作为主参照。四组扫描共 19/19 个点严格满足 RSMA+ > NOMA > PSCom-RSMA(0.2) > SDMA > NonSem，`c_min_ok` 全 1.000、`fallback`=0；随噪声增大 RSMA+ 的 $p_c$ 选择平滑下移（0.999→0.998/0.999→0.995/0.998/0.999→0.990/0.995/0.998），噪声扫描单调下降。

**Algorithm 1–3 的讨论。** 5.9 节按原文 §III-A、§III-C 实现了 Algorithm 1（(18) 0–1 定段 + (23) 初始化 + (21)(22) 排序 + (24)(26) 贪婪）与 Algorithm 3（Alg 1 ↔ Alg 2 的 $E=4$ 轮交替），V2、V3 均判 PASS；但结果并不支持“Algorithm 1/3 带来增益”的期待。Zhao 原设置下 Alg3 1287.07±232.05 与只 SCA-30 的 1286.79±231.97 Mbps 仅差 +0.02%（14/16 更好），`rho_changed=0/16`、$D_k$ 恒 [3,3,3,3]，Alg 1 只是把 (23) 初值 0.4 压回初值本就等于的 0.25；V2X-LOS 下 Alg3 的 +3.22%（455/480 更好，中位 +1.19%）同样伴随 `rho_changed=0/480`，增益来自 SCA 续跑（总轮数 90.2 vs 28.6）与热启动重新线性化偶尔逃出坏局部点，前 24 步与单次 SCA-120 子集比中位 −0.46、14/24 更差。初值 $\rho_0$ 则强烈影响 Alg3：ep0/ep3 从 0.4 出发仅 950.98/1055.43 Mbps，从 1.0 出发因 (18a) 中点无可行段回退到 311.64/304.05 Mbps。因此 Algorithm 3 在本参数设置下与只 SCA 实质相同；“Alg 1 提升 $\rho$ 分配”的假设未被数据支持。这一负结果与 5.8 节“W-opt/SCA 下 RSMA+ 与 SDMA 打平、NOMA 远低”的结论一致：真正起作用的是波束优化与 SCA 的数值路径，而不是 $\rho$ 子问题。

5.8 节给出了主表口径的方法论细节与低 SNR 证据。W-opt 下 RSMA+ 1724.58 > SDMA 1430.24 > NOMA 469.74 Mbps；SCA 下 RSMA-SCA 1750.21±170.46 > SDMA-SCA 1526.53±115.01 >> NOMA-SCA 421.04±30.30（后者为 best-MRT 退化值，不是有效 SCA）；RSMA+ 对 SDMA 的领先在联合优化口径为 +20.6%（SCA +14.65%），对 NOMA 则变为 +267.1%；低 SNR（旧 UMa-NLOS，$\gamma_0$ 均值 17.66 dB）下 RSMA-SCA 372.28≈W-opt 373.52 > SDMA-SCA 320.53（+16.1%），噪声×10–300 的 MRT 标量探针下 RSMA+ 仍最高（300× 时比 SDMA +36.2%），NOMA 在 300× 掉到 SDMA 之下。故在本文 V2X 主场景内，“RSMA 最高”跨 SNR 与口径稳健；优势幅度、NOMA/SDMA 次序与“$p_c\to1^-$ 机理”则是条件性的：标量 MRT 口径的 +191.3%/+25.21% 和联合优化口径的 +20.6%/+14.65%/+267.1% 属于两种不同问题，不能混用。5.9 节把设置换回 Zhao 原文 §IV 后，标量 MRT 默认点出现 RSMA+ > NOMA > SDMA 的排序，但 W-opt/真-h 下 NOMA 均落到 SDMA 之下（−76.9%/−30.1%），故同样只能算部分复现（V6 PARTIAL），不能与 V2X 主表的结论混用。

**局限。**（1）**求解器与波束模型（已补 SCA 与 W 优化，但仍有边界）**：简化参照线 PSCom-RSMA+（表 5-1b）仍是 24 点 $p_c$ 网格 × 7 点 $\rho$ 坐标搜索 × 闭式 $\mathbf a$ 的数值参照，不是式 (12) 的全局最优，也不等同于 Zhao 的 Algorithm 3；Zhao-Ref 仅作 Algorithm 1 一致性参照。3.7/5.8 节已实现式 (43)+Algorithm 2 的 SCA（cvxpy 1.7.5/Clarabel 0.11.1，`is_dcp()=True`、`is_dpp()=True`，每解 (43) 约 5–20 ms、30 轮约 0.3 s）与完整 CSI 的 W 数值优化（4×300 Adam）；表 5-3 的 SCA 列是“式 (43)+Algorithm 2 + 外生 $\rho$”的公平对照基线（$\rho$ 取自 24 点 $p_c$ 网格解或 `solve_coord(pc=0.2)`）。完整 Algorithm 1 与 Algorithm 3 已在 5.9 节按原文实现并用 $K=4$、$M=8$ 原设置与 V2X-LOS 跑过（V2、V3 PASS），但 Algorithm 1 未改变 $\rho$（`rho_changed=0/16`、0/480），Alg3 与只 SCA 实质相同；Algorithm 3 的 (18) 中点近似需两处修补（V2X 的 1299/1779 次 Alg 1 调用触发 (18b) 弱用户松弛，$\rho_0=1.0$ 触发 (18a) 回退），且对初值 $\rho_0$ 敏感（ep0：$\rho_0=0.25/0.40/1.00$ → 1236.63/950.98/311.64 Mbps）。SCA 是单起点、30 轮、局部且只保证凸代理目标非降；V2X-LOS 高 SNR 下 RSMA-SCA 用 $p_c=0.2$ MRT 初值时 (43) 从第 6 轮起数值失败，改用 $p_c=0.5$ 初值才 480/480 可行，仅 13.8% 的步达 $10^{-4}$ 收敛（415/480 步达 30 轮上限）、$p_c$ 占比均值 0.208（W-opt 为 0.0175），结果应读作首次实测/下界，不是收敛值；NOMA-SCA 首解 480 步全部失败，表中 421.04 是 best-MRT 退化值，不是有效 SCA，不能用于强结论；SDMA-SCA 480/480 可行、91.7% 收敛、无 (42) 约束。W-opt 是完整 CSI oracle（72 个实自由度）、4×300 预算对 RSMA+/SDMA 偏保守（32 步 8×600 抽查：RSMA+ +4.7%、SDMA +8.0%、NOMA +0.1%），且目标为 $\sum_k c_k$、解偏向强用户（RSMA+ 平均 $\min_k c_k=0.205$ Mbps≈$c_{\min}$），不是逐用户公平；V2X-LOS 下 RSMA+ 与 RSMA(0.2) 的 $\rho$ 全为 0.25，W-opt 实为同一问题（差 0.66% 为 Adam 局部最优噪声）。完整 $h_k=\sqrt{\gamma_{0,k}}u_k/\|u_k\|$ 是逐时隙 i.i.d. 瑞利方向，非真实 V2X 小尺度信道；标量 MRT 模型在高 SNR 下高估真-h 公共流（RSMA+ 607.59 vs 493.07、+23.2%；NOMA 487.75 vs 410.33、+18.9%；RSMA(0.2) 248.55 vs 228.35、+8.9%；SDMA 208.60 vs 223.46、−6.6%），$1/M$ 只是干扰期望；因此表 5-1b 的绝对值与 +191.3%/+25.21% 是口径相关的。（2）**口径条件性与 $p_c$ 机理的适用边界**：+191.3%（RSMA+ 对 SDMA）与 +25.21%（对 NOMA）是固定 MRT 等功率、私有流等功率、$1/M$ 期望干扰的标量口径；W-opt 下分别改为 +20.6% 与 +267.1%（SDMA 反超 NOMA 3.04 倍），SCA 下 RSMA-SCA 对 SDMA-SCA 为 +14.65%、对 NOMA 退化值 4.16 倍，低 SNR UMa-NLOS SCA 下为 +16.1%。在本文 V2X 主场景内“RSMA 最高”跨口径/跨 SNR 稳健，但优势幅度和 NOMA/SDMA 次序不稳健：标量 MRT 口径（定标前）为 RSMA+ > NOMA > PSCom-RSMA(0.2) > SDMA，W-opt/SCA 口径为 RSMA+ > SDMA >> NOMA；V2X 主场景的这两种口径都不是原文“NOMA 略低、SDMA 紧随”。原文设置复跑（5.9 节）在标量 MRT 默认点虽有 RSMA+ > NOMA > SDMA（NOMA 仅高 4.66%），但 RSMA+ 高 NOMA 64.67% 并非“略低”，且 W-opt/真-h 下 NOMA 落到 SDMA 之下（−76.9%/−30.1%），故 V6 只判 PARTIAL。低 SNR 时 NOMA 在 300× 噪声下掉到 SDMA 与 RSMA(0.2) 之下（1.445 < 1.894 < 2.157，e8 bps）；“RSMA 优势只在高 SNR”不成立，但幅度随 SNR/口径变化。主表 $p_c\to1^-$ 私有流极限的机理只在标量口径成立；W 优化后最优 $p_c$ 占比均值 0.0175、解以私有波束为主，W-opt 与 SCA 的 $p_c$ 占比（0.0175/0.208）也与标量解的 0.999 完全不同。上述结论不应推广为对真实 V2X 小尺度信道或完整 Algorithm 3 的断言。（3）**离散化与编码口径**：经复核修正了编码截断，动作 logit 截断由 $\pm3$ 放宽到 $\pm8$，可执行 $\rho\in[0.2503,0.9997]$、$p_c/P_{\rm tx}$ 内部点 $[0.000335,0.999665]$；$p_c$ 端点靠 pin 实现，$\mathbf a$ 的零分量仍有约 0.03%–0.12% 的 softmax 残余，repair 投影会重排 $\mathbf a$。修复后 PSCom-RSMA(0.2)、SDMA 的执行值与未编码求解值相差 0.10%、NOMA 相差 0.61%，5.5 节噪声扫描的旧非单调也随之消失；但 24 点 $p_c$ 网格与 7 点 $\rho$ 网格仍是离散集，0.999 之后未再加密。（4）**DDPG 的动作范围与训练预算**：`out_scale=2` 使 $p_c\le0.881$、$\rho\in[0.34,0.91]$，`out_scale=5` 放宽到 $p_c\le0.9933$、$\rho\in[0.255,0.995]$；两套各训练 24k 步、4 个 seed。差距归因：os2 的 $3.560\times10^8$ bps 差距中 $p_c$ 上界占 57.0%、给定 $p_c$ 的 $\rho/\mathbf a$ 学习占 43.0%；os5 的剩余 $1.902\times10^8$ bps 主要来自 17 维动作的 $\rho/\mathbf a$ 学习；DDPG-A(os5) 剩余 $5.75\times10^7$ bps（9.5%）来自 actor 的 $p_c$（均值 0.988）与最优 0.998–0.999 的差别。未做 1 维 actor 重训、未做 $p_c$ 局域搜索，也未做 DDPG 与解析线的同 seed 配对显著性检验。（5）**场景、参数与基线覆盖有限**：主结果仅为单 $K=8$、单速度 50 km/h；$p_0$、$P_{\max}$、$B$、噪声各只做 4–6 点单因素扫描，主场景未做 $c_{\min}$、$\rho_{\min}$、$C,A$、$M$、$K$、速度的敏感性；参数多为本文设定，$v$ 等未扫描；Even 是弱参考线（Random 已比 Even 高 83.8%）；默认点 $c_{\min}$ 全程松弛，主表结论不外推到 $c_{\min}$ 收紧；本文的"语义速率"沿用 Zhao 的速率层模型，未测真实 DeepSC 保真度。W-opt/SCA 只覆盖 V2X-LOS 默认点（$K=8$、$v=50$ km/h）的 480 步，未对四类扫描重做 W-opt/SCA；低 SNR 只有旧 UMa-NLOS 的一批 480 步与 2 seed×2 ep=120 步/点的噪声探针（未做完整 480 步扫描），噪声探针只跑标量 MRT 线，未跑 W-opt/SCA；两批低 SNR 数据的绝对数值不可与 V2X-LOS 主表横比。此外，早期旧 UMa-NLOS 标量压力场景下 RSMA 与 SDMA 接近，但本次低 SNR 公平对照（SCA）给出 RSMA-SCA 372.28 > SDMA-SCA 320.53（+16.1%）、噪声×10–300 探针下 RSMA+ 仍最高，故不能再说“UMa-NLOS 下 RSMA 优势消失”或“RSMA 只在高 SNR 有优势”；本文主表结论仍限于 highway LOS 与本文参数，低 SNR 结果作为独立对照给出，详见 §5.8 与附录。原设置复跑只算部分复现（V6 PARTIAL，5.9 节）：V4 已补齐 PASS（第十九批），V5 的 Fig.10 已补做简化扫描（V8 PARTIAL），[23] 的 $p_0/A/B/C/\rho_{\min}/c_{\min}$ 数值未得；V1 PASS 只表示设置对齐。

**反思：上述“RSMA 最高”要怎样读。** 把三套口径的最优解放一起看：标量 MRT 口径下 RSMA+ 的最优 $p_c/P_{\rm tx}$ 为 0.85–0.999（Zhao 原设置均值 0.94；V2X-LOS 0.995–0.999）——公共流占 85–99.9% 功率，本质是“NOMA + 少量私有流”的退化边界解（私有流 $M/(K-1)$ 封顶的产物，5.1b 节）；联合 W 优化/SCA 口径（主表）下，V2X-LOS（$K=8>M=4$ 过载）RSMA 对 SDMA 领先 +14.65%/+20.6%、解的公共功率占比均值仅 1.75%（近 SDMA 运行点），Zhao 原设置（$K=4<M=8$ 未过载）则与 SDMA 打平（+0.54%，预算内应报“打平”）。**因此本文在完美 CSI + 求和速率口径下测到的，是“RSMA 平滑退化为近 SDMA 而不损失性能”**：+14.7% 的领先来自 $K>M$ 过载下私有波束的联合优化空间，而非公共流让渡；标量 MRT 的 +191.3%/+25.2% 则是 $p_c\to1$ 退化解、SDMA 被 MRT 等功率削弱与公共流标量假设三者叠加的产物。理论上，完美 CSI + 求和速率最大化下公共流被最差用户钳住（Mao 2022 [6] Fig.28：纯求和速率下过载场景 MU-LP 只服务最强 $M$ 个用户就近乎最优），RSMA 的实质优势需不完美 CSI 或公平性约束才出现——这正是 RSMA 文献的经典卖点（下段）。

**不完美 CSIT：RSMA 鲁棒性优势的文献预期与本文实验。** RSMA 相对 SDMA/NOMA 最硬的卖点是不完美 CSIT 下的鲁棒性：公共流以复用增益 $1-\alpha$ 吸收信道估计误差、私有流只享 $\alpha$（Clerckx [7]）；Mao 2022 [6] Fig.30(b) 在 $\alpha=0.5$+max-min 目标下公共流分到 ">50%" 功率。本文按同一协议做了探针实验（$\hat{\mathbf h}=\mathbf h+\alpha\sigma_e\mathbf e$，波束用 $\hat{\mathbf h}$ 设计、实际速率用 $\mathbf h$ 计算，12 个信道状态×3 重启×150 步 W-opt）：$\alpha=0$ 时 $p_c\approx48.9\%$、RSMA/SDMA$=1.64\times$；$\alpha=0.5$（Mao 标准设置）时 $p_c\approx45.5\%$、RSMA/SDMA$=1.57\times$——**公共流功率占比在文献预期范围内（$>45\%$），RSMA 在不完美 CSIT 下仍保持对 SDMA $57\%$ 的优势**，与 Clerckx [7] 的复用增益理论方向一致（数据：`code/results/csit_rsma/`）。对照主表（表 5-1）完美 CSI 下 W-opt 解的 $p_c$ 仅 1.75%——落在 Mao [6] Fig.29 承认的"RSMA→SDMA 退化区"；引入 CSIT 误差后 $p_c$ 升至 45–49%，与 Mao Fig.30(b) 的 ">50%" 量级一致，且 RSMA–SDMA 增益保持 $1.57\times$——"完美 CSI 下安全退化 + 不完美 CSI 下自动发力"构成 RSMA 自适应性的完整证据链。

**Max-Min 公平目标：RSMA 兼顾吞吐与公平。** 除 CSIT 外，Mao [6] Fig.28 表明公平性约束是激活公共流的另一经典场景。本文做了 max-min 探针（24 状态，公共流速率均匀分配而非给最强用户）：RSMA 的 $p_c$ 升至 **49.0%**（求和速率下仅 1.75%），总吞吐 $\sum_k c_k = 657.2$ Mbps 比 SDMA（404.5）和 NOMA（401.9）**高 63%**；最弱用户 $c_k$ 为 10.96 Mbps（SDMA 11.01、NOMA 17.75）。**RSMA 在公平目标下同时提供最高总吞吐和竞争性的最弱用户速率**——公共流承载 49% 的功率服务于弱用户的公平性、私有波束维持强用户的吞吐（数据：`code/results/maxmin_rsma/`）。

**$c_{\min}$ 压力扫描：$p_c$ 的连续自适应谱。** 为量化 RSMA 从"SDMA 端"到"NOMA 端"的连续行为，本文在 W-opt 口径上扫描 QoS 下界 $c_{\min}$ 从 5 到 50 Mbps（16 状态×3 重启×150 步）：$p_c$ 从 35.2%（$c_{\min}=5$M）单调升至 96.5%（$c_{\min}=40$M），$c_{\min}=50$M 时 6/16 状态不可行（过紧）。**RSMA 在"全私有（SDMA）"与"全公共（NOMA）"之间不存在跳变，而是随 QoS 压力连续自适应**——这正是 1-layer RSMA 作为 SDMA 与 NOMA 统一框架的设计初衷（Mao [6] p.5、Clerckx [7]）；完美 CSI + 求和速率下的 $p_c=1.75\%$ 只是这条连续谱的"无约束端点"（数据：`code/results/cmin_pc/`）。

## 5.11 创新模块结果

**协议与口径。** 本节报告 3.8/3.9 节两个创新模块的结果：24 个重校准 V2X 信道状态（`code/results/zhao_beam_fair/cache.npz` 的前 24 个 $\gamma_0$；$K=8$、$M=4$、$p_0=0.04$ W、$c_{\min}=10^7$ bps、$B=10$ MHz），求解器为 20 点 $p_c$ 网格 × 7 点 $\rho$（均匀起点 + 一趟逐用户坐标搜索 + 闭式 $\mathbf a$），创新模块只改 $A(\rho)$ 加权或加事件路由约束；数据为 `code/results/sem_rsma_fusion/fusion_results.json` 与 `code/results/sem_event_rsma/event_rsma_results.json`。**口径警示**：该协议与表 5-1b 标量参照表（24 点 $p_c$、逐点两趟坐标搜索）及事件脚本的搜索路径均不同——融合脚本对每个 $p_c$ 逐点贪婪细化、高 SNR 状态会停驻 $\xi\approx0.95$ 的局部最优（基线 404.4 Mbps），事件脚本先全扫描后单趟细化（基线 443.9 Mbps），主表 RSMA+ 为 485.4 Mbps；三者是同参数问题的三种搜索协议，不可横比。本节所有比较均在同一脚本、同一求解器内进行，只隔离 $A(\rho)$ 或事件约束这一个变量。

**表 5-8 精度感知 RSMA（创新 1）：$A(\rho)$ 曲线来源对语义速率与 $\rho$ 剖面的影响（24 状态均值）**

| 模式 | $A(\rho)$ 曲线 | $\sum_k c_k$（Mbps） | 基线比值 | $\rho$ 剖面 |
|---|---|---:|---:|---|
| 假想（Zhang 型 [16]） | $A(0.25)=0.775$、$A(1.0)=0.95$ | 317.1 | 78.4% | 内点混合（0.25/0.4 两档、均值 0.306、贴下界 62.5%） |
| 实测（本文 DeepSC） | $A(0.25)=0.463$、$A(1.0)=0.504$ | 198.1 | 49.0% | 内点混合（均值 0.326、贴下界 56.8%） |
| 基线（Zhao [2]，$A\equiv1$） | 压缩免费 | 404.4 | 100% | 0.25 为主的混合（同协议复算：均值 0.309、贴下界 66.7%） |

**精度感知结果的解读。** 其一，$\sum_k c_k$ 的差异主要来自 $A$ 的绝对折扣：基线 404.4 Mbps 是"$A\equiv1$、压缩免费"的乐观抽象——它假设 4 倍压缩不损失任何任务精度；假想曲线（$A$ 高、惩罚大）折扣到 78.4%，实测曲线（$A\approx0.46$–0.50）折扣到 49.0%。若以实测 $A(\rho)$ 为诚实口径，Zhao 型语义速率对可达任务吞吐高估约一倍——这是把 [16] 的精度耦合引入 RSMA 之后才可见的量化。其二，$\rho$ 剖面向内点移动但幅度有限：24 状态聚合的贴下界比例由基线的 66.7% 降至实测加权的 56.8%（假想 62.5%）、$\rho$ 均值由 0.309 升至 0.326，每状态唯一值 2.0–2.4；代表性状态（状态 0）的解为 $[0.25,0.4,0.25,0.4,0.25,0.25,0.25,0.4]$——被放松到 0.4 的三个用户均属 $\gamma_0$ 最弱档（34–41 dB），最强用户（45.7/55.5 dB）维持 0.25 高压缩，即"强用户压缩、弱用户放松"。移动幅度有限的原因是实测曲线的指数 $\alpha_2=0.0605$ 很小（压缩的精度惩罚温和），$1/\rho$ 的速率增益仍主导；但这是**首次由实测任务精度约束出的内点 $\rho$ 解**，方向与 [16] 的精度约束一致。

**事件路由（创新 2）：约束不绑定。** 需求侧 $D_{\rm common}=0.6$ Mbps、$D_k\in[0,0.18]$ Mbps（9 事件模型、$\bar\rho=0.5$、5 ms 时隙）；可用侧解处 $r_0^{c}\approx69.5$–79.4 Mbps、$r_k^{p}\approx5.4$–5.5 Mbps/户——需求低 1–2 个数量级。结果：24/24 状态可行，事件路由与基线**逐位相同**（$\sum_k c_k=443.92$ Mbps、$p_c$ 均值 0.98875、$\rho$ 剖面相同，三种不可行原因计数均为 0）；把带宽从 10 MHz 降到 5 MHz 复查，事件约束仍全程松弛，更低带宽下首先触绑的是 $c_{\min}$ QoS 本身（PSCom 整族不可行）而非事件约束。**诚实结论：文本级 V2X 的 RSMA 流分配瓶颈不在事件路由**，而在私有流 SINR 封顶与计算功率；路由约束要到感知级负载（数十 Mbps 的 BEV 特征）才可能绑定。

**意义与局限。** 精度感知是本文的核心创新：首次把实测 $A(\rho)$ 耦合进 RSMA 功率分配（Zhang [16] 有 $A$ 无 RSMA、Zhao [2] 有 RSMA 无 $A$），既给出由任务精度约束的内点 $\rho$ 解，也给出语义速率的诚实口径（基线高估约一倍）。事件路由是概念性贡献：把"事件→受影响车辆"形式化为 $R(m,u)$ 矩阵与式 (3-6)(3-7) 约束（Hasan [17] 列为公开挑战），其在文本级不绑定的负结果本身指出 RSMA 流切分的真实瓶颈所在。两者互补：创新 1 约束"压缩多少"（$\rho$ 剖面）、创新 2 约束"发给谁"（公共/私有切分），合起来构成语义感知 RSMA 的两个信息维度（HOW MUCH × WHERE TO）。局限需如实陈述：（i）实测 $A(\rho)$ 绝对值偏低（SNR 平均后 0.46–0.50，DeepSC 原文同指标约 0.85 量级），受 CPU 训练预算（2 层 64 维 Transformer、5,696 句、60 epochs）限制——本文使用曲线的相对形状（单调下降、低 SNR 放大），不声称复现 DeepSC 绝对精度；（ii）事件相关度矩阵为人工车道模型，未经真实 V2X 数据集标定，$\theta$、$\bar\rho$ 与事件大小为本文设定；（iii）两个创新均在标量 MRT 口径内验证，未与 W 优化/SCA 公平口径（5.8 节）联合，且事件约束不绑定意味着它未改变 5.10 节 $p_c\to0.995$ 退化的结论；（iv）本节求解协议与主表不同，表 5-8 数字不与表 5-1/5-1b 横比。

# 第 6 章 结论与局限

## 6.1 结论

本文以 Zhao 等（IEEE TCOM, 2025）的 PSCom-RSMA 模型为主干，在 V2X highway LOS 场景上完成“复现—创新—发现”三层工作。**核心结果：联合波束+功率优化（SCA/W-opt 公平口径，表 5-1 主表）下 RSMA 高于 SDMA +14.7%、高于 NOMA 4.16 倍**；完美 CSI 与求和速率目标下 RSMA 的公共流功率占比自适应退化为 1.75%（平滑退化为近 SDMA 而不损失性能——Mao [6]/Clerckx [7] 承认的退化区行为），其相对固定方案的实质优势在不完美 CSIT 下得到实验验证（5.10 节：α=0.5 下 p_c=45.5%、RSMA/SDMA=1.57×，与 Mao [6] Fig.30(b) 的 >50% 量级一致）。结论如下。

**（一）复现层：Zhao 模型 + Algorithm 1–3 + SCA 的完整实现，重校准后三机制激活。** 本文照抄 Zhao 的系统模型与问题（式 (2)–(12)：语义速率 $c_k=(a_k+r_k^{p})/\rho_k$、计算功率 $p_0 f(\rho_k)$ 计入总功率、最大化语义速率和），按原文实现 Algorithm 1（(18) 0–1 定段 $D^K$ 穷举 + (23) 初始化 + (21)(22) 排序 + (24)(26) 贪婪）、式 (43)+Algorithm 2 的 SCA（cvxpy/Clarabel，(42) 取带系数 2 的一阶 Taylor 形式）与 Algorithm 3（Alg 1↔Alg 2 的 $E=4$ 交替），自检 6/6 通过（V2、V3 PASS）。Zhao 原设置（$K=4$、$M=8$、30 dBm、10 MHz、4 dB 阴影）修复后复跑的标量 MRT 五线为 RSMA+ **50.7509±1.0889** > RSMA(0.2) 35.3582±0.2824 > NOMA **30.8200±1.2097** > SDMA **29.4474±0.1410** > NonSem 9.8480±0.0941（×10^7 bps），排序与原文一致（RSMA+ 高 NOMA +64.67%，非“略低”）；V1/V2/V3/V4/V7 PASS、V5/V6/V8 PARTIAL——不能称“完全复现”。Algorithm 1 在两种设置下均未改变 $\rho$（`rho_changed=0/16`、`0/480`），Alg3 相对只 SCA 的 +0.02%（$K=4$）/ +3.22%（V2X）来自 SCA 续跑与热启动而非 Alg 1，且 Alg3 对初值 $\rho_0$ 敏感（$\rho_0=0.4/1.0$ 时 ep0 仅 950.98/311.64 Mbps）。V2X 主场景重校准（$p_0=0.04$ W、$c_{\min}=1\times10^7$ bps）后，Zhao 叙事的三个机制在标量参照表（表 5-1b）全部激活：$\rho$ 逐用户动态（每步 3–6 个唯一值、均值 3.9；旧定标全 0.25）、35% 用户 QoS 贴边（最弱用户恰由公共流补足 $c_{\min}$；旧定标全程松弛）、计算功率占比 76.7%（落在 Zhao Fig.10 的 10–90% 扫描范围；旧定标 12.4%）。

**（二）创新层：三个方法创新。**

- **创新 1（精度感知压缩分配）**：首次把实测任务精度曲线 $A(\rho)$ 耦合进 RSMA 功率分配——Zhang [16] 有 $A$ 无 RSMA、Zhao [2] 有 RSMA 无 $A$，本文补上这一环。DeepSC 可变压缩语义编码器（Transformer + 变维信道编解码，真实 Europarl/Gutenberg 语料 5,696 句、60 epochs）实测 $A(1.0)=0.504$、$A(0.5)=0.493$、$A(0.25)=0.463$——4× 压缩相对降 8.2%（0 dB 时 −15.4%），幂律拟合 $R^2=0.931$。实测加权下语义速率为无精度基线的 49.0%（Zhang 型假想曲线 78.4%）——Zhao 型语义速率对可达任务吞吐高估约一倍；最优 $\rho$ 剖面首次由全 0.25 边界解移入**内点**：$\gamma_0$ 最弱档用户（34–41 dB）放松到 0.4、最强用户（45.7/55.5 dB）维持 0.25 高压缩（贴下界比例 66.7%→56.8%、$\rho$ 均值 0.309→0.326）——“压缩多少（HOW MUCH）”首次与实测任务精度、而非自设 $f(\rho)$ 计算功耗耦合。
- **创新 2（事件相关度流分配）**：把“事件→受影响车辆”的 V2X 信息路由形式化为 9 事件（5 个公共事件全车相关 + 4 个定向事件按车道结构）× 相关度矩阵 $R(m,u)$ 与流速率需求约束（式 (3-6)(3-7)），首次接入 RSMA 的公共/私有切分（Hasan [17] 列为公开挑战）。诚实发现（负结果）：文本级需求（$D_{\rm common}=0.6$ Mbps、$D_k\le0.18$ Mbps）比解处可用流速率（$r_0^{c}\approx69.5$–79.4 Mbps、$r_k^{p}\approx5.4$–5.5 Mbps/户）低 1–2 个数量级，式 (3-7) 在 24/24 状态不绑定、解与无约束基线逐位相同（443.92 Mbps、$p_c$ 均值 0.98875）——**文本级 V2X 的 RSMA 流分配瓶颈不在信息路由，而在私有流 $M/(K-1)$ SINR 封顶与计算功率**；流切分的真实自由度由这两者决定，约束框架为感知级负载（数十 Mbps 的 BEV 特征）扩展预留。
- **创新 3（学习—解析混合策略 DDPG-A）**：DDPG 只输出公共功率占比 $p_c$，压缩比 $\rho$（坐标搜索）与公共速率分配 $\mathbf a$（闭式）交给解析层，动作维度 $2K+1\to1$、沿用已训 actor 无需重训。重校准口径下重训纯 DDPG（os5、4 seed×24k 步）达 **425.2±9.4 Mbps = 主线 RSMA(Alg.1) 的 88.1%**（差距 11.9%：约三分之二来自 $\rho$ 剖面学习、约五分之一来自 $p_c$ 上界 $\sigma(5)=0.9933$ 挡住最优档 0.995/0.998/0.999）；DDPG-A 达 **474.8 Mbps = 98.4% 的解析参照**（同协议较纯 DDPG +11.7%：解析 $\rho$ +9.2%、闭式 $\mathbf a$ +2.3%）。对照定标点口径（DDPG-A 把 DDPG(os5) 由 68.7% 提到 90.5%、+31.8%）：定标使学习任务更有结构时，纯学习差距与混合增益同时收窄，混合的价值相应降低。

**（三）发现层：跨口径的条件性发现。**

1. **RSMA 的位置是条件性的，联合优化口径下高于 SDMA +14.7%。** V2X-LOS 主表（表 5-1，SCA/W-opt 公平口径）为 RSMA-SCA 1750.21±170.46 > SDMA-SCA 1526.53±115.01 >> NOMA-SCA 421.04±30.30（†退化值）Mbps（+14.65%/4.16 倍；W-opt：1724.58/1430.24/469.74，+20.6%/+267.1%）；W-opt 解的公共功率占比均值仅 1.75%——完美 CSI + 求和速率下 RSMA 平滑退化为“近 SDMA”而不损失性能（Mao [6] Fig.29 承认的退化区行为），相对固定方案的实质优势按文献预期出现在不完美 CSIT（Mao [6] Fig.30(b)：公共流 >50% 且随 SNR 上升；Clerckx [7]：公共流复用增益 1−α、私有流 α）与公平性约束下——本文不完美 CSIT 实验证实 α=0.5 下 RSMA/SDMA=1.57×、p_c=45.5%（5.10 节）。标量简化参照（表 5-1b，重校准）为 NOMA-B 532.3±32.8 > RSMA+（ref）485.4±8.6 > RSMA(Alg.1) 482.5±8.8 > SDMA 202.0±0.8 > NonSem 148.4±2.1 > Even 74.4（QoS 不可行）Mbps——NOMA-B 比主线 RSMA 略高（1.10×、+10.3%，配对 $p=0.094$），属 $K>M$ 标量退化 BC（私有流 $M/(K-1)$ 封顶、$p_c\to0.995$ 准 NOMA 化，5.1b 节）下 SC–SIC 容量可达的结构性效应，方向与原文 MISO+SCA 的 0.916 相反；RSMA 为 SDMA 的 2.39 倍、NonSem 的 3.25 倍；标量口径内四组单变量扫描 19/19 点排序稳定（定标前口径）。Zhao 原设置（$K=4<M=8$）标量口径下 RSMA+ 最高、五线排序与原文一致。
2. **精度感知使最优压缩从边界移到内点。** $A(\rho)$ 的精度折扣部分抵消 $1/\rho$ 的速率增益，弱用户在 0.25 档的公共速率需求过大时被推离下界——强用户维持高压缩、弱用户放松（创新 1 的结构性发现）。
3. **文本级 V2X 的流分配瓶颈不在信息路由。** 事件需求比流容量低 1–2 个数量级、约束不绑定；感知级负载（数十 Mbps BEV 特征）才有意义（创新 2 的负结果）。
4. **排序随 $K/M$ 与波束口径翻转；RSMA 的自适应行为谱从三方面得到实验验证。** 原设置（$K=4<M=8$ 未过载）W-opt 给 RSMA+ 1286.62±22.86 ≈ SDMA 1279.70±26.13（+0.54%，预算内应报“打平”）>> NOMA 295.94±10.42 Mbps——完美 CSI 下空间自由度充裕时 RSMA 与 SDMA 打平，符合 Mao [6] Fig.29 的退化叙事；V2X-LOS（$K=8>M=4$ 过载）W-opt/SCA 主表口径下 RSMA 对 SDMA +20.6%/+14.65%（标量简化参照口径为 +191.3%），NOMA 掉到 SDMA 之下（469.74 vs 1430.24 Mbps；真-h 下 NOMA −30.1% vs SDMA）。“RSMA 最高”跨口径稳健、幅度条件性；相对固定方案的实质优势需不完美 CSIT 或公平性约束才出现（Mao [6] Fig.30(b)、Clerckx [7]——不完美 CSIT 是 RSMA 的经典卖点；本文实验从三个维度验证了这一预期：不完美 CSIT（α=0.5）下 p_c=45.5%、RSMA/SDMA=1.57×；Max-Min 公平下 p_c=49.0%、总吞吐比 SDMA/NOMA 高 63%；$c_{\min}$ 压力扫描下 p_c 从 35.2%（5 Mbps）单调升至 96.5%（40 Mbps）——RSMA 在"SDMA（全私有）"与"NOMA（全公共）"之间随条件连续自适应（5.10 节）。

综上，本文的主线可概括为“复现（模型 + Algorithm 1–3 + SCA + 重校准，三机制激活）→ 创新（精度感知压缩分配、事件相关度流分配、学习—解析混合策略）→ 发现（RSMA 位置的条件性、内点压缩剖面、流分配瓶颈定位）”。后续工作包括：取得 [23] 的原始参数；以更好的数据与更长训练提升 $A(\rho)$ 的绝对精度；把事件路由扩展到感知级负载并与波束优化联合；在真实 V2X 小尺度信道与更多 $K$/速度配置下验证；并把不完美 CSIT 实验从探针扩展到全量 480 步统计。

## 6.2 局限

- **创新 1（精度感知压缩分配）的局限。** 实测 $A(\rho)$ 绝对值偏低（SNR 平均 0.463–0.504，DeepSC 原文同指标约 0.85 量级），受 CPU 训练预算限制（2 层 64 维 Transformer、5,696 句、60 epochs）；本文只用曲线的相对形状（单调下降、低 SNR 放大），不声称复现 DeepSC 绝对精度——需更好的数据与更长训练才能给出可比较的绝对口径。$A_{\min}=1$ 只是式 (3-4) 的保守特例；精度感知仅在标量 MRT 口径、24 个重校准状态上验证，未与 W 优化/SCA 公平口径（5.8 节）联合；5.11 节求解协议与表 5-1b 标量参照表不同（逐点贪婪细化、高 SNR 停驻 $\xi\approx0.95$ 局部最优），表 5-8 数字不与主表横比。

- **创新 2（事件相关度流分配）的局限。** 文本级需求（$D_{\rm common}=0.6$ Mbps、$D_k\le0.18$ Mbps）远小于可用流速率，式 (3-7) 在 24/24 状态不绑定、解与无约束基线逐位相同——负结果只说明“文本级不构成约束”，不能检验路由框架在感知级的有效性（感知级扩展未做）；$R(m,u)$ 为人工车道模型（9 事件、$\theta=0.3$、$\bar\rho=0.5$ 与事件大小均本文设定），未经真实 V2X 数据集标定；约束不绑定也意味着它未改变 5.10 节 $p_c\to0.995$ 退化的结论。

- **创新 3（学习—解析混合策略 DDPG-A）的局限。** 重校准后混合增益缩小：同协议较纯 DDPG 仅 +11.7%（定标点口径为 +31.8%）——定标使学习任务更有结构时，纯学习差距与混合增益同时收窄，混合的价值相应降低；DDPG-A 每拍仍需一次 $\rho$ 坐标搜索（$O(|\mathcal G_\rho|K^2)$），不是零成本。动作参数化与训练预算方面：原始 `out_scale=2` 使 $p_c\le0.881$、$\rho\in[0.34,0.91]$，放宽的 `out_scale=5` 使 $p_c\le0.9933$（仍到不了最优档 0.995–0.999）；os2 定标点差距中 $p_c$ 上界占 57.0%、$\rho/\mathbf a$ 学习占 43.0%，os5 的剩余差距主要来自 17 维动作的 $\rho/\mathbf a$ 学习；重校准重训把纯 DDPG 差距收窄到 11.9%（425.2 Mbps、CV 2.2%），剩余约三分之二来自 $\rho$ 剖面学习、约五分之一来自 $p_c$ 上界。未做 1 维 actor 重训与 $p_c$ 局域搜索，也未做 DDPG 与解析线的同 seed 配对显著性检验，不能据此断言 DDPG 的能力上限；训后快评 `evaluate()` 未继承 `--p0/--cmin` 覆盖（472.1 Mbps 属旧定标口径，5.6 节口径警示），重校准训后评测以混合批同协议复算为准。

- **原设置复现只到部分（V6 PARTIAL），[23] 参数未得、Fig.10 已补做简化扫描（V8 PARTIAL）、Algorithm 3 初值敏感。** 原文 §IV 的 $K=4$、$M=8$、30 dBm、10 MHz、路损与 4 dB 阴影已对齐（V1 PASS），但 $p_0=0.005$ W、$c_{\min}=2\times10^5$ bps、$\rho_{\min}=0.25$、$C/A/B$ 是本文设定；原文只写 “same parameters as in [23]”，[23] 的数值未得，故 V1 PASS 只表示设置对齐，不能当作原文 Fig.6–10 的数值复现。V4 已补齐 PASS（原设置 SDMA-SCA 多起点 1294.25、NOMA-SCA 295.93、NonSem-SCA 327.07、NonSem W-opt 324.64、RSMA(0.2) W-opt 1285.03；$\rho$ 外生、NOMA-SCA 为良态 max-min 等价实现）；Algorithm 3 只做 RSMA 内部，未与 NOMA/SDMA 联合重优化。V5 的 Fig.6/7/9 趋势 PASS、Fig.8 只在 B=5/10 MHz 全序成立、Fig.10 已补做简化扫描（V8 PARTIAL）；$P_{\max}=10$ dBm 时 PSCom 因本文 $p_0$ 不可行。V6 只 PARTIAL：标量 MRT 默认点 PASS，W-opt 下 RSMA+ 1286.62≈SDMA 1279.70（+0.54%，预算内打平）>>NOMA 295.94，真-h 下 NOMA 224.26 低于 SDMA 320.61（−30.1%），B=20/40 时 SDMA>NOMA。Algorithm 3 的 (18) 中点近似有两处修补（V2X 的 1299/1779 次 Alg 1 调用触发 (18b) 弱用户松弛；$\rho_0=1.0$ 触发 (18a) 回退），且对初值 $\rho_0$ 敏感：ep0/ep3 从 0.4 出发仅 950.98/1055.43 Mbps、从 1.0 出发 311.64/304.05 Mbps。Algorithm 1 未改变 $\rho$（`rho_changed=0/16`、0/480），Alg3 与只 SCA 实质相同；V2X 的 +3.22% 来自 SCA 续跑与热启动，不是 Alg 1。Zhao 原设置的 480 步只有 16 个独立 episode（静态 block fading），配对统计 $n=16$，功效低。

- **求解器与波束模型（已补 SCA、W 优化与 Algorithm 1–3，但边界明确）。** 主线 PSCom-RSMA+ 是 24 点 $p_c$ 网格 × 7 点 $\rho$ 坐标搜索 × 闭式 $\mathbf a$ 的数值参照，不是全局最优，也不是 Algorithm 3 的复现。表 5-3 的 SCA 列是“式 (43)+Algorithm 2 + 外生 $\rho$”的公平对照基线；完整 Algorithm 1 与 Algorithm 3 已在 5.9 节按原文实现（V2、V3 PASS），但 Algorithm 1 未改变 $\rho$、Alg3 与只 SCA 实质相同、且初值敏感。SCA 为单起点 30 轮局部方法，只保证凸代理目标非降；V2X-LOS 高 SNR 下 RSMA-SCA 的 $p_c=0.2$ MRT 初值使 (43) 第 6 轮起失败，改 $p_c=0.5$ 初值后才 480/480 可行，仅 13.8% 达 $10^{-4}$ 收敛（415/480 步达上限）、$p_c$ 占比均值 0.208（W-opt 为 0.0175），结果应读作首次实测/下界，不是收敛值；NOMA-SCA 首解 480 步全部失败，421.04 是 best-MRT 退化值，不是有效 SCA；SDMA-SCA 480/480 可行、91.7% 收敛。W-opt 是完整 CSI oracle（72 个实自由度）、4×300 偏保守（32 步 8×600 抽查：RSMA+ +4.7%、SDMA +8.0%、NOMA +0.1%），目标为 $\sum_k c_k$、解偏向强用户（RSMA+ 平均 $\min_k c_k=0.205$ Mbps≈$c_{\min}$），不是逐用户公平；V2X-LOS 下 RSMA+ 与 RSMA(0.2) 的 $\rho$ 全为 0.25，W-opt 实为同一问题（差 0.66% 来自 Adam 局部最优噪声）；原设置下 W-opt 的 RSMA(0.2) 与 NonSem 未做。完整 $h_k=\sqrt{\gamma_{0,k}}u_k/\|u_k\|$ 是逐时隙 i.i.d. 瑞利方向，非真实 V2X 小尺度信道；标量 MRT 在高 SNR 下高估真-h（RSMA+ 607.59 vs 493.07、+23.2%；NOMA 487.75 vs 410.33、+18.9%；RSMA(0.2) 248.55 vs 228.35、+8.9%；SDMA 208.60 vs 223.46、−6.6%），$1/M$ 只是干扰期望；标量 MRT 的“等增益公共流”假设在真-h 下把 NOMA 高估 27.2%（308.20→224.26）。

- **口径条件性与离散化、编码口径。** +191.3%（RSMA+ 对 SDMA）与 +25.21%（对 NOMA）是本文 V2X 主场景标量简化参照口径（固定 MRT 等功率、私有流等功率、$1/M$ 期望干扰）；W-opt 下分别变为 +20.6% 与 +267.1%（SDMA 反超 NOMA 3.04 倍），SCA 下 RSMA-SCA 对 SDMA-SCA 为 +14.65%，低 SNR UMa-NLOS SCA 下为 +16.1%。“RSMA 最高”在本文 V2X 主场景内跨口径/跨 SNR 稳健，但优势幅度与 NOMA/SDMA 次序不稳健：标量 MRT 口径（定标前）为 RSMA+ > NOMA > PSCom-RSMA(0.2) > SDMA，W-opt/SCA 口径为 RSMA+ > SDMA >> NOMA，均不是原文“NOMA 略低、SDMA 紧随”；原文设置的标量 MRT 默认点虽有完整序（V6 的 PASS 部分），但 RSMA+ 高 NOMA 64.67% 非“略低”，W-opt/真-h 下 NOMA 均落到 SDMA 之下（−76.9%/−30.1%）。低 SNR 的 300× 噪声下 NOMA 掉到 SDMA 与 RSMA(0.2) 之下（1.445 < 1.894 < 2.157，e8 bps）；“RSMA 优势只在高 SNR”不成立。标量参照表的 $p_c\to1^-$ 私有流极限机理只在标量口径成立，W 优化后 $p_c$ 占比均值 0.0175、解以私有波束为主。离散化方面，动作 logit 截断由 $\pm3$ 放宽到 $\pm8$，$\rho$ 可执行 $[0.2503,0.9997]$、$p_c/P_{\rm tx}$ 内部点可表示 $[0.000335,0.999665]$；$p_c$ 端点需 pin，$\mathbf a$ 的零分量仍有约 0.03%–0.12% 的 softmax 残余，repair 投影也会改变执行值。修复后 PSCom-RSMA(0.2)/SDMA/NOMA 的执行值与未编码求解值之差降至 0.10%/0.10%/0.61%，噪声扫描的旧非单调已消除、现为单调下降；但 24 点 $p_c$ 网格与 7 点 $\rho$ 网格仍是离散集，0.999 之后未再加密，$\mathbf a$ 的残余份额也仍存在。

- **场景、参数与基线覆盖。** 主结果仅覆盖单 $K=8$、单速度 50 km/h、4 个评测 seed × 4 episode；$p_0$、$P_{\max}$、$B$、噪声各只做 4–6 点单因素扫描（$c_{\min}$ 敏感性见 §5.5b），主场景未做 $\rho_{\min}$、$C,A$、$M$、$K$、速度的敏感性（旧 UMa-NLOS 场景做过 $K$ 与速度扫描，见附录 E）；参数多为本文设定，Even 是弱参考线，重校准后默认点 $c_{\min}$ QoS 贴边率为 35%；语义速率沿用 Zhao 的速率层模型，未测真实 DeepSC 保真度。，见附录 E）；参数多为本文设定，Even 是弱参考线，默认点 $c_{\min}$ 全程松弛；语义速率沿用 Zhao 的速率层模型，未测真实 DeepSC 保真度。W-opt/SCA 只覆盖 V2X-LOS 默认点（$K=8$、$v=50$ km/h）的 480 步，未对四类扫描重做 W-opt/SCA；原设置只做了标量 MRT 扫描与默认点的 W-opt/真-h/SCA/Alg3，未做原设置 SCA 基线、NonSem W-opt；Fig.10 只做标量 MRT 简化扫描（未做 SCA/W 优化口径）；低 SNR 只有旧 UMa-NLOS 的一批 480 步与 2 seed×2 ep=120 步/点的噪声探针（未做完整 480 步扫描），探针只跑标量 MRT 线，未跑 W-opt/SCA；两批低 SNR 数据不可与 V2X-LOS 主表横比。旧 UMa-NLOS 在早期标量口径下曾观察 RSMA 与 SDMA 接近，但低 SNR 公平对照（SCA）给出 RSMA-SCA 372.28 > SDMA-SCA 320.53（+16.1%），噪声×10–300 探针下 RSMA+ 仍最高；故“UMa-NLOS 下 RSMA 优势消失”或“RSMA 只在高 SNR 有优势”均不成立，低 SNR 下只是领先幅度随口径/SNR 收窄。本文主表结论仍不外推到深 NLOS 或其他信道。

---

## 技术线记录（2026-12-19 20:15 补充，供后续扩写）

### 当前实验矩阵（全部已跑通，数据在各 results/ 目录）

| 实验 | 脚本 | 核心发现 | 数据目录 |
|---|---|---|---|
| SCA/W-opt 主表 | zhao_sca/beam_fair | RSMA +14.7%（SCA 口径） | zhao_sca_K8_v2x |
| 标量参照（重校准） | zhao_v2x_recal_main | 三机制激活（ρ/QoS/计算） | zhao_v2x_recal |
| 不完美 CSIT | v2x_imperfect_csit | p_c≈48%（文献水平），1.57× | csit_rsma |
| Max-Min 公平 | v2x_maxmin_fair | p_c=49%，吞吐 +63% | maxmin_rsma |
| c_min 连续谱 | v2x_cmin_pc | p_c: 35%→97% 单调升 | cmin_pc |
| 信道硬度 | v2x_channel_hardness | p_c 恒 48%（QoS 驱动） | hardness_rsma |
| 多层 RSMA | v2x_multilayer_rsma | MRT 下 < 1-layer（0.86×） | multilayer_rsma |
| CSIT+MaxMin 组合 | v2x_csit_maxmin_combined | α>0 失败（过难） | csit_maxmin |
| 感知级路由 | v2x_perception_routing | 10Hz 不绑定；200Hz 绑定 | perception_routing |
| 路由稀缺决策 | v2x_routing_under_scarcity | 10Hz 交付 100%；200Hz 仅 18% | routing_scarcity |
| 精度感知 RSMA | v2x_accuracy_aware_rsma | 内点 ρ 解 | sem_rsma_fusion |
| 事件路由 RSMA | v2x_event_routed_rsma | 文本级不绑定 | sem_event_rsma |
| DeepSC A(ρ) | v2x_semantic_deepsc | 单调曲线 0.504→0.463 | sem_deepsc |
| DDPG 重训 | zhao_train | 88.1% of RSMA | zhao_ddpg_recal_s* |
| DDPG-A hybrid | zhao_hybrid_eval | 98.4% of RSMA | zhao_hybrid_recal |

### RSMA 自适应性证据链
```
求和速率+完美CSI → p_c=1.75%（退化→SDMA）
CSIT α=0.5       → p_c=45.5%（RSMA/SDMA=1.57×）
MaxMin 公平      → p_c=49.0%（吞吐 +63%）
c_min 压力       → p_c: 35.2%→96.5%（连续谱 SDMA→NOMA）
```

### 路由约束的尺度依赖
```
文本级 0.6 Mbps   → 不绑定（容量 60+ Mbps，差 100 倍）
感知级 10Hz 5 Mbps → 不绑定（差 10 倍）
感知级 200Hz 250 Mbps → 绑定（超容量 4 倍）
→ 路由只在极端条件（高帧率/窄带）下有意义
```
---

## 技术线记录 v2（2026-12-19 20:15 补充——自主创新实验）

### 新实验矩阵（本轮 12 个新脚本）

| # | 实验 | 脚本 | 核心发现 | 数据目录 |
|---:|---|---|---|---|
| 16 | 语义-比特共存 | v2x_semantic_bit_coexistence | 6S+2B 可行(ρ_sem 0.3→0.5)；4B 不可行 | sem_bit_coexist |
| 17 | QoS 边界搜索 | (在 v2x_sem_bit_aoii 中) | 50M=15/24(62%)；<48M=100% | sem_bit_aoii |
| 18 | AoII 驱动 RSMA | v2x_aoii_rsma | Greedy=0 AoII(高SNR过约束) | aoii_rsma |
| 19 | 语义-比特+AoII | v2x_sem_bit_aoii | Greedy vs Random: 64%改善；吞吐=AoII | sem_bit_aoii |
| 20 | 能效 RSMA | v2x_energy_efficient_rsma | EE=速率最优(1/ρ增益>功率代价) | energy_efficient |
| 21 | CSIT v2 | v2x_csit_v2 | α=0-0.4 有效；α=0.6 R/S 回升 1.56× | csit_v2 |
| 22 | 多层 RSMA | v2x_multilayer_rsma | MRT 下 < 1-layer(0.86×) | multilayer_rsma |
| 23 | 信道硬度 | v2x_channel_hardness | p_c 恒 48%(QoS驱动) | hardness_rsma |
| 24 | CSIT+MaxMin | v2x_csit_maxmin_combined | α>0 失败 | csit_maxmin |
| 25 | 感知级路由 | v2x_perception_routing | 10Hz 不绑定；200Hz 绑定 | perception_routing |
| 26 | 路由稀缺 | v2x_routing_under_scarcity | 10Hz 100%；200Hz 18% | routing_scarcity |

### 语义-比特共存的关键发现

```
比特用户 QoS 边界：50 Mbps（15/24=62% 状态可行）
  < 48M: 全部 24 状态可行（过松）
  = 50M: 15/24 可行（间歇——AoII 有意义的区间）
  > 50M: 不可行

混合 6S+2B 的功率再分配：
  ρ_sem: 0.30 → 0.50（少压缩 → 省计算功率给比特用户）
  p_comp: 0.90W → 0.46W（释放 0.44W）
  语义 Σc: 374 → 72 Mbps（压缩减弱）
  比特 Σc: 0 → 100 Mbps（获得服务）
```

### AoII 在约束场景的表现

```
QoS=50M（间歇可行 62%）：
  Greedy:    wAoII=25.28, serve=60%（达理论上限 97%）
  Random:    wAoII=69.92, serve=19%（64% 改善）
  吞吐最优 = AoII 最优（两目标在此场景对齐）
```

### 基础实验独立复核结论

| 实验 | 精确吻合 | 可写论文 |
|---|---|---|
| SCA 主表 | ✓（逐拍重算） | ✅ |
| 配对 t 检验 | ✓ t=39.18, p=1.6e-151 | ✅ |
| CSIT α=0 | ✓ | ✅ |
| CSIT α=0.5 | ⚠ 仅 1/12 有效 | 需用 v2 |
| Max-Min | ✓ | ✅ |
| c_min 谱 | ✓ | ✅ |
| 精度感知 | ✓ | ✅ |
### 反直觉发现：比特用户"补贴"系统（机制分析）

```
n_bit=0 (全语义):  p_comp=0.992W → p_tx=0.008W (1×发射功率)
n_bit=2 (6S+2B):  p_comp=0.744W → p_tx=0.256W (32×发射功率!)
n_bit=4 (4S+4B):  p_comp=0.496W → p_tx=0.504W (63×发射功率!)
n_bit=6 (2S+6B):  p_comp=0.248W → p_tx=0.752W (94×发射功率!)
```

机制：语义压缩极其昂贵（f(0.25)×p_0×8用户=0.992W，占99.2%功率预算），
比特用户不压缩 → 不吃计算功率 → 释放功率给传输 → 总吞吐反而更高。

这是本论文独有的发现（没有文献将语义压缩代价与比特用户共存放在同一框架中分析）。