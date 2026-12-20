# 20 - Zhao 2024 JCCPG（概率图语义通信的联合通信-计算设计）复现规格

> 文献：Z. Zhao, Z. Yang, X. Gan, Q.-V. Pham, C. Huang, W. Xu, Z. Zhang,
> *A Joint Communication and Computation Design for Semantic Wireless Communication with Probability Graph*,
> 2024（Zotero：`语义通信-RSMA-V2X-LLM-DRL/semantic/Other/…Probability gr.pdf`，12 页）。
> 本文件按原论文方程逐条记下模型，再写我们的复现实现与假设。
> 代码：`code/scripts/v2x_pg_repro.py`；结果：`code/results/v2x_pg_repro/results.json`。

## 0. 一句话

单 BS—单用户，文本→知识图谱（三元组）→用**共享概率图**做多轮比较、把可推出来的关系省略掉（只传 head/tail），
省通信但增加计算；优化**发射功率 p** 与**被省略关系数 E** 使总能耗最小。本文按原论文的 (17)–(24)、(38)、Algorithm 1 复现，
四个扫描（M / B / T / e1-e2）与原论文 Fig.8–11 的定性趋势一致。

## 1. 概率图模型（原论文 §II-A）

- 样本集 $\mathcal T=\{T_1,\dots,T_N\}$；第 $n$ 条文本的知识图谱 $\mathcal G_n=\{\varepsilon_1^n,\dots,\varepsilon_M^n\}$，
  三元组 $\varepsilon_m^n=(h_m^n,r_m^n,t_m^n)$（head, relation, tail）——式 (1)–(3)。
- 共享概率图 $\mathcal G=\{\delta_1,\dots,\delta_S\}$，**四元组**
  $$\delta_s=\big(h_s,\{(r_s^1,N_s^1),\dots,(r_s^I,N_s^I)\},t_s\big),\tag{5}$$
  $N_s^i$ 是「三元组 $(h_s,r_s^i,t_s)$ 在哪些样本里成立」的样本号集合（式 (5)）。
- 关系概率 $p(h_s,r_s^i,t_s)$ 由这些频次得到（"a quadruple with relational probability"）。

## 2. 概率图压缩：多轮比较（§II-B，Fig.5–7）

- **第 1 轮**（无先验）：若在 $\mathcal G$ 中存在 $\delta_s$ 使 $h_j=h_s,t_j=t_s$，且 $r_j$ 存在于该 $\delta_s$ 的关系集、
  并且其关系概率是 $P_s$ 中最大的 → 可**省略关系** $r_j$（只发 head/tail）；否则整个三元组照发。
- **第 2 轮**：用第 1 轮略掉的三元组 $O_1$ 作为条件，算一维条件概率 $p_1^{(1)}(\cdot|\epsilon_b)$，构造概率矩阵
  $P^1_{\delta_a}$（式 (14)），每行取最大 → 省略；一轮内迭代多个 cycle（每 cycle 更新 $G_1,O_1$）直到无可省。
- **第 3 轮**：二维条件概率；依此类推。**只考虑前两轮**（式 (18) 的 $q_1,\dots,q_N$）。
- **省略比例 $q_n$ 的统计定义**（式 (18)）：$q_1$=第 1 轮可省略数 / 全部三元组；$q_2$=第 2 轮首 cycle 可省略数 / 未省三元组数；…
- **$E_n$ 递归**（式 (19)）：$E_1=Mq_1,\ E_2=(M-E_1)q_2,\ \dots,\ E_N=(M-\sum_{n<N}E_n)q_N$。

## 3. 计算负载 $l(E)$ 与分段线性（§II-C、§III，Fig.7、式 (20)）

逐轮平均每次省略的比较次数（Fig.7）：

| 阶段 | 比较次数 | 每次省略的平均代价 |
|---|---|---|
| 第 1 轮（省 $E_1$） | $M=E_1/q_1$ | $E_1/q_1 \div E_1 = 1/q_1$ |
| 第 2 轮第 1 cycle（省 $E_2$） | $(E_1/q_1-E_1)E_1$ | 上者 $\div E_2 = E_1/q_2$ |
| 第 2 轮第 2 cycle（省 $E_3$） | $(E_1/q_1-E_1-E_2)E_2$ | 上者 $\div E_3 = E_2/q_3$ |

→ **$l(E)$ 是 E 的分段线性增函数**（式 (20)）：
$$l(E)=\begin{cases}E/q_1, & 0\le E\le E_1,\\ E_1/q_1+(E-E_1)\,(E_1/q_2), & E_1<E\le E_1+E_2,\\ E_1/q_1+E_1E_2/q_2+(E-E_1-E_2)\,(E_2/q_3), & E_1+E_2<E\le \sum_{n=1}^3 E_n,\\ \dots & \end{cases}$$
（我们按 Fig.7 的"每次省略平均代价"重构了式 (20)：第 n 段斜率 = $E_{n-1}/q_n$，$E_0\equiv1$。
PDF 文本提取的 (20) 有乱码，所以以 Fig.7 为准。）

## 4. 时延、能耗、优化（§II-C、§III）

- 传输比特：$\text{size}(D)=R(3M-E)$（式 (16)，$R$ 为每个 head/relation/tail 的比特数）。
- 通信时延：$t_1=\dfrac{R(3M-E)}{B\log_2(1+ph/\sigma^2)}$（式 (17)）。
- 计算时延：$t_2=\tau_1\,l(E)/f$（式 (21)）。
- 通信能耗 $e_1=t_1p$（式 (22)）；计算能耗 $e_2=\tau_1\tau_2\,l(E)\,f^2$（式 (23)）。
- **问题 (24)**：
  $$\min_{p,E}\ e_1+e_2\quad\text{s.t.}\ \frac{R(3M-E)}{B\log_2(1+ph/\sigma^2)}+\frac{\tau_1 l(E)}{f}\le T,\quad 0\le p\le p_{\max},\quad 0\le E\le M,\ E\in\mathbb N.$$
- **闭式最优功率**（式 (38)）：
  $$p^*=\frac{\left(2^{\frac{R(3M-E)}{B\left(T-\tau_1 l(E)/f\right)}}-1\right)\sigma^2}{h}$$
  式 (26) 要求 $l(E)<Tf/\tau_1$（否则算力时延已超 T，E 不可行）；若 $p^*>p_{\max}$ → 取 $p=p_{\max}$（式 (28) 不满足）。
- **Algorithm 1**：$E=0..M$ 枚举；可行则算 $p$（式 (38) 或 $p_{\max}$）与 $F(p,E)$，取最小。
- **基线**：`Traditional` = 不压缩（$E=0$）、按同一时延约束算 $p$、**不限 $p_{\max}$**；`Simplified JCCPG` = 只在第 1 轮结果内优化（$E\le E_1$）。

## 5. 原论文给的参数（Table I）vs 原论文没给（本复现假设）

| 参数 | 值 | 来源 |
|---|---|---|
| $B$ | 10 MHz | Table I |
| $p_{\max}$ | 30 dBm = 1 W | Table I |
| $h$ | $10^{-9}$ | Table I |
| $M$ | 100 | Table I |
| $T$ | 1 ms | Table I |
| $f$ | 1 GHz | Table I |
| $R$ | **256 bit** | ⚠️ 原论文未给；本复现假设（取使其处于"时延约束绑定"的工作区） |
| $\sigma^2$ | **$3.981\times10^{-14}$ W**（−174 dBm/Hz × 10 MHz） | ⚠️ 原论文未给；借 [22] 的噪声 PSD |
| $q_1,q_2,q_3$ | **0.20, 0.20, 0.10** | ⚠️ 原论文未给（只有符号）；本复现假设，已做敏感性 |
| $\tau_1$ | **20 cycles/比较** | ⚠️ 原论文未给；本复现假设 |
| $\tau_2$ | **$10^{-29}$** | ⚠️ 原论文未给；本复现假设 |
| $N$ | 3（只考虑前两轮/3 个 cycle 组） | 原论文只说"只考虑前两轮" |

⚠️ **这是复现的核心缺口**：论文的四个"物理"参数（$q_n,R,\sigma^2,\tau_1,\tau_2$）都没有数值。
我们按"使 $T$ 绑定、有内点最优、$e_2\ll e_1$（Fig.9）"的工作区取了一组，并做了 24 组假设敏感性
（$q\in\{4种\}$ × $\tau_1\in\{10,20,40\}$ × $\tau_2\in\{10^{-29},3\times10^{-29}\}$）。

## 6. 实现与结果（`v2x_pg_repro.py`）

- `e_rounds(q,M)`→(19)；`l_of_E(E,q,M)`→(20)（按 Fig.7）；`energy_at(E,...)`→(17)(21)(22)(23)(38)；
  `solve_jccpg(...)`→Algorithm 1（枚举 E，取可行最小）；
  注意：按 (28) 取 $p_{\max}$ 时若仍不满足时延约束 → 我们判为不可行并跳过（原 Algorithm 1 文字上仍会把它计入）。
  E 的上界取 $\lfloor\sum_n E_n\rfloor$（只考虑前 N 轮能省的全部），不是 M。
- 默认点（Table I）结果（M=100, B=10MHz, T=1ms）：
  - **JCCPG**：$E^*=36$，$l=1700$，$p=5.04$ mW，$t_1=0.966$ ms，$t_2=0.034$ ms，$e_1=4.87\times10^{-6}$ J，$e_2=3.4\times10^{-7}$ J，**total $5.21\times10^{-6}$ J**；
  - Simplified JCCPG：$E^*=20$，total $5.75\times10^{-6}$ J；Traditional：$E=0$，total $8.12\times10^{-6}$ J。
  - → JCCPG 比 Traditional 省 35.9%，比 Simplified 省 9.4%；$e_1/e_2\approx14$（计算能耗远小于通信能耗，Fig.9）。
- 四个扫描（Fig.8–11 的 analogue）：
  - **vs M**（10→120）：三者随 M 增；JCCPG 的增长率最小；$M\ge70$ 起 JCCPG<Simplified<Traditional（$M=100$：5.21/5.75/8.12e-6；$M=120$：1.44/1.56/2.36e-5）。
  - **vs B**（6→20 MHz）：都随 B 降；B 大时三者趋同（B=20M：4.59e-7 vs 5.30e-7）；B 小时 JCCPG 优势大（B=6M：1.20e-4 vs 2.84e-4）。
  - **vs T**（1ms→100ms）：T 小 JCCPG 优势明显；T 大时三者收敛到同一值（T≥30ms 时 E*=0，三者相等）。
  - **e1 vs e2**：e1/e2≈14（Fig.9 "computation energy significantly lower than communication energy" ✓）。
- **假设敏感性**（24 组）：JCCPG ≤ Simplified ≤ Traditional **始终成立**；
  当 $\tau_1=20$、$\tau_2=10^{-29}$ 时 $E^*$ 越过 $E_1$（36>20）→ JCCPG 严格优于 Simplified；$\tau_1=40$ 时 $E^*=E_1$ → 两者相等。
  （敏感性说明：**"JCCPG>Simplified" 的幅度取决于未给的 $\tau_1,\tau_2,q$**，但排序方向不变。）

## 7. 与 Zhao 2025 (PSCom-RSMA) $f(\rho)$ 的关系（下一步的桥）

- 本论文的 $\rho$ 是"语义压缩比"。按 Zhao 2024 的比特定义 $\rho_{\text{comm}}=(3M-E)/(3M)=1-E/(3M)$；
  在我们 $E\le48$ 的可行域里 $\rho_{\text{comm}}\in[0.84,1]$ —— 只覆盖"轻度压缩"。
- Zhao 2025 的 $f(\rho)$（断点 1/.7/.4/.25、斜率 −1/−3/−6）是**另一套参数化**，原文没给推导。
- 所以：**不能直接把 Zhao 2024 的 $l(E)$ 当我们的 $f(\rho)$**；能借的是"分段线性负载来自概率图轮次比较"这一**建模范式**。
  下一步（若要补）应是把"$E$ 轮次/省略数"换成"$\rho$ 压缩比"的语义模型（例如按三元组/词数定义 $\rho$），再推出 3 段 $f(\rho)$。

## 8. 复现里发现的原论文问题（写进复现报告）

1. **四个物理参数未给数值**（$q_n,R,\sigma^2,\tau_1,\tau_2$）→ 复现只能定性对齐，不能逐点对数字。
2. Algorithm 1 的 (28) 分支：$p_{\max}$ 仍不满足时延约束时，原文仍把它计入 $F(p,E)$；我们按可行性跳过（否则结果里会出现不可行点）。
3. 式 (20) 的文本在 PDF 里提取有乱码；我们用 Fig.7 的"每次省略平均代价"重构并校验了分段连续性。
4. $E$ 的定义域：原文只考虑前两轮（$N$ 个 cycle），因此 $E\le\sum_n E_n$ 而不是 $E\le M$；Algorithm 1 写的是 $E=0:M$。
5. "Traditional" 的定义是文字描述（"same total delay, without considering $p_{\max}$"）；我们按 $E=0$、式 (38) 不限 $p_{\max}$ 实现。
