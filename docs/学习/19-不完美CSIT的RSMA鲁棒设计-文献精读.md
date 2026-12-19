# 19-不完美 CSIT 的 RSMA 鲁棒设计——文献精读

> 只读文献与既有代码，未改代码/数据，未 commit。文献简称与页码约定：**[M22]** Mao, Dizdar, Clerckx et al., *IEEE COMST* 24:2073–2126, 2022, arXiv:2201.03192v3（Zotero 英文版 `_1.pdf`，页码为 PDF 页）；**[C21]** Clerckx et al., *IEEE OJ-COMS* 2:1310–1343, 2021, arXiv:2101.04802v1（注意不是 TCOM 69(2)；PDF 页 1–26）；**[J16a]** Joudeh & Clerckx, *IEEE TCOM* 64(11):4847–4861, 2016, arXiv:1602.09028（arXiv PDF 页）；**[J16b]** Joudeh & Clerckx, *IEEE TSP* 64(23):6227–6242, 2016, arXiv:1602.04345（arXiv PDF 页）；**[P25]** Pala et al., *IEEE TVT* 74(1), 2025, pp.761–775；**[S26]** Shen et al., *IEEE IoT-J* 13(10), 2026, pp.21646–21660。经打开 PDF 核对：Mao 的误差模型与 P1–P3 在 §IV-A1（p.21–22），Fig.26–30 在 §VI-C（p.33–36），并不在 §II/§III。

## 0. 结论先行

1. **文献标准模型**是 $h_k=\hat h_k+e_k$，$e_k$ 与 $\hat h_k$ 独立、零均值、各向同性；$\sigma_{e,k}^2=\tilde\Gamma_k/\Gamma_k$ 是归一化误差方差，且 $\sigma_{e,k}^2=P^{-\alpha}$，$\alpha\in[0,1]$ 是“误差方差随 SNR 衰减”的指数（[C21, p.8; M22, p.31]）。**我们的 $\alpha$ 是幅度系数**，不是同一个 $\alpha$，必须改名并报告归一化方差。
2. 高斯无界误差下，主流是 **expected-rate / ergodic-rate 设计**，不是 worst-case；标准解法是 **SAA（对误差采样求平均）+ WMMSE/SCA**（[M22, P3 p.22; J16a §IV p.6–8; C21 §VIII-B p.21]）。Worst-case 只用于有界球/椭球误差（[M22, P2 p.21; J16b p.3–4]）。
3. “标称优化把 $\hat h$ 当真值”会失败，文献有明确原话：这种 naive design “is also unaware of [MU interference] … may lead to an overestimation … yielding transmission at undecodable rates”（[J16a, p.4]）；[J16a, Fig.4 p.11] 中 naive ZF 在高 SNR 饱和。
4. SAA 样本数：两篇经典用 $M=1000$，但 [J16a, Fig.6 p.11–12] 显示 $M=1$ 明显差、$M=10$ 已接近 $M=100/1000$；我们的 $K=8$、含 $\min_k$，建议 16–32 训练样本并做 $M$ 敏感性扫描，另用 500–1000 个独立样本评估。
5. **Mao Fig.30(b) 的“公共流占大部分功率”是 max-min 目标、$M=K=6$、$\alpha=0.5$、P2 设计（[M22, p.35–36]）**，不是 sum-rate 结论。Sum-rate 下 RSMA 仍优于 SDMA，但证据来自 [C21, Fig.13 p.21] 和 [J16a, Fig.2–5 p.10–11]；$p_c$ 是否达 50% 不能直接照搬。

## 1. CSIT 误差模型：$h=\hat h+e$ 与 $\alpha$

**无界高斯模型（我们的主线）**。对用户 $k$：
$$h_k=\hat h_k+e_k,\qquad e_k\sim\mathcal{CN}(0,\sigma_{e,k}^2 I_M),$$
$e_k$ 与 $\hat h_k$ 独立，均值 $\mathbb E[h_k|\hat h_k]=\hat h_k$（[M22, (30)–(31), p.21; C21, (25), p.8; J16a, p.3]）。Mao Fig.23 进一步取 $\hat h_k,e_k$ 各元素 i.i.d. $\mathcal{CN}(0,\sigma_k^2)$、$\mathcal{CN}(0,\sigma_{e,k}^2)$，即各向同性（[M22, p.31]）。[C21, p.8] 给出归一化：记 $\Gamma_k=\mathbb E\|h_k\|^2$、$\hat\Gamma_k=\mathbb E\|\hat h_k\|^2$、$\tilde\Gamma_k=\mathbb E\|e_k\|^2$，则
$$\Gamma_k=\hat\Gamma_k+\tilde\Gamma_k,\qquad \hat\Gamma_k=(1-\sigma_{e,k}^2)\Gamma_k,\qquad \tilde\Gamma_k=\sigma_{e,k}^2\Gamma_k,\qquad \sigma_{e,k}^2\in[0,1].$$
[C21, p.21] 的仿真生成方式最值得抄：$\hat h_k\sim\mathcal{CN}(0,(\sigma_k^2-\sigma_{e,k}^2)I)$，$\tilde h_k\sim\mathcal{CN}(0,\sigma_{e,k}^2 I)$，且 $\sigma_{e,k}^2=\sigma_k^2P_t^{-\alpha}$；即先有方差为 $\sigma_k^2$ 的真信道，估计与误差互不相关、方差互补。

**$\alpha$ 的定义**。$\alpha$ 是误差方差随发射功率（SNR）的幂律指数：$\sigma_{e,k}^2\sim O(P^{-\alpha})$，$\alpha\triangleq\lim_{P\to\infty}-\log\sigma_{e,k}^2/\log P$；$\alpha=0$ 表示固定精度（如固定反馈比特）、$\alpha=\infty$ 完美、$\alpha=1$ 在 DoF 意义下完美，通常截断为 $[0,1]$（[M22, p.31; C21, p.8; J16a, p.3]。注意它是 $P^{-\alpha}$，不是 $2^{-\alpha}$；只在固定 SNR 下才能换算成某个“等效误差方差”。[J16b, p.4] 还允许逐用户 $\alpha_k$ 与半径 $\delta_k^2=O(P^{-\alpha_k})$；[M22, Fig.23] 也允许逐用户 $\sigma_{e,k}^2$。**有界模型**则写 $\|e_k\|\le\delta_k$（球，[M22, (31), p.21; J16b, p.3]）或 $e_k^HE_ke_k\le c$（椭球，[S26, (20), p.21652]）；[P25, p.765, (5)] 对 RIS-V2X 各信道也采用范数球。

**我们当前设定与文献的差别**。`v2x_csit_main_setting.py` 中 `p_k=mean(|h_k|²)`、`std=α√(p_k/2)`，每元素误差方差为 $\alpha^2p_k/2$；因 $\Gamma_k=Mp_k$，总误差功率为 $M\alpha^2p_k/2=(\alpha^2/2)\Gamma_k$，故**相对真信道的归一化误差方差 $\sigma_e^2=\alpha^2/2$**。例如 $\alpha=0.5$ 是 $\sigma_e^2=0.125$（−9.0 dB，误差 RMS 幅度为信道 RMS 的 35.4%），不是 50% 功率误差；$\alpha=0.2$ 是 0.02（−17.0 dB，RMS 14.1%）。且该代码是 $h_{\rm est}=h_{\rm true}+e$，$e$ 与 $h_{\rm true}$ 独立但与 $h_{\rm est}$ 相关；文献是 $\hat h\perp e$。二者在 $h_{\rm true}$ 的误差功率相同，但“给定 $\hat h$ 的条件分布”不同。下表的“等效 $\alpha_{\rm lit}$”按 SNR=20 dB（$P=100$）的 $\sigma_e^2=P^{-\alpha}$ 换算；可见我们的 $\alpha=0.5$ 约等于文献 $\alpha=0.45$，而 $\alpha=0.2$ 已相当于文献 $\alpha=0.85$，并非“轻度”。

| 旧 $\alpha$（幅度系数） | $\sigma_e^2=\alpha^2/2$ | dB | 误差 RMS/信道 RMS | 等效 $\alpha_{\rm lit}$ @20 dB |
|---:|---:|---:|---:|---:|
| 0.10 | 0.005 | −23.0 | 7.1% | 1.15（截为 1） |
| 0.20 | 0.020 | −17.0 | 14.1% | 0.85 |
| 0.35 | 0.061 | −12.1 | 24.7% | 0.61 |
| 0.50 | 0.125 | −9.0 | 35.4% | 0.45 |
| 0.80 | 0.320 | −4.9 | 56.6% | 0.25 |

**结论**：误差模型应统一写成 $h_k=\hat h_k+e_k$、$e_k\sim\mathcal{CN}(0,\sigma_{e,k}^2p_kI_M)$，并优先报告 $\sigma_e^2$（或 dB）；若保留旧 $\alpha$，只能作为“幅度系数 $\kappa$”并注明 $\sigma_e^2=\kappa^2/2$ 与参考 SNR。

## 2. 目标函数：期望速率、worst-case 与 MMF 各是什么

- **Worst-case（有界误差）**：[M22, P2, (32)–(33), p.21] 定义 $\bar R_{c,k}=\min_{h_k\in\mathcal H_k}R_{c,k}(h_k)$、$\bar R_k=\min R_k$，$\mathcal H_k=\{h_k=\hat h_k+e_k:\|e_k\|\le\delta_k\}$，P2 以 $U(P,\bar c)$（WSR/MMF/EE/功率最小化）为目标，并保证 $\sum_k\bar C_k\le\min_k\bar R_{c,k}$、$\bar R_k+\bar C_k\ge R_k^{\rm th}$。这是“对不确定集内所有信道保证解码”的确定性设计；[J16b, (6)–(7), p.3–4] 的 max-min 与 QoS 功率最小化是同一路线。
- **Expected / ergodic（无界高斯）**：[M22, P3, (34), p.22] 定义 $\bar R_{c,k}=\mathbb E_{\{H,\hat H\}}\{R_{c,k}\}$、$\bar R_k=\mathbb E\{R_k\}$，共同速率 $\bar R_c=\min_k\bar R_{c,k}$，$\sum_k\bar C_k=\bar R_c$，总速率 $\bar R_k+\bar C_k$。工程上常分两层：对给定估计 $\hat H$，先定义 **average rate** $\bar R_k(\hat H)=\mathbb E_{H|\hat H}\{R_k|\hat H\}$、$\bar R_{c,k}(\hat H)$，由全期望公式 $\mathbb E_{H,\hat H}\{R\}=\mathbb E_{\hat H}\{\bar R(\hat H)\}$；再对每个 $\hat H$ 解平均和速率（ASR）问题（[J16a, (8)–(10), p.4–5]）。
- **关键细节（容易写错）**：共同流速率必须是 $\min_k\mathbb E[R_{c,k}]$，而不是 $\mathbb E[\min_kR_{c,k}]$。后者因 $\mathbb E[\min]\le\min\mathbb E$ 而偏乐观，是“逐样本自适应”的量；发端不知道 $e$，固定码本下无法实现。[J16a, p.5, 式(10)–(11)] 明确把 $\min$ 放在期望外，并指出把 $\min$ 放进期望会导致跨信道状态耦合、难处理。**我们当前期望速率公式必须按“先对误差样本平均、再取 $\min_k$”写**。
- **目标选择**：MMF 用 $\max t$ s.t. $\bar R_k+\bar C_k\ge t$，是 [M22, Fig.30]、[C21, Fig.14–15] 的口径；sum-rate 用 $\sum_k(\bar R_k+\bar C_k)$（或语义加权 $\sum_k(a_k+\bar R_k^p)/\rho_k$），是 [M22, Fig.27]、[C21, Fig.13]、[J16a] 的口径。高阶容量结论（DoF）用 $\alpha$ 幂律；有限 SNR 数值结果多用 SAA 的期望/平均速率。

## 3. 为什么“标称优化”不够

[J16a, p.4] 的原话最直接：如果把 $\hat H$ 当成完美 CSI 去解 perfect-CSIT 问题，“A naive approach would be to design each precoding matrix by solving problem (7) assuming that $\hat H$ is perfect. The resulting design is not only unable to cope with the MU interference, it is also unaware of it. In addition, this may lead to an overestimation of the instantaneous and ergodic rates by the BS, yielding transmission at undecodable rates.” 其 Fig.4（p.11）展示 $\sigma_e^2=0.063$ 时，用 $\hat H$ 做 ZF 并当完美信道分配功率的 NoRS-ZF 在高 SNR 饱和：“naive employment of $\hat H$ … as if it was a perfect estimate”；同页说 RS-ZF 用 DoF 启发式功率分裂后不再饱和，但仍不如优化解。[J16a, p.12, Fig.6] 还显示只用一个误差样本（$M=1$）也会显著退化，“lacks statistical knowledge of CSIT uncertainty”。[M22, p.4] 同样指出 SDMA 是为 perfect CSIT 设计的，误差下残留多用户干扰使其性能“decreases dramatically”；[M22, p.6] 把只对完美 CSIT 预编码做微调称为“robustification”，不是真正把误差统计纳入设计。

这正好解释我们的探针：标称 W-opt 在 $\alpha=0.5$ 时只把 $p_c$ 推到 4.55%，解仍是“近 SDMA”；用 $h_{\rm true}$ 评估时，公共流太弱、无法吸收私有流的残留干扰，于是 $\sum c$ 从 1790 掉到 375、仅 4/12 状态满足 $c_{\min}$。文献会把这归为 **nominal design failure**，而不是“RSMA 在 imperfect CSIT 下无效”。但要注意：固定 $p_c$ 扫描中“事后挑出 $p_c=0.5$”是在真实信道上选参，只能算诊断/oracle 上界，不能直接当作可部署的鲁棒设计；下一节给出文献的正规做法。

## 4. 可操作的鲁棒/期望速率方法

**A. SAA + WMMSE/SCA（首选先例）**。[J16a, §IV, p.6–8] 对给定 $\hat H$ 从条件分布 $f_{H|\hat H}$ 抽 $M$ 个 i.i.d. 样本 $H^{(m)}=\hat H+e^{(m)}$，把平均速率替换为样本均值 $\bar R^{(M)}_{c,k}=\frac1M\sum_mR_{c,k}^{(m)}$、$\bar R^{(M)}_k=\frac1M\sum_mR_k^{(m)}$，解确定性 SAA 问题（式(15)）；再转化为 AWSMSE，用 WMMSE/交替优化（Algorithm 1, p.8）。Proposition 1：固定样本下收敛到 SAA 的 KKT 点，$M\to\infty$ 几乎必然收敛到原随机问题。**$P$ 在所有样本间固定**。仿真中 $M=1000$（p.10），但 Fig.6（p.11–12）显示 $M=10$ 已接近 $M=100/1000$，$M=1$ 明显差；$M=100$ 与 1000 几乎重合。[C21, §VIII-B, p.21] 也明确用 SAA 把遍历和速率/最大最小问题转成确定性 WMMSE，每个估计抽 $M=1000$ 个信道样本、对 100 个估计平均。SAA 优于保守下界：[J16a, Fig.7, p.12] 中保守算法在低 CSIT 质量下明显变差。[J16a, p.12] 还强调评估要用式(8)(11)的蒙特卡洛，不要直接用训练样本目标值。

**B. 闭式“有效 SINR”/保守近似**。[J16a, §V, p.9] 把 $h_kh_k^H$ 换成 $\mathbb E[h_kh_k^H]=\hat h_k\hat h_k^H+R_{e,k}$，并把均衡器/权重改成与 $H$ 无关的 $\hat g,\hat u$，得到由 $\bar T_k=\sum_i p_i^H(\hat h_k\hat h_k^H+R_{e,k})p_i+\sigma_n^2$ 定义的保守速率下界（式(30)–(33)）；等价 SINR 分母出现自干扰项 $p_k^HR_{e,k}p_k$。它不需采样、可作初始化或基线，但“ignorant of CSIR”，偏差大，低 CSIT 质量下被 SAA 明显超过（[J16a, p.9, p.12]）。

**C. Worst-case 凸近似（S-procedure/S-lemma）**。对球 $\|e_k\|\le\delta_k$，[J16b, §IV–V, p.6–8] 先把最坏速率换成 WMSE 的保守形式，再用 S-lemma 把无穷约束化为 LMI（式(20)–(21), p.6），做 WMMSE/交替 SDP；但该保守近似引入自干扰、高 SNR 速率饱和（p.7），作者改用 **cutting-set**：优化步只对有限最坏信道子集求解、pessimization 步精确找最坏信道并加入切割集，收敛到原半无限问题的 KKT 点（p.7–8）。[S26, p.21652–21653] 在语义 QoS 波束中用同样的 S-lemma+SDR（有界椭球），并对高斯无界误差改用 Bernstein 型不等式处理中断概率约束；[P25, p.765–767] 在 RIS-FD-RSMA V2X 中用范数球约束加多智能体 DRL。**对我们**：语义速率 $c_k=(a_k+r_k^p)/\rho_k$、$K=8$ 且含 $\min_k$，完整 cutting-set+SDP 实现重；只在确实需要“对所有有界误差保证 $c_{\min}$”时做小规模验证，主线仍用 SAA。

**D. 只优化 $p_c$ / 两阶段低复杂度设计**。文献确有“先定波束方向、再分功率”的路线：[M22, p.22–23] 把预编码方向与功率分开：公共流用 random/MBF/SVD，私有流用 ZF/RZF/BD，令 $P_c=(1-\tau)P$，并指出 imperfect CSIT 下的最优闭式 $\tau$ 已在 [43],[44] 给出；[C21, p.11–12] 给出 DoF 功率分配：公共 $P_c=O(P)$、私有 $P_k=O(P^\alpha)$，故公共/私有复用增益为 $1-\alpha$/$\alpha$；MMF 下 $K=8,M=4$ 时 $\beta^\star=1/(1+K-M)=0.2$，当 $\alpha>0.2$ 时私有总功率按 $O(P^{0.2})$、公共占主导（p.12）。但这是高 SNR/MMF 的 DoF 结论，不能直接当作我们有限 SNR sum-rate 的 $p_c=0.5$ 依据。可把“固定波束结构 + SAA 选 $p_c$”作为**便宜的消融/基线**；注意要在训练误差样本上选 $p_c$，再在独立误差样本上评估，避免“事后在 $h_{\rm true}$ 上挑 $p_c$”的选择偏差。

## 5. 不完美 CSIT 下 RSMA vs SDMA：文献定量证据与适用条件

- **遍历速率区域**：[M22, Fig.26, p.33] $K=2,M=2$, SNR=20 dB, $\alpha=0.9/0.6$，对 100 个随机信道平均，用 P3 解各权重点；SDMA/DPC 区域随 $\alpha$ 下降迅速收缩，线性 RS 在 CSIT 差时甚至超过 DPC。这是 expected-rate 的直接证据。
- **遍历和速率（ESR）**：[M22, Fig.27, p.34] $K=3$, SNR=20 dB, $M=4$ 或 $2$，$\alpha$ 从 1 扫到 0.2，对 100 个信道平均，预编码器按最大化 ESR 设计；广义 RS 最优，多天线 NOMA（$G=1$）与 SDMA 的 ESR 随 $\alpha$ 从 1 降到 0.2 “drop dramatically”，过载时增益更明显。注意这里是 **generalized RS**（$K=3$ 时不退化为 1-layer），且未单独报 $p_c$。
- **MMF 与 $p_c$ 的最大值**：[M22, Fig.30, p.35–36] $M=K=6$, $\alpha=0.5$, 100 个信道，**解 P2 的 max-min 问题**；$p_c$ 占“大部分”且随 SNR 上升，正文说公共流对提升用户公平性“plays an essential role”。所以 **Fig.30 的“$p_c$ 占大部分（乃至 >50%）”只在 max-min（P2）+ imperfect CSIT + $M=K$ 这个设定下展示**，不能搬到 sum-rate；纯 sum-rate 且无 QoS 时，文献甚至指出只需分一个用户的消息（[M22, p.10 脚注7]）。
- **1-layer RS 的 sum-rate 增益**：[C21, Fig.13, p.21] $K=6$, $\alpha=0.5$, SAA-WMMSE（每估计 1000 样本、100 估计），$M=3/6$ 时 1-layer RS 的 sum multiplexing gain 为 $2/3.5$，MU-LP 为 $1.5/3$；即过载 $M=3$ 时 2 vs 1.5（约 +33% 斜率），$M=6$ 时 3.5 vs 3；Fig.14–15 的 MMF 增益更大。[J16a, Fig.2–3, p.10–11] $K=N_t=2$，$\alpha=0.6/0.9$：低 SNR 时 RS-Opt 与 NoRS-Opt 接近，高 SNR 时 RS 才靠公共流拉开；$\alpha=0.6$ 时高 SNR 增益超过 4 dB，$\alpha=0.9$ 时仍可见但较小；Fig.8（p.12）在 SNR=30 dB、$\sigma_e^2=P^{-0.6}$、用户1 ER=10 bps/Hz 时，RS 可给用户2约 4 bps/Hz，而 NoRS 仅约 1.5 bps/Hz。Fig.5（p.11）$K=2,4,6,8$、$\alpha=0.6$ 显示：用户数越多，RS 相对 NoRS 的 DoF 增益比例越小，但仍存在；RS 可用更低 CSIT 质量达到 NoRS 的 sum-DoF（等价 $\alpha_2=[1+(K-1)\alpha]/K$）。
- **结论给我们的口径**：在 sum-rate 目标下，文献支持的是“正确做 expected-rate 优化后，RS 的优化空间包含 SDMA（令 $p_c=0$），高 SNR/误差下在高 SNR 方向有增益”，而不是“任何 $\alpha$ 下都大幅优于 SDMA”或“$p_c$ 必然 >50%”。我们若要让 RSMA 优势明显，应同时报告 $\alpha$ 扫描、SNR、以及 QoS 约束是否紧；不要把 Mao Fig.30(b) 的 $p_c$ 当作 sum-rate 目标下的预期。

## 6. 对我们的建模建议（具体可操作）

**6.1 先统一误差模型与 $\alpha$ 网格**。建议新实验直接以 $\sigma_e^2$ 为参数，生成：
$$\hat h_k\sim\mathcal{CN}\!\big(0,(1-\sigma_{e,k}^2)p_kI_M\big),\quad e_k\sim\mathcal{CN}\!\big(0,\sigma_{e,k}^2p_kI_M\big),\quad h_k=\hat h_k+e_k,$$
$e_k\perp\hat h_k$，$p_k=\mathbb E|h_{k,m}|^2$（由 V2X-LOS 场景给定，保留用户间功率差）。SAA 训练时对给定 $\hat h$ 独立抽 $e^{(s)}$；评估时抽**全新独立**的 $e^{\rm(eval)}$。主网格建议 $\sigma_e^2\in\{0,0.01,0.03,0.10,0.20\}$（0/−20/−15.2/−10/−7.0 dB）；为对接旧探针，再保留 $\sigma_e^2=0.02$（旧 $\alpha=0.2$）和 0.125（旧 $\alpha=0.5$）；若只能四档，用 $\{0,0.02,0.10,0.20\}$，在 SNR=20 dB 下约对应 $\alpha_{\rm lit}=\{\infty,0.85,0.50,0.35\}$。所有图注写清 $\sigma_e^2$ 和参考 SNR；论文正文不要再用“$\alpha=0.5$”表示误差幅度，建议改称 $\kappa$ 或 $\sigma_e$。与旧探针结果对比时，注明生成方式已从 $h_{\rm est}=h_{\rm true}+e$ 改为 $\hat h\perp e$，数值不能逐点直接对表。

**6.2 主方案：期望语义和速率（先固定 $\rho$，优化 $W$）**。对每个信道状态（给定 $\hat h$、$\rho$），在训练误差样本 $s=1,\dots,S$ 上定义
$$\bar R_k^p(W)=\frac1S\sum_{s=1}^S r_k^p(W;\hat h+e_s),\qquad \bar R_k^c(W)=\frac1S\sum_{s=1}^S r_k^c(W;\hat h+e_s),$$
$$\bar R_0^c=\min_{k=1,\dots,K}\bar R_k^c,\qquad a_k^{\rm lo}=\max(0,c_{\min}\rho_k-\bar R_k^p),\qquad \text{slack}=\bar R_0^c-\sum_ka_k^{\rm lo}.$$
若 $\text{slack}\ge0$，把剩余公共速率全给 $1/\rho_k$ 最大者 $k^\star$（与 Zhao 的 `optimal_a` 同构）；目标
$$\max_{W}\ \sum_{k=1}^K\frac{a_k^{\rm lo}+\bar R_k^p}{\rho_k}+\frac{[\text{slack}]_+}{\rho_{k^\star}}-\lambda\,[\sum_ka_k^{\rm lo}-\bar R_0^c]_+,$$
s.t. $\sum_{i=0}^K\|w_i\|^2\le P_{\max}-p_0\sum_kf(\rho_k)$。这就是把 Zhao 的瞬时和语义速率换成“先平均再分配/取 min”的期望版本，与 [M22, P3 p.22]、[J16a, (10) p.5] 一致。$c_k^{\rm erg}=(a_k+\bar R_k^p)/\rho_k\ge c_{\min}$ 是**遍历 QoS**（长期平均），不是逐次中断保证；若论文要声称“鲁棒 QoS”，另报告独立评估样本上的逐样本可行率/中断率，或再做带 violation penalty/CVaR 的稳健变体。$\rho$ 建议先固定为主表/基线最优值，不同时优化 $\rho$；否则难以区分是波束还是压缩比带来的增益。

**6.3 求解与样本数（SAA-Adam）**。变量 $W$（$K+1$ 个复波束，$K=8,M=4$ 时为 $9\times4$ 复变量）；以标称 W-opt、在训练误差上选出的固定 $p_c$ 解、随机复高斯作多起点；Adam 300–600 步、4–8 起点、余弦学习率、每次前向投影到 $P_{\rm tx}=P_{\max}-P_{\rm comp}$。训练样本 $S$ 建议 16–32；至少做 $S=8,16,32,64$ 的敏感性（[J16a, Fig.6] 的 $M=10$ 结论仅针对 $K=2$，我们 $K=8$ 且有 $\min$，不能直接照搬 10）。评估用 500–1000 个独立误差样本/状态；状态数建议 24–48（或 12 状态×多随机种子），报告状态间/种子间 95% CI。另建议用 `zhao_robust.py` 作为原型时先核对三处：(i) `make_error_samples` 用 `mean|ĥ_k|²` 归一化，若调用方先用 `make_hat(h_true,alpha)` 加了一次误差、再把 $\hat h$ 传给 SAA，则相对 $h_{\rm true}$ 是两次噪声叠加：$\alpha=0.5$ 时总 $\sigma_e^2\approx0.125+0.125\times1.125=0.266$（−5.8 dB），不是探针的 0.125；(ii) 现 forward 每样本算 `r0c=r_c.min()` 与每样本 `a_lo` 后平均，得到的是 $\mathbb E[\min]$ + 逐样本自适应分配，偏乐观；主方案应改成先平均 $\bar R_k^c,\bar R_k^p$ 再取 min/分配；(iii) `n_err=8` 对 $K=8$ 偏小，需做上述 $S$ 扫描。以上只是只读核对，未改代码。

**6.4 对照、指标与报告方式**。至少四组：(a) nominal W-opt（旧探针，$\hat h$ 当真值）；(b) 本文 SAA expected-rate W-opt；(c) 固定波束/固定 $p_c$ 的 SAA 扫描（在训练误差上选 $p_c$，独立误差上评估）；(d) SDMA（$p_c=0$）；有余力再加 conservative 有效 SINR 或 worst-case 小规模对照。所有方案用**同一批训练/评估误差样本、同一状态、同一 restarts/iterations**；报告：①独立评估的 $\mathbb E[\sum_kc_k]$（Mbps）及 per-state 均值/95% CI；②遍历 QoS 满足率、逐样本全用户可行率、最差用户 $c_k$ 的均值/分位数、平均违约量；③$p_c=\|w_0\|^2/\sum_i\|w_i\|^2$ 的均值/分布（不是主 KPI）；④与 nominal、SDMA 的配对差值、胜率、所需 SNR 差；⑤$S$ 和 $\sigma_e^2$ 的敏感性。**不要把固定 $p_c=0.5$ 的 414 Mbps 当作方法结果**：它是事后在真信道上选参的 oracle 上界；若用同样的 SAA 在训练误差上选 $p_c$、再在独立误差上评估，得到的数才是可报告的“固定波束鲁棒功率分配”基线。最后，若要回答“RSMA 是否优于 SDMA”，核心不是 $p_c$ 大小，而是同一 $\sigma_e^2$、同一优化预算下 $\mathbb E[\sum c_k]$、可行率与增益随 $\alpha$/SNR 的趋势；建议画一张 $\mathbb E[\sum c_k]$ vs $\sigma_e^2$（RSMA vs SDMA，nominal vs SAA）和一张 $p_c$ vs $\sigma_e^2$ 的机理图，分别对应 [C21, Fig.13] 与 [M22, Fig.30(b)] 的叙事。

---

*核对说明：以上页码均为本次实际打开 PDF 的页；[J16a]/[J16b] 为 arXiv 版 PDF 页，[M22]/[C21] 为 Zotero 英文版 PDF 页，[P25]/[S26] 为期刊页。引用的原始文献：Mao et al., arXiv:2201.03192v3 / IEEE COMST 24:2073–2126, 2022；Clerckx et al., arXiv:2101.04802v1 / IEEE OJ-COMS 2:1310–1343, 2021；Joudeh & Clerckx, IEEE TCOM 64(11):4847–4861, 2016 与 IEEE TSP 64(23):6227–6242, 2016；Pala et al., IEEE TVT 74(1):761–775, 2025；Shen et al., IEEE IoT-J 13(10):21646–21660, 2026。*
