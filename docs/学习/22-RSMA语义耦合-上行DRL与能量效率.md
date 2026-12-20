# 22-RSMA语义耦合——上行DRL（Zhang 2026）与内容结构映射（Yang 2023）

> 任务：精读两篇 RSMA+语义论文，提取**语义层与 RSMA 层的耦合机制**，对照我们 Zhao 2025 复现中"两层近似解耦"的现状（η 扫描 R/S 对语义功率税不敏感、ρ 恒在边界、p_c 只由 K/M 决定），找可改的耦合机制。
>
> 论文：① Zhang, Huang, Ning, "Semantic-Aware Resource Allocation for Uplink RSMA via Deep Reinforcement Learning", IEEE Commun. Lett., vol. 30, 2026, pp. 1910–1914（页码引期刊版）。② Yang, Chen, Zhang, Huang, "Energy Efficient Semantic Communication over Wireless Networks with Rate Splitting", arXiv:2301.01987v1, 2023（Zhao 2025 [22] 的前身，页码引 arXiv 版）。

## 0. 结论先行

1. **Yang 2023 是真正的"内容结构映射"**：公共流装"共享知识"（方向概率图更新，尺寸 K0、速率 a0）+ 各用户语义子集的公共份额（速率 ak）；私有流装用户特有小尺寸语义 Sk。映射写进了约束式(6)、时延式(10)–(12)、能量式(18)；闭式解 Theorem 1 式(26) 的分支阈值 K0(ak+rk)/(a0·Z(G(Dk))) **同时含语义尺寸与 RSMA 速率变量**——两篇里最强的耦合证据。
2. **Zhang 2026（上行）不做内容映射**：切分 p11/p12 是纯干扰管理自由度；语义从另外三条路耦合进来——精度面 A(ρ,g) 式(3)、包级吞吐 v=min(⌊Td·r/(ρD)⌋,Q) 式(7)、队列动态式(8)。
3. **两篇都没有"联合设计 vs 分开设计"的正面对照实验**（基线全是换多址/换算法）——这个 ablation 是文献空隙，也是我们可独占的贡献点。

## 1. Yang 2023：内容结构映射怎么写进公式

### 1.1 模型与映射（§II, p.2–5）

BS 用方向概率图 G(Dk)（多级语义实体图，Fig.1–3）从大数据 Dk 抽取子集 Sk；用户用共享图恢复 R(Sk)，语义精度 u_k(Dk,Sk) 式(1) p.3。发送信号 x=√p0·w0·s0+Σ√pk·wk·sk 式(2) p.3。

**映射核心句**（§II-B, p.4）："the common knowledge required for semantic communication can be encoded in the common message. Besides, the common message also includes the parts that are allocated for different users, i.e., the rate in the common message allocated to user k is denoted by ak."——公共消息=共享知识（a0）+分给各用户的部分（ak）；私有消息=用户特有语义。写进公式的四个位置：

- **公共速率预算** 式(4)–(6) p.4：ck=B·log2(1+p0|h_k^H w0|²/(Σpj|h_k^H wj|²+σ²))，c0=min_k ck，**a0+Σk ak≤ck, ∀k**——公共流容量被切成"图更新 a0+每用户公共份额 ak"，切多少由语义内容需求决定。
- **时延** 式(10)–(12) p.4：私有语义传输 t2k1=Z(Sk)/(rk+ak)——**用户语义同时骑私有流 rk 和公共流 ak**；共享图更新 t0=K0/a0；用户传输时延 t2k=max{t2k1, t0}——瓶颈在"自己的语义"与"全网图更新"之间切换。
- **能量** 式(18) p.5：E=Σk(κy1k·fk²+Z(Sk)·pk/(rk+ak)+κy2k·gk²)+**K0·p0/a0**——末项是"语义同步税"：共享知识越大，公共流能耗越高。
- **压缩比与精度**：ρk=Z(Sk)/Z(G(Dk)) 式(21) p.5；精度约束式(19b) 等价于 ρk≥Γk 式(22) p.5；抽取计算量 y1k=y3k(Dk)+Ck1(ρk−Ck2)^Ck3 式(23) p.6（对 ρ 先增后减——选子集本身耗算力），恢复计算量 y2k=Ck4·ρk^{−Ck5} 式(24) p.6。

### 1.2 不可分性证据

- **闭式解结构**（Theorem 1, 式(26) p.6）：ρ*k 按阈值 **K0(ak+rk)/(a0·Z(G(Dk)))** 分支——阈值以上用户被自己的语义传输卡住（式(27)，瓶颈 t2k1），以下被图更新广播卡住（式(28)，瓶颈 t0）。**最优压缩比显式依赖 RSMA 速率变量 a0/ak/rk**：若两层可解耦，ρ* 不应随速率分配切换。二分求解，复杂度 O(K·log2(1/ε)) p.9。
- **交替算法块间依赖**（Algorithm 1, p.9）：语义块输入 (f,g,p,a,w)，功率块目标含 Z(Sk)——三块互为输入。
- **RSMA vs SDMA 机理**（Fig.6 与 p.10 解释）：SDMA 倾向只服务高信道增益用户，"弱用户传输时间长、所需计算功率高"→总能耗更高；RSMA 公共流让弱用户借 ak 拿语义，避开私有流瓶颈——**公共流=弱用户的语义通道**。
- **但没有联合 vs 分开对照**：基线是 FDMA/NOMA/SDMA/EXH-RSMA（Fig.6–9, p.9–11），全是多址方式对比。用户间"语义相关性"是结构性的（同一张共享图、同一 K0），**没有相关性系数**——公共流价值随 K0 变，但文中不扫这个量。

### 1.3 变量、问题、求解器

问题式(19) p.5：min_{S,f,g,p,a,w} E，s.t. 完成时延(19a)、语义精度 uk≥Ak(19b)、Sk⊆G(Dk)(19c)、a0+Σak≤ck(19d)、BS 算力 Σfk≤Fmax(19e)、功率(19f)、非负(19g)、单位波束(19h)、用户算力(19i)。求解=交替+SCA 三块（p.5–9）：①语义抽取（式(25) 凸，KKT 闭式式(26)+二分）；②算力（闭式三次方程式(38)、幂式(39)，乘子梯度式(40)(41)）；③功率/速率/波束（SCA：松弛变量 γ,η,α,β，式(43)–(55)，凸工具箱）。总复杂度 O(N3·K·log2(1/ε1)+N1·N3·K+N2·N3·N²K³) p.9。仿真：K=5、B=20 MHz、Pmax=30 dBm（Table I, p.9）。

## 2. Zhang 2026：上行 RSMA+语义的耦合与 DRL

### 2.1 耦合机制（精度面+包级吞吐+队列）

- **语义层**：Grad-CAM 权重式(1) p.1910、ILFM 排序式(2)、ρ=保留特征图比例 p.1911——内容驱动的压缩，但不映射到流结构。精度面 **A=a1·ρ^{a2}+a3(1−e^{−a4·g})+a5 式(3) p.1911**（GTSRB 上 LM 拟合，R²=0.9947）——ρ 与 SNR g 同在一个函数；§III p.1912 点名难点"variable coupling in accuracy function"。
- **RSMA 层（上行）**：强-弱配对（最强配最弱，配对间正交带宽，p.1911——压 (2^K)!/2^K 解码序爆炸）；对内强用户切分 s11/s12、弱用户单流 s2，解码序 s11→s2→s12，速率式(4)–(6) p.1911——r11 分母含 h2p2+h1p12，**两用户功率与强用户切分功率互为噪声**（"SIC couples the rates of different users", p.1910）。
- **耦合点**：①目标/奖励 V=ΣΣ v·A 式(9)(13) p.1911–1912——包数×精度的乘积；②**v=min(⌊Td·r/(ρ·D)⌋, Q) 式(7) p.1911**——1/ρ 乘子+队列截断+floor 三重非线性；③队列动态 Q_{t+1}=min(Q−v+新到, Qmax) 式(8) p.1911——ρ 与功率的决策改变未来状态，**跨时域耦合**（"compression decisions interact with both communication resources and queue dynamics", p.1910）。
- **判定**：上行"公共部分"（先解码的 s11）是配对内干扰管理自由度，不是跨用户共享内容——**与 Yang 2023 的内容映射是两种不同的耦合**。

### 2.2 不可分性证据

- 方法学断言（§III p.1912）：非凸可行域、高度耦合目标（SIC 速率耦合+精度函数变量耦合）、非光滑（floor/min）、时域耦合（缓冲动态）→ WMMSE/SCA/动态规划不可行→DRL。
- 实验侧：Fig.4a p.1913 变 ρ 一致优于 ρ=1 的 Non-Semantic（同 SAC）；Fig.4b p.1913 "SAC dynamically balancing compression ratio and power to exploit the RSMA rate region"——ρ 与功率联合平衡的定性证据；Fig.4c p.1913–1914 RSMA>SubRSMA/NOMA/FDMA 且逼近 GDS 穷举上界。
- **同样没有"联合 vs 两段式"基线**：对照全是换算法（DDPG/TD3）或换多址。

### 2.3 DRL 设计与上行-下行差异

MDP（§III-A p.1912）：状态 st={ht, Qt} 式(11)——信道增益+缓冲队列；动作 at={ρt, Bt, pt} 式(12)——压缩比、带宽、功率（含 RSMA 切分功率 p11/p12/p2）；奖励 rt=Vt 式(13)；BS 是 agent。SAC：最大熵目标式(14)、**状态归一化式(15)**（信道 ~1e-10 与包数 ~1 的量级差）、双 critic 式(16)(17)、actor 式(18)、温度式(19)、软更新式(20)、Algorithm 1 p.1913。实测：SAC>DDPG/TD3（Fig.3 p.1913）；推理 <1.1 ms（K=4→24，Table II p.1914）。

| 维度 | Yang 2023（下行） | Zhang 2026（上行） |
|---|---|---|
| 切分含义 | 内容映射：公共流=共享知识+公共份额 | 干扰管理：强用户自分 s11/s12，无共享内容 |
| 接收端 | K 用户都要解公共流，c0=min_k ck | BS 单点 SIC，解码序爆炸→强弱配对 |
| 发射自由度 | 波束 w0/wk、功率 p0/pk | 无波束（单天线），功率+带宽 |
| 目标 | 总能耗（计算+传输）min，单次时延约束 T | 任务效率（包数×精度）max，T 个 slot 队列动态 |
| 计算能量 | 抽取 fk、恢复 gk 都进目标 | 显式省略（p.1911 "local computation omitted"） |
| 求解器 | 交替+SCA+闭式 | MDP+SAC |

## 3. 给 Zhao 框架的 3 条可操作借鉴

1. **给公共流装共享语义内容（内容结构映射）**。照 Yang 式(6)(10)(11)(18)：引入语义切分变量 tk∈[0,1]（用户 k 语义比特走公共流的比例）与共享知识尺寸 K0；把 Zhao 的公共速率约束改成 **Rc≥(K0+Σk tk·ρk·Dk)/Tslot**（每用户解码约束保留），目标加 **K0·pc/Rc** 项（Yang 式(18) 末项）。p_c 的最优值随之依赖 K0 与 tk（跨用户语义相关度），不再只由 K/M 钳住。**耦合存在性实验**：扫 K0/tk，若 pc 单调响应则两层真正耦合——直接对照我们"pc 只由 K/M 决定"的结论；tk 可由任务特征相似度（V2X 感知中共享背景/道路特征占比）给定或优化。
2. **精度函数改成 A_k(ρk, γk) 耦合面**。照 Zhang 式(3)：A=a1·ρ^{a2}+a3(1−e^{−a4·γ})+a5，**γ 取 RSMA 私有流 post-SIC SINR**（pc、wc、切分的函数）。在我们任务数据上 LM 拟合 a1–a5（Zhang 给了 GTSRB 全套参数与 R² 作模板），替换现有 A(ρ)。效果：波束/切分通过 γ 进精度而非只进速率可行性——目标 Σ Ak·(可达语义速率) 中 A 与 RSMA 变量相乘，扫 η 时 R/S 将响应语义税；凹耦合面可能产生**内点 ρ***，打破"ρ 恒在边界"。18 号文档的 IB 凹曲线+地板 A∞ 正好给此形式背书。
3. **加包级非线性与队列，求解二选一**。照 Zhang 式(7)(8)：vk=min(⌊Tslot·Rk/(ρk·Dk)⌋, Qk)、Q_{k,t+1}=min(Q−v+到达, Qmax)——floor 使多给速率可能浪费在半包，min 使超队列消化力的速率无价值，ρ 与功率的边际价值互相依赖，单 slot 分解≠联合优化。求解：(a) 保守——保留交替优化，把 ρ 子问题换成 Yang Theorem 1 式(26) 的阈值闭式（阈值含 RSMA 速率，形如 K0(Rk^{priv}+ak)/(a0·Dk)），使 ρ* 显式依赖 R/S；(b) 激进——上 MDP+SAC（state={G,Q}、action={ρ,pc,pk,B}、reward=Σ v·A、状态归一化式(15)）。若走 (b)，顺手补上两篇都缺的"联合 vs 两段式（先定 ρ 再定波束/切分）"对照。

## 4. 判读与风险

- Yang 2023 是 arXiv v1（2023-01-05），非期刊终版，有排版瑕疵：式(19f) "Σ_{k=0}^{K} p0≤Pmax" 显然是 p0+Σpk≤Pmax 的错排；式(2) 的 p0 项在求和号外。引用时按语义校正。
- Zhang 2026 是 5 页 letter：式(3) 的 g 取每用户聚合 SNR 还是 post-SIC 每流 SINR 原文未明说——复现时取 post-SIC SINR 耦合最强，取无干扰 SNR 则只剩 v 一条耦合路径。ρ∈[ρmin,1] 的下界 ρmin 是外生参数（式(10a)），不像 Yang 的 Γk 从精度约束推出（式(22)）。
- 两篇的"耦合"都不是靠量化对照实验证明的：Yang 靠闭式解结构+多址对比，Zhang 靠消融+换算法。"联合 vs 分开设计增益多大"两篇都无量化答案——我们的 η 扫描式 ablation 反而是更严格的检验。
