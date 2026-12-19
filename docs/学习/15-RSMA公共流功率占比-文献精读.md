# 15-RSMA公共流功率占比——文献精读

> 尖锐问题："1.75% 听起来就像没有一样，别人的论文里是多少？"
>
> **直接回答：Mao 2022 综述的机理图里公共流占"大部分功率"（>50% 且随 SNR 上升）；Fan 2024 V2X 给 48%–98%；Clerckx 2021 的渐近设计把一阶功率 O(P) 全划给公共流；Zhao 2025（我们的基线）根本不报这个数。** 在精读+快速检索范围内，没有任何"展示 RSMA 价值"的案例把公共流功率做到 10% 以下。但文献同时明确承认存在 p_c→0 的退化区（RSMA 退化为 SDMA）——我们的 1.75% 大概率落在那个区，主因是**求和速率目标 + 完美 CSI**，不是 RSMA 失效。

## 一、逐篇精读：p_c 的数值证据

### 1. Mao 等 2022 综述（arXiv:2201.03192v3；Zotero 里 `_1`/`_2` 副本为英文版，首副本为中文翻译版；页码以英文 PDF 为准）

| 场景 | p_c | 出处 |
|---|---|---|
| M=K=6，不完美 CSIT（α=0.5），**max-min 目标** | **"a large portion"（大部分，>50%），且随 SNR 上升** | Fig. 30(b)，p.35–36 |
| K=10, M=2，完美 CSIT，极端过载 + **每用户 QoS** | 公共流打包 **8/10 个用户**的消息（DoF 2 vs SDMA 的 1） | Fig. 28 及正文，p.34 |
| K=2, M=2，完美 CSIT，加权和速率 | 信道近正交（ρ 大）时 **p_c→0，RSMA 退化为 SDMA**；弱用户高权重+信道对齐时退化为 NOMA | Fig. 29 及正文，p.35 |
| K=3, M=2 过载，CSIT 质量 α 从 1 降到 0.2 | generalized RS 增益扩大，前提是"**enough power allocated to all common streams**" | Fig. 27 及正文，p.33–34 |

关键原句（p.35–36）："Fig. 30(b) shows that for all transmit SNR, 1-layer RS allocates a large portion of power to the common stream and Pc increases with the SNR as the interference becomes stronger … The common stream therefore plays an essential role in improving user fairness in 1-layer RS."（中文版 p.35 译作"将大部分功率分配给了公共流"。）注意 Fig.30 的三个前提：**max-min 公平、不完美 CSIT、M=K 临界负载**。图 30(b) 为矢量图，文本层读不出逐点数值，但纵轴 0–1，"公共流占大头"是原文自己的结论。

综述 p.29 负载适配对比表：SDMA 适合未过载、NOMA 适合过载、**RSMA 适合任意负载**——p_c 正是它自适应的旋钮；p.3：关掉公共流（p_c=0），RSMA 即 SDMA。

### 2. Clerckx 等 2021（IEEE TCOM 69(2)，"Is NOMA Efficient in Multi-Antenna Networks?"）

- **p.12，命题 12 的可达性构造**：过载 M<K 时，K−M 个用户**只靠公共流服务**，功率分配 **Pc=O(P)（一阶、常数占比）**，私有流仅 Pk=O(P^β)、β<1（占比随总功率升高趋于零）——渐近意义上公共流拿走主导份额。
- **p.12**：MMF 下最优 β\*=1/(1+K−M)。代入我们 **K=8、M=4 → β\*=0.2**，即此设计路线下高 SNR 时 p_c 趋于 1。
- **p.12，命题 11**：不完美 CSIT 下公共流复用增益 **1−α**、私有流 α——公共流是专门**吸收 CSI 缺陷的容器**，CSI 越差公共流越重要。
- **p.18**："by decreasing the amount of power allocated to the common stream, K-user 1-layer RS progressively converges to K-user MU–LP …"——p_c 是 SDMA（0）与组播（1）之间的连续旋钮。
- 仿真（第 VIII 节，Fig.13–15）：α=0.5、K=6、M=3/6，WMMSE 优化，**不报固定 p_c 数值**——功率分配是优化变量，不单独展示。

### 3. Fan 等 2024（Physical Communication 65 (2024) 102392，RSMA-aided V2X 多层视角）

V2X 两层"簇头-成员"场景，**手工设定**的功率分配系数：

- §4.1，p.5（和速率图 Fig.2）：a_c=**0.9**，a_1=0.09，a_2=0.01（三个小区同设）；
- Fig.3 场景 2（p.5）：a_c=**0.98**；
- §4.2，p.6（中断概率图 Fig.6）：a_c=**0.48**（a_1=0.32，a_2=0.2）。

即公共流占比 **48%–98%**。注意：这是为解析推导方便固定的系数，非优化器输出，引用时须注明。

### 4. Zhao 等 2025（TCOM 73(9)，我们复现的基线）——原文没有 p_c

- §IV，p.7314：**4 用户、8 天线 BS（未过载）**，30 dBm，10 MHz，路损 128.1+37.6lg d；目标为**和语义速率**；WMMSE 类迭代求解。
- **全文（正文与图）均不报告公共流功率占比**——p_c 只是 w_0 的模长，优化变量。Fig. 8（p.7315）里 RSMA/NOMA/SDMA 差距本身也很小（"SDMA following closely behind"）。
- 混淆提醒：Zhao 式(11)的 pc_k=f(ρk)p0 是**语义压缩的计算功率**，与公共流功率同名不同物。
- **所以"1.75%"是我们自己的测量值，不存在"别人的 1.75%"可直接对表。** 另注：Zhao 原文是 4 用户/8 天线（未过载）；我们若为 8 用户/4 天线，负载口径与原文相反。

### 5. 其他快速检索
Dizdar 2024（AoII 语义 RSMA）、Yang 2023（EE-RSMA）、Zhang 2026（上行 RSMA-DRL）、Liu 2025（DRL min-max）：功率分配均为联合优化变量，正文与图中均未给公共流占比数值。

## 二、机制：p_c 何时大、何时小

| 维度 | p_c 小 | p_c 大 |
|---|---|---|
| 目标函数 | 和速率（公共流速率被 K 个解码用户中最差者钳住，"很贵"） | **max-min / QoS / 弱用户高权重**（公共流是公平性载体，Mao Fig.30） |
| 负载 | K<M 且信道近正交 → 0 | **K>M 过载**（Clerckx p.12：K−M 个用户只能靠公共流；Mao Fig.28） |
| CSI | 完美 | **不完美（α↓）**（公共流 DoF=1−α 吸收误差） |
| SNR | 低 SNR 噪声受限 | 高 SNR 干扰受限（Mao Fig.30：Pc 随 SNR 升） |
| 信道几何 | 正交 | 对齐 + 强度差异（RSMA→NOMA 区） |

## 三、我们的 1.75% 是什么水平

**定性：文献承认 p_c→0 的退化区（RSMA≈SDMA，Clerckx p.18 视其为 1-layer RS 的极限行为之一；Mao Fig.29 的 ρ 大区），但"以 p_c 展示 RSMA 价值"的文献没有低于 10% 的案例，多数在 50% 上下或更高。** 1.75% 属于"正常偏小、处在文献叙事的边缘"：不是 bug，但确实没落在 RSMA 的主战场。

成因（按权重排序）：

1. **求和速率目标（主因）**：公共流速率=min over 全体解码用户，K=8 时被最差用户钳住，对 sum-rate 贡献趋零，优化器自然将其功率压到近零。文献中公共流拿大功率的案例全部是 max-min/QoS（Mao Fig.30）或带 QoS 的 WSR——**Mao Fig.28 为了让公共流在过载场景发力，专门加了每用户 QoS 约束**；纯 sum-rate 下过载场景"MU-LP 只服务最强 M 个用户"就近乎最优。
2. **完美 CSI**：RSMA 的经典卖点（吸收 CSI 缺陷，DoF 1−α）在此设定下价值为零。
3. K=8>M=4 按文献逻辑本应**推高** p_c，却被 1、2 反向压制——1.75% 恰说明优化器收敛到了"近 SDMA"解。

## 四、什么场景 p_c 会显著大（文献依据）

1. **不完美 CSIT**（α=0.5→0.2）：Mao Fig.27/30、Clerckx Fig.13–15 的标准做法，RSMA 最硬的卖点；
2. **max-min / QoS / 边缘用户**：Mao Fig.30 "大部分功率"的前提正是 max-min；
3. **多播/组播内容**：组播（p_c=1）是 RSMA 子方案（综述 p.3）；**语义通信的共享知识（公共概率图/共享码本）天然属于此类**——把共享语义放公共流是最顺理成章的大 p_c 场景；
4. 高 SNR 干扰受限区（Mao Fig.30）。

## 五、论文写作建议

1. **不要把 p_c 当 KPI**。Mao/Clerckx/Fan/Zhao 四篇无一以 p_c 为结果指标；唯一展示 p_c 的 Mao Fig.30(b) 是"机理解释图"。正确口径：RSMA vs SDMA/NOMA 的速率、公平性、鲁棒性增益。
2. 1.75% 的正确叙事是**自适应/安全退化**："RSMA 的功率分配随场景连续可调——在求和速率 + 完美 CSI 设定下，优化器自动把公共流功率压至 1.75%，RSMA 平滑退化为 SDMA 而不损失性能，这是它相对任何固定方案的结构优势"（引 Mao p.3/p.29、Clerckx p.18）。该叙事成立，但撑不起"RSMA 有大价值"的主张。
3. **要激活大 p_c 与 RSMA 增益，性价比最高的补充实验是不完美 CSIT**（α=0.5 与 0.2 两组即可）：文献标准做法，预期 p_c 与 RSMA–SDMA 增益同步显著上升，直接回应"RSMA 到底有没有用"。其次是对边缘用户加 max-min/QoS 目标（V2X 口径下更自然）。
4. 若坚持现有口径，至少补一张 **p_c vs SNR（或 vs α）机理图**（仿 Mao Fig.30(b)），把 1.75% 放进"连续旋钮"的故事里，而不是让它孤立地看起来像失效。

---

*注：Mao 综述页码以 Zotero 英文 arXiv:2201.03192v3 副本（`..._1.pdf`）为准；首副本为该综述的中文翻译版，可交叉核对（中文版 p.35 同一段译作"将大部分功率分配给了公共流"）。Fan 2024 页码为期刊 Physical Communication 65 (2024) 102392 的排版页；Zhao 2025 页码为 TCOM 73(9) 期刊页。*
