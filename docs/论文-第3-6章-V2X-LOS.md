# 第 3 章 方法

> 本章及第 4–6 章沿用第 2 章的模型与式 (12) 编号。Zhao 原文未给数值处标注"本文设定"，非原文算法标注"本文实现/数值参照"；结果数字照录 V2X highway-LOS 主场景（`configs/v2x_los.yaml`）的新结果。

## 3.1 问题与求解路线

式 (12) 的决策变量为公共速率分配 $\mathbf a$、波束 $\mathbf W$ 与压缩比 $\boldsymbol\rho$，目标 $\sum_k c_k$ 经式 (4)(5)(9) 与三者耦合，$f(\rho)$ 又是分段线性非光滑函数，因此问题非凸。Zhao 原文用 Algorithm 3 做两层交替：一层用 Algorithm 1（式 (13)–(28)、定理 1）求 $\boldsymbol\rho$，其中式 (17) 做段中点近似、式 (19) 在段内把 $f(\rho)$ 写成线性、式 (23) 初始化 $\rho$、式 (24)(26) 逐用户贪婪更新并核算剩余计算功率；另一层用式 (31)–(43) 的 SCA（Algorithm 2）联合优化 $(\mathbf a,\mathbf W)$，两层交替至收敛。该路线需要逐时隙做凸近似与迭代，且只保证次优。

本文保留式 (12) 的问题、V2X highway LOS 信道与"语义压缩—计算功耗—RSMA 速率"的耦合，但不实现 SCA 波束优化：把波束固定为归一化 MRT 等功率（第 2.6 节），令 $p_k=(P_{\rm tx}-p_c)/K$，把公共流功率占比 $\xi=p_c/P_{\rm tx}$ 作为一维决策量。此时固定 $\mathbf W$ 后的 $(\mathbf a,\mathbf W)$ 子问题退化为关于 $\mathbf a$ 的线性规划：式 (12e) 给出 $a_k$ 的下界 $[c_{\min}\rho_k-r_k^p]_+$，式 (12b) 给出和速率上界 $r_0^c$，而目标对 $a_k$ 的系数为 $1/\rho_k>0$，故闭式最优 $\mathbf a$ 是"先满足各用户下界，再把余额全部分给 $1/\rho_k$ 最大者"（`optimal_a`，见 3.2 节）。于是原文式 (31)–(43) 的 SCA 在本文中退化为这一闭式解，而不是逐字复现。

替代原文两层交替的是本文的数值参照解 **PSCom-RSMA+**：在 $p_c$ 的 13 点网格上，对每一点用 $\rho$ 的 7 点坐标搜索（两趟）配闭式 $\mathbf a$ 求 $\sum_k c_k$，取最大者。它作为 proposed 数值参照，不宣称式 (12) 的全局最优，也不等同于原文的 Algorithm 3。这样做的理由是：(i) 在 $K=8$、$M=4$ 的标量等效模型下，单拍目标评估很便宜，网格直接搜索在 480 步/点的评测规模下可承受；(ii) 固定 $\mathbf W$ 与等私有功率后，收益可分解到 $p_c$、$\rho$、$\mathbf a$ 三个可解释来源，且 NOMA、SDMA、非语义 RSMA 都是 RSMA 的特例，便于同口径比较；(iii) 原文的 SCA 依赖完整复信道与逐拍凸迭代，在本文的标量 $1/M$ 等效信道下无法原样落地。原文其余环节的对应关系是：式 (19) 的分段线性 $f(\rho)$ 直接用于计算 $p_{\rm comp}=p_0\sum_k f(\rho_k)$；式 (17) 的段中点 0–1 近似与式 (23)(24)(26) 的贪婪 $\rho$ 分配只用于 Zhao-Ref（照抄 Algorithm 1，3.2 节末），作为一致性参照，不进入 PSCom-RSMA+；式 (31)–(43) 对应上述闭式 $\mathbf a$。

需要强调，PSCom-RSMA+ 与原文 Algorithm 3 共用同一问题与同一信道模型，但求解路径不同；本文不把 PSCom-RSMA+ 的结果宣称为原文算法的性能上界，只把它作为同口径下可复算的强数值参照，并与照抄 Algorithm 1 的 Zhao-Ref 相互校验。

## 3.2 PSCom-RSMA+：p_c 网格、ρ 坐标搜索与闭式 a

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

其可行条件为 $\sum_k a_k^{\rm lo}\le r_0^c$；若该条件不成立则该 $(\boldsymbol\rho,\xi)$ 候选不可行。式 (3-2) 是式 (31)–(43) 在固定 MRT 等功率下的退化，不是原文 SCA 的迭代近似。

**$\rho$ 坐标搜索。** 记 $\mathcal G_\rho=\{1.00,0.85,0.70,0.55,0.40,0.30,0.25\}$。先对 7 个均匀候选 $\rho_k=r\in\mathcal G_\rho$ 按闭式 $\mathbf a$ 打包，取可行且 $\sum_k c_k$ 最大者为起点；随后做两趟：按 $k=1,\dots,K$ 依次把 $\rho_k$ 换成 $\mathcal G_\rho$ 中每个值（其余用户与 $\xi$ 固定），每个候选都重算闭式 $\mathbf a$，保留可行且 $\sum_k c_k$ 最大者。默认点的 13 个 $\xi$ 候选在全部 480 拍都可行（`fallback=0`，每拍可行候选数均值 13.0）。

**$p_c$ 网格。** 每拍在 13 点集合

$$
\xi\in\{0,\ 0.05,\ 0.10,\ 0.20,\ 0.30,\ 0.40,\ 0.50,\ 0.60,\ 0.70,\ 0.80,\ 0.90,\ 0.95,\ 1.00\}
$$

上逐点执行上述 $\rho$ 搜索与闭式 $\mathbf a$，取 $\sum_k c_k$ 最大者。默认点（$p_0=0.005$ W、$P_{\max}=1$ W）实测只选中两档：$\xi=1.00$ 共 412/480 拍（85.8%），$\xi=0.95$ 共 68/480 拍（14.2%），其余 11 档均为 0 拍；$p_0=0.05$ W 时 480/480 拍选 $\xi=1.00$，与 NOMA 逐位相等；$P_{\max}=0.25$ W 时 480/480 拍选 $\xi=0.95$。固定 $\xi=0.2$ 的 **PSCom-RSMA(0.2)** 作为消融参照：其余与 PSCom-RSMA+ 相同，用来隔离自适应 $p_c$ 的贡献。

综上，单拍 PSCom-RSMA+ 的求解流程为：读取 $\gamma_{0,k}$；对每个 $\xi\in\Xi$，先以 7 个均匀 $\rho$ 起点选优，再作两趟逐用户坐标搜索，每次候选用闭式 $\mathbf a$ 计算 $\sum_k c_k$ 并检查可行性；在 13 个 $\xi$ 中取 $\sum_k c_k$ 最大者；把 $(\xi^*,\boldsymbol\rho^*,\mathbf a^*)$ 编码为环境动作（选中 0/1 时 pin $p_c$ 区间）并执行。

**编码与可执行范围。** 求解器在真实 $\rho$、$\mathbf a$ 上排序，动作则经环境解码执行。环境把 $\rho$ 的 logit 截在 $\pm3$：$\rho_k=0.25+0.75\sigma(\operatorname{clip}(z_k,-3,3))$，故**可执行 $\rho\in[0.2856,0.9644]$**，求解器网格中的 $\rho=1$ 与 $0.25$ 分别被执行到 0.9644 与 0.2856。$p_c/P_{\rm tx}$ 的内部点用 $\sigma(z)$ 反解（$z\in[-3,3]$ 覆盖 $[0.0475,0.9526]$），**端点 0 与 1 通过把环境 `rho_c_min/max` 临时钉到目标 $\pm10^{-4}$ 实现精确执行**；$\mathbf a$ 的 softmax 编码同样在 logit $\pm3$ 处截断。上述截断对所有解析策略一致，评分以环境实际执行值为准。

为核对 Algorithm 1 本身，本文另保留 **Zhao-Ref**：固定 $\xi=0.2$，用 Algorithm 1 的贪婪 $\rho$（式 (23)(24)(26)）与闭式 $\mathbf a$ 交替 8 次；它只作一致性参照，不参与 proposed 与基线的比较。

## 3.3 三个基线

Zhao 原文 §IV 只点名 PSCom-NOMA、PSCom-SDMA、Non-semantic-RSMA 三个基线，未给出显式速率公式；下面按 RSMA 的标准特例显式化。三者共用同一 MRT 等功率、$1/M$ 干扰修正、同一编码与评测协议；除注明外，$\rho$ 的 7 点坐标搜索（两趟）与闭式 $\mathbf a$ 逻辑同 3.2 节。所有比较线使用同一套候选生成与编码（同样的 $\rho$ 网格、闭式 $\mathbf a$、端点 pin 与 repair 开关），差异只在多址结构、是否压缩和 $p_c$ 取值范围；因此表 5-1 的差值可归因于这些结构差异，而非求解精度或编码口径的不同。

1. **PSCom-NOMA（仅公共流）**：$\xi=1$，$p_c=P_{\rm tx}$，$p_k=0$，$a_k$ 按式 (3-2) 的闭式解取 $r_k^p=0$，即 $c_k=a_k/\rho_k$，$r_0^c=\min_k B\log_2(1+P_{\rm tx}\gamma_{0,k})$；$\rho$ 坐标搜索同上，可行性条件为 $\sum_k c_{\min}\rho_k\le r_0^c$。
2. **PSCom-SDMA（仅私有流）**：$\xi=0$，$p_c=0$，$p_k=P_{\rm tx}/K$，$\mathbf a=0$，$c_k=r_k^p/\rho_k$；$\rho$ 坐标搜索同上，可行性条件为 $\sum_k[c_{\min}\rho_k-r_k^p]_+\le0$。它等价于把 RSMA+ 的公共流功率钉在 0。
3. **Non-semantic-RSMA（无语义压缩）**：$\rho_k=1$、$p_{\rm comp}=0$、$P_{\rm tx}=P_{\max}$；公共功率占比在 $\xi\in\{0.1,0.2,0.3,0.4\}$ 上逐拍取 $\sum_k c_k$ 最大者，$p_c=\xi P_{\max}$，$p_k=(1-\xi)P_{\max}/K$。速率仍按上式计算；令 $a_k^{\rm lo}=[c_{\min}-r_k^p]_+$，可行时 $a_k=a_k^{\rm lo}+(r_0^c-\sum_j a_j^{\rm lo})/K$，$c_k=a_k+r_k^p$。它保留公共流与 RSMA 速率结构，但 $\rho\equiv1$、无计算功耗，用于隔离语义压缩的贡献。Non-semantic 的 $\xi$ 只在 4 点取值，不使用 13 点网格，以免把本文的自适应 $\xi$ 策略赋予非语义基线。

从可行集看，PSCom-NOMA 与 PSCom-SDMA 是 RSMA 的两个退化端点：前者只保留公共流（$\xi=1$、$p_k=0$），后者只保留私有流（$\xi=0$、$\mathbf a=0$）；Non-semantic-RSMA 则保留 RSMA 的公共/私有流结构但关闭语义压缩（$\rho=1$、$p_{\rm comp}=0$）。三者与 PSCom-RSMA+ 一起，构成"公共流有无 × 语义压缩有无 × 公共功率是否自适应"的对照。

## 3.4 DDPG 求解式 (12)

把式 (12) 的逐时隙求解写成 MDP：状态为上一拍观测，动作为 $(\xi,\mathbf a,\boldsymbol\rho)$，环境按 3.2 节的映射解码并返回 $\sum_k c_k$。本文在标准 DDPG 上加入双 Q 取小、目标网络、延迟 actor 更新与目标策略平滑（TD3-lite 式实现）。

**观测（$3K+3$ 维，$K=8$ 时为 27 维）**

$$
\mathbf s_t=\Big[\tfrac{1}{10}\log_{10}\gamma_{0,k}\ (K),\ \tfrac{a_k^{\rm prev}}{r_{0,c}^{\rm prev}}\ (K),\ \rho_k^{\rm prev}\ (K),\ \bar x,\ \bar a,\ \bar\rho\ (3)\Big],
$$

其中后三维为前三个 $K$ 维分块的均值；上一拍动作回灌使环境具有时隙间记忆。

**动作（$2K+1$ 维，$K=8$ 时为 17 维）**：网络原始输出经 $\tanh$ 与 `out_scale=2.0` 截在 $[-2,2]$，解码为

$$
\xi=\sigma(\tilde a_0),\qquad a_k=r_0^c\,\frac{e^{\tilde z_k}}{\sum_j e^{\tilde z_j}},\qquad \rho_k=0.25+0.75\,\sigma(\tilde u_k),
$$

其中 $\tilde a_0,\tilde{\mathbf z},\tilde{\mathbf u}$ 为三块原始动作。于是 $\sum_k a_k=r_0^c$、$a_k\ge0$、$\rho_k\in[0.25,1]$ 按构造满足；功率不单独设动作，剩余功率全部用于发射，式 (12a) 按构造取等。

**奖励**。记同一 reset 信道下 Even 参考动作（$\xi=0.31$、$\mathbf a$ 均匀、$\rho=0.9$）的 $\sum_k c_k$ 为 $c_{\rm scale}$，则

$$
r=\frac{\sum_k c_k}{c_{\rm scale}}-1-\frac{5\,(c_{\min}-\min_k c_k)_+}{c_{\min}}-\frac{5\,(\text{power}-P_{\max})_+}{P_{\max}}.
$$

第一项对应相对 Even 的提升，后两项为式 (12e)(12a) 的软罚。**c_min 可行性投影（`repair_cmin`）**：记 $a_{{\rm lo},k}=[c_{\min}\rho_k-r_k^p]_+$，若 $\sum_k a_{{\rm lo},k}\le r_0^c$，则把解码出的 $\mathbf a$ 投影为 $a_k=a_{{\rm lo},k}+(r_0^c-\sum_j a_{{\rm lo},j})\,a_k^{\rm frac}$；否则保留原 $\mathbf a$ 并由罚项处理。它只改 $\mathbf a$ 的分配、不改模型与动作输出；本文 DDPG 的训练与评测均开启该投影。

**训练**：4 个训练 seed（0–3）、24k 交互步（800 episode × 30 步，共 46,402 次梯度更新）；actor/critic 为 64×64 两层 tanh MLP，batch 128，warmup 800，UTD 2，$\gamma=0.99$，学习率 $3\times10^{-4}$/$10^{-3}$，软更新 $\tau=0.005$，actor 延迟 2，目标策略噪声 0.2，探索噪声 0.5→0.08（6000 步线性退火）；评测取确定性动作。

DDPG 直接优化 $2K+1$ 维连续动作，不需要对分段函数 $f(\rho)$ 做凸化或逐拍迭代；代价是需要 4×24k 步离线训练。训练完成后在线只需一次 actor 前向，与 3.5 节的 $O(1)$ 推理一致。

实现上，观测在进入 actor/critic 前按在线二阶矩标准化（均值与方差递推更新，初始方差置 1），以消除 $\log_{10}\gamma_0$、$a$ 占比与 $\rho$ 的量纲差异；奖励以 Even 为尺度可写成"相对 Even 的倍数减一"，数值尺度约在 $[-1,4]$，避免把 $10^8$ 量级的速率直接送入 critic。这些细节均为实现选择，不改变式 (12) 的问题。

**动作范围的限制**：由于原始动作被 `out_scale=2.0` 截在 $[-2,2]$，DDPG 可表示的范围为

$$
p_c/P_{\rm tx}\le\sigma(2)=0.881,\qquad
\rho\in[0.25+0.75\sigma(-2),\,0.25+0.75\sigma(2)]\approx[0.34,0.91],
$$

窄于解析线可执行的 $[0.2856,0.9644]$，尤其到不了 $\rho=1$ 与 $\xi=1$。该限制属于动作参数化的局限，其影响在 5.6 节单独诊断。

## 3.5 复杂度

单拍一次 PSCom-RSMA+ 需对 13 个 $\xi$ 候选各做一次 `solve_coord`。一次 `solve_coord` 先评估 7 个均匀 $\rho$ 起点，再两趟对 $K$ 个用户各试 7 个 $\rho$ 值，共 $7+2K|\mathcal G_\rho|=119$ 次候选打包；每次打包计算 $K$ 个用户的 $r_k^c,r_k^p$、$f(\rho)$ 与闭式 $\mathbf a$，为 $O(K)$。故单个 $\xi$ 约 $O(|\mathcal G_\rho|K^2)$，13 点合计 $O(|\xi|\,|\mathcal G_\rho|K^2)$（本实现约 $1.5\times10^3$ 次打包/拍、每次 $O(K)$）；若按 $|\mathcal G_\rho|$ 与 $K$ 同阶粗略记，可写成 $O(|\xi|\cdot|\mathcal G_\rho|^2\cdot K)$。NOMA、SDMA 少一维 $\xi$ 搜索，约为 PSCom-RSMA+ 的 $1/13$；Non-semantic 只有 4 个 $\xi$ 候选且 $\rho$ 固定；Zhao-Ref 的贪婪 $\rho$ 一次为 $O(K^2)$。DDPG 在线只需一次 actor 前向：$K=8$ 时为 $27\to64\to64\to17$ 的 MLP，约 $7.1\times10^3$ 个权重、$O(1)$ 乘加，与网格搜索的候选数无关；训练成本为 4 seed × 24k 步，在线推理快是其相对解析搜索的主要优势。

## 3.6 小创新：学习—解析混合策略（DDPG-A）

5.6 节的诊断表明，纯 DDPG 的 $2K+1$ 维动作在 24k 步后仅达 PSCom-RSMA+ 的 67.7%；差距并不来自 $p_c$（$p_c\le0.881$ 的截断只解释 13.9%），而主要来自 $\rho$ 与 $\mathbf a$。另一方面，式 (12) 的结构给出一个廉价子问题：给定 $p_c$，$\rho$ 的 7 点坐标搜索（$O(|\mathcal G_\rho|K^2)$）与 $\mathbf a$ 的闭式最优解（3.2 节）即可求解。据此本文给出一个轻量混合策略 **DDPG-A**（DDPG + Analytic）：

1. **学习层**：沿用 3.4 节训练好的 DDPG actor，取其对当前观测的第 0 维输出，即公共功率占比 $\xi=p_c/P_{\rm tx}\in[0.0475,0.881]$；
2. **解析层**：以 $\xi$ 为输入调用 `solve_coord(g0, rho_c=ξ)`——对 $\rho$ 做 7 点坐标搜索（两趟），每次用闭式 $\mathbf a$ 求公共速率分配；把得到的 $(\rho^*,\mathbf a^*)$ 经 `_encode_solver_action` 编回环境动作，交给同一 `env.step` 执行（同一 repair 投影、同一功率口径）；
3. **不重训 actor**：与 5.6 节同一批 4 个 ckpt、同一评测 seed 一一对应。

即“**DDPG 只决定公共功率占比，解析层负责压缩比与速率分配**”：动作维度由 $2K+1=17$ 降为 1 维标量 $\xi$，其余由模型结构补齐。为拆开归因，另设中间变体 **DDPG+闭式a**：保留 actor 的 $p_c$ 与 $\rho$，仅把 $\mathbf a$ 换成闭式最优（不调用坐标搜索）。

# 第 4 章 仿真设置

## 4.1 场景与参数

主场景为 3GPP TR 37.885 highway LOS 下行：单 RSU 配置 $M=4$ 根天线、MRT 等功率波束，同时服务 $K=8$ 辆单天线车，车速 $v=50$ km/h，载频 $f_c=5.9$ GHz，带宽 $B=10$ MHz。小尺度衰落按期望并入 MRT 阵增益（$\gamma_{0,k}$ 已含 $M$），阴影按 50 m 去相关距离随车辆移动更新，车辆位置按 $v$ 推进。路损

$$
\mathrm{PL}(d)=38.77+16.7\log_{10}(d_{\rm m})+18.2\log_{10}(f_{c,\rm GHz})\ {\rm dB},
$$

$f_c=5.9$ GHz 时 100 m 处为 86.2 dB，对应 $\alpha=1.67$；阴影服从 $\mathcal N(0,3^2)$ dB；车辆与 RSU 的距离 $d\in[30,300]$ m。噪声功率谱密度为 $-174$ dBm/Hz 加 7 dB 噪声系数（即 $-167$ dBm/Hz）。每个时隙 5 ms、每个 episode 30 步；车辆位置随时隙推进，阴影按 50 m 去相关距离更新。系统总功率 $P_{\max}=1$ W（30 dBm），计算功率 $p_{\rm comp}=p_0\sum_k f(\rho_k)$，$p_0=0.005$ W；公共功率占比 $p_c/P_{\rm tx}\in[0,1]$；$\rho_{\min}=0.25$，$c_{\min}=2\times10^5$ bps；$f(\rho)$ 取 $D=3$、$C=(1.0,0.70,0.40,0.25)$、$A=(-1,-3,-6)$、$B=(2.0,3.4,4.6)$。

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
| 计算功率系数 $p_0$ | 0.005 W | 本文设定（Zhao 仅写 $p_0>0$） |
| 分段数 $D$ | 3 | 本文设定（Zhao 图示 3 段，未给数值） |
| 段边界 $C$ | $(1.0,0.70,0.40,0.25)$ | 本文设定 |
| 段斜率 $A$ | $(-1,-3,-6)$ | 本文设定 |
| 段常数 $B$ | $(2.0,3.4,4.6)$ | 由 $f(1)=1$ 与段间连续反解（本文设定） |
| 压缩比下界 $\rho_{\min}$ | 0.25 | 本文设定 |
| 最小语义速率 $c_{\min}$ | $2\times10^5$ bps | 本文设定 |
| 时隙 / episode | 5 ms × 30 步 | 本文设定 |
| 评测协议 | 4 评测 seed × 4 episode（480 步/策略），同一批信道 | 本文评测协议（Zhao 未给） |

注：Zhao 原文只给出 $M$、$B$、$P^{\max}$、$p_0$、$D$、$\{A_d,B_d,C_d\}$、$\rho_k^{\min}$、$c_k^{\min}$ 等符号，未给具体数值；标为"本文设定"的行均为原文未给、由本文取定。原文 §IV 的仿真配置为 $K=4$、$M=8$、$P_{\max}=30$ dBm、$B=10$ MHz、路损 $128.1+37.6\log_{10}d_{\rm km}$、阴影 4 dB，与本文主场景不同，绝对数值不可直接横向比较，见 4.3 节。

## 4.2 评测协议与训练设置

解析线、Random 与 Even 均在 4 个评测 seed（2000–2003）× 4 个 episode × 30 步 = **480 步/策略** 上评测；每个 seed 新建环境，同一 seed、同一 episode 下各策略从相同初始信道出发并经历相同的信道演化。DDPG 使用确定性动作；Random 固定随机种子 0；其余解析策略为确定性规则。所有策略开启 `repair_cmin`；解析线的 4 个 seed 对应环境种子 2000–2003。

指标定义：$\sum_k c_k$ 为每步 $K$ 个用户语义速率之和的均值（bps）；`c_min_ok` 为逐拍示性 $\mathbf 1[\forall k,c_k\ge c_{\min}]$ 的均值；`reward` 为逐拍环境奖励的均值；`power` 为总功率均值。主表中解析线、Random、Even 的 `±` 为 4 个 seed 均值之间的样本标准差（ddof=1；$n=4$）；Random 与 Even 的 bench 只记录 480 步内的 step std，本文在表中注明而不冒充 seed std；DDPG-24k 的 `±` 为 4 个训练 ckpt 各自 480 步 eval 均值的 seed std，其聚合 `n_steps=1920`（4 ckpt × 480）。DDPG 的训练与评测均开 `repair_cmin`，每个 ckpt 在与解析线相同的评测集（2000–2003）上快评。

评测 seed 与训练 seed 不重叠（训练 0–3、评测 2000–2003）；同一评测 seed 的信道序列对全部策略一致。DDPG 的 4 个 ckpt 共用同一评测集，因此其 seed std 反映训练随机性而非评测样本差异。`c_scale` 由每个 episode reset 时的 Even 决定；主表所有线的 `c_min_ok`=1、`power`=1，故 reward 即相对 Even 的倍数减一，Even 的 reward 约为 0。

**DDPG 训练设置**：4 个训练 seed（0–3），每个 24k 交互步（800 episode × 30 步，46,402 次梯度更新）；actor/critic 为 64×64 两层 tanh MLP，batch=128，warmup=800，UTD=2，$\gamma=0.99$，学习率 actor $3\times10^{-4}$、critic $10^{-3}$，软更新 $\tau=0.005$，actor 延迟 2，目标策略噪声 0.2，探索噪声 0.5→0.08（6000 步线性退火）；评测取确定性动作。

**单因素扫描**：在默认点基础上每次只改一个参数——$p_0\in\{0.001,0.002,0.005,0.01,0.02,0.05\}$ W（6 点）、$P_{\max}\in\{0.25,0.5,1,2,4\}$ W（5 点）、$B\in\{5,10,20,40\}$ MHz（4 点）、噪声功率倍数 $\{0.5,1,2,4\}$（4 点）。扫描点均用 4 评测 seed × 4 episode = 480 步/策略/点的同一协议，解析线全开 repair；带宽扫描同时设置 `env.p.B_hz` 与信道 `bw_hz`，噪声扫描缩放信道 `n0_w_per_hz`。

这四组扫描对应 Zhao 原文 Fig.6–9 的单变量设置（$p_0$、$P_{\max}$、$B$、噪声功率），便于对照其定性趋势；本文未重复 Zhao 的计算功率占比扫描，也不对扫描点重训 DDPG。

## 4.3 与 Zhao 原设置的差异及一致性旁证

Zhao 原文 §IV 的仿真配置为 $K=4$、$M=8$、$P_{\max}=30$ dBm、$B=10$ MHz、路损 $128.1+37.6\log_{10}d_{\rm km}$（$d$ 单位 km）、阴影 4 dB；本文主场景为 $K=8$、$M=4$、$P_{\max}=1$ W（30 dBm）、$B=10$ MHz、3GPP TR 37.885 highway LOS（$\alpha=1.67$、86.2 dB@100 m、3 dB 阴影、$d\in[30,300]$ m）。两者路损、天线数、用户数与信道均不同，绝对数值不可直接对比，本文比较的是同一场景、同一协议下的相对排序与增益。

为核对实现的一致性，本文另在 Zhao 原设置下（$K=4$、$M=8$、30 dBm、$B=10$ MHz、$128.1+37.6\log_{10}d_{\rm km}$、4 dB 阴影、$d\sim U(50,500)$ m、静态 block fading，4 评测 seed × 4 episode）复算：PSCom-RSMA+ 为 $35.97\times10^7$ bps，PSCom-SDMA 为 $25.81\times10^7$ bps，前者高 39.4%，与 Zhao 原文"RSMA 高于 SDMA"的定性结论一致，说明本文实现并非在所有信道下都把 RSMA 压成 SDMA；该设置只用于这一项一致性旁证，不与主表比较绝对数值。该复算中 NOMA 为 $25.03\times10^7$ bps、略低于 SDMA，主要受 $\rho/\mathbf a$ 编码损失影响，因此不将 NOMA 行纳入一致性判断。

场景选择上，本文曾以 UMa-NLOS（600 m、6 dB 阴影）作压力场景：最弱用户锁死 $r_0^c$、逐拍最优 $p_c\to0$，RSMA 与 SDMA 几乎重合；该结果仅作条件性对照（见附录），主场景据此采用 highway LOS。

# 第 5 章 结果

本章报告 V2X highway LOS 默认点（$K=8$、$v=50$ km/h、$p_0=0.005$ W、$P_{\max}=1$ W、$B=10$ MHz、噪声倍数 1）的结果。除特别注明外，数值为 4 个评测 seed（2000–2003）× 4 episode = 480 步/策略的均值，`±` 为 4 个 seed 均值的样本标准差（ddof=1）。所有解析线、Random、Even 与 DDPG-24k 的 `c_min_ok` 均为 1.0000、`power` 均为 1.0000，故 reward $=\sum_k c_k/\sum_k c_{k,\rm Even}-1$，其排序与 $\sum_k c_k$ 相同。

## 5.1 主结果

**表 5-1 V2X highway LOS 默认点主结果（$K=8$，$v=50$ km/h；解析线/Random/Even 为 4 评测 seed × 4 episode = 480 步/线，DDPG 为 4 个 ckpt × 480 = 1920 步；repair_cmin 开）**

| 排名 | 策略 | $\sum_k c_k$（$\times10^8$ bps） | `c_min_ok` | reward |
|---:|---|---:|---:|---:|
| 1 | **PSCom-RSMA+** | **3.7086 ± 0.0482** | 1.0000 | +3.984 |
| 2 | PSCom-NOMA | 3.6172 ± 0.0840 | 1.0000 | +3.861 |
| 3 | DDPG-24k | 2.5098 ± 0.0996 | 1.0000 | +2.373 |
| 4 | PSCom-RSMA(0.2) | 2.1759 ± 0.0002 | 1.0000 | +1.924 |
| 5 | PSCom-SDMA | 1.8262 ± 0.0001 | 1.0000 | +1.454 |
| 6 | Random | 1.3676（step std 0.2926） | 1.0000 | +0.838 |
| 7 | Even | 0.7441（step std 0.0001） | 1.0000 | 0.000 |
| 8 | Non-semantic-RSMA | 0.7087 ± 0.0001 | 1.0000 | −0.048 |
| 9 | Zhao-Ref（Alg. 1） | 0.6443（step std 0.0001） | 1.0000 | −0.134 |

表 5-1 数据来源：`code/results/zhao_los_A/sweep_p0_summary.csv`（$p_0=0.005$ 行，解析线）、`code/results/zhao_bench_los_repair/bench.csv`（Random、Even、Zhao-Ref）、`code/results/zhao_ddpg_los_s{0..3}/eval_quick.csv`（DDPG）。DDPG 为 4 个 ckpt × 480 步聚合（`n_steps=1920`）；Random、Even、Zhao-Ref 仅有 480 步 step std，其余 `±` 为 4 seed 间 std。表 5-1 含 8 条主对比线与附加参照 Zhao-Ref（Alg. 1）。

表 5-1 的排序为 PSCom-RSMA+ > PSCom-NOMA > DDPG-24k > PSCom-RSMA(0.2) > PSCom-SDMA > Random > Even > Non-semantic-RSMA > Zhao-Ref（Alg. 1）。PSCom-RSMA+ 的 $3.7086\times10^8$ bps 比 NOMA 高 2.53%（配对 $t$ 检验 $n=4$，差 $+9.14\times10^6$ bps、$t=1.48$、$p=0.236$，不显著；seed 2003 两者并列），比固定 $p_c=0.2$ 的 PSCom-RSMA(0.2) 高 70.4%，比 SDMA 高 103.1%，比 Non-semantic-RSMA 高 423.3%（即高 4.23 倍、约 5.23×）；NOMA 比 SDMA 高 98.1%。DDPG-24k 的 $2.5098\times10^8$ bps 为 PSCom-RSMA+ 的 67.7%、NOMA 的 69.4%，比 PSCom-RSMA(0.2) 高 15.3%、比 SDMA 高 37.4%、比 Random 高 83.5%、比 Even 高 237.3%、比 Non-semantic-RSMA 高 254.1%、比 Zhao-Ref 高 289.5%。它在 8 条主对比线中列第 3，低于 RSMA+ 与 NOMA，但高于其余基线。Even 是 $p_c=0.31$、$\rho=0.9$、$\mathbf a$ 均匀的固定弱参考线，Random 已比 Even 高 83.8%，因此 DDPG 相对 Even 的 237.3% 应结合 Random、PSCom-RSMA(0.2) 等对照解读。Zhao-Ref（照抄 Algorithm 1、固定 $p_c=0.2$）仅 $6.443\times10^7$ bps（0.866×Even），低于 Even，故只作 Algorithm 1 的一致性参照，不参与 proposed 与基线的比较。所有 9 行的 `c_min_ok`=1.0000、`power`=1.0000；例如 RSMA+ 的 reward 为 $3.7086\times10^8/7.4413\times10^7-1=+3.984$。相对 Even 的倍数依次为 4.984×（RSMA+）、4.861×（NOMA）、3.373×（DDPG）、2.924×（RSMA(0.2)）、2.454×（SDMA）、1.838×（Random）、1.000×（Even）、0.952×（NonSem）、0.866×（Zhao-Ref）。

值得注意的是，Non-semantic-RSMA（$0.7087\times10^8$）甚至略低于 Even（$0.7441\times10^8$，约低 4.8%）：Even 虽固定 $p_c=0.31$、$\rho=0.9$，但仍使用语义压缩；这说明在 LOS 高 SNR 默认点，语义压缩本身是 PSCom 系线领先的必要条件，而无压缩的 RSMA 仅靠公共流结构不足以超过弱 Even。

## 5.2 $p_0$ 扫描

![图 5-1 p0 对 Σc 的影响（4 seed）](../code/figs/los/fig_p0.png)

**图 5-1** p0 对 Σc 的影响（4 seed）。

图 5-1 给出 $p_0$ 从 0.001 W 增至 0.05 W 时 5 条解析线的 $\sum_k c_k$（6 点，4 seed 均值，误差棒为 seed std）。PSCom-RSMA+ 由 $4.3139\times10^8$ 降至 $3.2144\times10^8$ bps（−25.5%），NOMA 同样下降 25.5%（$4.3121\to3.2144\times10^8$）；SDMA 下降 21.8%（$1.8262\to1.4273\times10^8$），PSCom-RSMA(0.2) 下降 19.6%，Non-semantic-RSMA 因 $p_{\rm comp}=0$ 全程恒定在 $0.7087\times10^8$。$p_0=0.005\to0.01$ W 的 +0.4% 微回弹在 seed std 内，整体仍随 $p_0$ 增大而下降。机理上，$p_0$ 增大使 $p_{\rm comp}=p_0\sum_k f(\rho_k)$ 在 $P_{\max}$ 中的占比由 2.3% 升至 50.7%，可用于发射的 $P_{\rm tx}=P_{\max}-p_{\rm comp}$ 下降。RSMA+ 对 NOMA 的优势随 $p_0$ 先扩大后收窄：$p_0=0.001/0.002$ W 时几乎并列（+0.04%/+0.06%），0.005/0.01/0.02 W 时分别为 +2.53%/+3.76%/+6.83%，$p_0=0.05$ W 时 480/480 拍选 $p_c=1.00$，两者逐位相等（$3.2144\times10^8$）。6/6 个扫描点满足 RSMA+ ≥ NOMA > PSCom-RSMA(0.2) > SDMA > Non-semantic-RSMA。这一先扩大后收窄与候选 $p_c$ 的变化一致：$p_0$ 由 0.001 增至 0.02 W 时，选 $p_c=0.95$ 的拍数由 37 增至 142，至 0.05 W 降为 0（480/480 拍选 1.00）；压缩功耗越贵，RSMA+ 的最优公共/私有分工越向 NOMA 端点收缩。

## 5.3 $P_{\max}$ 扫描

![图 5-2 Pmax 对 Σc 的影响（4 seed）](../code/figs/los/fig_pmax.png)

**图 5-2** Pmax 对 Σc 的影响（4 seed）。

图 5-2 给出 $P_{\max}$ 从 0.25 W 增至 4 W 时各线的 $\sum_k c_k$（5 点，4 seed 均值）。NOMA 单调上升：$2.8402\to5.0093\times10^8$ bps（+76.4%）；RSMA+ 非单调，依次为 $3.8941\to3.7679\to3.7086\to4.3014\to5.0093\times10^8$（对应 0.25/0.5/1/2/4 W）。$P_{\max}=0.25$ W 时 RSMA+ 比 NOMA 高 37.1%（$3.8941$ vs $2.8402\times10^8$，配对 $p=5.2\times10^{-5}$）；0.5 W 时高 14.4%（$p=0.0057$）；$P_{\max}\ge2$ W 时 480/480 拍选 $p_c=1.00$，与 NOMA 逐位相等（2 W：$4.3014\times10^8$；4 W：$5.0093\times10^8$）。RSMA+ 的 $p_c$ 选择随 $P_{\max}$ 从 0.95 为主切到 1.00：0.25 W 时全选 0.95，0.5 W 时 282/480 拍选 0.95，1 W 时以 1.00 为主（412/480），2 W 起全选 1.00。SDMA、PSCom-RSMA(0.2) 与 Non-semantic-RSMA 几乎不变（+0.2%～+0.3%）；NOMA 无私有流干扰，公共流速率随功率提高，故单调上升。5/5 个扫描点满足 RSMA+ ≥ NOMA > PSCom-RSMA(0.2) > SDMA > Non-semantic-RSMA。RSMA+ 在 0.25→1 W 的回落与其候选由 0.95 为主切到 1.00 为主同步发生（选 0.95 的拍数由 480 降至 282、68）；至 2 W 起全选 1.00 后又随 NOMA 一起上升。这说明 RSMA+ 的增益并非随功率先验单调，而取决于公共/私有流的最优分工：低功率时让出 5% 给私有流更划算，高功率时公共流占满更优。

## 5.4 带宽 $B$ 扫描

![图 5-3 带宽 B 对 Σc 的影响（4 seed）](../code/figs/los/fig_bandwidth.png)

**图 5-3** 带宽 B 对 Σc 的影响（4 seed）。

图 5-3 给出 $B$ 从 5 MHz 增至 40 MHz 时各线的 $\sum_k c_k$（4 点，4 seed 均值）。RSMA+ 由 $2.1367\times10^8$ 增至 $15.7488\times10^8$ bps（×7.37）；NOMA 由 $2.1367\times10^8$ 增至 $11.7416\times10^8$（×5.50，亚线性）；SDMA 由 $0.9132\times10^8$ 增至 $7.2980\times10^8$（×7.99）；PSCom-RSMA(0.2) 与 Non-semantic-RSMA 也近似线性（分别 ×7.99、×7.98）。$B=5$ MHz 时 RSMA+ 与 NOMA 同为 $2.1367\times10^8$（两者 480/480 拍选 $p_c=1.00$）；$B=10/20/40$ MHz 时 RSMA+ 分别为 $3.7086/7.5017/15.7488\times10^8$，NOMA 为 $3.6172/6.6600/11.7416\times10^8$，$B=40$ MHz 时 RSMA+ 领先 NOMA 34.1%。NOMA 的公共流受最弱用户限制，且 $B$ 增大时其计算功耗占比由 9.1% 降至 5.1%（$\rho$ 上移、压缩强度减弱），故增长明显亚线性；SDMA 与固定 $p_c=0.2$ 的 PSCom-RSMA(0.2) 在全部 $B$ 上计算功耗占比保持 11.5%，$P_{\rm tx}$ 不随 $B$ 变，故速率近似严格 $\propto B$；Non-semantic 无计算功耗，同理严格线性。全部 4 点满足 RSMA+ ≥ NOMA > PSCom-RSMA(0.2) > SDMA > Non-semantic-RSMA。RSMA+ 的 ×7.37 也略低于线性，同时其 $p_c$ 候选随 $B$ 增大向 0.95 移动（$B=20$ MHz 时 252/480 拍、$B=40$ MHz 时 477/480 拍）；这一移动与 RSMA+ 的增益略低于线性同步发生，提示其最优公共/私有分工随带宽改变。

## 5.5 噪声功率扫描

![图 5-4 噪声倍数对 Σc 的影响（4 seed）](../code/figs/los/fig_noise.png)

**图 5-4** 噪声倍数对 Σc 的影响（4 seed）。

图 5-4 给出噪声功率倍数取 0.5/1/2/4 时各线的 $\sum_k c_k$（4 点，4 seed 均值）。NOMA 单调下降：$3.9137\to3.6172\to3.3207\to3.0243\times10^8$ bps（−22.7%）；SDMA、PSCom-RSMA(0.2) 与 Non-semantic-RSMA 基本持平（−0.11%～−0.19%）。原因在于：NOMA 只有公共流，其速率直接受噪声限制；SDMA、固定 $p_c$ 的 PSCom-RSMA(0.2) 与 Non-semantic 的私有流在 LOS 高 SNR 下接近干扰受限上限，噪声增加 1 倍几乎不改变其和速率。RSMA+ 非单调：$3.9137\to3.7086\to3.7528\to3.9417\times10^8$。这**不是"加噪有益"**，而是求解器在 $p_c=1.00$ 与 0.95 之间切换的排序失配：随噪声由 0.5× 增至 4×，选中 $p_c=0.95$ 的步数由 0 增至 68、257、480；求解器按理想 $\sum_k c_k$ 选点，而执行时 $\rho=0.25\to0.2856$、$\mathbf a$ 的 logit $\pm3$ 截断与 repair 投影会使 $p_c=1.00$ 的实际和低于 $p_c=0.95$。固定 $p_c=0.95$ 时，seed 2000 首步诊断的实际 $\sum_k c_k$ 随噪声 $4.00\to3.89\times10^8$ 单调下降（$4.0033\to3.9856\to3.9513\to3.8862\times10^8$）。因此 RSMA+ 的回升应读作求解器/编码口径的实现效应，不构成增加噪声有益的证据；同一批信道上固定结构线保持单调或基本持平，也说明该非单调只来自 RSMA+ 的候选选择。B 与噪声共 8 个扫描点均满足 RSMA+ ≥ NOMA > PSCom-RSMA(0.2) > SDMA > Non-semantic-RSMA（其中 $B=5$ MHz 与噪声 0.5× 时 RSMA+ 与 NOMA 并列）。

## 5.6 DDPG 学习曲线与差距诊断

![图 5-5 DDPG-24k 学习曲线（4 seed）](../code/figs/los/fig_learning.png)

**图 5-5** DDPG-24k 学习曲线（4 seed）。

图 5-5 给出 4 个训练 seed 的学习曲线（逐 seed 尾部 25 episode 滑动平均，阴影为 ±1 seed std）。$\sum_k c_k$ 由训练初期的约 $1.24\times10^8$ bps 快速升至 $2.5$–$2.7\times10^8$ 量级，此后在 $2.2$–$2.6\times10^8$ 间波动，末段未见崩溃；24k 步后 4 个 ckpt 的确定性评测聚合为 $2.5098\times10^8\pm9.96\times10^6$ bps（各 seed 为 2.3666/2.5794/2.5171/2.5761×$10^8$），`c_min_ok`=1.0000，reward $=+2.373\pm0.134$。DDPG-24k 低于 PSCom-RSMA+ 与 NOMA，但高于 PSCom-RSMA(0.2)、SDMA、Random、Even 与 Non-semantic-RSMA，在 8 条主对比线中列第 3。从 4 个 ckpt 看，seed 0 偏弱（$2.3666\times10^8$），seed 1–3 在 $2.52$–$2.58\times10^8$，4 个 ckpt 均值的变异系数 CV 为 3.97%；训练末 100 episode 的带噪均值（$2.27$–$2.60\times10^8$）与确定性评测同量级，没有后期发散或崩溃迹象。差距诊断：DDPG actor 的 `out_scale=2.0` 把 $p_c$ 限制在 $\le\sigma(2)=0.8808$；1920 个评测步中 $p_c\ge0.85$ 的步占 96.9%、$a_0\ge1.9$ 的步占 94.8%，$p_c$ 均值为 0.869、最大值为 0.8808，即几乎全程顶在动作上界（$\rho$ 均值 0.444）。而 PSCom-RSMA+ 在默认点 85.8% 的步选 $p_c=1.00$、14.2% 选 0.95，正落在 DDPG 表达不到的区域。为定量分解，把 RSMA+ 的 $p_c$ 网格也限制在 DDPG 可表示的范围（$\le0.88$，即 $\{0,0.05,\ldots,0.85,0.88\}$；480 步全选 0.88），其 $\sum_k c_k$ 仍有 $3.5421\times10^8$ bps（reward +3.760、`c_min_ok`=1.0000），比 DDPG 高 41.1%。完整 RSMA+ → $p_c\le0.88$ RSMA+ 的损失为 $1.665\times10^7$ bps，只占完整 RSMA+ 与 DDPG 差距 $1.199\times10^8$ bps 的 **13.9%**；其余 $1.032\times10^8$ bps（**86.1%**）是 DDPG 相对"同样 $p_c$ 上界的 RSMA+"在 $\rho/\mathbf a$ 分配与逐拍动态优化上的差距。因此 $p_c$ 上界是 binding 但次要的原因，不能把 DDPG 的差距全部归因于 `out_scale=2.0`；即使把 `out_scale` 调到 3.0（$p_c$ 上界抬到 $\sigma(3)\approx0.953$），也不应期待它单独补上 32.3% 的差距。需要说明，$p_c\le0.88$ 的 RSMA+ 仍用同一 $\rho$ 坐标搜索与闭式 $\mathbf a$，不是"DDPG 若放开上界后能达到的严格上界"，$\rho/\mathbf a$ 的 DDPG 能力上限也未单独测量。

## 5.7 小创新：学习—解析混合策略

![图 5-6 混合策略：DDPG 给公共功率，解析层给 ρ 与 a（4 ckpt × 4 seed）](../code/figs/los/fig_hybrid.png)

**图 5-6** 混合策略（DDPG 给公共功率，解析层给 ρ 与 a）。

**表 5-2 混合策略结果（K=8，v=50 km/h，4 ckpt × 4 seed = 1920 步/线）**

| 策略 | $\sum_k c_k$（bps） | ± | `c_min_ok` | reward |
|---|---:|---:|---:|---:|
| DDPG-24k | 2.5098e8 | 9.96e6 | 1.000 | +2.373 |
| DDPG+闭式a | 2.6098e8 | 7.81e6 | 1.000 | +2.507 |
| **DDPG+解析ρ,a（DDPG-A）** | **3.4982e8** | **6.48e6** | **1.000** | **+3.701** |
| PSCom-RSMA+（参照） | 3.7086e8 | 4.82e6 | 1.000 | +3.984 |
| PSCom-NOMA | 3.6172e8 | 8.40e6 | 1.000 | +3.861 |

数据来源：`code/results/zhao_hybrid_ddpg_los/bench.csv` 与 `results/los10_summary/main_table.csv`；± 为 4 个 ckpt 均值的样本标准差（DDPG 三行为 ckpt std，PSCom-RSMA+/NOMA 为 4 seed std，n=480）；全部 `c_min_ok`、`power` 均为 1.000。

图 5-6 与表 5-2 显示：把 $\mathbf a$ 换成闭式解后 DDPG 由 $2.5098\times10^8$ 升到 $2.6098\times10^8$（+4.0%），说明 actor 的 $\mathbf a$ 已接近最优；再把 $\rho$ 也交给解析层后升到 **$3.4982\times10^8$ bps**（+39.4%），为 PSCom-RSMA+ 的 **94.3%**、NOMA 的 96.7%、PSCom-RSMA(0.2) 的 160.8%、SDMA 的 191.5%、NonSem 的 493.6%、Even 的 470.1%、Random 的 255.8%；reward $+3.701$。DDPG-A 的 $p_c$ 均值 0.862，与纯 DDPG 的 0.869 基本一致——**学习层对公共功率的判断并没有错，差距来自 $\rho$ 的学习**，由解析层补上后消失大半。

**解读与边界。** 这是本文在复现之上的小创新：不改模型、不重训网络，仅用式 (12) 的解析结构（闭式 $\mathbf a$ + $\rho$ 坐标搜索）与 1 维学习输出（$\xi$）组合，就把 DDPG 相对强解析参照的差距从 32.3% 收窄到 5.7%。它是“学习配置 + 解析求解”的混合，不是端到端学习；仍需每步做一次 `solve_coord`（约 $10^2$ 次候选打包），在线计算量高于纯 actor 的一次前向。DDPG-A 仍低于 PSCom-RSMA+ 的 $3.7086\times10^8$：其 $\xi$ 来自 actor（均值 0.862），未做 $p_c$ 的局域搜索——若再对 $\xi$ 搜索就退化为 PSCom-RSMA+ 本身。故定位是：**纯学习（DDPG）可作低时延近似；混合（DDPG-A）以可接受的计算量把学习策略拉回解析参照的 94%**；两者都不替代 PSCom-RSMA+ 数值参照。

## 5.8 讨论

从表 5-1 与各扫描看，V2X highway LOS 下的排序与 Zhao 原文**部分一致**：RSMA 类最高（PSCom-RSMA+ $3.709\times10^8$）与非语义 RSMA 最低（$0.709\times10^8$）一致；但 NOMA 与 SDMA 的次序相反——Zhao 原设置下 NOMA 略低于 SDMA（$25.03$ 对 $25.81\times10^7$），本主场景 NOMA（$3.617\times10^8$）高于 SDMA（$1.826\times10^8$）。差异主要在“公共流”这一层：NOMA（仅公共流、$p_c=1$）已达 $3.617\times10^8$、比 SDMA 高 98.1%，与 RSMA+ 仅差 2.53%（不显著）；RSMA+ 的自适应 $p_c$ 只在低 $P_{\max}$（0.25/0.5 W）时带来显著优势（+37.1%/+14.4%）。相对 Non-semantic-RSMA 的 +423.3%（高 4.23 倍）主要来自语义压缩（$\rho<1$、$p_{\rm comp}>0$）——NonSem 本身已含公共流（$\rho=1$、$p_{\rm comp}=0$）。在默认点，RSMA+ 的 $p_c$ 选择集中在 1.00（412/480）与 0.95（68/480），说明高 SNR 的 LOS 下公共流承载了绝大部分功率、RSMA 的私有流增益有限，故 RSMA+ 与 NOMA 的差距小；$P_{\max}=0.25$ W 时 RSMA+ 选 0.95，公共—私有功率折中才带来显著领先（+37.1%，$p=5.2\times10^{-5}$）。这也解释了为什么 NOMA 在默认点排第二：它没有私有流干扰，且与 RSMA+ 共享 $\rho$ 坐标搜索，而 RSMA+ 只在 14.2% 的步保留 5% 私有功率；当 $P_{\max}$ 降到 0.25 W、公共流受功率限制更强时，让出 5% 给私有流的收益才显著。Zhao-Ref（Algorithm 1）在本场景中仅 $6.443\times10^7$ bps、低于 Even，说明固定 $p_c=0.2$ 下照抄 Algorithm 1 的贪婪 $\rho$ 在 LOS 强用户上不划算；本文因此以 PSCom-RSMA+ 为 proposed 数值参照，而不是以照抄 Algorithm 1 作为主参照。

**局限。**（1）**未实现 SCA 与波束 $\mathbf W$ 优化**：所有线固定 MRT 等功率、私有流等功率，交叉项用 $1/M$ 期望修正，未使用完整复信道；PSCom-RSMA+ 只是 13 点 $p_c$ 网格 × 7 点 $\rho$ 坐标搜索 × 闭式 $\mathbf a$ 的数值参照，不是式 (12) 的全局最优，也不等同于 Zhao 的 Algorithm 3。Zhao-Ref 仅作 Algorithm 1 一致性参照。（2）**$\rho$ 与 $p_c$ 的编码截断**：$\rho$ 的 logit 截在 $\pm3$，可执行 $\rho\in[0.2856,0.9644]$，求解器的 $\rho=1$ 与 0.25 被执行到 0.9644 与 0.2856；$p_c$ 端点靠 pin 实现，内部点与 $\mathbf a$ 的 logit 也在 $\pm3$ 截断，repair 投影会重排 $\mathbf a$；理想排序与执行排序的失配导致了 5.5 节 RSMA+ 噪声扫描的非单调（固定 $p_c=0.95$ 首步为 $4.00\to3.89\times10^8$ 单调下降），不能解释为加噪有益。（3）**DDPG 的动作范围与训练预算**：`out_scale=2.0` 使 $p_c\le0.881$、$\rho\in[0.34,0.91]$；仅训练 24k 步、4 个 seed（ckpt），未做 `out_scale=3.0` 重训，未做 DDPG 与解析线的同 seed 配对显著性检验；$p_c$ 上界只解释差距的 13.9%，其余 86.1% 的优化差距来源尚未逐项分离。（4）**场景与参数覆盖有限**：主结果仅为单 $K=8$、单速度 50 km/h；$p_0$、$P_{\max}$、$B$、噪声各只做 4–6 点单因素扫描，未做 $c_{\min}$、$\rho_{\min}$、$C,A$、$M$ 的敏感性；参数多为本文设定，$v$ 等未扫描；Even 是弱参考线（Random 已比 Even 高 83.8%）；默认点 $c_{\min}$ 全程松弛（bench 的 repair 开/关输出字节相同），结论不外推到 $c_{\min}$ 收紧或低 SNR；本文的"语义速率"沿用 Zhao 的速率层模型，未测真实 DeepSC 保真度。此外，曾以 UMa-NLOS 作压力场景时 RSMA 优势消失，故本文结论是 highway LOS 条件下的结论，详见附录。

# 第 6 章 结论与局限

## 6.1 结论

1. **V2X highway LOS 默认点下，PSCom-RSMA+ 数值参照解取得最高语义和速率，排序与 Zhao 原文部分一致。** 在 $K=8$、$v=50$ km/h、$p_0=0.005$ W、$P_{\max}=1$ W、$B=10$ MHz 下，PSCom-RSMA+ 的 $\sum_k c_k=3.7086\times10^8\pm4.82\times10^6$ bps、reward $=+3.984$；比 NOMA 高 2.53%（$n=4$ 配对 $p=0.236$，不显著），比固定 $p_c=0.2$ 的 PSCom-RSMA(0.2) 高 70.4%、比 SDMA 高 103.1%、比 Non-semantic-RSMA 高 423.3%（约 5.23 倍）。全部主表线 `c_min_ok`=1.0000、`power`=1.0000。相对 SDMA 的 +103% 主要来自公共流（NOMA 仅公共流也达 +98.1%）；自适应 $p_c$ 的显著优势只在低 $P_{\max}$。相对 NonSem 的 +423.3% 主要来自语义压缩。
2. **DDPG-24k 学到有效策略，但尚不能替代强解析数值参照。** 4 个训练 seed、24k 步后 DDPG 的 $\sum_k c_k=2.5098\times10^8\pm9.96\times10^6$ bps、`c_min_ok`=1.0000、reward $=+2.373\pm0.134$；为 PSCom-RSMA+ 的 67.7%、NOMA 的 69.4%，但高于 PSCom-RSMA(0.2)（+15.3%）、SDMA（+37.4%）、Random（+83.5%）、Even（+237.3%）与 Non-semantic-RSMA（+254.1%）。差距诊断表明 `out_scale=2.0` 把 $p_c$ 限制在 $\le0.881$，而 RSMA+ 主要在 $p_c=1.00$；但把 RSMA+ 的 $p_c$ 限到 $\le0.88$ 仍有 $3.542\times10^8$ bps，比 DDPG 高 41.1%，故 $p_c$ 上界只解释差距的 13.9%，其余 86.1% 是 $\rho/\mathbf a$ 与逐拍动态优化的差距。
3. **参数扫描给出适用边界与一个应如实说明的实现/编码效应。** $p_0$ 由 0.001 增至 0.05 W 时 RSMA+ 下降 25.5%、NOMA 同降、SDMA 下降 21.8%、NonSem 恒定；$p_0=0.05$ W 时 RSMA+ 与 NOMA 同为 $3.2144\times10^8$（480/480 拍选 $p_c=1.00$）。$P_{\max}$ 增大时 NOMA 单调上升 76.4%，RSMA+ 非单调，在 0.25 W 时领先 NOMA 37.1%（$p=5.2\times10^{-5}$）、在 $\ge2$ W 时与 NOMA 并列；$B$ 由 5 增至 40 MHz 时 RSMA+ 增至 7.37 倍、NOMA 为 5.50 倍（亚线性）、SDMA 为 7.99 倍；噪声增大时 NOMA 下降 22.7%，RSMA+ 的非单调来自求解器候选排序与编码执行的失配（固定 $p_c=0.95$ 时 $4.00\to3.89\times10^8$ 单调下降），不是"加噪有益"。
4. **实现一致性得到旁证，结论具有场景条件性。** 在 Zhao 原设置（$K=4$、$M=8$、30 dBm、$128.1+37.6\log_{10}d_{\rm km}$、4 dB 阴影）下复算：$p_c$ 网格放宽到 $[0,1]$ 时为 PSCom-RSMA+ $43.81\times10^7$ bps 对 PSCom-SDMA $25.81\times10^7$ bps（+69.8%）；旧 $p_c$ 网格（仅到 0.5、被截断）时为 $35.97\times10^7$（+39.4%）。与原文“RSMA 高于 SDMA”一致，但 NOMA 与 SDMA 的次序未复现（附录 B）；该设置与主场景不可直接比数值。主场景的结论限定于 highway LOS、MRT 等功率、单 $K=8$、单速度 50 km/h 与本文参数设定，是条件性结论。

5. **小创新——学习—解析混合策略（DDPG-A）把差距从 32.3% 收窄到 5.7%。** 保留 DDPG 对公共功率占比 $\xi$ 的学习输出，而把压缩比 $\rho$（坐标搜索）与公共速率分配 $\mathbf a$（闭式）交给解析层；无需重训即可把 $\sum_k c_k$ 由 $2.5098\times10^8$ 提到 $3.4982\times10^8$ bps（+39.4%），达 PSCom-RSMA+ 的 94.3%、NOMA 的 96.7%。中间变体（仅把 $\mathbf a$ 换闭式）只 +4.0%，说明差距主要在 $\rho$；该策略为“学习配置 + 解析求解”的轻量混合，仍需每拍一次坐标搜索。

综上，在 V2X highway LOS 主场景下，语义压缩与可自适应公共流使 PSCom-RSMA+ 相对 SDMA 与非语义 RSMA 有明显收益；DDPG 能学到高于多数启发式基线的策略，但与强解析参照仍有约三分之一差距，且差距主要不在 $p_c$ 上界。后续应把波束与私有功率分配纳入模型、改进 DDPG 的动作参数化，并在更多 $K$、速度与信道条件下验证。

## 6.2 局限

- **求解器与波束模型。** 本文未实现原文的 SCA 与波束 $\mathbf W$ 优化，固定 MRT 等功率、私有流等功率与 $1/M$ 期望干扰；PSCom-RSMA+ 是 13 点 $p_c$ 网格 × 7 点 $\rho$ 坐标搜索 × 闭式 $\mathbf a$ 的数值参照，不是全局最优，也不是 Algorithm 3 的复现。把 $\mathbf W$ 或逐用户私有功率纳入优化，是下一步最直接的增益来源。
- **离散化与编码口径。** $\rho$ 的 logit 截断使可执行范围为 $[0.2856,0.9644]$，$p_c$ 端点需 pin，$\mathbf a$ 的 logit 截断与 repair 投影也会改变执行值；理想排序与执行排序的失配使 RSMA+ 在噪声扫描中呈现非单调，固定 $p_c=0.95$ 的首步诊断才恢复单调。更细的 $\rho$ 网格、可微编码或把执行约束纳入候选评分，是消除该实现/编码效应的方向。
- **DDPG 的动作参数化与训练预算。** `out_scale=2.0` 使 $p_c\le0.881$、$\rho\in[0.34,0.91]$，而 LOS 最优 $p_c$ 在 0.95–1.0；只训练 24k 步、4 个 seed，未做 `out_scale=3.0` 重训，也未做 DDPG 与解析线的同 seed 配对显著性检验。$p_c$ 上界只解释差距的 13.9%，余下 86.1% 的 $\rho/\mathbf a$ 与动态优化差距尚未逐项分离，不能据此断言 DDPG 的能力上限。
- **场景、参数与基线覆盖。** 主结果仅覆盖单 $K=8$、单速度 50 km/h、4 个评测 seed × 4 episode；$p_0$、$P_{\max}$、$B$、噪声各只做 4–6 点单因素扫描，主场景未做 $c_{\min}$、$\rho_{\min}$、$C,A$、$M$、$K$、速度的敏感性（旧 UMa-NLOS 场景做过 $c_{\min}$ 投影与敏感性、$K$ 与速度扫描，见附录 E）；参数多为本文设定，Even 是弱参考线，默认点 $c_{\min}$ 全程松弛；语义速率沿用 Zhao 的速率层模型，未测真实 DeepSC 保真度。本文结论不外推到深 NLOS 或其他信道。
