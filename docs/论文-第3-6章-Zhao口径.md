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
