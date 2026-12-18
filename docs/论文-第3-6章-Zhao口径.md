# 第 3 章 方法

> 本章及第 4–6 章沿用第 2 章的模型与式 (12) 编号。Zhao 原文未给数值标注为"本文设定"，非原文算法标注为"本文实现/数值参照"；结果数字照录 `docs/结果-Zhao-*.md`。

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
**c_min 可行性投影（可选，本文实现，非 Zhao 原文）。** 开启 `repair_cmin` 后，对动作解码出的 $\mathbf a$ 做一次投影：记 $a_{{\rm lo},k}=[c_{\min}\rho_k-r_k^p]_+$，若 $\sum_k a_{{\rm lo},k}\le r_0^c$，令 $a_k=a_{{\rm lo},k}+(r_0^c-\sum_j a_{{\rm lo},j})\cdot a_k^{\rm frac}$，从而在 $\sum a_k=r_0^c$、$a_k\ge0$ 不变的前提下使式 (12e) 硬满足；若 $\sum a_{{\rm lo},k}>r_0^c$ 则该拍不可投影，保留原 $\mathbf a$ 并由罚项处理。它只改 $\mathbf a$ 的分配、不改模型；第 5.6 节给出有无投影的对照。

## 3.3 参照解：Zhao-Ref 与 Zhao-Ref+

固定 $\mathbf W$ 为归一化 MRT 等功率波束后，给定 $\boldsymbol\rho$ 的 $\mathbf a$ 子问题退化为线性规划：由式 (12e) 得 $a_k\ge[c_{\min}\rho_k-r_k^p]_+$，由 (12b) 得 $\sum_k a_k\le r_0^c$，目标中 $r_k^p$ 与 $\mathbf a$ 无关，故先满足各用户下界，再把余量全部给 $1/\rho_k$ 最大者。此闭式解以下记为"闭式 $\mathbf a$"，它是式 (31)–(43) 在固定 $\mathbf W$ 下的退化（第 2.6 节）。

- **Zhao-Ref**：照抄 Algorithm 1 的贪婪 $\boldsymbol\rho$（式 (23)(24)(26)）与闭式 $\mathbf a$，两层交替 8 次；$p_c/P_{\rm tx}$ 固定为 0.2。
- **Zhao-Ref+**：在网格 $\{1.00,0.85,0.70,0.55,0.40,0.30,0.25\}$ 上逐用户坐标搜索 $\rho$，每次换 $\rho$ 后重算闭式 $\mathbf a$，扫两遍；$p_c/P_{\rm tx}$ 仍固定为 0.2。它是本文的数值参照解，不是 Zhao 原文算法。

在 MRT 等功率的退化下，Algorithm 1 的压缩收益被计算功耗 $p_0f(\rho)$ 抵消，$\rho$ 落在分段边界 0.7 附近；Zhao-Ref 仅 $2.631\times10^7$，约等于 Even 的 $2.516\times10^7$，故不宜作主参照。Zhao-Ref+ 达 $5.702\times10^7$、`c_min_ok=0.815`，明显高于 Random 与 Even，因此第 5 章以它为数值上界参照。Ref+ 只是固定 MRT、固定 $p_c/P_{\rm tx}=0.2$ 下的网格坐标解，不代表式 (12) 的全局最优。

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

在 16 个样本（4 评测 seed × 4 个 episode 初态）上，MRT 等功率为 105.55 Mbps，W 优化为 422.76 Mbps，提升 +310%（16/16 样本提升，+135%～+497%）；再叠 $\rho$ 坐标搜索仅 +0.33%（424.10 Mbps）。全 480 步协议（每步重做 W 优化，4 restart×300 步 Adam，0.58 s/步）：直接标量 MRT 97.06 Mbps → W-opt 373.44 Mbps（+287.6%，480/480 步提升），与 16 样本结论一致（`docs/结果-Zhao-第四批-W全协议.md`）。需注意：W 解把公共功率平均压到 5.4%–7.8%，弱用户私有速率被压到 $c_{\min}$ 边界；这是在"$\sum_k c_k$ 最大 + 逐用户 $c_{\min}$"下的解，不代表所有用户都变好。W 优化目前独立于 DRL，未进入动作空间；全协议 MRT 97.06 用直接标量式，不等于主表 Ref+ 的 57.02（后者经 env 动作参数化），两者不可混比。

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

R-SNR 规则为：令 $f_k^*=\min\{1,10^{(\gamma_k^{\rm dB}-\gamma_{\rm sem})/10}\}$，取 $M_k^*=\min\{N,\max\{1,\lfloor Nf_k^*\rfloor\}\}$，阈值 $\theta_k^R=w_{k,(M_k^*)}$；即 SNR 低于 $\gamma_{\rm sem}$ 时抬高阈值，只保留高置信单元，使有效 SNR 接近 $\gamma_{\rm sem}$，否则全保留。该规则是确定性锚点，不是学习动作。Go/No-Go 判据：相对 B0，B2 的 `Q_ok` 需提升至少 10 个百分点且 `c_min_ok` 不低于 0.60。按第 5.5 节，`Q_ok` 全为 0、B2 的 `c_min_ok=0.060`，故判定 No-Go：掩码只作质量—速率权衡的负结果/讨论，不进入主贡献；并且同一 $(a,\rho)$ 下 $q_k\le1$ 意味着 $c_k^{\rm mask}\le c_k$，纯 $\sum_k c_k$ 目标下掩码本就不可能增益。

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
| 用户数 $K$ | 8（主实验） | 主实验；K 扫描另设 4/8/12 |
| 车速 $v$ | 50 km/h | 主实验固定值 |
| 公共功率占比 $p_c/P_{\rm tx}$ | [0.02, 0.60] | 动作区间（本文设定） |

**表 4-1 数据来源：** `code/src/zhao.py` 的 `ZhaoParams`、`code/configs/default.yaml`、`docs/zhao-照抄方案.md` §3。

DDPG 训练采用 4 个 seed（0–3），分别训练 12k 与 24k 交互步；actor/critic 为 64×64 两层 tanh MLP，batch=128、warmup=800、UTD=2、$\gamma=0.99$，Adam 学习率 $3\times10^{-4}$/$10^{-3}$，软更新 $\tau=0.005$，actor 延迟 2，探索噪声 0.5→0.08（6000 步线性退火）；评测取确定性动作。完整配置见 `configs/default.yaml` 与 `scripts/zhao_train.py`。

## 4.2 评测协议与指标

主表与掩码实验采用统一协议：4 个评测 seed（2000–2003）× 4 个 episode × 30 步 = 480 步/策略。同一 seed、同一 episode 序号下各策略从相同初始信道出发并经历相同信道演化；DDPG 用确定性动作，Random 用固定种子，其余策略为确定性规则。所有均值按步统计。W 实验采用 16 个样本（4 个 seed × 4 个 episode 的 reset 初态），固定由 Zhao-Ref+ 给出的 $\rho$，同一样本上各方法共用同一 $\gamma_0$ 与完整 $\mathbf h$，指标为 $\sum_k c_k$（Mbps）与可行率（$\mathbf a$ 可行、逐用户 $c_{\min}$ 满足且功率不超限）。

指标定义：$\sum_k c_k$ 为每步语义速率之和的均值；`c_min_ok` 为逐步示性 $\mathbf 1[\forall k,c_k\ge c_{\min}]$ 的均值；`reward` 为逐步环境奖励的均值；`power` 为逐步总功率均值。掩码实验另报 `Q_ok`（逐步 $\forall k,Q_k\ge S^*$ 的比例）、`Q_ok_user`（逐用户达标比例）、`mean q` 与 `mean Q`。Even 基线（bench 表）取 $p_c/P_{\rm tx}=0.31$、$\mathbf a$ 均匀、$\rho$ 的 logit 为 3.0（$\rho\approx0.9644$）；Random 在 $[-2,2]$ 均匀采样原始动作；Zhao-Ref、Zhao-Ref+ 见 3.3 节。注意：3.2 节奖励归一的 $c_{\rm scale}$ 用的是 $\rho=0.9$ 的 Even 参考，而 bench 表的 Even 策略取 $\rho\approx0.9644$，两者用途不同，故 Even 行的 reward 不必为 0。

# 第 5 章 结果

本章数值均照录 `docs/结果-Zhao-*.md`；DDPG 行为 4 个训练 seed 的均值±标准差（标准差按 seed 均值计），其余行为同一评测集上的单策略均值。

## 5.1 K=8 主结果

**表 5-1 K=8 主结果（4 评测 seed × 4 episode = 480 步/策略）**

| 策略 | $\sum_k c_k$（bps） | `c_min_ok` | reward | power（W） |
|---|---:|---:|---:|---:|
| Zhao-Ref+ | 5.702e7 | 0.815 | +1.062 | 1.000 |
| DDPG-24k | 5.669e7 ± 2.40e6 | 0.880 | +1.070 ± 0.048 | 1.000 |
| DDPG-12k | 5.245e7 ± 4.79e6 | 0.832 | +0.806 ± 0.166 | 1.000 |
| Random | 4.221e7 | 0.756 | +0.270 | 1.000 |
| Zhao-Ref（Alg. 1） | 2.631e7 | 0.615 | −0.271 | 1.000 |
| Even | 2.516e7 | 0.629 | −0.640 | 1.000 |

**表 5-1 数据来源：** `docs/结果-Zhao-第二批-1M.md` §1（Ref+、Random、Zhao-Ref、Even；`code/results/zhao_bench_K8_M/bench.csv`）；`docs/结果-Zhao-第三批-W优化与24k.md` §1（DDPG-24k；`code/results/zhao_ddpg_M24_s0..s3/eval_quick.csv`）；DDPG-12k 取自 `code/results/zhao_ddpg_M_s0..s3/eval_quick.csv`。

表 5-1 的排序为 Zhao-Ref+ > DDPG-24k > DDPG-12k > Random > Zhao-Ref > Even。DDPG-24k 的 $\sum_k c_k$ 达 Ref+ 的 99.4%，`c_min_ok` 以 0.880 反超 Ref+ 的 0.815，reward 为 1.070，与 Ref+ 的 1.062 基本持平。Zhao-Ref 仅 2.631e7、接近 Even，验证了 3.3 节关于 MRT 等功率下贪婪压缩退化的判断。所有策略的功率均为 1.000 W，说明发射预算用尽。

![图 5-1 K=8 主表：Σc_k 与 c_min 满足率（4 seed×4 episode；误差棒=seed 标准差）](../code/figs/zhao/fig2_main.png)

## 5.2 训练步数：12k → 24k

将 DDPG 从 12k 步延长到 24k 步后，$\sum_k c_k$ 由 5.245e7 升至 5.669e7，seed 间标准差由 4.79e6 降至 2.40e6，`c_min_ok` 由 0.832 升至 0.880，reward 由 0.806 升至 1.070；24k 的 4 个 seed 为 5.914/5.338/5.705/5.719×10⁷。此时 DDPG 达 Zhao-Ref+ 的 99.4%，`c_min_ok` 反超（0.880 vs 0.815），reward 1.070 对 1.062；12k 时约 8% 的差距主要来自训练步数不足。数据来源：`docs/结果-Zhao-第三批-W优化与24k.md` §1；`code/results/zhao_ddpg_M_s*/eval_quick.csv`、`code/results/zhao_ddpg_M24_s*/eval_quick.csv`。

![图 5-2 DDPG 24k 训练曲线（4 个训练 seed，细线单 seed，粗线均值；虚线=Zhao-Ref+，点线=Even）](../code/figs/zhao/fig1_learning.png)

## 5.3 K 扫描

**表 5-2 K 扫描（4 评测 seed × 4 episode；$\sum_k c_k$，bps）**

| $K$ | Zhao-Ref+ | Random | Zhao-Ref（Alg. 1） | Even | `c_min_ok`（Ref+） |
|---|---:|---:|---:|---:|---:|
| 4 | 6.236e7 | 4.922e7 | 2.848e7 | 2.894e7 | 1.000 |
| 8 | 5.702e7 | 4.221e7 | 2.631e7 | 2.516e7 | 0.815 |
| 12 | 6.099e7 | 4.551e7 | 2.866e7 | 2.724e7 | 0.677 |

**表 5-2 数据来源：** `docs/结果-Zhao-第二批-1M.md` §2；`code/results/zhao_bench_K{4,8,12}_M/bench.csv`。

排序在 $K=4/8/12$ 上一致：Zhao-Ref+ > Random > Even ≈ 照抄的 Algorithm 1。$K$ 越大，`c_min_ok` 越难满足（Ref+ 从 1.000 降到 0.815 再降到 0.677），与"用户数增加→每用户可用功率/公共速率下降"一致。该扫描只覆盖参照与启发式基线，未重训 DDPG，故不能据此声称 DDPG 的 $K$ 泛化性。

![图 5-3 K 扫描：Σc_k 与 c_min 满足率随 K 的变化](../code/figs/zhao/fig3_k_sweep.png)

## 5.4 W 优化结果

**表 5-3 W 数值优化（16 个样本：4 评测 seed × 4 个 episode 初态）**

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

**表 5-3 数据来源：** `docs/结果-Zhao-第三批-W优化与24k.md` §2；`code/results/zhao_beam_K8/summary.csv`、`paired_gains.csv`；(d)(e) 行来自 `docs/结果-Zhao-第四批-W全协议.md`、`code/results/zhao_beam_K8_full/summary.csv`、`paired_diff.csv`。

固定同一 $\rho$、同一 $\gamma_0$ 与完整 $\mathbf h$，W 数值优化把 $\sum_k c_k$ 从 MRT 标量模型的 105.55 Mbps 提到 422.76 Mbps（+310%，16/16 样本均提升，+135%～+497%）。固定公共功率占比 0.2、仅优化方向（b-fix）也达 403.13 Mbps（+291%）；叠加 $\rho$ 坐标搜索只到 424.10 Mbps（+0.33%）。真实 $\mathbf h$ 上的 MRT（a′）为 105.09 Mbps，与标量模型仅差 1.36%，说明 $1/M$ 修正后的标量模型与真实 $\mathbf h$ 的 MRT 一致；旧最坏干扰口径仅 43.00 Mbps。需注意：W 解极不对称，公共功率平均仅 7.8%，弱用户私有速率被压到 $c_{\min}$ 边界；这是 $\sum_k c_k$ 最大意义下的解，不代表每个用户都变好。W 优化仍是独立模型级实验，未接入 DDPG 动作空间。

全 480 步协议（每步都做 W 优化）复核：MRT 标量式 97.06 Mbps → W-opt 373.44 Mbps（+287.6%，480/480 步提升，配对差 +276.38 ± 118.27 Mbps），W-opt 可行率 480/480、`c_min_ok` 480/480、平均公共功率 5.39%。该 MRT 97.06 为直接标量式，与主表 Ref+ 的 57.02 口径不同（后者经 env 动作参数化、固定 $\rho_c=0.2$ 与 $\rho$ 坐标搜索），不可混比。

![图 5-4 W 波束优化 vs MRT（480 步全协议；右图为逐 step 配对差分布）](../code/figs/zhao/fig4_w_opt.png)

## 5.5 掩码基线

**表 5-4 掩码/SNR 自适应基线（K=8，4 评测 seed × 4 episode = 480 步/策略）**

| 组 | 策略 | `Q_ok` | $\sum_k c_k$（bps） | `c_min_ok` | mean q | mean Q | `Q_ok_user` |
|---|---|---:|---:|---:|---:|---:|---:|
| B0 | Even 无掩码 | 0 | 2.516e7 | 0.629 | 1.000 | 0.482 | 0.249 |
| B1 | Fixed $\theta=0.40$ | 0 | 2.097e7 | 0.550 | 0.833 | 0.521 | 0.300 |
| B1 | Fixed $\theta=0.55$ | 0 | 1.567e7 | 0.490 | 0.622 | 0.570 | 0.356 |
| B1 | Fixed $\theta=0.65$ | 0 | 1.137e7 | 0.375 | 0.457 | 0.619 | 0.412 |
| B2 | R-SNR 规则 | 0 | 1.786e7 | 0.060 | 0.470 | 0.688 | 0.526 |

**表 5-4 数据来源：** `docs/结果-Zhao-第三批-W优化与24k.md` §3；`code/results/zhao_mask_K8/bench.csv`、`summary.md`。

表 5-4 中 `Q_ok` 全为 0：B0 轨迹中 47.4% 的 user-step 连 top1 都不够（$\gamma$ 低于 $\gamma_{\rm sem}-10\log_{10}N=4.11$ dB），故"同一拍 8 个用户全部达标"的步数为 0。B2 将逐用户 `Q_ok_user` 由 0.249 提到 0.526（+27.7 pp）、mean Q 由 0.482 提到 0.688；但 $\sum_k c_k$ 由 2.516e7 降至 1.786e7（−29%），`c_min_ok` 由 0.629 跌到 0.060（mean q=0.470）。B1 的 mean Q 随 $\theta$ 增大而升，但 `c_min_ok` 与 $\sum_k c_k$ 单调下降，`Q_ok` 仍全为 0。按 Go/No-Go 判据：`Q_ok` 提升 0.0 pp < 10 pp，且 B2 的 `c_min_ok=0.060` < 0.60，判定 No-Go；B3（DDPG-Mask）未训练。掩码只保留为质量—速率权衡的负结果，不进入主贡献。

![图 5-5 掩码的质量–速率权衡（左：mean Q vs Σc_k；右：Q_ok_user vs c_min_ok）](../code/figs/zhao/fig6_mask_tradeoff.png)

## 5.6 c_min 可行性投影与敏感性

**表 5-5 c_min 投影的对照（K=8，4 评测 seed × 4 episode，1/M 口径）**

| 策略 | $\sum_k c_k$（bps） | `c_min_ok` | reward |
|---|---:|---:|---:|
| **DDPG-24k + repair（4 seed）** | **5.920e7 ± 1.91e6** | **0.994 ± 0.005** | **+1.314 ± 0.067** |
| Zhao-Ref+ | 5.702e7 | 1.000 | +1.237 |
| Random | 4.220e7 | 0.994 | +0.629 |
| Zhao-Ref（Alg.1） | 2.631e7 | 0.919 | −0.075 |
| Even | 2.516e7 | 0.998 | −0.023 |
| 对照：DDPG-24k（无 repair） | 5.669e7 | 0.880 | +1.070 |

数据来源：`docs/结果-Zhao-第五批-cmin投影与敏感性.md` §1；`code/results/zhao_bench_K8_M_repair/bench.csv`、`code/results/zhao_ddpg_MR_s*/eval_quick.csv`、`code/results/zhao_ddpg_M24_s*/eval_quick.csv`。

开启投影后：DDPG 的 `c_min_ok` 由 0.880 提到 0.994、Ref+ 由 0.815 提到 1.000，$\sum_k c_k$ 基本不降（DDPG 由 5.669e7 升到 5.920e7）。**DDPG-24k + repair 的均值 5.920e7 为 Ref+（5.702e7）的 103.8%**；4 个 seed 为 6.017/6.139/5.793/5.732×10⁷。

**表 5-6 敏感性：$p_0$（repair 开，K=8，4 seed × 4 episode）**

| $p_0$ (W) | Ref+ $\sum c$ | Random $\sum c$ | Even $\sum c$ | Ref+ `c_min_ok` | Even `c_min_ok` |
|---:|---:|---:|---:|---:|---:|
| 0.002 | 5.794e7 | 4.279e7 | 2.537e7 | 1.000 | 1.000 |
| 0.005（默认） | 5.702e7 | 4.220e7 | 2.516e7 | 1.000 | 0.998 |
| 0.010 | 5.535e7 | 4.117e7 | 2.480e7 | 0.946 | 0.998 |
| 0.020 | 5.155e7 | 3.890e7 | 2.403e7 | 0.887 | 0.996 |

**表 5-7 敏感性：$c_{\min}$（repair 开，K=8，4 seed × 4 episode）**

| $c_{\min}$ (bps) | Ref+ $\sum c$ | Random $\sum c$ | Even $\sum c$ | Ref+ `c_min_ok` | Random `c_min_ok` | Even `c_min_ok` |
|---:|---:|---:|---:|---:|---:|---:|
| 1e5 | 5.702e7 | 4.221e7 | 2.516e7 | 1.000 | 1.000 | 1.000 |
| 2e5（默认） | 5.702e7 | 4.220e7 | 2.516e7 | 1.000 | 0.994 | 0.998 |
| 4e5 | 5.702e7 | 4.220e7 | 2.516e7 | 0.927 | 0.904 | 0.742 |
| 8e5 | 5.534e7 | 4.219e7 | 2.516e7 | 0.617 | 0.652 | 0.450 |

数据来源：`docs/结果-Zhao-第五批-cmin投影与敏感性.md` §2–§3；`code/results/zhao_sens_p0_*/bench.csv`、`zhao_sens_cmin_*/bench.csv`。

- $p_0$ 从 0.002 增到 0.02：Ref+ 的 $\sum c$ 降 11%、`c_min_ok` 降 11pp，排序不变（Ref+ > Random > Even）→ 结论对 $p_0$ 稳健。
- $c_{\min}$ ≤ 2e5 时投影后基本全满足；4e5 起 `c_min_ok` 开始下降，8e5 时 Ref+ 只有 0.617。默认 2e5 位于"约束开始咬住但还可满足"的合理区间。
- 注：$c_{\min}=8\times10^5$ 时 `solve_coord` 全部候选不可行，已修为返回 `None` 并回退；该点是敏感性表的边界行。
![图 5-6 c_min 可行性投影前后对比](../code/figs/zhao/fig7_repair.png)

![图 5-7 p0 / c_min 敏感性（repair 开）](../code/figs/zhao/fig5_sensitivity.png)

# 第 6 章 结论与局限

## 6.1 结论

1. **DDPG 可学习替代 SCA。** 在相同问题、$1/M$ 标量信道与 MRT 等功率动作下，DDPG-24k 的 $\sum_k c_k$ 达数值参照 Zhao-Ref+ 的 99.4%；`c_min_ok` 0.880 高于 0.815，reward 1.070 与 1.062 持平；同时明显优于 Even、Random 与照抄 Algorithm 1 的 Zhao-Ref（见表 5-1）。延长训练到 24k 后差距收窄；**加入 c_min 可行性投影后 DDPG-24k 达 5.920e7（为 Ref+ 的 103.8%）、`c_min_ok` 0.994**（表 5-5），说明当前规模下学习方案可作为 SCA 的在线替代，且约束可用投影硬满足。
2. **W 优化是剩余最大增益来源。** 在 16 个样本上，MRT 等功率 105.55 Mbps → W 数值优化 422.76 Mbps（+310%，16/16 提升）；全 480 步协议上 97.06 → 373.44 Mbps（+287.6%，480/480 步提升）；叠加 $\rho$ 坐标搜索为 424.10 Mbps；完整数值求解器约为 MRT 的 4 倍。该结果只说明在固定 $\rho$ 的 W 子问题上仍有很大空间。
3. **掩码/SNR 自适应为 No-Go。** `Q_ok` 全为 0，B2 的 `c_min_ok=0.060` < 0.60，$\sum_k c_k$ 反降 29%；在 $q\le1$ 且目标为 $\sum_k c_k$ 时，掩码只能做质量—速率权衡，不能作为主贡献。

综上，在本文设定下，Zhao 式 (12) 可以用 DDPG 求解，但结论是"接近数值参照"而非"全局最优"；W 是下一步最值得接入的增益来源。

## 6.2 局限

- **W 尚未接入 DRL 动作空间。** DDPG 动作仍为 $2K+1$ 维的 $(p_c$ 占比、$\mathbf a$、$\boldsymbol\rho)$，W 固定为 MRT 等功率；W 优化是独立模型级数值实验（16 样本 + 480 步全协议；全协议 MRT 97.06 为直接标量式，与主表 Ref+ 57.02 口径不同），不能与 DDPG 的 480 步结果拼成同一算法。
- **信道/干扰近似。** 标量环境只保留 $\gamma_{0,k}$ 与 $1/M$ 干扰期望（公共流仍按等增益处理），是等增益统计近似而非逐实现完整 $\mathbf h$；完整 $\mathbf h$ 只在 W 实验中使用（按 $\gamma_0$ 生成独立复高斯方向，并非实测 V2X 小尺度信道）。W 优化用多起点 Adam 数值解，非原文 SCA，也不保证全局最优。
- **参数为本文设定。** $p_0=0.005$ W、$c_{\min}=2\times10^5$、$C,A$、$\rho_{\min}$ 等 Zhao 未给；Zhao 原文仿真配置为 $K=4$、$M=8$、$P_{\max}=30$ dBm，与本文 $M=4$、$K=8$、$P_{\max}=1$ W 不同，绝对数值不可直接比较；也未对 $p_0$、$c_{\min}$ 等做敏感性分析。
- **场景覆盖有限。** 主表为单 $K=8$、单车速 $v=50$ km/h；K 扫描只评估参照/启发式基线，未重训 DDPG；未测其他车速与真实 DeepSC 保真度；掩码的 $Q$ 是 logistic 代理，$w$、$S^*=0.8$、$\lambda_Q=1$ 亦为本文设定，No-Go 只对本设定成立。
- **软约束与样本量。** $c_{\min}$ 仅以奖励罚项软约束，无投影时 DDPG-24k 的满足率 0.880；开启投影后提升到 0.994，但投影只在 $\sum_k a_{{\rm lo},k}\le r_0^c$ 时可用，$c_{\min}=8e5$ 时会失效（表 5-7）。训练与评测各只有 4 个 seed；$p_0$、$c_{\min}$ 敏感性只做了单因素扫描（表 5-6/5-7）。W 优化解把公共功率压到 7.8%、弱用户压到 $c_{\min}$ 边界，$\sum_k c_k$ 最大不代表逐用户公平或均改善。

后续可把 W 纳入动作空间或采用"DRL + 波束子问题"的混合求解，对 $c_{\min}$ 引入硬约束/原始-对偶方法，并在多 $K$、多车速与实测语义模型上验证。
