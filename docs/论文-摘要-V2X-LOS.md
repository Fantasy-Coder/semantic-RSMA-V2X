# 摘要

面向 V2X 的语义通信把“传多少比特”转为“传多少语义”，而速率分拆多址（RSMA）通过公共流与私有流的分层，可在多用户间兼顾速率与公平。本文沿用 Zhao 等（IEEE TCOM, 2025）的概率语义通信—RSMA 模型：以压缩比 $\rho_k$ 刻画概率图语义压缩，语义速率 $c_k=(a_k+r_k^p)/\rho_k$，计算负载 $f(\rho_k)$ 与计算功率 $p_0 f(\rho_k)$ 计入总功率约束，在给定信道上最大化语义速率和。针对 V2X 场景，本文采用 3GPP TR 37.885 highway LOS 下行信道（$M=4$ 天线 MRT、$K=8$ 辆车、$B=10$ MHz、$P_{\max}=1$ W），并把公共功率占比 $p_c/P_{\rm tx}$ 作为待优化变量之一。

由于原论文的 SCA 波束优化未在本文实现（波束固定为 MRT 等功率、私有流等功率），本文提出以 $p_c$ 的 13 点网格、$\rho$ 的 7 点坐标搜索与闭式公共速率分配 $\mathbf a$ 组合的数值参照解 PSCom-RSMA+；同时实现 PSCom-NOMA、PSCom-SDMA 与 Non-semantic-RSMA 三个文献基线，并以 DDPG 作为学习法对照。

V2X highway LOS 默认点下，PSCom-RSMA+ 取得最高语义速率和 $3.7086\times10^8$ bps，PSCom-NOMA 为 $3.6172\times10^8$ bps（仅低 2.53%，不显著），PSCom-SDMA 为 $1.8262\times10^8$ bps，Non-semantic-RSMA 为 $7.0872\times10^7$ bps；即“RSMA 最高、NOMA 略低、SDMA 其后、非语义最差”与原文的定性结论部分一致（NOMA 与 SDMA 的次序不同）。DDPG 在 24k 步、4 个训练 seed 后达到 $2.5098\times10^8$ bps（为 RSMA+ 的 67.7%），高于随机、Even 及固定 $p_c=0.2$ 的 RSMA。针对 $p_0$、$P_{\max}$、带宽与噪声功率的单变量扫描给出各线的变化规律与适用边界；另在 UMa-NLOS 压力场景、Zhao 原设置复现与 CoSC 式语义掩码上给出条件性对照与负结果。局限包括：未实现 SCA/波束优化，$\rho$ 与 $p_c$ 的动作编码存在截断，DDPG 动作范围受限，且结论限定于 highway LOS 与本文参数设定。

**关键词**：速率分拆多址（RSMA）；语义通信；V2X；压缩比分配；深度强化学习（DDPG）

# Abstract

Semantic communication for V2X shifts the objective from "how many bits" to "how much semantics", while rate-splitting multiple access (RSMA) balances rate and fairness across users with a common stream and private streams. This thesis follows the probabilistic semantic communication model of Zhao et al. (IEEE TCOM, 2025): the semantic compression ratio $\rho_k$ gives the semantic rate $c_k=(a_k+r_k^p)/\rho_k$, the computation load $f(\rho_k)$ consumes power $p_0 f(\rho_k)$ within the total power budget, and the sum semantic rate is maximized over the channel. For the V2X setting we adopt the 3GPP TR 37.885 highway-LOS downlink channel ($M=4$ MRT antennas, $K=8$ vehicles, $B=10$ MHz, $P_{\max}=1$ W), and treat the common power fraction $p_c/P_{\rm tx}$ as an optimization variable.

Since the SCA beamforming of the original paper is not implemented here (the beam is fixed to equal-power MRT and private streams are equal-power), we propose the numerical reference PSCom-RSMA+: a 13-point $p_c$ grid, a 7-point coordinate search over $\rho$, and the closed-form common rate allocation $\mathbf a$. We also implement three literature baselines (PSCom-NOMA, PSCom-SDMA, Non-semantic-RSMA) and DDPG as a learning-based comparison.

At the default V2X highway-LOS point, PSCom-RSMA+ attains the highest sum semantic rate, $3.7086\times10^8$ bps; PSCom-NOMA reaches $3.6172\times10^8$ bps (only 2.53% lower, not significant); PSCom-SDMA $1.8262\times10^8$ bps; Non-semantic-RSMA $7.0872\times10^7$ bps. The qualitative ordering therefore agrees with the original paper only in part (the NOMA/SDMA order differs). DDPG reaches $2.5098\times10^8$ bps after 24k steps with four training seeds (67.7% of PSCom-RSMA+), above Random, Even and fixed-$p_c$ RSMA. Single-variable sweeps over $p_0$, $P_{\max}$, bandwidth and noise power characterize the boundaries. Conditional comparisons and negative results are also reported for an UMa-NLOS stress scenario, a Zhao-original-setting consistency check, and a CoSC-style semantic mask. Limitations include the absence of SCA/beamforming optimization, the truncation of the action encoding for $\rho$ and $p_c$, the restricted DDPG action range, and the dependence of the conclusions on the highway-LOS setting and the parameters chosen here.

**Keywords**: rate-splitting multiple access (RSMA); semantic communication; V2X; compression ratio allocation; deep reinforcement learning (DDPG)
