# 摘要

**复现状态（2026-12-19，修复后原设置复跑 + Algorithm 1–3 后更新）：** ① **原设置标量 MRT 排序复现**：在 Zhao 原文 §IV 设置（$K=4$、$M=8$、30 dBm、10 MHz、$128.1+37.6\log_{10}d_{\rm km}$、4 dB 阴影、$d\sim U(50,500)$ m；$p_0/A/B/C/\rho_{\min}/c_{\min}$ 仍本文设定）下，修复后 480 步标量 MRT 五线为 PSCom-RSMA+ **50.7509** > RSMA(0.2) 35.3582 > NOMA **30.8200** > SDMA **29.4474** > Non-semantic-RSMA 9.8480（×10^7 bps）；NOMA 仅高 SDMA **4.66%**（4/4 seed 同向，$p=0.090$），RSMA+ 高 NOMA **64.67%**、高 SDMA 72.34%。② **幅度与公平口径不一致**：W-opt 公平对照下 RSMA+ **1286.62**≈SDMA **1279.70**（+0.54%，254/480 步更高，预算核对属预算内、应报“打平”）>> NOMA **295.94** Mbps；真-h MRT-realized 下 NOMA 224.26 低于 SDMA 320.61（−30.1%），RSMA+ 364.37 最高；W-opt 下 RSMA+ 公共功率占比均值仅 0.71%。③ **V1–V8 判定**：V1/V2/V3/V4/V7 PASS，V5/V6 PARTIAL，V8（Fig.10）PARTIAL（简化扫描）。④ 因此仍**不能写“完全复现”**；完整 Algorithm 3 已按原文实现（V3 PASS），但 Algorithm 1 未带来增益（K=4 下 `rho_changed=0/16`，V2X 下 0/480），且 $\rho_0$ 敏感（ep0 在 $\rho_0=0.40/1.00$ 时仅 950.98/311.64 Mbps）。本文其余主结果仍是自设 V2X highway-LOS（$K=8$、$M=4$）的标量 MRT 模型与公平对照。详见 `docs/复现验收-V1-V8.md`、`docs/结果-Zhao-第十六批-原文设置修复后重跑.md`、`docs/结果-Zhao-第十七批-Algorithm1-3实现与对照.md`、`docs/结果-Zhao-第十八批-Fig10计算功率占比扫描.md` 与 `docs/原文口径对照表.md`。


**关键反思（2026-12-19 下午，把三套口径的最优解放一起看）**：标量 MRT 口径下 RSMA+ 的最优 $p_c/P_{\rm tx}$ 为 0.85–0.999（Zhao 原设置均值 0.94；V2X-LOS 0.998–0.999）——公共流占 85–99.9% 功率，本质是“NOMA + 少量私有流”的退化边界解；公平 W 优化/SCA 口径下 RSMA 的 $p_c$ 占比仅 0.7–1.7%，几乎全私有流，RSMA 与 SDMA 打平（差 <1%）。**因此本文没有测到 RSMA 相对 SDMA/NOMA 的实质优势**：“RSMA 最高”只能读作“RSMA 至少不差”；标量 MRT 的 +191.3%/+25.2% 是 $p_c\to1$ 退化解、SDMA 被 MRT 等功率削弱与公共流标量假设三者叠加的产物。理论上，完美 CSI + 求和速率最大化下 SDMA 已达最优，RSMA 的优势需不完美 CSI 或公平性约束才出现（本文未做）。
面向 V2X 的语义通信把“传多少比特”转为“传多少语义”，而速率分拆多址（RSMA）通过公共流与私有流的分层，可在多用户间兼顾速率与公平。本文沿用 Zhao 等（IEEE TCOM, 2025）的概率语义通信—RSMA 模型：以压缩比 $\rho_k$ 刻画概率图语义压缩，语义速率 $c_k=(a_k+r_k^p)/\rho_k$，计算负载 $f(\rho_k)$ 与计算功率 $p_0 f(\rho_k)$ 计入总功率约束，在给定信道上最大化语义速率和。针对 V2X 场景，本文采用 3GPP TR 37.885 highway LOS 下行信道（$M=4$ 天线 MRT、$K=8$ 辆车、$B=10$ MHz、$P_{\max}=1$ W），并把公共功率占比 $p_c/P_{\rm tx}$ 作为待优化变量之一。

在主线固定 MRT 等功率、私有流等功率、$1/M$ 期望干扰的标量口径下，本文提出以 $p_c$ 的 24 点网格（含 0.99/0.995/0.998/0.999）、$\rho$ 的 7 点坐标搜索与闭式公共速率分配 $\mathbf a$ 组合的数值参照解 PSCom-RSMA+（动作编码 logit 截断 $\pm8$）；同时实现 PSCom-NOMA、PSCom-SDMA 与 Non-semantic-RSMA 三个文献基线，并以 DDPG 作为学习法对照（原始 `out_scale=2` 与放宽 `out_scale=5` 两套动作范围，各 4 个训练 seed × 24k 步）。为检验公平性与跨 SNR 泛化，另按原文式 (43)+Algorithm 2 用 cvxpy/Clarabel 实现 SCA（式 (42) 取带系数 2 的一阶 Taylor 形式），并在同一完整 CSI 下用 Adam 做四方案的 W 数值优化（W-opt，4 起点×300 步），同时给出旧 UMa-NLOS 低 SNR 的 480 步 SCA 对照与噪声×10–300 探针。

V2X highway LOS 默认点下，PSCom-RSMA+ 取得最高语义速率和 $6.0698\times10^8$ bps，PSCom-NOMA 为 $4.8477\times10^8$ bps（比 RSMA+ 低 20.13%；RSMA+ 比它高 25.21%，配对 $p=4.36\times10^{-6}$，4/4 seed 均高），PSCom-SDMA 为 $2.0839\times10^8$ bps，Non-semantic-RSMA 为 $7.0872\times10^7$ bps；在该自设 V2X 场景的固定 MRT 等功率标量口径下，“RSMA 最高、NOMA 其次、SDMA 其后、非语义最差”只在“RSMA 最高、非语义最低”上与原文一致；NOMA/SDMA 的次序与相对差距不一致。原始动作范围（`out_scale=2`，$p_c\le0.881$）的 DDPG 在 24k 步、4 个训练 seed 后为 $2.5098\times10^8$ bps（RSMA+ 的 41.3%）；放宽到 `out_scale=5` 后升至 $4.1680\times10^8$ bps（68.7%、NOMA 的 86.0%，比 os2 高 66.0%）。差距诊断表明：os2 的差距中 $p_c$ 上界占 57.0%、给定 $p_c$ 的 $\rho/\mathbf a$ 学习占 43.0%；os5 的剩余差距主要来自 $\rho/\mathbf a$ 学习。针对 $p_0$、$P_{\max}$、带宽与噪声功率的单变量扫描给出各线的变化规律与适用边界（19/19 点排序稳定；噪声扫描中 RSMA+ 单调下降）。在此之上，本文提出学习—解析混合策略 DDPG-A：DDPG 只输出公共功率占比，压缩比与公共速率分配由解析层（坐标搜索 + 闭式）给出；沿用 os5 actor、无需额外重训即把语义速率和由 $4.1680\times10^8$ 提到 $5.4948\times10^8$ bps（+31.8%，为 PSCom-RSMA+ 的 90.5%、NOMA 的 113.3%）。

**回到 Zhao 原文 §IV 设置的修复后复跑**（$K=4$、$M=8$、30 dBm、10 MHz、$128.1+37.6\log_{10}d_{\rm km}$、4 dB 阴影、$d\sim U(50,500)$ m；480 步 = 4 seed × 4 episode；$p_0/A/B/C/\rho_{\min}/c_{\min}$ 仍本文设定）：**标量 MRT 五线为 PSCom-RSMA+ 50.7509±1.0889 > PSCom-RSMA(0.2) 35.3582±0.2824 > PSCom-NOMA 30.8200±1.2097 > PSCom-SDMA 29.4474±0.1410 > Non-semantic-RSMA 9.8480±0.0941（×10^7 bps），排序与原文一致**；NOMA 仅高 SDMA +4.66%（4/4 seed 同向，$p=0.090$，边缘不显著），RSMA+ 高 NOMA +64.67%、高 SDMA +72.34%，不是“略低/slight lag”。修复收益来自编码：规划值几乎逐位不变，保留率由旧 ±3 clip 的 71.0/87.5/87.55/80.8/100% 升到 99.90/99.90/99.90/99.54/100%；旧“SDMA > NOMA（NOMA 第四）”是编码伪象。但该排序只属标量 MRT：**W-opt 公平对照（4×300）下 RSMA+ 1286.62±22.86 ≈ SDMA 1279.70±26.13（+0.54%，254/480 步更高，中位比 1.0000；8×600 预算核对 +0.32%/+1.37%，属预算内、应报“打平”）>> NOMA 295.94±10.42 Mbps**；W-opt 下 RSMA+ 平均 $p_c$ 占比仅 0.71%（median 0），NOMA 的 W-opt 295.94 低于自身标量 309.58（0.956×）；**真-h MRT-realized 下 RSMA+ 364.37±7.96 > RSMA(0.2) 322.58±4.24 ≈ SDMA 320.61±4.29 > NOMA 224.26±9.76 Mbps（NOMA −30.1% vs SDMA，RSMA+ +13.6% vs SDMA）**。四类扫描中 20/20 个 PSCom 可行点 RSMA+ 最高；Fig.6/7/9 趋势 PASS，Fig.8 仅部分（B=20/40 时 SDMA>NOMA），$P_{\max}=10$ dBm 时 NonSem>SDMA>RSMA+（PSCom 不可行，本文 $p_0$ 设定）；Fig.10 已补做简化扫描（V8 PARTIAL）。**V1/V2/V3/V4/V7 PASS，V5/V6 PARTIAL，V8 PARTIAL**；不能称“完全复现”。

在把波束 W 优化纳入的公平对照（V2X-LOS 480 步）中，W 优化下 RSMA+ 1724.58 > SDMA 1430.24 > NOMA 469.74 Mbps；照原文式 (43) 用 cvxpy 实现的 SCA 给出 RSMA-SCA 1750.21±170.46 > SDMA-SCA 1526.53±115.01 > NOMA-SCA（退化；421.04±30.30 为 best-MRT 值，非有效 SCA），RSMA+ 对 SDMA 的领先由 +191.3% 收窄到 +20.6%（SCA +14.65%）；低 SNR（UMa-NLOS、$\gamma_0\approx17.7$ dB）下 RSMA-SCA 372.28≈W-opt 373.52 > SDMA-SCA 320.53（+16.1%），噪声×10–300 的探针下 RSMA+ 仍最高（300× 时比 SDMA +36.2%），NOMA 在 300× 掉到 SDMA 之下。故在本文 V2X 主场景内“RSMA 最高”跨 SNR 与口径稳健，而优势幅度及 NOMA/SDMA 次序是条件性的；“RSMA 优势只在高 SNR”不成立。表 5-3 的 SCA 为式 (43)+Algorithm 2 的单起点 30 轮、$\rho$ 外生的公平对照基线，V2X-LOS 高 SNR 下 RSMA-SCA 仅 13.8% 达 $10^{-4}$ 收敛、初值敏感（$p_c=0.2$ 第 6 轮起失败，改 0.5 后 480/480 可行），是首次实测/下界；W-opt 为完整 CSI oracle、4×300，非全局最优且偏强用户。另按原文 §III-A/§III-C 实现 Algorithm 1 与 Algorithm 3（V2、V3 PASS）：Zhao 原设置下只 SCA-30 1286.79±231.97、SCA-120 同、Alg3(E=4) 1287.07±232.05 Mbps（+0.02%，14/16 更好，`rho_changed=0/16`、$D_k$ 恒 [3,3,3,3]）；V2X-LOS 下 Alg3 1782.83±140.39 vs SCA-30 1750.21±170.46（+3.22%，455/480 更好，中位 +1.19%），但 `rho_changed=0/480`，增益来自 SCA 续跑（总轮数 90.2 vs 28.6）与热启动而非 Alg 1（与单次 SCA-120 子集 1732.94 比中位 −0.46、14/24 更差）；初值敏感（$\rho_0=0.4/1.0$ 时 ep0 仅 950.98/311.64 Mbps）。**Alg 1 未带来增益**。

另在 UMa-NLOS 低 SNR 与 CoSC 式语义掩码上给出条件性对照。**V1–V8 判定：V1/V2/V3/V4/V7 PASS，V5/V6 PARTIAL，V8 PARTIAL**；V4 PASS（第十九批补齐：原设置 SDMA/NOMA/NonSem 的 SCA 与 W-opt、RSMA(0.2) W-opt 已做），V5 的 Fig.10 已补做简化扫描（V8 PARTIAL），V6 在 W-opt/真-h 下 NOMA 落到 SDMA 之下。局限包括：SCA 公平对照为单起点 30 轮、外生 $\rho$，NOMA-SCA 高 SNR 首解全失败并退化为 best-MRT；Algorithm 1 未带来增益，Algorithm 3 依赖初值且 (18) 中点近似需两处修补；W-opt 为完整 CSI oracle、非逐用户公平，RSMA+ 与 SDMA 的 +0.54% 属预算内打平；[23] 的 $p_0/A/B/C/\rho_{\min}/c_{\min}$ 数值未得，本文取 $p_0=0.005$ W 等；动作 logit 截断为 $\pm8$，但 $p_c$ 网格与 $\rho$ 搜索仍为离散集；DDPG 动作范围与训练预算受限；主表结论限定于 highway LOS 与本文参数设定。仍不能称“完全复现”。

**关键词**：速率分拆多址（RSMA）；语义通信；V2X；压缩比分配；深度强化学习（DDPG）


# Abstract

**Reproduction status (2026-12-19, updated after the fixed original-setting rerun and Algorithms 1–3):** ① **The scalar-MRT ordering is reproduced under the original §IV setting** ($K=4$, $M=8$, 30 dBm, 10 MHz, $128.1+37.6\log_{10}d_{\rm km}$, 4 dB shadowing, $d\sim U(50,500)$ m; $p_0/A/B/C/\rho_{\min}/c_{\min}$ still chosen here): the fixed 480-step scalar-MRT five lines are PSCom-RSMA+ **50.7509** > RSMA(0.2) 35.3582 > PSCom-NOMA **30.8200** > PSCom-SDMA **29.4474** > Non-semantic-RSMA 9.8480 ($\times10^7$ bps); NOMA exceeds SDMA by only **4.66%** (4/4 seeds, $p=0.090$), while RSMA+ exceeds NOMA by **64.67%**. ② **The magnitude and the fair-caliber ordering do not match**: W-opt gives RSMA+ **1286.62** $\approx$ SDMA **1279.70** (+0.54%, within budget — a tie) >> NOMA **295.94** Mbps; true-h MRT-realized gives NOMA 224.26 below SDMA 320.61 (−30.1%), with RSMA+ 364.37 highest; the mean common-power share of RSMA+ under W-opt is only 0.71%. ③ **V1–V8**: V1/V2/V3/V4/V7 PASS, V5/V6 PARTIAL, V8 (Fig. 10) PARTIAL (simplified scan). ④ Hence **"full reproduction" is still not claimed**. The full Algorithm 3 is now implemented (V3 PASS), but Algorithm 1 brings no gain (`rho_changed=0/16` for K=4 and 0/480 for V2X-LOS) and Algorithm 3 is initialization-sensitive (ep0: 950.98/311.64 Mbps at $\rho_0=0.40/1.00$). The remaining main results are from our own V2X highway-LOS ($K=8$, $M=4$) scalar-MRT model and fair comparisons. See `docs/复现验收-V1-V8.md`, `docs/结果-Zhao-第十六批-原文设置修复后重跑.md`, `docs/结果-Zhao-第十七批-Algorithm1-3实现与对照.md`, `docs/结果-Zhao-第十八批-Fig10计算功率占比扫描.md` and `docs/原文口径对照表.md`.

Semantic communication for V2X shifts the objective from "how many bits" to "how much semantics", while rate-splitting multiple access (RSMA) balances rate and fairness across users with a common stream and private streams. This thesis follows the probabilistic semantic communication model of Zhao et al. (IEEE TCOM, 2025): the semantic compression ratio $\rho_k$ gives the semantic rate $c_k=(a_k+r_k^p)/\rho_k$, the computation load $f(\rho_k)$ consumes power $p_0 f(\rho_k)$ within the total power budget, and the sum semantic rate is maximized over the channel. For the V2X setting we adopt the 3GPP TR 37.885 highway-LOS downlink channel ($M=4$ MRT antennas, $K=8$ vehicles, $B=10$ MHz, $P_{\max}=1$ W), and treat the common power fraction $p_c/P_{\rm tx}$ as an optimization variable.

In the main scalar MRT equal-power line (private streams equal-power, $1/M$ expected interference), we propose the numerical reference PSCom-RSMA+: a 24-point $p_c$ grid (including 0.99/0.995/0.998/0.999), a 7-point coordinate search over $\rho$, and the closed-form common rate allocation $\mathbf a$, with the action logits clipped at $\pm8$. We also implement three literature baselines (PSCom-NOMA, PSCom-SDMA, Non-semantic-RSMA) and DDPG as a learning-based comparison (original `out_scale=2` and relaxed `out_scale=5` action ranges, four training seeds $\times$ 24k steps each). For fairness and cross-SNR generalization, we further implement the SCA of eq. (43)/Algorithm 2 with cvxpy/Clarabel (using the coefficient-2 first-order Taylor form of (42)), a full-CSI numerical W optimization for all four schemes on the same 480 steps (W-opt, 4 restarts $\times$ 300 Adam steps), a low-SNR 480-step SCA comparison on the old UMa-NLOS batch, and a noise $\times$10--300 probe.

At the default V2X highway-LOS point, PSCom-RSMA+ attains the highest sum semantic rate, $6.0698\times10^8$ bps; PSCom-NOMA reaches $4.8477\times10^8$ bps (20.13% lower than PSCom-RSMA+, which is 25.21% higher; paired $p=4.36\times10^{-6}$, higher on 4/4 seeds); PSCom-SDMA $2.0839\times10^8$ bps; Non-semantic-RSMA $7.0872\times10^7$ bps. In this self-chosen V2X setting, the ordering agrees with the original paper only in that RSMA is highest and non-semantic is lowest; the NOMA/SDMA order and the relative gaps differ, and these numbers pertain to the fixed-MRT equal-power scalar model. With the original action range (`out_scale=2`, $p_c\le0.881$), DDPG reaches $2.5098\times10^8$ bps after 24k steps with four training seeds (41.3% of PSCom-RSMA+); with the relaxed range (`out_scale=5`) it rises to $4.1680\times10^8$ bps (68.7% of PSCom-RSMA+, 86.0% of NOMA, +66.0% over os2). The gap diagnosis shows that, for os2, the $p_c$ cap accounts for 57.0% of the gap and the $\rho/\mathbf a$ learning under that cap for 43.0%; for os5 the remaining gap mainly comes from $\rho/\mathbf a$ learning. Single-variable sweeps over $p_0$, $P_{\max}$, bandwidth and noise power characterize the boundaries (stable ordering on 19/19 points; RSMA+ decreases monotonically with noise). On top of this, we propose a learning-analytic hybrid, DDPG-A: DDPG outputs only the common power fraction while the compression ratio and the common rate allocation are obtained analytically (coordinate search plus closed form); with the os5 actor and no additional retraining, it raises the sum semantic rate from $4.1680\times10^8$ to $5.4948\times10^8$ bps (+31.8%, 90.5% of PSCom-RSMA+, 113.3% of NOMA).

**Back to the original Zhao §IV setting after the fix** ($K=4$, $M=8$, 30 dBm, 10 MHz, $128.1+37.6\log_{10}d_{\rm km}$, 4 dB shadowing, $d\sim U(50,500)$ m; 480 steps = 4 seeds $\times$ 4 episodes; $p_0/A/B/C/\rho_{\min}/c_{\min}$ still chosen here): the scalar-MRT five lines are PSCom-RSMA+ 50.7509$\pm$1.0889 > PSCom-RSMA(0.2) 35.3582$\pm$0.2824 > PSCom-NOMA 30.8200$\pm$1.2097 > PSCom-SDMA 29.4474$\pm$0.1410 > Non-semantic-RSMA 9.8480$\pm$0.0941 ($\times10^7$ bps), **reproducing the ordering of the original paper**. NOMA exceeds SDMA by only +4.66% (same sign on 4/4 seeds, $p=0.090$, marginal), whereas RSMA+ exceeds NOMA by +64.67% and SDMA by +72.34% — not a "slight lag". The gain comes from encoding: planning values are nearly unchanged while retention rises from 71.0/87.5/87.55/80.8/100% (old $\pm3$ clip) to 99.90/99.90/99.90/99.54/100%. The order holds only in scalar MRT: under W-opt (4$\times$300), RSMA+ 1286.62$\pm$22.86 $\approx$ SDMA 1279.70$\pm$26.13 (+0.54%, higher on 254/480 steps, median ratio 1.0000; 8$\times$600 budget check +0.32%/+1.37%, a tie within budget) >> NOMA 295.94$\pm$10.42 Mbps; the mean common-power share of RSMA+ is only 0.71% (median 0), and NOMA's W-opt 295.94 is below its own scalar 309.58 (0.956$\times$); true-h MRT-realized gives RSMA+ 364.37$\pm$7.96 > RSMA(0.2) 322.58$\pm$4.24 $\approx$ SDMA 320.61$\pm$4.29 > NOMA 224.26$\pm$9.76 Mbps (NOMA −30.1%). Across four sweeps RSMA+ is highest at 20/20 feasible PSCom points; Figs. 6/7/9 pass, Fig. 8 only partially (SDMA>NOMA at B=20/40), Fig. 10 is added as a simplified scan (V8 PARTIAL). V1/V2/V3/V4/V7 PASS, V5/V6 PARTIAL, V8 PARTIAL; hence "full reproduction" is still not claimed.

With beam W optimization on the same V2X-LOS 480 steps, W-opt gives RSMA+ 1724.58 > SDMA 1430.24 > NOMA 469.74 Mbps; the cvxpy SCA of eq. (43) gives RSMA-SCA 1750.21$\pm$170.46 > SDMA-SCA 1526.53$\pm$115.01 > NOMA-SCA (degraded: 421.04$\pm$30.30 is a best-MRT value, not a valid SCA result). The RSMA+ lead over SDMA narrows from +191.3% to +20.6% (SCA +14.65%). At low SNR (UMa-NLOS, $\gamma_0\approx17.7$ dB), RSMA-SCA 372.28 $\approx$ W-opt 373.52 > SDMA-SCA 320.53 (+16.1%), and RSMA+ remains highest in the noise $\times$10--300 probe (+36.2% over SDMA at 300$\times$), while NOMA falls below SDMA at 300$\times$. In this V2X setting, "RSMA highest" is robust across SNR and metrics, whereas the advantage magnitude and the NOMA/SDMA order are conditional; the claim that the RSMA advantage exists only at high SNR does not hold. Table 5-3's SCA baseline reaches $10^{-4}$ convergence on only 13.8% of the high-SNR steps and is initialization-sensitive ($p_c=0.2$ fails from round 6; $p_c=0.5$ gives 480/480 feasible), so it is a first measurement/lower bound; W-opt is a full-CSI oracle and the 4$\times$300 budget is non-global and favors strong users. Separately, Algorithm 1 and Algorithm 3 are implemented as in the paper (V2, V3 PASS): under the original setting SCA-30 1286.79$\pm$231.97, SCA-120 the same, and Alg3(E=4) 1287.07$\pm$232.05 Mbps (+0.02%, better on 14/16; `rho_changed=0/16`, $D_k$=[3,3,3,3]); on V2X-LOS, Alg3 1782.83$\pm$140.39 vs SCA-30 1750.21$\pm$170.46 (+3.22%, better on 455/480, median +1.19%), but `rho_changed=0/480`; the gain comes from continued SCA (90.2 vs 28.6 rounds) and warm starts, not from Algorithm 1 (vs the single SCA-120 subset 1732.94: median −0.46, worse on 14/24). Initialization matters ($\rho_0=0.4/1.0$ gives 950.98/311.64 Mbps on ep0); Algorithm 1 brings no gain.

Conditional comparisons are also reported for the low-SNR UMa-NLOS scenario and a CoSC-style semantic mask. V1–V8: V1/V2/V3/V4/V7 PASS, V5/V6 PARTIAL, V8 (Fig. 10) PARTIAL (simplified scan). V4 PASS (19th batch: original-setting SCA for SDMA/NOMA/NonSem and W-opt for NonSem/RSMA(0.2) added); V5 now includes a simplified Fig. 10 scan (V8 PARTIAL); V6 fails under W-opt/true-h (NOMA falls below SDMA). Limitations include that the SCA fair-comparison baseline uses a single start, 30 rounds and exogenous $\rho$, and NOMA-SCA degrades to best-MRT at high SNR; Algorithm 1 brings no gain, Algorithm 3 is initialization-sensitive, and the (18) midpoint approximation requires two patches; W-opt is a full-CSI oracle that is not globally optimal and the +0.54% RSMA+/SDMA gap is within budget (a tie); the parameters of [23] ($p_0/A/B/C/\rho_{\min}/c_{\min}$) are not available and are chosen here; the 24-point $p_c$ grid and 7-point $\rho$ search remain discrete after the action-logit clipping was set to $\pm8$; the DDPG action range and training budget are restricted; and the main-table conclusions are limited to the highway-LOS setting and the parameters chosen here. Full reproduction is not claimed.

**Keywords**: rate-splitting multiple access (RSMA); semantic communication; V2X; compression ratio allocation; deep reinforcement learning (DDPG)


---

# 第 1 章 绪论

## 1.1 研究背景

车联网（V2X）下行链路中，路侧单元（RSU）需要在有限时频与功率预算内同时服务多辆车。随着协同感知、编队行驶等业务普及，待传数据从"比特"上升为"语义"：同一路段的多辆车对同一场景的理解高度冗余，传输的价值不再由"收到多少比特"单独决定，而取决于"语义被还原到什么程度、还原了多少"。若仍用传统比特级通信的视角做资源分配，会出现两个矛盾：一方面，边缘用户信道弱、可传比特少，制约整体；另一方面，语义信息本身带有可压缩性与概率结构，压缩得越狠，计算代价越高，且可以换取更多的语义内容传输——通信与计算因此耦合。

速率分拆多址接入（Rate-Splitting Multiple Access, RSMA）把下行消息拆成公共部分与私有部分，公共流先被所有用户解码并经 SIC 擦除，私有流再各自解码，在"全干扰"与"全正交"之间给出连续过渡；与 NOMA、OMA 相比，它在高负载与信道差异大的场景下更能兼顾速率与公平性。把语义压缩比、公共速率分配与 RSMA 的波束/功率一起优化，是近年语义通信与多址技术交叉的一条主线。

## 1.2 国内外研究现状

**（1）RSMA 资源分配。** Mao 等与 Clerckx 等系统建立了 1-layer RSMA 的速率模型与预编码优化框架；Yang 等把 RSMA 用于能效优化，给出公共速率 `c_0=min_k c_k`、公共速率分配 `Σa_k≤c_0` 以及公共/私有并行的时间线，是本文公共流建模的直接依据。

**（2）概率图语义通信与压缩比。** Zhao 等（IEEE TCOM, 2025）提出概率语义通信（PSCom）与 RSMA 结合的 CR-RSMA 框架：用户与基站共享概率图，发送端用语义压缩比 `ρ_k` 省略概率图上可推断的关系，得到语义速率 `c_k=(a_k+r_k^p)/ρ_k` 与分段线性的计算负载 `f(ρ_k)`；问题是在总功率（含计算功率）、公共速率分配、压缩比与最小语义速率约束下最大化语义速率之和，并用「压缩比贪婪 + SCA 波束」的两层交替求解。本文即在这一主干上展开。

**（3）语义通信的其他路线。** Xie 等（DeepSC）用深度网络直接做端到端语义编解码，观察到语义相似度随 SNR 呈 S 形饱和；Liu 与 Clerckx 用逻辑斯蒂函数刻画语义相似度—SNR 关系，并反解达到目标保真度所需的 SNR 门限；CoSC 在多车协同感知中用置信度图 + 二值掩码决定"传哪些语义符号"，并以共享上下文做条件解码；Chen 等用逐 `M` 拟合的 sigmoid 语义质量映射处理语义—比特共存。Shao 等把 DeepSC 语义相似度与语义符号数用于 V2X 频谱共享与资源分配。

**（4）学习类资源分配。** 多篇工作用 DDPG、TD3、SAC 等连续动作 DRL 求解 RSMA 的功率/带宽/语义符号数分配；Zhang 等（2026）用 SAC 解上行 RSMA 并指出 DDPG/TD3 在连续高维动作下易退化。DRL 的优势是推理快、无需逐时隙求解非凸优化；其代价是训练预算与约束满足。

## 1.3 本文研究问题与贡献

本文以 Zhao 等（2025）的 PSCom-RSMA 模型为主干，把信道替换为 V2X 下行（3GPP TR 37.885 highway LOS、5.9 GHz、4 天线、$K=8$ 辆车、时变车速），研究：

1. **V2X highway LOS 下语义 RSMA 的收益**：相对 NOMA、SDMA、无语义压缩的 RSMA 以及固定公共功率占比的 RSMA，PSCom-RSMA+ 能提高多少语义和速率？结果对 $p_0$、$P_{\max}$、$B$ 与噪声功率是否稳健？
2. **DDPG 能否解 Zhao 的式 (12)**：与 $p_c$ 网格 × $\rho$ 坐标搜索 × 闭式 $\mathbf a$ 的数值参照解相比，DDPG 在同等评测下能达到什么水平，差距来自哪里？
3. **Zhao 原设置下的复现与 Algorithm 1–3**：在原文 §IV 设置（$K=4$、$M=8$、30 dBm、10 MHz、$128.1+37.6\log_{10}d_{\rm km}$、4 dB 阴影）下，修复后实现的标量 MRT 五线排序能否复现？幅度与把波束 W 优化/SCA 纳入的公平口径是否一致？按原文实现 Algorithm 1 与 Algorithm 3 后，$\rho$ 子问题是否带来增益、结果对初值是否敏感？并按 V1–V8 逐条验收。
4. **公平波束对照与低 SNR 泛化**：把同样的完整 CSI 波束 $\mathbf W$ 自由度给全部方案，并按 Zhao 原文式 (43)+Algorithm 2 实现 SCA 后，RSMA 相对 SDMA、NOMA 的领先还剩多少？低 SNR 下 RSMA 是否仍最高？

主要工作：

- **复现 Zhao 2025 的主干并实例化到 V2X highway LOS**：沿用式 (2)–(12)、Algorithm 1 与定理 1；主线标量口径采用 $M=4$ MRT 等功率、$1/M$ 干扰期望修正，并把信道换成 3GPP TR 37.885 highway LOS（$\alpha=1.67$、86.2 dB@100 m、3 dB 阴影、$d\in[30,300]$ m）；另在 3.7/5.8 节把完整 CSI 的 W 优化与式 (43)+Algorithm 2 的 SCA 作为公平对照补上；另按 Zhao 原设置与原文 Algorithm 1–3 做了修复后复跑，见下两条与 4.3/5.9 节、附录 B。
- **Zhao 原设置修复后复跑与 V1–V8 验收**：在 $K=4$、$M=8$、30 dBm、10 MHz、$128.1+37.6\log_{10}d_{\rm km}$、4 dB 阴影、$d\sim U(50,500)$ m（$p_0/A/B/C/\rho_{\min}/c_{\min}$ 仍本文设定）下，修复后标量 MRT 五线为 RSMA+ **50.7509±1.0889** > RSMA(0.2) 35.3582±0.2824 > NOMA **30.8200±1.2097** > SDMA **29.4474±0.1410** > NonSem 9.8480±0.0941（×10^7 bps），排序与原文一致；NOMA 仅高 SDMA 4.66%（4/4 seed 同向，$p=0.090$），RSMA+ 高 NOMA 64.67%（非“略低”）。但 W-opt 公平对照下 RSMA+ 1286.62±22.86 ≈ SDMA 1279.70±26.13（+0.54%，预算内打平）>> NOMA 295.94±10.42 Mbps，真-h MRT-realized 下 NOMA 224.26 低于 SDMA 320.61（−30.1%），RSMA+ 364.37 最高；四类扫描 20/20 个 PSCom 可行点 RSMA+ 最高，Fig.6/7/9 趋势 PASS、Fig.8 仅部分（B=20/40 时 SDMA>NOMA）、Fig.10 已补做简化扫描（V8 PARTIAL）。**V1/V2/V3/V4/V7 PASS，V5/V6 PARTIAL，V8 PARTIAL**；因此只能说“标量 MRT 默认点排序复现”，不能写“完全复现”。
- **提出 PSCom-RSMA+ 主线数值参照解（固定 MRT 等功率的标量口径）**：用 $p_c/P_{\rm tx}$ 的 24 点网格（含 0.99/0.995/0.998/0.999）× $\rho$ 的 7 点坐标搜索（两趟）× 闭式公共速率分配 $\mathbf a$ 最大化 $\sum_k c_k$，动作编码 logit 截断 $\pm8$。在 V2X highway LOS 默认点（$K=8$、$v=50$ km/h、$p_0=0.005$ W、$P_{\max}=1$ W、$B=10$ MHz），PSCom-RSMA+ 的 $\sum_k c_k$ 为 $6.0698\times10^8\pm8.59\times10^6$ bps，比 NOMA 高 25.21%（$n=4$ 配对 $t=79.63$、$p=4.36\times10^{-6}$，4/4 seed 均高），比固定 $p_c=0.2$ 的 PSCom-RSMA(0.2) 高 144.5%、比 SDMA 高 191.3%、比 Non-semantic-RSMA 高 756.4%（8.56 倍），比 Random 高 343.8%、比 Even 高 715.7%、比 Zhao-Ref 高 876.6%（9.765 倍）；四组扫描 19/19 个点排序稳定。上述 +191.3%/+25.21% 等为标量 MRT 口径；W 优化公平口径下分别变为 +20.6%/+267.1%（见下一贡献条）。
- **W 优化 / SCA 公平对照与低 SNR 泛化**：在 V2X-LOS 同一 480 步、同 $h$/同 $\rho$/同 $P_{\rm tx}$ 下，给四方案同样完整 CSI 波束自由度的 W-opt 给出 RSMA+ 1724.58 > SDMA 1430.24 > NOMA 469.74 Mbps；按原文式 (43)+Algorithm 2 用 cvxpy/Clarabel 实现的 SCA 给出 RSMA-SCA 1750.21±170.46 > SDMA-SCA 1526.53±115.01 >> NOMA-SCA 421.04±30.30（NOMA-SCA 首解 480 步全失败，行值为 best-MRT 退化值，不是有效 SCA）。RSMA+ 对 SDMA 的领先由标量主表的 +191.3% 收窄到 W-opt 的 +20.6%（SCA +14.65%），对 NOMA 由 +25.21% 变为 +267.1%，SDMA 反超 NOMA 3.04 倍；因此在该 V2X 主场景内“与原文排序一致”仅“RSMA 最高”稳定，NOMA/SDMA 次序与幅度是条件性的；原文设置下的标量 MRT 排序复现与公平口径不一致见上条。低 SNR（旧 UMa-NLOS，$\gamma_0$ 均值 17.66 dB，480 步）下 RSMA-SCA 372.28≈W-opt 373.52 > SDMA-SCA 320.53（+16.1%），噪声×10–300 的 MRT 标量探针（2 seed×2 ep=120 步/点）下 RSMA+ 仍最高（300× 时比 SDMA +36.2%），NOMA 在 300× 掉到 SDMA 之下；“RSMA 优势只在高 SNR”不成立。表 5-3 的 SCA 为单起点 30 轮、外生 $\rho$ 的公平对照基线（完整 Algorithm 3 另按原文实现于 5.9 节），高 SNR 下 RSMA-SCA 仅 13.8% 达 $10^{-4}$ 收敛、初值敏感；W-opt 是完整 CSI oracle、4×300 非全局最优且偏强用户。
- **Algorithm 1–3 的按原文实现与对照**：按 §III-A 实现 Algorithm 1（(18) 0–1 定段穷举 $3^K$ + (23) 初始化 + (21)(22) 降序 + (24)(26) 贪婪），按 §III-C 实现 Algorithm 3（Alg 1 ↔ Alg 2 的 $E=4$ 轮交替、$\rho_0$ 取 `solve_coord` 解、$\mathbf W^{(0)}$ 为 MRT-realized），自检 6/6 通过，V2、V3 判 PASS（实现）。Zhao 原设置 16 个独立 episode×30 步：只 SCA-30 1286.79±231.97、SCA-120 同、Alg3 1287.07±232.05 Mbps（+0.02%，14/16 更好），`rho_changed=0/16`、$D_k$ 恒 [3,3,3,3]；V2X-LOS 480 个不同 $h$：Alg3 1782.83±140.39 vs SCA-30 1750.21±170.46（+3.22%，455/480 更好），但 `rho_changed=0/480`，增益来自 SCA 续跑（总轮数 90.2 vs 28.6）与热启动；与单次 SCA-120 子集 1732.94 比中位 −0.46、14/24 更差。**Alg 1 未带来增益**；初值敏感：$\rho_0=0.4$ → 950.98/1055.43（ep0/ep3），$\rho_0=1.0$ → 311.64/304.05 Mbps。因此不能说 Alg3 优于只 SCA，也不能宣称 Algorithm 3 对初值鲁棒。
- **DDPG 求解式 (12) 与差距诊断**：动作 $2K+1$（公共功率占比、公共速率分配、压缩比），奖励相对 Even 归一；训练两套动作范围：原始 `out_scale=2`（$p_c\le0.881$、$\rho\in[0.34,0.91]$）与放宽 `out_scale=5`（$p_c\le0.9933$、$\rho\in[0.255,0.995]$），各 4 个训练 seed × 24k 步。os2 的 $\sum_k c_k=2.5098\times10^8\pm9.96\times10^6$ bps（ckpt std），为 PSCom-RSMA+ 的 41.3%、NOMA 的 51.8%；os5 升至 $4.1680\times10^8\pm42.95\times10^6$ bps，为 RSMA+ 的 68.7%、NOMA 的 86.0%（比 os2 高 66.0%）。差距诊断：os2 的 $3.560\times10^8$ bps 差距中，$p_c$ 上界（$p_c\le0.88$ 最优 $4.0418\times10^8$）占 57.0%，给定 $p_c$ 的 $\rho/\mathbf a$ 学习占 43.0%；os5 的剩余 $1.902\times10^8$ bps 主要来自 17 维动作的 $\rho/\mathbf a$ 学习。
- **小创新——学习—解析混合策略（DDPG-A）**：保留 DDPG（os5 actor）学到的公共功率占比 $\xi$，把压缩比 $\rho$（7 点坐标搜索）与公共速率分配 $\mathbf a$（闭式）交给解析层；不额外重训即把 $\sum_k c_k$ 由 $4.1680\times10^8$ 提到 $5.4948\times10^8$ bps（+31.8%），为 PSCom-RSMA+ 的 90.5%、NOMA 的 113.3%（超过 NOMA），比 DDPG(os2) 高 119.0%。原始动作范围的 DDPG-A(os2) 为 $3.9898\times10^8$（RSMA+ 的 65.7%、比 DDPG(os2) 高 59.0%，为 $p_c\le0.88$ 最优的 98.7%）；中间变体 DDPG+闭式a(os5) 为 $4.7494\times10^8$（较 DDPG(os5) +13.9%）。
- **参数扫描与条件性**：$p_0$ 由 0.001 增至 0.05 W 时 RSMA+ 的 $\sum_k c_k$ 单调下降 21.7%（$6.126\to4.797\times10^8$），NOMA 下降 9.6%（$4.920\to4.445\times10^8$）、SDMA 下降 28.7%、Non-semantic 恒定；$P_{\max}$ 增大时 RSMA+ 与 NOMA 均单调上升（RSMA+ +33.6%、NOMA +45.7%），RSMA+ 在 0.25/0.5 W 领先 NOMA +26.40%/+26.65%；$B$ 从 5 到 40 MHz 时 RSMA+ 增至 6.60 倍（亚线性）、NOMA 6.23 倍、SDMA 7.99 倍；噪声增大 4 倍时 RSMA+ 单调下降 17.5%（$6.392\to5.275\times10^8$）、NOMA 下降 22.8%，$p_c$ 选择随噪声平滑下移。上述扫描均为主表标量 MRT 口径；Zhao 原设置的 $p_0/P_{\max}/B$/噪声扫描见 5.9 节与附录 B。另做过 UMa-NLOS 低 SNR 对照、语义掩码与功率分配扩展等，均只作条件性对照，见附录；其中低 SNR 的 SCA 对照与噪声探针已在 5.8 节给出，不再概括为“UMa-NLOS 下 RSMA 优势消失”。

## 1.4 论文结构

第 2 章给出照抄 Zhao 2025 的系统模型与问题建模；第 3 章给出 PSCom-RSMA+ 数值参照解、SCA/W 优化补充、Algorithm 1–3、三个基线与 DDPG 方法；第 4 章为 V2X highway LOS 仿真设置（4.3 节含 Zhao 原设置复跑设置）；第 5 章为结果与讨论（5.9 节为原设置复现与 Algorithm 1–3、5.10 节为讨论）；第 6 章为结论与局限。

---

> 注：本章采用 Zhao 口径（PSCom-RSMA 主干）与 V2X highway LOS 主场景。


---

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


---

# 第 3 章 方法

> 本章及第 4–6 章沿用第 2 章的模型与式 (12) 编号。Zhao 原文未给数值处标注"本文设定"，非原文算法标注"本文实现/数值参照"；第 4–6 章的结果数字除特别注明外照录 V2X highway-LOS 主场景（`configs/v2x_los.yaml`）的修复后结果；第 4.3 节、5.9 节与附录 B 另报告按 Zhao 原文 §IV 设置（$K=4$、$M=8$）的修复后复跑与 Algorithm 1–3 对照。

## 3.1 问题与求解路线

式 (12) 的决策变量为公共速率分配 $\mathbf a$、波束 $\mathbf W$ 与压缩比 $\boldsymbol\rho$，目标 $\sum_k c_k$ 经式 (4)(5)(9) 与三者耦合，$f(\rho)$ 又是分段线性非光滑函数，因此问题非凸。Zhao 原文用 Algorithm 3 做两层交替：一层用 Algorithm 1（式 (13)–(28)、定理 1）求 $\boldsymbol\rho$，其中式 (17) 做段中点近似、式 (19) 在段内把 $f(\rho)$ 写成线性、式 (23) 初始化 $\rho$、式 (24)(26) 逐用户贪婪更新并核算剩余计算功率；另一层用式 (31)–(43) 的 SCA（Algorithm 2）联合优化 $(\mathbf a,\mathbf W)$，两层交替至收敛。该路线需要逐时隙做凸近似与迭代，且只保证次优。

本文保留式 (12) 的问题、V2X highway LOS 信道与“语义压缩—计算功耗—RSMA 速率”的耦合。**主线数值参照与表 5-1 采用固定波束的标量口径**：把波束固定为归一化 MRT 等功率（第 2.6 节），令 $p_k=(P_{\rm tx}-p_c)/K$，把公共流功率占比 $\xi=p_c/P_{\rm tx}$ 作为一维决策量。此时固定 $\mathbf W$ 后的 $(\mathbf a,\mathbf W)$ 子问题退化为关于 $\mathbf a$ 的线性规划：式 (12e) 给出 $a_k$ 的下界 $[c_{\min}\rho_k-r_k^p]_+$，式 (12b) 给出和速率上界 $r_0^c$，而目标对 $a_k$ 的系数为 $1/\rho_k>0$，故闭式最优 $\mathbf a$ 是“先满足各用户下界，再把余额全部分给 $1/\rho_k$ 最大者”（`optimal_a`，见 3.2 节）。在这一固定 MRT 等功率口径下，原文式 (31)–(43) 的 SCA 退化为这一闭式解；它对应表 5-1 的主结果。为避免把“主表口径”误读为“本文没有实现 SCA/波束优化”，3.7 节另给出按原文式 (43)+Algorithm 2 的完整复信道 cvxpy/Clarabel 实现与完整 CSI 下的 W 数值优化，5.8 节报告其公平对照；两者与主表口径分开报告、不混用。

替代原文两层交替的求解结构分两层：**主线 PSCom-RSMA (Alg.1)** 按原文 Algorithm 1 实现——24 点 $p_c$ 网格 × 9 个均匀 $\rho_0$ 起点 × 3 轮 Alg-1 交替（3.2 节）；**PSCom-RSMA+** 为其上界数值参照——在 $p_c$ 的 24 点网格上，对每一点用 $\rho$ 的 7 点坐标搜索（两趟）配闭式 $\mathbf a$ 求 $\sum_k c_k$，取最大者（表 5-1 中两者差 0.6%）。PSCom-RSMA+ 不宣称式 (12) 的全局最优，也不等同于原文的 Algorithm 3。这样做的理由是：(i) 在 $K=8$、$M=4$ 的标量等效模型下，单拍目标评估很便宜，网格直接搜索在 480 步/点的评测规模下可承受；(ii) 固定 $\mathbf W$ 与等私有功率后，收益可分解到 $p_c$、$\rho$、$\mathbf a$ 三个可解释来源，且 NOMA、SDMA、非语义 RSMA 都是 RSMA 的特例，便于同口径比较；(iii) 完整复信道下的 SCA 与波束优化作为公平对照单列于 3.7 节与 5.8 节，不与标量主表混用同一口径：主表保留可解释的 $p_c$–$\rho$–$\mathbf a$ 分解，公平对照回答“把同样的 $\mathbf W$ 自由度给全部方案后领先还剩多少”。原文其余环节的对应关系是：式 (19) 的分段线性 $f(\rho)$ 直接用于计算 $p_{\rm comp}=p_0\sum_k f(\rho_k)$；式 (17) 的段中点 0–1 近似与式 (23)(24)(26) 的贪婪 $\rho$ 分配在主线中只用于 Zhao-Ref（3.2 节末）作一致性参照，不进入 PSCom-RSMA+；按原文完整实现的 Algorithm 1（含 (18) 的 0–1 定段）与 Algorithm 3（Alg 1 ↔ Alg 2 交替）另在 3.7 节说明、结果见 5.9 节；在固定 MRT 等功率的标量口径下，式 (31)–(43) 对应上述闭式 $\mathbf a$；完整复信道下式 (43) 的 SCA 见 3.7 节。

需要强调，PSCom-RSMA+ 与原文 Algorithm 3 共用同一问题与同一信道模型，但求解路径不同；本文不把 PSCom-RSMA+ 的结果宣称为原文算法的性能上界，只把它作为主线 Alg.1 的上界参照与同口径下可复算的强数值参照，并与照抄 Algorithm 1 的 Zhao-Ref 相互校验。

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

**主线 PSCom-RSMA (Alg.1) 与上界参照的分工。** 表 5-1 的主线为 PSCom-RSMA (Alg.1)：在 24 点 $p_c$ 网格上，从 9 个均匀 $\rho_0$ 起点 $\{1.0,0.85,0.7,0.55,0.45,0.4,0.35,0.3,0.25\}$ 各自执行 3 轮 Alg-1 交替——每轮先按上述流程在 24 点 $p_c$ 上取当前 $\boldsymbol\rho$ 的最优打包，再按式 (23)(24)(26) 用 Algorithm 1 以 $(\mathbf a,r^p,P_{\rm tx})$ 更新 $\boldsymbol\rho$（预算档位继承自 $\rho_0$；不可行或收敛即停，$\sum_k c_k$ 轮间保留最优）——9 个起点取最大者。起点取 9 档细网格（0.25–1.0 均匀覆盖）是第二十批调试的结论：粗档起点会漏掉档间最优。本节的 PSCom-RSMA+（7 点坐标搜索）作为该主线的上界参照，两者在重校准默认点仅差 0.6%（5.1 节）。

为核对 Algorithm 1 本身，本文另保留 **Zhao-Ref**：固定 $\xi=0.2$，用 Algorithm 1 的贪婪 $\rho$（式 (23)(24)(26)）与闭式 $\mathbf a$ 交替 8 次；它只作一致性参照，不参与 proposed 与基线的比较。

## 3.3 三个基线

Zhao 原文 §IV 只点名 PSCom-NOMA、PSCom-SDMA、Non-semantic-RSMA 三个基线，未给出显式速率公式；其中 PSCom-NOMA 更只有一句 “the PSCom-NOMA scheme which uses NOMA in the PSCom network”（原文 L1161–1162），未给公式、功率分配或解码规则。本文按功率域 SC–SIC NOMA 的文献通行惯例将其显式化为 **PSCom-NOMA-B**（定义依据的逐篇精读见 `docs/学习/10-RSMA对比NOMA惯例-文献精读.md`，主要引 Mao 2022（arXiv:2201.03192）、Clerckx 2021（arXiv:2101.04802）与 Fan 2024 的对比惯例）。三个基线共用同一标量 MRT 信道模型、$1/M$ 干扰修正、同一 $c_{\min}$ 可行性判定与评测协议（4.2 节）；除注明外，$\rho$ 均经 9 个均匀 $\rho_0$ 起点 × 3 轮 Alg-1 交替求解（3.2 节）。所有比较线的候选生成与可行性判定同口径，差异只在多址结构与是否压缩；因此表 5-1 的差值可归因于这些结构差异，而非求解精度的不同。定标前批次（5.8/5.9 节）中的 “PSCom-NOMA” 指 $\xi=1$ 仅公共流的旧变体（文献精读中的 NOMA-BC；V2X 定标点过弱、NOMA/RSMA=0.23–0.44，已弃），与本文 NOMA-B 不同。

1. **PSCom-NOMA-B（功率域 SC–SIC NOMA）**：记等效增益降序 $\gamma_{0,[1]}\ge\gamma_{0,[2]}\ge\cdots\ge\gamma_{0,[K]}$（$[1]$ 为最强用户）。NOMA-B 用一条共享波束（对准最强用户的 MRT 方向）承载 $K$ 路消息：最强用户获得满束增益 $\gamma_{0,[1]}$，其余用户 $k$ 在该束上的等效增益按空间失配取 $\gamma_{0,k}/M$（期望意义）。功率按 $q$ 功率序分配（$q>1$ 使弱用户功率更高，是 SIC 可解码性的必要条件）：

$$p_{[j]}=\frac{q^{\,j-1}}{\sum_{i=1}^{K}q^{\,i-1}}\,P_{\rm tx},\qquad q\in\{1.0,\,1.5,\,2.0\},$$

   SIC 按增益降序执行：最强用户先解出全部弱用户消息（其功率更高故可解码），再无干扰地解自己的消息；弱用户解自己的消息、把更强用户的信号当干扰：

$$r_{[1]}=B\log_2\!\big(1+p_{[1]}\gamma_{0,[1]}\big),\qquad
r_{[j]}=B\log_2\!\Big(1+\frac{p_{[j]}\,\gamma_{0,[j]}/M}{(\gamma_{0,[j]}/M)\sum_{i<j}p_{[i]}+1}\Big),\quad j=2,\dots,K.$$

   语义速率 $c_j=r_j/\rho_j$（无公共流，$\mathbf a\equiv\mathbf 0$），可行性为 $c_j\ge c_{\min}\ \forall j$；求解为 $q\in\{1.0,1.5,2.0\}\times$ 9 起点 × Alg-1 交替取最优。与文献标准形态（精读报告 Q1/Q4）的两点差距如实声明：(i) “共享单束”是文献“组内共用预编码器”降复杂度简化的极端化（Mao 2022 p.4–5；Clerckx 2021 脚注13），标准多天线形态是每流独立 $p_k$——本文标量口径没有逐流波束自由度，该简化与 RSMA 侧的标量化对等；(ii) 本文未对“弱用户消息被所有更强用户解出”逐条取 Clerckx 式 (17)–(19) 的 min 约束，而是以 $q$ 功率序保证可解码性——$q=1$（等功率）在 QoS 约束下无解（5.1 节，0/480 步）恰与该约束的文献结论一致（Mao 2022 表VIII“NOMA 适用条件=信道强度差异大”的反面印证；Fan 2024 的标量 NOMA 基线同样用功率系数而非等功率）。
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

**重校准后 $p_c$ 上界的适用性。** 上述 os2/os5 诊断与 DDPG-A 的数字均来自定标点（$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps）的训练与评测批。在重校准主表（4.1 节）口径下，最优 $p_c$ 的分布已经改变：主线 PSCom-RSMA (Alg.1) 在 480 步选中 0.995/0.998/0.999 = 44.6%/51.0%/4.4%（`code/results/zhao_v2x_recal/main_steps.csv`），不再是定标点的“0.998–0.999 两档（15.4%/84.6%）”——模式点由 0.999 降到 0.998、0.995 档被近半数步选中。os5 的动作上界 $p_c\le\sigma(5)=0.9933$ 仍然成立，且仍把全部最优网格点挡在门外（0.995/0.998/0.999 均大于 0.9933），“动作上界截断最优 $p_c$”的机理在新定标点方向不变；但最优 $p_c$ 已从几乎全 0.999 下移为 0.998 为主、0.995 次之，上界与最优档的距离收窄。重校准后的重训与混合评测已补做（5.6、5.7 节，表 5-2）：纯 DDPG(os5 重训) 达主线 RSMA 的 88.1%、DDPG-A 达 98.4%（同协议 +11.7%）；DDPG 的 $p_c$ 仍贴 0.9933 上界（上界继续截断最优 $p_c$），但其差距份额降到约两成，主要瓶颈转为 $\rho$ 剖面学习。

## 3.7 SCA（式 (43)/Algorithm 2）、Algorithm 1–3 与 W 数值优化（补充）

**定位。** 3.1–3.6 节的 PSCom-RSMA+、基线与 DDPG 均在固定 MRT 等功率、私有流等功率、$1/M$ 期望干扰的标量口径下，该口径也是 DDPG 的动作空间。为回答“若给全部方案相同的完整 CSI 波束自由度，RSMA 的领先还剩多少”“Zhao 原文的 SCA 能否落地”“RSMA 的优势是否只在高 SNR”三个问题，本文另做三项补充：按原文式 (43)+Algorithm 2 用 cvxpy/Clarabel 实现 SCA（`code/src/zhao_sca.py`、`code/scripts/zhao_sca_bench.py`），在同一完整信道 $h$ 上用 Adam 做波束 $\mathbf W$ 的数值优化（`code/src/zhao_beam_baselines.py`、`code/scripts/zhao_beam_fair.py`），以及按原文 §III-A/§III-C 实现 Algorithm 1 与 Algorithm 3（`code/src/zhao_alg3.py`、`code/scripts/zhao_alg3_bench.py`，5.9 节）。本节与 4.2 节给出实现与设置，5.8 节给出 SCA/W-opt 公平对照结果、5.9 节给出原设置复现与 Algorithm 1–3 结果；它们不替换表 5-1 的主表口径，而是给出与主表并列的公平对照与原文设置对照。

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

**$p_0$ 与 $c_{\min}$ 的定标方法（第二十批重校准）。** 这两个参数 Zhao 原文未给数值（只写 $p_0>0$ 与 $c_k^{\min}$ 符号；[23] 的数值未得）。本文最初取 $p_0=0.005$ W、$c_{\min}=2\times10^5$ bps，但在 V2X $K=8$、$M=4$ 的高 SNR 主场景（$\gamma_0$ 34–56 dB、中位 41.4 dB）下，该定标使 Zhao Fig.6–10 叙事的三个机制全部失活：计算功率占比仅约 12%（Zhao Fig.10 扫描范围 10–90% 的低端）、8 户最优 $\rho$ 全贴下界 0.25（无逐用户差异）、$c_{\min}$ 全程松弛（无用户贴边）——“压缩换发射功率”与“公共流补弱用户 QoS”两个权衡都不在工作状态。重校准（`docs/结果-Zhao-第二十批-V2X重校准smoke.md`；网格数据 `code/results/zhao_v2x_recal_smoke/calibration.csv`，24 个真实 V2X 状态）按两条标准定标：(i) **$p_0$ 使主表 RSMA 的计算功率占比落在 Zhao Fig.10 的扫描范围（10–90%）内**——取 $p_0=0.04$ W，主表实测占比 76.7%（中段偏上）；V2X 高 SNR 下“计算占比中段（30–50%）”与“$\rho$ 逐用户动态”不可兼得（smoke 批 Q1：占比 ≤50% 时全员 $\rho=0.25$ 仍最优，$\rho$ 动态区在占比 55–85%），故取 76.7% 而非中段。(ii) **$c_{\min}$ 使弱用户 QoS 贴边**——取 $c_{\min}=1\times10^7$ bps，主表实测 35% 用户 $c_k$ 落在 $1.05\,c_{\min}$ 以内、最弱用户恰由公共流补足 $c_{\min}$，且全部 PSCom 线可行（$c_{\min}=2\times10^7$ bps 档会使 Non-semantic 不可行）。表 4-1 与表 5-1 的默认点即该定标点；5.2–5.9 节的扫描与对照批先于重校准、仍用旧定标（$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps），两口径不横向比较。

## 4.2 评测协议与训练设置

重校准主表的六条解析线（PSCom-RSMA (Alg.1)、PSCom-RSMA+ (ref)、PSCom-NOMA-B、PSCom-SDMA、Non-semantic-RSMA、Even）在 4 个评测 seed（2000–2003）× 4 episode × 30 步 = **480 步/方案**上、于**同一信道状态序列**上**直接评估**：每步读取 $\gamma_{0,k}$，按 3.2/3.3 节的求解器得到 $(p_c,\boldsymbol\rho,\mathbf a)$（NOMA-B 另有 $q$），以解析式直接计算 $\sum_k c_k$ 与 QoS 可行性，不经环境动作编码执行；环境由主线 RSMA 解的编码动作驱动前进（信道演化与动作无关），保证各线看到相同的信道序列。改用直接评估的理由：(i) 修复后编码保留率已达 99.9% 量级（重校准批实测均值 99.88%、最小 99.84%，$n=480$，主线逐拍经 env rollout 核对），编码损失不改变结论；(ii) NOMA-B 的 $q$ 功率序无法在等功率动作空间（$p_k=(1-\xi)P_{\rm tx}/K$）编码——为对全部解析线保持同一处理，统一改为直接评估。**DDPG 系策略仍经 env rollout**（动作编码同 3.4 节，训练与评测均开 `repair_cmin`）：DDPG-24k(os2)、DDPG-24k(os5) 各为 4 个 ckpt × 480 = 1920 步；DDPG-A 与 DDPG+闭式a（os2/os5 各两线）各为 4 ckpt × 4 评测 seed × 4 episode = 1920 步/线（该批为定标点训练，见 5.1 节口径说明；定标前结果见 5.6/5.7 节对照段）。重校准后的重训与混合批（表 5-2）：以 os5 动作范围、`--p0 0.04 --cmin 1e7` 覆盖重训 4 seed（`zhao_ddpg_recal_s0..3`，覆盖只作用于训练环境），混合评测对同批 4 ckpt 跑 DDPG/DDPG+闭式a/DDPG-A 三线（每 (ckpt, 策略) 重新载入 actor、观测归一化统计取训练末值），同 1920 步协议（`code/results/zhao_hybrid_recal/bench.csv`）。注意 `zhao_train.py` 的训后快评 `eval_quick.csv` 未继承该覆盖（评测环境用默认旧定标），其数值不用于重校准结论（见 5.6 节口径警示）。

**各解析线的求解器（表 5-1 口径）。** **PSCom-RSMA (Alg.1)**（主线）= 24 点 $p_c$ 网格 × 9 个均匀 $\rho_0$ 起点 $\{1.0,0.85,0.7,0.55,0.45,0.4,0.35,0.3,0.25\}$ × Alg-1 交替（3 轮：每轮先在 24 点 $p_c$ 上取当前 $\boldsymbol\rho$ 的最优打包与闭式 $\mathbf a$，再按式 (23)(24)(26) 以 Algorithm 1 更新 $\boldsymbol\rho$；9 个起点取 $\sum_k c_k$ 最大者——起点取 9 档细网格是因为粗档会漏掉档间最优，第二十批调试）；**PSCom-RSMA+ (ref)** = 24 点 $p_c$ × $\rho$ 的 7 点坐标搜索（两趟，上界参照，3.2 节）；**PSCom-NOMA-B** = $q\in\{1.0,1.5,2.0\}$ × 9 起点 × Alg-1 交替；**PSCom-SDMA** = 9 起点 × Alg-1 交替；**Non-semantic-RSMA** = $\boldsymbol\rho\equiv\mathbf 1$ × 24 点 $p_c$；**Even** = $p_c=0.31$、$\mathbf a$ 均匀、$\rho=0.9$。NOMA-B/SDMA 的交替用各自的 $\mathbf a=\mathbf 0$、$c_k=r_k/\rho_k$ 打包（3.3 节），Alg-1 同样以 (23)(24)(26) 更新 $\boldsymbol\rho$。

指标定义：$\sum_k c_k$ 为每步 $K$ 个用户语义速率之和的均值（表 5-1 以 Mbps 计）；`c_min_ok` 为逐拍示性 $\mathbf 1[\forall k,c_k\ge c_{\min}]$ 的均值；`power` 为总功率均值（六线均为 1.000）；计算功率占比为 $p_{\rm comp}/P_{\max}$ 的逐拍均值；ρ 唯一值为每步不同 $\rho$ 值个数的均值；QoS 贴边为 $c_k\le1.05\,c_{\min}$ 的用户比例均值。表 5-1 六行的 `±` 为 4 个评测 seed 均值之间的样本标准差（ddof=1；$n=4$）；解析线的可行性在解析式内判定、不经 `repair_cmin` 投影。**表 5-2 重校准三行**（DDPG、DDPG+闭式a、DDPG-A）的 `±` 为 **seed std**（4 个评测 seed 均值间的样本标准差，ddof=1、$n=4$，先对 4 ckpt 平均）；对应 **ckpt std**（4 个训练 ckpt 各自 480 步均值间的样本标准差，ddof=1，反映训练随机性）为 9.4/18.3/1.8 Mbps（顺序为 DDPG-24k、DDPG+闭式a、DDPG-A），见 5.7 节表 5-2 脚注；定标前 os2/os5 六行的 ckpt/seed std 见 5.6/5.7 节定标前对照。所有 DDPG/混合聚合均为 `n_steps=1920`（4 ckpt × 480），每个 ckpt 在与解析线相同的评测集（2000–2003）上评测。

评测 seed 与训练 seed 不重叠（训练 0–3、评测 2000–2003）；同一评测 seed 的信道序列对全部策略一致。DDPG 的 4 个 ckpt 共用同一评测集：`ckpt std` 反映训练随机性，`seed std` 反映评测信道抽样（对 ckpt 先平均）的差异。`c_scale` 由每个 episode reset 时的 Even 决定（DDPG 的奖励仍以 Even 为尺度）。重校准主表中 Even 的 `c_min_ok`=0.000：$\rho=0.9$、$\mathbf a$ 均匀分配下每用户 $c_k\approx9.3$ Mbps，低于 $c_{\min}=10$ Mbps——在重校准定标下“无自适应资源分配”不可行，Even 仅作奖励基准与下界对照，不参与可行方案排序。

**DDPG 训练设置**：4 个训练 seed（0–3），每个 24k 交互步（800 episode × 30 步，46,402 次梯度更新）；actor/critic 为 64×64 两层 tanh MLP，batch=128，warmup=800，UTD=2，$\gamma=0.99$，学习率 actor $3\times10^{-4}$、critic $10^{-3}$，软更新 $\tau=0.005$，actor 延迟 2，目标策略噪声 0.2，探索噪声 0.5→0.08（6000 步线性退火）；评测取确定性动作。os2 与 os5 两套使用相同训练设置，仅 `out_scale` 分别为 2 与 5；os5 为动作范围放宽后的重训。重校准后的 os5 重训（`zhao_ddpg_recal_s0..3`，表 5-2）同设置、另加 `--p0 0.04 --cmin 1e7` 覆盖（4.1 节定标点；该覆盖只写入训练环境，训后快评环境未继承，见 5.6 节口径警示）。

**单因素扫描**（定标前批次，默认点 $p_0=0.005$ W、$c_{\min}=2\times10^5$ bps，先于 4.1 节重校准）：每次只改一个参数——$p_0\in\{0.001,0.002,0.005,0.01,0.02,0.05\}$ W（6 点）、$P_{\max}\in\{0.25,0.5,1,2,4\}$ W（5 点）、$B\in\{5,10,20,40\}$ MHz（4 点）、噪声功率倍数 $\{0.5,1,2,4\}$（4 点）。扫描点均用 4 评测 seed × 4 episode = 480 步/策略/点的同一协议，解析线全开 repair；带宽扫描同时设置 `env.p.B_hz` 与信道 `bw_hz`，噪声扫描缩放信道 `n0_w_per_hz`。

这四组扫描对应 Zhao 原文 Fig.6–9 的单变量设置（$p_0$、$P_{\max}$、$B$、噪声功率），便于对照其定性趋势；§5.9 另补做了 Fig.10 计算功率占比的简化扫描（V8 PARTIAL）；不对扫描点重训 DDPG。

**W 优化与 SCA 公平对照设置**（定标前批次：$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps，各方案 $\rho$ 取当时主表解，先于 4.1 节重校准，不与表 5-1 横比）。 公平对照沿用 4 个评测 seed（2000–2003）× 4 episode × 30 步 = 480 步，时间索引、$\gamma_0$、完整 $h_k=\sqrt{\gamma_{0,k}}\,u_k/\|u_k\|$（$M=4$，$u_k$ 逐时隙独立复高斯）与各方案 $\rho$、$P_{\rm tx}$ 均与主表 480 步相同；四方案（RSMA+、RSMA(0.2)、SDMA、NOMA）使用同一批 $h$，$p_c$ 的 24 点网格、$\rho$ 的 7 点坐标搜索、闭式 $\mathbf a$ 与 logit $\pm8$ 编码与 3.2 节一致。标量 MRT 列取定标前主表登记值（与直接标量式相差 ≤0.62%）；另在同一完整 $h$ 上计算真-h MRT-realized（等功率、公共流 $w_0$ 对准使精确 $\sum_k c_k$ 最大的用户），用于区分“标量模型偏差”与“波束优化收益”。W-opt 每步重新优化全部波束：4 个起点（1 个 MRT + 3 个随机）×300 步 Adam，学习率 0.02 余弦退火到 0.0004，pen=300，margin=2e-4 Mbps；四方案均 feasible 480/480、`c_min_ok` 480/480、平均功率 1.000 W，SDMA 有 72/480 步触发 repair 后仍可行。W-opt 是完整 CSI oracle（72 个实自由度），且优化目标为 $\sum_k c_k$，不代表逐用户公平。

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

本章报告 V2X highway LOS 默认点（$K=8$、$v=50$ km/h、$p_0=0.04$ W、$c_{\min}=1\times10^7$ bps、$P_{\max}=1$ W、$B=10$ MHz、噪声倍数 1）的结果。**5.1 节为重校准主表**（第二十批定标，依据见 4.1 节）：主线 PSCom-RSMA (Alg.1) 为 24 点 $p_c$ × 9 起点 × Alg-1 交替，PSCom-RSMA+ 为坐标搜索上界参照，NOMA 基线为功率域 SC–SIC 的 PSCom-NOMA-B（3.3 节）；六条解析线在同一信道状态序列上直接评估（480 步 = 4 评测 seed × 4 episode × 30 步），`±` 为 4 个评测 seed 均值的样本标准差（ddof=1）。**5.6、5.7 节的 DDPG 重训与混合批已随重校准重跑**（同定标点 $p_0=0.04$ W、$c_{\min}=1\times10^7$ bps；表 5-2 的 `±` 为 seed std、ckpt std 见脚注，定标前 os2/os5 结果保留为口径对照）；**5.2–5.5、5.8 节的四类扫描与 W-opt/SCA 对照**目前仍为定标点（$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps）批次、先于重校准，与 5.1 节不横向比较——其定性机理分析仍适用，绝对数值与比值不同（5.10 节的讨论兼含两批）。5.9 节另报告 Zhao 原设置（$K=4$、$M=8$）的修复后复跑与 Algorithm 1–3（不属于 V2X 主场景，不与表 5-1 横比）；5.10 节为讨论；5.11 节报告 3.8/3.9 节创新模块（精度感知与事件路由）的结果（独立求解协议，不与主表横比）。

## 5.1 主结果

表 5-1 为固定 MRT 等功率、私有流等功率、$1/M$ 期望干扰的标量模型口径（也是 DDPG 的动作空间），在重校准定标点（$p_0=0.04$ W、$c_{\min}=1\times10^7$ bps，4.1 节）上给出；解析线直接评估（4.2 节），主线另经 env rollout 核对编码保留率（均值 99.88%、最小 99.84%，$n=480$）。把波束 W 优化纳入后的公平对照见 5.8 节（定标前批次）：其结论说明本表的绝对差距与排序是口径相关的——5.8 节的 W 优化公平对照下排序翻转为 RSMA+ > SDMA >> NOMA（单公共束无法多波束）。

**表 5-1 V2X highway LOS 重校准默认点主结果（$K=8$，$v=50$ km/h，$p_0=0.04$ W，$c_{\min}=1\times10^7$ bps；4 评测 seed × 4 episode × 30 步 = 480 步/方案；解析线直接评估；单位 Mbps）**

| 排名 | 方案 | $\sum_k c_k$（Mbps） | ±seed | `c_min_ok` | 计算占比% | ρ 唯一值 | QoS 贴边 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | PSCom-NOMA-B | **532.3** | 32.8 | 1.000 | 80.0 | 5.0 | 0.25 |
| 2 | PSCom-RSMA+（ref，坐标搜索上界参照） | 485.4 | 8.6 | 1.000 | 74.5 | 3.2 | 0.42 |
| 3 | **PSCom-RSMA（Alg.1，主线）** | **482.5** | 8.8 | 1.000 | 76.7 | 3.9 | 0.35 |
| 4 | PSCom-SDMA | 202.0 | 0.8 | 1.000 | 99.2 | 1.0 | 0.00 |
| 5 | Non-semantic-RSMA | 148.4 | 2.1 | 1.000 | 32.0 | 1.0 | 0.88 |
| 6 | Even | 74.4 | 0.01 | **0.000** | 35.2 | 1.0 | 1.00 |

表 5-1 数据来源：`code/results/zhao_v2x_recal/main_summary.csv`（主表）、`main_steps.csv`（480 步明细：$p_c$/$q$/$\rho$ 剖面与结构指标）、`retention.csv`（编码保留率）；$(p_0,c_{\min})$ 定标网格见 `code/results/zhao_v2x_recal_smoke/calibration.csv` 与 `docs/结果-Zhao-第二十批-V2X重校准smoke.md`；NOMA-B 的定义依据见 `docs/学习/10-RSMA对比NOMA惯例-文献精读.md`。`±seed` 为 4 个评测 seed 均值之间的样本标准差（ddof=1，$n=4$）；计算功率占比为 $p_{\rm comp}/P_{\max}$ 的逐拍均值；ρ 唯一值为每步不同 $\rho$ 值个数的均值（3–6，直方图 185/179/100/16）；QoS 贴边为 $c_k\le1.05\,c_{\min}$ 的用户比例均值；六线 `power` 均为 1.000，除 Even（QoS 不可行对照线）外五线 480 步全部有可行解（不可行步 0）。

表 5-1 的排序为 **PSCom-NOMA-B > PSCom-RSMA+ (ref) > PSCom-RSMA (Alg.1) > PSCom-SDMA > Non-semantic-RSMA > Even（QoS 不可行）**。关键比值：**NOMA-B/RSMA = 1.103**（NOMA-B 比主线 RSMA 高 10.3%；4/4 seed 同向，seed 级配对差 +49.7 Mbps、$t=2.42$、$p=0.094$——差距主要由 seed 2000 的 +110.4 Mbps 拉动，其余三个 seed 差 +18.9～+35.4 Mbps，“略高于”但幅度受单 seed 影响）；**RSMA/SDMA = 2.39×**（+139%）；**RSMA/Non-semantic = 3.25×**；SDMA/NonSem = 1.36×；RSMA 为 Even 的 6.49 倍（但 Even 不可行，仅作下界对照）。Even 全部 480 步违反 QoS（`c_min_ok`=0.000：均匀分配下每用户 $c_k\approx9.3$ Mbps $<c_{\min}=10$ Mbps）——重校准定标下“无自适应资源分配”不可行。

NOMA 略高于 RSMA 的方向与 Zhao 原文 Fig.7（MISO+SCA 口径，NOMA/RSMA=0.916）相反，但与标量抽象的信息论性质一致，不应解读为“功率域 SIC 优于 RSMA”的普遍结论（`docs/学习/10-RSMA对比NOMA惯例-文献精读.md`）：标量信道等价退化（degraded）BC，SC–SIC 在该信道上是容量可达策略（Cover 1972；Clerckx 2021 p.1–2），而 RSMA 赖以取胜的空间复用（每用户独立波束抑制干扰）在标量模型中没有对应自由度；文献中 “1-layer RSMA ≥ NOMA” 的预期排序依赖“所有方案的预编码器用同一优化器联合优化”（Mao 2022 图27/29），本表口径不含波束优化维度。机理上，空间过载（$K=8>M=4$）放大了该结构差：RSMA 的私有流被等功率干扰受限上界 $M/(K-1)=4/7$ 卡死（约 6.5 Mbps/户）、公共流被 $\min_k$ 瓶颈限制，而 NOMA-B 的最强用户在共享束上消净干扰跑满 $\gamma_0$（56 dB 满束增益），和速率由最强用户主导——其 seed 间差异也最大（±32.8 Mbps，CV 6.2%，seed 2000 达 581.0 Mbps）。$q$ 功率序全部 480 步选中 1.5；$q=1.0$（等功率）在 QoS 约束下 0/480 步可行——功率序是 NOMA-B 过 QoS 的必要条件，与文献 NOMA 可解码性约束（Clerckx 式 (17)–(19)）一致。

**结构指标：三个机制全部激活。** 与定标点旧主表（$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps：$\rho$ 全 0.25、QoS 贴边 0、计算占比 12.4%，第二十批 smoke 定标网格的 0.005 行判“死（全 0.25）”）相比，重校准使 Zhao Fig.6–10 叙事的三个机制在主表上同时处于工作状态：(i) **$\rho$ 逐用户动态**——每步 3–6 个唯一值（均值 3.9）：约 23% 用户贴下界 0.25（强用户极限压缩），弱用户 $\rho$ 上移（最弱用户 $\rho$ 均值 0.379）；(ii) **QoS 贴边**——35% 用户 $c_k$ 在 $1.05\,c_{\min}$ 以内，最弱用户 $c_k\approx10.0$ Mbps 恰在 $c_{\min}$ 上、由公共流补足（最弱用户公共速率 $a$ 均值 0.6 Mbps），“强用户压缩、弱用户由公共流补 QoS”的原文结构在数据上可见；(iii) **计算功率占比**——76.7%（旧点 12.4%），落在 Zhao Fig.10 计算占比扫描范围（10–90%）的中段偏上，“压缩换发射功率”的折衷真实生效。SDMA 行是反面对照：其最优解把全部用户压到 $\rho=0.25$（计算占比 99.2%）、QoS 无一贴边（最弱用户 23.8 Mbps、无公共流可补），和速率只有主线 RSMA 的 42%。

**主线与上界参照的差距 0.6%。** 主线 PSCom-RSMA（Alg.1，9 起点 × 3 轮 Alg-1 交替）与上界参照 PSCom-RSMA+（7 点 $\rho$ 坐标搜索、两趟）仅差 **0.6%**（482.5 vs 485.4 Mbps；4/4 seed RSMA+ 更高，配对差 +2.8 Mbps、$t=11.0$、$p=0.0016$），两者的 $p_c$ 分布几乎一致（RSMA+：0.995/0.998/0.999 = 31.5%/67.9%/0.6%；Alg.1：44.6%/51.0%/4.4%），差异只在 $\rho$ 剖面的搜索方式——坐标搜索逐用户微调，Alg-1 按式 (24)(26) 的贪婪规则更新。这说明 **9 档均匀 $\rho_0$ 起点 × 3 轮交替的计算预算已覆盖该问题的近似最优**：再换成逐用户坐标搜索只换来 0.6%。“主线用原文 Algorithm 1、RSMA+ 作上界参照”的口径因此是充分的。

**与 W-opt/SCA 口径的关系。** 本表的 NOMA-B > RSMA 排序是标量 MRT 等功率口径的结果。5.8 节的公平对照（定标前批次）显示，把同样的完整 CSI 波束自由度给全部方案后，排序翻转为 RSMA+ 1724.58 > SDMA 1430.24 >> NOMA 469.74 Mbps——单公共束/共享束方案无法多波束、max-min 受最弱用户限制。NOMA-B 的 +10.3% 领先应读作标量抽象（退化 BC + 无波束优化 + $K>M$ 过载）下的结构性结果；波束优化能力与 $K/M$ 比会改变排序（详见 5.8、5.10 节）。

## 5.2 $p_0$ 扫描

![图 5-1 p0 对 Σc 的影响（4 seed）](../code/figs/los/fig_p0.png)

**图 5-1** p0 对 Σc 的影响（4 seed）。

图 5-1 给出 $p_0$ 从 0.001 W 增至 0.05 W 时 5 条解析线的 $\sum_k c_k$（6 点，4 seed 均值，误差棒为 seed std）。PSCom-RSMA+ 由 $6.1260\times10^8$ 单调降至 $4.7972\times10^8$ bps（−21.7%）；NOMA 由 $4.9196\times10^8$ 降至 $4.4455\times10^8$（−9.6%）；SDMA 由 $2.0840\times10^8$ 降至 $1.4860\times10^8$（−28.7%）；PSCom-RSMA(0.2) 由 $2.4831\times10^8$ 降至 $1.8722\times10^8$（−24.6%）；Non-semantic-RSMA 因 $p_{\rm comp}=0$ 全程恒定在 $0.7087\times10^8$。机理上，$p_0$ 增大使 $p_{\rm comp}=p_0\sum_k f(\rho_k)$ 在 $P_{\max}$ 中的占比上升：RSMA+ 的 $p_{\rm comp}$ share 由 2.48% 升至 63.81%（$p_0=0.02$ W 时已达 49.58%），可用于发射的 $P_{\rm tx}=P_{\max}-p_{\rm comp}$ 随之下降。

RSMA+ 对 NOMA 的领先在 6 个点均为正：$p_0=0.001/0.002/0.005/0.01/0.02/0.05$ W 时分别为 +24.52%、+24.63%、+25.21%、+24.48%、+22.00%、+7.91%；$p_0=0.05$ W 时 RSMA+ 选 $p_c=0.998$ 32 拍、0.999 448 拍，不再与 NOMA 并列。$p_c$ 选择随 $p_0$ 变化：0.001–0.01 W 以 0.999 为主（433/426/406/356 拍），0.02 W 时 0.998 占 297 拍、另有 3 拍 0.995，0.05 W 时 0.999 为 448 拍；$p_0=0.05$ W 时最优 $\rho$ 剖面转向混合以限制 $p_{\rm comp}$。6/6 个扫描点严格满足 RSMA+ > NOMA > PSCom-RSMA(0.2) > SDMA > Non-semantic-RSMA（24/24 个 seed×点亦严格成立）；全 6 点 `c_min_ok`=1.000、`fallback`=0、24/24 个候选每拍可行。

## 5.3 $P_{\max}$ 扫描

![图 5-2 Pmax 对 Σc 的影响（4 seed）](../code/figs/los/fig_pmax.png)

**图 5-2** Pmax 对 Σc 的影响（4 seed）。

图 5-2 给出 $P_{\max}$ 从 0.25 W 增至 4 W 时各线的 $\sum_k c_k$（5 点，4 seed 均值）。RSMA+ 与 NOMA 均单调上升：RSMA+ 依次为 $4.9576\to5.5848\to6.0698\to6.4173\to6.6243\times10^8$ bps（0.25/0.5/1/2/4 W，+33.6%）；NOMA 为 $3.9220\to4.4096\to4.8477\to5.2896\to5.7150\times10^8$ bps（+45.7%）。SDMA（2.0801→2.0844）、PSCom-RSMA(0.2)（2.4761→2.4839）与 Non-semantic-RSMA（0.7076→0.7090）几乎不变（+0.2%～+0.3%）。

RSMA+ 对 NOMA 在 5 个点均领先：+26.40%、+26.65%、+25.21%、+21.32%、+15.91%；低 $P_{\max}$ 时领先最大（0.25/0.5 W 约 +26.4%/+26.7%），随 $P_{\max}$ 增大收窄至 4 W 的 +15.9%。$p_c$ 选择随 $P_{\max}$ 平滑上移：0.25 W 时 0.990×225、0.995×255 拍；0.5 W 时 0.995×81、0.998×339、0.999×60 拍；1 W 时 0.998×74、0.999×406 拍；2 W 与 4 W 全部 0.999。5/5 个扫描点严格满足 RSMA+ > NOMA > PSCom-RSMA(0.2) > SDMA > Non-semantic-RSMA（20/20 个 seed×点亦严格成立）；`c_min_ok` 全 1.000、`fallback`=0、24/24 候选每拍可行。机理：$P_{\max}$ 越高，最优公共功率占比越接近 1 但仍停在 0.999——保留的极小私有功率带来约 6.5 Mbps/户的速率，而 NOMA 在 2/4 W 时也接近该公共流解，故领先幅度收窄；低功率时让出约 0.5%–1% 给私有流更划算（0.990/0.995），高功率时公共流几乎占满（0.999）。与 NOMA 不同，RSMA+ 的曲线全程单调，无先降后升。

## 5.4 带宽 $B$ 扫描

![图 5-3 带宽 B 对 Σc 的影响（4 seed）](../code/figs/los/fig_bandwidth.png)

**图 5-3** 带宽 B 对 Σc 的影响（4 seed）。

图 5-3 给出 $B$ 从 5 MHz 增至 40 MHz 时各线的 $\sum_k c_k$（4 点，4 seed 均值）。RSMA+ 由 $3.1959\times10^8$ 增至 $21.0996\times10^8$ bps（×6.60，亚线性）；NOMA 由 $2.6222\times10^8$ 增至 $16.3379\times10^8$（×6.23，亚线性）；SDMA 由 $1.0421\times10^8$ 增至 $8.3278\times10^8$（×7.99）；PSCom-RSMA(0.2) 与 Non-semantic-RSMA 也近似线性（分别 ×7.99、×7.98）。RSMA+ 逐倍 ×1.90、×1.87、×1.86，NOMA 逐倍 ×1.85、×1.85、×1.83，SDMA/PSCom-RSMA(0.2)/NonSem 逐倍约 ×2.00。

$B=5/10/20/40$ MHz 时 RSMA+ 分别为 $3.1959/6.0698/11.3490/21.0996\times10^8$，NOMA 为 $2.6222/4.8477/8.9465/16.3379\times10^8$；RSMA+ 领先 NOMA +21.88%、+25.21%、+26.85%、+29.14%，随带宽增大而扩大。$p_c$ 选择随 $B$ 增大而下移：$B=5$ MHz 全选 0.999；10 MHz 为 0.998×74、0.999×406 拍；20 MHz 为 0.995×46、0.998×295、0.999×139 拍；40 MHz 为 0.990×8、0.995×292、0.998×180 拍。全 4 点 RSMA+ 的最优 $\rho$ 均为 0.25（执行值 0.25025）、$p_{\rm comp}$ share 恒为 12.394%；且严格满足 $\sum_k c_k(B,n)=(B/10)\sum_k c_k(10,nB/10)$（$B=5$/噪声 1× 与 $B=10$/噪声 0.5× 的一半逐位相等，$B=20$/噪声 1× 与噪声 2×、$B=40$/噪声 1× 与噪声 4× 逐位相等）。这说明 RSMA+ 的亚线性来自总噪声 $n_0B$ 随 $B$ 同步增大、有效 SNR 下降，最优 $p_c$ 由 0.999 平滑下移至 0.990–0.998；SDMA、固定 $p_c=0.2$ 的 PSCom-RSMA(0.2) 与 Non-semantic 的 $\rho$ 与 $p_{\rm comp}$ 不随 $B$ 变，故速率近似严格 $\propto B$；NOMA 的 $p_{\rm comp}$ share 由 9.25% 降至 5.05%（$\rho$ 上移、压缩强度减弱），增长也亚线性但更接近线性。4/4 个扫描点严格满足上述排序（16/16 个 seed×点）；`c_min_ok` 全 1.000、`fallback`=0。

## 5.5 噪声功率扫描

![图 5-4 噪声倍数对 Σc 的影响（4 seed）](../code/figs/los/fig_noise.png)

**图 5-4** 噪声倍数对 Σc 的影响（4 seed）。

图 5-4 给出噪声功率倍数取 0.5/1/2/4 时各线的 $\sum_k c_k$（4 点，4 seed 均值）。RSMA+ 单调下降：$6.3918\to6.0698\to5.6745\to5.2749\times10^8$ bps（−17.5%）；NOMA 也单调下降：$5.2472\to4.8477\to4.4483\to4.0489\times10^8$（−22.8%）；SDMA（−0.11%）、PSCom-RSMA(0.2)（2.4836→2.4795，−0.17%）与 Non-semantic-RSMA（0.7089→0.7076，−0.19%）基本持平。原因在于：NOMA 只有公共流，其速率直接受噪声限制；SDMA、固定 $p_c$ 的 PSCom-RSMA(0.2) 与 Non-semantic 的私有流在 LOS 高 SNR 下接近干扰受限上限，噪声增加几乎不改变其和速率。

RSMA+ 对 NOMA 的领先随噪声增大而扩大：21.81%→25.21%→27.57%→30.28%。$p_c$ 选择随噪声平滑下移：0.5× 全选 0.999；1× 为 0.998×74、0.999×406 拍；2× 为 0.995×46、0.998×295、0.999×139 拍；4× 为 0.990×8、0.995×292、0.998×180 拍——与 $B$ 扫描在相同总噪声 $n_0B$ 的对应点完全一致。修复后 RSMA+ 的噪声响应与 NOMA 同向、单调下降，不再出现回升；这也与固定结构线方向一致，说明原非单调由候选集与编码截断造成，已随 24 点近 1 网格与 ±8 编码消除。4/4 点严格满足 RSMA+ > NOMA > PSCom-RSMA(0.2) > SDMA > Non-semantic-RSMA（16/16 个 seed×点）；`c_min_ok` 全 1.000、`fallback`=0。

## 5.6 DDPG 学习曲线与差距诊断

![图 5-5 DDPG-24k（os5）学习曲线（定标前批次；4 seed；灰虚线为 os2 训练均值对照）](../code/figs/los/fig_learning.png)

**图 5-5** DDPG-24k（os5）学习曲线（4 seed；灰虚线为 os2 训练均值对照）。注：本图与图内标注均属**定标前批次**（$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps）；重校准后的重训曲线与训后评测见下文（图未重绘，数值以文字给出）。

**重校准后的重训（os5，同定标点）。** 4.1 节重校准定标点确定后，本文以 os5 动作范围（`out_scale=5`）、`--p0 0.04 --cmin 1e7` 覆盖（作用于训练环境）、`repair_cmin` 开、4 个训练 seed × 24k 步（800 episode/seed，其余超参与 4.2 节一致）重训 DDPG（`zhao_ddpg_recal_s0..3`）。训练曲线（`train_curve.csv`）：$\sum_k c_k$ 由训练初期（前 10 episode 均值）的 $1.19$–$1.46\times10^8$ bps 在约 100 episode（3k 步）内升到 $4.3\times10^8$ 量级，此后 4-seed 均值的 25-episode 滚动均值在 $3.7$–$4.3\times10^8$ 间波动、末段无崩溃（个别原始 episode 峰值 $4.89$–$5.07\times10^8$）；末 100 episode（最后 3000 步）4 seed 的均值各为 $4.349/4.211/4.114/4.308\times10^8$ bps（4-seed 均值 $4.245\times10^8$）。训练期探索噪声下偶发 QoS 违约（`repair_cmin` 在 $\sum_k a_k^{\rm lo}>r_0^c$ 的拍不可行、保留原 $\mathbf a$ 由罚项处理）：4 seed 各有 20/41/2/2 个 episode 的 `c_min_ok`$<1$（违约步占比 0.77%/1.31%/0.01%/0.01%），集中在探索噪声较大的前中段——与重校准后 $c_{\min}$ 真实起约束作用一致（定标前批次 $c_{\min}$ 松弛约 500 倍，全程 `c_min_ok`=1.000）。

**训后评测（重校准 env、同定标）。** 24k 步后 4 个 ckpt 的确定性评测（4 ckpt × 4 评测 seed × 4 episode = 1920 步，重校准定标点、`repair_cmin` 开）各为 $430.0/430.8/411.2/428.9$ Mbps，聚合 **$425.2\pm9.4$ Mbps（ckpt std，CV 2.2%；对应 seed std 5.8）**，`c_min_ok`=1.0000，reward $=+4.72$，mean $p_c=0.993$（逐 ckpt 0.9933/0.9931/0.9933/0.9907，几乎全程贴 os5 动作上界 $\sigma(5)=0.9933$）。该行即 5.7 节混合评测批的 DDPG 行（`code/results/zhao_hybrid_recal/bench.csv`；逐 ckpt 值为对该行的同协议复算，聚合 425.21±9.38 与 bench 逐位一致），并与训练曲线末段均值（424.5）吻合——确定性评测与带残差探索噪声（0.08）的末段训练几乎同值，策略对噪声稳健。相对重校准主表（表 5-1）：为 **PSCom-RSMA (Alg.1) 482.5 的 88.1%**、PSCom-RSMA+ 485.4 的 87.6%、PSCom-NOMA-B 532.3 的 79.9%、PSCom-SDMA 202.0 的 2.10 倍、Non-semantic 148.4 的 2.86 倍。

**口径警示：训后快评 `eval_quick.csv` 不能用于重校准结论。** `zhao_train.py` 的训后快评在新建评测环境时**未继承 `--p0/--cmin` 覆盖**（`evaluate()` 用 `ZhaoParams` 默认 $p_0=0.005$ W、$c_{\min}=2\times10^5$ bps）：同批 ckpt 在该旧定标环境下测得 $470.8/485.7/458.9/472.9$ Mbps（聚合 $472.1$、reward $+5.34$；其 Even 行 74.41 Mbps、`c_min_ok`=1.000，均为旧定标口径特征——重校准 env 下 Even 为 74.40、`c_min_ok`=0.000）。该 472.1 属旧定标测量、**不能与重校准主表横比**（直接除以 482.5 得"97.8%"是跨口径比值，不成立），本节不采用；上文 425.2 才是同 ckpt、同定标、同 1920 步协议的训后评测。核对：同 4 ckpt 在旧定标 env 下逐位复现 `eval_quick.csv` 的 DDPG/Even 各行，在重校准 env 下逐位复现 `bench.csv` 的 DDPG 行（425.21±9.38、reward $+4.72$、$p_c$ 0.993）。

**差距归因更新：重校准把"推边界"的单调问题变成"有结构"的学习任务。** 定标前批次（下文对照）中，纯 DDPG(os5) 只有定标前 RSMA+ 的 68.7%（os2 41.3%）：该定标点的最优解贴 $p_c\to1$ 边界（84.6% 步选 0.999）、$c_{\min}$ 松弛约 500 倍、最优 $\rho$ 全贴下界 0.25，学习目标退化为"把 $p_c$ 推到边界"的单调问题，17 维动作里真正起作用的维度很少——DDPG 既学不全也不稳（os5 ckpt 间 CV 10.3%）。重校准（$p_0\uparrow\to$ 计算功率占比 76.7%、$c_{\min}\uparrow\to$ 35% 用户 QoS 贴边）后，最优解有内部结构：$\rho$ 每步 3–6 个唯一值（强用户极限压缩、弱用户上移）、最弱用户恰由公共流补足 QoS、$p_c$ 在 0.995/0.998/0.999 三档间切换（表 5-1 结构指标）——$\rho$ 逐用户分配与 QoS 服务成为更有结构、更可学习的任务。同一算法、同一 24k 步预算下，DDPG 与解析参照的差距由定标前的 31.3% 收窄到 **11.9%**（482.5−425.2=57.3 Mbps），ckpt 间差异同步缩小（CV 10.3%→2.2%）。剩余差距的构成（5.7 节同协议混合对照）：把 $\mathbf a$ 换成闭式补 +2.3%（425.2→435.0）、$\rho$ 交给解析坐标搜索再补 +9.2%（→474.8，DDPG-A）；DDPG-A 与同用坐标搜索的 RSMA+（485.4）仍差 10.6 Mbps（2.2%），来自 actor 的 $p_c$ 贴 0.9933 上界——**剩余差距约三分之二是 $\rho$ 剖面学习、约五分之一是 $p_c$ 上界**，与定标前"os5 剩余差距主要来自 $\rho/\mathbf a$"方向一致、但幅度小一个量级。

**$p_c$ 上界讨论（重校准口径）。** os5 的动作上界 $p_c\le\sigma(5)=0.9933$ 在重校准主表口径下仍然截断最优 $p_c$：主线 PSCom-RSMA (Alg.1) 480 步选中 0.995/0.998/0.999 = 44.6%/51.0%/4.4%、RSMA+ 为 31.5%/67.9%/0.6%（`code/results/zhao_v2x_recal/main_steps.csv`），三档全部大于 0.9933；重训 DDPG 的 mean $p_c=0.993$、几乎全程贴上界。最优 $p_c\approx0.995$ 本身的机理需要说明：**标量等功率模型下私有流被 $M/(K-1)=4/7$ 的 SINR 上界封顶**（8 条私有流合计仅约 52 Mbps、约 6.5 Mbps/户，给多少功率都不涨），最优解必然把发射功率集中于公共流——"公共流占 99.5%"不是 RSMA 的设计意图，而是标量简化（等功率 MRT + $1/M$ 期望干扰）的结构性产物；W 优化口径下私有流封顶解除，RSMA+ W-opt 的公共功率占比均值反而降至 1.7%（5.8 节，定标前批次）。在此前提下，与定标点（"0.998–0.999 两档，15.4%/84.6%"）相比，重校准的最优档下移为 0.998 为主、0.995 次之，上界与最近档（0.995）的距离收窄到 0.0017——"动作上界截断最优 $p_c$"的机理方向不变（3.6 节），但其解释的差距份额从定标点 os2 的 57.0% 降到约两成（见上段分解），不再是首要瓶颈。

**定标前对照（os2/os5 两套，口径标注）。** 以下两段属定标点（$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps）批次（图 5-5；定标前 RSMA+$=6.0698\times10^8$ bps、NOMA $=4.8477\times10^8$），与重校准表 5-1 不横向比较。定标前 os5 的学习曲线与训后评测：$\sum_k c_k$ 由训练初期约 $1.1$–$1.4\times10^8$ bps 快速升至 $4.4$–$4.7\times10^8$ 量级、前段均值曾上冲至约 $5.1\times10^8$；24k 步后 4 ckpt 评测 $4.4483/4.5790/3.6393/4.0052\times10^8$ bps、聚合 $4.1680\times10^8\pm42.95\times10^6$（ckpt std，CV 10.3%）、reward $=+4.601\pm0.577$；os2 对照为 $2.3666/2.5794/2.5171/2.5761\times10^8$、聚合 $2.5098\times10^8\pm9.96\times10^6$（CV 3.97%）、reward $=+2.373\pm0.134$（`c_min_ok` 均 1.0000）。放宽动作范围使 DDPG +66.0%，但 ckpt 间差异随之增大——这也是本文以 ckpt std 表征训练随机性的原因；对照重校准重训（CV 2.2%、差距 11.9%），定标点越退化、学习越不稳。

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

数据来源：`code/results/zhao_hybrid_recal/bench.csv`（前三行；ckpt 为重训 `zhao_ddpg_recal_s0..3`，`--p0 0.04 --cmin 1e7` 覆盖、`repair_cmin` 开，协议同 4.2 节：每 (ckpt, 策略) 重新载入 actor、观测归一化统计取训练末值，三策略从同一初始统计出发）；参照四行取表 5-1 重校准主表（同定标点、同信道序列，直接评估口径）。±seed 为 4 个评测 seed 均值之间的样本标准差（ddof=1，先对 4 ckpt 平均）；对应 **ckpt std**（4 个训练 ckpt 各自 480 步均值间的样本标准差，ddof=1，反映训练随机性）为 9.4/18.3/1.8 Mbps（顺序 DDPG-24k、DDPG+闭式a、DDPG-A）——DDPG-A 的 ckpt std 最小（1.8 Mbps）：解析层抹平了 ckpt 间 $\rho/\mathbf a$ 的差异，只剩 1 维 $\xi$（各 ckpt 的 actor 都把 $p_c$ 推到上界附近）。mean $p_c$ 为 1920 步均值；全部 `power`=1.000；DDPG 行与 5.6 节训后评测（425.2±9.4）为同一批数。定标前 os2/os5 六行的混合数据见本节末对照段（`zhao_hybrid_ddpg_los2/los_os5/bench.csv`）。

表 5-2 的同协议拆解：把 $\mathbf a$ 换成闭式最优后，DDPG 由 425.2 升到 435.0（**+2.3%**）；再把 $\rho$ 交给解析坐标搜索（`solve_coord`）后升到 **474.8 Mbps**——比同协议 DDPG 高 **+11.7%**、比 DDPG+闭式a 高 +9.2%，为 **PSCom-RSMA (Alg.1) 的 98.4%**、PSCom-RSMA+ 的 97.8%、PSCom-NOMA-B 的 89.2%、PSCom-SDMA 的 2.35 倍；`c_min_ok`=1.000，仍低于 NOMA-B 与两条 RSMA 参照线（合并排序列第 4，高于 SDMA 202.0、Non-semantic 148.4 与 QoS 不可行的 Even 74.4）。

**关键叙事变化：重校准后 DDPG 已接近解析参照，hybrid 的增益变小。** 定标点批次（图 5-6 与本节末对照段）中，纯 DDPG(os5) 只有定标前 RSMA+ 的 68.7%——卡在 $p_c$ 边界与 17 维动作学习上；混合策略用解析 $\rho/\mathbf a$ 把它拉高 **+31.8%**（416.8→549.5 Mbps，达定标前 RSMA+ 的 90.5%、超定标前 NOMA 13.3%），是"把学习策略从边界解拉回参照"的主要手段。重校准后（表 5-2）：重训 DDPG 已达 RSMA(Alg.1) 的 88.1%，剩余 11.9% 中约三分之二是 $\rho$ 剖面、约五分之一是 $p_c$ 上界（5.6 节分解），DDPG-A 只再补 **+11.7%** 即达 98.4%。**混合策略的价值相应降低**：在重校准定标点，它不再是"大幅修正"，而是对 $\rho$ 剖面与 $p_c$ 上界的少量补差。该增益幅度是口径相关的，需诚实陈述：定标点越退化（最优解越贴 $p_c$ 边界、约束越松弛、$\rho$ 无逐用户差异），纯学习差距越大、hybrid 增益越大（定标前 +31.8%）；定标点越有结构（约束活跃、$\rho$ 动态、QoS 由公共流服务），DDPG 自己学得越接近参照（重校准 +11.7%）。"学习配置 + 解析求解"的定位不变，但其价值应按口径陈述。

从 $p_c$ 均值看，三种策略分别为 0.993/0.993/0.993，几乎一致且都贴 os5 动作上界 0.9933——学习层对公共功率的判断"方向正确、幅度封顶"（最优档 0.995/0.998/0.999 全被挡，且"公共流占约 99.5%"本身是标量私有流 $M/(K-1)$ SINR 封顶的结构性产物，见 5.6 节）；DDPG-A 与 RSMA(Alg.1) 的剩余差距 7.8 Mbps（1.6%）主要来自 $\xi$ 贴上界（0.9933 vs 0.995–0.999）与坐标搜索的档位精度，而非 $\rho/\mathbf a$（已交给解析层）。

**解读与边界。** 这是本文在复现之上的小创新：不改模型、不额外重训网络，仅用式 (12) 的解析结构（闭式 $\mathbf a$ + $\rho$ 坐标搜索）与 1 维学习输出（$\xi$）组合；仍需每步做一次 `solve_coord`（119 次候选打包），在线计算量高于纯 actor 的一次前向。DDPG-A 仍低于 RSMA(Alg.1) 7.8 Mbps：其 $\xi$ 来自 actor（贴 0.9933 上界），未做 $p_c$ 的局域搜索——若再对 $\xi$ 搜索就退化为解析线本身。故定位是：**纯学习（重训 DDPG）可作低时延近似（88.1%）；混合（DDPG-A）以可接受的计算量把学习策略拉到解析参照的 98.4%**；两者都不替代解析参照。与定标前（纯学习 68.7%→混合 90.5%）相比，重校准后"纯学习已接近可用、混合只补少量差距"——混合的必要性下降，但仍是把学习策略拉回参照 98% 以上的最直接手段。

**定标前对照（os2/os5，口径标注）。** 定标点（$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps）批次的混合结果（图 5-6；`code/results/zhao_hybrid_ddpg_los2/bench.csv`、`zhao_hybrid_ddpg_los_os5/bench.csv`；协议同表 5-2，os2/os5 定标点训练的各 4 ckpt，其 `±` 为 ckpt std）：os2 下 DDPG $2.5098\times10^8$ → DDPG+闭式a $2.6812\times10^8$（+6.8%）→ DDPG-A $3.9898\times10^8$（比 DDPG(os2) +59.0%，达 $p_c\le0.88$ 最优 $4.0418\times10^8$ 的 98.7%、定标前 RSMA+ 的 65.7%）；os5 下 DDPG $4.1680\times10^8$ → DDPG+闭式a $4.7494\times10^8$（+13.9%）→ DDPG-A $5.4948\times10^8$（比 DDPG(os5) **+31.8%**，达定标前 RSMA+ 的 90.5%、NOMA 的 113.3%，在定标前主表 14 条线中列第 2；剩余 $5.75\times10^7$ bps 即 9.5% 来自 actor $p_c$ 0.988 与最优 0.998–0.999 的差别）。两口径的增益结构方向一致（解析 $\rho$ 的贡献大于闭式 $\mathbf a$：定标前 os5 为 +13.9%/+15.7%，重校准为 +2.3%/+9.2%），幅度差一个量级——定标点越退化、纯学习越差、hybrid 增益越大。

## 5.8 波束 W 优化、SCA 与低 SNR 的公平对照

表 5-1 的主结果、5.2–5.5 节的四类扫描均建立在固定 MRT 等功率、私有流等功率、$1/M$ 期望干扰的标量口径上，各线都没有显式的波束 $\mathbf W$ 自由度；该口径同时也是 DDPG 的动作空间。但 Zhao 原文的 Algorithm 2/3 以式 (43) 的 SCA 联合优化 $(\mathbf a,\mathbf W)$，§IV 的比较基线是否同样做波束优化又未明说。**口径标注：本节（及 5.2–5.5 节）的数字均运行于定标点 $p_0=0.005$ W、$c_{\min}=2\times10^5$ bps 的批次，先于 4.1 节的重校准；文中“标量 MRT 主表值”指该批主表的登记值，不与 5.1 节重校准表横比。** 因此，仅凭标量口径的排序（重校准主表为 NOMA-B 比 RSMA 高 10.3%、RSMA 为 SDMA 的 2.39 倍；本节定标前主表为 +191.3%/+25.21%）既不能回答“这些差距有多少来自结构的波束自由度、多少来自只给 RSMA 的公共流处理”，也不能回答“RSMA 的优势是否只在高 SNR 成立”。为此本节做三项对照：**W 数值优化（W-opt）** 给四个方案相同的完整 CSI 波束自由度；**SCA** 按原文式 (43)+Algorithm 2 用 cvxpy/Clarabel 真正实现；**低 SNR 对照与噪声探针** 检验跨 SNR 的稳健性。实现与设置分别见 3.7、4.2 节；全部对照与定标前主表使用相同的 480 步、同一批 $h$、各方案各自的 $\rho$ 与 $P_{\rm tx}$（各方案内部同 $\rho$、同 $P_{\rm tx}$）。

图 5-7 与表 5-3 给出结果。W-opt 每步重新优化四个方案的 $\mathbf W$（4 起点×300 步 Adam，完整 CSI）；SCA 为式 (43)+Algorithm 2 的单起点 30 轮实现，$\rho$ 固定为 24 点 $p_c$ 网格解或 `solve_coord(pc=0.2)` 的 $\rho$，不在此处做外层 Algorithm 3 的 $\rho$ 子问题（完整 Algorithm 3 另见 5.9 节；表 5-3 的 SCA 列严格说是“式 (43)+Algorithm 2 的 SCA + 外生 $\rho$”）。表中标量 MRT 列取定标前主表登记值；同一完整 $h$ 上的真-h MRT-realized 用等功率 MRT 重算；W-opt 与 SCA 均在相同 $h$ 上评估。单位均为 Mbps（1 Mbps = $10^6$ bps）；标量 MRT 的主表登记值与直接标量式（607.59/248.55/208.60/487.75）相差 ≤0.62%，来自编码，比较“标量 vs 真-h”时用直接标量式。

![图 5-7 波束 W 优化 / SCA 公平对照与低 SNR 探针](../code/figs/los/fig_fair.png)

**图 5-7** 波束 W 优化 / SCA 公平对照与低 SNR 探针（V2X-LOS，480 步；$K=8$，$v=50$ km/h）。注：标量 MRT=主表口径；真-h=同 $h$ 的 MRT-realized；W-opt=4×300；SCA=式 (43)/Alg. 2 单起点 30 轮；†=NOMA-SCA 高 SNR 首解失败→best-MRT 退化；SCA 误差棒为 ±1 标准差（ddof=1，480 步）；RSMA(0.2) 与 RSMA+ 同 $\rho=0.25$，SCA 未单列（—）。

**表 5-3 V2X-LOS 480 步的 W 优化 / SCA 公平对照（同 $h$、同 $\rho$、同 $P_{\rm tx}$；4 评测 seed × 4 episode = 480 步；单位 Mbps）**

| 方案 | 标量 MRT（主表口径） | 真-h MRT-realized | W-opt（4×300） | SCA（式 (43)+Alg. 2，30 轮） |
|---|---:|---:|---:|---:|
| PSCom-RSMA+ | 606.98 | 493.07 | **1724.58** | **1750.21 ± 170.46** |
| PSCom-RSMA(0.2) | 248.30 | 228.35 | 1735.94 | — |
| PSCom-SDMA | 208.39 | 223.46 | **1430.24** | **1526.53 ± 115.01** |
| PSCom-NOMA | 484.77 | 410.33 | **469.74** | 421.04 ± 30.30† |

注：标量 MRT 列为定标前主表（$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps 批次；表 5-1 已更新为重校准口径）的登记值（606.98/248.30/208.39/484.77 Mbps）；直接标量式为 607.59/248.55/208.60/487.75 Mbps，差 ≤0.62%，来自编码。W-opt 与 SCA 同 $h$、同各方案 $\rho$、同 $P_{\rm tx}$：RSMA+/SDMA 的 $\rho$ 全为 0.25，NOMA 为 0.7×7+0.25（RSMA(0.2) 的 $\rho$ 也全为 0.25，故其 W-opt 与 RSMA+ 是同一问题）。SCA 列为均值 ± 480 步样本标准差（ddof=1）；RSMA-SCA 与 SDMA-SCA 480/480 可行；† NOMA-SCA 的 (43) 首解在 480 步全部失败，421.04 是 4 个 MRT 候选中的 best feasible（best-MRT 退化值），不是有效 SCA 结果，不能据此作 RSMA 对 NOMA 的 SCA 结论。

**W 优化后的排序：SDMA 大幅追近，NOMA 掉到第三。** W-opt 下 RSMA+ 1724.58、SDMA 1430.24、NOMA 469.74 Mbps，排序为 RSMA+ > SDMA >> NOMA。相对标量 MRT，SDMA 由 208.39 升到 1430.24（×6.86），RSMA+ 由 606.98 升到 1724.58（×2.84），NOMA 由 484.77 微降到 469.74（−3.1%；相对直接标量式 487.75 为 ×0.963）。RSMA+ 对 SDMA 的领先从主表的 +191.3%（2.913 倍）收窄到 +20.6%（1724.58/1430.24=1.2058；SDMA 为 RSMA+ 的 82.9%，451/480 步 RSMA+ 更高）；RSMA+ 对 NOMA 则从 +25.21% 扩大到 +267.1%（NOMA 仅为 RSMA+ 的 27.2%），且 SDMA 反超 NOMA 3.04 倍（480/480 步）。NOMA 只有单个公共波束、其 max-min 受最弱用户限制（$r_0^c$ 均值 118.07 Mbps，标量口径约 122.6 Mbps），W 优化收益很小，这是 NOMA 在公平波束口径下落后的直接原因。换言之，定标前主表的 +191.3% 在很大程度上是“SDMA 被 MRT 等功率削弱”的结果；给 SDMA 同样的完整 CSI 波束自由度后，RSMA+ 的领先仅约两成。W-opt 本身仍有边界：它是完整 CSI oracle、4×300 预算对 RSMA+/SDMA 偏保守（32 步抽查 8×600 后 RSMA+ +4.7%、SDMA +8.0%、NOMA +0.1%；按比例外推 RSMA+/SDMA 约 +17%，仍远低于 +191%），且目标为 $\sum_k c_k$，解偏向强用户：RSMA+ W-opt 的平均 $\min_k c_k=0.205$ Mbps，几乎贴在 $c_{\min}=0.2$ Mbps。因此 W-opt 是“总和速率最大化、完整 CSI、非逐用户公平”的强基线，不是“公平波束优化”的全部。

**标量 MRT 模型在高 SNR 下偏高。** 同一 480 步、同一 $\rho$ 下，把标量式与真-h MRT-realized 对照：RSMA+ 607.59 vs 493.07（标量高 23.2%）、NOMA 487.75 vs 410.33（高 18.9%）、RSMA(0.2) 248.55 vs 228.35（高 8.9%），而 SDMA 208.60 vs 223.46（标量反低 6.6%）。原因在于标量“公共流”模型假设同一个 $w_0$ 对所有用户同时达到 $p_c\gamma_{0,k}$——独立瑞利信道下不可能，$M=4$ 的单个公共波束无法对 8 个方向同时满增益；$1/M$ 只是私有流干扰的期望。标量模型只在平均/期望意义下自洽，在高 SNR 下会高估公共流（RSMA+、NOMA、RSMA(0.2)）而略微低估干扰受限的 SDMA，因而不能把表 5-1 的绝对差距当作逐实现的公平差距。

W-opt 的 $\rho$ 与公共功率占比也说明主表的运行点不是 W 优化下的最优运行点。V2X-LOS 下 RSMA+ 与 RSMA(0.2) 的 $\rho$ 全为 0.25，两者 W-opt 实为同一优化问题；1735.94 vs 1724.58 的 0.66% 差异来自 $p_c$ 初值（0.998/0.999 vs 0.2）与 Adam 局部最优噪声，不是不同问题的差异。RSMA+ W-opt 的公共功率占比均值仅 0.0175（1.7%），与标量解 $p_c\approx0.999$（84.6% 选 0.999、15.4% 选 0.998）完全不同；SCA 的 $p_c$ 占比均值 0.208（未收敛、初值 $p_c=0.5$），也远高于 W-opt。这说明 W 优化后最优解以私有波束为主，主表“$p_c\to1^-$ 的私有流极限”机理只在标量 MRT 等功率口径下成立，不能作为 W 优化后的普适机理。

**SCA 与 W-opt 同量级，但结果是首次实测/下界。** SCA 给出 RSMA-SCA 1750.21±170.46、SDMA-SCA 1526.53±115.01 Mbps；RSMA-SCA 对 SDMA-SCA 的领先为 +14.65%（均值比 1.1465，中位比 1.152，465/480 步更高）——比 W-opt 口径的 +20.6% 更小，但没有追平；对 NOMA-SCA（退化的 421.04±30.30）为 4.16 倍，不能当作对 NOMA 的有效 SCA 结论。与 W-opt 对比：RSMA-SCA 均值高 1.49%（1750.21 vs 1724.58），但配对中位 −0.41%，230/480 步 SCA 更高；SDMA-SCA 比 SDMA W-opt 高 6.73%（中位 +4.31%，355/480 步）。两者同量级：W-opt 是多起点 Adam 直接优化精确目标、分布更稳，SCA 是单起点式 (43) 凸内近似、存在 −84.6% 级坏点；在固定 $\rho$ 的 $(\mathbf a,\mathbf W)$ 子问题上没有哪一方系统性占优。SCA 的 caveats 必须同时报告：V2X-LOS 高 SNR 下 RSMA-SCA 用 $p_c=0.2$ 的 MRT 初值时 (43) 从第 6 轮起数值失败，改用 $p_c=0.5$ MRT 初值才 480/480 可行；单起点 30 轮仅 13.8% 的步达到 $10^{-4}$ 收敛（415/480 步达 30 轮上限），$p_c$ 占比均值 0.208、分布很宽（最差 −84.6%、最好 +38.4%），对初值敏感。因此该行应读作“式 (43)+Algorithm 2 首次实测/下界”，不是收敛值，也不是全局最优。SDMA-SCA 480/480 可行、91.7% 收敛，且 SDMA 没有 (42) 约束，数值上更稳。NOMA-SCA 的首解 480 步全部失败（Clarabel infeasible/SolverError），故表中 421.04 只能作为 best-MRT 退化值；NOMA 的 W-opt 469.74 仍只有 RSMA+ W-opt 的 27.2%，不改变“W 优化下 RSMA+ 远高于 NOMA”的结论。

**低 SNR 的 SCA 对照：与 W-opt 基本打平。** 另取旧 UMa-NLOS 批（$\gamma_0$ 均值 17.66 dB、min $-13.9$ dB；低 SNR 场景；480 步；与 V2X-LOS 不可横向比）做同 $h$、同 $\rho$、同 $P_{\rm tx}$ 的 SCA 对照：RSMA-SCA 372.28±125.66 vs W-opt（当前环境重算 4×300）373.52±126.19（均值 −0.29%，中位差 −0.02 Mbps，222/480 步 SCA 更好）；SDMA-SCA 320.53±145.16，RSMA-SCA 均值高 +16.1%、中位高 +2.69%、452/480 步更高；NOMA-SCA 10.21±7.31。W-opt 8×600 在 12 步子集上只比 4×300 高 0.11%，SCA 从 W-opt8 热启动只再高 0.01%，说明给足预算的 W-opt 已接近 SCA 的局部固定点。低 SNR 下 SCA≈W-opt，RSMA-SCA 对 SDMA-SCA 的 +16.1% 与 V2X-LOS 高 SNR 的 SCA 口径 +14.65% 同量级，远小于主表标量 MRT 的 +191.3%；且 28/480 步 SDMA-SCA 反超，这个剩余差距应视为两个单起点局部解之差，不能当作 RSMA 结构的普适优势。

**低 SNR 噪声探针：RSMA+ 仍最高，NOMA 在 300× 掉到 SDMA 之下。** 主噪声扫描只到 4×（$\gamma_0$ 仍 30–50 dB），并未真正进入低 SNR。把噪声功率乘以 10/30/100/300（$\gamma_0$ 压到约 10–25 dB），$K=8$、2 seed×2 ep=120 步/点、`repair_cmin` 开，标量 MRT 五线的结果（e8 bps）为：RSMA+ 4.610/3.972/3.256/2.579；NOMA 3.359/2.729/2.046/1.445；RSMA(0.2) 2.470/2.443/2.356/2.157；SDMA 2.077/2.062/2.013/1.894；Non-semantic-RSMA 0.705/0.696/0.667/0.602（依噪声倍数 10×/30×/100×/300× 排列）。RSMA+ 在四个点仍最高：300× 时 2.579e8，比 SDMA 1.894e8 高 36.2%、比 NOMA 1.445e8 高 78.5%；NOMA 在 300× 时掉到 SDMA 与 RSMA(0.2) 之下（1.445 < 1.894 < 2.157，e8 bps），排名从第二降至第四；RSMA(0.2) 在 100× 与 300× 也高于 NOMA。RSMA+/SDMA 的倍数由 10× 的 2.22 倍逐点收窄到 30× 1.93、100× 1.62、300× 1.36，方向与 Zhao 原文“高噪声时 RSMA 对 SDMA 的优势收窄”一致，但机理是 RSMA 的公共流噪声受限退化而非原文的干扰管理机制，不能称复现其机理。

**小结：本节批次内 RSMA 最高、幅度与次序条件性；重校准后标量排序亦翻转。** 跨标量 MRT、W-opt、SCA 与低 SNR 探针（本节均为定标前批次），RSMA 类始终最高；但“与 Zhao 原文排序一致”只保住“RSMA 最高”这一条（且仅限本节定标前口径——5.1 节的重校准主表在标量口径下即出现 NOMA-B > RSMA，+10.3%）：定标前主表 MRT 口径为 RSMA+ > NOMA > PSCom-RSMA(0.2) > SDMA，W-opt/SCA 口径为 RSMA+ > SDMA >> NOMA（SDMA 反超 NOMA 3.04 倍），两种口径的 NOMA/SDMA 次序都与原文“NOMA 略低、SDMA 紧随”不一致；RSMA+ 对 SDMA 的领先从 +191.3% 收窄到 W-opt 的 +20.6%、SCA 的 +14.65%，低 SNR 下 SCA 的 +16.1% 也与高 SNR 的 +14.65% 同量级，且 300× 探针下 RSMA+/SDMA 倍数为 1.36。故“RSMA 优势只在高 SNR”在本模型不成立：低 SNR（UMa-NLOS 的 SCA、噪声×10–300 的 MRT 标量）下 RSMA 仍最高，只是幅度随口径/SNR 收窄；反过来，主表的高倍数与“NOMA 第二”也不是公平波束优化下的普适结论。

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

从定标前主表与各扫描看（本节讨论沿用定标前口径；重校准主表的六线排序与 PSCom-NOMA-B 定义见 5.1、3.3 节），**本文自设的 V2X highway LOS 主场景（$K=8$、$M=4$）**在固定 MRT 等功率标量口径下排序为 PSCom-RSMA+ > NOMA > PSCom-RSMA(0.2) > SDMA > Non-semantic-RSMA。它不能与 Zhao 原文的排序直接对上：RSMA 类最高（PSCom-RSMA+ $6.070\times10^8$ bps）与非语义 RSMA 最低（$0.709\times10^8$ bps）一致，但本文 NOMA（$4.848\times10^8$）比 SDMA（$2.084\times10^8$）高 132.6%，而 5.8 节 W 优化后 RSMA+（1724.58 Mbps）> SDMA（1430.24）>> NOMA（469.74），NOMA 仅为 RSMA+ 的 27.2%、被 SDMA 反超 3.04 倍。也就是说，在该自设场景里“NOMA 略低、SDMA 紧随”的次序与相对差距没有复现，**跨口径唯一稳定的是“RSMA 最高、非语义最低”**；主表 MRT 口径的 NOMA > SDMA 是标量公共流假设与 SDMA 被 MRT 等功率削弱的产物，W 优化口径的 SDMA >> NOMA 则来自单公共波束的 max-min 限制。

把设置换回 Zhao 原文 §IV（$K=4$、$M=8$、30 dBm、10 MHz、$128.1+37.6\log_{10}d_{\rm km}$、4 dB 阴影、$d\sim U(50,500)$ m）并用修复后实现重跑后，5.9 节给出了不同图景：**标量 MRT 默认点的五线排序确实复现为 RSMA+ 50.7509 > RSMA(0.2) 35.3582 > NOMA 30.8200 > SDMA 29.4474 > NonSem 9.8480（×10^7 bps）**，NOMA 仅比 SDMA 高 4.66%（4/4 seed 同向，$p=0.090$），RSMA+ 比 NOMA 高 64.67%——排序与原文一致，但 RSMA+ 对 NOMA 是大幅领先而非“略低”，幅度不吻合。这一排序只存在于标量 MRT 的等增益公共流假设下：同 $h$ 的 W-opt 公平对照给出 RSMA+ 1286.62≈SDMA 1279.70（+0.54%，预算核对属预算内、应报“打平”）>>NOMA 295.94 Mbps，真-h MRT-realized 下 NOMA 224.26 掉到 SDMA 320.61 之下（−30.1%）；四类扫描中 Fig.6/7/9 趋势 PASS，Fig.8 仅部分（B=20/40 时 SDMA>NOMA），Fig.10 已补做简化扫描（V8 PARTIAL）。因此**不能写“完全复现”**：准确表述是“在原文 §IV 设置的标量 MRT 口径下，五线排序与原文一致（RSMA+ > NOMA > SDMA > NonSem）；但 RSMA+ 高 NOMA +64.7%（非 ‘slight lag’），且在把波束 W 优化/SCA 纳入的公平口径下 RSMA+ 与 SDMA 打平（1286.62 vs 1279.70 Mbps）、NOMA 远低（295.94 Mbps）”；V6 只判 PARTIAL；V1/V2/V3/V4/V7 PASS，V5/V6 PARTIAL，V8 PARTIAL。

在标量 MRT 等功率口径下，RSMA+ 对 NOMA 的 25.21% 领先主因是 $p_c\to1^-$ 的私有流速率极限与近 1 网格：在等私有功率下，$p_c$ 从 1 略退时 $p_k>0$，$r_k^p$ 的 SINR 上界为 $M/(K-1)=4/7$（约 $6.5$ Mbps/户），而 $p_c=1$ 时 $r_k^p$ 严格为 0；同时 $p_c$ 越接近 1，$p_k$ 越小、噪声最终占优，$r_k^p$ 在 0.998–0.999 附近达到峰值。因此默认点 84.6% 的步选 $p_c=0.999$、15.4% 选 0.998，$p_c=1$ 零拍；RSMA+ 以 0.1%–0.2% 的公共功率让渡换取 8 户约 6.5 Mbps/户的私有流速率。24 点网格（含 0.99/0.995/0.998/0.999）与 ±8 编码是使这一最优点可被求解并可执行的必要条件；若网格在 0.95 后直接到 1.00，就会漏掉该增益。需要限定的是，这一机理依赖标量模型中“单个公共波束对全部用户同时满增益”的假设，只在固定 MRT 等功率口径下成立；W 优化后 RSMA+ 的最优 $p_c$ 占比均值仅 0.0175（SCA 为 0.208），解以私有波束为主，RSMA 的领先更多来自私有波束（W 优化下 RSMA+ 1724.58 vs SDMA 1430.24 Mbps，+20.6%），而不是公共功率让渡。标量口径的 $p_c\to1^-$ “免费私有流”与 W 优化后的私有波束主导是两种不同运行点。

在标量口径下，自适应 $p_c$ 的收益在低 $P_{\max}$ 时最显著：$P_{\max}=0.25/0.5$ W 时 RSMA+ 对 NOMA 领先 +26.40%/+26.65%（对应 $p_c$ 取 0.990/0.995 与 0.995/0.998/0.999）；$P_{\max}=1$ W 时 +25.21%，$2/4$ W 时收窄为 +21.32%/+15.91%（$p_c$ 全选 0.999）。

相对 Non-semantic-RSMA 的 +756.4%（8.56 倍）主要来自语义压缩（$\rho<1$、$p_{\rm comp}>0$）——NonSem 本身已含公共流（$\rho=1$、$p_{\rm comp}=0$），且比 Even 低约 4.8%。在标量 MRT 等功率口径下，相对 SDMA 的 +191.3% 中，公共流贡献了主要部分（NOMA 仅公共流即比 SDMA 高 132.6%），RSMA+ 的近 1 私有流再贡献 +25.21%；但 W 优化后 SDMA 大幅追近（+20.6%）：+191.3% 主要是只优化 RSMA 的 W、SDMA 被 MRT 等功率削弱所致——更准确地说，是标量公共流的满增益假设与 SDMA 的 MRT 等功率限制共同造成，不能当作多址结构的本质优势。

主线中的 **Zhao-Ref**（固定 $p_c=0.2$ 的旧贪婪 $\rho$ 参照）在本场景中仅 $6.2155\times10^7$ bps、低于 Even（0.835×Even），说明固定 $p_c=0.2$ 下旧贪婪 $\rho$ 在 LOS 强用户上不划算；本文因此以 PSCom-RSMA+ 为 proposed 数值参照，而不是以 Zhao-Ref 作为主参照。四组扫描共 19/19 个点严格满足 RSMA+ > NOMA > PSCom-RSMA(0.2) > SDMA > NonSem，`c_min_ok` 全 1.000、`fallback`=0；随噪声增大 RSMA+ 的 $p_c$ 选择平滑下移（0.999→0.998/0.999→0.995/0.998/0.999→0.990/0.995/0.998），噪声扫描单调下降。

**Algorithm 1–3 的讨论。** 5.9 节按原文 §III-A、§III-C 实现了 Algorithm 1（(18) 0–1 定段 + (23) 初始化 + (21)(22) 排序 + (24)(26) 贪婪）与 Algorithm 3（Alg 1 ↔ Alg 2 的 $E=4$ 轮交替），V2、V3 均判 PASS；但结果并不支持“Algorithm 1/3 带来增益”的期待。Zhao 原设置下 Alg3 1287.07±232.05 与只 SCA-30 的 1286.79±231.97 Mbps 仅差 +0.02%（14/16 更好），`rho_changed=0/16`、$D_k$ 恒 [3,3,3,3]，Alg 1 只是把 (23) 初值 0.4 压回初值本就等于的 0.25；V2X-LOS 下 Alg3 的 +3.22%（455/480 更好，中位 +1.19%）同样伴随 `rho_changed=0/480`，增益来自 SCA 续跑（总轮数 90.2 vs 28.6）与热启动重新线性化偶尔逃出坏局部点，前 24 步与单次 SCA-120 子集比中位 −0.46、14/24 更差。初值 $\rho_0$ 则强烈影响 Alg3：ep0/ep3 从 0.4 出发仅 950.98/1055.43 Mbps，从 1.0 出发因 (18a) 中点无可行段回退到 311.64/304.05 Mbps。因此 Algorithm 3 在本参数设置下与只 SCA 实质相同；“Alg 1 提升 $\rho$ 分配”的假设未被数据支持。这一负结果与 5.8 节“W-opt/SCA 下 RSMA+ 与 SDMA 打平、NOMA 远低”的结论一致：真正起作用的是波束优化与 SCA 的数值路径，而不是 $\rho$ 子问题。

5.8 节进一步给出了与主表并列的公平对照与低 SNR 证据。W-opt 下 RSMA+ 1724.58 > SDMA 1430.24 > NOMA 469.74 Mbps；SCA 下 RSMA-SCA 1750.21±170.46 > SDMA-SCA 1526.53±115.01 >> NOMA-SCA 421.04±30.30（后者为 best-MRT 退化值，不是有效 SCA）；RSMA+ 对 SDMA 的领先由 +191.3% 收窄到 +20.6%（SCA +14.65%），对 NOMA 则变为 +267.1%；低 SNR（旧 UMa-NLOS，$\gamma_0$ 均值 17.66 dB）下 RSMA-SCA 372.28≈W-opt 373.52 > SDMA-SCA 320.53（+16.1%），噪声×10–300 的 MRT 标量探针下 RSMA+ 仍最高（300× 时比 SDMA +36.2%），NOMA 在 300× 掉到 SDMA 之下。故在本文 V2X 主场景内，“RSMA 最高”跨 SNR 与口径稳健；优势幅度、NOMA/SDMA 次序与“$p_c\to1^-$ 机理”则是条件性的：主表 MRT 口径的 +191.3%/+25.21% 和 W 优化口径的 +20.6%/+267.1% 属于两种不同问题，不能混用。5.9 节把设置换回 Zhao 原文 §IV 后，标量 MRT 默认点出现 RSMA+ > NOMA > SDMA 的排序，但 W-opt/真-h 下 NOMA 均落到 SDMA 之下（−76.9%/−30.1%），故同样只能算部分复现（V6 PARTIAL），不能与 V2X 主表的结论混用。

**局限。**（1）**求解器与波束模型（已补 SCA 与 W 优化，但仍有边界）**：主线 PSCom-RSMA+ 仍是 24 点 $p_c$ 网格 × 7 点 $\rho$ 坐标搜索 × 闭式 $\mathbf a$ 的数值参照，不是式 (12) 的全局最优，也不等同于 Zhao 的 Algorithm 3；Zhao-Ref 仅作 Algorithm 1 一致性参照。3.7/5.8 节已实现式 (43)+Algorithm 2 的 SCA（cvxpy 1.7.5/Clarabel 0.11.1，`is_dcp()=True`、`is_dpp()=True`，每解 (43) 约 5–20 ms、30 轮约 0.3 s）与完整 CSI 的 W 数值优化（4×300 Adam）；表 5-3 的 SCA 列是“式 (43)+Algorithm 2 + 外生 $\rho$”的公平对照基线（$\rho$ 取自 24 点 $p_c$ 网格解或 `solve_coord(pc=0.2)`）。完整 Algorithm 1 与 Algorithm 3 已在 5.9 节按原文实现并用 $K=4$、$M=8$ 原设置与 V2X-LOS 跑过（V2、V3 PASS），但 Algorithm 1 未改变 $\rho$（`rho_changed=0/16`、0/480），Alg3 与只 SCA 实质相同；Algorithm 3 的 (18) 中点近似需两处修补（V2X 的 1299/1779 次 Alg 1 调用触发 (18b) 弱用户松弛，$\rho_0=1.0$ 触发 (18a) 回退），且对初值 $\rho_0$ 敏感（ep0：$\rho_0=0.25/0.40/1.00$ → 1236.63/950.98/311.64 Mbps）。SCA 是单起点、30 轮、局部且只保证凸代理目标非降；V2X-LOS 高 SNR 下 RSMA-SCA 用 $p_c=0.2$ MRT 初值时 (43) 从第 6 轮起数值失败，改用 $p_c=0.5$ 初值才 480/480 可行，仅 13.8% 的步达 $10^{-4}$ 收敛（415/480 步达 30 轮上限）、$p_c$ 占比均值 0.208（W-opt 为 0.0175），结果应读作首次实测/下界，不是收敛值；NOMA-SCA 首解 480 步全部失败，表中 421.04 是 best-MRT 退化值，不是有效 SCA，不能用于强结论；SDMA-SCA 480/480 可行、91.7% 收敛、无 (42) 约束。W-opt 是完整 CSI oracle（72 个实自由度）、4×300 预算对 RSMA+/SDMA 偏保守（32 步 8×600 抽查：RSMA+ +4.7%、SDMA +8.0%、NOMA +0.1%），且目标为 $\sum_k c_k$、解偏向强用户（RSMA+ 平均 $\min_k c_k=0.205$ Mbps≈$c_{\min}$），不是逐用户公平；V2X-LOS 下 RSMA+ 与 RSMA(0.2) 的 $\rho$ 全为 0.25，W-opt 实为同一问题（差 0.66% 为 Adam 局部最优噪声）。完整 $h_k=\sqrt{\gamma_{0,k}}u_k/\|u_k\|$ 是逐时隙 i.i.d. 瑞利方向，非真实 V2X 小尺度信道；标量 MRT 模型在高 SNR 下高估真-h 公共流（RSMA+ 607.59 vs 493.07、+23.2%；NOMA 487.75 vs 410.33、+18.9%；RSMA(0.2) 248.55 vs 228.35、+8.9%；SDMA 208.60 vs 223.46、−6.6%），$1/M$ 只是干扰期望；因此表 5-1 的绝对值与 +191.3%/+25.21% 是口径相关的。（2）**口径条件性与 $p_c$ 机理的适用边界**：+191.3%（RSMA+ 对 SDMA）与 +25.21%（对 NOMA）是固定 MRT 等功率、私有流等功率、$1/M$ 期望干扰的标量口径；W-opt 下分别改为 +20.6% 与 +267.1%（SDMA 反超 NOMA 3.04 倍），SCA 下 RSMA-SCA 对 SDMA-SCA 为 +14.65%、对 NOMA 退化值 4.16 倍，低 SNR UMa-NLOS SCA 下为 +16.1%。在本文 V2X 主场景内“RSMA 最高”跨口径/跨 SNR 稳健，但优势幅度和 NOMA/SDMA 次序不稳健：主表 MRT 口径为 RSMA+ > NOMA > PSCom-RSMA(0.2) > SDMA，W-opt/SCA 口径为 RSMA+ > SDMA >> NOMA；V2X 主场景的这两种口径都不是原文“NOMA 略低、SDMA 紧随”。原文设置复跑（5.9 节）在标量 MRT 默认点虽有 RSMA+ > NOMA > SDMA（NOMA 仅高 4.66%），但 RSMA+ 高 NOMA 64.67% 并非“略低”，且 W-opt/真-h 下 NOMA 落到 SDMA 之下（−76.9%/−30.1%），故 V6 只判 PARTIAL。低 SNR 时 NOMA 在 300× 噪声下掉到 SDMA 与 RSMA(0.2) 之下（1.445 < 1.894 < 2.157，e8 bps）；“RSMA 优势只在高 SNR”不成立，但幅度随 SNR/口径变化。主表 $p_c\to1^-$ 私有流极限的机理只在标量口径成立；W 优化后最优 $p_c$ 占比均值 0.0175、解以私有波束为主，W-opt 与 SCA 的 $p_c$ 占比（0.0175/0.208）也与标量解的 0.999 完全不同。上述结论不应推广为对真实 V2X 小尺度信道或完整 Algorithm 3 的断言。（3）**离散化与编码口径**：经复核修正了编码截断，动作 logit 截断由 $\pm3$ 放宽到 $\pm8$，可执行 $\rho\in[0.2503,0.9997]$、$p_c/P_{\rm tx}$ 内部点 $[0.000335,0.999665]$；$p_c$ 端点靠 pin 实现，$\mathbf a$ 的零分量仍有约 0.03%–0.12% 的 softmax 残余，repair 投影会重排 $\mathbf a$。修复后 PSCom-RSMA(0.2)、SDMA 的执行值与未编码求解值相差 0.10%、NOMA 相差 0.61%，5.5 节噪声扫描的旧非单调也随之消失；但 24 点 $p_c$ 网格与 7 点 $\rho$ 网格仍是离散集，0.999 之后未再加密。（4）**DDPG 的动作范围与训练预算**：`out_scale=2` 使 $p_c\le0.881$、$\rho\in[0.34,0.91]$，`out_scale=5` 放宽到 $p_c\le0.9933$、$\rho\in[0.255,0.995]$；两套各训练 24k 步、4 个 seed。差距归因：os2 的 $3.560\times10^8$ bps 差距中 $p_c$ 上界占 57.0%、给定 $p_c$ 的 $\rho/\mathbf a$ 学习占 43.0%；os5 的剩余 $1.902\times10^8$ bps 主要来自 17 维动作的 $\rho/\mathbf a$ 学习；DDPG-A(os5) 剩余 $5.75\times10^7$ bps（9.5%）来自 actor 的 $p_c$（均值 0.988）与最优 0.998–0.999 的差别。未做 1 维 actor 重训、未做 $p_c$ 局域搜索，也未做 DDPG 与解析线的同 seed 配对显著性检验。（5）**场景、参数与基线覆盖有限**：主结果仅为单 $K=8$、单速度 50 km/h；$p_0$、$P_{\max}$、$B$、噪声各只做 4–6 点单因素扫描，主场景未做 $c_{\min}$、$\rho_{\min}$、$C,A$、$M$、$K$、速度的敏感性；参数多为本文设定，$v$ 等未扫描；Even 是弱参考线（Random 已比 Even 高 83.8%）；默认点 $c_{\min}$ 全程松弛，主表结论不外推到 $c_{\min}$ 收紧；本文的"语义速率"沿用 Zhao 的速率层模型，未测真实 DeepSC 保真度。W-opt/SCA 只覆盖 V2X-LOS 默认点（$K=8$、$v=50$ km/h）的 480 步，未对四类扫描重做 W-opt/SCA；低 SNR 只有旧 UMa-NLOS 的一批 480 步与 2 seed×2 ep=120 步/点的噪声探针（未做完整 480 步扫描），噪声探针只跑标量 MRT 线，未跑 W-opt/SCA；两批低 SNR 数据的绝对数值不可与 V2X-LOS 主表横比。此外，早期旧 UMa-NLOS 标量压力场景下 RSMA 与 SDMA 接近，但本次低 SNR 公平对照（SCA）给出 RSMA-SCA 372.28 > SDMA-SCA 320.53（+16.1%）、噪声×10–300 探针下 RSMA+ 仍最高，故不能再说“UMa-NLOS 下 RSMA 优势消失”或“RSMA 只在高 SNR 有优势”；本文主表结论仍限于 highway LOS 与本文参数，低 SNR 结果作为独立对照给出，详见 §5.8 与附录。原设置复跑只算部分复现（V6 PARTIAL，5.9 节）：V4 已补齐 PASS（第十九批），V5 的 Fig.10 已补做简化扫描（V8 PARTIAL），[23] 的 $p_0/A/B/C/\rho_{\min}/c_{\min}$ 数值未得；V1 PASS 只表示设置对齐。

**反思：上述“RSMA 最高”要怎样读。** **关键反思（2026-12-19 下午，把三套口径的最优解放一起看）**：标量 MRT 口径下 RSMA+ 的最优 $p_c/P_{\rm tx}$ 为 0.85–0.999（Zhao 原设置均值 0.94；V2X-LOS 0.998–0.999）——公共流占 85–99.9% 功率，本质是“NOMA + 少量私有流”的退化边界解；公平 W 优化/SCA 口径下 RSMA 的 $p_c$ 占比仅 0.7–1.7%，几乎全私有流，RSMA 与 SDMA 打平（差 <1%）。**因此本文没有测到 RSMA 相对 SDMA/NOMA 的实质优势**：“RSMA 最高”只能读作“RSMA 至少不差”；标量 MRT 的 +191.3%/+25.2% 是 $p_c\to1$ 退化解、SDMA 被 MRT 等功率削弱与公共流标量假设三者叠加的产物。理论上，完美 CSI + 求和速率最大化下 SDMA 已达最优，RSMA 的优势需不完美 CSI 或公平性约束才出现（本文未做）。

## 5.11 创新模块结果

**协议与口径。** 本节报告 3.8/3.9 节两个创新模块的结果：24 个重校准 V2X 信道状态（`code/results/zhao_beam_fair/cache.npz` 的前 24 个 $\gamma_0$；$K=8$、$M=4$、$p_0=0.04$ W、$c_{\min}=10^7$ bps、$B=10$ MHz），求解器为 20 点 $p_c$ 网格 × 7 点 $\rho$（均匀起点 + 一趟逐用户坐标搜索 + 闭式 $\mathbf a$），创新模块只改 $A(\rho)$ 加权或加事件路由约束；数据为 `code/results/sem_rsma_fusion/fusion_results.json` 与 `code/results/sem_event_rsma/event_rsma_results.json`。**口径警示**：该协议与表 5-1 主表（24 点 $p_c$、逐点两趟坐标搜索）及事件脚本的搜索路径均不同——融合脚本对每个 $p_c$ 逐点贪婪细化、高 SNR 状态会停驻 $\xi\approx0.95$ 的局部最优（基线 404.4 Mbps），事件脚本先全扫描后单趟细化（基线 443.9 Mbps），主表 RSMA+ 为 485.4 Mbps；三者是同参数问题的三种搜索协议，不可横比。本节所有比较均在同一脚本、同一求解器内进行，只隔离 $A(\rho)$ 或事件约束这一个变量。

**表 5-8 精度感知 RSMA（创新 1）：$A(\rho)$ 曲线来源对语义速率与 $\rho$ 剖面的影响（24 状态均值）**

| 模式 | $A(\rho)$ 曲线 | $\sum_k c_k$（Mbps） | 基线比值 | $\rho$ 剖面 |
|---|---|---:|---:|---|
| 假想（Zhang 型 [16]） | $A(0.25)=0.775$、$A(1.0)=0.95$ | 317.1 | 78.4% | 内点混合（0.25/0.4 两档、均值 0.306、贴下界 62.5%） |
| 实测（本文 DeepSC） | $A(0.25)=0.463$、$A(1.0)=0.504$ | 198.1 | 49.0% | 内点混合（均值 0.326、贴下界 56.8%） |
| 基线（Zhao [2]，$A\equiv1$） | 压缩免费 | 404.4 | 100% | 0.25 为主的混合（同协议复算：均值 0.309、贴下界 66.7%） |

**精度感知结果的解读。** 其一，$\sum_k c_k$ 的差异主要来自 $A$ 的绝对折扣：基线 404.4 Mbps 是"$A\equiv1$、压缩免费"的乐观抽象——它假设 4 倍压缩不损失任何任务精度；假想曲线（$A$ 高、惩罚大）折扣到 78.4%，实测曲线（$A\approx0.46$–0.50）折扣到 49.0%。若以实测 $A(\rho)$ 为诚实口径，Zhao 型语义速率对可达任务吞吐高估约一倍——这是把 [16] 的精度耦合引入 RSMA 之后才可见的量化。其二，$\rho$ 剖面向内点移动但幅度有限：24 状态聚合的贴下界比例由基线的 66.7% 降至实测加权的 56.8%（假想 62.5%）、$\rho$ 均值由 0.309 升至 0.326，每状态唯一值 2.0–2.4；代表性状态（状态 0）的解为 $[0.25,0.4,0.25,0.4,0.25,0.25,0.25,0.4]$——被放松到 0.4 的三个用户均属 $\gamma_0$ 最弱档（34–41 dB），最强用户（45.7/55.5 dB）维持 0.25 高压缩，即"强用户压缩、弱用户放松"。移动幅度有限的原因是实测曲线的指数 $\alpha_2=0.0605$ 很小（压缩的精度惩罚温和），$1/\rho$ 的速率增益仍主导；但这是**首次由实测任务精度约束出的内点 $\rho$ 解**，方向与 [16] 的精度约束一致。

**事件路由（创新 2）：约束不绑定。** 需求侧 $D_{\rm common}=0.6$ Mbps、$D_k\in[0,0.18]$ Mbps（9 事件模型、$\bar\rho=0.5$、5 ms 时隙）；可用侧解处 $r_0^{c}\approx69.5$–79.4 Mbps、$r_k^{p}\approx5.4$–5.5 Mbps/户——需求低 1–2 个数量级。结果：24/24 状态可行，事件路由与基线**逐位相同**（$\sum_k c_k=443.92$ Mbps、$p_c$ 均值 0.98875、$\rho$ 剖面相同，三种不可行原因计数均为 0）；把带宽从 10 MHz 降到 5 MHz 复查，事件约束仍全程松弛，更低带宽下首先触绑的是 $c_{\min}$ QoS 本身（PSCom 整族不可行）而非事件约束。**诚实结论：文本级 V2X 的 RSMA 流分配瓶颈不在事件路由**，而在私有流 SINR 封顶与计算功率；路由约束要到感知级负载（数十 Mbps 的 BEV 特征）才可能绑定。

**意义与局限。** 精度感知是本文的核心创新：首次把实测 $A(\rho)$ 耦合进 RSMA 功率分配（Zhang [16] 有 $A$ 无 RSMA、Zhao [2] 有 RSMA 无 $A$），既给出由任务精度约束的内点 $\rho$ 解，也给出语义速率的诚实口径（基线高估约一倍）。事件路由是概念性贡献：把"事件→受影响车辆"形式化为 $R(m,u)$ 矩阵与式 (3-6)(3-7) 约束（Hasan [17] 列为公开挑战），其在文本级不绑定的负结果本身指出 RSMA 流切分的真实瓶颈所在。两者互补：创新 1 约束"压缩多少"（$\rho$ 剖面）、创新 2 约束"发给谁"（公共/私有切分），合起来构成语义感知 RSMA 的两个信息维度（HOW MUCH × WHERE TO）。局限需如实陈述：（i）实测 $A(\rho)$ 绝对值偏低（SNR 平均后 0.46–0.50，DeepSC 原文同指标约 0.85 量级），受 CPU 训练预算（2 层 64 维 Transformer、5,696 句、60 epochs）限制——本文使用曲线的相对形状（单调下降、低 SNR 放大），不声称复现 DeepSC 绝对精度；（ii）事件相关度矩阵为人工车道模型，未经真实 V2X 数据集标定，$\theta$、$\bar\rho$ 与事件大小为本文设定；（iii）两个创新均在标量 MRT 口径内验证，未与 W 优化/SCA 公平口径（5.8 节）联合，且事件约束不绑定意味着它未改变 5.10 节 $p_c\to0.995$ 退化的结论；（iv）本节求解协议与主表不同，表 5-8 数字不与表 5-1 横比。

# 第 6 章 结论与局限

## 6.1 结论

1. **Zhao 原设置（$K=4$、$M=8$、30 dBm、10 MHz、$128.1+37.6\log_{10}d_{\rm km}$、4 dB 阴影）下，修复后标量 MRT 五线排序复现，但幅度与公平口径不一致（V6 PARTIAL）。** 480 步（4 seed × 4 episode）env rollout：PSCom-RSMA+ **50.7509±1.0889** > PSCom-RSMA(0.2) 35.3582±0.2824 > PSCom-NOMA **30.8200±1.2097** > PSCom-SDMA **29.4474±0.1410** > Non-semantic-RSMA 9.8480±0.0941（×10^7 bps）；`c_min_ok` 全 1.000，$p_{\rm comp}$ 占比 6.20/6.20/3.50/6.20/0%，规划→执行保留率 99.90/99.90/99.54/99.90/100%。NOMA 仅高 SDMA **+4.66%**（4/4 seed 同向，$p=0.090$，边缘不显著）；RSMA+ 高 NOMA **+64.67%**、高 SDMA +72.34%——排序与原文“RSMA 最高、NOMA 次之、SDMA 紧随、非语义最低”一致，但 RSMA+ 对 NOMA 不是“略低/slight lag”。修复收益来自编码（规划值几乎逐位不变，保留率由旧 $\pm3$ clip 的 71.0/87.5/87.55/80.8/100% 升到 99.9/99.9/99.9/99.54/100%），旧“SDMA > NOMA”是编码伪象。该排序只属标量 MRT：同 $h$、各方案自己的 $\rho$、同 $P_{\rm tx}$ 的 W-opt（4×300）给出 RSMA+ **1286.62±22.86** ≈ SDMA **1279.70±26.13**（+0.54%，254/480 步 RSMA+ 更高，中位比 1.0000；8×600 预算核对 RSMA+/SDMA 仅 +0.32%/+1.37%，预算内应报“打平”）>> NOMA **295.94±10.42** Mbps（NOMA 仅为 SDMA 的 23.1%，即 SDMA 约为 NOMA 的 4.32 倍；RSMA+ 为 NOMA 的 4.348 倍）；W-opt 下 RSMA+ 公共功率占比均值仅 0.71%（median 0），NOMA 的 W-opt 295.94 低于自身标量 309.58（0.956×）；真-h MRT-realized 下 RSMA+ 364.37±7.96 > RSMA(0.2) 322.58±4.24 ≈ SDMA 320.61±4.29 > NOMA 224.26±9.76 Mbps（NOMA −30.1% vs SDMA，RSMA+ +13.6% vs SDMA）。V1–V8：**V1、V2、V3、V7 PASS；V4、V5、V6 PARTIAL；V8（Fig.10）PARTIAL（简化扫描）**；四类扫描中 20/20 个 PSCom 可行点 RSMA+ 最高，Fig.6/7/9 趋势 PASS，Fig.8 仅部分（B=20/40 时 SDMA>NOMA），$P_{\max}=10$ dBm 时 NonSem>SDMA>RSMA+（PSCom 不可行，本文 $p_0$ 设定）。因此**不能写“完全复现”**：准确说法是“在原文 §IV 设置的标量 MRT 口径下五线排序与原文一致；但 RSMA+ 高 NOMA +64.7% 非 slight，且把波束 W 优化/SCA 纳入的公平口径下 RSMA+ 与 SDMA 打平（1286.62 vs 1279.70）、NOMA 远低（295.94）”；V6 只算 PARTIAL。

2. **V2X highway LOS 重校准默认点（自设 $K=8$、$M=4$、$p_0=0.04$ W、$c_{\min}=1\times10^7$ bps）下，标量 MRT 等功率口径的六线主表为 PSCom-NOMA-B 532.3±32.8 > PSCom-RSMA+（ref）485.4±8.6 > PSCom-RSMA（Alg.1，主线）482.5±8.8 > PSCom-SDMA 202.0±0.8 > Non-semantic-RSMA 148.4±2.1 > Even 74.4（QoS 不可行，`c_min_ok`=0.000）Mbps。NOMA-B 比主线 RSMA 高 10.3%（比值 1.103；4/4 seed 同向，配对 $p=0.094$）；RSMA 为 SDMA 的 2.39 倍、Non-semantic 的 3.25 倍。** NOMA 略高于 RSMA 的方向与 Zhao 原文 Fig.7（MISO+SCA，0.916）相反、与标量退化 BC 下 SC–SIC 容量可达的信息论性质一致（`docs/学习/10-RSMA对比NOMA惯例-文献精读.md`），不应解读为 NOMA 优于 RSMA 的普遍结论。重校准使 Zhao 叙事的三个机制在主表上全部激活：$\rho$ 逐用户动态（每步 3–6 个唯一值、均值 3.9；旧定标全 0.25）、35% 用户 QoS 贴边（最弱用户恰由公共流补足 $c_{\min}$；旧定标全程松弛）、计算功率占比 76.7%（落在 Zhao Fig.10 的 10–90% 扫描范围；旧定标 12.4%）。主线 Alg.1 与坐标搜索上界参照 RSMA+ 仅差 0.6%；NOMA-B 的 $q$ 功率序全部 480 步选 1.5，等功率 $q=1$ 在 QoS 下无解（0/480），与文献可解码性约束一致。NOMA-B 的 +10.3% 只在标量口径成立：5.8 节（定标前批次）W 优化公平对照下排序翻转为 RSMA+ 1724.58 > SDMA 1430.24 >> NOMA 469.74 Mbps（SDMA 反超 NOMA 3.04 倍）；相对 NonSem 的 3.25 倍主要来自语义压缩与自适应 $p_c$。

3. **参数扫描给出适用边界；编码修复后各线单调、排序稳定。** $p_0$ 由 0.001 增至 0.05 W 时 RSMA+ 下降 21.7%（$6.126\to4.797\times10^8$）、NOMA 下降 9.6%（$4.920\to4.445$）、SDMA 下降 28.7%（$2.084\to1.486$）、NonSem 恒定 $0.709\times10^8$；RSMA+ 对 NOMA 的领先由 +24.52% 收窄至 +7.91%。$P_{\max}$ 由 0.25 增至 4 W 时 RSMA+ 与 NOMA 均单调上升：RSMA+ 增 33.6%（$4.958\to6.624\times10^8$）、NOMA 增 45.7%（$3.922\to5.715\times10^8$）；RSMA+ 在 0.25/0.5 W 领先 NOMA +26.40%/+26.65%，至 4 W 收窄为 +15.91%。$B$ 由 5 增至 40 MHz 时 RSMA+ 增至 6.60 倍（亚线性）、NOMA 6.23 倍、SDMA 7.99 倍、NonSem 7.99 倍；噪声增大 4 倍时 RSMA+ 由 $6.392$ 单调降至 $5.275\times10^8$（−17.5%）、NOMA 由 $5.247$ 降至 $4.049\times10^8$（−22.8%），RSMA+ 的 $p_c$ 选择随噪声平滑下移（0.999→0.998/0.999→0.995/0.998/0.999→0.990/0.995/0.998）。四组扫描 19/19 个点严格满足 RSMA+ > NOMA > PSCom-RSMA(0.2) > SDMA > NonSem，`c_min_ok` 全 1.000、`fallback`=0。

4. **DDPG 两套动作范围的学习结果与差距归因（定标前批次；重校准重训结果见段末）。** os2（`out_scale=2`，$p_c\le0.881$、$\rho\in[0.34,0.91]$）4 个训练 seed、24k 步后 $\sum_k c_k=2.5098\times10^8\pm9.96\times10^6$ bps（ckpt std）、`c_min_ok`=1.000、reward $=+2.373\pm0.134$；为 PSCom-RSMA+ 的 41.3%、NOMA 的 51.8%，仅略高于 PSCom-RSMA(0.2)（+1.1%）。放宽到 os5（`out_scale=5`，$p_c\le0.9933$、$\rho\in[0.255,0.995]$）后 DDPG 升至 $4.1680\times10^8\pm42.95\times10^6$ bps（ckpt std），为 RSMA+ 的 68.7%、NOMA 的 86.0%，比 os2 高 66.0%。差距诊断：os2 的 $3.560\times10^8$ bps 差距中，$p_c$ 上界（$p_c\le0.88$ 最优 $4.0418\times10^8$）占 57.0%，给定 $p_c$ 的 $\rho/\mathbf a$ 学习占 43.0%；os5 的剩余 $1.902\times10^8$ bps 主要来自 17 维动作的 $\rho/\mathbf a$ 学习（DDPG+闭式a(os5) $4.7494\times10^8$、DDPG-A(os5) $5.4948\times10^8$）。重校准定标点重训（os5、$p_0=0.04$ W、$c_{\min}=1\times10^7$ bps，4 seed × 24k 步，训练曲线末段 4-seed 均值 $4.245\times10^8$ bps）后，同定标训后评测为 **425.2±9.4 Mbps**（ckpt std，CV 2.2%）= 主线 RSMA(Alg.1) 的 **88.1%**——差距从 31.3% 收窄到 11.9% 但未消失，剩余约三分之二来自 $\rho$ 剖面学习（解析 $\rho$ 再补 +9.2%）、约五分之一来自 $p_c$ 上界（mean $p_c$=0.993 贴 0.9933 上界、最优档 0.995/0.998/0.999 全被挡——最优 $p_c\approx0.995$ 本身是标量私有流 $M/(K-1)$ 封顶的结构性产物，见 5.6 节）；训后快评 `eval_quick.csv` 因评测环境未继承定标覆盖而测于旧定标口径（472.1 Mbps，不能与重校准表横比），不用于结论（5.6 节口径警示）。

5. **小创新——学习—解析混合策略（DDPG-A）：定标点 os5 下达 PSCom-RSMA+ 的 90.5%、超 NOMA；重校准后达 RSMA(Alg.1) 的 98.4%（同协议 +11.7%）。** 保留 DDPG 对公共功率占比 $\xi$ 的学习输出，而把压缩比 $\rho$（坐标搜索）与公共速率分配 $\mathbf a$（闭式）交给解析层；沿用 os5 的 4 个 ckpt、无需额外重训，$\sum_k c_k$ 由 $4.1680\times10^8$ 提到 $5.4948\times10^8$ bps（+31.8%），达 PSCom-RSMA+ 的 90.5%、NOMA 的 113.3%（超过 NOMA 13.3%），比 DDPG(os2) 高 119.0%。中间变体 DDPG+闭式a(os5) 为 $4.7494\times10^8$（较 DDPG(os5) +13.9%）；os2 的 DDPG-A 为 $3.9898\times10^8$（RSMA+ 的 65.7%、比 DDPG(os2) +59.0%，达 $p_c\le0.88$ 最优的 98.7%）。DDPG-A(os5) 剩余 $5.75\times10^7$ bps（9.5%）来自 actor 的 $p_c$（均值 0.988）与最优 0.998–0.999 的差别；该策略为“学习配置 + 解析求解”的轻量混合，仍需每拍一次坐标搜索。重校准后同协议复跑（表 5-2）：DDPG-A 为 **474.8 Mbps = 主线 RSMA(Alg.1) 的 98.4%**、比同协议 DDPG 高 **+11.7%**（闭式 $\mathbf a$ 仅 +2.3%、解析 $\rho$ +9.2%，`c_min_ok`=1.000）——重校准后纯 DDPG 已接近解析参照，混合增益从定标前的 +31.8% 缩到 +11.7%，其价值相应降低（定标点越退化、约束越松弛，纯学习差距越大、hybrid 增益越大）。

6. **W 优化 / SCA 公平对照与低 SNR 泛化。** 在 V2X-LOS 同一 480 步、同 $h$/同 $\rho$/同 $P_{\rm tx}$ 下，W-opt（4 起点×300 步 Adam，完整 CSI）给出 RSMA+ 1724.58 > SDMA 1430.24 > NOMA 469.74 Mbps；SCA（式 (43)+Algorithm 2，cvxpy/Clarabel，30 轮）给出 RSMA-SCA 1750.21±170.46 > SDMA-SCA 1526.53±115.01 >> NOMA 421.04±30.30（NOMA-SCA 首解 480 步全部失败，该行是 best-MRT 退化值，不是有效 SCA）。RSMA+ 对 SDMA 的领先从标量主表的 +191.3% 收窄到 W-opt 的 +20.6%（SCA 为 +14.65%，465/480 步更高），对 NOMA 从 +25.21% 变为 +267.1%（SDMA 反超 NOMA 3.04 倍）。SCA 与 W-opt 同量级：RSMA-SCA 比 W-opt 均值 +1.49%、配对中位 −0.41%、230/480 步更高；SDMA-SCA 比 W-opt +6.73%；但高 SNR 下 RSMA-SCA 30 轮仅 13.8% 达 $10^{-4}$ 收敛（415/480 步达上限）、初值敏感（$p_c=0.2$ 初值第 6 轮起失败，改 $p_c=0.5$ 后 480/480 可行），是首次实测/下界；SDMA-SCA 480/480 可行、91.7% 收敛。W-opt 是完整 CSI oracle、4×300 偏保守（32 步 8×600 抽查：RSMA+ +4.7%、SDMA +8.0%、NOMA +0.1%），且解偏强用户（RSMA+ 平均 $\min_k c_k=0.205$ Mbps≈$c_{\min}$）。低 SNR（旧 UMa-NLOS，$\gamma_0$ 均值 17.66 dB，480 步）下，RSMA-SCA 372.28±125.66 ≈ W-opt 373.52±126.19（−0.29%，中位 −0.02，222/480 步 SCA 更好）> SDMA-SCA 320.53±145.16（RSMA 均值 +16.1%、中位 +2.69%、452/480 步）> NOMA-SCA 10.21±7.31；W-opt 8×600（12 步子集）仅比 4×300 高 0.11%，SCA 从 W-opt8 热启动只 +0.01%。噪声 ×10–300 的 MRT 标量探针（2 seed×2 ep=120 步/点，repair 开）下 RSMA+ 仍最高（4.610→2.579e8；300× 时比 SDMA +36.2%、比 NOMA +78.5%），NOMA 在 300× 掉到 SDMA 之下（1.445<1.894<2.157，e8 bps），RSMA+/SDMA 倍数 2.22→1.93→1.62→1.36 随噪声收窄（与 Zhao 原文方向一致）。因此该自设 V2X 场景中“RSMA 最高”跨 SNR/口径稳健，但优势幅度与 NOMA/SDMA 次序是条件性的；“RSMA 优势只在高 SNR”不成立。表 5-3 的 SCA 为外生 $\rho$ 的公平对照基线；完整 Algorithm 3 的结果见下条。

7. **Algorithm 1 与 Algorithm 3 已按原文实现（V2、V3 PASS），但 Algorithm 1 未带来增益，且 Algorithm 3 对初值 $\rho_0$ 敏感。** Algorithm 1 按 (18) 穷举 0–1 定段（$K=4$ 时 81 组合、$K=8$ 时 6561 组合）→ (23) 初始化 → (21)(22) 排序 → (24)(26) 逐用户更新，自检 6/6 通过；Algorithm 3 以 MRT-realized 为 $\mathbf W^{(0)}$、闭式 $\mathbf a$ 与 `solve_coord` 的 $\rho$ 为初值，交替 Alg 1 与 Alg 2（式 (43) SCA，热启动）$E=4$ 轮、外层容差 $10^{-4}$。Zhao 原设置（$K=4$、$M=8$，16 个独立 episode×30 步=480 步）：MRT-realized 310.80±50.84、只 SCA-30 1286.79±231.97、SCA-120 同 1286.79（16/16 在均值 15.06 轮内收敛）、Alg3(E=4) 1287.07±232.05 Mbps；Alg3−SCA 仅 +0.02%（+0.275 Mbps，14/16 更好、2 相等、0 更差），`rho_changed=0/16`（$\rho$ 恒 0.25）、$D_k$ 恒 [3,3,3,3]，增益只是 SCA 逐轮重新线性化/热启动的数值差异，不是 Algorithm 1 带来的。V2X-LOS（480 个不同 $h$，$K=8$、$M=4$）：Alg3 1782.83±140.39 vs SCA-30 1750.21±170.46（+3.22%，455/480 更好，中位 +1.19%），但 `rho_changed=0/480`，增益来自 SCA 续跑（总轮数 90.2 vs 28.6）与热启动，不是 Algorithm 1；与单次 SCA-120 子集（1732.94；Alg3 1744.89）比，中位 −0.46、14/24 更差。初值敏感：$\rho_0=0.4$ 时 ep0/ep3 的 Alg3 仅 950.98/1055.43 Mbps（(18) 只能选混合段），$\rho_0=1.0$ 时 311.64/304.05 Mbps（(18a) 中点无可行段→回退，$\rho$ 保持 1）。因此 V3 判 PASS（实现），但不能说 Alg 3 或 Alg 1 带来增益，也不能宣称 Algorithm 3 对初值鲁棒。

8. **参数自设与覆盖边界。** 原文 [23] 的 $p_0$、$D$、$A_d$、$B_d$、$C_d$、$\rho_{\min}$、$c_{\min}$ 数值未得（已核 [23] 原文 Table I：只给 $B=10$ MHz、30 dBm、路损 $10^{-9}$、$M=100$ triples、$T=1$ ms、$f=1$ GHz，其计算负载按省略关系数 $E$ 分段而非 $f(\rho)$ 分段），本文取 $p_0=0.005$ W、$c_{\min}=2\times10^5$ bps、$\rho_{\min}=0.25$、$C=(1,0.70,0.40,0.25)$、$A=(-1,-3,-6)$（原设置复跑与定标前批次；V2X 主场景重校准后取 $p_0=0.04$ W、$c_{\min}=1\times10^7$ bps，4.1 节）；故上述“原设置复现”是原文 §IV 的 $K/M$/路损/阴影/带宽/功率对齐、语义参数由本文设定下的复现，不能当作原文 Fig.6–10 的数值复现。V4 已补齐 PASS（第十九批：原设置 SDMA/NOMA/NonSem 的 SCA 与 W-opt、RSMA(0.2) W-opt 均已做；多起点 RSMA-SCA 1293.90 ≈ SDMA-SCA 1294.25 >> NOMA-SCA 295.93；caveat：$\rho$ 外生、NOMA-SCA 为良态 max-min 等价实现）；V5 的 Fig.10 已补做简化扫描（V8 PARTIAL）；V6 仅 PARTIAL（标量 MRT 默认点 PASS，W-opt/真-h 与 B=20/40 不成立）；主场景结论限定于 highway LOS、MRT 等功率、单 $K=8$、单速度 50 km/h 与本文参数，是条件性结论。

9. **反思：RSMA 的“优势”只在退化边界出现，不构成实质优势。** **关键反思（2026-12-19 下午，把三套口径的最优解放一起看）**：标量 MRT 口径下 RSMA+ 的最优 $p_c/P_{\rm tx}$ 为 0.85–0.999（Zhao 原设置均值 0.94；V2X-LOS 0.998–0.999）——公共流占 85–99.9% 功率，本质是“NOMA + 少量私有流”的退化边界解；公平 W 优化/SCA 口径下 RSMA 的 $p_c$ 占比仅 0.7–1.7%，几乎全私有流，RSMA 与 SDMA 打平（差 <1%）。**因此本文没有测到 RSMA 相对 SDMA/NOMA 的实质优势**：“RSMA 最高”只能读作“RSMA 至少不差”；标量 MRT 的 +191.3%/+25.2% 是 $p_c\to1$ 退化解、SDMA 被 MRT 等功率削弱与公共流标量假设三者叠加的产物。理论上，完美 CSI + 求和速率最大化下 SDMA 已达最优，RSMA 的优势需不完美 CSI 或公平性约束才出现（本文未做）。 （详见 `docs/思考-RSMA优势为何只在退化边界出现.md`。）

综上，本文的主线结论有三层。第一，在 Zhao 原文 §IV 设置下，修复后的标量 MRT 五线排序与原文一致（RSMA+ > NOMA > SDMA > NonSem），NOMA 仅高 SDMA 4.66%，但 RSMA+ 高 NOMA 64.67% 并非“略低”，且 W-opt 公平对照下 RSMA+ 与 SDMA 打平（1286.62 vs 1279.70 Mbps）、NOMA 远低（295.94），真-h 下 NOMA 掉到 SDMA 之下，故只能算“标量 MRT 默认点排序复现”，不能算完全复现。第二，在本文自设的 V2X highway LOS 主场景（$K=8$、$M=4$，重校准 $p_0=0.04$ W、$c_{\min}=1\times10^7$ bps）下，六线主表排序为 NOMA-B > RSMA+ > RSMA（Alg.1）> SDMA > NonSem > Even（不可行）：NOMA-B 比 RSMA 高 10.3%（标量退化 BC 下 SC–SIC 容量可达的结构性结果，方向与原文 MISO+SCA 的 0.916 相反）、RSMA 为 SDMA 的 2.39 倍、NonSem 的 3.25 倍，$\rho$ 动态、QoS 贴边与计算占比三个机制全部激活；定标前批次的 W 优化公平口径下 RSMA 对 SDMA 为 +20.6%、对 NOMA 为 +267.1%（SCA 下对 SDMA 为 +14.65%）——排序与幅度既随波束口径变、也随 $(p_0,c_{\min})$ 定标变，是条件性的。第三，Algorithm 1–3 已按原文实现（V2、V3 PASS），但在 Zhao 原设置与 V2X-LOS 下 Algorithm 1 都未改变 $\rho$、未带来实质增益；Alg3 相对只 SCA 的 +0.02%（$K=4$）与 +3.22%（V2X）分别来自数值路径与 SCA 续跑/热启动，且 Alg3 对 $\rho_0$ 敏感。DDPG 能学到高于多数启发式基线的策略，但与强解析参照的差距是定标相关的：定标点口径下放宽动作范围后达 RSMA+ 的 68.7%（剩余 31.3% 主要来自 $\rho/\mathbf a$ 学习），混合策略 DDPG-A(os5) 可把差距收窄到 9.5% 并超过 NOMA；重校准口径下重训后 DDPG 达主线 RSMA 的 88.1%（差距 11.9%）、DDPG-A 达 98.4%（同协议 +11.7%，剩余主要来自 $p_c$ 上界与 $\rho$ 剖面）——定标使学习任务更有结构时，纯学习差距与混合增益同时收窄。后续应取得 [23] 参数、补做原设置 SCA 基线、NonSem 的 W-opt 与公平统计，并补做 Fig.10 的 SCA/W 优化口径，改进 Algorithm 3 的 (18) 中点近似与初值策略，改进 DDPG 动作参数化与 $\rho/\mathbf a$ 学习，并在真实 V2X 小尺度信道与更多 $K$/速度下验证。

## 6.2 局限

- **原设置复现只到部分（V6 PARTIAL），[23] 参数未得、Fig.10 已补做简化扫描（V8 PARTIAL）、Algorithm 3 初值敏感。** 原文 §IV 的 $K=4$、$M=8$、30 dBm、10 MHz、路损与 4 dB 阴影已对齐（V1 PASS），但 $p_0=0.005$ W、$c_{\min}=2\times10^5$ bps、$\rho_{\min}=0.25$、$C/A/B$ 是本文设定；原文只写 “same parameters as in [23]”，[23] 的数值未得，故 V1 PASS 只表示设置对齐，不能当作原文 Fig.6–10 的数值复现。V4 已补齐 PASS（原设置 SDMA-SCA 多起点 1294.25、NOMA-SCA 295.93、NonSem-SCA 327.07、NonSem W-opt 324.64、RSMA(0.2) W-opt 1285.03；$\rho$ 外生、NOMA-SCA 为良态 max-min 等价实现）；Algorithm 3 只做 RSMA 内部，未与 NOMA/SDMA 联合重优化。V5 的 Fig.6/7/9 趋势 PASS、Fig.8 只在 B=5/10 MHz 全序成立、Fig.10 已补做简化扫描（V8 PARTIAL）；$P_{\max}=10$ dBm 时 PSCom 因本文 $p_0$ 不可行。V6 只 PARTIAL：标量 MRT 默认点 PASS，W-opt 下 RSMA+ 1286.62≈SDMA 1279.70（+0.54%，预算内打平）>>NOMA 295.94，真-h 下 NOMA 224.26 低于 SDMA 320.61（−30.1%），B=20/40 时 SDMA>NOMA。Algorithm 3 的 (18) 中点近似有两处修补（V2X 的 1299/1779 次 Alg 1 调用触发 (18b) 弱用户松弛；$\rho_0=1.0$ 触发 (18a) 回退），且对初值 $\rho_0$ 敏感：ep0/ep3 从 0.4 出发仅 950.98/1055.43 Mbps、从 1.0 出发 311.64/304.05 Mbps。Algorithm 1 未改变 $\rho$（`rho_changed=0/16`、0/480），Alg3 与只 SCA 实质相同；V2X 的 +3.22% 来自 SCA 续跑与热启动，不是 Alg 1。Zhao 原设置的 480 步只有 16 个独立 episode（静态 block fading），配对统计 $n=16$，功效低。

- **求解器与波束模型（已补 SCA、W 优化与 Algorithm 1–3，但边界明确）。** 主线 PSCom-RSMA+ 是 24 点 $p_c$ 网格 × 7 点 $\rho$ 坐标搜索 × 闭式 $\mathbf a$ 的数值参照，不是全局最优，也不是 Algorithm 3 的复现。表 5-3 的 SCA 列是“式 (43)+Algorithm 2 + 外生 $\rho$”的公平对照基线；完整 Algorithm 1 与 Algorithm 3 已在 5.9 节按原文实现（V2、V3 PASS），但 Algorithm 1 未改变 $\rho$、Alg3 与只 SCA 实质相同、且初值敏感。SCA 为单起点 30 轮局部方法，只保证凸代理目标非降；V2X-LOS 高 SNR 下 RSMA-SCA 的 $p_c=0.2$ MRT 初值使 (43) 第 6 轮起失败，改 $p_c=0.5$ 初值后才 480/480 可行，仅 13.8% 达 $10^{-4}$ 收敛（415/480 步达上限）、$p_c$ 占比均值 0.208（W-opt 为 0.0175），结果应读作首次实测/下界，不是收敛值；NOMA-SCA 首解 480 步全部失败，421.04 是 best-MRT 退化值，不是有效 SCA；SDMA-SCA 480/480 可行、91.7% 收敛。W-opt 是完整 CSI oracle（72 个实自由度）、4×300 偏保守（32 步 8×600 抽查：RSMA+ +4.7%、SDMA +8.0%、NOMA +0.1%），目标为 $\sum_k c_k$、解偏向强用户（RSMA+ 平均 $\min_k c_k=0.205$ Mbps≈$c_{\min}$），不是逐用户公平；V2X-LOS 下 RSMA+ 与 RSMA(0.2) 的 $\rho$ 全为 0.25，W-opt 实为同一问题（差 0.66% 来自 Adam 局部最优噪声）；原设置下 W-opt 的 RSMA(0.2) 与 NonSem 未做。完整 $h_k=\sqrt{\gamma_{0,k}}u_k/\|u_k\|$ 是逐时隙 i.i.d. 瑞利方向，非真实 V2X 小尺度信道；标量 MRT 在高 SNR 下高估真-h（RSMA+ 607.59 vs 493.07、+23.2%；NOMA 487.75 vs 410.33、+18.9%；RSMA(0.2) 248.55 vs 228.35、+8.9%；SDMA 208.60 vs 223.46、−6.6%），$1/M$ 只是干扰期望；标量 MRT 的“等增益公共流”假设在真-h 下把 NOMA 高估 27.2%（308.20→224.26）。

- **口径条件性与离散化、编码口径。** +191.3%（RSMA+ 对 SDMA）与 +25.21%（对 NOMA）是本文 V2X 主场景固定 MRT 等功率、私有流等功率、$1/M$ 期望干扰的标量口径；W-opt 下分别变为 +20.6% 与 +267.1%（SDMA 反超 NOMA 3.04 倍），SCA 下 RSMA-SCA 对 SDMA-SCA 为 +14.65%，低 SNR UMa-NLOS SCA 下为 +16.1%。“RSMA 最高”在本文 V2X 主场景内跨口径/跨 SNR 稳健，但优势幅度与 NOMA/SDMA 次序不稳健：主表 MRT 口径为 RSMA+ > NOMA > PSCom-RSMA(0.2) > SDMA，W-opt/SCA 口径为 RSMA+ > SDMA >> NOMA，均不是原文“NOMA 略低、SDMA 紧随”；原文设置的标量 MRT 默认点虽有完整序（V6 的 PASS 部分），但 RSMA+ 高 NOMA 64.67% 非“略低”，W-opt/真-h 下 NOMA 均落到 SDMA 之下（−76.9%/−30.1%）。低 SNR 的 300× 噪声下 NOMA 掉到 SDMA 与 RSMA(0.2) 之下（1.445 < 1.894 < 2.157，e8 bps）；“RSMA 优势只在高 SNR”不成立。主表 $p_c\to1^-$ 的私有流极限机理只在标量口径成立，W 优化后 $p_c$ 占比均值 0.0175、解以私有波束为主。离散化方面，动作 logit 截断由 $\pm3$ 放宽到 $\pm8$，$\rho$ 可执行 $[0.2503,0.9997]$、$p_c/P_{\rm tx}$ 内部点可表示 $[0.000335,0.999665]$；$p_c$ 端点需 pin，$\mathbf a$ 的零分量仍有约 0.03%–0.12% 的 softmax 残余，repair 投影也会改变执行值。修复后 PSCom-RSMA(0.2)/SDMA/NOMA 的执行值与未编码求解值之差降至 0.10%/0.10%/0.61%，噪声扫描的旧非单调已消除、现为单调下降；但 24 点 $p_c$ 网格与 7 点 $\rho$ 网格仍是离散集，0.999 之后未再加密，$\mathbf a$ 的残余份额也仍存在。

- **DDPG 的动作参数化与训练预算。** 原始 `out_scale=2` 使 $p_c\le0.881$、$\rho\in[0.34,0.91]$，放宽的 `out_scale=5` 使 $p_c\le0.9933$、$\rho\in[0.255,0.995]$（仍到不了 0.995–0.999 与 1.00）；两套各 4 seed、24k 步。os2 的差距中 $p_c$ 上界占 57.0%、给定 $p_c$ 的 $\rho/\mathbf a$ 学习占 43.0%；os5 的剩余 $1.902\times10^8$ bps 主要来自 17 维动作的 $\rho/\mathbf a$ 学习，DDPG-A(os5) 的剩余 $5.75\times10^7$ bps（9.5%）来自 actor 的 $p_c$（均值 0.988）与最优 0.998–0.999 的差别。未做 1 维 actor 重训与 $p_c$ 局域搜索，也未做 DDPG 与解析线的同 seed 配对显著性检验，不能据此断言 DDPG 的能力上限。重校准重训（os5、$p_0=0.04$、$c_{\min}=10^7$）把差距收窄到 11.9%（425.2 Mbps、CV 2.2%），剩余差距转为 $\rho$ 剖面学习为主（约三分之二）、$p_c$ 上界次之（约五分之一）；但训后快评 `evaluate()` 未继承 `--p0/--cmin` 覆盖，其输出（472.1 Mbps）属旧定标口径、不能与重校准表横比（5.6 节口径警示），重校准训后评测以混合批同协议复算为准。

- **场景、参数与基线覆盖。** 主结果仅覆盖单 $K=8$、单速度 50 km/h、4 个评测 seed × 4 episode；$p_0$、$P_{\max}$、$B$、噪声各只做 4–6 点单因素扫描，主场景未做 $c_{\min}$、$\rho_{\min}$、$C,A$、$M$、$K$、速度的敏感性（旧 UMa-NLOS 场景做过 $c_{\min}$ 投影与敏感性、$K$ 与速度扫描，见附录 E）；参数多为本文设定，Even 是弱参考线，默认点 $c_{\min}$ 全程松弛；语义速率沿用 Zhao 的速率层模型，未测真实 DeepSC 保真度。W-opt/SCA 只覆盖 V2X-LOS 默认点（$K=8$、$v=50$ km/h）的 480 步，未对四类扫描重做 W-opt/SCA；原设置只做了标量 MRT 扫描与默认点的 W-opt/真-h/SCA/Alg3，未做原设置 SCA 基线、NonSem W-opt；Fig.10 只做标量 MRT 简化扫描（未做 SCA/W 优化口径）；低 SNR 只有旧 UMa-NLOS 的一批 480 步与 2 seed×2 ep=120 步/点的噪声探针（未做完整 480 步扫描），探针只跑标量 MRT 线，未跑 W-opt/SCA；两批低 SNR 数据不可与 V2X-LOS 主表横比。旧 UMa-NLOS 在早期标量口径下曾观察 RSMA 与 SDMA 接近，但低 SNR 公平对照（SCA）给出 RSMA-SCA 372.28 > SDMA-SCA 320.53（+16.1%），噪声×10–300 探针下 RSMA+ 仍最高；故“UMa-NLOS 下 RSMA 优势消失”或“RSMA 只在高 SNR 有优势”均不成立，低 SNR 下只是领先幅度随口径/SNR 收窄。本文主表结论仍不外推到深 NLOS 或其他信道。


---

# 附录

> 本附录收集正文第 5、6 章引用的补充结果：压力场景、Zhao 原设置修复后复跑与 Algorithm 1–3、
> 波束数值优化、语义掩码负结果、早期敏感性/投影/β/K/速度实验。**附录数字均来自真实 CSV。**
>
> **口径说明：附录 B 已按 2026-12-19 修复后原设置复跑（第十六批）、Algorithm 1–3（第十七批）与 Fig.10（第十八批）的新结果全面重写，
> 是正文 4.3/5.9 的补充，不与正文 V2X 主表绝对数值横比；修复前旧口径在 B 中只留一句历史。附录 A、D、E 仍是
> 2026-12-19 凌晨“基础复核修复”之前的历史口径（动作 logit clip ±3、$p_c$ 网格 13 点、DDPG `out_scale=2`）；
> 附录 C 是基础复核前的独立子实验。修复后（clip ±8、24 点 $p_c$ 网格、DDPG `out_scale=5`）的主场景数字见正文与
> 《结果-Zhao-第十三批-基础复核总表》。附录 A/D/E 仅作历史记录与条件性对照。**
>
> 原说明：
> 其中早期 UMa-NLOS 场景的 $p_c$ 动作范围为当时使用的 $[0.02,0.60]$（后放宽为 $[0,1]$），
> 仅作历史/条件性对照，不与主表（V2X highway-LOS）绝对数值比较。**

## 附录 A  UMa-NLOS 压力场景：最弱用户瓶颈下的条件性负结果

**设置。** 3GPP TR 38.901 UMa-NLOS：$\alpha=3.9$、100 m 处 107.1 dB、阴影 6 dB；$d\in[75,600]$ m；$K=8$、$M=4$ MRT、$B=10$ MHz、$P_{\max}=1$ W、$v=50$ km/h；$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps、$\rho_{\min}=0.25$；$p_c/P_{\rm tx}\in[0.02,0.60]$（当时）。

**诊断量（480 步，4 seed × 4 episode）。** 逐用户 $\gamma_{0,k}$（dB）：min $-13.88$、p05 $-9.32$、中位 $4.67$、p95 $24.78$、max $32.30$，跨度 **46.2 dB**；逐拍最弱用户 $\gamma_0$ 中位 **$-7.09$ dB**，30.8% 的拍 $<-10$ dB，64.0% 的拍 $<-5$ dB。于是 $r_0^c=\min_k r_k^c$ 被最弱用户锁死：$p_c=0.05$ 时其中位仅 $0.118$ Mbps（$p_c=0.2$ 时 $0.470$ Mbps）。

**结果（repair 开，K=8，4 seed × 4 episode；当时的 $p_c$ 网格为 {0.05,…,0.5}）。** PSCom-RSMA+（旧网格）$8.7879\times10^7$、加 $p_c=0$ 边界候选的 RSMA+$^*$ $8.8621\times10^7$、PSCom-RSMA(0.2)（固定 $p_c=0.2$）$8.5223\times10^7$、PSCom-SDMA $8.8602\times10^7$、Random $4.220\times10^7$、Even（$\rho=0.9$）$2.694\times10^7$、Zhao-Ref $2.601\times10^7$ bps。RSMA+$^*$ 与 SDMA 几乎相等：448/480 拍最优 $p_c=0$，其余 32 拍最优 $p_c\in(0,0.2]$、平均增益仅 +20.1 kbps（0.016%）；`solve_coord(g0, rho_c=0)` 与 `solve_sdma` 在 480 步上逐位相同（max$|\Delta|=0$）——**$p_c=0$ 是弱用户瓶颈下的真最优**（$^*$RSMA+$^*$ 指在 RSMA+ 的 $p_c$ 网格上再加入 $p_c=0$ 边界候选的诊断线，$p_c=0$ 时用 pin 映射编码）。这不是代码错误：$1/M$（独立瑞利 MRT 期望，`zhao.py:91–100`）、$r_0^c=\min_k r_k^c$（式 (6) 定义）与闭式 $\mathbf a$（`zhao.py:149–159`）逐行核对均正确。

**V2X 内子设置扫描（4 seed × 4 episode，480 步；每行只改标出的因素，其余为压力场景默认）。**

| 子设置 | SDMA（e7） | RSMA+$^*$（e7） | 相对 SDMA | 最优 $p_c$ 众数 |
|---|---:|---:|---:|---:|
| 压力场景默认（NLOS 600 m/6 dB/K8/M4） | 8.8602 | 8.8621 | +0.02% | 0 |
| $d_{\max}=200$ m | 16.6303 | 22.5986 | +35.89% | 0.8 |
| $d_{\max}=300$ m | 14.4179 | 16.2680 | +12.83% | 0.7 |
| $d_{\max}=450$ m | 11.1474 | 11.3314 | +1.65% | 0 |
| 阴影 0/2/4 dB | 8.47–8.74 | 8.48–8.75 | +0.06–0.21% | 0 |
| $M=8$（同步 `n_antennas=8`） | 15.6031 | 15.6127 | +0.06% | 0 |
| $K=4$ | 9.2890 | 10.4558 | +12.56% | 0 |
| LOS $\alpha=2.0$ | 15.0189 | 17.6030 | +17.21% | 0.6 |
| LOS $\alpha=2.0$ + $d_{\max}=450$ + $M=8$ + $K=4$ | 23.6211 | 32.6053 | +38.03% | 0.7 |
| LOS $\alpha=2.0$ + $d_{\max}=450$ + $M=8$ + $K=8$ | 27.1492 | 32.5043 | +19.72% | 0.6 |

**结论。** 压力场景下 RSMA 退化不是模型错误（$1/M$、$r_0^c$ 的 min、闭式 $\mathbf a$ 已逐行核对），而是"城区 NLOS 深边缘 + 最弱用户"的**条件性**结果；把距离收到 200–300 m、改 LOS、或降 $K$/升 $M$，RSMA 优势即出现（+12.6%～+38.0%）。因此主场景采用 3GPP TR 37.885 highway LOS，此表仅作鲁棒性/条件性对照。

## 附录 B  Zhao 原设置（$K=4$、$M=8$、30 dBm）的修复后复跑与 Algorithm 1–3

**设置。** 按 Zhao §IV：$K=4$、$M=8$、$P_{\max}=30$ dBm（1 W）、$B=10$ MHz、路损 $128.1+37.6\log_{10}d_{\rm km}$、阴影 $\mathcal N(0,4^2)$ dB、$d\sim U(50,500)$ m（原文未给距离分布，本文设定）、静态 block fading、噪声 $-174$ dBm/Hz 加 7 dB 噪声系数；$p_0=0.005$ W、$c_{\min}=2\times10^5$ bps、$\rho_{\min}=0.25$、$C=(1,0.70,0.40,0.25)$、$A=(-1,-3,-6)$、$B=(2.0,3.4,4.6)$ 等仍是本文设定（原文仅写 “same parameters as in [23]”，[23] 的数值未得）。4 个评测 seed（2000–2003）× 4 episode × 30 步 = 480 步/策略；动作编码 logit 截断 $\pm8$、$p_c$ 网格 24 点（含 $0/1$ 端点）、`repair_cmin` 开。V1 判 PASS 只表示设置对齐。

**标量 MRT 五线（env rollout；×10^7 bps；均值 ± seed std；数据 `code/results/zhao_orig_fixed/`）。**

| 排名 | 策略 | $\sum_k c_k$ | ± | `c_min_ok` | $p_{\rm comp}$ share | 规划值 | 保留率 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **PSCom-RSMA+** | **50.7509** | 1.0889 | 1.000 | 6.20% | 50.8017 | 99.90% |
| 2 | PSCom-RSMA(0.2) | 35.3582 | 0.2824 | 1.000 | 6.20% | 35.3937 | 99.90% |
| 3 | **PSCom-NOMA** | **30.8200** | 1.2097 | 1.000 | 3.50% | 30.9582 | 99.54% |
| 4 | **PSCom-SDMA** | **29.4474** | 0.1410 | 1.000 | 6.20% | 29.4770 | 99.90% |
| 5 | Non-semantic-RSMA | 9.8480 | 0.0941 | 1.000 | 0.00% | 9.8480 | 100% |

排序为 **RSMA+ > RSMA(0.2) > NOMA > SDMA > Non-semantic**：NOMA 仅高 SDMA **+4.66%**（4/4 seed 同向，seed 级配对 $p=0.090$，边缘不显著），RSMA+ 高 NOMA **+64.67%**、高 SDMA **+72.34%**；全部 480 步 `c_min_ok`=1.000。修复的收益来自编码/候选集：规划值与上一轮几乎逐位相同，保留率由旧 $\pm3$ clip 的 71.0/87.5/87.55/80.8/100% 升到 **99.90/99.90/99.90/99.54/100%**。**历史注：**修复前旧口径（$\pm3$、13 点 $p_c$ 网格）曾给出 RSMA+ 35.9705、RSMA(0.2) 30.9885、SDMA 25.8073、NOMA 25.0253、NonSem 9.8480（×10^7 bps），NOMA 第四；该旧数字仅作历史，不再作为任何依据。

**W-opt 公平对照与真-h MRT-realized（Mbps；480 步；同 $h$、各方案自己的 $\rho$、同 $P_{\rm tx}$）。**

| 方案 | 标量 MRT（rollout） | 真-h MRT-realized | W-opt（4×300） |
|---|---:|---:|---:|
| PSCom-RSMA+ | 507.51 | **364.37 ± 7.96** | **1286.62 ± 22.86** |
| PSCom-RSMA(0.2) | 353.58 | 322.58 ± 4.24 | —（未做） |
| PSCom-SDMA | 294.47 | 320.61 ± 4.29 | **1279.70 ± 26.13** |
| PSCom-NOMA | 308.20 | 224.26 ± 9.76 | **295.94 ± 10.42** |

W-opt 下 RSMA+ ≈ SDMA（+0.54%，254/480 步 RSMA+ 更高，中位比 1.0000；8×600 预算核对 RSMA+/SDMA 仅 +0.32%/+1.37%，属预算内，应报“打平”）>> NOMA（295.94，SDMA 的 23.1%）；RSMA+ 平均公共功率占比仅 0.71%（median 0），NOMA 的 W-opt 295.94 低于自身标量 309.58（0.956×）。真-h 下 RSMA+ 364.37 最高（+13.6% vs SDMA），但 NOMA 224.26 比 SDMA 320.61 低 30.1%。**V6 只判 PARTIAL**：标量 MRT 默认点排序 PASS，W-opt/真-h FAIL。

**SCA / Algorithm 1–3（Mbps；均值 ± std；`code/results/zhao_alg3_K4/`、`zhao_alg3_v2x/`）。** 原设置 16 个独立 episode×30 步：只 SCA-30 1286.79±231.97（16/16 收敛，均值 15.06 轮）、SCA-120 同 1286.79、Alg3($E=4$) 1287.07±232.05、MRT-realized（$p_c=0.5$）310.80±50.84；Alg3−SCA +0.02%（+0.275 Mbps，14/16 更好、2 相等、0 更差），`rho_changed=0/16`、$D_k$ 恒 [3,3,3,3]，**Alg 1 未带来增益**。V2X-LOS（480 个不同 $h$，$K=8$、$M=4$）Alg3 1782.83±140.39 vs SCA-30 1750.21±170.46（+3.22%，455/480 更好，中位 +1.19%），但 `rho_changed=0/480`，增益来自 SCA 续跑（总轮数 90.2 vs 28.6）与热启动，不是 Alg 1；与单次 SCA-120 子集（1732.94；Alg3 1744.89）比中位 −0.46、14/24 更差。初值敏感：$\rho_0=0.40$ 时 ep0/ep3 的 Alg3 为 950.98/1055.43 Mbps，$\rho_0=1.00$ 时为 311.64/304.05 Mbps（(18a) 中点无可行段→回退）；(18b) 弱用户中点松弛在 V2X 的 1299/1779 次 Alg 1 调用中触发，原设置 0 次。

**Fig.6–10 扫描。** 20/20 个 PSCom 可行点 RSMA+ 最高。Fig.6（$p_0$ 6 点）：趋势 PASS，$p_0=0.05$ W 时 SDMA 28.8230 与 NOMA 28.8046 打平（SDMA 略高）。Fig.7（$P_{\max}$ 10–40 dBm 7 点、其中 6 个 PSCom 可行点）：趋势 PASS，但 10 dBm 时 PSCom 全线不可行，NonSem 5.2415 > SDMA 0.1675 > RSMA+ 0.0334（RSMA+ 第 4）；$\ge$30 dBm 时 RSMA+ 第一。Fig.8（B 4 点）：部分——RSMA+ 4/4 最高，但全序只在 B=5、10 MHz 为 NOMA>SDMA，B=20/40 为 SDMA>NOMA（−6.99%/−18.21%）。Fig.9（noise 4 点）：趋势 PASS，RSMA+/SDMA 由 1.848→1.723→1.604→1.490×（绝对差 25.19→13.87×10^7），2×/4× 时 SDMA>NOMA。**Fig.10 已补做简化扫描（V8 PARTIAL）**。

**V1–V8 判定：** V1 PASS（设置对齐；p0/A/B/C/ρmin/cmin 本文设定）；V2 PASS；V3 PASS（实现；Alg3≈SCA）；V4 PASS（第十九批补齐）；V5 PARTIAL（Fig.6/7/9 PASS，Fig.8 部分，Fig.10 已补做简化扫描）；V6 PARTIAL（标量 MRT 默认点 PASS，W-opt/真-h FAIL）；V7 PASS；V8 PARTIAL。**结论：不能写“完全复现”。** 可写：“在原文 §IV 设置的标量 MRT 口径下，五线排序与原文一致（RSMA+ > NOMA > SDMA > NonSem）；但 RSMA+ 高 NOMA +64.7%（非 ‘slight lag’），且在把波束 W 优化/SCA 纳入的公平口径下 RSMA+ 与 SDMA 打平（1286.62 vs 1279.70 Mbps）、NOMA 远低（295.94）。” 附录 B 只作正文 4.3/5.9 的补充证据，不与正文 V2X 主表横比。

## 附录 C  波束 $\mathbf W$ 的数值优化（基础复核前的独立子实验，不与主表混比）

用完整复信道 $\mathbf h_k=\sqrt{\gamma_{0,k}}\,\mathbf u_k/\|\mathbf u_k\|$、$\mathbf u_k\sim\mathcal{CN}(\mathbf 0,\mathbf I_M)$（M=4），在固定 $\rho$ 下以多起点 Adam 联合优化 $\mathbf W$ 与 $\mathbf a$（$\mathbf a$ 仍闭式），与 MRT 等功率对比：

- 480 步全协议：MRT 标量式 $97.06\pm19.73$ Mbps → W-opt $373.44\pm126.14$ Mbps（均值之比 **3.85×**，+284.8%；逐 step 配对差 $+276.38\pm118.27$ Mbps；480/480 步提升；4/4 seed）。
- 16 样本：MRT $105.55$ → W-opt $422.76$ Mbps（4.005×，+300.5%）；固定公共功率 0.2 的 W-opt $403.13$（3.819×）；W-opt + $\rho$ 坐标搜索 $424.10$。
- 注意：W-opt 用完整 CSI 向量，**是独立模型级实验，未接入 DRL 动作空间**；其解把公共功率压到 5.4%–7.8%、弱用户压到 $c_{\min}$ 边界，$\sum_k c_k$ 最大不代表逐用户公平；且 480 步的 MRT 97.06 是直接标量式，与主表 RSMA+（经 env 动作编码）口径不同，不可混比。

## 附录 D  CoSC 式语义掩码 / SNR 自适应：负结果（No-Go）

按 `docs/掩码-方案.md` 的 $N=8$ 语义单元、$\beta(2,2)$ 权重、$c_k^{\rm mask}=c_k q_k$、$Q_k=\varepsilon(\gamma_k^{\rm eff})$（Liu 式 (3)(10)，$S^*=0.8$ → $\gamma_{\rm sem}=13.14$ dB）、R-SNR 规则：
$f_k^*=\min\{1,\gamma_k^{\rm lin}/\gamma_{\rm sem}^{\rm lin}\}$，$M_k^*=\lfloor Nf_k^*\rfloor$。在压力场景旧口径下（4 seed × 4 episode，480 步）：

| 组 | 策略 | $Q_{\rm ok}$ | $\sum c$ | `c_min_ok` | mean $q$ | mean $Q$ | $Q_{\rm ok,user}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| B0 | Even 无掩码 | 0 | 2.516e7 | 0.629 | 1.000 | 0.482 | 0.249 |
| B1 | 固定 $\theta=0.40$ | 0 | 2.097e7 | 0.550 | 0.833 | 0.521 | 0.300 |
| B1 | 固定 $\theta=0.55$ | 0 | 1.567e7 | 0.490 | 0.622 | 0.570 | 0.356 |
| B1 | 固定 $\theta=0.65$ | 0 | 1.137e7 | 0.375 | 0.457 | 0.619 | 0.412 |
| B2 | R-SNR 规则 | 0 | 1.786e7 | 0.060 | 0.470 | 0.688 | 0.526 |

**结论：No-Go。** $Q_{\rm ok}=\Pr(\forall k,Q_k\ge S^*)=0$（47.4% 的 user-step 连 top1 都不够）；B2 虽把 $Q_{\rm ok,user}$ 从 0.249 提到 0.526、mean $Q$ 从 0.482 到 0.688，但 $\sum c$ 降 29%、`c_min_ok` 降到 0.060。$q\le1$ ⇒ 掩码只能做质量—速率权衡，在 $\sum c$ 目标下不可行；不进入主贡献。另注：本附录 D 的 Even 是掩码环境口径（$\rho\approx0.9644$，2.516e7；旧 UMa-NLOS），与主表 V2X-LOS 的 Even（7.4413e7）不是同一场景/策略。

## 附录 E  早期扩展：$c_{\min}$ 投影、敏感性、β 功率分配、$K$/车速扫描

（均为主场景切换前、UMa-NLOS 旧口径、$p_c\in[0.02,0.60]$ 的历史结果，数字仅作过程记录。）

- **$c_{\min}$ 可行性投影**（`repair_cmin`，本文实现）：把 $\mathbf a$ 投影到 $a_k\ge[c_{\min}\rho_k-r_k^p]_+$；同 M24 ckpt 仅评测开投影：$5.669\to5.672\times10^7$、`c_min_ok` $0.880\to0.9865$、reward $+1.070\to+1.189$；重训（MR）后 $5.920\times10^7$、`c_min_ok` $0.994$。→ 同 ckpt 上投影主要提升 `c_min_ok`（+10.7 pp），$\sum c$ 几乎不变（+0.06%）；$5.669\to5.920$ 来自**重训**（+4.4%）。
- **$p_0$ 敏感性（旧 NLOS）**：$p_0=0.002/0.005/0.01/0.02$ 时 Ref+ $8.725/8.522/8.157/7.352\times10^7$；Ref+ 的 `c_min_ok` 全程 1.000。
- **$c_{\min}$ 敏感性（旧 NLOS）**：$c_{\min}=1/2/4/8\times10^5$ 时 Ref+ `c_min_ok` $1.000/1.000/1.000/0.894$，$\sum c$ $8.523/8.522/8.522/8.223\times10^7$。
- **β 功率分配动作**（动作 $3K+1$，`dist_power=True`）：DDPG-24k $5.3401\times10^7\pm4.10\times10^6$、`c_min_ok` 0.980、reward +1.025，低于等功率 DDPG 的 $5.920\times10^7$ → 负结果：动作维数增大 + 探索噪声使学习变差，未作为主方法。
- **$K$ 扫描（旧 NLOS，高精度 8 seed × 8 episode）**：Ref+ $K=2..12$ 为 $10.143/9.273/8.922/10.051/9.325/9.216/9.071/9.128/9.019\times10^7$；非单调（ANOVA $p=0.112$、Kruskal–Wallis $p=0.164$），不能称某 $K$ 最优；四策略同形；Ref+/Even 3.03–3.15 稳定；人均 $\sum c/K$ 单调下降 5.072→0.752。
- **车速扫描（旧 NLOS，8 seed × 8 episode）**：20→100 km/h 时 Ref+ $9.0673\to9.0746\times10^7$（+0.081%，配对 $p=0.786$）→ 无显著影响（5 ms 时隙内位移 <0.14 m）。

## 附录 F  复现与数据来源

- 配置：`code/configs/v2x_los.yaml`（主场景）、`configs/v2x_los_os5.yaml`（DDPG `out_scale=5` 重训）、`configs/default.yaml`（旧 UMa-NLOS 压力场景）；Zhao 原设置由 `src/zhao_channel.py` 内置（K=4、M=8、128.1+37.6log d、4 dB）；原设置修复后复跑由 `scripts/zhao_orig_fixed.py`，Algorithm 1–3 由 `src/zhao_alg3.py` + `scripts/zhao_alg3_bench.py`。
- 主表与扫描（**修复后最终**）：`code/results/zhao_los2_A`（p0、Pmax）、`zhao_los2_B`（B、噪声）、`zhao_ddpg_los_os5_s0..3`、`zhao_ddpg_los_s0..3`（os2 对照）、`zhao_hybrid_ddpg_los_os5`、`zhao_hybrid_ddpg_los2`、`zhao_bench_los2_repair`、`zhao_pccap_diag2`、`zhao_rerun_p0`；SCA/W-opt 公平对照：`zhao_sca_K8_v2x`（V2X-LOS SCA）、`zhao_sca_K8`（UMa-NLOS 低 SNR SCA）、`zhao_sca_smoke`、`zhao_beam_fair`（W-opt/MRT-realized）；原设置与 Algorithm 1–3：`zhao_orig_fixed`（标量 MRT 五线、W-opt、真-h、Fig.6–9 扫描）、`zhao_alg3_K4`、`zhao_alg3_v2x`、`zhao_alg3_smoke`；图表：`code/figs/los/`（图 5-7 = `fig_fair.png`）。修复前旧目录已清理（可在 git 历史回溯）。
- 原设置复跑：`code/results/zhao_orig_fixed/`、`zhao_alg3_K4/`、`zhao_alg3_v2x/`、`zhao_alg3_smoke/`（`zhao_orig_setting/` 为旧 gamma0 cache 来源）；压力场景（旧 UMa-NLOS）历史结果与早期 K/v 扫描已清理（可在 git 历史回溯）；掩码：`code/results/zhao_mask_K8/`。
- 全部脚本：`zhao_sweep_zhao.py`、`zhao_sweep_rsmaplus.py`、`zhao_bench.py`、`zhao_train.py`、`zhao_plot_los.py`、`zhao_hybrid_eval.py`、`zhao_plot_hybrid.py`、`zhao_sca_bench.py`、`zhao_beam_fair.py`、`zhao_plot_fair.py`、`verify_base_numeric.py`、`zhao_orig_repro.py`、`zhao_orig_fixed.py`、`zhao_alg3_bench.py`、`zhao_mask_bench.py`、`zhao_beam_bench.py`；对应 `src/zhao.py`、`zhao_env.py`、`zhao_baselines.py`、`zhao_rsmaplus.py`、`zhao_beam.py`、`zhao_beam_baselines.py`、`zhao_sca.py`、`zhao_alg3.py`。


---

# 参考文献（Zhao 口径版）

> 与旧稿的 `[n]` 编号无关；本表按本稿正文出现顺序/主题排列，供合并稿统一编号使用。
> 全部条目来自本地论文纯文本（`envs/tmp/pdftext/`）首页信息；卷期页码为提取文本中可确认者。

[1] 3GPP. Study on channel model for frequencies from 0.5 to 100 GHz. TR 38.901 V16.1.0, 2019.

[2] Z. Zhao, Z. Yang, Y. Hu, C. Zhu, et al. Compression Ratio Allocation for Probabilistic Semantic Communication With RSMA. IEEE Transactions on Communications, vol. 73, no. 9, pp. 7303–7316, Sept. 2025. arXiv:2403.00434.

[3] Z. Zhao, Z. Yang, X. Gan, Q.-V. Pham, C. Huang, W. Xu, Z. Zhang. A Joint Communication and Computation Design for Semantic Wireless Communication with Probability Graph. Journal of the Franklin Institute, vol. 361, no. 13, 107055, 2024.

[4] Z. Yang, M. Chen, Z. Zhang, C. Huang. Energy Efficient Semantic Communication over Wireless Networks with Rate Splitting. arXiv:2301.01987, 2023.

[5] H. Xie, Z. Qin, G. Y. Li, B.-H. Juang. Deep Learning Enabled Semantic Communication Systems. IEEE Transactions on Signal Processing, vol. 69, pp. 2663–2675, 2021.

[6] Y. Mao, O. Dizdar, B. Clerckx, R. Schober, P. Popovski, H. V. Poor. Rate-Splitting Multiple Access: Fundamentals, Survey, and Future Research Trends. IEEE Communications Surveys & Tutorials, vol. 24, no. 4, pp. 2073–2126, 2022.

[7] B. Clerckx, et al. A Primer on Rate-Splitting Multiple Access: Tutorial, Myths, and Frequently Asked Questions. IEEE Journal on Selected Areas in Communications, vol. 41, no. 5, pp. 1265–1308, May 2023.

[8] Z. Wang, S. Leng, Y. Qin, D. Niyato. Multiuser Semantic Communication With Concurrent Access for Collaborative Sensing in Internet of Vehicles. IEEE Transactions on Wireless Communications, vol. 25, pp. 14183–…, 2026.

[9] Y. Liu, B. Clerckx. Rate-Splitting Multiple Access for Coexistence of Semantic and Bit Communications. IEEE Transactions on Communications, vol. 74, p. 4367–…, 2026.

[10] J. Chen, Y. Zhang, W. Lu, et al. Resource Allocation for Multi-Modal Semantic–Bit Coexisting Communication in Hybrid Vehicular Networks. IEEE Transactions on Cognitive Communications and Networking, vol. 12, pp. 13198–…, 2026.

[11] Z. Shao, Q. Wu, P. Fan, N. Cheng, W. Chen, J. Wang, K. B. Letaief. Semantic-Aware Spectrum Sharing in Internet of Vehicles Based on Deep Reinforcement Learning. IEEE Internet of Things Journal, vol. 11, no. 23, pp. 38521–…, Dec. 2024.

[12] C. Zhang, L. Huang, Q. Ning. Semantic-Aware Resource Allocation for Uplink RSMA via Deep Reinforcement Learning. IEEE Communications Letters, vol. 30, p. 1910–…, 2026.

[13] Z. Zeng, et al. Task-Oriented Semantic Communication Over Rate Splitting Enabled Wireless Control Systems for URLLC. IEEE Transactions on Communications, 2024.

[14] J. Liu, et al. Deep Reinforcement Learning Based Resource Allocation with Max-Min Fairness for RSMA. 2025.

[15] J. Liu, et al. Adaptable Semantic Compression and Resource Allocation for Task-Oriented Communications. IEEE Transactions on Cognitive Communications and Networking, vol. 10, no. 3, pp. 769–782, June 2024.

[16] S. Zhang, et al. DRL-Driven Dynamic Resource Allocation for Task-Oriented Semantic Communication. IEEE Transactions on Communications, vol. 71, no. 7, pp. 3992–4004, Jul. 2023.

[17] S. F. Hasan, et al. Semantic and Task-Oriented V2X Communication for Connected and Automated Vehicles: A Comprehensive Review. IEEE Open Journal of the Communications Society, vol. 7, pp. 10540–, 2026.

[18] D. Gündüz, et al. Beyond Transmitting Bits: Context, Semantics, and Task-Oriented Communications. IEEE Journal on Selected Areas in Communications, vol. 41, no. 1, pp. 5–41, Jan. 2023.

---

## 引用对照（正文 → 文献）

| 正文位置 | 文献 |
|---|---|
| 1.2 RSMA 资源分配（公共速率 min、公共速率分配） | [4][6][7] |
| 1.2 概率图语义通信与压缩比（式(8)(9)(10)(11)、算法 1、定理 1） | [2][3] |
| 1.2 语义通信其他路线（DeepSC；保真度-SNR；CoSC 掩码；语义-比特共存；V2X 频谱共享） | [5][9][8][10][11] |
| 1.2 学习类资源分配 | [12][14] |
| 第 2 章 系统模型（式 (2)–(12)） | [2]；信道 [1] |
| 第 3.5 节 掩码（置信度图/二值选择/条件解码；logistic 保真度） | [8][9] |
| 第 2.4 节 计算负载 f(ρ)（式 (10)） | [2][3] |
| §3.8 精度感知压缩分配（A(ρ) 曲线的文献依据） | [16][5][18] |
| §3.9 事件相关度流分配（信息路由的文献空白） | [17][4] |

> 注：正文若还需引用 [13][14][15]，请在对应段落补编号；本表仅作编号底稿。


---

