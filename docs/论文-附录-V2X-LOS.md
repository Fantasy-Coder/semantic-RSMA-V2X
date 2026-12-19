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

**V1–V8 判定：** V1 PASS（设置对齐；p0/A/B/C/ρmin/cmin 本文设定）；V2 PASS；V3 PASS（实现；Alg3≈SCA）；V4 PARTIAL（W-opt 未做 NonSem/RSMA(0.2)；SCA 基线只做 V2X 的 SDMA/NOMA，原设置未做）；V5 PARTIAL（Fig.6/7/9 PASS，Fig.8 部分，Fig.10 已补做简化扫描）；V6 PARTIAL（标量 MRT 默认点 PASS，W-opt/真-h FAIL）；V7 PASS；V8 PARTIAL。**结论：不能写“完全复现”。** 可写：“在原文 §IV 设置的标量 MRT 口径下，五线排序与原文一致（RSMA+ > NOMA > SDMA > NonSem）；但 RSMA+ 高 NOMA +64.7%（非 ‘slight lag’），且在把波束 W 优化/SCA 纳入的公平口径下 RSMA+ 与 SDMA 打平（1286.62 vs 1279.70 Mbps）、NOMA 远低（295.94）。” 附录 B 只作正文 4.3/5.9 的补充证据，不与正文 V2X 主表横比。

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
