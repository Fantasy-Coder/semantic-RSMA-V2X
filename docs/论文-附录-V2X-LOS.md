# 附录

> 本附录收集正文第 5、6 章引用的补充结果：压力场景、Zhao 原设置一致性复现、波束数值优化、
> 语义掩码负结果、早期敏感性/投影/β/K/速度实验。**附录数字均来自真实 CSV。**
>
> **重要口径：除特别注明外，附录 A/B/D/E 的复算均属 2026-12-19 凌晨“基础复核修复”之前的口径**
> （动作 logit clip ±3、`$p_c$` 网格 13 点、DDPG `out_scale=2`）；修复后（clip ±8、24 点 `$p_c$` 网格、
> DDPG `out_scale=5`）的主场景数字见正文与《结果-Zhao-第十三批-基础复核总表》。
> 附录仅作历史记录与条件性对照，**不与正文主表绝对数值横比**。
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

## 附录 B  Zhao 原设置的一致性复现（$K=4$、$M=8$、30 dBm）

**设置。** 按 Zhao §IV：$K=4$、$M=8$、$P_{\max}=30$ dBm(1 W)、$B=10$ MHz、路损 $128.1+37.6\log_{10}d_{\rm km}$、阴影 4 dB、$d\sim U(50,500)$ m（原文未给距离分布，本文设定）、静态 block fading、噪声 $-174$ dBm/Hz+7 dB NF；$p_0$、$c_{\min}$、$A/B/C$ 等仍同主场景（原文未给）。

**默认点（4 seed × 4 episode，480 步；repair 开）。** 在旧 $p_c$ 网格 $\{0.05,\ldots,0.5\}$（受当时 $p_c\in[0.02,0.60]$ 动作范围限制，480/480 拍都选到上界 0.5，被截断）下：PSCom-RSMA+ $35.9705\times10^7$、PSCom-RSMA(0.2) $30.9885\times10^7$、PSCom-SDMA $25.8073\times10^7$、PSCom-NOMA $25.0253\times10^7$、Non-semantic-RSMA $9.8480\times10^7$ bps；RSMA+ 比 SDMA 高 39.4%（同 seed 配对 $p<10^{-4}$）、比 NonSem 高 265%。把 $p_c$ 放宽到 $\{0,0.05,\ldots,0.95\}$ 的宽 $p_c$ 诊断线为 **$43.8121\times10^7$** bps（4 seed × 480 步；对 SDMA +69.8%、对 NonSem +344.9%），与后文“最优 $p_c$ 在 0.9–0.95”一致；$35.97\times10^7$ 只是旧网格的截断值。**“RSMA 最高、非语义最差”与原文一致**；NOMA 在原始编码下略低于 SDMA（−3.0%，$p=0.178$，不显著），其原因是 NOMA 的 $\rho/\mathbf a$ 编码损失：把 NOMA 的 $\rho$ 固定为 $\rho_{\min}=0.25$（与 SDMA 同压缩口径）后，NOMA 为 $27.077\times10^7$、超过 SDMA $25.807\times10^7$，次序恢复为原文的 RSMA > NOMA > SDMA（RSMA+ $43.81$ > NOMA $27.08$ > SDMA $25.81$）。
另外，本设置下 $\gamma_0$ 整体比压力场景高约 30 dB（逐用户 min/中位/p95 = 14.25/31.74/48.74 dB，每 episode 最弱中位 23.25 dB），所以 $p_c$ 最优在 0.9–0.95 而非 0——这也从另一面印证了压力场景的退化是低 SNR/弱用户造成的。
（本附录仅用于“同一套实现、换 Zhao 原设置能复现 RSMA 高于 SDMA 的定性结论”的一致性旁证；NOMA 与 SDMA 的次序未复现，故不作一致性判断；不与正文主表数值比较。）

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

- 配置：`code/configs/v2x_los.yaml`（主场景）、`configs/v2x_los_os5.yaml`（DDPG `out_scale=5` 重训）、`configs/default.yaml`（旧 UMa-NLOS 压力场景）；Zhao 原设置由 `scripts/zhao_orig_repro.py` + `src/zhao_channel.py` 内置（K=4、M=8、128.1+37.6log d、4 dB）。
- 主表与扫描（**修复后最终**）：`code/results/zhao_los2_A`（p0、Pmax）、`zhao_los2_B`（B、噪声）、`zhao_ddpg_los_os5_s0..3`、`zhao_ddpg_los_s0..3`（os2 对照）、`zhao_hybrid_ddpg_los_os5`、`zhao_hybrid_ddpg_los2`、`zhao_bench_los2_repair`、`zhao_pccap_diag2`、`zhao_rerun_p0`；SCA/W-opt 公平对照：`zhao_sca_K8_v2x`（V2X-LOS SCA）、`zhao_sca_K8`（UMa-NLOS 低 SNR SCA）、`zhao_sca_smoke`、`zhao_beam_fair`（W-opt/MRT-realized）；图表：`code/figs/los/`（图 5-7 = `fig_fair.png`）。修复前旧目录已清理（可在 git 历史回溯）。
- 一致性复现：`code/results/zhao_orig_setting/`；压力场景（旧 UMa-NLOS）历史结果与早期 K/v 扫描已清理（可在 git 历史回溯）；掩码：`code/results/zhao_mask_K8/`。
- 全部脚本：`zhao_sweep_zhao.py`、`zhao_sweep_rsmaplus.py`、`zhao_bench.py`、`zhao_train.py`、`zhao_plot_los.py`、`zhao_hybrid_eval.py`、`zhao_plot_hybrid.py`、`zhao_sca_bench.py`、`zhao_beam_fair.py`、`zhao_plot_fair.py`、`verify_base_numeric.py`、`zhao_orig_repro.py`、`zhao_mask_bench.py`、`zhao_beam_bench.py`；对应 `src/zhao.py`、`zhao_env.py`、`zhao_baselines.py`、`zhao_rsmaplus.py`、`zhao_beam.py`、`zhao_beam_baselines.py`、`zhao_sca.py`。
