# 09 Zhao 原文结论 vs 我们结果：差异清单

> 核对范围：Zhao 2025 §IV（`envs/tmp/pdftext/Zhao2025_CR_RSMA.txt` L1150–1262，Fig.6–10 图注 L1140–1258）；我方 `docs/结果-Zhao-第十三批-基础复核总表.md`（下称"十三批"）、`docs/论文-第3-6章-V2X-LOS.md`（下称"论文"）、`code/results/zhao_los2_A|B`（`sweep_{p0,pmax,bandwidth,noise}_summary.csv` 与 `fig10_realized_comp_share_from_p0.csv`）。默认点：K=8、v=50 km/h、p0=0.005 W、Pmax=1 W、B=10 MHz、noise×1；4 seed×4 ep=480 步/线。只读核对，不改代码。

## 0. 一句话

Zhao 四条线（RSMA/NOMA/SDMA/NonSem）的**序**我们全对上了：RSMA+ > NOMA > SDMA > NonSem；但**量级**对不上：RSMA+ 只比 NOMA 高 25.21%（不是"slight"），NOMA 是 SDMA 的 2.33 倍（不是"紧随"）。Pmax/噪声下 SDMA 是平台、B 下 RSMA+/NOMA 亚线性，与原文"all increase / all linear"不符；Fig.10 未做。最大嫌疑是 (a) K=8/M=4 + highway LOS 的 ZV 换挡；(b) 我方全部线 MRT 等功率 + 1/M、无 SCA/W，SDMA 被钉在解析干扰上限。

## 1. 主排序（原文 L1160–1185、L1225–1227）

- **原文**：PSCom-RSMA 最高，PSCom-NOMA "slight lag"，PSCom-SDMA "following closely behind"，Non-semantic-RSMA 最低且恒定。
- **我方**（十三批 L14–27；论文 L214–227；单位 bps）：RSMA+ 6.0698e8 > DDPG-A(os5) 5.4948e8 > NOMA 4.8477e8 > DDPG+闭式a 4.7494e8 > DDPG(os5) 4.1680e8 > … > RSMA(0.2) 2.4830e8 > SDMA 2.0839e8 > Random 1.3676e8 > Even 0.7441e8 > NonSem 0.7087e8 > Zhao-Ref 0.6216e8。
- **判定**：Zhao 四条线内序完全一致；但 NOMA/SDMA=2.326（高 132.6%），RSMA+/NOMA=1.252（高 25.21%），均非"略低/紧随"；NonSem 在 14 行中并非最低（Even、Random 比它高，Zhao-Ref 比它低），只对 Zhao 四条线成立。DDPG-A 第 2 是本文新增线，不属原文比较集。
- **原因**：SDMA 208.39e6 ≈ 8×4×B·log2(1+4/7)=208.66e6，正好等于等功率 MRT + 1/M 期望干扰下 M/(K−1)=4/7 的解析上限；NOMA 是单公共流、无流间干扰、只受噪声与最弱用户限制，不受此上限。RSMA+−NOMA=1.222e8 主要来自 p_c→1⁻ 的私有流（默认 84.6% 拍选 0.999，论文 L235）。故 2.33× 不是随机，而是"噪声受限公共流 vs 干扰受限私有流"的结构差；原文"紧随"暗示其 SDMA 不在此上限上（M=8>K=4 有余量，或基线也做了 W/功率优化，见 §8）。

## 2. Fig.6（p0；原文 L1170–1186）

- **原文**：PSCom 线随 p0 降；NonSem 不变且低于；RSMA 最高；NOMA 略低、SDMA 紧随（L1178–1181、L1225–1227）。
- **我方**（论文 L245–247；`zhao_los2_A/sweep_p0_summary.csv`，p0 0.001→0.05 W）：RSMA+ 612.60→479.72e6（−21.7%）；NOMA 491.96→444.55（−9.6%）；SDMA 208.40→148.60（−28.7%）；RSMA(0.2) 248.31→187.22（−24.6%）；NonSem 70.87 恒定。
- **判定**：方向与 6/6 点排序一致；但 NOMA/SDMA 从 2.36→2.33→2.99 倍（p0=0.05 时 4.445 vs 1.486=2.99×），始终不是"紧随"；RSMA+/NOMA 领先 24.5%→7.9%，到 p0=0.05 才接近"slight"。
- **原因**：p0↑ → p_comp share RSMA+ 2.48%→63.81%、SDMA 96.98%，P_tx→0.030 W；SDMA 被 ρ 上调 + 噪声削 28.7%；NOMA 把 p_comp share 限在 50.5%、只降 9.6%；RSMA+ 靠 p_c/ρ 自适应只降 21.7%。SDMA 最不能承受 p0 上升。6/6 点 `c_min_ok`=1、`fallback`=0。

## 3. Fig.7（Pmax；原文 L1187–1207）

- **原文**：全部随 Pmax 上升；PSCom 增长率 > NonSem；NonSem 慢是因功率增大也带来更多干扰。
- **我方**（论文 L255–257，0.25→4 W）：RSMA+ 495.76→662.43e6（+33.6%）；NOMA 392.20→571.50（+45.7%）；SDMA 208.01→208.44（+0.21%）；NonSem 70.76→70.90（+0.20%）；RSMA(0.2) 247.61→248.39（+0.3%）。
- **判定**：只有 RSMA+、NOMA 上升；SDMA 作为 PSCom 线也零增，与"all schemes increase"不符；NonSem 不是"慢增"而是平台；NOMA/SDMA 从 1.89→2.74 倍，Pmax 越高 SDMA 越落后。
- **原因**：等功率 MRT + 1/M 下私有流 SINR→M/(K−1)=4/7 为常数，SDMA 到顶约 208.7e6；NonSem 的公共/私有流皆干扰受限、比例不随 Pmax 变，故严格平坦。原文"NonSem 因干扰慢增"意味着其功率增长仍有净收益：其 M=8>K=4 可抑制干扰，或噪声非可忽略。我们 K=8>M=4 过载，平台是模型/物理结果；无 W 优化放大此效应。

## 4. Fig.8（B；原文 L1208–1227）

- **原文**：全部线性增长；RSMA 最高、NOMA 略低、SDMA 紧随；B 不影响优化变量。
- **我方**（论文 L265–267，5→40 MHz）：RSMA+ 319.59→2109.96e6（×6.60）；NOMA 262.22→1633.79（×6.23）；SDMA 104.21→832.78（×7.99）；RSMA(0.2) ×7.99；NonSem ×7.98。
- **判定**：只有 SDMA/RSMA(0.2)/NonSem 近线性；RSMA+、NOMA 明显亚线性，"全部线性"不成立。NOMA/SDMA 从 2.52→1.96 倍，虽有收敛仍差约 2 倍，不是"紧随"。
- **原因**：我们 B 扫描同时缩放总噪声 n0B（论文 L192、L267）；B↑8× → SNR 降 9 dB，RSMA+/NOMA 的公共流噪声受限，最优 p_c 由 0.999 降到 0.990–0.998，故亚线性；SDMA 干扰受限、噪声可忽略，故严格 ∝B。实测 Σc(B,n)=(B/10)·Σc(10,nB/10)：B=20@1× 为 11.3490e8=2×5.6745e8（B=10@2×），B=40@1× 为 21.0996e8=4×5.2749e8（B=10@4×），证明亚线性来自总噪声。原文"全线性"最可能固定 σ²，或噪声始终不约束；原文未交代 σ² 是否随 B 变（§7）。

## 5. Fig.9（噪声；原文 L1228–1236）

- **原文**：全部下降；高噪声时 RSMA 与 SDMA 差别变小；低噪声时 RSMA 优势更明显。
- **我方**（论文 L275–277，noise 0.5→4×）：RSMA+ 639.18→606.98→567.45→527.49e6（−17.5%）；NOMA 524.72→484.77→444.83→404.89（−22.8%）；SDMA 208.42→208.39→208.33→208.20（−0.11%）；RSMA(0.2) −0.17%；NonSem −0.19%。
- **判定**："全部下降"只对 RSMA+/NOMA 成立，SDMA/RSMA(0.2)/NonSem 基本平。**但与原文 RSMA–SDMA 那句其实一致**：RSMA+/SDMA 3.07→2.91→2.72→2.53 倍，绝对差 430.8→398.6→359.1→319.3e6，均随噪声收窄。提问中所谓"相反"来自 RSMA+ 对 NOMA：领先 21.81%→25.21%→27.57%→30.28%；可原文该句明确说的是 RSMA over SDMA（"two PSCom schemes"，L1233–1236），未对 NOMA 断言，故不是直接矛盾，只是 RSMA–NOMA 关系不同。
- **原因**：SDMA 干扰受限 → 对噪声不敏感；RSMA+ 的公共流噪声受限、随噪声降 17.5%，故与 SDMA 差距缩小（现象同、机理不同：更像"NOMA 式退化"而非"干扰管理优势被侵蚀"）。NOMA 无私有流回退、p_c 无连续自由度，降最快；RSMA+ 把 p_c 从 0.999 下移到 0.990–0.998、让私有流补位，降得慢，故 RSMA–NOMA 差距反拉大。此条是模型/物理条件性结论，不一定是我方 bug。

## 6. Fig.10（计算功率占比；原文 L1237–1262）

- **原文**：Σc 对计算功率占比呈凹形，先升后急降；不同 p0 有不同曲线；分段由 f(ρ) 分段造成。
- **我方**：未做（论文 L194 明确"未重复"）。只有副产品 `zhao_los2_A/fig10_realized_comp_share_from_p0.csv`：RSMA+ 在 6 个 p0 下实现份额 2.48/4.96/12.39/24.79/49.58/63.81%，对应 Σc 612.60/611.27/606.98/598.63/575.91/479.72e6，单调下降，无上升段、无明显分段。
- **判定**：不能验证原文凹形，也不能说矛盾。x 轴不同：我们的是外生 p0 下的**实现**份额（endogenous），原文"computation power percentage"更像受控预算/百分比（exogenous，含不同 p0 多条曲线）；"segmentation 由 f(ρ) 分段"更像约束扫过 ρ 段边界。若要对照，应补 p_comp/Pmax≤x 的显式受控扫描（多 p0、重优化 ρ/W）；当前 p0 扫描低端已把 ρ 压到 0.25 下界、c_min 松，故没有先升段。

## 7. 原文参数 vs 我们（原文 L1152–1159；论文 L143–180、L198–202）

- **原文**：K=4、M=8；PL=128.1+37.6 lg d（d 为 km）；阴影 4 dB；B=10 MHz；Pmax=30 dBm；语义压缩任务参数 "same as [23]"（未给 D/A/B/C/ρmin/cmin/p0 的具体数值）。
- **我方**：K=8、M=4；3GPP TR37.885 highway LOS，PL=38.77+16.7log10(d_m)+18.2log10(f_GHz)，fc=5.9 GHz，α=1.67，86.2 dB@100 m，阴影 3 dB，d∈[30,300] m，v=50 km/h；B=10 MHz、Pmax=1 W（=30 dBm）同；p0=0.005 W、D=3、C=(1,.70,.40,.25)、A=(−1,−3,−6)、B=(2.0,3.4,4.6)、ρmin=0.25、cmin=2e5、p_c 24 点、ρ 7 点、logit ±8、d 分布等均我设。
- **判定**：绝对数值不可横比。主差异：(1) **K/M 反转**：原文 M/K=2（8 天线上 4 用户，欠载，空间自由度富余），我方 M/K=0.5（4 天线上 8 用户，过载）；SDMA 私有 SINR 上限 M/(K−1) 从 8/3=2.67 掉到 4/7=0.571，差 6.7 dB，直接决定 SDMA"紧随"还是"掉队"；NOMA 的 min over K 与路损也变。(2) **路损**：α=3.76 vs 1.67；原文未给 d 分布，我方 d≤300 m、高 SNR，NOMA 公共流（无干扰、噪声受限）很强（484.8e6）；原文更苛刻的大尺度衰落**可能**压低最弱用户 r0c，而 SDMA 仍可服务强用户 → NOMA 未必赢。(3) p0/f(ρ) 等全自设。
- **旁证与边界**：旧第八批在"Zhao 原设置"（K=4/M=8、128.1+37.6lg d、4 dB、d~U(50,500) m、static）复算：RSMA+ 35.97e7 > SDMA 25.81e7 > NOMA 25.03e7 > NonSem 9.85e7；NOMA−SDMA −3.0%（p=0.178）；NOMA 固定全 ρ=0.25 诊断 2.708e8 > SDMA 2.581e8，恢复"NOMA 第二"；宽 p_c 的 RSMA+ 4.381e8（第八批 L6、L87–105、L228、L242）。即换到 Zhao 的 K/M/路损，MRT 下 SDMA 也能贴近 NOMA（差 5% 内），支持 ZV 是主因；但该批是旧编码（±3、13 点 p_c；NOMA 规划只实现 80.8%），未在修复后重跑，不能当定论。

## 8. 原文三个基线是否也做了 W/波束优化？

- **原文**：§III 只给 RSMA：W=[w0;w1;…;wK]（L597）、问题 (12)（L579–608）、Alg.2 输出优化 a 和 W（L1064–1073）、Alg.3 输出 a,W,ρ（L1078–1089）。§IV 只用一句话定义基线（L1160–1169）："uses NOMA/SDMA in the PSCom network"；NonSem 仅说明 "all power to transmission"（L1163–1165）。**全文没有** "for each baseline we also optimize W"，也没说基线用 MRT/等功率。 
- **线索（仅推断）**：Fig.8 把四线全线性归因于 "bandwidth does not affect the values of the optimization variables in our designed algorithm"（L1217–1220）；Fig.7 比较各线增长率并谈干扰（L1190–1207）；且要把 "common and private rate-splitting 的优势"（L1178–1181）归因于多址结构，按公平比较常规，基线理应共享同一 W/功率优化。故"原文也对基线优化 W"可信，但属推断；若未优化，作者应写明 MRT/等功率，却没有。
- **我方**：所有线 MRT 等功率、私有等功率、1/M 期望干扰，无 SCA/W（论文 L9、L74–80、L330、L347）。若原文优化了基线 W，我们的 SDMA 被压得最狠（纯私有、干扰受限，208.39e6 恰为等功率 MRT 理论上限 208.66e6，已无余量）；NOMA 是单公共流、无流间干扰，MRT 近最优，受抑最小；RSMA+ 公共流约占 2/3，私有流部分受抑。则 NOMA/SDMA 的 2.33× 会被"只给 RSMA 优化"显著放大。但旧第八批在 M=8/K=4 仍用 MRT 时 SDMA 已接近 NOMA，故 K/M 与 W 优化两者都起作用，不能只归一条。

## 9. "我们实验还有问题 / 不具泛化性"候选清单

**（i）我们的简化、离散化**
1. 无 SCA/W 优化、MRT 等功率、私有流等功率、小尺度衰落只以 MRT 增益/1/M 期望并入（等增益统计）、无完整复信道：SDMA 平台、Pmax/噪声不敏感、B 线性、NOMA–SDMA 2.33× 都带此烙印；最优先补的同口径缺口。
2. p_c 24 点网格 + ρ 7 点坐标搜索 + 端点 pin + logit ±8：RSMA+ 优于 NOMA 的 25.21% 对离散化极敏感——修复前（±3、13 点）RSMA+ 3.7086e8 vs NOMA 3.6172e8，仅 +2.5%；修复后 +25.2%（十三批 L62–71）。即"RSMA 只略高 NOMA"与"高 25%"都可能是候选集/编码的产物；需连续 p_c、更密网格或 SCA 才能定论。RSMA+ 不是全局最优、非 Alg.3。
3. 无 Fig.10 受控计算功率占比扫描；主场景无 c_min、ρmin、M、K、v 敏感性；仅 K=8、v=50 km/h；c_min 全程松弛（c_min_ok=1），结论不覆盖 c_min 收紧/低 SNR/公平性受限；Even 是弱参考（Random 1.37e8 远高于 Even 0.744e8；NonSem 0.709e8 还低于 Even）。
4. 统计：4 seed×4 ep=480 步/线；只对 RSMA+ vs NOMA 报配对 t（p=4.36e−6），其他比较未报；DDPG 6 行为 ckpt std 非 seed std；DDPG/混合未做同 seed 配对检验，且是本文新增线（DDPG-A 第 2 超过 NOMA，不能拿来支持 Zhao 的序）。

**（ii）ZV 设置不同**
1. K=4/M=8 → K=8/M=4（M/K 2→0.5）：SDMA 上限 −6.7 dB；NOMA 取 min 的用户从 4 变 8；过载还使 W 零陷不可能，SDMA 更吃亏。这是 NOMA/SDMA 序与 Pmax/噪声平台最可能的 ZV 主因。
2. 路损：原文 128.1+37.6lg d(km)、4 dB、d 未给；我方 highway LOS α=1.67、3 dB、d∈[30,300] m、v=50 km/h；我方 SNR 高得多，NOMA 强、SDMA 干扰受限明显。旧 UMa-NLOS 诊断中仅把 K 降到 4 或改 LOS，RSMA 优势即可从 +0.02% 升到 +12.6%/+17.2%；把 d_max 压到 200 m 可达 +35.9%（`docs/学习/07-V2X信道RSMA退化诊断.md` L45–56）——说明结果对场景高度敏感，不是泛化结论。
3. p0、D、A/B/C、ρmin、cmin、B 扫描时 σ² 是否随 B 缩放：均自设/未明；p0 是 NOMA/SDMA 排序的敏感旋钮（第八批 L129–132：p0=0.001–0.002 时 NOMA 第二，p0≥0.005 起 SDMA 第二；该批受编码影响）。Zhao 的 p0 来自 [23]，未知，不能断言我们 0.005 与其对齐。

**（iii）原文未说清、需推断或向作者确认**
1. 三个基线是否也做 W/功率/ρ/a 联合优化；"PSCom-NOMA"是 1-layer RSMA 的退化（仅公共流）还是常规多用户 NOMA+SIC 多层；SDMA 是否做 W 优化/等功率。最影响结论、最该先确认。
2. B 扫描时 σ² 固定还是 ∝B；d 分布/用户几何、静态还是移动、平均多少次实现；Fig.6–9 是单次还是平均、有无误差棒；p0/D/A/B/C/ρmin/cmin、SCA 初值与收敛容差；这些都不在 §IV。
3. Fig.10 的 "computation power percentage" 是受控上限还是实现份额、不同 p0 曲线怎么扫；"slight/closely" 无数值，无法判 25%/2.33× 是否在其语义带宽内（需读原图像素或作者代码）。

**（iv）条件性物理结论（可信边界）**
1. 在 K=8>M=4、等功率 MRT、1/M 期望干扰、highway LOS 高 SNR 下，SDMA 干扰受限封顶（≈208.7e6）、对 Pmax/噪声不敏感、对 B 线性；这是模型内真实物理，不是 bug，但它不是"最优 SDMA"，也不是 Zhao 的 SDMA。
2. NOMA 是零私有流的噪声受限公共广播，高 SNR 下强（484.8e6）、随 Pmax 升、随噪声降最快；低 SNR/弱用户下 NOMA 会退化（旧 UMa-NLOS 诊断 p_c→0、RSMA≈SDMA，07 L9、L45–56；论文 L202、L330）。"低 SNR 下 NOMA 退化"可写为条件性结论，不能用高 SNR 结果普适化。
3. RSMA–NOMA 领先随噪声增大而扩大（21.8%→30.3%）是"RSMA+ 有私有流回退 + p_c 可连续下移，而 NOMA 无"的模型结果；原文未对 NOMA 作噪声断言，不宜写成"与 Zhao 相反"；若 Zhao 的 RSMA/NOMA 均做 SCA 与波束优化，趋势可能变。
4. RSMA–SDMA 随噪声收窄（3.07→2.53 倍）与 Zhao 一致，但机理不同（RSMA 更像 NOMA 的噪声受限退化，而非干扰管理优势被侵蚀）。可作定性一致，不能称复现其机制。
5. RSMA+ 的 p_c→0.999 "免费私有流" 依赖等私有功率、干扰受限高 SNR 与模型参数；换 SCA/私有功率优化，最优 p_c 可能不同（十三批 L76、论文 L322）；highway LOS 的 RSMA–SDMA 优势不推广到 UMa-NLOS（论文 L202、L330）。

## 10. 建议的最小验证顺序

A. 用修复后的编码（±8、24 点 p_c）重跑第八批 Zhao 原设置四线，先看 NOMA/SDMA 是否从 2.33× 回到 ~1×，再决定是否归因 W 优化。
B. 同模型做"波束/功率优化"消融：SDMA 用 ZF/MMSE/SCA W + 功率分配，NOMA 用 max-min W，RSMA+ 同 SCA；若 SDMA 显著升而 NOMA 变化小，则 §1/§8 解释成立。
C. B 扫描固定 σ² 重跑；Pmax/噪声加低 SNR 对照（更远 d、更大阴影），确认平台与亚线性来源。
D. 补 Fig.10 受控 p_comp share 扫描（多 p0），并读原图数值量化 "slight/closely"。
