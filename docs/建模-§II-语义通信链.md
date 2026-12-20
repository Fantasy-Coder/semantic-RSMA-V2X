# 建模 §II-B 草稿：语义通信链路（语义编码器 → 信道编码器 → 衰落 → 信道解码器 → 语义解码器）

> 2026-12-20 11:00。补上之前 §II 缺的那一节：五段链路，逐段公式/维度/训练目标。
> 内容与 `code/scripts/v2x_semantic_deepsc.py` 的实现一一对应（4 层/128 维/200 ep 版，`results/sem_deepsc_big/`）。
> 此稿可直接改写为论文 §II-B（放在"场景与信道"之后、"语义速率/RSMA 速率"之前）。

## 0. 链路总览

$$\underbrace{\mathbf x}_{\text{文本}}\xrightarrow[\text{语义编码器 }E_\theta]{\text{semantic encoder}}\mathbf s\xrightarrow[\text{信道编码器 }C_\alpha]{\text{channel encoder}}\mathbf z\xrightarrow[\text{信道 }h,\mathbf n]{\text{fading + AWGN}}\mathbf y\xrightarrow[\text{信道解码器 }C^{-1}_\beta]{\text{channel decoder}}\hat{\mathbf s}\xrightarrow[\text{语义解码器 }D_\phi]{\text{semantic decoder}}\hat{\mathbf x}$$

五个模块 **端到端联合训练**（$\theta,\alpha,\beta,\phi$ 一起）；$A(\rho)$ 就是这条链的端到端句子级语义保真度。

## II-B.1 语义编码器（Semantic Encoder）

输入 token 序列 $\mathbf x=(x_1,\dots,x_T)$，$x_t\in\mathcal V$（词表 $|\mathcal V|=798$，$T\le 20$）：
- 词嵌入 $\mathbf E\in\mathbb R^{|\mathcal V|\times d}$，$d=128$；位置编码 $\mathrm{PE}(t)\in\mathbb R^{d}$（正弦/余弦）；
- 4 层 Transformer encoder，4 头，FFN 隐层 $d_{ff}=256$：
$$\mathbf H^{(0)}=\big[\mathbf E_{x_1}\sqrt d+\mathrm{PE}(1),\dots,\mathbf E_{x_T}\sqrt d+\mathrm{PE}(T)\big]\in\mathbb R^{T\times d}$$
$$\tilde{\mathbf H}^{(\ell)}=\mathrm{LN}\big(\mathbf H^{(\ell-1)}+\mathrm{MHA}(\mathbf H^{(\ell-1)},\mathbf H^{(\ell-1)},\mathbf H^{(\ell-1)})\big),\quad
\mathbf H^{(\ell)}=\mathrm{LN}\big(\tilde{\mathbf H}^{(\ell)}+\mathrm{FFN}(\tilde{\mathbf H}^{(\ell)})\big),\ \ell=1..4$$
- 输出语义表示 $\mathbf s=\mathbf H^{(4)}\in\mathbb R^{T\times d}$（逐 token 的 128 维语义向量；训练时 pad 位掩码）。
- 参数：嵌入 798·128、每层 MHA 4·(128²)+128²+…、FFN 128·256+256·128；整模型（含信道编解码与语义解码器）**1,757,409 参数**。

## II-B.2 信道编码器（Variable-Rate Channel Encoder）

**压缩比 $\rho$ 的作用点**：不是"删词"，而是**压窄信道编码的输出维度**（变维 JSCC）：
$$k(\rho)=\max\big(2,\ \lceil k_v\,\rho\rceil\big),\qquad k_v=16\ \text{（基准符号维度）}\tag{B.1}$$
$$\mathbf z_t=f_\alpha(\mathbf s_t)=W_2\,\mathrm{ReLU}(W_1\mathbf s_t+\mathbf b_1)+\mathbf b_2\in\mathbb R^{k(\rho)},\quad t=1..T\tag{B.2}$$
$W_1\in\mathbb R^{64\times d}$、$W_2\in\mathbb R^{k(\rho)\times64}$ —— **每个 $\rho$ 一对外层线性头**（共享同一 Transformer）。
功率归一化（每句一标量）：
$$\bar{\mathbf z}=\frac{\mathbf z}{\sqrt{\tfrac1{Tk(\rho)}\sum_{t,j}z_{t,j}^2}}\tag{B.3}$$
本实验的 7 个 $\rho$ 点：$\{1.0,0.85,0.70,0.55,0.40,0.30,0.25\}$（对应 $k=16,14,12,9,7,5,4$ 维）。

## II-B.3 信道（Fading + AWGN）

- **DeepSC 链路仿真**（测 $A(\rho)$ 用）：AWGN，逐实维方差 $\sigma_n^2=1/(2\,\mathrm{SNR})$，$\mathrm{SNR}\in\{0,5,10,15,20\}$ dB：
$$\mathbf y=\bar{\mathbf z}+\mathbf n,\qquad n_{t,j}\sim\mathcal N(0,\sigma_n^2)\tag{B.4}$$
（训练时 SNR 随机取 $[0,12]$ dB，前 25% epoch 用固定 12 dB 的 curriculum。）
- **系统级模型**（§II-A 的 V2X 信道）：快衰落 $\mathbf h_k=\sqrt{\gamma_{0,k}}\,\mathbf u_k/\|\mathbf u_k\|$（式(1)），
  加 RSMA 波束 $\mathbf W=[\mathbf w_0,\dots,\mathbf w_K]$：$\mathbf y_k=\mathbf h_k^H\sum_i\mathbf w_i s_i+n_k$。
- **必须写明的解耦**：$A(\rho)$ 是在 AWGN（无衰落、SNR 0–20 dB 平均）上测的，系统中按 SNR 平均后的常数用——
  **$A(\rho)$ 与瞬时 SINR 解耦**（不是 $A(\rho,\mathrm{SINR})$），这是简化，也是局限（见 §VI）。

## II-B.4 信道解码器（Channel Decoder）

$$\hat{\mathbf s}_t=g_\beta(\mathbf y_t)=W'_2\,\mathrm{ReLU}(W'_1\mathbf y_t+\mathbf b'_1)+\mathbf b'_2\in\mathbb R^{d}\tag{B.5}$$
$W'_1\in\mathbb R^{64\times k(\rho)}$、$W'_2\in\mathbb R^{d\times64}$，逐 $\rho$ 一对。

## II-B.5 语义解码器（Semantic Decoder）

自回归 Transformer decoder（4 层、4 头、$d_{ff}=256$），causal mask + 对 $\hat{\mathbf s}$ 的 cross-attention：
$$\mathbf U^{(0)}=\big[\mathbf E_{y_1}\sqrt d+\mathrm{PE}(1),\dots\big],\qquad
\mathbf U^{(\ell)}=\text{DecoderLayer}^{(\ell)}(\mathbf U^{(\ell-1)},\hat{\mathbf s})\tag{B.6}$$
$$p_\phi(\hat x_t\mid \hat x_{<t},\hat{\mathbf s})=\mathrm{softmax}\big(\mathbf W_o\,\mathbf U^{(4)}_t\big),\qquad \hat{\mathbf x}=\arg\max\tag{B.7}$$

## II-B.6 训练目标

对训练样本 $\mathbf x$、随机抽 $\rho$、随机抽 SNR、随机遮住解码器输入前缀（prefix dropout $p=0.35$，遮成 `<MASK>`；迫使模型用信道信息而不是纯语言模型补全）：
$$\mathcal L(\theta,\alpha,\beta,\phi)=-\sum_{t=1}^{T}\mathbb 1[x_t\ne\mathrm{PAD}]\,
\log p_\phi\big(x_t\mid x_{<t}^{\text{masked}},\hat{\mathbf s}(\rho,\mathrm{SNR})\big)\tag{B.8}$$
Adam，$lr=3\times10^{-4}$，weight decay $5\times10^{-4}$，batch 32，200 epochs；数据：Europarl/Gutenberg 清洗语料 72,208 句 → 词表截断 top-800 后 5,696 句 → 取 5,000（4,000 训练 / 1,000 测试），词表 798。

## II-B.7 $A(\rho)$ 的定义与实测

$$A(\rho)=\frac{1}{|\mathcal D_{\rm test}|}\frac{1}{|\mathcal S|}\sum_{\mathbf x\in\mathcal D_{\rm test}}\sum_{\mathrm{SNR}\in\mathcal S}
\mathrm{sim}\big(\mathbf x,\hat{\mathbf x}(\rho,\mathrm{SNR})\big),\quad \mathcal S=\{0,5,10,15,20\}\ \mathrm{dB}\tag{B.9}$$
$\mathrm{sim}$ 主指标 = 词级 unigram 匹配率（BLEU-1 简化版：$\frac{\sum_w\min(\#_w^{\rm ref},\#_w^{\rm hyp})}{|\mathbf x|}$）；
另报标准 BLEU-2/4（含 brevity penalty）与 exact match（见 `audit-14`）。

| $\rho$ | 1.00 | 0.85 | 0.70 | 0.55 | 0.40 | 0.30 | 0.25 |
|---|---:|---:|---:|---:|---:|---:|---:|
| $A(\rho)$（BLEU-1） | 0.753 | 0.740 | 0.737 | 0.717 | 0.699 | 0.657 | 0.599 |
| BLEU-4 | 0.474 | 0.450 | 0.438 | 0.407 | 0.380 | 0.323 | 0.228 |
| exact match | 0.182 | 0.168 | 0.167 | 0.144 | 0.141 | 0.109 | 0.060 |

（4× 压缩：BLEU-1 −20.4%、BLEU-4 −51.8%、exact −67.3% → **A(ρ) 的形状是度量相关的**。）
拟合：$A(\rho)=0.766\,\rho^{0.139}$（$R^2=0.88$）。

## II-B.8 接入系统级语义速率

§II-C 的语义速率把这条链的"平均精度"乘进速率：
$$c_k=\frac{A(\rho_k)\,(a_k+r_k^p)}{\rho_k}\quad\text{(精度感知口径)},\qquad
c_k=\frac{a_k+r_k^p}{\rho_k}\quad\text{(Zhao 2025 原式，(B.9) 取 }A\equiv1\text{)}$$
并强调：**$\rho_k$ 同时出现在两处**——(B.1) 的信道编码维度（$k(\rho)$）与 §II-D 的计算负载 $f(\rho)$（压缩越狠 → 编码维度越小、计算越多）。

## II-B.9 局限（写进论文）

1. **解耦**：$A(\rho)$ 是 AWGN、SNR 平均的常数，不是 $A(\rho,\mathrm{SINR})$；系统级的 $r_k^c,r_k^p$ 来自信息论高斯码字，与 (B.1)–(B.7) 的神经链路并未联合仿真。
2. **规模**：4 层 128 维 CPU 模型（1.76M 参数），非 DeepSC 原文规模；$A(1.0)=0.753$ 低于原文 ~0.85。
3. **度量**：主指标是简化 BLEU-1（无 brevity penalty）；BLEU-4/exact 下曲线更陡。
4. **语料**：Europarl/Gutenberg 通用文本（非 V2X 消息）；词表 800。
5. **信道训练**：训练 SNR∈[0,12] dB、评估 [0,20] dB；未训练衰落信道（衰落只进系统级模型）。
