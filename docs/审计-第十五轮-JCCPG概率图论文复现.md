# 第十五轮：Zhao 2024 JCCPG 概率图论文复现

> 2026-12-20 10:50。回应"至少把人家论文复现清楚"：把 Zhao 等 2024《A Joint Communication and
> Computation Design for Semantic Wireless Communication with Probability Graph》按它的方程、算法、参数逐条复现。
> 规格：`docs/学习/20-JCCPG概率图论文-复现规格.md`；代码：`code/scripts/v2x_pg_repro.py`；
> 数据：`code/results/v2x_pg_repro/results.json`。

## 一、复现了什么

| 原论文 | 复现 |
|---|---|
| 概率图四元组 (5)、压缩轮次 (18)(19) | `e_rounds(q,M)` |
| 比较负载 $l(E)$ 分段线性 (20)、Fig.7 | `l_of_E(E,q,M)`（按 Fig.7 每次省略平均代价重构，校验分段连续） |
| 时延/能耗 (17)(21)(22)(23) | `energy_at()` |
| 问题 (24)、闭式 $p^*$ (38) | `energy_at()` 中的 $p_{\text{req}}$ / $p_{\max}$ 分支 |
| Algorithm 1 | `solve_jccpg()`：枚举 $E\in[0,\lfloor\sum E_n\rfloor]$，可行取最小 |
| 基线 Traditional / Simplified JCCPG | `solve_traditional()`（E=0，不限 $p_{\max}$）/ `solve_jccpg(E_cap=E1)` |
| Fig.8–11 四个扫描 | `sweep_M` / `sweep_B` / `sweep_T` / e1-e2 拆分 |

## 二、参数：原论文给的 vs 我们补的

原论文 Table I 给了 $B=10$ MHz、$p_{\max}=30$ dBm、$h=10^{-9}$、$M=100$、$T=1$ ms、$f=1$ GHz。
**没给**：$R$、$\sigma^2$、$q_1\dots q_N$、$\tau_1$、$\tau_2$。
我们的假设（见规格 §5）：$R=256$ bit、$\sigma^2=3.981\times10^{-14}$ W（−174 dBm/Hz×10 MHz，借 [22] 的 PSD）、
$q=(0.20,0.20,0.10)$、$\tau_1=20$、$\tau_2=10^{-29}$，并做 24 组假设敏感性。

## 三、结果（Table I 默认点，M=100, B=10MHz, T=1ms）

| 方案 | $E^*$ | $l(E^*)$ | $p^*$ | $t_1$ | $t_2$ | $e_1$ | $e_2$ | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **JCCPG** | **36** | 1700 | 5.04 mW | 0.966 ms | 0.034 ms | 4.87e-6 | 3.40e-7 | **5.21e-6 J** |
| Simplified JCCPG | 20 | 100 | 5.74 mW | 0.998 ms | 0.002 ms | 5.73e-6 | 2.0e-8 | 5.75e-6 J |
| Traditional | 0 | 0 | 8.12 mW | 1.000 ms | 0 | 8.12e-6 | 0 | 8.12e-6 J |

- JCCPG 比 Traditional 省 **35.9%**，比 Simplified 省 **9.4%**；$e_1/e_2\approx14$（Fig.9 的"计算能耗远小于通信能耗"✓）。
- **vs M（Fig.8）**：M 10→120，三线都增，JCCPG 增长最慢；$M\ge70$ 起 JCCPG < Simplified < Traditional
  （M=100：5.21 / 5.75 / 8.12e-6；M=120：1.44 / 1.56 / 2.36e-5）。
- **vs B（Fig.10）**：B 6→20 MHz 都降；B 大时趋同（B=20M：4.59e-7 vs 5.30e-7）；B 小时 JCCPG 优势大（6MHz：1.20e-4 vs 2.84e-4）。
- **vs T（Fig.11）**：T 小 JCCPG 优势大；T 大三者收敛（T≥30 ms 时 $E^*=0$ 三者相等）。
- **假设敏感性**（24 组：q 4 种 × τ1 3 值 × τ2 2 值）：**JCCPG ≤ Simplified ≤ Traditional 始终成立**；
  当 τ1=20、τ2=1e-29 时 $E^*=36>E_1=20$（JCCPG 严格优）；τ1=40 时 $E^*=E_1$（两者相等）。
  → 排序方向稳；"JCCPG 比 Simplified 好多少"取决于未给的 τ1/τ2/q。

**结论：定性趋势与 Fig.8–11 一致**（JCCPG 最省、优势在通信差/时延紧/数据大时明显），量级 $10^{-6}$–$10^{-5}$ J 同量级；
**不能逐点对数字**——因为 $R,\sigma^2,q_n,\tau_1,\tau_2$ 原论文没给数值。

## 四、复现中发现的原论文问题

1. 四个物理参数没给数值 → 只能定性对齐。
2. Algorithm 1 的 (28) 分支（$p_{\max}$ 仍不满足时延约束）原文仍计入 $F(p,E)$；我们按可行性跳过。
3. 式 (20) 文本提取有乱码 → 按 Fig.7 的"每次省略平均代价"重构，并校验分段连续。
4. $E$ 的域应是 $[0,\sum_n E_n]$（只考虑前 $N$ 轮），而 Algorithm 1 写 $E=0:M$。
5. "Traditional" 的定义是文字描述（"same total delay, without considering $p_{\max}$"）→ 按 $E=0$+式(38) 不限 $p_{\max}$ 实现。

## 五、与我们的 f(ρ) 的桥（诚实说）

- Zhao 2024 的压缩比是比特口径 $\rho_{\text{comm}}=(3M-E)/(3M)=1-E/(3M)\in[0.84,1]$（我们的 $E\le48$）；
- Zhao 2025 的 $f(\rho)$（断点 1/.7/.4/.25、斜率 −1/−3/−6）是另一套参数化、原文无推导；
- 因此**不能直接拿 $l(E)$ 当我们的 $f(\rho)$**；能借的是"分段线性负载来自概率图轮次比较"这个建模范式。
  下一步要补的是：用三元组/词数定义 $\rho$，按同样推导推出 3 段 $f(\rho)$（这才是"把 f(ρ) 的由来写出来"）。
