# 08-SCA波束优化：Zhao 2025 §III-B/§III-C 原文精读与实现规格

> 对象：Zhao et al., *Compression Ratio Allocation for Probabilistic Semantic Communication With RSMA*, IEEE TCOM 73(9), 2025（DOI 10.1109/TCOMM.2025.3548689）。证据：`envs/tmp/pdftext/Zhao2025_CR_RSMA.txt`（下称 L 行号）与 `code/src/zhao.py`、`code/src/zhao_beam.py`。本文件只写精读与实现规格，未改代码、未 commit。

**一句话结论**：式 (29) 是固定 $\rho$ 后对 $(a,W)$ 的联合非凸子问题；原文引入速率上界变量、SINR/干扰松弛变量，并用一阶 Taylor（式 (31)–(42)）构造凸内近似 (43)，由 Algorithm 2 迭代；Algorithm 3 再与 Algorithm 1 的贪婪 $\rho$ 交替。原文只证明目标非降且**明确是次优解**（L1090–1115、L1144–1149）。我们没有实现它；`zhao_beam.py` 的 torch/Adam 是同一固定 $\rho$ 子问题的另一种数值解法，不能称“等效 SCA”。

## 1. 变量、约束与对应关系

固定 $\rho$ 后，计算功耗 $P_{\rm comp}=p_0\sum_k f(\rho_k)$ 为常数（式 (30)，L894–904），发射预算为 $P^{\max}-P_{\rm comp}$。

| 符号 | 含义与作用 | 对应原约束 / 在 (43) 中 |
|---|---|---|
| $a_k$ | 公共消息分给用户 $k$ 的速率；目标系数 $1/\rho_k$ | (12b)(12c)(12e)；仍是 (43) 的优化变量 |
| $W=[w_0;w_1;\dots;w_K]$ | $w_0$ 公共波束、$w_k$ 私有波束，$w_k\in\mathbb C^M$ | (12a) 及 (4)(5)；仍是 (43) 的优化变量 |
| $\hat r_k^c,\hat r_k^p$ | 式 (31) 引入的公共/私有速率上界辅助变量 | $\hat r^c$ 对应 (12b)，$\hat r^p$ 对应目标与 (12e)；在 (43) 中被消去 |
| $\gamma_k$ | 私有流 SINR 下界松弛，$r_k^p\ge B\log_2(1+\gamma_k)$ | 对应 (12e)、目标；(32)–(37) |
| $\alpha_k$ | 私有流干扰加噪声上界：$\sum_{i\ne k}|h_k^Hw_i|^2+\sigma^2\le\alpha_k$ | 对应 (12e)、目标；(33)(34)(36)(37) |
| $\delta_k$ | 公共流 SINR 下界松弛，$r_k^c\ge B\log_2(1+\delta_k)$ | 对应 (12b)；(38)–(42) |
| $\beta_k$ | 公共流干扰加噪声上界：$\sum_{i=1}^K|h_k^Hw_i|^2+\sigma^2\le\beta_k$ | 对应 (12b)；(39)(40)(42) |

**约束链**：(12a) $\to$ (29a) $\to$ (31a) $\to$ (43a)；(12b) $\to$ (29b) $\to$ (31b)+(31e) $\to$ (43b)+(40)(42)（经 $\delta_k,\beta_k$）；(12c) $\to$ (29c) $\to$ (31c) $\to$ (43e)；(12d) 不在 (43)，由 Algorithm 1 的压缩比子问题处理；(12e) $\to$ (29d) $\to$ (31d)+(31f) $\to$ (43c)+(34)(37)（经 $\gamma_k,\alpha_k$）。

**非凸点**：(29) 的目标、(29b) 的 $\min_k r_k^c$、(29d) 均非凸；等价改写后的 (31e)(31f) 也是 log/SINR 分式非凸约束；(33)(39) 是双线性乘积，非凸；(34)(40) 本身是凸二次干扰上界。原文**没有**用 $t_k,s_k$、拉格朗日对偶或 McCormick 包络，也没有“二次变换”；它只用了速率上界变量、非负松弛变量和上一迭代点的一阶 Taylor（L959–1032）。

## 2. 式 (32)–(43) 逐式

### 2.1 私有流：(32)–(37)

$$
\hat r_k^p\le B\log_2(1+\gamma_k),\tag{32}
$$
$$
|h_k^Hw_k|^2\ge\gamma_k\alpha_k,\tag{33}
$$
$$
\sum_{i=1,i\ne k}^{K}|h_k^Hw_i|^2+\sigma^2\le\alpha_k,\tag{34}
$$
$$
\Re(h_k^Hw_k)\ge\sqrt{\gamma_k\alpha_k}.\tag{35}
$$
(35) 的依据是私有波束 $w_k$ 可单独调相位，使 $h_k^Hw_k$ 为实数（L965–971）。$\sqrt{\gamma_k\alpha_k}$ 在 $(\gamma_k^{(i)},\alpha_k^{(i)})$ 处的一阶 Taylor 为

$$
\sqrt{\gamma_k\alpha_k}\approx
\sqrt{\gamma_k^{(i)}\alpha_k^{(i)}}
+\frac12\sqrt{\frac{\gamma_k^{(i)}}{\alpha_k^{(i)}}}(\alpha_k-\alpha_k^{(i)})
+\frac12\sqrt{\frac{\alpha_k^{(i)}}{\gamma_k^{(i)}}}(\gamma_k-\gamma_k^{(i)}),\tag{36}
$$
代入 (35) 得凸约束

$$
\Re(h_k^Hw_k)\ge
\sqrt{\gamma_k^{(i)}\alpha_k^{(i)}}
+\frac12\sqrt{\frac{\gamma_k^{(i)}}{\alpha_k^{(i)}}}(\alpha_k-\alpha_k^{(i)})
+\frac12\sqrt{\frac{\alpha_k^{(i)}}{\gamma_k^{(i)}}}(\gamma_k-\gamma_k^{(i)}).\tag{37}
$$

注意方向：$\sqrt{\gamma\alpha}$ 关于 $(\gamma,\alpha)$ 是**凹**的，一阶 Taylor 是它的**上界**；用切线替换右端得到的是更紧的保守约束，不是普通“近似”。在 $(\gamma^{(i)},\alpha^{(i)})$ 处取等；只要初值满足 (33)–(35)，当前点对 (37) 可行。式 (37) 是仿射约束，故凸（L983–1001）。

### 2.2 公共流：(38)–(42)

$$
\hat r_k^c\le B\log_2(1+\delta_k),\tag{38}
$$
$$
|h_k^Hw_0|^2\ge\delta_k\beta_k,\tag{39}
$$
$$
\sum_{i=1}^{K}|h_k^Hw_i|^2+\sigma^2\le\beta_k.\tag{40}
$$
$w_0$ 对所有用户共用，不能像私有波束那样逐用户调相位，故不能把 (39) 写成“实部 $\ge\sqrt{\delta_k\beta_k}$”（L1008–1010）。原文先用恒等式

$$
|h_k^Hw_0|^2\ge\frac14\big[(\delta_k+\beta_k)^2-(\delta_k-\beta_k)^2\big]\tag{41}
$$
（等价于 (39)），再对 (41) 两边做一阶 Taylor，得

$$
2\Re\!\big((h_k^Hw_0^{(i)})^*h_k^Hw_0\big)-|h_k^Hw_0^{(i)}|^2
\ge\frac14\Big[(\delta_k+\beta_k)^2
-2(\delta_k^{(i)}-\beta_k^{(i)})(\delta_k-\beta_k)
+(\delta_k^{(i)}-\beta_k^{(i)})^2\Big].\tag{42}
$$

**推导与实现要点**：把 (41) 移项为 $|h_k^Hw_0|^2+(\delta_k-\beta_k)^2/4\ge(\delta_k+\beta_k)^2/4$；左端两个凸项分别在 $w_0^{(i)}$、$(\delta_k^{(i)}-\beta_k^{(i)})$ 处取切线**下界**，右端保持凸平方，即得 (42)。左端是 $w_0$ 的仿射函数，右端是 $(\delta,\beta)$ 的凸二次函数，故 (42) 是凸约束（仿射 $\ge$ 凸）。当前点处左端等于 $|h_k^Hw_0^{(i)}|^2$，右端等于 $\delta_k^{(i)}\beta_k^{(i)}$，取等。**⚠ 文本抽取的 (42)（L1026–1030）中间项前未见系数 2；按一阶 Taylor 必须为 $-2(\delta_k^{(i)}-\beta_k^{(i)})(\delta_k-\beta_k)$，否则当前点不满足 (42)，SCA 会失去可行性与单调性。实现按带 2 写，并对照 PDF 核实。**

### 2.3 凸问题 (43)

$$
\begin{aligned}
\max_{a,W,\alpha,\beta,\gamma,\delta}\quad
& \sum_{k=1}^{K}\frac{1}{\rho_k}\big[a_k+B\log_2(1+\gamma_k)\big]\\
\text{s.t.}\quad
& \sum_{k=0}^{K}\|w_k\|^2\le P^{\max}-P_{\rm comp}, &&(43a)\\
& \sum_{k=1}^{K}a_k\le B\log_2(1+\delta_k),\quad\forall k, &&(43b)\\
& \frac{1}{\rho_k}\big[a_k+B\log_2(1+\gamma_k)\big]\ge c_k^{\min},\quad\forall k, &&(43c)\\
& (34),(37),(40),(42), &&(43d)\\
& a_k,\alpha_k,\beta_k,\gamma_k,\delta_k\ge0,\quad\forall k. &&(43e)
\end{aligned}
$$

(43) 是凸问题：目标为凹； (43a) 凸二次；(43b) 仿射 $\le$ 凹；(43c) 凹 $\ge$ 常数；(43d) 中 (34)(40) 为凸二次、(37) 仿射、(42) 仿射 $\ge$ 凸二次；(43e) 为界。**变量只有 $a,W,\alpha,\beta,\gamma,\delta$；$\rho$ 固定；$W^{(i)},\alpha^{(i)},\beta^{(i)},\gamma^{(i)},\delta^{(i)}$ 是上一迭代常数。** $\hat r^c,\hat r^p$ 已消去。解出 (43) 后应回到 (4)(5) 精确重算 $r_k^c,r_k^p$、$\sum c_k$ 与可行性；(43) 的目标是原目标的保守下界，早期迭代不一定等于精确值。固定 $W$ 时 $a$ 有闭式最优（先满足 $a_k^{\rm lo}=[c_{\min}\rho_k-r_k^p]_+$，余额给 $1/\rho_k$ 最大者），可在 SCA 后作为后处理；但原文把 $a$ 留在 (43) 中优化，闭式解依赖精确 $r_k^p,r_0^c$，直接替换会丢掉它与 $\gamma_k,\delta_k$ 的耦合，不能声称仍逐字等价于 (43)。

## 3. Algorithm 2 与 Algorithm 3

**Algorithm 2（L1062–1073）** 输入：固定 $\rho$、信道 $h$、$B,\sigma^2,P_{\max},P_{\rm comp},c_{\min}$ 及初值 $W^{(0)},\alpha^{(0)},\beta^{(0)},\gamma^{(0)},\delta^{(0)}$；置 $i=0$。repeat：用上一迭代点线性化 (37)(42)，解凸问题 (43)；$i\leftarrow i+1$；以 (43) 最优解更新 $W^{(i)},\alpha^{(i)},\beta^{(i)},\gamma^{(i)},\delta^{(i)}$。until (43) 目标收敛。输出：$a,W$。注意 $a^{(0)}$ 未列入初值（$a$ 直接在 (43) 中优化）；原文未给初值、容差、最大迭代。

**Algorithm 3（L1078–1089）** 输入/初始化：$a^{(0)},W^{(0)},\rho^{(0)}$，$j=0$。repeat：① 固定 $a^{(j)},W^{(j)}$，解压缩比子问题——先解 (18) 的 0–1 定段问题得到 $D_k$（L739–745），按 (23) 初始化 $\rho$，按 $R_k=a_k+r_k^p$ 降序（式 (21)(22)），再按 (24)(26) 逐用户贪婪更新（Algorithm 1，L853–860），得 $\rho^{(j+1)}$；② 固定 $\rho^{(j+1)}$，用 Algorithm 2 得 $a^{(j+1)},W^{(j+1)}$；$j\leftarrow j+1$。until 式 (12) 目标收敛。输出：$a,W,\rho$。

**原文空白**：Algorithm 1 的摘要未写 (18) 的 0–1 求解；Alg 2/3 未给初值、容差、最大迭代。式 (44)（L1093–1115）只给目标非降且有界的收敛论证；原文明确称 Algorithm 3 是次优解（L1144–1149），且未报告 SCA 收敛曲线或运行时间。工程上建议：初值用 MRT 或上一轮解热启动，监控**精确目标**；若某步不升或不可行则回退；取 $E\le10$、每轮 SCA 至相对变化 $<10^{-4}$（这些是本文建议，不是原文数值）。

## 4. CVXPY 实现、变量数与复杂度

当前项目解释器（`E:\Anaconda\python.exe`）有 numpy 1.26.4、scipy 1.15.2、torch 2.11.0+cpu，**没有 cvxpy/cvxopt**。要复现 (43)，首选安装 `cvxpy`（Clarabel/SCS 后端）；不建议用 `scipy.optimize` 直接解 (43)（SLSQP/trust-constr 不利用凸结构，易失败，仅可调试）；`cvxopt` 需手工把 (34)(40)(42) 写成 SOCP/QCQP，本机也未装。CVXPY 可直接写复变量；若不接受，拆 $w_k=u_k+jv_k$ 按 $|z|^2=\Re^2+\Im^2$ 展开。

```python
import cvxpy as cp, numpy as np
# 常量: h(K,M), rho(K), B, sigma2, Pmax, Pcomp, cmin; 上一迭代点 w_prev, a_p, b_p, g_p, d_p
K, M = h.shape
w = [cp.Variable(M, complex=True) for _ in range(K+1)]   # w[0] 公共, w[k+1] 私有
a = cp.Variable(K, nonneg=True)
alpha, beta, gamma, delta = [cp.Variable(K, nonneg=True) for _ in range(4)]
L = np.log(2.0)
obj = cp.Maximize(cp.sum(cp.multiply(1/rho, a + (B/L)*cp.log(1+gamma))))
cons = [cp.sum(sum(cp.sum_squares(wi) for wi in w)) <= Pmax - Pcomp]  # (43a)
for k in range(K):
    I_p = sum(cp.square(cp.abs(h[k].conj() @ w[i])) for i in range(1,K+1) if i != k+1)
    I_c = sum(cp.square(cp.abs(h[k].conj() @ w[i])) for i in range(1,K+1))
    cons += [I_p + sigma2 <= alpha[k], I_c + sigma2 <= beta[k]]       # (34),(40)
    g0, a0 = g_p[k], a_p[k]
    cons += [cp.real(h[k].conj() @ w[k+1]) >=
             np.sqrt(g0*a0) + 0.5*np.sqrt(g0/a0)*(alpha[k]-a0)
             + 0.5*np.sqrt(a0/g0)*(gamma[k]-g0)]                       # (37)
    z0 = h[k].conj() @ w_prev[0]; v0 = d_p[k] - b_p[k]
    lhs = 2*cp.real(np.conj(z0)*(h[k].conj() @ w[0])) - abs(z0)**2
    rhs = 0.25*((delta[k]+beta[k])**2 - 2*v0*(delta[k]-beta[k]) + v0**2)
    cons += [lhs >= rhs]                                               # (42)
    cons += [cp.sum(a) <= (B/L)*cp.log(1+delta[k]),
             (a[k] + (B/L)*cp.log(1+gamma[k]))/rho[k] >= cmin[k]]     # (43b),(43c)
prob = cp.Problem(obj, cons)
prob.solve(solver="CLARABEL")   # 先 assert prob.is_dcp()
```

（本机未装 cvxpy，上段为按 (43) 写的骨架、尚未运行；装后先 `is_dcp()` 并用小算例核对。）**初值**（原文未给，按可行点构造）：$W^{(0)}$ 取 MRT 等功率；精确算 $I_k^p=\sum_{i\ne k}|h_k^Hw_i|^2+\sigma^2$、$I_k^c=\sum_{i=1}^K|h_k^Hw_i|^2+\sigma^2$，令 $\alpha_k^{(0)}=I_k^p$、$\beta_k^{(0)}=I_k^c$、$\gamma_k^{(0)}=|h_k^Hw_k|^2/I_k^p$、$\delta_k^{(0)}=|h_k^Hw_0|^2/I_k^c$（不足 $\varepsilon>0$ 时加小量），并用闭式 $a$；则初值对 (43) 可行（(33)(34)(39)(40) 取等）。也可用 `zhao_beam` 的 W-opt 解热启动，但必须重算松弛。

**变量数**：按原文口径（每个复波束算一个变量）$U_1=5K+(K+1)M$；若按实标量拆开，$W$ 有 $2(K+1)M$ 个实变量，总实变量 $5K+2(K+1)M$。约束数 $U_2=11K+1$：1 个 (43a) + 6K 个显式不等式 (43b)(43c)(34)(37)(40)(42) + 5K 个非负约束 (43e)。（L1122–1124）

| 量 | 原文 $K=4,M=8$ | 本文 $K=8,M=4$ |
|---|---:|---:|
| $U_1=5K+(K+1)M$ | 60 | 76 |
| 实变量 $5K+2(K+1)M$ | 100 | 112 |
| $U_2=11K+1$ | 45 | 89 |
| $U_1^2U_2$（每解一次 (43)） | $1.62\times10^5$ | $5.14\times10^5$ |
| $K^3M^2$ | 4096 | 8192 |
| 每外层迭代 $O(TK^3M^2)$，$T=O(\sqrt K\log_2(1/\varepsilon))$ | $8192\log_2(1/\varepsilon)$ | $2.32\times10^4\log_2(1/\varepsilon)$ |

原文：每解一次 (43) 为 $O(U_1^2U_2)$；$T=O(\sqrt K\log_2(1/\varepsilon))$；Algorithm 2 总 $O(TK^3M^2)=O(K^{3.5}M^2\log_2(1/\varepsilon))$；Algorithm 3 再乘 $E$（L1116–1141）。本文相对原文：$U_1^2U_2$ 约 $3.17\times$，$K^3M^2$ 为 $2\times$，$T$ 为 $1.414\times$，故每外层迭代约 $2.83\times$；$K=8$、$\varepsilon=10^{-3}$ 时 $T\approx28$。实际耗时取决于求解器与 CVXPY 开销，原文和本仓库均未实测 SCA 时间，不应编造毫秒数。

## 5. 我们的现状：W 数值优化 ≠ SCA（Q1 与答辩口径）

- `zhao.py`：固定 MRT 等功率、无 $W$ 变量（L18–20）；`rsma_rates` 用标量 $\gamma_0$ 与 $1/M$ 干扰期望（L95–104）；`optimal_a` 是固定 $W$ 的闭式 $a$（L153–163）；`greedy_rho` 是本文整理的贪婪 $\rho$（L115–150）；`solve` 只在 $a$ 与 $\rho$ 间交替（L191–212），`solve_coord` 是 $\rho$ 网格坐标搜索（L214–243）。**没有 (43)，没有 SCA。**
- `zhao_beam.py`：有完整 $h$（L99–121）、精确速率评估（L127–138）与 torch 多起点 Adam（L326–486）。它固定 $\rho$，变量是 $W$ 的实/虚部，目标直接是精确 $\sum c_k$，可行域含预算归一化（L361–362、L400–401）、$c_{\min}$ 罚项（L377–385）；$a$ 不是 Adam 变量而用闭式最优——对固定 $W$，$a$ 子问题本就是线性规划；当 (43) 中的 $\gamma_k,\delta_k$ 取到精确 SINR 时，它与 (43) 的 $a$ 子问题一致。`optimize_rho_coord`（L492–597）只在外层对 $\rho$ 做 7 点坐标网格搜索，不是 Algorithm 1/(18)，也不交替算法 2。
- 已有数字（`code/scripts/zhao_beam_full.py` L11–19；`code/results/zhao_beam_K8_full/summary.csv`）：480 步全协议、固定 $\rho$ 来自 `solve_coord(gamma0, rho_c=0.2)`、4 起点×300 步 Adam；MRT 标量式 97.06 Mbps → W-opt **373.44 Mbps**（均值比 3.848×，480/480 步提升，配对差 $+276.38\pm118.27$ Mbps；可行与 $c_{\min}$ 均 480/480；平均 0.579 s/步）。**这是 W-opt 相对 MRT 的增益，不是相对 SCA；且 W-opt 把公共功率压到 5.4%–7.8%、弱用户压到 $c_{\min}$ 边界，只是 $\sum c_k$ 最大。** 该 97.06 是直接标量式，与主表 Ref+ 的 85.22e6 口径不同，不能混比。

| 维度 | 原文 (43)/Algorithm 2–3 | 本仓库 W-opt |
|---|---|---|
| 子问题 | Alg 2 联合优化 $a,W,\alpha,\beta,\gamma,\delta$；Alg 3 与 Alg 1 交替 $\rho$ | 仅固定 $\rho$ 的 $W$；$a$ 闭式；$\rho$ 固定或坐标网格 |
| 目标 | (43) 中用 $\gamma,\delta$ 表示的速率下界，逐步收紧 | 精确 $\sum c_k$ |
| 方法 | 一阶 Taylor 凸内近似，每步解 (43) | 非凸精确目标 + 多起点 Adam + 罚项 |
| 保证 | 凸松弛可行，原文称 Alg 3 次优；无 SCA 实测数据 | 无收敛/最优性保证；逐点可行性检查 |
| 输出 | $a,W$（及中间松弛） | $W$（$a$ 闭式） |

**Q1 回答**：目前**无法定量**。原文没有 SCA 与 Adam 的对比；本仓库也没有任何 (43) 的 SCA 结果，所以“SCA 与 W 数值优化差多少”没有数据。两者关系只能说：W-opt 直接最大化精确非凸目标，SCA 迭代求解逐次收紧的凸内近似；两者都可能停在不同的局部点，W-opt 在某个可行点上给出精确目标值，SCA 每步的凸目标是精确目标的保守下界（收敛时线性化趋紧）。既不能断言 W-opt 达到 SCA，也不能断言其更好；要回答 Q1，必须补同 $h$、同 $\rho$、同预算的 SCA 与 W-opt 对照。

**建议的答辩口径（可直接用）**：

> 本文沿用 Zhao (2025) 式 (2)–(12) 的系统模型与问题，但**未复现**其 §III-B 的 SCA（式 (31)–(43)、Algorithm 2）及 Algorithm 3 的联合交替。主线把 W 固定为 MRT 等功率；本文 W 数值优化一节是在完整 CSI、固定 ρ 下，对式 (29) 子问题的**另一种数值求解**（精确目标、torch 自动微分、多起点 Adam、a 用闭式最优），不是 SCA 的等效实现，也不宣称达到原文 Algorithm 2 的解、收敛性或复杂度。原文未给 SCA 初值/容差/数值结果，且本文 K=8、M=4、V2X 信道与参数均不同于原文 K=4、M=8；因此只做同问题结构下的内部比较，SCA 与 W 数值优化的差距（Q1）目前未测量。

**不要写**：“照抄原文算法”“复现 Zhao 的 SCA”“W-opt 即 Algorithm 2”“达到/超过 SCA”“与 SCA 等效”“仅差 X%”。

## 6. 最小可复现 SCA 清单与 30 分钟降级版

**最小 SCA（固定 $\rho$，Algorithm 2）**：① 备齐 $h,\sigma^2,B,P_{\max},P_{\rm comp},c_{\min}$，检查 $P_{\rm comp}<P_{\max}$；② 用 MRT 等功率构造 $W^{(0)}$（或 W-opt 热启动），按精确干扰算 $\alpha^{(0)},\beta^{(0)},\gamma^{(0)},\delta^{(0)}$，保证 $>0$，用闭式 $a$ 并验证初始点可行；③ 按 §4 建立 (43)，先 `assert prob.is_dcp()`，用 Clarabel 求解；④ 解后更新 $W,a$ 与四个松弛变量，回代 (4)(5) 精确算 $\sum c_k$、功率、$c_{\min}$，建议用精确速率重算闭式 $a$ 作后处理；⑤ 停止：精确目标相对变化 $<10^{-4}$ 连续 2–3 轮，或 20–30 轮；若目标下降/不可行则回退上一可行点；⑥ 外层 Algorithm 3：Algorithm 1（含 (18) 定段）与 Algorithm 2 交替，$E\le10$，监控式 (12) 精确目标；⑦ 同 $h$、同 $\rho$ 对比 MRT、W-opt、SCA，报目标、迭代数、时长、可行率；若 SCA 低于 W-opt，如实报告“SCA 局部次优”，不是 bug。

**30 分钟降级版（不写 SCA）**：直接用现有 `zhao_beam.optimize_rho_coord`：固定 $\rho$ 的 torch Adam W 优化（多起点、预算归一化、$c_{\min}$ 罚）+ $a$ 闭式 + $\rho\in\{1,.85,.70,.55,.40,.30,.25\}$ 坐标搜索。与原文差别：$\rho$ 只做坐标网格，不按 Algorithm 1/(18)(24)(26)；$W$ 用精确目标 Adam，不是 (43) 的凸内近似；没有 $\alpha,\beta,\gamma,\delta$，没有 Taylor、没有收敛与复杂度保证；$a$ 为闭式而非 (43) 中的变量。论文中只能叫“**W 数值优化 + 闭式 a + ρ 坐标搜索的数值参照（非 SCA）**”，不能叫 Algorithm 2/3 复现。

## 7. 原文没写 / 待核实

1. Algorithm 2 未给 $W,\alpha,\beta,\gamma,\delta$ 初值，也未列 $a^{(0)}$；Algorithm 3 未给 $a,W,\rho$ 初值；收敛容差、最大迭代均未给。2. Algorithm 1 摘要 L853–860 未写 (18) 的 0–1 定段；正文 L739–745 才说先解 (18)。3. 无 SCA 收敛曲线、运行时间、数值结果或求解器名称；只给 $O(\cdot)$ 复杂度。4. (42) 抽取文本中间项缺系数 2（见 §2.2），需 PDF 核实，实现按 2。5. 仿真 $K=4,M=8$（L1152–1153）；$p_0,D,A_d,B_d,C_d,\rho_{\min},c_{\min}$ 未在本文给出，写“same as [23]”（L1158–1159）；本文 $K=8,M=4$ 及所有参数为本文设定，不可称原文参数。6. 原文未出现 $t_k,s_k$、拉格朗日对偶或 McCormick，SCA 仅为凸内近似；Algorithm 3 只保证目标非降且明确次优（L1144–1149）。
