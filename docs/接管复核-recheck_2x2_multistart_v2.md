# 接管复核：对称 RZF/随机多初值 + 轻载 8 天线修正

> 2026-12-20 13:47，DeepSeek 接手 `docs/gemini交接文档13.md` 后。  
> 脚本：`code/scripts/recheck_2x2_multistart_v2.py`  
> 结果：`code/results/recheck_2x2_multistart_v2/summary.json`、`rows.csv`  
> 备查：`summary_maxiter200.json`、`rows_maxiter200.csv`（把 max_iter 从 200 提到 600 前）

## 一、为什么必须重做

### 1. `recheck_2x2_multistart.py` 的 warm-start 串状态

上一版在整个 process 内复用同一个 `RSMASCAProblem` / `SDMASCAProblem`，而
`_BaseSCAProblem.solve()` 首次 `solve(warm_start=True)`，`set_params()` 不重置优化
变量值。因此一个 seed / rho_c 的“独立起点”会继承上一个求解留下的变量值：
- 同一顺序重跑整格可以逐位复现（我复跑旧 `exp_2x2` 的过载 η=.30 格，均值
  1471.0033 等完全一致）；
- 单独新起一个 Problem 或改变起点顺序就会变（seed 3015 的 η=.60 原为
  416.06，独立求解曾得 416.7；η=.30 曾从 415.82 变到 534.5）。

因此上一版 `recheck_2x2_multistart` 的“多初值”并非真正独立；其 1520.2/1480.3
与 1.0754/1.1230 已作废。

### 2. `exp_2x2_pgf_eta.py` 的轻载臂 3 dB 错配（待重跑）

`V2XChannel.snr_linear()` 的 `beam_gain = self.n_ant` 已把 n_ant 的相干合并增益
算进 gamma0。原脚本只把 `ZhaoParams.M` / `make_channel(..., M=8)` 设成 8，却仍
从 `configs/v2x_los.yaml` 的 `scenario.n_antennas: 4` 的 `env.channel` 取 gamma0。
实测同一 seed 将 cfg 副本的 `n_antennas` 改为 8 后，平均 gamma0 正好 ×2.0（+3.01 dB）。

**后果**：原 2×2 表的轻载 `(4,8)` 两行（RSMA 1862.1/1734.3、SDMA 1864.3/1735.3、
R/S .9989/.9994 等）不可作为 M=8 结果引用，直到按臂重跑。该问题不影响过载
`(8,4)`（其 M=4，与 cfg 一致），也不影响本文件的过载复核。

## 二、修正版协议

- K=8, M=4; V2X-LOS；ρ 固定 0.25；η_max∈{.30,.60}；每个 η 24 个 seed（3000..3023）。
- p0 = η_max Pmax / (K f_PG(ρmin)) = 0.016094 / 0.032189（Pmax=1, f_PG(.25)=2.33）。
- cmin=5e6 bps；SCA max_iter=600（统一上限，200 时 5 个最佳 RSMA 起点未收敛）、
  tol=1e-4、patience=2、margin_bps=1000、cmin_margin=200、solver_tol=1e-6。
- **每个起点 new `RSMASCAProblem` / `SDMASCAProblem`**；同一次 SCA 内仍可 warm-start。
- RSMA/NonSem 各 6 起点：
  - 3 个 MRT 全功率：`rho_c ∈ {.01,.20,.40}`；
  - 3 个 RZF 私有流 + MRT 公共流：同一组 `rho_c`；私有流用 H^H(HH^H+0.01·tr(HH^H)/K·I)^-1 的行归一方向，按 (1-rho_c)Ptx 定标，公共波束按 evaluate_W 从 K 个 MRT 目标选最佳。
- SDMA 6 起点：MRT 1 + RZF 1（与上一版同公式、同 reg）+ 随机复高斯归一化 W 4。
- 候选选择：先可行，再最大 sum_c_mbps。

## 三、结果（24 seed/格；括号内为均值 [bootstrap 95% CI]）

| 格 | RSMA 均值/中位/最小 (Mbps) | SDMA 均值/中位/最小 | R/S 均值 [95% CI] | R>S | 配对差 Mbps [95% CI] | p_c 均值 |
|---|---:|---:|---:|---:|---:|---:|
| η=.30 (8,4) | **1739.8 / 1720.9 / 1434.8** | 1467.8 / 1510.8 / 1223.7 | **1.1892** [1.1528, 1.2231] | 24/24 | **+272.1** [223.0, 316.5] | 24.7% |
| η=.60 (8,4) | **1627.5 / 1601.6 / 1370.8** | 1371.1 / 1414.2 / 1127.5 | **1.1913** [1.1557, 1.2244] | 24/24 | **+256.4** [210.3, 296.3] | 24.5% |

- 可行率 `RSMA/SDMA/NonSem = 1.0/1.0/1.0`；**每个 seed 的最佳 RSMA、SDMA 起点均
  converged=True**。全部起点（含非最佳）的 RSMA 收敛率 93.1%/96.5%，SDMA 98.6%/98.6%。
- 原先 ≤524 Mbps 的 RSMA 尾部被 RZF 私有流初值消除；RZF-best > MRT-best 的
  seed 数为 η=.30:17/24，η=.60:14/24。
- **但不能再说“RZF 抬高了 SDMA 均值”**：在独立 Problem 下，SDMA 的 MRT-only 均值
  是 1381.6/1287.8，RZF-only 是 1348.0/1256.9（虽然 RZF 在 13/24 seed 胜过 MRT）。
  SDMA 的抬升来自额外随机起点：随机起点 best 为 1441.9/1345.3；取 6 起点 best
  后为 1467.8/1371.1（best kind: MRT 5/RZF 7/rand 12，MRT 5/RZF 6/rand 13）。
- NonSem 的初始六起点版本仍停在 84/87 Mbps 的小分母（均值 315.9/306.2），
  R/NS 均值 6.385/6.143 是假象；补入 SDMA 起点后的最终结果见第六节。

## 四、能说什么、不能说什么

- 能说：在 (K=8,M=4)、ρ=.25 的过载点、η=.30/.60 两档，在“每 seed 6 个独立起点”
  这一更充分的共同预算下，RSMA 仍高于 SDMA（24/24，CI>1）；RSMA 的极小值是
  1434.8/1370.8，不再有 416 尾部。
- 不能说：K>M 的因果已被证明（还缺完整的 (4,4)/(8,8) 等 K×M 对照）。NonSem 修补后
  R/NS=5.257/5.097（中位数5.138/4.850），但最佳 NonSem 仍有 3/24、4/24 未收敛，先别拔高。

## 五、轻载 (4,8) 的 n_ant 修正后结果

脚本 `code/scripts/recheck_2x2_multistart_light_v2.py` 把 cfg 副本的
`scenario.n_antennas` 设成 M=8，协议与过载 v2 相同（rho=.25，24 seeds，max_iter=600，
每方法 6 个独立 Problem 起点）。结果在 `code/results/recheck_2x2_multistart_light_v2/`。

| η_max | RSMA 均值 | SDMA 均值 | R/S 均值 [95% CI] | R>S | 配对差 (Mbps) | p_c | NonSem |
|---:|---:|---:|---:|---:|---:|---:|---:|
| .30 | 2024.18 | 2024.24 | .999973 [.999956,.999986] | 0/24 | −0.055 | .024% | 518.7 |
| .60 | 1895.10 | 1895.14 | .999977 [.999963,.999988] | 0/24 | −0.044 | .020% | 509.5 |

- 修正前的老轻载表（1862.1/1734.3 等）作废：修正后绝对吞吐从 1862→2024、1734→1895 Mbps。
- 可行率全 1.0、每 seed 最佳 RSMA/SDMA 起点全收敛；NonSem 平均 518.7/509.5，24/24 采用
  rho=1 的 SDMA 起点、最佳汇聚率 1.0，全起点收敛率 97.0%/97.6%（加上 SDMA 起点后）。
- **应写“打平”，不能写“SDMA 赢”**：差 0.055/0.044 Mbps（<0.003%），CI 略低于 1
  仅因配对 bootstrap 精度高。RSMA 的 24/24 最佳起点都是 MRT，p_c≈0.02%，几乎退化为
  SDMA；1-layer RSMA 理论上包含 SDMA（p_c=0），当前 SCA 未完全落到端点。如需要严格
  达到理论下界 ≥ SDMA，只需把 SDMA 的解作为 RSMA 的 p_c=0 候选（或补 p_c=0 起点）。
- **这补上了原 2×2 对照的缺口**：η=.30 轻载 R/S .999973 vs 过载 1.1892；η=.60 轻载
  .999977 vs 过载 1.1913，方向与旧表一致，但绝对数和 CI 已更新。
- 下一步：旧 v3 的 SDMA 多初值复核 → f_PG+eta 相图（过载 NonSem 尾部见第六节）。

## 六、NonSem 漏掉的结构性起点（14:03）

过载 NonSem 在 seed3006/3015 的六个 MRT/RZF 起点都停在 84/87 Mbps。校验发现：
1) 这两个 seed 的 g0 均值反而在 24 个 seed 中最高（154k/124k），不是弱信道；
2) 同一 rho=1 的标准 SDMA-SCA（MRT 起点）可得 **307.28/278.23 Mbps**（可行且收敛）；
3) 把该 SDMA 解（私有波束）+ 公共流=0 作为 RSMA 的非语义起点（公共流=0 合法，
   RSMA 包含 SDMA 的特殊情形），非语义 SCA 得 **307.31/278.25 Mbps**，可行且收敛。
4) 直接把 rho=.25 的 SDMA 键（W）拿来当 rho=1 的 NS 起点无效（功率/波束不同），
   所以必须是 **同一 rho=1** 的 SDMA 解。

已把该起点加入两个 v2 脚本并重跑；RSMA/SDMA 的 24 个结果与前一版逐位相同。新结果：

| 过载 (8,4) | eta=.30 | eta=.60 |
|---|---:|---:|
| NonSem mean / median / min (Mbps) | **333.1 / 337.5 / 256.1** | **323.1 / 327.9 / 251.5** |
| best NonSem 收敛率 | 21/24 (87.5%) | 20/24 (83.3%) |
| 全起点 NonSem 收敛率 | 63.1% | 62.5% |
| NonSem best kind MRT/RZF/SDMA | 11 / 11 / 2 | 10 / 12 / 2 |
| R/NS mean / median | **5.257 / 5.138** | **5.097 / 4.850** |
| R/NS 95% CI | [5.069, 5.497] | [4.853, 5.397] |
| R/NS 均值之比 | 5.223 | 5.037 |

原来“NonSem 84/87、R/NS=6.39/6.14”的数字作废；这是一处结构性遗漏（RSMA 含 SDMA），
不是改参数追数。仍存瑕疵：最佳 NonSem 还有 3/24、4/24 `conv=False`（值在300–350区间），
全部起点的收敛率约63%；后续可查，但不再有极小分母造成的 R/NS 虚高。

## 七、独立 seeds 的确认性复核（14:09）

在完全未参与此前诊断/调参的 `seed_base=4000`（4000–4023）上，用同一脚本、同一初值协议、
同一 max_iter=600 重跑两臂；训练/诊断用 seeds 3000–3023 的结果没有任何改动。

| 臂 / η_max | RSMA 均值 | SDMA 均值 | R/S 均值 [95% CI] | R>S | 差 (Mbps) | p_c |
|---|---:|---:|---:|---:|---:|---:|
| 过载 .30 | 1720.7 | 1445.2 | **1.1937** [1.1456,1.2328] | 23/24 | +275.6 | 25.0% |
| 过载 .60 | 1638.7 | 1348.5 | **1.2171** [1.1868,1.2455] | 24/24 | +290.2 | 25.3% |
| 轻载 .30 | 1954.50 | 1954.45 | **1.000025** [0.999964,1.000128] | 1/24 | +0.044 | — |
| 轻载 .60 | 1825.39 | 1825.38 | **1.000007** [0.999963,1.000073] | 1/24 | +0.008 | — |

- 过载唯一负例是 η=.30 的 seed=4007（RSMA 1281.7 vs SDMA 1437.4）；不再声称所有 seed 都赢。
- 全部可行率1.0；RSMA/SDMA 最佳起点全部收敛。
- 过载 NonSem（新 seeds）：mean 329.9/330.9、min 267.8/263.9；R/NS 5.267
  [4.964,5.559] / 4.994 [4.765,5.250]；best NS 收敛 87.5%/95.8%。
- 结论：**核心方向在独立 seeds 上复现**（过载优势、轻载打平）；幅度与旧 seeds 同量级
  （1.19/1.22），η=.30 并非每 seed 稳赢。该确认仍只针对 rho=.25、(4,8) vs (8,4) 两臂，
  不等于 K>M 因果或全 η 相图。
- 结果目录：`code/results/recheck_2x2_multistart_v2_holdout/`、
  `code/results/recheck_2x2_multistart_light_v2_holdout/`。

## 八、复现

```powershell
cd E:\Graduation_project\mid-term\code
$env:PYTHONIOENCODING='utf-8'; $env:PYTHONDONTWRITEBYTECODE='1'
& '..\envs\rsma_sem\python.exe' scripts\recheck_2x2_multistart_v2.py
& '..\envs\rsma_sem\python.exe' scripts\recheck_2x2_multistart_light_v2.py
# 独立 seeds 4000–4023 的确认性复核：
& '..\envs\rsma_sem\python.exe' scripts\recheck_2x2_multistart_v2.py --seed-base 4000 --out-dir results\recheck_2x2_multistart_v2_holdout
& '..\envs\rsma_sem\python.exe' scripts\recheck_2x2_multistart_light_v2.py --seed-base 4000 --out-dir results\recheck_2x2_multistart_light_v2_holdout
```

## 九、旧 v3 的 SDMA 多初值 24 状态快筛（14:13）

脚本 `code/scripts/audit_v3_sdma_multistart.py --scope quick24`；结果
`code/results/audit_v3_sdma_multistart/quick24_summary.json` 与 `quick24_rows.csv`。

- 参数与原 v3 完全一致：手设 f、p0=.04、cmin=1e7、K=8/M=4；不改成 f_PG/eta。
- 每 seed 取**该 seed 的第一个状态**（24 seeds；固定规则、非按结果挑），保留旧 sdma 的
  `rho_final`，每个状态新建 6 个 SDMA-SCA 起点（MRT 1、RZF 1、随机 W 4），max_iter=200。
- 结果：旧 SDMA 813.95 → **833.94 Mbps（+19.9985, +2.46%）**，13/24 状态提高；
  旧样本 R/S=1.38661 → **1.35336**（逐状态平均比值1.392999→1.355186）。
- 最佳起点：MRT 8、RZF 3、rand0 3、rand1 3、rand2 4、rand3 3。
- 含义：旧 v3 的 1.3848 至少部分来自 SDMA 起点不足。此处固定旧 rho_final 是保守下界，
  **不是完整 2880-state 重制**；不得把 1.35336 当正式新主表，旧 1.3848 也不得直接引用。
- 单状态用新 Problem 的“单 MRT”与旧值差约−0.04%（可忽略）；改善来自 RZF/随机多起点。

### 全量 2880-state 复核（14:21）

随后用同一脚本 `--scope all --workers 12` 跑完全部 2880 状态（24 seed×120；参数、
旧 SDMA rho_final 都不动），输出在 `all_summary.json`、`all_rows.csv`、`all_seed_means.csv`：

- old SDMA 816.744 → **829.164 Mbps**（+12.42 Mbps，+1.52%）；旧 RSMA 1131.062 不变。
- `ratio_of_means` 1.38484 → **1.36410**；`mean_seed_ratio` **1.38473 → 1.36399**，
  95% bootstrap CI（新）[1.35596,1.37144]；24/24 seed 的 R/S 仍 >1，最小 seed 比1.32385。
- 1055/2880 个状态提高；最佳起点来源：MRT 931、RZF 571、rand0 351、rand1 327、
  rand2 368、rand3 332。
- 结论：旧 v3 的 1.3848 因 SDMA 起点不足高估约1.5%，应改写成“旧 rho_final 下 1.3640”。
  这是**固定旧 rho_final** 的保守重评（没有重新跑旧 Alg1↔SCA 外循环，也没有改变旧手设
  f/参数）；不要再直接把 1.3848 当正式数字，也不要把 1.3640 说成全循环全局最优。
- 之前 24 状态快筛（+2.46%、1.3866→1.3534）只作一致性检查；最终以全量结果为准。
