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
- NonSem 仍不稳：均值 315.9/306.2，最小 83.9/84.3，全起点收敛率 56.9%/56.3%。
  逐 seed R/NS 均值 6.385/6.143 被极小分母放大；中位数 5.138/4.850，均值之比
  5.508/5.315，CI 很宽（[5.14,8.13]/[4.96,7.78]）。**先修 NonSem 初值/收敛，再报 R/NS。**

## 四、能说什么、不能说什么

- 能说：在 (K=8,M=4)、ρ=.25 的过载点、η=.30/.60 两档，在“每 seed 6 个独立起点”
  这一更充分的共同预算下，RSMA 仍高于 SDMA（24/24，CI>1）；RSMA 的极小值是
  1434.8/1370.8，不再有 416 尾部。
- 不能说：K>M 的因果已被证明（还缺完整的 (4,4)/(8,8) 等 K×M 对照）；也不能把
  R/NS=6.39 当结论。

## 五、轻载 (4,8) 的 n_ant 修正后结果

脚本 `code/scripts/recheck_2x2_multistart_light_v2.py` 把 cfg 副本的
`scenario.n_antennas` 设成 M=8，协议与过载 v2 相同（rho=.25，24 seeds，max_iter=600，
每方法 6 个独立 Problem 起点）。结果在 `code/results/recheck_2x2_multistart_light_v2/`。

| η_max | RSMA 均值 | SDMA 均值 | R/S 均值 [95% CI] | R>S | 配对差 (Mbps) | p_c | NonSem |
|---:|---:|---:|---:|---:|---:|---:|---:|
| .30 | 2024.18 | 2024.24 | .999973 [.999956,.999986] | 0/24 | −0.055 | .024% | 518.7 |
| .60 | 1895.10 | 1895.14 | .999977 [.999963,.999988] | 0/24 | −0.044 | .020% | 509.5 |

- 修正前的老轻载表（1862.1/1734.3 等）作废：修正后绝对吞吐从 1862→2024、1734→1895 Mbps。
- 可行率全 1.0、每 seed 最佳 RSMA/SDMA 起点全收敛；NonSem 平均 518.7/509.5、全起点
  收敛率 96.5%/97.2%，优于过载档（过载 NonSem 的尾部仍未解决）。
- **应写“打平”，不能写“SDMA 赢”**：差 0.055/0.044 Mbps（<0.003%），CI 略低于 1
  仅因配对 bootstrap 精度高。RSMA 的 24/24 最佳起点都是 MRT，p_c≈0.02%，几乎退化为
  SDMA；1-layer RSMA 理论上包含 SDMA（p_c=0），当前 SCA 未完全落到端点。如需要严格
  达到理论下界 ≥ SDMA，只需把 SDMA 的解作为 RSMA 的 p_c=0 候选（或补 p_c=0 起点）。
- **这补上了原 2×2 对照的缺口**：η=.30 轻载 R/S .999973 vs 过载 1.1892；η=.60 轻载
  .999977 vs 过载 1.1913，方向与旧表一致，但绝对数和 CI 已更新。
- 下一步依次为：旧 v3 的 SDMA 多初值复核 → 处理过载 NonSem 尾部 → f_PG+eta 相图。

## 六、复现

```powershell
cd E:\Graduation_project\mid-term\code
$env:PYTHONIOENCODING='utf-8'; $env:PYTHONDONTWRITEBYTECODE='1'
& '..\envs\rsma_sem\python.exe' scripts\recheck_2x2_multistart_v2.py
& '..\envs\rsma_sem\python.exe' scripts\recheck_2x2_multistart_light_v2.py
```
