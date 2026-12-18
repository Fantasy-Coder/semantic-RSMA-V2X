# zhao_beam_K8_full —— W 优化 × zhao_bench.py 同协议 480 步评测

生成命令（在 `code/` 下）：

```powershell
$env:PYTHONIOENCODING='utf-8'
python scripts/zhao_beam_full.py --tag zhao_beam_K8_full
# 只重做协议/预算核对、不重算 480 步：
python scripts/zhao_beam_full.py --tag zhao_beam_K8_full --validate-only
```

## 协议（与 `scripts/zhao_bench.py` 的 `evaluate()` 对齐）

- K=8，车速 50 km/h，评测 seed **2000–2003**，每个 seed 4 个完整 episode → 4×4×30 = **480 步**。
- 每个 episode：`env.reset(K, speed)`；每步先取 `gamma0 = env.channel.snr_linear(1.0)`，
  再 `channel.step(5 ms)`。已用「逐 step 重放 `env.step`」核对：480 步的 gamma0 序列与看齐
  `zhao_bench.evaluate()` 的重放结果**逐位一致**（最大绝对/相对差 = 0.0）。
- 完整信道 h：每个 `(seed, episode)` 用独立 RNG（`20261218 + seed*100 + episode`）逐时隙抽
  `u_k~CN(0,I_M)`，`h_k = sqrt(gamma0_k)·u_k/||u_k||`（M=4，σ²=1；小尺度方向按时隙 i.i.d.
  块衰落；t=0 行与上一轮 zhao_beam_K8 的 ep0 相同，其余 episode 的 reset RNG 状态因 480 步协议
  推进 30 个 channel.step 而不同——这是正确的 480 步协议）。
- 固定 ρ：每步 `ZhaoParams.solve_coord(gamma0, rho_c=0.2)["rho"]`（与上一轮 `zhao_beam_K8` 及
  当前最强参照解 Zhao-Ref+ 的来源一致）。A/B 共用同一 gamma0、h、ρ。
- a) **MRT-legacy**：`zhao_beam.mrt_legacy` = 当前标量模型 `ZhaoParams.rsma_rates`
  （运行期默认 `interference_exact=True`）在 `p_c=0.2·P_tx`、私有功率等分下的 sum_c，
  a 用 `optimal_a` 闭式最优。sum_c 单位 bps。
- b) **W-opt**：`zhao_beam.optimize(gamma0, rho, rho_c=0.2, h=h, n_restarts=4, n_iter=300)`；
  4 个起点（1 MRT + 3 随机），300 步 Adam，torch float64，1 CPU 线程。若不满足约束则自动 repair。
- 不改既有文件、不跑 DDPG、不 commit。

## 480 步汇总（sum_c 单位 Mbps，std 为样本标准差 ddof=1）

| 方法 | n | 均值 | std | 中位 | min | max | 可行率 | c_min_ok | 平均功率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a) MRT-legacy（同 rho，当前标量式） | 480 | **97.06** | 19.73 | 93.25 | 59.26 | 133.20 | 1.000 | 1.000 | 1.0 W |
| b) W-opt（同 rho，自由功率） | 480 | **373.44** | 126.14 | 359.91 | 131.47 | 647.70 | 1.000 | 1.000 | 1.0 W |

**配对差（W-opt − MRT-legacy，480 步逐 step 配对）**

- 均值差 **+276.38 Mbps**，std 118.27 Mbps；中位 +266.89 Mbps；范围 **+64.68 ~ +540.00 Mbps**。
- 相对增益：均值 **+287.64%**，std 117.78%；中位 **+300.32%**；范围 +84.17% ~ +526.53%。
- **480/480 步提升**，0 步下降，0 步持平。`ratio_of_means = 3.848`。
- W-opt：`feasible` 480/480，`c_min_ok` 480/480，repair 0/480，`mean power = 1.000000 W`，
  平均公共功率占比 `p_c_frac = 0.0539`（基线 ρ_c=0.20；解高度偏向私有强用户，弱用户靠 c_min 边界）。

**按 seed（每 seed 120 步）**

| seed | MRT-legacy mean | W-opt mean | 配对差 mean | 增益 mean | W-opt 可行率 |
|---:|---:|---:|---:|---:|---:|
| 2000 | 86.71 | 461.83 | +375.12 | +430.59% | 1.000 |
| 2001 | 96.64 | 336.48 | +239.84 | +236.70% | 1.000 |
| 2002 | 99.60 | 338.31 | +238.72 | +243.96% | 1.000 |
| 2003 | 105.28 | 357.13 | +251.86 | +239.31% | 1.000 |

## 预算与协议核对

- **协议核对**：逐 step 重放 `env.step`（与 zhao_bench.evaluate 相同），n=480，gamma0 最大绝对差
  **0.0**、最大相对差 **0.0**（`protocol_validation.identical_within_1e-12=true`）。
- **W-opt 预算核对**：从本脚本保存的同一 gamma0/h/rho 中取 t=0 与 t=15 的 32 个样本，
  用完整预算 8×600 重算，与记录的 4×300 比较：
  - 均值比 1.0005，min 1.0000，max 1.0035；平均绝对相对差 **0.00051**（0.05%）；
  - MRT-legacy 重算最大相对差 0.0；
  - 即 4×300 的 W-opt 没有系统性低估（若说有，也仅 ~0.05%），480 步可因此压到 4.8 分钟。
- 平均每步 W-opt 约 0.58 s（含 torch 首步预热约 3.5 s）；总运行耗时 284.6 s。

## 与上一轮 / 主表的对标说明

- 480 步的 mean 可直接与 `zhao_bench.py` 的 480 步汇总并列，因为 seed/episode/时隙/channel.step
  序列已逐位核对一致；`bench.csv` 每行同时给出 `gamma0`、`h_real`/`h_imag`（JSON）、`rho`、
  两个 sum_c、`feasible`/`c_min_ok`，`channels.npz` 给同一批数组（`gamma0 (480,8)`, `h (480,8,4)`）。
- 注意口径差：本表 a) 是**直接**用 `ZhaoParams.rsma_rates` 标量式 + 闭式 optimal_a；而
  `zhao_bench_K8_M` 的 Zhao-Ref+ 57.02 Mbps 是经 env 动作接口 `decode_action`（logits 截断 ±3、
  a_frac softmax）后的结果，会低于直接式。主表若并排放 W-opt 与 DDPG/Even/Ref 等策略，
  建议脚注：W-opt 为完整信道 oracle + 直接式；a) 为同一 480 步上的直接标量 MRT 基线。
  W-opt 的 +287.6% 是相对同一直接式基线，不是相对 env 动作解码后的 57.02 Mbps。
- 上一轮 `zhao_beam_K8/bench.csv` 是"每个 episode 只取 reset 初态、不推进 30 步"的 16 样本；
  本轮 480 步的 t=0 行只有每个 seed 的 ep0 与它同分布且同值（episode≥1 的 RNG 状态已因
  推进 30 个 channel.step 而不同）。两轮汇总的差别（W-opt 373.44 vs 422.76 Mbps）来自采样
  时刻/样本的不同，不是预算或实现差异。

## 文件

- `bench.csv`：480 行逐 step；含 gamma0、h 实部/虚部（JSON，64 个数）、rho、MRT-legacy 与 W-opt 的
  sum_c、feasible/c_min_ok、r0c、min_c、p_c_frac、repair、配对差/增益、耗时。
- `channels.npz`：`gamma0`, `h`, `rho`, `step`, `seed`, `episode`, `t` 数组。
- `summary.csv`、`paired_diff.csv`、`summary_by_seed.csv`。
- `budget_check.csv`：32 个样本的 4×300 vs 8×600 核对。
- `run_info.json`：协议、参数、核对结果、耗时。
- 代码：`scripts/zhao_beam_full.py`（调用 `src/zhao_beam.py`）。
