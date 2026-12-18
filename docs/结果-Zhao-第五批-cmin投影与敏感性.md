# Zhao 口径第五批：c_min 可行性投影 + 敏感性（p0 / c_min）——动作编码修复后重跑

> **⚠️ 旧版作废（2026-12-18 晚，审计修复后重跑）**：本文件 2026-12-18 20:41 的旧版**全部数字与结论作废**。
> 旧 `scripts/zhao_bench.py` 的 `Zhao-Ref` / `Zhao-Ref+` 没有按 `zhao_env.decode_action` 的**仿射** sigmoid 反解
> （把目标值直接当 logit：p_c 目标 0.2 实际解成 0.136、ρ 目标 0.25 实际解成 0.4375），Ref+ 被系统性低估约四成；
> 且旧 bench 的 `Even` 取 ρ=0.9644，与训练口径 `zhao_train.even_action`（ρ=0.9）不一致。
> 修复：`zhao_bench.py::_encode_solver_action()` 按仿射映射反解、`Even` 统一 ρ=0.9。
> 修复后 Ref+ 为 **8.522e7**（不是旧版 5.702e7；Even 2.694e7，不是 2.516e7），旧版
> “repair 后 DDPG-24k 均值 5.920e7 反超 Ref+ 5.702e7（103.8%）”的结论**不成立**（修正后为 Ref+ 的 69.5%）。
> 旧 `results/zhao_sens_p0_*`、`results/zhao_sens_cmin_*` 目录保留、仅作历史对照，**不得再引用**；
> 本版权威结果在 `results/zhao_sens_p0_fix_*`、`results/zhao_sens_cmin_fix_*`、`results/zhao_evalrepair_M24`。
> 详见 `docs/审计-Zhao结果.md`、`docs/结果-Zhao-勘误与修正后总表.md`。
>
> 口径：K=8、v=50 km/h、4 seed（2000–2003）× 4 episode（30 step/episode）= **480 step/策略/点**，`--repair-cmin` 开，actor 确定性；
> 默认 p0=0.005 W、c_min=2e5 bps；`power_mean = 1.000`（无功率违约）。除特别说明外 Σc 单位 bps；
> c_min_ok 为 480 步中「所有用户 c_k ≥ c_min」的步占比；§4.2 的 DDPG 带 ± 行为 4 个 seed 均值的均值 ± 样本标准差（ddof=1）。
> 本批未 commit；旧 `zhao_sens_*` 未删除。

## 0. 口径对账（与 `zhao_bench_K8_fixed_repair` 锚点）

默认点 `--p0 0.005`（`zhao_sens_p0_fix_0.005`）与 `--cmin 200000`（`zhao_sens_cmin_fix_200000`）的 `bench.csv`
与 `zhao_bench_K8_fixed_repair/bench.csv` **逐行字符串完全相同**（4 策略 × 9 字段，所有数值列 max abs diff = **0.0**），
也与任务给定锚点一致：

| 策略 | Σc 全精度 (bps) | Σc (×10⁷) | c_min_ok | reward |
|---|---:|---:|---:|---:|
| Zhao-Ref+ | 85,222,775.94 | 8.5223 | 1.0000 | +2.3361 |
| Random | 42,201,757.48 | 4.2202 | 0.9938 | +0.6294 |
| Even | 26,940,453.57 | 2.6940 | 1.0000 | +0.0528 |
| Zhao-Ref（Alg.1） | 26,006,871.48 | 2.6007 | 0.9854 | +0.0078 |

- **回归自检**：Random 的 8 个敏感性点在旧、新两版中**逐位相同**（4.279/4.220/4.117/3.890e7 等），修复只影响 Zhao-Ref/Zhao-Ref+/Even。
- 修复后**无 repair** 锚点（`zhao_bench_K8_fixed`）：Ref+ 8.5224e7 / 0.9125 / +2.3211；Random 4.2208e7 / 0.7563 / +0.2697；
  Even 2.6940e7 / 0.6583 / −0.4913；Zhao-Ref 2.6007e7 / 0.5708 / −0.1338。
- 旧→新（默认点、repair 开）：Ref+ 5.702→8.522e7；Even 2.516→2.694e7；Zhao-Ref 2.631→2.601e7；Random 4.220e7 不变。

## 1. c_min 可行性投影（动作修复层，非新模型）

给定解码出的 `a_frac`、`ρ` 与当前信道（`r_p`、`r_0c`）：`a_lo,k = max(0, c_min·ρ_k − r_k^p)`。

- 若 `Σ a_lo ≤ r_0c`：`a = a_lo + (r_0c − Σ a_lo)·a_frac`（`Σa=r_0c`、`a_k≥0` 保持，且 `c_k ≥ c_min` 硬满足）；
- 若 `Σ a_lo > r_0c`：该拍**无可行投影**，保持原 `a`，由 c_min 罚项处理（`c_min_ok` 记 0）。

仅在环境 `step` 内生效（`ZhaoParams.repair_cmin`，默认关）；不改变 actor / 动作接口，不是新模型。
记为 “repair”。诊断重放（§5）表明：`c_min_ok` 恰等于「投影可行」的步占比，即失败步全部是 `Σa_lo > r_0c` 的不可行步。

## 2. p0 敏感性（repair 开；仅 p0 变，c_min=2e5 bps）

| p0 (W) | Ref+ Σc | Ref+ c_min_ok | Random Σc | Random c_min_ok | Even Σc | Even c_min_ok | Zhao-Ref Σc | Zhao-Ref c_min_ok |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.002 | 8.7251 | 1.0000 | 4.2789 | 0.9938 | 2.7182 | 1.0000 | 2.6186 | 0.9896 |
| **0.005（默认）** | **8.5223** | **1.0000** | **4.2202** | **0.9938** | **2.6940** | **1.0000** | **2.6007** | **0.9854** |
| 0.010 | 8.1568 | 1.0000 | 4.1173 | 0.9875 | 2.6525 | 1.0000 | 2.5717 | 0.9750 |
| 0.020 | 7.3515 | 1.0000 | 3.8898 | 0.9813 | 2.5642 | 0.9979 | 2.5238 | 0.9313 |

Σc 单位 ×10⁷ bps（逐 step 均值）；c_min_ok 为 480 步满足率。数据：`results/zhao_sens_p0_fix_{0.002,0.005,0.01,0.02}/bench.csv`。

- **排序不变**：4 个 p0 下均为 Ref+ > Random > Even > Zhao-Ref。p0 0.002→0.02：Ref+ −15.7%、Random −9.1%、Even −5.7%、Zhao-Ref −3.6%
  （p0 越大计算功耗 `p0·Σf(ρ)` 越大 → `P_tx` 越小；Ref+ 依赖压缩收益，降幅最大）。
- **Ref+ 的 c_min_ok 全部 4 点是 1.0000**（0/480 步不可行、0 步回退）；旧版“Ref+ c_min_ok 随 p0 从 1.000 掉到 0.887”是错编码的假象。
- 基线只在 p0=0.02 出现少量不可行：Even 0.9979（1/480 步）、Random 0.9813（9/480 步）；Ref+ 仍全满足。
- 结论：p0 越大 Σc 越低，但四策略排序与 Ref+ 的 c_min 满足率对 p0 稳健（0.002–0.02 内结论不变）。

## 3. c_min 敏感性（repair 开；仅 c_min 变，p0=0.005 W）

| c_min (bps) | Ref+ Σc | Ref+ c_min_ok | Random Σc | Random c_min_ok | Even Σc | Even c_min_ok | Zhao-Ref Σc | Zhao-Ref c_min_ok |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e5 | 8.5230 | 1.0000 | 4.2207 | 1.0000 | 2.6940 | 1.0000 | 2.5875 | 1.0000 |
| **2e5（默认）** | **8.5223** | **1.0000** | **4.2202** | **0.9938** | **2.6940** | **1.0000** | **2.6007** | **0.9854** |
| 4e5 | 8.5222 | 1.0000 | 4.2195 | 0.9042 | 2.6940 | 0.7729 | 2.8395 | 0.6875 |
| 8e5 | 8.2233 | 0.8938 | 4.2186 | 0.6521 | 2.6940 | 0.4813 | 2.9015 | 0.5521 |

Σc 单位 ×10⁷ bps；数据：`results/zhao_sens_cmin_fix_{100000,200000,400000,800000}/bench.csv`。

- **Ref+ 对 c_min 很稳**：c_min ≤ 4e5 时 Σc 恒定 8.522e7、c_min_ok=1.0000（0 步不可行）；到 8e5 才降至 8.2233e7（−3.5%）、c_min_ok 0.8938。
- **基线更早被咬住**：4e5 时 Even 0.7729、Random 0.9042、Zhao-Ref 0.6875；8e5 时 Even 0.4813、Random 0.6521、Zhao-Ref 0.5521。
  Even 的 Σc 恒为 2.6940e7（ρ 全取 0.9，投影只改 a 的分配、不改总速率）；Random 仅 −0.04%；Zhao-Ref 的 Σc 反而随 c_min 升至 2.8395/2.9015e7（Algorithm 1 的 ρ 随 c_min 改变，解本身变了）。
- **8e5 的 Ref+ 行不是纯 Ref+**：`solve_coord` 有 **31/480 步（6.46%）** 候选全不可行 → 回退 `EvenPolicy`（与审计 M4 相同）；该行同时有 51/480 步（10.6%）投影不可行，c_min_ok=0.8938 是回退与不可行步的混合结果。
  4e5 行无回退。引用 8e5 的 Ref+ 时必须披露“含 31 步 Even 回退的混合结果”，不能当作 Ref+ 算法本身在 c_min=8e5 的纯表现。
- 结论：默认 c_min=2e5 时 Ref+ 全满足、Even 全满足、Random 0.9938；4e5 起约束开始咬住基线而 Ref+ 仍全满足；
  默认 2e5 处于“约束开始咬住但仍可满足”的合理区间。

## 4. repair 对照（同 K=8、v=50、4 seed × 4 episode）

### 4.1 参照解与基线：repair 关 vs 开（同 480 步）

| 策略 | repair | Σc (×10⁷) | c_min_ok | reward |
|---|---:|---:|---:|---:|
| Zhao-Ref+ | 关 | 8.5224 | 0.9125 | +2.3211 |
| Zhao-Ref+ | 开 | 8.5223 | 1.0000 | +2.3361 |
| Random | 关 | 4.2208 | 0.7563 | +0.2697 |
| Random | 开 | 4.2202 | 0.9938 | +0.6294 |
| Even | 关 | 2.6940 | 0.6583 | −0.4913 |
| Even | 开 | 2.6940 | 1.0000 | +0.0528 |
| Zhao-Ref | 关 | 2.6007 | 0.5708 | −0.1338 |
| Zhao-Ref | 开 | 2.6007 | 0.9854 | +0.0078 |

数据：关 = `results/zhao_bench_K8_fixed`，开 = `results/zhao_bench_K8_fixed_repair`。
repair 只重分配 a：Σc 变化均 ≤ 0.02%；c_min_ok 大幅提升（Ref+ 0.9125→1.0000、Random 0.7563→0.9938、Even 0.6583→1.0000、Zhao-Ref 0.5708→0.9854），
reward 相应去掉罚项而上升（Ref+ +0.015、Random +0.360、Even +0.544、Zhao-Ref +0.142）。

### 4.2 DDPG：同一 M24 checkpoint 仅评测开 repair（不重训）vs 重训

| 模型 / 设置 | Σc (×10⁷ bps) | c_min_ok | reward |
|---|---:|---:|---:|
| DDPG-24k（M24 ckpt，repair 关） | 5.6691 ± 0.2404 | 0.8797 ± 0.0489 | +1.0700 ± 0.0482 |
| **DDPG-24k（同一 M24 ckpt，仅评测开 repair）** | **5.6722 ± 0.2465** | **0.9865 ± 0.0191** | **+1.1892 ± 0.0646** |
| DDPG-24k+repair（MR ckpt，训练+评测均开 repair，重训） | 5.9201 ± 0.1908 | 0.9938 ± 0.0054 | +1.3137 ± 0.0674 |

- 数据：eval-repair 行 = `results/zhao_evalrepair_M24/bench.csv`（`scripts/zhao_evalrepair.py` 重跑；逐 checkpoint 见 `per_seed.csv`）；
  无 repair 行 = `results/zhao_ddpg_M24_s*/eval_quick.csv`（本次重跑逐 seed 完全复现：5.9143/5.3381/5.7052/5.7186e7）；
  MR（重训带 repair）行 = `results/zhao_ddpg_MR_s*/eval_quick.csv`（6.0170/6.1392/5.7928/5.7315e7）。
- 协议：4 个训练 seed 的 checkpoint（`zhao_ddpg_M24_s0..s3`，obs_dim=27、act_dim=17）各在 eval seeds 2000–2003 × 4 episode 上评
  （480 步/ckpt，共 1920 步）；**每个条件都重新 `DDPGAgent(...).load(agent.pt)`**（`_norm_obs` 的在线均值/方差在 load 后仍以 lr=1e-3 漂移，
  必须每次重载才能复现，审计低风险项）；± 为 4 个 checkpoint 均值的样本 std（ddof=1），与既有 DDPG 报法相同。
- **同一 M24 checkpoint 仅评测开 repair**：c_min_ok 0.8797→**0.9865**（+10.68pp），reward +1.0700→**+1.1892**，Σc 仅 +0.056%
  （5.6691→5.6722e7）；剩余 26/1920 步（1.35%）全为投影不可行步（`Σa_lo > r_0c`），不是实现遗漏。
- **5.669→5.920e7（+4.43%）来自带 repair 重训（MR）**，不是 eval-time repair。eval-time repair 本身几乎不动 Σc，主要抬 c_min_ok / reward。
  审计复算的 5.6722e7 / 0.9865 / +1.1892 本次独立重跑逐位复现。
- **旧结论“repair 后 DDPG 反超 Ref+”作废**：MR 5.9201e7 仅为修复后 Ref+ 8.5223e7 的 **69.5%**（M24 无 repair 66.5%、eval-repair 66.6%）；
  但 DDPG 仍高于 Random（MR 为 1.40×）与 Even（MR 为 2.20×）。旧版 “103.8% / 反超” 是 Ref+ 错编码（5.702e7）造成的。

## 5. 回退与可行性诊断（`tools/zhao_sens_diag.py`）

| c_min (bps) | Ref+ 回退 Even（/480） | Ref+ 投影不可行（/480） | Even 不可行 | Random 不可行 |
|---:|---:|---:|---:|---:|
| 1e5 | 0 | 0 | 0 | 0 |
| 2e5 | 0 | 0 | 0 | 3 |
| 4e5 | 0 | 0 | 109 | 46 |
| 8e5 | 31 | 51 | 249 | 167 |

- “投影不可行” = `Σa_lo > r_0c`；各策略 `不可行步数 / 480` 与 `1 − c_min_ok` 在全部 8 个敏感性点逐点一致，
  即 c_min_ok 的下降全部来自数学上不可行的步，不是 repair 实现漏投影。
- p0 各点：Ref+ 回退 0、不可行 0；Even 不可行 0/0/0/1（p0=0.02 → c_min_ok 0.9979）；Random 3/3/6/9（0.9938/0.9938/0.9875/0.9813）。
- 8e5 的 Ref+：31 步回退 Even + 51 步投影不可行（c_min_ok=0.8938=429/480）；4e5 无回退、0 不可行（1.0000）。
- M24 eval-repair：repair 开时 26/1920 步不可行，c_min_ok 0.9865=1894/1920 精确等于 `1 − 26/1920`；repair 关时 c_min_ok 仅 0.8797。

## 6. 代码改动 / 产物 / 复现

- 既有修复（非本批新改）：`scripts/zhao_bench.py` 的 `_encode_solver_action()`（仿射 sigmoid 反解）与 `Even` 的 ρ=0.9；
  旧 `src/zhao.py`、`src/zhao_env.py` 的 `repair_cmin` 投影不变；本批未改 `src/`、未 commit。
- 本批新增：`scripts/zhao_evalrepair.py`（M24 checkpoint 仅评测 repair 的 4 ckpt × 4 eval seed × 4 ep 复现脚本，写 `bench.csv`/`per_seed.csv`）；
  `tools/zhao_sens_diag.py`（默认点对账 + 回退/可行性诊断）。
- 产物目录：
  - `results/zhao_sens_p0_fix_{0.002,0.005,0.01,0.02}/bench.csv`
  - `results/zhao_sens_cmin_fix_{100000,200000,400000,800000}/bench.csv`
  - `results/zhao_evalrepair_M24/bench.csv`、`per_seed.csv`
  - 旧 `results/zhao_sens_p0_*`、`results/zhao_sens_cmin_*` 保留未删（作废，仅历史对照）。

```powershell
$env:PYTHONIOENCODING='utf-8'
Set-Location 'E:\Graduation_project\mid-term\code'
$py = 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe'

# 1) p0 敏感性（4 点）；0.005 即默认锚点
foreach ($v in '0.002','0.005','0.01','0.02') {
  & $py scripts/zhao_bench.py --K 8 --seeds 4 --episodes 4 --repair-cmin --p0 $v --tag "zhao_sens_p0_fix_$v"
}
# 2) c_min 敏感性（4 点）；200000 即默认锚点
foreach ($c in '100000','200000','400000','800000') {
  & $py scripts/zhao_bench.py --K 8 --seeds 4 --episodes 4 --repair-cmin --cmin $c --tag "zhao_sens_cmin_fix_$c"
}
# 3) 同一 M24 checkpoint 仅评测开 repair（不重训）
& $py scripts/zhao_evalrepair.py
# 4) 对账 + 回退/可行性诊断
& $py tools/zhao_sens_diag.py
```

对账要点：`--p0 0.005`、`--cmin 200000` 与 `zhao_bench_K8_fixed_repair` 逐行相同 → Ref+ **8.522e7**、Even **2.694e7**、Random **4.220e7**、Zhao-Ref **2.601e7**，与任务给定锚点一致。
