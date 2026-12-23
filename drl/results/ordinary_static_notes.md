# 普通 PSCom-RSMA（κ=0）静态单时隙 DRL 预训练记录

日期：2026-12-23。分工：ordinary-static-drl。写权限仅限新增 `configs/drl_ordinary_static*.yaml`、
`scripts/train_ordinary_static*.py`、`runs/ordinary_static*/`、`results/ordinary_static_eval*.json`、
`results/ordinary_static_notes.md`；**未修改**共享 `hdrl/`、README、原 configs、原 runs。

## 1. 任务与口径

- Cell：`K=8, M=4, eta=0.6, kappa=0.0, s_bar=5e7(50 Mbps), rho_c=0.25`（`CellSpec.tag = K8M4eta0.6k0s50M`）。
- κ=0 普通目标：无共享语义预留（`u_sh=0`, `rc0=0`），`Pcomp = p0 * Σ_k f(rho_k)`，
  `evaluate_rsma_b` 退化为 `evaluate_rsma`；奖励 `r = sum_c_mbps/1000 - penalty(不可行)`
  （penalty 同 `drl_default`：`infeasible_penalty=0.5`, `violation_coef=0.02`, `violation_cap=50`）。
- 观测/动作：`obs_mode=v1`（state_dim=29），`beam_residual_scale=0.0`；上层 `rho = clip(0.25+0.30*raw, 0.25, 1)`；
  下层 `p_c = clip(0.20+0.25*raw, 0, 0.95)`、`beta=softmax`、`alpha=softmax`、`mix=sigmoid`；
  MLP hidden 128；upper 8 维、lower 25 维。
- 评估 seeds：3000–3023（24 个），与 E1/E2 专家同 seed、同信道（`hdrl.common.eval_channel`）、同评估器。
  训练 seeds（5000+/710000+）与验证 seeds（9000000+/9100000+）与评估 seeds 不相交。
- 对照参考：`results/ordinary_capacity.json`（由 ordinary-calibrate 生成；`hdrl.expert.expert_multistart`
  多起点 Alg1↔SCA-B，12 起点；不含 run_kappa 的 sdma-seed 候选）：
  - **E1** mean 1634.04 Mbps，std 138.96，CI95 [1579.13, 1690.93]，min 1370.76，max 1871.19；
  - **E2**（12 个固定起始 W 直接精确评估）mean 231.06 Mbps，std 26.90，CI95 [220.22, 241.97]，min 168.50，max 278.95。

## 2. 新增文件

| 文件 | 作用 |
|---|---|
| `configs/drl_ordinary_static.yaml` | 最终配置（tag `ordinary_static`；rollout 256 / iters 600 / epochs 10 / lr_policy 1e-3 / ent_coef 0.001 / target_kl 0.15 / `select_by: raw` / early stop patience 25, min 250 / eval 3000–3023） |
| `scripts/train_ordinary_static.py` | 独立训练入口：`OrdinaryStaticEnv(HybridRSMAEnv)` 修复 κ=0 不可行分支；支持 `--warm-start` 仅迁移 actor 权重；记录 `train_meta.json` |
| `scripts/train_ordinary_static_eval.py` | 24-seed 评估：确定性 raw + 可选 DRL-init 单起点 SCA 诊断；输出 `results/ordinary_static_eval.json` |
| `scripts/train_ordinary_static_probe.py` | 仅动作空间诊断（非训练/非结果口径）：粗网格 p_c/rho/mix/beta/alpha 探测 |
| `runs/ordinary_static_warm/` | 最终 run：warm start（600 iters），`ckpt_best.pt`(iter 600)、`ckpt_latest.pt`、`train_log.csv`、`train_meta.json`、`train_stdout.log` |
| `runs/ordinary_static_scratch/` | 最终 run：scratch（600 iters），`ckpt_best.pt`(iter 570)、`ckpt_latest.pt`、`train_log.csv`、`train_meta.json`、`train_stdout.log` |
| `runs/ordinary_static/` | 选定策略拷贝 `ckpt_best.pt`（= scratch ckpt_best，SHA256 `788c1453…9c354e`，逐字节一致）+ `SELECTED.md` + `eval.log` |
| `runs/ordinary_static_smoke_warm/`、`runs/ordinary_static_trial_warm/`、`runs/ordinary_static_trial_scratch/` | 仅调参试跑（40 iters smoke、250 iters trials），**不是**最终结果 |
| `results/ordinary_static_eval.json` | 最终评估报告（warm/scratch 两次 run 的 24-seed rows、统计、饱和/动作统计；每行含 E1/E2 与配对比值） |
| `results/ordinary_static_notes.md` | 本文件 |

## 3. 关键实现说明（为何没有直接用 `scripts/train.py` 跑 κ=0）

1. **共享 env 的 κ=0 不可行分支 bug**：`hdrl/env.py::HybridRSMAEnv.step_ctx` 在 `not ev["feasible"]` 时读取
   `ev["rc0"]`；κ=0 时 `evaluate_rsma_b` 委托给 `evaluate_rsma`，返回 dict 中没有 `rc0`（只有 `r_0c`；
   κ=0 语义上 `rc0 = κ·s̄·ρ_c ≡ 0`），因此**任何不可行动作都会 KeyError**。PPO 初期探索必然产生不可行动作
   （例如 `p_c=0.2, rho=0.25, mix=1` 时 `a_feasible=False`），共享 `PPOTrainer` 直接跑 κ=0 会在首个不可行样本崩溃。
   处理：在自建 `scripts/train_ordinary_static.py` 中定义 `OrdinaryStaticEnv(HybridRSMAEnv)` 子类，
   `step_ctx` 与父类逐行相同，仅把不可行分支的 `rc0` 取 `ev.get("rc0", 0.0)`；其余罚项（`short_a`/`short_c`/
   `infeasible_penalty`/`violation_coef`/`cap`）与父类一致，**可行样本奖励与共享 env 逐位一致**。
   在训练/评估进程内把 `hdrl.ppo.HybridRSMAEnv` 指向该子类（仅进程内 monkeypatch，共享文件零改动）。
2. **warm start 绕过 `train.py` 的 cell 校验**：`--warm-start runs/main_v3/ckpt_best.pt` 只加载 `ck["model"]`
   （旧 main_v3 的 κ=0.5 最佳 ckpt，iter 230；K/M、v1 obs、MLP 结构相同：upper 29→8，lower 37→25），
   不加载 critic/优化器状态；随后在 κ=0 奖励下重新训练 600 iters；新 ckpt 中 `spec`/`cfg.cell` 均为 κ=0。
3. **选模**：`select_by: raw`（按固定验证集 64 episodes 上确定性策略的平均奖励选 `ckpt_best.pt`），
   不跑 SCA refine 选模（静态任务目标是 raw 策略本身；也避免每 10 iter 6×lineage 的开销）。
4. **超参调整（仅用 val 选参，未用 eval seeds）**：
   - smoke（40 iters，默认 lr 3e-4 / 6 epochs / ent 0.005，warm）：val 仅 299.2 Mbps（iter 30 后基本不走）；
   - trials（250 iters，lr_policy 1e-3 / epochs 10 / ent_coef 0.001 / target_kl 0.15）：warm 在 ~100–130 iter
     突破 300 Mbps 平台并到 val 502.0 Mbps（best iter 230）；scratch 在 ~200–250 iter 追上并到 514.4 Mbps（best iter 250）；
   - 因此最终采用该组超参；默认结构中仅改动上述 ppo 数值与 `select_by`，键集合与 `drl_default.yaml` 一致。

## 4. 训练结果（最终两个 run）

两 run 并行（各 `--threads 4`，torch 2.14.1+cpu，16 逻辑核；22:58 后同机有其他 agent 的 CPU 任务，耗时含争用）。

| run | 初始化 | iters done | best_iter | 训练耗时 (s) | best val_rew | val sum_c (Mbps) | val feas |
|---|---|---|---|---|---|---|---|
| `runs/ordinary_static_warm` | main_v3/ckpt_best.pt 的 actor（κ=0.5, iter 230） | 600 | 600 | 432.7 | 0.4932 | 503.07 | 0.9844 |
| `runs/ordinary_static_scratch` | scratch（seed 0） | 600 | 570 | 448.4 | 0.5307 | 530.66 | 1.000 |

- 两 run 均**未触发早停**（early_stopped=False，跑满 600 iters）；`ckpt_latest.pt` 为 iter 600。
- 训练墙钟合计：最终两 run 并行 ≈ 7.5 min（448 s）；加 trials 88.9 s（并行）与 smoke 12.7 s，≈ **9.2 min < 12 min**。
  （若无同机争用，trial 速度 250 iters≈88 s → 600 iters 约 3.5 min/run。）
- 训练期采样诊断（rollout 带探索噪声，≠确定性评估）：warm 末段 mean_sum_c≈522–529 Mbps、mean_pcf=0.95、mean_rho≈0.2506；
  scratch 末段 mean_sum_c≈526–535 Mbps、mean_pcf≈0.65、mean_rho≈0.2503。scratch 的 pcf 在采样期就明显未顶格。

## 5. 评估结果（确定性 raw，24 seeds 3000–3023，无 SCA）

`DRL_raw` = 策略确定性前向（`rho=upper_transform(mu_u)`, `p_c/β/α/mix=lower_transform(mu_l)`）直接送入
`OrdinaryStaticEnv.step_ctx` 的 `sum_c_mbps`；均值按可行 episode 统计（本次两 run 均 24/24 可行，故等于全 seed 均值）。

| run（ckpt） | DRL_raw 均值 Mbps | std | CI95 (bootstrap) | min–max (median) | 可行率 | DRL_raw/E1（配对均值 [CI95]） | DRL_raw/E2 |
|---|---|---|---|---|---|---|---|
| warm（`runs/ordinary_static_warm/ckpt_best.pt`, iter 600） | **514.41** | 60.76 | [491.94, 540.53] | 413.3–635.7 (501.5) | **24/24 = 100%** | **0.3166** [0.3010, 0.3355] | 2.2621 |
| scratch（`runs/ordinary_static_scratch/ckpt_best.pt`, iter 570；选定） | **530.44** | 79.79 | [498.06, 562.19] | 355.0–676.1 (526.8) | **24/24 = 100%** | **0.3254** [0.3070, 0.3434] | 2.3192 |

- scratch − warm 的逐 seed 配对差：均值 +16.03 Mbps，std 105.72 Mbps，scratch 在 15/24 seeds 更高
  → 两者 raw 差异**不具统计决定性**；scratch 均值高 3.1%，warm 方差更小（std 60.8 vs 79.8）。
- 两种配对口径（仅可行 seeds / 不可行记 0）在本次相同（24/24 可行），`results/ordinary_static_eval.json` 中均有记录。

### 5.1 边界饱和与动作形态（24 seeds 确定性动作统计）

| 指标 | warm | scratch |
|---|---|---|
| `pcf` 均值（范围）；顶格（≥0.949）seed 占比 | **0.9500**（0.9500–0.9500）；**24/24** | **0.6452**（0.6067–0.6666）；0/24 |
| `rho_mean` 均值（范围）；ρ=0.25 下界饱和 seed 占比 | **0.2500**（0.2500–0.2500）；**24/24**，全部用户 100% 在下界 | **0.2500**（0.2500–0.2500）；**24/24**，全部用户 100% 在下界 |
| `P_comp` / `tx_power` (W) | 0.600 / 0.400（全部 seed） | 0.600 / 0.400（全部 seed） |
| `beta_max`（β 最大分量）；β 熵 | **1.0000**（全部 seed）；≈0 | **1.0000**（全部 seed）；≈3.5e-5 |
| `alpha_max` 均值 | 0.9981 | 0.9929 |
| `mix_mean` 均值 | 0.1442 | 0.0985 |

结论：两策略都收敛到 κ=0 下该动作空间的**角点结构**：
- **ρ 完全饱和在下界 0.25**（全部用户、全部 seed），对应 `P_comp=0.60 W`、`P_tx=0.40 W`；
- **β 饱和为 one-hot**（私有功率集中给单一用户），mix 主要走 MRT（~0.10–0.14），α 接近 one-hot（≈0.99）；
- **p_c 饱和情况因初始化而异**：warm 顶死在上界 0.95（`pcf=0.95`）；scratch 找到**内点** `pcf≈0.645`（0.607–0.667），
  即约 65% 功率给公共流、35% 给单用户私有流——这是 scratch raw 略高的原因（+3.1%），也说明 0.95 顶格并非 κ=0 raw 最优。
- 无不可行 seed，故未触发不可行罚项；`a_feasible/c_min_ok/power_ok` 在 24/24 上均为 True（见 JSON rows）。

## 6. DRL+SCA 单起点诊断（仅诊断，不是替代结果）

以 DRL 确定性动作的 `(rho, W)` 为单起点、跑与 E1 同款 lineage（`hdrl.expert.drl_refine`，κ=0）：

| run | DRL+SCA 均值 Mbps [CI95] | 可行率 | DRL+SCA/E1（配对均值 [CI95]） |
|---|---|---|---|
| warm | 1601.34 [1526.0, 1667.8] | 24/24 | 0.9810 [0.9474, 1.0112] |
| scratch | 1518.79 [1450.0, 1591.9] | 24/24 | 0.9332 [0.8893, 0.9750] |

- 说明 warm 的初始化更"SCA 友好"（0.981×E1），尽管其 raw 略低；raw 排序 ≠ 精修排序。
- 该数字**不能**当作 raw 策略结果；本任务主指标是 raw（530.44 Mbps / 0.325×E1）。

## 7. 结论（如实）

1. **raw 不接近 E1**：最好的 raw 为 scratch 的 **530.44 Mbps = 0.325×E1**（配对均值；warm 514.41 = 0.317×E1）；
   距 E1（1634.04 Mbps）约 3 倍差距。原因：策略被限制在 MRT/RZF 混合方向 + 各用户共享同一 ρ 的子空间，
   且 ρ 饱和在下界、β/α 塌缩为 one-hot（实质退化为"公共流 + 单用户私有流"的 NOMA 角点，p_c=0.95 或 0.645）；
   E1 使用全波束 SCA + 逐用户 ρ，可达 1.63 Gbps。
2. **已接近/超过该受限动作空间的简单启发式上限**：`train_ordinary_static_probe.py` 粗网格（p_c=0.95, ρ=0.25,
   β/α∈{均匀, one-hot}, mix∈{0, 0.25, 0.5}）在 seeds 3000–3003 上最优仅 466.1 / 444.5 / 421.7 / 433.1 Mbps；
   最终 DRL 在同样 4 个 seed 上 warm 为 528.1 / 499.2 / 530.1 / 503.7、scratch 为 578.4 / 448.6 / 458.5 / 529.7 Mbps。
   （粗网格不是严格上界；仅说明 DRL 在自身子空间内已学到接近实用的角点，而非欠训练在低值。）
3. **raw 显著超过 E2**：2.32×（scratch）/ 2.26×（warm）；且可行率 100%。相对下游高负载动态场景的到达率均值
   160 Mbps，静态 raw 服务能力有 >3× 余量，可作为初始化/动作基础。
4. **边界饱和确实出现**：ρ→0.25 下界（全部用户/seed）、β one-hot、α 近 one-hot、mix→小值（近 MRT）；
   p_c 在 warm 顶到 0.95 上界，在 scratch 为内点 ≈0.645。若下游需要顶格公共流角点或更好的 SCA 初始质量，
   选 warm；若直接最大化 raw 吞吐，选 scratch（`runs/ordinary_static/ckpt_best.pt`）。
5. **建议**：下游动态 URLLC 若用 raw 动作直接服务，选 scratch；若计划接 SCA 精修或微调，warm 亦值得并行比较
   （两者差异需在动态任务上复核，静态 raw 均值差不足以单独定论）。

## 8. 局限

- 仅每个 run 训了 1 个 seed（seed 0），未做多 seed 训练方差；warm/scratch 差异不具统计决定性。
- 选模用 64-episode 验证集（val seeds 9000000+/9100000+），验证均值有噪声；warm 的 best_val 在 570–600 iter
  以 0.0001 量级微幅刷新（best_iter=600）；scratch 的 best_iter=570，570–600 iter 在 530.5–530.7 Mbps 平台波动。
- 训练耗时受同机其他 agent 的 CPU 任务影响（22:58 后 ~2–3× 变慢）；`elapsed_s` 为含争用的墙钟。
- 评估仅在 seeds 3000–3023（与 E1/E2 缓存同口径）；未在 holdout 4000–4023 上复核。
- E1/E2 参考来自 `results/ordinary_capacity.json`（ordinary-calibrate 的 `expert_multistart`/`raw_multistart`；
  E1 不含 SDMA-seed 候选），本报告未重算 E1。
- 为不缩小动作/改变目标，未加奖励塑形、未改网络结构、未用 beam residual；这限制了 raw 上限。

## 9. 复现命令（在 `drl/` 下）

```powershell
# 最终 warm run（从 main_v3/ckpt_best.pt 迁移 actor，κ=0 奖励重训）
..\envs\rsma_sem\python.exe scripts\train_ordinary_static.py --cfg configs\drl_ordinary_static.yaml `
  --out ordinary_static_warm --warm-start runs\main_v3\ckpt_best.pt --threads 4 --seed 0

# 最终 scratch run
..\envs\rsma_sem\python.exe scripts\train_ordinary_static.py --cfg configs\drl_ordinary_static.yaml `
  --out ordinary_static_scratch --threads 4 --seed 0

# 24-seed 评估 + DRL-init 单起点 SCA 诊断（读 results/ordinary_capacity.json 的 E1/E2）
..\envs\rsma_sem\python.exe scripts\train_ordinary_static_eval.py --cfg configs\drl_ordinary_static.yaml `
  --ckpt warm=runs\ordinary_static_warm\ckpt_best.pt `
  --ckpt scratch=runs\ordinary_static_scratch\ckpt_best.pt --refine --out results\ordinary_static_eval.json

# 动作空间粗网格诊断（可选）
..\envs\rsma_sem\python.exe scripts\train_ordinary_static_probe.py
```

选定检查点：`runs/ordinary_static/ckpt_best.pt`（= `runs/ordinary_static_scratch/ckpt_best.pt`，iter 570）。
