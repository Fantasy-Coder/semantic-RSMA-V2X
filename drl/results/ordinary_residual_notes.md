# ordinary_residual —— κ=0 主 cell 上复数波束残差动作的检验（简短 notes）

## 设置
- cell：`K=8, M=4, η=0.6, κ=0.0, s̄=50 Mbps, ρ_c=0.25`；观测 `obs_mode=v1`（上层 state 29 维，下层 state⊕ρ 37 维）；PPO 超参沿用 `configs/drl_ordinary_static.yaml`（rollout 256、epochs 10、batch 256、lr 1e-3、ent_coef 1e-3、hidden 128、MLP、early stop patience 25×val_every 10、`select_by=raw`）。
- 动作：`train.beam_residual_scale=0.5`；下层动作 `25 → 97` 维（`1+3K + 2(K+1)M = 25+72`），后 72 维解码为 (K+1,M) 复数残差，`hdrl.common.build_W` 在归一化 MRT/RZF 混合方向上叠加 `0.5·residual` 后重新归一化，功率恒等式不变。共享 `hdrl/` 未改；新增仅 `configs/drl_ordinary_residual.yaml`、`scripts/train_ordinary_residual.py`、`scripts/train_ordinary_residual_eval.py`。
- 训练：全部 500 iter 上限（`--max-seconds 220` 保护，均未触墙钟）；残差 log_std 初始 −1.5（σ≈0.223 raw，等效残差幅度约 0.32，避免开局扰动把可行率打到 0；smoke 用 −1.0 时首个 rollout 可行率仅 0.26）。seed=0。**全程未调用 SCA**（训练/评估脚本均不 import expert/drl_refine；评估只有确定性策略前向 raw）。
- 评估：seeds 3000–3023（24 个，与 E1/E2/fullbeam/ordinary_static 同 seed 同信道 `eval_channel`），确定性策略 raw；参考值读取 `results/ordinary_capacity.json` 与 `results/ordinary_fullbeam_REPORT.json`，静态对比读取 `results/ordinary_static_eval.json`。

## 三个 run
| run | 初始化 | iters_done | best_iter | best_val | 耗时 s | 末轮 rollout feas（含探索噪声） | ckpt |
|---|---|---|---|---|---|---|---|
| `ordinary_residual_warm` | 静态 `runs/ordinary_static/ckpt_best.pt`（iter 570）部分迁移：trunk/upper/lower 前 25 维输出+log_std+critic；残差 72 维输出零初始化 | 500 | 340 | 0.52371 | 169.4 | 0.922 | `runs/ordinary_residual_warm/ckpt_best.pt` |
| `ordinary_residual_scratch` | 随机初始化（97 维，残差 log_std 置 −1.5） | 500 | 500 | 0.51423 | 174.8 | 0.973 | `runs/ordinary_residual_scratch/ckpt_best.pt` |
| `ordinary_residual_frozenbase`（额外诊断） | 同 warm，但梯度 hook 冻结全部旧参数（trunk/upper/lower 前 25 维输出与 log_std），**只训练 72 维残差头**（critic 照常）；已核对旧参数与源 ckpt 逐位差 0 | 450（早停；best 200） | 200 | 0.52371 | 150.8 | 0.828 | `runs/ordinary_residual_frozenbase/ckpt_best.pt` |

说明：`train_ordinary_static.py` 的 wall-clock 包装（每次 `train(1)`）会令验证/早停每 iter 触发；本脚本改为每次 `train(val_every)` 分块，保持与静态训练一致的 10-iter 验证节奏。`--freeze-base` 是额外控制实验（检验"基准动作固定时残差头能否单独改进"），不属于主 PPO 对比。

## raw 评估（seeds 3000–3023，确定性，无 SCA）
| 策略 | raw 均值 Mbps | std | 可行率 | raw/E1 | vs static primary 530.44 | vs fullbeam 572.12 |
|---|---|---|---|---|---|---|
| ordinary_static scratch（primary，子空间 25 维） | 530.44 | 79.79 | 1.000 | 0.3246 | — | −41.7 |
| ordinary_static warm（子空间 25 维） | 514.41 | — | 1.000 | 0.3148 | −16.0 | −57.7 |
| **residual warm** (best iter 340) | **524.53** | 78.33 | 1.000 | 0.3210 | **−5.91** | −47.59 |
| **residual scratch** (best iter 500) | **535.97** | 93.32 | 1.000 | 0.3280 | **+5.54** | −36.15 |
| residual frozenbase diag (best iter 200) | 522.60 | — | 1.000 | 0.3206 | −7.84 | −49.52 |
| fullbeam equiv_v1（参考，已有结果） | 572.12 | — | 1.000 | 0.3501 | +41.7 | — |
| E1（多起点 SCA 参考） | 1634.04 | 138.96 | — | 1 | — | — |

逐 seed 配对差（residual − static scratch，n=24）：
- warm：−5.91 ± 4.15 Mbps，t=−6.98，p<1e-4，仅 1/24 seed 更高；
- scratch：+5.54 ± 118.16 Mbps，t=0.23，p=0.82，13/24 seed 更高（≥0 13，<0 11）——**远不显著，且 std 比静态更大**；
- frozenbase diag：−7.84 ± 4.60 Mbps，t=−8.35，p<1e-4，0/24 seed 更高。
- （对照：residual scratch 相对 static warm 为 +21.57 ± 104.85，p=0.32，12/24 胜；residual warm 相对 static warm 为 +10.12 ± 105.37，p=0.64，15/24 胜。）

## 残差幅度与动作饱和（best ckpt，24 seeds 均值）
| 指标 | residual warm | residual scratch | frozenbase diag | static scratch（参考） |
|---|---|---|---|---|
| 残差 raw RMS（72 维） | 0.429 | 0.266 | 0.316 | — |
| 激活私有波束（argmax β）等效残差幅度 `0.5·‖res_b‖` | 0.1476 | 0.1197 | 0.3272 | — |
| 激活私有波束方向转角（度） | 7.97° | 6.29° | 17.05° | — |
| 公共波束残差幅度 / 转角 | 0.1409 / 7.69° | 0.1485 / 7.78° | 0.3313 / 17.30° | — |
| 所有私有波束残差幅度均值 / 最大 | 0.596 / 1.000 | 0.381 / 0.492 | 0.452 / 0.585 | — |
| `|μ_res|/σ_res` 均值（确定性均值 / 探索噪声） | 1.37 | 1.00 | 1.19 | — |
| `pcf` 均值（min–max） | 0.841 (0.791–0.877) | **0.950 (0.950–0.950，24/24 顶到 0.95 上限)** | 0.645 (0.607–0.667) | 0.645 (0.607–0.667) |
| rho：均值 / 全在 ρ_min 的用户比例 | 0.25 / 100% | 0.25 / 100% | 0.25 / 100% | 0.25 / 100% |
| β 最大分量均值（熵） | 1.000 (1.1e-4) | 0.9999 (1.6e-3) | 1.000 (3.5e-5) | 1.000 (3.5e-5) |
| α 最大分量均值 | 0.9988 | 0.9186 | 0.9929 | 0.9929 |
| `mix` 均值 | 0.145 | 0.126 | 0.098 | 0.098 |

要点：
1. 残差动作**确实被用起来了**：确定性策略在激活私有波束上产生 0.12–0.33 的等效残差幅度、6.3°–17.1° 的方向偏转；`|μ_res|/σ_res`≈1.0–1.37，不是零均值/纯噪声。残差本身无硬界（raw 由无界高斯输出），未见"顶到上限"的饱和；但有效幅度远小于 1（基准方向单位长度），且**大量残差维度浪费在 β≈0 的未激活私有波束上**：72 维残差里，每个状态真正影响 W 的只有公共波束 2M 维 + 激活私有波束 2M 维（约 16 维），其余私有波束残差幅度虽达 0.38–1.0 但对发射波束无贡献（功率为 0）。
2. 其它动作仍高度饱和：ρ 始终全在 ρ_min=0.25（100% 用户）；β 仍 one-hot（仅 1 个私有流激活）；α 仍集中在单用户（0.92–0.999）；mix 仍偏 MRT（0.10–0.145）。scratch 残差策略把 **p_c 推到 0.95 上限（24/24 seeds，pcf=0.950）**，走的是"更 NOMA 化"的角点，而不是靠波束自由度精细干扰管理；warm 的 pcf=0.841 未顶格（静态 0.645），frozenbase 因基准动作冻结仍为 0.645。
3. **可行率保持**：三个残差策略在 24 个评估 seed 上确定性动作全部可行（24/24，power_ok/a_feasible/c_min_ok 均 100%）。但训练 rollout 含探索噪声时可行率下降（warm 末轮 0.922、scratch 0.973、frozenbase 0.828；warm/frozen 的 val 可行率偶有 0.9844）——残差探索确实增加了不可行风险，PPO 靠降低噪声/调基座动作维持了确定性可行。

## 结论（回答 lead 的问题）
- **在 κ=0、K8M4、v1 29 维观测、PPO 与静态同超参、500 iter 预算下，把下层动作从 25 维 MRT/RZF 混合子空间放开到 97 维（+72 复数残差，scale=0.5）没有显著提升确定性 raw sum_c_mbps。** 最好的 residual scratch 为 **535.97 Mbps**，仅比静态 primary 530.44 高 **+5.54 Mbps（+1.0%）**，配对差 std 118 Mbps、p=0.82、13/24 胜，不构成统计显著；warm-start + 零初始化残差为 524.53（−5.91，p<1e-4，1/24 胜）；额外的"冻结基座、只训残差头"诊断为 522.60（−7.84，0/24 胜），即使激活波束偏转 17° 也稳定掉点。三者都远低于 fullbeam equiv_v1 的 572.12（最好差 −36.1 Mbps）和 E1 1634.04（最好 0.328×E1）。
- **可行率在确定性评估下保持 100%**（24/24），但探索期可行率下降；**pcf/ρ 饱和未被残差消除**（scratch 甚至把 pcf 顶到 0.95 上限；ρ 仍 100% 贴 0.25；β 仍 one-hot；α 仍近单用户；mix 仍近 MRT）。
- 机理解读（供参考，未单独做因果实验）：72 维残差中因 β≈one-hot 只有约 16 维有效；v1 观测只有每用户 3 个统计量（无信道相位/方向），策略难以从奖励中推断提升容量的复方向；共享优势函数下大量无关残差维度贡献高方差梯度，最终学到的确定性残差（尤其 frozenbase 的 17° 偏转）反而偏离 MRT/RZF 局部最优。若要继续追残差方向，更可能需要 `obs_mode=channel`（含信道方向）、残差低维/门控参数化、或利用已有 fullbeam 教师做监督/模仿初始化，而不是仅靠 v1 观测的 PPO 从零探索 72 维残差。
- 限制：每个 run 仅 500 iter、单 seed 0；未扫描 scale∈{0.35,0.5} 或更长训练；结论仅限本配置与本次预算，不宣称残差动作空间在更长训练/更强观测下必然无效。

## 产物
- 配置：`configs/drl_ordinary_residual.yaml`
- 训练：`scripts/train_ordinary_residual.py`（支持部分 warm start / `--freeze-base` 诊断 / `--max-seconds` 分块预算）
- 评估：`scripts/train_ordinary_residual_eval.py`（确定性 raw + 残差幅度/转角/μ/σ + 配对统计；无 SCA）
- 完整逐 seed 结果：`results/ordinary_residual_eval.json`（`runs.{warm,scratch,frozenbase_diag}.{meta,summary,rows}`；`primary_run=scratch` 仅表示三 run 中 raw 均值最高，不代表显著优于静态）
- 训练日志：`runs/ordinary_residual_warm/`、`runs/ordinary_residual_scratch/`、`runs/ordinary_residual_frozenbase/`（`train_stdout.log`、`train_log.csv`、`train_meta.json`、`ckpt_best.pt`、`ckpt_latest.pt`）；评估日志 `runs/ordinary_residual_warm/eval_stdout.log`；`runs/ordinary_residual_smoke/` 是 2-iter 连通性 smoke（res_log_std=-1.0，未用于任何结论）
- 未修改任何既有文件（`hdrl/`、`README.md`、其他 configs/results/runs 均只读）；未调用 SCA；未删除文件。
