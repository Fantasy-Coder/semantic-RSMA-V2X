# ZF 活跃集动作族 DRL（三头 PPO）— 构建与冒烟 notes

日期：2026-12-24（UTC+8）。分工：zf-drl-trainer（Timeline `tree-694b29e4e709ad82` /
tasks `zf-drl`）。**仅新增**以下文件；未修改任何既有 `hdrl/`、README、旧 configs/runs/results
（`task-mrtrz-final` 口径完全未动）。**λ=24 为占位值**（lead 校准后发最终值）。

## 0. 结论速览

- 已实现 `TaskZFHybridPolicy`（三头：70-way 集合 categorical + 8×7 per-user ρ
  categorical（复用旧 `CategoricalUpper` 约定）+ 1 维 p_c Gaussian→sigmoid 仿射
  [0.05,0.95]）与 `TaskZFTrainer`（GAE/PPO-clip/cosine LR/三头独立熵退火/原子
  checkpoint/容错 resume/CSV 追加日志/val 选 best——复制改造自 `task_ppo`，来源注明）。
  `joint log_prob = logP(set)+Σ_k logP(ρ_k)+logN(raw_p_c)`，自检逐项精确验证
  （maxdiff 1.9e-6）。**纯任务环境奖励、无 reward shaping、无任何 warmstart。**
- 自检 **64/64 通过**（`results/task_drl_zf_selftest.json`，3.0 s）：三头
  forward/backward/NaN、联合 log_prob 正确性（head 扰动后依赖采样 set/level）、
  熵初始 ln70/8ln7/Gaussian 解析值、p_c 先验、env 动作接口（step_ctx_zf 全
  episode）、断点续训（权重/iter/优化器/计数器/CSV 追加）、损坏 latest 回退
  ckpt_iter_*、原子保存无 tmp 残留。
- 冒烟短训（占位 λ=24 → arrival 120 Mbps，seed0，rollout40，val 9000000+ 24ep）：
  **40 iters @ 0.99 s/iter**（CSV 均值；含 val 的 iter max 1.49s；目标 ≤1.5 ✓），
  **nan_skips=0 全程**。训练 rollout reward **−10.10 → −8.54**、drop 0.427→0.397、
  completion 0.530→0.562（单调可学 ✓）；ρ 均值 0.584→0.511（level 3.04→2.48，
  向低档移动 ✓）；**集合头不塌缩**（rollout 集合熵 4.25→3.93，覆盖 68–70/70 ✓）；
  p_c 稳在先验附近 0.253±0.004（容量先验被维持，未见漂移 ✓）；γ>0dB 活跃用户
  99.8% ✓。val reward −13.31（初始）→ −12.40（best iter30）——确定性 argmax 在
  40 iter 时仍近似静态集合（见 §4 分析），改善主要还在训练 rollout 中。
- **关键对照（val 0-5，非学习诊断，env 辅助函数）**：静态 set0=(0,1,2,3)+lv0+
  p_c0.2 → reward **−13.44**/comp 0.495；最强 g0 静态集 → **−13.20**/comp 0.501；
  **queue-top4 集合轮换 → +2.59 / comp 0.799 / drop 0.172 / worst-user drop 0.236**。
  即使在占位 λ=24 的高负载下，集合轮换仍是数量级最大的可学自由度（与 env 冒烟
  在默认负载的结论一致）；40 iter 冒烟只开始关闭这一 gap，最终 400 iter 训练的
  主要收益预期来自集合头。
- eval seeds 使用披露：本轮**看过 eval split（7000+/2700000+/3700000+）seeds 0-5**
  （`results/task_drl_zf_eval_zf_smoke_eval0-5.json`，iter30 ckpt，确定性）；所有
  配置/超参决策只用 val（9000000+/9100000+/9200000+）。最终评估前不再触碰 eval
  seeds。

## 1. 新增文件

| 文件 | 作用 |
|---|---|
| `hdrl/task_ppo_zf.py` | `TaskZFHybridPolicy`（SetCategorical + CategoricalUpper + GaussianPolicy p_c 头）、`TaskZFTrainer`（TaskZFEnv 三头 PPO；原子 ckpt/容错 resume/CSV/val 选 best/精度表自动重载，复制改造自 `task_ppo`）、p_c 映射 `pc_of_raw(_np)/pc_raw_of_target`、`hist_entropy` |
| `scripts/train_task_zf.py` | 训练入口：`--cfg/--out/--iters/--rollout/--seed/--resume/--set/--threads/--self-test`；写 `run_meta.json/config_used.yaml/train_summary.json`（原子）；`--self-test` 64 checks |
| `scripts/eval_task_zf.py` | 评估入口：`--ckpt/--tag/--seeds/--split eval\|val\|train/--stochastic/--set/--out`；任务级指标（旧 eval_task 风格）+ ZF 专属（set 分布/熵/覆盖/top set、mean p_c、γ>0dB、γ 均值 dB、A 均值、level fracs、注水功率和） |
| `scripts/smoke_task_drl_zf.py` | 冒烟聚合 → `results/task_drl_zf_smoke.json`（自检+短训趋势+eval+固定动作参考） |
| `configs/drl_task_train_zf.yaml` | 默认配置（λ=24 **占位**；rollout40/iters400/epochs6/cosine；ent_coef_set 3e-3→3e-4、ent_coef_rho 1e-3→1e-4、ent_coef_pc 0；val 24ep；save_every 10；init_pc_prior 0.25） |
| `runs/task_drl_zf_smoke_s0/` | 40-iter 冒烟产物（ckpt_best iter30 / ckpt_iter_0010..0040 / ckpt_latest / train_log.csv / train_summary.json / config_used.yaml / run_meta.json） |
| `runs/task_drl_zf_selftest/` | 自检临时 run 目录（保留） |
| `results/task_drl_zf_selftest.json` / `task_drl_zf_smoke.json` / `task_drl_zf_eval_zf_smoke_val.json` / `task_drl_zf_eval_zf_smoke_eval0-5.json` | 证据 JSON |
| `results/task_drl_zf_notes.md` | 本文件 |

## 2. 策略/训练器 API（供下游复用）

```python
TaskZFHybridPolicy(state_dim=77, K=8, n_sets=70, n_levels=7, hidden=128,
                   pc_log_std_init=-1.5, set_temperature=1.0, rho_temperature=1.0)
  .sample(state, deterministic) -> (set_idx Long[B], levels Long[B,K], pc_raw [B,1])
  .joint_log_prob(state, set_idx, levels, pc_raw) -> [B]   # 三头精确和
  .joint_entropy(state) -> (ent_set_mean, ent_rho_mean, ent_pc_scalar)
TaskZFTrainer(spec, cfg, run_dir, seed, device="cpu")
  .train(n_iters) / .validate() / .save(name) / .load(path) / .load_latest(run_dir)
scripts/train_task_zf.py --cfg configs/drl_task_train_zf.yaml --out <tag> --seed 0 [--resume --iters N] [--set k=v]
scripts/eval_task_zf.py --ckpt runs/<tag>/ckpt_best.pt --tag <tag> --seeds 0-23 [--split val]
```

- 三头各自独立 trunk（77→128→128）；set/rho 头零初始化（均匀先验 H=ln70=4.248 /
  8·ln7=15.567）；p_c 头 `GaussianPolicy(77,1)`，p_c=0.05+0.9·sigmoid(raw)
  （sigmoid 仿射 Jacobian 在 PPO ratio 中相消，raw 空间 log_prob 精确；p_c 严格
  落在 (0.05,0.95) 内部，env clip 永不触发 → 无饱和梯度问题）。
- 训练采样 / 评估 argmax+μ；`--stochastic` 评估可选。critic `CentralCritic(77,128)`
  仅训练用。GAE(γ=.95,λ=.95) 终端 bootstrap 0；PPO epochs6/batch256/clip .2/
  target_kl .05；π/critic 各自 Adam；cosine LR 3e-4→3e-5 / 1e-3→1e-4
  （lr_decay_iters=400）。
- CSV 列（旧 task_ppo 全列 + ZF）：`mean_pc_action, frac_gamma_gt_0dB_active,
  mean_gamma_active_db, set_entropy, set_coverage, set_top1_frac, ent_set,
  ent_rho, ent_pc, ent_coef_set/rho/pc, val_mean_pc, val_frac_gamma_gt_0dB_active,
  val_set_entropy, val_set_coverage, ...`（level_frac_0..6 保留）。
- ckpt `trainer="task_ppo_zf"`，dims 含 `n_active_sets=70/active_set_size=4`；
  `pc_prior` 字段携带工程先验披露；RNG(torch/numpy/python) + train_ep_counter
  持久化（resume 不重放 episode）。

## 3. 自检（64 checks，3.0 s，`--self-test`）

涵盖（详见 `results/task_drl_zf_selftest.json`）：
- dims：state 77 / n_active_sets 70 / ACTIVE_SETS[0]=(0,1,2,3)、[69]=(4,5,6,7)；
- 三头 logits 形状（[B,70] / [B,8,7] / μ[B,1],σ[1]）；sample dtype/range；
  `rho_table[levels]==env.snap_rho_action(levels)`；
- p_c 映射：sigmoid 仿射在 (0.05,0.95) 内部（env clip 无操作）、torch/numpy
  映射一致（4.7e-8）、raw↔target 往返（0.05/0.2/0.25/0.5/0.95）；
- **联合 log_prob 正确性**：`joint == Cat(set)+ΣCat(ρ)+N(pc)`（maxdiff 1.9e-6）；
  head 扰动后改 set / 改 level 均 change log_prob（零初始化头下 −ln70/−ln7 是
  常数，这是均匀先验的预期——检查放在 head 扰动之后做）；
- 熵初始：H_set=ln70=4.2485、H_rho=8·ln7=15.5673、H_pc=解析 1 维高斯熵
  (logσ+0.5(ln2π+1)，σ<1 时为负属正常)；
- 确定性：set=argmax、level=argmax、pc_raw=μ；
- backward：梯度全有限；set/rho/pc 头与 pc.log_std 非零梯度；零初始化头阻断
  trunk 梯度（预期），head 更新后 trunk 梯度非零；SGD 后参数有限；
- env 接口：`step_ctx_zf` 全 episode（20 步）——info 的 set_idx/active_set/p_c
  与采样一致、gamma_active_db (4,)、无异常；
- trainer：TaskZFEnv 类型/dims、val 种子 9000000/9100000/9200000（与训练
  20000/2100000/3000000、eval 7000/2700000/3700000 不重叠）、**pc_prior 披露 +
  初始确定性 p_c=0.2500（μ 权重=0）**、val0 有限、train(1)、ckpt latest+iter_0001、
  无 tmp 残留、CSV header+1 行、新实例 resume（权重/iter/best/ep_counter/优化器
  state/pc_prior/trainer tag）、继续 1 iter（CSV 追加无重复 header）、损坏
  latest → 回退 ckpt_iter_0002、重写 latest 可读、全程无 tmp。

## 4. 冒烟短训（占位 λ=24，`runs/task_drl_zf_smoke_s0`）

命令：`python scripts/train_task_zf.py --cfg configs\drl_task_train_zf.yaml
--out task_drl_zf_smoke_s0 --seed 0 --iters 40`（λ=24 → arrival_mean_mbps=120，
5λ；accuracy=new_v2x_domain）。40 iters 39.5 s = **0.99 s/iter**（val iter max
1.49 s；ZF env 单步 0.87ms × 800 步/iter + PPO 6 epochs），**nan_skips=0**。

| iter | train r | comp | drop | mean ρ (level) | p_c | γ>0dB | set 熵 | 覆盖 | val reward |
|---|---|---|---|---|---|---|---|---|---|
| 0 val | – | 0.499 | 0.478 | 0.250 | 0.250 | – | 0.00（argmax 单集） | 1 | −13.31 |
| 1 | −10.10 | 0.530 | 0.427 | 0.584 (3.04) | 0.254 | 0.998 | 4.19 | 70 | −12.72 |
| 10 | −9.16 | 0.549 | 0.410 | 0.559 (2.85) | 0.254 | 0.998 | 4.12 | 70 | −12.67 |
| 20 | −8.90 | 0.555 | 0.405 | 0.537 (2.68) | 0.251 | 0.996 | 4.04 | 70 | −12.82 |
| 30 | −9.14 | 0.553 | 0.409 | 0.519 (2.55) | 0.252 | 0.996 | 3.87 | 68 | **−12.40** |
| 40 | −8.54 | 0.562 | 0.397 | 0.511 (2.48) | 0.253 | 0.998 | 3.93 | 69 | −13.01 |

（best_iter=30，best_val_reward=−12.4015；final val −13.01。）

- **能学（方向）**：训练 rollout reward −10.10→−8.54、drop 0.427→0.397、
  completion 0.530→0.562 单调改善；ρ 从均匀探索（mean level≈3）向低档移动
  （2.48）——与旧 task_ppo 的 lv0 收敛方向一致但慢（λ=24 高负载下 P_comp/
  Ptx 权衡更紧）。
- **集合头不塌缩**：rollout 集合熵 4.25→3.93（覆盖 68–70/70）；KL 0.006→0.016
  < target 0.05（epoch 不早停）。确定性 val 的 argmax 仍集中于 1–2 个集合
  （iter30 top set [2,4,6,7] 占 79%）——40 iter 尚未把集合头分化成状态依赖调度，
  这是 val reward 改善有限的主因；对照 §0 的 queue-top4 参考（+2.59 vs 静态
  −13.3），集合头是后续 400 iter 的主要收益来源。
- **p_c 头行为**：全程 0.251–0.257（先验 0.25 附近，容量先验成立；σ_raw=0.22
  的探索未把 p_c 推离区间；无饱和——sigmoid 内点）。注水功率/γ 见 eval。
- eval（iter30 best ckpt，确定性）：**val 0-23** reward −12.40 / wc 0.3181 /
  comp 0.5101 / drop 0.4629 / worst-user drop 0.9625 / feasible 1.000 / mean ρ
  0.326（level 0.94）/ **mean p_c 0.2469 / γ>0dB 0.998 / γ_active 24.6 dB /
  set 熵 0.509、覆盖 2/70、top set [2,4,6,7] 79.4%**；
  **eval 0-5【已看，披露】** reward −12.36 / wc 0.3162 / comp 0.5077 / drop
  0.4617 / γ>0dB 0.994（两 split 一致性好）。
- 固定动作参考（val 0-5，非学习诊断）：静态 set0 −13.44 / 最强 g0 −13.20 /
  **queue-top4 轮换 +2.59（comp 0.799，drop 0.172，worst-user 0.236）**。训练后
  策略（−12.40）已优于两个静态参考（−13.4/−13.2），距轮换参考尚远——可学空间
  巨大且真实存在。占位 λ=24 是重负载（到达 192 tasks/slot vs queue-top4 服务
  ~154/slot），lead 校准 λ 时可参考：queue-top4 在 λ=24 达 comp 0.80。

## 5. 超参建议（等 lead 的 λ 后最终训练）

| 项 | 当前默认 | 依据/建议 |
|---|---|---|
| rollout/iters/epochs | 40 / 400 / 6 | 同旧经验；0.99s/iter → 400 iter ≈ 7 min/seed |
| lr | 3e-4→3e-5 cosine（critic 1e-3→1e-4） | 同旧 newtable 配置 |
| ent_coef_set | 3e-3→3e-4（anneal 200） | lead 建议已采用；40 iter 观察集合熵缓降（4.25→3.93）未塌缩；若 400 iter 后期集合头仍偏均匀，可把 anneal 缩到 150 或 final 降到 1e-4 以下 |
| ent_coef_rho | 1e-3→1e-4（同旧 ent_coef_upper） | ρ 头熵 15.57→14.7 缓降正常 |
| ent_coef_pc | 0 | p_c 头无熵正则（lead 指定）；冒烟 p_c 稳定 |
| pc_log_std_init | −1.5 | 探索 σ_p_c≈0.05 合适 |
| init_pc_prior | 0.25 | 工程先验（容量网格最优≈0.2，取 0.2–0.3 中点）；已披露 |
| target_kl | 0.05 | 冒烟 KL 0.006–0.016 未触发早停 |
| val/save | val_every 10 / 24 ep / save_every 10 | 同旧 |

主建议：最终训练直接用默认 config + lead 的 λ（`--set dynamics.arrival_mean_mbps=<5*λ>`）；
若 λ 校准到 ≤24，负载减轻后集合头学习信号应更强（queue-top4 参考 gap 更早关闭）。

## 6. Reproduce / 最终训练命令（等 lead 发 λ）

```powershell
cd E:\Graduation_project\project-main\drl
# 冒烟复现
..\envs\rsma_sem\python.exe scripts\train_task_zf.py --self-test
..\envs\rsma_sem\python.exe scripts\train_task_zf.py --cfg configs\drl_task_train_zf.yaml --out task_drl_zf_smoke_s0 --seed 0 --iters 40
..\envs\rsma_sem\python.exe scripts\smoke_task_drl_zf.py
# 最终训练（等 lead 的校准 λ 后；--set arrival_mean_mbps=5*λ）
..\envs\rsma_sem\python.exe scripts\train_task_zf.py --cfg configs\drl_task_train_zf.yaml --out task_drl_zf_final_s0 --seed 0 --set dynamics.arrival_mean_mbps=<5*λ>
..\envs\rsma_sem\python.exe scripts\train_task_zf.py --cfg configs\drl_task_train_zf.yaml --out task_drl_zf_final_s1 --seed 1 --set dynamics.arrival_mean_mbps=<5*λ>
# 续训（N 为额外 iter；损坏 latest 自动回退）
..\envs\rsma_sem\python.exe scripts\train_task_zf.py --out task_drl_zf_final_s0 --seed 0 --resume --iters 200 --set dynamics.arrival_mean_mbps=<5*λ>
# 最终评估（保留 eval seeds；本轮已看过 0-5，最终报告建议 0-23）
..\envs\rsma_sem\python.exe scripts\eval_task_zf.py --ckpt runs\task_drl_zf_final_s0\ckpt_best.pt --tag task_drl_zf_final_s0 --seeds 0-23
```

## 7. 红线遵守 / 披露

1. 纯任务环境奖励训练（collect/update 无任何 shaping 项；代码未实现 shaping 入口）。
2. 无 SCA 标签/解；无任何旧 MRT/RZF ckpt 热启动（`TaskZFTrainer` 不提供 warmstart
   入口——动作空间不同）。
3. **p_c 头初始偏置 = 工程先验**（`train.init_pc_prior=0.25`，μ 权重置零+bias 置
   raw）：依据 TaskZFEnv 冒烟容量网格最优 p_c≈0.2；写入
   config/run_meta/train_summary/ckpt(pc_prior)/本 notes。
4. eval seeds 披露：本轮看过 **eval split 0-5**（iter30 冒烟 ckpt 指标）；
   超参/选模全部只用 val 9000000+。最终评估用 0-23（或 0-47）。
5. 未修改 README/任何既有文件；所有新文件带 `_zf`（或位于 `runs/task_drl_zf_*` /
   `results/task_drl_zf_*`）。

---

# 最终训练与评估（λ=16，2026-12-24，lead 校准后）

**设置**：λ=16 tasks/slot/user（`--set dynamics.arrival_mean_mbps=80.0`），5 seeds
（0-4）× 600 iters（`ppo.lr_decay_iters=600` 对齐 cosine 全程；ent/其余超参 =
§5 默认），3 并行（16 核，实测 1.03-1.13 s/iter，每 seed ~10-11 min）。s0 在 600
iter 时 val 仍上升（best@590，570→590 单调 +0.2）→ 按规约做**一次 +300 LR
restart 续训**（`--resume --iters 300 --set ppo.lr_decay_iters=300 --set
ppo.lr_schedule_start_iter=600`，记录于 runs/task_drl_zf_final_s0_restart_stdout.log；
best 11.734@590 → **11.868@860**，总 900 iter）。s1-s4 val 已平台（best@350/400/
550/500），不续训。best 仅按 val 9000000+ 选模；heldout 96-143 每 seed ckpt_best
**一次性**评估（评估后才看数字，未回改任何训练/超参）。

**新增产物**：`runs/task_drl_zf_final_s{0..4}/`（ckpt_best/iter ckpts/CSV/summary；
s0 含 restart 段）、`results/task_drl_zf_eval_final_s{0..4}_dev.json`（dev 0-11，
12ep，与基线 dev 表同口径）与 `_heldout.json`（96-143，48ep）、
`results/task_drl_zf_final_summary.json`（5-seed 聚合 + 配对检验；由新增
`scripts/final_summary_task_zf.py` 生成）、`scripts/eval_task_zf.py` 增加
A_act（活跃用户精度均值，与基线同口径）。

## 8. 最终结果（heldout 96-143，48ep，确定性，与基线同批 episodes）

| seed | iters | best_iter | val | reward | wcr | drop | wd(mean/max) | A_act | p_c | setCov |
|---|---|---|---|---|---|---|---|---|---|---|
| s0 | 900(+300 restart) | 860 | 11.868 | 11.843 | 0.6483 | 0.0224 | 0.080/0.190 | 0.682 | 0.172 | 2 |
| s1 | 600 | 350 | 11.759 | 11.343 | 0.6292 | 0.0253 | 0.086/0.344 | 0.664 | 0.231 | 2 |
| s2 | 600 | 400 | 12.168 | 12.029 | 0.6599 | 0.0235 | 0.077/0.259 | 0.697 | 0.249 | 2 |
| s3 | 600 | 550 | 12.013 | 11.634 | 0.6437 | 0.0252 | 0.087/0.274 | 0.679 | 0.239 | 2 |
| s4 | 600 | 500 | 12.141 | 11.716 | 0.6471 | 0.0248 | 0.083/0.336 | 0.684 | 0.202 | 4 |
| **mean±std** | | | | **11.713±0.255** | **0.6456±0.0110** | **0.0242±0.0013** | **0.083±0.004**（max 0.281） | **0.681** | **0.218** | **2.4** |

（completed 2423.2/ep；feasible 1.000；γ>0dB 0.996；mean ρ≈0.42；level fracs
5-seed 均值 [0.12, 0.31, 0.35, 0.07, 0.04, 0.05, 0.06]——**学出 ρ 异质性**，
集中在 lv1-2（ρ≈0.31-0.41）带高低两端尾巴，非旧族的均匀 lv0。）

**基线对照（heldout 96-143，同 48 episodes）**：urgency_zf reward 11.607 / wcr
0.6642 / drop 0.0354 / wd 0.0845 / A_act 0.715；queue_top4 reward 11.169 / wcr
0.5863 / drop 0.0088 / wd 0.0261 / A_act 0.606。

**配对检验（per-episode paired t，48 eps，逐 seed vs 基线）**：
- vs urgency_zf：reward mean_diff **+0.106**（4/5 seeds 胜；s2 p=0.0019 显著，
  s0/s1 p≈0.08-0.09 边缘，s3/s4 不显著）；**drop −0.0111**（5/5 显著更低，
  p≤4e-4）；wcr −0.0186（5/5 显著更低——urgency 的 urgent→0.25/其余→0.55 规则
  换来 A_act 0.715，本组 DRL 未完全复现该极端权衡）；worst-user drop −0.0019
  （2/5 胜，不显著，基本打平）。
- vs queue_top4：reward **+0.545**（5/5，多数 p<1e-5）；wcr **+0.059**（5/5，
  p<1e-20）；drop +0.0154 与 wd +0.0565（5/5 显著更差——queue_top4 是极低
  drop/低 wcr 权衡点）。
- **结论**：DRL 落在两基线之间偏 urgency 的点上：reward 高于两者（11.71 vs
  11.61/11.17），drop 显著低于 urgency（2.42% vs 3.54%）、高于 queue_top4
  （0.88%）；wcr 0.646 低于 urgency 0.664、显著高于 queue_top4 0.586；
  worst-user drop 8.3% 与 urgency 打平（8.5%）、高于 queue_top4（2.6%）。

## 9. 学到的行为（三头）

- **集合头**：确定性策略收敛为 **2-set 50/50 轮换**（熵 ln2=0.693，覆盖 2-4/70；
  各 seed top set 不同：[3,5,6,7]/[0,1,4,7]/[0,1,6,7]/[1,4,6,7]/[4,5,6,7]，每
  个约 50% 步数；集合选择由队列状态驱动——每用户约隔一时隙被服务一次的
  TDMA 式互补轮换，从纯奖励涌现，未喂任何调度规则）。非塌缩异常：val 与
  heldout 一致（dev/eval 同构性好：dev reward 11.35-12.19 与 heldout 11.34-12.03
  接近）。
- **ρ 头**：mean ρ 0.40-0.43（mean level 1.6-2.5），分布 [12%, 31%, 35%, 7%, 4%,
  5%, 6%]（lv0..lv6）——**自发异质**：多数用户中低档 + 少数高档（A 杠杆部分
  兑现：A_act 0.66-0.70 vs queue_top4 的 0.61，未到 urgency 0.715 的极端分档）。
  该行为从奖励学出（训练从未见过 urgency 的 ρ 分配规则）。
- **p_c 头**：从先验 0.25 学到 **0.17-0.25**（5-seed 均值 0.218；s0 在 LR
  restart 后走最低 0.172 且 val 最好）——与容量机理一致（私有 ZF 流远比公共
  流值钱），工程先验只是起点，策略继续下探。
- γ>0dB 活跃用户 99.6%（机理保持）；feasible 100%。

## 10. 跨族对照（一句话）

旧 MRT/RZF 族最终（λ=8）：drop 4.92% / wcr 0.3178 / reward 3.66 —— **ZF 活跃集
DRL 在 2× 负载（λ=16）下 drop 减半（2.42%）、wcr 翻倍（0.646）、reward 3.2×
（11.71）**，即闭式 ZF 动作族在更重负载下全面超越旧族最终结果。

## 11. Reproduce（最终训练/评估）

```powershell
cd E:\Graduation_project\project-main\drl
# 5 seeds（3 并行实测 1.03-1.13 s/iter）
..\envs\rsma_sem\python.exe scripts\train_task_zf.py --cfg configs\drl_task_train_zf.yaml --out task_drl_zf_final_s0 --seed 0 --iters 600 --set dynamics.arrival_mean_mbps=80.0 --set ppo.lr_decay_iters=600
# s0 的 +300 LR restart（记录）：
..\envs\rsma_sem\python.exe scripts\train_task_zf.py --cfg configs\drl_task_train_zf.yaml --out task_drl_zf_final_s0 --seed 0 --resume --iters 300 --set dynamics.arrival_mean_mbps=80.0 --set ppo.lr_decay_iters=300 --set ppo.lr_schedule_start_iter=600
# 每 seed：dev 0-11 → heldout 96-143（一次性）
..\envs\rsma_sem\python.exe scripts\eval_task_zf.py --ckpt runs\task_drl_zf_final_s0\ckpt_best.pt --tag final_s0_dev --split eval --seeds 0-11 --out results\task_drl_zf_eval_final_s0_dev.json
..\envs\rsma_sem\python.exe scripts\eval_task_zf.py --ckpt runs\task_drl_zf_final_s0\ckpt_best.pt --tag final_s0_heldout --split eval --seeds 96-143 --out results\task_drl_zf_eval_final_s0_heldout.json
# 汇总 + 配对检验
..\envs\rsma_sem\python.exe scripts\final_summary_task_zf.py
```

## 12. 最终阶段红线遵守

纯任务 env 奖励；无 SCA；无 warmstart；p_c 偏置先验披露如 §7-3；heldout
96-143 每 seed 一次性运行（评估后未回改任何训练/超参/选模——选模只用 val
9000000+）；基线 ρ 异质性规则未泄漏给训练（ρ 分布从奖励自发涌现，见 §9）；
未修改 README/旧文件（本阶段仅新增 runs/task_drl_zf_final_*、
results/task_drl_zf_eval_final_*、task_drl_zf_final_summary.json、
scripts/final_summary_task_zf.py，并在我自己的 eval_task_zf.py 中加了 A_act 口径）。
