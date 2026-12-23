# p_c 去饱和公平改进尝试 notes（仅 val 选择；额外变体，不替换主 p4）

日期：2026-12-24（UTC+8）。目标：针对 DRL 的 `pcf≈0.95` 饱和（启发式 pcf≈.873），尝试在训练期给高 p_c 加轻正则/塑形，把 lower 公共功率从 .95 边界挪开，看能否提高 wcr（不显著损 drop/reward）。所有训练/eval 在新表 `new_v2x_domain` 下；无 SCA 标签；best 仅按 val（9000000+，24 eps）选；最终评估用原 env reward（drop_penalty=2.0、backlog=.02）；**主 p4/5-seed 结果文件未覆盖、主结果不替换**。

## 0. 结论（如实）

1. **把 p_c 从 .95 移开并未提高 wcr，反而在“只降 p_c、其余动作不变”时单调变差**：
   - 诊断（val，不重训）：从 p4 s2 best 把 lower.mu.bias[0] 平移 −shift（raw 单位）→ pcf .95→.945→.922→.874→.824→.774 时，val reward 3.804→3.804→3.614→2.585→0.736→−0.591→−1.543，wcr .319→.317→.307→.289→.277→.269，drop .047→.050→.070→.105→.131→.150。**在现有 beta/alpha/mix 下 p_c≈.95 是局部最优**；单降 p_c 明显损 reward/drop。
2. **对“已执行 p_c”加惩罚（pcA/B/C）完全无效**：由于 `lower_transform` 把 `p_c = clip(0.2+0.25·raw, 0, .95)`，而 p4 best 的 raw p_c 均值约 **3.59**（min 3.18、max 3.85；cap 对应 raw=3.0），确定性 p_c 始终被 clip 在 .95 → 对 raw 无梯度，`pcf` 仍 .9500，wcr 未升（val best 3.8041–3.8286 vs p4 s2 3.8041，基本噪声）。
3. **改为对 pre-clip raw p_c 正则（rA/B/C，λraw=.02–.03、LR 1.2–1.5e-4、240 iters）**：raw 被拉低很慢，240 iters 后 `pcf` 仅从 .9500 到 .9496–.9498（几乎没动）；val best 3.812–3.852（+0.008~+0.048，峰值在早期 iter，final val 3.76–3.76），**wcr 仍 ~.318–.319（val），无实质提升**。
4. **直接平移 lower.mu.bias[0]（−0.75/−0.90）+ raw-pc hinge + 240 iters 续训（sA/B/C）**：shift −0.9 在 iter1 把 pcf 降到 .870（val .74），但训练中 p_c **自然回升**：iter20 .914 → iter50 .939 → iter100 .943 → iter120 .947 → iter240 .9474；**最终 pcf 又回到 .947–.950**，val 恢复并略超 p4（s2 best val 3.895 vs 3.804；s0 3.933 vs 3.812；s3 4.024 vs 3.955；s4 3.898 vs 3.781；s1 3.581 vs 3.612 略低）。说明**原奖励梯度会把 p_c 推回 .95**；收益主要来自“从 p4 best 再续训 240 iters（LR restart）”而非 p_c 降低。
5. 选 val 最好的 **sB 变体**（shift −0.90 + raw-pc hinge λraw=.01 + fresh 240 iters LR 1e-4→1e-5，初始化自各 seed p4 best）做 **5-seed eval 0–47**（新表，原 reward）：
   - **reward 3.9804 ± 0.1323**（p4 5-seed 3.9140 ± 0.1451，**+0.066**；urgency 3.6999）；
   - **wcr 0.3214 ± 0.0013**（p4 0.3206，**仅 +0.0008**；urgency 0.3314 —— **仍低 0.0100，没有接近 .33**）；
   - drop **0.0433 ± 0.0027**（p4 .0446，−.0012；urgency .0540）；completion **.8284 ± .0017**（p4 .8273；urgency .8193）；worst-user drop mean **.1111 ± .0094**（p4 .1143；urgency .1262）；worst-user drop max mean .2607（p4 .2579；urgency .2556）；completed/ep 1058.58 ± 2.23（p4 1057.22；urgency 1047.0）；mean accuracy completed **.38795 ± .00089**（p4 .38749；urgency .40449）。
   - **mean_pcf = 0.9490**（p4 .9500）—— **p_c 并没有被移开**；level fracs 仍 [.8703, .1297, 0,0,0,0,0]（p4 [.8685, .1315]）。
   - 与 urgency 48ep 配对（diff=urgency−sB）：reward −0.2805（t −2.412，p **0.0198**，18/48 urgency 更高 → sB 更高）；wcr +0.01004（t 5.940，p **3.3e-07**，37/48 urgency 更高）→ **wcr 仍显著低于 urgency**。
   - **判断**：sB 5-seed eval 在 reward/completion/drop/wd 均值上比 p4 略好（+0.066 reward），但 **wcr 几乎不变（+0.0008）、p_c 饱和未改变**，不构成“目标达成”（目标：wcr 提高/接近 .33，或不明显损 drop/reward 下提升 reward）。按 lead 指示“最终产出只作为额外变体，不替换主 p4 除非 5seed eval 确实更好”——**保持主 p4 为正式结果，sB 列为额外变体**（若 lead 希望以“更长训练变体”名义采纳 sB，ckpt 与 JSON 已备齐：5-seed reward 3.9804、wcr .3214、pcf .9490，需说明 p_c 机制未生效）。

## 1. 探针汇总（全部单 seed s2，从 p4 s2 best = `runs/task_drl_newtab_L8_s2_p4/ckpt_best.pt`(iter1070, val 3.8041) 续训/初始化；val 为原 reward；均新表、无 SCA）
| probe | 训练改动（仅训练期） | val best (iter) | val final | final val pcf | final val wcr | 备注 |
|---|---|---|---|---|---|---|
| 参考 p4 s2 | 无 | 3.8041 (1070) | – | .9500 | .3191 | val best wc .31905，drop .04687，wd .11336 |
| pcA | 已执行 p_c hinge λ=.5 target .85；LR 8e-5→8e-6/240 | 3.8286 (1080) | 3.7881 | .9500 | .3188 | pcf 不变；噪声级 |
| pcB | 已执行 p_c hinge λ=2.0 target .85；同上 LR | 3.8041 (1070) | 3.7878 | .9500 | .3185 | 无效 |
| pcC | 已执行 p_c 双侧 λ=1.0 target .87；同上 LR | 3.8041 (1070) | 3.7273 | .9500 | .3181 | 无效 |
| rA | pre-clip raw p_c hinge λraw=.03 target raw 2.6 (p_c .85)；LR 1.5e-4→1.5e-5/240 | 3.8497 (1150) | 3.7616 | .9497 | .3185 | pcf 几乎没动 |
| rB | raw p_c hinge λraw=.03 target raw 2.8 (p_c .90)；LR 1.5e-4 | 3.8522 (1180) | 3.7585 | .9498 | .3183 | 同上 |
| rC | raw p_c 双侧 λraw=.02 target raw 2.6；LR 1.2e-4 | 3.8119 (1080) | 3.7628 | .9496 | .3185 | 同上 |
| sA | bias[0] shift −0.75 + raw-pc hinge λraw=.01 target 2.6；fresh 240 iters（init_model_from p4 s2 best；LR 1e-4→1e-5；ent_upper const 1e-4） | 3.7979 (240) | 3.7979 | .9496 | .3187 | shift 后 iter1 pcf .902 → 回升 |
| **sB** | bias[0] shift **−0.90** + raw-pc hinge λraw=.01 target 2.6；fresh 240 iters；LR 1e-4→1e-5 | **3.8950 (150)** | 3.7332 | **.9494** | .3187 | shift 后 iter1 pcf .870 → iter240 .9474；val best wc .3198, drop .04492, wd .10808 |
| sC | 同 sB 但 LR 1.5e-4→1.5e-5 | 3.7826 (140) | 3.6862 | .9492 | .3184 | 噪声更大 |

- 探针运行耗时约 170–228 s each（240 iters，3 并行时 val 含在内）；全部 `nan_skips=0`、feasible 1.0、atomic ckpt、best 仅 val。
- shift 记录（`train_summary.pc_shift`）：sB seeds 0–4：`lower_pc_raw_shift=-0.9`，bias_pc_before ≈2.46–2.47 → after ≈1.56–1.57（`lower.mu.bias[0]`）；`init_model_from` 指向各 seed 的 p4 best；shaping 仅 `raw_pc_reg_weight=0.01, raw_pc_reg_target=2.6, raw_pc_reg_hinge_only=true`（对 pre-clip raw p_c 的 −0.01·max(0,raw−2.6)^2；val/eval 原 reward）。

## 2. 额外变体 sB：5-seed eval 0–47（确定性，原 env reward，accuracy_source=new_v2x_domain）
| seed | sB run dir / ckpt_best.pt | ckpt_iter | val best | eval reward | completed/ep | completion | wcr | drop | wd mean | wd max | mean acc completed | pcf | mean_level |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `runs/task_drl_newtab_pcshift_sB_s0/ckpt_best.pt` | 240 | 3.9331 | 4.1491 | 1061.04 | .8303 | .3231 | .0402 | .0986 | .3023 | .3892 | .9493 | .140 |
| 1 | `runs/task_drl_newtab_pcshift_sB_s1/ckpt_best.pt` | 120 | 3.5805 | 3.7848 | 1055.12 | .8256 | .3198 | .0476 | .1241 | .2595 | .3874 | .9479 | .131 |
| 2 | `runs/task_drl_newtab_pcshift_sB/ckpt_best.pt` | 150 | 3.8950 | 4.0046 | 1058.88 | .8286 | .3206 | .0424 | .1082 | .2341 | .3869 | .9496 | .123 |
| 3 | `runs/task_drl_newtab_pcshift_sB_s3/ckpt_best.pt` | 230 | 4.0237 | 3.9447 | 1058.04 | .8279 | .3212 | .0440 | .1154 | .2576 | .3879 | .9493 | .130 |
| 4 | `runs/task_drl_newtab_pcshift_sB_s4/ckpt_best.pt` | 90 | 3.8983 | 4.0186 | 1059.83 | .8293 | .3221 | .0426 | .1092 | .2500 | .3884 | .9487 | .130 |
| **mean±std** | 5 seeds | | | **3.9804 ± 0.1323** | **1058.58 ± 2.23** | **.8284 ± .0017** | **.3214 ± .0013** | **.0433 ± .0027** | **.1111 ± .0094** | **.2607 ± .0253** | **.38795 ± .00089** | **.9490** | **.1297** |

level fracs（5-seed mean）**[.8703, .1297, 0, 0, 0, 0, 0]**；feasible 全部 1.000；mean_pcf .9490。

### 对比（eval 0–47，新表）
| 指标 | sB 5-seed（额外变体） | p4 5-seed（主结果，未改） | urgency 48ep |
|---|---|---|---|
| reward | **3.9804 ± 0.1323** | 3.9140 ± 0.1451 | 3.6999 |
| wcr | **0.3214 ± 0.0013** | 0.3206 ± 0.0019 | **0.3314** |
| drop | **0.0433 ± 0.0027** | 0.0446 ± 0.0027 | 0.0540 |
| completion | **0.8284 ± 0.0017** | 0.8273 ± 0.0030 | 0.8193 |
| worst-user drop mean | **0.1111 ± 0.0094** | 0.1143 ± 0.0055 | 0.1262 |
| worst-user drop max | 0.2607 ± 0.0253 | 0.2579 ± 0.0377 | 0.2556 |
| completed/ep | **1058.58 ± 2.23** | 1057.22 ± 3.87 | 1047.00 |
| mean acc completed | 0.38795 ± 0.00089 | 0.38749 ± 0.00092 | **0.40449** |
| mean_pcf | 0.9490 | 0.9500 | ~0.873（lead 报告） |
- sB − p4：reward +0.0663、wcr +0.00079、drop −0.00125、completion +0.00107、wd mean −0.00319、wd max +0.00277、completed +1.37/ep、mean acc +0.00046、pcf −0.00104。
- sB 与 urgency 配对（48 eps，diff=urgency−sB）：reward −0.2805（t −2.412，p **0.0198**，urgency 更高 18/48）；wcr +0.01004（t 5.940，p **3.3e-07**，urgency 更高 37/48）→ **wcr 仍显著低**；drop 与 wd mean 优于 urgency（差 −0.0106 / −0.0152），mean acc 低 0.0165。

## 3. 最终判断
- **未达成 wcr 提升目标**：所有变体 final pcf 都回到 .947–.950（sB 5-seed .9490），wcr 仅 +0.0008（sB）或更低（其余），远未接近 .33；且“单降 p_c 不改 beta/alpha”在 val 上单调变差。
- **原因**：p_c 在 .95 被 clip，执行层面对 raw 无梯度（普通 p_c 惩罚无效）；pre-clip raw 正则/偏置能暂时把 p_c 推到 .87–.92，但原奖励梯度在 ~100–240 iters 内把它拉回 .947+，因为当前 lower 的 beta/alpha/mix 已与该 p_c 饱和点协同适配。启发式 pcf=.873 的 wcr 优势来自“p_c + urgency-aware beta/beam”的联合动作，不是单靠降低 p_c。
- **额外变体 sB** 可作为“从 p4 best 再续 240 iters（含 p_c 瞬移/轻 raw 正则）”的备选：5-seed reward 3.9804（比 p4 +0.066）、drop/wd 略好，但 wcr .3214 几乎不变、pcf .949。**主 p4（3.9140 / wcr .3206）仍为正式主结果，未替换、未覆盖原 summary**；若 lead 决定采用 sB 作为最终，请明确注明其机制并非 p_c 降低成功，并同时报告 pcf .949。

## 4. 产物与路径
- **额外变体汇总 JSON**：`results/task_drl_pcshift_sB_summary.json`（sB per-seed/cross-seed、与 p4 5-seed 和 urgency 48ep 对比、配对检验、9 个 probes 的 val 指标/shaping/pc_shift、诊断 raw shift 表）。
- **本说明**：`results/task_drl_pcshift_notes.md`。
- sB 新 run（5 seeds）：`runs/task_drl_newtab_pcshift_sB_s0/`（seed0）、`runs/task_drl_newtab_pcshift_sB_s1/`（seed1）、`runs/task_drl_newtab_pcshift_sB/`（seed2）、`runs/task_drl_newtab_pcshift_sB_s3/`（seed3）、`runs/task_drl_newtab_pcshift_sB_s4/`（seed4）；均 fresh 240 iters，含 train_summary/train_log/ckpt_best/ckpt_latest/ckpt_iter_*/run_meta/config_used，记录 `pc_shift`、`reward_shaping`、`model_init`、`accuracy_source=new_v2x_domain`。
- sB eval 48ep JSON（全部 new_v2x_domain、eval drops=2.0）：`results/task_drl_eval_newtab_L8_pcshift_sB_s0_48ep.json`、`..._sB_s1_48ep.json`、`..._sB_s2_48ep.json`、`..._sB_s3_48ep.json`、`..._sB_s4_48ep.json`。
- probes：`runs/task_drl_newtab_pcreg_pc{A,B,C}_s2/`、`runs/task_drl_newtab_pcraw_r{A,B,C}_s2/`、`runs/task_drl_newtab_pcshift_s{A,B,C}/`（sB 为 seed2 探针目录，同时也是 sB 变体的 seed2 run；其余只作 val 探针，未作 5-seed eval）。
- 代码：`hdrl/task_ppo.py` 新增训练期可选 shaping：`pc_reg_weight/pc_reg_target/pc_reg_hinge_only`（已执行 p_c 平方 hinge，默认 0）、`raw_pc_reg_weight/raw_pc_reg_target/raw_pc_reg_hinge_only`（pre-clip raw p_c，默认 0）、`train.lower_pc_raw_shift`（lower.mu.bias[0] 平移，记录在 `pc_shift`；默认 0）；`train_summary/run_meta` 均记录 `pc_shift` 与 `reward_shaping`；`configs/drl_task_train*.yaml` 增加默认键（0/1.0 等，backward compatible）。**未删除/覆盖主 p4 的 summary、notes、ckpt、eval JSON**。
- 复现（sB，seed k=0..4，src=对应 p4 best；k=2 时 out 为 `task_drl_newtab_pcshift_sB`）：
```powershell
..\envs\rsma_sem\python.exe scripts\train_task.py --cfg configs\drl_task_train_newtable.yaml --out task_drl_newtab_pcshift_sB_s0 --seed 0 --iters 240 `
  --set dynamics.arrival_mean_mbps=40.0 --set train.init_model_from=runs/task_drl_newtab_L8_s0_p4/ckpt_best.pt --set train.lower_pc_raw_shift=-0.90 `
  --set ppo.lr_policy=1.0e-4 --set ppo.lr_policy_final=1.0e-5 --set ppo.lr_decay_iters=240 --set ppo.lr_schedule_start_iter=0 `
  --set ppo.lr_critic=3.5e-4 --set ppo.lr_critic_final=3.5e-5 --set ppo.iters=240 --set ppo.ent_coef_upper=0.0001 --set ppo.ent_coef_upper_final=0.0001 `
  --set train.reward_shaping.raw_pc_reg_weight=0.01 --set train.reward_shaping.raw_pc_reg_target=2.6
..\envs\rsma_sem\python.exe scripts\eval_task.py --ckpt runs\task_drl_newtab_pcshift_sB_s0\ckpt_best.pt --tag newtab_L8_pcshift_sB_s0_48ep --seeds 0-47
..\envs\rsma_sem\python.exe runs\task_drl_pcshift_build.py   # 写 results\task_drl_pcshift_sB_summary.json
```
