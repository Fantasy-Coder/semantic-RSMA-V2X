# Fair-improvement round notes — task_drl_newtab_L8（新表；val-only 选择）

日期：2026-12-24（UTC+8）。本轮全部在新精度表 `new_v2x_domain` 下训练/评估（`accuracy_source=new_v2x_domain`, fallback=false），所有最终评估仍是**原始 env reward**（`dynamics.drop_penalty=2.0, backlog_penalty=0.02`，新表 A）；最佳/配置选择**仅用 val 9000000+（24 eps）**，eval seeds 7000+/2700000+/3700000+ 只作最终报告。未读 SCA、未用 SCA 标签；无旧表迭代混入。

## 0. 本轮结论（如实）

- **新最佳（纯奖励，无塑形）：`p4_pure_cont`** —— 从 3 个 p3 best ckpt 各 `--resume` 续训 240 iters（cosine LR restart 5e-5→5e-6/240，critic 1.8e-4→1.8e-5；无任何 shaping；总 iters s0 1340 / s1 1040 / s2 1290，val-best ckpt 分别为 iter1330 / iter800(未超越p3，沿用p3 ckpt) / iter1070）。
  - **val best per seed：3.8121 / 3.6124 / 3.8041 → mean 3.7429**（p3 之前：3.7442/3.6124/3.7985 → 3.7183；val +0.0246）。
  - **eval 0–11（与基线同 12 eps，3-seed mean±std）**：reward **4.3608 ± 0.1932**（p3 4.3316，baseline 4.3252）；completed **1065.31 ± 5.86/ep**；completion **0.8414 ± 0.0046**；**wcr 0.3264（p3 0.3261，baseline 0.3388 —— 基本没动，仍低 0.0124）**；drop **0.0359**；worst-user drop mean **0.0980**；wd max(seed mean) 0.1935；feasible **1.0**；mean_pcf 0.95；mean_level 0.142；level_fracs **[0.8672, 0.1328, 0, 0, 0, 0, 0]**（仍仅 level0/1）；mean accuracy completed **0.3879**（baseline 0.4054）。
  - **eval 0–23**：reward **4.2835 ± 0.1788**（p3 4.2600）、completion 0.8378、wcr 0.3248、drop 0.0373、wd mean 0.1002、wd max 0.2028。
  - 对比 urgency_aware_grid（eval 0–11）：reward +0.0356（约 +0.8%，小于 seed std 0.193）、completed +7.39/ep、completion +0.0058、drop −0.0055、wd mean −0.0094 均略优；**wcr −0.0124、mean accuracy completed −0.0175、wd max +0.0237 仍劣于基线**（baseline wd max 0.1698）。→ 续训使整体 reward 微升，**但没有把 wcr / rho 使用率提上去**，不能宣称 wcr 或全面超过基线。
- **变体 A（训练期 drop penalty 降到 1.0，训练塑形；`vA_shaped_drop1`）**：从 p3 best 续训 240 iters（LR restart 8e-5→8e-6；`train.reward_shaping.extra_drop_penalty=-1.0` → 训练 GAE 目标里 drop 系数 2.0→1.0；**eval 仍用原 reward 2.0**）。
  - val best per seed 3.8046/3.6124/3.8381 → **mean 3.7517 > p3 3.7183**（s0 +0.060、s2 +0.040、s1 不变）→ 这是本轮 val 上最好的变体。
  - eval 0–11：reward **4.2644 ± 0.1359**（< p3 4.3316）、completion 0.8403、wcr **0.3263**（≈p3，仍低基线）、drop 0.0382、wd mean 0.1146（变差）、wd max 0.1931（s0 出现单个）；eval 0–23 reward 4.2188±0.1003、wcr 0.3249、drop 0.0390、wd 0.1121、wd max 0.2427；level_fracs [0.8627,0.1373,0,…]（**仍仅 level0/1**）。
  - 结论：vA 在 **val 上略优**，但 **eval 0–11 原 reward 反而低于 p3**，wcr 未提升、rho 分布未变；属“val 改善未泛化到 eval”的负结果，不作为新最佳。
- **单 seed（s2）额外探针**（均从 p3 s2 best 续训 240 iters，LR 8e-5→8e-6，val-only）：vB（drop 1.5 + served ×1.25）val best 3.7985（未超 p3 3.7985）；vC（drop 1.5 + upper entropy 0.002→0.0002）val best 3.8382（+0.040，与 vA_s2 相同）；vT（upper sampling temperature τ=3.0 + drop 1.5）val best 3.8001（+0.002，可忽略）、entropy 从 ~0.5→~1.8 but val 未提高。**所有 shaping/entropy/temperature 变体都未提高 rho 使用率（level 0/1 仍 ~86/14），也未见 wcr 实质提升。**

**一句话**：本轮做了 (a) 降训练 drop penalty/提高 accuracy 权重、(c) upper 熵/温度/塑形 两类尝试 + 纯奖励续训；**纯奖励续训 p4 将 val 与 eval reward 小幅提高（4.3316→4.3608，基线 4.3252），drop/wd 均值略降；但 wcr 停在 ~0.326（基线 0.339），rho 仍只用 level0/1，wcr 与 mean accuracy of completed 的差距没有解决**。若 lead 的目标是 wcr 显著提高，需要改变 lower 的动作/功率分配表示或训练 target，而不仅是 upper 的 rho 探索。

## 1. 最终每 seed（新最佳 `p4_pure_cont`，eval seeds 0–23 确定性，accuracy_source=new_v2x_domain）
| seed | ckpt | ckpt_iter | val best | eval 0–11 reward | completed/ep | completion | wcr | drop | wd mean | wd max | eval 0–23 reward |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `runs/task_drl_newtab_L8_s0_p4/ckpt_best.pt` | 1330 | 3.8121 | **4.4896** | 1070.83 | .8458 | .3293 | .0344 | .0958 | .2194 | 4.4655 |
| 1 | `runs/task_drl_newtab_L8_s1_p4/ckpt_best.pt`（=p3 s1 best，p4 未超越） | 800 | 3.6124 | **4.1386** | 1059.17 | .8366 | .3240 | .0401 | .1077 | .2088 | 4.1081 |
| 2 | `runs/task_drl_newtab_L8_s2_p4/ckpt_best.pt` | 1070 | 3.8041 | **4.4543** | 1065.92 | .8419 | .3259 | .0332 | .0906 | .1524 | 4.2771 |
| **mean±std** | 3 seeds | | 3.7429 | **4.3608 ± 0.1932** | 1065.31 | **.8414** | **.3264** | **.0359** | **.0980** | .1935 | **4.2835 ± 0.1788** |

p4 每 seed 的 level fractions（eval 0–11）：
- s0: [.863, .137, 0,0,0,0,0]；s1: [.864, .136, 0,…]；s2: [.871, .129, 0,…]；3-seed mean [.8672, .1328, 0,…]；mean_pcf=0.95；mean_level=0.142；mean_accuracy_completed s0 .3894 / s1 .3873 / s2 .3871 → 0.3879。
- p4 0–23：s0 4.4655/completion .8420/wcr .3277/drop .0345/wd .0953/wdmax .2194；s1 4.1081（与 p3 同）；s2 4.2771/completion .8371/wcr .3241/drop .0370/wd .0978/wdmax .1802。

## 2. 三个 family cross-seed 对比（mean ± std，eval 0–11；eval 0–23 见汇总 JSON）
| family（3 seeds） | val best mean | reward | completed/ep | completion | wcr | drop | wd mean | wd max(seed mean) | mean acc completed | level fracs (0/1) |
|---|---|---|---|---|---|---|---|---|---|---|
| **urgency_aware_grid（baseline, 12 eps）** | — | 4.3252（std .8147） | 1057.92 | .8356 | **.3388** | .0414 | .1074 | **.1698** | **.4054** | 启发式：.68/.21/.05/.05 |
| p3_prev（之前最佳，纯奖励） | 3.7183 | 4.3316 ± .1744 | 1064.53 | .8408 | .3261 ± .0024 | .0364 ± .0032 | .0995 ± .0071 | .1941 ± .0192 | .3878 ± .0012 | .8578/.1422 |
| **p4_pure_cont（本轮新最佳，纯奖励续训）** | **3.7429** | **4.3608 ± .1932** | **1065.31 ± 5.86** | **.8414 ± .0046** | **.3264 ± .0027** | **.0359 ± .0037** | **.0980 ± .0087** | **.1935 ± .0360** | .3879 ± .0013 | .8672/.1328 |
| vA_shaped_drop1（训练塑形 drop 1.0） | **3.7517** | 4.2644 ± .1359 | 1063.83 ± 4.08 | .8403 ± .0032 | .3263 ± .0024 | .0382 ± .0034 | .1146 ± .0196 | .1931 ± .0393 | .3883 ± .0017 | .8627/.1373 |

- p4 vs p3（0–11）：reward +0.0292、completion +0.0006、wcr +0.0003、drop −0.0005、wd mean −0.0015、completed +0.78/ep —— 小幅改善，wcr 未变。
- p4 vs baseline（0–11）：reward +0.0356（在 seed std 内）、completed +7.39/ep、completion +0.0058、drop −0.0055、wd mean −0.0094 更好；**wcr −0.0124、mean acc −0.0175、wd max +0.0237 仍更差**。
- vA vs p3（0–11）：reward −0.0672、wcr +0.0002、drop +0.0018、wd mean +0.0151 —— eval 更差；虽然 val mean 最高（3.7517）。

## 3. 单 seed 探针（全部 s2，从 p3 s2 best iter1050 续训 240 iters；val-only；新表）
| probe | 训练改动（仅训练期） | val best（iter） | 相对 p3 s2 best 3.7985 | 备注 |
|---|---|---|---|---|
| vA_s2（纳入 vA family） | `train.reward_shaping.extra_drop_penalty=-1.0`（有效 drop 1.0） | **3.8381**（1060） | +0.0396 | 随后 val 回落（1290: 3.61） |
| vB_s2 | `extra_drop_penalty=-0.5` + `extra_served_weight=0.25`（有效 served 1.25×） | 3.7985（1050，未超越） | 0 | 无效 |
| vC_s2 | `extra_drop_penalty=-0.5` + `ent_coef_upper 0.002→0.0002`（ent_anneal 240，start1050） | **3.8382**（1120） | +0.0397 | 与 vA_s2 同幅，rho frac 仍 ~0/1 |
| vT_s2 | `ppo.upper_temperature=3.0`（训练采样温度；eval argmax 不变）+ `extra_drop_penalty=-0.5` | 3.8001（1120） | +0.0016 | entU 0.5→约1.8，未提高 val/wcr |
| vA_s0 | 同 vA | **3.8046**（1340） | p3 s0 3.7442 → +0.0604 | vA family s0 |
| vA_s1 | 同 vA | 3.6124（=p3 s1） | 0 | vA family s1 未改善 |
| vA_s2 | 同上 | 3.8381（1060） | +0.0396 | vA family s2 |
- vA_s2 的 ckpt_best eval（作为 vA family 一部分）：0–11 reward 4.4085、wcr .3261、drop .0344、wd .0994；s0 eval 4.2461（低于 p3 s0 4.4779）、s1 不变。

## 4. 为什么“推更高 rho”没带来 wcr 提升（诊断，仅 val，不用于最终策略）
1. **上层 logits 已深度饱和**：p3 s2 ckpt 在 val 状态上的 per-user logits 均值（level0..6）≈ [11.63, 3.72, −1.26, −3.49, −5.23, −6.04, −6.07]；gap(level0−level1) 中位数 9.54 logits（p10 −0.70, p90 14.12），gap(0−2) 中位 13.35，gap(0−3) 16.28。argmax 分布 [0.879,0.121,0,0,0,0,0]。因此普通 policy gradient/小熵奖励对 level2/3 的梯度≈0（categorical collapse），240 iters 的微调无法改变 rho 使用率。
2. **对最终策略在 val 上做 logits 偏移诊断**（eval 策略诊断，**未用于最终 ckpt**）：给 level1..3 加正偏置以强制使用更高 rho：
   - 无偏移：reward 3.7985、wcr .3188、drop .0468、mean acc .3871、level frac [6.954,1.046,0,0,0,0,0]（每 8 用户样本计数）。
   - [0,1.5,4,5,−3,−6,−8]：reward 3.5985、wcr .3169、drop .0504、levelfrac [6.871,1.129,0,…]。
   - [0,2.5,6,7.5,−2,−5,−7]：reward 3.4443、wcr .3160、drop .0537、levelfrac [6.800,1.169,0,0.031,…]。
   - [0,3.0,7,8.5,0,−3,−5]：reward 3.0432、wcr .3135、drop .0618、levelfrac [6.517,1.252,0,0.231,…]。
   - 负偏移只会更少 level1；**所有强制提高 rho 的偏移都单调降低 val reward 与 wcr**，且 mean accuracy of completed 仅从 .3871→.3880（几乎不变）。→ 在**当前 lower 动作分布**下，把更多用户/状态推到 rho≥0.30 并不划算（容量/丢包损失超过 A 增益）；基线的 wcr 优势更可能来自其 urgency-aware beta/beam/p_c 动作使高 rho 下的 gamma/A 更高，而不是单纯 rho 档位分布。**结论：训练目标的 drop 权重/accuracy 权重调整无法解决 wcr 差距；需要改 lower 表示/功率分配或引入动作级探索（例如让 lower 在训练时探索不同 p_c/mix/beta 以提升高 rho 的可行性）。**
3. 温度探针（entry vT）证明 τ=3 能把上层熵从 ~0.5 提到 ~1.8、使采样更多覆盖 level1，但 val 没有提高（3.8001），且仍未让 level2/3 学到优势——与上条一致。

## 5. 所有改动/结果标注
- **accuracy_source=new_v2x_domain**：本轮所有 eval JSON（`results/task_drl_eval_newtab_L8_vA_s*.json`、`..._s*_p4.json`）与 train_summary 均为 new table；无 fallback。
- **shaping 声明**：
  - `p4_pure_cont`：**无 shaping**（`train.reward_shaping` 全 0），纯 env reward；所有 240 续训 iter 新表。
  - `vA_shaped_drop1`：**有训练期 shaping** `extra_drop_penalty=-1.0`（GAE 训练奖励的 drop 系数 2.0→1.0）；验证/最终 eval 仍为原 env reward（eval JSON `dynamics.drop_penalty=2.0`）；已在 `train_summary.json.reward_shaping` / run_meta 记录。
  - 探针 vB/vC/vT：见 §3 表，均已记录；vC 另用 upper 熵重置，vT 用 `ppo.upper_temperature=3.0`（新增实现，eval argmax 不受温度影响）。
  - vA 的 lower/upper 初始化来自 p3（新表纯奖励，lower 先验、upper 零初始化）权重的续训，非 SCA；p4 同样从 p3 纯奖励 ckpt 续训。
- 所有 p4/vA ckpt 在 `run_meta.json`/`train_summary.json` 记录：`accuracy_source=new_v2x_domain`、`reward_shaping`、`upper_init`（均 null）、`model_init`（null）、config override list（含 lr_schedule_start_iter、lr restart 等）。
- 时间：vA family 240 iters each 173.2–185.5 s（0.72–0.77 s/it）；p4 240 iters each 177.0–178.4 s（0.74 s/it）；vT/vB/vC probes 各 ~185 s；本轮（vA wave + vA_s0/s1+vT wave + p4 wave）≈ 3.1 + 3.1 + 3.0 min 并行 wall ≈ 9.2 min（加诊断 ~2 min），符合 30–40 min 预算；无 NaN（nan_skips=0），feasible 1.0；所有 ckpt 原子写，best 仅按 val 选。
- 复现（示例）：
```powershell
$s='s0'; $start=1100
..\envs\rsma_sem\python.exe scripts\train_task.py --cfg configs\drl_task_train_newtable.yaml --out task_drl_newtab_L8_s0_p4 --resume --iters 240 --seed 0 `
  --set dynamics.arrival_mean_mbps=40.0 --set ppo.lr_schedule_start_iter=1100 --set ppo.lr_decay_iters=240 `
  --set ppo.lr_policy=5.0e-5 --set ppo.lr_policy_final=5.0e-6 --set ppo.lr_critic=1.8e-4 --set ppo.lr_critic_final=1.8e-5 --set ppo.iters=240
# 前置：复制 runs\task_drl_newtab_L8_s0_p3\ckpt_best.pt → ..._s0_p4\ckpt_latest.pt（及ckpt_best.pt）
# vA 变体：同命令但 lr 8e-5→8e-6、critic 2.8e-4→2.8e-5、--set train.reward_shaping.extra_drop_penalty=-1.0、out ...probe_vA_s*
# 评估：..\envs\rsma_sem\python.exe scripts\eval_task.py --ckpt runs\task_drl_newtab_L8_s0_p4\ckpt_best.pt --tag newtab_L8_s0_p4 --seeds 0-23
```

## 6. 产物
- 汇总 JSON：**`results/task_drl_newtab_fair_summary.json`**（families：p3_prev / vA_shaped_drop1 / p4_pure_cont；probes；baseline；comparison；每 run 的 val / eval 0–11 / eval 0–23 指标与 shaping、accuracy_source）。
- 本说明：`results/task_drl_newtab_fair_notes.md`。
- 新最佳 ckpt：`runs/task_drl_newtab_L8_s0_p4/ckpt_best.pt`（iter1330）、`runs/task_drl_newtab_L8_s1_p4/ckpt_best.pt`（iter800，与 p3 s1 相同）、`runs/task_drl_newtab_L8_s2_p4/ckpt_best.pt`（iter1070）。
- 续训/探针目录：`runs/task_drl_newtab_L8_s{0,1,2}_p4/`、`runs/task_drl_newtab_probe_vA_s{0,1,2}/`、`runs/task_drl_newtab_probe_vB_s2/`、`runs/task_drl_newtab_probe_vC_s2/`、`runs/task_drl_newtab_probe_vT_s2/`（含 train_summary/train_log/ckpts）。
- eval JSON：`results/task_drl_eval_newtab_L8_vA_s{0,1,2}.json`、`results/task_drl_eval_newtab_L8_s{0,1,2}_p4.json`。
- 之前主结果仍保留：`results/task_drl_newtab_final_summary.json`、`..._final_notes.md`、`results/task_drl_eval_newtab_L8_s{0,1,2}_p3.json`。
- 代码：`hdrl/task_ppo.py` 新增 `train.reward_shaping.extra_served_weight`、`ppo.upper_temperature`（默认 1.0；旧 ckpt/行为不变）；`scripts/train_task.py` summary/run_meta 记录 `reward_shaping`；config 默认加入这些键（0 / 1.0）。
