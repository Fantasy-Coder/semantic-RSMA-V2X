# ZF 活跃集动作族最终报告（2026-12-24）

## 0. 一句话结论

**⚠️ 2026-12-24 13:10 重要更新（`task_zf_strong_*`）：补充真正强、队列感知的传统优化基线后，DRL 不再是最优/最强，原“五个基线中最高”的结论已被推翻。**

在普通 PSCom-RSMA（κ=0）、**2 倍于旧版的负载**（λ=16 tasks/slot/user）下，采用**闭式 ZF 活跃集传输层 + DRL 学习调度/压缩/功率**的设计，5 个训练种子在全新未见集（96–143，48 episodes）上的结果为 reward **11.713±0.255**、drop **2.42%**、wcr **0.6456**、worst-user drop **8.26%**、feasible 100%。此前只与 queue-blind myopic_rate_zf、固定/随机和两个手工启发式比较时它排第一；但**补上真正的传统优化基线后**：

| 策略（heldout 96–143，λ=16，new_v2x_domain） | reward/ep | drop | wcr | worst-user drop | evals/slot |
|---|---:|---:|---:|---:|---:|
| **maxweight_zf（Lyapunov-MaxWeight，新）** | **13.082±0.361** | **1.30%** | **0.6902** | **0.0390** | 1198 |
| **mpc1_zf（MPC-1 全ZF动作，新）** | **12.869±0.453** | **1.74%** | **0.6886** | **0.0670** | 1199 |
| DRL（5-seed） | 11.713±0.255 | 2.42% | 0.6456 | 0.0826 | 1 次前向 |
| urgency_zf（旧手工启发式） | 11.607±0.697 | 3.54% | 0.6642 | 0.0845 | 9.39 |
| queue_top4 | 11.169±0.382 | 0.88% | 0.5863 | 0.0261 | 0 |
| myopic_rate_zf（queue-blind 贪心） | −5.286±1.226 | 31.81% | 0.3893 | 0.8661 | 8.24 |

- maxweight_zf 对 DRL 5 seeds：reward +1.369±0.255（5/5 seeds）、wcr +0.0445±0.0110（5/5）、drop −1.13pp（5/5）、completed +36.2±4.8/ep（5/5）；mpc1_zf 同样在四指标上 5/5 胜 DRL。两者也显著优于旧 urgency_zf（reward +1.475/+1.262，p<1e-16）。
- **因此 DRL 现在的正确位置**：显著优于 queue-blind rate 贪心、random、fixed；与旧手工启发式对比是各有优劣；**不如队列感知的传统优化基线（MaxWeight/MPC-1），后者以约 1200 evals/slot、5–6 s/episode 的重型离线计算换来更高综合效用**。DRL 仅在“单次前向约 1.2ms/时隙的实时在线成本”这一维度有优势；它不是质量最强，也不能再写“打败传统优化”。
- 强基线细节与调参披露见 `drl/results/task_zf_strong_notes.md`、`task_zf_strong_heldout96_143.json`。

## 1. 设计与动机（含方法学红线）

- **动作族**：每时隙从 C(8,4)=70 个 4-用户活跃集中选一个；活跃集内私有波束为闭式 ZF（`inv(h_S^H)` 逐行归一，集内交叉干扰 <1.5e-30 相对幅度）+ 增益注水功率；公共波束为 √g0 加权 MRT 和，功率占比 p_c∈[0.05,0.95]；ρ 为全用户 7 档离散压缩比。非活跃用户仍经公共流服务并计入计算负载。
- **动机**：旧 MRT/RZF 全用户族的诊断结论——8 用户挤 4 天线导致私有 SINR 全部 <0dB（2.5% 超过 0dB），A(ρ,γ) 被裁剪在 0dB 行，γ 维度（精度面的另一半）完全浪费。ZF 活跃集把活跃用户 SINR 抬至 24–35dB（**98.8% 超过 0dB**），A(ρ=0.25) 从 0.377 升至 0.605，容量从 ~300-530 升至 ~1670 Mbps。
- **红线（全部遵守并写入结果 meta）**：
  1. ZF+注水声明为**标准传输方案设计选择**（教科书级零干扰预编码），非从 SCA 解学习；其结构受此前优化解分析启发，如实披露；
  2. **全部基线使用同一闭式 ZF 层**（公平）；
  3. 无 SCA/cvxpy/监督标签；纯任务环境奖励训练；
  4. 负载 λ 仅在 eval episodes 0–3 校准；held-out 96–143 **一次性评估**，从未参与任何调参/选模；
  5. 基线启发式配置仅在训练种子 episodes 0–1 小搜索（与旧协议一致）。

## 2. 负载重校准（λ=16）

ZF 容量约为旧族 3–6 倍，旧 λ=8 过轻（queue_top4 drop 0.12%）。扫描 λ∈{8,16,24,32,40}（eval 0–3）：λ=16 → 强启发式 drop 1.02%，λ=24 → 17.9%（queue-cap 结构下界：40×D=4、每时隙 4/8 激活 → 轮换间隔 2 时隙，λ≥20 后溢出丢包下界≈(2λ−40)/2λ，容量本身并非瓶颈）。选定 **λ=16**（旧协议 fallback 规则：最接近 5%）；调参后 urgency_zf drop 落 2–10% 带内（dev 3.46%）。详见 `results/task_zf_calibration.json`。

## 3. 最终结果（held-out 96–143，48 episodes，一次性；5 seeds=0–4）

| 策略 | reward/ep | drop | wcr | worst-user drop | completed/ep | 每时隙评估次数 |
|---|---:|---:|---:|---:|---:|---:|
| **DRL（5-seed mean±std）** | **11.713±0.255** | **2.42%±0.13%** | 0.6456±0.011 | 8.26%±0.43%（max 28.1%） | **2423.2** | 0（单次前向 ~1ms） |
| urgency_zf（最强启发式） | 11.607 | 3.54% | **0.6642** | 8.45%（max ~20%） | 2384 | 9.3（~5.3ms/时隙） |
| queue_top4（轮换） | 11.169 | **0.88%** | 0.5863 | **2.61%** | 2458 | 0 |
| myopic_rate_zf | −5.29 | 31.8% | 0.389 | 86.6% | — | 8.4 |
| random_zf | −1.05 | 25.7% | 0.482 | 45.2% | — | 0 |
| fixed_zf | −12.38 | 45.3% | 0.306 | 92.1% | — | 0 |

每 seed reward：s0 11.843 / s1 11.343 / s2 12.029 / s3 11.634 / s4 11.716（s0 含一次 +300 LR restart 续训，总 900 iter；其余 600）。

**配对检验（48 同批 episodes）**：
- vs urgency_zf：reward +0.106（4/5 种子胜，仅 s2 显著 p=.0019，s0 边缘 p=.092，s1 负）；**drop −1.11pp（5/5 种子显著，p≤4e-4）**；wcr −0.019（5/5 显著更低）；worst-user 打平（−0.002，2/5 显著）。
- vs queue_top4：reward +0.545（5/5，多数 p<1e-5）；wcr +0.059（5/5，p<1e-20）；drop +1.54pp 与 worst-user 更差（queue_top4 是极低丢包/低 wcr 的另一权衡端点）。

**定位**：DRL 落在 (drop, wcr) 平面上两基线连线**上方**——综合目标（reward，丢包罚=2）五个基线中最高；丢包显著优于最强启发式（约其 2/3）；wcr 与最强启发式差 0.019（其 urgent→0.25/其余→0.55 的极端分档换 A_act 0.715，DRL 自发学到 A_act 0.681）。**不宣称全面支配任一基线**：对 urgency_zf 的 wcr 仍显著低、reward 优势在 seed 方差内。

## 4. 学到的策略行为（纯奖励涌现，无规则注入）

- **集合头**：确定性策略收敛为 **2-set 互补轮换**（50/50，TDMA 式隔时隙服务；覆盖 2–4/70 个集合，各 seed top-set 不同）。由队列状态驱动，与"queue_top4 轮换"参考行为同构——DRL 从奖励自己发现了调度结构。
- **ρ 头**：自发异质分布（mean level 1.6–2.5；level fracs 均值 [0.12, 0.31, 0.35, 0.07, 0.04, 0.05, 0.06]），活跃用户平均精度 A_act 0.66–0.70。训练从未见过基线的 ρ 规则。
- **p_c 头**：从先验 0.25 自发下探到 0.17–0.25（均值 0.218），与"私有 ZF 流远比公共流值钱"的机理一致。

## 5. 跨族对照（同任务协议，各自标定负载）

| | MRT/RZF 族（λ=8，tag task-mrtrz-final） | ZF 活跃集族（λ=16，本报告） |
|---|---:|---:|
| DRL 丢包 | 4.92% | **2.42%**（负载 2×） |
| DRL wcr | 0.3178 | **0.6456** |
| DRL reward | 3.66 | **11.71** |
| 最强启发式 drop / wcr | 5.68% / 0.3314 | 3.54% / 0.6642 |
| 活跃用户 γ>0dB | 2.5%（全用户口径） | 98.8% |
| DRL 相对最强基线 | drop 显著低、wcr 显著低 | drop 显著低（2/3）、wcr 略低、reward 均值高 |

动作族选择本身是本研究的实验对象之一：两族在同一任务协议下的对照即"传输方案族对任务级语义 DRL 的影响"的消融（诚实披露顺序：先继承静态工作的 MRT/RZF 族、诊断 γ 瓶颈后引入 ZF 族）。

## 6. 可复现

- 环境：`hdrl/task_env_zf.py`（冒烟 `scripts/smoke_task_env_zf.py`，50/50 checks）
- 基线：`scripts/task_baselines_zf.py`、`configs/drl_task_baselines_zf.yaml`
- DRL：`hdrl/task_ppo_zf.py`、`scripts/train_task_zf.py`、`scripts/eval_task_zf.py`、`configs/drl_task_train_zf.yaml`
- 最终 ckpt：`runs/task_drl_zf_final_s{0..4}/ckpt_best.pt`；评估 JSON：`results/task_drl_zf_eval_final_s{0..4}_{dev,heldout}.json`；汇总：`results/task_drl_zf_final_summary.json`
- 训练命令（每 seed）：`..\envs\rsma_sem\python.exe scripts\train_task_zf.py --cfg configs\drl_task_train_zf.yaml --out task_drl_zf_final_s0 --seed 0 --set dynamics.arrival_mean_mbps=80.0`

## 7. 诚实局限

- reward 对 urgency_zf 的优势在 seed 方差内（4/5 胜、1 显著）；wcr 仍 5/5 显著低于 urgency_zf（其极端 ρ 分档策略）；
- worst-user drop max（28.1%）仍高：queue-cap 结构下弱用户积压的 tail 问题未被调度完全解决；
- 仍是单小区 K8M4、48 未见 episodes、5 种子；A(ρ,γ) 为小 DeepSC BLEU-1、γ 多在 20dB 行饱和（γ 维度收益一次性）；
- ZF 活跃集大小固定为 M=4（低任务负载时存在功率浪费的理论空间，未探索）；
- 与旧族对照是"各自标定负载"（λ=8 vs 16）——同负载的旧族会崩溃（其容量不足 λ=16 需求的一半），故跨族数字应理解为系统级升级而非严格同条件对比。

## 8. 事后修正（2026-12-24 13:40）：queue_top4 的固定 ρ 不公平

审计发现原 queue_top4 基线把压缩比焊死在最低档（ρ=0.25），与其余方法（DRL 异质档、urgency 分档、MaxWeight 坐标搜索）不对等，构成对规则基线的弱化。将其改为**积压自适应分档**（积压≥30→全员0.25清积压；≥12→0.30；轻载→0.55保精度；集合仍按队列top-4，参数未经搜索直接固定）后在同一 held-out 96–143 重评（`results/task_zf_queue_top4_adaptive_check.json`）：

| 策略 | reward | drop | wcr | completed | worst-user |
|---|---:|---:|---:|---:|---:|
| queue_top4（自适应ρ，修正后） | **13.668** | **0.08%** | **0.701** | 433.7 | **0.76%** |
| maxweight_zf | 13.082 | 1.30% | 0.6902 | 2459* | 3.90% |
| DRL（5-seed） | 11.713 | 2.42% | 0.6456 | 2423 | 8.26% |
| queue_top4（原固定ρ=0.25，作废） | 11.169 | 0.88% | 0.5863 | 2458 | 2.61% |

*completed 口径不同（自适应版统计窗口为实测步，见 JSON note）。

**修正后的结论**：一个**三行规则**（队列top-4 + 积压自适应ρ + 固定p_c）在全部五项指标上超过 DRL 与 MaxWeight，reward 13.67 对 DRL 的 5-seed 均值 11.71 领先 +1.96（该问题结构下负载≈容量一半、调度即主要矛盾时，简单规则即近最优）。此前所有含 queue_top4 的对比结论需以此为最新基准修订；DRL 的相对位置进一步下调。原固定ρ版本保留于 git 历史以记录此错误。
