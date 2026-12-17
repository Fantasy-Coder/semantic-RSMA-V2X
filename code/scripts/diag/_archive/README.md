# `_archive/` —— 失效或一次性诊断脚本

这里的脚本都是排查某个 bug 时写的一次性探针，**不要再运行**，
只为追溯"当时看到了什么、怎么判断的"。其中的口径或结论已被重构。

## 本目录原有

| 脚本 | 当时用途 | 现为何失效 |
|---|---|---|
| `zz_diag_shared.py` | `g_s` 与公共流 `w_c` 两维扫描 | 直接改 `env.shared_ratio`，且是改单元个数口径的旧字段（现改为比例 `G_shared`）；`uok` 还是旧 `ok_rate` |
| `zz_diag_shared2.py` | 同上，另 `common_block_share` 扫描 | 同上 |
| `zz_diag_shared3.py` | `g_s>0` 且固定共享时的私有流拆分 | 当时撞上 `_block` 双重带宽缩放 bug（已修） |
| `zz_diag_shared4.py` | RSMA-Sem 固定共享时 `uok=0` 排查 | 同上；已被 `zz_diag_uok.py` 取代 |
| `zz_diag_shared5.py` | 私有包长 N−G 而却无回传补偿的排查 | 口径已重写（见实验记录 §0.2） |
| `zz_diag_sse.py` | 吞吐/分母拆开看，定位 S-SE 偏低 | 已定为分母恒 1 份 T，无法再按旧法拆（实验记录 §0.1） |
| `zz_diag_sse2.py` | 三种状态比较 A/B/C 的 S-SE 构成 | 口径已定，不再需要 |
| `zz_diag_sse3.py` / `sse4.py` | 用户级 S-SE 明细核对 | 已被 `evaluate` 直算 + `zz_diag_arb.py` 的 `SSE_p/SSE_c` 取代 |
| `zz_diag_edge.py` | 边缘用户敏感性扫描 | 已被 `zz_diag_uok.py` 的逐用户拆解覆盖 |
| `zz_diag_ppo.py` | PPO 期早期对照 | 已被 `zz_diag_arb/uok` 的 `EvenPolicy` 口径取代 |

## 从 `scripts/` 根目录迁入（2026-12-18）

这批都是**重构前的 PPO 对照实验**。它们的共同问题是：

1. 用 `build_agent("ppo", env.obs_dim, env.act_dim, ...)` —— 维度是动态取的，
   但当时 `obs_dim/act_dim` 是 `3K+3`/`1+3K`，现在已是 `3K+4`/`1+4K`；
   旧 checkpoint 与新网络**维度不匹配，无法加载**。
2. 动作语义已变：现在多了一维 `g_s`（`g_s = min_k g~_k`），旧 PPO 的动作里没有这一维。
3. 评估期车速失效（`freeze=True` 时车辆位置钉死），所有旧 PPO 数值都作废。
4. `_block` 双重带宽缩放、`t_tx` 按 cap 缩放、`n_pk` 虚增轮数三处 bug 也都在其中。

| 脚本 | 当时用途 | 现为何失效 |
|---|---|---|
| `zz_probe.py` | PPO 与 EvenPolicy 动作逐分量对照 | 维度与动作语义都已变 |
| `zz_probe_n.py` | 给定负载 N 下 Random/Even/PPO 对比，判断 DRL 有无发挥空间 | 当时结论"PPO 接近上界"建立在车速失效期，已推翻 |
| `zz_probe_reward.py` | reward 逐项分解 + 常数策略网格搜索 | reward 结构已改（熵为逐维均值、新增 g 维） |
| `zz_ratio_persist.py` | Tilted-Even 的 S-SE 优势是结构性还是运气（40 seed） | 结论仍成立（结构性），但脚本本身跑的是旧口径；新口径下的对照见实验记录 §3.6 |
| `zz_reward_gap.py` | 为什么 Tilted-Even 的 S-SE 是 PPO 的 3.3 倍、reward 只高 19% | 同上 |
| `zz_train_long.py` | 加长训练：PPO 是不是"没学够" | 已否定（40 seed 下 Tilted-Even 对 PPO-12k/80k 胜率 100%），结论已写入实验记录 |
| `zz_kappa_bound.py` | κ 决策的有效/无效边界探针 | κ 语义已变：现在 κ 进入条件解码与公共流码率，不再是"单调 κ=1 最优" |
| `zz_sem_sse_probe.py` | S-SE 对 κ 的敏感性探针 v3 | 同上；新口径的 κ 扫描见 `diag/zz_diag_kc.py` |
| `zz_show_summary.py` | 把 `eval_summary.csv` 打成对齐表格 | 纯格式化工具，`eval_main_*` 系列已作废；需要时直接读 csv |
