# `_archive/`：已失效的一次性诊断脚本

这里面的脚本是排查具体 bug 时写的一次性探针，**不要再运行**，
保留只为追溯“当时看到什么、怎么判断的”。它们依赖的变量名/口径已被重构掉：

| 脚本 | 当时用途 | 现在为何失效 |
|---|---|---|
| `zz_diag_shared.py` | `g_s` × 公共流功率 `w_c` 二维扫描 | 直接改 `env.shared_ratio`（现在改的是字段，不重算 `G_shared`）；`uok` 读的是旧 `ok_rate` |
| `zz_diag_shared2.py` | 同上，加 `common_block_share` 开关 | 同上 |
| `zz_diag_shared3.py` | `g_s>0` 且关公共流时逐项拆私有流 | 当时现象由 `_block` 双重带宽缩放引起，已修 |
| `zz_diag_shared4.py` | RSMA-Sem 关公共流 `uok=0` 根因 | 同上，已被 `zz_diag_uok.py` 取代 |
| `zz_diag_shared5.py` | “私有包按 N−G 收缩却无基座补位”四种组合 | 记账口径已重写，结论已并入实验记录 §0.2 |
| `zz_diag_sse.py` | 分子/分母拆开看“开公共流后 S-SE 反而低” | 已定性为分母多记一份 T，修法已落地，见实验记录 §0.1 |
| `zz_diag_sse2.py` | 单状态比较 A/B/C 几种 S-SE 定义 | 口径已定案，无需再比 |
| `zz_diag_sse3.py` / `sse4.py` | 用户级 S-SE 分项核对 | 已被 `evaluate` 直算 + `zz_diag_arb.py` 的 `SSE_p/SSE_c` 列取代 |
| `zz_diag_edge.py` | 边缘用户单独扫描 | 已被 `zz_diag_uok.py` 的逐用户拆解覆盖 |
| `zz_diag_ppo.py` | PPO 早期对照 | 已被 `zz_diag_arb/uok` 的 `EvenPolicy` 口径取代 |

现行脚本见上一级 `code/scripts/diag/`。
