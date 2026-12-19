# 审计：波束 W 优化与 SDMA/NOMA 基线公平性

> 2026-12-19。新增 `src/zhao_beam_baselines.py`、`scripts/zhao_beam_fair.py`、结果目录 `code/results/zhao_beam_fair/`；未改 `src/zhao.py`、`src/zhao_beam.py` 等既有源码，未 commit。

## 一、结论

1. **旧 W-opt 373.44 Mbps 不能与主表 6.0698e8 直接比较**。旧 `scripts/zhao_beam_full.py` 调用 `load_config()` 未传配置，实际用 `configs/default.yaml`（UMa-NLOS：γ0 均值 58.3，约 17.7 dB）；修复后主表用 `configs/v2x_los.yaml`（γ0 均值 42535.5，约 46.3 dB，高 28.63 dB）。旧 373.44 是旧场景 + 旧 ρ 口径，不是修复后 V2X-LOS 的 W-opt。
2. **在当前修复后 V2X-LOS 口径下，W-opt 仍远高于新 RSMA+**：RSMA W-opt = **1724.58 Mbps**（480 步均值；ρ 取 RSMA+ 所选 ρ），是主表 RSMA+ 606.98 Mbps 的 **2.84×**（+184%）。用旧协议 `rho_c=0.2` 的 ρ 得 1735.94 Mbps，两者实为同一优化问题（见第四节）。
3. **给 SDMA/NOMA 同样的 W 优化后**：RSMA+ W-opt **1724.58**、SDMA W-opt **1430.24**、NOMA W-opt **469.74 Mbps**。
   - RSMA+ 对 SDMA：主表 MRT 口径 +191.3% → W-opt 口径 **+20.6%**（SDMA 为 RSMA+ 的 82.9%；451/480 步 RSMA+ 更高）。
   - RSMA+ 对 NOMA：主表 +25.21% → W-opt 口径 **+267.1%**（NOMA 为 RSMA+ 的 27.2%；480/480 步 RSMA+ 更高）。
   - SDMA 反超 NOMA：SDMA W-opt 是 NOMA 的 **3.04×**（480/480 步）。
4. **因此原 +191.3% 主要是"只有 RSMA 做 W 优化、SDMA 被 MRT 等功率削弱"所致**；原 +25.21% 也不稳健：W-opt 下 NOMA 受单波束 max-min 限制，远低于 SDMA。Zhao 原文"RSMA 最高、NOMA 略低、SDMA 紧随"在本 W-opt 口径下不成立；实际为 **RSMA > SDMA >> NOMA**。
5. **标量 MRT 模型本身在高 SNR 下并非逐实现可实现**：同一 480 步、同一 ρ 下，RSMA+ 标量 607.59 vs 真-h MRT-realized 493.07（标量高 23.2%）、NOMA 487.75 vs 410.33（高 18.9%）、RSMA(0.2) 248.55 vs 228.35（高 8.9%）；SDMA 208.60 vs 223.46（标量反而低 6.6%）。原因是标量模型假设单个公共波束 `w0` 对所有用户同时达到 `p_c γ0_k`，独立瑞利信道下不可能；SDMA 的 1/M 只是干扰期望，有限实现下因对数凸性可偏高。

## 二、`zhao_beam.py` 审计

**信道**：`make_channel` 取 `h_k=sqrt(γ0_k)·u_k/||u_k||`，其中 `u_k` 由 `rng.standard_normal` 生成复高斯后逐用户归一，逐时隙独立块衰落。实算 `||h_k||²/γ0_k` 最大相对误差 1.1e-15；非目标 MRT 交叉干扰样本均值 0.2458（理论 1/M=0.25）；MRT 期望信号严格 `p_k γ0_k`。因此它与 `zhao.py` 的 1/M **干扰期望**自洽，且比"再乘 sqrt(M)"的写法正确（后者会多 6 dB）。但这是按 γ0 生成的方向性瑞利模型，并非真实 V2X 小尺度信道。

**信道口径的边界**：`make_channel` 的幅度完全由 γ0 决定，方向逐时隙 i.i.d.；这使"完整 h"的 W-opt 可与标量 γ0 模型共享同一大尺度信道，但无法体现 V2X LOS 的强直射/低秩结构；此外 M=4、K=8 下公共波束只有一个方向，`r_c,k` 不能对所有 k 同时取到 `p_c γ0_k`。后续若要声称"接近 Zhao 原文"，应把方向模型换成实测/几何小尺度信道并重跑。

**W 问题**：RSMA 变量为 `W=[w0..wK]∈C^{(K+1)×M}`（K=8,M=4 → 72 个实自由度），目标 `Σc_k`，`a` 用闭式：`a_lo,k=[c_minρ_k−r_p,k]_+`，余额给 `1/ρ` 最大者；`c_k=(a_k+r_p,k)/ρ_k`。约束 `Σ||w||²+p0Σf(ρ)≤P_max` 在 forward 归一化到 `P_tx=P_max−P_comp`，严格满足；`c_min` 以罚项 `pen·viol` 软约束（`viol=[Σa_lo−(r0c−margin)]_+`），最后用 numpy 精确评估可行性与 sum_c。`optimize()` 默认 8×600，全协议用 4×300：lr=0.02 余弦退火到 0.0004，pen=300，margin=2e-4 Mbps；若所有起点不可行，以 20×pen、lr×0.3 从末态 repair 一轮。480 步 RSMA W-opt 全部 feasible 且 c_min_ok，repair 0/480。旧 16 样本的"真实 h MRT 105.09 vs 标量 105.55"只在低 SNR 成立；V2X-LOS 下公共流项失真显著。

**优化器细节**：`_init_batch` 的随机起点公共功率占比按 `[rho_c_min, rho_c_max]` 对数均匀抽取（当前 [0,1]），MRT 起点占 1 个；`_run_batch` 对全部起点同批 Adam、余弦退火；`_is_better` 先可行、再 Σc、再违约量。`rho_c` 在 `optimize()` 里只是初始公共功率占比（`fixed_rho_c=True` 时才作为硬约束）；自由 W 优化的公共/私有功率分配由优化器决定。`optimize_rho_coord` 先以旧 `solve_coord` 的 ρ 做完整 `optimize`，再逐用户试 7 点网格（warm-start 250 步），最后再完整多起点；旧 16 样本上它只把 422.76 提到 424.10（+0.3%）。这套流程数值上自洽、可复现；主要风险是"总速率 + 软 c_min"本身把弱用户压到边界，以及局部最优/预算有限。

**是否夸大 W-opt 收益**：收益真实但需限定口径：① W-opt 是完整 CSI oracle（72 维），与 DDPG/标量动作不同信息集；② ρ=0.25 使语义速率乘 4，弱用户被压到 c_min 边界（RSMA+ W-opt 平均 `min c`=0.205 Mbps，c_min=0.2），Σc 最大不等于用户均改善；③ 4×300 未完全收敛：32 步抽查 8×600 后 RSMA+ 高 4.7%、SDMA 高 8.0%、NOMA 高 0.1%；④ 旧 97.06→373.44（3.85×，按均值比 +284.8%）是 UMa-NLOS 场景，不能与 6.0698e8 拼成同一对比。W-opt 对真-h MRT-realized 的 RSMA+ 比值为 3.50×，仍很高。

## 三、当前 V2X-LOS 的 480 步重算

协议：K=8、v=50 km/h、seeds 2000–2003、4 ep×30 步=480；p_c∈[0,1] 24 点网格、ρ 7 点坐标搜索、闭式 a、clip ±8；每步重新优化 W（4×300，与旧 `zhao_beam_full.py` 相同；1 个 MRT 起点 + 3 个随机；全不可行才 repair）。同一 480 步 γ0/h 与主表时间索引一致。直接式重算的标量锚点：RSMA+ 607.59（主表 env 606.98，+0.10%）、RSMA(0.2) 248.55（248.30，+0.10%）、NOMA 487.75（484.77，+0.62%）、SDMA 208.60（208.39，+0.10%）；差异仅来自编码 clip/softmax。W-opt 使用直接求解器的精确 ρ（0.25）；主表 env 解码 ρ=0.25025，差异约 0.1%。V2X-LOS 下 RSMA+ 选 p_c=0.998×74 + 0.999×406；RSMA+/RSMA(0.2)/SDMA 的 ρ 全为 0.25，NOMA 为 0.7×7+0.25。

| 方案（Mbps） | 标量 MRT | 主表登记 | 真-h MRT-realized | **W-opt（4×300）** | W-opt/标量 | W-opt/MRT-real |
|---|---:|---:|---:|---:|---:|---:|
| PSCom-RSMA+ | 607.59 | 606.98 | 493.07 | **1724.58** | 2.838× | 3.498× |
| PSCom-RSMA(0.2) | 248.55 | 248.30 | 228.35 | **1735.94** | 6.984× | 7.602× |
| PSCom-SDMA | 208.60 | 208.39 | 223.46 | **1430.24** | 6.856× | 6.400× |
| PSCom-NOMA | 487.75 | 484.77 | 410.33 | **469.74** | 0.963× | 1.145× |

四方案 W-opt 均可行 480/480、c_min_ok 480/480、平均功率 1.000 W；SDMA repair 72/480（均最终可行，repair 步均值反而更高），RSMA+/NOMA repair 0。按 seed 的 W-opt 均值：RSMA+ 1728.0/1714.6/1718.7/1737.0；SDMA 1446.4/1412.8/1436.8/1424.9；NOMA 457.5/473.2/471.1/477.3。W-opt 解高度不均：以 step 0 的 SDMA 为例，逐用户 c 为 9.5/10.1/619.5/7.5/0.2/8.5/355.7/32.4 Mbps，弱用户被压到 c_min 边界；Σc 最大不等于逐用户公平。

**方案间配对（480 步）**：RSMA+ vs SDMA：标量 2.913×（+191.3%）→ W-opt 1.206×（+20.6%），真-h MRT-realized 2.207×；RSMA+ vs NOMA：1.246×（+25.2%）→ 3.671×（+267.1%）；SDMA vs NOMA：标量 0.428×（NOMA 高 133.8%）→ W-opt 3.045×（SDMA 高 204.5%）。

**如何解读**：标量 MRT 的三条公共流线（RSMA+、RSMA(0.2)、NOMA）都把"公共波束对所有用户满阵增益"写进 r_c，这是 1/M 干扰期望之外的另一层理想化；SDMA 没有公共流，不受这条假设影响，但其私有流干扰仍被 1/M 平均。于是标量表里 NOMA 排在 SDMA 前、RSMA+ 仅领先 25%，并不能直接当作"波束固定时的公平排序"；至少要先在同为真-h MRT 的 493.07/410.33/223.46 下比较，才消除共同波束假设的偏差（此时 RSMA+ 对 SDMA 为 2.21×，对 NOMA 为 1.20×）。

**预算/ρ 敏感性**：32 个均匀抽样 step 上，8×600 相对 4×300 的均值比分别为 RSMA+ 1.0467、RSMA(0.2) 1.0423、SDMA 1.0799、NOMA 1.0011。即 4×300 对 RSMA+/SDMA 分别保守约 4.7%/8.0%；按比例外推 RSMA+≈1806、SDMA≈1545、NOMA≈470，RSMA+ 对 SDMA 约 +17%，仍远低于 +191%。2 个 step 的 `optimize_rho_coord` 抽查仅提高 +0.56%/+0.70%，固定 ρ 略保守，不改变结论；NOMA W-opt 后重搜 ρ 与固定 ρ 结果完全相同。

## 四、SDMA/NOMA W-opt 与公平性

`src/zhao_beam_baselines.py` 在同一 h、同一 ρ、同一功率约束下实现：**SDMA**：p_c=0、w0=0、a=0，优化 K 条私有波束 `W_k` 最大化 `Σr_p,k/ρ_k`，约束 `r_p,k/ρ_k≥c_min`；**NOMA**：p_k=0、只有 w0，optimize w0 最大化 `r_0c=min_k r_c,k`（a 闭式，ρ 给定；因 r_p=0，等效 max-min 波束成形）。两者均复用与 RSMA 相同的 Adam 多起点/罚函数/repair/预算（4×300），最终 numpy 精算；另给 NOMA 固定方向后的 ρ 坐标搜索（方向与 P_tx 无关，结果不变）。SDMA 的 ρ 取 `solve_sdma`（全 0.25），NOMA 取 `solve_noma`（0.7×7+0.25）。

NOMA 的 W 优化结果稳定：8×600 只提高 0.1%，480/480 可行，且 W-opt 后 ρ 坐标搜索回到同一 ρ=0.7×7+0.25；这不是优化器没跑好，而是单波束 max-min 的结构上限（r_0c 平均 118.07 Mbps；标量 NOMA 的 r_0c 约 122.6 Mbps）。SDMA 的 W-opt 则利用 4 天线阵列对 8 条私有波束做干扰管理，平均比标量 MRT 高 6.86×；其 repair 72 步全部被修复且均值更高，说明可行性罚项总体有效。

W-opt 后 RSMA+ 与 RSMA(0.2) 几乎相同（1724.58 vs 1735.94）并非错误：V2X-LOS 下两者 ρ 全为 0.25，是同一优化问题；0.66% 差异来自 `rho_c` 初值（0.998/0.999 vs 0.2）与 Adam 局部最优。它说明 W-opt 对 p_c 初值不敏感，主表中 606.98 vs 248.30 的 2.44× 在 W 优化后不再存在。**公平化的含义**：RSMA+ 对 SDMA 的 +191.3% 主要是 SDMA 只做 MRT 等功率造成的；给 SDMA 相同的 W 自由后，差距降到 +20.6%。NOMA 的标量 484.77 本身已接近其真-h W-opt 上限（469.74，−3.1%），其相对 SDMA 的领先是标量公共流等增益假设的产物；W-opt 后 SDMA 反超。据此，论文若保留主表，应把主表明确为"固定 MRT 等功率"口径，不能把 +191.3%/+25.21% 当作公平波束优化下的算法差距，也不能声称排序"与原文一致"；建议在附录给出本 W-opt 公平性表（或至少声明 SDMA/NOMA 未做 W 优化）。

**对论文表述的最小修改建议**：① 主表标题/脚注改为"固定 MRT 等功率、私有流等功率"，并把 SDMA、NOMA 列为"仅 MRT 基线"；② 摘要/结论中的 +191.3% 与 +25.21% 不应表述为公平波束优化下的 RSMA 优势，若保留须加"对手固定 MRT"限定，并补本审计的 W-opt 公平表（RSMA+ 1724.58、SDMA 1430.24、NOMA 469.74 Mbps）；③ 排序结论改为：MRT 口径 RSMA+>NOMA>SDMA 是模型假设与基线实现共同造成的，W-opt 口径为 RSMA>SDMA>>NOMA，因此只有"RSMA 最高"是稳健的，不能声称与 Zhao 原文的 NOMA/SDMA 次序一致。

## 五、局限与复现

W-opt 用完整 CSI、非凸 Adam（4×300，非全局最优；8×600 抽查显示 RSMA/SDMA 仍偏低）；固定 ρ 只做 2 步坐标抽查；单一 K=8、v=50 km/h 点；`make_channel` 为逐时隙独立瑞利方向，不是实测 V2X 信道；仍是独立模型级实验，未接入 DRL，也未实现 Zhao 的 SCA。可选的 Non-semantic W-opt 未做（其主表值仅 70.87 Mbps，不影响 RSMA/SDMA/NOMA 的排序判断）。此外，本次只重算 K=8、v=50 km/h 普通默认点；未重跑四类扫描的 W-opt 版本；未实现 SCA 与联合 W-ρ 全局优化；W-opt 的 4×300 预算与旧 `zhao_beam_full.py` 对齐，32 步 8×600 抽查提示 RSMA+/SDMA 仍有约 5%/8% 的提升空间，故本表应视为"相同旧预算下的保守下界"。结果与脚本：`code/results/zhao_beam_fair/{bench.csv, summary.csv, paired_diff.csv, summary_by_seed.csv, scheme_compare.csv, budget_check.csv, scalar_summary.csv, cache.npz, prep_info.json, run_info.json, audit_checks.json, README.md}`；复现命令见该目录 README。
