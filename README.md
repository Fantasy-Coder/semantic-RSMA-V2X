# 面向 RSMA-V2X 网络的语义通信策略研究（Zhao 2025 复现 · V2X highway-LOS 主场景）

> **最终主线（2026-12-18 夜定稿）**：照抄 Zhao 2025 (IEEE TCOM) 的模型与仿真结构（式 (2)–(12) + Algorithm 1 + 3 个文献基线 +
> 4 类单变量扫描 + 5 张结果图），把信道换成 **V2X highway LOS（3GPP TR 37.885）**，用 DDPG 作为学习法对照。
> 早前在 UMa-NLOS（600 m、6 dB 阴影）压力场景下的结果、语义掩码、β 功率分配、W 数值优化、K/车速扫描等都只作**附录/历史**。

## 主结果（K=8，v=50 km/h，p0=0.005 W，Pmax=1 W，B=10 MHz；4 seed × 4 episode = 480 步/线）

| # | 策略 | Σc_k (bps) | c_min_ok | 说明 |
|---:|---|---:|---:|---|
| 1 | **PSCom-RSMA+**（p_c 网格 × ρ 坐标搜索 × 闭式 a） | **3.7086e8 ± 4.82e6** | 1.000 | proposed 数值解 |
| 2 | PSCom-NOMA（仅公共流） | 3.6172e8 ± 8.40e6 | 1.000 | 比 RSMA+ 低 2.53%（p=0.236，ns） |
| 3 | **DDPG-24k**（学习法，4 seed） | **2.5098e8 ± 9.96e6** | 1.000 | = RSMA+ 的 67.7%，NOMA 的 69.4% |
| 4 | PSCom-RSMA(0.2)（固定 p_c=0.2） | 2.1759e8 | 1.000 | 旧 Ref+ |
| 5 | PSCom-SDMA（仅私有流） | 1.8262e8 | 1.000 | RSMA+ 比它高 103.1% |
| 6 | Random | 1.3676e8 | 1.000 | |
| 7 | Even | 7.4413e7 | 1.000 | ρ=0.9 |
| 8 | Non-semantic-RSMA | 7.0872e7 | 1.000 | RSMA+ 比它高 423.3%（5.23 倍） |
| 9 | Zhao-Ref（Algorithm 1，MRT 等功率） | 6.4431e7 | 1.000 | 退化对照 |

**排序与 Zhao 原文部分一致**：RSMA 类最高、非语义最差一致；但 NOMA 与 SDMA 的次序不同（原文 NOMA 略低于 SDMA；本文 V2X-LOS 下 NOMA 3.617e8 > SDMA 1.826e8）。

## 小创新：学习—解析混合策略（DDPG-A）

保留 DDPG 对公共功率占比 $p_c$ 的输出（均值 0.862），把 $\rho$ 交给 7 点坐标搜索、$\mathbf a$ 交给闭式解（解析层）：
**2.5098e8 → 3.4982e8 bps（+39.4%）= PSCom-RSMA+ 的 94.3%、NOMA 的 96.7%**（不重训，同一批 4 ckpt；`scripts/zhao_hybrid_eval.py`、`figs/los/fig_hybrid.png`、图 5-6 / 表 5-2）。
中间变体 DDPG+闭式a = 2.6098e8（+4.0%）→ 差距主要在 $\rho$。

## 4 类单变量扫描（图在 `code/figs/los/`）+ 学习曲线

| 图 | 内容 | 关键结论 |
|---|---|---|
| 图 5-1 `fig_p0.png` | Σc vs p0（0.001–0.05 W，6 点） | p0↑ → Σc 降（RSMA+ −25.5%）；Non-sem 恒定；RSMA+ 最高 |
| 图 5-2 `fig_pmax.png` | Σc vs Pmax（0.25–4 W，5 点） | NOMA 单调 +76.4%；RSMA+ 非单调（0.25 W 领先 NOMA +37.1%，≥2 W 与 NOMA 并列 pc=1） |
| 图 5-3 `fig_bandwidth.png` | Σc vs B（5–40 MHz，4 点） | 近似线性；RSMA+ ×7.37、NOMA ×5.50（亚线性）、SDMA ×7.99 |
| 图 5-4 `fig_noise.png` | Σc vs 噪声倍数（0.5–4×，4 点） | NOMA 单调 −22.7%；RSMA+ 非单调（求解器 pc=1.00↔0.95 切换的实现/编码效应，固定 pc=0.95 时单调降） |
| 图 5-5 `fig_learning.png` | DDPG 24k 学习曲线（4 seed 均值±std） | 24k 评估 2.510e8；低于 RSMA+/NOMA，高于其余线 |
| 备用 `fig_main_bar.png` | 主表 8 线条形图 | 未进正文编号 |

## 文档（最终版）

- `docs/论文-第1章-Zhao口径.md`（绪论，已按 V2X-LOS 改数字）
- `docs/论文-第2章-Zhao口径.md`（系统模型，参数表已改 V2X highway LOS）
- `docs/论文-第3-6章-V2X-LOS.md`（方法/仿真设置/结果/结论，6326 字，5 图 2 表）
- 合并稿：`paper/论文初稿-V2X-LOS.md`、`paper/论文初稿-V2X-LOS.docx`
- 结果：`docs/结果-Zhao-第九批-V2X-LOS扫描A.md`、`...扫描B.md`、`...第十批-V2X-LOS-DDPG与主表.md`
- 场景与诊断：`docs/学习/07-V2X信道RSMA退化诊断.md`、`docs/学习/06-V2X语义RSMA论文-设置与结论.md`、`docs/学习/00-学习总结与整改计划.md`
- 历史（归档）：`docs/结果-Zhao-第一~八批*.md`、`docs/论文-第3-6章-Zhao口径.md`（UMa-NLOS 场景）、`docs/审计-Zhao结果.md`、`docs/掩码-方案.md` 等——**不是最终主线，仅供追溯**。

## 关键文件与命令

```powershell
$root='E:\Graduation_project\mid-term'; $py="$root\envs\rsma_sem\python.exe"
Set-Location "$root\code"; $env:PYTHONIOENCODING='utf-8'

# 场景配置：configs/v2x_los.yaml（主场景） / configs/default.yaml（旧 UMa-NLOS 压力场景）
# 4 类扫描（5 条解析线；p0/Pmax 与 B/噪声 分两批 tag）
& $py scripts\zhao_sweep_zhao.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 --scans p0,pmax --tag zhao_los_A --no-ddpg --no-anchor-check
& $py scripts\zhao_sweep_rsmaplus.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 --scans p0,pmax --tag zhao_los_A --workers 8
& $py scripts\zhao_sweep_zhao.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 --scans bandwidth,noise --tag zhao_los_B --no-ddpg --no-anchor-check
& $py scripts\zhao_sweep_rsmaplus.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 --scans bandwidth,noise --tag zhao_los_B --workers 8
# DDPG（4 seed，24k 步，repair 开）
foreach ($s in 0..3) { & $py scripts\zhao_train.py --config configs/v2x_los.yaml --K 8 --speed 50 --seed $s --steps 24000 --repair-cmin --tag "zhao_ddpg_los_s$s" }
# 插图 + 主表
& $py scripts\zhao_plot_los.py
```

## 主要代码文件

```
code/src/zhao.py             # Zhao 模型/式(2)-(12)/Algorithm 1/定理1/solve/solve_coord；p_c∈[0,1]；1/M 干扰
code/src/zhao_env.py         # MDP（动作 2K+1，观测 3K+3）
code/src/zhao_baselines.py   # PSCom-NOMA / PSCom-SDMA / Non-semantic-RSMA
code/src/zhao_rsmaplus.py    # PSCom-RSMA+（pc 网格 13 点含 0/1 端点 × ρ 坐标搜索）
code/src/zhao_channel.py     # Zhao 原设置信道（K=4,M=8,128.1+37.6log d）——一致性旁证用
code/scripts/zhao_sweep_zhao.py / zhao_sweep_rsmaplus.py / zhao_bench.py / zhao_train.py / zhao_plot_los.py
code/configs/v2x_los.yaml    # 主场景：3GPP TR 37.885 highway LOS（86.2 dB@100 m, α=1.67, shadow 3 dB, d∈[30,300] m, K=8, M=4）
code/results/zhao_los_A,B/   # 4 类扫描（5 线）主表/逐 seed/summary
code/results/zhao_ddpg_los_s0..3/  # DDPG-24k 4 seed（eval_quick.csv + train_curve.csv）
code/results/los10_summary/  # 主表汇总
code/figs/los/               # 最终 6 张图（PNG 300dpi + PDF） + README
```

## 已知局限（写入论文 §6）

- 未实现 Zhao 的 SCA 波束优化（W 固定 MRT 等功率）；p_c/ρ 动作编码有 ±3 logit 截断（ρ∈[0.2856,0.9644]）。
- DDPG 动作被 actor out_scale=2 限制：p_c≤0.881、ρ∈[0.34,0.91]；这解释差距的 13.9%，余下 86.1% 是 ρ/a/动态优化差距。
- 噪声扫描的 RSMA+ 非单调是求解器在 pc=1.00 与 0.95 之间切换的实现/编码效应，不是物理增益。
- 参数多为本文设定；单 K（8）、单速度（50 km/h）；A/B/C 等无文献标定。
- 旧 UMa-NLOS 压力场景下最弱用户锁死 r_0c → p_c*=0（RSMA≈SDMA）：条件性结论，放附录。
