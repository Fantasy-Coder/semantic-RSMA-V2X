# 面向 RSMA-V2X 网络的语义通信策略研究（Zhao 2025 复现 · V2X highway-LOS 主场景）

> **最终主线（2026-12-19 基础复核修复后定稿）**：照抄 Zhao 2025 (IEEE TCOM) 的模型与仿真结构（式 (2)–(12) + Algorithm 1 + 3 个文献基线 +
> 4 类单变量扫描 + 6 张结果图），把信道换成 **V2X highway LOS（3GPP TR 37.885）**，用 DDPG 作为学习法对照。
> 动作编码 logit 截断已由 ±3 放宽到 **±8**；PSCom-RSMA+ 的 $p_c$ 网格扩为 **24 点**（含 0.99/0.995/0.998/0.999）；DDPG 另以 `out_scale=5` 重训（4 seed × 24k）。
> 本页数字均为修复后最终值，权威表：`docs/结果-Zhao-第十三批-基础复核总表.md`。
> 早前在 UMa-NLOS（600 m、6 dB 阴影）压力场景下的结果、语义掩码、β 功率分配、W 数值优化、K/车速扫描等都只作**附录/历史**。

## 主结果（K=8，v=50 km/h，p0=0.005 W，Pmax=1 W，B=10 MHz；解析线 4 seed × 4 episode = 480 步/线；DDPG 系 4 ckpt × 480 = 1920 步/线）

| # | 策略 | Σc_k (bps) | ± | reward | 说明 |
|---:|---|---:|---:|---:|---|
| 1 | **PSCom-RSMA+**（24 点 p_c × ρ 坐标搜索 × 闭式 a） | **6.0698e8** | 8.59e6 | +7.157 | proposed 数值解；比 NOMA 高 25.21% |
| 2 | **DDPG-A（os5，混合）** | **5.4948e8** | 19.16e6 | +6.384 | = RSMA+ 的 90.5%、NOMA 的 113.3% |
| 3 | PSCom-NOMA（仅公共流） | 4.8477e8 | 11.32e6 | +5.515 | RSMA+ 比它高 25.21%（p=4.36e−6，4/4 seed 均高） |
| 4 | DDPG+闭式a（os5） | 4.7494e8 | 30.37e6 | +5.383 | = RSMA+ 的 78.2%、NOMA 的 98.0% |
| 5 | DDPG-24k（os5，动作范围放宽） | 4.1680e8 | 42.95e6 | +4.601 | = RSMA+ 的 68.7%、NOMA 的 86.0%；比 os2 高 66.0% |
| 6 | DDPG-A（os2，混合） | 3.9898e8 | 7.15e6 | +4.362 | = RSMA+ 的 65.7%；p_c≤0.88 最优的 98.7% |
| 7 | DDPG+闭式a（os2） | 2.6812e8 | 6.30e6 | +2.603 | 较 DDPG(os2) +6.8% |
| 8 | DDPG-24k（os2，原始动作范围） | 2.5098e8 | 9.96e6 | +2.373 | = RSMA+ 的 41.3%、NOMA 的 51.8% |
| 9 | PSCom-RSMA(0.2)（固定 p_c=0.2） | 2.4830e8 | 0.019e6 | +2.337 | 固定公共功率消融 |
| 10 | PSCom-SDMA（仅私有流） | 2.0839e8 | 0.008e6 | +1.800 | RSMA+ 比它高 191.3%；NOMA 比它高 132.6% |
| 11 | Random | 1.3676e8 | — | +0.838 | |
| 12 | Even | 7.4413e7 | — | 0.000 | ρ=0.9 |
| 13 | Non-semantic-RSMA | 7.0872e7 | 0.007e6 | −0.048 | RSMA+ 比它高 756.4%（8.56 倍） |
| 14 | Zhao-Ref（Algorithm 1，MRT 等功率） | 6.2155e7 | — | −0.165 | 退化对照（0.835×Even） |

注：解析线 ± 为 4 个评测 seed 的 std；DDPG 系 6 行为 4 个 ckpt 的 std（ckpt std，反映训练随机性）；Random/Even 无 seed std。全部 `c_min_ok`=1.000、`power`=1.000。DDPG 系对应 seed std：os5 14.82/9.36/1.70e6，os2 2.43/1.71/5.55e6（顺序为 DDPG-24k、DDPG+闭式a、DDPG-A）。

**排序与 Zhao 原文部分一致**：RSMA 类最高、非语义最差一致；但 NOMA 与 SDMA 的次序不同（原文 NOMA 略低于 SDMA；本文 V2X-LOS 下 NOMA 4.848e8 > SDMA 2.084e8，+132.6%）。
**RSMA+ 对 NOMA +25.21%**（配对 t=79.63，p=4.36e−6，4/4 seed 均高）；对 RSMA(0.2) +144.5%、SDMA +191.3%、NonSem 8.56×、Random +343.8%、Even +715.7%、Zhao-Ref 9.765×。
默认点 p_c 选择：0.999×406 拍、0.998×74 拍（p_c=1.00 与 ≤0.98 均 0 拍）；8 户全取 ρ=0.25，p_comp=0.124 W（占 Pmax 12.39%）。p_c→1⁻ 时极小私有功率的 SINR 上界 M/(K−1)=4/7（约 6.5 Mbps/户），p_c=1 时严格为 0，故最优 p_c 在 0.998–0.999 而非 1。

## DDPG 两套动作范围与差距诊断

- **os2（原始 out_scale=2）**：p_c≤0.881、ρ∈[0.34,0.91]；4 seed × 24k 后 DDPG-24k = **2.5098e8 ± 9.96e6**（ckpt std），为 RSMA+ 的 41.3%、NOMA 的 51.8%，仅略高于 PSCom-RSMA(0.2)（+1.1%）。
- **os5（动作范围放宽，重训 out_scale=5）**：p_c≤0.9933、ρ∈[0.255,0.995]；DDPG-24k = **4.1680e8 ± 42.95e6**（ckpt std），为 RSMA+ 的 68.7%、NOMA 的 86.0%，比 os2 高 **+66.0%**。
- **差距归因**：os2 的差距 RSMA+−DDPG = 3.560e8 bps，其中 p_c 上界（p_c≤0.88 最优 4.0418e8）占 **57.0%**（2.028e8），给定 p_c 的 ρ/a 学习占 **43.0%**（1.532e8）；os5 的剩余差距 1.902e8 bps 主要来自 17 维动作的 ρ/a 学习（DDPG+闭式a(os5)=4.7494e8 → DDPG-A(os5)=5.4948e8）。
- 学习曲线（4 seed，图 5-5 `fig_learning.png`）：os5 由初期约 1.1–1.4e8 升至 4.4–4.7e8 量级，24k 评估 4 ckpt = 4.4483/4.5790/3.6393/4.0052e8；os2 对照 2.3666/2.5794/2.5171/2.5761e8，4 ckpt 聚合 2.5098e8。

## 小创新：学习—解析混合策略（DDPG-A）

保留 DDPG 对公共功率占比 $p_c$ 的输出（os5 actor 均值 0.988，动作上界 0.9933），把 $\rho$ 交给 7 点坐标搜索、$\mathbf a$ 交给闭式解（解析层）：
**4.1680e8 → 5.4948e8 bps（+31.8%）= PSCom-RSMA+ 的 90.5%、NOMA 的 113.3%（超过 NOMA）、DDPG(os5) 的 131.8%、DDPG(os2) 的 219.0%**（不额外重训，沿用 os5 的 4 ckpt；`code/scripts/zhao_hybrid_eval.py --ckpt-glob "zhao_ddpg_los_os5_s*"`、`code/figs/los/fig_hybrid.png`、图 5-6 / 表 5-2）。
中间变体 DDPG+闭式a(os5) = 4.7494e8（较 DDPG(os5) +13.9%）；os2 对照 DDPG-A = 3.9898e8（RSMA+ 的 65.7%、DDPG(os2) 的 159.0%、p_c≤0.88 最优的 98.7%）。
DDPG-A(os5) 与 RSMA+ 的剩余差距 5.75e7 bps（9.5%）来自 actor 的 p_c（均值 0.988）与最优 0.998–0.999 的差别。

## 4 类单变量扫描（图在 `code/figs/los/`）+ 学习曲线与混合图

| 图 | 内容 | 关键结论 |
|---|---|---|
| 图 5-1 `fig_p0.png` | Σc vs p0（0.001–0.05 W，6 点） | RSMA+ 6.126→4.797e8 单调 −21.7%；NOMA 4.920→4.445e8（−9.6%）；SDMA 2.084→1.486e8；NonSem 恒定 0.709e8；6/6 点 RSMA+ 最高 |
| 图 5-2 `fig_pmax.png` | Σc vs Pmax（0.25–4 W，5 点） | RSMA+ 4.958→6.624e8 单调 +33.6%；NOMA 3.922→5.715e8（+45.7%）；RSMA+ 领先 +26.40%/+26.65%/+25.21%/+21.32%/+15.91%，2/4 W 全选 0.999、不再与 NOMA 并列 |
| 图 5-3 `fig_bandwidth.png` | Σc vs B（5–40 MHz，4 点） | RSMA+ ×6.60（亚线性）、NOMA ×6.23（亚线性）、SDMA ×7.99、NonSem ×7.98；RSMA+ 严格满足 Σc(B)=(B/10)Σc(10,·)（与噪声同源）；4/4 点排序稳定 |
| 图 5-4 `fig_noise.png` | Σc vs 噪声倍数（0.5–4×，4 点） | RSMA+ 6.392→6.070→5.675→5.275e8 单调 −17.5%（旧非单调已消失）；NOMA 5.247→4.049e8（−22.8%）；pc 随噪声平滑下移（0.999→0.998/0.999→0.995/0.998/0.999→0.990/0.995/0.998）；4/4 点排序稳定 |
| 图 5-5 `fig_learning.png` | DDPG-24k（os5）学习曲线（4 seed 均值±std；灰虚线 os2 对照） | 24k 评估 4.168e8 ± 0.430e8（ckpt std）；低于 RSMA+/NOMA，高于其余线 |
| 图 5-6 `fig_hybrid.png` | 混合策略 6 条：RSMA+、DDPG-A(os5)、NOMA、DDPG+闭式a(os5)、DDPG(os5)、DDPG-A(os2) 对照 | DDPG-A(os5)=5.4948e8 = RSMA+ 90.5%、NOMA 113.3% |
| 备用 `fig_main_bar.png` | 主表 10 条（不含 DDPG-A(os2)；Zhao-Ref 竖虚线 6.216e7） | 未进正文编号 |

四组扫描共 19/19 个点严格满足 RSMA+ > NOMA > PSCom-RSMA(0.2) > SDMA > NonSem；`c_min_ok` 全 1.000、`fallback`=0、每拍 24/24 候选可行。

## 文档（最终版）

- `docs/论文-第1章-Zhao口径.md`（绪论，已按复核修复后数字更新）
- `docs/论文-第2章-Zhao口径.md`（系统模型，参数表 V2X highway LOS；模型未变）
- `docs/论文-第3-6章-V2X-LOS.md`（方法/仿真设置/结果/结论，8286 汉字 / 约 3.77 万字符，6 图 2 表）
- 合并稿：`paper/论文初稿-V2X-LOS.md`、`paper/论文初稿-V2X-LOS.docx`（需按本页数字重新合并）
- 结果：`docs/结果-Zhao-第十二批-编码修复后扫描A.md`、`...扫描B.md`、`docs/结果-Zhao-第十三批-基础复核总表.md`、`docs/结果-Zhao-第十一批-混合策略DDPG+解析.md`（修复前旧 os2 混合，仅供追溯）
- 场景与诊断：`docs/学习/07-V2X信道RSMA退化诊断.md`、`docs/学习/06-V2X语义RSMA论文-设置与结论.md`、`docs/学习/00-学习总结与整改计划.md`
- 历史（归档）：`docs/结果-Zhao-第一~十一批*.md`、`docs/论文-第3-6章-Zhao口径.md`（UMa-NLOS 场景）、`docs/审计-Zhao结果.md`、`docs/掩码-方案.md` 等——**不是最终主线，仅供追溯**。

## 关键文件与命令

```powershell
$root='E:\Graduation_project\mid-term'; $py="$root\envs\rsma_sem\python.exe"
Set-Location "$root\code"; $env:PYTHONIOENCODING='utf-8'

# 场景配置：configs/v2x_los.yaml（主场景，out_scale=2） / configs/v2x_los_os5.yaml（DDPG 动作范围放宽 out_scale=5）
# 4 类扫描（修复后；5 条解析线；RSMA+ 24 点 p_c 网格、logit ±8；p0/Pmax 与 B/噪声 分两批 tag）
& $py scripts\zhao_sweep_zhao.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 --scans p0,pmax --tag zhao_los2_A --no-ddpg --no-anchor-check
& $py scripts\zhao_sweep_rsmaplus.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 --scans p0,pmax --tag zhao_los2_A --workers 8
& $py scripts\zhao_sweep_zhao.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 --scans bandwidth,noise --tag zhao_los2_B --no-ddpg --no-anchor-check
& $py scripts\zhao_sweep_rsmaplus.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 --scans bandwidth,noise --tag zhao_los2_B --workers 8 --no-anchor-check
# DDPG os2（原始 out_scale=2）与 os5（out_scale=5 重训），各 4 seed × 24k 步，repair 开
foreach ($s in 0..3) { & $py scripts\zhao_train.py --config configs\v2x_los.yaml --K 8 --speed 50 --seed $s --steps 24000 --repair-cmin --tag "zhao_ddpg_los_s$s" }
foreach ($s in 0..3) { & $py scripts\zhao_train.py --config configs\v2x_los_os5.yaml --K 8 --speed 50 --seed $s --steps 24000 --repair-cmin --tag "zhao_ddpg_los_os5_s$s" }
# 混合评估（os5 actor 为主；os2 对照另跑 --ckpt-glob "zhao_ddpg_los_s*" --tag zhao_hybrid_ddpg_los2）
& $py scripts\zhao_hybrid_eval.py --config configs/v2x_los.yaml --ckpt-glob "zhao_ddpg_los_os5_s*" --tag zhao_hybrid_ddpg_los_os5
# 插图
& $py scripts\zhao_plot_los.py
& $py scripts\zhao_plot_hybrid.py
```

## 主要代码文件

```
code/src/zhao.py             # Zhao 模型/式(2)-(12)/Algorithm 1/定理1/solve/solve_coord；p_c∈[0,1]；1/M 干扰
code/src/zhao_env.py         # MDP（动作 2K+1，观测 3K+3）；decode_action logit clip ±8
code/src/zhao_baselines.py   # PSCom-NOMA / PSCom-SDMA / Non-semantic-RSMA
code/src/zhao_rsmaplus.py    # PSCom-RSMA+（pc 网格 24 点含 0/1 端点 × ρ 坐标搜索）
code/src/zhao_channel.py     # Zhao 原设置信道（K=4,M=8,128.1+37.6log d）——一致性旁证用
code/scripts/zhao_sweep_zhao.py / zhao_sweep_rsmaplus.py / zhao_bench.py / zhao_train.py / zhao_hybrid_eval.py / zhao_plot_los.py / zhao_plot_hybrid.py
code/configs/v2x_los.yaml    # 主场景：3GPP TR 37.885 highway LOS（86.2 dB@100 m, α=1.67, shadow 3 dB, d∈[30,300] m, K=8, M=4），out_scale=2
code/configs/v2x_los_os5.yaml# 同上，仅 rl.out_scale=5（DDPG 动作范围放宽重训）
code/results/zhao_los2_A,B/  # 修复后 4 类扫描（5 线）主表/逐 seed/summary
code/results/zhao_ddpg_los_os5_s0..3/  # DDPG-24k os5 重训 4 seed（eval_quick.csv + train_curve.csv）
code/results/zhao_ddpg_los_s0..3/      # DDPG-24k os2 原始动作范围（对照）
code/results/zhao_hybrid_ddpg_los_os5/ # DDPG-A 等混合 os5（bench.csv）
code/results/zhao_hybrid_ddpg_los2/    # DDPG-A 等混合 os2（bench.csv）
code/results/zhao_pccap_diag2/         # p_c≤0.88 最优 4.0418e8（差距归因用）
code/results/zhao_bench_los2_repair/   # Random / Even / Zhao-Ref / Zhao-Ref+（修复后）
code/figs/los/               # 最终 6 张图（PNG 300dpi + PDF） + README
```

## 已知局限（写入论文 §6）

- 未实现 Zhao 的 SCA 波束优化（W 固定 MRT 等功率）；PSCom-RSMA+ 是 24 点 p_c 网格 × 7 点 ρ 坐标搜索 × 闭式 a 的数值参照，不是全局最优。
- 经复核修正了编码截断：动作 logit 截断 ±3 → ±8（ρ 可执行 [0.2503,0.9997]）；a 的零分量仍有约 0.03%–0.12% softmax 残余；p_c 网格（24 点）与 ρ 网格（7 点）仍是离散集。
- DDPG 动作范围：os2 p_c≤0.881、ρ∈[0.34,0.91]；os5 p_c≤0.9933、ρ∈[0.255,0.995]，仍到不了 0.995–0.999 与 1.00。os2 差距中 p_c 上界占 57.0%、给定 p_c 的 ρ/a 学习占 43.0%；os5 剩余差距主要来自 ρ/a 学习；DDPG-A(os5) 剩余 5.75e7（9.5%）来自 actor 的 p_c（0.988）与 0.998–0.999 的差别。
- 噪声扫描的旧非单调已随编码修复（±8）与 24 点近 1 网格消除，现 RSMA+ 随噪声 0.5→4× 单调下降 6.392→6.070→5.675→5.275e8。
- 参数多为本文设定；单 K（8）、单速度（50 km/h）；A/B/C 等无文献标定。
- 旧 UMa-NLOS 压力场景下最弱用户锁死 r_0c → p_c*=0（RSMA≈SDMA）：条件性结论，放附录。
