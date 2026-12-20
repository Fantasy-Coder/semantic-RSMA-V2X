> 🔴 **2026-12-20 12:00：本文件已过时（停在第十一轮前）——最新交接请看 `docs/交接-2026-12-20-中午-给下一位AI.md`**（含第 12–16 轮、p_c=.99 问题、对照结论）。


# 交接：给下一位 AI

> ⚠️ **2026-12-20 02:30 更新（第十轮，重要）**：第九轮的 v1 主表（995.9 / 588.8 / 293.7，1.691×）**已作废**——
> 两个 bug：(a) `_POWER_TOL=1e-9` 与 solver_tol 不匹配 → SDMA 约一半迭代点被误拒（低估 SDMA，v1 的 1.69× 虚高）；
> (b) NOMA 的 SCA 首轮即 SolverError（n_iter=0）→ v1 的 NOMA 列其实是 4 初值 MRT 基线。
> 已修（`_project_power` 投影 + max_iter 30→200）并重跑：**v2 主表 `results/zhao_recal_joint_rho_v2/` =
> RSMA 1054.5 / SDMA 706.9 / NOMA-MRT 293.7，RSMA/SDMA 1.492×（480/480 >1）**；W-opt 同 ρ 交叉验证 1.364×。
> 详见 `docs/审计-第十轮-SCA收敛率与功率容差修复.md`、`docs/诊断-SCA收敛.md`。
> 下面第 2–4 节仍保留（是交接时的状态），但**主表数字以 v2 为准**。
>
> ⚠️ **2026-12-20 03:25 更新（第十一轮）**：**24-seed 统计**完成（24 seed × 120 状态 = 2880 状态；
> 统计单元=seed）——**v3 精修口径（multi-start ρ + Alg1↔SCA 逐用户 ρ 精修）：
> RSMA 1131.1（95% CI [1112.4,1149.7]）/ SDMA 816.7 [805.4,828.1]，比值 1.3848 [1.3750,1.3944]，24/24 seed >1**；
> v2 无精修 24-seed：1078.3 / 721.3，1.4949 [1.4826,1.5071]；W-opt 同 ρ 480 状态：1.364×。
> 详见 `docs/审计-第十一轮-24seed统计与逐用户精修.md`。**论文主表建议用 24-seed v3（1.3848）**。
> 清理后旧结果已删（tag `pre-cleanup-v2` 可恢复）；`docs/清理清单.md` 记了删了什么。
> 仍未做：CSIT 在 v2/v3 标定下的重做（旧探针是 p0=0.005 口径）、参数敏感性、A(ρ) 深化。

> 2026-12-20 00:50。仓库 `E:\Graduation_project\mid-term`，commit `c93c272`，`main` 与 `origin/main` 同步。
> 读这一份再动手。末尾有「可以直接发给你的那段话」。

## 0. 一句话背景

本科毕业设计（山西大学，2026 届）：以 Zhao 2025 (IEEE TCOM) 的语义通信 PSCom-RSMA 模型为主线，
在 V2X highway-LOS 场景做**复现 + 改进**。用户要的是「**正确、无误、实验有力、结论正确**」——
不要求 IEEE 级创新高度。前一位 AI（我）做了大量实验，被用户反复批评「调参取巧、把局部最优当结论、
自我感觉良好」。**请把它当反面教材：任何漂亮数字先怀疑，再验证。**

GitHub: https://github.com/Fantasy-Coder/semantic-RSMA-V2X.git
（实验线存档分支 `explore-archive` = 清理前的 b2295b9；主分支是清理后的主线。）

## 1. 老板的红线

- 不要调参取巧。任何「好看数字」先问：对手有没有同等优化预算和搜索空间？是不是局部最优？统计单元对不对？
- 不要报喜不报忧；撤回的结论要明说。
- 无法验证的不要写成结论；写成条件式命题或标「未验证」。
- 不要动论文正文（老板说论文/PPT 暂时不写，只做建模+实验，记录到 `docs/`）。
- 自律、自主（老板讨厌被反问），但大动作写进 docs，每次 commit+push。
- 不要谎称「深度思考很久」；不要堆无意义实验。

## 2. 当前到底什么是可信的

### ✅ 完全正确（定义 / 实现层）

- **模型定义**（Zhao 2025，照原文）：`c_k=(a_k+r_k^p)/ρ_k`，`p_comp=p0·Σ_k f(ρ_k)`，`Pmax`/`cmin` 约束，目标 `max Σc`。
- **结构事实**：`r_0^c=min_k r_k^c`（公共流被最差用户钳住）；`p_c=0` 退化为 SDMA、`p_c=1` 为 NOMA；
  标量 MRT 等功率下私有流 SINR 封顶 `M/(K−1)`。
- **实现**：`src/` 13 个模块 —— `zhao.py`（模型/`optimal_a`/`semantic_rate`）、`zhao_sca.py`（式(43) SCA，cvxpy/Clarabel）、
  `zhao_beam.py`（Adam W-opt）、`zhao_alg3.py`（Alg1–3）、`zhao_env.py`（V2X 环境）、`zhao_channel.py` 等；
  经 V1–V8 验收（**V5/V6/V8 是 PARTIAL**；[23] 的数值参数从未拿到）。
- **数据协议**：4 seeds (2000–2003) × 4 episodes × 30 steps = 480 状态，same h，可复现。
  `results/zhao_beam_fair/cache.npz` 含 `gamma0,h,rho_rsmaplus,pc_rsmaplus,rho_sdma,rho_noma,…`。

### ⚠️ 目前唯一最新的主表（第九轮，重校准 multi-start joint ρ + SCA）

- 标定：`ZhaoParams(p0=0.04, c_min=1e7)`，K=8，M=4，B=10 MHz，Pmax=1 W，480 状态同 h。
- 协议（三方案完全一致）：每状态每方案 9 个候选 ρ（该方案标量解 + uniform 0.25–0.60）→ SCA → 取可行最优。
- 结果：**RSMA 995.9±127.6**（seed std 34.0） / **SDMA 588.8±103.8**（14.0） / **NOMA 293.7±30.2**（6.7）。
  **RSMA/SDMA = 1.691×**，480/480 状态 >1，median 1.66，min 1.15，max 2.97；RSMA/NOMA = 3.39×。
- 数据：`results/zhao_recal_joint_rho/`（`bench.csv`、`summary.json`、`part_0..7.csv` = 12960 候选级行）。
- **但它有 5 个未决问题**（见 §4）：SCA 收敛率低、候选集只有 9 点、W-opt 未重校、统计未做、NOMA 定义待交代。

### ❌ 已撤回 / 是错的 —— **别再引用**

| 旧说法 | 为什么错 |
|---|---|
| "RSMA 高于 SDMA +14.7%、高于 NOMA 4.16×"（主表 1750.2/1526.5/421.0） | 定标前（p0=0.005,cmin=2e5）的旧表；NOMA-SCA 480/480 失败，421 是退化值；**论文 §5.1 和摘要里还没改** |
| "不完美 CSIT 下 p_c 45.5%、RSMA/SDMA 1.57×" | 那是 QoS 约束不是 CSIT（同探针 α=0 已 48.9%）；已撤回（第六轮） |
| "重校准 SCA 主表 4.43×"（RSMA 953.4 / SDMA 215.4） | 外生 ρ 的假象：SDMA 被 ρ=0.25 锁死（p_tx=0.008 W）；给同样 ρ 搜索后是 1.69×（第八→九轮） |
| 逐用户 ρ 的 1.51× / 2.25× / 1.56× 等 | 已删的探索线（只在 explore-archive）；其中 2.25× 来自 A 查表 bug |
| 语义-比特共存、多层 RSMA、CSIT v2、AoII 等 | 已删，只在 explore-archive，未进论文 |

**论文现状：§5.1 主表仍是旧的 1750.2 那套；摘要也还引 1750；§5.10 的 CSIT 段已在第六轮改成新探针
（1.37%→4.55%），第七轮补了诊断段。论文整体落后于第八/九轮的结果。**

## 3. 必读文件（按顺序）

1. `docs/交接-给下一位AI.md`（本文件）
2. 最近五轮审计（都是我自己打自己脸，快速看懂踩过的坑）：
   - `docs/审计-重校准jointρ主表-第九轮.md`  ← **当前状态**
   - `docs/审计-重校准SCA主表与ρ外生问题-第八轮.md`
   - `docs/审计-不完美CSIT探针诊断-第七轮.md`
   - `docs/审计-自适应性口径复核-第六轮.md`
   - `docs/审计-最终V2X-LOS-第五轮.md`
3. 论文现状（内容过时，看结构）：`docs/论文-摘要-V2X-LOS.md`、`论文-第1章-Zhao口径.md`、`论文-第2章-Zhao口径.md`、
   `论文-第3-6章-V2X-LOS.md`、`论文-附录-V2X-LOS.md`、`paper/论文初稿-V2X-LOS.md`
4. 规格 / 验收 / 教训：`docs/Zhao2025-精读-可执行规格.md`、`docs/复现验收-V1-V8.md`、`docs/教训-全过程记录.md`、
   `docs/答辩总结-全部实验矩阵.md`（旧版，部分数字已过时）
5. 代码：`code/src/`（13 模块）、`code/scripts/`（32 个）、`code/results/`（38 个目录）、`code/configs/v2x_los.yaml`
6. 关键脚本：`v2x_recal_joint_rho.py` + `_merge.py`、`v2x_recal_sca.py`、`v2x_recal_rho_dump.py`、
   `v2x_recal_sdma_rho_check.py`、`v2x_recal_alg3.py`、`v2x_csit_main_setting.py`、`v2x_csit_pc_sweep.py`、
   `v2x_cmin_pc.py`、`v2x_maxmin_fair.py`、`v2x_imperfect_csit.py`、`zhao_v2x_recal_main.py`、`zhao_beam_fair.py`

> 注意：`zhao_sca_bench.py` / `zhao_alg3_bench.py` 等已在早前清理时删除（git `0a9f527^` 可取回）；
> 现在的 `v2x_recal_sca.py`、`v2x_recal_joint_rho.py` 是重写的。

## 4. 待办（建议优先级）

**P0**
1. **SCA 收敛率**：最优候选的 converged 仅 RSMA 5.2% / SDMA 93.8% / NOMA 0%（tol=1e-4 基本达不到，被 patience 停）。
   要么加迭代/改 tol/solver 设置；要么论文里明确「feasible=100%，converged 率另报」。
2. **统计**：所有 ±std 是步级（480 个相关步，不是独立样本）。要 seed 级汇总 + block bootstrap；
   4 个 seed 太少，要扩种子（20+）。不要用 480 当 n 做 t 检验（旧稿的 t=39.18 作废）。
3. **W-opt 在重校准标定下重做**（旧 W-opt 是定标前 p0=0.005）；与 SCA 的交叉验证要对同一 h、同一 ρ 协议。
4. **论文主表/摘要更新**为第九轮结果（老板说论文不急着写 —— 先记录在 docs 就行）。

**P1**
5. joint ρ 只是 9 点网格（multi-start 下界）：加 per-user 坐标搜索/精修，证明不是局部最优。
6. **参数敏感性**：ρ_min=0.25、f(ρ) 分段、p0、cmin 全是自设（[23] 原值拿不到）→ 要扫。
7. **CSIT**：expected-rate / 鲁棒 W-opt（把误差放进目标）；现有只有标称优化 + 固定 p_c 诊断
   （α=0.5 事后最优 p_c 0.35–0.5，6 状态、6/6 可行 vs 标称 375/4-of-12）。
8. **A(ρ)**：DeepSC 2 层 64 维、5,696 句、60 epochs、词级 BLEU-1 → A(1.0)=0.504, A(0.25)=0.463（−8.2%）；
   创新 1 的结论依赖这条很平的曲线 → 换度量（log-loss/BERT-sim）/大模型，或把创新 1 降级为局限。
9. **NOMA-SCA 定义**与 NOMA-B 不同（单公共波束 vs SC-SIC），要交代；NOMA-SCA 未收敛。

**P2**：事件路由负结果、DDPG-A、可复现性声明、K/M/v 敏感性、理论分析。

## 5. 环境与操作

- python：`E:\Graduation_project\mid-term\envs\rsma_sem\python.exe`；cwd 用 `code/`；
  设 `PYTHONIOENCODING=utf-8`、`PYTHONDONTWRITEBYTECODE=1`。
- 不要往 `$env:TEMP` 写临时脚本（有 struct.py 冲突）→ 放 `code/scripts/` 用完删。
- git：`E:\Git\cmd\git.exe`；HTTPS remote 已配；push 后 `git status -sb` 确认。
- 并行：`Start-Process` 会因 `NO_PROXY/no_proxy` 重复键报错 → 用 Python `subprocess.Popen` 起 8 分片（16 核）。
- 480 状态的 SCA 单进程约 6 min；multi-start joint ρ（12960 次 SCA）8 分片 ~5 min。

## 6. 沟通方式（给老板汇报时）

- 直说：哪些错了、撤回了什么、还差什么。
- 不要用「完成」「突破」「完美」——除非有证据。
- 老板被「漂亮数字」骗过多次（+14.7% → 4.43× → 1.69×），一定会追问「是不是调参取巧」。

---

## 7. 可以直接发给你的那段话

> 你是我的新助手，接手一个本科毕业设计项目。工作目录 `E:\Graduation_project\mid-term`（有 git，可看历史）。
> **先读 `docs/交接-给下一位AI.md`，再读它列出的最近五轮审计**（重点 `审计-重校准jointρ主表-第九轮.md`）。
>
> 这个项目前任 AI 犯了很多错：调参取巧、把局部最优当结论、报喜不报忧、自我感觉良好。
> 请你以「**正确、无误、实验有力、结论正确**」为最低标准：不要追求漂亮数字、不要堆实验，
> 任何结论都要能回答「对手有没有同等优化预算？这是不是局部最优？统计单元对不对？」。
>
> 当前唯一最新的结果是第九轮的重校准 joint ρ + SCA 主表（RSMA 995.9 / SDMA 588.8 / NOMA 293.7，1.69×），
> 但它还有 5 个未决问题（SCA 收敛率、候选集只有 9 点、W-opt 未重校、统计未做、NOMA 定义）。
> 论文里的 +14.7% 那套数字已经过时，不要引用。
>
> 先别写代码：读完交接文件后，用你自己的话复述「当前什么是可信的、什么是错的、你要先做哪一件事」，
> 我确认后再开始。之后：按 P0→P1 顺序做，每步记录到 `docs/`，commit+push。

> ➕ 2026-12-20 04:30 补充（阶段 B）：
> - **第十二轮（不完美 CSIT 期望速率鲁棒设计）**：docs/审计-第十二轮-CSIT期望速率鲁棒设计.md + docs/学习/19-...md；src/zhao_robust.py（SAA）、
esults/zhao_robust_csit*。σ_e²=0.25：RSMA 标称 301.2→鲁棒 459.5（+52.6%）、p_c .435→.960、可行率 .03→.92；SDMA 无增益；RSMA/SDMA 1.24→1.90。
> - **第十三轮（参数敏感性 p0/cmin/ρ_min/f）**：docs/审计-第十三轮-参数敏感性p0-cmin.md；
esults/zhao_sens*。p0≤.04 时 1.27–1.49，p0=.05 塌到 1.02；cmin 5–20M 为 1.41–1.67；ρ_min/f 1.36–1.42 稳。

> ➕ 05:25：**第十四轮 DeepSC 重训**（4层/128维/200ep）→ A(1.0)=0.753→A(0.25)=0.599(−20.4%)；
> 精度感知 RSMA 重跑：258.6 Mbps（0.639× 基线 404.4，旧 198.1/0.49× 弃用）。见 docs/审计-第十四轮-DeepSC重训与Aρ更新.md。
