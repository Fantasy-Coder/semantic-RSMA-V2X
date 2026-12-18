# Zhao 口径第十批：V2X highway-LOS 主场景 DDPG 重训与 K=8 主表

> 2026-12-18。**未 commit**；本批未改 `src/`、`scripts/`、`configs/v2x_los.yaml`（场景设置、`p_c∈[0,1]` 与 RSMA+ 网格以 commit `1cc5f57` 为准）。新增：`tools/zhao_los_default_eval.py`、`tools/los10_diag.py`、`tools/los10_pccap_diag.py`、`tools/los10_summarize.py`、本文件。落盘：`results/zhao_bench_los_{repair,norep}/`、`results/zhao_ddpg_los_s{0..3}/`、`checkpoints/zhao_ddpg_los_s{0..3}/agent.pt`、`results/zhao_los_default_self/`、`results/los10_diag/`、`results/los10_summary/`。
>
> **一句话结论**：V2X highway-LOS 默认点（K=8, v=50 km/h, p0=0.005 W, Pmax=1 W, B=10 MHz）重训的 DDPG-24k（4 seed）Σc = **2.5098×10⁸ ± 9.964×10⁶ bps**，c_min_ok = **1.0000**，reward = **+2.3728 ± 0.1339**。**比 Even 高 +237.3%（3.373×）、比 Random 高 +83.5%、比固定 p_c=0.2 的 RSMA(0.2)/Zhao-Ref+ 高 +15.3%、比 SDMA 高 +37.4%；但比 PSCom-RSMA+ 低 32.3%、比 PSCom-NOMA 低 30.6%**，在 8 条线中排第 3。c_min 约束在 LOS 下全程松弛：bench 开/关 repair 的 CSV 字节相同，全部 8 条线 c_min_ok=1.0000。

---

## 0. 设置、协议与产物

### 0.1 主场景（`configs/v2x_los.yaml`）

| 项 | 取值 |
|---|---|
| 信道 | 3GPP TR 37.885 highway LOS：`PL(d)=38.77+16.7·lg(d_m)+18.2·lg(fc_GHz)`，fc=5.9 GHz ⇒ **86.20 dB @100 m**；`α=1.67`；阴影 `σ=3 dB`；RSU 覆盖 `d∈[30,300] m` |
| 系统 | K=8, M=4（MRT），B=10 MHz，Pmax=1 W，NF=7 dB，fc=5.9 GHz，车速 v=50 km/h |
| 语义/资源 | p0=0.005 W，c_min=2×10⁵ bps，ρ_min=0.25，C=(1,0.7,0.4,0.25)，A=(−1,−3,−6)，`p_c∈[0,1]`；episode_len=30，slot=5 ms，deadline=20 ms |
| RSMA+ 网格 | `p_c_frac ∈ {0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0}`，端点用 pin env 映射精确执行；`solve_coord` 的 ρ 坐标搜索 + 闭式 a |
| `reward` | `r = Σc/c_scale − 1 − pen_c − pen_p`，`c_scale` = 该 episode reset 时的 Even Σc。本批所有线 `c_min_ok=1.0000`、`power=1.0000` ⇒ 罚项为 0，`reward ≡ Σc/Σc_Even − 1`（数值验证到 4 位：DDPG `2.5098e8/7.4413e7−1=2.3728`） |

**关键命名（避免歧义）**

- **PSCom-RSMA+**：自适应选 `p_c_frac`（上面的 13 点网格）+ `solve_coord` + 闭式 a；proposed 线。
- **PSCom-RSMA(0.2) ≡ Zhao-Ref+**：固定 `p_c_frac=0.2` + 同一 `solve_coord` + 闭式 a；两者数字**完全相同**（217,591,241.52 bps），本批主表记作 PSCom-RSMA(0.2)。
- **Zhao-Ref**：照抄 Zhao 的 Algorithm 1（`greedy_rho`）+ 闭式 a，固定 `p_c_frac=0.2`；只在本批 bench 里，作为附加参照（不进要求的 8 行主表）。
- **Even**：`p_c_frac=0.31`、`a_frac` 均匀、`ρ=0.9` 的固定启发式（bench 与 `zhao_train.even_action` 一致）。
- **Random**：动作各维 `U(−2,2)`，种子 0。
- **Non-semantic-RSMA**：不做语义压缩的 RSMA 线（`NonSemanticRSMAPolicy`）。

### 0.2 协议与统计口径

| 项 | 取值 |
|---|---|
| bench / 解析线评测 | eval seeds **2000–2003** × 4 episode × 30 step = **480 step/策略/点**；每个 seed 新建 env，episode 内连续 step；`repair_cmin=True`（另跑一份 False 对照） |
| DDPG 训练 | seeds **0,1,2,3**；`--steps 24000`；800 episode；46402 次梯度更新；batch=128，warmup=800，UTD=2，hidden=64，`out_scale=2.0`，γ=0.99，lr_a=3e-4，lr_c=1e-3，探索噪声 0.5→0.08@6000 步；`--repair-cmin` 开 |
| DDPG 快评 | 每个 ckpt 在 eval seeds 2000–2003 × 4 episode = **480 step** 上确定性 rollout，`repair_cmin=True`（与 bench 同 eval 协议、同 env 种子）；4 个 ckpt 共 **1920 step** 聚合成 DDPG-24k 一行 |
| **seed std** | 5 条解析线与 DDPG 的 `±` 为 **4 个 seed 的均值之间的样本标准差（ddof=1）**；DDPG 的 4 个“seed”指 4 个训练 ckpt 各自 480 步的 eval 均值。`eval_quick.csv` 里的 `sum_c_std` 是 480 个 step 的 step std，本表不把它当 seed std（另列） |
| Even / Random | `bench.csv` 只记录 480 step 的 step std（Even 1.356×10⁴、Random 2.926×10⁷），**没有 seed std**（文件未存 per-seed）；主表中标注为 step std，不冒充 seed std |
| `n_steps` | 解析线 / Even / Random：480；DDPG-24k 聚合：1920（4 ckpt × 480） |
| 训练方式 | 4 个 seed 并行（各自 `OMP_NUM_THREADS=4`），每个约 5.3 min；无源码改动 |

### 0.3 本批文件

| 路径 | 内容 |
|---|---|
| `results/zhao_bench_los_repair/{bench.csv}` + `results/bench_los_repair.log` | 第一步 bench，含 `--repair-cmin`：Zhao-Ref / Zhao-Ref+ / Even / Random |
| `results/zhao_bench_los_norep/{bench.csv}` + `results/bench_los_norep.log` | 第一步 bench，无 repair 对照 |
| `results/zhao_ddpg_los_s{0..3}/train_curve.csv` | 每个 episode 一行：step, ep_ret, sum_c, c_min_ok（800 行） |
| `results/zhao_ddpg_los_s{0..3}/eval_quick.csv` | 快评 DDPG vs Even（每个 ckpt 480 步/策略） |
| `results/zhao_ddpg_los_s{0..3}/train_run.log` | 训练日志（每 1000 步一行 + 快评表 + 耗时） |
| `checkpoints/zhao_ddpg_los_s{0..3}/agent.pt` | 4 个新 DDPG 权重（每个 32,311 B；2026-12-18 23:21 保存） |
| `results/zhao_los_A/sweep_p0{,_per_seed,_summary}.csv` / `sweep_pmax{,_per_seed,_summary}.csv` | **los-sweep-a** 的 p0 / Pmax 扫描（4×4，480 步/策略/点）；主表 5 条解析线取 p0 扫描的 `param_value=0.005` 行（23:23:59 落盘）；pmax=1.0 行（23:29:02 落盘）用于对账 |
| `results/zhao_los_B/sweep_bandwidth{,_per_seed,_summary}.csv` | **los-sweep-b** 的 B 扫描；`param_value=10.0` 行是默认点，用于对账（与 A/self 逐位相同） |
| `results/zhao_los_default_self/{bench_default*.csv}` | 本代理在默认点对 5 条解析线的独立 4×4 复算（同 `zhao_sweep_zhao` 函数/协议；52.5 s） |
| `results/los10_diag/{summary.json,ddpg_action_stats.csv,rsmaplus_pc_choices.csv,pccap_rsmaplus.json}` | 动作分布诊断：DDPG 的 `p_c_frac/ρ`、RSMA+ 的 pc 选择、pc≤0.88 反事实 |
| `results/los10_summary/{main_table.csv,comparison_vs_ddpg.csv,ddpg_per_seed.csv,summary.json,summary.md}` | 本批自动汇总（`tools/los10_summarize.py` 生成） |
| `tools/zhao_los_default_eval.py` / `los10_diag.py` / `los10_pccap_diag.py` / `los10_summarize.py` | 本批新增的只读复算/诊断/汇总脚本（不改 `src/` 与 `scripts/`） |

---

## 1. 第一步：bench（4 策略，repair vs 无 repair）

```powershell
cd E:\Graduation_project\mid-term\code
$env:PYTHONIOENCODING='utf-8'
& 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe' scripts/zhao_bench.py `
    --config configs/v2x_los.yaml --K 8 --seeds 4 --episodes 4 --repair-cmin --tag zhao_bench_los_repair
& 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe' scripts/zhao_bench.py `
    --config configs/v2x_los.yaml --K 8 --seeds 4 --episodes 4 --tag zhao_bench_los_norep
```

`results/zhao_bench_los_repair/bench.csv`（4 seed × 4 episode = **480 step/策略**；`step std` 为 480 步内的 std）：

| 策略 | Σc (bps) | step std | c_min_ok | reward | power |
|---|---:|---:|---:|---:|---:|
| Zhao-Ref（Algorithm 1） | 6.4431406e7 | 9.904e3 | 1.000 | −0.134132 | 1.000 |
| Zhao-Ref+（= RSMA(0.2)） | 2.1759124e8 | 3.624e4 | 1.000 | +1.924123 | 1.000 |
| Even | 7.4413332e7 | 1.356e4 | 1.000 | +0.000011 | 1.000 |
| Random | 1.3675940e8 | 2.926e7 | 1.000 | +0.837856 | 1.000 |

**repair 对照（关键）**

- `zhao_bench_los_repair/bench.csv` 与 `zhao_bench_los_norep/bench.csv` **字节完全相同**，SHA256 均为
  `a42671839b56cf8ed1ad30137411efa86c972995cdb41f6cf1e1a4adc18a0fbd`；
  `sum_c_mean / c_min_ok_rate / reward_mean` 的 `max_abs_diff = 0.0`。
- 两组所有 4 策略的 **`c_min_ok = 1.000`、`power_mean = 1.000`**。即 V2X highway-LOS 默认点（d≤300 m、86.2 dB@100 m、3 dB 阴影）下，c_min=2×10⁵ bps 对所有这些线都不 binding，**repair 没有可见作用**。后续只用 `--repair-cmin` 的 tag 作为主数字（DDPG 训练也带 repair，评测口径一致）。

**读数**

- **Even 在 LOS 下是弱基线**：固定 `p_c_frac=0.31`、`ρ=0.9`、a 均匀是旧 UMa-NLOS 批次的 Even 口径（不是针对 LOS 调过的）；高 SNR 的 LOS 下最优 `p_c` 上移到 ≈0.95–1.0，**Random 都能比 Even 高 +83.8%**（1.368e8 vs 7.441e7）。`reward` 以 Even 为 0 点，所以 Random 的 reward 已是 +0.838。
- **Zhao-Ref（Algorithm 1）低于 Even**（6.443e7，0.866×Even，reward −0.134）：固定 `p_c=0.2` 下贪心 ρ 在 LOS 的强用户上不划算。
- **Zhao-Ref+（固定 `p_c=0.2`）2.176e8 = 2.924×Even**，但只有 RSMA+ 3.709e8 的 58.7%——固定 `p_c=0.2` 在 LOS 下远非最优；DDPG 超过它并不等于追上了自适应 RSMA+（见 §4）。

---

## 2. 第二步：DDPG-24k 重训（4 seed）

```powershell
# seed s = 0,1,2,3；本批 4 个 seed 并行（各自 OMP_NUM_THREADS=4），每个 ~5.3 min
$env:PYTHONIOENCODING='utf-8'; $env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
& 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe' scripts/zhao_train.py `
    --config configs/v2x_los.yaml --K 8 --speed 50 --seed $s --steps 24000 --repair-cmin --tag "zhao_ddpg_los_s$s"
```

实际耗时（`train_run.log` 的 `done:` 行）：4 个 seed 均 **800 episode / 46402 updates / 313.7–316.6 s（约 5.3 min，13.1–13.2 ms/step）**。训练 `--repair-cmin` 开；每个 seed 存 `checkpoints/zhao_ddpg_los_s{s}/agent.pt`（32,311 B）。

### 2.1 逐 seed 快评（`results/zhao_ddpg_los_s*/eval_quick.csv`，每 ckpt 480 步）

| 训练 seed | 训练耗时 s | Σc (bps) | 480-step std | c_min_ok | reward | power | DDPG/Even | 训练末 100 ep 的 ep_ret 均值 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 316.6 | 2.366637e8 | 2.996e7 | 1.000 | +2.18044 | 1.000 | 3.180× | +2.0544 |
| 1 | 313.7 | 2.579367e8 | 2.090e7 | 1.000 | +2.46631 | 1.000 | 3.466× | +2.3556 |
| 2 | 316.4 | 2.517102e8 | 1.615e7 | 1.000 | +2.38263 | 1.000 | 3.383× | +2.4896 |
| 3 | 315.7 | 2.576111e8 | 3.143e7 | 1.000 | +2.46193 | 1.000 | 3.462× | +2.4440 |
| **4 seed 聚合** | — | **2.509804e8 ± 9.964e6** | — | **1.0000 ± 0** | **+2.37283 ± 0.13390** | 1.000 | **3.3728× ± 0.1339** | — |

- 聚合口径：先取每个 ckpt 的 480 步 eval 均值（4 个数），再对这 4 个数取均值 ± 样本 std（ddof=1）。Σc 的 **CV=3.97%**，reward CV=5.64%；范围 2.3666e8–2.5794e8。
- **全部 4 个 ckpt 的 480/480 步 c_min_ok=1.000、power=1.000**。每个 ckpt 的 `eval_quick.csv` 中 Even 都是 **74,413,332.0407 bps**（c_min_ok=1.000，reward=1.15e−5），与 bench Even **max_abs_diff=0.0**，说明两套 eval 循环完全同口径。
- 训练末 100 episode（带 0.08 探索噪声）的均值 Σc 分别为 2.273e8 / 2.497e8 / 2.597e8 / 2.563e8、c_min_ok 均 1.000，与确定性快评的 2.367e8 / 2.579e8 / 2.517e8 / 2.576e8 同量级，**没有后期崩溃**；seed 0 在训练尾和快评里都偏弱。
- 训练中 Q loss 随步数升到约 110–180、π loss 约 −45～−60（日志每 1k 步可查）；没有发散迹象，γ=0.99、reward 量级（0–4）下属本轮 24k 训练的常见轨迹。

### 2.2 聚合结果一句话

> **DDPG-24k（4 seed）：Σc = 2.5098e8 ± 9.964e6 bps；c_min_ok = 1.0000；reward = +2.3728 ± 0.1339；power = 1.0000。**

---

## 3. 第三步：K=8 主表（V2X highway-LOS 默认点）

**默认点**：`configs/v2x_los.yaml`，K=8，v=50 km/h，p0=0.005 W，Pmax=1 W，B=10 MHz，noise×1；4 seed × 4 episode = 480 step/线；DDPG 为 4 ckpt × 480 = 1920 步。按 Σc 降序：

| 排名 | 策略 | Σc (bps) | c_min_ok | reward | Σc/Even | 来源 |
|---:|---|---:|---:|---:|---:|---|
| 1 | **PSCom-RSMA+** | **3.708576e8 ± 4.823e6** | 1.0000 | +3.98380 ± 0.06521 | 4.984× | [A] |
| 2 | PSCom-NOMA | 3.617189e8 ± 8.405e6 | 1.0000 | +3.86095 ± 0.11256 | 4.861× | [A] |
| 3 | **DDPG-24k** | **2.509804e8 ± 9.964e6** | **1.0000** | **+2.37283 ± 0.13390** | **3.373×** | [D] |
| 4 | PSCom-RSMA(0.2)（= Zhao-Ref+） | 2.175912e8 ± 1.620e4 | 1.0000 | +1.92412 ± 5.4e−5 | 2.924× | [A] |
| 5 | PSCom-SDMA | 1.826178e8 ± 7.293e3 | 1.0000 | +1.45413 ± 1.2e−4 | 2.454× | [A] |
| 6 | Random | 1.367594e8（step std 2.926e7） | 1.0000 | +0.83786 | 1.838× | [B] |
| 7 | Even | 7.441333e7（step std 1.356e4） | 1.0000 | +0.00001 | 1.000× | [B] |
| 8 | Non-semantic-RSMA | 7.087232e7 ± 6.543e3 | 1.0000 | −0.04757 ± 1.4e−5 | 0.952× | [A] |

- **[A]** `results/zhao_los_A/sweep_p0_summary.csv` 的 `param_value=0.005` 行（los-sweep-a 跑的 4×4 p0 扫描，480 步/线；`±` 为 4 个 seed 均值的 seed std；`reward ±` 同理）。
- **[D]** 本批 4 个 `results/zhao_ddpg_los_s{0..3}/eval_quick.csv` 的 DDPG 行聚合（4 ckpt；`±` 为 4 个 ckpt 均值的 seed std）。
- **[B]** `results/zhao_bench_los_repair/bench.csv`（480 步；只有 480-step std，无 seed std）。
- **附加参照（不进 8 行主表）**：Zhao-Ref（Algorithm 1，固定 p_c=0.2）= **6.4431406e7**，c_min_ok=1.000，reward=**−0.13413**，0.866×Even（`[B]`）——它在 Even 之下，排第 9。
- 全部 8 条线 `c_min_ok=1.0000`、`power=1.0000`；因此 reward 就是 `Σc/Σc_Even−1`，与 Σc/Even 列完全同序。

### 3.1 三重对账（均为 4 seed × 4 ep = 480 步/线，同函数同协议）

| 对账 | 结果 |
|---|---|
| `zhao_los_A/sweep_p0_summary.csv` 的 0.005 行 vs 我的 `zhao_los_default_self/bench_default_summary.csv` | **5 条线 max_abs_diff = 0.0**（逐位相同） |
| `zhao_los_A/sweep_pmax_summary.csv` 的 1.0 行 vs 我的 `zhao_los_default_self/bench_default_summary.csv` | **5 条线 max_abs_diff = 0.0**（逐位相同） |
| `zhao_los_B/sweep_bandwidth.csv` 的 `param_value=10.0` 行（B=10 默认点）vs 我的 `bench_default_self` | **5 条线 max_abs_diff = 0.0** |
| `results/zhao_bench_los_repair/bench.csv` 的 Even vs 4 个 `eval_quick.csv` 的 Even | max_abs_diff = **0.0**（74,413,332.0407） |
| bench 的 Zhao-Ref+ vs 我的 default_self 的 PSCom-RSMA(0.2) | absdiff = **0.0**（217,591,241.5179） |
| bench repair vs norep | 字节级相同，SHA256 相同（见 §1） |

> 说明：A、B、self 三者不是三组独立抽样（同 `seeds=[2000..2003]`、同 episode 数、同 `zhao_sweep_zhao` 函数，结果确定性可复现），而是**同一默认点的多次独立执行**对账。正式主表取 **A 的 `sweep_p0_summary.csv` p0=0.005 行**；self 与 B 是其同值副本/对账。A 的 p0 扫描于 23:23:59 落盘、pmax 扫描于 23:29:02 落盘（pmax=1.0 行与 self 同样逐位一致）；B 的 bandwidth 与 noise 文件已于 23:22:46 / 23:26:13 落盘。默认点 Pmax=1 W 在 p0 扫描里已固定，A 的 pmax=1.0 行、B 的 B=10 行、self 三处均为 Pmax=1 W。

---

## 4. 分析：DDPG 与解析线差多少、比 Even 高多少

### 4.1 DDPG-24k 相对各线的差距

| 参照线 | 参照 Σc (bps) | DDPG − 参照 (bps) | DDPG/参照 | 相对差 |
|---|---:|---:|---:|---:|
| PSCom-RSMA+ | 3.708576e8 | **−1.198772e8** | 0.6768× | **−32.32%** |
| PSCom-NOMA | 3.617189e8 | −1.107385e8 | 0.6939× | −30.61% |
| PSCom-RSMA(0.2) | 2.175912e8 | +3.338917e7 | 1.1534× | +15.34% |
| PSCom-SDMA | 1.826178e8 | +6.836263e7 | 1.3743× | +37.43% |
| Random | 1.367594e8 | +1.142210e8 | 1.8352× | +83.52% |
| Even | 7.441333e7 | +1.765671e8 | 3.3728× | **+237.28%** |
| Non-semantic-RSMA | 7.087232e7 | +1.801081e8 | 3.5413× | +254.13% |
| Zhao-Ref（附加） | 6.443141e7 | +1.865490e8 | 3.8953× | +289.53% |

**读数（对应“与解析线差多少 / 比 Even 高多少”）**

1. **比 Even 高 +237.28%（3.373×）**：2.5098e8 vs 7.4413e7，绝对 +1.7657e8 bps；reward +2.3728 vs 0。逐 ckpt 的 DDPG/Even = 3.180× / 3.466× / 3.383× / 3.462×（与 reward +2.180/+2.466/+2.383/+2.462 一一对应）。
2. **但“比 Even 高 237%”必须打折扣看**：Even 是固定 `p_c=0.31, ρ=0.9` 的弱参考线，Random 已经比 Even 高 +83.8%；真正有信息量的对照是 **DDPG 比 Random 高 +83.5%**、**比固定 p_c=0.2 的 RSMA(0.2)/Zhao-Ref+ 高 +15.3%**、**比 SDMA 高 +37.4%**。
3. **DDPG 超过了所有固定 p_c / 启发式线，但明显低于两条自适应最强解析线**：
   - 比 **PSCom-RSMA+ 低 32.32%**（绝对 −1.1988e8，reward −1.6110）；
   - 比 **PSCom-NOMA 低 30.61%**（绝对 −1.1074e8，reward −1.4881）。
   - 8 条线中的排名：**RSMA+ > NOMA > DDPG-24k > RSMA(0.2) > SDMA > Random > Even > NonSem**（DDPG 第 3）；若加上 Zhao-Ref，则 DDPG 也是第 3、Zhao-Ref 第 9。
4. **reward 差值 ≡ Σc/Even 比值差**：RSMA+ +3.9838 vs DDPG +2.3728（差 −1.6110）；NOMA +3.8610（−1.4881）；RSMA(0.2) +1.9241（+0.4487）；SDMA +1.4541（+0.9187）；Random +0.8379（+1.5350）；Even 0（+2.3728）。因为所有线 c_min_ok=1.0、power=1.0，没有罚项，reward 排序与 Σc 排序完全等价。
5. **跨场景（与 UMa-NLOS 批次）的一句话对照**：旧 UMa-NLOS 默认点 DDPG-MR 5.920e7，是当时表内最强解析线 Ref+（8.522e7）的 **69.5%**；本批 LOS 下 DDPG 是 RSMA+ 的 **67.7%**、NOMA 的 69.4%——**相对最强解析线的比例几乎没变（约 2/3）**。变化的是 LOS 下 Ref+（固定 pc=0.2）自己被 `pc≈0.95–1.0` 的 RSMA+/NOMA 甩开，所以 DDPG 对 Ref+ 从 69.5% 变成 115.3%——**这是参照线变弱，而不是 DDPG 追上了 RSMA+**。绝对数字因信道完全不同不可直接比。

### 4.2 差距从哪来：DDPG 的 `p_c` 动作上界诊断

**动作空间事实**：DDPG actor 输出 `tanh × out_scale(2.0)`，动作被截在 ±2.0；`p_c_frac = sigmoid(a[0])` ⇒ **DDPG 可表示的最大 `p_c_frac = sigmoid(2.0) = 0.880797`**。而 RSMA+/NOMA 在 LOS 下要的是 `p_c≈1`。

**诊断 1：DDPG 实际动作确实顶在上界**（`results/los10_diag/ddpg_action_stats.csv`；4 ckpt × 480 步 = 1920 步，确定性 rollout，复现 `eval_quick` 的 Σc 到逐位）：

| ckpt seed | Σc (bps) | `p_c_frac` 均值 | `p_c_frac` 最小–最大 | a[0] 最大 | `a0≥1.9` 步占比 | `ρ` 均值 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2.366637e8 | 0.8799 | 0.6420–0.8808 | 2.0000 | 98.75% | 0.488 |
| 1 | 2.579367e8 | 0.8791 | 0.7812–0.8808 | 2.0000 | 96.25% | 0.426 |
| 2 | 2.517102e8 | 0.8790 | 0.6503–0.8808 | 2.0000 | 97.08% | 0.444 |
| 3 | 2.576111e8 | 0.8373 | 0.1445–0.8808 | 2.0000 | 87.08% | 0.418 |
| 合计 | — | **0.8688** | 0.1445–**0.8808** | **2.0000** | **94.79%** | 0.4439 |

→ **96.875% 的步 `p_c_frac≥0.85`，94.79% 的步 a[0]≥1.9，最大值精确停在 0.8808**：DDPG 学到的策略几乎全程把公共功率占比顶在动作空间上界，它“想”要更高的 `p_c` 但表达不出来。

**诊断 2：RSMA+ 的 pc 选择**（同一 480 步，`results/los10_diag/rsmaplus_pc_choices.csv`）：

- **pc=1.0：412/480 步（85.8%）**；**pc=0.95：68/480 步（14.2%）**；0/0.05–0.90 一次都没选；每个点 13 个候选全可行（`fallback=0`，`feasible_pc_mean=13.0`）。
- 即：LOS 下 RSMA+ 的最优公共功率占比在 **0.95–1.0**，正好是 DDPG actor 的 `out_scale=2.0` 表达不到的区域。

**诊断 3：把 RSMA+ 的 pc 网格也限制到 DDPG 可表示的范围（`≤0.88`）**（`results/los10_diag/pccap_rsmaplus.json`，同 480 步）：

| 线 | Σc (bps) | c_min_ok | reward | pc 选择 |
|---|---:|---:|---:|---|
| 完整 RSMA+（13 点网格） | 3.708576e8 | 1.000 | +3.9838 | pc=1.0 ×412，0.95 ×68 |
| **RSMA+（pc≤0.88：{0,0.05,…,0.85,0.88}）** | **3.542052e8** | 1.000 | +3.7600 | **pc=0.88 ×480** |
| DDPG-24k（4 ckpt 聚合） | 2.509804e8 | 1.000 | +2.3728 | p_c 均值 0.8688，上限 0.8808 |
| NOMA（=pc 1.0） | 3.617189e8 | 1.000 | +3.8610 | — |

**分解**：

- 完整 RSMA+ → pc≤0.88 RSMA+：**−1.6652e7（−4.49%）**；
- pc≤0.88 RSMA+ → DDPG：**−1.03225e8（相对 capped RSMA+ −29.14%）**；
- 相对完整 RSMA+ 的总差距 **−1.19877e8（−32.32%）** 中，**p_c 上界至多解释 1.665e7 ≈ 13.9%**，其余 **1.032e8 ≈ 86.1%** 是 DDPG 相对“同 pc 上界的 RSMA+ 求解器”的优化差距（ρ/a 的联合分配、逐拍自适应、以及 DDPG 的动作参数化）。
- 换言之：**动作上界是“binding 但次要”的原因**——DDPG 确实被 `out_scale=2.0` 卡住了 `p_c`，但即使给它 `pc≤0.88` 的 RSMA+，仍有 3.542e8，比 DDPG 高 **41.1%**；DDPG 还有约 1.03e8 的优化差距。把 `out_scale` 调到 3.0（让 `p_c` 能到 0.95–0.99）是下一轮最直接的改动，但**不能指望它单独补上 32% 的差距**。
- 局限：pc≤0.88 的 RSMA+ 仍用 `solve_coord`（7 点 ρ 坐标搜索 + 闭式 a），不是“DDPG 若放开上界后能达到的严格上界”；它只是把“pc 上界”这一项单独固定后的参照。ρ/a 的 DDPG 能力上限未单独测量。

### 4.3 小结（可直接引用的判断）

1. **DDPG-24k 在 V2X highway-LOS 默认点：Σc=2.510e8 ± 9.96e6 bps，c_min_ok=1.000，reward=+2.373 ± 0.134（4 seed）。**
2. **比 Even 高 +237.3%（3.373×）**；但 Even 是弱基线（Random 已 +83.8% 于它），更稳妥的表述是 **DDPG 比 Random 高 +83.5%、比固定 pc=0.2 的 RSMA(0.2) 高 +15.3%、比 SDMA 高 +37.4%**。
3. **DDPG 仍低于强解析线**：RSMA+ 的 67.7%（−32.3%）、NOMA 的 69.4%（−30.6%）。在 8 条线中排 **第 3**：RSMA+ > NOMA > DDPG > RSMA(0.2) > SDMA > Random > Even > NonSem。
4. **原因**：DDPG 的 `p_c` 上限 0.8808 与 LOS 最优 pc≈0.95–1.0 不匹配（96.9% 的步 p_c≥0.85、94.8% 的步 a[0]≥1.9、a[0] 最大精确 2.0）；但 capped-RSMA+ 反事实显示该上界只解释约 14% 的差距，**86% 左右是 DDPG 的 ρ/a/动态优化差距**。
5. **c_min 在 LOS 默认点不 binding**：bench 开/关 repair 字节相同，全部 8 条线 c_min_ok=1.0000、power=1.0000，reward 与 Σc/Even−1 严格同序；这与此前 UMa-NLOS 下 repair 影响 c_min_ok（DDPG-24k 无 repair 0.880；+repair 重训 0.994，见勘误总表）的机制不同。

---

## 5. 复现与数据来源

### 5.1 复现命令（`code/` 下，`$py='E:\Graduation_project\mid-term\envs\rsma_sem\python.exe'`，`$env:PYTHONIOENCODING='utf-8'`）

```powershell
# 1) bench（repair / norep；各 ~20 s）
& $py scripts/zhao_bench.py --config configs/v2x_los.yaml --K 8 --seeds 4 --episodes 4 --repair-cmin --tag zhao_bench_los_repair
& $py scripts/zhao_bench.py --config configs/v2x_los.yaml --K 8 --seeds 4 --episodes 4 --tag zhao_bench_los_norep

# 2) DDPG-24k 4 seed（本批 4 个并行、各自 OMP_NUM_THREADS=4，每个 ~5.3 min；串行约 21 min）
foreach ($s in 0..3) {
  $env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
  & $py scripts/zhao_train.py --config configs/v2x_los.yaml --K 8 --speed 50 `
      --seed $s --steps 24000 --repair-cmin --tag "zhao_ddpg_los_s$s"
}

# 3) 默认点 5 条解析线独立复算 / 动作诊断 / pc-cap 反事实 / 汇总
& $py tools/zhao_los_default_eval.py
& $py tools/los10_diag.py
& $py tools/los10_pccap_diag.py
& $py tools/los10_summarize.py

# 4) 同协议的其他代理扫描（对账来源，非本代理执行）
& $py scripts/zhao_sweep_zhao.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 `
      --scans p0,pmax --tag zhao_los_A --no-ddpg --no-anchor-check
& $py -u scripts/zhao_sweep_zhao.py --config configs/v2x_los.yaml --seeds 4 --episodes 4 `
      --scans bandwidth,noise --tag zhao_los_B --no-ddpg --no-anchor-check
```

### 5.2 关键文件与 SHA256（`results/` 下）

| 文件 | 大小/内容 | SHA256 |
|---|---|---:|
| `zhao_bench_los_repair/bench.csv` | 4 行 bench（含 repair）；= norep | `a42671839b56cf8ed1ad30137411efa86c972995cdb41f6cf1e1a4adc18a0fbd` |
| `zhao_bench_los_norep/bench.csv` | 4 行 bench（无 repair）；与上同一 hash | `a42671839b56cf8ed1ad30137411efa86c972995cdb41f6cf1e1a4adc18a0fbd` |
| `zhao_los_A/sweep_p0_summary.csv` | p0 6 点 × 5 线 summary（取 0.005 行） | `3edc918e7ef42cf17f807fa40b9ab6e4ac723cbfea9bf9c5b539ba214864b6d2` |
| `zhao_los_default_self/bench_default_summary.csv` | 默认点 5 线独立 4×4 复算（与 A 逐位相同） | `1118c5defd9619dd806f5ee5b70cb01dd7c8c2b43bfb4b41ea24c4668eae8f58` |
| `zhao_ddpg_los_s0/eval_quick.csv` | seed 0 DDPG/Even，480 步/策略 | `ebc431d9e0b5a585c25508fca2ad778ab74b99e5488fa7975591aaf1fb32727e` |
| `zhao_ddpg_los_s1/eval_quick.csv` | seed 1 | `02b59996c453b309af74ad86c0b5ad29f7c38600369ae4de4119348ad61f9fea` |
| `zhao_ddpg_los_s2/eval_quick.csv` | seed 2 | `08541848c93a4c9440ca9812a2a4a70681ae946b34ceca2929cca618f368f694` |
| `zhao_ddpg_los_s3/eval_quick.csv` | seed 3 | `5dc746dd9c4a3f0bba9b66b306bc54fccc76f089b25474cd0835f58f8c075ce1` |

其它：`results/zhao_ddpg_los_s{0..3}/train_curve.csv`（800 ep/seed）、`train_run.log`（每 1k 步 + 快评打印）、`checkpoints/zhao_ddpg_los_s{0..3}/agent.pt`（每个 32,311 B）、`results/bench_los_{repair,norep}.log`；`results/los10_diag/`（`summary.json`、`ddpg_action_stats.csv`、`rsmaplus_pc_choices.csv`、`pccap_rsmaplus.json`、`pccap_rsmaplus.csv`）；`results/los10_summary/`（`main_table.csv`、`comparison_vs_ddpg.csv`、`ddpg_per_seed.csv`、`summary.json`、`summary.md`）；`results/zhao_los_B/sweep_bandwidth*.csv` 与 `sweep_noise*.csv`（los-sweep-b 产物，`B=10` 行对账）。

### 5.3 局限 / 口径提醒

- **Even 是弱基线**：`p_c=0.31, ρ=0.9, a 均匀` 是旧 UMa-NLOS 批次的固定 Even 口径（不是针对 LOS 调过的）；LOS 下 Random 已 +83.8%、RSMA(0.2) 已 2.924×Even。引用“DDPG 比 Even 高 237%”时建议同时给“比 Random +83.5% / 比 RSMA(0.2) +15.3% / 比 RSMA+ −32.3%”。
- **DDPG 只训练了 v2x_los 的 K=8、v=50、24k steps、seed 0–3 的 4 个 ckpt**；4 个 ckpt 共用同 4 个 eval seed（2000–2003，与训练 env seed 0–3 不同），聚合统计把 4 个 ckpt 的 480 步均值当作 4 个观测；没有逐 step 置信区间。seed 方差 CV：Σc 3.97%、reward 5.64%。
- **DDPG 训练/评测都开 `--repair-cmin`**；评测 c_min_ok=1.0000，repair 是否在训练中触发未单独计数。由于 bench 开/关 repair 字节相同、所有线 c_min_ok=1.0000，默认点 c_min 约束松弛；这不代表其它场景/更小 c_min 下也如此。
- **解析线不是全局最优**：全部 MRT 等私有功率、不做 W 波束优化；RSMA+ 只是 13 点 pc 网格 + 7 点 ρ 坐标搜索 + 闭式 a；NOMA 的 ρ/a 编码仍有已知实现损失（见第七/八批）。所以“DDPG 低于 RSMA+/NOMA”是对“本实现的强解析线”的差，不是对全局最优的差。
- **未做**：DDPG 的 out_scale=3.0 重训（本批只诊断）；DDPG vs 解析线的同 seed 配对显著性检验（4 个 ckpt 的 eval 均值为观测，本表只给点估计与 seed std）；跨场景 zero-shot。
- **未 commit**；本批（los-ddpg）只新增 `tools/`、`docs/`、`results/`、`checkpoints/` 下的未跟踪产物，未改任何源码/配置。
- **工作区注记**：`git status` 中 `code/scripts/zhao_sweep_rsmaplus.py` 有另一代理为 LOS 补算/合并 RSMA+ 做的未提交改动（新增 `--no-anchor-check` 等），非本批（los-ddpg）所改；本批主表的 5 条解析线来自 `zhao_sweep_zhao.py` 跑出的 `zhao_los_A/sweep_p0*.csv`，不依赖该文件。
