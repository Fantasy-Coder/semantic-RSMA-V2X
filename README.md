# 面向 RSMA-V2X 网络的语义通信策略研究（Zhao 2025 照抄版）

> **2026-12-18 起主线切换**：此前的"共享语义基座 + 私有增量"模型（v1/v2）经过审计发现多处口径错误，
> 已停止使用，只保留在 git 历史与 `docs/口径-v2.md`、`docs/结果-v2-第一批.md` 中作为过程记录。
> 当前论文与代码以 **Zhao 2025 (TCOM) 的 PSCom-RSMA 主干**为准（见 `docs/论文-第2章-Zhao口径.md`）。

## 当前模型（照抄 Zhao 2025）

概率图语义压缩 + 1-layer RSMA：
- 语义压缩比 `ρ_k`、语义速率 `c_k=(a_k+r_k^p)/ρ_k`；
- 计算负载 `f(ρ)` 三段线性、计算功率 `p_k^c=f(ρ_k)p_0`、总功率约束；
- 优化问题 max Σc_k s.t. 式 (12a–e)（`docs/论文-第2章-Zhao口径.md`）；
- 信道换成 V2X：3GPP UMa-NLOS、4 天线 MRT、10 MHz、K 辆车。

## 关键结果（K=8，4 seed × 4 episode，repair 开；2026-12-19 审计修复后）

| 策略 | Σc_k (bps) | c_min 满足率 |
|---|---:|---:|
| Zhao-Ref+（ρ 坐标搜索 + 闭式 a） | **8.522e7** | 1.000 |
| **DDPG-24k+repair（MR，重训）** | **5.920e7 ± 1.91e6** | **0.994** |
| Random | 4.220e7 | 0.994 |
| Even | 2.694e7 | 1.000 |
| Zhao-Ref（照抄 Algorithm 1，固定 MRT） | 2.601e7 | 0.985 |

- **无 repair 主表**：Ref+ 8.522e7/0.912、DDPG-24k 5.669e7/0.880、DDPG-12k 5.245e7/0.832、Random 4.221e7/0.756、Even 2.694e7/0.658、Zhao-Ref 2.601e7/0.571。
- **DDPG-24k 为 Ref+ 的 66.5%；+repair 重训后 69.5%**；比 Even 高 2.1–2.2×、比 Random 高 34–40%。
  同 M24 ckpt 只开评测 repair：c_min_ok 0.880→0.9865、Σc 5.669→5.672e7（基本不变）。
- **审计修复**：`zhao_bench.py` 的 Ref+/Zhao-Ref 动作编码此前未按仿射 sigmoid 反解（p_c 0.2→0.136，ρ 0.25→0.4375），
  旧 Ref+/Even 数字全部作废；修复并重跑后的总表见 `docs/结果-Zhao-勘误与修正后总表.md`。
- **W 波束优化**（数值、完整 h）：480 步 97.06→373.44 Mbps（3.85×）；16 样本 105.55→422.76（4.005×）；尚未接入 DRL 动作空间。
- **K/车速扫描**（高精度 8seed×8ep）：K 曲线非单调、差异在噪声内（ANOVA p=0.112）；车速无显著影响（p=0.786）。
- **CoSC 式掩码 / SNR 自适应**：No-Go（Q_ok 全 0；B2 mean Q +0.206 但 sum_c −29%、c_min_ok 0.060）。
- **β 功率分配动作扩展**：负结果（DDPG 5.340e7 < 等功率 5.920e7）。

详见 `docs/结果-Zhao-勘误与修正后总表.md`、`docs/结果-Zhao-第六批-Kv扫描-高精度.md` 等。
## 目录

```
docs/
├── 论文-第2章-Zhao口径.md      # 系统模型（公式照 Zhao 原编号）
├── 论文-第3-6章-Zhao口径.md    # 方法 / 实验设置 / 结果 / 结论
├── zhao-照抄方案.md            # 逐条公式↔代码映射 + 参数表（本文设定）
├── 结果-Zhao-第一批.md         # MRT 等增益口径主表
├── 结果-Zhao-第二批-1M.md      # 1/M 干扰修正 + K 扫描 + DDPG 12k
├── 结果-Zhao-第三批-W优化与24k.md  # 24k DDPG / W 优化 / 掩码 No-Go
├── 掩码-方案.md                # CoSC 式掩码 + SNR 自适应设计稿
├── 口径-v2.md / 结果-v2-第一批.md  # 旧模型修正记录（已作废，仅留痕）
└── 交接-重启后.md              # 历史交接（其 §2 已解除）

code/src/
├── zhao.py        # 照抄 Zhao：速率/语义速率/f(ρ)/约束/算法1/定理1/坐标参照解
├── zhao_env.py    # MDP（动作 2K+1，观测 3K+3）
├── zhao_beam.py   # W 波束数值优化（补全 Zhao §III-B）
├── zhao_mask_env.py # CoSC 式掩码扩展环境（负结果）
├── drl.py / channel.py / baselines.py ...  # DDPG 网络、V2X 信道
code/scripts/
├── zhao_bench.py  # Ref / Ref+ / Even / Random 基准
├── zhao_train.py  # DDPG 训练 + 快评
├── zhao_beam_bench.py / zhao_mask_bench.py
code/configs/default.yaml
code/results/zhao_*/   # 所有结果 CSV
```

## 复现（在 code/ 下，解释器用 `envs\rsma_sem\python.exe`）

```powershell
$env:PYTHONIOENCODING='utf-8'; $env:PYTHONDONTWRITEBYTECODE='1'
& ..\envs\rsma_sem\python.exe scripts\zhao_bench.py --K 8 --seeds 4 --episodes 4 --tag zhao_bench_K8_M
& ..\envs\rsma_sem\python.exe scripts\zhao_train.py --K 8 --speed 50 --seed 0 --steps 24000 --tag zhao_ddpg_M24_s0
& ..\envs\rsma_sem\python.exe scripts\zhao_beam_bench.py
& ..\envs\rsma_sem\python.exe scripts\zhao_mask_bench.py
```

## 环境

本机只有 CPU，PyTorch 装 CPU 版；Anaconda 环境在 `envs/` 内，已被 git 忽略。

```bash
conda create -n rsma_sem python=3.10 -y
conda activate rsma_sem
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy scipy matplotlib pandas pyyaml python-docx
```
