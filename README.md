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

## 关键结果（K=8，4 seed × 4 episode，1/M 口径）

| 策略 | Σc_k (bps) | c_min 满足率 |
|---|---|---|
| Zhao-Ref+（ρ 坐标搜索 + 闭式 a） | 5.702e7 | 0.815 |
| **DDPG（24k 步，4 seed 均值）** | **5.669e7 ± 2.40e6** | **0.880** |
| Random | 4.221e7 | 0.756 |
| Zhao-Ref（照抄 Algorithm 1，固定 MRT） | 2.631e7 | 0.615 |
| Even | 2.516e7 | 0.629 |

- 完整 Zhao 求解器的 **W 波束优化**（数值实现）在 16 样本上把 Σc_k 从 105.55 提到 422.76 Mbps（+310%），
  但解极不对称（公共功率 7.8%、弱用户压到 c_min 边界）；尚未接入 DRL 动作空间。
- **CoSC 式掩码 / SNR 自适应**：`Q_ok_user` 0.249→0.526、mean Q 0.482→0.688，但 sum_c −29%、c_min_ok 0.629→0.060
  → 按 Go/No-Go 判据 **No-Go**，只作负结果/权衡讨论。

详见 `docs/结果-Zhao-第一批.md`、`docs/结果-Zhao-第二批-1M.md`、`docs/结果-Zhao-第三批-W优化与24k.md`。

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
