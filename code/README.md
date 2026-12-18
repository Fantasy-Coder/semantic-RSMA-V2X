# 面向 RSMA-V2X 网络的语义通信策略研究 —— 仿真代码

本目录是本科毕业设计（王江涛，山西大学计算机与信息技术学院，2026 届）的全部仿真代码。
代码不是从某一篇论文整体照搬，而是按模块从多个公开实现中抽取、改写并加中文注释组装而成；
每个模块对应的原始出处见 `../docs/论文借鉴清单.md`，场景参数的文献依据见
`configs/default.yaml` 里的逐项注释。

---

## 1. 运行环境

| 项目 | 版本 / 说明 |
|---|---|
| Python | 3.10.22 |
| PyTorch | 2.14.1+cpu（**只用 CPU**，不装 CUDA） |
| NumPy | 2.2.6 |
| 依赖 | `pyyaml`、`pandas`、`matplotlib`、（生成 docx 额外需要）`python-docx` |
| 解释器 | 项目自带的 Anaconda 环境：`../envs/rsma_sem/python.exe` |

本仓库约定**所有命令都在 `code/` 目录下执行**，并使用项目自带的解释器，不污染系统 Python：

```powershell
# 在 code/ 目录下打开 PowerShell 后执行（路径全部相对定位，仓库可整体搬迁）
$root = (Get-Item .).Parent.FullName            # code/ → 仓库根
$py   = "$root\envs\rsma_sem\python.exe"
$env:PYTHONIOENCODING = "utf-8"    # 中文日志
$env:TMP = "$root\envs\tmp"        # matplotlib 缓存等临时文件
& $py scripts/smoke_test.py
```

`envs/` 已被 `.gitignore` 排除，换机器时需要按上表重建环境，或在仓库外复用已有环境。

---

## 2. 目录结构

```
code/
├── configs/default.yaml     全部场景/语义/RL 参数，每项附文献出处或标定说明
├── src/
│   ├── config.py            读 yaml、命令行覆盖、派生量（N0、带宽、时隙等）
│   ├── channel.py           3GPP TR 38.901 UMa-NLOS 信道（大尺度衰落 + 阴影 + 天线）
│   ├── rsma.py              速率/SINR：RSMA（公共+私有）、NOMA（弱先 SIC）、OMA
│   ├── semantic.py          语义层：保真度 ρ、压缩率 κ、编码时延、语义功耗、S-SE 记账
│   ├── env.py               RSMAV2XEnv：动作解码、约束判定、奖励、step/reset
│   ├── baselines.py         EvenPolicy / TiltedEvenPolicy / SNRGreedyPolicy / RandomPolicy
│   ├── drl.py               TanhActor（逐维缩放）、DDPG/PPO 网络与训练循环
│   └── runner.py            evaluate_policy / write_rows_csv：统一评测与落盘
├── scripts/
│   ├── smoke_test.py        30 秒冒烟：检查维度和一步前向
│   ├── train.py             DRL 训练入口（DDPG 主用）
│   ├── dd_bench.py          单方法基准：ckpt × 启发式策略 × 多种子
│   ├── dd_methods.py        多址横向对比：RSMA-Sem / RSMA-Bit / NOMA-Sem / OMA-Sem
│   ├── dd_sca.py            SCA/BCD 备用方案（差分进化 + 逐时隙真实评测）
│   ├── dd_even_grid.py      Even 的 (ρ, κ, g) 全网格上界扫描
│   ├── evaluate.py          K / 车速二维扫描评测
│   ├── plot.py              训练曲线 / 评测 / 标定曲线作图
│   └── diag/                zz_*.py 诊断脚本（一次性，见 §6）
├── checkpoints/             训练权重（.pt 不入库，仅个别 fixed_kappa.txt 例外）
└── results/                 每次运行的产物目录（*.csv 入库，其余忽略）
```

---

## 3. 核心模型（与论文 §2 一一对应）

- **信道**：3GPP TR 38.901 UMa-NLOS，载频 5.9 GHz、带宽 10 MHz、噪声系数 7 dB、
  阴影标准差 6 dB、撒点半径 75–600 m。
- **多址**：`src/rsma.py` 同时给出 RSMA、NOMA、OMA 的 SINR。动作里的
  `rho|kappa(K)|beta(K)|w(K)|share(1)` 与 `act_dim = 3+3K` 由 `env.decode_action` 解析；
  非 RSMA 方法强制 `ρ = 0`。
- **语义层**：公共流承载共享语义基座 `S`，私有流承载用户专属增量 `I_k`；
  保真度按 `semantic.py` 的公式逐项计算（论文 §2.3 有完整推导）。
- **约束**：`sat ≥ 1`、时延 ≤ 20 ms、成功概率 ≥ 0.90、语义速率 ≥ 0.6 bps/Hz 四条同时满足
  才算 `user_ok`；`violation = mean(max(1−sat, 0))`。
- **奖励**：`0.40·min(s_se_net/(6.0·K), 1.5) + 0.40·mean(user_ok) + 0.20·(1−violation) − power_penalty`。

---

## 4. 复现论文 §5 表格的命令

以下命令均以 `dd_*` 产出的目录为准；`--seeds` 是**评测种子个数**（自动取 `2000+i`），不是种子列表。

### 4.1 主表（四种多址 × 六种策略，K=8、v=50、4 种子 × 100 步）

```powershell
& $py scripts/dd_methods.py --K 8 --speed 50 --seeds 4 --steps 100 `
    --ckpt checkpoints/ms_base_s0/agent.pt::ms_base_s0 --tag methods_K8
```

产物：`results/methods_K8/bench.csv`（192 行）。论文 §5.1 全部数值来自此文件。

### 4.2 单方法基准（DDPG 三种子 + Even 家族）

```powershell
& $py scripts/dd_bench.py --K 8 --speed 50 --seeds 4 --steps 100 `
    --ckpt checkpoints/ms_base_s0/agent.pt::ms_base_s0 --tag ms_base_s0_bench
```

### 4.3 SCA-BCD 上界（coupled 主口径 / free 布局对照）

```powershell
& $py scripts/dd_sca.py --K 8 --speed 50 --seeds 4 --steps 100 --mode coupled --tag dd_sca2
& $py scripts/dd_sca.py --K 8 --speed 50 --seeds 4 --steps 100 --mode free    --tag dd_sca_free1
```

单次约 30–35 min。`--sel-seed0` 控制选参种子起点（默认 1500）。
`dd_sca3` / `dd_sca4` 是对 `dd_sca2` 的独立复现。

### 4.4 K / 车速扫描（SCA vs Even*）

```powershell
foreach ($k in 3,5,12) {
  & $py scripts/dd_sca.py --K $k --speed 50 --seeds 4 --steps 100 --tag "sca_K$k"
}
foreach ($v in 20,80,100) {
  & $py scripts/dd_sca.py --K 8 --speed $v --seeds 4 --steps 100 --tag "sca_v$v"
}
```

### 4.5 Even 全网格上界（210 组）

```powershell
& $py scripts/dd_even_grid.py
```

产物写入 `results/even_grid/`，全域最优 0.9717（ρ=0.6、κ=0.5、g=0.65）。

### 4.6 训练 DDPG

```powershell
& $py scripts/train.py --algo ddpg --K 8 --speed 50 --seed 0 --max-min 10 --tag ms_base_s0
```

权重存到 `checkpoints/<tag>/agent.pt`，曲线存到 `results/<tag>/train_curve.csv`。
注意：`obs_dim` / `act_dim` 随 `K` 变化，**换 K 必须重训**。

---

## 5. 结果目录命名规则

| 前缀 | 含义 | 论文中的角色 |
|---|---|---|
| `methods_K8` / `methods_smoke` | 四种多址横向对比 | §5.1 主表 |
| `ms_base_s*`、`ms_base_s0_bench` | DDPG 三种子训练与基准 | §5.1、§5.2 |
| `dd_sca1..4`、`dd_sca_free1` | SCA-BCD | §5.3 模型法上界 |
| `sca_K*/sca_v*` | SCA 的 K / 车速扫描 | §5.4 |
| `even_grid` | Even 全网格 | §3.5 参照线天花板 |
| `dd_v6~v9*`、`dd_bc_*`、`dd_win1*` | 已作废的尝试 | §6.7.5 Negative results，**不引用其数值作结论** |
| `eval_main_*`、`ppo_K8_*` | 旧版 PPO 评估 | 维度已失效，需重训后才能复现 |

`results/*/bench.csv` 的列顺序固定为：
`method,policy,K,speed_kmh,seed,sem_rate,s_se,s_se_net,violation,delay_ms,success_prob,reward,uok_rate,s_se_ok,fid,common_rate,min_sat,jain,psuc_min,delay_max_ms,infer_ms`。
其中 `sem_rate` 是**名义送达单元数**，不是速率；`s_se_net` 是论文口径的 S-SE（分母取
`T_slot`，跨方法、跨 K 可比）。

---

## 6. 诊断脚本（`scripts/diag/`）

这些脚本只用于排查「为什么 DRL 追不上 SCA」这类问题，产物不进论文表格：

| 脚本 | 用途 |
|---|---|
| `zz_bc_check.py` | 用 SCA 标签做行为克隆时的动作误差 |
| `zz_g_grad.py` | `g` 维的梯度强度 |
| `zz_q_g.py` | Critic 对 `g` 的拟合质量（R²≈0.986） |
| `zz_gamma.py` | γ 分布与动作映射的对应关系 |
| `zz_act_swap.py` | 动作维度置换，暴露 `g` 与 `w_K` 共用 logit 的缺陷 |
| `zz_win_probe.py` / `zz_win_cmp.py` | 拥塞窗口内 κ 的作用 |
| `zz_bench_sum.py` | 跨目录汇总 `bench.csv` |
| `zz_reward_split.py` | 奖励三项分解 |
| `zz_multiseed.py` | 多种子重复训练 |
| `zz_long.py` | 长程训练（4 万步）与噪声曲线 |

---

## 7. 已知缺陷与口径说明

1. **动作维度共用**：`act_dim = 3+3K`，`g` 的 logit (`a[1+3K]`) 与 `w` 的第 K 维 logit
   重合，`decode_action` 取近似。SCA 对照已验证这一耦合只损失约 0.032（1.0687 vs 1.1009），
   故保留当前布局。
2. **κ 偏差维几乎无效**：`zz_*` 系列显示 `kappa_dev` 维的影响低于种子方差，压缩到 6 维
   基本无损。
3. **S-SE 的结构性偏好**：`results/sem_sse_probe/sem_sse_ks.csv` 显示 κ 从 1.0 降到 0.25 时，
   S-SE 从 0.62–0.64 掉到 0.12–0.32，而 `uok` 几乎不变——S-SE 天然偏向「少压缩」，
   κ 只在拥塞窗口内才有意义。
4. **参照线规则 R3**：Even 家族在选参种子（1500–1503）上选参，原样搬到评测种子（2000–2003），
   四种多址使用同一规则。早期 R1/R2 已废弃，论文 §3.5 说明了更换理由。
