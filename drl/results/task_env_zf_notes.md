# Task-level semantic URLLC environment with closed-form ZF active-set beams — notes

Scope: **ZF 活跃集动作族升级第一步**（Timeline `tree-694b29e4e709ad82` / tasks `zf-env`）。
Only these files were **added**; no existing hdrl/README/configs/scripts/old results were
modified（`task-mrtrz-final` 口径的 TaskDynamicEnv 及其结果完全未动）。诊断背景：MRT/RZF
动作族下私有 SINR 全部 <0 dB，A(ρ,γ) 被裁剪在精度表 0 dB 行；本升级把下层动作族换成
标准闭式 ZF 活跃集传输设计，把活跃用户 SINR 抬到 0 dB 以上。

| file | purpose |
|---|---|
| `hdrl/task_env_zf.py` | `ZFConfig` / `TaskZFConfig` / `TaskZFEnv`（子类化 `TaskDynamicEnv`）+ 闭式波束构造 `build_zf_beams` / `waterfill_powers` / `active_sets` / `strongest_g0_set` + 评估辅助 `collect_episode_zf` / `evaluate_fixed_action_zf` |
| `scripts/smoke_task_env_zf.py` | 冒烟测试（50 checks）→ `results/task_env_zf_smoke.json` |
| `results/task_env_zf_smoke.json` | 冒烟证据（50/50 checks passed, 0.55 s） |
| `results/task_env_zf_notes.md` | this document |

## 1. API（下游 trainer/baselines 按此签名开发）

```python
TaskZFEnv(spec=None, dyn=None, speed_kmh=50, env_seed_base=20000,
          h_seed_base=2100000, arrival_seed_base=3000000, obs_mode="v1",
          accuracy_path=None, archive_accuracy_path=None, force_reload_accuracy=False)
TaskZFEnv.for_evaluation(spec=None, dyn=None, **kwargs)   # 7000 / 2700000 / 3700000
```

- 种子约定与 `TaskDynamicEnv` 完全相同（episode i 用 base+i）；`dyn=None` →
  `TaskZFConfig()`（默认 T=20, slot=5 ms, task_sem=0.025 Mbit, D=4, queue_cap=40,
  arrival 14 Mbps/user, channel_rho=0.8, gamma_mode="private"）。
- `dyn` 也接受普通 `TaskDynamicConfig`（自动包装为 `TaskZFConfig`，zf 取默认）。
  `TaskZFConfig = TaskDynamicConfig 全部字段 + zf: ZFConfig(active_set_size=4, waterfill=True)`；
  `active_set_size` 必须等于 M（否则 ValueError）；`waterfill=False` → 私有功率均分（诊断用）。

### 动作 API（核心变化）

```python
r, info, ctx, done = env.step_ctx_zf(ctx, set_idx, rho, p_c)     # 主接口
r, info, ctx, done = env.step_ctx_set(ctx, set_idx, rho_levels, p_c)  # 显式整数档位
r, info, ctx, done = env.act(ctx, set_action)
#   set_action = dict(set_idx=..., rho=..., p_c=...)   # rho 缺省 0（档位 0），p_c 缺省 0.2
```

- `set_idx` ∈ {0..69}：全部 C(8,4)=70 个 4 用户活跃集，`itertools.combinations`
  字典序（`ACTIVE_SETS[0]=(0,1,2,3)`，`ACTIVE_SETS[69]=(4,5,6,7)`）。env 暴露
  `ACTIVE_SETS`（list of tuple）、`set_index(set_tuple)`（自动排序归一，非法集合
  ValueError）、`set_of(idx)`、`n_active_sets`。`step` 的 `set_idx` 也接受
  tuple/list/1-D array 形式的活跃集（同样排序归一）；越界（70、-1）或非整数
  浮点（3.5）raise ValueError。
- `rho`：与 `TaskDynamicEnv` 完全同约定（整数 dtype = 档位索引 0..6，浮点 = 四舍五
  入最近档），**作用于全部 8 个用户**（标量广播）；非活跃用户不硬编码 ρ——其计
  算负载计入 P_comp，其速率按 c_k=(a_k+r_p_k)/ρ_k 从公共流获得（r_p_k=0）。
- `p_c` ∈ [0.05, 0.95]：公共流功率占比（浮点，clip；非有限值 ValueError）。
- 旧 MRT/RZF 下层接口在本类**禁用**：`step_ctx / step_ctx_levels / step_ctx_rho`
  raise `NotImplementedError`（防误用动作族）；`act` 语义改为 set_action dict。
- 观测/状态/队列/到达/奖励/守恒/精度表全部继承 `TaskDynamicEnv`
  （state_dim=77 等 unchanged；`describe()` 额外带 zf 字段与全部 70 个集合）。

### info 额外字段（task_env 全部字段之上）

`active_set`（tuple）、`set_idx`、`p_c`（clip 后实际占比）、`gamma_active_db`
（活跃用户私有 SINR dB，M=4 维，活跃集顺序，γ=2^(r_p/B)−1 口径）、
`frac_gamma_gt_0dB_active`、`waterfill_powers`（4 维，活跃集顺序）。

## 2. 波束构造（闭式层，纯 numpy，无学习、无 cvxpy；`build_zf_beams`）

1. 活跃集 S（|S|=M=4），`h_S = h[list(S)]`（4×4）；`W_priv_S = inv(h_S.conj()).T`
   逐行归一 → 活跃集内 `h_j^H w_k = 0`（j≠k，零干扰，数值上 ~1e-30 相对）。
2. ZF 增益 `g_k = |h_k^H w_k|²`（σ²=1）；私有总功率 `(1−p_c)·Ptx` 闭式注水
   `p_k = max(0, μ−1/g_k)`，二分求 μ 使 Σp_k=(1−p_c)·Ptx（64 次二分 + 正功率
   精确重标；**注水为 0 的用户保留 0**，不重排/不重选集合；waterfill=False 时
   均匀分配）。
3. 公共波束 `v0 = Σ_k sqrt(g0_k)·mrt_k`（全部 K 用户的 g0 加权 MRT 和）归一化，
   功率 `p_c·Ptx`（注意 ||h_k||²=g0_k，故该和恰为 Σ_k h_k 方向）。
4. 非活跃用户私有波束行 = 全零；`W` 形状 (K+1, M)=(9,4)，行序
   [common; user_1..user_8]；功率和精确等于 Ptx（相对误差 ~4e-16）。
5. `P_comp = p0·Σ_k load(ρ_k)`（全部 8 用户，`semantic_solver.pcomp_b`，与
   task_env.step_ctx 同口径），`Ptx = P_max − P_comp`。
6. 用 `hdrl.common.evaluate(h, W, rho, p, spec)`（κ=0 → `evaluate_rsma`，W 形状
   (K+1,M) 口径确认：row 0=common，r_c 把全部私有流当干扰、r_p 用
   diag(S_priv)/(int_p+σ²)、c=(a+r_p)/ρ、feasible=a_feasible∧c_min_ok∧power_ok）
   精确评估，**评估器零修改**；服务/队列/奖励逻辑复用 `_finish_ctx`（子类只换
   动作→W，并注入 zf info 字段）。

## 3. 冒烟关键数字（50/50 checks，0.55 s；全部写入 `task_env_zf_smoke.json`）

**精度表**：本次运行 `source=new_v2x_domain`（fallback=false；task_env 冒烟时还是
旧归档，重训新表已落地并被自动选中）。

### 3.1 零干扰检验（20 个 eval 信道 × 随机集合）

活跃集内 `|h_j^H w_k|²/|h_k^H w_k|²`（j≠k）最大 **1.46e-30**（阈值 1e-6）；
功率/注水和恒等相对误差 **4.2e-16**；非活跃用户波束行严格全零；每 trial 记录于
JSON（seed、集合、增益 1.5e4–4.3e4 量级）。

### 3.2 容量对照（eval seeds 3000-3002，ρ=0.25，网格最优）

| 族 | 配置 | seed 3000/3001/3002 | 均值 |
|---|---|---|---|
| ZF（最强 g0 4 用户，注水） | p_c∈{0.2,0.5,0.8}，最优 p_c=0.2 | 1756.0 / 1734.4 / 1520.3 Mbps | **1670.2 Mbps** |
| MRT/RZF（build_W，beta=alpha=uniform） | p_c×mix∈{0,0.5,1}，最优 p_c=0.8,mix=0 | 292.3 / 277.6 / 258.4 Mbps | **276.1 Mbps** |

比值 **6.05×**（历史参考 ZF≈1500+ ✓、MRT/RZF≈530：本网格 MRT/RZF 偏低——
用的是任务级 p 副本 c_min=0 + uniform beta/alpha 网格，父级说明只做 sanity 不做
精确对齐；ZF 1520–1756 与参考一致）。

### 3.3 γ 分布与 A 均值（机理核心，默认负载，eval episodes 0-1，同 ρ 档）

| ρ 档 | 族 | γ>0dB | γ>5dB | γ>20dB | A 均值 | wcr |
|---|---|---|---|---|---|---|
| lv0 (0.25) | ZF 活跃用户（最强 g0 集贪心） | **0.988** | **0.981** | 0.856 | **0.6051** | 0.3079 |
| lv0 (0.25) | MRT/RZF 全用户（固定动作） | 0.025 | 0.000 | — | 0.3772 | 0.3639 |
| lv3 (0.55) | ZF 活跃用户（最强 g0 集贪心） | **0.994** | **0.981** | 0.887 | **0.7159** | 0.3619 |
| lv3 (0.55) | MRT/RZF 全用户（固定动作） | 0.025 | 0.000 | — | 0.5475 | 0.2564 |

- **机理核心验证**：活跃用户 γ>0dB 从 ~2.5%（MRT/RZF 全用户）→ **98.8–99.4%**；
  A 均值 +0.23（lv0）/ +0.17（lv3）。γ 绝对值 30–35 dB，85%+ 超出 20 dB 表上限
  → A 饱和在 20 dB 行（A(.25,20dB)=0.6104、A(.55,20dB)≈0.719）。
- **覆盖型集合轮换（queue-top4 启发式，仍不学习）**：lv0 wcr **0.5917**（MRT/RZF
  0.3639，+63%）、lv3 wcr **0.7019**（MRT/RZF 0.2564，2.7×）；completion 98.25%/
  98.01%，drop 0.12%/0.23%，worst-user drop 0.98%/2.04%，mean reward 11.119/13.171。
  γ>0dB=1.000。说明 wcr 收益真实可达，集合调度是 DRL 要学的核心自由度。

### 3.4 守恒 / 奖励复算 / 确定性 / API / 速度

- 守恒：每 episode `arrived = completed + dropped + pending`（gap=0）；奖励从
  info 行复算**逐行误差 0.0**（<1e-9），sum 误差 0.0；ZF info 字段与
  gamma_private_db/功率恒等式全部一致（tx_power=P_max−P_comp 精确）。
- 确定性：同 env 重跑 + 新实例同 seed，reward/任务计数/γ/注水功率**逐位一致**
 （-11.504332596948824 三次相同）。
- API：set_idx 70/-1/3.5 raise；tuple 自动排序（(3,1,2,0)→idx0）；p_c clip
  0.01→0.05、0.99→0.95（pcf_actual 同步）；ρ 整数档 3 ≡ 连续 0.56 ≡ 0.54
  （reward 逐位相同 −10.495882034487844）；`step_ctx_set` 与连续 ρ 等价；
  waterfill=False → 4×0.7·Ptx/4 均分且零干扰不变；旧 MRT/RZF 接口 raise。
- 速度：闭式 ZF 构造 **0.26 ms/次**（阈值 5 ms）；ZF 单步 0.87 ms（MRT/RZF 单步
  0.49 ms，同一评估器，增量即 ZF 构造+注水）；单 episode（20 步全流程）最大
  **21.6 ms**（阈值 150 ms）。

## 4. 与 TaskDynamicEnv 的行为差异（下游需知）

1. **动作空间**：(set_idx 0..69, ρ K 维, p_c 标量) 取代 (ρ, u_raw→p_c/beta/
   alpha_mix/mix)。`lower_dim=25 / lower_in_dim=85` 等继承字段对 ZF 动作无意义
   （describe() 已标注 zf 动作说明）；`lower_obs` 仍可用（传 snapped ρ）。
2. **每时隙只有 4 个用户有私有流**：其余 4 用户私有波束为全零行 → r_p=0，速率只能
   来自公共流 c_k=a_k/ρ_k。
3. **a 分配沿用未修改评估器**（`optimal_a`，c_min=0）：公共流预算 r_0c 整体给
   `argmax(1/ρ)` 的单个用户（并列取最小索引）；ZF 下 r_0c 很小（非活跃用户公共
   译码受活跃私有流强干扰，r_0c≈0.6 Mbps vs 活跃私有 ~100 Mbps/用户）。因此静态
   集合下非活跃用户基本得不到服务——这是真实权衡，不是 bug；集合轮换（或 per-user
   ρ 改变 argmax 归属）是 DRL 的调度自由度。
4. p_c 语义同为公共流功率占比，但范围 [0.05, 0.95]（task_env 经 lower_transform
   的是 (0, 0.95) sigmoid）；容量网格最优在低端 p_c=0.2（私有 ZF 流远比公共流值钱）。
5. info 多 6 个 zf 字段；`describe()` 多 zf/集合表字段。
6. 容量口径：同 ρ=0.25 时 sum_c ~6× MRT/RZF 族（1670 vs 276 Mbps）。

## 5. 意外 / 注意点

- 默认 η=0.6、全用户 ρ=0.25 时 P_comp=0.6（恰为 η）→ Ptx=0.4；g0≈1.2e4–7.3e4
  （40.8–48.7 dB SNR）→ ZF 增益 1.5e4–4.3e4，1/g≪μ，**注水接近均匀**（0.28/4=0.07
  each），“注水为 0”在此 SNR 区间基本不出现（逻辑按规格保留并验证）。
- 活跃用户 γ 30–35 dB **超出精度表 20 dB 上限** → A 饱和在 20 dB 行：γ 维度收益
  是一次性的（0 dB 行 → 20 dB 行），进一步收益要靠 ρ 档与集合/ρ 联合调度。
- 最强 g0 静态贪心在 lv0 的 wcr（0.3079）低于 MRT/RZF 固定动作（0.3639）：饿死
  弱用户（per-user completed 只有活跃 4 用户非零）；queue-top4 轮换即反超（0.5917）。
  已在 smoke 中显式报告两组数字，避免误读“ZF 必然更高”。
- 历史参考 MRT/RZF≈530 未精确复现（本网格 276）：口径差异（uniform beta/alpha、
  任务级 p c_min=0、p_c×mix 网格）——按父级要求只做 sanity，ZF 参考区间吻合。
- 信道条件数：20 次随机试验零干扰最大 1.5e-30，无病态反转迹象（4×4 单位行向量
  随机矩阵条件数典型 ~10）。

## 6. Reproduce

```powershell
cd E:\Graduation_project\project-main\drl
..\envs\rsma_sem\python.exe scripts\smoke_task_env_zf.py
```
