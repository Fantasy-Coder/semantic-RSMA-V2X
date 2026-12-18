# 结果-Zhao-第十一批：小创新——学习—解析混合策略（DDPG-A；V2X highway-LOS）

> 在 V2X highway-LOS 默认点（K=8、v=50 km/h、p0=0.005 W、Pmax=1 W、B=10 MHz）上，用主表同一批 4 个 DDPG-24k ckpt
> （`checkpoints/zhao_ddpg_los_s0..3`）做**不重训**的混合评估；4 ckpt × 4 评测 seed(2000–2003) × 4 episode × 30 步 = 1920 步/策略；
> repair_cmin 开。`scripts/zhao_hybrid_eval.py` → `results/zhao_hybrid_ddpg_los/bench.csv`。

## 1. 结果（表 5-2 / 图 5-6）

| 策略 | Σc_k（bps） | ± | `c_min_ok` | reward | mean p_c_frac |
|---|---:|---:|---:|---:|---:|
| DDPG-24k | 2.5098e8 | 9.96e6 | 1.000 | +2.373 | 0.869 |
| DDPG+闭式a | 2.6098e8 | 7.81e6 | 1.000 | +2.507 | 0.864 |
| **DDPG+解析ρ,a（DDPG-A）** | **3.4982e8** | **6.48e6** | **1.000** | **+3.701** | 0.862 |
| PSCom-RSMA+（参照） | 3.7086e8 | 4.82e6 | 1.000 | +3.984 | — |
| PSCom-NOMA | 3.6172e8 | 8.40e6 | 1.000 | +3.861 | — |

（±：DDPG 三行为 4 个 ckpt 均值的 std；RSMA+/NOMA 为 4 seed std。来源：`results/zhao_hybrid_ddpg_los/bench.csv`、`results/los10_summary/main_table.csv`。）

## 2. 三种变体与归因

- **DDPG**（原版）：动作 (p_c, a, ρ) 全由 actor → 2.5098e8（= RSMA+ 的 67.7%）。
- **DDPG+闭式a**：保留 actor 的 p_c 与 ρ，仅把 a 换成 `optimal_a(ρ, r_p, r_0c)` → 2.6098e8（**+4.0%**）。
  → a 的闭式替换收益很小，说明 actor 的 a 基本学对。
- **DDPG+解析ρ,a（DDPG-A）**：actor 只提供 p_c = ξ；`solve_coord(g0, rho_c=ξ)` 给 ρ*，其闭式 a* 一并编码回去 → **3.4982e8（+39.4% vs DDPG）**。
  → 主要差距在 **ρ**；把 ρ 交给解析层后差距几乎消失。
- DDPG-A 的 p_c 均值 0.862，与 DDPG 的 0.869 几乎相同 → 学习层对公共功率的判断没错。

## 3. 相对位置（DDPG-A vs 其它线）

- = PSCom-RSMA+ 的 **94.3%**、PSCom-NOMA 的 **96.7%**（比 RSMA+ 低 5.7%，比 NOMA 低 3.3%）。
- 比 PSCom-RSMA(0.2) 高 60.8%、比 PSCom-SDMA 高 91.5%、比 Random 高 155.8%、比 Even 高 370.1%、比 Non-semantic 高 393.6%。
- `c_min_ok`=1.000、`power`=1.000（全 1920 步）。

## 4. 方法（写进论文 §3.6）

1. 学习层：沿用 3.4 节训练好的 DDPG actor，只取第 0 维输出 → ξ = p_c/P_tx（∈[0.0475,0.881]）。
2. 解析层：`solve_coord(g0, rho_c=ξ)`（ρ 的 7 点坐标搜索、两趟；闭式 a）→ (ρ*, a*) → `_encode_solver_action` 编回环境动作 → 同一 `env.step`（同一 repair、同一功率口径）。
3. 不重训；与主表 DDPG 同一批 ckpt；动作维度 2K+1=17 → 1 维标量 ξ。

## 5. 定位与边界

- 是“学习配置 + 解析求解”的轻量混合，**不是端到端学习**；不替代 PSCom-RSMA+（还差 5.7%）。
- 代价：每拍做一次 `solve_coord`（约 10² 次候选打包）；纯 DDPG 只需一次前向。
- DDPG-A 仍低于 RSMA+ 的原因：ξ 来自 actor（均值 0.862 > 0.95–1.0 的最佳区间），未做 p_c 局域搜索；若再搜 ξ 就退化为 RSMA+ 本身。
- 未重训 1 维 actor；只测默认点（K=8, v=50）。

## 6. 复现

```powershell
python scripts/zhao_hybrid_eval.py --config configs/v2x_los.yaml --tag zhao_hybrid_ddpg_los
python scripts/zhao_plot_hybrid.py
```
