# ordinary_fullbeam_v2 —— 结构化全通道基 / ZF 活跃集族（κ=0）结果说明

日期：2026-12-23。仅新增 `hdrl/fullbeam_policy_v2.py`、`scripts/train_fullbeam_v2.py`、
`scripts/eval_fullbeam_v2.py` 与 `results/ordinary_fullbeam_v2*`、`runs/ordinary_fullbeam_v2*/`；
未修改任何共享 `hdrl/*.py`、README、原 configs/results/runs，未删除文件。

## 参考（seeds 3000–3023，同一 κ=0 `evaluate_rsma_b`）

| 参照 | 均值 (Mbps) |
|---|---:|
| E1 12-start SCA | 1634.0 |
| 2-start teacher（MRT/RZF@rc=.40 lineage） | 1590.8 |
| 0.6×E1 门槛 | 980.4 |
| 旧 equiv_v1（held-out） | 572.1，100% 可行 |

## 试验 A：v2 注意力全通道基网络（负结果）

`FullBeamPolicyV2`：每个流方向 = 全部 `{mrt_j, rzf_j}` 2K 个基方向的复线性组合再单位化
（置换等变注意力系数，初值 private_k=mrt_k、common=加权 MRT 和）；解耦功率头
`pc=sigmoid→[.05,.60]`、私有 `(1-pc)*softmax(logits)`；rho 由 sigmoid 在 [0.25,0.60] 自由学习；
直接可微 `rate_objective` + slack 罚项训练 700 epoch（300 样本，val 48）。

* n_params=43,683；best epoch=260（验证 raw 选优）。
* 验证集真值：raw **533.0 Mbps**，可行率 0.958。
* 诊断：仍塌缩到 `pc=0.60` 上界、活跃私有流约 1 个（`pcf≈0.60, nact≈1.1`），rho 回到 0.25。
  与 equiv_v1 的 572.1 同量级，**没有改进**。说明仅换"基线性组合方向 + 解耦功率头"仍不足以
  让端到端可微速率优化逃出公共流角点、也学不到教师的多私有流结构。

## 试验 B：教师解结构 → 闭式 ZF 活跃集族（关键发现）

对训练数据教师解检查发现（确定性结构，非巧合）：

1. 教师 `rho` 恒为下界 0.25；约 4 个活跃私有流，公共流只占 ~18–29% 功率；
2. 私有波束方向**精确等于**活跃集 S（|S|=M=4）上的 ZF 波束
   `W_S = normalize_rows(inv(h_S^H)^T)`（对 S 内其他私有流零干扰；核对 `|<d,d_ZF>|²=1.000`）；
   活跃集在 8 用户中任意（非 top-g0），共 C(8,4)=70 种；
3. 私有功率近似按 ZF 增益 `g_k=|h_k^H d_k|²` 的水注分解；公共流方向为 `sqrt(g0)` 加权 MRT 和，
   公共流速率刚好覆盖非活跃用户的 QoS 缺口 `sum a_lo=(K-|S|)*c_min*rho=5 Mbps`（贴着可行边界）。

据此把策略参数化为显式结构化层（无迭代 SCA）：

* 枚举全部 70 个 4-用户活跃集（前向固定表格操作）；
* 每个候选：闭式 ZF 私有波束 → 闭式注水私有功率 → 加权 MRT 公共波束 →
  对 `pc` 一维二分求满足 `r0c >= sum a_lo` 的最小公共功率（可行性按构造/边界）；`rho=0.25`；
* 在候选族内取候选速率最大者（oracle，nparams=0）。

结果：

* 验证集 48（训练/验证同分布但非训练样本）：**1568.2 Mbps**（teacher 1590.6）。
* 独立 held-out seeds 3000–3023：raw **1559.3 Mbps**，**24/24 可行（100%）**，
  `0.9554×E1`、`1.0377×2-start teacher`（配对均值比），`pcf=0.540, nact=3.83, rho=0.25`。
* 说明：该类"活跃集 ZF + 水注 + 最小公共流功率"闭式参数化可以几乎复现/局部超过 teacher；
  教师 SCA 的连续优化主要是在固定活跃集上做 ZF 波束与功率分配。

## 试验 C：学习式活跃集选择器（小参数网络，真正零 SCA 前向）

`SubsetSelectorMLP`：77 维信道特征 → 128 → 128 → 70 个候选子集打分（**n_params=36,038**），
训练损失为对 70 个候选闭式速率的软标签 `softmax(score/20)` 的 KL；600 epoch（300 样本），
按验证集 raw 选 best epoch=**580**；推理 `argmax logits` 选活跃集，其余波束/功率由上述闭式层给出。

* 验证集 48：raw **1313.3 Mbps**（=0.837×候选族 oracle 1568.2），可行率 1.000，top-1 命中 oracle 约 6%。
* 独立 held-out 3000–3023：raw **1219.9 Mbps**，**24/24 可行（100%）**，
  `0.7429×E1`、`0.8162×2-start teacher`，`pcf=0.620, nact=3.67, rho=0.25, a_slack≈0.02 Mbps`。
* 结论：该结构化参数化明显优于 equiv_v1（572→1220，约 2.13×）且 100% 可行，超过 0.6×E1 门槛；
  但作为**学习式**策略仍未达到 teacher（0.816×），缺口几乎全部来自"70 选 1 活跃集"的离散选择
  （连续波束/功率层已闭式最优近似）。若允许枚举候选（oracle 版）则 0.955×E1 / 1.038×teacher。

## 产物

* 代码：`hdrl/fullbeam_policy_v2.py`（注意力基网络 + ZF 候选族 + 选择器）、
  `scripts/train_fullbeam_v2.py`（`--mode selector|attn`）、`scripts/eval_fullbeam_v2.py`
* `runs/ordinary_fullbeam_v2_attn_v1/{ckpt_best.pt,train_log.json,train.log}`
* `runs/ordinary_fullbeam_v2_zfsel_v1/{ckpt_best.pt,train_log.json,train.log}`
* `runs/ordinary_fullbeam_v2_smoke/`（冒烟）
* `results/ordinary_fullbeam_v2_train_report_ordinary_fullbeam_v2_attn_v1.json`
* `results/ordinary_fullbeam_v2_train_report_ordinary_fullbeam_v2_zfsel_v1.json`
* `results/ordinary_fullbeam_v2_static_zfsel_v1.json`（学习选择器 held-out 逐 seed）
* `results/ordinary_fullbeam_v2_static_zforacle.json`（闭式族 oracle held-out 逐 seed）
* `results/ordinary_fullbeam_v2_eval_zfsel_v1.json`、`results/ordinary_fullbeam_v2_summary.json`
