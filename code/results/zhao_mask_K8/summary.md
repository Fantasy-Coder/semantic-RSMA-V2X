# CoSC 式语义掩码 + SNR 自适应阈值：规则/固定阈值基线（K=8）

> 生成：`code/scripts/zhao_mask_bench.py`。设计稿：`docs/掩码-方案.md` §2–§5。未训练 DDPG（B3 不在本次范围）；未改动任何旧基线文件。
> 协议：K=8，v=50 km/h，4 个评测 seed（2000–2003）× 4 episode × 30 步 = 480 步/策略。
> 固定设定：N=8；w=`default_rng(2026).beta(2,2,(K,N))` 逐行降序（top1 占该用户总权：mean=0.193，range=[0.161, 0.213]）；S*=0.8；λ_Q=1；Liu logistic A1=0.2, A2=1, C1=0.35, C2=-3.5；γ_sem=13.1389 dB（设计稿记 13.14 dB）。
> 掩码口径：`m=1[w≥θ]`，`q=Σmw/Σw`，`f=M/N`，`N_eff=Nq`，`c^mask=c·q`，`γ^eff,dB=γ^dB−10log10 f`，`Q=ε(γ^eff,dB)`。`sum_c` 均指 `Σc^mask`（B0 q=1 时退化为旧 `Σc`）；`c_min_ok` 一律按 `c^mask` 判；`Q_ok=Pr(∀k,Q_k≥S*)`（按步），另给逐用户达标率 `Q_ok_user` 作诊断。
> B1/B2 与 B0 使用同一 Even 动作（`scripts/zhao_bench.py` 口径：a[0]=0，a logits=0，ρ logits=3.0 ⇒ ρ≈0.9644），只改变阈值；B0 用 2K+1 旧动作自动补 u=−3。`reward` 含 λ_Q 质量软罚，与旧 Zhao 口径的 reward 不可直接比较。

## 1 主表（4 seed × 4 episode = 480 步/策略）

| 组 | 策略 | sum_c 均值 (bps) | c_min_ok | mean q | mean f | mean N_eff | mean Q | Q_ok | power |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | B0 Even (no mask) | 2.5163e+07 | 0.629 | 1.000 | 1.000 | 8.000 | 0.482 | 0.000 | 1.000 |
| B1 | B1 Fixed theta=0.40 | 2.0970e+07 | 0.550 | 0.833 | 0.703 | 6.663 | 0.521 | 0.000 | 1.000 |
| B1 | B1 Fixed theta=0.55 | 1.5673e+07 | 0.490 | 0.622 | 0.469 | 4.974 | 0.570 | 0.000 | 1.000 |
| B1 | B1 Fixed theta=0.65 | 1.1369e+07 | 0.375 | 0.457 | 0.328 | 3.660 | 0.619 | 0.000 | 1.000 |
| B2 | B2 R-SNR | 1.7858e+07 | 0.060 | 0.470 | 0.409 | 3.761 | 0.688 | 0.000 | 1.000 |

补充：`Q_ok_user` = 逐用户 `Q_k≥S*` 的平均达标率（诊断用，非文档主指标）；`sum_c` 逐 step std、mean θ、reward 见 `bench.csv`。

**B0+ Zhao-Ref+ 按任务不重跑**（沿用与当前代码同口径的 1/M bench，见 `results/zhao_bench_K8_M/bench.csv`）。
- 当前 1/M 口径 Zhao-Ref+：sum_c=5.7020e+07，c_min_ok=0.815，power=1.000；旧环境无 q/Q 字段，故不列 Q_ok。
- 当前 1/M 口径 Even：sum_c=2.5163e+07，c_min_ok=0.629；本次 B0 相对差 +0.0000%（与 1/M 版 Even 一致，验证掩码扩展在 u=−3 时退化正确）。
- **口径变更说明**：`src/zhao.py` 在 commit `7fd9462`（2026-12-18 19:49）加入 1/M 干扰修正（`interference_exact=True, M=4`），设计稿 §5 引用的旧数字（Even 1.0742e+07/0.596，Zhao-Ref+ 2.3369e+07/0.896）是 1/M 修正前、`interference_exact=False` 的旧口径；当前口径应使用 `results/zhao_bench_K8_M`（Even 2.5163e+07/0.629，Zhao-Ref+ 5.7020e+07/0.815）。本表全部按当前 1/M 代码评测，与设计稿旧数字不可直接对比（干扰项改变，不是掩码实现差异）。

## 2 读数与 Go/No-Go（设计稿 §6）

- **B2 R-SNR vs B0 Even**：Q_ok 0.000 → 0.000（+0.0 pp）；mean Q 0.482 → 0.688（+0.207）；c_min_ok 0.629 → 0.060（-0.569）；sum_c 2.5163e+07 → 1.7858e+07（-29.0%）；mean q=0.470，mean f=0.409，mean N_eff=3.761。
- **补充诊断（逐用户）**：Q_ok_user 0.249 → 0.526（+27.7 pp）。文档主指标 `Q_ok` 要求同一拍 8 个用户全部达标，远严于逐用户达标率；两者应并列看。
- **Q_ok 全为 0 的原因**：B0 轨迹中 47.4% 的 user-steps 即使只留 top1（最多 +9.03 dB）也达不到 S*=0.8，因此同一拍 8 个用户全部达标的概率为 0；Q_ok 条件无法提供区分度，应把 Q_ok_user 与 mean Q 作为补充读数。
- **R-SNR 达到可达上限**：B2 的 Q_ok_user=0.526 ≈ 可达到 S* 的用户比例 1−0.474=0.526，即能把所有 top1 可达的弱用户都推到 S*；剩余未达标全是 top1 也不够的更深弱用户。
- **B1 固定阈值**：B1 Fixed theta=0.40: Q_ok=0.000, Q=0.521, c_min_ok=0.550, sum_c=2.0970e+07；B1 Fixed theta=0.55: Q_ok=0.000, Q=0.570, c_min_ok=0.490, sum_c=1.5673e+07；B1 Fixed theta=0.65: Q_ok=0.000, Q=0.619, c_min_ok=0.375, sum_c=1.1369e+07。
  固定阈值中 `B1 Fixed theta=0.65` 的逐用户 Q_ok_user 最高（0.412，相对 B0 +16.4 pp）、mean Q=0.619；但其 c_min_ok=0.375（<0.60）、sum_c 相对 B0 -54.8%。本次所有固定阈值的 Q_ok 同样为 0；本次 Q_ok_user 与 mean Q 随 θ 增大而升高，代价是 c_min_ok 与 sum_c 单调下降。

**Go/No-Go 判据（文档 §6）**：B2 相对 B0 的 Q_ok 提升需 ≥ 10 个百分点，且 B2 的 c_min_ok ≥ 0.60；任一不满足则退为固定掩码消融与讨论，不把 SNR 自适应写进主贡献。

- [ ] Q_ok 提升 ≥ 10 pp：实际 +0.0 pp
- [ ] c_min_ok ≥ 0.60：实际 0.060

**判定：No-Go（按文档判据）** —— Q_ok 提升 +0.0 pp < 10 pp；c_min_ok=0.060 < 0.60。按文档 §6，退为固定掩码消融与讨论，不把 SNR 自适应阈值写进主贡献；B3 训练前应先解决质量–速率/ c_min 约束的取舍；若仍要探索，按风险③可考虑把 Q 降为软指标、只在较强用户启用掩码或放宽 c_min 后重测。

## 3 口径与风险提示（设计稿 §2/§3/§6）

- `Q_k` 是速率层代理（Liu logistic 映射），不是实测 DeepSC 保真度；`γ` 取 `g0=env.channel.snr_linear(1.0)`（1 W 独占全带宽），不是私有流 SINR，偏乐观。
- `γ_eff=γ_lin/f` 与 R-SNR 的 `f*`/`M*` 取整是设计稿的本文推导/设定；logistic 参数、S*=0.8、λ_Q=1 也是本文设定，结论需对 S*/C1/C2 做敏感性（本次未做）。
- 同一 (a,ρ) 下 q≤1，故纯 sum_c 目标下掩码不会提高 sum_c（B0 最优）；不同 Q 的 sum_c 不直接排名，应看 Q–sum_c 前沿。B3 若学成 δ=−1（无掩码）是预期退化检查。
- 信道 SNR 实况（B0 轨迹，user-steps）：`γ_dB` 中位数 4.67 dB；47.4% 的 user-steps 低于 `γ_sem−10log10 N = 4.11 dB`，即只留 top1 也达不到 S*=0.8。这直接压低了 `∀k` 口径的 Q_ok 上限，也是解释 B2 结果的关键（设计稿/配置注释对 SNR 范围的估计偏乐观）。

## 4 复现

```powershell
cd E:\Graduation_project\mid-term\code
$env:PYTHONIOENCODING='utf-8'
& E:\Graduation_project\mid-term\envs\rsma_sem\python.exe scripts\zhao_mask_bench.py --seeds 1 --episodes 1 --tag zhao_mask_K8_smoke
& E:\Graduation_project\mid-term\envs\rsma_sem\python.exe scripts\zhao_mask_bench.py --K 8 --seeds 4 --episodes 4 --tag zhao_mask_K8
```

