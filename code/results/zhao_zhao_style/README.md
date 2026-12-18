# zhao_zhao_style —— 照抄 Zhao §IV 的 4 类单变量扫描（K=8, v=50, 4×4, repair on）

完整报告：`docs/结果-Zhao-第七批-照抄Zhao仿真.md`（项目 `docs/` 目录）。

## 文件

- `sweep_p0.csv` / `sweep_pmax.csv` / `sweep_bandwidth.csv` / `sweep_noise.csv`
  —— 任务要求的 6 列：`param_value, policy, sum_c_mean, c_min_ok, reward, n_steps`。
- `sweep_*_per_seed.csv`：每 (point, policy, eval seed) 一行（DDPG 为 4 ckpt 的 seed 均值）。
- `sweep_*_summary.csv`：另含 `sum_c_seed_std` 等（误差棒）、`power_mean`、`p_comp_share_mean`。
- `anchor_check.json`：PSCom-RSMA 默认点与 `zhao_bench_K8_fixed_repair` 的 Ref+ 行逐位相同（diff 0.0）；DDPG 默认点与 4 个 `eval_quick.csv` 均值差 7.45e-9；**PASS**。
- `checks.txt`：动作空间饱和值、p_c=0/1 / ρ=1 对齐抽查、Non-semantic `c_scale` 恢复抽查（全 True）。
- `formula_audit.txt`：3 个 baseline pack vs 公式手算，逐用户 c 最大绝对差 0.0。
- `fig10_realized_comp_share_from_p0.csv`：p0 扫描的 realized `p_comp/P_max` 诊断（**不是**第⑤独立扫描；第⑤按任务允许跳过，理由见报告 §6）。
- `run_log.txt` / `manifest.json`：运行日志与配置。
- `../zhao_zhao_style_smoke/`：1 seed × 1 episode smoke（不引用数值）。

## 5 条线

`PSCom-RSMA` = `zhao_bench.ZhaoCoordPolicy`（Ref+）；`PSCom-NOMA` / `PSCom-SDMA` /
`Non-semantic-RSMA` = `src/zhao_baselines.py` 的标准特例实现（**Zhao 原文未给显式公式，本文声明**）；
`DDPG-24k` = 4 个 `checkpoints/zhao_ddpg_M24_s*/agent.pt` zero-shot、无 repair（n_steps=1920=4×480；
解析线 n_steps=480）。

## 复现

```powershell
cd E:\Graduation_project\mid-term\code
$env:PYTHONIOENCODING='utf-8'
& 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe' scripts\zhao_sweep_zhao.py --tag zhao_zhao_style
```

注意：3 个 baseline 策略会在 `act()` 中设置 `env` 实例的 p_c 映射 / p0 / rho_min，以让 p_c=0/1、ρ=1
在评测环境里真正可执行（详见报告 §1.2）；`zhao_bench.evaluate` 每策略新建 env，Ref+ 与锚点不变。
