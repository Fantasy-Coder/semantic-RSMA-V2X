# zhao_zhao_style —— 照抄 Zhao §IV 的 4 类扫描（修订：6 线，含 PSCom-RSMA+）

完整报告：`docs/结果-Zhao-第七批-照抄Zhao仿真.md`。

## 6 条线

`PSCom-RSMA+`（proposed，pc 网格 {0.05,0.10,0.20,0.30,0.40,0.50} × solve_coord；`src/zhao_rsmaplus.py`）、
`PSCom-RSMA(0.2)`（旧 Ref+，固定 pc=0.2，保留对照）、`PSCom-NOMA`、`PSCom-SDMA`、
`Non-semantic-RSMA`（`src/zhao_baselines.py`）、`DDPG-24k`（4 ckpt zero-shot、无 repair，n=1920）。
解析线 n_steps=480（4 seeds × 4 eps × 30）。协议与 `zhao_bench_K8_fixed_repair` 相同。

## 文件

- `sweep_{p0,pmax,bandwidth,noise}.csv`：6 列主表（6 线；p0 36 行，pmax 30，B 24，noise 24）。
- `sweep_<scan>_rsmaplus.csv`：RSMA+ 单线 6 列副表。
- `sweep_<scan>_per_seed.csv` / `_summary.csv`：seed 明细与 seed std、power、p_comp share。
- `prior_5line_backup/`：首轮 5 线（旧 PSCom-RSMA=固定0.2）原始 CSV/锚点/日志备份。
- `anchor_check.json` / `anchor_check_rsmaplus.json`：旧 0.2 默认点与锚点 diff=0.0；RSMA+ 默认点 87,878,913.7054 ≥ 锚点 85,222,775.9395（+2.656e6）；DDPG 锚点差 7.45e-9；PASS。
- `rsmaplus_pc_choice.csv`：每点 480 拍选中的 pc 分布（默认 462/480 选 0.05；B20/40 全选 0.05）。
- `rsmaplus_boundary_diagnostic.txt`：默认点"含 p_c=0 边界"诊断 88,620,467.91 > SDMA 88,601,802.74；480 步 `solve_coord(pc=0)`≡`solve_sdma`（逐位）；首步 pc 细网格探针。
- `checks.txt`、`formula_audit.txt`、`fig10_realized_comp_share_from_p0.csv`、`manifest.json`、`run_log*.txt`。

## 核心答案

按指定 pc 网格，**RSMA+ 默认 87.8789 < SDMA 88.6018（−0.82%，p=.0029）**，19 个扫描点中 9 高 10 低；
根因是网格不含 `p_c=0`（SDMA 所在点），而默认 env 不可表示 p_c=0。默认 480 拍中 462 拍选中网格下限 0.05。
加入 p_c=0 候选（需该拍 pin env，同 SDMA 做法）后默认 88.6205 > SDMA 88.6018。RSMA+ 相对旧固定 0.2 全 19 点提升（+3.12% 默认，配对 p<.05）。

## 复现（在 code/ 下）

```powershell
$env:PYTHONIOENCODING='utf-8'
# 全新 6 线一键重跑
& 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe' scripts\zhao_sweep_zhao.py --tag zhao_zhao_style
# 本版实际执行：仅补算 RSMA+ 并合并（约 90s，8 workers）
& 'E:\Graduation_project\mid-term\envs\rsma_sem\python.exe' scripts\zhao_sweep_rsmaplus.py --workers 8
```
