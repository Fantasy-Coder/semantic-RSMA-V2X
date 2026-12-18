# -*- coding: utf-8 -*-
"""regime_v2.py —— "共享语义基座收益随负载 / 用户数变化"扫描（口径 v2）

任务（主线程派发）：
  对 K∈{3,5,8,12} × N0∈{30,60,100,200,300}，在 20 组常数策略
  （rho∈{0.1,0.3} × kappa∈{0.4,0.8} × g∈{0.0,0.2,0.4,0.6,0.85}）上，
  用正确口径（metrics.mode=v2 / reward.mode=v2）各评 30 步（= 1 个完整
  episode，seed=2000，v=50 km/h，freeze=True），汇总每个 (K,N0) 格子的：
    · g=0 的最优 reward / S-SE / uok（含 rho,kappa）
    · g>0 的最优 reward / S-SE / uok（含 g,rho,kappa）
    · best g>0 相对 best g=0 的 S-SE 增益百分比

  每用户每时隙业务量按 default.yaml 的负载增长式取
      N = N0 · (1 + 0.8·(K−1)/K)
  并通过 env.reset 的 override={"num_units": N} 注入（N0 即业务量档位，
  N0=30 时 N 与 default.yaml 的 K 相关值 46/49.2/51/52 完全一致）。

产出（只写 results/regime_v2/ 下）：
  regime.csv     逐组合一行（4 K × 5 N0 × 20 组 = 400 行）
  summary.md     每 (K,N0) 一行主表 + 选参明细 + 自动汇总的关键事实
  diag_rho.md    仅 --diag 时生成：公共流功率（物理 rho）敏感性附录

用法（在 code/ 下，已设 $env:PYTHONIOENCODING='utf-8'、
$env:PYTHONDONTWRITEBYTECODE='1'）：
  E:\\Graduation_project\\mid-term\\envs\\rsma_sem\\python.exe -u scripts\\regime_v2.py
  E:\\Graduation_project\\mid-term\\envs\\rsma_sem\\python.exe -u scripts\\regime_v2.py --diag
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src import EvenPolicy, load_config                      # noqa: E402
from src.runner import evaluate_policy, write_rows_csv       # noqa: E402

# ----------------------------------------------------------------------
# 实验常量（与任务书逐项一致；改这里等于改实验口径，别随手动）
# ----------------------------------------------------------------------
KS = (3, 5, 8, 12)
N0S = (30, 60, 100, 200, 300)
RHOS = (0.1, 0.3)          # EvenPolicy 的 rho 构造参数（物理 rho=0.05+0.85·rho）
KAPPAS = (0.4, 0.8)
GS = (0.0, 0.2, 0.4, 0.6, 0.85)

LOAD_GAIN = 0.8            # 与 configs/default.yaml: resource.load_gain 一致
SPEED_KMH = 50.0
STEPS = 30                 # = episode_len，即每格恰好 1 个完整 episode
SEED = 2000
METHOD = "RSMA-Sem"
OUT_DIR = os.path.join(_ROOT, "results", "regime_v2")

# EvenPolicy 的 rho 参数经 env.decode_action 的仿射 sigmoid 映射后
# 物理 rho = rho_min + (rho_max−rho_min)·sigmoid(rho_raw) = 0.05 + 0.85·rho。
RHO_MIN, RHO_MAX = 0.05, 0.90

# ----------------------------------------------------------------------
# 附录：公共流功率敏感性诊断（--diag 才跑；不属于主表指定网格）
#
# 主网格按任务书用 EvenPolicy(ρ∈{0.1,0.3})，其**物理**公共流功率占比只有
# 0.05+0.85ρ = 0.135/0.305。诊断把 ρ 当**物理值**扫到 {0.1,0.3,0.5,0.7,0.85}
# （用 EvenPolicy 的 rho 参数反解），只回答一个问题：
#   "共享基座的 S-SE 收益是否依赖公共流功率预算？阈值在哪？"
# 结果写 results/regime_v2/diag_rho.md，不参与 regime.csv / summary.md 主表。
# ----------------------------------------------------------------------
DIAG_K = 8
DIAG_N0S = (100, 200, 300)
DIAG_RHOS_PHYS = (0.1, 0.3, 0.5, 0.7, 0.85)
DIAG_KAPPAS = (0.4, 0.8, 1.0)
DIAG_GS = (0.0, 0.2, 0.4, 0.6, 0.85)


def rho_param_from_phys(rho_phys: float) -> float:
    """物理 rho → EvenPolicy 的 rho 构造参数（两者是仿射关系）。"""
    return (float(rho_phys) - RHO_MIN) / (RHO_MAX - RHO_MIN)


def num_units(K: int, N0: float) -> float:
    """每用户每时隙语义单元数（default.yaml 的负载增长式）。"""
    return float(N0) * (1.0 + LOAD_GAIN * (K - 1) / float(K))


def make_cfg():
    """读默认配置并切到正确口径（v2 指标 + v2 奖励）。"""
    cfg = load_config()
    cfg["metrics"]["mode"] = "v2"
    cfg["reward"]["mode"] = "v2"
    return cfg


def eval_combo(cfg, K: int, N0: float, rho: float, kappa: float, g: float):
    """跑一个 (K,N0,rho,kappa,g) 组合，返回 evaluate_policy 的指标字典。"""
    N = num_units(K, N0)
    pol = EvenPolicy(rho, kappa, g)
    return evaluate_policy(
        pol, cfg, K, SPEED_KMH, METHOD,
        steps=STEPS, seed=SEED, freeze=True,
        override={"fixed_share": float(g), "num_units": N},
    )


def build_row(K: int, N0: float, rho: float, kappa: float, g: float,
              res: dict) -> dict:
    """把一个组合的结果整理成 regime.csv 的一行。"""
    return {
        "K": K,
        "N0": N0,
        "N": round(num_units(K, N0), 6),
        "rho_param": rho,
        "rho_phys": round(RHO_MIN + (RHO_MAX - RHO_MIN) * rho, 6),
        "kappa": kappa,
        "g": g,
        "reward": res["reward"],
        "s_se_net": res["s_se_net"],
        "s_se": res["s_se"],
        "uok_rate": res["uok_rate"],
        "s_se_ok": res["s_se_ok"],
        "fid": res["fid"],
        "violation": res["violation"],
        "min_sat": res["min_sat"],
        "delay_ms": res["delay_ms"],
        "success_prob": res["success_prob"],
        "common_rate": res["common_rate"],
        "infer_ms": res["infer_ms"],
    }


def summarize_cell(rows) -> dict:
    """对一个 (K,N0) 的 20 行做选参汇总。"""
    g0 = [r for r in rows if abs(float(r["g"])) < 1e-12]
    gp = [r for r in rows if float(r["g"]) > 1e-12]
    if len(g0) != len(RHOS) * len(KAPPAS) or len(gp) != len(RHOS) * len(KAPPAS) * (len(GS) - 1):
        raise RuntimeError(f"格子行数不对：g=0 {len(g0)} 行 / g>0 {len(gp)} 行")
    # (1) 按 reward 选参（任务书主口径）
    b0 = max(g0, key=lambda r: r["reward"])
    bp = max(gp, key=lambda r: r["reward"])
    gain = (bp["s_se_net"] - b0["s_se_net"]) / max(b0["s_se_net"], 1e-9) * 100.0
    # (2) 按 S-SE 选参（补充对照：纯吞吐视角下的收益上界）
    s0 = max(g0, key=lambda r: r["s_se_net"])
    sp = max(gp, key=lambda r: r["s_se_net"])
    gain_sse = (sp["s_se_net"] - s0["s_se_net"]) / max(s0["s_se_net"], 1e-9) * 100.0
    return {
        "K": b0["K"], "N0": b0["N0"], "N": b0["N"],
        "best_g0": b0, "best_gpos": bp, "sse_gain_pct": gain,
        "best_sse_g0": s0, "best_sse_gpos": sp, "sse_gain_pct_sseopt": gain_sse,
        "reward_gpos_win": bool(bp["reward"] > b0["reward"]),
    }


# ----------------------------------------------------------------------
# summary.md：主表 + 明细 + 自动汇总
# ----------------------------------------------------------------------
def _g(x: float) -> str:
    """g 的显示格式（两位小数；0.85 保留两位）。"""
    return f"{x:.2f}"


def write_summary_md(cells, n_rows: int, elapsed: float) -> str:
    lines = []
    lines.append("# 共享语义基座收益随负载 / 用户数变化（口径 v2）")
    lines.append("")
    lines.append(f"由 `scripts/regime_v2.py` 生成；逐组合原始数据见 `results/regime_v2/regime.csv`"
                 f"（{n_rows} 行）。下表中的每个数字都是脚本真实输出，未做任何手工修改。")
    lines.append("")
    lines.append(f"运行耗时 {elapsed:.1f} s。")
    lines.append("")
    lines.append("## 1. 口径与网格")
    lines.append("")
    lines.append("- **指标/奖励口径**：`metrics.mode = v2`、`reward.mode = v2`（修正后的 S-SE / 速率 / 奖励口径）。")
    lines.append(f"- **用户数** K ∈ {list(KS)}。")
    lines.append(f"- **业务量档位** N0 ∈ {list(N0S)}；每用户每时隙语义单元数 "
                 f"N = N0·(1 + 0.8·(K−1)/K)（与 `default.yaml` 的 `load_gain=0.8` 同式，"
                 f"N0=30 时 N=46.0/49.2/51.0/52.0，与默认配置逐值一致）。")
    lines.append(f"- **常数策略** EvenPolicy(ρ, κ, g)：ρ ∈ {list(RHOS)}（构造参数，物理 ρ = 0.05+0.85·ρ = "
                 f"0.135/0.305）、κ ∈ {list(KAPPAS)}、g ∈ {list(GS)}，共 20 组。")
    lines.append(f"- **评测**：`evaluate_policy(..., steps={STEPS}, seed={SEED}, freeze=True)`，"
                 f"v={SPEED_KMH:.0f} km/h、RSMA-Sem；g 经 `override={{'fixed_share': g, 'num_units': N}}` 外生固定；"
                 f"steps=30 = `episode_len`，即每格恰好 1 个完整 episode（同一 seed 的随机几何）。")
    lines.append("- **选参规则**：每个 (K,N0) 内，best g=0 = 4 组 g≡0 中 reward 最高者；"
                 "best g>0 = 16 组 g>0 中 reward 最高者。")
    lines.append("- **sse_gain_pct** = (best g>0 的 `s_se_net` − best g=0 的 `s_se_net`) / best g=0 的 `s_se_net` × 100%。")
    lines.append("")
    lines.append("## 2. 主表（每格一行；按 reward 选参）")
    lines.append("")
    lines.append("| K | N0 | best_g0_reward | best_gpos_g | best_gpos_reward | sse_gain_pct | uok_g0 | uok_gpos |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in cells:
        b0, bp = c["best_g0"], c["best_gpos"]
        lines.append(f"| {c['K']} | {int(c['N0'])} | {b0['reward']:.4f} | {_g(bp['g'])} | "
                     f"{bp['reward']:.4f} | {c['sse_gain_pct']:+.1f} | "
                     f"{b0['uok_rate']:.3f} | {bp['uok_rate']:.3f} |")
    lines.append("")
    lines.append("## 3. 选参明细（含 rho / kappa；sse 为 `s_se_net`）")
    lines.append("")
    lines.append("| K | N0 | N | g0_rho | g0_kappa | g0_reward | g0_sse | g0_uok | "
                 "gpos_g | gpos_rho | gpos_kappa | gpos_reward | gpos_sse | gpos_uok |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in cells:
        b0, bp = c["best_g0"], c["best_gpos"]
        lines.append(f"| {c['K']} | {int(c['N0'])} | {c['N']:.2f} | {b0['rho_param']:.2f} | "
                     f"{b0['kappa']:.2f} | {b0['reward']:.4f} | {b0['s_se_net']:.1f} | "
                     f"{b0['uok_rate']:.3f} | {_g(bp['g'])} | {bp['rho_param']:.2f} | "
                     f"{bp['kappa']:.2f} | {bp['reward']:.4f} | {bp['s_se_net']:.1f} | "
                     f"{bp['uok_rate']:.3f} |")
    lines.append("")
    lines.append("## 4. 补充：按 S-SE 选参的对照（纯吞吐视角的收益上界）")
    lines.append("")
    lines.append("| K | N0 | best_sse_g0 | arg_g0 (rho,kappa) | best_sse_gpos | arg_gpos (g,rho,kappa) | "
                 "sse_gain_pct_sseopt | uok_g0 | uok_gpos |")
    lines.append("|---:|---:|---:|---|---:|---|---:|---:|---:|")
    for c in cells:
        b0, bp = c["best_sse_g0"], c["best_sse_gpos"]
        lines.append(f"| {c['K']} | {int(c['N0'])} | {b0['s_se_net']:.1f} | "
                     f"({b0['rho_param']:.2f},{b0['kappa']:.2f}) | {bp['s_se_net']:.1f} | "
                     f"({_g(bp['g'])},{bp['rho_param']:.2f},{bp['kappa']:.2f}) | "
                     f"{c['sse_gain_pct_sseopt']:+.1f} | {b0['uok_rate']:.3f} | {bp['uok_rate']:.3f} |")
    lines.append("")
    lines.append("## 5. 自动汇总的关键事实")
    lines.append("")
    pos = [c for c in cells if c["sse_gain_pct"] > 0.0]
    neg = [c for c in cells if c["sse_gain_pct"] <= 0.0]
    rwin = [c for c in cells if c["reward_gpos_win"]]
    lines.append(f"- 主口径：{len(cells)} 个 (K,N0) 格中，best g>0 的 S-SE 高于 best g=0 的有 "
                 f"**{len(pos)}** 格，≤0 的有 **{len(neg)}** 格。")
    if pos:
        top = max(cells, key=lambda c: c["sse_gain_pct"])
        lines.append(f"- S-SE 增益最大：K={top['K']}, N0={int(top['N0'])}，"
                     f"{top['sse_gain_pct']:+.1f}%（g={_g(top['best_gpos']['g'])}，"
                     f"uok {top['best_g0']['uok_rate']:.3f} → {top['best_gpos']['uok_rate']:.3f}）。")
    lines.append(f"- 按 reward 选参时，g>0 的 best reward 真正超过 g=0 的格子有 **{len(rwin)}** 格："
                 + ("、".join(f"K={c['K']}/N0={int(c['N0'])}" for c in rwin) if rwin else "无") + "。")
    for K in KS:
        ks = [c for c in cells if c["K"] == K]
        posn = [int(c["N0"]) for c in ks if c["sse_gain_pct"] > 0.0]
        if posn:
            sub = [c for c in ks if c["sse_gain_pct"] > 0.0]
            lines.append(f"- K={K}：S-SE 正收益的 N0 = {posn}，"
                         f"区间 {min(c['sse_gain_pct'] for c in sub):+.1f}% ~ "
                         f"{max(c['sse_gain_pct'] for c in sub):+.1f}%（阈值 N0≈{min(posn)}）。")
        else:
            lines.append(f"- K={K}：所有 N0 均无 S-SE 正收益。")
    if pos:
        u0 = float(np.mean([c["best_g0"]["uok_rate"] for c in pos]))
        up = float(np.mean([c["best_gpos"]["uok_rate"] for c in pos]))
        drop = [c for c in pos if c["best_gpos"]["uok_rate"] < c["best_g0"]["uok_rate"]]
        lines.append(f"- 在 {len(pos)} 个正收益格中：uok 平均 {u0:.3f} → {up:.3f}，"
                     f"其中 {len(drop)}/{len(pos)} 格 uok 下降；"
                     f"正收益格的平均增益 {float(np.mean([c['sse_gain_pct'] for c in pos])):+.1f}%。")
    lines.append("")
    lines.append("## 6. regime.csv 列说明")
    lines.append("")
    lines.append("`K, N0, N, rho_param, rho_phys, kappa, g, reward, s_se_net, s_se, uok_rate, "
                 "s_se_ok, fid, violation, min_sat, delay_ms, success_prob, common_rate, infer_ms`："
                 "其中 `rho_param` 是 EvenPolicy 构造参数，`rho_phys=0.05+0.85·rho_param` 是环境里实际生效的公共流功率比例；"
                 "`s_se_net` 是论文口径 S-SE（分母恒 1 份 T）；`uok_rate` 是逐用户四条硬约束达标率。")
    lines.append("")
    text = "\n".join(lines)
    path = os.path.join(OUT_DIR, "summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


# ----------------------------------------------------------------------
# 附录诊断：公共流功率（物理 rho）敏感性
# ----------------------------------------------------------------------
def run_diag(cfg):
    """对 K=8、N0∈{100,200,300} 扫"物理 rho + kappa + g"，回答
    "共享基座的 S-SE 收益是否依赖公共流功率预算、阈值在哪"。

    注意：主表按任务书把 rho 当 EvenPolicy 构造参数（物理 = 0.05+0.85ρ）；
    本诊断反过来把目标**物理** rho 反解成构造参数，只作附录说明用。
    """
    rows = []
    for N0 in DIAG_N0S:
        # g=0：env 在 G=0 时强制 rho=0，物理 rho 不起作用，每个 kappa 只跑一次
        for kappa in DIAG_KAPPAS:
            res = eval_combo(cfg, DIAG_K, N0, rho_param_from_phys(0.1), kappa, 0.0)
            rows.append({"N0": N0, "rho_phys": 0.0, "kappa": kappa, "g": 0.0,
                         "reward": res["reward"], "s_se_net": res["s_se_net"],
                         "uok_rate": res["uok_rate"]})
        for rho_phys in DIAG_RHOS_PHYS:
            for kappa in DIAG_KAPPAS:
                for g in DIAG_GS:
                    if g == 0.0:
                        continue          # g=0 已单独跑（与 rho 无关）
                    res = eval_combo(cfg, DIAG_K, N0,
                                     rho_param_from_phys(rho_phys), kappa, g)
                    rows.append({"N0": N0, "rho_phys": rho_phys, "kappa": kappa,
                                 "g": g, "reward": res["reward"],
                                 "s_se_net": res["s_se_net"],
                                 "uok_rate": res["uok_rate"]})
    return rows


def write_diag_md(rows) -> str:
    lines = ["# 附录：共享基座收益对公共流功率（物理 rho）的敏感性（口径外诊断）", "",
             "> 非任务书指定网格，只用于解释主表：任务书把 rho 当 EvenPolicy 构造参数，"
             "其物理公共流功率只有 0.05+0.85ρ = 0.135/0.305。本附录把 rho 当**物理值**扫宽。", ""]
    lines += ["- 固定 K=8、v=50 km/h、RSMA-Sem、steps=30、seed=2000（与主表同协议）。",
              f"- 物理 rho ∈ {list(DIAG_RHOS_PHYS)}；kappa ∈ {list(DIAG_KAPPAS)}；"
              f"g ∈ {[g for g in DIAG_GS if g > 0]}；g=0 的 S-SE 与 rho 无关（env 强制 ρ=0），"
              "取各 kappa 的最大值作参照。",
              "- `sse_gain_vs_g0max` = (该 rho 下 best g>0 的 S-SE − 全局 best g=0 的 S-SE) / 全局 best g=0 的 S-SE。", ""]
    lines += ["| N0 | rho_phys | best_sse_gpos | arg_gpos (g,kappa) | sse_gain_vs_g0max | "
              "uok_gpos | best_reward_gpos | arg_reward (g,kappa) |",
              "|---:|---:|---:|---|---:|---:|---:|---|"]
    ref = {}
    for N0 in DIAG_N0S:
        sub0 = [r for r in rows if r["N0"] == N0 and r["g"] == 0.0]
        b0 = max(sub0, key=lambda r: r["s_se_net"])
        ref[N0] = b0
        lines.append(f"| {N0} | 0（g=0 参照） | {b0['s_se_net']:.1f} | kappa={b0['kappa']:.2f} | "
                     f"0.0 | {b0['uok_rate']:.3f} | {b0['reward']:.4f} | — |")
        for rho_phys in DIAG_RHOS_PHYS:
            sub = [r for r in rows if r["N0"] == N0
                   and abs(r["rho_phys"] - rho_phys) < 1e-12]
            bp = max(sub, key=lambda r: r["s_se_net"])
            br = max(sub, key=lambda r: r["reward"])
            gain = (bp["s_se_net"] - b0["s_se_net"]) / max(b0["s_se_net"], 1e-9) * 100.0
            lines.append(f"| {N0} | {rho_phys:.2f} | {bp['s_se_net']:.1f} | "
                         f"({_g(bp['g'])},{bp['kappa']:.2f}) | {gain:+.1f}% | "
                         f"{bp['uok_rate']:.3f} | {br['reward']:.4f} | "
                         f"({_g(br['g'])},{br['kappa']:.2f}) |")
    lines.append("")
    # 每个 N0 的最大正收益点，一句话
    for N0 in DIAG_N0S:
        sub = [r for r in rows if r["N0"] == N0 and r["g"] > 0]
        b0 = ref[N0]
        bp = max(sub, key=lambda r: r["s_se_net"])
        gain = (bp["s_se_net"] - b0["s_se_net"]) / max(b0["s_se_net"], 1e-9) * 100.0
        lines.append(f"- N0={N0}：best g>0（物理 rho={bp['rho_phys']:.2f}, g={_g(bp['g'])}, "
                     f"kappa={bp['kappa']:.2f}）S-SE {bp['s_se_net']:.0f} vs g=0 {b0['s_se_net']:.0f}"
                     f"（{gain:+.1f}%），uok {b0['uok_rate']:.3f} → {bp['uok_rate']:.3f}。")
    lines.append("")
    text = "\n".join(lines)
    path = os.path.join(OUT_DIR, "diag_rho.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="共享语义基座收益 vs (K, N0) 扫描（口径 v2）")
    ap.add_argument("--diag", action="store_true",
                    help="额外跑公共流功率（物理 rho）敏感性附录 → results/regime_v2/diag_rho.md")
    args = ap.parse_args()

    t_start = time.time()
    cfg = make_cfg()
    print(f"[regime_v2] metrics.mode={cfg['metrics']['mode']} "
          f"reward.mode={cfg['reward']['mode']} "
          f"(sse_ref_per_user={cfg['reward']['sse_ref_per_user_v2']:.0f})", flush=True)
    print(f"[regime_v2] K={list(KS)}  N0={list(N0S)}  "
          f"rho={list(RHOS)}  kappa={list(KAPPAS)}  g={list(GS)}", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    rows = []
    cells = []
    n_cells = len(KS) * len(N0S)
    idx = 0
    for K in KS:
        for N0 in N0S:
            idx += 1
            t_cell = time.time()
            cell_rows = []
            for rho in RHOS:
                for kappa in KAPPAS:
                    for g in GS:
                        res = eval_combo(cfg, K, N0, rho, kappa, g)
                        row = build_row(K, N0, rho, kappa, g, res)
                        rows.append(row)
                        cell_rows.append(row)
            cell = summarize_cell(cell_rows)
            cells.append(cell)
            # 每个 (K,N0) 完成就落一次盘：中途崩溃也留得住已跑数据
            write_rows_csv(os.path.join(OUT_DIR, "regime.csv"), rows)
            b0, bp = cell["best_g0"], cell["best_gpos"]
            print(f"[{idx:02d}/{n_cells}] K={K:2d} N0={N0:3d} N={cell['N']:6.1f} | "
                  f"g0: r={b0['reward']:.4f} sse={b0['s_se_net']:.0f} uok={b0['uok_rate']:.3f} "
                  f"(rho={b0['rho_param']:.2f},kap={b0['kappa']:.2f}) | "
                  f"g>0: g={_g(bp['g'])} r={bp['reward']:.4f} sse={bp['s_se_net']:.0f} "
                  f"uok={bp['uok_rate']:.3f} (rho={bp['rho_param']:.2f},kap={bp['kappa']:.2f}) | "
                  f"dSSE={cell['sse_gain_pct']:+.1f}% | {time.time() - t_cell:.1f}s",
                  flush=True)

    elapsed = time.time() - t_start
    md_path = write_summary_md(cells, len(rows), elapsed)
    print(f"[regime_v2] 完成：{len(rows)} 行，{elapsed:.1f} s", flush=True)
    print(f"[regime_v2] 落盘 → {os.path.join(OUT_DIR, 'regime.csv')}", flush=True)
    print(f"[regime_v2] 落盘 → {md_path}", flush=True)
    if args.diag:
        t_diag = time.time()
        diag_rows = run_diag(cfg)
        diag_path = write_diag_md(diag_rows)
        print(f"[regime_v2][diag] 附录完成：{len(diag_rows)} 行，"
              f"{time.time() - t_diag:.1f} s → {diag_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
