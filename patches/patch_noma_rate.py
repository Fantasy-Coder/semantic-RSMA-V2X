# -*- coding: utf-8 -*-
"""
patch_noma_rate.py v2 —— 一次性落地三项口径修复
================================================================================
改动清单（幂等，每文件独立标记，重复运行自动跳过）：
  §1 src/rsma.py           noma_sinr 干扰改按受害用户信道衰减：Σ_j p_j·γ0_k
  §2 src/env.py            · StepInfo 新增 rate_sem（约束④口径谱效）
                           · user_ok 增加第四条硬约束 rate_sem ≥ min_rate
                           · NOMA 链路改全带宽口径（_block 传 ones）
                           · 构造器 bit_rate=rate_priv（修复跨方法失真）
                           · docstring "三条硬约束" → "四条"
  §3 src/baselines.py      SNRGreedy ρ 穷举的 r_c_k 补外块主项（与 env 同口径）
  §4 src/runner.py         evaluate_policy 增补 8 个输出指标列
  §5 scripts/smoke_test.py 过时字段 s_se_raw → s_se

安全机制：
  · 锚点必须唯一命中（strip 全等 / 前缀匹配），否则退出且不写盘；
  · 每文件改完 ast.parse 语法自检，通过才写盘（单文件原子）；
  · 读写均 newline=""，保持原 EOL 风格。
"""
import ast
import os
import sys
from pathlib import Path

# 锚定在 patches/ 的上一级（仓库根），不再写死绝对路径
ROOT = str(Path(__file__).resolve().parents[1] / "code")
PATCHED = []


def die(msg):
    print("[失败] " + msg)
    sys.exit(1)


def load(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        raw = f.read()
    eol = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.split(eol)
    if any(("\r" in ln) or ("\n" in ln) for ln in lines):
        die(os.path.basename(path) + ": 存在混合换行符，中止")
    return lines, eol


def save(path, lines, eol):
    raw = eol.join(lines)
    try:
        ast.parse(raw)
    except SyntaxError as exc:
        die(os.path.basename(path) + ": 语法自检失败（不写盘）-> " + str(exc))
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(raw)


def find_eq(lines, text, tag):
    """strip 后整行全等匹配，要求唯一命中。"""
    hits = [i for i, ln in enumerate(lines) if ln.strip() == text.strip()]
    if len(hits) != 1:
        die("锚点[%s] 命中 %d 次（需唯一）：%s" % (tag, len(hits), text.strip()[:60]))
    return hits[0]


def find_pre(lines, text, tag):
    """strip 后前缀匹配，要求唯一命中（容忍行尾注释）。"""
    hits = [i for i, ln in enumerate(lines) if ln.strip().startswith(text.strip())]
    if len(hits) != 1:
        die("前缀锚点[%s] 命中 %d 次（需唯一）：%s" % (tag, len(hits), text.strip()[:60]))
    return hits[0]


# ---------------------------------------------------------------------------
# §1 rsma.py —— NOMA 干扰按受害用户信道衰减
# ---------------------------------------------------------------------------
def patch_rsma():
    p = os.path.join(ROOT, "src", "rsma.py")
    lines, eol = load(p)
    if any("np.sum(p[stronger])) * g[k]" in ln for ln in lines):
        print("[跳过] src/rsma.py 已是补丁状态")
        return
    i = find_eq(lines,
                "inter = float(np.sum(p[stronger] * g[stronger])) if len(stronger) else 0.0",
                "noma_sinr 干扰项")
    lines[i:i + 1] = [
        "        # 下行同源广播：强用户 j 的信号到达受害用户 k 处，经历的是",
        "        # k 自己的信道衰减 g[k]（单位功率 SNR），故 k 受到的干扰",
        "        # 功率 = Σ_j p_j · g[k]，即按 p[stronger] 求和后统一乘 g[k]。",
        "        inter = float(np.sum(p[stronger])) * g[k] if len(stronger) else 0.0",
    ]
    save(p, lines, eol)
    PATCHED.append("src/rsma.py")
    print("[OK] src/rsma.py：NOMA 干扰改按受害用户信道衰减（Σ_j p_j·γ0_k）")


# ---------------------------------------------------------------------------
# §2 env.py —— rate_sem 字段 + 第四条硬约束 + NOMA 全带宽 + bit_rate 修复
# 子编辑全部按内容锚点定位（与行号无关），仅末尾统一写盘。
# ---------------------------------------------------------------------------
def patch_env():
    p = os.path.join(ROOT, "src", "env.py")
    lines, eol = load(p)
    if any(ln.strip().startswith("rate_ok = rate_sem") for ln in lines):
        print("[跳过] src/env.py 已是补丁状态")
        return

    # --- (i) 构造器：bit_rate 失真修复 + 新增 rate_sem 实参 ---
    i = find_pre(lines,
                 "bit_rate=self.sem.bit_rate_bps_hz(self._to_band(sinr_p, b_p), b_p),",
                 "构造器 bit_rate")
    lines[i:i + 1] = [
        "            bit_rate=rate_priv,   # 逐方法正确链路谱效（RSMA/OMA=私有块, NOMA=全带宽）",
        "            rate_sem=rate_sem,   # 约束④口径谱效（user_ok 第四条硬约束用）",
    ]

    # --- (f) user_ok 增加第四条硬约束 ---
    i = find_eq(lines, "user_ok = (sat >= 1.0 - 1e-6) & delay_ok & rel_ok", "user_ok 判定")
    lines[i:i + 1] = [
        "        # 约束④：语义频谱效率（私有块 + RSMA 公共流加成）≥ min_rate。",
        "        # rate_sem 口径见各方法分支（NOMA 为全带宽 log2(1+γ_k)）。",
        "        rate_ok = rate_sem >= self.min_rate - 1e-9",
        "        user_ok = (sat >= 1.0 - 1e-6) & delay_ok & rel_ok & rate_ok",
    ]

    # --- (e) OMA 分支：定义 rate_priv / rate_sem ---
    i = find_eq(lines, "sinr_p = oma_sinr(snr0, p_p)", "OMA sinr")
    if lines[i + 1].strip() != "owed, fid, psuc, t_tx, t_enc = self._block(kappa, sinr_p, b_p, p_comp)":
        die("env.py: OMA _block 行与预期不符")
    lines[i + 2:i + 2] = [
        "            rate_priv = self.sem.bit_rate_bps_hz(self._to_band(sinr_p, b_p), b_p)",
        "            rate_sem = rate_priv",
    ]

    # --- (d1) NOMA 分支：_block 传 ones（全带宽口径）+ 定义 rate_priv / rate_sem ---
    i = find_eq(lines, "sinr_p = noma_sinr(snr0, p_p)", "NOMA sinr")
    if lines[i + 1].strip() != "owed, fid, psuc, t_tx, t_enc = self._block(kappa, sinr_p, b_p, p_comp)":
        die("env.py: NOMA _block 行与预期不符")
    lines[i + 1:i + 2] = [
        "            # NOMA 链路按全带宽 b_k=1 计算：γ 已是整块频谱上的 SINR，",
        "            # 传 ones 避免 _block 再做 w_k 折算（与 rsma.noma_sinr 口径",
        "            # 一致；资源记账 used_res 仍按名义份额 w，不矛盾）。",
        "            owed, fid, psuc, t_tx, t_enc = self._block(",
        "                kappa, sinr_p, np.ones_like(b_p), p_comp)",
        "            rate_priv = np.log2(1.0 + np.maximum(sinr_p, 1e-12))",
        "            rate_sem = rate_priv",
    ]

    # --- (d2) NOMA 分支注释更新 ---
    i = find_eq(lines, "# 弱用户在 SIC 前承受强用户全功率干扰；SINR 为全带宽口径，", "NOMA 注释1")
    if lines[i + 1].strip() != "# 再经 _block 按 w_k 折算（与其他方法同一评价框架）。":
        die("env.py: NOMA 注释第 2 行与预期不符")
    lines[i:i + 2] = [
        "            # 弱用户在 SIC 前承受强用户干扰，干扰功率按受害用户 k 自己",
        "            # 的信道衰减计算（见 rsma.noma_sinr：Σ_j p_j·γ0_k）；SINR 为全带宽口径。",
    ]

    # --- (c) RSMA 公共流开启时：rate_sem = 私有 + 公共组播谱效 ---
    i = find_pre(lines, "r_c = float(np.min(r_c_k))", "R_c")
    lines[i + 1:i + 1] = [
        "                # 约束④口径谱效：私有块谱效 + 公共流组播谱效（逐用户）",
        "                rate_sem = rate_priv + r_c_k",
    ]

    # --- (b) RSMA 私有块后：定义 rate_priv / rate_sem（公共关时保持该值）---
    i = find_pre(lines, "owed_p, fid_p, psuc_p, t_tx_p, t_enc_p = self._block(", "私有块 _block")
    if lines[i + 1].strip() != "kappa, sinr_p, b_p, p_comp)":
        die("env.py: 私有块 _block 续行与预期不符")
    lines[i + 2:i + 2] = [
        "            rate_priv = self.sem.bit_rate_bps_hz(self._to_band(sinr_p, b_p), b_p)",
        "            rate_sem = rate_priv",
    ]

    # --- (h) StepInfo 新增 rate_sem 字段 ---
    i = find_eq(lines, "bit_rate: np.ndarray = field(default_factory=lambda: np.zeros(0))",
                "StepInfo.bit_rate")
    lines[i + 1:i + 1] = [
        "    rate_sem: np.ndarray = field(default_factory=lambda: np.zeros(0))  # 约束④口径谱效",
    ]

    # --- (a) docstring：三条硬约束 → 四条 ---
    i = find_eq(lines, "要想让某个用户合格，必须同时满足三条硬约束：", "docstring 锚")
    j = find_eq(lines, "三条逐用户判定，达标用户记为 user_ok=True。", "docstring 末行")
    if j != i + 5:
        die("env.py: docstring 结构与预期不符（锚=%d, 末行=%d）" % (i, j))
    lines[i] = "        要想让某个用户合格，必须同时满足四条硬约束："
    lines[j:j] = ["         (4) 谱效：   语义频谱效率（私有块+公共流加成）≥ min_rate。"]
    lines[j + 1] = "        四条逐用户判定，达标用户记为 user_ok=True。"

    save(p, lines, eol)
    PATCHED.append("src/env.py")
    print("[OK] src/env.py：rate_sem 字段 + 第四条硬约束 + NOMA 全带宽 + bit_rate 修复")


# ---------------------------------------------------------------------------
# §3 baselines.py —— ρ 穷举的公共流谱效补外块主项
# ---------------------------------------------------------------------------
def patch_baselines():
    p = os.path.join(ROOT, "src", "baselines.py")
    lines, eol = load(p)
    if any("(1.0 - w) * np.log2(1.0 + p_c * snr0)" in ln for ln in lines):
        print("[跳过] src/baselines.py 已是补丁状态")
        return
    i = find_pre(lines, "r_c_k = w * np.log2(1.0 + g_c)", "r_c_k")
    lines[i:i + 1] = [
        "            # 与 env 公共流账目同口径：r_c_k = w·log2(1+γ_in) + (1-w)·log2(1+p_c·γ0)",
        "            # （自有块 + 外块两份贡献；组播速率 r_c = min_k r_c_k）",
        "            r_c_k = (w * np.log2(1.0 + g_c)",
        "                     + (1.0 - w) * np.log2(1.0 + p_c * snr0))",
    ]
    save(p, lines, eol)
    PATCHED.append("src/baselines.py")
    print("[OK] src/baselines.py：ρ 穷举的 r_c_k 补外块主项（与 env 同口径）")


# ---------------------------------------------------------------------------
# §4 runner.py —— evaluate_policy 增补 8 个指标列
# ---------------------------------------------------------------------------
def patch_runner():
    p = os.path.join(ROOT, "src", "runner.py")
    lines, eol = load(p)
    if any('"uok_rate"' in ln for ln in lines):
        print("[跳过] src/runner.py 已是补丁状态")
        return
    i = find_eq(lines, "sem, viol, delay, succ, sse, rew, lat = [], [], [], [], [], [], []", "累积列表")
    lines[i + 1:i + 1] = [
        "    uok, sseok, fidm, crate = [], [], [], []     # user_ok / s_se_ok / 保真度 / 公共流速率",
        "    minsat, jain, psmin, dmax = [], [], [], []   # 最差满意度 / Jain / 最差 psuc / 最大时延",
    ]
    i = find_eq(lines, "rew.append(r)", "rew.append")
    lines[i + 1:i + 1] = [
        "        sat = np.asarray(info.satisfaction, dtype=float)",
        "        uok.append(float(np.mean(info.user_ok)))",
        "        sseok.append(float(info.s_se_ok))",
        "        fidm.append(float(np.mean(info.fidelity)))",
        "        crate.append(float(info.common_rate))",
        "        minsat.append(float(np.min(sat)))",
        "        jain.append(float(sat.sum() ** 2 / max(len(sat) * (sat ** 2).sum(), 1e-9)))",
        "        psmin.append(float(np.min(info.success_prob)))",
        "        dmax.append(float(np.max(info.delay_ms)))",
    ]
    i = find_eq(lines, '"infer_ms": float(np.mean(lat)),', "infer_ms 键")
    lines[i:i] = [
        '        "uok_rate": float(np.mean(uok)),       # 逐用户四条硬约束达标率',
        '        "s_se_ok": float(np.mean(sseok)),      # S-SE 达标口径（标量）',
        '        "fid": float(np.mean(fidm)),            # 平均语义保真度',
        '        "common_rate": float(np.mean(crate)),   # 平均公共流组播速率',
        '        "min_sat": float(np.mean(minsat)),      # 最差用户满意度',
        '        "jain": float(np.mean(jain)),           # Jain 公平指数',
        '        "psuc_min": float(np.mean(psmin)),      # 最差解码成功概率',
        '        "delay_max_ms": float(np.mean(dmax)),   # 最大时延（ms）',
    ]
    save(p, lines, eol)
    PATCHED.append("src/runner.py")
    print("[OK] src/runner.py：evaluate_policy 增补 8 个指标列")


# ---------------------------------------------------------------------------
# §5 smoke_test.py —— 过时字段名替换
# ---------------------------------------------------------------------------
def patch_smoke():
    p = os.path.join(ROOT, "scripts", "smoke_test.py")
    lines, eol = load(p)
    raw = eol.join(lines)
    if "s_se_raw" not in raw:
        print("[跳过] scripts/smoke_test.py 已是补丁状态")
        return
    n = raw.count("info.s_se_raw")
    raw = raw.replace("info.s_se_raw", "info.s_se")
    try:
        ast.parse(raw)
    except SyntaxError as exc:
        die("smoke_test.py: 语法自检失败（不写盘）-> " + str(exc))
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(raw)
    PATCHED.append("scripts/smoke_test.py")
    print("[OK] scripts/smoke_test.py：s_se_raw -> s_se（%d 处）" % n)


def main():
    print("=" * 70)
    print("patch_noma_rate v2 开始执行")
    print("=" * 70)
    patch_rsma()
    patch_env()
    patch_baselines()
    patch_runner()
    patch_smoke()
    print("-" * 70)
    if PATCHED:
        print("本次修改 %d 个文件：%s" % (len(PATCHED), ", ".join(PATCHED)))
        print("建议接着运行：python scripts/smoke_test.py 与 regression_test.py")
    else:
        print("所有文件均已是补丁状态，无改动。")


if __name__ == "__main__":
    main()
