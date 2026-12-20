# -*- coding: utf-8 -*-
"""v2x_f_from_pg.py —— 把 Zhao 2024 概率图的 l(E) 推导成 f(ρ)，并与手设 f(ρ) 对照。

做法：
  1. 取 Zhao 2024 的轮次省略比 q1..qN，E_n 递归 (19)，l(E) 分段线性 (20)（见 v2x_pg_repro.py）。
  2. 定义语义压缩比 ρ := 1 − E/M（保留的关系占比；ρ=1 不压缩，ρ=0.25 省略 75% 关系）。
  3. 选 q 使断点 = Zhao 2025 f(ρ) 的断点 {0.7, 0.4, 0.25}：
       q1 = 0.3  → E1/M = .3 → ρ1=.7
       q2 = .3/.7= 3/7 → E2/M=.3 → ρ2=.4
       q3 = .15/.4 = .375 → E3/M=.15 → ρ3=.25
  4. 归一化 f_PG(ρ) := 1 + l(E(ρ))/l(E1)（f(1)=1，f(.7)=2）；逐段线性，输出断点/斜率/值。
  5. 与手设 f (C=(1,.7,.4,.25), A=(-1,-3,-6)) 比较斜率形状。
  6. 输出可直接喂给 `v2x_sens_shape.py --a` 的"斜率幅值"串。
"""
from __future__ import annotations

import json
import os

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(CODE, "results", "v2x_f_from_pg")


def e_rounds(q, M=1.0):
    out, rem = [], float(M)
    for qi in q:
        e = rem * qi; out.append(e); rem -= e
    return np.array(out)


def l_of_E(E, q, M=1.0):
    Es = e_rounds(q, M); l = 0.0; cum = 0.0; prev = 1.0
    for En, qn in zip(Es, q):
        if E <= cum + En + 1e-12:
            return l + (E - cum) * prev / qn
        l += En * prev / qn; cum += En; prev = En
    return l


def main():
    os.makedirs(OUT, exist_ok=True)
    q = (0.3, 3.0 / 7.0, 0.375)
    Es = e_rounds(q)
    S = np.cumsum(Es)                       # E 断点 (M=1)
    rho_breaks = 1.0 - S                     # -> .7,.4,.25
    l1 = l_of_E(Es[0], q)                    # = E1/q1 = 1
    # 逐段斜率 d f/dρ = -(M/l1) * (E_{n-1}/q_n), E_0 = 1
    slopes = [-(1.0 / l1) * (1.0 / q[0])]
    prev = Es[0]
    for n in range(1, len(q)):
        slopes.append(-(1.0 / l1) * (prev / q[n]))
        prev = Es[n]
    # f 值：f(1)=1; f(ρ_n) 累计
    vals = {}
    prev_val = 1.0; prev_r = 1.0
    print("== PG-derived f(rho) (rho = 1 - E/M, q = (0.3, 3/7, 0.375)) ==")
    print("  breakpoints rho:", [round(r, 4) for r in rho_breaks])
    print("  f values:      ", end=" ")
    fvals = [1.0]
    for i, rb in enumerate(rho_breaks):
        prev_val = prev_val + slopes[i] * (rb - prev_r)
        fvals.append(prev_val); prev_r = rb
    print([round(v, 4) for v in fvals])
    print("  slopes:        ", [round(s, 4) for s in slopes])
    print("== hand-set f (Zhao 2025 parameterization) ==")
    print("  breakpoints rho: [1.0, 0.7, 0.4, 0.25]")
    print("  f values:       [1.0, 1.3, 2.2, 3.1]")
    print("  slopes:         [-1.0, -3.0, -6.0]")
    print("=> shape differs: PG-derived is steep-first-then-flat; hand-set is flat-first-then-steep.")

    # l(E) 的逐段斜率（原样）
    l_slopes = [1.0 / q[0]] + [Es[i - 1] / q[i] for i in range(1, len(q))]
    res = {"q": list(q), "E_n": Es.tolist(), "S_n": S.tolist(),
           "rho_breakpoints": rho_breaks.tolist(), "rho_prime": [1.0, 0.7, 0.4, 0.25],
           "f_pg_values": fvals, "f_pg_slopes": slopes,
           "f_hand_values": [1.0, 1.3, 2.2, 3.1], "f_hand_slopes": [-1.0, -3.0, -6.0],
           "l_slopes": l_slopes,
           "a_arg_for_sens_shape": ",".join(f"{abs(s):.6f}" for s in slopes)}
    with open(os.path.join(OUT, "f_from_pg.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("\n[a] CLI for sens_shape:", res["a_arg_for_sens_shape"])


if __name__ == "__main__":
    main()
