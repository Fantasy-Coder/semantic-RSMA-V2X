"""修 off-by-one 后的三点验证（一次性脚本，结论落 docs）。

1) legacy 口径逐位不变：同一动作，decode 结果与历史公式一致；
2) last 口径：a[2+3K] 控 g，a[1+3K] 只控 w 末位；
3) dd_sca._decode_free 的 w 切片疑似写成 3+2K（应为 3K+2），实测它给出几维 w。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.env import RSMAV2XEnv, _sigmoid          # noqa: E402


def load_dd_sca():
    p = ROOT / "scripts" / "dd_sca.py"
    spec = importlib.util.spec_from_file_location("dd_sca_mod", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["dd_sca_mod"] = m
    spec.loader.exec_module(m)
    return m


def main() -> int:
    with open(ROOT / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    K = 8
    rng = np.random.default_rng(0)

    # ---------- 1/2) legacy vs last ----------
    e_leg = RSMAV2XEnv(cfg); e_leg.reset(K, 50.0)
    cfg2 = dict(cfg); cfg2["rl"] = dict(cfg["rl"]); cfg2["rl"]["g_dim_mode"] = "last"
    e_fix = RSMAV2XEnv(cfg2); e_fix.reset(K, 50.0)

    print(f"K={K}  act_dim={e_leg.act_dim}  g_index legacy={e_leg.g_index} last={e_fix.g_index}")
    a = rng.uniform(-1.5, 1.5, e_leg.act_dim)
    d_leg = e_leg.decode_action(a)
    d_fix = e_fix.decode_action(a)
    print("legacy g_s=%.6f  (expect sigmoid(a[%d])) %.6f"
          % (d_leg["g_s"], 1 + 3 * K,
             e_leg.g_min + (e_leg.g_max - e_leg.g_min) * _sigmoid(a[1 + 3 * K])))
    print("last   g_s=%.6f  (expect sigmoid(a[%d])) %.6f"
          % (d_fix["g_s"], 2 + 3 * K,
             e_fix.g_min + (e_fix.g_max - e_fix.g_min) * _sigmoid(a[2 + 3 * K])))
    print("last 的 w 与 legacy 的 w 是否相同（a[1+3K] 现在只进 w）:",
          np.allclose(d_leg["w"], d_fix["w"]))

    # 只搅动末位：legacy 应该 g 变、w 不变；last 应该 w 变、g 不变
    b = a.copy(); b[2 + 3 * K] += 1.0
    dl, df = e_leg.decode_action(b), e_fix.decode_action(b)
    print("搅 a[2+3K]: legacy Δg=%.6f Δw_max=%.2e | last Δg=%.6f Δw_max=%.6f"
          % (abs(dl["g_s"] - d_leg["g_s"]), np.max(np.abs(dl["w"] - d_leg["w"])),
             abs(df["g_s"] - d_fix["g_s"]), np.max(np.abs(df["w"] - d_fix["w"]))))
    c = a.copy(); c[1 + 3 * K] += 1.0
    dl2, df2 = e_leg.decode_action(c), e_fix.decode_action(c)
    print("搅 a[1+3K]: legacy Δg=%.6f Δw_max=%.6f | last Δg=%.6f Δw_max=%.6f"
          % (abs(dl2["g_s"] - d_leg["g_s"]), np.max(np.abs(dl2["w"] - d_leg["w"])),
             abs(df2["g_s"] - d_fix["g_s"]), np.max(np.abs(df2["w"] - d_fix["w"]))))

    # ---------- 3) _decode_free ----------
    m = load_dd_sca()
    af = m._act_from_par_free(e_leg, 0.4, 0.6, 0.65,
                              np.full(K, 0.6), np.full(K, 1.0 / K),
                              np.full(K, 1.0 / K))
    print("\n_act_from_par_free: len=%d  (act_dim+1=%d)  g 槽=%d"
          % (af.size, e_leg.act_dim + 1, 3 * K + 2))
    dfree = m._decode_free(e_leg, af)
    print("_decode_free 给出的 w: shape=%s  sum=%.6f  值=%s"
          % (np.shape(dfree["w"]), float(np.sum(dfree["w"])),
             np.array2string(np.atleast_1d(dfree["w"]), precision=4)))
    print("目标 w 应为 K 维、Σ=1.0；若 shape=(1,) 且 Σ>1，则带宽记账被放大，"
          "历史 free 口径（1.1009）不可用。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
