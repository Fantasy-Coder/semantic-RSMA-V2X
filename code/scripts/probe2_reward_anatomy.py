"""probe2：确认三件事
1) sse_rel 是否在所有动作下都饱和（s_se_net ≥ sse_ref·1.5）
2) a[26] 是否为死维（decode_action 根本不读）
3) 奖励的"信息量"到底在哪：把 w_sse 置 0 后 rank 是否改变
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import RSMAV2XEnv, build_cfg_from_args, get_parser  # noqa

ap = get_parser("probe2")
ap.add_argument("--K", type=int, default=8)
ap.add_argument("--speed", type=float, default=50.0)
args = ap.parse_args()
cfg = build_cfg_from_args(args)

env = RSMAV2XEnv(cfg, seed=2000)
env.reset(args.K, args.speed)
env.t = 0
env._apply_traj(0)
rng = np.random.default_rng(1)
K = args.K
sse_ref = float((cfg.get("reward", {}) or {}).get("sse_ref_per_user", 8.75)) * K
print("sse_ref = %.2f  →  饱和阈值 s_se_net ≥ %.2f" % (sse_ref, 1.5 * sse_ref))
S = []
for _ in range(400):
    S.append(float(env.evaluate(rng.uniform(-2, 2, env.act_dim)).s_se_net))
S = np.array(S)
print("随机动作 s_se_net: min %.1f  p05 %.1f  median %.1f  max %.1f"
      % (S.min(), np.percentile(S, 5), np.median(S), S.max()))
print("其中 < 1.5·sse_ref 的比例: %.3f" % float(np.mean(S < 1.5 * sse_ref)))

# 死维检查
a0 = np.zeros(env.act_dim)
r0 = float(env.evaluate(a0).reward)
for idx in (25, 26):
    vals = []
    for x in (-6.0, -3.0, 0.0, 3.0, 6.0):
        a = a0.copy(); a[idx] = x
        vals.append(float(env.evaluate(a).reward))
    print("a[%d] 扫 [-6..6] 的 reward: %s  极差 %.8f"
          % (idx, " ".join("%.4f" % v for v in vals), max(vals) - min(vals)))
par = env.decode_action(np.r_[np.zeros(25), 0.0, 3.0])
par2 = env.decode_action(np.r_[np.zeros(25), 0.0, -3.0])
print("只改 a[26]=±3 → g_s %.4f vs %.4f（应相同）" % (par["g_s"], par2["g_s"]))

# 关掉 sse 项，看 rank 是否变
def rank_of(cf):
    e = RSMAV2XEnv(cf, seed=2000); e.reset(K, args.speed); e.t = 0; e._apply_traj(0)
    rr = np.random.default_rng(7)
    out = []
    for _ in range(400):
        a = rr.uniform(-2, 2, e.act_dim)
        inf = e.evaluate(a)
        out.append((float(inf.reward), float(inf.ok_rate), float(inf.violation)))
    return np.array(out)
cfg2 = dict(cfg); cfg2["reward"] = dict(cfg.get("reward", {}) or {}); cfg2["reward"]["w_sse"] = 0.0
A = rank_of(cfg); B = rank_of(cfg2)
print("\nw_sse=0.40 与 w_sse=0 的逐样本 reward 差: max %.6f" % float(np.max(np.abs(A[:, 0] - B[:, 0]))))
print("Spearman 秩相关: %.6f" % float(np.corrcoef(np.argsort(np.argsort(A[:, 0])),
                                                   np.argsort(np.argsort(B[:, 0])))[0, 1]))
print("ok_rate 不同取值:", np.unique(A[:, 1]))
