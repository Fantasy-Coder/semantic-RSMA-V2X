"""
  zz_dd_ep2.py —— 直接调用 runner.train_ddpg，逐 episode 看它的记录
---------------------------------------------------------------------
zz_dd_ep.py 手工复刻的训练循环表现正常（rew 0.3~0.6），但 train.py 里
同样的流程每 1000 步打出来的 ep_ret 却反复出现 0.000。两者差异只有
warmup（500 vs 1000）与 buffer 上限，故直接调 train_ddpg 本身，
把它记录的 hist["ep_ret"] 全序列打出来，确认是"记录侧"问题还是真的崩。

用法（在 code/ 下）：
    python scripts/diag/zz_dd_ep2.py --K 8 --max-min 5
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, CODE_DIR)

from src import RSMAV2XEnv, build_agent, build_cfg_from_args, get_parser
from src.runner import train_ddpg


def parse_args():
    ap = get_parser("train_ddpg 记录核查")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--speed", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-min", type=float, default=5.0)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = build_cfg_from_args(args)
    env = RSMAV2XEnv(cfg, seed=args.seed)
    obs = env.reset(args.K, args.speed)
    ag = build_agent("ddpg", obs.size, env.act_dim, cfg, seed=args.seed)
    hist = train_ddpg(ag, env, cfg, args.K, args.speed,
                      max_seconds=args.max_min * 60.0)
    er = np.asarray(hist["ep_ret"], dtype=float)
    st = np.asarray(hist["step"], dtype=float)
    print(f"episodes={len(er)}  steps={hist['actual_steps']}")
    print(f"ep_ret: mean={er.mean():.4f} std={er.std():.4f} min={er.min():.4f} max={er.max():.4f}")
    n0 = int(np.sum(np.abs(er) < 1e-9))
    print(f"ep_ret 恰为 0 的 episode 数 = {n0} / {len(er)}")
    # 分四段看趋势（前 1/4 → 后 1/4）
    q = max(len(er) // 4, 1)
    for i in range(4):
        seg = er[i * q:(i + 1) * q]
        if seg.size:
            print(f"  Q{i + 1}: step {st[i * q]:.0f}~  mean {seg.mean():+.4f}")
    print("\n逐 episode：")
    for i in range(len(er)):
        print(f"  ep{i:4d} step={st[i]:7.0f} ret={er[i]:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
