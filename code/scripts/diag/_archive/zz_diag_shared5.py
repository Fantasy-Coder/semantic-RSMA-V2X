"""临时诊断：g_s>0 时，RSMA 关/开公共流 与 "不按基座收缩私有包" 的四种组合。

目的：判断 "g_s>0 但关公共流 ⇒ 全灭" 是否是"私有包按 N−G 收缩却无基座补位"
这一失败机制的必然结果（若是，它就是论文里可以直接讲的结构性风险）。
"""
import os
import sys

import numpy as np

import _bootstrap  # noqa: F401  (把 code/ 放进 sys.path 并切工作目录)
from src import RSMAV2XEnv, load_config

cfg = load_config()
env = RSMAV2XEnv(cfg, seed=0)


def run(g, pcw, common, no_split=False, K=8, seeds=4, steps=60):
    rows = []
    for s in range(seeds):
        env.seed = 1000 + s
        ov = {"shared_ratio": g, "common_block_share": (1.0 / K) if common else 0.0}
        if no_split:
            ov["no_split_fail"] = True
        env.reset(K, speed_kmh=50, override=ov)
        env.public_weight = pcw
        a = np.zeros(env.act_dim)
        for _ in range(steps):
            _, _, done, info = env.step(a, method="RSMA-Sem")
            rows.append((info.s_se_net, float(np.mean(info.user_ok)),
                         float(np.mean(info.satisfaction)), float(np.mean(info.fidelity))))
            if done:
                break
    m = np.mean(np.array(rows), axis=0)
    return m


print(f"N={env.num_units}")
for g in (0.0, 0.25, 0.5):
    for no_split in (False, True):
        for common, pcw in ((True, 0.4), (False, 0.0)):
            sse, uok, sat, fid = run(g, pcw, common, no_split)
            tag = ("no-split" if no_split else "split") + ("/common" if common else "/nocommon")
            print(f"g={g:.2f} {tag:16s} sse={sse:10.1f} uok={uok:5.3f} sat={sat:5.3f} fid={fid:5.3f}")
