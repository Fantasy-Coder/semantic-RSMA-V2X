# -*- coding: utf-8 -*-
"""g_s × 公共流功率份额 的二维扫描（RSMA-Sem / OMA-Sem, K=8）。

要点：
  · rsma_on 由 env.b_c_share（= resource.common_block_share）控制，reset 后
    默认 1/K > 0；要关掉必须 override common_block_share=0。
  · 生产语义：关公共流 ⇒ g_s 生效值归零（基座无处承载，切功率给公共流等于白扔），
    所以本脚本里 "g>0 且关公共流" 与 "g=0 关公共流" 完全等价。
  · NOMA/OMA 没有公共流，g_s 同样被归零（只能自己搬满 N 个）。

★ 口径（2026-12-18 重写）：g 用 override={"fixed_share": g}（`shared_ratio`
  只给配置默认值，当作 override 已失效）；public_weight 必须在 reset 之后赋值；
  s_se_net 为 S-SE 主指标，"ok" 列读 info.ok_rate（逐用户达标率）。
"""
import _bootstrap  # noqa: F401  (把 code/ 放进 sys.path 并切工作目录)
import numpy as np
from src.env import RSMAV2XEnv
from src.config import load_config

M_R, M_O = RSMAV2XEnv.METHOD_RSMA_SEM, RSMAV2XEnv.METHOD_OMA_SEM


def run(g, method, pcw, K=8, seeds=4, steps=60, speed=50, common=True):
    env = RSMAV2XEnv(load_config("configs/default.yaml"), seed=0)
    acc = dict(sse=0.0, ok=0.0, sat=0.0, fid=0.0, rc=0.0, rew=0.0, G=0.0)
    n = 0
    for s in range(seeds):
        env.seed = 1000 + s
        ov = {"fixed_share": g}
        if not common:
            ov["common_block_share"] = 0.0
        env.reset(K, speed_kmh=speed, override=ov)
        env.public_weight = pcw if method == M_R else None
        a = np.zeros(env.act_dim)
        for _ in range(steps):
            _, r, done, info = env.step(a, method=method)
            acc["sse"] += info.s_se_net
            acc["ok"] += info.ok_rate
            acc["sat"] += info.mean_sat
            acc["fid"] += float(np.mean(info.fidelity))
            acc["rc"] += float(info.common_rate)
            acc["rew"] += float(r)
            acc["G"] += env.G_shared
            n += 1
            if done:
                break
    for k in acc:
        acc[k] /= n
    return acc


def line(tag, m):
    print(f"{tag:28s} S-SE={m['sse']:9.2f} ok={m['ok']:6.3f} sat={m['sat']:6.3f} "
          f"fid={m['fid']:6.3f} r_c={m['rc']:6.3f} G={m['G']:5.2f} rew={m['rew']:7.3f}")


if __name__ == "__main__":
    print("K=8 seeds=1000..1003 steps=60 zero-action（动作全 0 ⇒ ρ/κ/β/w 取下界侧）")
    for g in (0.0, 0.25, 0.5, 0.75):
        line(f"g={g:.2f} OMA-Sem (no common)", run(g, M_O, 0.0, common=False))
        line(f"g={g:.2f} RSMA-Sem no-common", run(g, M_R, 0.0, common=False))
        line(f"g={g:.2f} NOMA-Sem", run(g, RSMAV2XEnv.METHOD_NOMA_SEM, 0.0))
        for pcw in (0.2, 0.4, 0.6):
            line(f"g={g:.2f} RSMA-Sem w_c={pcw:.1f}", run(g, M_R, pcw))
        print()
