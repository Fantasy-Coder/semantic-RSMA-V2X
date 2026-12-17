# -*- coding: utf-8 -*-
"""钉子：捕获 _block 的返回值，对照 evaluate 里的 delay_ms。

不复刻 evaluate 的内部变量（p_tx_total/snr0 都是局部的），
直接把 _block 换成带日志的包装，对比 owed/t_tx 与最终 delay 的组成。
"""
import _bootstrap  # noqa: F401
import numpy as np
from src.env import RSMAV2XEnv
from src.config import load_config
from src.baselines import EvenPolicy

CFG = load_config("configs/default.yaml")
K = 8
for g in (0.0, 0.25):
    env = RSMAV2XEnv(CFG, seed=0)
    log = []
    orig = env._block

    def wrapped(*args, **kw):
        out = orig(*args, **kw)
        log.append({k_name: np.asarray(v, dtype=float) if not np.isscalar(v) else v
                    for k_name, v in zip(("owed", "fid", "psuc", "t_tx", "t_enc"), out)})
        log[-1]["cap"] = kw.get("n_units")
        return out

    env._block = wrapped
    pol = EvenPolicy(rho_mid=0.4, g_mid=g)
    obs = env.reset(K, speed_kmh=50, override={"fixed_share": g})
    pol.reset()
    info = env.evaluate(pol.act(obs, env, deterministic=True),
                        method=RSMAV2XEnv.METHOD_OMA_SEM)
    r = log[-1]
    print(f"g={g:.2f} N={env.num_units} G={env.G_shared} Np={env.N_private} cap={r['cap']}")
    print("  owed  ", np.round(r["owed"], 2))
    print("  t_enc ", np.round(r["t_enc"] * 1e3, 3))
    print("  t_tx  ", np.round(r["t_tx"] * 1e3, 3))
    print("  sum   ", np.round((r["t_enc"] + r["t_tx"]) * 1e3, 3))
    print("  info  ", np.round(np.asarray(info.delay_ms), 3))
    print()
