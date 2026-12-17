# -*- coding: utf-8 -*-
"""单步核对：同一 seed、同一时隙，OMA 在 g=0 / g=0.25 下 owed 为何不同。"""
import _bootstrap  # noqa: F401
import numpy as np
from src.env import RSMAV2XEnv
from src.config import load_config
from src.baselines import EvenPolicy

CFG = load_config("configs/default.yaml")
K = 8
for g in (0.0, 0.25):
    env = RSMAV2XEnv(CFG, seed=0)
    env._dbg_psuc = {}
    pol = EvenPolicy(rho_mid=0.4, g_mid=g)
    obs = env.reset(K, speed_kmh=50, override={"fixed_share": g})
    pol.reset()
    for t in range(3):
        obs, r, done, info = env.step(pol.act(obs, env, deterministic=True),
                                     method=RSMAV2XEnv.METHOD_OMA_SEM)
    print(f"g={g:.2f}  N={env.num_units}  G={env.G_shared:.1f}  Np={env.N_private:.1f}")
    print(f"  owed   = {np.round(np.asarray(info.owed_units), 2)}")
    print(f"  rate   = {np.round(np.asarray(info.rate_sem), 4)}")
    print(f"  delay  = {np.round(np.asarray(info.delay_ms), 2)}")
    print(f"  psuc   = {np.round(np.asarray(info.success_prob), 3)}")
    print(f"  fid    = {np.round(np.asarray(info.fidelity), 4)}")
    print(f"  dbg    = r_emit={np.round(np.atleast_1d(env._dbg_psuc.get('r_emit')), 4)} "
          f"cap={env._dbg_psuc.get('cap')}")
    print(f"  w      = {np.round(env.w, 4) if hasattr(env, 'w') else 'n/a'}")
    print()
