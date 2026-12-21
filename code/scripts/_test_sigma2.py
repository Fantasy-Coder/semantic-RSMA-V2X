# -*- coding: utf-8 -*-
"""_test_sigma2.py —— 验证 sigma2 路径与 h 缩放路径的等价性（同 W0）。"""
import sys

import numpy as np

CODE = r"E:\Graduation_project\mid-term-v2\code"
sys.path.insert(0, CODE)

from src.zhao import ZhaoParams
from src import zhao_beam as zb, zhao_sca as zs, zhao_sca_b as zsb

p = ZhaoParams(p0=0.6 / (8 * 2.3333), C=(1.0, 0.70, 0.40, 0.25),
               A=(-3.333333, -0.7, -0.8), rho_min=0.25, c_min=5e6)
p.M = 4
h = zb.make_channel(np.full(8, 2e4), rng=np.random.default_rng(1), M=4)
rho = np.full(8, 0.25)
W0 = zb.mrt_realized(np.full(8, 2e4), h, rho, rho_c=0.5, params=p)["W"]
kw = dict(max_iter=600, tol=1e-4, patience=2, margin_bps=1000.0,
          cmin_margin_bps=200.0, solver_tol=1e-6)

nu = 100.0
o_nu = zsb.sca_solve_b(h, rho, 0.5, 50e6, 0.25, params=p, W0=W0, sigma2=nu, **kw)
h_scaled = h / np.sqrt(nu)
o_scaled = zsb.sca_solve_b(h_scaled, rho, 0.5, 50e6, 0.25, params=p,
                           W0=W0, sigma2=1.0, **kw)
print(f"sigma2={nu} on h: {o_nu['sum_c_mbps']:.6f}")
print(f"h/sqrt({nu}) sigma2=1 (same W0): {o_scaled['sum_c_mbps']:.6f}")
print("diff:", abs(o_nu["sum_c_mbps"] - o_scaled["sum_c_mbps"]))
