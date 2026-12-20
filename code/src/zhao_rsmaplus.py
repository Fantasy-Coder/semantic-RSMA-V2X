# -*- coding: utf-8 -*-
"""zhao_rsmaplus.py —— 补线 PSCom-RSMA+：p_c_frac 小网格 × ρ 坐标搜索（proposed）。

动机：原 `PSCom-RSMA`（Ref+）把 `p_c_frac` 固定为 0.2，只是 RSMA 可行集里的一个点；
SDMA 是 `p_c=0` 的特例，理论上应在 RSMA 可行集内（`solve_coord` 的 ρ 搜索在
`p_c=0` 时退化为 SDMA 的 ρ 搜索）。故补：

    PSCom-RSMA+ = argmax_{pc ∈ {0.05,0.10,0.20,0.30,0.40,0.50}}
                    env.p.solve_coord(g0, rho_c=pc)

每个 pc 都用与 Ref+ 完全相同的 `solve_coord`（ρ 网格 {1,.85,.7,.55,.4,.3,.25}，
2 趟；可行候选优先、Σc 最大；闭式 optimal_a）；取 `sum_c` 最大者。
pc 网格全部落在默认 env 可表示区间内（logit clip ±3 后 p_c_frac ∈ [0.047507, 0.572493]），
故**不修改 env 的 p_c 映射**；编码仍用 `zhao_bench._encode_solver_action`。

`act` 还记录 `pc_selected`（每拍选中的 pc）与 `fallback_count`（全部 pc 的
`solve_coord` 均返回 None 的拍数；此时与 `ZhaoCoordPolicy` 一样回退 EvenPolicy）。
"""
from __future__ import annotations

import os
import sys

import numpy as np

_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

try:  # zhao_bench.py 已在 2026-12-20 清理中移除；仅 env-rollout 的编码路径需要它
    from zhao_bench import EvenPolicy, _encode_solver_action  # noqa: E402
except ImportError:  # pragma: no cover - 保留 PC_FRAC_GRID_RSMAPLUS 等常量可用
    class EvenPolicy:  # type: ignore[misc]
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "zhao_bench.py was removed in the 2026-12-20 cleanup; restore it via "
                "`git checkout pre-cleanup-v4 -- code/scripts/zhao_bench.py` if you need "
                "the env-rollout encoding path."
            )

    def _encode_solver_action(*args, **kwargs):  # type: ignore[misc]
        raise ImportError(
            "zhao_bench.py was removed in the 2026-12-20 cleanup; restore it via "
            "`git checkout pre-cleanup-v4 -- code/scripts/zhao_bench.py`."
        )

# 2026-12-18 起：p_c_frac 放宽到 [0,1]、网格含 0（SDMA）与 1（NOMA）两个端点（端点用 env 映射 pin 精确表示）。
PC_FRAC_GRID_RSMAPLUS = (0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.45, 0.50,
                         0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
                         0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 1.0)


class PSComRSMAPlusPolicy:
    """proposed：p_c_frac 小网格搜索 × 每点 solve_coord（ρ 坐标搜索＋闭式 a）。"""

    name = "PSCom-RSMA+"

    def __init__(self, pc_grid=PC_FRAC_GRID_RSMAPLUS):
        self.pc_grid = tuple(float(x) for x in pc_grid)
        self.pc_selected = []       # 每拍选中的 pc（float）；回退拍记 None
        self.fallback_count = 0
        self.feasible_pc_counts = []  # 每拍 solve_coord 非 None 的 pc 个数

    def reset(self):
        # 不清空统计（跨 episode 累计，供报告统计 pc 选择分布）
        pass

    def act(self, obs, env):
        if not hasattr(env, "_zhao_rsmaplus_orig_pc"):
            env._zhao_rsmaplus_orig_pc = (float(env.rho_c_min), float(env.rho_c_max))
        orig = env._zhao_rsmaplus_orig_pc
        g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
        best = None
        best_pc = None
        n_feasible = 0
        for pc in self.pc_grid:
            sol = env.p.solve_coord(g0, rho_c=float(pc))
            if sol is None:
                continue
            n_feasible += 1
            if best is None or float(sol["sum_c"]) > float(best["sum_c"]):
                best = sol
                best_pc = float(pc)
        self.feasible_pc_counts.append(n_feasible)
        if best is None:
            env.rho_c_min, env.rho_c_max = orig
            self.fallback_count += 1
            self.pc_selected.append(None)
            return EvenPolicy().act(obs, env)
        # 端点 pc=0 与 pc=1 无法用 ±3 logit clip 表示（sigmoid(±3)=0.0474/0.9526），
        # 故对端点拍把 env.rho_c_min/max 钉到 pc±1e-4（与 SDMA/NOMA 基线同做法），其余拍恢复 [0,1]。
        if best_pc <= 0.0 + 1e-12:
            env.rho_c_min, env.rho_c_max = -1e-4, 1e-4
        elif best_pc >= 1.0 - 1e-12:
            env.rho_c_min, env.rho_c_max = 1.0 - 1e-4, 1.0 + 1e-4
        else:
            env.rho_c_min, env.rho_c_max = orig
        sol = dict(best)                     # 不污染 solve_coord 返回对象
        sol["p_c_frac"] = float(best_pc)
        self.pc_selected.append(float(best_pc))
        return _encode_solver_action(env, sol, rho_c=sol["p_c_frac"])


class PSComRSMAPlusBoundaryPolicy(PSComRSMAPlusPolicy):
    """诊断线：在 RSMA+ 的 pc 网格上再加 **p_c=0 边界候选**（SDMA 所在的点）。

    只用于回答"RSMA 可行集包含 SDMA，为何 RSMA+ 网格仍低于 SDMA"：
    pc=0.0 不落在默认 env 可表示的 [0.047507, 0.572493] 内，故只有选中 pc=0 的拍
    临时把 env.rho_c_min/max 钉到 ±1e-4 再编码（与 SDMA 策略同一做法）；选中
    正 pc 的拍使用 env 原始 p_c 映射。除候选集多出 pc=0 外，其余与 RSMA+ 完全一致。
    """

    name = "PSCom-RSMA+(含p_c=0边界)"

    def __init__(self, pc_grid=PC_FRAC_GRID_RSMAPLUS):
        super().__init__(pc_grid=pc_grid)
        self.pc0_selected = 0

    def act(self, obs, env):
        if not hasattr(env, "_zhao_rsmaplus_orig_pc"):
            env._zhao_rsmaplus_orig_pc = (float(env.rho_c_min), float(env.rho_c_max))
        orig = env._zhao_rsmaplus_orig_pc
        g0 = np.maximum(env.channel.snr_linear(1.0), 1e-12)
        best = None
        best_pc = None
        n_feasible = 0
        for pc in (0.0,) + self.pc_grid:
            sol = env.p.solve_coord(g0, rho_c=float(pc))
            if sol is None:
                continue
            n_feasible += 1
            if best is None or float(sol["sum_c"]) > float(best["sum_c"]):
                best = sol
                best_pc = float(pc)
        self.feasible_pc_counts.append(n_feasible)
        if best is None:
            env.rho_c_min, env.rho_c_max = orig
            self.fallback_count += 1
            self.pc_selected.append(None)
            return EvenPolicy().act(obs, env)
        if best_pc == 0.0:
            env.rho_c_min, env.rho_c_max = -1e-4, 1e-4
            self.pc0_selected += 1
        else:
            env.rho_c_min, env.rho_c_max = orig
        sol = dict(best)
        sol["p_c_frac"] = float(best_pc)
        self.pc_selected.append(float(best_pc))
        return _encode_solver_action(env, sol, rho_c=sol["p_c_frac"])


__all__ = ["PC_FRAC_GRID_RSMAPLUS", "PSComRSMAPlusPolicy", "PSComRSMAPlusBoundaryPolicy"]
