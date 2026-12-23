# -*- coding: utf-8 -*-
"""hdrl.expert —— SCA 专家基线与 DRL 精修（全部只读复用 v2代码）。

E1（专家上限）  ：与 exp_kappa._run_seed 完全一致的 12 条多起点 lineage
                  （MRT×3 ρc + RZF×3 ρc）× ρ0∈{0.25,0.55}，
                  每条为 Alg1↔SCA-B 交替（E_ROUNDS=4、max_iter=600）。
E2（子空间基线）：同 12 个起始 W 直接 evaluate_rsma_b 精确评估取最优
                  （无 SCA —— 与 DRL 原始策略同处 MRT/RZF 功率分配子空间，
                  是对 DRL 策略本身最公平的对照）。
DRL+SCA 精修    ：DRL 输出的 (ρ, W) 作为**单起点**跑同一条 lineage
                  （与 E1 相同的 SCA 机制，比较的是初始化质量）。
"""

from __future__ import annotations

import json
import os

import numpy as np

from .common import CellSpec, eval_channel, build_params, evaluate, PC_INITS


def _lineage(h, rho0, W0, p, spec: CellSpec):
    """单条 Alg1↔SCA-B 轨迹（只读复用 exp_kappa._run_lineage_b）。"""
    from scripts.run_kappa import _run_lineage_b

    b, stop = _run_lineage_b(
        h,
        np.asarray(rho0, dtype=float),
        W0,
        "rsma",
        p,
        int(spec.K),
        int(spec.M),
        float(spec.kappa),
        float(spec.s_bar),
    )
    return b, stop


def starts_for(g0, h, rho0, p, spec: CellSpec):
    """与 exp_kappa._run_seed 相同的 6 个 W 起点（MRT×3 + RZF×3）。"""
    from src.solver_common import _rzf_rsma_W0_k
    from src import beamforming

    out = []
    for rc in PC_INITS:
        out.append(
            (
                "mrt",
                beamforming.mrt_realized(g0, h, rho0, rho_c=float(rc), params=p)["W"],
            )
        )
    for rc in PC_INITS:
        out.append(("rzf", _rzf_rsma_W0_k(g0, h, rho0, float(rc), p)["W"]))
    return out


def expert_multistart(g0, h, p, spec: CellSpec, rho0_list=(0.25, 0.55)):
    """E1：多起点 Alg1↔SCA-B 专家（v2同款求解器、同参数）。"""
    best = None
    for r0 in rho0_list:
        rho0 = np.full(int(spec.K), float(r0))
        for kind, W0 in starts_for(g0, h, rho0, p, spec):
            b, _ = _lineage(h, rho0, W0, p, spec)
            if b is not None and (best is None or b["value"] > best["value"]):
                best = dict(b)
                best["kind"] = kind
                best["rho0"] = float(r0)
    return best


def raw_multistart(g0, h, p, spec: CellSpec, rho0_list=(0.25, 0.55)):
    """E2：12 个起始 W 直接精确评估取最优（无 SCA 的子空间基线）。"""
    best = None
    for r0 in rho0_list:
        rho0 = np.full(int(spec.K), float(r0))
        for kind, W0 in starts_for(g0, h, rho0, p, spec):
            ev = evaluate(h, W0, rho0, p, spec)
            if ev["feasible"] and (
                best is None or ev["sum_c_mbps"] > best["sum_c_mbps"]
            ):
                best = ev
    return best


def expert_cache_single(spec: CellSpec, seeds, out_path: str):
    """E1_single：单一固定起点（MRT、ρc=0.20、ρ0=0.25）的 lineage。

    "无自适应单起点"对照：用于检验 DRL 初始化的自适应价值——
    DRL+SCA 若只与 E1_single 打平，说明学到的只是"选了个好固定起点"；
    若超过，才证明逐信道自适应初始化有增益。
    """
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)
    from src import beamforming

    p = build_params(spec)
    recs = []
    for i, sd in enumerate(seeds):
        g0, h, _ = eval_channel(int(sd), spec)
        rho0 = np.full(int(spec.K), 0.25)
        W0 = beamforming.mrt_realized(g0, h, rho0, rho_c=0.20, params=p)["W"]
        b, _ = _lineage(h, rho0, W0, p, spec)
        recs.append(
            {"seed": int(sd), "E1_single": None if b is None else float(b["value"])}
        )
        print(
            f"[expert-single {i + 1}/{len(seeds)}] seed={sd} "
            f"E1_single={recs[-1]['E1_single']}",
            flush=True,
        )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(recs, f, indent=1)
    return recs


def drl_refine(h, rho, W, p, spec: CellSpec):
    """DRL-init + SCA：以 DRL 的 (ρ, W) 为单起点跑同款 lineage。"""
    return _lineage(
        h, np.asarray(rho, dtype=float), np.asarray(W, dtype=complex), p, spec
    )[0]


def expert_cache(spec: CellSpec, seeds, out_path: str, force: bool = False):
    """逐 seed 计算 E1/E2 并缓存（JSON），供 evaluate.py 复用。"""
    if os.path.exists(out_path) and not force:
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)
    p = build_params(spec)
    recs = []
    for i, sd in enumerate(seeds):
        g0, h, _ = eval_channel(int(sd), spec)
        e1 = expert_multistart(g0, h, p, spec)
        e2 = raw_multistart(g0, h, p, spec)
        recs.append(
            {
                "seed": int(sd),
                "E1": None if e1 is None else float(e1["value"]),
                "E1_kind": None if e1 is None else e1.get("kind"),
                "E2": None if e2 is None else float(e2["sum_c_mbps"]),
            }
        )
        print(
            f"[expert {i + 1}/{len(seeds)}] seed={sd} "
            f"E1={recs[-1]['E1']} E2={recs[-1]['E2']}",
            flush=True,
        )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(recs, f, indent=1)
    return recs
