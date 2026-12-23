# -*- coding: utf-8 -*-
"""train_ordinary_residual_eval.py —— κ=0 普通静态 DRL + 波束残差策略的 raw 评估。

只读复用：
  · scripts/train_ordinary_static_eval.py 的 _mean_ci / load_reference / parse_seeds；
  · scripts/train_ordinary_static.py 的 OrdinaryStaticEnv；
  · hdrl.common.eval_channel（与 E1/E2/fullbeam/ordinary_static 完全同 seed/信道）。
口径：
  · 确定性策略前向（不经 SCA / 不调用任何 SCA，全程 raw）：rho=upper_transform(μ_u)，
    (p_c,beta,alpha,mix,residual)=lower_transform(μ_l, beam_residual_scale)；
  · 指标：sum_c_mbps、feasible、pcf、rho、beta/alpha/mix 饱和统计；
  · 残差动作统计（本次新增）：
      - res_raw_rms / res_raw_absmax：72 维残差原始动作（前向 μ）的 RMS / 最大绝对值；
      - res_norm_common / res_norm_priv_{mean,max,active}：叠加到单位方向上的等效残差
        幅度 ||scale·residual_b||_2（b=公共波束、各私有波束、β 最大即激活波束）；
      - res_angle_*_deg：归一化后实际波束方向相对原 MRT/RZF 混合方向的夹角（度）；
      - res_mu_over_sd_mean / res_deterministic_over_noise：|μ_res|/σ_res（学习到的
        确定性残差相对探索噪声的强度；>1 表示均值确实驱动了动作）；
      - res_sd_mean：σ_res=exp(log_std) 均值。
  · 与 ordinary_static 的逐 seed 配对差（scratch/warm），与 E1/E2 配对比值，
    与 fullbeam equiv_v1 raw 572.12 Mbps 的绝对比较（无逐 seed fullbeam rows）。

用法（在 drl/ 下）：
  ..\\envs\\rsma_sem\\python.exe scripts\\train_ordinary_residual_eval.py ^
      --cfg configs\\drl_ordinary_residual.yaml ^
      --ckpt warm=runs\\ordinary_residual_warm\\ckpt_best.pt ^
      --ckpt scratch=runs\\ordinary_residual_scratch\\ckpt_best.pt ^
      --out results\\ordinary_residual_eval.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
for _p in (_DRL, _SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from hdrl.common import CellSpec, build_params, eval_channel  # noqa: E402
from hdrl.env import lower_transform  # noqa: E402
from hdrl.agents import build_policy  # noqa: E402
from hdrl.ppo import batch_act  # noqa: E402
from train_ordinary_static import OrdinaryStaticEnv  # noqa: E402
from train_ordinary_static_eval import _mean_ci, load_reference, parse_seeds  # noqa: E402


def _residual_stats(u_raw, p_c, beta, alpha, mix, residual, ctx, K, M, scale):
    """确定性动作下的残差幅度 / 有效方向转角统计。"""
    base_dim = 1 + 3 * K
    raw_res = np.asarray(u_raw[base_dim:], dtype=float).reshape(K + 1, 2, M)
    res_c = raw_res[:, 0, :] + 1j * raw_res[:, 1, :]  # (K+1,M)
    res_norm = float(scale) * np.linalg.norm(res_c, axis=1)  # ||scale*res_b||_2
    mrt, rzf = ctx["mrt"], ctx["rzf"]
    # 公共波束基准方向：alpha_mix 在 MRT 上的凸组合
    v0 = np.asarray(alpha, dtype=float) @ mrt
    v0 = v0 / max(float(np.linalg.norm(v0)), 1e-30)
    v0p = v0 + float(scale) * res_c[0]
    v0p = v0p / max(float(np.linalg.norm(v0p)), 1e-30)
    cos0 = float(np.real(np.vdot(v0, v0p)))
    ang0 = float(np.degrees(np.arccos(np.clip(cos0, -1.0, 1.0))))
    # 私有波束基准方向：mix 在 RZF↔MRT 间插值后归一
    t = np.clip(np.asarray(mix, dtype=float), 0.0, 1.0)[:, None]
    dirn = t * rzf + (1.0 - t) * mrt
    dirn = dirn / np.maximum(np.linalg.norm(dirn, axis=1, keepdims=True), 1e-30)
    dirnp = dirn + float(scale) * res_c[1:]
    dirnp = dirnp / np.maximum(np.linalg.norm(dirnp, axis=1, keepdims=True), 1e-30)
    cosp = np.real(np.sum(np.conj(dirn) * dirnp, axis=1))  # (K,) 两单位向量内积实部
    angp = np.degrees(np.arccos(np.clip(cosp, -1.0, 1.0)))
    k_active = int(np.argmax(beta))
    return {
        "res_raw_rms": float(np.sqrt(np.mean(raw_res**2))),
        "res_raw_absmax": float(np.max(np.abs(raw_res))),
        "res_complex_abs_mean": float(np.mean(np.abs(res_c))),
        "res_norm_common": float(res_norm[0]),
        "res_norm_priv_mean": float(np.mean(res_norm[1:])),
        "res_norm_priv_max": float(np.max(res_norm[1:])),
        "res_norm_priv_active": float(res_norm[1 + k_active]),
        "res_angle_common_deg": ang0,
        "res_angle_priv_mean_deg": float(np.mean(angp)),
        "res_angle_priv_max_deg": float(np.max(angp)),
        "res_angle_priv_active_deg": float(angp[k_active]),
        "res_active_beam": k_active,
        "res_cos_priv_active": float(cosp[k_active]),
    }


def eval_one(ckpt_path, seeds, reward_cfg=None):
    """确定性策略在 seeds 上的 raw 评估（不调用 SCA）。"""
    ck = torch.load(ckpt_path, map_location="cpu")
    spec = CellSpec(**ck["spec"])
    if float(spec.kappa) != 0.0:
        raise SystemExit(f"ckpt {ckpt_path} spec.kappa={spec.kappa} != 0")
    cfg_ck = ck.get("cfg") or {}
    tcfg = cfg_ck.get("train", {})
    pcfg = cfg_ck.get("ppo", {})
    scale = float(tcfg.get("beam_residual_scale", 0.0))
    env = OrdinaryStaticEnv(
        spec,
        reward_cfg=reward_cfg or cfg_ck.get("reward"),
        obs_mode=str(tcfg.get("obs_mode", "v1")),
        beam_residual_scale=scale,
    )
    K, M = int(spec.K), int(env.M)
    expected_lower = 1 + 3 * K + (2 * (K + 1) * M if scale != 0.0 else 0)
    if int(env.lower_dim) != expected_lower:
        raise SystemExit(f"env.lower_dim={env.lower_dim} != expected {expected_lower}")
    model = build_policy(env.state_dim, spec.K, pcfg, lower_dim=env.lower_dim)
    model.load_state_dict(ck["model"])
    model.eval()
    with torch.no_grad():
        sd_vec = torch.exp(model.lower.log_std.clamp(-3.0, 1.0)).numpy().astype(float)
    base_dim = 1 + 3 * K
    p = build_params(spec)
    rows = []
    t0 = time.time()
    for i, sd_seed in enumerate(seeds):
        g0, h, _ = eval_channel(int(sd_seed), spec)
        ctx = env.ctx_from_channel(g0, h)
        rho, u_raw, rho_raw = batch_act(model, env, [ctx], deterministic=True)
        p_c, beta, alpha, mix, residual = lower_transform(
            u_raw[0], K, M, scale
        )
        r, info = env.step_ctx(ctx, rho[0], p_c, beta, alpha, mix, residual)
        ev = info["ev"]
        rho_vec = np.asarray(rho[0], dtype=float)
        row = {
            "seed": int(sd_seed),
            "DRL_raw": float(info["sum_c_mbps"]),
            "DRL_raw_feas": bool(info["feasible"]),
            "DRL_raw_reward": float(r),
            "pcf": float(info["pcf"]),
            "pcf_saturated_ge_0.949": bool(info["pcf"] >= 0.949),
            "rho_mean": float(info["rho_mean"]),
            "rho_vec": [round(float(x), 4) for x in rho_vec],
            "rho_at_min_frac": float(np.mean(rho_vec <= 0.25 + 1e-6)),
            "rho_saturated_all_min": bool(np.all(rho_vec <= 0.25 + 1e-6)),
            "p_c": float(p_c),
            "beta_max": float(np.max(beta)),
            "beta_entropy": float(-np.sum(beta * np.log(np.maximum(beta, 1e-12)))),
            "alpha_max": float(np.max(alpha)),
            "mix_mean": float(np.mean(mix)),
            "beta": [round(float(x), 4) for x in beta],
            "alpha": [round(float(x), 4) for x in alpha],
            "mix": [round(float(x), 4) for x in mix],
            "P_comp_w": float(info["P_comp_w"]),
            "tx_power_w": float(info["tx_power_w"]),
            "a_feasible": bool(ev.get("a_feasible", True)),
            "c_min_ok": bool(ev.get("c_min_ok", True)),
            "power_ok": bool(ev.get("power_ok", True)),
            "a_violation_mbps": float(ev.get("a_violation", 0.0)) / 1e6,
            "r_0c_mbps": float(ev.get("r_0c", 0.0)) / 1e6,
            "sum_rp_mbps": float(np.sum(ev.get("r_p", np.zeros(1)))) / 1e6,
        }
        if scale != 0.0 and residual is not None:
            rs = _residual_stats(u_raw[0], p_c, beta, alpha, mix, residual, ctx, K, M, scale)
            mu_res = np.asarray(u_raw[0][base_dim:], dtype=float)
            sd_res = sd_vec[base_dim:]
            rs.update({
                "res_sd_mean": float(np.mean(sd_res)),
                "res_sd_residual_sd_min": float(np.min(sd_res)),
                "res_sd_residual_sd_max": float(np.max(sd_res)),
                "res_mu_abs_mean": float(np.mean(np.abs(mu_res))),
                "res_mu_over_sd_mean": float(np.mean(np.abs(mu_res) / np.maximum(sd_res, 1e-12))),
                "res_deterministic_over_noise": float(
                    np.mean(np.abs(mu_res)) / max(float(np.mean(sd_res)), 1e-12)
                ),
                "res_mu_absmax_over_sd_max": float(
                    np.max(np.abs(mu_res) / np.maximum(sd_res, 1e-12))
                ),
            })
            row.update(rs)
        rows.append(row)
        print(
            f"[eval {i + 1}/{len(seeds)}] seed={sd_seed} raw={row['DRL_raw']:.1f} "
            f"feas={row['DRL_raw_feas']} pcf={row['pcf']:.4f} rho={row['rho_mean']:.4f} "
            f"beta_max={row['beta_max']:.3f} alpha_max={row['alpha_max']:.3f} "
            f"mix={row['mix_mean']:.3f} "
            + (
                f"res_rms={row.get('res_raw_rms', float('nan')):.3f} "
                f"res_norm_active={row.get('res_norm_priv_active', float('nan')):.3f} "
                f"angle_active={row.get('res_angle_priv_active_deg', float('nan')):.1f}deg "
                f"mu/sd={row.get('res_mu_over_sd_mean', float('nan')):.2f}"
                if scale != 0.0
                else ""
            ),
            flush=True,
        )
    meta = {
        "ckpt": os.path.abspath(ckpt_path),
        "iter": int(ck.get("iter", -1)),
        "best_iter": int(ck.get("best_iter", -1)),
        "best_val": ck.get("best_val"),
        "spec": spec.__dict__,
        "arch": pcfg.get("arch", "mlp"),
        "state_dim": int(env.state_dim),
        "lower_dim": int(env.lower_dim),
        "upper_dim": int(env.upper_dim),
        "obs_mode": str(tcfg.get("obs_mode", "v1")),
        "beam_residual_scale": float(scale),
        "n_res_dims": int(env.n_res_dims),
        "elapsed_s": round(time.time() - t0, 1),
    }
    return meta, rows


def _stat4(vals):
    v = np.asarray([x for x in vals if x is not None], dtype=float)
    if v.size == 0:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    return {
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        "min": float(v.min()),
        "max": float(v.max()),
        "n": int(v.size),
    }


def summarize(rows, E1, E2, static_by, static_primary_mbps, fullbeam_mbps):
    feas = [r for r in rows if r["DRL_raw_feas"]]
    raw_all = [r["DRL_raw"] for r in rows]
    raw_feas = [r["DRL_raw"] for r in rows if r["DRL_raw_feas"]]
    e1 = [E1[int(r["seed"])] for r in rows if E1.get(int(r["seed"])) is not None]
    e2 = [E2[int(r["seed"])] for r in rows if E2.get(int(r["seed"])) is not None]
    ratios_feas = [
        r["DRL_raw"] / E1[int(r["seed"])]
        for r in rows
        if r["DRL_raw_feas"] and E1.get(int(r["seed"])) is not None
    ]
    ratios_all_zero_fill = [
        (r["DRL_raw"] if r["DRL_raw_feas"] else 0.0) / E1[int(r["seed"])]
        for r in rows
        if E1.get(int(r["seed"])) is not None
    ]
    ratios_e2 = [
        r["DRL_raw"] / E2[int(r["seed"])]
        for r in rows
        if r["DRL_raw_feas"] and E2.get(int(r["seed"])) is not None
    ]
    ratio = _mean_ci(ratios_feas)
    ratio["all_seeds_infeasible_as_zero"] = _mean_ci(ratios_all_zero_fill)["mean"]
    ratio["n_feasible"] = len(ratios_feas)
    ratio["n_seeds"] = len(rows)
    sat = {
        "pcf_mean": float(np.mean([r["pcf"] for r in rows])),
        "pcf_min": float(np.min([r["pcf"] for r in rows])),
        "pcf_max": float(np.max([r["pcf"] for r in rows])),
        "frac_seeds_pcf_ge_0.949": float(np.mean([r["pcf"] >= 0.949 for r in rows])),
        "rho_mean": float(np.mean([r["rho_mean"] for r in rows])),
        "rho_min": float(np.min([r["rho_mean"] for r in rows])),
        "rho_max": float(np.max([r["rho_mean"] for r in rows])),
        "frac_seeds_rho_mean_le_0.2501": float(np.mean([r["rho_mean"] <= 0.2501 for r in rows])),
        "frac_users_rho_at_min": float(np.mean([r["rho_at_min_frac"] for r in rows])),
        "beta_max_mean": float(np.mean([r["beta_max"] for r in rows])),
        "alpha_max_mean": float(np.mean([r["alpha_max"] for r in rows])),
        "mix_mean": float(np.mean([r["mix_mean"] for r in rows])),
        "beta_entropy_mean": float(np.mean([r["beta_entropy"] for r in rows])),
        "P_comp_w_mean": float(np.mean([r["P_comp_w"] for r in rows])),
        "tx_power_w_mean": float(np.mean([r["tx_power_w"] for r in rows])),
        "frac_seeds_power_ok": float(np.mean([r["power_ok"] for r in rows])),
        "frac_seeds_a_feasible": float(np.mean([r["a_feasible"] for r in rows])),
        "frac_seeds_c_min_ok": float(np.mean([r["c_min_ok"] for r in rows])),
    }
    res_keys = [
        "res_raw_rms", "res_raw_absmax", "res_complex_abs_mean",
        "res_norm_common", "res_norm_priv_mean", "res_norm_priv_max",
        "res_norm_priv_active",
        "res_angle_common_deg", "res_angle_priv_mean_deg",
        "res_angle_priv_max_deg", "res_angle_priv_active_deg",
        "res_sd_mean", "res_mu_abs_mean", "res_mu_over_sd_mean",
        "res_deterministic_over_noise",
    ]
    residual_stats = {}
    for k in res_keys:
        if any(k in r for r in rows):
            residual_stats[k] = _stat4([r.get(k) for r in rows])
    if any("res_angle_priv_active_deg" in r for r in rows):
        ang = np.asarray([r["res_angle_priv_active_deg"] for r in rows], dtype=float)
        nrm = np.asarray([r["res_norm_priv_active"] for r in rows], dtype=float)
        mu_sd = np.asarray([r["res_mu_over_sd_mean"] for r in rows], dtype=float)
        residual_stats["frac_seeds_active_angle_ge_5deg"] = float(np.mean(ang >= 5.0))
        residual_stats["frac_seeds_active_angle_ge_10deg"] = float(np.mean(ang >= 10.0))
        residual_stats["frac_seeds_active_angle_ge_20deg"] = float(np.mean(ang >= 20.0))
        residual_stats["frac_seeds_active_angle_ge_30deg"] = float(np.mean(ang >= 30.0))
        residual_stats["frac_seeds_active_resnorm_ge_0.25"] = float(np.mean(nrm >= 0.25))
        residual_stats["frac_seeds_active_resnorm_ge_0.5"] = float(np.mean(nrm >= 0.5))
        residual_stats["frac_seeds_active_resnorm_ge_1.0"] = float(np.mean(nrm >= 1.0))
        residual_stats["frac_seeds_mu_over_sd_ge_1"] = float(np.mean(mu_sd >= 1.0))
    paired_static = {}
    for base, by in (static_by or {}).items():
        if all(int(r["seed"]) in by for r in rows):
            diffs = [r["DRL_raw"] - by[int(r["seed"])] for r in rows]
            d = _mean_ci(diffs)
            d["wins"] = int(sum(1 for x in diffs if x > 0))
            d["losses"] = int(sum(1 for x in diffs if x < 0))
            d["n"] = len(diffs)
            d["base_mean_mbps"] = float(np.mean([by[int(r["seed"])] for r in rows]))
            paired_static[base] = d
    raw_mean = float(np.mean(raw_all))
    out = {
        "n_seeds": len(rows),
        "feas_rate_DRL_raw": float(np.mean([r["DRL_raw_feas"] for r in rows])),
        "n_feasible": len(feas),
        "E1": _mean_ci(e1),
        "E2": _mean_ci(e2),
        "DRL_raw_feasible_only": _mean_ci(raw_feas),
        "DRL_raw_all_seeds": _mean_ci(raw_all),
        "DRL_raw_over_E1_paired_feasible": ratio,
        "DRL_raw_over_E2_paired_feasible": _mean_ci(ratios_e2),
        "saturation_and_action_stats": sat,
        "residual_stats": residual_stats,
        "paired_vs_static": paired_static,
        "comparison": {
            "raw_mean_feasible_mbps": raw_mean,
            "static_primary_raw_mbps": static_primary_mbps,
            "delta_vs_static_primary_mbps": raw_mean - static_primary_mbps,
            "ratio_vs_static_primary": raw_mean / static_primary_mbps,
            "fullbeam_equiv_v1_raw_mbps": fullbeam_mbps,
            "delta_vs_fullbeam_mbps": raw_mean - fullbeam_mbps,
            "ratio_vs_fullbeam": raw_mean / fullbeam_mbps,
            "E1_mbps": _mean_ci(e1)["mean"],
            "ratio_vs_E1": raw_mean / _mean_ci(e1)["mean"],
            "note": "raw = deterministic policy forward, no SCA; E1/E2/fullbeam values "
                    "from existing results (ordinary_capacity.json / ordinary_fullbeam_REPORT.json)",
        },
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=os.path.join(_DRL, "configs", "drl_ordinary_residual.yaml"))
    ap.add_argument("--ckpt", action="append", default=None,
                    help="name=path（可多次；默认评估 ordinary_residual_warm/scratch 的 ckpt_best）")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--capacity", default=os.path.join(_DRL, "results", "ordinary_capacity.json"))
    ap.add_argument("--static-eval", default=os.path.join(_DRL, "results", "ordinary_static_eval.json"))
    ap.add_argument("--out", default=os.path.join(_DRL, "results", "ordinary_residual_eval.json"))
    args = ap.parse_args()

    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    spec = CellSpec(**cfg["cell"])
    if float(spec.kappa) != 0.0:
        raise SystemExit("cfg cell.kappa must be 0.0 for ordinary residual eval")
    seeds = parse_seeds(args.seeds or f"{cfg['eval']['seed_start']}-{cfg['eval']['seed_end'] - 1}")
    ckpts = args.ckpt
    if not ckpts:
        ckpts = [
            f"warm={os.path.join(_DRL, 'runs', 'ordinary_residual_warm', 'ckpt_best.pt')}",
            f"scratch={os.path.join(_DRL, 'runs', 'ordinary_residual_scratch', 'ckpt_best.pt')}",
        ]

    E1, E2, ref_src = load_reference(args.capacity, spec, seeds)
    static_by = {}
    static_refs = {}
    if os.path.exists(args.static_eval):
        with open(args.static_eval, "r", encoding="utf-8") as f:
            se = json.load(f)
        for name, blk in se.get("runs", {}).items():
            static_by[name] = {int(r["seed"]): float(r["DRL_raw"]) for r in blk["rows"]}
            static_refs[name] = blk["summary"].get("DRL_raw_feasible_only", {}).get("mean")
    static_primary = float(static_refs.get("scratch", 530.4377627170895))
    fullbeam = 572.12
    fit = os.path.join(_DRL, "results", "ordinary_fullbeam_REPORT.json")
    if os.path.exists(fit):
        try:
            with open(fit, "r", encoding="utf-8") as f:
                fb = json.load(f)
            fullbeam = float(
                fb["models"]["equiv_v1_best_feasible"]["static_heldout"]["raw_mean_mbps"]
            )
        except Exception:  # noqa: BLE001
            pass
    print(
        f"[eval] spec={spec.tag} seeds={seeds[0]}..{seeds[-1]} E1={np.mean([E1[s] for s in seeds]):.1f} "
        f"static_primary={static_primary:.2f} fullbeam={fullbeam:.2f} ref={ref_src}",
        flush=True,
    )

    report = {
        "meta": {
            "script": "scripts/train_ordinary_residual_eval.py",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "spec": spec.__dict__,
            "seeds": seeds,
            "reference_source": ref_src,
            "static_eval_source": os.path.abspath(args.static_eval),
            "evaluation": "deterministic policy forward, no SCA (raw only, SCA never called); "
                          "feasible-only mean; paired ratios over feasible seeds; residual stats "
                          "computed from deterministic lower raw action (mu) and actual lower_transform",
            "env_note": "κ=0 uses OrdinaryStaticEnv (HybridRSMAEnv subclass) that only fixes the "
                        "infeasible-branch ev['rc0'] lookup: rc0≡0 at κ=0; feasible reward identical; "
                        "lower_transform/build_W support beam_residual_scale>0 in shared hdrl (read-only)",
            "references": {
                "ordinary_static_scratch_raw_mbps": static_primary,
                "ordinary_static_warm_raw_mbps": static_refs.get("warm"),
                "fullbeam_equiv_v1_raw_mbps": fullbeam,
                "E1_multistart_SCA_mbps": _mean_ci([E1[s] for s in seeds])["mean"],
                "E2_raw_multistart_mbps": _mean_ci([E2[s] for s in seeds if E2.get(s) is not None])["mean"],
            },
        },
        "reference": {
            "E1": _mean_ci([E1[s] for s in seeds]),
            "E2": _mean_ci([E2[s] for s in seeds if E2.get(s) is not None]),
            "static_by_run": static_refs,
            "fullbeam_equiv_v1_raw_mbps": fullbeam,
        },
        "runs": {},
    }
    for item in ckpts:
        if "=" in item:
            name, path = item.split("=", 1)
        else:
            name, path = os.path.basename(os.path.dirname(item)), item
        if not os.path.isabs(path):
            path = os.path.join(_DRL, path)
        print(f"\n[eval] ==== run {name}: {path} ====", flush=True)
        meta, rows = eval_one(path, seeds, reward_cfg=cfg.get("reward"))
        summary = summarize(rows, E1, E2, static_by, static_primary, fullbeam)
        report["runs"][name] = {"meta": meta, "summary": summary, "rows": rows}
        s = summary
        print(f"\n===== {name} 汇总 =====", flush=True)
        print(
            f"iter={meta['iter']} best_iter={meta['best_iter']} scale={meta['beam_residual_scale']} "
            f"lower_dim={meta['lower_dim']} raw(feasible mean)={s['DRL_raw_feasible_only']['mean']} "
            f"feas_rate={s['feas_rate_DRL_raw']:.3f} raw/E1={s['DRL_raw_over_E1_paired_feasible']['mean']} "
            f"raw_all={s['DRL_raw_all_seeds']['mean']:.1f} delta_vs_static="
            f"{s['comparison']['delta_vs_static_primary_mbps']:.1f} "
            f"delta_vs_fullbeam={s['comparison']['delta_vs_fullbeam_mbps']:.1f}",
            flush=True,
        )
        print(f"saturation: {json.dumps(s['saturation_and_action_stats'])}", flush=True)
        print(f"residual: {json.dumps({k: (v if not isinstance(v, dict) else round(v['mean'], 4) if v.get('mean') is not None else v) for k, v in s['residual_stats'].items()})}", flush=True)
        print(f"paired_vs_static: {json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'ci95'} for k, v in s['paired_vs_static'].items()})}", flush=True)
    if len(report["runs"]) > 1:
        best = max(
            report["runs"].items(),
            key=lambda kv: kv[1]["summary"]["DRL_raw_feasible_only"]["mean"] or -1,
        )
        report["meta"]["primary_run"] = best[0]
        report["meta"]["primary_selection_rule"] = (
            "argmax feasible-only raw mean across evaluated residual runs (same seeds/refs)"
        )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(f"\n[eval] report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
