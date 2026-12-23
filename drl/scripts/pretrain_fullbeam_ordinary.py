# -*- coding: utf-8 -*-
"""pretrain_fullbeam_ordinary.py —— 普通 PSCom-RSMA (kappa=0) 完整复波束策略的离线专家数据 + 监督模仿 + 可微速率微调。

两步（在 drl/ 下执行）：
  # 1) 并行生成离线专家数据集（每个信道 2 个 SCA 起点：MRT rc=0.40 与 RZF rc=0.40，rho0=0.25）
  ..\\envs\\rsma_sem\\python.exe scripts\\pretrain_fullbeam_ordinary.py data --n-train 300 --n-val 48 --workers 10
  # 2) 训练：先监督模仿专家 (rho*, W*)，再以 evaluate_rsma_b(kappa=0) 的可微等价做速率微调
  ..\\envs\\rsma_sem\\python.exe scripts\\pretrain_fullbeam_ordinary.py train --tag ordinary_fullbeam_equiv_v1 --arch equiv --hidden 64 64
  #    旧式全局 MLP 对照：--arch mlp --param share --hidden 256 256

口径说明
--------
* kappa=0（普通 RSMA）：无共享内容 u_sh=0 / rc0=0；P_comp = p0*sum_k f(rho_k)；
  教师 = hdrl.expert._lineage（Alg1<->SCA-B lineage，E_ROUNDS=4）在 canonical h 上跑
  MRT/RZF@rho_c=0.40 两个起点，取可行者中 sum_c_mbps 最大者，记录 value_best（总 semantic rate）。
* 信道：训练 (env_seed,h_seed)=(5000+i,710000+i)，验证 (6000+j,800000+j)，与 hdrl.common 的
  TRAIN/VAL 种子空间一致；评估另用独立 seeds 3000-3023 / 4000-4023（脚本 eval_fullbeam_ordinary.py）。
* 逐用户相位规范化 h_can = canonicalize_h(h)：任何 |h_k^H w| 不变 => 最优值/最优 W 不变，
  且 W* 成为信道的确定函数。专家与特征都在 h_can 上计算，评估时用原 h 评估（速率相同）。
* 不修改任何既有 fullbeam_* (kappa=.5) 文件；产物只写到 results/ordinary_fullbeam_* 与
  runs/ordinary_fullbeam_*。
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import sys
import time

import numpy as np

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

TRAIN_ENV_SEED_BASE = 5000
TRAIN_H_SEED_BASE = 710000
VAL_ENV_SEED_BASE = 6000
VAL_H_SEED_BASE = 800000
START_RC = 0.40
# 普通 PSCom-RSMA：kappa=0
DEFAULT_SPEC = dict(K=8, M=4, eta=0.6, kappa=0.0, s_bar=5.0e7, rho_c=0.25)
CELL_TAG = "K8M4eta0.6k0s50M"


# ===========================================================================
# 1) 数据生成 worker
# ===========================================================================
def _gen_one(task):
    from hdrl.common import CellSpec, build_params, make_channel, evaluate
    from hdrl.expert import _lineage, starts_for
    from hdrl.fullbeam_policy_ordinary import canonicalize_h
    from src.solver_common import PC_INITS

    split, i, spec_kw = task
    spec = CellSpec(**spec_kw)
    p = build_params(spec)
    if split == "train":
        env_seed, h_seed = TRAIN_ENV_SEED_BASE + i, TRAIN_H_SEED_BASE + i
    else:
        env_seed, h_seed = VAL_ENV_SEED_BASE + i, VAL_H_SEED_BASE + i
    g0, h_raw, _ = make_channel(env_seed, h_seed, spec)
    h = canonicalize_h(h_raw)
    rho0 = np.full(int(spec.K), float(p.rho_min))
    starts = starts_for(g0, h, rho0, p, spec)
    i_mrt = list(PC_INITS).index(START_RC)
    i_rzf = len(PC_INITS) + list(PC_INITS).index(START_RC)
    out = {
        "split": split, "idx": int(i), "env_seed": int(env_seed), "h_seed": int(h_seed),
        "g0": np.asarray(g0, dtype=np.float64), "h": h,
    }
    best = None
    zeroW = np.zeros((spec.K + 1, spec.M), dtype=complex)
    for name, si in (("mrt", i_mrt), ("rzf", i_rzf)):
        W0 = starts[si][1]
        b, stop = _lineage(h, rho0, W0, p, spec)
        if b is None:
            out[f"value_{name}"] = -1.0
            out[f"W_{name}"] = zeroW
            out[f"rho_{name}"] = rho0.copy()
            out[f"stop_{name}"] = str(stop)
            continue
        ev = evaluate(h, b["W"], b["rho"], p, spec)
        val = float(ev["sum_c_mbps"]) if ev["feasible"] else -1.0
        out[f"value_{name}"] = val
        out[f"W_{name}"] = np.asarray(b["W"], dtype=complex)
        out[f"rho_{name}"] = np.asarray(b["rho"], dtype=float)
        out[f"stop_{name}"] = str(stop)
        if val > 0 and (best is None or val > best[0]):
            best = (val, name)
    if best is None:
        out["kind"] = ""
        out["value_best"] = -1.0
        out["W_best"] = zeroW
        out["rho_best"] = rho0.copy()
    else:
        val, name = best
        out["kind"] = name
        out["value_best"] = float(val)
        out["W_best"] = out[f"W_{name}"]
        out["rho_best"] = out[f"rho_{name}"]
    return out


def cmd_data(args):
    import multiprocessing as mp

    from hdrl.common import CellSpec

    spec_kw = dict(DEFAULT_SPEC)
    spec = CellSpec(**spec_kw)
    assert float(spec.kappa) == 0.0
    tasks = [("train", i, spec_kw) for i in range(args.n_train)] + [
        ("val", j, spec_kw) for j in range(args.n_val)
    ]
    print(f"[data] ordinary kappa=0, {len(tasks)} channels, {args.workers} workers, 2 SCA starts each",
          flush=True)
    t0 = time.time()
    recs = []
    with mp.Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_gen_one, tasks, chunksize=1)):
            recs.append(r)
            if (k + 1) % 10 == 0 or k + 1 == len(tasks):
                print(f"[data] {k + 1}/{len(tasks)} elapsed={time.time() - t0:.1f}s", flush=True)
    recs.sort(key=lambda r: (r["split"] != "train", r["idx"]))
    summary = {}
    for split in ("train", "val"):
        rs = [r for r in recs if r["split"] == split]
        arr = {
            "g0": np.stack([r["g0"] for r in rs]).astype(np.float64),
            "h": np.stack([r["h"] for r in rs]).astype(np.complex128),
            "env_seed": np.array([r["env_seed"] for r in rs], dtype=np.int64),
            "h_seed": np.array([r["h_seed"] for r in rs], dtype=np.int64),
            "kind": np.array([r["kind"] for r in rs]),
            "value_best": np.array([r["value_best"] for r in rs], dtype=np.float64),
            "W_best": np.stack([r["W_best"] for r in rs]).astype(np.complex128),
            "rho_best": np.stack([r["rho_best"] for r in rs]).astype(np.float64),
        }
        for name in ("mrt", "rzf"):
            arr[f"value_{name}"] = np.array([r[f"value_{name}"] for r in rs], dtype=np.float64)
            arr[f"W_{name}"] = np.stack([r[f"W_{name}"] for r in rs]).astype(np.complex128)
            arr[f"rho_{name}"] = np.stack([r[f"rho_{name}"] for r in rs]).astype(np.float64)
            arr[f"stop_{name}"] = np.array([r[f"stop_{name}"] for r in rs])
        path = os.path.join(args.out_dir, f"ordinary_fullbeam_dataset_{split}.npz")
        np.savez_compressed(path, **arr)
        vb = arr["value_best"]
        rho_b = arr["rho_best"]
        summary[split] = {
            "n": len(rs),
            "n_valid": int(np.sum(vb > 0)),
            "value_best_mean": float(np.mean(vb[vb > 0])) if np.any(vb > 0) else None,
            "value_best_median": float(np.median(vb[vb > 0])) if np.any(vb > 0) else None,
            "value_mrt_mean": float(np.mean(arr["value_mrt"][arr["value_mrt"] > 0])) if np.any(arr["value_mrt"] > 0) else None,
            "value_rzf_mean": float(np.mean(arr["value_rzf"][arr["value_rzf"] > 0])) if np.any(arr["value_rzf"] > 0) else None,
            "n_mrt_valid": int(np.sum(arr["value_mrt"] > 0)),
            "n_rzf_valid": int(np.sum(arr["value_rzf"] > 0)),
            "n_kind_mrt": int(np.sum(arr["kind"] == "mrt")),
            "n_kind_rzf": int(np.sum(arr["kind"] == "rzf")),
            "rho_min_mean": float(np.mean(rho_b.min(axis=1))),
            "rho_max_mean": float(np.mean(rho_b.max(axis=1))),
            "rho_all_equal_rho_min_frac": float(np.mean(np.all(np.abs(rho_b - 0.25) < 1e-6, axis=1))),
            "path": path,
        }
        print(f"[data] {split}: n={len(rs)} valid={summary[split]['n_valid']} "
              f"mean_best={summary[split]['value_best_mean']} "
              f"mrt_mean={summary[split]['value_mrt_mean']} rzf_mean={summary[split]['value_rzf_mean']} "
              f"kind mrt/rzf={summary[split]['n_kind_mrt']}/{summary[split]['n_kind_rzf']} "
              f"rho_min_frac={summary[split]['rho_all_equal_rho_min_frac']}", flush=True)
    meta = {
        "spec": spec_kw, "cell_tag": CELL_TAG,
        "starts": {"rc": START_RC, "rho0": 0.25, "names": ["mrt", "rzf"]},
        "teacher": "hdrl.expert._lineage (Alg1<->SCA-B, E_ROUNDS=4, kappa=0) on canonical h; best feasible of 2 starts",
        "seed_bases": {"train": [TRAIN_ENV_SEED_BASE, TRAIN_H_SEED_BASE],
                       "val": [VAL_ENV_SEED_BASE, VAL_H_SEED_BASE]},
        "phase_canonicalized": True, "elapsed_s": round(time.time() - t0, 1),
        "summary": summary,
    }
    with open(os.path.join(args.out_dir, "ordinary_fullbeam_dataset_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"[data] done in {time.time() - t0:.1f}s -> {args.out_dir}", flush=True)


# ===========================================================================
# 2) 训练
# ===========================================================================
def _load_split(path, spec, target):
    from hdrl.fullbeam_policy_ordinary import channel_features

    d = np.load(path, allow_pickle=False)
    h = d["h"]
    g0 = d["g0"]
    vals = d[f"value_{target}"]
    keep = vals > 0
    h, g0, vals = h[keep], g0[keep], vals[keep]
    Wt = d[f"W_{target}"][keep]
    rhot = d[f"rho_{target}"][keep]
    if target == "best":
        Wt, rhot = d["W_best"][keep], d["rho_best"][keep]
    X = np.stack([channel_features(g0[i], h[i], spec) for i in range(len(h))])
    return {
        "X": X.astype(np.float32), "h": h.astype(np.complex64), "W": Wt.astype(np.complex64),
        "rho": rhot.astype(np.float32), "value": vals.astype(np.float64),
        "kind": d["kind"][keep] if "kind" in d else None,
        "env_seed": d["env_seed"][keep] if "env_seed" in d else None,
    }


def cmd_train(args):
    import torch

    from hdrl.common import CellSpec, build_params
    from hdrl.fullbeam_policy_ordinary import (
        FullBeamPolicyOrdinary, imitation_loss, rate_objective,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    spec = CellSpec(**DEFAULT_SPEC)
    p = build_params(spec)
    run_dir = os.path.join(_DRL, "runs", args.tag)
    os.makedirs(run_dir, exist_ok=True)
    data_dir = args.data_dir if args.data_dir else os.path.join(_DRL, "results")
    tr = _load_split(os.path.join(data_dir, "ordinary_fullbeam_dataset_train.npz"), spec, args.target)
    va = _load_split(os.path.join(data_dir, "ordinary_fullbeam_dataset_val.npz"), spec, args.target)
    print(f"[train] kappa=0 target={args.target} train={len(tr['X'])} val={len(va['X'])} "
          f"teacher_train={tr['value'].mean():.1f} teacher_val={va['value'].mean():.1f}", flush=True)
    hidden = tuple(int(v) for v in args.hidden)
    model = FullBeamPolicyOrdinary(spec, p, hidden=hidden, dropout=float(args.dropout),
                                   param=args.param, arch=args.arch, topk=int(args.topk),
                                   pc_min=float(args.pc_min), pc_max=float(args.pc_max))
    mean = tr["X"].mean(axis=0)
    std = tr["X"].std(axis=0) + 1e-6
    model.set_feat_stats(mean, std)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"[train] arch={args.arch} param={args.param} hidden={hidden} dropout={args.dropout} "
          f"sup_loss={args.sup_loss} topk={args.topk} pc_range=({args.pc_min},{args.pc_max}) "
          f"params={n_params}", flush=True)

    Xtr = torch.as_tensor(tr["X"]); Xva = torch.as_tensor(va["X"])
    Wtr = torch.as_tensor(tr["W"]); rhowtr = torch.as_tensor(tr["rho"])
    Wva = torch.as_tensor(va["W"]); rhowva = torch.as_tensor(va["rho"])
    htr = torch.as_tensor(tr["h"]); hva = torch.as_tensor(va["h"])
    n_tr = len(Xtr)
    bs = int(args.batch)
    gen = torch.Generator().manual_seed(args.seed + 7)
    args_clean = {k: v for k, v in vars(args).items() if k != "fn"}
    log = {"args": args_clean, "n_params": n_params, "sup": [], "ft": []}
    margin = float(args.ft_margin)

    @torch.no_grad()
    def val_metrics(m):
        m.eval()
        out = m(Xva)
        rate, short, slack = rate_objective(out["W"], out["rho"], hva, spec, p, return_slack=True)
        im_loss, lw, lr_ = imitation_loss(out, Wva, rhowva)
        margin_pen = torch.relu(margin - slack)
        return {
            "sum_c_mbps_mean": float(rate.mean()),
            "short_mbps_mean": float(short.mean()),
            "slack_mbps_mean": float(slack.mean()),
            "margin_pen_mean": float(margin_pen.mean()),
            "feasible_frac": float((short <= 1e-9).float().mean()),
            "imitation_loss": float(im_loss),
            "loss_w": float(lw), "loss_rho": float(lr_),
        }

    def sel_score(vm):
        # 选 checkpoint：raw sum_c 为主，不可行与贴近可行性边界（余量不足）重罚
        return vm["sum_c_mbps_mean"] - 100.0 * vm["short_mbps_mean"] - 5.0 * vm["margin_pen_mean"]

    # ---------------- phase 1: supervised imitation ----------------
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.wd))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(args.epochs), 1), eta_min=float(args.lr) * 0.05)
    best_val = -1e30
    best_state = None
    best_ep = -1
    t0 = time.time()
    for ep in range(1, int(args.epochs) + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen)
        losses = []
        for s in range(0, n_tr, bs):
            idx = perm[s:s + bs]
            out = model(Xtr[idx])
            if args.sup_loss == "rate":
                rate, short, slack = rate_objective(out["W"], out["rho"], htr[idx], spec, p, return_slack=True)
                margin_pen = torch.relu(margin - slack)
                obj = (rate - float(args.ft_penalty) * short).mean() - float(args.ft_margin_weight) * margin_pen.mean()
                loss = -obj
                if float(args.ft_anchor) > 0:
                    aim, _, _ = imitation_loss(out, Wtr[idx], rhowtr[idx])
                    loss = loss + float(args.ft_anchor) * aim
            else:
                loss, lw, lr_ = imitation_loss(out, Wtr[idx], rhowtr[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        if ep % int(args.eval_every) == 0 or ep == int(args.epochs):
            vm = val_metrics(model)
            sc = sel_score(vm)
            log["sup"].append({"epoch": ep, "loss": float(np.mean(losses)), "select_score": sc, **vm})
            if sc > best_val:
                best_val = sc; best_ep = ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ep % (int(args.eval_every) * 5) == 0 or ep == int(args.epochs):
                print(f"[sup ep{ep:4d}] loss={np.mean(losses):.5f} val_rate={vm['sum_c_mbps_mean']:7.1f} "
                      f"feas={vm['feasible_frac']:.2f} short={vm['short_mbps_mean']:.4f} "
                      f"slack={vm['slack_mbps_mean']:.4f} im={vm['imitation_loss']:.5f} "
                      f"best={best_val:.1f}@{best_ep} ({time.time() - t0:.0f}s)", flush=True)
    if best_state is None:
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    sup_val = val_metrics(model)
    t_sup = time.time() - t0
    ck = {"model": model.state_dict(), "args": args_clean, "spec": DEFAULT_SPEC,
          "arch": args.arch, "param": args.param, "hidden": list(hidden), "feat_dim": model.feat_dim,
          "val": sup_val, "best_epoch": best_ep, "phase": "sup", "n_params": n_params,
          "topk": int(args.topk), "pc_min": float(args.pc_min), "pc_max": float(args.pc_max)}
    torch.save(ck, os.path.join(run_dir, "ckpt_sup.pt"))
    print(f"[sup] best epoch={best_ep} val={sup_val} ({t_sup:.0f}s)", flush=True)

    final_phase = "sup"
    best_ft_ep = -1
    ft_val = None

    # ---------------- phase 2: differentiable rate fine-tuning ----------------
    if int(args.ft_epochs) > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=float(args.ft_lr), weight_decay=float(args.ft_wd))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(args.ft_epochs), eta_min=float(args.ft_lr) * 0.05)
        gen2 = torch.Generator().manual_seed(args.seed + 13)
        ft_best = -1e30
        ft_best_state = None
        ft_best_ep = -1
        t1 = time.time()
        for ep in range(1, int(args.ft_epochs) + 1):
            model.train()
            perm = torch.randperm(n_tr, generator=gen2)
            rates = []
            for s in range(0, n_tr, bs):
                idx = perm[s:s + bs]
                out = model(Xtr[idx])
                rate, short, slack = rate_objective(out["W"], out["rho"], htr[idx], spec, p, return_slack=True)
                margin_pen = torch.relu(margin - slack)
                obj = (rate - float(args.ft_penalty) * short).mean() - float(args.ft_margin_weight) * margin_pen.mean()
                loss = -obj
                if float(args.ft_anchor) > 0:
                    aim, _, _ = imitation_loss(out, Wtr[idx], rhowtr[idx])
                    loss = loss + float(args.ft_anchor) * aim
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                rates.append(float(rate.mean()))
            sched.step()
            if ep % int(args.eval_every) == 0 or ep == int(args.ft_epochs):
                vm = val_metrics(model)
                sc = sel_score(vm)
                log["ft"].append({"epoch": ep, "train_rate": float(np.mean(rates)), "select_score": sc, **vm})
                if sc > ft_best:
                    ft_best = sc; ft_best_ep = ep
                    ft_best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if ep % (int(args.eval_every) * 5) == 0 or ep == int(args.ft_epochs):
                    print(f"[ft  ep{ep:4d}] train_rate={np.mean(rates):7.1f} val_rate={vm['sum_c_mbps_mean']:7.1f} "
                          f"feas={vm['feasible_frac']:.2f} short={vm['short_mbps_mean']:.4f} "
                          f"slack={vm['slack_mbps_mean']:.4f} im={vm['imitation_loss']:.5f} "
                          f"best={ft_best:.1f}@{ft_best_ep} ({time.time() - t1:.0f}s)", flush=True)
        if ft_best_state is not None:
            model.load_state_dict(ft_best_state)
            ft_val = val_metrics(model)
            final_phase = "ft"
            best_ft_ep = ft_best_ep
            torch.save({"model": model.state_dict(), "args": args_clean, "spec": DEFAULT_SPEC,
                        "arch": args.arch, "param": args.param, "hidden": list(hidden),
                        "feat_dim": model.feat_dim, "val": ft_val, "best_epoch": ft_best_ep,
                        "phase": "ft", "n_params": n_params, "sup_val": sup_val,
                        "topk": int(args.topk), "pc_min": float(args.pc_min), "pc_max": float(args.pc_max)},
                       os.path.join(run_dir, "ckpt_best.pt"))
        t_ft = time.time() - t1
        log["final"] = {"sup_val": sup_val, "ft_val": ft_val,
                        "teacher_val_mean": float(va["value"].mean()),
                        "teacher_train_mean": float(tr["value"].mean())}
        print(f"[ft] best epoch={ft_best_ep} val={ft_val} ({t_ft:.0f}s)", flush=True)
    else:
        t_ft = 0.0
        torch.save({"model": model.state_dict(), "args": args_clean, "spec": DEFAULT_SPEC,
                    "arch": args.arch, "param": args.param, "hidden": list(hidden),
                    "feat_dim": model.feat_dim, "val": sup_val, "best_epoch": best_ep,
                    "phase": "sup", "n_params": n_params,
                    "topk": int(args.topk), "pc_min": float(args.pc_min), "pc_max": float(args.pc_max)},
                   os.path.join(run_dir, "ckpt_best.pt"))
        log["final"] = {"sup_val": sup_val, "ft_val": None,
                        "teacher_val_mean": float(va["value"].mean()),
                        "teacher_train_mean": float(tr["value"].mean())}

    elapsed = time.time() - t0
    log["elapsed_s"] = round(elapsed, 1)
    log["elapsed_sup_s"] = round(t_sup, 1)
    log["elapsed_ft_s"] = round(t_ft, 1)
    with open(os.path.join(run_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=1)

    # 紧凑报告（含训练耗时、教师均值、验证 raw mean、可行率、best epoch）
    final_val = ft_val if final_phase == "ft" else sup_val
    report = {
        "tag": args.tag, "spec": DEFAULT_SPEC, "cell_tag": CELL_TAG,
        "arch": args.arch, "param": args.param, "hidden": list(hidden), "dropout": float(args.dropout),
        "sup_loss": args.sup_loss, "topk": int(args.topk),
        "pc_min": float(args.pc_min), "pc_max": float(args.pc_max),
        "n_params": int(n_params), "seed": int(args.seed), "target": args.target,
        "n_train": int(len(tr["X"])), "n_val": int(len(va["X"])),
        "teacher_train_mean_mbps": float(tr["value"].mean()),
        "teacher_val_mean_mbps": float(va["value"].mean()),
        "teacher_val_median_mbps": float(np.median(va["value"])),
        "teacher_val_min_mbps": float(va["value"].min()),
        "teacher_val_max_mbps": float(va["value"].max()),
        "sup": {"best_epoch": int(best_ep), "val": sup_val, "select_score": float(best_val)},
        "ft": {"best_epoch": int(best_ft_ep), "val": ft_val},
        "final_phase": final_phase, "best_epoch": int(best_ft_ep if final_phase == "ft" else best_ep),
        "final_val": final_val,
        "val_raw_mean_mbps": final_val["sum_c_mbps_mean"],
        "val_feasible_frac": final_val["feasible_frac"],
        "val_imitation_loss": final_val["imitation_loss"],
        "elapsed_s": round(elapsed, 1), "elapsed_sup_s": round(t_sup, 1), "elapsed_ft_s": round(t_ft, 1),
        "run_dir": run_dir, "ckpt_best": os.path.join(run_dir, "ckpt_best.pt"),
        "data": {"train": os.path.join(data_dir, "ordinary_fullbeam_dataset_train.npz"),
                 "val": os.path.join(data_dir, "ordinary_fullbeam_dataset_val.npz")},
        "train_final": log["final"],
    }
    rep_path = os.path.join(_DRL, "results", f"ordinary_fullbeam_train_report_{args.tag}.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"[train] report -> {rep_path}", flush=True)
    print(f"[train] done -> {run_dir} ({elapsed:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--n-train", type=int, default=300)
    d.add_argument("--n-val", type=int, default=48)
    d.add_argument("--workers", type=int, default=10)
    d.add_argument("--out-dir", default=os.path.join(_DRL, "results"))
    d.set_defaults(fn=cmd_data)
    t = sub.add_parser("train")
    t.add_argument("--tag", default="ordinary_fullbeam_equiv_v1")
    t.add_argument("--arch", default="equiv", choices=["equiv", "equiv_topk", "mlp"])
    t.add_argument("--sup-loss", default="imitation", choices=["imitation", "rate"],
                   help="phase-1 loss: imitation of teacher (rho,W) or the exact kappa=0 rate objective")
    t.add_argument("--topk", type=int, default=4, help="active private streams for arch=equiv_topk")
    t.add_argument("--pc-min", type=float, default=0.05)
    t.add_argument("--pc-max", type=float, default=0.60)
    t.add_argument("--param", default="share", choices=["share", "direct"])
    t.add_argument("--target", default="best", choices=["best", "mrt", "rzf"])
    t.add_argument("--hidden", nargs="+", default=["64", "64"])
    t.add_argument("--dropout", type=float, default=0.0)
    t.add_argument("--epochs", type=int, default=300)
    t.add_argument("--ft-epochs", type=int, default=300)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--wd", type=float, default=1e-4)
    t.add_argument("--ft-lr", type=float, default=3e-4)
    t.add_argument("--ft-wd", type=float, default=0.0)
    t.add_argument("--ft-penalty", type=float, default=20.0)
    t.add_argument("--ft-margin", type=float, default=0.01,
                   help="desired feasibility slack r0c - sum a_lo (Mbps) in rate fine-tuning")
    t.add_argument("--ft-margin-weight", type=float, default=5.0)
    t.add_argument("--ft-anchor", type=float, default=0.0)
    t.add_argument("--eval-every", type=int, default=10)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--data-dir", default="")
    t.set_defaults(fn=cmd_train)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
