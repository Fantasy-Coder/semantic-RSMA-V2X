# -*- coding: utf-8 -*-
"""pretrain_fullbeam.py —— 完整复波束策略的离线专家数据集生成 + 监督模仿 + 可微速率微调。

两步（在 drl/ 下执行）：
  # 1) 并行生成离线专家数据集（每个信道 2 个 SCA 起点：MRT rc=0.40 与 RZF rc=0.40）
  ..\\envs\\rsma_sem\\python.exe scripts\\pretrain_fullbeam.py data --n-train 300 --n-val 48 --workers 8
  # 2) 训练 MLP：先监督模仿专家 W*，再以 evaluate_rsma_b 的可微等价做速率微调
  ..\\envs\\rsma_sem\\python.exe scripts\\pretrain_fullbeam.py train --tag mlp_share --param share --target best

口径说明
--------
* 信道：训练 (env_seed,h_seed)=(5000+i,710000+i)，验证 (6000+j,800000+j)，与 hdrl.common 的
  TRAIN/VAL 种子空间一致；评估另用独立 seeds 3000-3023 / 4000-4023。
* 逐用户相位规范化 h_can=canonicalize_h(h)：任何 |h_k^H w| 不变 ⇒ 问题最优值/最优 W 不变，
  且 W* 成为信道的确定函数。专家与特征都在 h_can 上计算，评估时用原 h 评估（速率相同）。
* 专家：对 h_can 用 hdrl.expert._lineage 跑 2 条单起点 SCA（MRT/RZF @ rho_c=0.40, rho0=0.25），
  取可行者中 value 最大者作为监督目标 W*/rho*；另记录两条轨迹的值用于分析。
* 不修改任何既有文件；产物仅写到 results/fullbeam_* 与 runs/fullbeam_*。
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
START_RC = 0.40        # 两个稳健起点：MRT/RZF @ rho_c=0.40（rho0=0.25）
DEFAULT_SPEC = dict(K=8, M=4, eta=0.6, kappa=0.5, s_bar=5.0e7, rho_c=0.25)


# ===========================================================================
# 1) 数据生成 worker
# ===========================================================================
def _gen_one(task):
    from hdrl.common import CellSpec, build_params, make_channel, evaluate
    from hdrl.expert import _lineage, starts_for
    from hdrl.fullbeam_policy import canonicalize_h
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
    for name, si in (("mrt", i_mrt), ("rzf", i_rzf)):
        W0 = starts[si][1]
        b, stop = _lineage(h, rho0, W0, p, spec)
        if b is None:
            out[f"value_{name}"] = -1.0
            out[f"W_{name}"] = np.zeros((spec.K + 1, spec.M), dtype=complex)
            out[f"rho_{name}"] = rho0.copy()
            out[f"stop_{name}"] = str(stop)
        else:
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
        out["W_best"] = np.zeros((spec.K + 1, spec.M), dtype=complex)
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

    from hdrl.common import CellSpec, build_params

    spec_kw = dict(DEFAULT_SPEC)
    spec = CellSpec(**spec_kw)
    tasks = [("train", i, spec_kw) for i in range(args.n_train)] + [
        ("val", j, spec_kw) for j in range(args.n_val)
    ]
    print(f"[data] {len(tasks)} channels, {args.workers} workers, 2 SCA starts each", flush=True)
    t0 = time.time()
    recs = []
    with mp.Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_gen_one, tasks, chunksize=1)):
            recs.append(r)
            if (k + 1) % 10 == 0 or k + 1 == len(tasks):
                print(f"[data] {k + 1}/{len(tasks)} elapsed={time.time() - t0:.1f}s", flush=True)
    recs.sort(key=lambda r: (r["split"] != "train", r["idx"]))
    unmasked = 0
    summary = {}
    for split in ("train", "val"):
        rs = [r for r in recs if r["split"] == split]
        bad = [k for k, r in enumerate(rs) if r["value_best"] <= 0]
        if bad:
            unmasked = len(bad)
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
        path = os.path.join(args.out_dir, f"fullbeam_dataset_{split}.npz")
        np.savez_compressed(path, **arr)
        vb = arr["value_best"]
        summary[split] = {
            "n": len(rs),
            "n_valid": int(np.sum(vb > 0)),
            "value_best_mean": float(np.mean(vb[vb > 0])) if np.any(vb > 0) else None,
            "value_mrt_mean": float(np.mean(arr["value_mrt"][arr["value_mrt"] > 0])) if np.any(arr["value_mrt"] > 0) else None,
            "value_rzf_mean": float(np.mean(arr["value_rzf"][arr["value_rzf"] > 0])) if np.any(arr["value_rzf"] > 0) else None,
            "n_mrt_valid": int(np.sum(arr["value_mrt"] > 0)),
            "n_rzf_valid": int(np.sum(arr["value_rzf"] > 0)),
            "n_kind_mrt": int(np.sum(arr["kind"] == "mrt")),
            "n_kind_rzf": int(np.sum(arr["kind"] == "rzf")),
            "path": path,
        }
        print(f"[data] {split}: n={len(rs)} valid={summary[split]['n_valid']} "
              f"mean_best={summary[split]['value_best_mean']} "
              f"mrt_mean={summary[split]['value_mrt_mean']} rzf_mean={summary[split]['value_rzf_mean']} "
              f"kind mrt/rzf={summary[split]['n_kind_mrt']}/{summary[split]['n_kind_rzf']}", flush=True)
    meta = {
        "spec": spec_kw, "starts": {"rc": START_RC, "rho0": 0.25, "names": ["mrt", "rzf"]},
        "seed_bases": {"train": [TRAIN_ENV_SEED_BASE, TRAIN_H_SEED_BASE],
                       "val": [VAL_ENV_SEED_BASE, VAL_H_SEED_BASE]},
        "phase_canonicalized": True, "elapsed_s": round(time.time() - t0, 1),
        "summary": summary,
    }
    with open(os.path.join(args.out_dir, "fullbeam_dataset_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"[data] done in {time.time() - t0:.1f}s -> {args.out_dir}", flush=True)


# ===========================================================================
# 2) 训练
# ===========================================================================
def _load_split(path, spec, target):
    from hdrl.fullbeam_policy import channel_features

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
    }


def _rand_phase(shape, gen):
    import torch

    return torch.rand(shape, generator=gen) * (2.0 * np.pi) - np.pi


def _rotate_mrt(x, ph, K, M):
    """对特征中的 mrt 实/虚部做逐用户相位旋转（相位不变性数据增强）。"""
    import torch

    k_real = x[:, : K * M].view(-1, K, M)
    k_imag = x[:, K * M: 2 * K * M].view(-1, K, M)
    c = torch.cos(ph)[:, :, None]
    s = torch.sin(ph)[:, :, None]
    r2 = c * k_real - s * k_imag
    i2 = s * k_real + c * k_imag
    rest = x[:, 2 * K * M:]
    return torch.cat([r2.reshape(x.shape[0], -1), i2.reshape(x.shape[0], -1), rest], dim=1)


def _rotate_h(h, ph):
    import torch

    c = torch.cos(ph)[:, :, None]
    s = torch.sin(ph)[:, :, None]
    return torch.complex(c * h.real - s * h.imag, s * h.real + c * h.imag)


def cmd_train(args):
    import torch

    from hdrl.common import CellSpec, build_params, evaluate
    from hdrl.fullbeam_policy import (
        FullBeamPolicy, channel_features, imitation_loss, rate_objective,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    spec = CellSpec(**DEFAULT_SPEC)
    p = build_params(spec)
    K, M = int(spec.K), int(spec.M)
    run_dir = os.path.join(_DRL, "runs", args.tag)
    os.makedirs(run_dir, exist_ok=True)
    tr = _load_split(os.path.join(_DRL, "results", "fullbeam_dataset_train.npz"), spec, args.target)
    va = _load_split(os.path.join(_DRL, "results", "fullbeam_dataset_val.npz"), spec, args.target)
    print(f"[train] target={args.target} train={len(tr['X'])} val={len(va['X'])} "
          f"teacher_train={tr['value'].mean():.1f} teacher_val={va['value'].mean():.1f}", flush=True)
    hidden = tuple(int(v) for v in args.hidden)
    model = FullBeamPolicy(spec, p, hidden=hidden, dropout=float(args.dropout), param=args.param)
    mean = tr["X"].mean(axis=0)
    std = tr["X"].std(axis=0) + 1e-6
    model.set_feat_stats(mean, std)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"[train] model param={args.param} hidden={hidden} dropout={args.dropout} "
          f"params={n_params}", flush=True)

    Xtr = torch.as_tensor(tr["X"]); Xva = torch.as_tensor(va["X"])
    Wtr = torch.as_tensor(tr["W"]); rhowtr = torch.as_tensor(tr["rho"])
    Wva = torch.as_tensor(va["W"]); rhowva = torch.as_tensor(va["rho"])
    htr = torch.as_tensor(tr["h"]); hva = torch.as_tensor(va["h"])
    # 标准化后的特征张量（标准化后再做相位增广，等价于先增广未标准化值，近似即可）
    mu = torch.as_tensor(mean); sd = torch.as_tensor(std)

    def std_feats(x):
        return (x - mu) / sd

    n_tr = len(Xtr)
    bs = int(args.batch)
    gen = torch.Generator().manual_seed(args.seed + 7)
    args_clean = {k: v for k, v in vars(args).items() if k != "fn"}
    log = {"args": args_clean, "n_params": n_params, "sup": [], "ft": []}

    @torch.no_grad()
    def val_metrics(m):
        m.eval()
        out = m(std_feats(Xva))
        rate, short = rate_objective(out["W"], out["rho"], hva, spec, p)
        im_loss, lw, lr_ = imitation_loss(out, Wva, rhowva)
        return {
            "sum_c_mbps_mean": float(rate.mean()),
            "short_mbps_mean": float(short.mean()),
            "feasible_frac": float((short <= 1e-3).float().mean()),
            "imitation_loss": float(im_loss),
            "loss_w": float(lw), "loss_rho": float(lr_),
        }

    # ---------------- phase 1: supervised imitation ----------------
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.wd))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(args.epochs), eta_min=float(args.lr) * 0.05)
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
            xb = Xtr[idx]
            if args.aug_phase:
                ph = _rand_phase((len(idx), K), gen)
                # 标准化后的 mrt 部分做旋转（旋转与逐维标准化可交换）
                xb = _rotate_mrt(xb, ph, K, M)
            out = model(std_feats(xb))
            loss, lw, lr_ = imitation_loss(out, Wtr[idx], rhowtr[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        if ep % int(args.eval_every) == 0 or ep == int(args.epochs):
            vm = val_metrics(model)
            log["sup"].append({"epoch": ep, "loss": float(np.mean(losses)), **vm})
            if vm["sum_c_mbps_mean"] > best_val:
                best_val = vm["sum_c_mbps_mean"]; best_ep = ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ep % (int(args.eval_every) * 5) == 0 or ep == int(args.epochs):
                print(f"[sup ep{ep:4d}] loss={np.mean(losses):.5f} val_rate={vm['sum_c_mbps_mean']:7.1f} "
                      f"feas={vm['feasible_frac']:.2f} im={vm['imitation_loss']:.5f} "
                      f"best={best_val:.1f}@{best_ep} ({time.time() - t0:.0f}s)", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"model": model.state_dict(), "args": args_clean, "spec": DEFAULT_SPEC,
                "param": args.param, "hidden": list(hidden), "feat_dim": model.feat_dim,
                "val": val_metrics(model), "best_epoch": best_ep, "phase": "sup"},
               os.path.join(run_dir, "ckpt_sup.pt"))
    sup_val = val_metrics(model)
    print(f"[sup] best epoch={best_ep} val={sup_val}", flush=True)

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
                hb = htr[idx]
                if args.aug_phase:
                    ph = _rand_phase((len(idx), K), gen2)
                    hb = _rotate_h(hb, ph)
                xb = Xtr[idx].clone()
                if args.aug_phase:
                    xb = _rotate_mrt(xb, ph, K, M)
                out = model(std_feats(xb))
                rate, short = rate_objective(out["W"], out["rho"], hb, spec, p)
                obj = (rate - float(args.ft_penalty) * short).mean()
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
                log["ft"].append({"epoch": ep, "train_rate": float(np.mean(rates)), **vm})
                if vm["sum_c_mbps_mean"] > ft_best:
                    ft_best = vm["sum_c_mbps_mean"]; ft_best_ep = ep
                    ft_best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if ep % (int(args.eval_every) * 5) == 0 or ep == int(args.ft_epochs):
                    print(f"[ft  ep{ep:4d}] train_rate={np.mean(rates):7.1f} val_rate={vm['sum_c_mbps_mean']:7.1f} "
                          f"feas={vm['feasible_frac']:.2f} im={vm['imitation_loss']:.5f} "
                          f"best={ft_best:.1f}@{ft_best_ep} ({time.time() - t1:.0f}s)", flush=True)
        if ft_best_state is not None:
            model.load_state_dict(ft_best_state)
            torch.save({"model": ft_best_state, "args": args_clean, "spec": DEFAULT_SPEC,
                        "param": args.param, "hidden": list(hidden), "feat_dim": model.feat_dim,
                        "val": val_metrics(model), "best_epoch": ft_best_ep, "phase": "ft"},
                       os.path.join(run_dir, "ckpt_best.pt"))
        # ckpt_sup 也保存一份为 ckpt_sup.pt，最终选 ckpt_best.pt（验证集最优）
        ft_val = val_metrics(model)
        log["final"] = {"sup_val": sup_val, "ft_val": ft_val,
                        "teacher_val_mean": float(va["value"].mean())}
        print(f"[ft] best epoch={ft_best_ep} val={ft_val}", flush=True)
    else:
        torch.save({"model": model.state_dict(), "args": args_clean, "spec": DEFAULT_SPEC,
                    "param": args.param, "hidden": list(hidden), "feat_dim": model.feat_dim,
                    "val": sup_val, "best_epoch": best_ep, "phase": "sup"},
                   os.path.join(run_dir, "ckpt_best.pt"))
        log["final"] = {"sup_val": sup_val, "teacher_val_mean": float(va["value"].mean())}
    log["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(run_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=1)
    print(f"[train] done -> {run_dir} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--n-train", type=int, default=300)
    d.add_argument("--n-val", type=int, default=48)
    d.add_argument("--workers", type=int, default=8)
    d.add_argument("--out-dir", default=os.path.join(_DRL, "results"))
    d.set_defaults(fn=cmd_data)
    t = sub.add_parser("train")
    t.add_argument("--tag", default="fullbeam_mlp_share")
    t.add_argument("--param", default="share", choices=["share", "direct"])
    t.add_argument("--target", default="best", choices=["best", "mrt", "rzf"])
    t.add_argument("--hidden", nargs="+", default=["256", "256"])
    t.add_argument("--dropout", type=float, default=0.0)
    t.add_argument("--epochs", type=int, default=300)
    t.add_argument("--ft-epochs", type=int, default=200)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--wd", type=float, default=1e-4)
    t.add_argument("--ft-lr", type=float, default=3e-4)
    t.add_argument("--ft-wd", type=float, default=1e-4)
    t.add_argument("--ft-penalty", type=float, default=10.0)
    t.add_argument("--ft-anchor", type=float, default=0.0)
    t.add_argument("--aug-phase", action="store_true", default=True)
    t.add_argument("--no-aug-phase", dest="aug_phase", action="store_false")
    t.add_argument("--eval-every", type=int, default=10)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(fn=cmd_train)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
