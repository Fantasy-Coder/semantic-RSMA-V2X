# -*- coding: utf-8 -*-
"""train_fullbeam_v2.py —— 普通 PSCom-RSMA (kappa=0) 结构化全通道基波束策略训练。

仅新增产物：runs/ordinary_fullbeam_v2*/ 与 results/ordinary_fullbeam_v2*。
数据只读复用 results/ordinary_fullbeam_dataset_{train,val}.npz（教师标签仅作参考，
本训练直接从可微 kappa=0 速率目标优化，不依赖教师 W 的任意活跃集）。
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import argparse
import json
import sys
import time

import numpy as np

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

SPEC_KW = dict(K=8, M=4, eta=0.6, kappa=0.0, s_bar=5.0e7, rho_c=0.25)


def _load_split(path, spec):
    from hdrl.fullbeam_policy_ordinary import channel_features

    d = np.load(path, allow_pickle=False)
    h = d["h"]
    g0 = d["g0"]
    vals = d["value_best"]
    keep = vals > 0
    h, g0, vals = h[keep], g0[keep], vals[keep]
    X = np.stack([channel_features(g0[i], h[i], spec) for i in range(len(h))])
    return {"X": X.astype(np.float32), "h": h.astype(np.complex64),
            "value": vals.astype(np.float64)}


def cmd_train(args):
    import torch

    from hdrl.common import CellSpec, build_params, evaluate
    from hdrl.fullbeam_policy_ordinary import canonicalize_h, rate_objective
    from hdrl.fullbeam_policy_v2 import FullBeamPolicyV2, policy_forward_v2_np

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(int(args.threads))
    spec = CellSpec(**SPEC_KW)
    p = build_params(spec)
    run_dir = os.path.join(_DRL, "runs", args.tag)
    os.makedirs(run_dir, exist_ok=True)
    data_dir = args.data_dir if args.data_dir else os.path.join(_DRL, "results")
    tr = _load_split(os.path.join(data_dir, "ordinary_fullbeam_dataset_train.npz"), spec)
    va = _load_split(os.path.join(data_dir, "ordinary_fullbeam_dataset_val.npz"), spec)
    print(f"[v2] train={len(tr['X'])} val={len(va['X'])} teacher_train={tr['value'].mean():.1f} "
          f"teacher_val={va['value'].mean():.1f}", flush=True)
    model = FullBeamPolicyV2(spec, p, hid=int(args.hid), dropout=float(args.dropout),
                             pc_min=float(args.pc_min), pc_max=float(args.pc_max),
                             rho_max=float(args.rho_max), temp=float(args.temp),
                             rzf_reg=float(args.rzf_reg))
    model.set_feat_stats(np.zeros(model.feat_dim), np.ones(model.feat_dim))
    n_params = sum(q.numel() for q in model.parameters())
    print(f"[v2] hid={args.hid} params={n_params} temp={args.temp} pc=({args.pc_min},{args.pc_max}) "
          f"rho_max={args.rho_max}", flush=True)
    Xtr = torch.as_tensor(tr["X"]); Xva = torch.as_tensor(va["X"])
    htr = torch.as_tensor(tr["h"]); hva = torch.as_tensor(va["h"])
    n_tr = len(Xtr)
    bs = int(args.batch)
    gen = torch.Generator().manual_seed(int(args.seed) + 7)
    args_clean = {k: v for k, v in vars(args).items() if k != "fn"}
    margin = float(args.margin)
    log = {"args": args_clean, "n_params": n_params, "hist": []}

    @torch.no_grad()
    def val_metrics(m):
        m.eval()
        out = m(Xva)
        rate, short, slack = rate_objective(out["W"], out["rho"], hva, spec, p, return_slack=True)
        margin_pen = torch.relu(margin - slack)
        pw = out["p"]
        return {
            "sum_c_mbps_mean": float(rate.mean()),
            "short_mbps_mean": float(short.mean()),
            "slack_mbps_mean": float(slack.mean()),
            "margin_pen_mean": float(margin_pen.mean()),
            "feasible_frac": float((short <= 1e-9).float().mean()),
            "pcf_mean": float((pw[:, 0] / pw.sum(dim=-1)).mean()),
            "n_active_priv_mean": float(((pw[:, 1:] > 0.02 * pw.sum(dim=-1, keepdim=True)).sum(dim=-1)).float().mean()),
            "rho_mean": float(out["rho"].mean()),
        }

    def sel_score(vm):
        return vm["sum_c_mbps_mean"] - 100.0 * vm["short_mbps_mean"] - 5.0 * vm["margin_pen_mean"]

    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.wd))
    epochs = int(args.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=float(args.lr) * 0.02)
    best_val = -1e30
    best_state = None
    best_ep = -1
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen)
        losses = []
        for s in range(0, n_tr, bs):
            idx = perm[s:s + bs]
            out = model(Xtr[idx])
            rate, short, slack = rate_objective(out["W"], out["rho"], htr[idx], spec, p, return_slack=True)
            margin_pen = torch.relu(margin - slack)
            loss = (-rate + float(args.short_pen) * short + float(args.margin_w) * margin_pen).mean()
            if float(args.ent) > 0:
                logits = out["logits"] / float(args.temp)
                lp = torch.log_softmax(logits, dim=-1)
                ent = -(torch.softmax(logits, dim=-1) * lp).sum(dim=-1).mean()
                loss = loss + float(args.ent) * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        if ep % int(args.eval_every) == 0 or ep == 1 or ep == epochs:
            vm = val_metrics(model)
            sc = sel_score(vm)
            log["hist"].append({"epoch": ep, "loss": float(np.mean(losses)), "select_score": sc, **vm})
            improved = sc > best_val
            if improved:
                best_val = sc; best_ep = ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ep == 1 or ep % (int(args.eval_every) * 5) == 0 or ep == epochs or improved:
                print(f"[ep{ep:4d}] loss={np.mean(losses):8.2f} val_rate={vm['sum_c_mbps_mean']:7.1f} "
                      f"feas={vm['feasible_frac']:.3f} short={vm['short_mbps_mean']:.3f} "
                      f"slack={vm['slack_mbps_mean']:7.2f} pcf={vm['pcf_mean']:.3f} "
                      f"nact={vm['n_active_priv_mean']:.2f} rho={vm['rho_mean']:.3f} "
                      f"best={best_val:.1f}@{best_ep} ({time.time() - t0:.0f}s)", flush=True)
    if best_state is None:
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    final_val = val_metrics(model)
    # 用真值 numpy 评估器复核验证集（canonical h 与原 h 速率相同）
    true_rows = []
    for i in range(len(va["X"])):
        g0 = np.power(10.0, 10.0 * va["X"][i, 2 * spec.K * spec.M: 2 * spec.K * spec.M + spec.K].astype(np.float64))
        h = va["h"][i].astype(np.complex128)
        rho, W = policy_forward_v2_np(model, g0, h, spec)
        ev = evaluate(h, W, rho, p, spec)
        true_rows.append((float(ev["sum_c_mbps"]), bool(ev["feasible"])))
    true_rate = float(np.mean([r[0] for r in true_rows]))
    true_feas = float(np.mean([r[1] for r in true_rows]))
    elapsed = time.time() - t0
    ck = {"model": model.state_dict(), "args": args_clean, "spec": SPEC_KW, "arch": "v2_attn_basis",
          "hid": int(args.hid), "feat_dim": model.feat_dim, "n_params": n_params,
          "best_epoch": int(best_ep), "val": final_val, "val_true_raw_mean_mbps": true_rate,
          "val_true_feasible_frac": true_feas, "elapsed_s": round(elapsed, 1)}
    torch.save(ck, os.path.join(run_dir, "ckpt_best.pt"))
    log["final"] = {"best_epoch": int(best_ep), "val": final_val, "val_true_raw_mean_mbps": true_rate,
                    "val_true_feasible_frac": true_feas, "elapsed_s": round(elapsed, 1)}
    with open(os.path.join(run_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=1)
    report = {
        "tag": args.tag, "method": "v2 structured: full-channel MRT/RZF basis complex linear-combination "
        "directions (permutation-equivariant attention coefficients) + decoupled common sigmoid power "
        "+ private softmax shares + free sigmoid rho; trained with differentiable kappa=0 rate + slack penalty",
        "n_params": int(n_params), "hid": int(args.hid), "args": args_clean,
        "n_train": len(tr["X"]), "n_val": len(va["X"]),
        "teacher_train_mean_mbps": float(tr["value"].mean()),
        "teacher_val_mean_mbps": float(va["value"].mean()),
        "best_epoch": int(best_ep), "val": final_val,
        "val_raw_mean_mbps": true_rate, "val_feasible_frac": true_feas,
        "elapsed_s": round(elapsed, 1), "run_dir": run_dir,
        "ckpt_best": os.path.join(run_dir, "ckpt_best.pt"),
    }
    rep_path = os.path.join(_DRL, "results", f"ordinary_fullbeam_v2_train_report_{args.tag}.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"[v2] best_epoch={best_ep} val_true_raw={true_rate:.1f} feasible={true_feas:.3f} ({elapsed:.0f}s)", flush=True)
    print(f"[v2] report -> {rep_path}", flush=True)


def cmd_train_selector(args):
    """学习式活跃集选择器：以全部 70 个 ZF 候选的闭式速率为软标签训练。"""
    import torch

    from hdrl.common import CellSpec, build_params
    from hdrl.fullbeam_policy_ordinary import channel_features
    from hdrl.fullbeam_policy_v2 import SubsetSelectorMLP, zf_candidate_tables

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(int(args.threads))
    spec = CellSpec(**SPEC_KW)
    p = build_params(spec)
    run_dir = os.path.join(_DRL, "runs", args.tag)
    os.makedirs(run_dir, exist_ok=True)
    data_dir = args.data_dir if args.data_dir else os.path.join(_DRL, "results")
    tr = _load_split(os.path.join(data_dir, "ordinary_fullbeam_dataset_train.npz"), spec)
    va = _load_split(os.path.join(data_dir, "ordinary_fullbeam_dataset_val.npz"), spec)
    g0_all = {
        "train": np.load(os.path.join(data_dir, "ordinary_fullbeam_dataset_train.npz"))["g0"],
        "val": np.load(os.path.join(data_dir, "ordinary_fullbeam_dataset_val.npz"))["g0"],
    }
    keep = {
        "train": np.load(os.path.join(data_dir, "ordinary_fullbeam_dataset_train.npz"))["value_best"] > 0,
        "val": np.load(os.path.join(data_dir, "ordinary_fullbeam_dataset_val.npz"))["value_best"] > 0,
    }
    Xtr = tr["X"]; Xva = va["X"]
    t0 = time.time()

    def score_split(split):
        d = np.load(os.path.join(data_dir, f"ordinary_fullbeam_dataset_{split}.npz"))
        hh = d["h"][keep[split]]
        gg = d["g0"][keep[split]]
        S = np.stack([zf_candidate_tables(hh[i], gg[i], spec, p)["scores"] for i in range(len(hh))])
        return S.astype(np.float64)

    Str = score_split("train")
    Sva = score_split("val")
    or_tr = float(Str.max(axis=1).mean()); or_va = float(Sva.max(axis=1).mean())
    print(f"[selector] data={len(Xtr)}/{len(Xva)} oracle train={or_tr:.1f} val={or_va:.1f} "
          f"teacher val={va['value'].mean():.1f} prep={time.time() - t0:.0f}s", flush=True)
    hidden = tuple(int(v) for v in args.sel_hidden)
    model = SubsetSelectorMLP(spec, n_cand=Str.shape[1], hidden=hidden)
    model.set_feat_stats(Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-6)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"[selector] hidden={hidden} params={n_params} tau={args.tau}", flush=True)
    Xtr_t = torch.as_tensor(Xtr); Xva_t = torch.as_tensor(Xva)
    Str_t = torch.as_tensor(Str); Sva_t = torch.as_tensor(Sva)
    valid_tr = Str_t > 0
    # 软标签：每个样本在可行候选上的 softmax(score/tau)；不可行候选置 -1e9
    soft_tr = torch.softmax(torch.where(valid_tr, Str_t / float(args.tau), torch.full_like(Str_t, -1e9)), dim=-1)
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.wd))
    epochs = int(args.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=float(args.lr) * 0.02)
    n_tr = len(Xtr); bs = int(args.batch)
    gen = torch.Generator().manual_seed(int(args.seed) + 7)
    best_val = -1e30; best_state = None; best_ep = -1; best_oracle_frac = 0.0
    hist = []
    t1 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen)
        losses = []
        for s in range(0, n_tr, bs):
            idx = perm[s:s + bs]
            logits = model(Xtr_t[idx])
            logp = torch.log_softmax(logits, dim=-1)
            loss = -(soft_tr[idx] * logp).sum(dim=-1).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        if ep % int(args.eval_every) == 0 or ep == 1 or ep == epochs:
            model.eval()
            with torch.no_grad():
                lv = model(Xva_t)
                idx = lv.argmax(dim=-1)
                val_raw = float(Sva_t[torch.arange(len(idx)), idx].mean())
                val_feas = float((Sva_t[torch.arange(len(idx)), idx] > 0).float().mean())
                top1 = float((idx == Sva_t.argmax(dim=-1)).float().mean())
            hist.append({"epoch": ep, "loss": float(np.mean(losses)), "val_raw_mbps": val_raw,
                         "val_feasible_frac": val_feas, "val_top1_oracle": top1})
            if val_raw > best_val:
                best_val = val_raw; best_ep = ep; best_oracle_frac = top1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ep == 1 or ep % (int(args.eval_every) * 5) == 0 or ep == epochs:
                print(f"[sel ep{ep:4d}] loss={np.mean(losses):.4f} val_raw={val_raw:7.1f} "
                      f"top1={top1:.2f} best={best_val:.1f}@{best_ep} ({time.time() - t1:.0f}s)", flush=True)
    model.load_state_dict(best_state)
    elapsed = time.time() - t0
    ck = {"selector": model.state_dict(), "spec": SPEC_KW, "arch": "v2_zf_selector",
          "sel_hidden": list(hidden), "feat_dim": model.feat_dim, "n_params": n_params,
          "best_epoch": int(best_ep), "val_raw_mean_mbps": best_val,
          "val_oracle_raw_mean_mbps": or_va, "val_top1_oracle": best_oracle_frac,
          "args": {k: v for k, v in vars(args).items() if k != "fn"}, "elapsed_s": round(elapsed, 1)}
    torch.save(ck, os.path.join(run_dir, "ckpt_best.pt"))
    log = {"args": {k: v for k, v in vars(args).items() if k != "fn"}, "n_params": n_params,
           "hist": hist, "final": {"best_epoch": int(best_ep), "val_raw_mbps": best_val,
                                    "val_oracle_raw_mbps": or_va, "val_top1_oracle": best_oracle_frac,
                                    "elapsed_s": round(elapsed, 1)}}
    with open(os.path.join(run_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=1)
    report = {
        "tag": args.tag, "method": "v2 structured ZF active-set family: learned selector MLP (77 -> 70 "
        "candidate scores, soft-label KL to closed-form candidate rates) + closed-form ZF beams on active "
        "set, waterfilling private power, common weighted-MRT beam with minimal feasible power, rho=rho_min",
        "n_params": int(n_params), "sel_hidden": list(hidden), "args": {k: v for k, v in vars(args).items() if k != "fn"},
        "n_train": len(Xtr), "n_val": len(Xva),
        "teacher_train_mean_mbps": float(tr["value"].mean()), "teacher_val_mean_mbps": float(va["value"].mean()),
        "oracle_train_mean_mbps": or_tr, "oracle_val_mean_mbps": or_va,
        "best_epoch": int(best_ep), "val_raw_mean_mbps": best_val,
        "val_oracle_raw_mean_mbps": or_va, "val_oracle_frac": best_val / or_va,
        "val_feasible_frac": float(hist[0].get("val_feasible_frac")), "run_dir": run_dir,
        "ckpt_best": os.path.join(run_dir, "ckpt_best.pt"),
    }
    rep_path = os.path.join(_DRL, "results", f"ordinary_fullbeam_v2_train_report_{args.tag}.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"[selector] best_epoch={best_ep} val_raw={best_val:.1f} oracle_val={or_va:.1f} "
          f"frac={best_val / or_va:.3f} ({elapsed:.0f}s) report -> {rep_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="selector", choices=["selector", "attn"],
                    help="selector: 学习式活跃集选择器 + 闭式 ZF/注水/公共功率层; attn: v2 注意力基网络")
    ap.add_argument("--tag", default="ordinary_fullbeam_v2_attn_v1")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--hid", type=int, default=48)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--pc-min", type=float, default=0.05)
    ap.add_argument("--pc-max", type=float, default=0.60)
    ap.add_argument("--rho-max", type=float, default=0.60)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--rzf-reg", type=float, default=1e-2)
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--short-pen", type=float, default=20.0)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--margin-w", type=float, default=2.0)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--sel-hidden", nargs="+", default=["128", "128"])
    ap.add_argument("--tau", type=float, default=20.0)
    args = ap.parse_args()
    if args.mode == "selector":
        cmd_train_selector(args)
    else:
        cmd_train(args)


if __name__ == "__main__":
    main()
