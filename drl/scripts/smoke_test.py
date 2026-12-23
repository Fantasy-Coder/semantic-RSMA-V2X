# -*- coding: utf-8 -*-
"""smoke_test.py —— DRL 目录的冒烟测试（全部通过才允许启动长训练）。

检查项：
  [1] v2只读桥接：信道生成与 exp_kappa 协议一致、形状正确
  [2] 动作变换：ρ 范围、softmax 归一、p_c 范围
  [3] 功率精确性：build_W 的功率和 == Ptx（1e-8 内）
  [4] 环境单步：随机动作 → 奖励有限、info 键齐全
  [5] 策略网络：前向形状、log-prob 有限
  [6] 迷你训练：8 iters × 256 步 → 损失有限、CSV/checkpoint 落盘
  [7] checkpoint 往返：加载后确定性输出逐位一致
  [8] 专家 E1/E2：seed 3000 上 E1 ≥ E2 > 0
  [9] DRL+SCA 精修：从 E2 起点跑 lineage 正常返回
"""

from __future__ import annotations

import os
import shutil
import sys
import time

_DRL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DRL not in sys.path:
    sys.path.insert(0, _DRL)

import numpy as np
import torch
import yaml

from hdrl.common import CellSpec, eval_channel, build_params, build_W, make_channel
from hdrl.env import HybridRSMAEnv, upper_transform, lower_transform
from hdrl.agents import HierarchicalRSMA, CentralCritic, build_policy
from hdrl.ppo import PPOTrainer, batch_act
from hdrl.expert import expert_multistart, raw_multistart, drl_refine

RESULTS = []


def check(name, fn):
    t0 = time.time()
    try:
        detail = fn()
        RESULTS.append((name, True, f"{time.time() - t0:.1f}s", detail))
        print(f"[PASS] {name} ({time.time() - t0:.1f}s) {detail}", flush=True)
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        RESULTS.append((name, False, f"{time.time() - t0:.1f}s", str(e)))
        print(f"[FAIL] {name}: {e}", flush=True)


def main():
    cfg_path = os.path.join(_DRL, "configs", "drl_default.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    spec = CellSpec(**cfg["cell"])
    env = HybridRSMAEnv(spec, reward_cfg=cfg.get("reward"))

    def c1():
        g0, h, p = make_channel(5000, 710000, spec)
        assert h.shape == (spec.K, spec.M), h.shape
        assert g0.shape == (spec.K,)
        assert np.all(g0 > 0)
        ge, he, _ = eval_channel(3000, spec)
        assert he.shape == (spec.K, spec.M)
        return f"h{h.shape} γ0[0]={g0[0]:.3g} eval_γ0[0]={ge[0]:.3g}"

    def c2():
        raw = np.array([2.0, -1.0, 0.0, 0.5, -3.0, 1.0, 0.2, -0.5])
        rho = upper_transform(raw, 0.25)
        assert rho.shape == (spec.K,)
        assert np.all(rho >= 0.25 - 1e-9) and np.all(rho <= 1.0 + 1e-9)
        u = np.concatenate([[1.5], np.random.randn(3 * spec.K)])
        p_c, beta, alpha, mix, residual = lower_transform(u, spec.K)
        assert 0.0 <= p_c <= 0.95
        assert abs(beta.sum() - 1.0) < 1e-9 and abs(alpha.sum() - 1.0) < 1e-9
        assert np.all((mix >= 0) & (mix <= 1))
        assert residual is None
        return f"rho[0]={rho[0]:.3f} p_c={p_c:.3f} Σβ={beta.sum():.6f}"

    def c3():
        ctx = env.new_episode()
        Ptx = 0.66
        W = build_W(
            ctx["mrt"],
            ctx["rzf"],
            0.3,
            np.full(spec.K, 1.0 / spec.K),
            np.full(spec.K, 1.0 / spec.K),
            np.full(spec.K, 0.5),
            Ptx,
        )
        s = float(np.sum(np.abs(W) ** 2))
        assert W.shape == (spec.K + 1, spec.M)
        assert abs(s - Ptx) < 1e-8, f"power {s} != {Ptx}"
        return f"Σ|W|²={s:.12f} (Ptx={Ptx})"

    def c4():
        rng = np.random.default_rng(0)
        rs = []
        t0 = time.time()
        for _ in range(200):
            ctx = env.new_episode()
            r, info = env.act(
                rng.standard_normal(spec.K), rng.standard_normal(1 + 3 * spec.K), ctx
            )
            assert np.isfinite(r)
            rs.append(info["sum_c_mbps"])
        dt = time.time() - t0
        return (
            f"200 steps in {dt * 1e3:.0f}ms ({dt / 200 * 1e3:.2f}ms/step) "
            f"sum_c mean={np.mean(rs):.1f} Mbps"
        )

    def c5():
        torch.manual_seed(0)
        m = HierarchicalRSMA(env.state_dim, spec.K, 128, -0.7)
        ctx = env.new_episode()
        st = torch.as_tensor(ctx["state"][None], dtype=torch.float32)
        with torch.no_grad():
            rho_raw, u_raw = m.forward_sample(st, 0.25)
        assert rho_raw.shape == (1, spec.K) and u_raw.shape == (1, 1 + 3 * spec.K)
        rho_np = np.stack([upper_transform(r, 0.25) for r in rho_raw.detach().numpy()])
        s_low = torch.cat([st, torch.as_tensor(rho_np, dtype=torch.float32)], -1)
        with torch.no_grad():
            lp = m.upper.log_prob_raw(st, rho_raw) + m.lower.log_prob_raw(s_low, u_raw)
        assert torch.isfinite(lp).all()
        return f"logp={float(lp[0]):.2f} ent={m.joint_entropy():.2f}"

    def c6():
        run_dir = os.path.join(_DRL, "runs", "_smoke")
        if os.path.exists(run_dir):
            shutil.rmtree(run_dir)
        cfg2 = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
        cfg2["ppo"] = {
            **cfg["ppo"],
            "rollout": 256,
            "iters": 8,
            "val_every": 4,
            "val_episodes": 16,
            "epochs": 3,
        }
        tr = PPOTrainer(spec, cfg2, run_dir, seed=0)
        t0 = time.time()
        tr.train(8)
        assert os.path.exists(os.path.join(run_dir, "train_log.csv"))
        assert os.path.exists(os.path.join(run_dir, "ckpt_latest.pt"))
        csv_rows = open(os.path.join(run_dir, "train_log.csv")).readlines()
        assert len(csv_rows) == 9  # header + 8
        val = [
            float(ln.split(",")[7])
            for ln in csv_rows[1:]
            if "nan" not in ln.split(",")[7]
        ]
        assert all(np.isfinite(val))
        shutil.rmtree(run_dir)
        return f"8 iters in {time.time() - t0:.1f}s, val_rew={val[-1]:.3f}"

    def c7():
        run_dir = os.path.join(_DRL, "runs", "_smoke2")
        if os.path.exists(run_dir):
            shutil.rmtree(run_dir)
        cfg2 = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
        cfg2["ppo"] = {
            **cfg["ppo"],
            "rollout": 128,
            "iters": 2,
            "val_every": 1,
            "val_episodes": 8,
            "epochs": 2,
        }
        tr = PPOTrainer(spec, cfg2, run_dir, seed=1)
        tr.train(2)
        ctxs = [tr.env.new_episode() for _ in range(4)]
        rho1, u1, _ = batch_act(tr.model, tr.env, ctxs, deterministic=True)
        it = tr.load(os.path.join(run_dir, "ckpt_latest.pt"))
        rho2, u2, _ = batch_act(tr.model, tr.env, ctxs, deterministic=True)
        assert np.allclose(rho1, rho2, atol=1e-7), "checkpoint 往返不一致"
        assert np.allclose(u1, u2, atol=1e-7)
        shutil.rmtree(run_dir)
        return f"iter={it} roundtrip OK (max|Δρ|={np.abs(rho1 - rho2).max():.2e})"

    def c8():
        g0, h, p = eval_channel(3000, spec)
        t0 = time.time()
        e1 = expert_multistart(g0, h, p, spec)
        e2 = raw_multistart(g0, h, p, spec)
        v1 = None if e1 is None else float(e1["value"])
        v2= None if e2 is None else float(e2["sum_c_mbps"])
        assert v1 is not None and v1 > 0
        if v2 is not None:
            assert v1 >= v2 - 1e-6, f"E1 {v1} < E2 {v2}"
        return f"E1={v1:.1f} E2={v2} ({time.time() - t0:.1f}s)"

    def c9():
        g0, h, p = eval_channel(3000, spec)
        e2 = raw_multistart(g0, h, p, spec)
        rho0 = np.asarray(e2["rho"]) if e2 is not None else np.full(spec.K, 0.25)
        W0 = np.asarray(e2["W"]) if e2 is not None else None
        if W0 is None:
            from src import beamforming

            W0 = beamforming.mrt_realized(g0, h, rho0, rho_c=0.2, params=p)["W"]
        b = drl_refine(h, rho0, W0, p, spec)
        v = None if b is None else float(b["value"])
        assert v is None or np.isfinite(v)
        return f"refine from E2-start → {v}"

    def c10():
        torch.manual_seed(0)
        m = build_policy(
            env.state_dim,
            spec.K,
            {**cfg["ppo"], "arch": "attention", "attn_d_model": 32, "attn_heads": 2},
        )
        ctx = env.new_episode()
        st = torch.as_tensor(ctx["state"][None], dtype=torch.float32)
        rho_raw, u_raw = m.forward_sample(st, 0.25)
        assert rho_raw.shape == (1, spec.K)
        assert u_raw.shape == (1, 1 + 3 * spec.K)
        rho_np = np.stack([upper_transform(r, 0.25) for r in rho_raw.detach().numpy()])
        s_low = torch.cat([st, torch.as_tensor(rho_np, dtype=torch.float32)], -1)
        # rollout 中动作是固定的（detach）——PPO 更新时同样如此
        lp = m.upper.log_prob_raw(st, rho_raw.detach()) + m.lower.log_prob_raw(
            s_low, u_raw.detach()
        )
        assert torch.isfinite(lp).all()
        assert m.upper.encoder.user_proj.weight.grad is None
        (-lp.mean()).backward()
        grads = [p.grad for p in m.parameters() if p.grad is not None]
        assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)
        # 注意力参数确实有梯度（encoder qkv 投影）
        assert m.upper.encoder.user_proj.weight.grad is not None
        assert float(m.upper.encoder.user_proj.weight.grad.abs().sum()) > 0
        return (
            f"attention logp={float(lp[0]):.2f} "
            f"ent={float(m.joint_entropy()):.2f} grad_ok"
        )

    def c11():
        run_dir = os.path.join(_DRL, "runs", "_smoke_es")
        if os.path.exists(run_dir):
            shutil.rmtree(run_dir)
        cfg2 = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
        cfg2["ppo"] = {
            **cfg["ppo"],
            "rollout": 32,
            "epochs": 1,
            "val_every": 1,
            "val_episodes": 4,
            "select_by": "raw",
            "early_stop_patience": 1,
            "early_stop_min_iters": 1,
        }
        tr = PPOTrainer(spec, cfg2, run_dir, seed=0)
        tr.best_val = 1e9  # 强制首轮验证不刷新 → 触发早停
        tr.train(8)
        assert tr.early_stopped and tr.iter == 1, (tr.early_stopped, tr.iter)
        assert os.path.exists(os.path.join(run_dir, "ckpt_best.pt")) is False
        shutil.rmtree(run_dir)
        return f"early_stopped={tr.early_stopped} at iter={tr.iter}"

    def c12():
        # 增强观测（channel）+ 复数波束残差动作：不改变功率/约束语义
        env_r = HybridRSMAEnv(
            spec,
            reward_cfg=cfg.get("reward"),
            obs_mode="channel",
            beam_residual_scale=0.35,
        )
        assert env_r.state_dim == spec.K * (3 + 2 * spec.M) + 5
        assert env_r.lower_dim == 1 + 3 * spec.K + 2 * (spec.K + 1) * spec.M
        m = build_policy(
            env_r.state_dim,
            spec.K,
            {**cfg["ppo"], "arch": "attention", "attn_d_model": 32, "attn_heads": 2},
            lower_dim=env_r.lower_dim,
        )
        ctx = env_r.new_episode()
        st = torch.as_tensor(ctx["state"])[None]
        rho_raw, u_raw = m.forward_sample(st, 0.25)
        assert u_raw.shape == (1, env_r.lower_dim)
        rho_np = np.stack([upper_transform(r, 0.25) for r in rho_raw.detach().numpy()])
        p_c, beta, alpha, mix, residual = lower_transform(
            u_raw.detach().numpy()[0], spec.K, spec.M, 0.35
        )
        assert residual is not None and residual.shape == (spec.K + 1, spec.M)
        _, info = env_r.step_ctx(ctx, rho_np[0], p_c, beta, alpha, mix, residual)
        assert np.isfinite(info["sum_c_mbps"])
        # 残差为 0 时与无残差旧动作逐位一致（初始/旧策略兼容）
        W0 = build_W(ctx["mrt"], ctx["rzf"], p_c, beta, alpha, mix, info["tx_power_w"])
        Wr = build_W(
            ctx["mrt"],
            ctx["rzf"],
            p_c,
            beta,
            alpha,
            mix,
            info["tx_power_w"],
            residual=np.zeros_like(residual),
            residual_scale=0.35,
        )
        assert np.allclose(W0, Wr, atol=1e-12)
        return (
            f"obs_dim={env_r.state_dim} lower_dim={env_r.lower_dim} "
            f"residual_shape={residual.shape}"
        )

    check("[1] v2只读桥接", c1)
    check("[2] 动作变换", c2)
    check("[3] 功率精确性", c3)
    check("[4] 环境单步×200", c4)
    check("[5] 策略网络", c5)
    check("[6] 迷你训练 8 iters", c6)
    check("[7] checkpoint 往返", c7)
    check("[8] 专家 E1/E2 (seed 3000)", c8)
    check("[9] DRL+SCA 精修", c9)
    check("[10] 注意力策略前向/反传", c10)
    check("[11] 早停逻辑", c11)
    check("[12] channel 观测 + 复数波束残差动作", c12)

    ok = all(r[1] for r in RESULTS)
    print("\n===== 冒烟测试汇总 =====")
    for name, passed, t, detail in RESULTS:
        print(f"{'PASS' if passed else 'FAIL'}  {name}  [{t}]")
    print(
        f"{'ALL PASS' if ok else 'SOME FAILED'} "
        f"({sum(r[1] for r in RESULTS)}/{len(RESULTS)})"
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
