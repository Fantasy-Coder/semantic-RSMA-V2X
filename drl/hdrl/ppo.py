# -*- coding: utf-8 -*-
"""hdrl.ppo —— CTDE PPO 训练器。

联合策略 = 上层语义智能体 log π_u(ρ̃|s) + 下层通信智能体 log π_l(u|s,ρ)；
集中 critic V(s) 只在训练时使用（CTDE），执行时仅两个 actor 前向。

episode 为单步（done≡True），GAE 退化为 advantage = r − V(s)、return = r。
产物：runs/<tag>/ckpt_latest.pt、ckpt_best.pt、train_log.csv。
"""

from __future__ import annotations

import csv
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from .agents import HierarchicalRSMA, CentralCritic, build_policy
from .env import HybridRSMAEnv, upper_transform, lower_transform


def batch_act(model, env: HybridRSMAEnv, ctxs, deterministic: bool = False):
    """一批 episode 上采样/取均值动作。返回 (rho, u_raw, rho_raw) numpy。"""
    S = np.stack([c["state"] for c in ctxs]).astype(np.float32)
    st = torch.as_tensor(S, dtype=torch.float32)
    with torch.no_grad():
        mu_u, sd_u = model.upper.forward(st)
        rho_raw = mu_u if deterministic else mu_u + sd_u * torch.randn_like(mu_u)
    rho = np.stack([upper_transform(r, float(env.p.rho_min)) for r in rho_raw.numpy()])
    Slow = np.stack([env.lower_obs(c, rho[i]) for i, c in enumerate(ctxs)]).astype(
        np.float32
    )
    slt = torch.as_tensor(Slow, dtype=torch.float32)
    with torch.no_grad():
        mu_l, sd_l = model.lower.forward(slt)
        u_raw = mu_l if deterministic else mu_l + sd_l * torch.randn_like(mu_l)
    return rho, u_raw.numpy(), rho_raw.numpy()


class PPOTrainer:
    def __init__(
        self, spec, cfg: dict, run_dir: str, seed: int = 0, device: str = "cpu"
    ):
        self.spec = spec
        self.cfg = cfg
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        torch.manual_seed(seed)
        np.random.seed(seed)

        tcfg = cfg["train"]
        pcfg = cfg["ppo"]
        rcfg = cfg.get("reward")
        self.pcfg = pcfg
        obs_mode = str(tcfg.get("obs_mode", "v1"))
        beam_residual_scale = float(tcfg.get("beam_residual_scale", 0.0))
        self.env = HybridRSMAEnv(
            spec,
            speed_kmh=tcfg["speed_kmh"],
            env_seed_base=tcfg["env_seed_base"],
            h_seed_base=tcfg["h_seed_base"],
            reward_cfg=rcfg,
            obs_mode=obs_mode,
            beam_residual_scale=beam_residual_scale,
        )
        # 固定验证集（独立种子空间，一次生成、反复使用）
        venv = HybridRSMAEnv(
            spec,
            speed_kmh=tcfg["speed_kmh"],
            env_seed_base=tcfg["val_env_seed_base"],
            h_seed_base=tcfg["val_h_seed_base"],
            reward_cfg=rcfg,
            obs_mode=obs_mode,
            beam_residual_scale=beam_residual_scale,
        )
        self.val_ctxs = [venv.new_episode() for _ in range(int(pcfg["val_episodes"]))]

        self.model = build_policy(
            self.env.state_dim, spec.K, pcfg, lower_dim=self.env.lower_dim
        )
        self.critic = CentralCritic(self.env.state_dim, hidden=int(pcfg["hidden"]))
        self.opt_pi = torch.optim.Adam(
            self.model.parameters(), lr=float(pcfg["lr_policy"])
        )
        self.opt_cr = torch.optim.Adam(
            self.critic.parameters(), lr=float(pcfg["lr_critic"])
        )
        self.iter = 0
        self.best_val = -np.inf
        self.select_by = str(pcfg.get("select_by", "raw"))
        self.refine_eps = int(pcfg.get("val_refine_episodes", 6))
        # 早停：连续 patience 次验证指标未刷新即停（默认 0=关闭，向后兼容）
        self.early_stop_patience = int(pcfg.get("early_stop_patience", 0) or 0)
        self.early_stop_min_iters = int(pcfg.get("early_stop_min_iters", 0) or 0)
        self.stale_val_checks = 0
        self.best_iter = 0
        self.early_stopped = False
        self._csv_path = os.path.join(run_dir, "train_log.csv")

    # ---------------- 采样 ----------------
    def collect(self, n: int):
        ctxs = [self.env.new_episode() for _ in range(n)]
        rho, u_raw, rho_raw = batch_act(self.model, self.env, ctxs, False)
        rews, infos = [], []
        for i, c in enumerate(ctxs):
            p_c, beta, alpha, mix, residual = lower_transform(
                u_raw[i], self.env.K, self.env.M, self.env.beam_residual_scale
            )
            r, info = self.env.step_ctx(c, rho[i], p_c, beta, alpha, mix, residual)
            rews.append(r)
            infos.append(info)
        rews = np.asarray(rews, dtype=np.float32)
        with torch.no_grad():
            S = torch.as_tensor(
                np.stack([c["state"] for c in ctxs]), dtype=torch.float32
            )
            RHO_RAW = torch.as_tensor(np.asarray(rho_raw), dtype=torch.float32)
            RHO = torch.as_tensor(np.asarray(rho, dtype=np.float32))
            U = torch.as_tensor(np.asarray(u_raw), dtype=torch.float32)
            old_lp = self.model.upper.log_prob_raw(
                S, RHO_RAW
            ) + self.model.lower.log_prob_raw(torch.cat([S, RHO], dim=-1), U)
            val = self.critic(S)
        roll = {
            "S": S.numpy(),
            "rho_raw": RHO_RAW.numpy(),
            "rho": RHO.numpy(),
            "u_raw": U.numpy(),
            "rew": rews,
            "old_lp": old_lp.numpy(),
            "val": val.numpy(),
        }
        feas = np.array([i["feasible"] for i in infos])
        stats = {
            "mean_rew": float(np.mean(rews)),
            "feas_rate": float(np.mean(feas)),
            "mean_sum_c": float(np.mean([i["sum_c_mbps"] for i in infos])),
            "mean_pcf": float(np.mean([i["pcf"] for i in infos])),
            "mean_rho": float(np.mean([i["rho_mean"] for i in infos])),
        }
        return roll, stats

    # ---------------- 更新 ----------------
    def update(self, roll) -> dict:
        pcfg = self.pcfg
        rew = roll["rew"].astype(np.float32)
        val = roll["val"].astype(np.float32)
        adv = rew - val  # 单步 episode：GAE 退化
        ret = rew.copy()
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)

        S = torch.as_tensor(roll["S"], dtype=torch.float32)
        RHO_RAW = torch.as_tensor(roll["rho_raw"], dtype=torch.float32)
        RHO = torch.as_tensor(roll["rho"], dtype=torch.float32)
        U = torch.as_tensor(roll["u_raw"], dtype=torch.float32)
        OLD = torch.as_tensor(roll["old_lp"], dtype=torch.float32)
        RET = torch.as_tensor(ret, dtype=torch.float32)
        ADV = torch.as_tensor(adv_n, dtype=torch.float32)

        n = S.shape[0]
        bs = min(int(pcfg["batch"]), n)
        eps = float(pcfg["clip"])
        n_ep = int(pcfg["epochs"])
        agg = {"pi_loss": 0.0, "v_loss": 0.0, "kl": 0.0, "ent": 0.0, "nb": 0}
        stop = False
        for _ep in range(n_ep):
            if stop:
                break
            idx_all = torch.randperm(n)
            for i0 in range(0, n, bs):
                idx = idx_all[i0 : i0 + bs]
                s, rr_raw, rr, uu = S[idx], RHO_RAW[idx], RHO[idx], U[idx]
                lp_new = self.model.joint_log_prob(s, rr_raw, rr, uu)
                ratio = torch.exp(lp_new - OLD[idx])
                a = ADV[idx]
                l1 = ratio * a
                l2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * a
                pi_loss = -torch.min(l1, l2).mean()
                v = self.critic(s)
                v_loss = torch.mean((v - RET[idx]) ** 2)
                ent_t = self.model.joint_entropy()  # 张量：熵正则有梯度（审查修复）
                loss = pi_loss + 0.5 * v_loss - float(pcfg["ent_coef"]) * ent_t
                self.opt_pi.zero_grad()
                self.opt_cr.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), float(pcfg["max_grad_norm"])
                )
                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), float(pcfg["max_grad_norm"])
                )
                self.opt_pi.step()
                self.opt_cr.step()
                with torch.no_grad():
                    kl = float((OLD[idx] - lp_new).mean())
                agg["pi_loss"] += float(pi_loss.item())
                agg["v_loss"] += float(v_loss.item())
                agg["kl"] += kl
                agg["ent"] += float(ent_t.item())
                agg["nb"] += 1
                if agg["kl"] / agg["nb"] > 1.5 * float(pcfg["target_kl"]):
                    stop = True
                    break
        nb = max(agg["nb"], 1)
        return {
            "pi_loss": agg["pi_loss"] / nb,
            "v_loss": agg["v_loss"] / nb,
            "kl": agg["kl"] / nb,
            "ent": agg["ent"] / nb,
        }

    # ---------------- 验证 / 存取 ----------------
    def validate(self):
        rho, u_raw, _ = batch_act(
            self.model, self.env, self.val_ctxs, deterministic=True
        )
        rews, su, feas = [], [], []
        for i, c in enumerate(self.val_ctxs):
            p_c, beta, alpha, mix, residual = lower_transform(
                u_raw[i], self.env.K, self.env.M, self.env.beam_residual_scale
            )
            r, info = self.env.step_ctx(c, rho[i], p_c, beta, alpha, mix, residual)
            rews.append(r)
            su.append(info["sum_c_mbps"])
            feas.append(info["feasible"])
        return (float(np.mean(rews)), float(np.mean(feas)), float(np.mean(su)))

    def validate_refine(self):
        """固定 val 子集上的 DRL-init + SCA 平均精修值（Mbps）。

        2026-12-22 发现：raw 奖励最优的策略收敛到 NOMA 角点（p_c=0.95、ρ≈0.81
        的常数动作），其 SCA 精修只有 0.59×E1；而早期"近 MRT 均匀"策略精修达
        0.97×E1 —— raw 最优 ≠ refine 友好。故 ckpt_best 改按本指标选择
        （cfg: ppo.select_by=refine）。
        2026-12-22 二次修复：精修失败（lineage 无可行解）记 **0 分** 而非跳过
        ——否则选择准则不惩罚失败，会选出"幸存者均值高但部分 seed 必失败"的
        checkpoint（main_v2 实测：n=1 精修可行率仅 75%）。
        """
        from .expert import drl_refine

        n = min(self.refine_eps, len(self.val_ctxs))
        ctxs = self.val_ctxs[:n]
        rho, u_raw, _ = batch_act(self.model, self.env, ctxs, deterministic=True)
        vals = []
        for i, c in enumerate(ctxs):
            p_c, beta, alpha, mix, residual = lower_transform(
                u_raw[i], self.env.K, self.env.M, self.env.beam_residual_scale
            )
            _, info = self.env.step_ctx(c, rho[i], p_c, beta, alpha, mix, residual)
            b = drl_refine(c["h"], rho[i], info["W"], self.env.p, self.spec)
            vals.append(0.0 if b is None else float(b["value"]))
        return float(np.mean(vals))

    def save(self, name="ckpt_latest.pt"):
        torch.save(
            {
                "iter": self.iter,
                "cfg": self.cfg,
                "spec": asdict(self.spec),
                "model": self.model.state_dict(),
                "critic": self.critic.state_dict(),
                "opt_pi": self.opt_pi.state_dict(),
                "opt_cr": self.opt_cr.state_dict(),
                "best_val": self.best_val,
                "best_iter": self.best_iter,
                "stale_val_checks": self.stale_val_checks,
                "early_stopped": self.early_stopped,
            },
            os.path.join(self.run_dir, name),
        )

    def load(self, path):
        ck = torch.load(path, map_location="cpu")
        self.model.load_state_dict(ck["model"])
        self.critic.load_state_dict(ck["critic"])
        self.opt_pi.load_state_dict(ck["opt_pi"])
        self.opt_cr.load_state_dict(ck["opt_cr"])
        self.iter = int(ck["iter"])
        self.best_val = float(ck["best_val"])
        self.best_iter = int(ck.get("best_iter", 0))
        self.stale_val_checks = int(ck.get("stale_val_checks", 0))
        self.early_stopped = bool(ck.get("early_stopped", False))
        return self.iter

    # ---------------- 主循环 ----------------
    def train(self, iters: int):
        pcfg = self.pcfg
        rollout = int(pcfg["rollout"])
        val_every = max(1, int(pcfg["val_every"]))
        new_file = not os.path.exists(self._csv_path)
        t0 = time.time()
        end_iter = self.iter + int(iters)
        while self.iter < end_iter:
            self.iter += 1
            roll, cstats = self.collect(rollout)
            ustats = self.update(roll)
            vr = vf = vs = float("nan")
            ref_v = float("nan")
            stop_early = False
            if self.iter % val_every == 0 or self.iter == end_iter:
                vr, vf, vs = self.validate()
                if self.select_by == "refine":
                    ref_v = self.validate_refine()
                    metric = ref_v  # None → 本轮不更新 best（审查修复：不回退混尺度）
                else:
                    metric = vr
                if metric is not None and metric > self.best_val:
                    self.best_val = metric
                    self.best_iter = self.iter
                    self.stale_val_checks = 0
                    self.save("ckpt_best.pt")
                else:
                    self.stale_val_checks += 1
                if (
                    self.early_stop_patience > 0
                    and self.iter >= self.early_stop_min_iters
                    and self.stale_val_checks >= self.early_stop_patience
                ):
                    self.early_stopped = True
                    stop_early = True
            self.save("ckpt_latest.pt")
            row = {
                "iter": self.iter,
                "time_s": round(time.time() - t0, 1),
                "mean_rew": round(cstats["mean_rew"], 4),
                "feas_rate": round(cstats["feas_rate"], 4),
                "mean_sum_c_mbps": round(cstats["mean_sum_c"], 2),
                "mean_pcf": round(cstats["mean_pcf"], 4),
                "mean_rho": round(cstats["mean_rho"], 4),
                "val_rew": round(vr, 4),
                "val_feas": round(vf, 4),
                "val_sum_c_mbps": round(vs, 2),
                "val_refine_mbps": (
                    "" if (ref_v is None or ref_v != ref_v) else round(ref_v, 2)
                ),
                "pi_loss": round(ustats["pi_loss"], 5),
                "v_loss": round(ustats["v_loss"], 5),
                "approx_kl": round(ustats["kl"], 5),
                "entropy": round(ustats["ent"], 3),
            }
            with open(self._csv_path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new_file:
                    w.writeheader()
                    new_file = False
                w.writerow(row)
            print(
                f"[train {self.iter}/{end_iter}] t={row['time_s']}s "
                f"rew={row['mean_rew']} feas={row['feas_rate']} "
                f"sum_c={row['mean_sum_c_mbps']} val={row['val_rew']}/"
                f"{row['val_sum_c_mbps']} refine_val={row['val_refine_mbps']} "
                f"kl={row['approx_kl']}",
                flush=True,
            )
            if stop_early:
                print(
                    f"[train] early stop at iter {self.iter}: "
                    f"val 指标连续 {self.stale_val_checks} 次未刷新"
                    f"（best_iter={self.best_iter}, best_val={self.best_val:.4f}）",
                    flush=True,
                )
                break
