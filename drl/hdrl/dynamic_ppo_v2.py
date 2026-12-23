# -*- coding: utf-8 -*-
"""hdrl.dynamic_ppo_v2 —— 多时隙语义 URLLC 的 v2 PPO 训练器（不修改环境语义）。

v1（hdrl/dynamic_ppo.py）的诊断（runs/dynamic_v1/train_log.csv）：
  * ent_coef=0.003 × 联合高斯熵≈25 => 熵奖励≈0.075，远大于策略损失≈0.02，
    log_std 从 -0.70 被推到约 -0.55（熵 25.1→26.6），策略均值更新被噪声稀释；
  * 早停 / best 选择仅用 16 条 val episode 的 val_reward，重尾（个别 episode
    丢包>15%）下方差大；
  * 没有任何可靠性约束机制：目标 "episode drop_ratio ≤ 1%" 只靠固定的
    drop_penalty=10 软惩罚；训练后期 rollout drop_ratio 仍≈2.7%。

v2 在不改动 dynamic_env / agents / 动作变换的前提下提供以下可配置改进
（全部关闭时行为与 v1 等价，唯一差别是日志多了几列）：
  1. 熵系数退火 ent_coef -> ent_coef_final（解决熵奖励压制策略梯度）；
  2. 可靠性拉格朗日乘子（约束 episode drop_ratio ≤ target）：
         r_aug_t = r_env_t - λ * dropped_mbit_t / E[episode arrivals]
         λ ← clip(λ + lr_λ * (EMA(drop_ratio) - target), 0, λ_max)
     其中 EMA 用训练 rollout 的逐 episode 丢包率均值，λ 在每个 rollout 内固定；
     日志/验证/评估仍用**原始环境奖励**，因此与 v1 可直接比较；
  3. 可靠性约束的验证集 checkpoint 选择（更大 val 集 + hinge 罚项）：
         val_score = val_reward - penalty * max(0, val_drop_ratio - drop_target)
     同时另外保存 val_reward 最优的 ckpt_best_reward.pt 供事后对照；
  4. 可选课程学习：训练集到达率从 start_arrival_mbps 线性升到目标值
     （验证集始终用目标到达率；环境物理/队列定义不变，只改训练分布）；
  5. 可选额外的不可行步罚项 extra_infeasible_penalty（仅训练奖励用）；
  6. 显式执行 PPO target_kl 早停（v1 配置里有 target_kl 但未实现）；
  7. 可配置 rollout / iters / 验证集大小 / 随机种子。

注意：训练奖励的增广项只影响 GAE 的 reward 与回报目标，不改变环境状态转移、
队列/截止期/容量/可行性语义，也不改变评估口径。
"""

from __future__ import annotations

import csv
import os
import time

import numpy as np
import torch

from .agents import CentralCritic, build_policy
from .env import lower_transform, upper_transform
from .dynamic_env import DynamicConfig, DynamicURLLCEnv


class DynamicPPOTrainerV2:
    def __init__(self, spec, cfg: dict, run_dir: str, seed: int = 0, device: str = "cpu"):
        self.spec = spec
        self.cfg = cfg
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.seed = int(seed)
        self.device = device
        self.tcfg = cfg["train"]
        self.pcfg = cfg["ppo"]
        dyn_kwargs = dict(cfg.get("dynamics", {}) or {})
        # 训练/验证环境使用**各自独立**的 DynamicConfig 对象：课程学习只改训练集
        # 到达率，验证集始终保持在目标分布上。
        self.dyn = DynamicConfig(**dyn_kwargs)
        self.val_dyn = DynamicConfig(**dyn_kwargs)
        self.target_arrival_mbps = float(self.dyn.arrival_mean_mbps)
        obs_mode = str(self.tcfg.get("obs_mode", "v1"))
        residual = float(self.tcfg.get("beam_residual_scale", 0.0))
        self.obs_mode = obs_mode
        self.beam_residual_scale = residual
        self.env = DynamicURLLCEnv(
            spec, self.dyn, speed_kmh=float(self.tcfg["speed_kmh"]),
            env_seed_base=int(self.tcfg["env_seed_base"]),
            h_seed_base=int(self.tcfg["h_seed_base"]),
            arrival_seed_base=int(self.tcfg["arrival_seed_base"]),
            obs_mode=obs_mode, beam_residual_scale=residual,
        )
        self.venv = DynamicURLLCEnv(
            spec, self.val_dyn, speed_kmh=float(self.tcfg["speed_kmh"]),
            env_seed_base=int(self.tcfg["val_env_seed_base"]),
            h_seed_base=int(self.tcfg["val_h_seed_base"]),
            arrival_seed_base=int(self.tcfg["val_arrival_seed_base"]),
            obs_mode=obs_mode, beam_residual_scale=residual,
        )
        self.val_ids = list(range(int(self.pcfg.get("val_episodes", 8))))
        self.model = build_policy(
            self.env.state_dim, spec.K, self.pcfg, lower_dim=self.env.lower_dim
        ).to(device)
        self.critic = CentralCritic(self.env.state_dim, hidden=int(self.pcfg["hidden"])).to(device)
        init_from = self.tcfg.get("init_from_static")
        if init_from:
            path = init_from if os.path.isabs(init_from) else os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))), init_from
            )
            self._warmstart(path)
        self.opt_pi = torch.optim.Adam(self.model.parameters(), lr=float(self.pcfg["lr_policy"]))
        self.opt_cr = torch.optim.Adam(self.critic.parameters(), lr=float(self.pcfg["lr_critic"]))

        # ---- 可靠性约束 / 拉格朗日乘子 ----
        ccfg = cfg.get("constraint", {}) or {}
        self.constraint_enabled = bool(ccfg.get("enabled", False))
        self.con_target = float(ccfg.get("target_drop_ratio", 0.01))
        self.lam = float(ccfg.get("lambda_init", 0.0)) if self.constraint_enabled else 0.0
        self.lam_lr = float(ccfg.get("lambda_lr", 5.0))
        self.lam_max = float(ccfg.get("lambda_max", 120.0))
        self.ema_beta = float(ccfg.get("ema_beta", 0.9))
        self.ema_drop = None
        self.extra_infeasible_penalty = (
            float(ccfg.get("extra_infeasible_penalty", 0.0)) if self.constraint_enabled else 0.0
        )

        # ---- 课程学习（训练集到达率）----
        cur = cfg.get("curriculum", {}) or {}
        self.cur_enabled = bool(cur.get("enabled", False))
        self.cur_start_mbps = float(cur.get("start_arrival_mbps", self.target_arrival_mbps))
        self.cur_ramp_iters = int(cur.get("ramp_iters", 0) or 0)

        # ---- checkpoint 选择 ----
        sel = cfg.get("select", {}) or {}
        self.sel_metric = str(sel.get("metric", "reward"))  # "reward" | "constrained"
        self.sel_target = float(sel.get("drop_target", 0.015))
        self.sel_penalty = float(sel.get("drop_penalty", 200.0))

        self.iter = 0
        self.best_val = -np.inf          # 按 sel_metric 的分数（v1 下即 val_reward）
        self.best_val_reward = -np.inf   # 原始 val_reward 的最优值（对照）
        self.best_iter = 0
        self.early_stopped = False
        self._csv_path = os.path.join(run_dir, "train_log.csv")
        self._write_header = not os.path.exists(self._csv_path)

    # ---------------- optional warm start (与 v1 相同) ----------------
    def _warmstart(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        old = ck["model"]
        new = self.model.state_dict()
        K = self.spec.K
        old_ud_new = self.env.user_dim
        for key in ("upper.trunk.0.weight", "lower.trunk.0.weight"):
            if key not in old or key not in new:
                return
        for prefix in ("upper", "critic"):
            if prefix == "upper":
                keyw, keyb = "upper.trunk.0.weight", "upper.trunk.0.bias"
            else:
                keyw, keyb = "net.0.weight", "net.0.bias"
            if keyw not in old or keyw not in new:
                continue
            Wold = old[keyw].numpy()
            Wnew = new[keyw].numpy().copy()
            Wnew[:, :] = 0.0
            for k in range(K):
                Wnew[:, k * old_ud_new : k * old_ud_new + 3] = Wold[:, k * 3 : k * 3 + 3]
            Wnew[:, K * old_ud_new : K * old_ud_new + 5] = Wold[:, K * 3 : K * 3 + 5]
            new[keyw] = torch.from_numpy(Wnew)
            if keyb in old and keyb in new:
                new[keyb] = old[keyb].clone()
        keyw, keyb = "lower.trunk.0.weight", "lower.trunk.0.bias"
        Wold = old[keyw].numpy()
        Wnew = new[keyw].numpy().copy()
        Wnew[:, :] = 0.0
        old_user_end = K * 3
        old_glob = list(range(old_user_end, old_user_end + 5))
        old_rho = list(range(old_user_end + 5, old_user_end + 5 + K))
        new_user_end = K * old_ud_new
        new_glob = list(range(new_user_end, new_user_end + 5))
        new_rho = list(range(new_user_end + 5, new_user_end + 5 + K))
        for k in range(K):
            Wnew[:, k * old_ud_new : k * old_ud_new + 3] = Wold[:, k * 3 : k * 3 + 3]
        Wnew[:, new_glob] = Wold[:, old_glob]
        Wnew[:, new_rho] = Wold[:, old_rho]
        new[keyw] = torch.from_numpy(Wnew)
        new[keyb] = old[keyb].clone()
        for key, val in old.items():
            if key in new and tuple(new[key].shape) == tuple(val.shape):
                new[key] = val.clone()
        self.model.load_state_dict(new)
        old_c = ck.get("critic", {})
        new_c = self.critic.state_dict()
        for key, val in old_c.items():
            if key in ("net.0.weight", "net.0.bias"):
                continue
            if key in new_c and tuple(new_c[key].shape) == tuple(val.shape):
                new_c[key] = val.clone()
        self.critic.load_state_dict(new_c)

    # ---------------- schedules ----------------
    def _ent_coef(self, it: int) -> float:
        base = float(self.pcfg.get("ent_coef", 0.0))
        final = self.pcfg.get("ent_coef_final", None)
        if final is None:
            return base
        n = int(self.pcfg.get("ent_anneal_iters", 0) or 0)
        if n <= 0:
            return float(final)
        frac = min(1.0, max(0.0, (it - 1) / float(n)))
        return base + (float(final) - base) * frac

    def _apply_curriculum(self, it: int) -> float:
        if not self.cur_enabled:
            self.env.dyn.arrival_mean_mbps = self.target_arrival_mbps
        else:
            if self.cur_ramp_iters <= 0:
                frac = 1.0
            else:
                frac = min(1.0, max(0.0, (it - 1) / float(self.cur_ramp_iters)))
            self.env.dyn.arrival_mean_mbps = (
                self.cur_start_mbps + (self.target_arrival_mbps - self.cur_start_mbps) * frac
            )
        return float(self.env.dyn.arrival_mean_mbps)

    def _apply_lr(self, it: int) -> None:
        """可选的学习率退火（默认 final==初始值 => 不生效，行为同 v1 常数学习率）。"""
        p = self.pcfg
        lp0, lr0 = float(p["lr_policy"]), float(p["lr_critic"])
        lp1 = float(p.get("lr_policy_final", lp0))
        lr1 = float(p.get("lr_critic_final", lr0))
        if lp1 == lp0 and lr1 == lr0:
            return
        n = int(p.get("lr_decay_iters", 0) or 0)
        if n <= 0:
            return
        frac = min(1.0, max(0.0, (it - 1) / float(n)))
        if str(p.get("lr_schedule", "linear")) == "cosine":
            frac = 0.5 * (1.0 - float(np.cos(np.pi * frac)))
        self.opt_pi.param_groups[0]["lr"] = lp0 + (lp1 - lp0) * frac
        self.opt_cr.param_groups[0]["lr"] = lr0 + (lr1 - lr0) * frac

    def _dual_update(self, drop_ratio_ep: float) -> None:
        if self.ema_drop is None:
            self.ema_drop = float(drop_ratio_ep)
        else:
            self.ema_drop = self.ema_beta * self.ema_drop + (1.0 - self.ema_beta) * float(drop_ratio_ep)
        if self.constraint_enabled and self.lam_lr != 0.0:
            self.lam = float(
                np.clip(self.lam + self.lam_lr * (self.ema_drop - self.con_target), 0.0, self.lam_max)
            )

    # ---------------- sampling ----------------
    @torch.no_grad()
    def _act_states(self, states, deterministic=False):
        st = torch.as_tensor(np.stack(states), dtype=torch.float32, device=self.device)
        mu_u, sd_u = self.model.upper.forward(st)
        rho_raw = mu_u if deterministic else mu_u + sd_u * torch.randn_like(mu_u)
        rho = np.stack([upper_transform(r, float(self.env.p.rho_min)) for r in rho_raw.cpu().numpy()])
        s_low = torch.as_tensor(
            np.concatenate([np.stack(states), rho], axis=1), dtype=torch.float32, device=self.device
        )
        mu_l, sd_l = self.model.lower.forward(s_low)
        u_raw = mu_l if deterministic else mu_l + sd_l * torch.randn_like(mu_l)
        return rho_raw.cpu().numpy(), rho, u_raw.cpu().numpy()

    def collect(self, n):
        ctxs = [self.env.new_episode() for _ in range(n)]
        T = int(self.env.dyn.T)
        S_all, rho_raw_all, rho_all, u_all = [], [], [], []
        rew = np.zeros((T, n), dtype=np.float32)       # 训练用（可能含拉格朗日/额外罚项）
        rew_env = np.zeros((T, n), dtype=np.float32)   # 原始环境奖励（用于汇报）
        cost = np.zeros((T, n), dtype=np.float32)      # 每步约束代价 dropped_mbit / E[arrivals]
        served = np.zeros((T, n), dtype=np.float64)
        dropped = np.zeros((T, n), dtype=np.float64)
        arrived = np.zeros((T, n), dtype=np.float64)
        feas = np.zeros((T, n), dtype=np.float32)
        pcf = np.zeros((T, n), dtype=np.float64)
        rhom = np.zeros((T, n), dtype=np.float64)
        lam_used = float(self.lam) if self.constraint_enabled else 0.0
        extra_inf = float(self.extra_infeasible_penalty) if self.constraint_enabled else 0.0
        norm = max(
            float(self.env.dyn.arrival_mean_mbps) * self.env.K * T * float(self.env.dyn.slot_s),
            1e-12,
        )
        for t in range(T):
            states = [c["state"] for c in ctxs]
            rho_raw, rho, u_raw = self._act_states(states, deterministic=False)
            for i, c in enumerate(ctxs):
                p_c, beta, alpha, mix, residual = lower_transform(
                    u_raw[i], self.env.K, self.env.M, self.beam_residual_scale
                )
                r, info, c2, done = self.env.step_ctx(
                    c, rho[i], p_c, beta, alpha, mix, residual
                )
                rew_env[t, i] = r
                cst = float(info["dropped_mbit"]) / norm
                cost[t, i] = cst
                rew[t, i] = r - lam_used * cst - extra_inf * (0.0 if info["feasible"] else 1.0)
                served[t, i] = info["served_mbit"]
                dropped[t, i] = info["dropped_mbit"]
                arrived[t, i] = info["arrived_mbit"]
                feas[t, i] = float(info["feasible"])
                pcf[t, i] = info["pcf"]
                rhom[t, i] = info["rho_mean"]
                ctxs[i] = c2
            S_all.append(np.stack(states).astype(np.float32))
            rho_raw_all.append(np.asarray(rho_raw, dtype=np.float32))
            rho_all.append(np.asarray(rho, dtype=np.float32))
            u_all.append(np.asarray(u_raw, dtype=np.float32))
        S = torch.as_tensor(np.stack(S_all).reshape(T * n, -1), dtype=torch.float32, device=self.device)
        RHO_RAW = torch.as_tensor(np.stack(rho_raw_all).reshape(T * n, -1), dtype=torch.float32, device=self.device)
        RHO = torch.as_tensor(np.stack(rho_all).reshape(T * n, -1), dtype=torch.float32, device=self.device)
        U = torch.as_tensor(np.stack(u_all).reshape(T * n, -1), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            lp = self.model.joint_log_prob(S, RHO_RAW, RHO, U)
            val = self.critic(S).reshape(T, n)
        vals = val.cpu().numpy()
        gamma = float(self.pcfg["gamma"])
        lam = float(self.pcfg["gae_lambda"])
        adv = np.zeros_like(vals, dtype=np.float32)
        last = np.zeros(n, dtype=np.float32)
        for t in reversed(range(T)):
            nv = vals[t + 1] if t < T - 1 else np.zeros(n)
            nonterm = 1.0 if t < T - 1 else 0.0
            delta = rew[t] + gamma * nv * nonterm - vals[t]
            last = delta + gamma * lam * nonterm * last
            adv[t] = last
        ret = adv + vals
        roll = {
            "S": S.cpu().numpy(), "rho_raw": RHO_RAW.cpu().numpy(),
            "rho": RHO.cpu().numpy(), "u_raw": U.cpu().numpy(),
            "old_lp": lp.cpu().numpy(), "val": vals.reshape(-1),
            "rew": rew, "ret": ret.reshape(-1), "adv": adv.reshape(-1),
        }
        slot_s = self.env.dyn.slot_s
        per_ep_drop = dropped.sum(axis=0) / np.maximum(arrived.sum(axis=0), 1e-12)
        stats = {
            "mean_reward": float(rew_env.sum(axis=0).mean()),
            "mean_train_reward": float(rew.sum(axis=0).mean()),
            "mean_cost": float(cost.sum(axis=0).mean()),
            "served_mbps": float(served.sum(axis=0).mean() / (T * slot_s)),
            "dropped_mbps": float(dropped.sum(axis=0).mean() / (T * slot_s)),
            "drop_ratio": float(dropped.sum() / max(arrived.sum(), 1e-12)),
            "drop_ratio_ep": float(per_ep_drop.mean()),
            "feas_rate": float(feas.mean()),
            "mean_pcf": float(pcf.mean()), "mean_rho": float(rhom.mean()),
            "lam_used": lam_used,
            "arrival_mbps": float(self.env.dyn.arrival_mean_mbps),
        }
        return roll, stats

    # ---------------- PPO update ----------------
    def update(self, roll, ent_coef: float | None = None) -> dict:
        pcfg = self.pcfg
        if ent_coef is None:
            ent_coef = float(pcfg.get("ent_coef", 0.0))
        adv = roll["adv"].astype(np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        S = torch.as_tensor(roll["S"], dtype=torch.float32, device=self.device)
        RHO_RAW = torch.as_tensor(roll["rho_raw"], dtype=torch.float32, device=self.device)
        RHO = torch.as_tensor(roll["rho"], dtype=torch.float32, device=self.device)
        U = torch.as_tensor(roll["u_raw"], dtype=torch.float32, device=self.device)
        OLD = torch.as_tensor(roll["old_lp"], dtype=torch.float32, device=self.device)
        RET = torch.as_tensor(roll["ret"], dtype=torch.float32, device=self.device)
        ADV = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        n = S.shape[0]
        bs = min(int(pcfg["batch"]), n)
        eps = float(pcfg["clip"])
        target_kl = float(pcfg.get("target_kl", 0.0) or 0.0)
        agg = {"pi_loss": 0.0, "v_loss": 0.0, "kl": 0.0, "ent": 0.0, "nb": 0}
        epochs_done = 0
        for _ep in range(int(pcfg["epochs"])):
            idx_all = torch.randperm(n, device=self.device)
            ep_kl = 0.0
            ep_nb = 0
            for i0 in range(0, n, bs):
                idx = idx_all[i0 : i0 + bs]
                lp_new = self.model.joint_log_prob(S[idx], RHO_RAW[idx], RHO[idx], U[idx])
                ratio = torch.exp(lp_new - OLD[idx]).clamp(0.05, 10.0)
                a = ADV[idx]
                pi_loss = -torch.min(ratio * a, torch.clamp(ratio, 1 - eps, 1 + eps) * a).mean()
                v = self.critic(S[idx])
                v_loss = torch.mean((v - RET[idx]) ** 2)
                ent = self.model.joint_entropy()
                loss = pi_loss + 0.5 * v_loss - ent_coef * ent
                self.opt_pi.zero_grad()
                self.opt_cr.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(pcfg["max_grad_norm"]))
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), float(pcfg["max_grad_norm"]))
                self.opt_pi.step()
                self.opt_cr.step()
                with torch.no_grad():
                    kl = float((OLD[idx] - lp_new).mean().abs().item())
                agg["pi_loss"] += float(pi_loss.item())
                agg["v_loss"] += float(v_loss.item())
                agg["kl"] += kl
                agg["ent"] += float(ent.item())
                agg["nb"] += 1
                ep_kl += kl
                ep_nb += 1
            epochs_done += 1
            if target_kl > 0.0 and ep_nb > 0 and (ep_kl / ep_nb) > 1.5 * target_kl:
                break
        out = {k: (v / max(agg["nb"], 1) if k != "nb" else v) for k, v in agg.items()}
        out["epochs_done"] = epochs_done
        return out

    # ---------------- validation ----------------
    @torch.no_grad()
    def validate(self):
        self.model.eval()
        rewards, served, dropped, arrived, feas = [], [], [], [], []
        for idx in self.val_ids:
            ctx = self.venv.make_episode(idx)
            total = 0.0
            for _ in range(int(self.venv.dyn.T)):
                state = ctx["state"]
                rho_raw, rho, u_raw = self._act_states([state], deterministic=True)
                p_c, beta, alpha, mix, residual = lower_transform(
                    u_raw[0], self.venv.K, self.venv.M, self.beam_residual_scale
                )
                r, info, ctx, done = self.venv.step_ctx(
                    ctx, rho[0], p_c, beta, alpha, mix, residual
                )
                total += r
                served.append(info["served_mbit"])
                dropped.append(info["dropped_mbit"])
                arrived.append(info["arrived_mbit"])
                feas.append(float(info["feasible"]))
            rewards.append(total)
        self.model.train()
        T = int(self.val_dyn.T)
        slot_s = self.val_dyn.slot_s
        n = len(self.val_ids)
        return {
            "val_reward": float(np.mean(rewards)),
            "val_served_mbps": float(np.sum(served) / (n * T * slot_s)),
            "val_dropped_mbps": float(np.sum(dropped) / (n * T * slot_s)),
            "val_drop_ratio": float(np.sum(dropped) / max(np.sum(arrived), 1e-12)),
            "val_feas_rate": float(np.mean(feas)),
        }

    def _val_score(self, val_metrics: dict) -> float:
        score = float(val_metrics["val_reward"])
        if self.sel_metric == "constrained":
            excess = max(0.0, float(val_metrics["val_drop_ratio"]) - self.sel_target)
            score -= self.sel_penalty * excess
        return float(score)

    # ---------------- train loop ----------------
    def train(self, iters: int):
        f = open(self._csv_path, "a", encoding="utf-8", newline="")
        writer = csv.writer(f)
        header = ["iter", "elapsed_s", "mean_reward", "mean_train_reward", "served_mbps",
                  "dropped_mbps", "drop_ratio", "drop_ratio_ep", "feas_rate", "mean_pcf",
                  "mean_rho", "pi_loss", "v_loss", "kl", "ent", "ent_coef", "lr_policy", "epochs_done",
                  "lam", "ema_drop", "arrival_mbps", "val_reward", "val_served_mbps",
                  "val_drop_ratio", "val_feas_rate", "val_score", "best_val", "best_iter"]
        if self._write_header:
            writer.writerow(header)
            self._write_header = False
        t0 = time.time()
        patience = int(self.pcfg.get("early_stop_patience", 0) or 0)
        min_iters = int(self.pcfg.get("early_stop_min_iters", 0) or 0)
        stale = 0
        val_every = int(self.pcfg.get("val_every", 1))
        for k in range(iters):
            self.iter += 1
            arrival = self._apply_curriculum(self.iter)
            ent_coef = self._ent_coef(self.iter)
            self._apply_lr(self.iter)
            roll, st = self.collect(int(self.pcfg["rollout"]))
            upd = self.update(roll, ent_coef=ent_coef)
            # 对偶上升：用本次 rollout 的逐 episode 丢包率均值更新 λ（作用于下一 rollout）
            self._dual_update(st["drop_ratio_ep"])
            val_metrics = {}
            if self.iter % val_every == 0 or self.iter == 1:
                val_metrics = self.validate()
                score = self._val_score(val_metrics)
                val_metrics["val_score"] = score
                if val_metrics["val_reward"] > self.best_val_reward + 1e-9:
                    self.best_val_reward = val_metrics["val_reward"]
                    self.save("ckpt_best_reward.pt")
                if score > self.best_val + 1e-9:
                    self.best_val = score
                    self.best_iter = self.iter
                    stale = 0
                    self.save("ckpt_best.pt")
                else:
                    stale += 1
            self.save("ckpt_latest.pt")
            save_every = int(self.pcfg.get("save_every", 0) or 0)
            if save_every > 0 and self.iter % save_every == 0:
                self.save(f"ckpt_iter_{self.iter:04d}.pt")
            row = [self.iter, round(time.time() - t0, 2), st["mean_reward"],
                   st["mean_train_reward"], st["served_mbps"], st["dropped_mbps"],
                   st["drop_ratio"], st["drop_ratio_ep"], st["feas_rate"], st["mean_pcf"],
                   st["mean_rho"], upd["pi_loss"], upd["v_loss"], upd["kl"], upd["ent"],
                   ent_coef, float(self.opt_pi.param_groups[0]["lr"]),
                   upd.get("epochs_done", ""), self.lam,
                   (self.ema_drop if self.ema_drop is not None else ""), arrival,
                   val_metrics.get("val_reward", ""), val_metrics.get("val_served_mbps", ""),
                   val_metrics.get("val_drop_ratio", ""), val_metrics.get("val_feas_rate", ""),
                   val_metrics.get("val_score", ""), self.best_val, self.best_iter]
            writer.writerow(row)
            f.flush()
            if k % 5 == 0 or val_metrics:
                extra = ""
                if val_metrics:
                    extra = (f" | val_r={val_metrics['val_reward']:.3f} "
                             f"val_served={val_metrics['val_served_mbps']:.0f} "
                             f"val_drop={val_metrics['val_drop_ratio']:.4f} "
                             f"val_score={val_metrics['val_score']:.3f}")
                print(f"[iter {self.iter:4d} t={time.time()-t0:6.1f}s] "
                      f"r={st['mean_reward']:.3f} served={st['served_mbps']:.0f} "
                      f"drop={st['drop_ratio_ep']:.3f} feas={st['feas_rate']:.2f} "
                      f"rho={st['mean_rho']:.3f} pcf={st['mean_pcf']:.3f} "
                      f"ent={upd['ent']:.2f} lam={self.lam:.2f}"
                      + extra, flush=True)
            if patience > 0 and self.iter >= min_iters and stale >= patience:
                self.early_stopped = True
                print(f"[early-stop] iter={self.iter} best_iter={self.best_iter}", flush=True)
                break
        f.close()

    def save(self, name="ckpt_latest.pt"):
        path = os.path.join(self.run_dir, name)
        torch.save({
            "iter": self.iter,
            "cfg": self.cfg,
            "spec": self.spec.__dict__,
            "model": self.model.state_dict(),
            "critic": self.critic.state_dict(),
            "best_val": self.best_val,
            "best_val_reward": self.best_val_reward,
            "best_iter": self.best_iter,
            "lam": self.lam,
            "ema_drop": self.ema_drop,
            "seed": self.seed,
            "trainer": "dynamic_ppo_v2",
        }, path)

    def load(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.critic.load_state_dict(ck["critic"])
        self.iter = int(ck.get("iter", 0))
        self.best_val = float(ck.get("best_val", -np.inf))
        self.best_val_reward = float(ck.get("best_val_reward", -np.inf))
        self.best_iter = int(ck.get("best_iter", 0))
        self.lam = float(ck.get("lam", self.lam))
        self.ema_drop = ck.get("ema_drop", None)
        return self.iter
