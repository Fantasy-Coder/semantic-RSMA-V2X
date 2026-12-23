# -*- coding: utf-8 -*-
"""hdrl.dynamic_ppo —— 多时隙语义 URLLC 的 CTDE PPO 训练器。

与静态版 ppo.py 的区别：episode 长度 T>1，按时间反向计算 GAE；网络与
动作变换复用 agents.py / env.py。训练入口完全不需要 SCA；SCA 仅作为
离线对照基线。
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


class DynamicPPOTrainer:
    def __init__(self, spec, cfg: dict, run_dir: str, seed: int = 0, device: str = "cpu"):
        self.spec = spec
        self.cfg = cfg
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.device = device
        self.tcfg = cfg["train"]
        self.pcfg = cfg["ppo"]
        self.dyn = DynamicConfig(**cfg.get("dynamics", {}))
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
            spec, self.dyn, speed_kmh=float(self.tcfg["speed_kmh"]),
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
        # Optional warm start from the static DRL checkpoint (same K/M but
        # larger state because queue/age features are appended).
        init_from = self.tcfg.get("init_from_static")
        if init_from:
            path = init_from if os.path.isabs(init_from) else os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))), init_from
            )
            self._warmstart(path)
        self.opt_pi = torch.optim.Adam(self.model.parameters(), lr=float(self.pcfg["lr_policy"]))
        self.opt_cr = torch.optim.Adam(self.critic.parameters(), lr=float(self.pcfg["lr_critic"]))
        self.iter = 0
        self.best_val = -np.inf
        self.best_iter = 0
        self.early_stopped = False
        self._csv_path = os.path.join(run_dir, "train_log.csv")
        self._write_header = not os.path.exists(self._csv_path)

    # ---------------- optional warm start ----------------
    def _warmstart(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        old = ck["model"]
        new = self.model.state_dict()
        K = self.spec.K
        old_ud_new = self.env.user_dim
        old_ud = 3 + (0 if self.obs_mode == "v1" else 2 * self.spec.M)
        # warm-start map assumes v1 static checkpoint: per-user 3 dims + global 5
        src = None
        for key in ("upper.trunk.0.weight", "lower.trunk.0.weight"):
            if key not in old or key not in new:
                return
        # upper / critic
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
                new[keyb] = old[keyb]
        # lower input layout for MLP: [per-user state, global5, rho(K)]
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
        new[keyb] = old[keyb]
        # copy remaining parameters with identical shape
        for key, val in old.items():
            if key in new and tuple(new[key].shape) == tuple(val.shape) and key not in new_glob:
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
        T = int(self.dyn.T)
        S_all, rho_raw_all, rho_all, u_all = [], [], [], []
        rew = np.zeros((T, n), dtype=np.float32)
        served = np.zeros((T, n), dtype=np.float64)
        dropped = np.zeros((T, n), dtype=np.float64)
        arrived = np.zeros((T, n), dtype=np.float64)
        feas = np.zeros((T, n), dtype=np.float32)
        pcf = np.zeros((T, n), dtype=np.float64)
        rhom = np.zeros((T, n), dtype=np.float64)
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
                rew[t, i] = r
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
        slot_s = self.dyn.slot_s
        stats = {
            "mean_reward": float(rew.sum(axis=0).mean()),
            "served_mbps": float(served.sum(axis=0).mean() / (T * slot_s)),
            "dropped_mbps": float(dropped.sum(axis=0).mean() / (T * slot_s)),
            "drop_ratio": float(dropped.sum() / max(arrived.sum(), 1e-12)),
            "feas_rate": float(feas.mean()),
            "mean_pcf": float(pcf.mean()), "mean_rho": float(rhom.mean()),
        }
        return roll, stats

    # ---------------- PPO update ----------------
    def update(self, roll) -> dict:
        pcfg = self.pcfg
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
        agg = {"pi_loss": 0.0, "v_loss": 0.0, "kl": 0.0, "ent": 0.0, "nb": 0}
        for _ep in range(int(pcfg["epochs"])):
            idx_all = torch.randperm(n, device=self.device)
            for i0 in range(0, n, bs):
                idx = idx_all[i0 : i0 + bs]
                lp_new = self.model.joint_log_prob(S[idx], RHO_RAW[idx], RHO[idx], U[idx])
                ratio = torch.exp(lp_new - OLD[idx]).clamp(0.05, 10.0)
                a = ADV[idx]
                pi_loss = -torch.min(ratio * a, torch.clamp(ratio, 1 - eps, 1 + eps) * a).mean()
                v = self.critic(S[idx])
                v_loss = torch.mean((v - RET[idx]) ** 2)
                ent = self.model.joint_entropy()
                loss = pi_loss + 0.5 * v_loss - float(pcfg["ent_coef"]) * ent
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
        return {k: (v / max(agg["nb"], 1) if k != "nb" else v) for k, v in agg.items()}

    # ---------------- validation ----------------
    @torch.no_grad()
    def validate(self):
        self.model.eval()
        rewards, served, dropped, arrived, feas = [], [], [], [], []
        for idx in self.val_ids:
            ctx = self.venv.make_episode(idx)
            total = 0.0
            for _ in range(int(self.dyn.T)):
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
        T = int(self.dyn.T)
        slot_s = self.dyn.slot_s
        n = len(self.val_ids)
        return {
            "val_reward": float(np.mean(rewards)),
            "val_served_mbps": float(np.sum(served) / (n * T * slot_s)),
            "val_dropped_mbps": float(np.sum(dropped) / (n * T * slot_s)),
            "val_drop_ratio": float(np.sum(dropped) / max(np.sum(arrived), 1e-12)),
            "val_feas_rate": float(np.mean(feas)),
        }

    # ---------------- train loop ----------------
    def train(self, iters: int):
        f = open(self._csv_path, "a", encoding="utf-8", newline="")
        writer = csv.writer(f)
        if self._write_header:
            writer.writerow(["iter", "elapsed_s", "mean_reward", "served_mbps", "dropped_mbps",
                             "drop_ratio", "feas_rate", "mean_pcf", "mean_rho", "pi_loss", "v_loss",
                             "kl", "ent", "val_reward", "val_served_mbps", "val_drop_ratio",
                             "val_feas_rate", "best_val", "best_iter"])
        t0 = time.time()
        patience = int(self.pcfg.get("early_stop_patience", 0) or 0)
        min_iters = int(self.pcfg.get("early_stop_min_iters", 0) or 0)
        stale = 0
        val_every = int(self.pcfg.get("val_every", 1))
        for k in range(iters):
            self.iter += 1
            roll, st = self.collect(int(self.pcfg["rollout"]))
            upd = self.update(roll)
            val_metrics = {}
            if self.iter % val_every == 0 or self.iter == 1:
                val_metrics = self.validate()
                if val_metrics["val_reward"] > self.best_val + 1e-9:
                    self.best_val = val_metrics["val_reward"]
                    self.best_iter = self.iter
                    stale = 0
                    self.save("ckpt_best.pt")
                else:
                    stale += 1
            self.save("ckpt_latest.pt")
            row = [self.iter, round(time.time() - t0, 2), st["mean_reward"], st["served_mbps"],
                   st["dropped_mbps"], st["drop_ratio"], st["feas_rate"], st["mean_pcf"],
                   st["mean_rho"], upd["pi_loss"], upd["v_loss"], upd["kl"], upd["ent"],
                   val_metrics.get("val_reward", ""), val_metrics.get("val_served_mbps", ""),
                   val_metrics.get("val_drop_ratio", ""), val_metrics.get("val_feas_rate", ""),
                   self.best_val, self.best_iter]
            writer.writerow(row)
            f.flush()
            if k % 5 == 0 or val_metrics:
                print(f"[iter {self.iter:4d} t={time.time()-t0:6.1f}s] "
                      f"r={st['mean_reward']:.3f} served={st['served_mbps']:.0f} "
                      f"drop={st['drop_ratio']:.3f} feas={st['feas_rate']:.2f} "
                      f"rho={st['mean_rho']:.3f} pcf={st['mean_pcf']:.3f}"
                      + (f" | val_r={val_metrics.get('val_reward', float('nan')):.3f} "
                         f"val_served={val_metrics.get('val_served_mbps', float('nan')):.0f} "
                         f"val_drop={val_metrics.get('val_drop_ratio', float('nan')):.3f}" if val_metrics else ""),
                      flush=True)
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
            "best_iter": self.best_iter,
        }, path)

    def load(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.critic.load_state_dict(ck["critic"])
        self.iter = int(ck.get("iter", 0))
        self.best_val = float(ck.get("best_val", -np.inf))
        self.best_iter = int(ck.get("best_iter", 0))
        return self.iter
