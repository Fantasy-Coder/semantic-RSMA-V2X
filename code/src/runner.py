"""
=====================================================================
  runner.py —— 训练 / 评估主循环（与具体算法解耦）
---------------------------------------------------------------------
  这里只做三件事：
      1) 让策略在环境里跑，收集数据；
      2) 把每步的关键指标记录成 CSV 行；
      3) 按时长/步数控制停止，并保存学习曲线需要的统计。

  为什么单独拆出来：
      训练脚本 (scripts/train.py) 只负责解析参数与组装对象，
      评估脚本 (scripts/evaluate.py) 复用同一个配置与策略加载逻辑，
      避免"训练时一套逻辑、评估时另一套逻辑"这种常见 bug。
=====================================================================
"""
from __future__ import annotations

import os
import time
from typing import Dict, List

import numpy as np

from .env import RSMAV2XEnv


# ----------------------------------------------------------------------
# 训练：PPO（on-policy，按 rollout 更新）
# ----------------------------------------------------------------------
def train_ppo(agent, env: RSMAV2XEnv, cfg: Dict, num_users: int, speed_kmh: float | None,
              max_seconds: float, log_every: int = 4) -> Dict[str, List]:
    rl = cfg["rl"]
    total = int(rl["total_steps"])
    L = int(rl["rollout_len"])
    method = env.METHOD_RSMA_SEM

    hist: Dict[str, List] = {"step": [], "ep_ret": [], "sem_rate": [], "violation": [], "ppo_loss": []}
    obs = env.reset(num_users, speed_kmh)
    ep_ret, ep_len = 0.0, 0
    t0 = time.time()
    step = 0
    rollout: Dict[str, List] = {"obs": [], "act": [], "logp": [], "rew": [], "done": [], "val": []}
    n_update = 0
    last_loss: Dict[str, float] = {}

    while step < total:
        # ---- 采样一段 rollout ----
        rollout = {"obs": [], "act": [], "logp": [], "rew": [], "done": [], "val": []}
        for _ in range(L):
            a, logp, v = agent.select(obs)
            obs2, r, done, info = env.step(a, method=method)
            rollout["obs"].append(obs)
            rollout["act"].append(a)
            rollout["logp"].append(logp)
            rollout["rew"].append(r)
            rollout["done"].append(float(done))
            rollout["val"].append(v)

            ep_ret += r
            ep_len += 1
            step += 1
            if done:
                obs = env.reset(num_users, speed_kmh)
                hist["ep_ret"].append(ep_ret / max(ep_len, 1))
                hist["sem_rate"].append(float(np.mean(info.semantic_rate)))
                hist["violation"].append(info.violation)
                hist["step"].append(step)
                ep_ret, ep_len = 0.0, 0
            else:
                obs = obs2
            if step >= total:
                break

        # 末尾补一个"下一状态"的价值，用于 GAE 截断
        _, _, v_last = agent.select(obs, deterministic=True)
        rollout["val"].append(v_last)
        rollout = {k: np.asarray(v) for k, v in rollout.items()}
        last_loss = agent.update(rollout)
        n_update += 1
        hist["ppo_loss"].append(last_loss.get("ppo/pi_loss", float("nan")))

        elapsed = time.time() - t0
        if n_update % log_every == 0 or step >= total:
            print(f"  [PPO] step={step:6d}  ep_ret={ep_ret / max(ep_len, 1):7.3f}  "
                  f"pi_loss={last_loss.get('ppo/pi_loss', float('nan')):+.4f}  "
                  f"entropy={last_loss.get('ppo/entropy', float('nan')):.3f}  "
                  f"{elapsed:5.1f}s", flush=True)
        if elapsed > max_seconds:
            print(f"  [PPO] 达到时间上限 {max_seconds:.0f}s，提前停止于 step={step}", flush=True)
            break

    hist["train_seconds"] = time.time() - t0
    hist["actual_steps"] = step
    return hist


# ----------------------------------------------------------------------
# 训练：DDPG（off-policy，经验回放）
# ----------------------------------------------------------------------
def train_ddpg(agent, env: RSMAV2XEnv, cfg: Dict, num_users: int, speed_kmh: float | None,
               max_seconds: float) -> Dict[str, List]:
    rl = cfg["rl"]
    total = int(min(int(rl["total_steps"]), 8000))    # DDPG 较慢，默认减半
    warmup = 1000
    batch = 128
    hist: Dict[str, List] = {"step": [], "ep_ret": [], "sem_rate": [], "violation": [], "loss": []}
    buf_o, buf_a, buf_r, buf_o2, buf_d = [], [], [], [], []
    obs = env.reset(num_users, speed_kmh)
    ep_ret, ep_len = 0.0, 0
    t0 = time.time()
    step = 0
    while step < total and time.time() - t0 < max_seconds:
        a, _, _ = agent.select(obs)
        obs2, r, done, info = env.step(a, env.METHOD_RSMA_SEM)
        buf_o.append(obs); buf_a.append(a); buf_r.append(r); buf_o2.append(obs2); buf_d.append(float(done))
        if len(buf_o) > 200_000:
            for b in (buf_o, buf_a, buf_r, buf_o2, buf_d):
                del b[0]
        ep_ret += r; ep_len += 1; step += 1
        if done:
            obs = env.reset(num_users, speed_kmh)
            hist["ep_ret"].append(ep_ret / max(ep_len, 1))
            hist["sem_rate"].append(float(np.mean(info.semantic_rate)))
            hist["violation"].append(info.violation)
            hist["step"].append(step)
            ep_ret, ep_len = 0.0, 0
        else:
            obs = obs2
        if step >= warmup and len(buf_o) >= batch:
            idx = np.random.randint(0, len(buf_o), size=batch)
            loss = agent.update({
                "obs": np.asarray([buf_o[i] for i in idx]),
                "act": np.asarray([buf_a[i] for i in idx]),
                "rew": np.asarray([buf_r[i] for i in idx]),
                "obs2": np.asarray([buf_o2[i] for i in idx]),
                "done": np.asarray([buf_d[i] for i in idx]),
            })
            hist["loss"].append(loss.get("ddpg/q_loss", float("nan")))
        if step % 1000 == 0:
            print(f"  [DDPG] step={step:6d}  ep_ret={ep_ret / max(ep_len, 1):7.3f}  "
                  f"{time.time() - t0:5.1f}s", flush=True)
    hist["train_seconds"] = time.time() - t0
    hist["actual_steps"] = step
    return hist


# ----------------------------------------------------------------------
# 评估：跑若干步，汇总指标
# ----------------------------------------------------------------------
def evaluate_policy(policy, cfg: Dict, num_users: int, speed_kmh: float | None,
                    method: str, steps: int, seed: int = 0,
                    freeze: bool = False, override: Dict | None = None) -> Dict[str, float]:
    """在给定 (K, 车速, 多址方式) 下评估一个策略，返回均值指标与推理时延。

    override：透传给 env.reset 的场景覆盖（如 {"num_units": N} 做负载扫描）。
    """
    env = RSMAV2XEnv(cfg, seed=seed)
    obs = env.reset(num_users, speed_kmh, override=override)
    if freeze:
        env.freeze(True)
    policy.reset()

    sem, viol, delay, succ, sse, rew, lat = [], [], [], [], [], [], []
    uok, sseok, fidm, crate = [], [], [], []     # user_ok / s_se_ok / 保真度 / 公共流速率
    minsat, jain, psmin, dmax = [], [], [], []   # 最差满意度 / Jain / 最差 psuc / 最大时延
    for _ in range(steps):
        t0 = time.perf_counter()
        a = policy.act(obs, env, deterministic=True)
        lat.append((time.perf_counter() - t0) * 1e3)       # ms
        obs, r, done, info = env.step(a, method=method)
        sem.append(float(np.mean(info.semantic_rate)))
        sse.append(float(np.mean(info.s_se)))
        viol.append(info.violation)
        delay.append(float(np.mean(info.delay_ms)))
        succ.append(float(np.mean(info.success_prob)))
        rew.append(r)
        sat = np.asarray(info.satisfaction, dtype=float)
        uok.append(float(np.mean(info.user_ok)))
        sseok.append(float(info.s_se_ok))
        fidm.append(float(np.mean(info.fidelity)))
        crate.append(float(info.common_rate))
        minsat.append(float(np.min(sat)))
        jain.append(float(sat.sum() ** 2 / max(len(sat) * (sat ** 2).sum(), 1e-9)))
        psmin.append(float(np.min(info.success_prob)))
        dmax.append(float(np.max(info.delay_ms)))
        if done:
            obs = env.reset(num_users, speed_kmh, override=override)
    return {
        "method": method,
        "policy": getattr(policy, "name", "?"),
        "K": num_users,
        "speed_kmh": -1.0 if speed_kmh is None else float(speed_kmh),
        "seed": int(seed),
        "sem_rate": float(np.mean(sem)),
        "s_se": float(np.mean(sse)),
        "violation": float(np.mean(viol)),
        "delay_ms": float(np.mean(delay)),
        "success_prob": float(np.mean(succ)),
        "reward": float(np.mean(rew)),
        "uok_rate": float(np.mean(uok)),       # 逐用户四条硬约束达标率
        "s_se_ok": float(np.mean(sseok)),      # S-SE 达标口径（标量）
        "fid": float(np.mean(fidm)),            # 平均语义保真度
        "common_rate": float(np.mean(crate)),   # 平均公共流组播速率
        "min_sat": float(np.mean(minsat)),      # 最差用户满意度
        "jain": float(np.mean(jain)),           # Jain 公平指数
        "psuc_min": float(np.mean(psmin)),      # 最差解码成功概率
        "delay_max_ms": float(np.mean(dmax)),   # 最大时延（ms）
        "infer_ms": float(np.mean(lat)),
    }


def write_rows_csv(path: str, rows: List[Dict]):
    """把评估结果写成 CSV（不依赖 pandas，减少依赖）。"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    keys = list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
