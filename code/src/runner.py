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
# 分解实验的动作覆盖（rl.fixed_kappa / rl.g_override_frac）
# ----------------------------------------------------------------------
def _apply_overrides(env: RSMAV2XEnv, a: np.ndarray, rl: Dict,
                     frac: float = 1.0) -> np.ndarray:
    """按配置把动作的 κ 均值维 / 共享比例维钉到指定值，其余维原样保留。

    为什么需要：实验记录 §6.7.6 的诊断显示 DDPG 学不出"好常数"，但不知道
    是 17 维**都**学不会，还是某一维（ρ 或 κ 或 g）把整体拖住。把一维钉住、
    只让其余维学，能把问题定位到具体维度，而不改算法本体。

    · `fixed_kappa`：κ 均值维（第 1 维，raw logit）钉住，
      raw = logit((v − min) / (max − min))，与 EvenPolicy 的反解一致；
      ★ 只动第 1 维，绝不动 ρ（第 0 维）：首版误把 ρ 也截到 [−3,3]，
    · `g_override_frac`：训练前 `frac` 比例的步数把 g 那一位（下标 1+3K）
      钉到 `g_override`（课程式地先跑通、再放开）。**训练与评测必须同口径**，
      所以评测时按 `frac=1.0`（课程已结束）不加覆盖，只保留 fixed_kappa。
    """
    a = np.array(a, dtype=np.float64, copy=True)
    k = rl.get("fixed_kappa", None)
    if k is not None:
        a[1] = _inv_kappa(float(k), env.kappa_min, env.kappa_max)
    g = rl.get("g_override", None)
    gf = rl.get("g_override_frac", None)
    if g is not None and gf is not None and frac < float(gf):
        p = (float(g) - env.g_min) / max(env.g_max - env.g_min, 1e-9)
        p = float(np.clip(p, 1e-4, 1 - 1e-4))
        a[1 + 3 * env.K] = float(np.log(p / (1 - p)))
    return a


def _inv_kappa(k: float, kmin: float, kmax: float) -> float:
    """κ 物理值 → raw logit（与 env.decode_action 的映射互逆）。"""
    r = float(np.clip(k, kmin + 1e-4, kmax - 1e-4))
    p = (r - kmin) / max(kmax - kmin, 1e-9)
    return float(np.log(p / (1 - p)))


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
    rollout_recent: List[float] = []   # 最近一次 rollout 的逐步奖励，仅用于日志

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
        rollout_recent = rollout["rew"].tolist()
        last_loss = agent.update(rollout)
        n_update += 1
        hist["ppo_loss"].append(last_loss.get("ppo/pi_loss", float("nan")))

        elapsed = time.time() - t0
        if n_update % log_every == 0 or step >= total:
            # 与 DDPG 同理：ep_ret/ep_len 跨 rollout 边界时可能落在 done 之后
            # （ep_len=0 ⇒ 打出 0.000），改用最近 100 步的均值。
            _recent = np.asarray(rollout_recent, dtype=float)
            _r_show = float(_recent[-100:].mean()) if _recent.size else float("nan")
            print(f"  [PPO] step={step:6d}  ep_ret={_r_show:7.3f}  "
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
def _constraint_violations(env: RSMAV2XEnv, info) -> np.ndarray:
    """把 env.evaluate 的四条硬约束折成归一化违反量 v_i ∈ [0, 1]。

    顺序：sat（饱和度不足）/ delay（超期比例）/ rel（可靠度不足）/ rate（谱效不足）。
    归一化后量纲一致，对偶变量才能用同一个步长上升。
    """
    sat = np.asarray(info.satisfaction, dtype=float)
    v_sat = float(np.mean(np.maximum(1.0 - sat, 0.0)))
    delay = np.asarray(info.delay_ms, dtype=float) / max(env.deadline_s * 1e3, 1e-9)
    v_delay = float(np.mean(np.maximum(delay - 1.0, 0.0)))
    psuc = np.asarray(info.success_prob, dtype=float)
    v_rel = float(np.mean(np.maximum(env.stop_prob - psuc, 0.0)) / max(env.stop_prob, 1e-9))
    rate = np.asarray(info.rate_sem, dtype=float)
    v_rate = float(np.mean(np.maximum(env.min_rate - rate, 0.0)) / max(env.min_rate, 1e-9))
    return np.array([v_sat, v_delay, v_rel, v_rate], dtype=np.float64)


def train_ddpg(agent, env: RSMAV2XEnv, cfg: Dict, num_users: int, speed_kmh: float | None,
               max_seconds: float) -> Dict[str, List]:
    rl = cfg["rl"]
    # ------------------------------------------------------------------
    # 训练目标（2026-12-19）：weighted = 现行固定权重奖励；
    #                          cmdp     = 约束感知：max S-SE s.t. 四条约束，
    #                                     用拉格朗日对偶变量 λ 处理（见 docs/口径-v2）
    #   · 目标项 = min(S-SE / sse_ref, 1.5)，sse_ref = 6000·K（v2 口径）
    #   · 约束项 v_i = 逐拍违反量（sat 不足 / 时延超限 / 可靠度不足 / 谱效不足）
    #   · 训练奖励 = 目标项 − Σ_i λ_i·v_i，λ_i 按 episode 对偶上升，
    #     这样"主指标"直接进目标，"达标"由 λ 而非人手权重来管。
    # ------------------------------------------------------------------
    tcfg = cfg.get("train", {}) or {}
    rwd_mode = str(tcfg.get("reward", rl.get("train_reward", "weighted"))).lower()
    use_cmdp = rwd_mode == "cmdp"
    lam = np.zeros(4, dtype=np.float64)
    eta = float(tcfg.get("dual_eta", 0.08))
    lam_max = float(tcfg.get("dual_lambda_max", 2.0))
    dual_warm = int(tcfg.get("dual_warmup_episodes", 3))
    projection = str(tcfg.get("projection", "none")).lower()
    # ★ 2026-12-19：原实现硬编码 min(total_steps, 16000)，把 4 万步的配置
    #   悄悄截成 1.6 万步（文献里同类小网络训练 800–1000 episode ≈ 8–10 万步，
    #   1.6 万步明显不足）。改为只受可配置上限保护，默认 20 万步。
    total = int(min(int(rl["total_steps"]), int(rl.get("max_steps_cap", 200000))))
    warmup = 1000
    batch = 128
    # 每步更新次数：DDPG 的样本效率来自"一次环境交互、多次梯度更新"。
    # 退火前（warmup 前）不更新；之后每步 utd 次。缺省 2 是 CPU 上
    # 与 PPO 同量级耗时、又明显快于 utd=1 的折中（configs 可覆盖）。
    utd = int(rl.get("ddpg_utd", 2))
    hist: Dict[str, List] = {"step": [], "ep_ret": [], "sem_rate": [], "violation": [],
                            "loss": [], "lam0": [], "lam1": [], "lam2": [], "lam3": []}
    buf_o, buf_a, buf_r, buf_o2, buf_d = [], [], [], [], []
    # ★ 演员-批评家热启动（2026-12-18，rl.ddpg_seed_replay 指定 npz）：
    #   把启发式策略在**同一环境**里采到的 (s,a,r,s') 先灌进经验池。
    #   它不改算法，也不改评测口径（基线在评测时照旧单独跑），只是把
    #   "1.2 万步内 actor 能找到的动作空间"从"高斯噪声能抖到的邻域"
    #   扩到"Even/Tilted/Random 实际覆盖的区域"。动机见实验记录 §6.7.6：
    #   全程扰动半径 σ=0.5 的探索对 17 维动作来说是散点，critic 无从收敛。
    seed_path = str(rl.get("ddpg_seed_replay", "") or "")
    if seed_path:
        try:
            z = np.load(seed_path)
            buf_o = list(np.asarray(z["obs"], dtype=np.float32))
            buf_a = list(np.asarray(z["act"], dtype=np.float32))
            buf_r = list(np.asarray(z["rew"], dtype=np.float64))
            buf_o2 = list(np.asarray(z["obs2"], dtype=np.float32))
            buf_d = list(np.asarray(z["done"], dtype=np.float64))
            print(f"  [DDPG] 热启动经验池 n={len(buf_o)}（{seed_path}）", flush=True)
        except Exception as exc:      # noqa: BLE001
            print(f"  [DDPG] 热启动失败（{exc}），退回空池", flush=True)
    # ★ 经验池存"归一化后的观测"：DDPG 的观测标准化统计量随时间漂移，
    #   若存原始 obs、更新时再统一归一化，早先的样本会被后来的统计量
    #   反复重映射，Q 的回归目标跟着漂 —— 表现为 q_loss 长期不降。
    #   存归一化值后，每条样本的输入是它**被采样时**的表示，与 actor 一致。
    obs = env.reset(num_users, speed_kmh)
    # ★ actor 监督预训练（2026-12-18，rl.ddpg_bc_data 指定 npz）：
    #   用 SCA-BCD 的逐时隙解作标签，纯监督拟合 π(s)→a*，不经过 critic。
    #   与 update() 里的 ddpg_bc_alpha 正则不同：那条在 DDPG 目标里与 −Q
    #   同时下梯度、互相拉扯（实测无效）；这条是"换一个起点后照旧跑原版
    #   DDPG"。评测口径、交互过程、critic 更新全部不变。
    #   ★ 必须在第一次 _norm_obs 之前做：它会用标签统计量覆盖 _on/_ov。
    bc_path = str(rl.get("ddpg_bc_data", "") or "")
    if bc_path:
        try:
            z = np.load(bc_path)
            st = int(rl.get("ddpg_bc_steps", 800))
            res = agent.pretrain_actor(np.asarray(z["obs"]), np.asarray(z["act"]),
                                       steps=st,
                                       lr=float(rl.get("ddpg_bc_lr", agent.lr_a)))
            print(f"  [DDPG] BC 预训练 n={len(z['obs'])} steps={st} "
                  f"mse={res['bc/mse']:.4f}（{bc_path}）", flush=True)
        except Exception as exc:      # noqa: BLE001
            print(f"  [DDPG] BC 预训练失败（{exc}），退回随机初始化", flush=True)
    obs_n = agent._norm_obs(obs)
    ep_ret, ep_len = 0.0, 0
    ep_v = np.zeros(4, dtype=np.float64)      # 本 episode 的四条约束违反量（逐拍均值）
    t0 = time.time()
    step = 0
    while step < total and time.time() - t0 < max_seconds:
        if hasattr(agent, "set_progress"):
            agent.set_progress(step)
        a, _, _ = agent.select(obs)
        # ★ 解析可行性投影（消融开关）：只对 κ 维做"当前信道下传得完"的闭式投影，
        #   不改变 ρ/β/w/g 的语义，也不碰任何约束判定（判定仍走 env.evaluate）。
        if projection == "kappa":
            a = env.project_action(a)
        # ★ 分解实验（2026-12-18）：把动作的某一维按外部指定值覆盖，
        #   用于回答"到底是哪一维学不会"。训练与评测**同口径**覆盖
        #   （evaluate_policy 也读这两个键），否则训练/评测错配。
        a = _apply_overrides(env, np.asarray(a, np.float64), rl,
                             frac=step / max(total, 1))
        obs2, r, done, info = env.step(a, env.METHOD_RSMA_SEM)
        # 约束违反量（与 env.evaluate 的 user_ok 四条一一对应）
        v = _constraint_violations(env, info)
        if use_cmdp:
            r_train = float(min(info.s_se_net / max(env.sse_ref_per_user * env.K, 1e-9), 1.5)
                            - float(lam @ v))
        else:
            r_train = float(r)
        # 角落诊断锚样本：每 500 步刷新一次 (obs, 采样动作)，供 actor 更新时对比
        if getattr(agent, "_diag", False) and step % 500 == 0:
            agent.set_diag_batch(obs_n, a)
        # select() 内部已推进过一次统计量，这里拿到与之对齐的下一观测表示
        obs2_n = agent._norm_obs(obs2)
        buf_o.append(obs_n); buf_a.append(a); buf_r.append(r_train)
        buf_o2.append(obs2_n); buf_d.append(float(done))
        ep_v += v
        if len(buf_o) > 200_000:
            for b in (buf_o, buf_a, buf_r, buf_o2, buf_d):
                del b[0]
        ep_ret += r; ep_len += 1; step += 1
        if done:
            # 对偶上升：λ_i ← max(0, λ_i + η·v̄_i)，v̄ 为 episode 内逐拍均值。
            # 前 dual_warmup 个 episode 只累积观测、不更新 λ（让目标项先起步）。
            if use_cmdp and ep_len > 0 and len(hist["step"]) >= dual_warm:
                lam = np.clip(lam + eta * (ep_v / max(ep_len, 1)), 0.0, lam_max)
            ep_v = np.zeros(4, dtype=np.float64)
            obs = env.reset(num_users, speed_kmh)
            obs_n = agent._norm_obs(obs)
            hist["ep_ret"].append(ep_ret / max(ep_len, 1))
            hist["sem_rate"].append(float(np.mean(info.semantic_rate)))
            hist["violation"].append(info.violation)
            hist["step"].append(step)
            hist["lam0"].append(float(lam[0])); hist["lam1"].append(float(lam[1]))
            hist["lam2"].append(float(lam[2])); hist["lam3"].append(float(lam[3]))
            ep_ret, ep_len = 0.0, 0
        else:
            obs = obs2
            obs_n = obs2_n
        if step >= warmup and len(buf_o) >= batch:
            for _ in range(max(utd, 1)):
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
            # ★ 打印用"最近 100 步的均值"，不用 ep_ret/ep_len：
            #   千步整数点若恰好落在 episode 边界（episode=30 步、1000 是 30
            #   的非整数倍，但 3000/6000/9000/12000 都是 30 的倍数）上，
            #   ep_len 已被 done 分支清零 ⇒ 打出 0.000，看起来像训练崩了。
            #   实测 dd_td3b_s0 的 400 个 episode 无一为 0，纯属打印假象。
            _recent = buf_r[-100:]
            _r_show = float(np.mean(_recent)) if _recent else float("nan")
            _ds = ""
            if getattr(agent, "diag_stat", None):
                d = agent.diag_stat
                _ds = "  " + " ".join(f"{k}={v:+.3f}" for k, v in d.items())
            print(f"  [DDPG] step={step:6d}  ep_ret={_r_show:7.3f}  "
                  f"noise={getattr(agent, 'noise', float('nan')):.2f}  "
                  f"lam={np.round(lam, 2).tolist()}  {time.time() - t0:5.1f}s{_ds}",
                  flush=True)
    hist["train_seconds"] = time.time() - t0
    hist["actual_steps"] = step
    return hist


# ----------------------------------------------------------------------
# 评估：跑若干步，汇总指标
# ----------------------------------------------------------------------
def evaluate_policy(policy, cfg: Dict, num_users: int, speed_kmh: float | None,
                    method: str, steps: int, seed: int = 0,
                    freeze: bool = False, override: Dict | None = None,
                    episodes: int | None = None) -> Dict[str, float]:
    """在给定 (K, 车速, 多址方式) 下评估一个策略，返回均值指标与推理时延。

    override：透传给 env.reset 的场景覆盖（如 {"num_units": N} 做负载扫描）。

    ★ episodes（2026-12-19 新增）：按**完整 episode** 评估。
      原因：episode_len=30 而中期主表跑 100 步，实际跨了 3–4 个 episode、
      每个 episode 重新 reset 会抽到**不同随机几何**，指标随步数单调漂移
      （K=8 同一策略：30 步 reward 0.41 → 100 步 0.67），跨策略比较因此不可比。
      传 episodes=n 时，评估 n 个完整 episode（步数 = n×episode_len），
      有效样本数从"4 个种子"变成"4n 个随机几何"，方差大幅下降。
    """
    env = RSMAV2XEnv(cfg, seed=seed)
    # ★ reset 必须在 policy.reset() 之前：env.reset 会按本次 K 重算 num_units /
    #   共享基座 G，而 env.act_dim、g_min/g_max 也要 reset 之后才就绪。
    #   ModelBasedPolicy 在 act 里缓存种子动作，若先 reset 策略，第一次 act 拿到
    #   的仍是上一个 K 的维度（dd_bench 里 K=8 ckpt 首次调用就撞维度 27 vs 20）。
    obs = env.reset(num_users, speed_kmh, override=override)
    if freeze:
        env.freeze(True)
    policy.reset()

    sem, viol, delay, succ, sse, rew, lat = [], [], [], [], [], [], []
    uok, sseok, fidm, crate = [], [], [], []     # user_ok / s_se_ok / 保真度 / 公共流速率
    minsat, jain, psmin, dmax = [], [], [], []   # 最差满意度 / Jain / 最差 psuc / 最大时延
    ssenet = []                                  # 论文口径 S-SE（分母恒 1 份 T，见 env.py L912）
    ep_len = int(getattr(env, "episode_len", 30))
    n_steps = int(episodes) * ep_len if episodes else int(steps)
    n_done = 0
    for _ in range(n_steps):
        t0 = time.perf_counter()
        a = policy.act(obs, env, deterministic=True)
        # 分解实验（rl.fixed_kappa）：与训练同口径——评测时也把 κ 均值钉住，
        # 否则"训练时不学 κ、评测时让随机的 κ 维起作用"就是自欺。
        # g 的课程覆盖在评测时不生效（课程已结束），见 _apply_overrides。
        if cfg.get("rl", {}).get("fixed_kappa", None) is not None:
            a = _apply_overrides(env, np.asarray(a, np.float64), cfg["rl"], frac=1.0)
        lat.append((time.perf_counter() - t0) * 1e3)       # ms
        obs, r, done, info = env.step(a, method=method)
        sem.append(float(np.mean(info.semantic_rate)))
        sse.append(float(np.mean(info.s_se)))
        ssenet.append(float(info.s_se_net))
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
            n_done += 1
            if episodes and n_done >= int(episodes):
                break
            obs = env.reset(num_users, speed_kmh, override=override)
    return {
        "method": method,
        "policy": getattr(policy, "name", "?"),
        "K": num_users,
        "speed_kmh": -1.0 if speed_kmh is None else float(speed_kmh),
        "seed": int(seed),
        "sem_rate": float(np.mean(sem)),
        "s_se": float(np.mean(sse)),
        # 论文口径 S-SE：分母恒为 1 份 T、不乘 user_ok（见 env.py L912–919 注释）
        "s_se_net": float(np.mean(ssenet)),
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
