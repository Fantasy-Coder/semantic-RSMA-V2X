# Ordinary PSCom-RSMA (κ=0) high-load dynamic URLLC — DRL attempt notes

Working dir: `E:\Graduation_project\project-main\drl`, Python `..\envs\rsma_sem\python.exe`.
Scope respected: `hdrl/`, README, existing configs/results/runs untouched. New files:
`scripts/train_ordinary_dynamic.py`, `runs/ordinary_dynamic*/`, `results/ordinary_dynamic_eval.json`, this note.

## TL;DR

- The v2 trainer loads config + static warm-start without shape/layout errors (29→77 state mapping verified), **but the static lower head is saturated**; a plain run of `scripts/train_dynamic_v2.py` stayed at ~185 Mbps / drop ~0.67 for 180+ iters (stopped at iter 181/450).
- Adapted trainer (`scripts/train_ordinary_dynamic.py`, subclass; `hdrl/dynamic_ppo_v2.py` untouched) resets the saturated lower head and retrains. Best run: **`ordinary_dynamic_v1_heur_pc080`** (220 iters, seed 0), evaluated on 24 independent episodes:
  - **served 266.2 Mbps**, **drop_ratio mean 0.5923** (max episode 0.6095), **reward −118.37**, feasible 1.000, **episodes ≤1%: 0/24**, worst-user pooled drop 0.7998 (per-user pooled drop range 0.201–0.800), per-episode max-user-drop mean 0.7998.
- Same episodes 0–3 as shared baselines: DRL (main) served 271.8 / drop 0.5838 / reward −116.46 vs **myopic_sca_3start 900.6 / 0.0686 / +3.50** and urgency_aware_grid 321.6 / 0.5367 / −105.69. **DRL is far worse than SCA (−628.8 Mbps served, +51.5 pp drop on 4 paired episodes) and also below urgency_aware_grid (−49.8 Mbps, +4.7 pp drop).**
- Diagnostic: the official structured lower-action family (`p_c, beta, alpha, mix` → MRT/RZF mixture) appears to cap far below SCA here. A 360-policy fixed-heuristic probe on eval episodes 0–3 reached at best 238.8 Mbps / drop 0.6155 / reward −124.47; the existing urgency_aware_grid reached 321.6. This is the likely structural reason DRL in this action space cannot approach myopic SCA (~900 Mbps).

## 1. Warm-start smoke test

- `state_dim=77`, `user_dim=9`, `lower_in_dim=85`, lower output 25, T=20, slot 0.5 ms, K=8, M=4, κ=0, arrival 130 Mbps/user (offered mean 1038.55 Mbps realized).
- `runs/ordinary_static/ckpt_best.pt`: static `state_dim=29` (per user 3 dims + 5 globals), lower input 37. `_warmstart` maps per-user 3 dims into each 9-dim block, globals into `[72:77]`, rho into lower tail, critic first layer 29→77; `upper/lower.log_std` copied. No shape error. First-layer block mapping verified programmatically (`upper warmstart block mapping ok: True`).
- Frozen warm-start static policy on 24 eval episodes: served 186.3 Mbps, drop 0.6723, reward −136.71, feasible 0.9917. Diagnostic on states: lower pre-tanh outputs up to ~13, `beta` one-hot on user 3 (`[0,0,0,1,0,0,0,0]`), `alpha` ≈ one-hot user 3, rho clipped to 0.2 → tanh saturated, PPO gradients ~0.
- Plain official run `runs/ordinary_dynamic_v1` (`scripts/train_dynamic_v2.py --cfg configs/drl_urllc_ordinary_m130.yaml --iters 450 --set ppo.val_episodes=24 --set ppo.val_every=5 --set ppo.save_every=25 --out ordinary_dynamic_v1 --seed 0`): 126 s / 181 iters, rollout served stayed 181–190 Mbps, drop 0.668–0.678; manually cancelled. No completed `train_summary.json`; `ckpt_best.pt` is from iter 1. Eval 24 ep: served 190.2, drop 0.6685, reward −135.84, feasible 0.9917.

## 2. Adapted trainer (`scripts/train_ordinary_dynamic.py`)

Subclass of unmodified `hdrl.dynamic_ppo_v2.DynamicPPOTrainerV2`. After parent warm-start:
- `init-mode reset_lower_head[_logstd]`: zero `lower.mu` weight/bias (uniform beta/alpha, mix 0.5, p_c 0.5); reset lower (and optionally upper) `log_std` to `-0.7`. Keeps static upper actor, hidden layers, critic warm-start.
- `init-mode heuristic_mrt_pc080|pc090`: zero lower head then set bias: `bias[0]=(p_c-0.20)/0.25` → p_c 0.80/0.90, mix logits `-6` (MRT only), beta/alpha logits 0. Used as structured prior before PPO.
- `init-mode keep` reproduces the official trainer behaviour.

Config base: `configs/drl_urllc_ordinary_m130.yaml` (κ=0, T=20, slot 0.5 ms, deadline 4, buckets 4, arrival 130, init_from_static `runs/ordinary_static/ckpt_best.pt`, constraint disabled, curriculum disabled, select metric `constrained` drop_target 0.015 penalty 200). All runs: seed 0, rollout 48, val_episodes 24 (override from 48), val_every 5, save_every 25, early_stop_patience 0, batch 256, hidden 128, MLP, clip 0.2, gamma 0.95, gae 0.95, max_grad_norm 0.5.

| tag under `runs/` | init | other overrides | iters / time | best_iter | val served / drop / reward at best | 24-ep served | 24-ep drop mean | reward | feasible | ≤1% |
|---|---|---|---|---|---|---|---|---|---|---|
| `ordinary_dynamic_v1` | official keep (plain) | lr etc. from config | 181/450, 126 s, cancelled | 1 | 187 / 0.671 / −136.42 | 190.2 | 0.6685 | −135.84 | 0.9917 | 0/24 |
| `ordinary_dynamic_v1_adapt` | reset lower head + log_std | lr_policy 1e-3→1e-4, lr_critic 1e-3→1e-4 cosine 350, epochs 8, ent 0.001, target_kl 0.1 | 350 / 272 s | 350 | 179 / 0.676 / −137.54 | 175.9 | 0.6785 | −138.20 | 0.9917 | 0/24 |
| `ordinary_dynamic_v1_adapt_lr3e4` | reset lower head + log_std | config optim (lr 3e-4→3e-5, critic 1e-3→1e-4, cosine 400), epochs 6, ent 0.0002, target_kl 0.05 | 350 / 254 s | 350 | 177 / 0.678 / −138.02 | 175.1 | 0.6793 | −138.37 | 0.9938 | 0/24 |
| **`ordinary_dynamic_v1_heur_pc080`** (MAIN) | heuristic p_c=0.80, mix~0, beta/alpha uniform; lower log_std −0.7 | lr_policy 1e-3→1e-4, lr_critic 1e-3→1e-4 cosine 220, epochs 8, ent 0.001, target_kl 0.1 | 220 / 180 s | 220 | 267 / 0.5931 / −118.52 | **266.2** | **0.5923** | **−118.37** | **1.0000** | **0/24** |
| `ordinary_dynamic_v1_heur_pc090` | heuristic p_c=0.90, mix~0 | same as pc080 | 220 / 181 s | 10 | 250 / 0.6073 / −121.85 (final iter); best val_reward −121.11 | 256.4 | 0.6010 | −120.38 | 1.0000 | 0/24 |

Note: `ordinary_dynamic_v1_heur_pc080` trained curve in log: iter 5 served 241 / drop 0.618 → iter 220 served 260 / drop 0.600 (rollout); val served 234→267. `heur_pc090` peaked early (iter 10) and slightly degraded; validation selected iter 10.

## 3. Independent evaluation

Script: `runs/ordinary_dynamic_eval_scripts/eval_ordinary_dynamic.py` (same deterministic forward as `scripts/evaluate_dynamic.py::eval_model`; no SCA / no heuristic at inference). Eval seeds: env 7000+i, h 2700000+i, arrival 3700000+i, i=0..23; offered mean 1038.55 Mbps realized. Output: `results/ordinary_dynamic_eval.json` (contains full config, ckpt sha256, metrics, 24 episode rows incl. per-user drop ratios, paired 4-episode comparisons, diagnostics).

MAIN (`ordinary_dynamic_v1_heur_pc080`, ckpt `runs/ordinary_dynamic_v1_heur_pc080/ckpt_best.pt`, sha256 `8eea35a8589fed3908805dad8d9c25b4a9b688bbe63e50d85d932038e9f9003c`, iter 220):
- served 266.21 Mbps; dropped 615.20 Mbps; reward −118.37; offered 1038.55.
- drop_ratio: mean 0.5923 ± 0.0118, pooled 0.5924, max episode 0.6095; **episodes ≤1%: 0/24**; ≤2%: 0/24.
- feasible rate 1.0000 (min 1.0, all 24 episodes); deadline miss events total 2431; mean queue 1.451 Mbit; mean rho 0.25; mean pcf 0.922.
- per-user drop: worst user pooled 0.7998; per-episode max-user-drop mean 0.7998; per-user pooled drop ratios `[0.2011, 0.6342, 0.5987, 0.6455, 0.5972, 0.6209, 0.6371, 0.7998]` (users 1–7 all ≥63%). Mean per-user served Mbps `[81.7, 22.6, 27.7, 21.0, 28.0, 24.8, 34.7, 25.8]`.

Fair comparison on shared episodes 0–3 (existing `results/ordinary_load_recommended_n4.json`, identical env/seeds/dynamics; not re-run):

| policy | reward mean | served Mbps | drop_ratio mean | drop_ratio max episode | ≤1% | feasible |
|---|---|---|---|---|---|---|
| myopic_sca_3start (existing, 4 ep) | +3.502 | 900.57 | 0.0686 | 0.0941 | 0/4 | 1.000 |
| urgency_aware_grid (existing, 4 ep) | −105.69 | 321.62 | 0.5367 | 0.5472 | 0/4 | 1.000 |
| **DRL main heur_pc080 (4 ep 0–3)** | **−116.46** | **271.8** | **0.5838** | **0.5926** | 0/4 | 1.000 |
| DRL heur_pc090 (4 ep) | −119.06 | 259.3 | 0.5951 | 0.6051 | 0/4 | 1.000 |
| DRL adapt (zero head, 4 ep) | −137.37 | 178.2 | 0.6754 | 0.6873 | 0/4 | 1.000 |
| frozen static init (4 ep) | −136.83 | 185.2 | 0.6735 | 0.6824 | 0/4 | 1.000 |

Paired mean diff DRL main − myopic_sca_3start: reward −119.96, served −628.8 Mbps, drop +0.5151. DRL main − urgency_aware_grid: reward −10.77, served −49.8 Mbps, drop +0.0470. Per-episode pairs are in the JSON.

## 4. Structured-action diagnostic

360 fixed deterministic policies over the official structured action family, evaluated with `hdrl.dynamic_env` on eval episodes 0–3: p_c ∈ {0.2,0.25,0.3,0.4,0.6,0.8}, mix ∈ {0,0.25,0.5,0.75,1}, beta ∈ {uniform, queue, urgency, urgency²}, alpha ∈ {uniform, g0-softmax, urgency}, rho=0.25. Best reward −124.47 (served 238.8, drop 0.6155) at p_c=0.80, mix=0, beta queue/urgency-weighted, alpha uniform/urgency. Higher p_c (.9/.95) with top2/top3 alpha was already covered by shared `urgency_aware_grid` (321.6 Mbps). Conclusion: the parameterization `({p_c,beta,alpha,mix})` cannot express the per-user SCA beamformers that reach ~900 Mbps at 130 Mbps/user; this is a plausible structural bottleneck, not merely an optimization failure. (Probe grid is not exhaustive, so treat as diagnostic, not a formal upper bound.)

## 5. Honest caveats

1. DRL badly loses to myopic_sca_3start on served, drop, reward, and per-user fairness; feasible rate 1.0 only means power/link feasibility, not deadline feasibility (drop ~59%).
2. MAIN run's initial lower-head bias (p_c=0.80, mix=0, uniform beta/alpha) came from a heuristic probe on eval episodes 0–3 (same p_c grid as existing urgency_aware_grid), so its absolute 24-episode numbers are not from an untouched-seed design. The clean zero-head runs (`ordinary_dynamic_v1_adapt`, `..._lr3e4`) and the frozen-init baseline confirm the negative conclusion at ~176–190 Mbps / drop ~0.67–0.68.
3. Baseline numbers are quoted from the existing shared JSON (4 episodes); SCA was not re-run.
4. Plain official-config run was cancelled at iter 181/450 and has no completed summary; its ckpt_best is iter 1.
5. Training time per run ~3–4.5 min (single process, single torch thread); total wall time incl. probes/eval within ~15 min window at the time of writing (started 23:10, runs done 23:18, eval 23:19).
