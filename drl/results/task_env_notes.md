# Task-level semantic URLLC environment — notes

Scope: **ordinary PSCom-RSMA, κ=0, no shared semantics**. Only these files were added; no existing hdrl/README/configs/runs/old results were modified.

| file | purpose |
|---|---|
| `hdrl/semantic_accuracy.py` | load/interpolate the real semantic accuracy table A(rho, gamma); new table first, old archive fallback with explicit meta |
| `hdrl/task_env.py` | `TaskDynamicConfig`, `TaskDynamicEnv`, fixed-action evaluation helpers |
| `scripts/smoke_task_env.py` | fixed-action smoke/consistency checks → `results/task_env_smoke.json` |
| `results/task_env_smoke.json` | smoke evidence (156 checks passed, 0.34 s) |
| `results/task_env_notes.md` | this document |

## 1. Model / dimensions

- `CellSpec(K=8, M=4, eta=0.6, kappa=0.0, s_bar=5e7, rho_c=0.25)`. `TaskDynamicEnv` rejects `spec.kappa != 0`.
- `p = build_params(spec)` is reused, then copied and `p.c_min = 0.0` (`p_base.c_min` remains 5e6). So `evaluate_rsma_b` still computes `r_p, a, c=(a+r_p)/rho, r_0c, power_ok, a_feasible, feasible` exactly as before, but the task-level model does **not** enforce per-slot `c_k >= c_min`. Capacity uses `ev["c"]`; serving is enabled only if `power_ok and a_feasible` (in practice always true; `feasible` is still reported, `infeasible_penalty` defaults to 0).
- Lower layer action exactly the existing one: `lower_transform(u_raw, K, M, 0)` → `p_c, beta, alpha_mix, mix` (MRT/RZF hybrid), `build_W(..., residual=None, residual_scale=0.0)`, `evaluate(h, W, rho, p, spec)`. `beam_residual_scale` is fixed to **0.0** (`n_res_dims=0`, `lower_dim=25`); passing a non-zero scale or a residual argument raises `ValueError`.
- State/obs: reuses `feats_of`. `base_user_dim=3`, `queue total` (log1p of task count / `queue_scale_tasks`), `queue head age` (/deadline), `deadline_buckets=4` (remaining-deadline buckets, log1p task count / scale) → `user_dim=9`, `state_dim=9*8+5=77`, `lower_in_dim=85`, `upper_dim=8`. `lower_obs(ctx, rho)` still returns `[state(77), rho(8)]` (rho here is the value the caller passes; pass the snapped rho, e.g. `env.snap_rho_action(...)`).
- Channel: same generator as `dynamic_env.make_channel(env_seed_base+i, h_seed_base+i, spec, 50.0)` plus AR(1) evolution `channel_rho=0.8` between slots.

## 2. Action API (rho is discrete 7 levels)

`RHO_LEVELS = (0.25, 0.30, 0.40, 0.55, 0.70, 0.85, 1.00)` — index `0..6` ascending (0 = highest compression, lowest A; 6 = rho=1, highest A).

- `step_ctx(ctx, rho, p_c, beta, alpha_mix, mix, residual=None)`: same call shape as `DynamicURLLCEnv.step_ctx`. `rho` may be
  - integer dtype array/scalar (or Python int), values `0..6` → **level index**; or
  - float dtype array/scalar in `(0,1]` → **continuous rho**, snapped to the nearest level.
- `step_ctx_levels(ctx, rho_level, p_c, beta, alpha_mix, mix)`: explicit integer level indices.
- `step_ctx_rho(ctx, rho, p_c, beta, alpha_mix, mix)`: explicit continuous rho (auto-snapped).
- `act(ctx, rho_action, u_raw)`: convenience; decodes `u_raw` via `lower_transform` and calls `step_ctx`.
- Helpers: `env.resolve_rho_levels(action) -> (level_int, rho_value)`, `env.snap_rho_action(action)`, module `rho_to_level`, `level_to_rho`, `snap_rho`; `RHO_LEVELS` also exported from `hdrl.task_env`.
- Scalar / size-1 action is broadcast to all K users; size must otherwise be K. Invalid index (e.g. 7, -1) or non-positive rho raises `ValueError`.
- Continuous example: rho `.54` or `.56` both snap to `.55` = level 3 and give bit-identical rewards to the integer action (`<1e-12` diff verified in smoke).
- **Integration note**: existing `upper_transform` is continuous. To drive this env with the current Gaussian upper actor, pass `upper_transform(rho_raw)` (or the raw continuous rho) directly to `step_ctx`; the env snaps each user to its nearest level. A true categorical 7-level upper policy would require a trainer/policy change in `agents.py`/PPO (not done here, per scope).

## 3. Semantic accuracy A(rho, gamma)

`hdrl/semantic_accuracy.py`:

- Priority path: `project-main/semantic/results/v2x_domain/bleu_vs_rho_snr.json`; if absent, archive fallback `E:/Graduation_project/_archive/project-main-code-before-engineering-20261222/results/sem_deepsc_big/bleu_vs_rho_snr.json`. Override via `accuracy_path` / `archive_accuracy_path` (env args or config fields).
- `table.meta` explicitly includes: `source` (`new_v2x_domain` or `old_archive_fallback`), `fallback` (bool), `path`, `requested_new_path`, `archive_path`, `new_table_exists`, `mtime`, `size_bytes`, `n_entries=35`, `value_name="BLEU-1"`, `note`. `info["accuracy_source"]` and episode `accuracy_source` carry the tag; `env.accuracy_meta` / `env.accuracy_table.as_dict()` give full meta + 7×5 values.
- Format: JSON keys `"rho=0.250_snr=0dB"`; 7 rho × SNR `{0,5,10,15,20}` dB. Values used directly as A∈[0,1] (BLEU-1).
- Interpolation: rho exact at levels (bilinear general); SNR dB linear; gamma clipped to `[0,20] dB` (below 0 dB uses the 0 dB row, above 20 dB uses 20 dB row).
- Auto-reload: cache key includes chosen path + mtime + size. Once the retrained new table appears, the next `load_accuracy_table()` / new `TaskDynamicEnv(...)` picks it automatically; for an existing env call `env.reload_accuracy()`. No code/path change needed.
- At smoke time (2026-12-24 00:56) the new file did **not** exist → `source=old_archive_fallback`, `fallback=true`, archive path used.
- gamma definition (`TaskDynamicConfig.gamma_mode`):
  - default `"private"`: `SINR_priv = diag(S_priv)/(int_p+sigma2) = 2^(r_p/B)-1`, `gamma_dB = 10 log10(max(SINR_priv,1e-12))`;
  - `"effective"`: `SINR_eff = 2^((r_p+a)/B)-1` (private + allocated common-stream rate).
  - Both are reported per step (`gamma_db`, `gamma_private_db`, `gamma_effective_db`) and A per user is `info["accuracy_vec"]`.

## 4. Task queue, deadlines, drops (integer tasks only)

- Config defaults: `T=20`, `slot_ms=5.0` (0.005 s), `task_sem_mbit=0.025` (S_sem = 25 kbit/task), `deadline_slots=4`, `deadline_buckets=4`, `queue_cap_tasks=40` per user, `queue_scale_tasks=8.0`, `arrival_mean_mbps=14.0` per user nominal, `arrival_tasks_per_slot=None`, `channel_rho=0.8`, `gamma_mode="private"`, `warmup_slots=0`.
- Why `slot_ms=5.0`: with S_sem=0.025 Mbit and the default nominal load, a 0.5 ms slot would require c_k≥50 Mbps for any whole task (`floor(c_k*slot_s/S_sem)`), which typical PSCom-RSMA rates do not reach; 5 ms gives `n_k = floor(c_k[Mbps]/5)` and a non-trivial discrete task regime. `slot_ms`, `task_sem_mbit`, `T`, `deadline_slots` are all configurable.
- Arrivals: per slot, per user `count ~ Poisson(lambda)`, `lambda = arrival_tasks_per_slot` if given else `arrival_mean_mbps*slot_s/task_sem_mbit` (`= tasks/slot/user`). With defaults λ=2.8 tasks/slot/user, expected `K*λ=22.4` tasks/slot; expected episode arrivals 448.
- Queue: `ctx["queues"][k]` is a `deque` of `[arrival_slot, count]` (new bucket per slot if count>0). `queue_total` in tasks. FIFO whole-task service.
- Deadline: tasks arriving at `t0` can be served at slots `t0..t0+D-1`; at the start of slot `t0+D` any remaining are popped **whole** and counted as `deadline_dropped_tasks/tasks_vec` (no partial-task counting).
- Per-slot service capacity: `n_k = floor(c_k * slot_s / S_sem)` tasks (integer), capped only by queue length; leftover capacity is discarded; tasks served FIFO across buckets. `info["service_cap_tasks"]` reports `n_k`, `served_tasks_vec` reports actual completed counts. If serving disabled (power/a infeasible), `n_k=0`.
- Queue capacity: per-user `queue_cap_tasks`; overflow drops **newly arriving** tasks from the tail bucket, counted as `overflow_dropped_tasks/tasks_vec` (and included in total `dropped_tasks`). Queue never exceeds cap after arrivals (smoke checks).
- `arrived_tasks = completed + dropped(deadline+overflow) + pending_at_end` conservation verified every episode (`conservation_gap==0`); no partial tasks.
- Slot order: (`t=0` starts empty → `_arrivals` slot 0) → expire at start of slot t → serve → account → advance t → AR(1) channel evolve → next slot arrivals → state.

## 5. Reward

Per step, with `N_arr = reward_norm_tasks` (default `K * lambda` = expected nominal arrivals per slot = 22.4; can set `arrival_norm_tasks`):

```
r =  served_weighted / N_arr
   - drop_penalty   * dropped_tasks / N_arr          # deadline + overflow drops this slot
   - backlog_penalty * queue_total_tasks / N_arr     # after service this slot
   - comp_penalty   * P_comp / P_max                 # default 0
   - infeasible_penalty * 1[not serve_enabled]       # default 0 (no hard feasibility penalty)
   - terminal_backlog_penalty * queue_end / N_arr    # only at done, default 0
```

where `served_weighted = Σ_k served_tasks_k * A(rho_k, gamma_k)` (per-slot; A from table). Defaults: `drop_penalty=2.0`, `backlog_penalty=0.02`, `terminal_backlog_penalty=0.0`, `comp_penalty=0.0`, `infeasible_penalty=0.0`. All terms arrival-normalized; `sum of step rewards == episode reward` and recomputation from `info` rows verified in smoke (rho level 0, seed 0: reward 7.11668, norm 22.4).

`info` per step contains: `arrived_tasks/_vec`, `served_tasks/_vec`, `dropped_tasks/_vec`, `deadline_dropped_tasks/_vec`, `overflow_dropped_tasks/_vec`, `served_weighted`, `accuracy_vec`, `accuracy_mean`, `gamma_db`, `gamma_private_db`, `gamma_effective_db`, `rho`, `rho_level`, `c_bps/c_mbps`, `r_p_bps`, `a_bps`, `service_cap_tasks`, `feasible`, `power_ok`, `a_feasible`, `c_min_ok`, `serve_enabled`, `P_comp_w`, `tx_power_w`, `queue_total_tasks`, `queue_vec_tasks`, `queue_head_age`, cumulative `arrived_tasks_cum`, `completed_tasks_cum`, `dropped_tasks_cum`, `weighted_completed_cum`, per-user cumulative arrays, `reward`, `in_warmup`, `done`, plus `accuracy_source` and `beam_residual_scale`.

## 6. Evaluation helpers / metrics

- `collect_episode(env, ctx, policy_fn)` → `finalize_episode` summary dict; `evaluate_fixed_action(env, rho_action, u_raw=None, indices=..., keep_rows=False)` → `(results, summary)`; `summarize_episodes(results)`.
- Per-episode fields: `arrived_tasks`, `completed_tasks`, `dropped_tasks`, `deadline_dropped_tasks`, `overflow_dropped_tasks`, `pending_tasks_end`, `conservation_gap`; `completion_rate`/`delivered_ratio` = completed/arrived; `drop_ratio` = dropped/arrived (whole tasks); `worst_user_drop_ratio` = max_k dropped_k/arrived_k; `accuracy_weighted_completion_rate` = `weighted_completed/arrived_tasks`; `mean_accuracy_completed` = weighted/completed; per-user arrays `user_arrived_tasks`, `user_completed_tasks`, `user_dropped_tasks`, `user_weighted_completed`, `user_drop_ratio`, `user_completion_rate`, `user_weighted_completion_rate`; `mean_queue_tasks`, `max_queue_tasks`, `feasible_steps`, `infeasible_steps`, `power_infeasible_steps`, `mean_P_comp_w`, `steps`, `steps_measured`, `reward`, `reward_measured`, `accuracy_source`, `accuracy_meta`, `gamma_mode`, `beam_residual_scale`.
- Aggregate summary (`summarize_episodes`): `pooled_drop_ratio`, `pooled_completion_rate`, `pooled_accuracy_weighted_completion_rate`, `total_arrived/completed/dropped_tasks`, `total_weighted_completed`, `mean_reward_per_episode`, `mean/max_drop_ratio`, `mean/max_worst_user_drop_ratio`, `frac_episodes_drop_le_1pct`, `frac_episodes_worst_user_drop_le_1pct`, `frac_episodes_drop_zero`, etc.
- Steady state: `warmup_slots>0` runs the first W slots as warm-up (dynamics/reward unchanged) and resets cumulative evaluation counters after slot W-1; the remaining `T-W` slots are the measured window. Tasks still queued at the boundary are carried into the measured window as opening inventory counted in `arrived` (so conservation still holds). `steps_measured=T-W`, rows flagged `in_warmup` and excluded from `reward_measured`/queue stats. Initial queue is empty before slot-0 arrivals.
- Seeds: training defaults `env_seed_base=20000`, `h_seed_base=2100000`, `arrival_seed_base=3000000`; evaluation `TaskDynamicEnv.for_evaluation(...)` uses `7000 / 2700000 / 3700000`; episode i uses `base+i`. `make_episode(i)` explicit; `new_episode()` auto-increments.

## 7. Smoke results (fixed lower action, default config)

Fixed lower action: `u_raw = zeros(25)` → `p_c=0.20, beta=uniform(1/8), alpha_mix=uniform(1/8), mix=0.5`; same rho level for all users; `arrival_mean_mbps=14.0` (λ=2.8 tasks/slot/user, expected 448 tasks/episode), T=20, D=4, S_sem=.025 Mbit, slot 5 ms, gamma_mode=private, evaluation seeds (7000, 2700000, 3700000), episodes i=0,1. **Accuracy source: old archive fallback (`fallback=true`)**.

| rho level | rho | arrived | completed | dropped | drop_ratio | mean worst-user drop | weighted completed | accuracy-weighted completion rate | mean A of completed | mean reward/ep |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.25 | 856 | 825 | 10 | 0.0117 | 0.0842 | 355.82 | 0.4157 | 0.4313 | 7.214 |
| 1 | 0.30 | 856 | 766 | 47 | 0.0549 | 0.1882 | 366.91 | **0.4286** | 0.4790 | 5.585 |
| 2 | 0.40 | 856 | 593 | 167 | 0.1951 | 0.3647 | 329.00 | 0.3843 | 0.5548 | -1.013 |
| 3 | 0.55 | 856 | 400 | 331 | 0.3867 | 0.5335 | 238.21 | 0.2783 | 0.5955 | -10.599 |
| 4 | 0.70 | 856 | 288 | 431 | 0.5035 | 0.6293 | 183.68 | 0.2146 | 0.6378 | -16.377 |
| 5 | 0.85 | 856 | 207 | 505 | 0.5900 | 0.7148 | 134.61 | 0.1573 | 0.6503 | -20.836 |
| 6 | 1.00 | 856 | 142 | 565 | 0.6600 | 0.7667 | 95.63 | 0.1117 | 0.6735 | -24.429 |

- All 156 checks pass; elapsed 0.34 s. Checks include dims, c_min copy, no residual, table source tags/priority/missing-file error, interpolation & clipping, action index/snap/invalid, rho changes served tasks & A, conservation & metric identities, reward recompute, deadline expiry at t0+D (injected 3 tasks → dropped at slot 4), overflow (arrival 200 Mbps, cap 10: arrived 6374, overflow dropped 5783, completed 531, pending 48, gap 0), warmup, effective gamma.
- Example single episodes: level 0 ep0: arrived 419, completed 399, dropped 3 (all deadline), pending 17, drop_ratio 0.00716, worst-user drop 0.0556, weighted 171.87, accuracy-weighted completion 0.4102, mean A 0.4308. Level 3 ep0: completed 200, dropped 155, worst-user drop 0.5185, wcr 0.2843, mean A 0.5957.
- rho effect is explicit: level 0 vs level 3 vs level 6 → completed 825/400/142, mean A 0.431/0.596/0.673. As rho rises, c_k falls and P_comp rises; A rises modestly. With this table and fixed beam action, accuracy-weighted completion rate peaks at rho=0.30 (level 1) while the default reward (drop_penalty=2.0, backlog penalty) favors rho=0.25 (level 0); tuning drop/backlog penalties changes that trade-off — not a bug, a design knob for the DRL phase.
- Continuous/index equivalence: level 3, rho .56, rho .54 all give mean reward -10.5988576156 identically.
- Warmup demo (warmup=5, level 0, 2 eps): measured 15/20 slots, completed 617, dropped 10, drop_ratio 0.0154, wcr 0.4110, conservation gap 0; level 3: completed 301, dropped 331, drop_ratio 0.4373, wcr 0.2370.
- `effective` gamma demo: level 0 wcr 0.4157, mean A 0.4313 (same as private here); level 3 wcr 0.2783, mean A 0.59557 vs private 0.59553 (+0.00004). Typical private SINR is <0 dB → clipped to the table's 0 dB row; a few strong users are just above 0 dB. `private` is the default; `effective` is available via `TaskDynamicConfig(gamma_mode="effective")`.

## 8. Caveats / limits

- Accuracy SNR is clipped to `[0,20] dB`; with current channels most users sit at the 0 dB floor, so A mainly varies with rho. If the retrained v2x_domain table extends below 0 dB or the beamforming raises SINRs, A(rho,gamma) becomes more gamma-sensitive automatically.
- `rho` is snapped at the env boundary; the existing Gaussian upper actor is not replaced by a categorical policy (out of scope).
- Residual beam actions intentionally disabled (`beam_residual_scale=0`); `p_base.c_min=5e6` kept only for reference, `self.p.c_min=0`.
- Queue capacity is per-user task count; no global cross-user cap. Arrivals are independent per-user Poisson per slot.
- New accuracy table was not yet present during smoke; rerun `..\envs\rsma_sem\python.exe scripts\smoke_task_env.py` after it lands to refresh `results/task_env_smoke.json` (meta/source will switch automatically to `new_v2x_domain`, `fallback=false`).

## 9. Reproduce

```powershell
cd E:\Graduation_project\project-main\drl
..\envs\rsma_sem\python.exe scripts\smoke_task_env.py
```
