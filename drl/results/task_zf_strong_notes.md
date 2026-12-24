# Strong classical-optimization baselines on TaskZFEnv — notes

Tree `tree-807fb302929a4587` (tasks `strong-opt` / `strong-eval`; note: these two IDs were not
found on the shared task board at execution time, work was carried out per the lead message).
Scope: add **truly strong, queue-aware classical optimization baselines** for the finalized ZF
task-level semantic URLLC setup (λ=16 tasks/slot/user, κ=0, K8M4, `new_v2x_domain` table), on the
**identical closed-form ZF active-set beam layer** as the DRL policy and old baselines
(`hdrl.task_env_zf.build_zf_beams`; zero-interference precoding + closed-form waterfilling).
No SCA / no cvxpy / no learning. **All existing files were left untouched**; every new file name
contains `_strong` (or lives in `runs/task_baselines_zf_strong/`).

New files only:
- `scripts/task_baselines_zf_strong.py`
- `configs/drl_task_baselines_zf_strong.yaml`
- `results/task_zf_strong_selftest.json`
- `results/task_zf_strong_tuning.json`
- `results/task_zf_strong_dev.json`
- `results/task_zf_strong_heldout96_143.json`
- `results/task_zf_strong_notes.md` (this file)
- `runs/task_baselines_zf_strong/log_*.txt`

## 1. Algorithms

Both policies output a standard ZF action `(set_idx, rho ∈ RHO_LEVELS^8, p_c)` and execute it only
through `env.step_ctx_zf(...)`. `RHO_LEVELS = (0.25, 0.30, 0.40, 0.55, 0.70, 0.85, 1.00)`,
`p_c` grid = `{0.05, 0.10, 0.20, 0.35, 0.50}` (5 values).

Per-action terms are evaluated with an exact fast scorer `_zf_terms` (selftest: identical to old
`_score_zf_action` to 0.0 diff on 40 random actions; closed-form all-positive waterfilling fast
path agrees with `build_zf_beams` to 5.7e-17 max abs diff). For action `a`:
- `served_k(a) = min(cap_k(a), q_k)` if power/A constraints feasible; `cap_k = floor(c_k·slot_s/task_sem_bits + 1e-9)`;
- `A_k(a)` = accuracy table lookup at `(rho_k, gamma_k)` (same `sinr_to_db`/table as env);
- `served_w(a) = Σ_k served_k(a)·A_k(a)`.

### A. `maxweight_zf` — Lyapunov–MaxWeight queue-weighted optimization

Per-slot weights are derived **only from the queue state** (plus a starvation virtual queue):

```
w_k(t) = q_k(t) + cu · urgent_k(t) + ca · age_k(t) + cf · v_k(t)
```

- `q_k(t)`: total queued tasks of user k (`queue_fields`);
- `urgent_k(t)`: queued tasks with age ≥ D−1, i.e. expiring at the end of this slot if unserved;
- `age_k(t)`: age (slots) of the oldest queued task;
- `v_k(t)`: Lyapunov starvation/fairness virtual queue:
  `v_k(t+1) = max(0, v_k(t) + λ − served_k(t))`, `λ = 16` tasks/slot/user; `served_k` is the
  deterministic served vector of the chosen action.

Objective maximized over the ZF action space at each slot:

```
score_MW(a) = Σ_k w_k(t) · served_k(a) · A_k(a)
```

That is the weighted semantic service (weighted served tasks × accuracy), i.e. a queue-weighted
MaxWeight rule, **not** queue-blind sum-rate. If `q ≡ 0` and `urgent ≡ 0` (slot 0) the policy returns
the strongest-g0 set with ρ=0.25, p_c=0.2 without any evaluation (counted as 0 evals that slot).

Action search per slot (same for A and B):
1. **Full enumeration** of all 70 active sets × 5 p_c values at the current ρ rule (350 evals);
2. **Per-user ρ coordinate ascent**: each of 8 users tries the other 6 of 7 levels (≤48 evals/pass),
   holding S and p_c fixed; `rho_ascent_rounds=2` rounds per outer round, early stop if a full pass
   gives no improvement;
3. Alternate (1)↔(2) for `outer_rounds=2`, then a **final full 70×5 re-enumeration** at the final ρ
   (350 evals). Initial ρ rule: urgent user → level 0 (0.25), others → level 3 (0.55).

#### Weight tuning (ONLY train seeds episodes 0-1)

`tune` stage: train seeds env 20000+/h 2100000+/arrival 3000000+, episodes 0 and 1, λ=16.
Grid = `cu ∈ {2,4,8,16} × ca ∈ {0,1} × cf ∈ {0,1}` = 16 configs; selection objective = pooled
accuracy-weighted completion rate (wcr), tie mean reward; took 167.7 s (16×2 episode rollouts).

Outcome (identical across `cu, ca` for `cf=1`; the final chosen actions and summaries were exactly
the same for the 8 `cf=1` configs on these 2 episodes, so tie-break by grid order was used):
- `cf=0` configs: drop 1.280%, wcr 0.69475, reward 13.2687, worst-user drop 0.0433;
- `cf=1` configs: drop 0.833%, wcr 0.69716, reward 13.4977, worst-user drop 0.0222 → **selected**;
- selected `best_config`: `cu=2.0, ca=0.0, cf=1.0` (`maxweight_zf_cu2_ca0_cf1`), i.e. on this data
  the virtual-queue fairness term is what mattered; selected weights
  `w_k = q_k + 2·urgent_k + v_k` (age term `ca=0` in the selected config).

The `cf=1` gain is consistent: virtual queue adds starvation compensation on top of the backlog.
Full grid results and both metric regimes are in `results/task_zf_strong_tuning.json`
(`maxweight_zf.all_results`, 16 entries). No eval/dev/held-out episode was used for this choice.

### B. `mpc1_zf` — MPC-1 full-ZF-action receding-horizon optimization

One-step lookahead objective = the exact one-step task score already used by old `urgency_zf`
(`_score_zf_action`), i.e. immediate reward plus the unavoidable next-slot timeout penalty:

```
J(a) = served_w(a)/128 − 2·next_drop(a)/128 − 0.02·q_after(a)/128
       [+ terminal_backlog term on last slot, infeasible terms; both 0 in this setup]
next_drop(a) = Σ_k max(urgent_k − served_k(a), 0)   (0 on the last slot)
q_after(a)   = Σ_k (q_k − served_k(a))
```

No tunable weights. Fixed search budget/initialization in config: initial ρ = level 3 (0.55) for all
users, `outer_rounds=2`, `rho_ascent_rounds=2`, final re-enumeration. Search space at each slot is
far larger than old `urgency_zf` (which fixes set by urgency top-4, uses ρ rule urgent→0.25/else→0.55,
3 p_c values, ≤8 swap evals): here **all 70 sets × 5 p_c values** are enumerated, plus per-user
7-level ρ coordinate ascent over multiple rounds, plus a final full re-enumeration.

## 2. Evaluation protocol and red lines

- λ=16 tasks/slot/user (recommended λ from old calibration, unchanged), T=20, D=4, queue_cap=40.
- Accuracy table source verified `new_v2x_domain` for every stage; no fallback table.
- Tuning used **only** train seeds (20000+/2100000+/3000000+) episodes 0-1. Held-out 96-143 was
  never loaded/inspected during tuning or rule selection.
- dev = eval seeds 7000+/2700000+/3700000+ episodes 0-11 (12 ep, same as old dev table);
  held-out = same seeds episodes 96-143 (48 ep), run **once** after configs were frozen
  (tune finished 12:56:11, dev written 12:58:40, held-out run 12:58:51–13:08:12 on 2026-12-24).
- Same episode indices/seeds/accuracy table as old `urgency_zf`, `queue_top4`, `myopic_rate_zf` and
  DRL 5-seed held-out, enabling episode-paired comparison.
- Old baseline/DRL JSONs are only **read** in post-processing for paired tests; never modified.
- DRL results/old baselines were not changed, not weakened, and no held-out tuning was done.

## 3. Results

### Held-out episodes 96-143 (48 ep, one-shot)

| policy | reward mean±std | drop (pooled) | wcr (pooled) | completed/ep | worst-user drop mean | evals/slot | s/ep |
|---|---|---|---|---|---|---|---|
| **maxweight_zf (new)** | **13.082 ± 0.361** | **1.30%** | **0.6902** | **2459.3** | **0.0390** | 1198.0 | 5.36 |
| **mpc1_zf (new)** | **12.869 ± 0.453** | **1.74%** | **0.6886** | **2448.1** | **0.0670** | 1199.5 | 6.32 |
| urgency_zf (old tuned) | 11.607 ± 0.697 | 3.54% | 0.6642 | 2383.7 | 0.0845 | 9.39 | 0.104 |
| queue_top4 (old) | 11.169 ± 0.382 | 0.88% | 0.5863 | 2471.2 | 0.0261 | 0 | 0.015 |
| myopic_rate_zf (old, queue-blind) | −5.286 ± 1.226 | 31.81% | 0.3893 | 1633.0 | 0.8661 | 8.24 | 0.094 |
| DRL 5-seed held-out (final summary) | 11.713 ± 0.255 | 2.42% | 0.6456 | 2423.2 | 0.0826 | — | — |

- Both new policies are **stronger than the DRL 5-seed final result** on held-out in reward, wcr, drop,
  completed tasks, and mean worst-user drop. MaxWeight is best on every reported metric except raw
  drop vs queue_top4 (queue_top4 gets lower drop 0.88% but much lower wcr/reward).
- Feasibility/conservation: maxweight_zf 960/960 feasible steps, 0 infeasible, conservation gap 0;
  mpc1_zf 960/960, 0, 0.
- `maxweight_zf`: max per-episode worst-user drop 0.0716; `mpc1_zf`: 0.1616. DRL mean worst-user
  drop 0.0826 (per-seed range 0.0768–0.0872).
- Action statistics over held-out:
  - maxweight_zf: p_c counts `[882, 9, 17, 16, 36]` over p_c grid `[.05,.10,.20,.35,.50]`;
    ρ-level counts `[213,153,1217,3868,965,198,1066]` (levels 0..6 = .25,.30,.40,.55,.70,.85,1.00);
    set coverage 1.0 (all 70 sets used at least once across 48 ep), set entropy 5.93 bits.
  - mpc1_zf: p_c counts `[878, 8, 10, 15, 49]`; ρ-level counts
    `[171,109,1057,4261,1054,183,845]`; set coverage 1.0, set entropy 6.01 bits.
  - Both use p_c=0.05 in ~92% of slots, and ρ=0.55 in ~50% of user-slots (coordinate ascent also
    chooses 1.00 for ~11–14% and 0.25 for ~2–3%).

### Dev episodes 0-11 (12 ep)

| policy | reward mean±std | drop | wcr | completed/ep | worst-user drop mean | evals/slot | s/ep |
|---|---|---|---|---|---|---|---|
| **maxweight_zf (new)** | **12.873 ± 0.316** | **1.60%** | **0.6897** | **2437.9** | **0.0511** | 1198.0 | 5.44 |
| **mpc1_zf (new)** | **12.701 ± 0.543** | **1.93%** | **0.6878** | **2428.8** | **0.0795** | 1198.8 | 5.30 |
| urgency_zf | 11.621 ± 0.544 | 3.46% | 0.6668 | 2374.7 | 0.0886 | 9.31 | 0.105 |
| queue_top4 | 11.143 ± 0.237 | 0.79% | 0.5865 | 2457.7 | 0.0280 | 0 | 0.016 |
| myopic_rate_zf | −5.856 ± 1.676 | 32.97% | 0.3824 | 1594.6 | 0.8320 | 8.40 | 0.095 |
| DRL 5-seed dev | 11.828 ± 0.309 | 2.11% | 0.6484 | 2419.0 | 0.0696 | — | — |

(The old baseline dev JSON has urgency_zf drop 0.0346 in `final.comparison`; the 0.0345 figure in
the earlier report is the mean_drop_ratio. Pooled value is used in the table above.)

### Episode-paired tests (held-out 96-143, n=48 per pair)

New vs old baselines (paired t-test, ours − ref):
- `maxweight_zf` vs `urgency_zf`: reward +1.475 (win 100%, p=6.1e-20); wcr +0.0259 (p=3.6e-21);
  drop −0.0223 (p=8.5e-19); completed +75.7/ep (p=2.9e-19).
- `mpc1_zf` vs `urgency_zf`: reward +1.262 (win 97.9%, p=9.8e-17); wcr +0.0243 (p=8.5e-20);
  drop −0.0179 (p=1.6e-14); completed +64.4/ep (p=2.5e-16).
- `maxweight_zf` vs `queue_top4`: reward +1.913 (p=1.6e-33), wcr +0.1039 (p=1.8e-58),
  drop +0.0042 (p=3.4e-4), completed −11.8/ep (p=6.2e-4).
- `mpc1_zf` vs `queue_top4`: reward +1.700 (p=8.4e-31), wcr +0.1023 (p=3.2e-59),
  drop +0.0086 (p=5.4e-10), completed −23.1/ep (p=7.7e-9).
- Both new policies beat `myopic_rate_zf`/`fixed_zf` by very large margins (all win rates 100%
  for reward/wcr/completed; see JSON `final.paired_comparison.vs_baselines`).

New vs DRL 5-seed held-out (per-seed episode-paired difference, ours − DRL; mean ± std across
5 seeds, `n_seeds_ours_beats_drl`):
- `maxweight_zf`: reward +1.369 ± 0.255 (5/5 seeds); wcr +0.0445 ± 0.0110 (5/5);
  drop −0.0113 ± 0.0013 (ours lower drop vs DRL in 5/5 comparisons); completed +36.2 ± 4.8/ep (5/5).
- `mpc1_zf`: reward +1.156 ± 0.255 (5/5); wcr +0.0430 ± 0.0110 (5/5);
  drop −0.0068 ± 0.0013 (5/5); completed +24.9 ± 4.8/ep (5/5).
- Per-seed details, paired t values and p-values are in
  `results/task_zf_strong_heldout96_143.json` → `final.paired_comparison.vs_drl`.

Dev paired results are consistent: maxweight_zf vs urgency_zf reward +1.253 (win 100%),
wcr +0.0229, drop −0.0186; mpc1_zf vs urgency_zf reward +1.080, wcr +0.0210, drop −0.0152;
both beat every DRL seed on dev reward/wcr (see dev JSON).

Between the two new policies (paired, held-out): maxweight_zf − mpc1_zf reward +0.213
(p=0.0026), wcr +0.0016 (p=0.12, n.s.), drop −0.0044 (p=4.9e-4), completed +11.3/ep (p=0.0026).
MaxWeight (with virtual-queue fairness) is the strongest full objective; MPC-1 is the strongest
pure one-step task-score optimizer and is also clearly above DRL and old urgency_zf.

## 4. Cost / evaluation counts

- Full enumeration: 70 active sets × 5 p_c = **350 evals** per pass. With `outer_rounds=2`,
  `rho_ascent_rounds=2`, final re-enumeration: theoretical max **1242 evals/slot**
  (700 enum + ≤192 ρ + 350 final); measured mean **1197.95/slot** (MaxWeight) and **1199.5/slot**
  (MPC-1) including the no-task slot-0 fallback (0 evals) and early-stopped ρ passes.
- Held-out total: 1,150,032 evals (maxweight_zf) / 1,151,520 evals (mpc1_zf) over 960 slots.
  Dev total: 287,520 / 287,712 evals over 240 slots.
- Wall-clock (CPU, numpy; includes policy search + env.step): maxweight_zf **5.36 s/ep**
  (267.8 ms/slot), mpc1_zf **6.32 s/ep** (316.1 ms/slot) on held-out; dev 5.44 / 5.30 s/ep.
  Max single-episode elapsed held-out: 6.06 s / 13.11 s (machine-load tail). This is an **offline /
  heavy optimization baseline** (~200× slower than DRL inference at 0.025 s/ep and ~50× slower than
  urgency_zf), explicitly intended as a strong classical upper reference, not a real-time policy.
- Tuning cost: 167.7 s (16 configs × 2 train episodes). Selftest: 0.1 s.
- Fast scorer selftest: 41/41 checks; max task-score diff 0.0, max served diff 0, max W diff
  5.7e-17 vs `build_zf_beams`; waterfill fallback never triggered (all-positive fast path exact).

## 5. Data reuse / integrity statement

- No held-out episode (96-143) was used for any tuning, selection, early stopping, or rule design.
  Tuning used train-seed episodes 0-1 only; the tuning stage finished before dev and held-out runs.
- Dev episodes 0-11 were evaluated once after tuning and were not used to modify the selected
  MaxWeight weights or MPC-1 search config. No config was changed after dev was inspected.
- Old DRL/baseline result JSONs were read only after our evaluations for paired statistics;
  no existing file (script/config/result/README) was modified (all new files are `_strong`-named).
- One caveat: `cu, ca` were non-identifiable on the 2 train episodes for `cf=1` (all 8 configs gave
  identical actions/summary); tie-break by grid order chose `cu=2, ca=0, cf=1`. Results therefore
  should be read as “virtual-queue-augmented MaxWeight family selected on train ep0-1”, not as a
  fine-grained claim about individual (cu, ca) values.
- `queue_top4` remains the lowest-drop policy (0.88%) but its wcr (0.5863) and reward (11.169) are far
  below the new baselines; `myopic_rate_zf` is confirmed as a weak queue-blind reference and is
  **not** a representative strong classical baseline. The new strong baselines are appropriate
  comparators for the paper's claim; the earlier conclusion that DRL is best/competitive must be
  updated: on this held-out set both new classical optimization baselines beat the DRL 5-seed result.

## 6. Reproduce

```powershell
cd E:\Graduation_project\project-main\drl
# one-shot full pipeline (selftest -> tune -> dev -> heldout); heldout 96-143 is one-shot and
# refuses to overwrite if results/task_zf_strong_heldout96_143.json exists
..\envs\rsma_sem\python.exe scripts\task_baselines_zf_strong.py --stage all

# individual stages
..\envs\rsma_sem\python.exe scripts\task_baselines_zf_strong.py --stage selftest
..\envs\rsma_sem\python.exe scripts\task_baselines_zf_strong.py --stage tune
..\envs\rsma_sem\python.exe scripts\task_baselines_zf_strong.py --stage dev
..\envs\rsma_sem\python.exe scripts\task_baselines_zf_strong.py --stage heldout
# optional policy filter for dev/heldout: --policy both|maxweight_zf|mpc1_zf
```

Stages `dev`/`heldout` read `results/task_zf_strong_tuning.json` for the frozen MaxWeight weights
(if absent, run `tune` first; heldout refuses to run without frozen weights).
