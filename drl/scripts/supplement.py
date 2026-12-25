"""Follow arrival cohorts through their full deadline, with ongoing traffic."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from latency import environment, policy, heuristic, torch
from hdrl.baselines import make_maxweight_zf_factory


@torch.no_grad()
def cohort(env, actor, idx, length, zero=False):
    start, stop = 20, 20 + length
    deadline = env.dyn.deadline_slots
    env.dyn.T = stop + deadline
    ctx = env.make_episode(idx)
    arrived = completed = overflow = expired = delay = 0
    weighted = 0.
    common_slots = 0
    common_power = 0.
    for t in range(env.dyn.T):
        queues = [[tuple(bucket) for bucket in q] for q in ctx["queues"]]
        action = actor(ctx)
        if zero:
            action["p_c"] = 0.
        _, info, ctx, _ = env.step_ctx_zf(ctx, **action)
        assert info["feasible"] and abs(info["power_used_w"] - env.p.P_max) < 1e-7
        if start <= t < stop:
            arrived += info["arrived_tasks"]
            overflow += info["overflow_dropped_tasks"]
            common_slots += bool(info["a_bps"].any())
            common_power += info["p_c"]
        if start <= t - deadline < stop:
            expired += info["deadline_dropped_tasks"]
        for k, queue in enumerate(queues):
            left = int(info["served_tasks_vec"][k])
            for arrival, count in queue:
                take = min(count, left)
                left -= take
                if start <= arrival < stop:
                    completed += take
                    weighted += take * info["accuracy_vec"][k]
                    delay += take * (t - arrival + 1) * env.dyn.slot_ms
            assert left == 0
    assert arrived == completed + expired + overflow
    return dict(idx=idx, arrived=arrived, completed=completed, expired=expired,
                overflow=overflow, weighted=weighted, delay=delay,
                common_slots=common_slots, mean_common_power=common_power/length)


def long_run(job):
    load, idx = job
    env = environment(load)
    factory = make_maxweight_zf_factory(dict(cu=2., ca=0., cf=1., virtual_queue_target=load))
    actors = {"MaxWeight": factory(env), "Heuristic": heuristic(env)}
    actors.update({f"PPO{s}": policy(env, 16, s) for s in range(3)})
    rows = {name: cohort(env, act, idx, 100) for name, act in actors.items()}
    assert len({r["arrived"] for r in rows.values()}) == 1
    return rows


def sweep(load):
    env = environment(load)
    actor = policy(env, 16, 0)
    data = {}
    for ms in (0., .05, .1, .2, .5):
        env.dyn.csi_delay_ms = ms
        pairs = []
        for idx in range(1500, 1532):
            pair = [cohort(env, actor, idx, 40, zero) for zero in (False, True)]
            assert pair[0]["arrived"] == pair[1]["arrived"]
            pairs.append(pair)
        data[ms] = pairs
        print(load, ms, flush=True)
    return data


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=6) as pool:
        for load in (12, 14):
            jobs = [(load, i) for i in range(1400, 1406)]
            rows = list(pool.map(long_run, jobs))
            Path(f"results/long_{load}.json").write_text(json.dumps(rows, indent=2))
            print("long", load, flush=True)
        for load, data in zip((12, 14), pool.map(sweep, (12, 14))):
            Path(f"results/csi_{load}.json").write_text(json.dumps(data, indent=2))
