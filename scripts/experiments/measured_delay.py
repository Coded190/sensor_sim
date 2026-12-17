"""Single-worker ACT timing and virtual 20 Hz replay of measured service times."""

import json
import sys
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np
from scripts.experiments.delay_outage import CHUNK, CONFIG, STEPS


def command(plans, tick):
    ready = [p for p in plans if p[1] <= tick * 0.05]
    if not ready:
        return np.zeros(5), None, None
    source, finish, chunk = ready[-1]
    index = tick - int(np.ceil(finish / 0.05 - 1e-9))
    return (chunk[index] if 0 <= index < len(chunk) else np.zeros(5)), tick - source, index


def run(root, out):
    import torch

    from sensor_sim.config import load_config
    from sensor_sim.envs.closed_loop import clip_policy_action
    from sensor_sim.envs.factory import make_env, make_sensor_session, make_task
    from sensor_sim.eval.evaluate import sync_observation
    from sensor_sim.policies.factory import load_policy
    from sensor_sim.scenes.provenance import require_provenance, scene_provenance
    from sensor_sim.training.jobs import weights_hash

    cfg = load_config(CONFIG, ["sensors.challenge=raised-plastic-left", "policy.condition=stokes"])
    folder = root / "raised-plastic-left/checkpoints/kitchen1/physical/stokes/act/seed0/final"
    m = json.loads((folder / "metrics.json").read_text())
    require_provenance(scene_provenance(cfg, "kitchen1"), m["provenance"], folder, required=True)
    weights = weights_hash(folder)
    assert weights == m["weights_sha256"]
    task = make_task(cfg)
    with closing(make_env(cfg, "kitchen1")) as env, closing(make_sensor_session(cfg, "kitchen1")) as session:
        policy = load_policy(folder, device="cuda")
        for seed in range(22500, 22504):
            costs = []
            for mode in ["sync", "measured"]:
                env.reset(seed)
                session.begin_episode(seed)
                policy.reset(seed)
                plans = []
                times = []
                steps = []
                end = 0.0
                for tick in range(STEPS):
                    if tick % CHUNK == 0:
                        packet = env.packet()
                        torch.cuda.synchronize()
                        t0 = perf_counter()
                        obs = sync_observation(session, packet, "physical", ("rgb", "polarization"))
                        t1 = perf_counter()
                        batch = policy.observation_batch(obs.packet, obs.pair["physical"], allow_dark=False)
                        torch.cuda.synchronize()
                        t2 = perf_counter()
                        chunk = policy.predict_action_chunk(batch)[0].detach().cpu().numpy()
                        t3 = perf_counter()
                        assert len(chunk) == CHUNK and np.isfinite(chunk).all()
                        if mode == "sync":
                            # Exclude the initial cold graph build from the steady-state schedule.
                            costs.append(t3 - t0)
                            queued = 0.0
                            end = tick * 0.05
                        else:
                            queued = max(0, end - tick * 0.05)
                            end = tick * 0.05 + queued + costs[tick // CHUNK]
                        times.append(
                            dict(
                                tick=tick,
                                sensor=t1 - t0,
                                prepare=t2 - t1,
                                model=t3 - t2,
                                total=t3 - t0,
                                queue=queued,
                                finish=end,
                            )
                        )
                        plans.append((tick, end, chunk))
                    t4 = perf_counter()
                    action, age, index = command(plans, tick)
                    clipped = clip_policy_action(action)
                    t5 = perf_counter()
                    env.step(clipped)
                    steps.append(
                        dict(tick=tick, age_ticks=age, index=index, dispatch=t5 - t4, step_s=perf_counter() - t5)
                    )
                if mode == "sync" and seed == 22500:
                    costs[0] = float(np.median(costs[1:]))
                pose = env.predicate_pose()
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            mode=mode,
                            success=int(task.success(pose)),
                            coverage=float(task.metrics(pose)["coverage"]),
                            hash=weights,
                            times=times,
                            steps=steps,
                        )
                    ),
                    file=out,
                    flush=True,
                )


if __name__ == "__main__":
    with Path(sys.argv[2]).open("x") as out:
        run(Path(sys.argv[1]), out)
