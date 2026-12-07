"""Substep trace for the frozen bridge execution diagnostic. No PPO transitions."""

import json
import numpy as np
from scipy.spatial.transform import Rotation

from .plug_action import plug_to_tcp
from .ppo_env import RimResetFailure, vec
from .ws_observation import UnloadedReferenceError


def rotation(p):
    return Rotation.from_quat(p[[4, 5, 6, 3]])


def pose_row(env):
    return {
        name: vec(value).tolist()
        for name, value in (("tcp", env.measured()), ("hand", env.relative()), ("desired", env.desired))
    }


def error_axes(row):
    t, h = np.array(row["tcp"]), np.array(row["hand"])
    rt = rotation(t)
    p = t[:3] + rt.apply(h[:3])
    return p, (rt * rotation(h)).as_rotvec(degrees=True)


class Recorder:
    def __init__(self):
        self.rows = []

    def record(self, env, action, substep, loads, net, rel, errors, reason):
        self.rows.append(
            dict(
                **pose_row(env),
                action=env.count + 1,
                substep=substep + 1,
                tick=env.ctx.current_time_step_index,
                net_N=net,
                normal_N=loads[0],
                hand_socket_N=max(loads[1:]),
                finger_N=list(env.contacts()[0]),
                reason=reason,
            )
        )
        return reason


def run_pulses(env, seeds, folder, checkpoint):
    if (
        tuple(seeds) != (36084, 36090)
        or env.action_profile != "plug-centric"
        or env.reward_profile != "joint-alignment"
        or not env.reference_policy
        or not env.success_terminal
    ):
        raise ValueError("Expected the two specified seeds and the bounded-reference alignment evaluation")
    plans = (
        ("zero", 0, 0, 0),
        ("xy5", 5, 0, 0),
        ("xy20", 20, 0, 0),
        ("xy50", 50, 0, 0),
        ("r005", 0, 0.005, 0),
        ("r020", 0, 0.02, 0),
        ("r050", 0, 0.05, 0),
        ("mixed", 20, 0.02, -20),
    )
    with (folder / "pulses.jsonl").open("x") as out:
        for seed in seeds:
            for name, um, deg, z_um in plans:
                record = dict(seed=seed, condition=name, checkpoint=str(checkpoint), actions=[])
                trace = Recorder()
                try:
                    env.reset(seed)
                except (RimResetFailure, UnloadedReferenceError) as exc:
                    record.update(reason="reset_failed", error=str(exc))
                else:
                    record.update(initial=pose_row(env), group=env.reset_source, reason="budget")
                    env.execution_probe = trace
                    try:
                        for j in range(6):
                            start = pose_row(env)
                            p, r = error_axes(start)
                            raw = np.zeros(6)
                            if j == 1:
                                raw[:2] = -p[:2] / np.linalg.norm(p[:2]) * um / 800
                                raw[2] = z_um / 800
                                raw[3:] = -r / np.linalg.norm(r) * deg / 0.5
                            base = vec(env.target_base())
                            lever = rotation(base).apply(np.asarray(start["hand"][:3]))
                            command, alpha = plug_to_tcp(raw, lever)
                            record["actions"].append(
                                dict(
                                    before=start,
                                    base=base.tolist(),
                                    raw=raw.tolist(),
                                    executed=command.tolist(),
                                    alpha=alpha,
                                )
                            )
                            _, _, done, cut, info = env.step(command, image=False)
                            if done or cut:
                                record["reason"] = info["reason"]
                                break
                    finally:
                        env.execution_probe = None
                    record["ticks"] = trace.rows
                out.write(json.dumps(record, allow_nan=False) + "\n")
                out.flush()
                print("PLUG_PULSE", seed, name, len(record["actions"]), record["reason"], flush=True)
