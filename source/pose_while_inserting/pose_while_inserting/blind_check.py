"""Bounded reward diagnostic; scripted physical actions never enter a PPO rollout."""
import csv
import json

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from isaaclab.utils.math import combine_frame_transforms, quat_box_minus, subtract_frame_transforms

from .blind_00015 import FIELDS
from .ppo_env import CACHE
from .reward_00015 import EXPERIMENT
from .sequence_capture import ACTION_M, ACTION_RAD


def _cached(env):
    src = CACHE / EXPERIMENT
    results = []
    with (src / "evaluation.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        with np.load(src / f"eval_{row['seed']}.npz") as data:
            transforms = data["label_T_F_TCP"]
            pose = data["label_pose"]
            local = np.tile(np.eye(4), (len(pose), 1, 1))
            local[:, :3, :3] = Rotation.from_quat(pose[:, [4, 5, 6, 3]]).as_matrix()
            local[:, :3, 3] = pose[:, :3]
            captured = [env.reward.classify(T)["captured"] for T in transforms @ local]
            capture = int(np.any(np.diff(np.asarray(captured, dtype=int)) > 0))
            success = int(bool(row["first_precise_s"]))
            dense = float(data["dense_reward"].sum())
            results.append(dict(seed=int(row["seed"]), steps=len(pose)-1, raw=float(data["sdf_reward"].sum()),
                                dense=dense, capture=capture, success=success, total=dense+capture+success,
                                fraction=(capture+success)/(dense+capture+success)))
    return results


@torch.no_grad()
def check(env):
    r = env.reward
    # Boundary probes measured in F, translated along the rim or tilted into partial entry.
    probes = {}
    for label, x, y, z, tilt in (("air", 0, 0, .0015, 0), ("rim", .0051, 0, 0, 0),
                                  ("slide", .0051, .0003, 0, 0), ("tilted_entry", 0, 0, 0, 5),
                                  ("shallow", 0, 0, -.0003, 0), ("capture", 0, 0, -.0009, 0),
                                  ("blocked", .008, 0, -.001, 0), ("outside", .02, 0, -.001, 0)):
        T = np.eye(4)
        T[:3, 3] = [x, y, r.top + z]
        T[:3, :3] = Rotation.from_euler("y", tilt, degrees=True).as_matrix()
        state = probes[label] = r.classify(T)
        assert state["captured"] == (label == "capture") and sum(state[k] for k in FIELDS[:3]) == 64, state
    assert probes["rim"]["edge_contact"] and probes["slide"]["edge_contact"]
    assert 0 < probes["tilted_entry"]["edge_inside"] < 64 and probes["shallow"]["edge_inside"] == 64
    assert probes["outside"]["edge_free"] == 64
    cached = _cached(env)
    obs = env.reset(51010)
    assert not set(FIELDS).intersection(obs) and not r.was_captured and r.capture_step == r.success_step == -1
    boundary = dict(r.edge_state, **env.boundary)
    rows = []
    def move(action, phase):
        _, reward, term, trunc, info = env.step(action, image=False)
        assert np.isfinite([reward, info["sdf_reward"], info["sapu_weight"], info["dense_reward"]]).all()
        assert reward == info["dense_reward"] + info["first_capture_reward"] + info["success_reward"]
        assert info["engagement_reward"] == 0.
        if term or trunc:
            raise RuntimeError(f"Physical check ended at {phase} step {env.count}: {info}")
        rows.append(dict(phase=phase, step=env.count, physics=env.ctx.current_time_step_index, **info))
        if info["first_capture_reward"] or info["success_reward"]:
            print("MILESTONE", rows[-1], flush=True)

    # Tangential motion while initially loaded, then withdraw axially before recentering.
    for i in range(3):
        move(np.array([0., .04, 0., 0., 0., 0.]), "rim_slide")
    assert not any(x["first_capture_reward"] for x in rows)
    for i in range(13):
        move(np.array([0., 0., .24, 0., 0., 0.]), "withdraw")
    p, q = env.initial_grasp
    zero = torch.zeros_like(p)
    identity = torch.zeros_like(q)
    identity[:, 0] = 1
    inv = subtract_frame_transforms(p, q, zero, identity)
    for i in range(205):
        height = .028 - min(.028, max(i - 28, 0) * .00019)
        target, ori = combine_frame_transforms(zero.new_tensor([[0., 0., height]]), identity, *inv)
        dp, dr = (target - env.desired[0]) / ACTION_M, quat_box_minus(ori, env.desired[1]) / ACTION_RAD
        # Physical approach from above with bounded lateral correction, then a static hold.
        action = torch.cat((dp / (dp.norm() / .42).clamp_min(1.), dr / dr.norm().clamp_min(1.)), 1)
        move(action[0].cpu().numpy(), "align" if i < 28 else "insert_hold")
        if r.success_step >= 0 and env.count >= r.success_step + 6:
            break
    assert sum(x["first_capture_reward"] for x in rows) == sum(x["success_reward"] for x in rows) == 1
    assert r.capture_step < r.success_step <= env.count-6 and rows[-1]["captured"]
    assert any(abs(x["axial_mm"]) < .20 and x["lateral_mm"] < .15 and x["angle_deg"] < .25
               for x in rows[r.success_step:]) and all(x["success_reward"] == 0 for x in rows[r.success_step:])
    sums = {k: sum(x[k] for x in rows) for k in ("sdf_reward", "dense_reward", "first_capture_reward",
                                                  "success_reward", "total_reward")}
    sums["milestone_fraction"] = (sums["first_capture_reward"]+sums["success_reward"])/sums["total_reward"]
    env.reset(43102)
    assert not r.was_captured and r.capture_step == r.success_step == -1 and r.prev_sapu_dense_reward == 0
    dest = CACHE / r.experiment
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "reward-check.json").write_text(json.dumps(dict(probes=probes, cached=cached, boundary=boundary,
        rows=rows, sums=sums, reset_again=dict(r.edge_state)), indent=2, allow_nan=False) + "\n")
    print("HYBRID_REWARD_OK", sums, flush=True)
