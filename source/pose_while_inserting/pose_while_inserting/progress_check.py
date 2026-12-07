"""Paired physical return checks for the signed SAPU-score change."""
import json
from types import SimpleNamespace

import numpy as np
import torch
from isaaclab.utils.math import combine_frame_transforms, quat_box_minus, subtract_frame_transforms
from scipy.spatial.transform import Rotation

from .ppo_env import CACHE
from .sequence_capture import ACTION_M, ACTION_RAD

SEEDS = (21001, 21002)
GAMMA = .99


def discounted(values):
    return float(np.dot(values, GAMMA ** np.arange(len(values))))


def cached(env, source, seed):
    """Replay absolute SAPU state in order; exclude old values, advantages and returns."""
    from .parallel_train import eval_geometry
    reward = env.reward
    with np.load(source / f"eval_{seed}.npz") as f:
        if "action" not in f or not len(f["action"]):
            return dict(G=0.,steps=0,reason=str(f["reason"]),capture=0.,success=0.)
        pose = f["label_pose"][0]
        local = np.eye(4)
        local[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        local[:3, 3] = pose[:3]
        reward.reset()
        score = initial = reward.initialize_score(f["label_T_F_TCP"][0] @ local)
        values = []
        for raw, pen, cap, success in zip(f["sdf_reward"], f["penetration_m"],
                                           f["first_capture_reward"], f["success_reward"], strict=True):
            parts = reward.apply_sapu(dict(sdf_reward=float(raw), penetration_m=float(pen)))
            following = reward.dense_weight * parts["dense_reward"]
            values.append(following - score + cap + success)
            score = following
        trajectory = SimpleNamespace(transitions=[{"first_capture_step":int(f["first_capture_step"][-1])}],
                                     n=len(values)+1, d=f)
        return dict(**eval_geometry(trajectory, env), G=discounted(values), steps=len(values), initial_score=initial,
                    initial=json.loads(str(f["reset_boundary"])), final_score=score,
                    reason=str(f["reason"]), capture=float(f["first_capture_reward"].sum()),
                    success=int(np.count_nonzero(f["success_event"] if "success_event" in f else f["success_reward"])))


@torch.no_grad()
def trajectory(env, seed, branch):
    env.reset(seed)
    start = dict(env.boundary)
    rows = []
    capture = None
    branch_pose = None
    zero = torch.zeros_like(env.desired[0])
    identity = torch.zeros_like(env.desired[1])
    identity[:, 0] = 1
    for i in range(env.cfg.horizon - 1):
        if branch == "hold":
            a = np.zeros(6)
        else:
            if branch_pose is None:
                # Establish alignment in free space; then follow the existing insertion path.
                h = .028 - min(.028, max(i-28, 0)*.00019)
                inv = subtract_frame_transforms(*env.relative(), zero, identity)
                p, q = combine_frame_transforms(zero.new_tensor([[0, 0, h]]), identity, *inv)
            else:
                p, q = branch_pose
                if branch == "withdraw":
                    p = p.clone()
                    p[:, 2] += min(.005, (i-capture)*.00019)
            base_p, base_q = env.target_base()
            dp = (p-base_p)/ACTION_M
            dr = quat_box_minus(q, base_q)/ACTION_RAD
            a = torch.cat((dp/(dp.norm()/.42).clamp_min(1.), dr/dr.norm().clamp_min(1.)), 1)[0].cpu().numpy()
        _, value, term, trunc, info = env.step(a, image=False)
        keys = ("sdf_reward","sapu_branch","sapu_weight","penetration_m","dense_reward_weighted",
                "previous_score","progress_reward","first_capture_reward","success_reward",
                "total_reward","axial_mm","lateral_mm","angle_deg","lip_N","net_N")
        row = {k:info[k] for k in keys}
        row.update(step=i, physics=env.ctx.current_time_step_index)
        prev = rows[-1]["dense_reward_weighted"] if rows else start["initial_score"]
        assert prev == row["previous_score"] and value == row["total_reward"]
        assert row["progress_reward"] == row["dense_reward_weighted"] - prev
        assert row["sapu_branch"] != "hold_previous" or row["progress_reward"] == 0.
        rows.append(row)
        if capture is None and row["first_capture_reward"]:
            capture = i
            if branch in ("captured_hold", "withdraw"):
                branch_pose = tuple(v.clone() for v in env.measured())
        if term or trunc:
            break
    assert np.isfinite([r["total_reward"] for r in rows]).all()
    result = dict(initial=start, steps=len(rows), rows=rows, reason=info["reason"],
                  capture=capture, success=env.reward.success_step,
                  G=discounted([r["total_reward"] for r in rows]))
    if capture is not None:
        tail = rows[capture+1:]
        result.update(capture_state=rows[capture], G_after=discounted([r["total_reward"] for r in tail]),
                      advance_mm=rows[capture]["axial_mm"]-min(r["axial_mm"] for r in rows[capture:]))
    return result


def check(env):
    dest = CACHE / env.reward.experiment
    dest.mkdir(exist_ok=True)
    src = (CACHE / env.reward.source).parent / "validation"
    results = {}
    path = dest / ("reward-check.json" if env.execution_mode == "leaky" else "reward-check-nominal.json")
    for seed in SEEDS:
        r = results[seed] = {name:cached(env,src/f"{n:02d}",seed)
                             for name,n in (("policy_fail",7),("policy_retreat",27))}
        for name in ("insert","hold","captured_hold","withdraw"):
            r[name] = trajectory(env,seed,name)
            print("PROGRESS_PATH", seed, name, {k:v for k,v in r[name].items() if k not in ("rows","initial","capture_state")},flush=True)
            path.write_text(json.dumps(dict(passed=False,seeds=results,execution_mode=env.execution_mode,cached_mode='leaky'),allow_nan=False))
        forward = r["insert"]
        same = all(x.get("capture") is not None for x in (forward,r["captured_hold"],r["withdraw"]))
        if same:
            # Independent resets, common commanded prefix. Confirm comparable physical capture.
            for name in ("captured_hold","withdraw"):
                b = r[name]
                same = same and abs(forward["capture"]-b["capture"]) <= 2 and all(
                    abs(forward["capture_state"][k]-b["capture_state"][k]) <= tol
                    for k,tol in (("axial_mm",.2),("lateral_mm",.15),("angle_deg",.25)))
        r["whole_ok"] = forward["success"] >= 1 and forward["reason"] == "horizon" and forward["G"] > max(
            r[name]["G"] for name in ("policy_fail","policy_retreat","hold"))
        r["after_ok"] = bool(same and forward["advance_mm"]>0 and forward["G_after"] > max(
            r[name]["G_after"] for name in ("captured_hold","withdraw")))
    passed = all(r["whole_ok"] and r["after_ok"] for r in results.values())
    path.write_text(json.dumps(dict(passed=passed,seeds=results,execution_mode=env.execution_mode,cached_mode='leaky'),allow_nan=False))
    print("PROGRESS_GATE",passed,flush=True)
