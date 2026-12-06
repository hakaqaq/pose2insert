"""Fixed bridge reset and action diagnostics for 00015."""
import math

import numpy as np
from scipy.spatial.transform import Rotation

BRIDGE_GROUPS = ("success_neighborhood", "lateral", "rotation", "combined")


def bridge_group(seed):
    # Category RNG does not consume the grasp/placement random stream.
    return np.random.default_rng([seed, 36000]).choice(BRIDGE_GROUPS, p=(.2, .3, .3, .2)).item()


def bridge_target(rng, goal, group):
    easy = group == "success_neighborhood"
    h = rng.uniform(.00035, .00055 if easy else .00065)
    phi = rng.uniform(-math.pi, math.pi)
    u = rng.random()
    radius = .00019 + .00004 * u if group in ("lateral", "combined") else .00006 * math.sqrt(u)
    xy = radius * np.array([math.cos(phi), math.sin(phi)])
    axis = rng.normal(size=3)
    limits = (.30, .38) if group in ("rotation", "combined") else (0., .06)
    rv = axis / np.linalg.norm(axis) * rng.uniform(*np.deg2rad(limits))
    target = goal.copy()
    target[:3,3] += np.r_[xy, h]
    target[:3,:3] = Rotation.from_rotvec(rv).as_matrix() @ goal[:3,:3]
    return target, h, xy, rv


def projections(tcp, pose, actions):
    """Ideal Plug-origin displacement of the Actor command in F, excluding carried reference."""
    from .sequence_capture import ACTION_M, ACTION_RAD

    lever = np.einsum("nij,nj->ni", tcp[:,:3,:3], pose[:,:3])*1000
    xy = tcp[:,:2,3]*1000 + lever[:,:2]
    rot = Rotation.from_matrix(tcp[:,:3,:3]) * Rotation.from_quat(pose[:,[4,5,6,3]])
    rv = rot.as_rotvec()
    dr = actions[:,3:] * ACTION_RAD
    dp = 1000*ACTION_M*actions[:,:3] + Rotation.from_rotvec(dr).apply(lever)-lever
    def inward(delta, error):
        return -np.sum(delta*error, axis=1)/np.maximum(np.linalg.norm(error,axis=1),1e-12)
    return inward(dp[:,:2], xy), np.rad2deg(inward(dr,rv))


def bridge_update_stats(episodes, critic):
    """Per-category diagnostics over exactly the new actions in this rollout."""
    from . import joint_ppo as p
    result = {}
    for group in BRIDGE_GROUPS:
        subset = [e for e in episodes if e.difficulty == group]
        tr = [r for e in subset for r in e.transitions[e.update_start:]]
        if not tr:
            result[group] = dict(actions=0)
            continue
        inputs = [(e.d["label_T_F_TCP"][e.update_start:len(e.transitions)],
                   e.d["label_pose"][e.update_start:len(e.transitions)]) for e in subset]
        xy, rot = projections(np.concatenate([v[0] for v in inputs]), np.concatenate([v[1] for v in inputs]),
                              np.tanh(np.stack([r["old_mean"] for r in tr])))
        gae = np.array([r["ret"]-r["value"] for r in tr])
        fit = p.value_fit(critic, subset)
        result[group] = dict(actions=len(tr), xy_inward_mm=float(xy.mean()), rotation_inward_deg=float(rot.mean()),
                             xy_correct=int((xy>0).sum()), rotation_correct=int((rot>0).sum()),
                             ev_after=float(fit["critic_ev_after"]) if fit["critic_ev_after"] is not None else None,
                             gae_mean=float(gae.mean()), gae_std=float(gae.std()),
                             progress=float(sum(r["progress_reward"] for r in tr)), capture=int(sum(r["first_capture_reward"] for r in tr)),
                             success=int(sum(r["success_reward"] for r in tr)))
    return result
