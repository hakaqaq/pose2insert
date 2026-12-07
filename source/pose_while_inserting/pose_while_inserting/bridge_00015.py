"""Fixed bridge reset and action diagnostics for 00015."""
import math

import numpy as np
from scipy.spatial.transform import Rotation

BRIDGE_GROUPS = ("success_neighborhood", "lateral", "rotation", "combined")


POSE_FIELDS = ("pose_axial_reward", "pose_lateral_reward", "pose_rotation_reward")
POSE_TOLERANCE = np.array([.00020, .00015, math.radians(.25)])


def huber_cost(errors):
    d = np.abs(errors) / POSE_TOLERANCE
    return np.where(d <= 1, .5*d*d, d-.5)


def assembly_cost(target_relative):
    """A single Plug pose or a batch, expressed in the CAD target frame."""
    rot = target_relative[..., :3, :3]
    angle = Rotation.from_matrix(rot).magnitude()
    return huber_cost(np.stack((target_relative[..., 2, 3],
                                np.linalg.norm(target_relative[..., :2, 3], axis=-1), angle), axis=-1))


def pose_progress(before, after, blocked):
    return np.where(np.asarray(blocked)[..., None], 0., .1 * (before-after))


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
                             success=int(sum(r.get("success_event", bool(r["success_reward"])) for r in tr)))
    return result


def command_motion(d, action):
    from pose_while_inserting.ppo_env import Task
    from pose_while_inserting.sequence_capture import ACTION_M, ACTION_RAD
    from scipy.spatial.transform import Rotation

    c = Task()
    tcp = d["tf"]
    lever = (tcp[:, :3, :3] @ d["pose"][:, :3, None]).squeeze(-1)
    plug_rot = Rotation.from_matrix(tcp[:, :3, :3]) * Rotation.from_quat(d["pose"][:, [4, 5, 6, 3]])
    rv = plug_rot.as_rotvec()
    err = np.column_stack(((tcp[:, :3, 3] + lever) * 1000, np.rad2deg(rv)))
    dr = Rotation.from_rotvec(action[:, 3:] * ACTION_RAD) * Rotation.from_rotvec(
        d["ref"][:, 3:] * c.carry_rad
    )
    dp = action[:, :3] * ACTION_M + d["ref"][:, :3] * c.carry_m + dr.apply(lever) - lever
    return err, np.column_stack((dp * 1000, dr.as_rotvec(degrees=True)))



def exploration_stats(episodes):
    """Moments and directions over just the newly collected, action-before states."""
    records = [t for e in episodes for t in e.transitions[e.update_start:]]
    obs = {name: np.concatenate([e.d[key][e.update_start:len(e.transitions)] for e in episodes])
           for name, key in (("tf","label_T_F_TCP"), ("pose","label_pose"), ("ref","reference_error"))}
    out = {}
    mean_tcp = np.tanh(np.stack([t["old_mean"] for t in records]))
    if "command_lever_F" in records[0]:
        from .plug_action import plug_to_tcp
        mean_tcp = np.stack([plug_to_tcp(a, t["command_lever_F"])[0] for a, t in zip(mean_tcp, records)])
    for label, action in (("mean", mean_tcp),
                          ("sample", np.stack([t["action"] for t in records]))):
        err, move = command_motion(obs, action)
        out[label] = {}
        for k, cols in (("xy", slice(0,2)), ("rotation", slice(3,6))):
            projection = np.sum(err[:,cols]*move[:,cols], axis=1)
            out[label][k+"_inward_fraction"] = float(np.mean(projection < 0))
        bins = {}
        for i,k in enumerate(("x","y","z","rx","ry","rz")):
            for sign in (-1, 1):
                take = err[:,i]*sign > 1e-6
                if take.any():
                    bins[k+str(sign)] = [int(take.sum()), float(action[take,i].mean()), float(move[take,i].mean())]
        out[label]["sign_bins"] = bins
    fields = ("progress_reward","first_capture_reward","success_reward",*POSE_FIELDS,"reward")
    out["reward_moments"] = {}
    for k in fields:
        values = np.array([t.get(k, 0.) for t in records])
        out["reward_moments"][k] = [float(values.mean()), float(values.var())]
    return out
