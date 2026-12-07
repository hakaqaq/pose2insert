"""Local Actor response and short, matched Plug-centric physical pulse analysis."""

import argparse
import json
from pathlib import Path

import numpy as np

from bridge_exploration import write

ROOT = Path.home() / ".cache/pose_while_inserting/joint-ppo/oracle-bridge-plug-action-alignment-v1"
OUT = ROOT / "feedback-response-v1"
AXES = ("x", "y", "z", "rx", "ry", "rz")
SCALE = np.array([800, 800, 800, 0.5, 0.5, 0.5])  # output micrometres, degrees


def rot(pose):
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(np.roll(pose[..., 3:], -1, axis=-1))


def hand_for_assembly_error(tcp, error_mm_deg):
    """Hold measured TCP fixed and construct the in-hand pose for a specified assembly error."""
    import torch
    from isaaclab.utils.math import quat_apply, quat_conjugate, quat_mul
    from pose_while_inserting import joint_ppo as p

    inverse = quat_conjugate(p.quat(tcp[:, 3:]))
    rotation = torch.deg2rad(error_mm_deg[:, 3:])
    half = rotation.norm(dim=1, keepdim=True) / 2
    q = torch.cat((half.cos(), 0.5 * torch.sinc(half / torch.pi) * rotation), dim=1)
    return torch.cat((quat_apply(inverse, error_mm_deg[:, :3] / 1000 - tcp[:, :3]),
                      quat_mul(inverse, q)), dim=1)


def actor_response():
    from scipy.spatial.transform import Rotation
    import torch
    from isaaclab.utils.math import quat_box_plus
    from pose_while_inserting import joint_ppo as p
    from actor_scale_00015 import load_frames

    state = torch.load(ROOT / "round_10.pt", map_location="cpu", weights_only=True)
    assert state["round"] == 10 and state["action_profile"] == "plug-centric"
    actor = (
        p.Actor(p.Config(**state["config"]), True, state["actor_observation_profile"])
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    actor.load_state_dict(state["actor"])
    _, enc, _ = p.load_model(p.DIRECTORY, "stability_temporal_best.pt", "cuda")
    enc.load_state_dict(state["encoder"])
    d = load_frames(ROOT / "eval10", enc.eval().requires_grad_(False))
    z, low, ref, pose = [
        torch.as_tensor(d[k], device="cuda", dtype=torch.float32) for k in ("z", "low", "ref", "pose")
    ]
    tcp = low[:, 7:14]
    rt = rot(d["low"][:, 7:14])
    rp = rt * rot(d["pose"])
    x = np.c_[(d["low"][:, 7:10] + rt.apply(d["pose"][:, :3])) * 1000, rp.as_rotvec(degrees=True)]
    x = torch.tensor(x, device="cuda", dtype=torch.float32)
    def local(e):
        h = hand_for_assembly_error(tcp, e)
        return actor(z, low, h, ref), h

    def arr(v):
        return v.detach().cpu().numpy()

    x.requires_grad_(True)
    mu, h = local(x)
    old = arr(actor(z, low, pose, ref))
    np.testing.assert_allclose(old, d["pre"], rtol=0, atol=3e-6)
    np.testing.assert_allclose(arr(mu), old, rtol=0, atol=3e-6)
    jac = np.stack(
        [arr(torch.autograd.grad(mu[:, j].sum(), x, retain_graph=j < 5)[0]) for j in range(6)], axis=1
    )
    raw = arr(mu.tanh())
    jac_action = (1 - raw**2)[:, :, None] * jac * SCALE[None, :, None]
    # Rbar and pbar use exactly the controller's recorded, clipped F-frame carry.
    carry = d["ref"]
    base_q = quat_box_plus(tcp[:, 3:], torch.deg2rad(ref[:, 3:] * 0.1))
    base_r = Rotation.from_quat(np.roll(arr(base_q), -1, axis=1))

    def targets(m, h):
        h = arr(h)
        arm = rt.apply(h[:, :3]) * 1.0e6
        base_arm = base_r.apply(h[:, :3]) * 1.0e6
        delta = Rotation.from_rotvec(m[:, 3:], degrees=True)
        # Check the unsaturated mapping before using the simplified Plug translation.
        induced = m[:, :3] + base_arm - delta.apply(base_arm)
        assert np.max(abs(induced)) < 800 and np.max(abs(m[:, 3:])) < 0.5
        next_q = quat_box_plus(base_q, torch.as_tensor(np.deg2rad(m[:, 3:]), device="cuda", dtype=tcp.dtype))
        next_r = Rotation.from_quat(np.roll(arr(next_q), -1, axis=1))
        return np.c_[
            100 * carry[:, :3] + induced + next_r.apply(h[:, :3]) * 1e6 - arm,
            (next_r * rt.inv()).as_rotvec(degrees=True),
        ]

    nominal = targets(raw * SCALE, h)
    d0 = arr(x)
    archived = []
    for seed in np.unique(d["seed"]):
        with np.load(ROOT / "eval10" / f"eval_{seed}.npz") as a:
            goal = a["tcp_target_F"].astype(float)
            hand = a["label_pose"][:-1].astype(float)
            tcp0 = a["tcp_in_fixture"][:-1].astype(float)
            archived.append(
                np.c_[
                    1e6
                    * (
                        goal[:, :3]
                        - tcp0[:, :3]
                        + rot(goal).apply(hand[:, :3])
                        - rot(tcp0).apply(hand[:, :3])
                    ),
                    (rot(goal) * rot(tcp0).inv()).as_rotvec(degrees=True),
                ]
            )
    residual = nominal - np.concatenate(archived)
    print("TARGET_REPLAY_MAX", np.max(abs(residual), axis=0), flush=True)
    assert np.max(abs(residual[:, :3])) < 0.05 and np.max(abs(residual[:, 3:])) < 0.0001
    arrays = dict(
        seed=d["seed"],
        t=d["t"],
        error_mm_deg=d0,
        z=z.cpu().numpy(),
        low=d["low"],
        ref=carry,
        pose=d["pose"],
        gaussian_mean=old,
        deterministic_command=raw * SCALE,
        bounded_goal=nominal,
        jac_mean=jac,
        jac_action=jac_action,
        mean_replay_max=np.max(abs(old - d["pre"])),
        geometry_replay_max=np.max(abs(arr(mu) - old)),
        target_replay_max=np.max(abs(residual), axis=0),
    )
    summary = []
    with torch.no_grad():
        for axis in (0, 1, 3, 4, 5):
            for size in (0.05, 0.15, 0.30) if axis < 3 else (0.10, 0.25, 0.50):
                pair = []
                hs = []
                goals = []
                for sign in (-1, 1):
                    e = x.clone()
                    e[:, axis] = sign * size
                    m, hand = local(e)
                    command = arr(m.tanh()) * SCALE
                    pair.append(command)
                    goals.append(targets(command, hand))
                    hs.append(arr(p.quat(hand[:, 3:])))
                key = f"{AXES[axis]}_{size:g}"
                arrays["commands_" + key] = np.stack(pair)
                arrays["goals_" + key] = np.stack(goals)
                seam = (hs[0] * hs[1]).sum(1) < 0
                for stage, pairs in (("raw", pair), ("bounded", goals)):
                    minus, plus = [a[:, axis] for a in pairs]
                    for group, mask in [("all", np.ones(len(x), bool))] + [
                        (str(s), d["seed"] == s) for s in np.unique(d["seed"])
                    ]:
                        summary.append(
                            dict(
                                axis=AXES[axis],
                                offset=size,
                                stage=stage,
                                seed=group,
                                n=sum(mask),
                                negative_error_mean=minus[mask].mean(),
                                positive_error_mean=plus[mask].mean(),
                                bias=np.mean((minus + plus)[mask] / 2),
                                half_swing=np.mean((minus - plus)[mask] / 2),
                                inward_pair_n=int(((minus > 0) & (plus < 0) & mask).sum()),
                                sign_change_n=int(((minus * plus < 0) & mask).sum()),
                                seam_n=int((seam & mask).sum()),
                            )
                        )
    np.savez_compressed(OUT / "actor_response.npz", **arrays)
    write(OUT / "actor_pairs.csv", summary)
    direction_rows = []
    for seed in np.unique(d["seed"]):
        for group in ("detected", "undetected"):
            with np.load(ROOT / "eval10" / f"eval_{seed}.npz") as frames:
                loaded = np.maximum(frames["net_N"], frames["lip_N"]) > 1e-4
            mask = np.where(d["seed"] == seed)[0][loaded if group == "detected" else ~loaded]
            if not len(mask):
                direction_rows.append(dict(seed=seed, contact=group, n=0))
                continue
            row = dict(seed=seed, contact=group, n=len(mask))
            for name, values in (("raw", raw * SCALE), ("bounded", nominal)):
                for label, axes in (("xy", slice(0, 2)), ("rot", slice(3, 6))):
                    dot = (values[mask, axes] * d0[mask, axes]).sum(1)
                    row[f"{name}_{label}_inward_n"] = int((dot < 0).sum())
            direction_rows.append(row)
    write(OUT / "actor_directions.csv", direction_rows)
    write(
        OUT / "actor_jacobian.csv",
        [
            dict(
                output=a,
                input=b,
                mean=jac_action[:, i, j].mean(),
                median=np.median(jac_action[:, i, j]),
                p05=np.percentile(jac_action[:, i, j], 5),
                p95=np.percentile(jac_action[:, i, j], 95),
            )
            for i, a in enumerate(AXES)
            for j, b in enumerate(AXES)
        ],
    )


def pose_pair(record, tcp_key="tcp", hand=None):
    t = np.asarray(record[tcp_key])
    h = np.asarray(record["hand"] if hand is None else hand)
    rt = rot(t)
    return (1e6 * t[:3], rt), (1e6 * (t[:3] + rt.apply(h[:3])), rt * rot(h))


def change(end, start):
    return np.r_[end[0] - start[0], (end[1] * start[1].inv()).as_rotvec(degrees=True)]


def physics_results():
    episodes = [json.loads(line) for line in (OUT / "pulses.jsonl").read_text().splitlines()]
    assert len(episodes) == 16 and len(set((r["seed"], r["condition"]) for r in episodes)) == 16
    zero = {r["seed"]: r for r in episodes if r["condition"] == "zero" and r["reason"] != "reset_failed"}
    summaries = []
    ticks = []
    for ep in episodes:
        seed, condition = ep["seed"], ep["condition"]
        summary = dict(seed=seed, condition=condition, reason=ep["reason"], actions=len(ep["actions"]))
        summaries.append(summary)
        if "initial" not in ep:
            continue
        _, initial = pose_pair(ep["initial"])
        summary.update(
            initial_xy_um=np.linalg.norm(initial[0][:2]),
            initial_z_um=initial[0][2],
            initial_angle_deg=initial[1].magnitude() * 180 / np.pi,
        )
        if len(ep["actions"]) < 2:
            continue
        actions = ep["actions"]
        pulse = actions[1]
        t0, p0 = pose_pair(pulse["before"])
        xy = -p0[0][:2] / np.linalg.norm(p0[0][:2])
        dr = -p0[1].as_rotvec() / p0[1].magnitude()
        summary.update(xdir=xy[0], ydir=xy[1], rxdir=dr[0], rydir=dr[1], rzdir=dr[2])
        ctrl = zero.get(seed)
        _, p_control = pose_pair(ctrl["actions"][1]["before"]) if ctrl else (None, None)
        net_peak = 0.0
        normal_peak = 0.0
        min_finger = np.inf
        strict_hold = 0
        for frame in ep["ticks"]:
            j = frame["action"] - 1
            before = actions[j]["before"]
            tb, pb = pose_pair(before)
            t, p = pose_pair(frame)
            tg, pg = pose_pair(frame, "desired", before["hand"])
            raw = np.asarray(actions[j]["raw"]) * SCALE
            goal = change(pg, pb)
            move = change(p, pb)
            tcp = change(t, tb)
            if j == 1:
                summary["xy_goal_um"] = goal[:2] @ xy
                summary["rot_goal_deg"] = goal[3:] @ dr
                summary["xy_raw_um"] = raw[:2] @ xy
                summary["rot_raw_deg"] = raw[3:] @ dr
            elapsed = frame["action"] * 5 - 5 + frame["substep"] - 5
            contact = max(frame["net_N"], frame["normal_N"]) > 1e-4
            if j >= 1:
                net_peak = max(net_peak, frame["net_N"])
                normal_peak = max(normal_peak, frame["normal_N"])
                min_finger = min(min_finger, *frame["finger_N"])
                strict_hold += int(contact)
            delta = change(p, p0)
            fixed = pose_pair(frame, hand=pulse["before"]["hand"])[1]
            fixed_delta = change(fixed, p0)
            r = dict(
                seed=seed,
                condition=condition,
                elapsed_tick=elapsed,
                contact=contact,
                stage="warmup" if j == 0 else ("pulse" if j == 1 else "hold"),
                xy_um=delta[:2] @ xy,
                rot_deg=delta[3:] @ dr,
                z_um=delta[2],
                fixed_hand_xy_um=fixed_delta[:2] @ xy,
                fixed_hand_rot_deg=fixed_delta[3:] @ dr,
                actual_tcp_rot_deg=change(t, t0)[3:] @ dr,
                xy_goal_um=goal[:2] @ xy,
                rot_goal_deg=goal[3:] @ dr,
                tcp_miss_um=np.linalg.norm(t[0] - tg[0]),
                tcp_rot_miss_deg=(t[1] * tg[1].inv()).magnitude() * 180 / np.pi,
                net_N=frame["net_N"],
                normal_N=frame["normal_N"],
            )
            if ctrl and len(ctrl["ticks"]) > elapsed + 4:
                _, pc = pose_pair(ctrl["ticks"][elapsed + 4])
                background = change(pc, p_control)
                r.update(
                    paired_xy_um=r["xy_um"] - background[:2] @ xy,
                    paired_rot_deg=r["rot_deg"] - background[3:] @ dr,
                    paired_z_um=r["z_um"] - background[2],
                )
            hand_before = np.asarray(before["hand"][:3])
            tcp_miss = t[0] - tg[0]
            arm_miss = (t[1].apply(hand_before) - tg[1].apply(hand_before)) * 1e6
            hand_miss = t[1].apply(np.asarray(frame["hand"][:3]) - hand_before) * 1e6
            np.testing.assert_allclose(
                tcp_miss + arm_miss + hand_miss, move[:3] - goal[:3], rtol=0, atol=1e-7
            )
            for key, motion in (
                ("tcp_translation", tcp_miss),
                ("tcp_rotation_lever", arm_miss),
                ("inhand", hand_miss),
            ):
                r[key + "_miss_xy_um"] = motion[:2] @ xy
            r["carry_xy_um"] = (goal[:2] - raw[:2]) @ xy
            r["carry_rot_deg"] = (goal[3:] - raw[3:]) @ dr
            for k, a in (
                ("actual", move),
                ("cmd", raw),
                ("goal", goal),
                ("tcp", tcp),
                ("tcp_goal", change(tg, tb)),
            ):
                r.update({k + "_" + axis: v for axis, v in zip(AXES, a)})
            ticks.append(r)
            if elapsed in (5, 25):
                for k in (
                    "xy_um",
                    "rot_deg",
                    "z_um",
                    "paired_xy_um",
                    "paired_rot_deg",
                    "paired_z_um",
                    "fixed_hand_rot_deg",
                    "fixed_hand_xy_um",
                    "actual_tcp_rot_deg",
                ):
                    if k in r:
                        summary[f"t{elapsed}_{k}"] = r[k]
        summary.update(
            loaded_ticks=strict_hold, net_peak_N=net_peak, normal_peak_N=normal_peak, min_finger_N=min_finger
        )
    write(OUT / "physical_summary.csv", summaries)
    write(OUT / "physical_ticks.csv", ticks)
    grouped = []
    for r in summaries:
        subset = [a for a in ticks if a["seed"] == r["seed"] and a["condition"] == r["condition"]]
        for phase in ("pulse", "hold"):
            for loaded in (False, True):
                g = [t for t in subset if t["stage"] == phase and t["contact"] == loaded]
                item = dict(seed=r["seed"], condition=r["condition"], stage=phase, loaded=loaded, n=len(g))
                if g:
                    for k in (
                        "xy_um",
                        "rot_deg",
                        "xy_goal_um",
                        "rot_goal_deg",
                        "tcp_miss_um",
                        "tcp_rot_miss_deg",
                        "net_N",
                    ):
                        item[k + "_mean"] = np.mean([a[k] for a in g])
                grouped.append(item)
    write(OUT / "physical_contact_groups.csv", grouped)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["actor", "physics"])
    parser.add_argument("--result-dir", type=Path, default=OUT)
    args=parser.parse_args()
    OUT=args.result_dir
    stage=args.stage
    OUT.mkdir(exist_ok=True)
    if stage == "actor":
        from isaaclab.app import AppLauncher

        app = AppLauncher(
            headless=True, kit_args=f"--/persistent/isaac/asset_root/cloud={ROOT.parent.parent / 'official'}"
        ).app
        actor_response()
        app.close()
    else:
        physics_results()
