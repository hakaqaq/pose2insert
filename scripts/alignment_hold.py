"""Offline event-aligned analysis of the archived 00015 Plug-alignment run."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from bridge_exploration import write
from oracle_00015 import assembly

ROOT = Path.home() / ".cache/pose_while_inserting/joint-ppo/oracle-bridge-plug-action-alignment-v1"
OUT = ROOT / "alignment-hold-offline"
# Diagnostic resolutions in mm and degrees, applied to signed radial projections.
MM, DEG = 0.001, 0.001
AXES = ("x", "y", "z", "rx", "ry", "rz")
TYPES = ("both", "xy_only", "rotation_only", "neither", "unresolved")


def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def rotation(pose):
    return Rotation.from_quat(np.roll(pose[..., 3:], -1, axis=-1))


def vectors(row, prefix, values):
    row.update({prefix + "_" + axis: v for axis, v in zip(AXES, values)})


def classify(x, angle, scale=1.0):
    if not np.isfinite(x + angle) or abs(x) <= scale * MM or abs(angle) <= scale * DEG:
        return "unresolved"
    if x > 0:
        return "both" if angle > 0 else "xy_only"
    return "rotation_only" if angle > 0 else "neither"


def radial(delta, err):
    norm = np.linalg.norm(err, axis=1)
    return -(delta * err).sum(1) / np.where(norm > 1.0e-7, norm, np.nan)


def position_bounds(target, tcp_action, lever):
    # The archive provides the bounded base, not the measured TCP. Each pre-action
    # Plug position is in a ball about base + lever by the two controller carry caps.
    center = target[:, :3] * 1000 - 0.8 * tcp_action[:, :3] + 1000 * lever
    radius = 0.100 + 2000 * np.linalg.norm(lever, axis=1) * np.sin(np.deg2rad(0.10) / 2) + 0.0002
    theta = np.deg2rad(0.10)
    z_radius = 0.1002 + 1000 * (
        np.linalg.norm(lever[:, :2], axis=1) * np.sin(theta)
        + np.linalg.norm(lever, axis=1) * (1 - np.cos(theta))
    )
    xy = np.linalg.norm(center[:, :2], axis=1)
    return np.column_stack(
        (center[:, 2] - z_radius, center[:, 2] + z_radius, np.maximum(0, xy - radius), xy + radius)
    )


def invert_carry(goal, action, lever, previous):
    """Recover a measured position if the clipped reference was distinguishable from the last goal."""
    base_p = goal[:, :3] * 1000 - 0.8 * action[:, :3]
    base_r = Rotation.from_rotvec(-np.deg2rad(0.5) * action[:, 3:]) * rotation(goal)
    dist = 1000 * previous[:, :3] - base_p
    angle = (rotation(previous) * base_r.inv()).as_rotvec(degrees=True)
    dp = np.linalg.norm(dist, axis=1)
    dr = np.linalg.norm(angle, axis=1)
    # 10 micrometres / .01 deg separation avoids inverting round-off near an unsaturated base.
    measured_p = base_p - 0.1 * dist / np.maximum(dp[:, None], 1.0e-20)
    undo = Rotation.from_rotvec(-0.1 * angle / np.maximum(dr[:, None], 1.0e-20), degrees=True)
    plug = measured_p + undo.apply(lever * 1000)
    return plug, (dp > 0.01) & (dr > 0.01)


def evaluation():
    rows = []
    old = {
        (int(r["seed"]), int(r["action"])): r
        for r in read("action_eval_steps.csv")
        if r["profile"] == "alignment"
    }
    for file in sorted((ROOT / "eval10").glob("eval_*.npz")):
        with np.load(file) as a:
            if "action" not in a:
                continue
            seed = int(a["seed"])
            hand, goal = (a[k].astype(float) for k in ("label_pose", "tcp_target_F"))
            tf = a["label_T_F_TCP"].astype(float)
            ground = assembly(tf, hand)
            pos, rot = 1000 * ground[:, :3, 3], Rotation.from_matrix(ground[:, :3, :3])
            ht = rotation(hand)
            # Use the same measured matrices that supplied the published direction percentages.
            rt = Rotation.from_matrix(tf[:, :3, :3])
            rg = rotation(goal)
            goalpos = 1000 * (goal[:, :3] + rg.apply(hand[:-1, :3]))
            goalrot = rg * ht[:-1]
            target = np.c_[goalpos - pos[:-1], (goalrot * rot[:-1].inv()).as_rotvec(degrees=True)]
            actual = np.c_[np.diff(pos, axis=0), (rot[1:] * rot[:-1].inv()).as_rotvec(degrees=True)]
            tcp_cmd = np.c_[
                1000 * (goal[:, :3] - tf[:-1, :3, 3]), (rg * rt[:-1].inv()).as_rotvec(degrees=True)
            ]
            tcp_real = np.c_[
                1000 * np.diff(tf[:, :3, 3], axis=0), (rt[1:] * rt[:-1].inv()).as_rotvec(degrees=True)
            ]
            tcp_res = tcp_real[:, :3] - tcp_cmd[:, :3]
            arm = 1000 * ((tf[1:, :3, :3] @ hand[:-1, :3, None])[:, :, 0] - rg.apply(hand[:-1, :3]))
            slip = 1000 * (tf[1:, :3, :3] @ np.diff(hand[:, :3], axis=0)[:, :, None])[:, :, 0]
            np.testing.assert_allclose(actual[:, :3] - target[:, :3], tcp_res + arm + slip, atol=1.0e-10)
            fixed_rot = rt[1:] * ht[:-1]
            fixed_dr = (fixed_rot * rot[:-1].inv()).as_rotvec(degrees=True)
            grasp = 1000 * (hand[:, :3] + ht.apply([0, 0, 0.0395]))
            err = np.c_[pos[:-1], rot[:-1].as_rotvec(degrees=True)]
            cmd = a["policy_action"].astype(float) * [0.8, 0.8, 0.8, 0.5, 0.5, 0.5]
            b = position_bounds(goal, a["executed_tcp_action"], a["command_lever_F"])
            observed_xy = np.linalg.norm(pos[:-1, :2], axis=1)
            assert (
                (pos[:-1, 2] >= b[:, 0])
                & (pos[:-1, 2] <= b[:, 1])
                & (observed_xy >= b[:, 2])
                & (observed_xy <= b[:, 3])
            ).all()
            previous = np.vstack((a["tcp_in_fixture"][0], goal[:-1]))
            inverse, identified = invert_carry(goal, a["executed_tcp_action"], a["command_lever_F"], previous)
            # The current archive can have no simultaneously saturated deterministic frames.
            identified[0] = False
            if identified.any():
                np.testing.assert_allclose(inverse[identified], pos[:-1][identified], atol=0.001, rtol=0)
            # Validate the saturated inverse on the same real poses with constructed previous
            # references; these algebraic checks do not supply training measurements.
            dist = np.tile([0.13, -0.12, 0.2], (len(goal), 1))
            rv = np.tile([-0.18, 0.12, 0.16], (len(goal), 1))
            base_p = tf[:-1, :3, 3] + 0.0001 * dist / np.linalg.norm(dist, axis=1)[:, None]
            carry_r = Rotation.from_rotvec(0.1 * rv / np.linalg.norm(rv, axis=1)[:, None], degrees=True)
            base_r = carry_r * rt[:-1]

            def packed(p, r):
                return np.c_[p, np.roll(r.as_quat(), 1, axis=1)]

            candidate = packed(base_p, base_r)
            prior = packed(tf[:-1, :3, 3] + dist * 0.001, Rotation.from_rotvec(rv, degrees=True) * rt[:-1])
            check, flag = invert_carry(candidate, np.zeros_like(cmd), base_r.apply(hand[:-1, :3]), prior)
            assert flag.all()
            np.testing.assert_allclose(check, pos[:-1], rtol=0, atol=0.0001)
            projections = {}
            for name, move in (
                ("raw", cmd),
                ("target", target),
                ("actual", actual),
                ("carry", target - cmd),
                ("tcp_residual", tcp_res),
                ("lever_residual", arm),
                ("hand_residual", slip),
            ):
                projections[name + "_xy"] = radial(move[:, :2], err[:, :2])
                if move.shape[1] == 6:
                    projections[name + "_rot"] = radial(move[:, 3:], err[:, 3:])
            projections["fixed_hand_rot"] = radial(fixed_dr, err[:, 3:])
            for i in range(len(cmd)):
                row = dict(
                    seed=seed,
                    action=i + 1,
                    net_N=a["net_N"][i],
                    normal_N=a["lip_N"][i],
                    initial_consumed=bool(a["initial_aligned"][0]),
                    ticks_before=0 if i == 0 else a["alignment_ticks"][i - 1],
                    axial_mm=pos[i, 2],
                    xy_mm=observed_xy[i],
                    angle_deg=np.linalg.norm(err[i, 3:]),
                    delta_xy_error_mm=np.linalg.norm(pos[i + 1, :2]) - observed_xy[i],
                    delta_angle_error_deg=rot[i + 1].magnitude() * 180 / np.pi - np.linalg.norm(err[i, 3:]),
                    grasp_step_mm=np.linalg.norm(grasp[i + 1] - grasp[i]),
                    grasp_from_reset_mm=np.linalg.norm(grasp[i + 1] - grasp[0]),
                    inhand_step_deg=(ht[i + 1] * ht[i].inv()).magnitude() * 180 / np.pi,
                    target_xy_norm=np.linalg.norm(target[i, :2]),
                    actual_xy_norm=np.linalg.norm(actual[i, :2]),
                    target_rot_norm=np.linalg.norm(target[i, 3:]),
                    actual_rot_norm=np.linalg.norm(actual[i, 3:]),
                    pos_miss_mm=np.linalg.norm(actual[i, :3] - target[i, :3]),
                    rot_miss_deg=(rot[i + 1] * goalrot[i].inv()).magnitude() * 180 / np.pi,
                    xy_dot=target[i, :2] @ actual[i, :2],
                    rot_dot=target[i, 3:] @ actual[i, 3:],
                )
                for n, v in (
                    ("error", err),
                    ("raw", cmd),
                    ("target", target),
                    ("actual", actual),
                    ("osc_delta", tcp_cmd),
                    ("tcp_actual", tcp_real),
                ):
                    vectors(row, n, v[i])
                vectors(row, "policy_action", a["policy_action"][i])
                vectors(row, "effective_plug_action", a["effective_plug_action"][i])
                row["inverted_actual_reference"] = int(identified[i])
                row["alpha"] = a["action_alpha"][i]
                for j, v in enumerate(goal[i]):
                    row["osc_target_" + ("x_m", "y_m", "z_m", "qw", "qx", "qy", "qz")[j]] = v
                row.update({k: v[i] for k, v in projections.items()})
                row["type"] = classify(row["target_xy"], row["target_rot"])
                row["xy_unresolved"] = abs(row["target_xy"]) <= MM
                row["rot_unresolved"] = abs(row["target_rot"]) <= DEG
                row["inhand_from_reset_deg"] = (ht[i + 1] * ht[0].inv()).magnitude() * 180 / np.pi
                # Check against archived zero-threshold sign classification.
                ref = old[seed, i + 1]
                for m in ("target", "actual"):
                    for field, axis in (("xy", "xy"), ("rot", "rotation")):
                        assert int(row[m + "_" + field] > 0) == int(ref[m + "_" + axis + "_inward"])
                rows.append(row)
    assert len(rows) == 1785
    return rows


def train():
    events = {int(r["seed"]): r for r in read("alignment_episodes.csv") if int(r["award_step"]) > 0}
    end = {int(r["seed"]): r for r in read("episodes.csv")}
    tracks = defaultdict(list)
    last_target = {}
    for file in sorted(ROOT.glob("action_round_*.npz")):
        with np.load(file) as archive:
            a = {
                k: archive[k]
                for k in (
                    "slot_seed_action_physics",
                    "alignment_tick_mask",
                    "substeps",
                    "left_alignment",
                    "policy_action",
                    "old_mean",
                    "tcp_target_F",
                    "effective_plug_action",
                    "executed_tcp_action",
                    "command_lever_F",
                    "alignment_ticks",
                )
            }
        bounds = position_bounds(a["tcp_target_F"], a["executed_tcp_action"], a["command_lever_F"])
        mean_action = np.tanh(a["old_mean"])
        osc = a["tcp_target_F"]
        target_p = 1000 * (
            osc[:, :3]
            + Rotation.from_rotvec(a["executed_tcp_action"][:, 3:] * np.deg2rad(0.5)).apply(
                a["command_lever_F"]
            )
        )
        previous = osc.copy()
        for i, (_, seed, j, _) in enumerate(a["slot_seed_action_physics"]):
            if j:
                previous[i] = last_target[seed]
            last_target[seed] = osc[i]
        inferred, usable = invert_carry(osc, a["executed_tcp_action"], a["command_lever_F"], previous)
        usable &= a["slot_seed_action_physics"][:, 2] > 0
        for i, (_, seed, j, physics) in enumerate(a["slot_seed_action_physics"]):
            if seed not in events:
                continue
            assert j == len(tracks[seed])
            n = int(a["substeps"][i])
            mask = int(a["alignment_tick_mask"][i])
            ev = events[seed]
            row = dict(
                seed=seed,
                action=j + 1,
                offset=j + 1 - int(ev["award_step"]),
                physics_before=physics,
                substeps=n,
                safe_geometry_mask=mask,
                last_tick_qualified=mask & 1,
                ever_left=int(a["left_alignment"][i]),
                ticks_after=int(a["alignment_ticks"][i]),
                type="unobservable",
                pre_z_lo_mm=bounds[i, 0],
                pre_z_hi_mm=bounds[i, 1],
                pre_xy_lo_mm=bounds[i, 2],
                pre_xy_hi_mm=bounds[i, 3],
            )
            if usable[i]:
                row["inferred_pre_x_mm"], row["inferred_pre_y_mm"], row["inferred_pre_z_mm"] = inferred[i]
                row["inferred_pre_xy_mm"] = np.linalg.norm(inferred[i, :2])
                assert bounds[i, 0] - 0.001 <= inferred[i, 2] <= bounds[i, 1] + 0.001
                assert bounds[i, 2] - 0.001 <= row["inferred_pre_xy_mm"] <= bounds[i, 3] + 0.001
            for name, v in (
                ("sample", a["policy_action"]),
                ("mean_action", mean_action),
                ("effective_plug", a["effective_plug_action"]),
                ("tcp_command", a["executed_tcp_action"]),
            ):
                vectors(row, name, v[i])
            for col, v in zip(("x_mm", "y_mm", "z_mm"), target_p[i]):
                row["plug_target_" + col] = v
            for col, v in zip(("x_m", "y_m", "z_m", "qw", "qx", "qy", "qz"), osc[i]):
                row["osc_target_" + col] = v
            tracks[seed].append(row)
    windows = []
    event_rows = []
    for seed, ev in events.items():
        t = int(ev["award_step"])
        episode = tracks[seed]
        stop = end.get(seed)
        award = int(ev["award_physics"])
        z0, xy0, a0 = (float(ev[k]) for k in ("award_z_mm", "award_xy_mm", "award_angle_deg"))
        assert len(episode) == int(ev["actions"])
        anchors = []
        for before, after_obs in zip(episode, episode[1:]):
            if "inferred_pre_z_mm" not in after_obs:
                continue
            errors = []
            j = before["action"]
            if j == t and award == after_obs["physics_before"]:
                errors.extend(
                    (abs(after_obs["inferred_pre_z_mm"] - z0), abs(after_obs["inferred_pre_xy_mm"] - xy0))
                )
            if stop and j == int(stop["min_axial_step"]):
                errors.extend(
                    (
                        abs(abs(after_obs["inferred_pre_z_mm"]) - float(stop["min_axial_abs_mm"])),
                        abs(after_obs["inferred_pre_xy_mm"] - float(stop["xy_at_min_axial_mm"])),
                    )
                )
            if errors:
                assert max(errors) < 0.001, (seed, j, errors)
                anchors.append(max(errors))
            if "inferred_pre_z_mm" not in before:
                continue
            xyz = [f"inferred_pre_{axis}_mm" for axis in "xyz"]
            start = np.array([before[k] for k in xyz])
            finish = np.array([after_obs[k] for k in xyz])
            target = np.array([before["plug_target_" + axis + "_mm"] for axis in "xyz"])
            if np.linalg.norm(start[:2]) > 0.001:
                direction = -start[:2] / np.linalg.norm(start[:2])
                before["inferred_target_xy_mm"] = (target - start)[:2] @ direction
                before["inferred_actual_xy_mm"] = (finish - start)[:2] @ direction
            before["inferred_delta_z_mm"] = finish[2] - start[2]
            before["inferred_pos_miss_mm"] = np.linalg.norm(finish - target)

        # Count observed first qualifying streaks after a geometric interruption, not overlapping blocks of five.
        streak = 0
        repeated = 0
        for r in episode:
            for j in range(r["substeps"]):
                bit = r["safe_geometry_mask"] & (1 << (r["substeps"] - 1 - j))
                streak = streak + 1 if bit else 0
                if streak == 5 and r["physics_before"] + 1 + j > award:
                    repeated += 1
        after = episode[t:]
        inferred_steps = [r for r in after if "inferred_actual_xy_mm" in r]
        event_rows.append(
            dict(
                **ev,
                requalified_streaks=repeated,
                archive_anchor_actions=len(anchors),
                archive_anchor_max_error_mm=max(anchors) if anchors else None,
                post_actions=len(after),
                post_inferred_steps=len(inferred_steps),
                post_inferred_actual_xy_mm=np.mean([r["inferred_actual_xy_mm"] for r in inferred_steps])
                if inferred_steps
                else None,
                post_inferred_target_xy_mm=np.mean([r["inferred_target_xy_mm"] for r in inferred_steps])
                if inferred_steps
                else None,
                first_observed_left_offset=next(
                    (r["offset"] for r in episode[t - 1 :] if r["ever_left"]), None
                ),
                mean_post_sample_z=np.mean([r["sample_z"] for r in after]) if after else None,
                mean_post_mean_z=np.mean([r["mean_action_z"] for r in after]) if after else None,
            )
        )
        if stop:
            for key in ("net_N", "lip_N", "axial_mm", "lateral_mm", "angle_deg", "min_axial_abs_mm"):
                event_rows[-1]["episode_" + key] = stop[key]
        for h in (1, 5, 10, 20):
            k = t + h
            w = dict(
                seed=seed,
                offset=h,
                available=int(k <= len(episode)),
                reason=ev["reason"],
                event_z_mm=z0,
                event_xy_mm=xy0,
                event_rot_deg=a0,
            )
            windows.append(w)
            if k > len(episode):
                continue
            r = episode[k - 1]
            w.update(
                ticks_from_award=int(r["physics_before"] + r["substeps"] - award),
                inside_and_safe=r["last_tick_qualified"],
                ever_left=r["ever_left"],
                sample_z=r["sample_z"],
                mean_sample_z_since_award=np.mean([x["sample_z"] for x in episode[t:k]]),
            )
            if k < len(episode):
                nex = episode[k]
                w.update(
                    delta_z_lo_mm=nex["pre_z_lo_mm"] - z0,
                    delta_z_hi_mm=nex["pre_z_hi_mm"] - z0,
                    delta_xy_lo_mm=nex["pre_xy_lo_mm"] - xy0,
                    delta_xy_hi_mm=nex["pre_xy_hi_mm"] - xy0,
                )
                if "inferred_pre_z_mm" in nex:
                    for axis, origin in (("xy", xy0), ("z", z0)):
                        val = nex[f"inferred_pre_{axis}_mm"] - origin
                        w[f"inferred_delta_{axis}_mm"] = val
                        # Leave a 1 micrometre numerical allowance on inverted positions.
                        w[f"delta_{axis}_lo_mm"] = max(w[f"delta_{axis}_lo_mm"], val - 0.001)
                        w[f"delta_{axis}_hi_mm"] = min(w[f"delta_{axis}_hi_mm"], val + 0.001)
            if stop:
                # These extrema cover the episode's actual sampled post-action states.
                w["delta_xy_lo_mm"] = max(-xy0, w.get("delta_xy_lo_mm", -xy0))
                w["delta_xy_hi_mm"] = min(float(stop["max_xy_mm"]) - xy0, w.get("delta_xy_hi_mm", np.inf))
                w["delta_rot_lo_deg"] = -a0
                w["delta_rot_hi_deg"] = float(stop["max_angle_deg"]) - a0
            if r["last_tick_qualified"]:
                w["delta_rot_lo_deg"], w["delta_rot_hi_deg"] = (
                    -a0,
                    min(0.30 - a0, w.get("delta_rot_hi_deg", np.inf)),
                )
                w["delta_xy_lo_mm"] = max(-xy0, w.get("delta_xy_lo_mm", -xy0))
                w["delta_xy_hi_mm"] = min(0.18 - xy0, w.get("delta_xy_hi_mm", 0.18 - xy0))
                w["delta_z_lo_mm"] = max(-0.2 - z0, w.get("delta_z_lo_mm", -0.2 - z0))
                w["delta_z_hi_mm"] = min(0.8 - z0, w.get("delta_z_hi_mm", 0.8 - z0))
            if stop and k in (int(stop["steps"]), int(stop["min_axial_step"])):
                terminal = k == int(stop["steps"])
                xy = float(stop["lateral_mm" if terminal else "xy_at_min_axial_mm"])
                ang = float(stop["angle_deg" if terminal else "angle_at_min_axial_deg"])
                w.update(
                    exact_source="terminal" if terminal else "min_abs_axial",
                    delta_xy_mm=xy - xy0,
                    delta_rot_deg=ang - a0,
                )
                if terminal:
                    w["delta_z_mm"] = float(stop["axial_mm"]) - z0
                else:
                    mag = float(stop["min_axial_abs_mm"])
                    w["abs_z_mm"] = mag
                    candidates = [
                        v
                        for v in (-mag, mag)
                        if w.get("delta_z_lo_mm", -np.inf) - 1e-5
                        <= v - z0
                        <= w.get("delta_z_hi_mm", np.inf) + 1e-5
                    ]
                    if len(candidates) == 1:
                        w["delta_z_mm"] = candidates[0] - z0
                for name, unit in (("z", "mm"), ("xy", "mm"), ("rot", "deg")):
                    key = f"delta_{name}_{unit}"
                    if key in w:
                        w[f"delta_{name}_lo_{unit}"] = w[f"delta_{name}_hi_{unit}"] = w[key]
    return [r for ep in tracks.values() for r in ep], event_rows, windows


def series(rows, key):
    return np.array([r[key] for r in rows], dtype=float)


def summarize(rows):
    out = []
    numeric = (
        "raw_x",
        "raw_y",
        "raw_z",
        "raw_rx",
        "raw_ry",
        "raw_rz",
        "raw_xy",
        "raw_rot",
        "target_xy",
        "target_rot",
        "osc_delta_x",
        "osc_delta_y",
        "osc_delta_z",
        "osc_delta_rx",
        "osc_delta_ry",
        "osc_delta_rz",
        "actual_xy",
        "actual_rot",
        "actual_z",
        "pos_miss_mm",
        "rot_miss_deg",
        "net_N",
        "normal_N",
        "grasp_step_mm",
        "inhand_step_deg",
        "axial_mm",
        "tcp_residual_xy",
        "lever_residual_xy",
        "hand_residual_xy",
    )
    for col in ("type", "seed"):
        values = TYPES if col == "type" else sorted(set(r[col] for r in rows))
        for value in values:
            group = [r for r in rows if r[col] == value]
            if not group:
                out.append(dict(by=col, value=value, n=0))
                continue
            out.append(
                dict(
                    by=col,
                    value=value,
                    n=len(group),
                    **{t + "_n": sum(r["type"] == t for r in group) for t in TYPES},
                    **{k + "_mean": series(group, k).mean() for k in numeric},
                    xy_inward_n=sum(r["actual_xy"] > MM for r in group),
                    rot_inward_n=sum(r["actual_rot"] > DEG for r in group),
                    contact_n=sum(r["net_N"] > 1e-4 or r["normal_N"] > 1e-4 for r in group),
                )
            )
    return out


def direction_sensitivity(rows):
    out = []
    for factor in (0.5, 1.0, 2.0):
        labels = [classify(r["target_xy"], r["target_rot"], factor) for r in rows]
        result = dict(xy_threshold_mm=factor * MM, rot_threshold_deg=factor * DEG)
        result.update({kind: labels.count(kind) for kind in TYPES})
        for stage in ("raw", "target", "actual"):
            for axis, limit in (("xy", MM), ("rot", DEG)):
                key = stage + "_" + axis
                values = series(rows, key)
                result[key + "_inward"] = int((values > factor * limit).sum())
                result[key + "_outward"] = int((values < -factor * limit).sum())
                result[key + "_unresolved"] = len(rows) - result[key + "_inward"] - result[key + "_outward"]
        out.append(result)
    return out


def window_summary(rows):
    out = []
    for offset in (1, 5, 10, 20):
        group = [r for r in rows if r["offset"] == offset and r["available"]]
        result = dict(
            offset=offset,
            available=len(group),
            ever_left=sum(r["ever_left"] for r in group),
            inside_and_safe=sum(r["inside_and_safe"] for r in group),
        )
        for axis, unit in (("xy", "mm"), ("rot", "deg"), ("z", "mm")):
            key = f"delta_{axis}"
            bounded = [r for r in group if f"{key}_lo_{unit}" in r]
            lower = series(bounded, f"{key}_lo_{unit}")
            upper = series(bounded, f"{key}_hi_{unit}")
            assert (lower <= upper + 1.0e-6).all()
            inferred = [r for r in group if f"inferred_{key}_{unit}" in r]
            if inferred:
                result[f"{key}_inferred_n"] = len(inferred)
                result[f"{key}_inferred_mean_{unit}"] = series(inferred, f"inferred_{key}_{unit}").mean()
            result.update(
                {
                    f"{key}_bounds_n": len(bounded),
                    f"{key}_exact_n": sum(f"{key}_{unit}" in r for r in group),
                    f"{key}_mean_lower_{unit}": lower.mean(),
                    f"{key}_mean_upper_{unit}": upper.mean(),
                    f"{key}_definite_increase_n": int((lower > 0).sum()),
                    f"{key}_definite_decrease_n": int((upper < 0).sum()),
                }
            )
        out.append(result)
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    evaluation_rows = evaluation()
    training, events, windows = train()
    assert len(events) == 57 and len(windows) == 228
    for name, rows in (
        ("eval_actions", evaluation_rows),
        ("eval_groups", summarize(evaluation_rows)),
        ("direction_sensitivity", direction_sensitivity(evaluation_rows)),
        ("train_window_summary", window_summary(windows)),
        ("train_actions", training),
        ("train_episodes", events),
        ("train_windows", windows),
    ):
        write(OUT / (name + ".csv"), rows)
    print(OUT, len(training), len(events), len(evaluation_rows))
