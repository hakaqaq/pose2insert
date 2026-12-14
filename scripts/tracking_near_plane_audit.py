"""Read-only audit of the frozen original-hole tracker. No scene, reset or control."""

import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from frozen_adaptation import ROOT, SOURCE, branch, digest, load_manifest

OUT = ROOT / "tracking-near-plane-audit-v1"
SEEDS = (1971434, 1971436, 1971437, 1971444)
AXES = ("x", "y", "z", "rx", "ry", "rz")
SIDES = ("L", "R")


def write(path, records):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=dict.fromkeys(k for r in records for k in r))
        w.writeheader()
        w.writerows(records)


def vector(prefix, x, keys=AXES):
    return {prefix + "_" + k: float(v) for k, v in zip(keys, x, strict=True)}


def rot(p):
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(np.roll(p[3:], -1))


def change(a, b):
    """a minus b, metres and left SO(3) log in TCP axes."""
    return np.r_[a[:3] - b[:3], (rot(a) * rot(b).inv()).as_rotvec()]


def error(p, gt):
    d = change(p, gt)
    return dict(err_mm=np.linalg.norm(d[:3]) * 1000, err_deg=np.rad2deg(np.linalg.norm(d[3:])))


def check_sources(torch, m):
    from pose_while_inserting.task_checkpoint import validate_round, perception_digest

    paths = {"source_predicted": SOURCE, "source_gt": SOURCE}
    paths.update({f"{s}_{c}": branch(s, c) / "round_40.pt" for s in m["seeds"] for c in m["controls"]})
    configs, records = {}, []
    for tag, path in paths.items():
        num = 30 if path == SOURCE else 40
        state = torch.load(path, map_location="cpu", weights_only=True)
        validate_round(state, num)
        for k, v in m["source_setup"].items():
            if k not in ("config", "cumulative_actions"):
                assert state[k] == v, k
        expected = dict(m["source_setup"]["config"])
        if num == 40:
            expected.update(seed=state["adaptation"]["seed"], rounds=num)
        assert state["config"] == expected
        checksum = perception_digest(state)
        if tag == "source_predicted":
            frozen = checksum
        assert frozen == checksum
        if num == 40:
            assert state["adaptation"]["source_sha256"] == m["source_sha256"]
            assert state["adaptation"]["manifest_sha256"] == digest(ROOT / "manifest.json")
            assert tag == f'{state["adaptation"]["seed"]}_{state["control_pose_source"]}'
        control = "gt" if tag == "source_gt" else "predicted"
        folder = ROOT / "test" / tag
        with (folder / "evaluation.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [int(r["seed"]) for r in rows] == m["test"]
        for r in rows:
            assert (
                Path(r["checkpoint"]) == path
                and int(r["round"]) == num
                and r["control_pose_source"] == control
                and r["reward_profile"] == "inserted-at-horizon"
                and r["actor_observation_profile"] == "task-relative-18"
                and r["action_profile"] == "plug-centric"
                and r["execution_mode"] == "bounded-reference"
            )
            if int(r["seed"]) in SEEDS:
                records.append((tag, r, folder / f'eval_{r["seed"]}.npz'))
        configs[tag] = dict(
            checkpoint=str(path),
            sha256=digest(path),
            perception_sha256=checksum,
            config=state["config"],
            control=control,
            round=num,
            evaluation=str(folder / "evaluation.csv"),
            evaluation_sha256=digest(folder / "evaluation.csv"),
            episodes={str(q): digest(folder / f"eval_{q}.npz") for q in SEEDS},
        )
    return configs, records


def align(tag, r, a):
    n = len(a["action"])
    k = len(a["pose_status"])
    assert int(r["seed"]) == a["seed"] and r["reason"] == a["reason"]
    assert int(r["steps"]) == n == len(a["actor_input"]) and k == n + 1
    assert all(
        len(a[name]) == k for name in ("physics_step", "pose_candidate", "online_pose", "label_pose", "rgb")
    )
    assert (a["pose_status"][:n] == "ok").all() and (
        a["frame_control_pose_source"][:n] == r["control_pose_source"]
    ).all()
    assert a["frame_control_pose_source"][n] == "unused" and np.isfinite(a["label_pose"]).all()
    np.testing.assert_array_equal(a["online_pose"][:n], a["pose_candidate"][:n])
    np.testing.assert_array_equal(a["previous_action"][1:], a["executed_tcp_action"])
    np.testing.assert_array_equal(np.diff(a["physics_step"]), a["substeps"])
    fail = r["reason"].startswith("illegal_")
    assert a["pose_status"][n] == (r["reason"] if fail else "terminal")
    assert np.isnan(a["online_pose"][n]).all()
    proposal = np.isfinite(a["pose_candidate"][n]).all()
    assert proposal == r["reason"].startswith("illegal_update")
    assert a["terminated"][-1] and not a["truncated"][-1] and a["next_value"][-1] == 0
    return dict(
        policy=tag,
        seed=int(r["seed"]),
        control=r["control_pose_source"],
        reason=r["reason"],
        actions=n,
        observations=k,
        last_action_index=n - 1,
        last_input=n - 1,
        last_tick=a["physics_step"][n - 1],
        end_observation=n,
        end_tick=a["physics_step"][n],
        failure_index=n if fail else None,
        last_status=a["pose_status"][n - 1],
        end_status=a["pose_status"][n],
        end_used=False,
        end_online_nan=True,
        proposal_retained=proposal,
        terminated=True,
        truncated=False,
        bootstrap=0.0,
        **vector("last_plug", a["policy_action"][-1]),
        **vector("last_tcp", a["executed_tcp_action"][-1]),
    )


def replay(torch, renderer, enc, dec, a, recorded=True):
    from pose_while_inserting.sequence_pose import advance

    d = {
        k: a[k]
        for k in (
            "observed",
            "available",
            "valid",
            "joint_position_m",
            "reference_m",
            "opening_m",
            "initial_ids",
            "initial_pose",
            "initial_mask",
        )
    }
    low = np.column_stack([a[k] for k in ("arm_q", "tcp_in_fixture", "opening_m", "previous_action")])
    d.update(images=torch.from_numpy(a["rgb"]), low=torch.as_tensor(low, device="cuda", dtype=torch.float32))
    raw, cache, pose, errors = [], {}, None, []
    with dec.head.register_forward_hook(lambda mod, args, out: raw.append(out.cpu().numpy().copy())):
        for t, status in enumerate(a["pose_status"]):
            details = {}
            if recorded and t:
                pose = torch.as_tensor(a["online_pose"][t - 1 : t], device="cuda", dtype=torch.float32)
            prior = pose
            pose, flag = advance(renderer, enc, dec, d, t, prior, cache, enc.cfg.history, details=details)
            if t == 0:
                assert details["id"] == a["init_id"]
            if flag.startswith("illegal_"):
                rejected = prior if flag == "illegal_prior" else pose
                flag += ": " + render(renderer, a, t, rejected[0].cpu().numpy())["reason"]
            assert flag == status, (t, flag, status)
            if pose is not None:
                errors.append(abs(pose[0].cpu().numpy() - a["pose_candidate"][t]))
    # The first observation invokes two K-way refinements. All later calls are single-prior updates.
    assert len(raw) == len(a["pose_status"]) + 1
    errors = np.array(errors)
    return np.stack([r[0] for r in raw[2:]]), dict(
        max_position_um=float(errors[:, :3].max() * 1e6),
        max_quaternion_component=float(errors[:, 3:].max()),
        max_abs=float(errors.max()),
    )


def render(renderer, a, t, p):
    return renderer.render_contact(
        np.asarray(p, dtype=float), a["joint_position_m"][t], a["reference_m"][t], a["valid"][t]
    )


def probe(renderer, a, t, p):
    """Tap the original scalar contact raycast before its first rejection. +inf means no hit."""
    from pose_while_inserting import candidate_00015 as cad

    original = cad.raycast_mesh
    taps = []

    def capture(start, direction, *args, **kwargs):
        result = original(start, direction, *args, **kwargs)
        taps.append(tuple(x.cpu().numpy() for x in (start, direction, result[1])))
        return result

    with patch.object(cad, "raycast_mesh", capture):
        result = render(renderer, a, t, p)
    assert len(taps) == 1, result["reason"]
    start, direction, dist = taps[0]
    ref, valid = a["reference_m"][t], a["valid"][t]
    axial = (dist * renderer.dirs[:, 2]).reshape(valid.shape)
    margin = (axial - cad.CLIP[0]) * 1e6
    depth = np.minimum(ref, axial).astype(np.float32)
    h = np.maximum(ref - np.where(valid, depth, np.nan) - cad.ENVELOPE, 0)
    near = axial < cad.CLIP[0]
    beyond = (h > cad.STANDOFF - cad.CLIP[0]) & valid
    nonfinite = np.isnan(axial) | np.isneginf(axial) | (valid & ~np.isfinite(ref))
    local = np.where(
        nonfinite.any((1, 2)),
        "nonfinite geometry or reference",
        np.where(
            near.any((1, 2)),
            "indentation beyond near plane",
            np.where(beyond.any((1, 2)), "indentation beyond calibrated range", "ok"),
        ),
    )
    assert result["candidate_valid"] == (local == "ok").all()
    return dict(
        **result,
        start=start,
        direction=direction,
        axial=axial,
        margin=margin,
        height=h,
        near=near,
        calibrated=beyond,
        local=local,
        minimum=np.where(np.isfinite(margin), margin, np.inf).min((1, 2)),
    )


def ray64(triangles, start, direction):
    """Independent double-precision ray/triangle check, only for the targeted pixels."""
    a, b, c = triangles.transpose(1, 0, 2)
    e, f = b - a, c - a
    p = np.cross(direction, f)
    det = (p * e).sum(1)
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=det != 0)
    s = start - a
    u = inv * (p * s).sum(1)
    q = np.cross(s, e)
    v = inv * (direction * q).sum(1)
    t = inv * (f * q).sum(1)
    hit = (det != 0) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    return t[hit].min(initial=np.inf)


def frame_probes(renderer, a, t, identity, poses, views, arrays, rays, rows):
    from pose_while_inserting import candidate_00015 as cad
    from pose_while_inserting.contact_masks import geometric_mask

    valid, obs, ref = (a[k][t] for k in ("valid", "observed", "reference_m"))
    key = f'{identity["policy"]}_{identity["seed"]}'
    for name in ("valid", "observed", "rgb", "reference_m", "joint_position_m", "available"):
        arrays[key + "_" + name] = a[name][t]
    for name, p in poses.items():
        v = views[name]
        prefix = key + "_" + name + "_"
        arrays[prefix + "pose"] = p
        arrays[prefix + "depth_m"] = np.where(valid, np.minimum(ref, v["axial"]).astype(np.float32), np.nan)
        for attr in ("axial", "margin", "near", "height", "contact", "calibrated"):
            arrays[prefix + attr] = v[attr]
        # This mask is only for visualizing the surface before the global validity gate.
        arrays[prefix + "support"] = geometric_mask(v["height"], valid)
        for j, side in enumerate(SIDES):
            m = v["margin"][j]
            over = v["near"][j]
            pixels = np.argwhere(over)
            y, x = np.unravel_index(np.where(np.isfinite(m), m, np.inf).argmin(), m.shape)
            assert not renderer._inside_plug(v["start"][j, 0])
            row = dict(
                identity,
                pose=name,
                side=side,
                legal=v["candidate_valid"],
                reason=v["reason"],
                side_reason=v["local"][j],
                near_m=cad.CLIP[0],
                far_m=cad.CLIP[1],
                standoff_m=cad.STANDOFF,
                envelope_m=cad.ENVELOPE,
                height_limit_m=cad.STANDOFF - cad.CLIP[0],
                min_um=m[y, x],
                min_x=x,
                min_y=y,
                n_over=len(pixels),
                xy=json.dumps(pixels[:, ::-1].tolist()),
                n_valid_over=(over & valid[j]).sum(),
                n_observed_over=(over & obs[j]).sum(),
                n_calibrated_over=v["calibrated"][j].sum(),
                n_valid=valid[j].sum(),
                n_invalid_ref=(~np.isfinite(ref[j]) & valid[j]).sum(),
                n_no_hit=np.isposinf(m).sum(),
                n_nan=np.isnan(m).sum(),
                n_neg_inf=np.isneginf(m).sum(),
                pinhole_inside=False,
                **error(p, poses["gt"]),
            )
            rows.append(row)
            # Check all offending pixels and the minimum ray even for legal poses.
            for yy, xx in pixels.tolist() or [(y, x)]:
                i = yy * cad.WIDTH + xx
                start, direction = (v[k][j, i].astype(float) for k in ("start", "direction"))
                hit = ray64(renderer.triangles.astype(np.float32).astype(float), start, direction)
                independent = (hit * renderer.dirs[i, 2] - cad.CLIP[0]) * 1e6
                rays.append(
                    dict(
                        identity,
                        pose=name,
                        side=side,
                        x=xx,
                        y=yy,
                        valid=valid[j, yy, xx],
                        observed=obs[j, yy, xx],
                        warp_um=m[yy, xx],
                        double_um=independent,
                        difference_um=independent - m[yy, xx],
                    )
                )


def contributions(renderer, a, t, identity, start, end, scope):
    """Allocate the change of the right minimum across all orders of the six endpoint deltas."""
    from math import comb
    from scipy.spatial.transform import Rotation

    d = change(end, start)
    minimum = []
    for mask in range(64):
        step = d * [(mask >> k) & 1 for k in range(6)]
        q = (Rotation.from_rotvec(step[3:]) * rot(start)).as_quat()
        pose = np.r_[start[:3] + step[:3], np.roll(q, 1)]
        if mask in (0, 63):
            pose = start if mask == 0 else end
        minimum.append(probe(renderer, a, t, pose)["minimum"][1])
    shares = []
    for k in range(6):
        bit = 1 << k
        shares.append(
            sum((minimum[s | bit] - minimum[s]) / (6 * comb(5, s.bit_count())) for s in range(64) if not s & bit)
        )
    assert np.isclose(sum(shares), minimum[-1] - minimum[0])
    return dict(
        identity,
        scope=scope,
        start_um=minimum[0],
        end_um=minimum[-1],
        **vector("delta_mm_deg", d * np.r_[[1000] * 3, [180 / np.pi] * 3]),
        **vector("share_um", shares),
        **vector("only_axis_margin_um", [minimum[1 << k] for k in range(6)]),
        **vector("without_axis_margin_um", [minimum[63 ^ (1 << k)] for k in range(6)]),
    )


def metrics(renderer, dec, a, tag, seed, raw, arrays, tables):
    from pose_while_inserting.contact_masks import compare_masks
    from pose_while_inserting.grasp_00015 import GRIP_Z

    gt = a["label_pose"].astype(float)
    predicted = a["pose_candidate"].astype(float)
    post, prior, diff = None, None, None
    n = len(a["action"])
    identity = dict(policy=tag, seed=seed)
    extent = n + int(raw is not None)
    history = []
    scale = np.array([dec.cfg.s_p] * 3 + [dec.cfg.s_R] * 3)
    for t in range(extent):
        last = post
        post = probe(renderer, a, t, predicted[t])
        assert post["candidate_valid"] == (t < n)
        if t and raw is not None:
            prior = probe(renderer, a, t, predicted[t - 1])
            assert prior["candidate_valid"]
        if raw is None:
            history.append(post["minimum"])
            continue
        truth = probe(renderer, a, t, gt[t])
        actual = compare_masks(
            a["observed"][t],
            truth["contact"],
            a["valid"][t],
            a["available"][t],
            truth["candidate_valid"],
            return_channels=False,
        )
        ref = a["reference_error"][t]
        obs = a["observed"][t]
        info = dict(
            identity,
            t=t,
            tick=a["physics_step"][t],
            elapsed_s=(a["physics_step"][t] - a["physics_step"][0]) / 240,
            status=a["pose_status"][t],
            action_executed=t < n,
            gt_legal=truth["candidate_valid"],
            gt_reason=truth["reason"],
            gt_mask_cost=actual["cost"],
            **vector("gt_dice", actual["dice"], SIDES),
            **vector("gt_area", truth["contact"].sum((1, 2)), SIDES),
            opening_mm=a["opening_m"][t] * 1000,
            **error(predicted[t], gt[t]),
            **vector("jaw_mm", a["joint_position_m"][t] * 1000, SIDES),
            **vector("reference", ref),
            **vector("gt", gt[t], "xyzWXYZ"),
            **vector("proposal", predicted[t], "xyzWXYZ"),
            **vector("post_um", post["minimum"], SIDES),
            **vector("gt_um", truth["minimum"], SIDES),
        )
        history.append(post["minimum"])
        if t < n:
            info.update(**vector("plug", a["policy_action"][t]), **vector("tcp", a["executed_tcp_action"][t]))
        if t:
            gmove = change(gt[t], gt[t - 1])
            update = change(predicted[t], predicted[t - 1])
            previous = predicted[t - 1]
            required = change(gt[t], previous) / scale
            comparison = compare_masks(obs, prior["contact"], a["valid"][t], a["available"][t], True)
            delta = comparison["channels"][:, 2]
            moved = change(gt[t], gt[0])
            grip = lambda p: p[:3] + rot(p).apply([0.0, 0.0, GRIP_Z])
            info.update(
                **vector("prior", previous, "xyzWXYZ"),
                **vector("prior_um", prior["minimum"], SIDES),
                **vector("gt_motion", gmove),
                **vector("raw", raw[t - 1]),
                **vector("needed", required),
                **vector("update", update),
                **vector("gt_from_first", moved),
                **vector("jaw_change_um", np.diff(a["joint_position_m"][t - 1 : t + 1], axis=0)[0] * 1e6, SIDES),
                **vector("jaw_effect_um", prior["minimum"] - last["minimum"], SIDES),
                **vector("update_effect_um", post["minimum"] - prior["minimum"], SIDES),
                **vector("dice", comparison["dice"], SIDES),
                **vector("boundary_px", comparison["boundary_px"], SIDES),
                **vector("obs_area", obs.sum((1, 2)), SIDES),
                **vector("prior_area", prior["contact"].sum((1, 2)), SIDES),
                **vector("diff_area", np.count_nonzero(delta, axis=(1, 2)), SIDES),
                opening_change_um=(float(a["opening_m"][t]) - a["opening_m"][t - 1]) * 1e6,
                gt_move_um=np.linalg.norm(gmove[:3]) * 1e6,
                gt_move_deg=np.rad2deg(np.linalg.norm(gmove[3:])),
                gt_total_um=np.linalg.norm(moved[:3]) * 1e6,
                gt_total_deg=np.rad2deg(np.linalg.norm(moved[3:])),
                grasp_point_change_um=np.linalg.norm(grip(gt[t]) - grip(gt[0])) * 1e6,
                mask_cost=comparison["cost"],
                diff_change_px=None if diff is None else (diff != delta).sum(),
                obs_change_px=(obs != a["observed"][t - 1]).sum(),
                previous_action_index=t - 1,
                **{k: a[k][t - 1] for k in ("lip_N", "net_N", "hand_N", "height_dist_m", "substeps")},
                **vector("last_tcp", a["previous_action"][t]),
            )
            diff = delta
        tables["window_metrics"].append(info)
    margins = np.asarray(history)
    low_tick = int(np.argmin(margins[:n, 1]))
    steps = np.array([change(predicted[i], predicted[i - 1]) for i in range(1, extent)])
    desired = np.array([change(gt[i], predicted[i - 1]) for i in range(1, extent)])
    tables["trajectory"].append(
        dict(
            identity,
            updates=len(steps),
            negative_Rx=(steps[:, 3] < 0).sum(),
            wanted_positive_Rx=(desired[:, 3] > 0).sum(),
            total_Rx_deg=np.rad2deg(steps[:, 3].sum()),
            reason=str(a["reason"]),
            actions=n,
            first_R_um=margins[0, 1],
            min_accepted_R_um=margins[low_tick, 1],
            min_accepted_R_t=low_tick,
            last_accepted_R_um=margins[n - 1, 1],
            last_accepted_L_um=margins[n - 1, 0],
            **error(predicted[n - 1], gt[n - 1]),
        )
    )
    if raw is None:
        return
    poses = dict(gt=gt[n], prior=predicted[n - 1], proposal=predicted[n])
    views = dict(gt=truth, prior=prior, proposal=post)
    assert "illegal_update: " + post["reason"] == a["reason"]
    frame_probes(renderer, a, n, identity, poses, views, arrays, tables["numeric"], tables["failure_frames"])
    for scope, start in [("last", predicted[n - 1]), ("since_first", predicted[0])]:
        tables["axis"].append(contributions(renderer, a, n, identity, start, predicted[n], scope))


def run(out):
    from collections import defaultdict
    import torch
    from pose_while_inserting import joint_ppo as j
    from pose_while_inserting import candidate_00015 as cad

    m = load_manifest()
    configs, records = check_sources(torch, m)
    weights = torch.load(SOURCE, map_location="cpu", weights_only=True)
    _, enc, dec = j.load_model(j.DIRECTORY, "stability_temporal_best.pt", "cuda")
    for name, model in (("encoder", enc), ("decoder", dec)):
        model.load_state_dict(weights[name])
        model.eval().requires_grad_(False)
    renderer = cad.CandidateRenderer("cuda")
    tables = defaultdict(list)
    arrays = dict(sensor_zero=renderer.zero, sensor_axes=renderer.axes, dirs=renderer.dirs)
    manifest = dict(
        base_manifest=m,
        manifest_sha256=digest(ROOT / "manifest.json"),
        policies=configs,
        seeds=SEEDS,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        dtype=str(next(dec.parameters()).dtype),
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        mha_fastpath=torch.backends.mha.get_fastpath_enabled(),
        history=enc.cfg.history,
        scale_m=dec.cfg.s_p,
        scale_rad=dec.cfg.s_R,
        batch="one frame, archived initial Top-8, two refinements, single hypothesis thereafter",
        clip_m=cad.CLIP,
        standoff_m=cad.STANDOFF,
        envelope_m=cad.ENVELOPE,
        contact_m=cad.CONTACT_M,
        units="poses TCP m,wxyz; rotations left Log in rad; raw/needed normalized; axial/depth/height m; margin um; xy column,row zero-based",
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with torch.no_grad():
        for tag, r, path in records:
            with np.load(path) as data:
                a = {k: data[k] for k in data.files if k != "label_sdf_m"}
            row = align(tag, r, a)
            tables["alignment"].append(row)
            if row["control"] == "gt":
                continue
            raw = None
            if row["proposal_retained"]:
                # Independent autonomous pass followed by a check using only logged accepted priors.
                for recorded in (False, True):
                    raw, err = replay(torch, renderer, enc, dec, a, recorded)
                    print("REPLAY", tag, row["seed"], recorded, err, flush=True)
                    tables["replay"].append(
                        dict(
                            policy=tag,
                            seed=row["seed"],
                            recorded_prior=recorded,
                            frames=row["observations"],
                            init_id=int(a["init_id"]),
                            status_exact=True,
                            **err,
                        )
                    )
                    if recorded:
                        assert err["max_abs"] == 0
            metrics(renderer, dec, a, tag, row["seed"], raw, arrays, tables)
            print("CHECKED", tag, row["seed"], row["reason"], flush=True)
    for key, rows in tables.items():
        write(out / (key + ".csv"), rows)
    np.savez_compressed(out / "render_probes.npz", **arrays)
    report(out, tables, arrays)


def figures(out, name, series, maps):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axs = plt.subplots(2, 6, figsize=(16, 4.7), layout="constrained")
    poses = ("gt", "prior", "proposal")
    for j, side in enumerate(SIDES):
        ax = axs[j]
        ax[0].imshow(maps[name + "_rgb"][j])
        ax[0].set_ylabel(side)
        ax[0].set_title("Observed RGB")
        ax[1].imshow(maps[name + "_observed"][j], cmap="gray", vmin=0, vmax=1)
        ax[1].set_title("RGB support")
        for k, key in enumerate(poses):
            x = ax[k + 2]
            margin = maps[name + "_" + key + "_margin"][j]
            img = x.imshow(margin, cmap="viridis", vmin=0, vmax=700, interpolation="nearest")
            x.set_title(f"{key}   min {margin.min():.2f} µm")
            over = maps[name + "_" + key + "_near"][j]
            y, u = np.where(over)
            if len(u):
                x.scatter(u, y, facecolors="none", edgecolors="red", s=45)
        # Location in the original raster, without changing the global margin scale.
        y0, x0 = np.unravel_index(margin.argmin(), margin.shape)
        ax[5].imshow(margin, cmap="viridis", vmin=0, vmax=700, interpolation="nearest")
        ax[5].scatter(u, y, c="red", s=15, marker="s")
        ax[5].set(xlim=(x0 - 11, x0 + 11), ylim=(y0 + 6, y0 - 6), title=f"Proposal   {len(u)} below near")
        for x in ax[:5]:
            x.set_xticks([])
            x.set_yticks([])
    fig.colorbar(
        img,
        ax=axs[:, 2:].ravel(),
        orientation="horizontal",
        shrink=0.65,
        label="Axial margin (µm), no hit white, red markers below zero",
    )
    fig.suptitle(f"{name}    failure observation {len(series)-1}    |    Same measured jaws for all three poses")
    fig.savefig(out / (name + "_render.png"), dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(12, 10), layout="constrained")
    for row, (label, curves) in enumerate(
        [
            (
                "Right margin (µm)",
                [("gt_um_R", "GT", 1), ("prior_um_R", "Prior", 1), ("post_um_R", "Proposal", 1)],
            ),
            ("Right margin change (µm)", [("jaw_effect_um_R", "Jaws", 1), ("update_effect_um_R", "Update", 1)]),
            ("TCP Rx (degrees)", [("needed_rx", "Required", 1), ("raw_rx", "Decoder", 1)]),
            (
                "Left support (pixels)",
                [("obs_area_L", "Observed", 1), ("gt_area_L", "GT CAD", 1), ("prior_area_L", "Prior CAD", 1)],
            ),
        ]
    ):
        for j, ax in enumerate(axes[row]):
            for key, title, scale in curves:
                vals = [float(r[key]) * scale if r.get(key) is not None else np.nan for r in series]
                ax.plot(range(len(vals)), vals, label=title, lw=1.5, marker="." if j else None)
            ax.axhline(0, color=".3", ls=":", lw=0.8)
            if j:
                ax.set_xlim(len(series) - 21, len(series) - 1)
                if row == 0:
                    ax.set_ylim(-10, 160)
            else:
                ax.set_ylabel(label)
                ax.legend(fontsize=8)
            ax.grid(alpha=0.17)
            if row == 0:
                ax.set_title("Last 20 updates (margin detail)" if j else "Full trajectory")
            if row == 3:
                ax.set_xlabel("Observation index (last proposal unused)")
    fig.suptitle(name + "    |    Right-sensor margin and signed update history")
    fig.savefig(out / (name + "_history.png"), dpi=140)
    plt.close(fig)


def report(out, tables, arrays):
    lines = [
        "# 在线跟踪近裁面审计",
        "",
        "仅复查 6 种条件 × 4 个开发回归 seed。每个物理闭环保留自己的 GT。帧号从 0 开始，失败观测 n 在第 n 个动作之后，没有动作 n。物理步为各自进程的原始索引，不能跨策略对齐物理状态。",
        "",
        "## 同帧复检",
        "",
        "下表均为右侧最小轴向余量（µm）。左侧和逐像素坐标见 failure_frames.csv。先验指上一帧已接受位姿在失败帧重检。保留代价为其相对当帧 GT 的误差。",
        "",
        "|策略和 seed|n|GT|先验|提案|越界像素 / 有效 / 实测接触|先验误差 mm / °|",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    notes = []
    for row in tables["alignment"]:
        if not row["proposal_retained"]:
            continue
        name = f'{row["policy"]}_{row["seed"]}'

        def subset(k):
            return [v for v in tables[k] if v["policy"] == row["policy"] and v["seed"] == row["seed"]]

        series = subset("window_metrics")
        gt, prev, new = [v for v in subset("failure_frames") if v["side"] == "R"]
        axes, cumulative = subset("axis")
        assert gt["legal"] and prev["legal"] and not new["legal"]
        assert new["n_over"] == new["n_valid_over"] == new["n_observed_over"] > 0
        assert all(v["n_over"] == 0 for v in subset("failure_frames") if v["side"] == "L")
        n = row["actions"]
        lines.append(
            f'|{name}|{n}|{gt["min_um"]:.3f}|{prev["min_um"]:.3f}|{new["min_um"]:.3f}|'
            f'{new["n_over"]} / {new["n_valid_over"]} / {new["n_observed_over"]}|{prev["err_mm"]:.3f} / {prev["err_deg"]:.3f}|'
        )
        last = series[-1]
        tail = series[-20:]
        jaw, update = [sum(x[k] for x in tail) for k in ("jaw_effect_um_R", "update_effect_um_R")]
        assert np.isclose(jaw + update, last["post_um_R"] - series[-21]["post_um_R"])
        wrong = sum(x["raw_rx"] * x["needed_rx"] < 0 for x in tail)
        negative = sum(x["raw_rx"] < 0 for x in series[1:])
        start = 1 + max((r["t"] for r in series[1:] if r["needed_rx"] <= 0 or r["raw_rx"] >= 0), default=0)
        lowest = min(series[1:], key=lambda r: r["jaw_effect_um_R"])
        notes.extend(
            [
                "",
                f"### {name}",
                "",
                f'最后动作输入 {n-1}（物理步 {row["last_tick"]}），失败观测 {n}（物理步 {row["end_tick"]}）。'
                f'终止原因为 {row["reason"]}，terminated=True，truncated=False，bootstrap 为零。右侧越界坐标 (x,y) 为 {new["xy"]}。',
                f'右余量从首帧 {series[0]["post_um_R"]:.2f} 到帧 {n-20} 的 {series[-21]["post_um_R"]:.2f} µm。最后 20 步按先换夹爪再更新位姿分解，'
                f'夹爪贡献 {jaw:+.2f} µm，更新贡献 {update:+.2f} µm。末步两者分别为 {last["jaw_effect_um_R"]:+.3f} 和 {last["update_effect_um_R"]:+.3f} µm。',
                f'全程负 Rx 更新 {negative}/{n}，末 20 步 Rx 逆向 {wrong}/20。最后一步需要 Rx {last["needed_rx"]:+.5f}°，实际 {last["raw_rx"]:+.5f}°。'
                f'最后一步 Rx、Rz 对右余量的分摊为 {axes["share_um_rx"]:+.3f}、{axes["share_um_rz"]:+.3f} µm。仅去掉末步 Rx 的几何复检余量 {axes["without_axis_margin_um_rx"]:+.3f} µm。',
                f'从帧 {start} 至结束连续需要正 Rx，输出均为负。末步 Rz 需 {last["needed_rz"]:+.5f}°，输出 {last["raw_rz"]:+.5f}°。'
                f'固定失败帧夹爪，首帧到提案的端点变化中，Rx、Y、Rz 分别贡献 {cumulative["share_um_rx"]:+.2f}、{cumulative["share_um_y"]:+.2f}、{cumulative["share_um_rz"]:+.2f} µm。'
                f'预测 Z 变化 {cumulative["delta_mm_deg_z"]:+.3f} mm，对余量贡献 {cumulative["share_um_z"]:+.2f} µm。'
                f'沿实际时序，夹爪累计直接贡献 {sum(x["jaw_effect_um_R"] for x in series[1:]):+.2f} µm，单帧最负贡献为帧 {lowest["t"]} 的 {lowest["jaw_effect_um_R"]:+.2f} µm。',
                f'GT 自首帧的 CAD 原点位移 {last["gt_total_um"]:.1f} µm，旋转 {last["gt_total_deg"]:.3f}°。末步开度变化 {last["opening_change_um"]:+.3f} µm，GT 原点移动 {last["gt_move_um"]:.2f} µm。'
                f'左侧接触像素（观测、GT CAD、先验 CAD）为 {int(last["obs_area_L"])}、{int(last["gt_area_L"])}、{int(last["prior_area_L"])}。',
                f"![同帧复检]({name}_render.png)",
                f"![更新过程]({name}_history.png)",
            ]
        )
        figures(out, name, series, arrays)
    worst = max(abs(v["difference_um"]) for v in tables["numeric"])
    drift = max(r["max_position_um"] for r in tables["replay"])
    lines.extend(
        [
            "",
            "## 逐回合结果",
            "",
            "只有 source_gt 用真值控制。其余均在线预测，分支后缀表示训练时的控制来源。两次重复中两支成功数分别同为 12/16、13/16，第一组成功集合不同，第二组相同。以下仅列指定四个回归 seed 和实际动作数。",
            "",
            "|策略|" + "|".join(map(str, SEEDS)) + "|",
            "|---|---|---|---|---|",
        ]
    )
    for policy in dict.fromkeys(r["policy"] for r in tables["alignment"]):
        rows = {r["seed"]: r for r in tables["alignment"] if r["policy"] == policy}
        lines.append(
            "|"
            + policy
            + "|"
            + "|".join(f'{rows[s]["reason"].split(":")[0]} {rows[s]["actions"]}' for s in SEEDS)
            + "|"
        )
    lines.extend(
        [
            "",
            "## 证据与边界",
            "",
            "已证实五次失跟均是新提案越过右侧近裁面。GT 与复检先验均合法。越界发生在有效接触区，原全图检查先返回，后续标定超限只作独立复算。+inf 表示射线未命中。"
            f"对最小值及所有越界射线，以相同 float32 光线和网格独立作双精度三角形求交，最大差 {worst:.5f} µm。没有证据将越界归因于无效边缘像素或浮点翻号。",
            "两例源策略均已持续多帧朝错误方向旋转。1971437 的右余量在第 117 帧回到 302.54 µm，此后持续消耗，期间也有回升。"
            "成功的源预测 1971436 同样有 253/254 次负 Rx 更新，右侧已接受估计最小余量仍为 301.95 µm。负 Rx 的频率不能单独预测失跟，必须结合抓姿、其他轴的抵消和实际余量。",
            "位姿更新是末段主因，真实运动与开度会改变观测和余量。先验左侧接触消失而实测仍有接触，支持追踪已偏离观测。仅凭本回放不能证明图像失配是漂移起因，或确定是哪一网络层造成。",
            "仅在当帧可以拒绝非法提案并保留已复检的上一估计。两个源回合先验均已偏离 GT 超过 2.7 mm，不能保证下一帧合法，更无法推断成功。"
            "下一步只验证一次拒绝机制。固定源权重，在两个源失败回归 seed 各跑一次，单回合仅允许一次复检合法后的拒绝，下一帧仍用原跟踪，再失效按原规则停止。记录存活步数、再次越界、滑移和自然末帧 inserted。未执行此验证，若迅速复发再单独研究重检。",
            "",
            "## 方法与复现",
            "",
            f"归档 Top-8 起步的自主回放与原状态和终止原因一致，最大平移分量差 {drift:.6f} µm。归档先验逐步回放的提案逐项相同，raw 来自这一回放的 head hook。只传感知白名单，不传 GT。"
            "两者均按时间顺序使用真实历史，首帧两次精化，后续单次更新，不重新运行检索。设备和精度见 manifest.json。",
            "原汇总只含前 n 个动作输入，alignment.csv 另核对第 n 帧 online_pose 为空、pose_candidate 完整、上个动作的实发 TCP 和步号。"
            "近裁面为 14.5 mm，先在全图判断轴向深度。参考深度扣除 0.5 mm 包络后的压入量上限为 0.5 mm，仅在 valid 判断。"
            "failure_frames.csv 的 legal 和 reason 是整个位姿的原判定，side_reason 是同规则逐侧复算。非法候选的 contact 为原接口空掩码，support 为独立显示的判定前几何掩码。",
            "window_metrics.csv 覆盖五个失败回合全程。GT、先验、提案按 TCP 系 m 和 wxyz 存储。update、gt_motion 的单位是 m 和 rad，旋转为左乘 Log。raw 和 needed 的单位为 1 mm、1°。"
            "载荷和 last_tcp 对应进入该帧的动作，plug 和 tcp 对应该帧发出的动作。失效帧无新动作。没有逐帧手指力和实测原始深度，无法用归档还原这些量。NPZ 深度为原 CAD 针孔射线轴向深度，另存参考和掩码。",
            "axis.csv 固定失败帧条件，对六维增量所有子集重渲染，以六轴加入顺序的平均边际贡献分摊右侧最小余量变化。last 从上一估计出发，since_first 从首帧预测出发，后者是端点分解。仅为几何敏感性，不是物理动作干预。"
            "trajectory.csv 比较各策略独立轨迹。所有 seed 仅作为开发回归集。",
            "",
            "在项目根目录 pose2insert 环境运行 `python scripts/tracking_near_plane_audit.py --output /tmp/near-plane-replay`，指定未使用目录。",
            *notes,
        ]
    )
    (out / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        enable_cameras=True,
        device="cuda",
        kit_args="--/persistent/isaac/asset_root/cloud=" + str(ROOT.parent.parent / "official"),
    ).app
    try:
        run(args.output)
    finally:
        app.close()
