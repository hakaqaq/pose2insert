"""Paired offline calibration, archived frozen-B pose replay and frozen 18D action comparison."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from bridge_exploration import write
from frozen_pose_source import AXES, ROOT, SEEDS, columns, mapping, policy, poses, rot, table, xyz_rot

CACHE = ROOT.parent.parent
OUT = ROOT / "grasp-prior-hybrid-ablation-v1"
ARCH = ROOT / "decoder-root-cause-v2"
CKPT = ROOT / "round_10.pt"
POSE_METRICS = ("mm", "xy_mm", "abs_z_mm", "deg", "ADD", "ADDS", "xy_ok", "z_ok", "rot_ok", "strict")
PAIRS = ("AB", "BC", "CD", "CE", "BE")
TOL = 1e-6


def mean_pose(hs):
    from scipy.spatial.transform import Rotation

    rotations = rot(hs)
    mean = rotations.mean()
    for _ in range(50):
        step = (rotations * mean.inv()).as_rotvec().mean(0)
        if np.linalg.norm(step) < 1e-13:
            break
        mean = Rotation.from_rotvec(step) * mean
    assert np.linalg.norm((rotations * mean.inv()).as_rotvec().mean(0)) < 1e-12
    return np.r_[hs[:, :3].mean(0), np.roll(mean.as_quat(), 1)]


def calibration(nom):
    hs, idx = [], []
    for src in ("frames", "expanded_raw"):
        with np.load(CACHE / "first-pose" / (src + ".npz")) as f:
            use = f["split"] == "train"
            assert f["reset"][use].all() and np.all(f["history_valid"][use].sum(1) == 1)
            hs.extend(f["label_pose"][use].astype(float))
            idx.extend(map(int, f["episode"][use]))
    assert idx == [*range(12), *range(16, 52)]
    hs = np.stack(hs)
    cal = mean_pose(hs)
    (OUT / "calibration.json").write_text(
        json.dumps(
            {
                "train_episodes": idx,
                "nominal_wxyz_m": nom.tolist(),
                "calibrated_wxyz_m": cal.tolist(),
                "order": "tx ty tz qw qx qy qz",
                "rule": "one stable first frame per train episode; arithmetic translation and intrinsic SO(3) mean",
            },
            indent=2,
        )
    )
    return idx, hs, cal


def estimates(nom, cal, h):
    return {"A": nom, "B": cal, "C": h, "D": np.r_[h[:3], nom[3:]], "E": np.r_[h[:3], cal[3:]]}


def error(h, g):
    return np.r_[(h[:3] - g[:3]) * 1000, (rot(h) * rot(g).inv()).as_rotvec(degrees=True)]


def model_points():
    import trimesh
    from scipy.spatial import cKDTree

    mesh = trimesh.load(CACHE / "official/Isaac/IsaacLab/AutoMate/00015/plug.obj", process=False)
    mesh.apply_scale(1000)
    rng = np.random.default_rng(9217)
    tri = mesh.triangles[rng.choice(len(mesh.faces), 16384, p=mesh.area_faces / mesh.area)]
    u, v = rng.random((2, len(tri)))
    s = np.sqrt(u)
    x = tri[:, 0] * (1 - s[:, None]) + tri[:, 1] * (s * (1 - v))[:, None] + tri[:, 2] * (s * v)[:, None]
    np.savez_compressed(OUT / "cad_points.npz", xyz_mm=x)
    return x, cKDTree(x)


def measure(h, g, tcp, surface):
    e = error(h, g)
    ef = rot(tcp).apply(e.reshape(2, 3)).ravel()
    x, tree = surface
    # Separate translation and rotation at every corresponding surface point in GT Plug axes.
    translation = rot(g).inv().apply(e[:3])
    rotation_offset = (rot(g).inv() * rot(h)).apply(x) - x
    pred = x + translation + rotation_offset
    cross_mm2 = 2 * translation @ rotation_offset.mean(0)
    rot_mm2 = np.square(rotation_offset).sum(1).mean()
    trans_mm2 = translation @ translation
    xy = np.linalg.norm(ef[:2])
    z = abs(ef[2])
    deg = np.linalg.norm(e[3:])
    return dict(
        **columns("tcp", e),
        **columns("fixture", ef),
        mm=np.linalg.norm(e[:3]),
        xy_mm=xy,
        abs_z_mm=z,
        deg=deg,
        ADD=np.linalg.norm(pred - x, axis=1).mean(),
        ADDS=tree.query(pred)[0].mean(),
        surface_rotation_mm2=rot_mm2,
        surface_translation_mm2=trans_mm2,
        surface_cross_mm2=cross_mm2,
        xy_ok=int(xy < 0.15),
        z_ok=int(z < 0.2),
        rot_ok=int(deg < 0.25),
        strict=int(xy < 0.15 and z < 0.2 and deg < 0.25),
    )


def increment(h, raw):
    from pose_while_inserting.first_frame_pose import Config, update_pose

    return (
        update_pose(
            torch.as_tensor(h, dtype=torch.float32, device="cuda").reshape(1, 7),
            torch.as_tensor(raw, dtype=torch.float32, device="cuda").reshape(1, 6),
            Config(),
        )[0]
        .cpu()
        .numpy()
    )


def frozen_firsts(lib):
    """Use recorded observation-only endpoint costs and raw head outputs. No label inputs."""
    candidates = defaultdict(list)
    for row in table(ARCH / "candidates.csv"):
        if (
            row["model"] == "B"
            and row["kind"] == "coarse"
            and row["turn"] == "2"
            and row["legal"] == "True"
        ):
            candidates[row["dataset"], int(row["episode"])].append(row)
    with np.load(ARCH / "final_residuals.npz") as a:
        use = (a["model"] == "B") & (a["kind"] == "coarse")
        raw = dict(
            zip(
                zip(a["dataset"][use], a["episode"][use], a["candidate"][use], a["turn"][use]),
                np.stack([a["raw_" + ax][use] for ax in AXES], axis=1),
            )
        )
    predictions = {}
    for (ds, i), ls in candidates.items():
        winner = min(ls, key=lambda r: float(r["rgb_cost"]))
        j = int(winner["candidate"])
        assert winner["rgb_selected"] == "True"
        h = lib[j]
        for t in (1, 2):
            h = increment(h, raw[ds, i, j, t])
        if ds == "bridge_predicted":
            with np.load(ROOT / "rgb-consistent-retrieval-v1" / f"{i}.npz") as f:
                slot = f["geometry_end_rgb"].argmin()
                assert int(f["geometry_ids"][slot]) == j
                np.testing.assert_allclose(h, f["geometry_path"][-1, slot], atol=1e-7, rtol=0)
        predictions[ds, i] = h.astype(float)
    return predictions


def rel(h, h0):
    """T0^-1 Tt. Translation in starting Plug axes, rotation as a proper group element."""
    return rot(h0).inv().apply(h[:3] - h0[:3]) * 1000, rot(h0).inv() * rot(h)


def motion(h, g, h0, g0, prev, prevgt):
    dp, dR = rel(h, h0)
    tp, tR = rel(g, g0)
    diff = tR.inv().apply(dp - tp)
    dr = tR.inv() * dR
    sp, sR = rel(h, prev)
    gp, gR = rel(g, prevgt)
    return dict(
        **columns("est_motion", np.r_[dp, dR.as_rotvec(degrees=True)]),
        **columns("true_motion", np.r_[tp, tR.as_rotvec(degrees=True)]),
        est_drift_mm=np.linalg.norm(dp),
        est_drift_deg=np.degrees(dR.magnitude()),
        true_drift_mm=np.linalg.norm(tp),
        true_drift_deg=np.degrees(tR.magnitude()),
        extra_motion_mm=np.linalg.norm(diff),
        extra_motion_deg=np.degrees(dr.magnitude()),
        step_mm=np.linalg.norm(sp),
        step_deg=np.degrees(sR.magnitude()),
        step_error_mm=np.linalg.norm(sp - gp),
        step_error_deg=np.degrees((gR.inv() * sR).magnitude()),
    )


def action_rows(actor, low, ref, gt, hyp, tcp, meta, check=None):
    from pose_while_inserting.ppo_env import ACTION_M, ACTION_RAD, Task
    from scipy.spatial.transform import Rotation

    outputs = {k: policy(actor, low, ref, v) for k, v in {"GT": gt, **hyp}.items()}
    gi, gm = outputs["GT"]
    ga = np.tanh(gm)
    rows = []
    for j, key in enumerate(meta):
        r = ref[j].cpu().numpy()
        base_p = tcp[j, :3] + r[:3] * Task.carry_m
        base_r = Rotation.from_rotvec(r[3:] * Task.carry_rad) * rot(tcp[j])
        arm = base_r.apply(gt[j, :3])
        gx, _, gp, gr = mapping(ga[j], arm, base_p, base_r)
        plug_xyz_mm, plug_rot = xyz_rot(tcp[j], gt[j])
        if check is not None:
            np.testing.assert_allclose(gi[j], check["actor_input"][j], atol=5e-5)
            np.testing.assert_allclose(gm[j], check["pre"][j], atol=3e-5)
            np.testing.assert_allclose(gx, check["executed_tcp_action"][j], atol=4e-6)
            np.testing.assert_allclose(gp, check["tcp_target_F"][j, :3], atol=1e-7)
            assert (gr * rot(check["tcp_target_F"][j]).inv()).magnitude() < 1e-6
        for name, (inp, mu) in outputs.items():
            h = gt[j] if name == "GT" else hyp[name][j]
            a = np.tanh(mu[j])
            lever = base_r.apply(h[:3])
            ex, alpha, p, ori = mapping(a, lever, base_p, base_r)
            _, _, mx, mr = mapping(a, arm, base_p, base_r)
            dx = inp[j] - gi[j]
            np.testing.assert_array_equal(dx[6:], 0)
            row = dict(
                **key,
                method=name,
                mean_l2=np.linalg.norm(mu[j] - gm[j]),
                action_l2=np.linalg.norm(a - ga[j]),
                target_um=1e6 * np.linalg.norm(p - gp),
                target_deg=np.degrees((ori * gr.inv()).magnitude()),
                action_only_um=1e6 * np.linalg.norm(mx - gp),
                action_only_deg=np.degrees((mr * gr.inv()).magnitude()),
                lever_only_um=1e6 * np.linalg.norm(p - mx),
                lever_only_deg=np.degrees((ori * mr.inv()).magnitude()),
                alpha=alpha,
            )
            row.update({f"input_delta_{n}": v for n, v in enumerate(dx)})
            row.update(
                **columns("mu", mu[j]),
                **columns("mu_delta", mu[j] - gm[j]),
                **columns("action", a),
                **columns("action_delta", a - ga[j]),
                **columns("executed_tcp", ex),
                **columns("target_delta", np.r_[1e6 * (p - gp), (ori * gr.inv()).as_rotvec(degrees=True)]),
            )
            for group, sl, scale, dead in (
                ("xy", slice(0, 2), 1e6 * ACTION_M, 1.0),
                ("rot", slice(3, 6), np.degrees(ACTION_RAD), 0.001),
            ):
                v = a[sl] * scale
                w = ga[j, sl] * scale
                row[group + "_active"] = int(np.linalg.norm(w) > dead)
                row[group + "_agree"] = int(
                    np.linalg.norm(w) > dead and np.linalg.norm(v) > dead and v @ w > 0
                )
            for n, ax in enumerate(AXES):
                thresh = 1 / (1e6 * ACTION_M) if n < 3 else 0.001 / np.degrees(ACTION_RAD)
                row[ax + "_resolved"] = int(abs(ga[j, n]) > thresh)
                row[ax + "_match"] = int(
                    abs(ga[j, n]) > thresh and abs(a[n]) > thresh and ga[j, n] * a[n] > 0
                )
            row["both_active"] = row["xy_active"] * row["rot_active"]
            row["both_agree"] = row["xy_agree"] * row["rot_agree"]
            # Raw Plug command, evaluated against the same measured assembly error.
            new_xy = plug_xyz_mm[:2] + 1000 * ACTION_M * a[:2]
            new_rot = Rotation.from_rotvec(ACTION_RAD * a[3:]) * plug_rot
            row["xy_in_um"] = 1000 * (np.linalg.norm(plug_xyz_mm[:2]) - np.linalg.norm(new_xy))
            row["rot_in_deg"] = np.degrees(plug_rot.magnitude() - new_rot.magnitude())
            row["both_in"] = int(row["xy_in_um"] > 1 and row["rot_in_deg"] > 0.001)
            rows.append(row)
    return rows


def summarize(rows, keys, metrics):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, q in groups.items():
        base = dict(zip(keys, key))
        for metric in metrics:
            v = np.asarray([r[metric] for r in q], float)
            out.append(
                dict(
                    **base,
                    metric=metric,
                    n=len(v),
                    mean=v.mean(),
                    sd=v.std(),
                    median=np.median(v),
                    p90=np.quantile(v, 0.9),
                    maximum=v.max(),
                    minimum=v.min(),
                )
            )
    return out


def paired(rows, metrics):
    groups = defaultdict(dict)
    for r in rows:
        groups[r["set"], r["seed"], r["frame"]][r["method"]] = r
    out = []
    for (ds, i, t), ls in groups.items():
        for a, b in PAIRS:
            row = {"set": ds, "seed": i, "frame": t, "pair": a + b}
            for k in metrics:
                # Positive gain always means the second method did better.
                row[k] = (
                    (ls[b][k] - ls[a][k])
                    if k.endswith(("_ok", "_agree")) or k == "strict"
                    else (ls[a][k] - ls[b][k])
                )
            out.append(row)
    stats = summarize(out, ("set", "pair"), metrics)
    grouped = defaultdict(list)
    for r in out:
        grouped[r["set"], r["pair"]].append(r)
    for s in stats:
        v = np.array([r[s["metric"]] for r in grouped[s["set"], s["pair"]]])
        s.update(improved=sum(v > TOL), worse=sum(v < -TOL), tied=sum(abs(v) <= TOL))
    return out, stats


@torch.inference_mode()
def run():
    from pose_while_inserting import joint_ppo as p

    resource = Path(p.__file__).with_name("data") / "inhand_00015.npz"
    with np.load(resource) as f:
        nom = f["nominal"]
        lib = f["poses"]
    OUT.mkdir(exist_ok=True)
    ids, hs, cal = calibration(nom)
    xyz_tree = model_points()
    first = frozen_firsts(lib)
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    assert (
        ck["actor_observation_profile"] == p.Actor.TASK_PROFILE and ck["action_profile"] == "plug-centric"
    )
    actor = (
        p.Actor(p.Config(**ck["config"]), True, p.Actor.TASK_PROFILE).cuda().eval().requires_grad_(False)
    )
    actor.load_state_dict(ck["actor"])
    old = {
        (r["group"], int(r["seed"]), int(r["frame"])): r
        for r in table(ROOT / "add-metrics-v1/per_frame.csv")
    }
    track = defaultdict(list)
    for r in table(ARCH / "tracking.csv"):
        if r["model"] == "B":
            track[int(r["episode"])].append(r)
    pose_rows = []
    actor_rows = []
    moves = []
    dist = []
    arrays = {}

    def distribution(ds, i, gt):
        for k, h in (("nominal", nom), ("calibrated", cal)):
            e = error(gt, h)
            dist.append(
                dict(
                    set=ds,
                    seed=i,
                    center=k,
                    **columns("gt_minus_center", e),
                    mm=np.linalg.norm(e[:3]),
                    deg=np.linalg.norm(e[3:]),
                )
            )

    for i, h in zip(ids, hs):
        distribution("train", i, h)

    def evaluate(ds, i, gt, tcp, estimated, low=None, ref=None, check=None):
        hs_by = {k: np.stack([estimates(nom, cal, h)[k] for h in estimated]) for k in "ABCDE"}
        meta = []
        seq = ds == "trajectory"
        for t, (g, tc) in enumerate(zip(gt, tcp)):
            key = {
                "set": (("trajectory_first" if t == 0 else "trajectory_later") if seq else ds),
                "seed": i,
                "frame": t + 1,
            }
            meta.append(key)
            if ds in ("bridge", "test"):
                distribution(ds, i, g)
            for k, path in hs_by.items():
                h = path[t]
                vals = measure(h, g, tc, xyz_tree)
                if k == "C":
                    history = old[
                        {
                            "trajectory": "gt_trajectory_tracking_B",
                            "bridge": "bridge_first_B",
                            "test": "original_test_first_B",
                        }[ds],
                        i,
                        t + 1,
                    ]
                    for field, other in (
                        ("ADD", "area16384_add_mm"),
                        ("ADDS", "area16384_adds_mm"),
                        ("mm", "translation_mm"),
                        ("deg", "rotation_deg"),
                    ):
                        np.testing.assert_allclose(vals[field], float(history[other]), atol=2e-5, rtol=0)
                pose_rows.append(dict(**key, method=k, **vals))
                if seq:
                    moves.append(
                        dict(
                            **key,
                            method=k,
                            final=int(t == len(gt) - 1),
                            **motion(h, g, path[0], gt[0], path[max(0, t - 1)], gt[max(0, t - 1)]),
                        )
                    )
        if low is not None:
            actor_rows.extend(action_rows(actor, low, ref, gt, hs_by, tcp, meta, check))
        for k, v in {"gt": gt, "tcp": tcp, **hs_by}.items():
            arrays[f"{ds}_{i}_{k}"] = v

    with np.load(CACHE / "first-pose/expanded_raw.npz") as f:
        test = np.flatnonzero(f["split"] == "test")
        assert list(f["episode"][test]) == list(range(60, 68))
        for ix in test:
            i = int(f["episode"][ix])
            evaluate(
                "test",
                i,
                f["label_pose"][ix : ix + 1].astype(float),
                f["tcp_in_fixture"][ix : ix + 1].astype(float),
                [first["test", i]],
            )
    for src in ("predicted", "gt"):
        for i in SEEDS:
            with np.load(ROOT / "perception-ablation" / src / f"eval_{i}.npz") as f:
                if "label_pose" not in f:
                    assert i == 36081
                    continue
                n = len(f["action"]) if src == "gt" else 1
                gt = f["label_pose"][:n].astype(float)
                tc = f["tcp_in_fixture"][:n].astype(float)
                low, ref = poses(f)
                path = [first["bridge_" + src, i]]
                if src == "gt":
                    assert len(track[i]) == n
                    for t, r in enumerate(track[i]):
                        assert t + 1 == int(r["frame"]) and r["status"] == "ok"
                        if t:
                            path.append(increment(path[-1], [float(r["raw_" + a]) for a in AXES]))
                        np.testing.assert_allclose(
                            error(path[-1], gt[t]), [float(r["tcp_" + a]) for a in AXES], atol=2e-5, rtol=0
                        )
                check = (
                    {k: f[k] for k in ("actor_input", "pre", "executed_tcp_action", "tcp_target_F")}
                    if src == "gt"
                    else None
                )
                evaluate(
                    "trajectory" if src == "gt" else "bridge", i, gt, tc, path, low[:n], ref[:n], check
                )
    write(OUT / "pose.csv", pose_rows)
    write(OUT / "actor.csv", actor_rows)
    write(OUT / "motion.csv", moves)
    write(OUT / "distribution.csv", dist)
    np.savez_compressed(OUT / "poses.npz", **arrays)
    fields = ("set", "method")
    write(OUT / "distribution_summary.csv", summarize(dist, ("set", "center"), list(dist[0])[3:]))
    write(OUT / "pose_summary.csv", summarize(pose_rows, fields, list(pose_rows[0])[4:]))
    write(OUT / "pose_by_seed.csv", summarize(pose_rows, (*fields, "seed"), POSE_METRICS))
    write(OUT / "motion_summary.csv", summarize(moves, fields, list(moves[0])[5:]))
    end = {(r["seed"], r["frame"]) for r in moves if r["final"]}
    write(
        OUT / "terminal.csv",
        [r for r in pose_rows if r["set"].startswith("trajectory") and (r["seed"], r["frame"]) in end],
    )
    am = (
        "mean_l2",
        "action_l2",
        "target_um",
        "target_deg",
        "action_only_um",
        "action_only_deg",
        "lever_only_um",
        "lever_only_deg",
        "xy_agree",
        "rot_agree",
        "both_agree",
    )
    write(OUT / "actor_summary.csv", summarize(actor_rows, fields, list(actor_rows[0])[4:]))
    for name, rows, metrics in (("pose", pose_rows, POSE_METRICS), ("actor", actor_rows, am)):
        details, stats = paired(rows, metrics)
        write(OUT / f"{name}_paired.csv", details)
        write(OUT / f"{name}_paired_summary.csv", stats)
    # Verify coverage and keep equal-grasp comparisons available beside the pooled frames.
    assert len(ids) == 48 and len(pose_rows) == 5 * (8 + 7 + 186) and len(actor_rows) == 6 * (7 + 186)
    seed_keys = {r["seed"] for r in moves}
    assert len(seed_keys) == 7 and sum(r["final"] for r in moves) == 35
    for name, rows, metrics in (
        (
            "actor",
            actor_rows,
            am + ("xy_active", "rot_active", "both_active", "xy_in_um", "rot_in_deg", "both_in"),
        ),
        (
            "motion",
            moves,
            (
                "true_drift_mm",
                "true_drift_deg",
                "est_drift_mm",
                "est_drift_deg",
                "extra_motion_mm",
                "extra_motion_deg",
            ),
        ),
    ):
        write(OUT / f"{name}_by_seed.csv", summarize(rows, (*fields, "seed"), metrics))
    print(
        "Finished",
        len(pose_rows),
        "pose rows",
        len(actor_rows),
        "actor rows",
        len(moves),
        "motion rows",
        flush=True,
    )


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    run()
    app.close()
