"""Read-only physics archive diagnostic. Distances in mm, angles in degrees, forces in N."""

import csv
import json
import hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path.home() / ".cache/pose_while_inserting/joint-ppo"
OUT = ROOT / "precise-insertion-offline-diagnosis-v1"
STUDIES = dict(
    O="joint-pose-insertion-reintegration-v1",
    M="joint-memory-ppo-multibatch-v1",
    A="joint-memory-pose-policy-attribution-v1",
    T="joint-memory-ppo-controlled-training-v1",
    L="joint-memory-ppo-actor-lr-v1",
)
TOL = dict(P1=[0.50, 1, 2], P2=[0.25, 0.5, 1], P3=[0.15, 0.2, 0.25])
REW = "progress_reward pose_axial_reward pose_lateral_reward pose_rotation_reward first_capture_reward first_joint_alignment_reward success_reward".split()
AXES = "x y z rx ry rz".split()
KEYS = (
    """label_pose label_T_F_TCP critic_context physics_step substeps settled_ticks policy_action effective_plug_action action_alpha command_lever_F executed_tcp_action previous_action natural_last inserted height_dist_m close_keypoints net_N edge_min_depth_m pose_progress_blocked reward""".split()
    + REW
)
audit = defaultdict(float)


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    fields = dict.fromkeys(k for r in rows for k in r)
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def groups(rows, keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys.split())].append(r)
    return out


def inventory():
    rows = []
    seen = set()
    for study, d in STUDIES.items():
        for r in read(ROOT / d / "episodes.csv"):
            if r.get("stage", "eval") != "eval":
                continue
            m = r.get("name", r["model"] if "model" in r else r["arm"])
            seed, g = r["seed"], r["group"]
            if study == "O":
                p = ROOT / d / g / m / seed / f"eval_{seed}.npz"
            else:
                p = (
                    ROOT
                    / d
                    / ("evaluation" if study != "A" else "")
                    / m
                    / f"{r['attempt']}_{g}_{seed}"
                    / f"rollout_{seed}.npz"
                )
            assert p not in seen and p.exists(), p
            seen.add(p)
            legal = int(r["legal"] == "True")
            n = int(r["steps"] or 0)
            assert bool(n) == bool(legal)
            complete = n
            if legal and n < 255:
                with np.load(p) as data:
                    complete -= int(data["substeps"][-1] < 5)
            rows.append(
                (
                    dict(
                        study=study,
                        model=m,
                        seed=int(seed),
                        offset=g,
                        id=f"{study}_{m}_{seed}_{g}",
                        legal=legal,
                        n=n,
                        complete=complete,
                        reason=r["reason"],
                        success=int(r["success"] == "True"),
                        file=str(p.relative_to(ROOT)),
                        reset_error=r.get("reset_error", ""),
                    ),
                    r,
                )
            )
    assert len(rows) == 285
    duplicate = read(ROOT / "joint-memory-ppo-controlled-attribution-v1/archive.csv")
    assert len(duplicate) == 144 and {
        (r["src"], int(r["seed"]), r["group"], int(r["n"])) for r in duplicate
    } == {(r["model"], r["seed"], r["offset"], r["n"]) for r, _ in rows if r["study"] == "T"}
    return rows


def norm(v):
    return np.linalg.norm(v, axis=-1)


def check(key, x, y, tol):
    err = np.max(np.abs(np.asarray(x) - np.asarray(y)))
    assert err <= tol, (key, err)
    audit[key] = max(audit[key], float(err))


def load(row, r):
    n = row["n"]
    p = ROOT / row["file"]
    with np.load(p) as src:
        a = {k: src[k] for k in KEYS}
    t = a["label_T_F_TCP"].astype(float)
    g = a["label_pose"].astype(float)
    hand = Rotation.from_quat(g[:, [4, 5, 6, 3]])
    rot = Rotation.from_matrix(t[:, :3, :3]) * hand
    xyz = 1000 * (t[:, :3, 3] + (t[:, :3, :3] @ g[:, :3, None])[..., 0])
    err = np.c_[xyz, rot.as_rotvec(degrees=True)]
    check("context", err, a["critic_context"][:, :6] * [0.15, 0.15, 0.20, 0.25, 0.25, 0.25], 0.0003)
    actual = np.c_[np.diff(xyz, axis=0), (rot[1:] * rot[:-1].inv()).as_rotvec(degrees=True)]
    scale = np.repeat([0.8, 0.5], 3)
    plug = a["effective_plug_action"] * scale
    tcp = a["executed_tcp_action"] * scale
    lever = a["command_lever_F"].astype(float) * 1000
    check("plug", plug, a["policy_action"] * scale * a["action_alpha"][:, None], 1e-6)
    check(
        "lever",
        tcp,
        np.c_[
            plug[:, :3] + lever - Rotation.from_rotvec(plug[:, 3:], degrees=True).apply(lever), plug[:, 3:]
        ],
        1e-6,
    )
    check("history", tcp, a["previous_action"][1:] * scale, 1e-6)
    check("reward", a["reward"], sum(a[k] for k in REW), 1e-9)
    check("return", sum(a["reward"]), float(r["reward"]), 1e-7)
    np.testing.assert_array_equal(np.diff(a["physics_step"]), a["substeps"])
    np.testing.assert_array_equal(a["inserted"], a["close_keypoints"] & (a["height_dist_m"] < 0.003))
    natural = bool(a["natural_last"][-1])
    assert natural == (n == 255 and a["substeps"][-1] == 5)
    assert row["success"] == int(natural and a["inserted"][-1] and row["reason"] in ("success", "horizon"))
    grip = g[:, :3] * 1000 + hand.apply([0, 0, 39.5])
    slip = norm(grip - grip[0])[1:]
    turn = np.rad2deg((hand * hand[0].inv()).magnitude())[1:]
    geo = np.c_[norm(xyz[1:, :2]), xyz[1:, 2], norm(err[1:, 3:])]
    end = np.cumsum(a["substeps"])
    times = end / 240
    full = row["study"] in ("T", "L")
    trace = geo
    impulse = np.full(n, np.nan)
    if full:
        with np.load(p.with_name("substeps.npz")) as b:
            np.testing.assert_array_equal(b["action"], np.repeat(np.arange(1, n + 1), 5))
            np.testing.assert_array_equal(b["substep"], np.tile(np.arange(1, 6), n))
            np.testing.assert_array_equal(b["tick"], a["physics_step"][0] + np.arange(1, n * 5 + 1))
            trace = np.c_[b["lateral_m"] * 1000, b["axial_m"] * 1000, np.rad2deg(b["angle_rad"])]
            check("endpoint", geo, trace[4::5], 0.0003)
            geo = trace[4::5]
            check("peak", a["net_N"], b["net_N"].reshape(n, 5).max(1), 1e-6)
            impulse = b["net_N"].reshape(n, 5).sum(1) / 240
            check("grip", slip, b["grip_m"][4::5] * 1000, 0.0003)
            slip = b["grip_m"].reshape(n, 5).max(1) * 1000
            turn = np.rad2deg(b["rotation_rad"].reshape(n, 5).max(1))
        inside = (np.abs(trace) < TOL["P3"]).all(1)
        ids = np.arange(1, len(trace) + 1)
        streak = ids - np.maximum.accumulate(np.where(inside, 0, ids))
        np.testing.assert_array_equal(streak[4::5], a["settled_ticks"][1:])
        times = np.arange(1, len(trace) + 1) / 240
    check("terminal", geo[-1], [float(r[k]) for k in ("lateral_mm", "axial_mm", "angle_deg")], 0.0003)
    check("depth", a["edge_min_depth_m"][-1] * 1000, float(r["depth_mm"]), 1e-5)
    row.update(
        natural=int(natural),
        resolution="tick" if full else "action",
        pose_ADD_um=float(r["add"]),
        p3_counter_end=int(a["settled_ticks"][-1]),
        finger_rule_time=r.get("first_precise_s", ""),
    )
    f = dict(
        err=err,
        actual=actual,
        plug=plug,
        tcp=tcp,
        slip=slip,
        turn=turn,
        geo=geo,
        force_time=impulse,
        time=end / 240,
        **{k: a[k] for k in KEYS[12:]},
    )
    # Confirm independently reconstructed keypoint proximity in Fixture.
    direction = rot[1:].as_matrix()[:, :, 2] - [0, 0, 1]
    offsets = np.linspace(-250, 250, 4)[None, :, None] * direction[:, None, :]
    np.testing.assert_array_equal(norm(offsets + xyz[1:, None, :]).sum(1) < 150, a["close_keypoints"])
    cost = np.abs(np.c_[norm(xyz[:, :2]), xyz[:, 2], norm(err[:, 3:])]) / TOL["P3"]
    delta = -0.1 * np.diff(np.where(cost <= 1, 0.5 * cost**2, cost - 0.5), axis=0)
    delta[a["pose_progress_blocked"]] = 0
    check("geometry_rewards", delta[:, [1, 0, 2]], np.stack([a[k] for k in REW[1:4]], 1), 0.0002)
    return f, trace, times


def precision(row, trace, times):
    v = np.abs(trace)
    for j, k in enumerate(("xy", "abs_z", "angle")):
        i = v[:, j].argmin()
        row.update({f"min_{k}": v[i, j], f"min_{k}_s": times[i]})
    dist = norm(trace[:, :2])
    i = dist.argmin()
    row.update(min_pos=dist[i], min_pos_s=times[i], at_min_pos_angle=trace[i, 2])
    for key, limit in TOL.items():
        d = v / limit
        score = d.max(1)
        i = score.argmin()
        ok = score < 1
        run = np.diff(np.r_[0, ok, 0])
        start = np.flatnonzero(run == 1)
        stop = np.flatnonzero(run == -1)
        ever = int(ok.any())
        row[key + "_best_action"] = int(np.ceil(times[i] * 48 - 1e-9))
        metrics = dict(
            final=int(ok[-1] and row["success"]),
            end_geometry=int(ok[-1]),
            ever=ever,
            exit=int(len(start) > int(ok[-1])),
            lost=int(ever and not ok[-1]),
            first_s=times[start[0]] if ever else np.nan,
            best=score[i],
            best_s=times[i],
            end_score=score[-1],
            limiter=("xy", "z", "angle")[d[-1].argmax()],
            longest_samples=max(stop - start, default=0),
        )
        if row["resolution"] == "tick":
            metrics.update(
                hold24=int(ok[-24:].all() and row["natural"]),
                longest_s=metrics["longest_samples"] / 240,
                success24=int(ok[-24:].all() and row["success"]),
            )
        for j, k in enumerate(("xy", "z", "angle")):
            metrics["best_" + k] = trace[i, j]
            metrics["miss_" + k] = int(d[-1, j] >= 1)
        row.update({key + "_" + k: x for k, x in metrics.items()})


def first(mask):
    return np.argmax(mask) + 1 if mask.any() else 0


def windows(row, f, common):
    i = np.arange(1, row["n"] + 1)
    h = first(f["inserted"])
    c = first(f["net_N"] > 0)
    row.update(first=h, contact=c)
    end = h or len(i)
    out = dict(
        before_contact_end=i == c - 1,
        all=i > 0,
        common=i <= common,
        pre_contact=i < (c or len(i) + 1),
        contact=(i >= (c or len(i) + 1)) & (i <= end),
        before_first=i < (h or len(i) + 1),
        last_observed=i == len(i),
    )
    if h:
        out.update(first=i == h, after=i > h)
        for t in [25, 50]:
            out[f"at{t}"] = i == h + t
            out[f"after{t}"] = (i > h) & (i <= h + t)
    if row["natural"]:
        out["final"] = i == 255
        for t in [10, 25, 50]:
            out[f"tail{t}"] = i > 255 - t
    for key in TOL:
        entry = int(np.searchsorted(f["time"], row[key + "_first_s"]) + 1) if row[key + "_ever"] else 0
        if entry:
            out["after_" + key] = i > entry
    return {k: m for k, m in out.items() if m.any()}


def mean(y):
    return y.mean() if y.size else np.nan


def stage(f, m):
    g = f["geo"][m]
    e = f["err"][1:][m]
    u = f["plug"][m]
    v = f["actual"][m]
    diff = np.diff(f["tcp"], axis=0)[m[1:]]
    score = (np.abs(g) / TOL["P3"]).max(1)
    d = dict(
        count=len(g),
        xy=g[:, 0].mean(),
        z=g[:, 1].mean(),
        abs_z=np.abs(g[:, 1]).mean(),
        pos=norm(g[:, :2]).mean(),
        angle=g[:, 2].mean(),
        depth=f["edge_min_depth_m"][m].mean() * 1000,
        score=score.mean(),
        net=f["net_N"][m].max(),
        mean_peak=f["net_N"][m].mean(),
        Ns=f["force_time"][m].sum(),
        slip=f["slip"][m].max(),
        turn=f["turn"][m].max(),
        advance=-u[:, 2].sum(),
        moved=-v[:, 2].sum(),
        push=(-u[:, 2] > 0).mean(),
        cmd_z=-u[:, 2].mean(),
        cmd_xy=norm(u[:, :2]).mean(),
        cmd_rot=norm(u[:, 3:]).mean(),
        jit=mean(norm(diff[:, :3])),
        jit_rot=mean(norm(diff[:, 3:])),
        negative_z=(g[:, 1] < 0).mean(),
        blocked=f["pose_progress_blocked"][m].sum(),
    )
    for j, k in enumerate(AXES):
        d[k] = e[:, j].mean() if k != "z" else d["z"]
        d["abs_" + k] = np.abs(e[:, j]).mean()
    for k in REW + ["reward"]:
        d[k] = f[k][m].sum()
    d["dense"] = sum(d[k] for k in REW[:4])
    return d


def response(f, mask, j):
    x = f["err"][:-1, j]
    u = f["plug"][:, j]
    y = f["actual"][:, j]
    scale = [0.15, 0.15, 0.20, 0.25, 0.25, 0.25][j]
    near = mask & (np.abs(x) < scale)
    zero = mask & (np.abs(x) < 0.1 * scale)
    far = mask & ~near
    h = np.diff(f["plug"][:, j])
    keep = mask[1:] & mask[:-1]
    a, b, c = x[mask], u[mask], y[mask]
    centered = a - a.mean()
    valid = a != 0
    return dict(
        n=len(a),
        near_n=near.sum(),
        zero_n=zero.sum(),
        near_abs=mean(abs(u[near])),
        far_abs=mean(abs(u[far])),
        zero_bias=mean(u[zero]),
        zero_abs=mean(abs(u[zero])),
        toward=mean((a * b < 0)[valid]),
        actual_toward=mean((a * c < 0)[valid]),
        shrinks=mean(abs(f["err"][1:, j][mask]) < abs(a)),
        bias=b.mean(),
        motion=c.mean(),
        gap=(b - c).mean(),
        gap_abs=abs(b - c).mean(),
        slope=-(centered @ b) / (centered @ centered) if np.ptp(a) > 0 else np.nan,
        reverse=mean((u[1:] * u[:-1] < 0)[keep]),
        jitter=mean(abs(h[keep])),
        motion_reverse=mean((y[1:] * y[:-1] < 0)[keep]),
        cross=(a * f["err"][1:, j][mask] < 0).sum(),
    )


def main():
    (OUT / "frames").mkdir(parents=True, exist_ok=True)
    rows = inventory()
    common = {
        k: min([a["complete"] for a in v if a["legal"]], default=0)
        for k, v in groups([a for a, _ in rows], "study seed offset").items()
    }
    stages = []
    control = []
    hashes = set()
    for row, r in rows:
        for p in TOL:
            row[p + "_final"] = 0
        for p in TOL:
            if row["study"] in ("T", "L"):
                row[p + "_success24"] = 0
        if not row["legal"]:
            continue
        f, trace, times = load(row, r)
        digest = hashlib.sha256(f["err"].tobytes() + f["tcp"].tobytes()).hexdigest()
        assert digest not in hashes
        hashes.add(digest)
        row["sha256_gt_tcp"] = digest
        row["elapsed_ticks"] = round(f["time"][-1] * 240)
        precision(row, trace, times)
        f.update(sample_geo=trace, sample_time=times)
        meta = {k: row[k] for k in "study model seed offset id".split()}
        for phase, m in windows(row, f, common[row["study"], row["seed"], row["offset"]]).items():
            d = stage(f, m)
            stages.append(dict(**meta, phase=phase, **d))
            if phase in (
                "all",
                "common",
                "first",
                "after",
                "final",
                "tail25",
                "contact",
                "before_contact_end",
                "after_P1",
            ):
                row.update({phase + "_" + k: x for k, x in d.items()})
            if phase in ("all", "pre_contact", "contact", "after", "tail25"):
                for j, axis in enumerate(AXES):
                    control.append(dict(**meta, phase=phase, axis=axis, **response(f, m, j)))
        v = abs(trace[-1]) / TOL["P3"]
        row["cost_remaining"] = 0.1 * np.where(v <= 1, 0.5 * v * v, v - 0.5).sum()
        row["z_min"] = trace[:, 1].min()
        row["initial_angle"] = norm(f["err"][0, 3:])
        row["initial_xy"] = norm(f["err"][0, :2])
        row["any_over"] = int((trace[:, 1] < 0).any())
        row["max_over"] = max(0, -trace[:, 1].min())
        row["natural_gain"] = (
            row["first_pos"] - row["final_pos"] if row["natural"] and row["first"] else np.nan
        )
        assert row["first"] == int(r["first_inserted"] or 0)
        if row["first"] and row["natural"]:
            for k in ("angle", "xy", "abs_z", "score", "abs_rx", "abs_ry", "abs_rz"):
                row["change_" + k] = row["final_" + k] - row["first_" + k]
        for key in TOL:
            if row[key + "_ever"]:
                row[key + "_exit_given_entry"] = row[key + "_exit"]
        np.savez_compressed(OUT / "frames" / (row["id"] + ".npz"), **f)
    episodes = [r for r, _ in rows]
    assert len(hashes) == 260
    save("episodes", episodes)
    save("stages", stages)
    save("axis", control)
    (OUT / "audit.json").write_text(
        json.dumps(
            dict(
                studies=STUDIES,
                attempts=len(rows),
                unique_legal=len(hashes),
                excluded_replays=144,
                max_abs=audit,
                tolerances=TOL,
                tick_Hz=240,
                action_ticks=5,
            ),
            indent=2,
        )
    )
    return episodes, stages, control


if __name__ == "__main__":
    main()
