"""CPU-only reconstruction of earlier GT-driven physical evaluations. No simulator imports."""

import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

import precise_insertion as p

J = p.ROOT
OUT = J / "precise-insertion-oracle-diagnosis-v1"
SOURCE = J / "oracle-near-hole-inserted-from-zero-v1"
FROZEN = J / "tactile-near-hole-frozen-perception-v1"
BRIDGE = J / "oracle-bridge-task-relative18-v1"
GT = BRIDGE / "perception-ablation/gt"
SCALE = np.repeat([0.8, 0.5], 3)
UNIT = np.array([0.15, 0.15, 0.2, 0.25, 0.25, 0.25])
FRAMES = "label_T_F_TCP label_pose physics_step tcp_in_fixture arm_q arm_dq reference_error previous_action policy_action executed_tcp_action tcp_target_F reward inserted net_N".split()


def save(name, data):
    with (OUT / f"{name}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, dict.fromkeys(k for row in data for k in row))
        w.writeheader()
        w.writerows(data)


def actor(path):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    assert ck["actor_observation_profile"] == "task-relative-18" and ck["action_profile"] == "plug-centric"
    assert ck["round"] == int(path.stem.split("_")[-1])
    assert ck["reset_distribution"] == ("bridge" if path.parent == BRIDGE else "original")
    return ck["actor"]


def verify_models():
    paths = [SOURCE / "round_30.pt", J / "joint-memory-ppo-update-v1/round_30.pt", BRIDGE / "round_10.pt"]
    hashes = {str(k): sha256(k.read_bytes()).hexdigest() for k in paths}
    manifest = json.loads((FROZEN / "manifest.json").read_text())
    assert manifest["source"] == str(paths[0]) and hashes[str(paths[0])] == manifest["source_sha256"]
    a, b, c = map(actor, paths)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert not torch.equal(a["head.0.weight"], c["head.0.weight"])
    return hashes, a, c


def unpack(v):
    return v[:, :3].astype(float) * 1000, Rot.from_quat(v[:, [4, 5, 6, 3]])


def pose(tcp, q, g, h):
    return np.c_[tcp + q.apply(g), (q * h).as_rotvec(degrees=True)]


def matrix_gt(a):
    t = a["label_T_F_TCP"].astype(float)
    return pose(t[:, :3, 3] * 1000, Rot.from_matrix(t[:, :3, :3]), *unpack(a["label_pose"]))


def bound(x):
    return x / np.maximum(p.norm(x)[:, None] / 0.1, 1)


def audit_actor(a, e, weights):
    assert a["control_pose_source"].item() == "gt"
    assert (
        np.all(a["frame_control_pose_source"][:-1] == "gt") and a["frame_control_pose_source"][-1] == "unused"
    )
    p.check("GT_online", a["online_pose"][:-1], a["label_pose"][:-1], 1e-7)
    x = a["actor_input"]
    p.check("input_geom", x[:, :6] * UNIT, e[:-1], 0.0001)
    p.check("input_history", x[:, 6:], np.c_[a["reference_error"][:-1], a["previous_action"][:-1]], 1e-7)
    y = torch.from_numpy(x)
    for i in range(0, 7, 2):
        y = torch.nn.functional.linear(y, weights[f"head.{i}.weight"], weights[f"head.{i}.bias"])
        if i < 6:
            y = torch.nn.functional.silu(y)
    p.check("deterministic_pre", y.numpy(), a["pre"], 1e-5)
    p.check("action", y.tanh().numpy(), a["policy_action"], 1e-5)


def lever_components(q, g):
    # Rodrigues formula integrated along each actual TCP rotation at fixed hand pose.
    # d(Rg)/dt = omega x (Rg). Separate axis terms in the displacement, not causes.
    omega = (q[1:] * q[:-1].inv()).as_rotvec()
    r = q[:-1].apply(g[:-1])
    w = p.norm(omega)[:, None]
    cross = np.cross(omega, r)
    a = 0.5 * np.sinc(w / (2 * np.pi)) ** 2
    b = np.divide(w - np.sin(w), w**3, out=np.full_like(w, 1 / 6), where=w > 1e-5)
    mean_r = r + a * cross + b * np.cross(omega, cross)
    terms = {
        f"lever_from_{axis}": np.cross(omega * unit, mean_r)
        for axis, unit in zip(["rx", "ry", "rz"], np.eye(3))
    }
    p.check("tcp_lever", sum(terms.values()), q[1:].apply(g[:-1]) - r, 1e-9)
    return terms


def contributions(a, e):
    """Signed increments in Fixture assembly coordinates; rotate first, difference log coordinates last."""
    tcp, q = unpack(a["tcp_in_fixture"])
    g, h = unpack(a["label_pose"])
    target, d = unpack(a["tcp_target_F"])
    ref = a["reference_error"][:-1].astype(float) * 0.1
    u = a["policy_action"] * SCALE
    cmd = a["effective_plug_action"] * SCALE
    sent = a["executed_tcp_action"] * SCALE
    p.check("tcp_label", pose(tcp, q, g, h), e, 0.0001)
    p.check("ref_xyz", bound(target[:-1] - tcp[1:-1]), ref[1:, :3], 0.00005)
    p.check("ref_rot", bound((d[:-1] * q[1:-1].inv()).as_rotvec(degrees=True)), ref[1:, 3:], 0.0001)
    base = tcp[:-1] + ref[:, :3]
    b = Rot.from_rotvec(ref[:, 3:], degrees=True) * q[:-1]
    p.check("base_lever", b.apply(g[:-1]), a["command_lever_F"] * 1000, 0.0001)
    p.check("tcp_translation", base + sent[:, :3], target, 0.00005)
    p.check(
        "tcp_rotation",
        ((Rot.from_rotvec(sent[:, 3:], degrees=True) * b) * d.inv()).magnitude() * 180 / np.pi,
        0,
        0.0001,
    )
    start = e[:-1]
    carry = pose(base, b, g[:-1], h[:-1])
    goal = pose(target, d, g[:-1], h[:-1])
    fixed = pose(tcp[1:], q[1:], g[:-1], h[:-1])
    expected_rot = Rot.from_rotvec(cmd[:, 3:], degrees=True) * Rot.from_rotvec(carry[:, 3:], degrees=True)
    p.check(
        "action_about_plug",
        np.c_[carry[:, :3] + cmd[:, :3], expected_rot.as_rotvec(degrees=True)],
        goal,
        0.0001,
    )
    lever_shift = b.apply(g[:-1]) - q[:-1].apply(g[:-1])
    follow_lever = q[1:].apply(g[:-1]) - d.apply(g[:-1])
    out = dict(
        raw=u,
        effective=cmd,
        reference=ref,
        carry=carry - start,
        actor=goal - carry,
        target=goal - start,
        tracking=fixed - goal,
        rigid=fixed - start,
        inhand=e[1:] - fixed,
        actual=np.diff(e, axis=0),
        tcp_move=np.c_[np.diff(tcp, axis=0), (q[1:] * q[:-1].inv()).as_rotvec(degrees=True)],
        carry_lever=lever_shift,
        tracking_lever=follow_lever,
        tracking_translation=tcp[1:] - target,
    )
    out.update(lever_components(q, g))
    # Do not confuse the sum of desired corrections with travel of the TCP target.
    prev = pose(np.vstack((tcp[0], target[:-1])), Rot.concatenate([q[0], d[:-1]]), g[:-1], h[:-1])
    out.update(base_reset=carry - prev, setpoint_motion=goal - prev)
    p.check("closure", out["carry"] + out["actor"] + out["tracking"] + out["inhand"], out["actual"], 1e-10)
    p.check("tracking_split", out["tracking"][:, :3], follow_lever + tcp[1:] - target, 1e-10)
    p.check("carry_split", out["carry"][:, :3], ref[:, :3] + lever_shift, 0.0001)
    p.check("inhand_xyz", out["inhand"][:, :3], q[1:].apply(np.diff(g, axis=0)), 0.0001)
    return out


def phase_metrics(meta, f, masks, parts, stages, components):
    e = f["err"]
    for phase, m in masks.items():
        idx = np.flatnonzero(m)
        before = e[idx[0]]
        after = e[idx[-1] + 1]
        tag = dict(**meta, phase=phase)
        st = p.stage(f, m)
        for name, x in [("start", before), ("end", after)]:
            st.update({name + "_xy": p.norm(x[:2]), name + "_angle": p.norm(x[3:])})
        st["rot_increase"] = (np.diff(p.norm(e[:, 3:]))[m] > 0).mean()
        stages.append(dict(**tag, **st))
        for j, axis in enumerate(p.AXES):
            cur = e[:-1, j][m]
            r = dict(**tag, axis=axis, n=len(idx), start=before[j], end=after[j])
            for k, v in parts.items():
                if v.shape[1] <= j:
                    continue
                y = v[m, j]
                r[k] = y.sum()
                r[k + "_abs"] = np.abs(y).mean()
                r[k + "_toward"] = (cur * y < 0).mean()
            components.append(r)


def duplicates(d1, d2, scope):
    rows = []
    peers = {r["seed"]: r for r in p.read(d2 / "evaluation.csv")}
    for r in p.read(d1 / "evaluation.csv"):
        seed = r["seed"]
        for k in (
            "checkpoint",
            "round",
            "steps",
            "reason",
            "execution_mode",
            "reward_profile",
            "action_profile",
            "actor_observation_profile",
            "success_terminal",
        ):
            assert peers[seed][k] == r[k], (scope, seed, k)
        if scope == "original":
            assert r["control_pose_source"] == "gt" and r["control"] == "actor"
        if int(r["steps"]) == 0:
            continue
        name = f"eval_{seed}.npz"
        with np.load(d1 / name) as a, np.load(d2 / name) as b:
            match = {k: int(np.array_equal(a[k], b[k])) for k in FRAMES}
            assert all(match.values()), (scope, seed, match)
            rows.append(dict(scope=scope, seed=seed, n=r["steps"], **match))
    return rows


def oracle(weights):
    rows, stages, parts = [], [], []
    for source, d in [("test", FROZEN / "test/source_gt"), ("regression", FROZEN / "regression/gt")]:
        for r in p.read(d / "evaluation.csv"):
            assert r["checkpoint"] == str(SOURCE / "round_30.pt") and r["control_pose_source"] == "gt"
            assert (
                r["reward_profile"] == "inserted-at-horizon"
                and r["action_profile"] == "plug-centric"
                and r["control"] == "actor"
            )
            assert (
                r["execution_mode"] == "bounded-reference"
                and r["actor_observation_profile"] == "task-relative-18"
            )
            n = int(r["steps"])
            seed = int(r["seed"])
            path = d / f"eval_{seed}.npz"
            meta = dict(source=source, seed=seed)
            row = dict(
                **meta,
                study="oracle",
                file=str(path.relative_to(J)),
                n=n,
                reason=r["reason"],
                reset_error=r["reset_error"],
                legal=int(r["handoff"] == "True"),
                success=int(r["reason"] == "success"),
            )
            rows.append(row)
            if n == 0:
                assert not row["legal"]
                for k in p.TOL:
                    row[k + "_final"] = 0
                continue
            with np.load(path) as a:
                # This older CSV lacks depth and ADD. Depth comes from the saved leading edge. No estimation ADD.
                f, trace, times = p.load(
                    row, {**r, "depth_mm": a["edge_min_depth_m"][-1] * 1000, "add": np.nan}
                )
                e = f["err"]
                audit_actor(a, e, weights)
                terms = contributions(a, e)
                row["min_alpha"] = a["action_alpha"].min()
                row["max_settled"] = a["settled_ticks"].max()
                row["ever_bridge_action"] = int(bridge_masks(trace)["union"].any())
            p.precision(row, trace, times)
            masks = p.windows(row, f, n)
            assert row["first"] > 0 and row["contact"] > 0
            for key, idx in [
                ("init", 0),
                ("pre", max(0, row["contact"] - 1)),
                ("first", row["first"]),
                ("final", n),
            ]:
                v = e[idx]
                row.update({key + "_" + k: y for k, y in zip(p.AXES, v)})
                row.update(
                    {key + "_xy": p.norm(v[:2]), key + "_angle": p.norm(v[3:]), key + "_pos": p.norm(v[:3])}
                )
            row.update(
                depth=f["edge_min_depth_m"][-1] * 1000,
                peak=f["net_N"].max(),
                slip=f["slip"].max(),
                turn=f["turn"].max(),
            )
            phase_metrics(meta, f, masks, terms, stages, parts)
            np.savez_compressed(
                OUT / "frames" / f"{seed}.npz", err=e, net=f["net_N"], inserted=f["inserted"], **terms
            )
    save("episodes", rows)
    save("stages", stages)
    save("motion", parts)


def bridge_masks(geo):
    xy, z, w = geo.T
    easy = (xy < 0.15) & (w < 0.25)
    small = (z >= 0.30) & (z <= 0.60) & (xy <= 0.08) & (w <= 0.10)
    axial = (z >= 0.30) & (z <= 0.70)
    wide = axial & (xy <= 0.29) & (w <= 0.46)
    return dict(
        z_band=axial,
        xy_band=(xy <= 0.29),
        angle_band=(w <= 0.46),
        box=wide,
        success_neighborhood=small,
        lateral=wide & (xy >= 0.15) & (w < 0.25),
        rotation=wide & (xy < 0.15) & (w >= 0.25),
        combined=wide & (xy >= 0.15) & (w >= 0.25),
        union=small | (wide & ~easy),
    )


def reach():
    rows = []
    for r in p.read(p.OUT / "episodes.csv"):
        if r["study"] != "T":
            continue
        with np.load(p.OUT / "frames" / (r["id"] + ".npz")) as a:
            geo = a["sample_geo"]
            assert geo.shape == (1275, 3)
            with np.load((J / r["file"]).with_name("substeps.npz")) as b:
                np.testing.assert_array_equal(
                    geo, np.c_[b["lateral_m"] * 1000, b["axial_m"] * 1000, np.rad2deg(b["angle_rad"])]
                )
            start = a["err"][0]
            masks = bridge_masks(geo)
            assert not bridge_masks(np.array([[p.norm(start[:2]), start[2], p.norm(start[3:])]]))["union"][0]
            band = geo[masks["z_band"]]
            out = {k: r[k] for k in ("model", "seed", "offset", "id")}
            for k, m in masks.items():
                out[k] = int(m.any())
                out[k + "_ticks"] = m.sum()
            out.update(
                first_tick=p.first(masks["union"]),
                at_action=int(masks["union"][4::5].any()),
                in_z_min_xy=min(band[:, 0], default=np.nan),
                in_z_min_angle=min(band[:, 2], default=np.nan),
                in_z_xy=int(np.any(band[:, 0] <= 0.29)),
                in_z_angle=int(np.any(band[:, 2] <= 0.46)),
            )
            rows.append(out)
    assert len(rows) == 144
    save("bridge_reach", rows)


def historical(w):
    rows = []
    terms = []
    for name, d in [
        ("bridge_gt", GT),
        ("bridge_old", GT.parent / "predicted"),
        ("bridge_align", J / "oracle-bridge-pgs-v1/align"),
        ("side_align", J / "oracle-near-goal-pgs-v1/align"),
        ("easy_hold", J / "oracle-near-goal-pgs-v1/easy_hold"),
    ]:
        for r in p.read(d / "evaluation.csv"):
            seed = int(r["seed"])
            n = int(r["steps"])
            meta = dict(source=name, seed=seed)
            row = dict(
                **meta,
                group=r["difficulty"],
                file=str(d.relative_to(J)),
                control=r["control"],
                checkpoint=r["checkpoint"],
                n=n,
                reason=r["reason"],
                strict=int(r["reason"] == "success"),
                legal=int(n > 0),
            )
            rows.append(row)
            if not n:
                continue
            with np.load(d / f"eval_{seed}.npz") as a:
                e = matrix_gt(a)
                for key, x in [("start", e[0]), ("end", e[-1])]:
                    row.update({key + "_xy": p.norm(x[:2]), key + "_z": x[2], key + "_angle": p.norm(x[3:])})
                if name.startswith("bridge"):
                    assert bridge_masks(np.array([[row["start_xy"], row["start_z"], row["start_angle"]]]))[
                        r["difficulty"]
                    ][0]
                p.check(
                    "history_terminal",
                    np.array([row["end_xy"], row["end_z"], row["end_angle"]]),
                    [float(r[k]) for k in ("lateral_mm", "axial_mm", "angle_deg")],
                    0.0003,
                )
                if name in ("bridge_gt", "bridge_old"):
                    assert (
                        r["checkpoint"] == str(BRIDGE / "round_10.pt")
                        and r["reward_profile"] == "joint-alignment"
                    )
                    if name == "bridge_gt":
                        audit_actor(a, e, w)
                        part = contributions(a, e)
                        for j, axis in enumerate(p.AXES):
                            terms.append(
                                dict(
                                    **meta,
                                    axis=axis,
                                    start=e[0, j],
                                    end=e[-1, j],
                                    **{k: v[:, j].sum() for k, v in part.items() if j < v.shape[1]},
                                )
                            )
                    else:
                        assert a["control_pose_source"].item() == "predicted"
                if row["strict"]:
                    p.check(
                        "hold_target", np.array(json.loads(r["hold_tcp_F"])), a["tcp_in_fixture"][-1], 1e-6
                    )
                    assert int(r["first_success_step"]) == n
                    if "settled_ticks" in a:
                        assert a["settled_ticks"][-1] >= 24
                    peak = json.loads(r["hold_max_abs_errors"])
                    row.update(
                        hold_ticks=int(r["hold_ticks"]),
                        hold_complete=int(r["hold_reason"] == "complete"),
                        hold_geometric=int(r["hold_all_aligned"] == "True"),
                        hold_max_z=peak[0],
                        hold_max_xy=peak[1],
                        hold_max_angle=peak[2],
                        hold_min_finger=min(json.loads(r["hold_min_fingers_N"])),
                        hold_peak_force=json.loads(r["hold_peak_socket_N"])[0],
                    )
                    assert row["hold_geometric"] == int(peak[0] < 0.2 and peak[1] < 0.15 and peak[2] < 0.25)
    save("historical", rows)
    save("bridge_motion", terms)


def summaries():
    # One row per base seed within each source / phase / axis. Missing events stay missing.
    for name, keys, skip in [
        (
            "episodes",
            "source",
            "study file reason reset_error resolution finger_rule_time P1_limiter P2_limiter P3_limiter",
        ),
        ("stages", "source phase", ""),
        ("motion", "source phase axis", ""),
        ("historical", "source", "group file reason control checkpoint"),
    ]:
        rows = p.read(OUT / (name + ".csv"))
        stats = []
        for group, v in p.groups(rows, keys).items():
            assert len(v) == len({r["seed"] for r in v})
            vals = {}
            for k in v[0]:
                if k in (keys + " seed " + skip).split():
                    continue
                a = np.array([float(r[k]) for r in v if r[k]])
                a = a[np.isfinite(a)]
                if len(a):
                    vals[k] = a.mean()
            stats.append(dict(zip(keys.split(), group)) | dict(n_seeds=len(v)) | vals)
        save(name + "_mean", stats)


def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trials = [r for r in p.read(OUT / "episodes.csv") if r["source"] == "test" and int(r["legal"])]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), sharex=True)
    keys = ["err", "tcp_move", "lever_from_rx", "inhand", "rigid", "actual", "setpoint_motion"]
    cols = {k: [] for k in keys}
    for r in trials:
        with np.load(OUT / "frames" / (r["seed"] + ".npz")) as a:
            for k in keys:
                cols[k].append(a[k])
    for i, (axis, label, parts) in enumerate(
        [
            (
                1,
                "Y (mm)",
                [
                    ("tcp_move", "TCP translation"),
                    ("lever_from_rx", "Lever from TCP Rx"),
                    ("inhand", "In-hand"),
                    ("actual", "Plug"),
                ],
            ),
            (
                5,
                "Rz (deg)",
                [
                    ("setpoint_motion", "Target step"),
                    ("rigid", "Rigid TCP"),
                    ("inhand", "In-hand"),
                    ("actual", "Plug"),
                ],
            ),
        ]
    ):
        ax = axes[0, i]
        data = np.array(cols["err"])[:, :, axis]
        ax.plot(data.T, color="#a9c7dd", alpha=0.63, lw=1)
        ax.plot(data.mean(0), color="#103e63", lw=2.5)
        ax.set_title("Assembly error  /  " + label, loc="left")
        ax = axes[1, i]
        for (k, title), color in zip(parts, ["#c05626", "#1568ad", "#238467", "#1e2835"]):
            ax.plot(
                np.arange(1, 256),
                np.mean(cols[k], 0)[:, axis].cumsum(),
                label=title,
                color=color,
                lw=2,
                ls="--" if k == "setpoint_motion" else "-",
            )
        ax.set_title("Cumulative change  /  " + label, loc="left")
        ax.set_xlabel("Action")
        ax.legend(ncol=2, fontsize=8)
    for ax in axes.flat:
        ax.axhline(0, color="#687485", lw=0.7)
        ax.axvspan(
            min(int(r["first"]) for r in trials),
            max(int(r["first"]) for r in trials),
            color="#b89133",
            alpha=0.19,
        )
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_xlim(0, 255)
    fig.suptitle(
        "Ground-truth control from the original opening", x=0.055, ha="left", fontsize=16, fontweight="bold"
    )
    fig.text(
        0.055,
        0.018,
        "14 legal test handoffs. Shading spans first inserted actions. Target steps use the same grasp for consecutive TCP targets.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0.025, 0.055, 0.99, 0.96))
    folder = Path(__file__).resolve().parents[1] / "assets" / OUT.name
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / "oracle.png", dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "frames").mkdir(exist_ok=True)
    hashes, source, bridge = verify_models()
    dup = duplicates(SOURCE / "after", FROZEN / "regression/gt", "original") + duplicates(
        BRIDGE / "eval10", GT, "bridge"
    )
    save("duplicates", dup)
    oracle(source)
    historical(bridge)
    reach()
    summaries()
    figure()
    p.audit.pop("depth")  # Same field used to fill the older CSV, no independent depth check.
    (OUT / "checks.json").write_text(
        json.dumps(dict(checkpoints=hashes, max_abs=p.audit, actor_identical=True), indent=2)
    )


if __name__ == "__main__":
    main()
