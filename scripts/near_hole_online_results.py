"""Analyze only the locked physical archives. Uses the historical analysis-only Kit path. No physics steps."""

import csv
import json
import numpy as np
from near_hole_online_pose import OUT, ARMS, PAIRS, folder, locked, r

POSE = ("add", "dynamic_add", "tip")
STAGES = ("pre", "contact", "after")
CONT = """first_step first_s xy z abs_z angle position depth peak integral slip turn first_add add dynamic_add tip""".split() + [
    stage + "_" + k for stage in STAGES for k in POSE
]
RATES = ["success", "P1_final", "P2_final", "P3_final"]
PREFIX = ["prefix_peak", "prefix_integral", "prefix_slip", "prefix_turn"]


def save(name, rows):
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, dict.fromkeys(k for row in rows for k in row))
        w.writeheader()
        w.writerows(rows)


def contact(b):
    return dict(
        peak=b["net_N"].max(),
        integral=b["net_N"].sum() / 240,
        slip=b["grip_m"].max() * 1000,
        turn=np.rad2deg(b["rotation_rad"].max()),
    )


def episode(key, actor):
    import precise_insertion as pi
    from scipy.spatial.transform import Rotation
    from frozen_adaptation_results import rotation

    g, k, s = key
    d = folder(*key)
    rec = json.loads((d / "record.json").read_text())
    assert (rec["group"], rec["arm"], rec["seed"]) == (g, k, s)
    n = rec["steps"]
    a = r.loop.gx.load(d, s)
    with np.load(d / "substeps.npz") as f:
        b = dict(f)
    assert str(a["reason"]) == rec["reason"] and str(a["control_pose_source"]) == "predicted"
    assert rec["mode"] == r.MODES[k] and rec["grasp"]["offset_mm"] == r.GROUPS[g]
    assert n <= 255 and len(b["tick"]) <= n * 5
    row = dict(
        seed=s,
        group=g,
        arm=k,
        placement=json.dumps(rec["grasp"]["placement"]),
        legal=int(rec["legal"]),
        success=int(rec["success"]),
        reason=rec["reason"],
        reset_error=rec["reset_error"],
        steps=n,
        ticks=len(b["tick"]),
        **{p + "_final": 0 for p in pi.TOL},
    )
    if not n:
        row["failure"] = r.loop.outcome(rec)
        assert not row["success"]
        return row, a, b, None
    assert row["legal"] and n == len(a["action"]) and str(a["pose_update_mode"]) == rec["mode"]
    assert row["success"] == int(
        n == 255 and a["natural_last"][-1] and a["inserted"][-1] and a["success_event"][-1]
    )
    met = r.monitor(rec, a, actor)
    row["input_error"] = rec["actor_check"]
    row["invalid"] = rec["invalid"]
    row["failure"] = rec["failure"]
    u = a["executed_tcp_action"]
    ref = a["reference_error"][:-1]
    tcp = a["tcp_in_fixture"][:-1]
    goal = a["tcp_target_F"]
    base = Rotation.from_rotvec(ref[:, 3:] * 0.1, degrees=True) * rotation(tcp)
    np.testing.assert_allclose(
        tcp[:, :3] + ref[:, :3] * 0.0001 + u[:, :3] * 0.0008, goal[:, :3], atol=1e-7, rtol=0
    )
    dq = Rotation.from_rotvec(u[:, 3:] * 0.5, degrees=True) * base * rotation(goal).inv()
    assert np.rad2deg(dq.magnitude()).max() < 1e-4
    end = np.cumsum(a["substeps"]).astype(int)
    np.testing.assert_array_equal(b["action"], np.repeat(np.arange(1, n + 1), a["substeps"].astype(int)))
    np.testing.assert_array_equal(
        b["substep"],
        np.arange(len(b["tick"])) - np.repeat(end - a["substeps"], a["substeps"].astype(int)) + 1,
    )
    np.testing.assert_array_equal(b["tick"], a["physics_step"][0] + np.arange(1, end[-1] + 1))
    np.testing.assert_allclose(
        np.maximum.reduceat(b["net_N"], np.r_[0, end[:-1]]), a["net_N"], atol=1e-7, rtol=0
    )
    geo = np.c_[b["lateral_m"] * 1000, b["axial_m"] * 1000, np.rad2deg(b["angle_rad"])]
    np.testing.assert_allclose(
        geo[-1], [rec["lateral_mm"], rec["axial_mm"], rec["angle_deg"]], atol=0.0003, rtol=0
    )
    np.testing.assert_allclose(a["critic_context"][1:, 2] * 0.2, geo[end - 1, 1], atol=0.0003)
    np.testing.assert_allclose(pi.norm(a["critic_context"][1:, :2]) * 0.15, geo[end - 1, 0], atol=0.0003)
    np.testing.assert_allclose(pi.norm(a["critic_context"][1:, 3:6]) * 0.25, geo[end - 1, 2], atol=0.0003)
    row.update(contact(b))
    row.update(
        natural=int(a["natural_last"][-1]),
        resolution="tick",
        first=pi.first(a["inserted"]),
        contact=pi.first(a["net_N"] > 0),
    )
    pi.precision(row, geo, np.arange(1, end[-1] + 1) / 240)
    if row["natural"]:
        xy, z, angle = geo[-1]
        row.update(
            xy=xy,
            z=z,
            abs_z=abs(z),
            angle=angle,
            position=np.hypot(xy, z),
            depth=a["edge_min_depth_m"][-1] * 1000,
        )
    if row["first"]:
        row["first_step"] = row["first"]
        row["first_s"] = end[row["first"] - 1] / 240
    row["first_add"] = met["add"][0]
    idx = np.arange(n)
    c, h = row["contact"] or n, row["first"] or n
    # Pre-action observations see the outcome of action t only from the next sample.
    masks = dict(pre=idx < min(c, h), contact=(idx >= c) & (idx < h), after=idx >= h)
    assert sum(m.sum() for m in masks.values()) == n
    for field in POSE:
        row[field] = met[field].mean()
    for name, m in masks.items():
        row[name + "_n"] = int(m.sum())
        if m.any():
            for field in POSE:
                row[name + "_" + field] = met[field][m].mean()
    return row, a, b, dict(**met, **masks)


def pair(x, y):
    import precise_insertion as pi
    from tracking_necessity import first_change, motion
    from tracking_near_plane_audit import change

    new, b, sub_b, _ = x
    old, a, sub_a, _ = y
    assert new["group"] == old["group"] and new["seed"] == old["seed"]
    row = dict(
        seed=new["seed"],
        group=new["group"],
        contrast=new["arm"] + "-" + old["arm"],
        same_placement=int(new["placement"] == old["placement"]),
        legal=int(new["legal"] and old["legal"]),
        old=old["reason"],
        new=new["reason"],
    )
    for k in RATES + CONT:
        if k in new and k in old:
            row[k] = new[k] - old[k]
    if not row["legal"]:
        return row
    row["legal_success"] = row["success"]
    n = min(new["steps"], old["steps"])
    init = r.loop.gx.once.initial
    row.update(motion(b["label_pose"][0], a["label_pose"][0], "hand"))
    v = change(init(b), init(a))
    row.update(
        fixture_mm=pi.norm(v[:3]),
        fixture_deg=np.rad2deg(pi.norm(v[3:])),
        rgb_count=int((b["rgb"][0] != a["rgb"][0]).sum()),
    )
    if n:
        row.update(motion(b["online_pose"][0], a["online_pose"][0], "estimate"))
        keys = "label_pose label_T_F_TCP rgb arm_q arm_dq joint_position_m opening_m reference_m valid available tcp_in_fixture previous_action reference_error online_pose actor_input policy_action executed_tcp_action tcp_target_F".split()
        for k in keys:
            i = first_change(b[k][:n], a[k][:n])
            row["first_diff_" + k] = i + 1 if i is not None else None
            row["equal_" + k] = int(i != 0)
            if k in ("online_pose", "actor_input", "policy_action", "executed_tcp_action"):
                row["max_initial_" + k] = np.max(abs(b[k][0] - a[k][0]))
        row["aligned"] = int(all(row["equal_" + k] for k in keys) and np.array_equal(init(a), init(b)))
        ticks = min(new["ticks"], old["ticks"])
        row["prefix_ticks"] = ticks
        c1, c0 = [contact({k: v[:ticks] for k, v in sub.items()}) for sub in (sub_b, sub_a)]
        row.update({"prefix_" + k: v - c0[k] for k, v in c1.items()})
    return row


def aggregate(rows, fields, metrics):
    import precise_insertion as pi

    result = []
    for key, block in pi.groups(rows, fields).items():
        row = dict(zip(fields.split(), key))
        for metric in metrics:
            xs = [r[metric] for r in block if r.get(metric) is not None]
            if xs:
                row[metric] = np.mean(xs)
                row["n_" + metric] = len(xs)
        result.append(row)
    return result


def contrasts(rows):
    import precise_insertion as pi

    for subset, tag in [(rows, "all"), ([item for item in rows if item.get("aligned")], "exact")]:
        if not subset:
            continue
        metrics = RATES + CONT + PREFIX + ["legal_success"]
        by_seed = aggregate(subset, "contrast seed", metrics)
        save("seed_" + tag, by_seed)
        out = []
        for data, keys in [(by_seed, "contrast"), (subset, "contrast group")]:
            for group, v in pi.groups(data, keys).items():
                for k in metrics:
                    x = np.array([r[k] for r in v if k in r])
                    if not len(x):
                        continue
                    assert len({r["seed"] for r in v}) == len(v)
                    out.append(
                        dict(
                            contrast=group[0],
                            group=group[1] if len(group) == 2 else "all",
                            metric=k,
                            n=len(x),
                            mean=x.mean(),
                            median=np.median(x),
                            negative=(x < 0).sum(),
                            tie=(x == 0).sum(),
                            positive=(x > 0).sum(),
                        )
                    )
        save("contrasts_" + tag, out)


def summarize(rows, table="summary"):
    seed = aggregate(rows, "arm seed", CONT)
    save("seed", seed)
    out = []
    for g in ["all", *r.GROUPS]:
        for k in ARMS:
            v = [d for d in rows if d["arm"] == k and (g == "all" or d["group"] == g)]
            w = aggregate(v, "arm seed", CONT)
            [entry] = aggregate(w, "arm", CONT)
            out.append(
                dict(
                    group=g,
                    attempts=len(v),
                    legal=sum(z["legal"] for z in v),
                    wins=sum(z["success"] for z in v),
                    **{key: sum(z[key] for z in v) for key in RATES[1:]},
                    **entry,
                )
            )
    save(table, out)


def report():
    import precise_insertion as pi
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    m, weights = locked()
    assert (OUT / "complete").exists()
    assert len(list(OUT.glob("*/*/*/record.json"))) == len(m["order"]) == 36
    curves = OUT / "curves"
    curves.mkdir(exist_ok=True)
    rows = []
    pairs = []
    with r.loop.gx.once.frozen_source() as (j, models, validator, _):
        heads = {k: r.make_head(weights, k).requires_grad_(False) for k in ARMS}
        renderer = j.CandidateRenderer("cpu")
        for (s, g), block in pi.groups(
            [dict(seed=s, group=g, arm=k) for g, k, s in m["order"]], "seed group"
        ).items():
            data = {}
            for trial in block:
                k = trial["arm"]
                row, a, b, met = episode((g, k, s), models["actor"])
                if met is not None:
                    # Separate differences between resets from differences between methods.
                    d = r.old.replay.observations(a, 1)
                    d["low"] = d["low"].cuda()
                    for arm in ARMS:
                        stream = r.Stream(arm, models["encoder"], heads[arm], renderer, validator)
                        pred, status = stream(d, 0)
                        assert status == "ok"
                        np.testing.assert_array_equal(pred[0].cpu().numpy(), a["online_pose"][0])
                    row["common_first_replay"] = len(ARMS)
                    np.savez_compressed(curves / f"{g}_{k}_{s}.npz", **met)
                data[k] = row, a, b, met
                rows.append(row)
            pairs.extend(pair(data[x], data[y]) for x, y in PAIRS)
            print("CHECKED", s, g, flush=True)
    assert all(pair_row["same_placement"] for pair_row in pairs)
    assert len(pairs) == 36 and sum(v["steps"] for v in rows) <= 36 * 255
    save("episodes", rows)
    save("paired", pairs)
    summarize(rows)
    # Each arm sees the same offsets for this secondary estimate.
    common = [
        row
        for block in pi.groups(rows, "seed group").values()
        if all(item["legal"] for item in block)
        for row in block
    ]
    summarize(common, "summary_matched")
    contrasts(pairs)


if __name__ == "__main__":
    r.old.kit(report)
