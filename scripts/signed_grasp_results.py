"""Paired summaries of the signed physical holds and frozen-model replays."""

import argparse

import numpy as np
from bridge_exploration import write
from frozen_pose_source import columns, rot, table
from signed_grasp_observations import (
    AXES,
    DEAD,
    OUT,
    classify,
    delta,
    historical,
    library,
    physical,
    records,
    sign,
)


def analyze(fs):
    _, lib = library()
    with np.load(OUT.parent / "grasp-prior-hybrid-ablation-v1/cad_points.npz") as points:
        x = points["xyz_mm"]
    retrieval = []
    updates = []
    interventions = []
    named = []
    for (g, axis, cmd), f in fs.items():
        key = {"group": g, "axis": axis, "cmd": cmd, "index": f["index"]}
        center = fs[g, "center", 0.0]["label_pose"]
        j = 4 if axis == "ry" else 0
        tol = DEAD.get(axis, 0.01)
        gt = f["label_pose"].astype(float)
        tcp = f["tcp_in_fixture"]
        cg = np.load(OUT / f"cad_{f['index']:02}.npz")
        seq = cg["path"]
        win = int(cg["winner"])

        def measure(h, gt=gt, tcp=tcp):
            e = delta(h, gt)
            ef = rot(tcp).apply(e[:3])
            mm = np.linalg.norm(e[:3])
            deg = np.linalg.norm(e[3:])
            add = np.linalg.norm((rot(h).apply(x) - rot(gt).apply(x)) + e[:3], axis=1).mean()
            return dict(
                mm=mm,
                deg=deg,
                ADD=add,
                strict=int(np.linalg.norm(ef[:2]) < 0.15 and abs(ef[2]) < 0.2 and deg < 0.25),
                **columns("err", e),
            )

        libmm = 1000 * np.linalg.norm(lib[:, :3] - gt[:3], axis=1)
        libdeg = (rot(lib) * rot(gt).inv()).magnitude() * 180 / np.pi
        dist = np.hypot(libmm / 0.15, libdeg / 0.25)
        relative = (
            (lib[:, 0] - center[0]) * 1000
            if j == 0
            else (rot(lib) * rot(center).inv()).as_rotvec(degrees=True)[:, 1]
        )
        close = (libmm < 0.15) & (libdeg < 0.25)
        for name, cost, ids in [
            ("geometry", cg["lib_geo"], cg["geo_ids"]),
            ("rgb", cg["lib_rgb"], cg["rgb_ids"]),
        ]:
            order = np.flatnonzero(np.isfinite(cost))
            order = order[np.lexsort((order, cost[order]))]
            nearest = order[np.argmin(dist[order])]
            ok = np.sign(relative) == f["truth"]
            ok &= abs(relative) > tol
            matches = np.flatnonzero(ok[order])
            best = ids[np.argmin(dist[ids])]
            retrieval.append(
                dict(
                    **key,
                    stage=name,
                    rankable=len(order),
                    id1=ids[0],
                    best_id=best,
                    top1_mm=libmm[ids[0]],
                    top1_deg=libdeg[ids[0]],
                    best_mm=libmm[best],
                    best_deg=libdeg[best],
                    full_near=close[order].sum(),
                    top_near=close[ids].sum(),
                    nearest_id=nearest,
                    nearest_rank=1 + np.flatnonzero(order == nearest)[0],
                    nearest_in8=int(nearest in ids),
                    sign_count8=sum(ok[ids]),
                    sign_rank=1 + matches[0] if len(matches) else None,
                    common_cost=cg["common_geo_cost" if name == "geometry" else "common_rgb_cost"],
                )
            )
        for turn in range(2):
            for slot in range(seq.shape[1]):
                h = seq[turn, slot]
                after = seq[turn + 1, slot]
                m = measure(h)
                n = measure(after)
                raw = cg["raw"][turn, slot]
                need = cg["need"][turn, slot]
                # Network normalization is 1 mm / 1 degree per unit. Register target and output same tick.
                updates.append(
                    dict(
                        **key,
                        turn=turn + 1,
                        slot=slot,
                        selected=int(win == slot),
                        legal=int(cg["legal"][turn + 1, slot]),
                        **columns("raw", raw),
                        **columns("need", need),
                        **{"before_" + k: v for k, v in m.items()},
                        **{"after_" + k: v for k, v in n.items()},
                    )
                )
        ok = cg["legal"][-1].copy()
        ok[0] = False
        ds = [np.hypot(k["mm"] / 0.15, k["deg"] / 0.25) for k in map(measure, seq[-1])]
        oracle = int(np.argmin(np.where(ok, ds, np.inf)))
        for name, h in [
            ("common", seq[0, 0]),
            ("common1", seq[1, 0]),
            ("common2", seq[2, 0]),
            ("geo1", lib[cg["geo_ids"][0]]),
            ("rgb1", lib[cg["rgb_ids"][0]]),
            ("winner0", seq[0, win]),
            ("winner1", seq[1, win]),
            ("winner", seq[-1, win]),
            ("oracle", seq[-1, oracle]),
        ]:
            e = delta(h, center)
            result_sign = sign(e[j], tol)
            named.append(
                dict(
                    **key,
                    stage=name,
                    actual_sign=f["truth"],
                    predicted_sign=result_sign,
                    **{f"pose_{i}": v for i, v in enumerate(h)},
                    **columns("relative", e),
                    **measure(h),
                    oracle_slot=oracle,
                    winner_slot=win,
                    any_strict=int(any(measure(q)["strict"] for q in seq[-1, 1:][ok[1:]])),
                )
            )
        with np.load(OUT / f"intervene_{f['index']:02}.npz") as a:
            for name in (
                "normal",
                "rgb_only",
                "low_only",
                "zero_diff",
                "swap_diff",
                "swap_memory",
                "center_opening",
                "center_memory",
            ):
                f["mem_" + name] = a["mem_" + name]
                diff = a[name] - a["normal"]
                interventions.append(
                    dict(
                        **key,
                        mode=name,
                        **columns("raw", a[name]),
                        **columns("delta", diff),
                        delta_l2=np.linalg.norm(diff),
                        memory_change=np.linalg.norm(a["mem_" + name] - a["mem_normal"]),
                        memory_center=np.linalg.norm(a["mem_" + name] - a["mem_center_memory"]),
                    )
                )
    for name, rows in [
        ("ranking", retrieval),
        ("corrections", updates),
        ("estimates", named),
        ("intervention", interventions),
    ]:
        write(OUT / (name + ".csv"), rows)
    pairs = []
    for (g, ax, c), f in fs.items():
        if c <= 0 or (g, ax, -c) not in fs:
            continue
        # Sort by actual physical sign, not the nominal local-Ry label.
        j = AXES.index(ax)
        neg, pos = sorted(
            [f, fs[g, ax, -c]], key=lambda v: delta(v["label_pose"], fs[g, "center", 0.0]["label_pose"])[j]
        )
        d = delta(pos["label_pose"], neg["label_pose"])[j]
        for stage in ("geo1", "rgb1", "common1", "common2", "winner", "oracle"):
            s = [
                next(r for r in named if r["index"] == v["index"] and r["stage"] == stage)
                for v in [neg, pos]
            ]
            base = next(
                r for r in named if r["index"] == fs[g, "center", 0.0]["index"] and r["stage"] == stage
            )

            # The center method's output expressed relative to center GT; use desired axis, including Ry.
            def pose(r):
                return np.array([r[f"pose_{i}"] for i in range(7)])

            separation = delta(pose(s[1]), pose(s[0]))[j]
            responses = [delta(pose(v), pose(base))[j] for v in s]
            negraw, posraw = [
                next(r for r in updates if r["index"] == v["index"] and r["turn"] == 1 and r["slot"] == 0)
                for v in (neg, pos)
            ]
            pairs.append(
                {
                    "group": g,
                    "axis": ax,
                    "amplitude": c,
                    "stage": stage,
                    "neg_index": neg["index"],
                    "pos_index": pos["index"],
                    "genuine": int(neg["truth"] == -1 and pos["truth"] == 1),
                    "actual_separation": d,
                    "estimate_separation": separation,
                    "slope": (separation) / d if abs(d) > DEAD[ax] else np.nan,
                    "neg_centered": responses[0],
                    "pos_centered": responses[1],
                    "both_sign": int(responses[0] < -DEAD[ax] and responses[1] > DEAD[ax]),
                    "ordered": int(separation > DEAD[ax]),
                    "common_need_minus": negraw["need_" + ax],
                    "common_need_plus": posraw["need_" + ax],
                    "common_raw_minus": negraw["raw_" + ax],
                    "common_raw_plus": posraw["raw_" + ax],
                }
            )
    write(OUT / "direction_pairs.csv", pairs)


def aggregate(filename, keys, metrics):
    from collections import defaultdict

    groups = defaultdict(list)
    for row in table(OUT / (filename + ".csv")):
        groups[tuple(row[k] for k in keys)].append(row)
    summary = []
    for group, rows in groups.items():
        for metric in metrics:
            values = np.array([float(r[metric]) for r in rows if r[metric] not in ("", "None")])
            values = values[np.isfinite(values)]
            if len(values):
                summary.append(
                    dict(
                        **dict(zip(keys, group)),
                        metric=metric,
                        n=len(values),
                        mean=values.mean(),
                        median=np.median(values),
                        minimum=values.min(),
                        maximum=values.max(),
                    )
                )
    write(OUT / (filename + "_summary.csv"), summary)


def summaries():
    aggregate(
        "physics",
        ("axis", "cmd"),
        [
            *AXES,
            "opening_mm",
            "load_L",
            "load_R",
            "grip_dx",
            "grip_dz",
            "max_drift_mm",
            "max_drift_deg",
            "speed_mm_s",
            "speed_deg_s",
        ],
    )
    aggregate(
        "observation_pairs",
        ("axis", "amp", "kind"),
        [
            f"{k}{side}"
            for k in ("rgb_all", "rgb_contact", "rgb_outside", "dice_diff_", "boundary_px_")
            for side in ("L", "R")
        ]
        + ["opening_diff_um", "load_max_diff", *AXES],
    )
    aggregate(
        "ranking",
        ("axis", "stage"),
        [
            "nearest_rank",
            "nearest_in8",
            "sign_count8",
            "sign_rank",
            "top_near",
            "full_near",
            "common_cost",
            "best_mm",
            "best_deg",
        ],
    )
    aggregate(
        "estimates",
        ("axis", "stage"),
        ["mm", "deg", "ADD", "strict", "any_strict", *["err_" + k for k in AXES]],
    )
    aggregate(
        "direction_pairs",
        ("axis", "amplitude", "stage"),
        ["genuine", "actual_separation", "estimate_separation", "slope", "ordered", "both_sign"],
    )
    aggregate(
        "intervention",
        ("axis", "mode"),
        ["delta_l2", "delta_x", "delta_ry", "memory_change", "memory_center"],
    )
    groups = {}
    for r in table(OUT / "corrections.csv"):
        axis = r["axis"]
        for name, include in [
            ("common", int(r["slot"]) == 0),
            ("top8", int(r["slot"]) > 0),
            ("winner", int(r["selected"])),
        ]:
            if include:
                groups.setdefault((axis, int(r["turn"]), name), []).append(r)
    rows = []
    for (axis, turn, name), rs in groups.items():
        for dof in ("x", "ry"):
            raw = np.array([float(r["raw_" + dof]) for r in rs])
            need = np.array([float(r["need_" + dof]) for r in rs])
            # Dead zones in normalized head units (1 mm / 1 degree).
            use = abs(need) > DEAD[dof]
            match = (raw * need > 0) & (abs(raw) > 0.001) & use
            rows.append(
                {
                    "axis": axis,
                    "turn": turn,
                    "kind": name,
                    "dof": dof,
                    "n": len(rs),
                    "required": int(use.sum()),
                    "resolved": int(((abs(raw) > 0.001) & use).sum()),
                    "correct": int(match.sum()),
                    "median_ratio": np.median(abs(raw[use] / need[use])) if use.any() else np.nan,
                    "add_improved": sum(float(r["after_ADD"]) < float(r["before_ADD"]) for r in rs),
                    "strict_ejected": sum(
                        int(r["before_strict"]) and not int(r["after_strict"]) for r in rs
                    ),
                }
            )
    write(OUT / "correction_summary.csv", rows)


def figures(fs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import binary_erosion

    groups = sorted({k[0] for k in fs})
    fig, axes = plt.subplots(4, len(groups), figsize=(12, 9), squeeze=False)
    for ax_row, (ax, amp) in enumerate([("x", 0.15), ("x", 0.30), ("ry", 0.25), ("ry", 0.50)]):
        for g, plot in zip(groups, axes[ax_row]):
            if (g, ax, -amp) not in fs or (g, ax, amp) not in fs:
                continue
            f, h = fs[g, ax, -amp], fs[g, ax, amp]
            imgs = []
            for side in (0, 1):
                # Chromatic absolute difference, identical 4x display gain in every panel.
                v = np.clip(4 * np.abs(f["rgb"][side].astype(float) - h["rgb"][side]), 0, 255).astype(
                    "uint8"
                )
                for q, color in ((f, [255, 80, 80]), (h, [40, 240, 255])):
                    mask = q["observed"][side]
                    v[mask ^ binary_erosion(mask)] = color
                imgs.append(v)
            plot.imshow(np.hstack(imgs))
            plot.axis("off")
            plot.set_title(f"{g}   {ax} ±{amp}   L | R")
    fig.suptitle("Physical signed pairs: |RGB difference| ×4, preset − / + mask edges red / cyan")
    fig.tight_layout()
    fig.savefig(OUT / "paired_rgb_masks.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("history", "observations", "all"))
    stage = parser.parse_args().stage
    if stage == "history":
        historical()
    else:
        fs = records()
        physical(fs)
        if stage == "all":
            analyze(fs)
        classify(fs)
        figures(fs)
        if stage == "all":
            summaries()
