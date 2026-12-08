"""Descriptive historical and leave-one-base-out signed grasp observations."""

import ast
import re
from itertools import combinations
from pathlib import Path

import numpy as np
from bridge_exploration import write
from feedback_00015 import rot
from pose_while_inserting.contact_masks import RGBSupport, compare_masks
from pose_while_inserting.signed_grasp import OUT

CACHE = OUT.parents[2]
AXES = ("x", "y", "z", "rx", "ry", "rz")
DEAD = {"x": 0.01, "ry": 0.02}  # measured CAD origin mm / TCP-axis SO(3) degrees


def library():
    import pose_while_inserting

    with np.load(Path(pose_while_inserting.__file__).parent / "data/inhand_00015.npz") as f:
        return f["nominal"], f["poses"]


def delta(h, g):
    return np.r_[(h[:3] - g[:3]) * 1000, (rot(h) * rot(g).inv()).as_rotvec(degrees=True)]


def grip(h):
    return h[:3] + rot(h).apply([0, 0, 0.0395])


def sign(value, dead):
    return int(np.sign(value)) if abs(value) > dead else 0


def detail(a, b):
    av = a["available"] & b["available"]
    valid = a["valid"] & b["valid"]
    m = a["observed"]
    n = b["observed"]
    comp = compare_masks(m, n, valid, av, True, return_channels=False)
    diff = np.abs(
        (a["rgb"].astype(float) - a["background"]) - (b["rgb"].astype(float) - b["background"])
    ).mean(-1)
    out = {}
    for j, s in enumerate(("L", "R")):
        for label, sel in [
            ("all", valid[j]),
            ("contact", valid[j] & (m[j] | n[j])),
            ("outside", valid[j] & ~(m[j] | n[j])),
        ]:
            out["rgb_" + label + s] = diff[j][sel].mean() if sel.any() else np.nan
        out["dice_diff_" + s] = 1 - comp["dice"][j]
        out["boundary_px_" + s] = comp["boundary_px"][j]
    return out


def historical():
    OUT.mkdir(parents=True, exist_ok=True)
    nom, _ = library()
    rows = []
    frames = []
    extractor = RGBSupport()
    with np.load(CACHE / "ws-rgb/no_contact.npz") as f:
        bg = f["rgb"]
    for filename, log, seed in [
        ("frames", CACHE / "first-pose-collect.log", 41),
        ("expanded_raw", CACHE / "first-pose/expanded_collect.log", 1481),
    ]:
        holds = re.findall(
            r"^HOLD .*?pair_normal_N_min_mean (\[[^\]]+\]) (\[[^\]]+\]) max_rel_mm_deg ([\d.e+-]+) ([\d.e+-]+)",
            log.read_text(),
            re.MULTILINE,
        )
        rng = np.random.default_rng(seed)
        with np.load(CACHE / "first-pose" / (filename + ".npz")) as f:
            assert len(holds) == len(f["episode"])
            d = {
                k: f[k][f["split"] == "train"]
                for k in (
                    "rgb",
                    "label_pose",
                    "valid",
                    "reference_m",
                    "episode",
                    "joint_position_m",
                    "opening_m",
                )
            }
        for i, h in enumerate(d["label_pose"]):
            px, pz, ry = rng.uniform([-1.3, -3, -2], [1.3, 6, 2])
            e = delta(h, nom)
            dg = 1000 * (grip(h) - grip(nom))
            loads = ast.literal_eval(holds[i][1])
            r = dict(
                episode=d["episode"][i],
                preset_tcp_x_mm=px,
                preset_pad_z_mm=pz,
                preset_local_ry_deg=ry,
                grip_dx=dg[0],
                grip_dz=dg[2],
                opening_mm=d["opening_m"][i] * 1000,
                load_L=loads[0],
                load_R=loads[1],
                drift_mm=holds[i][2],
                drift_deg=holds[i][3],
                **dict(zip(AXES, e)),
            )
            rows.append(r)
            f = {k: v[i] for k, v in d.items()}
            f.update(background=bg, available=f["valid"].any(axis=(1, 2)))
            f["observed"] = extractor.extract(f["rgb"], bg, f["valid"], f["available"])
            frames.append(f)
    assert len(rows) == 48
    write(OUT / "history.csv", rows)
    np.savez_compressed(
        OUT / "history_observations.npz", **{k: np.stack([f[k] for f in frames]) for k in frames[0]}
    )
    # Distinct grasps only. Near and far bins are joint geometry, with no causal interpretation.
    result = []
    for i, j in combinations(range(48), 2):
        e = delta(frames[i]["label_pose"], frames[j]["label_pose"])
        result.append(
            dict(
                a=rows[i]["episode"],
                b=rows[j]["episode"],
                mm=np.linalg.norm(e[:3]),
                deg=np.linalg.norm(e[3:]),
                **detail(frames[i], frames[j]),
            )
        )
    write(OUT / "history_pairs.csv", result)


def records():
    fs = {}
    for p in sorted(OUT.glob("grasp_[0-9][0-9].npz")):
        with np.load(p) as f:
            v = dict(f)
        v["index"] = int(p.stem[-2:])
        fs[int(v["group"]), str(v["axis"]), float(v["cmd"])] = v
    return fs


def physical(fs):
    rows = []
    pairs = []
    nominal, _ = library()
    for (group, axis, cmd), f in fs.items():
        center = fs.get((group, "center", 0.0))
        if center is None:
            continue
        h = f["label_pose"]
        e = delta(h, center["label_pose"])
        g = 1000 * (grip(h) - grip(center["label_pose"]))
        f["truth"] = sign(e[0 if axis == "x" else 4], DEAD.get(axis, 0.02))
        row = dict(
            group=group,
            axis=axis,
            cmd=cmd,
            index=f["index"],
            measured_sign=f["truth"],
            base_z_mm=f["base_z_mm"],
            grip_dx=g[0],
            grip_dz=g[2],
            **dict(zip(AXES, e)),
            opening_mm=f["opening_m"] * 1000,
            load_L=f["normal_n"][0],
            load_R=f["normal_n"][1],
            max_drift_mm=f["hold_samples"][:, 2].max() * 1000,
            max_drift_deg=np.rad2deg(f["hold_samples"][:, 3].max()),
            speed_mm_s=np.linalg.norm(f["plug_state"][7:10]) * 1000,
            speed_deg_s=np.rad2deg(np.linalg.norm(f["plug_state"][10:13])),
        )
        initial = np.r_[
            rot(f["initial_tcp"]).inv().apply(f["initial_plug_state"][:3] - f["initial_tcp"][:3]),
            np.roll((rot(f["initial_tcp"]).inv() * rot(f["initial_plug_state"][:7])).as_quat(), 1),
        ]
        row.update(**{"placed_" + k: v for k, v in zip(AXES, delta(initial, nominal))})
        for side, mask in zip(("L", "R"), f["observed"]):
            ys, xs = np.where(mask)
            row.update({side + "_area": len(ys), side + "_cx": xs.mean(), side + "_cy": ys.mean()})
        rows.append(row)
    for (ka, a), (kb, b) in combinations(fs.items(), 2):
        g, ax, c = ka
        gg, bx, cc = kb
        if ax != bx or abs(c) != abs(cc):
            continue
        kind = "repeat" if c == cc and g != gg else "opposite" if c == -cc and g == gg else None
        if not kind:
            continue
        e = delta(a["label_pose"], b["label_pose"])
        pairs.append(
            dict(
                axis=ax,
                amp=abs(c),
                first=a["index"],
                second=b["index"],
                group=g,
                other_group=gg,
                kind=kind,
                opening_diff_um=abs(a["opening_m"] - b["opening_m"]) * 1e6,
                load_max_diff=np.abs(a["normal_n"] - b["normal_n"]).max(),
                **dict(zip(AXES, e)),
                **detail(a, b),
            )
        )
    write(OUT / "physics.csv", rows)
    write(OUT / "observation_pairs.csv", pairs)
    return rows


def classify(fs):
    # Distance to the other groups' class mean, within requested absolute amplitude.
    out = []
    for (g, ax, c), f in fs.items():
        if not c or "truth" not in f:
            continue
        train = [
            v
            for (gg, aa, cc), v in fs.items()
            if gg != g and aa == ax and abs(cc) == abs(c) and v.get("truth")
        ]

        def features(v, ax=ax):
            feats = {
                "rgb": np.where(v["valid"][..., None], v["rgb"].astype(float) - v["background"], 0),
                "mask": v["observed"].astype(float),
                "opening": np.atleast_1d(v["opening_m"]),
                "load": v["normal_n"],
                "z": np.atleast_1d(v["label_pose"][2]),
            }
            if ax == "ry":
                # GT-only nuisance controls. Never used for inference or candidate ranking.
                feats["origin_x_control"] = np.atleast_1d(v["label_pose"][0])
                feats["grip_x_control"] = np.atleast_1d(grip(v["label_pose"])[0])
            for k in ("normal", "rgb_only", "low_only"):
                if "mem_" + k in v:
                    feats["mem_" + k] = v["mem_" + k]
            return feats

        for key, x in features(f).items():
            ds = []
            for sig in (-1, 1):
                pool = [features(v)[key] for v in train if v["truth"] == sig and key in features(v)]
                ds.append(np.mean((x - np.mean(pool, axis=0)) ** 2) if pool else np.nan)
            pred = (
                int(np.sign(ds[0] - ds[1]))
                if np.isfinite(ds).all() and not np.isclose(ds[0], ds[1], atol=1e-24, rtol=1e-9)
                else 0
            )
            out.append(
                {
                    "group": g,
                    "axis": ax,
                    "cmd": c,
                    "index": f["index"],
                    "source": key,
                    "truth": f["truth"],
                    "prediction": pred,
                    "negative_mse": ds[0],
                    "positive_mse": ds[1],
                }
            )
    write(OUT / "classifications.csv", out)
    stats = []
    for ax in ("x", "ry"):
        for key in sorted({r["source"] for r in out if r["axis"] == ax}):
            rs = [r for r in out if r["axis"] == ax and r["source"] == key]
            stats.append(
                dict(
                    axis=ax,
                    source=key,
                    rows=len(rs),
                    eligible=sum(r["truth"] != 0 for r in rs),
                    decided=sum(r["truth"] != 0 and r["prediction"] != 0 for r in rs),
                    **{
                        f"t{t}_p{p}": sum(r["truth"] == t and r["prediction"] == p for r in rs)
                        for t in (-1, 0, 1)
                        for p in (-1, 0, 1)
                    },
                )
            )
    write(OUT / "confusion.csv", stats)
