"""Frozen, offline grip-X / Ry attribution. GT changes diagnostic geometry only."""

import argparse
import csv
import json
from collections import defaultdict
from functools import lru_cache
from itertools import product

import numpy as np
import torch

import grasp_initial_6d as prev

OUT = prev.OUT.parent / "grasp-initial-x-ry-attribution-v1"
DESIGN = dict(np.load(prev.OUT / "design.npz"))
P = DESIGN["prior"]
ARM = prev.ARM
LOCAL = prev.h.local
MAIN = "GG-balanced"
METHODS = ["H5", "OO", "GG", MAIN] + [e + "_" + MAIN for e in prev.ENC[1:]]
X = [0, *[s * v for v in (50, 150, 300, 500, 750, 1000, 1250) for s in (-1, 1)]]
RY = [0, *[s * v for v in (0.075, 0.15, 0.30, 0.45) for s in (-1, 1)]]
LEVELS = ["minus", "minus_half", "zero", "plus_half", "plus"]
BITS = np.array(list(product([0, 1], repeat=3)))[:, ::-1]
AXES = ["gx", "gy", "gz", "rx", "ry", "rz"]
KEYS = ["gx", "ry", "ox"]


def save(name, rows):
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def blocks(rows, *keys):
    ans = defaultdict(list)
    for r in rows:
        ans[tuple(r[k] for k in keys)].append(r)
    return ans


def split_pose(poses):
    a = prev.labels(P, poses)
    return np.column_stack([a["G"][:, 0], a["G"][:, 4], a["O"][:, 0]])


def physical():
    # Archived exact physical labels are expressed as TCP offsets from the original P.
    rows = [r for r in prev.read("frames") if r["arm"] in ("five", "history", "L") and r["method"] == MAIN]
    assert len(rows) == 262
    for r in rows:
        meta = {k: r[k] for k in ("arm", "group", "seed")}
        name = "_".join([r["group"], r["arm"], r["seed"]]) if r["arm"] == "L" else "_".join(meta.values())
        gt = prev.reconstruct(P, np.array([float(r["true_" + k]) for k in prev.AX]), "O")
        with np.load(prev.OUT / "frames" / (name + ".npz")) as a:
            predictions = np.stack([a[m] for m in METHODS])
        yield meta, gt, predictions


def plan():
    OUT.mkdir()
    (OUT / "samples").mkdir()
    (OUT / "motion").mkdir()
    rows = list(physical())
    assert (
        len(
            [b for b in blocks([m for m, _, _ in rows if m["arm"] == "five"], "seed").values() if len(b) == 5]
        )
        == 27
    )
    v = {
        "source": str(prev.OUT),
        "heads": METHODS,
        "prior": P.tolist(),
        "x_um": X,
        "ry_deg": RY,
        "episodes": np.unique(DESIGN["episode"][3888:4400]).tolist(),
        "bootstrap": [20261218, 20000],
        "distances": "training grip SD, Euclidean, full 6D and gx/ry",
        "pairs": "fixed gx or fixed ox vs ry=0",
        "interventions": ["none", "grip X", "Ry", "both", "full GT"],
        "samples": [m for m, _, _ in rows],
    }
    (OUT / "manifest.json").write_text(json.dumps(v, indent=2))


def contexts(shard):
    _, data = prev.h.raw_pool()
    for ep in np.unique(DESIGN["episode"][3888:4400])[shard::2]:
        (i,) = np.flatnonzero(data["episode"] == ep)
        d = {
            k: data[k][i : i + 1]
            for k in (
                "valid",
                "joint_position_m",
                "reference_m",
                "arm_q",
                "tcp_in_fixture",
                "opening_m",
                "previous_action",
            )
        }
        d["reference_error"] = np.zeros((1, 6))
        d["low"] = prev.s.poses(d)[0]
        yield "grid_" + str(ep), d, None
    rows = [x for x in physical() if x[0]["arm"] == "five"]
    for m, gt, preds in rows[shard::2]:
        path = prev.nl.OUT / m["group"] / m["seed"] / "frame.npz"
        with np.load(path) as a:
            np.testing.assert_allclose(prev.rot(a["label_pose"][0]), prev.rot(gt), atol=1e-10)
            d = LOCAL.prev.inputs(a)
            assert a["available"][0].all()
        yield m["group"] + "_" + m["seed"], d, (gt, preds)


def candidates(target):
    if target is not None:
        gt = target[0]
        y = prev.labels(P, gt[None])["G"][0]
        poses = prev.reconstruct(P, y * BITS[:, [0, 2, 2, 2, 1, 2]], "G")
        np.testing.assert_allclose(poses[-1, :3], gt[:3], atol=1e-14)
        poses[-1] = gt
        return poses, [(i, 0, "counter") for i in range(8)]
    ids = [(x, y, c) for x in X for y in RY for c in (["G", "O"] if y else ["G"])]
    states = []
    for x, y, c in ids:
        pose = prev.reconstruct(P, np.array([x, 0, 0, 0, y, 0]), "G")
        # Keep grip Y/Z identical between the two families. Change only grip X.
        if c == "O":
            pose[0] = P[0] + x * 1e-6
        states.append(pose)
    return np.stack(states), ids


@torch.no_grad()
def render(shard):
    assert shard in (0, 1)
    probes, renderer = prev.s.frozen()
    heads = dict(np.load(prev.OUT / "locked.npz"))
    cnn = {}

    def capture(key):
        def hook(module, args, result):
            cnn[key] = result.detach().numpy().copy()

        return hook

    hooks = [ctx[1].image.cnn.register_forward_hook(capture(e)) for e, (ctx, _) in probes.items()]

    def encode(rgb):
        return {e: LOCAL.spatial(f.encode(rgb)) for e, f in frames.items()}

    for num, (name, d, target) in enumerate(contexts(shard)):
        dst = OUT / "samples" / (name + ".npz")
        if dst.exists():
            continue
        invalid = {}
        poses, ids = candidates(target)
        poses[0] = P
        pred = np.full((len(METHODS), len(ids), 7), np.nan)
        distances = np.full((len(prev.ENC), len(ids), 4), np.nan)
        for i, (pose, (x, y, center)) in enumerate(zip(poses, ids)):
            rgb = LOCAL.render(renderer, pose, d, str(i), invalid)
            if rgb is None:
                if i == 0:
                    break
                if not y:
                    base = None
                continue
            if i == 0:
                actual = d.get("images")
                d["images"] = torch.from_numpy(rgb)
                frames = {e: prev.s.Frame(ctx, d) for e, (ctx, _) in probes.items()}
                ref = {e: LOCAL.spatial(f.m) for e, f in frames.items()}
            mem = ref if i == 0 else encode(rgb)
            if target is None:
                if y == 0:
                    base, zero, start = rgb, mem, cnn.copy()
                for j, e in enumerate(prev.ENC if base is not None else []):
                    diff = rgb[0].astype(float) - base[0]
                    distances[j, i] = [
                        *np.sqrt(np.mean(diff**2, axis=(1, 2, 3))),
                        np.linalg.norm(cnn[e] - start[e]) / np.linalg.norm(start[e]),
                        np.linalg.norm(mem[e] - zero[e]) / np.linalg.norm(zero[e]),
                    ]
            for j, m in enumerate(METHODS):
                e, key = m.split("_") if "_" in m else ("current", m)
                w = heads[e + "_" + key]
                pred[j, i] = prev.reconstruct(P, (mem[e] - ref[e]).astype(float) @ w, prev.frame_of(key))
        if target is not None and "0" not in invalid:
            obs = encode(actual)
            for j, m in enumerate(METHODS):
                e, key = m.split("_") if "_" in m else ("current", m)
                q = prev.reconstruct(
                    P, (obs[e] - ref[e]).astype(float) @ heads[e + "_" + key], prev.frame_of(key)
                )
                np.testing.assert_allclose(q, target[1][j], atol=1e-10, rtol=0)
        np.savez(dst, poses=poses, pred=pred, dist=distances, invalid=json.dumps(invalid))
        if target is None or num % 10 == 0:
            print(name, len(invalid), flush=True)
    for h in hooks:
        h.remove()


def initial(pose, truth):
    # Rotate residual components in TCP, keeping the selected grip point fixed.
    err = prev.labels(truth, pose[None])["G"][0]
    interventions = np.tile(err, (3, 1))
    interventions[[0, 2], 0] = 0
    interventions[[1, 2], 4] = 0
    corrected = prev.reconstruct(truth, interventions, "G")
    np.testing.assert_allclose(prev.labels(truth, corrected)["G"], interventions, atol=1e-9)
    return corrected


@torch.no_grad()
def motion():
    import grasp_dynamic_attribution as dyn

    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    tags = [a + "_" + b for a in "BCDAE" for b in ("hold", "D")]
    ref_tags = [MAIN + "_hold", MAIN + "_D", "41", "43"]
    with prev.old.loop.gx.once.frozen_source() as (_, models, _, _):
        for i, k in enumerate(dyn.ROWS):
            if k["arm"] != "L":
                continue
            src, name = prev.old.replay.paths(k)
            dst = OUT / "motion" / name
            if dst.exists():
                with np.load(dst) as f:
                    rows.extend(json.loads(str(f["rows"])))
                continue
            v, _, _, d = dyn.archived(i)
            gt = v["gt"]
            n = len(gt)
            with np.load(prev.OUT / "frames" / name) as a:
                starts = initial(a[MAIN], gt[0])
            with np.load(src) as z:
                fixture = prev.rot(z["tcp_in_fixture"][:n])
            est, xyz = [], []
            for p in starts:
                rr, dp = prev.old.compose(np.stack([np.zeros_like(d), d]), prev.rot(p))
                est.extend(rr)
                xyz.extend(dp + p[:3] * 1e6)
            est = np.stack(est)
            xyz = np.stack(xyz)
            r = prev.rot(gt)
            true = gt[:, :3] * 1e6
            hand = prev.pack(est, xyz * 1e-6)
            shift = xyz - true
            xyz_f = (fixture @ shift[..., None])[..., 0]
            terms = dyn.point_terms(
                np.concatenate([est, xyz[..., None]], -1),
                np.concatenate([r, true[..., None]], -1),
                prev.cad_products(),
            )
            curves = {key: terms[key] for key in ("add", "dynamic_add", "init_sq", "motion_sq", "cross")}
            curves.update(
                tip=prev.norm(shift + (est - r) @ prev.edge().mean(0)),
                lateral=prev.norm(xyz_f[..., :2]),
                axial=abs(xyz_f[..., 2]),
                angle=prev.old.angle(est @ r.transpose(0, 2, 1)),
            )
            stats, commands = dyn.commands(models["actor"], src, np.concatenate([hand, gt[None]]))
            for key in ("input18", "tcp", "tcp_deg"):
                curves[key] = stats[key][:-1]
            # Reuse the two already evaluated endpoint initializations, including Actor replay.
            for root, folder, ref in [
                (prev.OUT, "trajectory", ref_tags[:2]),
                (dyn.OUT, "geometry", ref_tags[2:]),
            ]:
                with np.load(root / folder / name) as geo, np.load(root / "commands" / name) as cmd:
                    for key, val in curves.items():
                        obj = cmd if key in stats else geo
                        col = "rotation" if key == "angle" and root == dyn.OUT else key
                        ix = [list(obj["methods"]).index(m) for m in ref]
                        curves[key] = np.concatenate([val, obj[col][ix]])
                    np.testing.assert_array_equal(commands["tcp_action"][-1], cmd["tcp_action"][-1])
            out = [
                dict(
                    prev.old.replay.meta(k),
                    method=m,
                    n=n,
                    **{key: float(val[j].mean()) for key, val in curves.items()},
                )
                for j, m in enumerate(tags)
            ]
            np.savez(
                dst,
                methods=tags,
                hand_methods=tags[:6],
                hand=hand,
                control_methods=tags[:6] + ["GT"],
                **commands,
                **curves,
                rows=json.dumps(out),
            )
            rows.extend(out)
            if len(rows) % 100 == 0:
                print("motion", len(rows) // 10, flush=True)
    assert len(rows) == 870 and sum(r["n"] for r in rows) == 87 * 255 * 10
    save("motion", rows)


def mobius(values):
    # Bits ordered from least to most significant. Include the empty subset.
    out = values.copy()
    for i in (1, 2, 4):
        for k in range(8):
            if k & i:
                out[k] -= out[k - i]
    np.testing.assert_allclose(out.sum(0), values[-1], atol=1e-9)
    return out


def lever(estimate, gt):
    from scipy.spatial.transform import Rotation

    r0 = prev.rot(gt)
    a = r0 @ ARM * 1e6
    om = Rotation.from_matrix(prev.rot(estimate) @ r0.T).as_rotvec()
    shifts = a - Rotation.from_rotvec(BITS * om).apply(a)
    terms = mobius(shifts)
    shap = (BITS / np.maximum(BITS.sum(1, keepdims=True), 1)).T @ terms
    np.testing.assert_allclose(shap.sum(0), shifts[-1], atol=1e-9)
    linear = -np.cross(np.eye(3) * om, a)
    return shap[:, 0], linear[:, 0]


def measurement(meta, gt, preds):
    true = split_pose(gt[None])[0]
    delta = (preds[:, :3] - gt[:3]) * 1e6
    arm = -((prev.rot(preds) - prev.rot(gt)) @ ARM) * 1e6
    grip = prev.labels(gt, preds)["G"][:, :3]
    np.testing.assert_allclose(delta, grip + arm, atol=1e-9)
    for m, p, values, vec, lv, gg in zip(METHODS, preds, split_pose(preds), delta, arm, grip):
        o, g, a = vec[0], gg[0], lv[0]
        np.testing.assert_allclose(o * o, g * g + a * a + 2 * g * a, atol=1e-7)
        phi, lin = lever(p, gt)
        np.testing.assert_allclose(phi.sum(), a, atol=1e-9)
        sign = np.sign(true[2])
        row = dict(
            meta,
            method=m,
            lever=a,
            abs_lever=abs(a),
            grip_sq=g * g,
            lever_sq=a * a,
            cross=2 * g * a,
            origin_sq=o * o,
            aligned=int(g * a > 0),
            opposed=int(g * a < 0),
            cancel=abs(g) + abs(a) - abs(o),
            flip=int(o * sign > 0 and g * sign <= 0),
            amplify=int(g * sign > 0 and a * sign > 0),
            grip_only=int(o * sign > 0 and g * sign > 0 and a * sign <= 0),
            linear_diff=abs(lin.sum() - a),
        )
        for key, z in zip(["origin", "grip", "rotation"], [vec, gg, lv]):
            row.update({key + "_" + ax: v for ax, v in zip("xyz", z)})
        for k, x, y in zip(AXES[3:], phi, lin):
            row[k + "_lever"] = x
            row[k + "_abs"] = abs(x)
            row[k + "_linear"] = y
            row[k + "_diff"] = abs(x - y)
        for key, t, v in zip(KEYS, true, values):
            e = v - t
            row.update({key + "_true": t, key + "_pred": v, key + "_err": e, key + "_mae": abs(e)})
            if key != "ry":
                for tag, value in {
                    "gain": v / t if abs(t) > 50 else np.nan,
                    "direction": int(v * np.sign(t) > 1) if abs(t) > 1 else np.nan,
                    "over": int(e * np.sign(t) > 0),
                    "excess": max(0, e * np.sign(t)),
                    "under": max(0, -e * np.sign(t)),
                }.items():
                    row[key + "_" + tag] = value
        yield row


def paired_curves(rows):
    result = []
    for (seed, m), part in blocks([r for r in rows if r["arm"] == "five"], "seed", "method").items():
        if len(part) != 5:
            continue
        by = {r["group"]: r for r in part}
        for key in ("ox", "gx"):
            t, v = np.array([[by[g][key + "_true"], by[g][key + "_pred"]] for g in LEVELS]).T
            assert (np.diff(t) > 0).all()
            slopes = np.diff(v) / np.diff(t)
            for i in (0, 1):
                slope = (v[-1 - i] - v[i]) / (t[-1 - i] - t[i])
                bias = v[i] - slope * t[i]
                result.append(
                    {
                        "seed": seed,
                        "method": m,
                        "axis": key,
                        "amplitude": [1000, 500][i],
                        "negative": (v[i] - v[2]) / (t[i] - t[2]),
                        "positive": (v[-1 - i] - v[2]) / (t[-1 - i] - t[2]),
                        "slope": slope,
                        "bias": bias,
                        "center": v[2] - t[2],
                        "curvature": v[2] - bias - slope * t[2],
                        "minus_over": t[i] - v[i],
                        "plus_over": v[-1 - i] - t[-1 - i],
                        "neg_segment": slopes[i],
                        "pos_segment": slopes[-1 - i],
                    }
                )
    assert len(result) == 27 * len(METHODS) * 4
    return result


def factorial(meta, gt, obs):
    name = meta["group"] + "_" + meta["seed"]
    with np.load(OUT / "samples" / (name + ".npz")) as f:
        pred = f["pred"]
        poses = f["poses"]
        if json.loads(str(f["invalid"])):
            return
    true = split_pose(poses)
    np.testing.assert_allclose(true[-1], split_pose(gt[None])[0], atol=1e-8)
    for m, states, actual in zip(METHODS, pred, split_pose(obs)):
        err = split_pose(states) - true
        d = mobius(err)
        reality = actual - true[-1]
        gap = reality - err[-1]
        np.testing.assert_allclose(d[0], 0, atol=1e-8)
        np.testing.assert_allclose(d.sum(0) + gap, reality, atol=1e-8)
        for j, key in enumerate(KEYS):
            row = dict(
                meta,
                method=m,
                axis=key,
                error=reality[j],
                mae=abs(reality[j]),
                synthetic=err[-1, j],
                syn_mae=abs(err[-1, j]),
            )
            for k, v in zip(
                ["empty", "x", "ry", "x_ry", "rest", "x_rest", "ry_rest", "triple", "gap"],
                np.r_[d[:, j], gap[j]],
            ):
                row[k] = v
                row[k + "_abs"] = abs(v)
                row[k + "_removed"] = abs(reality[j] - v)
            row["all_ry"] = sum(row[k] for k in ["ry", "x_ry", "ry_rest", "triple"])
            row["without_ry"] = abs(reality[j] - row["all_ry"])
            yield row


def project_partial(poses):
    y = np.full((len(poses), 3), np.nan)
    ok = np.isfinite(poses).all(1)
    if ok.any():
        y[ok] = split_pose(poses[ok])
    return y


def grid():
    rows = []
    odd = []
    ids = candidates(None)[1]
    index = {key: i for i, key in enumerate(ids)}
    for path in sorted((OUT / "samples").glob("grid_*.npz")):
        ep = int(path.stem.split("_")[1])
        with np.load(path) as f:
            gt = split_pose(f["poses"])
            dist = f["dist"]
            pred = f["pred"]
        for m, poses in zip(METHODS, pred):
            enc = prev.ENC.index(m.split("_")[0]) if "_" in m else 0
            vals = project_partial(poses)
            err = vals - gt
            for i, (x, y, c) in enumerate(ids):
                ix = index[x, 0, "G"]
                iy = index[0, y, c]
                row = {
                    "context": ep,
                    "method": m,
                    "center": c,
                    "x": x,
                    "ry": y,
                    "valid": int(np.isfinite(vals[i]).all()),
                }
                row.update(zip(("left", "right", "cnn", "memory"), dist[enc, i]))
                for j, key in enumerate(KEYS):
                    inter = err[i, j] - err[ix, j] - err[iy, j] + err[0, j]
                    row.update(
                        {
                            key + "_true": gt[i, j],
                            key + "_pred": vals[i, j],
                            key + "_error": err[i, j],
                            key + "_mae": abs(err[i, j]),
                            key + "_change": vals[i, j] - vals[ix, j],
                            key + "_interaction": inter,
                            key + "_int_abs": abs(inter),
                        }
                    )
                rows.append(row)
                for axis, value, opposite in (("x", x, (-x, y, c)), ("ry", y, (x, -y, c))):
                    if value <= 0:
                        continue
                    hi = vals[i]
                    lo = vals[index[opposite]]
                    zero = vals[iy if axis == "x" else ix]
                    sub = {"context": ep, "method": m, "center": c, "x": x, "ry": y, "axis": axis}
                    for j, key in enumerate(KEYS):
                        sub[key + "_odd"] = (hi[j] - lo[j]) / 2
                        sub[key + "_even"] = (hi[j] + lo[j]) / 2 - zero[j]
                        sub[key + "_gain"] = sub[key + "_odd"] / value
                    odd.append(sub)
    assert len(rows) == 8 * 255 * len(METHODS)
    return rows, odd


def coverage(items):
    from scipy.spatial import cKDTree

    cfg = json.loads((prev.OUT / "manifest.json").read_text())
    scale = np.array(cfg["grip_sigma_m_rad"]) * prev.UNITS
    train = prev.nl.read(prev.s.base.OUT / "training.csv")
    cal = np.array([[float(r["hand_" + k]) for k in "xyzWXYZ"] for r in train])
    banks = {
        "OO": DESIGN["O"][:3888],
        "GG": DESIGN["G"][:3888],
        "balanced": DESIGN["G"][4400:],
        "val_O": DESIGN["O"][3888:4400],
        "val_G": DESIGN["G"][3888:4400],
        "calibration": cal,
    }
    labels = {k: prev.labels(P, v)["G"] for k, v in banks.items()}
    np.testing.assert_allclose(labels["calibration"].std(0), scale)
    trees = {
        (key, which): (ix, cKDTree((labels[key] / scale)[:, ix]))
        for key in ["OO", "GG", "balanced"]
        for which, ix in [("full", list(range(6))), ("pair", [0, 4])]
    }
    rows = []
    for key, values in labels.items():
        for i, v in enumerate(values):
            if key == "calibration":
                group = "all_train"
                seed = train[i]["seed"]
            else:
                j = i + {"val_O": 3888, "val_G": 3888, "balanced": 4400}.get(key, 0)
                group = str(round(DESIGN["nominal"][j, 0] * 1e6))
                seed = DESIGN["episode"][j]
            rows.append(dict(arm=key, group=group, seed=seed, index=i, **dict(zip(AXES, v))))
    for m, t, _ in items:
        rows.append(dict(m, index=-1, **dict(zip(AXES, prev.labels(P, t[None])["G"][0]))))
    data = np.array([[r[k] for k in AXES] for r in rows])
    for (key, which), (ix, tree) in trees.items():
        dist, inds = tree.query((data / scale)[:, ix])
        for r, d, j in zip(rows, dist, inds):
            r[key + "_" + which] = d
            r[key + "_" + which + "_index"] = j
    save("coverage", rows)
    paired(
        "coverage",
        [
            {
                "arm": r["arm"],
                "group": r["group"],
                "method": design,
                "seed": r["seed"],
                "full": r[design + "_full"],
                "pair": r[design + "_pair"],
            }
            for r in rows
            if r["index"] == -1
            for design in ("OO", "GG", "balanced")
        ],
        [("balanced", "OO"), ("balanced", "GG")],
        ["full", "pair"],
    )
    corr = []
    summary = []
    for (arm, g), part in blocks(rows + [dict(r, group="all") for r in rows], "arm", "group").items():
        # Preserve all raw levels for spread and conditional ranges. Moments weight each context equally.
        weights = defaultdict(int)
        for r in part:
            weights[r["seed"]] += 1
        w = np.array([1 / weights[r["seed"]] for r in part])
        w /= w.sum()
        fields = AXES + [key + "_" + which for key, which in trees]
        mat = np.array([[r[k] for k in fields] for r in part])
        mu = w @ mat
        centered = mat - mu
        cov = (centered.T * w) @ centered
        sd = np.sqrt(cov.diagonal())
        for j, name in enumerate(fields):
            summary.append(
                {
                    "arm": arm,
                    "group": g,
                    "axis": name,
                    "n": len(part),
                    "units": len(weights),
                    "mean": mu[j],
                    "std": sd[j],
                    "min": mat[:, j].min(),
                    "median": np.median(mat[:, j]),
                    "max": mat[:, j].max(),
                }
            )
            if j < 6:
                corr.append(
                    dict(
                        arm=arm,
                        group=g,
                        axis=name,
                        **{
                            k: cov[j, l] / (sd[j] * sd[l])
                            if np.ptp(mat[:, [j, l]], axis=0).min() > 1e-9
                            else np.nan
                            for l, k in enumerate(AXES)
                        },
                    )
                )
    save("distribution", summary)
    save("correlations", corr)


def summarize(name, rows, keys, skip=()):
    save(name, rows)
    averages = []
    for values, block in blocks(rows, *keys).items():
        r = dict(zip(keys, values))
        r["n"] = len(block)
        for k in block[0]:
            if k in keys or k in skip:
                continue
            x = np.array([float(t[k]) for t in block])
            r[k] = x[np.isfinite(x)].mean() if np.isfinite(x).any() else np.nan
        averages.append(r)
    save(name + "_summary", averages)


@lru_cache(None)
def resamples(n):
    return np.random.default_rng(20261218).integers(n, size=(20000, n))


def interval(d):
    n = len(d)
    lo, hi = np.percentile(d[resamples(n)].mean(1), [2.5, 97.5])
    return {
        "n": n,
        "mean": d.mean(),
        "median": np.median(d),
        "lo": lo,
        "hi": hi,
        "better": sum(d < 0),
        "tie": sum(d == 0),
        "worse": sum(d > 0),
    }


def paired(name, rows, pairs, fields):
    seeds = []
    contrasts = []
    details = []
    avg = []
    for (arm, group), part in blocks(rows + [dict(r, group="all") for r in rows], "arm", "group").items():
        by = defaultdict(dict)
        meta = {"arm": arm, "group": group}
        for (m, seed), block in blocks(part, "method", "seed").items():
            values = {k: np.mean([float(r[k]) for r in block]) for k in fields}
            seeds.append(dict(meta, method=m, seed=seed, **values))
            by[m][seed] = np.array(list(values.values()))
        for m, v in by.items():
            avg.append(dict(meta, method=m, n=len(v), **dict(zip(fields, np.mean(list(v.values()), axis=0)))))
        for a, b in pairs:
            ids = sorted(by[a].keys() & by[b].keys())
            d = np.stack([by[a][s] - by[b][s] for s in ids])
            tag = dict(meta, contrast=a + ":" + b)
            for s, y in zip(ids, d):
                details.append(dict(tag, seed=s, **dict(zip(fields, y))))
            for key, col in zip(fields, d.T):
                contrasts.append(dict(tag, metric=key, **interval(col)))
    for suffix, table in [("seeds", seeds), ("means", avg), ("pairs", details), ("ci", contrasts)]:
        save(name + "_" + suffix, table)


def tables():
    items = list(physical())
    phys = [r for args in items for r in measurement(*args)]
    summarize("physical", phys, ["arm", "group", "method"], ["seed"])
    near = [r for r in phys if abs(r["ox_true"]) <= 50]
    summarize("near", near, ["arm", "method"], ["seed", "group"])
    curves = paired_curves(phys)
    summarize("curves", curves, ["method", "axis", "amplitude"], ["seed"])
    asymmetry = []
    for (m, key, a), part in blocks(curves, "method", "axis", "amplitude").items():
        for left, right in [("positive", "negative"), ("plus_over", "minus_over")]:
            d = np.array([r[left] - r[right] for r in part])
            s = interval(d)
            s["negative_count"] = s.pop("better")
            s["positive_count"] = s.pop("worse")
            asymmetry.append(dict(method=m, axis=key, amplitude=a, metric=left + "-" + right, **s))
    save("asymmetry", asymmetry)
    for r in phys:
        assert np.isclose(r["ox_err"], r["origin_x"], atol=1e-9)
        assert r["ox_over"] == r["flip"] + r["amplify"] + r["grip_only"]
    counts = []
    for (arm, g, m), part in blocks(phys, "arm", "group", "method").items():
        counts.append(
            dict(
                arm=arm,
                group=g,
                method=m,
                n=len(part),
                **{
                    k: sum(r[k] for r in part)
                    for k in ("gx_over", "ox_over", "flip", "amplify", "grip_only", "aligned", "opposed")
                },
            )
        )
    save("counts", counts)
    paired(
        "physical",
        phys,
        [(MAIN, m) for m in METHODS if m != MAIN],
        ["gx_mae", "ox_mae", "ry_mae", "abs_lever", "gx_excess", "ox_excess"],
    )
    coverage(items)
    path = OUT / "motion.csv"
    rows = prev.nl.read(path)
    assert len(rows) == 870
    paired(
        "motion",
        rows,
        [(m + "_D", m + "_hold") for m in "ABCDE"]
        + [(m + "_" + s, "A_" + s) for m in "BCDE" for s in ["hold", "D"]],
        list(rows[0])[5:],
    )
    all_files = list((OUT / "samples").glob("*.npz"))
    assert len(all_files) == 152
    invalid = {}
    for p in all_files:
        with np.load(p) as f:
            if d := json.loads(str(f["invalid"])):
                invalid[p.stem] = d
    (OUT / "invalid.json").write_text(json.dumps(invalid, indent=2))
    fact = [r for x in items if x[0]["arm"] == "five" for r in factorial(*x)]
    summarize("factorial", fact, ["group", "method", "axis"], ["arm", "seed"])
    ci = []
    for (group, axis), part in blocks([r for r in fact if r["method"] == MAIN], "group", "axis").items():
        for field in ("x", "ry", "x_ry", "rest", "x_rest", "ry_rest", "triple", "gap", "all_ry"):
            k = "without_ry" if field == "all_ry" else field + "_removed"
            diff = np.array([r[k] - r["mae"] for r in part])
            ci.append(dict(group=group, axis=axis, removed=field, **interval(diff)))
    save("factorial_ci", ci)
    grid_rows, odd = grid()
    summarize("grid", grid_rows, ["method", "center", "x", "ry"], ["context"])
    summarize("parity", odd, ["method", "center", "x", "ry", "axis"], ["context"])
    # Quantify simple effects per context first; do not pool grid cells as replicates.
    pure = []
    for (m, ep), part in blocks(
        [r for r in grid_rows if r["center"] == "G" and r["valid"]], "method", "context"
    ).items():
        sub = {"method": m, "context": ep}
        for tag, key, cond in [
            ("x_to_ry", "ry_mae", lambda r: r["ry"] == 0 and r["x"] != 0),
            ("ry_to_x", "gx_mae", lambda r: r["x"] == 0 and r["ry"] != 0),
            ("pure_x", "gx_mae", lambda r: r["ry"] == 0 and r["x"] != 0),
            ("pure_ry", "ry_mae", lambda r: r["x"] == 0 and r["ry"] != 0),
            ("coupled_x", "gx_int_abs", lambda r: r["x"] != 0 and r["ry"] != 0),
            ("coupled_ry", "ry_int_abs", lambda r: r["x"] != 0 and r["ry"] != 0),
            ("coupled_origin", "ox_int_abs", lambda r: r["x"] != 0 and r["ry"] != 0),
        ]:
            sub[tag] = np.mean([r[key] for r in part if cond(r)])
        pure.append(sub)
    ambiguity = []
    for (m, c, ep), part in blocks(
        [r for r in grid_rows if r["valid"] and r["ry"] != 0], "method", "center", "context"
    ).items():
        row = {"method": m, "center": c, "context": ep}
        for key in ("left", "right", "cnn", "memory", "gx_change", "ry_change", "ox_change"):
            row[key] = np.mean([abs(r[key]) for r in part])
        row["ry_gain"] = np.mean([r["ry_change"] / r["ry"] for r in part])
        row["ry_same"] = np.mean([r["ry_change"] * r["ry"] > 0 for r in part])
        row["gx_mae"] = np.mean([abs(r["gx_change"] - (r["gx_true"] - r["x"])) for r in part])
        row["ox_mae"] = np.mean([abs(r["ox_change"] - (r["ox_true"] - r["x"])) for r in part])
        ambiguity.append(row)
    summarize("ambiguity", ambiguity, ["method", "center"], ["context"])
    summarize("response", pure, ["method"], ["context"])
    paired(
        "grid",
        [dict(r, arm="val", group="grid", seed=r["context"]) for r in pure],
        [(MAIN, m) for m in METHODS if m != MAIN],
        list(pure[0])[2:],
    )
    print("complete", len(phys), len(fact), len(grid_rows), len(invalid))


def report():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def load(f):
        return prev.nl.read(OUT / (f + ".csv"))

    def finish(f):
        plt.tight_layout()
        plt.savefig(OUT / (f + ".png"), dpi=170, bbox_inches="tight")
        plt.close()

    def vector(rows, k):
        return np.array([float(r[k]) for r in rows])

    rows = [r for r in load("physical") if r["method"] == MAIN and r["arm"] == "five"]
    offsets = ["−1", "−0.5", "0", "+0.5", "+1"]
    cols = ["#097875", "#ec952f", "#2b4274"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, fields in zip(axes, [["gx_err", "lever", "ox_err"], ["gx_mae", "abs_lever", "ox_mae"]]):
        for j, (field, label) in enumerate(zip(fields, ["Grip", "Rotation lever", "CAD origin"])):
            sub = [vector([r for r in rows if r["group"] == g], field) for g in LEVELS]
            loc = np.arange(5) + (j - 1) * 0.26
            ax.bar(loc, [x.mean() for x in sub], 0.24, label=label, color=cols[j])
            for i, x in enumerate(sub):
                ax.scatter(
                    loc[i] + np.linspace(-0.08, 0.08, len(x)), np.sort(x), s=4, color="black", alpha=0.38
                )
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(5), offsets)
        ax.set_xlabel("Nominal grasp offset (mm)")
    axes[0].set_ylabel("Signed X error (µm)")
    axes[1].set_ylabel("Absolute X error (µm)")
    axes[0].legend()
    finish("lever")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, k, title in zip(axes, ["gx", "ox"], ["Grip X", "CAD origin X"]):
        for b in blocks(rows, "seed").values():
            if len(b) != 5:
                continue
            x = vector(b, k + "_true")
            order = np.argsort(x)
            ax.plot(x[order], vector(b, k + "_pred")[order], ".-", color=cols[0], alpha=0.35, lw=0.7)
        ax.plot([-1450, 1450], [-1450, 1450], "k--", lw=1, label="Identity")
        ax.set(xlabel="Required (µm)", ylabel="Predicted (µm)", title=title + " · 27 complete seeds")
        ax.legend()
    finish("curves")
    maps = [r for r in load("grid_summary") if r["method"] == MAIN and r["center"] == "G"]
    for f, fields in [
        ("response", ["gx_pred", "ry_pred", "gx_change", "ry_change"]),
        ("interaction", ["ox_error", "gx_interaction", "ry_interaction", "ox_interaction"]),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(13, 7))
        for ax, field in zip(axes.flat, fields):
            mat = {(float(r["x"]), float(r["ry"])): float(r[field]) for r in maps}
            z = np.array([[mat[x, y] for x in sorted(X)] for y in sorted(RY)])
            bound = np.nanmax(abs(z))
            im = ax.imshow(z, origin="lower", cmap="RdBu_r", aspect="auto", vmin=-bound, vmax=bound)
            ax.set_xticks(range(len(X)), sorted(X), rotation=60)
            ax.set_yticks(range(len(RY)), sorted(RY))
            ax.set(
                xlabel="Grip X (µm)",
                ylabel="Ry (°)",
                title=field.replace("_", " ") + (" (°)" if field.startswith("ry") else " (µm)"),
            )
            fig.colorbar(im, ax=ax)
        finish(f)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    points = load("coverage")
    for ax, key in zip(axes, ["OO", "GG", "balanced"]):
        for src, c, sz in [(key, cols[0], 9), ("five", cols[1], 14)]:
            part = [r for r in points if r["arm"] == src]
            ax.scatter(vector(part, "gx"), vector(part, "ry"), color=c, s=sz, alpha=0.5, label=src)
        ax.set_xlabel("Grip X (µm)")
        ax.legend()
    axes[0].set_ylabel("Ry (°)")
    finish("coverage")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    motion = load("motion_means")
    for ax, (g, m) in zip(axes.flat, product(["all", "plus"], ["add", "tip", "tcp"])):
        for j, mode in enumerate(["hold", "D"]):
            y = [
                float(next(r[m] for r in motion if r["group"] == g and r["method"] == k + "_" + mode))
                for k in "ABCDE"
            ]
            ax.bar(np.arange(5) + 0.36 * (j - 0.5), y, 0.36, color=cols[j], label=mode)
        ax.set_xticks(range(5), ["Original", "GT gx", "GT Ry", "Both", "GT init"])
        ax.tick_params(axis="x", labelsize=8)
        ax.set(title=("All offsets" if g == "all" else "+1 mm") + " · " + m + " (µm)")
    axes[0, 0].legend()
    finish("motion")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["plan", "render", "motion", "tables", "report"])
    parser.add_argument("--shard", type=int)
    args = parser.parse_args()
    if args.stage == "plan":
        plan()
    elif args.stage == "render":
        prev.old.kit(render, args.shard)
    elif args.stage == "motion":
        prev.old.kit(motion)
    elif args.stage == "tables":
        tables()
    else:
        report()
