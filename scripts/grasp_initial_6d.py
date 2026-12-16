"""One-shot offline initial hand pose readouts. No physical or policy training entry."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import grasp_x_nonlinear as nl
import grasp_x_selective as h
import numpy as np
import torch

import grasp_dynamic_pose as old

s = h.s
OUT = s.ROOT / "grasp-initial-6d-readout-v1"
AX = h.local.AXES
ENC = h.ENC
ARM = np.array([0.0, 0.0, 0.0395])
UNITS = np.array([1e6] * 3 + [180 / np.pi] * 3)
SHARDS = 3
MAIN = ["A", "B", "H5", "H5Z", "XYZ", "H5five", "OO", "OG", "GO", "GG", "GG-balanced"]
FULL = MAIN[6:]


def save(tag, rows):
    with (OUT / (tag + ".csv")).open("w") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def read(tag):
    return nl.read(OUT / (tag + ".csv"))


def rot(p):
    return old.replay.rotation(p).as_matrix()


def pack(r, x):
    from scipy.spatial.transform import Rotation

    q = Rotation.from_matrix(r.reshape(-1, 3, 3)).as_quat().reshape(*r.shape[:-2], 4)
    return np.concatenate([x, q[..., [3, 0, 1, 2]]], -1)


def reconstruct(p, y, frame):
    from scipy.spatial.transform import Rotation

    v = y / UNITS
    r0 = rot(p)
    r = Rotation.from_rotvec(v[..., 3:].reshape(-1, 3)).as_matrix().reshape(*v.shape[:-1], 3, 3) @ r0
    x = p[:3] + v[..., :3]
    if frame == "G":
        x = x - (r - r0) @ ARM
    if frame == "linear":
        x = x - np.cross(v[..., 3:], r0 @ ARM)
    return pack(r, x)


def labels(p, poses):
    from scipy.spatial.transform import Rotation

    r0 = rot(p)
    r = rot(poses)
    dp = poses[:, :3] - p[:3]
    omega = Rotation.from_matrix(r @ r0.T).as_rotvec()
    g = dp + (r - r0) @ ARM
    lin = dp + np.cross(omega, r0 @ ARM)
    return {k: np.column_stack([t, omega]) * UNITS for k, t in zip(("O", "G", "linear"), (dp, g, lin))}


def balanced(i):
    # Four mirrored pairs per level: independent, targeted pair, three-axis, all.
    pairs = [(0, 2), (1, 4), (3,), (1, 2), (1, 3), (0, 3), (2, 4), (0, 1)]
    eye = np.eye(5)
    rng = np.random.default_rng([20261218, i])
    out = []
    for j, x in enumerate(h.LEVELS):
        a = (9 * i + j) % 5
        b = pairs[(i + j) % len(pairs)]
        mask = np.vstack([eye[a], eye[list(b)].sum(0), eye[rng.permutation(5)[:3]].sum(0), np.ones(5)])
        block = (
            mask * rng.choice([-1.0, 1.0], (4, 5)) * np.where((np.arange(4)[:, None] + i + j) % 2, 1.0, 0.5)
        )
        out.extend([np.r_[x, v] for v in np.vstack([np.zeros(5), block, -block])])
    return np.array(out)


def plan():
    p, std = h.constants()
    cfg = json.loads((h.OUT / "config.json").read_text())
    assert cfg["prior"] == p.tolist() and not json.loads((h.OUT / "invalid.json").read_text())
    train = nl.read(s.base.OUT / "training.csv")
    assert len({r["seed"] for r in train}) == len(train) == 217
    poses = np.array([[float(row["hand_" + k]) for k in "xyzWXYZ"] for row in train])
    sg = labels(p, poses)["G"].std(0) / UNITS
    np.testing.assert_allclose(sg[3:], std[3:], atol=1e-8)
    tags = nl.read(h.OUT / "poses.csv")
    rows = [r for r in nl.read(h.OUT / "design.csv") if r["arm"] == "H5" or r["split"] == "validation"]
    order = np.array([int(r["index"]) for r in rows])
    episode = np.array([int(r["episode"]) for r in rows])
    assert (
        len(order) == 4400 and len(set(order[:3888])) == 3888 and all(r["arm"] == "H5" for r in rows[:3888])
    )
    assert (
        len(set(episode[:3888])) == 48
        and len(set(episode[3888:])) == 8
        and not set(episode[:3888]) & set(episode[3888:])
    )
    nominal = np.array([[float(tags[j][k]) for k in AX] for j in order]) * np.r_[1e-6, std[1:]]
    extra = np.vstack([balanced(i) for i in range(48)]) * np.r_[1e-6, sg[1:]]
    assert np.array_equal(extra[:, 0], nominal[:3888, 0])
    o = reconstruct(p, nominal * UNITS, "O")
    g = reconstruct(p, np.vstack([nominal, extra]) * UNITS, "G")
    cfg.update(
        grip_sigma_m_rad=sg.tolist(),
        balanced="20261218, four mirrored pairs plus pure per X and training context, 0.5 or 1 training SD",
        primary="five-offset archive GG-balanced minus H5, CAD ADD and leading edge centroid, um",
        validation_rule="equal O/G x pure/near/mixed/large CAD ADD; prefer larger lambda; fixed lambda=current H5",
        archive="current H5 held first frame plus locked OOF C and D; separate control sources",
        bootstrap=[20261218, 20000],
        axis_units="m rad in plan, um deg in labels",
    )
    OUT.mkdir()
    for folder in ("banks", "frames", "trajectory", "commands"):
        (OUT / folder).mkdir()
    (OUT / "manifest.json").write_text(json.dumps(cfg, indent=2))
    np.savez(
        OUT / "design",
        prior=p,
        order=order,
        episode=np.r_[episode, episode[:3888]],
        category=[r["arm"] for r in rows],
        nominal=np.vstack([nominal, extra]),
        O=o,
        G=g,
    )
    for enc in ENC:
        bank = np.lib.format.open_memmap(
            OUT / "banks" / (enc + ".npy"), mode="w+", dtype="f4", shape=(len(g), 50688)
        )
        bank.flush()
    print("grip SD", sg * UNITS, flush=True)


@torch.no_grad()
def render(shard):
    assert 0 <= shard < SHARDS
    _, data = h.raw_pool()
    probes, renderer = s.frozen()
    spec = dict(np.load(OUT / "design.npz"))
    p = spec["prior"]
    invalid = {}
    banks = {e: np.load(OUT / "banks" / (e + ".npy"), mmap_mode="r+") for e in ENC}
    start = perf_counter()
    for ep in np.unique(spec["episode"])[shard::SHARDS]:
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
        d["low"] = s.poses(d)[0]
        ref = h.local.render(renderer, p, d, "prior", invalid)
        assert ref is not None
        d["images"] = torch.from_numpy(ref)
        fs = {e: s.Frame(ctx, d) for e, (ctx, _) in probes.items()}
        for j in np.flatnonzero(spec["episode"] == ep):
            rgb = h.local.render(renderer, spec["G"][j], d, str(j), invalid)
            if rgb is None:
                continue
            for e, f in fs.items():
                banks[e][j] = h.local.spatial(f.encode(rgb)) - h.local.spatial(f.m)
        print("context", ep, len(invalid), round(perf_counter() - start, 1), flush=True)
    for bank in banks.values():
        bank.flush()
    (OUT / f"invalid{shard}.json").write_text(json.dumps(invalid))


def edge():
    path = (
        Path(__file__).resolve().parents[1]
        / "source/pose_while_inserting/pose_while_inserting/data/00015_capture.npz"
    )
    return np.load(path)["edge_points_P"] * 1e6


def norm(x):
    return np.linalg.norm(x, axis=-1)


def metrics(est, gt, r_fixture=None):
    from scipy.spatial.transform import Rotation

    r, b = rot(est), rot(gt)
    shift = (est[..., :3] - gt[..., :3]) * 1e6
    err = Rotation.from_matrix(r @ b.swapaxes(-2, -1)).as_rotvec(degrees=True)
    dr = r - b
    grip = shift + (dr @ ARM) * 1e6
    if not hasattr(metrics, "rim"):
        metrics.rim = edge()
    rim = metrics.rim
    data = {
        "add": old.cad_error(dr, shift),
        "tip": norm(shift + dr @ rim.mean(0)),
        "edge": norm((dr @ rim.T).swapaxes(-2, -1) + shift[:, None, :]).mean(1),
        "translation": norm(shift),
        "grip": norm(grip),
        "angle": norm(err),
    }
    for k, v in zip(AX, np.column_stack([shift, err]).T):
        data[k] = abs(v)
        data["signed_" + k] = v
    for k, v in zip("xyz", grip.T):
        data["g" + k] = abs(v)
    if r_fixture is not None:
        f = shift @ r_fixture.T
        data.update(lateral=norm(f[:, :2]), axial=abs(f[:, 2]))
    return data


def audit_design(plan, masks):
    totals = []
    corr = []
    for tag, y, mask in zip(
        ("O", "G", "balanced"),
        (plan["nominal"][:3888], plan["nominal"][:3888], plan["nominal"][4400:]),
        masks,
    ):
        a = y[mask] * UNITS
        ep = plan["episode"][:3888][mask]
        multi = (a != 0).sum(1) > 1
        for j, k in enumerate(AX):
            x = a[:, j]
            vals, counts = np.unique(x, return_counts=True)
            totals.append(
                {
                    "data": tag,
                    "axis": k,
                    "contexts": len(set(ep[x != 0])),
                    "valid": len(x),
                    "nonzero": sum(x != 0),
                    "solo": sum((x != 0) & ~multi),
                    "joint": sum((x != 0) & multi),
                    "positive": sum(x > 0),
                    "negative": sum(x < 0),
                    "levels": dict(zip(vals, counts.tolist())),
                }
            )
            corr.append(dict(data=tag, axis=k, **dict(zip(AX, np.corrcoef(a.T)[j]))))
    save("coverage", totals)
    save("correlations", corr)


def tensor(x):
    return torch.as_tensor(x, dtype=torch.double, device="cuda")


def solve(features, target, episodes, levels):
    # Equal over contexts, signed X levels, then valid members. Total H5 mass 240.
    from collections import Counter

    pairs = list(zip(episodes, levels))
    n = Counter(pairs)
    bins = Counter(e for e, x in n)
    wt = tensor([1 / (len(bins) * bins[e] * n[e, x]) for e, x in pairs])
    x = tensor(features)
    assert x.isfinite().all()
    scale = (wt @ x.square().sum(1)).sqrt()
    mult = (wt * 240).sqrt()
    x.mul_((mult / scale)[:, None])
    gram = x @ x.T
    y = mult[:, None] * tensor(target)
    for lam in h.GRID:
        reg = gram.clone()
        reg.diagonal().add_(lam)
        yield lam, float(scale), (x.T @ torch.linalg.solve(reg, y) / scale).cpu().numpy()


def check_identity(p, poses):
    measures = labels(p, poses)
    for key, y in measures.items():
        back = reconstruct(p, y, key)
        np.testing.assert_allclose(back[:, :3], poses[:, :3], rtol=0, atol=1e-12)
        np.testing.assert_allclose(rot(back), rot(poses), rtol=0, atol=1e-12)
    return measures


def frame_of(method):
    if method == "linear":
        return "linear"
    return "G" if method in ("GG", "OG", "GG-balanced") else "O"


def select_scores(meta, est, gt, groups, table):
    data = metrics(est, gt)
    summaries = []
    for (origin, cat), mask in groups.items():
        row = {k: v[mask].mean() for k, v in data.items()}
        table.append(dict(meta, center=origin, category=cat, n=mask.sum(), **row))
        summaries.append(list(row.values()))
    return dict(zip(data, np.mean(summaries, axis=0)))


@torch.no_grad()
def fit():
    assert not (OUT / "locked.npz").exists()
    plan = dict(np.load(OUT / "design.npz"))
    p = plan["prior"]
    invalid = {
        int(k): v
        for i in range(SHARDS)
        for k, v in json.loads((OUT / f"invalid{i}.json").read_text()).items()
    }
    ok = ~np.isin(np.arange(len(plan["G"])), list(invalid))
    valid = ok[:3888] & ok[4400:]
    audit_design(plan, [valid] * 3)
    val = np.flatnonzero(ok[3888:4400]) + 3888
    gt = np.concatenate([plan["O"][val], plan["G"][val]])
    groups = {
        (o, c): np.tile(plan["category"][val] == c, 2) & (np.repeat(["O", "G"], len(val)) == o)
        for o in "OG"
        for c in h.CATEGORIES
    }
    assert all(mask.any() for mask in groups.values())
    common = np.flatnonzero(valid)
    checks = []
    details = []
    options = []
    selected = {}
    locked = {}
    orig = np.load(h.OUT / "locked.npz")
    fixed = float(orig["current_H5_lambda"])
    for enc in ENC:
        data = np.load(h.OUT / (enc + ".npy"), mmap_mode="r")
        new = np.load(OUT / "banks" / (enc + ".npy"), mmap_mode="r")
        xv = tensor(np.vstack([data[plan["order"][val]], new[val]]))
        frozen = orig[enc + "_H5"]
        best = {}
        for source in ("O", "G", "balanced"):
            idx = common + (4400 if source == "balanced" else 0)
            array = data[plan["order"][idx]] if source == "O" else new[idx]
            truth = plan["O" if source == "O" else "G"][idx]
            t = check_identity(p, truth)
            targets = ["O", "G", "linear"] if source == "O" else (["O", "G"] if source == "G" else ["G"])
            names = {"O": ["OO", "OG", "linear"], "G": ["GO", "GG"], "balanced": ["GG-balanced"]}[source]
            higher = norm(t["linear"][:, :3] - t["G"][:, :3])
            for lam, scale, matrix in solve(
                array,
                np.column_stack([t[key] for key in targets]),
                plan["episode"][idx],
                plan["nominal"][idx, 0],
            ):
                if source == "O" and len(idx) == 3888:
                    np.testing.assert_allclose(scale, orig[enc + "_H5_scale"], rtol=1e-12)
                heads = dict(zip(names, np.split(matrix, len(names), axis=1)))
                if source == "O" and enc == "current":
                    for k, cols in (("H5Z", [2]), ("XYZ", [1, 2]), ("H5five", range(1, 6))):
                        w = np.zeros_like(heads["OO"])
                        w[:, 0] = frozen
                        w[:, cols] = heads["OO"][:, cols]
                        heads[k] = w
                pred = {}
                for method, w in heads.items():
                    y = (xv @ tensor(w)).cpu().numpy()
                    pred[method] = reconstruct(p, y, frame_of(method))
                    info = {"encoder": enc, "method": method, "lam": lam, "scale": scale, "n_train": len(idx)}
                    row = dict(info, **select_scores(info, pred[method], gt, groups, details))
                    options.append(row)
                    if method not in best or (row["add"], -lam) < best[method][:2]:
                        best[method] = (row["add"], -lam, row, w.copy())
                    if lam == fixed and source == "O" and enc == "current":
                        locked["current_fixed_" + method] = w
                if source == "O":
                    if len(idx) == 3888 and lam == float(orig[enc + "_H5_lambda"]):
                        np.testing.assert_allclose(
                            (xv @ tensor(heads["OO"][:, 0] - frozen)).cpu().numpy(), 0, atol=1e-4
                        )
                    first = metrics(pred["linear"], pred["OO"])
                    exact = metrics(pred["OG"], pred["OO"])
                    assert first["add"].max() < 1e-4
                    checks.append(
                        {
                            "encoder": enc,
                            "lam": lam,
                            "linear_max": first["add"].max(),
                            "higher_mean": higher.mean(),
                            "higher_max": higher.max(),
                            "exact_mean": exact["add"].mean(),
                            "exact_max": exact["add"].max(),
                        }
                    )
            print(enc, source, len(idx), flush=True)
        for method, (_, _, winner, w) in best.items():
            winner["selected"] = 1
            key = enc + "_" + method
            selected[key] = winner["lam"]
            locked[key] = w
        if enc == "current":
            for name in ("H5Z", "XYZ", "H5five"):
                np.testing.assert_array_equal(locked["current_" + name][:, 0], frozen)
            locked["current_H5"] = np.column_stack([frozen, np.zeros((len(frozen), 5))])
            np.testing.assert_array_equal(frozen, old.loop.coefficients())
    save("validation", details)
    save("selection", options)
    save("equivalence", checks)
    (OUT / "selected.json").write_text(json.dumps(selected, indent=2))
    np.savez(OUT / "locked.npz", **locked)
    print("LOCKED", selected, flush=True)


def archives():
    import grasp_dynamic_attribution as dyn

    for i, k in enumerate(dyn.ROWS):
        src, name = old.replay.paths(k)
        with np.load(src) as v:
            a = {
                q: v[q][:1]
                for q in (
                    "rgb",
                    "arm_q",
                    "tcp_in_fixture",
                    "opening_m",
                    "previous_action",
                    "reference_error",
                    "available",
                    "valid",
                    "reference_m",
                    "joint_position_m",
                    "label_pose",
                    "observed",
                    "online_pose",
                )
            }
            ms = float(v["forward_ms"][0]) if "forward_ms" in v else np.nan
        yield k["arm"], k["group"], int(k["seed"]), name, a, ms
    m = nl.locked(nl.OUT)
    for group, seed in m["order"]:
        folder = nl.OUT / group / str(seed)
        entry = json.loads((folder / "record.json").read_text())
        if entry["outcome"] != "handoff":
            continue
        with np.load(folder / "frame.npz") as z:
            a = dict(z)
        yield "five", group, seed, f"five_{group}_{seed}.npz", a, entry["b_ms"]
    for (group, seed), (path, a) in s.load_frames().items():
        with np.load(path) as z:
            ms = float(z["forward_ms"][0]) if "forward_ms" in z else np.nan
        yield "history", group, seed, f"history_{group}_{seed}.npz", a, ms


def original(j, models, renderer, library, d):
    from pose_while_inserting.sequence_pose import advance

    d = dict(d, low=d["low"].cuda())
    torch.cuda.synchronize()
    start = perf_counter()
    r = j.retrieve_top8(
        renderer,
        library,
        d["observed"][0],
        d["joint_position_m"][0],
        d["reference_m"][0],
        d["valid"][0],
        d["available"][0],
    )
    d.update(initial_ids=r["index"], initial_pose=r["pose"], initial_mask=r["candidate_mask"])
    v, status = advance(renderer, models["encoder"], models["decoder"], d, 0, None, {}, 30)
    b = v[0].cpu().numpy().astype(float) if status == "ok" else np.full(7, np.nan)
    return b, 1e3 * (perf_counter() - start)


def estimate(p, d, probes, renderer, heads):
    poses = {"A": p}
    times = {"A": 0.0}
    invalid = {}
    start = perf_counter()
    rgb = h.local.render(renderer, p, d, "prior", invalid)
    if invalid:
        raise ValueError(invalid)
    ms = 1e3 * (perf_counter() - start)
    for enc, (ctx, _) in probes.items():
        start = perf_counter()
        f = s.Frame(ctx, d)
        x = (h.local.spatial(f.m) - h.local.spatial(f.encode(rgb))).astype(float)
        base = ms + 1e3 * (perf_counter() - start)
        for key, w in heads.items():
            if not key.startswith(enc + "_"):
                continue
            method = key[len(enc) + 1 :]
            if enc != "current" and method not in FULL:
                continue
            tag = method if enc == "current" else key
            start = perf_counter()
            y = x @ w
            poses[tag] = reconstruct(p, y, frame_of(method.removeprefix("fixed_")))
            times[tag] = base + 1e3 * (perf_counter() - start)
    return poses, times


def measure_frame(p, poses, times, d, renderer, a, meta):
    gt = a["label_pose"][0].astype(float)
    target = check_identity(p, gt[None])["O"][0]
    tcp = rot(a["tcp_in_fixture"][0])
    tags = list(poses)
    bad = {k: (s.valid(renderer, v, d) if np.isfinite(v).all() else "invalid") for k, v in poses.items()}
    ok = [k for k in tags if not bad[k]]
    pred = np.stack([poses[k] for k in ok])
    values = metrics(pred, gt, tcp)
    changes = labels(p, pred)["O"]
    required = target[0]
    level = int(np.digitize(abs(required), [50, 250, 750], right=True))
    rows = []
    for tag in tags:
        row = dict(meta, method=tag, issue=bad[tag], ms=times[tag], bin=level)
        if not bad[tag]:
            j = ok.index(tag)
            row.update({k: v[j] for k, v in values.items()})
            for ax, t, y in zip(AX, target, changes[j]):
                row["true_" + ax] = t
                row["pred_" + ax] = y
            u = changes[j, 0]
            row.update(
                abs_update=abs(u),
                direction=int(u * np.sign(required) > 1) if abs(required) > 1 else np.nan,
                gain=u / required if abs(required) > 50 else np.nan,
                excess=(u - required) * np.sign(required),
                overshoot=max(0, (u - required) * np.sign(required)),
            )
        rows.append(row)
    return rows


@torch.no_grad()
def frames():
    assert (OUT / "selected.json").is_file()
    heads = dict(np.load(OUT / "locked.npz"))
    p = np.load(OUT / "design.npz")["prior"]
    probes, renderer = s.frozen()
    rows = []
    start = perf_counter()
    with old.loop.gx.once.frozen_source() as (j, models, gpu, _):
        library = np.load(Path(j.__file__).with_name("data") / "inhand_00015.npz")["poses"]
        assert len(library) == 2528
        for i, (arm, group, seed, name, a, b_ms) in enumerate(archives()):
            cache = OUT / "frames" / name
            if cache.exists():
                with np.load(cache) as file:
                    rows.extend(json.loads(str(file["rows"])))
                continue
            d = h.local.prev.inputs(a)
            assert a["available"][0].all()
            poses, times = estimate(p, d, probes, renderer, heads)
            if arm in ("L", "A"):
                d.update(observed=a["observed"], available=a["available"], opening_m=a["opening_m"])
                poses["B"], times["B"] = original(j, models, gpu, library, d)
                if arm == "L":
                    np.testing.assert_allclose(poses["H5"], a["online_pose"][0], rtol=0, atol=1e-8)
            else:
                poses["B"] = a["online_pose"][0].astype(float)
                times["B"] = b_ms
            result = measure_frame(
                p, poses, times, d, renderer, a, {"arm": arm, "group": group, "seed": seed}
            )
            np.savez(cache, rows=json.dumps(result), **poses)
            rows.extend(result)
            if i % 10 == 0:
                print("frames", i, name, round(perf_counter() - start, 1), flush=True)
    assert i + 1 == 436
    save("frames", rows)


def ready(folder, i, names):
    # A producer writes in manifest order. Do not open a partially written NPZ.
    from time import monotonic, sleep

    sentinel = OUT / folder / names[i + 1] if i + 1 < len(names) else OUT / (folder + ".csv")
    start = monotonic()
    while not sentinel.exists():
        if monotonic() - start > 600:
            raise FileNotFoundError(sentinel)
        sleep(1)


def trajectory():
    from pose_while_inserting.candidate_00015 import CandidateRenderer

    import grasp_dynamic_attribution as dyn

    renderer = CandidateRenderer("cuda")
    rim = edge()
    rows = []
    for i, k in enumerate(dyn.ROWS):
        src, name = old.replay.paths(k)
        dst = OUT / "trajectory" / name
        if dst.exists():
            with np.load(dst) as z:
                rows.extend(json.loads(str(z["rows"])))
            continue
        ready("frames", i, dyn.NAMES)
        with np.load(OUT / "frames" / name) as z:
            starts = {tag: z[tag] for tag in MAIN}
            issues = {r["method"]: r["issue"] for r in json.loads(str(z["rows"]))}
        v, prior, c, d = dyn.archived(i)
        np.testing.assert_allclose(prior, starts["H5"], atol=1e-8, rtol=0)
        gt = v["gt"]
        n = len(gt)
        R = rot(gt)
        xyz = gt[:, :3] * 1e6
        motions = np.stack([np.zeros_like(c), c, d])
        tags = []
        orient = []
        pos = []
        for key, p in starts.items():
            if issues[key]:
                continue
            rr, dp = old.compose(motions, rot(p))
            tags.extend([key + "_" + j for j in ("hold", "C", "D")])
            orient.extend(rr)
            pos.extend(dp + p[:3] * 1e6)
        orient = np.stack(orient)
        pos = np.stack(pos)
        hand = pack(orient, pos * 1e-6)
        dr = orient - R
        shift = pos - xyz
        a = np.concatenate([orient, pos[..., None]], -1)
        b = np.concatenate([R, xyz[..., None]], -1)
        terms = dyn.point_terms(a, b, cad_products())
        with np.load(src) as raw:
            fixture = rot(raw["tcp_in_fixture"][:n])
            ref = torch.as_tensor(raw["reference_m"][:n], device="cuda")
            valid = torch.as_tensor(raw["valid"][:n], device="cuda")
            joints = raw["joint_position_m"][:n]
        flags = (
            torch.stack(
                [renderer.contact_batch(hand[:, t], joints[t], ref[t], valid[t])[1] for t in range(n)]
            )
            .T.cpu()
            .numpy()
        )
        delta = (fixture @ shift[..., None])[..., 0]
        curves = {key: terms[key] for key in ("add", "dynamic_add", "init_sq", "motion_sq", "cross")}
        curves.update(
            tip=norm(shift + dr @ rim.mean(0)),
            edge=norm((dr @ rim.T).swapaxes(-2, -1) + shift[:, :, None, :]).mean(-1),
            lateral=norm(delta[..., :2]),
            axial=abs(delta[..., 2]),
            angle=old.angle(orient @ R.transpose(0, 2, 1)),
            translation=norm(shift),
        )
        result = []
        for j, tag in enumerate(tags):
            result.append(
                dict(
                    old.replay.meta(k),
                    method=tag,
                    n=n,
                    invalid=int(sum(~flags[j])),
                    **{key: x[j].mean() for key, x in curves.items()},
                    **{"last_" + key: x[j, -1] for key, x in curves.items()},
                )
            )
        with np.load(dyn.OUT / "geometry" / name) as ref:
            for j, key in enumerate(("H5_hold", "H5_C", "H5_D")):
                np.testing.assert_allclose(curves["add"][tags.index(key)], ref["add"][j], atol=1e-5)
        np.savez(dst, methods=tags, hand=hand, valid=flags, rows=json.dumps(result), **curves)
        rows.extend(result)
        if i % 10 == 0:
            print("trajectory", i, name, flush=True)
    save("trajectory", rows)


def cad_products():
    if not hasattr(cad_products, "points"):
        pts = np.column_stack([s.base.surface() * 1000, np.ones(16384)])
        cad_products.points = tensor((pts[:, :, None] * pts[:, None, :]).reshape(-1, 16).T.copy())
    return cad_products.points


def actor():
    import grasp_dynamic_attribution as dyn

    rows = []
    with old.loop.gx.once.frozen_source() as (_, models, _, _):
        for i, k in enumerate(dyn.ROWS):
            src, name = old.replay.paths(k)
            dst = OUT / "commands" / name
            if dst.exists():
                with np.load(dst) as a:
                    rows.extend(json.loads(str(a["rows"])))
                continue
            ready("trajectory", i, dyn.NAMES)
            with np.load(OUT / "trajectory" / name) as a:
                tags = [m + "_" + j for m in ("H5Z", "OO", "GG", "GG-balanced") for j in ("hold", "C", "D")]
                hand = a["hand"][[list(a["methods"]).index(t) for t in tags]]
            with np.load(dyn.OUT / "geometry" / name) as geo:
                refs = geo["hand"][[0, 1, 2, 14, 15]]
            stats, details = dyn.commands(models["actor"], src, np.concatenate([hand, refs[-1:]]))
            with np.load(dyn.OUT / "commands" / name) as base:
                ix = [list(base["methods"]).index(t) for t in ("11", "12", "13", "43", "44")]
                np.testing.assert_array_equal(details["inputs"][-1], base["inputs"][ix[-1]])
                np.testing.assert_array_equal(details["tcp_action"][-1], base["tcp_action"][ix[-1]])
                for metric, x in stats.items():
                    stats[metric] = np.concatenate([x[:-1], base[metric][ix]])
            tags += ["H5_hold", "H5_C", "H5_D", "GT_D", "GT_true"]
            tips = np.concatenate([hand, refs])[:, :, :3].astype(np.float32).astype(float)
            # Common reference rotation preserves the norm of the difference of lever vectors.
            stats["arm_um"] = norm(tips - tips[-1]) * 1e6
            result = []
            for j, t in enumerate(tags):
                result.append(
                    dict(
                        old.replay.meta(k),
                        method=t,
                        n=k["steps"],
                        **{
                            field: float(val[j, int("jitter" in field) :].mean())
                            for field, val in stats.items()
                        },
                    )
                )
            np.savez(
                dst,
                methods=tags,
                command_methods=tags[:-5] + ["GT_true"],
                rows=json.dumps(result),
                **stats,
                **details,
            )
            rows.extend(result)
            if i % 10 == 0:
                print("actor", i, name, flush=True)
    save("actor", rows)


def comparisons(domain):
    if domain == "frames":
        return (
            [
                ("GG-balanced", "H5"),
                ("H5Z", "H5"),
                ("XYZ", "H5Z"),
                ("H5five", "XYZ"),
                ("OO", "XYZ"),
                ("OO", "H5five"),
                ("OG", "OO"),
                ("GG", "GO"),
                ("GO", "OO"),
                ("GG", "OG"),
                ("GG-balanced", "GG"),
                ("fixed_OG", "fixed_OO"),
                ("fixed_linear", "fixed_OO"),
                ("fixed_H5five", "fixed_XYZ"),
                ("fixed_H5Z", "H5"),
                ("fixed_OO", "OO"),
                ("fixed_OG", "OG"),
            ]
            + [(m, ref) for m in MAIN[2:] for ref in ["A", "B"]]
            + [(m, "H5") for m in ("OO", "OG", "GO", "GG", "XYZ", "H5five")]
            + [(m, k + "_" + m) for m in FULL for k in ENC[1:]]
        )
    methods = MAIN if domain == "trajectory" else ["H5", "H5Z", "OO", "GG", "GG-balanced"]
    return (
        [(m + "_" + a, m + "_" + b) for m in methods for a, b in (("D", "hold"), ("C", "hold"), ("D", "C"))]
        + [(m + "_" + k, "H5_" + k) for m in methods if m != "H5" for k in ("hold", "C", "D")]
        + [(m + "_D", "H5_hold") for m in methods if m != "H5"]
    )


def stats(domain):
    from collections import defaultdict

    rows = read(domain)
    fields = [s for s in rows[0] if s not in ("arm", "group", "seed", "method", "issue", "bin", "n")]
    metrics = {
        "frames": "add tip x y z angle translation grip edge lateral axial",
        "trajectory": "add tip dynamic_add angle edge lateral axial last_add last_tip",
        "actor": "input6 tcp tcp_deg plug plug_deg arm_um jitter jitter_deg",
    }[domain].split()
    areas = defaultdict(list)
    for r in rows:
        arm = r["arm"]
        if arm in ("A", "B") and domain == "frames":
            continue
        if r.get("issue"):
            continue
        for g in ["all", r["group"]] + (["bin" + r["bin"]] if domain == "frames" else []):
            areas[arm, g].append(r)
    averages = []
    tests = []
    pairs = []
    seed_rows = []
    bootstrap = {}
    for (arm, g), part in areas.items():
        meta = {"arm": arm, "group": g}
        methods = defaultdict(dict)
        for (m, seed), block in old.replay.groups(part, "method", "seed").items():
            vals = np.array([[float(r[k]) for k in fields] for r in block])
            methods[m][seed] = np.array([old.replay.mean(col) for col in vals.T])
            seed_rows.append(
                dict(meta, method=m, seed=seed, episodes=len(block), **dict(zip(fields, methods[m][seed])))
            )
        for m, data in methods.items():
            averages.append(
                dict(
                    meta,
                    method=m,
                    seeds=len(data),
                    **{k: old.replay.mean(col) for k, col in zip(fields, np.stack(list(data.values())).T)},
                )
            )
        for first, second in comparisons(domain):
            a, b = methods[first], methods[second]
            keys = sorted(a.keys() & b.keys())
            n = len(keys)
            if not n:
                continue
            delta = np.array([a[s] - b[s] for s in keys])
            tag = dict(meta, contrast=first + ":" + second, seeds=n)
            for seed, changes in zip(keys, delta):
                pairs.append(dict(tag, seed=seed, **dict(zip(fields, changes))))
            if n not in bootstrap:
                samples = np.random.default_rng(20261218).integers(n, size=(20000, n))
                weights = np.zeros((len(samples), n))
                np.add.at(weights, (np.arange(len(samples))[:, None], samples), 1 / n)
                bootstrap[n] = weights
            x = delta[:, [fields.index(m) for m in metrics]]
            lo, hi = np.percentile(bootstrap[n] @ x, [2.5, 97.5], axis=0)
            for j, (metric, d) in enumerate(zip(metrics, x.T)):
                tests.append(
                    dict(
                        tag,
                        metric=metric,
                        better=sum(d < 0),
                        tie=sum(d == 0),
                        worse=sum(d > 0),
                        mean=d.mean(),
                        median=np.median(d),
                        lo=lo[j],
                        hi=hi[j],
                    )
                )
    for suffix, data in [("summary", averages), ("seeds", seed_rows), ("pairs", pairs), ("ci", tests)]:
        save(domain + "_" + suffix, data)


def validation():
    # Summarize both validation origins by the same four categories; no reselection.
    rows = read("validation")
    chosen = json.loads((OUT / "selected.json").read_text())
    groups = old.replay.groups(rows, "encoder", "method", "lam", "center")
    out = []
    for (enc, method, lam, center), block in groups.items():
        assert len(block) == 4
        out.append(
            dict(
                encoder=enc,
                method=method,
                lam=lam,
                center=center,
                selected=float(lam) == chosen[enc + "_" + method],
                **{k: np.mean([float(r[k]) for r in block]) for k in list(block[0])[8:]},
            )
        )
    save("validation_centers", out)


def interference():
    # Withheld mirrored nuisance interventions. Remove the actual CAD displacement
    # before differencing because ±rotation about the grip moves the CAD origin.
    plan = dict(np.load(OUT / "design.npz"))
    p = plan["prior"]
    val = np.arange(3888, 4400)
    v = plan["nominal"][val]
    rows = []
    with np.load(OUT / "locked.npz") as heads:
        for center in "OG":
            gt = plan[center][val]
            target = labels(p, gt)["O"]
            for enc in ENC:
                x = np.load((OUT / "banks" if center == "G" else h.OUT) / (enc + ".npy"), mmap_mode="r")
                feat = tensor(x[val if center == "G" else plan["order"][val]])
                for method in FULL + (["H5", "H5Z", "XYZ", "H5five"] if enc == "current" else []):
                    coef = heads[enc + "_" + method]
                    pose = reconstruct(p, (feat @ tensor(coef)).cpu().numpy(), frame_of(method))
                    estimates = labels(p, pose)["O"]
                    for i, vec in enumerate(v):
                        if not vec[1:].any():
                            continue
                        match = np.flatnonzero(
                            (plan["episode"][val] == plan["episode"][val[i]])
                            & (v[:, 0] == vec[0])
                            & (v[:, 1:] == -vec[1:]).all(1)
                        )
                        assert len(match)
                        j = match[0]
                        if j <= i:
                            continue
                        err = ((estimates[i] - estimates[j]) - (target[i] - target[j])) / 2
                        rows.append(
                            dict(
                                encoder=enc,
                                method=method,
                                center=center,
                                category=plan["category"][val[i]],
                                episode=plan["episode"][val[i]],
                                left=i,
                                right=j,
                                **dict(zip(AX, abs(err))),
                            )
                        )
    save("interference", rows)
    cols = ["encoder", "method", "center", "category"]
    grouped = old.replay.reduce_rows(rows, cols + ["episode"], AX)
    save("interference_summary", old.replay.reduce_rows(grouped, cols, AX))


def report():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#206174", "#f49c49", "#358462", "#ba5872"]
    plt.rcParams.update(
        {"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 145, "font.size": 10}
    )

    def finish(name):
        plt.tight_layout()
        plt.savefig(OUT / (name + ".png"), bbox_inches="tight")
        plt.close()

    spec = dict(np.load(OUT / "design.npz"))
    cfg = json.loads((OUT / "manifest.json").read_text())
    _fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    for row, name in enumerate(["O/G nominal", "balanced"]):
        a = spec["nominal"][:3888] if not row else spec["nominal"][4400:]
        scale = np.array(cfg["sigma_m_rad" if not row else "grip_sigma_m_rad"])
        scale[0] = 0.00125
        vals = a / scale
        ax = axs[row, 0]
        for j, k in enumerate(AX):
            pos, count = np.unique(vals[:, j], return_counts=True)
            ax.scatter(pos, [k] * len(pos), s=count * 0.15, color=colors[row], alpha=0.8)
        ax.set(title=name + " · marker area = count", xlabel="Relative to design amplitude")
        ax = axs[row, 1]
        mask = (a != 0).astype(float)
        both = mask.T @ mask
        ax.imshow(both, cmap="Blues", vmin=0, vmax=3456)
        for (i, j), v in np.ndenumerate(both):
            ax.text(
                j,
                i,
                str(int(v)),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if v > 1950 else "black",
            )
        ax.set_xticks(range(6), AX)
        ax.set_yticks(range(6), AX)
        ax.set_title("Co-active samples")
    finish("coverage")

    def results(domain, arm):
        return {r["method"]: r for r in read(domain + "_summary") if r["arm"] == arm and r["group"] == "all"}

    def grid(ax, z, cols, labels, title):
        ax.imshow(z, cmap="Blues", vmin=0, aspect="auto")
        for (i, j), v in np.ndenumerate(z):
            ax.text(
                j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.6 * z.max() else "black"
            )
        ax.set_xticks(range(len(cols)), cols)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_title(title)

    first = results("frames", "five")
    _, axs = plt.subplots(1, 2, figsize=(9, 3))
    for ax, key in zip(axs, ("add", "tip")):
        v = np.array([float(first[t][key]) for t in FULL[:4]]).reshape(2, 2)
        grid(ax, v, ["Origin label", "Grip label"], ["Origin pivot", "Grip pivot"], key.upper() + " (µm)")
    finish("pivots")
    _, ax = plt.subplots(figsize=(11, 5))
    for j, key in enumerate(("add", "tip")):
        ax.bar(
            np.arange(len(MAIN)) + 0.38 * (j - 0.5),
            [float(first[t][key]) for t in MAIN],
            0.38,
            label=key.upper(),
            color=colors[j],
        )
    ax.set_xticks(range(len(MAIN)), MAIN, rotation=26)
    ax.set(title="Five offsets · 30 paired seeds", ylabel="Error (µm)")
    ax.legend()
    finish("first")
    rows = [r for r in read("frames") if r["arm"] == "five"]
    _, axs = plt.subplots(2, 3, figsize=(11, 7))
    for ax, name in zip(axs.flat, AX):
        for j, tag in enumerate(["OO", "GG", "GG-balanced"]):
            values = np.array(
                [[float(r[k + name]) for k in ("true_", "pred_")] for r in rows if r["method"] == tag]
            )
            ax.scatter(*values.T, color=colors[j], label=tag, s=7, alpha=0.65)
        span = ax.get_xlim()
        ax.plot(span, span, "k--", lw=0.8)
        ax.set(title=name, xlabel="Required " + ("deg" if name.startswith("r") else "µm"), ylabel="Predicted")
    axs[0, 0].legend(fontsize=8)
    finish("response")
    _, axs = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    pairs = read("frames_pairs")
    for ax, enc in zip(axs, ENC[1:]):
        for j, m in enumerate(FULL):
            values = [
                float(r["add"])
                for r in pairs
                if r["arm"] == "five" and r["group"] == "all" and r["contrast"] == m + ":" + enc + "_" + m
            ]
            ax.scatter(j + np.linspace(-0.15, 0.15, len(values)), values, color=colors[0], s=10)
            ax.plot([j - 0.25, j + 0.25], [np.mean(values)] * 2, color=colors[1])
        ax.axhline(0, color="black", lw=0.7)
        ax.set_xticks(range(5), FULL, rotation=30)
        ax.set_title("current − " + enc)
    axs[0].set_ylabel("Paired ADD difference (µm)")
    finish("encoders")
    dyn = results("trajectory", "L")
    modes = ["hold", "C", "D"]
    _, ax = plt.subplots(figsize=(6, 6))
    grid(
        ax,
        np.array([[float(dyn[t + "_" + j]["add"]) for j in modes] for t in MAIN]),
        modes,
        MAIN,
        "L source · absolute ADD (µm)",
    )
    finish("motion")
    ctrl = results("actor", "L")
    _, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, field, title in zip(axs, ["input18", "tcp"], ["Actor input L2", "TCP command difference (µm)"]):
        tags = ["H5", "H5Z", "OO", "GG", "GG-balanced"]
        for j, mode in enumerate(modes):
            ax.bar(
                np.arange(5) + (j - 1) * 0.25,
                [float(ctrl[t + "_" + mode][field]) for t in tags],
                0.25,
                label=mode,
                color=colors[j],
            )
        ax.axhline(float(ctrl["GT_D"][field]), ls="--", color="k", label="GT init + D")
        ax.set_xticks(range(5), tags, rotation=20)
        ax.set_title(title)
        ax.legend(ncol=2, fontsize=8)
    finish("control")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    parser.add_argument("--shard", type=int)
    args = parser.parse_args()
    if args.stage == "plan":
        plan()
    elif args.stage == "render":
        old.kit(render, args.shard)
    elif args.stage == "fit":
        fit()
    elif args.stage == "frames":
        old.kit(frames)
    elif args.stage == "trajectory":
        old.kit(trajectory)
    elif args.stage == "actor":
        old.kit(actor)
    elif args.stage == "validation":
        validation()
        interference()
    elif args.stage.endswith("_stats"):
        stats(args.stage[:-6])
    elif args.stage == "report":
        report()
    else:
        parser.error("unknown stage")
