"""Equal-budget continuous supervision of independent initial pose Ridge heads."""

import argparse
import csv
import itertools
import json
import operator
from functools import lru_cache, reduce
from time import perf_counter

import numpy as np
import torch

import grasp_initial_x_ry as xr

base = xr.prev
OUT = base.OUT.parent / "grasp-initial-continuous-supervision-v1"
ENC = base.ENC
P = xr.P
GROUPS = "ABCDEF"
RANGES = np.array([0, 175, 525, 1000, 1250])
FIXED = 0.01
SEED = 20261219
SHARDS = 6
DENSE = np.sort(np.r_[np.arange(-1237.5, 1250.0, 25.0), 0.0])
OLD = xr.DESIGN
EP = OLD["episode"][4400:]
SLOT = np.tile(np.repeat(np.arange(9), 9), 48)
PAIRS = ["BA", "DC", "FE", "CA", "DB", "EC", "FD"]
REGIMES = ["fixed", "selected"]


def save(key, rows):
    with (OUT / (key + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def read(key):
    return base.nl.read(OUT / (key + ".csv"))


def plan():
    prior = OLD["nominal"][4400:].reshape(48, 9, 9, 6)
    assert np.all(EP.reshape(48, 81) == EP[::81, None]) and len(set(EP)) == 48
    design = np.repeat(prior[None], 6, axis=0)
    vals = []
    for k, (lo, hi) in enumerate(itertools.pairwise(RANGES)):
        rng = np.random.default_rng([SEED, 0, k])
        a = lo + (hi - lo) * (rng.permutation(48) + rng.random(48)) / 48
        for i in [1, 3, 5]:
            design[i, :, 1 + 2 * k, :, 0] = -a[:, None] * 1e-6
            design[i, :, 2 + 2 * k, :, 0] = a[:, None] * 1e-6
        vals.append(a)
    for i, old in enumerate(prior):
        rng = np.random.default_rng([SEED, 1, i])
        pairs = old[:, 1:5].reshape(36, 6)
        required = ~pairs[:, [1, 2, 3, 5]].any(1)
        mag = abs(pairs[:, 4])
        # Conditional uniform permutation, rejecting only new duplicate pure-X rows.
        while True:
            perm = rng.permutation(mag)
            if perm[required].all():
                break
        ry = (perm * rng.choice([-1.0, 1.0], 36)).reshape(9, 4)
        design[2:, i, :, 1:5, 4] = ry
        design[2:, i, :, 5:, 4] = -ry
    design[4:, ..., 4] *= 2
    assert np.array_equal(np.sort(design[2, ..., 4].reshape(48, -1)), np.sort(prior[..., 4].reshape(48, -1)))
    assert np.all(design[..., 1:5, 1:] == -design[..., 5:, 1:]) and not design[:, :, :, 0, 1:].any()
    assert design[:, :, :, 1:, 1:].any(-1).all()
    assert np.all(design[..., [1, 2, 3, 5]] == prior[..., [1, 2, 3, 5]])
    assert np.all(design[::2, ..., 0] == prior[..., 0]) and np.all(design[1::2, ..., 0] == design[1, ..., 0])
    assert np.all(design[::2, ..., 4] == design[1::2, ..., 4])
    assert np.all(design[4:, ..., 4] == 2 * design[2:4, ..., 4])
    assert not np.isin(vals, [500.0, 1000.0]).any()
    design = design.reshape(6, 3888, 6)
    states = np.stack([base.reconstruct(P, y * base.UNITS, "G") for y in design])
    np.testing.assert_array_equal(states[0], OLD["G"][4400:])
    OUT.mkdir()
    for key in ("train", "grid", "frames", "motion"):
        (OUT / key).mkdir()
    cfg = {
        "source": str(base.OUT),
        "seed": SEED,
        "slots_um": RANGES.tolist(),
        "groups": list(GROUPS),
        "inputs": "G: X, Y, Z (m), Rx, Ry, Rz (rad); shared rows across encoders",
        "prior": P.tolist(),
        "encoders": ENC,
        "train": 3888,
        "contexts": 48,
        "weight": 240,
        "fixed": FIXED,
        "grid": base.h.GRID,
        "validation": "equal centers O/G and four conditions by CAD ADD, larger lambda on ties",
        "primary": ["dense origin X MAE", "dense false Ry MAE", "five ADD", "five plus origin X MAE"],
        "bootstrap": [20261219, 20000],
        "factors": PAIRS + ["DC-BA", "FE-DC"],
        "dense": DENSE.tolist(),
        "shards": SHARDS,
    }
    (OUT / "manifest.json").write_text(json.dumps(cfg, indent=2))
    np.savez(
        OUT / "design.npz", design=design, states=states, amplitudes=np.array(vals), episodes=EP, slot=SLOT
    )
    rows = []
    corr = []
    stats = []
    ranges = []
    for m, y in zip(GROUPS, design):
        v = y * base.UNITS
        for i, a in enumerate(v):
            rows.append(dict(method=m, episode=EP[i], slot=SLOT[i], row=i, **dict(zip(xr.AXES, a))))
        for ax, row in zip(xr.AXES, np.corrcoef(v.T)):
            corr.append(dict(method=m, axis=ax, **dict(zip(xr.AXES, row))))
        for j in (0, 4):
            x = v[:, j]
            z = np.unique(abs(x))
            gap = np.diff(z)
            stats.append(
                {
                    "method": m,
                    "axis": xr.AXES[j],
                    "mean": x.mean(),
                    "sd": x.std(),
                    "abs_mean": abs(x).mean(),
                    "q05": np.percentile(x, 5),
                    "q25": np.percentile(x, 25),
                    "q50": np.median(x),
                    "q75": np.percentile(x, 75),
                    "q95": np.percentile(x, 95),
                    "nonzero": sum(x != 0),
                    "amplitudes": len(z) - 1,
                    "mean_gap": gap.mean(),
                    "max_gap": gap.max(),
                    "min": z[1],
                    "max": z[-1],
                    "edge_gap": 1250 - z[-1] if not j else np.nan,
                }
            )
        for k in range(9):
            a = v[SLOT == k]
            ry = a[:, 4]
            ranges.append(
                {
                    "method": m,
                    "slot": k,
                    "n": len(a),
                    "x": a[:, 0].mean(),
                    "pure": sum(~a[:, 1:].any(1)),
                    "zero": sum(ry == 0),
                    "positive": sum(ry > 0),
                    "negative": sum(ry < 0),
                    "levels": str(dict(zip(*np.unique(ry, return_counts=True)))),
                    "ry_sd": ry.std(),
                    "ry_contexts": len(set(EP[SLOT == k][ry != 0])),
                }
            )
    for name, data in [("samples", rows), ("correlations", corr), ("distribution", stats), ("slots", ranges)]:
        save(name, data)
    print("design locked", states.shape)


def synthetic(data, ep):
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
    d["low"] = base.s.poses(d)[0]
    return d


class Features:
    def __init__(self, probes, renderer, d):
        self.renderer, self.d = renderer, d
        self.bad = {}
        ref = xr.LOCAL.render(renderer, P, d, "prior", self.bad)
        assert ref is not None
        d["images"] = torch.from_numpy(ref)
        self.ctx = [base.s.Frame(probes[e][0], d) for e in ENC]

    def obs(self, rgb):
        return np.stack([xr.LOCAL.spatial(f.encode(rgb)) - xr.LOCAL.spatial(f.m) for f in self.ctx])

    def render(self, p, i):
        if np.array_equal(p, P):
            return np.zeros((4, 50688), np.float32)
        rgb = xr.LOCAL.render(self.renderer, p, self.d, str(i), self.bad)
        if rgb is None:
            return np.full((4, 50688), np.nan, np.float32)
        return self.obs(rgb)


@torch.no_grad()
def train_inputs(shard):
    assert 0 <= shard < SHARDS
    _, data = base.h.raw_pool()
    probes, renderer = base.s.frozen()
    poses = np.load(OUT / "design.npz")["states"]
    banks = [np.load(base.OUT / "banks" / (e + ".npy"), mmap_mode="r") for e in ENC]
    start = perf_counter()
    for ep in np.unique(EP)[shard::SHARDS]:
        dst = OUT / "train" / f"{ep}.npz"
        if dst.exists():
            continue
        feat = Features(probes, renderer, synthetic(data, ep))
        ii = np.flatnonzero(EP == ep)
        # A is already encoded. Index each distinct pose once, preserving design multiplicity.
        cache = {tuple(p): i for i, p in enumerate(poses[0, ii])}
        assert len(cache) == 81
        index = np.empty((6, 81), int)
        new = []
        for j, block in enumerate(poses[:, ii]):
            for k, p in enumerate(block):
                key = tuple(p)
                if key not in cache:
                    cache[key] = len(cache)
                    new.append(feat.render(p, cache[key]))
                index[j, k] = cache[key]
        check = feat.render(poses[0, ii[9]], "reference_check")
        np.testing.assert_array_equal(check, np.stack([b[4400 + ii[9]] for b in banks]))
        np.savez(dst, index=index, extra=np.stack(new), bad=json.dumps(feat.bad))
        print(ep, len(new), len(feat.bad), round(perf_counter() - start, 1), flush=True)


def assemble():
    banks = [np.load(base.OUT / "banks" / (e + ".npy"), mmap_mode="r") for e in ENC]
    features = np.empty((6, 4, 3888, 50688), np.float32)
    bad = []
    for ep in np.unique(EP):
        ii = np.flatnonzero(EP == ep)
        with np.load(OUT / "train" / f"{ep}.npz") as a:
            index = a["index"]
            data = np.concatenate([np.stack([x[4400 + ii] for x in banks], axis=1), a["extra"]])
            for k, reason in json.loads(str(a["bad"])).items():
                for j, s in zip(*np.where(index == int(k))):
                    bad.append({"method": GROUPS[j], "index": int(ii[s]), "reason": reason})
            for j, idx in enumerate(index):
                features[j, :, ii] = data[idx]
    (OUT / "invalid_train.json").write_text(json.dumps(bad))
    mask = ~np.isin(np.arange(3888), [r["index"] for r in bad])
    assert np.isfinite(features).all(axis=(0, 1, 3))[mask].all()
    return features, banks, mask


@torch.no_grad()
def fit():
    assert not (OUT / "locked.npz").exists()
    features, banks, mask = assemble()
    assert len(set(zip(EP[mask], SLOT[mask]))) == 48 * 9
    valid = np.arange(3888, 4400)
    gt = np.concatenate([OLD["O"][valid], OLD["G"][valid]])
    groups = {
        (o, c): np.tile(OLD["category"][valid] == c, 2) & (np.repeat(["O", "G"], 512) == o)
        for o in "OG"
        for c in base.h.CATEGORIES
    }
    states = np.load(OUT / "design.npz")["states"]
    tables = []
    options = []
    locked = {}
    selection = {}
    source = np.load(base.OUT / "locked.npz")
    for i, e in enumerate(ENC):
        x = np.load(base.h.OUT / (e + ".npy"), mmap_mode="r")
        xv = base.tensor(np.vstack([x[OLD["order"][valid]], banks[i][valid]]))
        for j, m in enumerate(GROUPS):
            key = e + "_" + m
            if m == "A" and mask.all():
                coef = source[e + "_" + xr.MAIN]
                assert json.loads((base.OUT / "selected.json").read_text())[e + "_" + xr.MAIN] == FIXED
                locked[key + "_fixed"] = locked[key + "_selected"] = coef
                selection[key] = FIXED
                for target, tag in [(tables, "validation"), (options, "selection")]:
                    for row in base.read(tag):
                        if row["encoder"] == e and row["method"] == xr.MAIN:
                            target.append(dict(row, method=m))
                pred = base.reconstruct(P, (xv @ base.tensor(coef)).cpu().numpy(), "G")
                score = base.select_scores({}, pred, gt, groups, [])["add"]
                expected = next(
                    float(r["add"]) for r in options if r["encoder"] == e and float(r["lam"]) == FIXED
                )
                np.testing.assert_allclose(score, expected, rtol=1e-10)
                continue
            y = base.check_identity(P, states[j, mask])["G"]
            best = None
            for lam, scale, w in base.solve(features[j, i][mask], y, EP[mask], SLOT[mask]):
                pred = base.reconstruct(P, (xv @ base.tensor(w)).cpu().numpy(), "G")
                info = {"encoder": e, "method": m, "lam": lam, "scale": scale, "n_train": int(mask.sum())}
                row = dict(info, **base.select_scores(info, pred, gt, groups, tables))
                options.append(row)
                if lam == FIXED:
                    locked[key + "_fixed"] = w
                if best is None or (row["add"], -lam) < best[:2]:
                    best = (row["add"], -lam, row, w)
            best[2]["selected"] = 1
            locked[key + "_selected"] = best[3]
            selection[key] = -best[1]
            print(key, selection[key], best[0], flush=True)
    assert len(options) == 120 and len(tables) == 960 and len(locked) == 48
    save("validation", tables)
    save("selection", options)
    np.savez(OUT / "locked.npz", **locked)
    (OUT / "selection.json").write_text(json.dumps(selection, indent=2))


def heads():
    assert (OUT / "selection.json").exists()
    with np.load(OUT / "locked.npz") as f:
        return np.stack(
            [np.stack([np.stack([f[e + "_" + m + "_" + r] for m in GROUPS]) for e in ENC]) for r in REGIMES]
        )


def predict(weights, features):
    # One 50,688-vector per encoder, shared by all frozen heads.
    u = np.einsum("remij,ei->remj", weights, features.astype(float))
    return base.reconstruct(P, u, "G")


def grid_poses():
    original, ids = xr.candidates(None)
    original[0] = P
    extra = np.zeros((len(DENSE), 6))
    extra[:, 0] = DENSE
    # Share the unperturbed image.
    return np.concatenate([original, base.reconstruct(P, extra[DENSE != 0], "G")]), ids


@torch.no_grad()
def grid(shard):
    # Diagnostic inputs only. Neither fit nor selection has access to these arrays.
    assert 0 <= shard < 4
    _, data = base.h.raw_pool()
    probes, renderer = base.s.frozen()
    poses, _ = grid_poses()
    for ep in np.unique(OLD["episode"][3888:4400])[shard::4]:
        dst = OUT / "grid" / f"{ep}.npz"
        if dst.exists():
            continue
        f = Features(probes, renderer, synthetic(data, ep))
        features = np.stack([f.render(p, i) for i, p in enumerate(poses)])
        np.savez(dst, features=features, bad=json.dumps(f.bad))
        print("grid", ep, len(f.bad), flush=True)


def iter_frames(shard):
    import grasp_dynamic_attribution as dyn

    if shard == 0:
        for k in dyn.ROWS:
            if k["arm"] != "L":
                continue
            path, name = base.old.replay.paths(k)
            with np.load(path) as z:
                a = {
                    key: z[key][:1]
                    for key in (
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
                    )
                }
            yield "L", k["group"], k["seed"], name, a
        for (group, seed), (_, a) in base.s.load_frames().items():
            yield "history", group, seed, f"history_{group}_{seed}.npz", a
    else:
        for m, _, _ in [x for x in xr.physical() if x[0]["arm"] == "five"][shard - 1 :: 3]:
            group, seed = m["group"], m["seed"]
            with np.load(base.nl.OUT / group / seed / "frame.npz") as a:
                yield "five", group, int(seed), f"five_{group}_{seed}.npz", dict(a)


def pose_rows(meta, gt, poses, d, renderer, fixture):
    target = xr.split_pose(gt[None])[0]
    out = base.metrics(poses, gt, fixture)
    grip = base.labels(gt, poses)["G"]
    lever = -((base.rot(poses) - base.rot(gt)) @ base.ARM)[:, 0] * 1e6
    y = xr.split_pose(poses)
    np.testing.assert_allclose(y[:, 2] - target[2], grip[:, 0] + lever, atol=1e-8)
    checks = {}
    for i, (tag, pose) in enumerate(zip(meta, poses)):
        key = tuple(pose)
        if key not in checks:
            checks[key] = base.s.valid(renderer, pose, d)
        row = dict(
            tag,
            issue=checks[key],
            lever=lever[i],
            abs_lever=abs(lever[i]),
            aligned=int(grip[i, 0] * lever[i] > 0),
            **{k: v[i] for k, v in out.items()},
        )
        for j, axis in [(0, "gx"), (2, "ox")]:
            t = target[j]
            u = y[i, j]
            e = u - t
            excess = e * np.sign(t)
            row.update(
                {
                    axis + "_" + k: v
                    for k, v in {
                        "required": t,
                        "pred": u,
                        "error": e,
                        "mae": abs(e),
                        "update": abs(u),
                        "gain": u / t if abs(t) > 50 else np.nan,
                        "direction": int(u * np.sign(t) > 1) if abs(t) > 1 else np.nan,
                        "over": int(excess > 0),
                        "excess": max(0, excess),
                        "under": max(0, -excess),
                    }.items()
                }
            )
        yield row


def decompose(meta, pred, gt, obs):
    keys = ["gx", "ry", "ox"]
    # Bits 1/2/4 are grip X, Ry and the four remaining axes, respectively.
    err = xr.split_pose(pred.reshape(-1, 7)).reshape(8, -1, 3) - xr.split_pose(gt)[:, None, :]
    effects = xr.mobius(err)
    real = xr.split_pose(obs) - xr.split_pose(gt[-1:])[0]
    gap = real - err[-1]
    np.testing.assert_allclose(effects[0], 0, atol=1e-8)
    np.testing.assert_allclose(effects.sum(0) + gap, real, atol=1e-8)
    for i, tag in enumerate(meta):
        for j, key in enumerate(keys):
            row = dict(tag, axis=key, error=real[i, j], mae=abs(real[i, j]))
            for k, v in zip(
                ["x", "ry", "x_ry", "rest", "x_rest", "ry_rest", "triple", "gap"],
                np.r_[effects[1:, i, j], gap[i, j]],
            ):
                row[k] = v
                row[k + "_abs"] = abs(v)
            if key == "ox":
                row["pure_grip"] = effects[1, i, 0]
                row["pure_lever"] = effects[1, i, 2] - effects[1, i, 0]
            yield row


@torch.no_grad()
def frames(shard):
    assert 0 <= shard < 4
    weights = heads()
    probes, renderer = base.s.frozen()
    rows = []
    terms = []
    for i, (arm, g, seed, name, a) in enumerate(iter_frames(shard)):
        if not a["available"][0].all():
            raise ValueError(name)
        d = xr.LOCAL.prev.inputs(a)
        actual = d["images"]
        f = Features(probes, renderer, d)
        obs = predict(weights, f.obs(actual))
        with np.load(base.OUT / "frames" / name) as z:
            np.testing.assert_allclose(
                obs[0, :, 0], np.stack([z[k] for k in xr.METHODS[3:]]), atol=1e-10, rtol=0
            )
            ref = np.stack([z[k] for k in ("A", "H5", "OO")])
        common = {"arm": arm, "group": g, "seed": seed}
        tags = [dict(common, regime=r, encoder=e, method=m) for r in REGIMES for e in ENC for m in GROUPS]
        old = [dict(common, regime="archive", encoder="current", method=m) for m in ("prior", "H5", "OO")]
        flat = obs.reshape(-1, 7)
        gt = a["label_pose"][0]
        result = list(
            pose_rows(tags + old, gt, np.vstack([flat, ref]), d, renderer, base.rot(a["tcp_in_fixture"][0]))
        )
        rows.extend(result)
        aux = {}
        if arm == "five":
            with np.load(xr.OUT / "samples" / (g + "_" + str(seed) + ".npz")) as z:
                poses = z["poses"]
                cf = np.stack([predict(weights, f.render(p, k)) for k, p in enumerate(poses)])
                np.testing.assert_allclose(
                    cf[:, 0, :, 0], z["pred"][3:].transpose(1, 0, 2), atol=1e-10, rtol=0
                )
            terms.extend(decompose(tags, cf, poses, flat))
            aux["counter"] = cf
        np.savez(
            OUT / "frames" / name, pred=obs, bad=json.dumps(f.bad), issues=[r["issue"] for r in result], **aux
        )
        if i % 20 == 0:
            print("observations", arm, g, i, flush=True)
    save("physical" + str(shard), rows)
    if terms:
        save("factorial" + str(shard), terms)


@torch.no_grad()
def motion():
    import grasp_dynamic_attribution as dyn

    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    with base.old.loop.gx.once.frozen_source() as (_, models, _, _):
        for i, k in enumerate(dyn.ROWS):
            if k["arm"] != "L":
                continue
            src, name = base.old.replay.paths(k)
            path = OUT / "motion" / name
            if path.exists():
                with np.load(path) as a:
                    rows.extend(json.loads(str(a["rows"])))
                continue
            with np.load(OUT / "frames" / name) as z:
                assert all(not t for t in z["issues"][:48])
                poses = z["pred"][:, 0].reshape(-1, 7)
            # An independently selected lambda can coincide with the fixed one.
            unique, inv = np.unique(poses, axis=0, return_inverse=True)
            v, _, _, d = dyn.archived(i)
            truth = v["gt"]
            n = len(truth)
            r = base.rot(truth)
            xyz = truth[:, :3] * 1e6
            rotations = []
            positions = []
            for p in unique:
                rr, dp = base.old.compose(np.stack([np.zeros_like(d), d]), base.rot(p))
                rotations.extend(rr)
                positions.extend(dp + p[:3] * 1e6)
            rotations = np.stack(rotations)
            positions = np.stack(positions)
            est = base.pack(rotations, positions * 1e-6)
            terms = dyn.point_terms(
                np.concatenate([rotations, positions[..., None]], -1),
                np.concatenate([r, xyz[..., None]], -1),
                base.cad_products(),
            )
            curves = {
                key: terms[key] for key in ("add", "dynamic_add", "init_sq", "motion_sq", "cross", "sq")
            }
            curves.update(
                tip=base.norm(positions - xyz + (rotations - r) @ base.edge().mean(0)),
                angle=base.old.angle(rotations @ r.transpose(0, 2, 1)),
            )
            ctrl, details = dyn.commands(models["actor"], src, np.concatenate([est, truth[None]]))
            for key in ("input18", "tcp", "tcp_deg", "jitter", "jitter_deg"):
                curves[key] = ctrl[key][:-1]
            with np.load(xr.OUT / "motion" / name) as ref:
                for key in ["add", "dynamic_add", "tcp", "input18"]:
                    ix = [list(ref["methods"]).index("A_" + mode) for mode in ("hold", "D")]
                    np.testing.assert_allclose(
                        curves[key][2 * inv[0] : 2 * inv[0] + 2], ref[key][ix], atol=1e-5
                    )
            result = []
            for j, idx in enumerate(inv):
                for shift, mode in enumerate(["hold", "D"]):
                    values = {
                        key: float(a[2 * idx + shift, int("jitter" in key) :].mean())
                        for key, a in curves.items()
                    }
                    result.append(
                        dict(
                            base.old.replay.meta(k),
                            regime=REGIMES[j // 6],
                            encoder="current",
                            method=GROUPS[j % 6] + "_" + mode,
                            n=n,
                            **values,
                        )
                    )
            np.savez(path, rows=json.dumps(result), index=inv, poses=est, **curves, **details)
            rows.extend(result)
            if len(rows) % 240 == 0:
                print("motion", len(rows) // 24, flush=True)
    assert len(rows) == 87 * 24 and sum(r["n"] for r in rows) == 22185 * 24
    save("motion", rows)
    save("ideal", base.nl.read(xr.OUT / "motion_means.csv"))


def finite_mean(a):
    x = np.asarray(a)
    ok = np.isfinite(x)
    return np.divide(
        np.where(ok, x, 0).sum(0), ok.sum(0), out=np.full(x.shape[1:], np.nan), where=ok.sum(0) > 0
    )


def summary(name, rows, idx, fields):
    result = []
    for tag, part in xr.blocks(rows, *idx).items():
        avg = finite_mean([[float(r[k]) for k in fields] for r in part])
        result.append(dict(zip(idx, tag), n=len(part), **dict(zip(fields, avg))))
    save(name, result)
    return result


def stats(name, rows, fields, metrics, aggregate=False):
    parts = rows
    if aggregate:
        parts = rows + [dict(r, group="all") for r in rows]
    keys = ["arm", "group", "regime", "encoder", "method"]
    unit = summary(name + "_units", parts, keys + ["seed"], fields)
    summary(name + "_means", unit, keys, fields)
    tests = []
    pairs = []
    for group, part in xr.blocks(unit, "arm", "group", "regime").items():
        if group[-1] == "archive":
            continue
        values = {
            (e, m): {r["seed"]: np.array([r[k] for k in metrics]) for r in block}
            for (e, m), block in xr.blocks(part, "encoder", "method").items()
        }

        def compare(label, enc, items, values=values, group=group):
            series = [values[k] for k in items]
            ids = sorted(set.intersection(*(set(y) for y in series)))
            tag = {"arm": group[0], "group": group[1], "regime": group[2], "encoder": enc, "contrast": label}
            if not ids:
                return
            d = np.array([sum(a * y[k] for a, y in zip([1, -1, -1, 1], series)) for k in ids])
            for seed, row in zip(ids, d):
                pairs.append(dict(tag, seed=seed, **dict(zip(metrics, row))))
            for k, x in zip(metrics, d.T):
                valid = x[np.isfinite(x)]
                if not len(valid):
                    continue
                b = bootstrap(len(valid))
                lo, hi = np.percentile(b @ valid, [2.5, 97.5])
                tests.append(
                    dict(
                        tag,
                        metric=k,
                        n=len(valid),
                        better=sum(valid < 0),
                        tie=sum(valid == 0),
                        worse=sum(valid > 0),
                        mean=valid.mean(),
                        median=np.median(valid),
                        lo=lo,
                        hi=hi,
                    )
                )

        for enc in sorted({e for e, m in values}):
            for suffix in ["_hold", "_D"] if name == "motion" else [""]:
                for code in PAIRS + ["DCBA", "FEDC", "DA", "EA", "FA"]:
                    compare(
                        code[:2] + ("-" + code[2:] if len(code) > 2 else "") + suffix,
                        enc,
                        [(enc, c + suffix) for c in code],
                    )
            if name == "motion":
                for m in GROUPS:
                    compare(m + "_D:hold", enc, [(enc, m + "_D"), (enc, m + "_hold")])
            elif enc != "current":
                for m in GROUPS:
                    compare(m + ":current-" + enc, "current", [("current", m), (enc, m)])
    save(name + "_pairs", pairs)
    save(name + "_ci", tests)


@lru_cache(None)
def bootstrap(n):
    indices = np.random.default_rng(SEED).integers(n, size=(20000, n))
    return (
        np.bincount((indices + np.arange(20000)[:, None] * n).ravel(), minlength=20000 * n).reshape(20000, n)
        / n
    )


def physical_tables():
    phys = reduce(operator.iadd, [read("physical" + str(j)) for j in range(4)], [])
    assert len(phys) == 262 * 51
    save("physical", phys)
    counts = []
    for tag, part in xr.blocks(phys, "arm", "group", "regime", "encoder", "method").items():
        ok = [r for r in part if not r["issue"]]
        row = dict(
            zip(["arm", "group", "regime", "encoder", "method"], tag),
            n=len(part),
            invalid=len(part) - len(ok),
        )
        for k in ("gx", "ox"):
            over = [float(r[k + "_excess"]) for r in ok if int(r[k + "_over"])]
            row[k + "_count"] = len(over)
            row[k + "_mean_over"] = np.mean(over) if over else np.nan
        counts.append(row)
    save("counts", counts)
    valid = [r for r in phys if not r["issue"]]
    near = [dict(r, group="near") for r in valid if abs(float(r["ox_required"])) <= 50]
    fields = list(valid[0])[7:]
    metrics = ["add", "tip", "gx_mae", "ox_mae", "angle", "z", "ry"]
    stats("frames", valid, fields, metrics, True)
    stats("near", near, fields, metrics)
    fact = reduce(operator.iadd, [read("factorial" + str(j)) for j in range(1, 4)], [])
    assert len(fact) == 144 * 48 * 3
    save("factorial", fact)
    keys = ["group", "regime", "encoder", "method", "axis"]
    summary("factorial_means", fact, keys, list(fact[0])[7:-2])
    origin = [r for r in fact if r["axis"] == "ox"]
    summary("lever_means", origin, keys, ["pure_grip", "pure_lever"])


def motion_tables():
    r = read("motion")
    assert len(r) == 87 * 24
    stats(
        "motion", r, list(r[0])[7:], ["add", "tip", "input18", "tcp", "tcp_deg", "jitter", "jitter_deg"], True
    )


def grid_stats():
    grid_tables()
    for name in ["dense", "response"]:
        rows = read(name)
        fields = [k for k in rows[0] if k not in ("group", "arm", "seed", "regime", "encoder", "method", "n")]
        metrics = (
            ["ox_mae", "ry_mae", "gx_mae", "ox_rmse", "ox_violations"]
            if name == "dense"
            else ["false_ry", "false_x", "pure_ry", "ox_joint", "origin_ox_change"]
        )
        stats(name, rows, fields, metrics)


def tables():
    grid_stats()
    physical_tables()
    motion_tables()


def signal_stats(meta, x, a):
    out = dict(meta, n=len(x))
    for name, u in zip(xr.KEYS, a.T):
        error = u if name == "ry" else u - x
        abs_err = abs(error)
        for key, v in {
            "mae": abs_err.mean(),
            "rmse": np.sqrt((error**2).mean()),
            "p95": np.percentile(abs_err, 95),
            "maximum": abs_err.max(),
        }.items():
            out[name + "_" + key] = v
        if name != "ry":
            e = error * np.sign(x)
            out.update(
                {
                    name + "_" + k: v
                    for k, v in {
                        "violations": int(sum(np.diff(u) <= 0)),
                        "over": int(sum(e > 0)),
                        "overshoot": e.clip(0).mean(),
                        "under": int(sum(e < 0)),
                        "undershoot": (-e).clip(0).mean(),
                    }.items()
                }
            )
    return out


def grid_tables():
    weights = heads()
    poses, ids = grid_poses()
    index = {k: i for i, k in enumerate(ids)}
    off = np.r_[np.arange(255, 305), 0, np.arange(305, 355)]
    assert len(off) == len(DENSE) == 101
    truth = xr.split_pose(poses)
    np.testing.assert_allclose(truth[off, 2], DENSE, atol=1e-8)
    summaries = []
    curves = []
    parity = []
    cross = []
    measures = []
    bad = {}
    for ep in np.unique(OLD["episode"][3888:4400]):
        with np.load(OUT / "grid" / f"{ep}.npz") as z:
            bank = z["features"]
            if failed := json.loads(str(z["bad"])):
                bad[int(ep)] = failed
        for i, e in enumerate(ENC):
            w = weights[:, i].transpose(2, 0, 1, 3).reshape(50688, -1)
            outputs = (bank[:, i].astype(float) @ w).reshape(len(poses), 2, 6, 6)
            for q, reg in enumerate(REGIMES):
                for j, m in enumerate(GROUPS):
                    tag = {"arm": "synthetic", "seed": int(ep), "encoder": e, "regime": reg, "method": m}
                    values = xr.project_partial(base.reconstruct(P, outputs[:, q, j], "G"))
                    if m == "A" and q == 0:
                        with np.load(xr.OUT / "samples" / f"grid_{ep}.npz") as z:
                            saved = xr.project_partial(z["pred"][3 + i])
                        np.testing.assert_allclose(values[:255], saved, atol=1e-5, rtol=0)
                    dense = values[off]
                    ok = np.isfinite(dense).all(1)
                    slopes = np.diff(dense, axis=0) / np.diff(DENSE)[:, None]
                    for k, x in enumerate(DENSE):
                        r = dict(tag, x=x)
                        for h, key in enumerate(xr.KEYS):
                            r[key] = dense[k, h]
                            r[key + "_error"] = dense[k, h] - (0 if key == "ry" else x)
                            r[key + "_slope"] = slopes[k - 1, h] if k else np.nan
                        curves.append(r)
                        if x > 0:
                            odd = (dense[k] - dense[-1 - k]) / 2
                            even = (dense[k] + dense[-1 - k]) / 2 - dense[50]
                            parity.append(
                                dict(
                                    tag,
                                    x=x,
                                    **{key + "_gain": t / x for key, t in zip(xr.KEYS, odd)},
                                    **{key + "_even": t for key, t in zip(xr.KEYS, even)},
                                )
                            )
                    for g, mask in [("dense", ok), ("between", ok & (DENSE != 0))] + [
                        (
                            ("positive" if s > 0 else "negative") + str(k),
                            ok & (DENSE * s > lo) & (DENSE * s <= hi),
                        )
                        for k, (lo, hi) in enumerate(itertools.pairwise(RANGES))
                        for s in [-1, 1]
                    ]:
                        summaries.append(signal_stats(dict(tag, group=g), DENSE[mask], dense[mask]))
                    anchors = np.sort(np.unique(OLD["nominal"][4400:, 0] * 1e6).round().astype(int))
                    anchors = anchors[anchors != 0]
                    vals = values[[index[x, 0, "G"] for x in anchors]]
                    good = np.isfinite(vals).all(1)
                    summaries.append(signal_stats(dict(tag, group="anchors"), anchors[good], vals[good]))
                    rows = []
                    error = values - truth
                    for k, (x, y, c) in enumerate(ids):
                        ix = index[x, 0, "G"]
                        iy = index[0, y, c]
                        change = values[k] - values[ix]
                        inter = error[k] - error[ix] - error[iy] + error[0]
                        r = dict(tag, x=x, ry=y, center=c, valid=int(np.isfinite(values[k]).all()))
                        for h, key in enumerate(xr.KEYS):
                            r.update(
                                {
                                    key + "_pred": values[k, h],
                                    key + "_true": truth[k, h],
                                    key + "_error": error[k, h],
                                    key + "_change": change[h],
                                    key + "_interaction": inter[h],
                                }
                            )
                        rows.append(r)
                    cross.extend(rows)

                    def mean(key, condition, fn=abs, rows=rows):
                        return np.nanmean(
                            [
                                fn(r[key])
                                for r in rows
                                if r["valid"] and condition(r["x"], r["ry"], r["center"])
                            ]
                        )

                    metrics = {
                        "false_ry": mean("ry_pred", lambda x, y, c: x and not y),
                        "false_x": mean("gx_pred", lambda x, y, c: y and not x and c == "G"),
                        "pure_ry": mean("ry_error", lambda x, y, c: y and not x and c == "G"),
                        "neg15": values[index[0, -0.15, "G"], 1],
                        "pos15": values[index[0, 0.15, "G"], 1],
                        "pos500": values[index[500, 0, "G"], 1],
                        "pos1000": values[index[1000, 0, "G"], 1],
                    }
                    for key in xr.KEYS:
                        metrics[key + "_joint"] = mean(
                            key + "_interaction", lambda x, y, c: x and y and c == "G"
                        )
                    for key, cond in [
                        ("pure", lambda r: not r["x"] and r["center"] == "G"),
                        ("grip", lambda r: r["center"] == "G"),
                        ("origin", lambda r: r["center"] == "O"),
                    ]:
                        b = [r for r in rows if r["ry"] and r["valid"] and cond(r)]
                        ratios = np.array([r["ry_change"] / r["ry"] for r in b])
                        metrics[key + "_gain"] = ratios.mean()
                        metrics[key + "_direction"] = (ratios > 0).mean()
                        metrics[key + "_ox_change"] = np.mean([abs(r["ox_change"]) for r in b])
                        metrics[key + "_gx_change"] = np.mean([abs(r["gx_change"]) for r in b])
                    measures.append(dict(tag, group="crossed", **metrics))
        print("grid evaluation", ep, flush=True)
    (OUT / "invalid_grid.json").write_text(json.dumps(bad))
    save("curve", curves)
    save("parity", parity)
    save("cross", cross)
    save("dense", summaries)
    save("response", measures)


def report():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def current(file):
        return [r for r in read(file) if r["encoder"] == "current" and r["regime"] == "fixed"]

    def finish(fig, name):
        fig.savefig(OUT / (name + ".png"), dpi=155)
        plt.close(fig)

    data = current("curve")
    odd = current("parity")
    fig, axes = plt.subplots(5, 3, figsize=(14, 15), layout="constrained")
    for ax, key, title in zip(
        axes.flat,
        [
            "gx",
            "ry",
            "ox",
            "gx_error",
            "ry_error",
            "ox_error",
            "gx_slope",
            "ry_slope",
            "ox_slope",
            "gx_gain",
            "ry_gain",
            "ox_gain",
            "gx_even",
            "ry_even",
            "ox_even",
        ],
        [
            "Grip X (µm)",
            "False Ry (°)",
            "Origin X (µm)",
            "Grip X error (µm)",
            "Ry error (°)",
            "Origin X error (µm)",
            "Grip local slope",
            "Ry local slope (°/µm)",
            "Origin local slope",
            "Grip odd gain",
            "Ry odd response (°/µm)",
            "Origin odd gain",
            "Grip even bias (µm)",
            "Ry even bias (°)",
            "Origin even bias (µm)",
        ],
    ):
        rows = odd if key in odd[0] else data
        for m in GROUPS:
            block = xr.blocks([r for r in rows if r["method"] == m], "x")
            x = sorted(block, key=lambda s: float(s[0]))
            y = [np.mean([float(r[key]) for r in block[t]]) for t in x]
            ax.plot([float(t[0]) for t in x], y, label=m, lw=1.4)
        if key in ("gx", "ox"):
            ax.plot(DENSE, DENSE, "k--", lw=0.8)
        else:
            ax.axhline(
                float(key in ("ox_gain", "ox_slope", "gx_gain", "gx_slope")), color=".3", lw=0.8, ls=":"
            )
        ax.set_title(title)
    axes[0, 1].legend(ncol=3, fontsize=8)
    fig.supxlabel("True grip X (µm)   •   current, λ = 0.01, eight contexts")
    finish(fig, "response")
    rows = [r for r in current("cross") if r["center"] == "G"]
    xs = sorted(xr.X)
    ys = sorted(xr.RY)
    fig, axes = plt.subplots(3, 6, figsize=(18, 8), layout="constrained")
    for a, key, title in zip(
        axes,
        ["ry_pred", "ox_error", "ox_interaction"],
        ["Predicted Ry (°)", "Origin X error (µm)", "Interaction (µm)"],
    ):
        data = xr.blocks(rows, "method", "x", "ry")
        values = np.array(
            [
                [[np.mean([float(r[key]) for r in data[m, str(x), str(y)]]) for x in xs] for y in ys]
                for m in GROUPS
            ]
        )
        limit = np.abs(values).max()
        for i, (ax, m, v) in enumerate(zip(a, GROUPS, values)):
            im = ax.imshow(v, cmap="RdBu_r", vmin=-limit, vmax=limit, origin="lower", aspect="auto")
            ax.set_title(m)
            ax.set_xticks(range(0, len(xs), 3), xs[::3], fontsize=8, rotation=40)
            ax.set_yticks(range(len(ys)), ys if i == 0 else [], fontsize=8)
            if not i:
                ax.set_ylabel(title)
        fig.colorbar(im, ax=a.tolist(), shrink=0.8)
    fig.supxlabel("True grip X (µm)   •   rows within panels show true Ry (°)")
    finish(fig, "crossed")
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), layout="constrained")
    for ax, g, key, label in zip(
        axes, ["all", "plus"], ["add", "ox_mae"], ["Five offsets, ADD", "+1 mm, origin X MAE"]
    ):
        rows = [r for r in current("frames_pairs") if r["arm"] == "five" and r["group"] == g]
        for code in PAIRS:
            items = sorted((r for r in rows if r["contrast"] == code), key=lambda r: r["seed"])
            ax.scatter(
                [r["seed"][-3:] for r in items], [float(r[key]) for r in items], s=17, label="−".join(code)
            )
        ax.axhline(0, ls=":", c="k")
        ax.set_ylabel(label + " Δ (µm)")
    axes[0].legend(ncol=7, fontsize=9)
    fig.supxlabel("Base seed suffix   •   negative favors the first method")
    finish(fig, "paired")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    data = {(r["group"], r["method"]): r for r in current("motion_means")}
    for a, g in zip(axes, ["all", "plus"]):
        for ax, key in zip(a, ["add", "tip", "tcp"]):
            for k, mode in enumerate(["hold", "D"]):
                ax.bar(
                    np.arange(6) + (0.36 * k - 0.18),
                    [float(data[g, m + "_" + mode][key]) for m in GROUPS],
                    width=0.36,
                    label=mode,
                )
            ax.set_xticks(np.arange(6), list(GROUPS))
            ax.set_title(g + "  /  " + key + " (µm)")
    axes[0, 0].legend()
    fig.supxlabel("Initial supervision   •   L trajectories, matched offline replay")
    finish(fig, "motion")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage", choices=["plan", "train_inputs", "fit", "grid", "frames", "motion", "tables", "report"]
    )
    p.add_argument("--shard", type=int)
    args = p.parse_args()
    if args.stage == "plan":
        plan()
    elif args.stage == "train_inputs":
        base.old.kit(train_inputs, args.shard)
    elif args.stage == "fit":
        fit()
    elif args.stage == "grid":
        base.old.kit(grid, args.shard)
    elif args.stage == "frames":
        base.old.kit(frames, args.shard)
    elif args.stage == "motion":
        base.old.kit(motion)
    elif args.stage == "tables":
        tables()
    else:
        report()
