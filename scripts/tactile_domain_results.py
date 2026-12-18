"""Frame-aligned offline diagnostics for the locked tactile perturbations."""

import argparse
import csv
from functools import lru_cache
import json
import time

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata
import tactile_domain as d
from tactile_domain import OUT, MODELS, COND, p

PHASES = ["all", "first", "short", "warm", "before", "contact", "inserted"]
SEEDS = sorted(set(k["seed"] for k in p.ROWS))
SOURCE = ["L", "A", "B"]
ACTOR_INDEX = MODELS.index("I_obs_full")
CAD = p.temporal.r.old.cad_error
ARM = np.array([0.0, 0.0, 39500.0])
R0 = Rotation.from_quat(np.roll(p.d.SPEC["prior"][3:], -1)).as_matrix()
TIP = p.temporal.r.base.edge().mean(0) - ARM


def norm(v):
    return np.linalg.norm(v, axis=-1)


def matrices(y):
    return (
        Rotation.from_rotvec(y[..., 3:6].reshape(-1, 3), degrees=True)
        .as_matrix()
        .reshape(*y.shape[:-1], 3, 3)
    )


def diff_planes(rot, pos):
    return np.diff(rot, axis=-3), np.diff(pos, axis=-2)


def auc(y, s):
    pos = y == 1
    n = pos.sum()
    if n == 0 or n == len(y):
        return np.full(s.shape[:-1], np.nan)
    ranks = rankdata(s, axis=-1)
    return (ranks[..., pos].sum(-1) - n * (n + 1) / 2) / (n * (len(y) - n))


def values(x, y, anchor):
    out = {}
    truth = matrices(y) @ R0
    true_p = y[:, :3] - truth @ ARM
    step = CAD(*diff_planes(truth, true_p))
    for prefix, idx in [("absolute", 0), ("dynamic", 6)]:
        pred = x[..., idx : idx + 6]
        label = y[:, idx : idx + 6]
        err = pred - label
        out[prefix] = norm(err * p.SCALE)
        out[prefix + "_shift"] = norm((pred - pred[:1]) * p.SCALE)
        for j, key in enumerate(["gx", "gy", "gz", "rx", "ry", "rz"]):
            out[prefix + "_" + key] = abs(err[..., j])
        dr = matrices(pred)
        delta = dr @ matrices(label).swapaxes(-1, -2)
        omega = (
            Rotation.from_matrix(delta.reshape(-1, 3, 3))
            .as_rotvec(degrees=True)
            .reshape(err.shape[:-1] + (3,))
        )
        out[prefix + "_angle"] = norm(omega)
        if idx:
            out["clean_anchor_error"] = norm((err + anchor[:, :, None, :]) * p.SCALE)
            out["clean_anchor_shift"] = norm((pred - pred[:1] + anchor[:, :, None, :]) * p.SCALE)
            continue
        r = dr @ R0
        rot = r - truth
        pos = pred[..., :3] - r @ ARM
        out["add"] = CAD(rot, pos - true_p)
        out["tip"] = norm(err[..., :3] + rot @ TIP)
        out["jitter"] = np.pad(CAD(*diff_planes(r, pos)), ((0, 0), (0, 0), (1, 0)), constant_values=np.nan)
        out["static"] = np.where(np.r_[False, step <= 1], out["jitter"], np.nan)
        for j, key in enumerate("xyz"):
            out["origin_" + key] = abs((pos - true_p)[..., j])
            out["geo_r" + key] = abs(omega[..., j])
    out["load"] = abs(x[..., 13] - y[:, 13])
    out["contact_brier"] = (x[..., 12] - y[:, 12]) ** 2
    return out


def mean(a, axis=0):
    valid = np.isfinite(a)
    n = valid.sum(axis)
    return np.divide(np.where(valid, a, 0.0).sum(axis), n, out=np.full(n.shape, np.nan), where=n > 0)


def one(i, y, phase):
    clean = np.load(OUT / "clean" / f"{i}.npz")["pred"]
    with np.load(OUT / "shift" / f"{i}.npz") as f:
        x = np.concatenate([clean[None], f["pred"]]).astype(float)
        anchor = np.pad(f["anchor"], ((1, 0), (0, 0), (0, 0)))
        energy = f["energy"]
        pixels = f["pixels"]
        assert not f["invalid"].any()
    assert x.shape == (len(COND), len(MODELS), len(y), 14) and np.isfinite(x).all()
    assert not x[:, :, 0, 6:12].any() and np.all(x[:, ACTOR_INDEX] == x[:1, ACTOR_INDEX])
    metrics = values(x, y, anchor)
    t = np.arange(len(y))
    masks = [t >= 0, t == 0, t < 29, t >= 29, phase == 1, phase == 2, phase == 3]
    keys = [*metrics, "contact_auc"]
    scores = []
    counts = []
    for mask in masks:
        ok = mask & (t > 0)
        tab = [mean(a[..., mask], -1) for a in metrics.values()]
        tab.append(auc(y[ok, 12], x[..., ok, 12]))
        scores.append(np.stack(tab, -1))
        counts.append(
            [mask.sum(), ok.sum(), np.isfinite(metrics["static"][0, 0, mask]).sum(), np.sum(y[ok, 12])]
        )
    data = dict(scores=np.stack(scores), keys=keys, counts=counts, pixels=pixels, energy=energy)
    if p.ROWS[i]["reason"] != "success":
        data.update({k: metrics[k] for k in ("dynamic", "absolute", "add", "tip")})
        data.update(gt=y, phase=phase)
    return data


def geometry():
    assert (OUT / "nominal.json").is_file()
    with np.load(OUT / "targets.npz") as f:
        y, ph = f["y"], f["phase"]
    (OUT / "metrics").mkdir(exist_ok=True)
    start = time.monotonic()
    for j, i in enumerate(d.ORDER):
        path = OUT / "metrics" / f"{i}.npz"
        if not path.exists():
            sl = p.span(i)
            d.atomic(path, **one(i, y[sl], ph[sl]))
        if j % 10 == 0 or j in (86, 260):
            print("METRICS", j + 1, round(time.monotonic() - start, 1), flush=True)


def save(name, rows):
    p.u.table(name, rows, OUT)


def group():
    clean = []
    cases = []
    pixels = []
    sensitivity = []
    for i, row in enumerate(p.ROWS):
        with np.load(OUT / "metrics" / f"{i}.npz") as f:
            data = f["scores"]
            keys = f["keys"].tolist()
            meta = dict(i=i, arm=row["arm"], seed=row["seed"], group=row["group"], fold=d.FOLD[i])
            for q, cond in enumerate(COND[1:]):
                low, high, border, rms = f["pixels"][q]
                pixels.append(dict(**meta, condition=cond, low=low, high=high, border=border, rms=rms))
            if row["reason"] == "success":
                clean.append((meta, data, f["counts"], f["energy"]))
            else:
                pred = np.concatenate(
                    [
                        np.load(OUT / "clean" / f"{i}.npz")["pred"][None],
                        np.load(OUT / "shift" / f"{i}.npz")["pred"],
                    ]
                )
                y = f["gt"]
                curves = {k: f[k] for k in ("add", "tip", "dynamic", "absolute")}
                for q, cond in enumerate(COND):
                    for j, name in enumerate(MODELS):
                        for left in (30, 15, 5, 1):
                            t = len(y) - left
                            cases.append(
                                dict(
                                    **meta,
                                    left=left,
                                    condition=cond,
                                    model=name,
                                    **{k: v[q, j, t] for k, v in curves.items()},
                                    **{
                                        k + s: arr[h]
                                        for k, arr in (("gt_", y[t, 6:12]), ("pred_", pred[q, j, t, 6:12]))
                                        for h, s in enumerate(("gx", "gy", "gz", "rx", "ry", "rz"))
                                    },
                                )
                            )
    assert len(clean) == 258 and len(cases) == 3 * 4 * len(COND) * len(MODELS)
    seeds = []
    for arm in SOURCE:
        block = []
        changes = []
        for seed in SEEDS:
            g = [item for item in clean if item[0]["arm"] == arm and item[0]["seed"] == seed]
            block.append(mean(np.stack([z[1] for z in g])))
            changes.append(mean(np.stack([np.sqrt(z[3][..., 0] / z[3][..., 1]) for z in g])))
        seeds.append(np.stack(block))
        for q, cond in enumerate(COND[1:]):
            for j, tag in enumerate(d.TAGS):
                delta = np.array(changes)[:, q, j]
                sensitivity.append(
                    dict(arm=arm, condition=cond, tag=tag, relative=delta.mean(), median=np.median(delta))
                )
    save("slips", cases)
    save("pixels", pixels)
    save("features", sensitivity)
    z = np.stack(seeds)
    d.atomic(
        OUT / "seed.npz",
        values=z,
        keys=keys,
        arm=SOURCE,
        seed=SEEDS,
        phase=PHASES,
        condition=COND,
        model=MODELS,
    )
    rows = []
    for a, arm in enumerate(SOURCE):
        vals = mean(z[a])
        for h, phase in enumerate(PHASES):
            for q, cond in enumerate(COND):
                for b, m in enumerate(MODELS):
                    v = vals[h, q, b]
                    ref = vals[h, 0, b]
                    delta = v - ref
                    rel = np.divide(delta, ref, out=np.full_like(v, np.nan), where=ref != 0)
                    rows.append(
                        dict(
                            arm=arm,
                            stage=phase,
                            condition=cond,
                            model=m,
                            **{
                                pre + k: value
                                for pre, arr in [("", v), ("delta_", delta), ("relative_", rel)]
                                for k, value in zip(keys, arr)
                            },
                        )
                    )
    save("summary", rows)
    return z, keys


def comparisons():
    for k in ("obs", "diff"):
        for w in ("full", "p128"):
            for x, y in (
                [
                    ("E", "A"),
                    ("D", "A"),
                    ("B", "A"),
                    ("C", "B"),
                    ("D", "C"),
                    ("E", "C"),
                    ("E", "B"),
                    ("E", "D"),
                ]
                + [(x, r + x) for x in "DE" for r in ("71", "72", "73")]
                + [(r + "E", r + "D") for r in ("71", "72", "73")]
            ):
                yield f"{x}_{k}_{w}", f"{y}_{k}_{w}"
            yield f"E_{k}_{w}", f"F_{k}_full"
        yield f"IF_{k}_full", "I_obs_full"
    for m in MODELS:
        if "_diff_" in m and not m.startswith("IF_"):
            yield m, m.replace("_diff_", "_obs_")
        if m.endswith("_p128"):
            yield m, m.replace("_p128", "_full")


@lru_cache(None)
def weights(n):
    ix = np.random.default_rng(d.SEED).integers(0, n, (20000, n))
    return np.column_stack([(ix == i).mean(1) for i in range(n)])


def intervals(matrix):
    """Columns are paired seed differences. Single-class AUROC stages have missing values."""
    valid = np.isfinite(matrix)
    sizes = valid.sum(axis=0)
    result = np.full((2, matrix.shape[1]), np.nan)
    for n in set(sizes) - {0}:
        ix = np.flatnonzero(sizes == n)
        sub = matrix.T[ix]
        rows = sub[np.isfinite(sub)].reshape(-1, n)
        for i in range(0, len(rows), 160):
            a = weights(n) @ rows[i : i + 160].T
            result[:, ix[i : i + 160]] = np.percentile(a, [2.5, 97.5], axis=0, overwrite_input=True)
    return result


def paired(z, keys):
    pairs = list(comparisons())
    indices = [(MODELS.index(x), MODELS.index(y)) for x, y in pairs]
    left, right = np.array(indices).T
    main = ["absolute", "dynamic", "add", "tip", "contact_auc", "load", "jitter", "static"]
    with (OUT / "paired.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            "arm stage condition metric focal comparator n focal_value other_value direct_delta gain median improved tied worse lo hi".split()
        )
        for a, arm in enumerate(SOURCE):
            for stage in ["all", "contact", "warm"]:
                for k in main if stage == "all" else ["absolute", "dynamic", "contact_auc", "load"]:
                    v = z[a, :, PHASES.index(stage), :, :, keys.index(k)]
                    # Positive gain is smaller degradation (or less AUROC loss) than the comparator.
                    change = v[:, 1:] - v[:, :1]
                    did = (change[..., right] - change[..., left]) * (1 if k != "contact_auc" else -1)
                    direct = v[:, 1:, left] - v[:, 1:, right]
                    assert direct.shape == did.shape
                    flat = did.reshape(len(SEEDS), -1)
                    ci = intervals(flat)
                    avg = mean(v)
                    for idx, vec in enumerate(flat.T):
                        q, b = divmod(idx, len(pairs))
                        u = vec[np.isfinite(vec)]
                        if len(u):
                            w.writerow(
                                [
                                    arm,
                                    stage,
                                    COND[q + 1],
                                    k,
                                    *pairs[b],
                                    len(u),
                                    avg[q + 1, left[b]],
                                    avg[q + 1, right[b]],
                                    mean(direct[:, q, b]),
                                    u.mean(),
                                    np.median(u),
                                    (u > 0).sum(),
                                    (u == 0).sum(),
                                    (u < 0).sum(),
                                    *ci[:, idx],
                                ]
                            )
            print("PAIRS", arm, flush=True)
    data = []
    for a, arm in enumerate(SOURCE):
        for k in main:
            v = z[a, :, 0, :, :, keys.index(k)]
            delta = v[:, 1:] - v[:, :1]
            flat = delta.reshape(len(SEEDS), -1)
            ci = intervals(flat)
            for idx, vec in enumerate(flat.T):
                q, b = divmod(idx, len(MODELS))
                u = vec[np.isfinite(vec)]
                if len(u):
                    signed = u if k == "contact_auc" else -u
                    data.append(
                        dict(
                            arm=arm,
                            condition=COND[q + 1],
                            metric=k,
                            model=MODELS[b],
                            n=len(u),
                            delta=u.mean(),
                            median=np.median(u),
                            improved=(signed > 0).sum(),
                            tied=(signed == 0).sum(),
                            worse=(signed < 0).sum(),
                            lo=ci[0, idx],
                            hi=ci[1, idx],
                        )
                    )
    save("degradation", data)


def verify():
    assert json.loads((OUT / "manifest.json").read_text()) == d.plan()
    assert len(list((OUT / "readouts").glob("*.npz"))) == 5 * len(d.TAGS)
    with np.load(OUT / "seed.npz") as f:
        z = f["values"]
        keys = f["keys"].tolist()
    assert z.shape == (3, 30, 7, 13, 51, len(keys))
    for field in ("absolute", "dynamic", "add", "tip", "jitter", "static", "load", "contact_auc"):
        assert np.isfinite(z[:, :, 0, :, :, keys.index(field)]).all(), field
    with open(p.OUT / "summary.csv") as f:
        old = {
            (row["arm"], row["name"], row["stage"]): row for row in csv.DictReader(f) if row["test"] == "real"
        }
    for a, arm in enumerate(SOURCE):
        v = mean(z[a])
        for h, stage in enumerate(PHASES):
            for j, m in enumerate(MODELS):
                tag, width = m.rsplit("_", 1)
                ref = old[arm, d.TAGS[tag] + "_" + width, stage]
                for k in ("absolute", "dynamic", "absolute_angle", "dynamic_angle", "contact_auc", "load"):
                    np.testing.assert_allclose(
                        v[h, 0, j, keys.index(k)], float(ref[k] or "nan"), rtol=1e-6, atol=1e-6
                    )
    count = 0
    with np.load(OUT / "targets.npz") as f:
        y = f["y"]
    for i, row in enumerate(p.ROWS):
        with np.load(OUT / "shift" / f"{i}.npz") as f:
            assert f["pred"].shape == (12, len(MODELS), row["steps"], 14)
            assert not f["invalid"].any() and np.isfinite(f["pixels"]).all()
            assert not f["anchor"][-2:].any()
        count += row["steps"]
    # Independently evaluate the affine formula on explicit physical points.
    i = d.ORDER[0]
    idx = np.array([0, 15, 89, 254])
    t = y[p.span(i)][idx]
    q = COND.index("noise2")
    b = MODELS.index("E_diff_full")
    x = np.load(OUT / "shift" / f"{i}.npz")["pred"][q - 1, b, idx].astype(float)
    points = p.temporal.r.loop.gx.base.surface() * 1000 - ARM

    def xyz(u):
        return u[:, None, :3] + points @ (matrices(u) @ R0).swapaxes(-1, -2)

    direct = norm(xyz(x) - xyz(t)).mean(1)
    # Compare the episode mean directly on every frame as well.
    full = np.load(OUT / "shift" / f"{i}.npz")["pred"][q - 1, b].astype(float)
    gt = y[p.span(i)]
    distances = norm(xyz(full) - xyz(gt)).mean(1)
    np.testing.assert_allclose(direct, distances[idx])
    np.testing.assert_allclose(
        distances.mean(),
        np.load(OUT / "metrics" / f"{i}.npz")["scores"][0, q, b, keys.index("add")],
        atol=1e-6,
        rtol=0,
    )
    with open(OUT / "paired.csv") as f:
        row = next(
            r
            for r in csv.DictReader(f)
            if r["arm"] == "L"
            and r["metric"] == "absolute"
            and r["stage"] == "all"
            and r["condition"] == "noise2"
            and r["focal"] == "E_obs_full"
            and r["comparator"] == "A_obs_full"
        )
    v = z[0, :, 0, :, :, keys.index("absolute")]
    change = v[:, q] - v[:, 0]
    delta = change[:, MODELS.index("A_obs_full")] - change[:, MODELS.index("E_obs_full")]
    np.testing.assert_allclose(delta.mean(), float(row["gain"]))
    draws = np.random.default_rng(d.SEED).choice(delta, (20000, len(delta)))
    np.testing.assert_allclose(
        np.percentile(draws.mean(1), [2.5, 97.5]), [float(row["lo"]), float(row["hi"])]
    )
    print("VERIFIED", count, len(MODELS), len(COND), len(keys), float(delta.mean()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["metrics", "report", "verify"])
    command = parser.parse_args().stage
    if command == "metrics":
        geometry()
    elif command == "report":
        paired(*group())
        verify()
    else:
        verify()
