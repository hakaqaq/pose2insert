"""OOF summaries and paired evaluation of frozen representations, no policy actions."""

import argparse
import csv
import json
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation
import tactile_probe as p
from tactile_probe import ENC, ROWS, START, OUT, SCALE, TASK
from joint_memory_controlled_results import by, reduce, u

AXES = ("gx", "gy", "gz", "rx", "ry", "rz")


def norm(x):
    return np.linalg.norm(x, axis=-1)


MAIN = "absolute dynamic change contact load next1 next5 next10".split()
SELECT = MAIN + [
    "contact_ba",
    "contact_auc",
    "absolute_grip",
    "absolute_angle",
    "absolute_origin",
    "dynamic_grip",
    "dynamic_angle",
    "change_grip",
    "change_angle",
    "load_active",
    "next5_grip",
    "next5_angle",
    "next10_grip",
    "next10_angle",
]
ID = ["arm", "stage", "name", "test"]


def save(name, rows):
    u.table(name, rows, OUT)


def read(name):
    with (OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def baseline(y):
    # OOF dynamic estimates at t-1 and t, no future command or hand label.
    with np.load(p.file("current_D_diff")) as f:
        past = f["full_real"][:, 6:12].astype(float)
    step = np.diff(past, axis=0, prepend=past[:1])
    r = Rotation.from_rotvec(past[:, 3:], degrees=True)
    step[1:, 3:] = (r[1:] * r[:-1].inv()).as_rotvec(degrees=True)
    step[START[:-1]] = 0
    zero = np.zeros_like(y)
    extrap = zero.copy()
    for h in p.HORIZONS:
        extrap[:, TASK[f"next{h}"]] = step * h
    return zero, extrap


def geometry(y, pred):
    data = {}
    for key, col in TASK.items():
        err = pred[:, col] - y[:, col]
        if key == "contact":
            data[key] = err[:, 0] ** 2
            correct = (pred[:, 36] >= 0.5) == y[:, 36]
            for k in (0, 1):
                data["recall" + str(k)] = np.where(y[:, 36] == k, correct, np.nan)
        elif key == "load":
            data[key] = np.abs(err[:, 0])
            data["load_active"] = np.where(y[:, 36] > 0, data[key], np.nan)
        else:
            data[key] = norm(err * SCALE)
            data[key + "_grip"] = norm(err[:, :3])
            data[key + "_angle"] = norm(err[:, 3:])
            if key in ("absolute", "dynamic"):
                for axis, v in zip(AXES, err.T):
                    data[key + "_" + axis] = abs(v)
                r, s = [Rotation.from_rotvec(a[:, col][:, 3:], degrees=True) for a in (pred, y)]
                if key == "absolute":
                    base = Rotation.from_quat(np.roll(p.d.SPEC["prior"][3:], -1))
                    arm = base.apply([0, 0, 39500])
                else:
                    arm = FIRST_ARM
                data[key + "_origin"] = norm(err[:, :3] - r.apply(arm) + s.apply(arm))
                data[key + "_angle"] = (r * s.inv()).magnitude() * 180 / np.pi
    return data


def auc(y, pred, mask):
    """Within-episode concordance with half credit on ties. No label across an episode boundary."""
    ok = mask & np.isfinite(y)
    ix = np.flatnonzero(ok)
    if not len(ix):
        return np.full(len(ROWS), np.nan)
    g = EP[ix]
    z = pred[ix]
    order = np.lexsort((z, g))
    a = y[ix][order]
    group = g[order]
    start = np.r_[0, np.flatnonzero((np.diff(group) != 0) | (np.diff(z[order]) != 0)) + 1]
    ranks = np.repeat(0.5 * (start + np.r_[start[1:], len(a)] + 1), np.diff(np.r_[start, len(a)]))
    n = np.bincount(group, minlength=len(ROWS))
    ranks -= np.repeat(np.cumsum(n) - n, n)
    pos = np.bincount(group, weights=a, minlength=len(ROWS))
    wins = np.bincount(group, weights=a * ranks, minlength=len(ROWS)) - pos * (pos + 1) * 0.5
    return divide(wins, pos * (n - pos))


def divide(num, den):
    return np.divide(num, den, out=np.full(len(den), np.nan), where=den > 0)


def episode_means(data, mask):
    ix = np.flatnonzero(mask)
    values = {}
    counts = {}
    for k, x in data.items():
        a = x[ix]
        valid = np.isfinite(a)
        ids = EP[ix[valid]]
        count = np.bincount(ids, minlength=len(ROWS))
        values[k] = divide(np.bincount(ids, weights=a[valid], minlength=len(ROWS)), count)
        if k in MAIN:
            counts[k + "_n"] = count
    return values | counts


def summarize(name, test, truth, pred, base, records, slips):
    data = geometry(truth, pred)
    if test != "real":
        for k, col in TASK.items():
            data[k + "_shift"] = norm(
                (pred[:, col] - base[:, col]) * (1 if k in ("contact", "load") else SCALE)
            )
    for stage, mask in MASKS.items():
        scores = episode_means(data, mask)
        scores["contact_ba"] = 0.5 * (scores["recall0"] + scores["recall1"])
        scores["contact_auc"] = auc(truth[:, 36], pred[:, 36], mask)
        n = np.bincount(EP[mask], minlength=len(ROWS))
        for i, item in enumerate(ROWS):
            if not n[i] or item["reason"] != "success":
                continue
            records.append(
                dict(
                    name=name,
                    test=test,
                    stage=stage,
                    frames=n[i],
                    i=i,
                    fold=FOLD[i],
                    arm=item["arm"],
                    seed=item["seed"],
                    offset=item["group"],
                    **{k: v[i] for k, v in scores.items() if np.isfinite(v[i])},
                )
            )
    for i, item in enumerate(ROWS):
        if item["reason"] != "grasp_slip" or test != "real":
            continue
        for left in (30, 15, 5, 1):
            j = START[i + 1] - left
            for k in ("dynamic", "next1", "next5", "next10"):
                col = TASK[k]
                if not np.isfinite(truth[j, col]).all():
                    continue
                slips.append(
                    dict(
                        name=name,
                        i=i,
                        seed=item["seed"],
                        arm=item["arm"],
                        left=left,
                        t=j - START[i],
                        task=k,
                        error=data[k][j],
                        **{"true_" + a: v for a, v in zip(AXES, truth[j, col])},
                        **{"pred_" + a: v for a, v in zip(AXES, pred[j, col])},
                    )
                )


def model(key, layer, view="diff", version="full"):
    return "_".join((key, layer, view, version))


def contrasts():
    for e in ENC:
        for view in ("obs", "diff"):
            for x, y in [
                ("D", "D1"),
                ("E", "E1"),
                ("F", "F1"),
                ("E", "D"),
                ("F", "D"),
                ("C", "B"),
                ("D", "C"),
            ]:
                yield model(e, x, view), model(e, y, view)
            for k in "DEF":
                yield model(e, k, view), model(e, "D", view, "p128")
            for k in ("I18E", "I18GE"):
                yield model(e, k, view), model("base", k[:-1], "obs")
            for k in p.LAYERS:
                if e != "current":
                    yield model("current", k, view), model(e, k, view)
                elif k in "BCD":
                    yield model(e, k, view, "p128"), model(e, k, view)
            yield model(e, "E", view), model("base", "G", "obs")
        for k in p.LAYERS + p.ZEXTRA:
            yield model(e, k), model(e, k, "obs")
    for view in ("obs", "diff"):
        yield model("current", "F", view), model("current", "E", view)
        for width in ("full", "p128"):
            yield model("current", "B", view, width), model("base", "A", view, width)
            yield model("current", "D", view, width), model("base", "A", view, width)
            yield model("current", "D", view, width), model("current", "D1", view, width)
        for k in ("B", "C", "D", "D1"):
            for e in ENC[1:]:
                yield model("current", k, view, "p128"), model(e, k, view, "p128")
    for x in ("G", "H", "I18"):
        yield model("current", "E", "obs"), model("base", x, "obs")
    yield model("base", "A"), model("base", "A", "obs")
    for k in ("D", "E", "D1", "I18E"):
        for b in ("zero", "velocity"):
            yield model("current", k), b
            yield model("current", k, "obs"), b


@lru_cache(None)
def weights(n):
    idx = np.random.default_rng(20261218).integers(n, size=(20000, n))
    return np.column_stack([(idx == i).mean(1) for i in range(n)])


def compare(rows):
    # Paired intervals use seed means over the same available offsets.
    result = []
    groups = by(rows, ["arm", "stage"])
    for (arm, phase), g in groups.items():
        if phase in ("short", "support"):
            continue
        rr = by(g, ["name", "test"])
        pairs = [(x, "real", y) for x, y in dict.fromkeys(contrasts())]
        pairs.extend((k, t, k) for k, t in rr if t != "real")
        for name, test, ref in pairs:
            if (name, test) not in rr or (ref, "real") not in rr:
                continue
            a, b = ({v["seed"]: v for v in rr[key]} for key in [(name, test), (ref, "real")])
            seeds = sorted(set(a) & set(b))
            delta = np.array(
                [
                    [
                        a[s][k] - b[s][k] if a[s].get(k) is not None and b[s].get(k) is not None else np.nan
                        for k in SELECT
                    ]
                    for s in seeds
                ]
            )
            valid = np.isfinite(delta)
            for ids, indices in by(
                [dict(col=i, ids=tuple(np.flatnonzero(col))) for i, col in enumerate(valid.T)], ["ids"]
            ).items():
                if not len(ids[0]):
                    continue
                targets = [v["col"] for v in indices]
                x = delta[np.ix_(ids[0], targets)]
                lo, hi = np.percentile(weights(len(x)) @ x, [2.5, 97.5], axis=0)
                for j, t in enumerate(targets):
                    v = x[:, j]
                    result.append(
                        dict(
                            name=name,
                            test=test,
                            ref=ref,
                            arm=arm,
                            stage=phase,
                            metric=SELECT[t],
                            n=len(x),
                            mean=v.mean(),
                            median=np.median(v),
                            negative=(v < 0).sum(),
                            ties=(v == 0).sum(),
                            positive=(v > 0).sum(),
                            lo=lo[j],
                            hi=hi[j],
                        )
                    )
    save("paired", result)


def report():
    global FIRST_ARM, EP, FOLD, MASKS
    assert json.loads((OUT / "manifest.json").read_text()) == p.design()
    with np.load(OUT / "targets.npz") as a:
        y, phase = a["truth"], a["phase"]
    rot = Rotation.from_rotvec(y[START[:-1], 3:6], degrees=True) * Rotation.from_quat(
        np.roll(p.d.SPEC["prior"][3:], -1)
    )
    FIRST_ARM = np.repeat(rot.apply([0, 0, 39500]), np.diff(START), axis=0)
    EP = np.repeat(np.arange(len(ROWS)), np.diff(START))
    FOLD = [next(j for j, f in enumerate(p.FOLDS) if item["seed"] in f["test"]) for item in ROWS]
    age = np.arange(len(EP)) - START[EP]
    MASKS = dict(
        all=phase >= 0,
        first=phase == 0,
        before=phase == 1,
        contact=phase == 2,
        inserted=phase == 3,
        until=phase != 3,
        # Diagnostic slices only. The support grid omits t=0 and most short prefixes.
        warm=age >= 29,
        short=age < 29,
        support=np.isin(age, p.T),
    )
    seed_rows = []
    slips = []
    count = 0
    paths = sorted((OUT / "validation").glob("*.csv"))
    assert len(paths) == len(p.BASE) + 2 + len(ENC) * 2 * (len(p.LAYERS) + len(p.ZEXTRA))
    with (OUT / "episodes.csv").open("w") as dest:
        writer = None

        def emit(tag, variants):
            nonlocal writer, count
            records = []
            for test, x in variants.items():
                summarize(tag, test, y, x.astype(float), variants["real"], records, slips)
            if writer is None:
                writer = csv.DictWriter(
                    dest,
                    list(dict.fromkeys([*(k for v in records for k in v), *[k + "_shift" for k in MAIN]])),
                )
                writer.writeheader()
            writer.writerows(records)
            metrics = list(
                dict.fromkeys(
                    [
                        *SELECT,
                        *[k + "_shift" for k in MAIN],
                        *[k for k in records[0] if k.startswith(("absolute_", "dynamic_"))],
                    ]
                )
            )
            seed_rows.extend(reduce(records, ID + ["seed"], metrics))
            count += 1

        for path in paths:
            with np.load(p.file(path.stem)) as z:
                for width in ("full", "p128"):
                    values = {k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(width + "_")}
                    if values:
                        emit(path.stem + "_" + width, values)
            print("METRICS", path.stem, flush=True)
        for name, pred in zip(("zero", "velocity"), baseline(y)):
            emit(name, dict(real=pred))
    cols = [k for k in seed_rows[0] if k not in [*ID, "seed", "n"]]
    save("slips", slips)
    save("seeds", seed_rows)
    save("summary", reduce(seed_rows, ID, cols))
    shifts = []
    for path in sorted((OUT / "shifts").glob("*.csv")):
        with path.open() as src:
            for r in csv.DictReader(src):
                meta = ROWS[int(r["i"])]
                if meta["reason"] == "success":
                    shifts.append(
                        dict(
                            arm=meta["arm"],
                            seed=meta["seed"],
                            test=r["test"],
                            name=r["name"],
                            delta=float(r["delta"]),
                            relative=float(r["relative"]),
                        )
                    )
    keys = ["name", "test", "arm"]
    cols = ["delta", "relative"]
    per_seed = reduce(shifts, keys + ["seed"], cols)
    save("sensitivity_seed", per_seed)
    save("sensitivity", reduce(per_seed, keys, cols))
    compare(seed_rows)
    print("SUMMARIZED", count, len(seed_rows), len(slips), flush=True)


def verify():
    """Read-only coverage, causal masks, validation choice and raw-to-summary checks."""
    assert json.loads((OUT / "manifest.json").read_text()) == p.design()
    assert all(sum(v["arm"] == a for v in ROWS) == 87 for a in "ABL")
    with np.load(OUT / "targets.npz") as f:
        y = f["truth"]
        stage = f["phase"]
    for i, item in enumerate(ROWS):
        z = y[p.span(i)]
        assert np.isfinite(z[:, :12]).all()
        assert np.isnan(z[0, 12:18]).all() and np.isnan(z[0, 36:]).all()
        for h in p.HORIZONS:
            assert np.isfinite(z[:-h, TASK[f"next{h}"]]).all()
            assert np.isnan(z[-h:, TASK[f"next{h}"]]).all()
        assert np.all(np.diff(stage[p.span(i)]) >= 0)
        np.testing.assert_allclose(z[:-1, 18:24], z[1:, 12:18], atol=1e-9)
    features = set()
    predictions = set()
    for path in sorted((OUT / "validation").glob("*.csv")):
        with path.open() as src:
            v = list(csv.DictReader(src))
        expected = {"full", "p128"} if int(v[0]["width"]) > 128 else {"full"}
        assert len(v) == len(expected) * 5 * len(TASK)
        assert {(r["version"], int(r["fold"]), r["task"]) for r in v} == {
            (k, f, t) for k in expected for f in range(5) for t in TASK
        }
        for r in v:
            best = min((float(r[str(float(x))]), -float(x)) for x in p.GRID)
            assert best == (float(r["score"]), -float(r["selected"]))
        with np.load(p.file(path.stem)) as f:
            for name in f.files:
                a = f[name]
                assert a.shape == y.shape and np.isfinite(a).all()
                assert not a[START[:-1], 6:12].any()
                width, test = name.split("_")
                tag = path.stem + "_" + width
                assert width in expected
                features.add(tag)
                predictions.add((tag, test))
    assert len(features) == 136 and len(list((OUT / "validation").glob("*.csv"))) == 86
    sums = read("summary")
    assert {(r["name"], r["test"]) for r in sums} == predictions | {("zero", "real"), ("velocity", "real")}
    assert all(int(r["n"]) == 30 for r in sums if r["stage"] == "all")
    assert {int(r["seed"]) for r in read("slips")} == set(p.d.replay.SLIPS)
    # Reconstruct the primary D metric without episode_means or the generic reducers.
    with np.load(p.file("current_D_diff")) as f:
        err = norm((f["full_real"][:, 6:12] - y[:, 6:12]) * SCALE)
    values = {r["seed"]: [] for r in ROWS}
    for i in p.d.LIDS:
        values[ROWS[i]["seed"]].append(err[p.span(i)].mean())
    check = np.mean([np.mean(v) for v in values.values()])
    (result,) = [
        r
        for r in sums
        if r["name"] == model("current", "D")
        and r["stage"] == "all"
        and r["test"] == "real"
        and r["arm"] == "L"
    ]
    np.testing.assert_allclose(check, float(result["dynamic"]), atol=1e-9, rtol=0)
    print("VERIFIED", len(ROWS), len(y), len(features), len(predictions), len(sums), check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["report", "verify"])
    if parser.parse_args().stage == "report":
        report()
    verify()
