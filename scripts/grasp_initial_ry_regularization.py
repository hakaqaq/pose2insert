"""Offline regularization and conditional attribution for the Ry coordinate only."""

import argparse
import csv
import json
from itertools import combinations

import numpy as np
import torch
import grasp_initial_nonlinear as old

base, cont, xr, P, ENC = old.base, old.prev, old.xr, old.P, old.ENC
OUT = old.OUT.parent / "grasp-initial-ry-regularization-v1"
LAM = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
NAMES = {
    "L": ["L6", "L5", "D", "L3", "B", "L1", "L0", "Lm"],
    "Q": ["Q6", "Q5", "E", "Q3", "C", "Q1", "Q0", "Qm"],
}
KEYS = ["A", *NAMES["L"], *NAMES["Q"]]
PAIRS = [
    ("B", "A"),
    ("C", "A"),
    ("D", "A"),
    ("E", "A"),
    ("D", "B"),
    ("E", "C"),
    ("C", "B"),
    ("E", "D"),
    ("Qm", "B"),
    ("E", "Lm"),
]
KEEP = [0, 1, 2, 3, 5]
AXES = ["Y", "Z", "Rx", "Ry", "Rz"]
BITS = (np.arange(32)[:, None] >> np.arange(5)) & 1
# Eight archived candidates precede the other 28 points at this frame's actual grip X.
SHARED = {0: 1, 8: 3, 23: 5, 31: 7}
V = old.VAL
TRUTH = np.vstack([old.OLD[c][V] for c in "OG"])
CATEGORIES = {
    (o, c): np.tile(old.OLD["category"][V] == c, 2) & (np.repeat(["O", "G"], 512) == o)
    for o in "OG"
    for c in base.h.CATEGORIES
}


def save(name, rows):
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def read(name):
    return base.nl.read(OUT / (name + ".csv"))


def lock():
    return json.loads((OUT / "locked.json").read_text())


def combine(linear, ry):
    u = np.repeat(linear[:, None], ry.shape[1], axis=1)
    u[:, :, 4] = ry
    assert (u[:, :, KEEP] == linear[:, None, KEEP]).all()
    return u


def plan():
    cfg = dict(
        source=str(old.OUT),
        encoders=ENC,
        prior=P.tolist(),
        weight=240,
        train="continuous B 3888 ordered samples, 48 contexts, only target[:,4] fitted",
        fixed="per encoder A from nonlinear-6d (continuous B linear .01) except Ry",
        zero="A",
        keys=NAMES,
        lambdas=LAM,
        matches="Qm to B, Lm to E by archived weighted training spectrum",
        selection="O/G x four categories equal, min Ry coordinate MAE and separately min full ADD; larger lambda on ties; exclude matched",
        primary="current five 144, Ry coordinate error, ADD, tip, gain vs bias; L 87 and history 31 separate",
        comparisons=PAIRS,
        grid="8x355, paired and unpaired error, both centers, 4 amplitudes",
        attribution="archived eight subsets + exact 32 at grip X, signed and absolute Ry error Shapley, binary interactions",
        motion="current A-E, Lm, Qm, validation picks; L 87 / 22185 held and locked OOF D",
        bootstrap=[cont.SEED, 20000],
        order="fit and lock, grid, physical and counterfactual diagnostics, motion, aggregate",
    )
    OUT.mkdir()
    for d in ["frames", "motion", "grid"]:
        (OUT / d).mkdir()
    (OUT / "manifest.json").write_text(json.dumps(cfg, indent=2))


def select_metrics(e, m, pred, detail):
    err = pred[:, 4] - base.labels(P, TRUTH)["G"][:, 4]
    add = base.metrics(base.reconstruct(P, pred, "G"), TRUTH)["add"]

    def scores(i):
        return dict(
            ry=np.mean(abs(err[i])),
            rmse=np.sqrt(np.mean(err[i] ** 2)),
            add=np.mean(add[i]),
            signed=np.mean(err[i]),
        )

    groups = []
    for (o, c), mask in CATEGORIES.items():
        metrics = scores(mask)
        groups.append(metrics)
        detail.append(dict(encoder=e, method=m, center=o, category=c, n=int(mask.sum()), **metrics))
    return {k: float(np.mean([v[k] for v in groups])) for k in groups[0]}


def solve(e, rows, detail, spectral):
    from scipy.optimize import brentq

    info = json.loads((old.OUT / "locked.json").read_text())[e]
    with np.load(old.OUT / (e + ".npz")) as src:
        scale = float(src["scale"])
        diag = info["Q_divisor"]
        spectra = {"L": src["L_spectrum"], "Q": src["Q_spectrum"] / diag}
        origin = src["A"]
        cached = {"B": origin[:, 4], "C": src["B"][:, 4], "Qm": src["Qdf"][:, 4]}
        for kernel in "LQ":
            cached[NAMES[kernel][LAM.index(info[kernel])]] = src[kernel + "sel"][:, 4]
    with np.load(cont.OUT / "locked.npz") as a:
        np.testing.assert_array_equal(origin, a[e + "_B_fixed"])
    x = base.tensor(np.load(old.OUT / (e + ".npy")))
    y = base.tensor(np.load(old.OUT / "target.npy"))
    assert x.shape == (3888, 50688) and y.shape == (3888, 6)
    np.testing.assert_allclose(x.square().sum(1).mean().sqrt().item(), scale, rtol=1e-12)
    sw = np.sqrt(240 / len(y))
    z = x.div_(scale)
    g = z @ z.T
    v = base.tensor(old.validation(e))
    gv = (v / scale) @ z.T
    lin = (v @ base.tensor(origin)).cpu().numpy()
    with np.load(old.OUT / "grid" / (e + "_val.npz")) as val:
        prior = val["y"]
        np.testing.assert_allclose(lin, prior[:, 0], rtol=0, atol=1e-8)
    weights = {"scale": scale}
    result = {"historical": {"L": info["L"], "Q": info["Q"]}}
    valry = [np.zeros(len(v))]
    for k in "LQ":
        s = spectra[k]
        target = old.df(spectra["Q"], 1e-4) if k == "L" else old.df(spectra["L"], 0.01)
        assert old.df(s, 1e-12) > target > old.df(s, 1e6)
        match = brentq(lambda t: old.df(s, t) - target, 1e-12, 1e6, xtol=1e-16)
        if k == "Q":
            np.testing.assert_allclose(match, info["df_lambda"], rtol=1e-10)
            match = info["df_lambda"]
        np.testing.assert_allclose(old.df(s, match), target, rtol=1e-9)
        lams = LAM + [match]
        div = 1.0 if k == "L" else diag
        gram = (g if k == "L" else g + g.square()) * (sw**2 / div)
        eig, U = torch.linalg.eigh(gram)
        np.testing.assert_allclose(eig.cpu().numpy(), s, atol=1e-10, rtol=1e-9)
        projection = U.T @ (sw * y[:, [0, 2, 4]])
        energy = projection.square().cpu().numpy()
        energy /= energy.sum(0)
        shrink = s[:, None] / (s[:, None] + np.array(lams))
        # Only Ry contributes to fitted values. Other columns above are label projections only.
        spectral_pred = U @ (projection[:, 2:3] * base.tensor(shrink)) / sw
        np.savez(
            OUT / f"spectrum_{e}_{k}.npz",
            eig=s,
            projection=projection.cpu().numpy(),
            energy=energy,
            shrink=shrink,
            lambdas=lams,
            methods=NAMES[k],
            axes=["gx", "gz", "ry"],
        )
        for cutoff in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1]:
            spectral.append(
                dict(
                    encoder=e,
                    kernel=k,
                    below=cutoff,
                    n=int(sum(s < cutoff)),
                    **dict(zip(["gx", "gz", "ry"], energy[s < cutoff].sum(0))),
                )
            )
        series = []
        for j, (m, lam) in enumerate(zip(NAMES[k], lams)):
            if m in cached:
                w = base.tensor(cached[m])
            else:
                reg = gram.clone()
                reg.diagonal().add_(lam)
                alpha = torch.linalg.solve(reg, sw * y[:, 4]) * sw / div
                w = (z.T @ alpha) / scale if k == "L" else alpha
            tr = (z @ w) * scale if k == "L" else (g + g.square()) @ w
            err = (tr - y[:, 4]).cpu().numpy()
            np.testing.assert_allclose(tr.cpu().numpy(), spectral_pred[:, j].cpu().numpy(), atol=1e-7, rtol=0)
            pr = ((v @ w) if k == "L" else (gv + gv.square()) @ w).cpu().numpy()
            if m in cached:
                tag = {"B": 0, "C": 2, "Qm": 6}.get(m, 1 if k == "L" else 3)
                np.testing.assert_allclose(pr, prior[:, tag, 4], atol=1e-8, rtol=0)
            valry.append(pr)
            weights[m] = w.cpu().numpy()
            vals = select_metrics(e, m, combine(lin, pr[:, None])[:, 0], detail)
            row = dict(
                encoder=e,
                kernel=k,
                method=m,
                lam=lam,
                df=old.df(s, lam),
                cached=int(m in cached),
                train_mae=abs(err).mean(),
                train_rmse=np.sqrt(np.mean(err**2)),
                **vals,
            )
            series.append(row)
            rows.append(row)
        result[k] = {
            metric: min(series[:-1], key=lambda r: (r[metric], -r["lam"]))["method"]
            for metric in ("ry", "add")
        }
        result[k]["match"] = match
    rows.append(
        dict(
            encoder=e,
            kernel="zero",
            method="A",
            df=0.0,
            **select_metrics(e, "A", combine(lin, np.zeros((len(v), 1)))[:, 0], detail),
        )
    )
    weights["valry"] = np.stack(valry, 1)
    np.savez(OUT / (e + ".npz"), **weights)
    print(e, result, flush=True)
    return result


@torch.no_grad()
def fit():
    plan()
    assert len(set(cont.EP)) == 48 and len(set(old.EP)) == 8 and not set(cont.EP) & set(old.EP)
    with np.load(cont.OUT / "design.npz") as a:
        np.testing.assert_array_equal(a["episodes"], cont.EP)
        np.testing.assert_allclose(
            base.labels(P, a["states"][1])["G"], np.load(old.OUT / "target.npy"), atol=1e-9
        )
    rows, detail, spectral = [], [], []
    picks = {e: solve(e, rows, detail, spectral) for e in ENC}
    save("scores", rows)
    save("validation", detail)
    save("energy", spectral)
    (OUT / "locked.json").write_text(json.dumps(picks, indent=2))
    print("LOCKED")


class Ry:
    def __init__(self, e):
        self.e = e
        self.info = lock()[e]
        with np.load(old.OUT / (e + ".npz")) as f:
            self.fixed = base.tensor(f["A"])
        with np.load(OUT / (e + ".npz")) as f:
            self.scale = float(f["scale"])
            self.z = base.tensor(np.load(old.OUT / (e + ".npy"))).div_(self.scale)
            self.linear, self.kernel = (base.tensor(np.column_stack([f[m] for m in NAMES[k]])) for k in "LQ")

    def predict(self, x):
        t = base.tensor(x)
        g = (t / self.scale) @ self.z.T
        r = torch.cat([t @ self.linear, (g + g.square()) @ self.kernel], 1).cpu().numpy()
        lin = (t @ self.fixed).cpu().numpy()
        np.testing.assert_allclose(r[:, 4], lin[:, 4], atol=1e-10, rtol=0)
        y = combine(lin, np.column_stack([np.zeros(len(x)), r]))
        y[:, KEYS.index("B")] = lin
        return y

    def reuse(self, u, previous, names):
        # Check against archived predictions before reusing available Ry outputs in overlapping subsets.
        for m, key in [
            ("B", "A"),
            ("C", "B"),
            ("Qm", "Qdf"),
            (NAMES["L"][LAM.index(self.info["historical"]["L"])], "Lsel"),
            (NAMES["Q"][LAM.index(self.info["historical"]["Q"])], "Qsel"),
        ]:
            j = KEYS.index(m)
            ref = previous[:, names.index(key), 4]
            np.testing.assert_allclose(u[:, j, 4], ref, atol=1e-8, rtol=0)
            u[:, j, 4] = ref
        np.testing.assert_allclose(u[:, 0, KEEP], previous[:, names.index("A")][:, KEEP], atol=1e-8, rtol=0)


def subsets(group, seed, gt):
    with np.load(xr.OUT / "samples" / f"{group}_{seed}.npz") as a:
        initial = a["poses"]
        assert not json.loads(str(a["invalid"]))
    np.testing.assert_allclose(gt[:3], initial[7, :3], atol=1e-10, rtol=0)
    np.testing.assert_allclose(base.rot(gt), base.rot(initial[7]), atol=1e-10, rtol=0)
    y = base.labels(P, gt[None])["G"][0]
    poses = base.reconstruct(P, y * np.column_stack([np.ones(32), BITS]), "G")
    order = []
    extra = []
    for j, p in enumerate(poses):
        if j in SHARED:
            idx = SHARED[j]
            np.testing.assert_allclose(p, initial[idx], rtol=0, atol=1e-10)
            order.append(idx)
        else:
            order.append(len(extra) + 8)
            extra.append(p)
    return np.vstack([initial, extra]), np.array(order)


@torch.no_grad()
def frames(shard, *, root=OUT, keys=KEYS, head_cls=Ry):
    assert shard in range(4)
    probes, renderer = base.s.frozen()
    heads = [head_cls(e) for e in ENC]
    for i, (arm, g, seed, name, a) in enumerate(cont.iter_frames(shard)):
        dst = root / "frames" / name
        if dst.exists():
            continue
        assert a["available"][0].all()
        d = xr.LOCAL.prev.inputs(a)
        real = d["images"]
        f = cont.Features(probes, renderer, d)
        gt = a["label_pose"][0]
        obs = f.obs(real)
        # Real inputs are always evaluated separately from offline GT interventions.
        y = np.stack([h.predict(obs[j : j + 1])[0] for j, h in enumerate(heads)])
        aux = {}
        if arm == "five":
            poses, order = subsets(g, seed, gt)
            x = np.stack([f.render(p, k) for k, p in enumerate(poses)])
            assert not f.bad and np.isfinite(x).all(), (name, f.bad)
            cf = np.stack([h.predict(x[:, j].copy()) for j, h in enumerate(heads)])
        with np.load(old.OUT / "frames" / name) as z:
            labels = z["labels"]
            saved = z["pred"]
            for j, h in enumerate(heads):
                ix = labels[:, 0] == h.e
                names = labels[ix, 1].tolist()
                ref = base.labels(P, saved[:, ix].reshape(-1, 7))["G"].reshape(len(saved), -1, 6)
                h.reuse(y[j : j + 1], ref[:1], names)
                if arm == "five":
                    h.reuse(cf[j, :8], ref[1:], names)
        if arm == "five":
            aux = dict(
                subset=cf[..., 4].transpose(1, 0, 2)[order],
                eight=cf[:, :8, :, 4],
                targets=base.labels(P, poses)["G"],
                order=order,
            )
        p = base.reconstruct(P, y, "G")
        flat = p.reshape(-1, 7)
        recovered = base.labels(P, flat)["G"].reshape(y.shape)
        np.testing.assert_allclose(recovered, y, atol=1e-8, rtol=0)
        np.testing.assert_array_equal(y[:, :, KEEP], np.repeat(y[:, :1, KEEP], len(keys), axis=1))
        np.testing.assert_allclose(p[0, keys.index("B")], saved[0, 0], rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            p[0, keys.index("C")], saved[0, names_current(labels, "D")], rtol=0, atol=1e-10
        )
        tags = [dict(arm=arm, group=g, seed=int(seed), encoder=e, method=m) for e in ENC for m in keys]
        rows = list(cont.pose_rows(tags, gt, flat, d, renderer, base.rot(a["tcp_in_fixture"][0])))
        t = base.labels(P, gt[None])["G"][0]
        for r, u in zip(rows, y.reshape(-1, 6)):
            diff = u[4] - t[4]
            r.update(
                pred_ry=u[4],
                true_ry=t[4],
                err=diff,
                mae=abs(diff),
                square=diff**2,
                lever_cross=2 * r["gx_error"] * r["lever"],
                cancel=abs(r["gx_error"]) + abs(r["lever"]) - r["ox_mae"],
            )
        np.savez(
            dst,
            pred=p,
            y=y,
            target=t,
            keys=keys,
            rows=json.dumps(rows),
            issues=[r["issue"] for r in rows],
            **aux,
        )
        if i % 5 == 0:
            print(shard, i, name, flush=True)


def names_current(labels, key):
    return list(map(tuple, labels)).index(("current", key))


def grid():
    for j, e in enumerate(ENC):
        head = Ry(e)
        with np.load(OUT / (e + ".npz")) as a:
            np.testing.assert_allclose(
                head.predict(old.validation(e))[:, :, 4], a["valry"], rtol=0, atol=1e-8
            )
        for ep in np.unique(old.EP):
            with np.load(cont.OUT / "grid" / f"{ep}.npz") as src:
                assert not json.loads(str(src["bad"]))
                y = head.predict(src["features"][:, j].copy())
            with np.load(old.OUT / "grid" / f"{e}_{ep}.npz") as ref:
                head.reuse(y, ref["y"], ref["keys"].tolist())
            assert np.isfinite(y).all() and not y[0].any()
            np.save(OUT / "grid" / f"{e}_{ep}.npy", y)
        del head
        print("grid", e, flush=True)


def major(e):
    cfg = lock()[e]
    return list(
        dict.fromkeys(
            ["A", "B", "C", "D", "E", "Qm", "Lm"] + [cfg[k][m] for k in "LQ" for m in ("ry", "add")]
        )
    )


@torch.no_grad()
def motion(*, root=OUT, keys=KEYS, methods=None, save=save, extra=()):
    import grasp_dynamic_attribution as dyn

    torch.backends.cuda.matmul.allow_tf32 = False
    methods = major("current") if methods is None else methods
    ix = [keys.index(m) for m in methods]
    rows = []
    with base.old.loop.gx.once.frozen_source() as (_, models, _, _):
        for j, i in enumerate(dyn.LIDS):
            k = dyn.ROWS[i]
            src, name = base.old.replay.paths(k)
            dst = root / "motion" / name
            if dst.exists():
                with np.load(dst) as z:
                    rows.extend(json.loads(str(z["rows"])))
                continue
            with np.load(root / "frames" / name) as z:
                assert not any(z["issues"][ix])
                initial = z["pred"][0, ix]
            v, _, _, d = dyn.archived(i)
            gt = v["gt"]
            assert len(gt) == 255 and not d[0].any()
            r = base.rot(gt)
            xyz = gt[:, :3] * 1e6
            rot, pos = [], []
            for p in initial:
                rr, dp = base.old.compose(np.stack([np.zeros_like(d), d]), base.rot(p))
                rot.extend(rr)
                pos.extend(dp + p[:3] * 1e6)
            rot, pos = np.stack(rot), np.stack(pos)
            est = base.pack(rot, pos * 1e-6)
            terms = dyn.point_terms(
                np.concatenate([rot, pos[..., None]], -1),
                np.concatenate([r, xyz[..., None]], -1),
                base.cad_products(),
            )
            curves = {k: terms[k] for k in ("add", "dynamic_add", "init_sq", "motion_sq", "cross", "sq")}
            curves.update(
                tip=base.norm(pos - xyz + (rot - r) @ base.edge().mean(0)),
                angle=base.old.angle(rot @ r.transpose(0, 2, 1)),
            )
            ctrl, details = dyn.commands(models["actor"], src, np.concatenate([est, gt[None]]))
            for key in ("input18", "tcp", "tcp_deg", "jitter", "jitter_deg", *extra):
                curves[key] = ctrl[key][:-1]
            with np.load(old.OUT / "motion" / name) as z:
                for new, prior in [("B", "A"), ("C", "D")]:
                    a = 2 * methods.index(new)
                    b = 2 * z["index"][list(z["methods"]).index(prior)]
                    for key in ("add", "dynamic_add", "tip", "tcp", "input18"):
                        np.testing.assert_allclose(curves[key][a : a + 2], z[key][b : b + 2], atol=1e-5)
            part = []
            for t, method in enumerate(methods):
                for shift, mode in enumerate(["hold", "dynamic"]):
                    values = {
                        key: float(arr[2 * t + shift, int("jitter" in key) :].mean())
                        for key, arr in curves.items()
                    }
                    part.append(
                        dict(
                            arm="L",
                            group=k["group"],
                            seed=int(k["seed"]),
                            encoder="current",
                            method=method,
                            mode=mode,
                            n=len(gt),
                            **values,
                        )
                    )
            np.savez(dst, methods=methods, rows=json.dumps(part), poses=est, **curves, **details)
            rows.extend(part)
            if j % 5 == 0:
                print("motion", j, name, flush=True)
    assert len(rows) == 87 * 2 * len(methods) and sum(r["n"] for r in rows) == 22185 * 2 * len(methods)
    save("motion", rows)


def aggregate(
    name, rows, groups, fields, tests=(), compare_enc=False, *, save=save, contrasts=None, methods=None
):
    keys = [*groups, "encoder", "method"]
    units = old.means(rows, [*keys, "seed"], fields)
    overall = old.means(units, keys, fields)
    save(name + "_units", units)
    save(name + "_means", overall)
    if not tests:
        return
    pairs, ci = [], []
    picks = lock() if contrasts is None else None
    for group, part in xr.blocks(units, *groups).items():
        val = {
            k: {r["seed"]: np.array([r[m] for m in tests]) for r in block}
            for k, block in xr.blocks(part, "encoder", "method").items()
        }

        def compare(e, label, items):
            if not all(k in val for k in items):
                return
            series = [val[k] for k in items]
            ids = sorted(set.intersection(*(set(a) for a in series)))
            if not ids:
                return
            diff = np.stack([sum(sign * arr[i] for sign, arr in zip([1, -1, -1, 1], series)) for i in ids])
            meta = dict(zip(groups, group), encoder=e, contrast=label)
            pairs.extend(dict(meta, seed=i, **dict(zip(tests, row))) for i, row in zip(ids, diff))
            for t, column in zip(tests, diff.T):
                d = column[np.isfinite(column)]
                if not len(d):
                    continue
                lo, hi = np.percentile(cont.bootstrap(len(d)) @ d, [2.5, 97.5])
                ci.append(
                    dict(
                        meta,
                        metric=t,
                        n=len(d),
                        lower=sum(d < 0),
                        tie=sum(d == 0),
                        higher=sum(d > 0),
                        mean=d.mean(),
                        median=np.median(d),
                        lo=lo,
                        hi=hi,
                    )
                )

        for e in sorted({k[0] for k in val}):
            for a, b in (PAIRS if contrasts is None else contrasts):
                compare(e, a + "-" + b, [(e, a), (e, b)])
            if picks is not None:
                compare(e, "interaction", [(e, m) for m in "ECDB"])
                for k in "LQ":
                    for metric in ["ry", "add"]:
                        m = picks[e][k][metric]
                        compare(e, k + "_" + metric + "-B", [(e, m), (e, "B")])
            if compare_enc and e != "current":
                for m in (major("current") if methods is None else methods):
                    compare(e, "current-" + e + "_" + m, [("current", m), (e, m)])
    save(name + "_pairs", pairs)
    save(name + "_ci", ci)


def synthetic(*, root=OUT, keys=KEYS, save=save, aggregate=aggregate):
    poses, ids = cont.grid_poses()
    truth = xr.split_pose(poses)
    off = np.r_[np.arange(255, 305), 0, np.arange(305, 355)]
    curves, dense, cross, summary = [], [], [], []
    for e in ENC:
        for ep in np.unique(old.EP):
            y = np.load(root / "grid" / f"{e}_{ep}.npy")
            for j, m in enumerate(keys):
                tag = dict(encoder=e, method=m, seed=int(ep))
                values = xr.split_pose(base.reconstruct(P, y[:, j], "G"))
                # Use the actual output coordinate, avoiding tiny SO(3) round-trip signs for the zero arm.
                np.testing.assert_allclose(values[:, 1], y[:, j, 4], atol=1e-10, rtol=0)
                values[:, 1] = y[:, j, 4]
                v = values[off]
                false = abs(v[:, 1])
                dense.append(
                    dict(
                        tag,
                        false=false.mean(),
                        false_max=false.max(),
                        ox_mae=abs(v[:, 2] - cont.DENSE).mean(),
                    )
                )
                curves.extend(dict(tag, x=x, bias=u[1], ox_error=u[2] - x) for x, u in zip(cont.DENSE, v))
                part = list(old.response(tag, ids, truth, values))
                for r in part:
                    r["err"] = r["response"] - r["ry"]
                    r["raw_err"] = r["pred"] - r["ry"]
                    r["mae"] = abs(r["err"])
                    r["raw_mae"] = abs(r["raw_err"])
                    assert abs(r["raw_err"] - r["bias"] - r["err"]) < 1e-12
                cross.extend(part)
                for row in old.summarize_response(tag, part):
                    c, amp = row["center"], row["amplitude"]
                    block = [
                        r
                        for r in part
                        if (r["center"] == c or (c == "pure" and not r["x"] and r["center"] == "G"))
                        and (
                            amp == "all"
                            or r["amplitude"] == amp
                            or (amp == "in" and abs(r["ry"]) <= 0.15)
                            or (amp == "out" and abs(r["ry"]) > 0.15)
                        )
                    ]
                    row["origin_motion"] = np.mean([abs(r["ox_change"]) for r in block])
                    if c != "pure":
                        row["joint_nonzero"] = np.mean([r["ry_joint"] for r in block if r["x"]])
                    else:
                        row["joint_nonzero"] = np.nan
                    summary.append(row)
    save("curve", curves)
    save("cross", cross)
    save("dense", dense)
    save("response", summary)
    save(
        "positions",
        old.means(
            cross,
            ["encoder", "method", "center", "x"],
            ["gain", "bias", "correct", "mae", "raw_mae", "ry_joint", "ox_delta_error"],
        ),
    )
    aggregate("dense", dense, [], ["false", "false_max", "ox_mae"], ["false", "ox_mae"], True)
    aggregate("response", summary, ["center", "amplitude"], list(summary[0])[5:])
    aggregate(
        "overall",
        [r for r in summary if r["amplitude"] == "all"],
        ["center"],
        list(summary[0])[5:],
        ["gain", "mae", "raw_mae", "spread", "ry_joint", "origin_motion"],
        True,
    )
    print("synthetic", len(dense), len(cross), flush=True)


def validation_stats():
    # Fixed predictions, no re-selection. Each context contains all eight equally weighted strata.
    rows, response = [], []
    truth = base.labels(P, TRUTH)["G"][:, 4]
    for e in ENC:
        with np.load(old.OUT / "grid" / f"{e}_val.npz") as prev, np.load(OUT / f"{e}.npz") as data:
            pred = combine(prev["y"][:, 0], data["valry"])
        for j, m in enumerate(KEYS):
            err = pred[:, j, 4] - truth
            add = base.metrics(base.reconstruct(P, pred[:, j], "G"), TRUTH)["add"]
            for ep in np.unique(old.EP):
                masks = [mask & (np.tile(old.EP, 2) == ep) for mask in CATEGORIES.values()]
                rows.append(
                    dict(
                        encoder=e,
                        method=m,
                        seed=int(ep),
                        ry=np.mean([abs(err[mask]).mean() for mask in masks]),
                        add=np.mean([add[mask].mean() for mask in masks]),
                    )
                )
        for k in "LQ":
            with np.load(OUT / f"spectrum_{e}_{k}.npz") as a:
                eig, energy = a["eig"], a["energy"][:, 2]
                for m, shrink in zip(a["methods"], a["shrink"].T):
                    power = energy * shrink**2
                    residual = energy * (1 - shrink) ** 2
                    for lower, upper in zip([0, *LAM], [*LAM, np.inf]):
                        mask = (eig >= lower) & (eig < upper)
                        response.append(
                            dict(
                                encoder=e,
                                kernel=k,
                                method=m,
                                lower=lower,
                                upper=upper,
                                n=int(mask.sum()),
                                df=shrink[mask].sum(),
                                label=energy[mask].sum(),
                                fitted=power[mask].sum(),
                                residual=residual[mask].sum(),
                            )
                        )
    save("spectral_bands", response)
    aggregate("validation", rows, [], ["ry", "add"], ["ry", "add"], True)
    scores = {(r["encoder"], r["method"]): r for r in read("scores")}
    for r in read("validation_means"):
        for field in ["ry", "add"]:
            ref = scores[r["encoder"], r["method"]]
            np.testing.assert_allclose(float(r[field]), float(ref[field]), atol=1e-7, rtol=0)
    print("validation contexts", len(rows))


def motion_stats(*, read=read, aggregate=aggregate):
    rows = read("motion")
    fields = list(rows[0])[7:]
    aggregate("motion", old.expanded(rows), ["group", "mode"], fields, fields)
    diff = []
    for _, block in xr.blocks(rows, "method", "seed", "group").items():
        a, b = sorted(block, key=lambda r: r["mode"])
        assert a["mode"] == "dynamic" and b["mode"] == "hold"
        diff.append(dict(a, **{k: float(a[k]) - float(b[k]) for k in fields}))
    aggregate("dynamic_change", old.expanded(diff), ["group"], fields, ["add", "tip", "tcp"])


def mobius(x):
    out = x.copy()
    for bit in range(5):
        ii = np.flatnonzero(BITS[:, bit])
        out[ii] -= out[ii - (1 << bit)]
    np.testing.assert_allclose(out.sum(0), x[-1], atol=1e-10)
    return out


def attribution(meta, subset, eight, observed, t, *, keys=KEYS):
    # Each subset has its own true Ry, including zero when Ry is absent.
    v = subset
    u = eight
    np.testing.assert_array_equal(v[[0, 8, 23, 31]], u[[1, 3, 5, 7]])
    error = v - BITS[:, 3:4] * t
    signed = mobius(error)
    absolute = mobius(abs(error))
    cardinality = BITS.sum(1)
    allocation = BITS.T / np.maximum(1, cardinality)
    phi = allocation @ signed
    phi_abs = allocation @ absolute
    np.testing.assert_allclose(phi.sum(0) + v[0], v[-1] - t, atol=1e-10)
    np.testing.assert_allclose(phi_abs.sum(0) + abs(v[0]), abs(v[-1] - t), atol=1e-10)
    bias = v[23]
    response = v[31] - bias
    gap = observed - v[31]
    np.testing.assert_allclose(bias + (response - t) + gap, observed - t, atol=1e-10)
    effects = xr.mobius(u - xr.BITS[:, 1:2] * t)
    data = dict(
        pure_x=v[0],
        nonry_bias=bias,
        response=response,
        response_err=response - t,
        gap=gap,
        obs_error=observed - t,
        full_err=v[31] - t,
        pure_response=u[2] - u[0],
        pure_err=u[2] - u[0] - t,
        no_x_response=u[6] - u[4],
        x_effect=response - (u[6] - u[4]),
        x_effect_pure=v[8] - v[0] - (u[2] - u[0]),
        rest_bias=bias - v[0],
        x_change_bias=bias - u[4],
        x_change_response_error=abs(response - t) - abs(u[6] - u[4] - t),
    )
    for name, arr in zip(["x", "ry", "x_ry", "rest", "x_rest", "ry_rest", "triple"], effects[1:]):
        data["eight_" + name] = arr
    for i, axis in enumerate(AXES):
        bit = 1 << i
        data["phi_" + axis] = phi[i]
        data["cost_" + axis] = phi_abs[i]
        data["single_" + axis] = signed[bit]
        data["remove_" + axis] = abs(error[31]) - abs(error[31 - bit])
        if axis != "Ry":
            data["bias_remove_" + axis] = abs(bias) - abs(v[23 - bit])
    for i, j in combinations(range(5), 2):
        name = AXES[i] + "_" + AXES[j]
        data["pair_" + name] = signed[(1 << i) + (1 << j)]
        # Shapley interaction index, sharing a k-way dividend over k-1.
        data["interaction_" + name] = ((BITS[:, i] * BITS[:, j]) / np.maximum(1, cardinality - 1)) @ signed
    for m, k in enumerate(keys):
        vals = {key: float(arr[m]) for key, arr in data.items()}
        yield dict(meta, method=k, true_ry=t, **vals, **{key + "_abs": abs(x) for key, x in vals.items()})


def distribution(rows, *, save=save):
    keys = ["arm", "group", "encoder", "method"]
    results = []
    for tag, part in xr.blocks(rows, *keys).items():
        seeds = xr.blocks(part, "seed")
        weights = np.array([1 / len(seeds[(r["seed"],)]) / len(seeds) for r in part])
        a = np.array([r["mae"] for r in part])
        order = a.argsort()
        p95 = a[order[np.searchsorted(weights[order].cumsum(), 0.95)]]
        row = dict(
            zip(keys, tag),
            frames=len(part),
            seeds=len(seeds),
            rmse=np.sqrt(weights @ (a**2)),
            p95=p95,
            illegal=sum(bool(r["issue"]) for r in part),
        )
        for axis in ["gx", "ox"]:
            over = [r[axis + "_excess"] for r in part if r[axis + "_over"]]
            row[axis + "_n"] = len(over)
            row[axis + "_amount"] = np.mean(over) if over else np.nan
        results.append(row)
    save("distribution", results)


def physical_stats(
    *, root=OUT, keys=KEYS, save=save, aggregate=aggregate, extra_metrics=(), extra_effects=()
):
    rows, terms = [], []
    for path in sorted((root / "frames").glob("*.npz")):
        with np.load(path) as a:
            part = json.loads(str(a["rows"]))
            rows.extend(part)
            if part[0]["arm"] == "five":
                meta = {k: part[0][k] for k in ["group", "seed"]}
                for j, e in enumerate(ENC):
                    terms.extend(
                        attribution(
                            dict(meta, encoder=e),
                            a["subset"][:, j],
                            a["eight"][j],
                            a["y"][j, :, 4],
                            a["target"][4],
                            keys=keys,
                        )
                    )
    assert len(rows) == 262 * 4 * len(keys) and len(terms) == 144 * 4 * len(keys)
    save("physical", rows)
    save("attribution", terms)
    f = list(rows[0])[6:]
    aggregate(
        "frames",
        old.expanded(rows),
        ["arm", "group"],
        f,
        ["mae", "ry", "angle", "abs_lever", "x", "add", "tip", "lateral", "axial", "cancel", *extra_metrics],
        True,
    )
    distribution(old.expanded(rows), save=save)
    near = []
    for r in rows:
        t, u = [np.array([[r["gx_" + k], 0.0, r["ox_" + k]]]) for k in ["required", "pred"]]
        near.extend(old.near_rows({k: r[k] for k in ["arm", "group", "seed", "encoder", "method"]}, t, u))
    save("near", near)
    aggregate(
        "near",
        near,
        ["arm", "axis", "band"],
        ["before", "update", "after", "improved", "worse", "tie"],
        ["after"],
    )
    names = list(terms[0])[4:]
    aggregate(
        "effects",
        old.expanded(terms),
        ["group"],
        names,
        [
            "nonry_bias_abs",
            "response_err_abs",
            "gap_abs",
            "obs_error_abs",
            "pure_err_abs",
            *["phi_" + k + "_abs" for k in AXES],
            *["cost_" + k for k in AXES],
            *extra_effects,
        ],
    )
    print("physical", len(rows), "invalid", sum(bool(r["issue"]) for r in rows), "attribution", len(terms))


def validate():
    # Verify archive correspondences and numerical closure without running a model.
    for e in ENC:
        for k in "LQ":
            with np.load(OUT / f"spectrum_{e}_{k}.npz") as a:
                np.testing.assert_allclose(a["energy"].sum(0), 1.0, atol=1e-10)
                for j, m in enumerate(a["methods"]):
                    r = next(r for r in read("scores") if r["encoder"] == e and r["method"] == m)
                    np.testing.assert_allclose(a["shrink"][:, j].sum(), float(r["df"]), atol=1e-8)
    previous = {
        (r["arm"], r["group"], r["method"]): r for r in old.read("frames_means") if r["encoder"] == "current"
    }
    for r in read("frames_means"):
        if r["encoder"] == "current" and r["method"] in ("B", "C"):
            ref = previous[r["arm"], r["group"], {"B": "A", "C": "D"}[r["method"]]]
            for k in ("add", "tip", "ry", "gx", "x"):
                np.testing.assert_allclose(float(r[k]), float(ref[k]), rtol=0, atol=1e-7)
    for r in read("physical"):
        np.testing.assert_allclose(float(r["ox_error"]), float(r["gx_error"]) + float(r["lever"]), atol=1e-8)
    print("validation passed")


def curves():
    # Join diagnostics only after locking, never reselect on the resulting table.
    grid = {(r["encoder"], r["method"], r["center"]): r for r in read("overall_means")}
    dense = {(r["encoder"], r["method"]): r for r in read("dense_means")}
    frames = {
        (r["encoder"], r["method"]): r
        for r in read("frames_means")
        if r["arm"] == "five" and r["group"] == "all"
    }
    effects = {(r["encoder"], r["method"]): r for r in read("effects_means") if r["group"] == "all"}
    data = []
    for r in read("scores"):
        key = r["encoder"], r["method"]
        g = grid[(*key, "G")]
        data.append(
            dict(
                r,
                gain=g["gain"],
                pure=grid[(*key, "pure")]["gain"],
                response_mae=g["mae"],
                raw=g["raw_mae"],
                false=dense[key]["false"],
                spread=g["spread"],
                joint=g["joint_nonzero"],
                origin_motion=grid[(*key, "O")]["origin_motion"],
                five_ry=frames[key]["mae"],
                five_add=frames[key]["add"],
                five_tip=frames[key]["tip"],
                bias=effects[key]["nonry_bias_abs"],
                cf_response=effects[key]["response_err_abs"],
            )
        )
    save("curves", data)
    return data


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def finish(fig, key):
        fig.tight_layout()
        fig.savefig(OUT / (key + ".png"), dpi=165)
        plt.close(fig)

    colors = ["#17668a", "#ce6122"]
    data = curves()
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    fields = ["df", "ry", "add", "gain", "false", "spread", "bias", "five_ry", "five_add"]
    titles = [
        "Effective degrees of freedom",
        "Validation Ry MAE (°)",
        "Validation ADD (µm)",
        "Paired gain across grip X",
        "Dense X false Ry (°)",
        "Gain SD across grip X",
        "Non-Ry bias MAE (°)",
        "Five offsets Ry MAE (°)",
        "Five offsets ADD (µm)",
    ]
    for ax, field, title in zip(axes.flat, fields, titles):
        for k, c in zip("LQ", colors):
            vals = [
                float(r[field])
                for r in data
                if r["encoder"] == "current" and r["kernel"] == k and r["method"] != k + "m"
            ]
            assert len(vals) == len(LAM)
            ax.semilogx(LAM, vals, "o-", color=c, label=k)
        ax.set(title=title, xlabel="λ")
        ax.grid(alpha=0.18)
    axes[0, 0].legend()
    finish(fig, "regularization")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, e in zip(axes.flat, ENC):
        for k, c in zip("LQ", colors):
            block = [r for r in data if r["encoder"] == e and r["kernel"] == k and r["method"] != k + "m"]
            ax.plot(
                [float(r["false"]) for r in block], [float(r["gain"]) for r in block], "o-", color=c, label=k
            )
            for r in block:
                if r["method"] in list("BCDE"):
                    ax.annotate(
                        r["method"],
                        (float(r["false"]), float(r["gain"])),
                        xytext=(5, 4),
                        textcoords="offset points",
                    )
        ax.set_title(e)
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.supxlabel("False Ry MAE on dense X (°)")
    fig.supylabel("Paired Ry gain across grip X")
    finish(fig, "tradeoff")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, k in zip(axes, "LQ"):
        with np.load(OUT / f"spectrum_current_{k}.npz") as a:
            idx = a["eig"] > 0
            for akey, t in zip(a["axes"], a["energy"].T):
                ax.semilogx(a["eig"][idx], np.cumsum(t)[idx], label=akey)
        for lam in [0.01, 0.0001]:
            ax.axvline(lam, ls="--", lw=1, color="0.5")
        ax.set(xlim=(1e-9, 200), title=k, xlabel="Weighted eigenvalue", ylabel="Cumulative label energy")
        ax.legend()
    finish(fig, "spectrum")
    attr = {
        r["method"]: r for r in read("effects_means") if r["encoder"] == "current" and r["group"] == "all"
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key, title in zip(
        axes,
        ["phi_{}_abs", "cost_{}", "remove_{}"],
        ["Mean absolute Shapley value", "Shapley on absolute error", "Full minus leave-one-out MAE"],
    ):
        for j, m in enumerate("BCDE"):
            ax.bar(
                np.arange(5) + 0.19 * (j - 1.5),
                [float(attr[m][key.format(t)]) for t in AXES],
                width=0.19,
                label=m,
            )
        ax.set_xticks(np.arange(5), AXES)
        ax.set_title(title)
        ax.set_ylabel("Ry (°)")
        ax.axhline(0, color="0.3", lw=0.8)
    axes[0].legend()
    finish(fig, "crosstalk")
    pairs = [
        r
        for r in read("frames_pairs")
        if r["arm"] == "five" and r["group"] == "all" and r["encoder"] == "current"
    ]
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    for ax, metric, title in zip(axes, ["mae", "add", "tip"], ["Ry MAE (°)", "CAD ADD (µm)", "Tip (µm)"]):
        for j, contrast in enumerate(["B-A", "C-B", "D-B", "E-C", "E-D"]):
            part = sorted([r for r in pairs if r["contrast"] == contrast], key=lambda r: r["seed"])
            ax.scatter(
                np.arange(len(part)) + 0.13 * (j - 2), [float(r[metric]) for r in part], s=16, label=contrast
            )
        ax.axhline(0, color="0.4", lw=1)
        ax.set_ylabel(title)
    axes[0].legend(ncol=5)
    axes[-1].set_xticks(range(len(part)), [r["seed"] for r in part], rotation=60)
    fig.supxlabel("Base seed, paired difference (negative is better)")
    finish(fig, "paired")
    print("plots complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=[
            "fit",
            "grid",
            "frames",
            "motion",
            "synthetic",
            "validation_stats",
            "motion_stats",
            "physical_stats",
            "validate",
            "plot",
        ],
    )
    parser.add_argument("--shard", type=int, choices=range(4))
    args = parser.parse_args()
    if args.stage == "frames":
        base.old.kit(frames, args.shard)
    elif args.stage == "motion":
        base.old.kit(motion)
    else:
        globals()[args.stage]()
