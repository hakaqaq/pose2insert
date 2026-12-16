"""Frozen six-axis kernel Ridge on continuous B. No physical collection or policy updates."""

import argparse
import csv
import json
from time import perf_counter

import numpy as np
import torch

import grasp_initial_continuous as prev

base, xr, P = prev.base, prev.xr, prev.P
ENC = prev.ENC
OUT = prev.OUT.parent / "grasp-initial-nonlinear-6d-v1"
FIX = prev.FIXED
MIX = {"C": [0], "D": [4], "E": [0, 4], "F": [3, 4, 5], "G": [0, 1, 2]}
QKEYS = ["B", "Qsel", "Qraw", "Qrawsel", "Qdf"]
VAL = np.arange(3888, 4400)
OLD = prev.OLD
EP = OLD["episode"][VAL]
LAMS = base.h.GRID


def save(key, rows):
    with (OUT / (key + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def read(key):
    return base.nl.read(OUT / (key + ".csv"))


def plan():
    src = json.loads((prev.OUT / "manifest.json").read_text())
    assert src["groups"][1] == "B" and src["prior"] == P.tolist() and src["weight"] == 240
    assert not json.loads((prev.OUT / "invalid_train.json").read_text())
    assert len(set(EP)) == 8 and len(set(prev.EP)) == 48 and not set(EP) & set(prev.EP)
    cfg = dict(
        source=str(prev.OUT),
        prior=P.tolist(),
        train="B index[1], 48 x 9 x 9 equal rows, total 240",
        validation="O/G x pure/near/mixed/large equal CAD ADD, prefer larger lambda",
        lambdas=LAMS,
        fixed=FIX,
        encoders=ENC,
        mix_Q_axes=MIX,
        primary="current B (Q) minus A (L), unit weighted mean diagonal at fixed lambda; five ADD and tip, G all X paired Ry gain and MAE, dense false Ry",
        controls="Qraw, Qrawsel, Lsel, Qsel, Qdf matches A by training spectrum on each encoder; L raw=normalized",
        order="restore, linear B check then quadratic, lock, grid, archived first frames, locked OOF D, costs",
        grid="8 x 355; same-X paired response G and O, pure G, by amplitude; train <=0.15 deg",
        near="identical, zero X with nuisance, |target|<=50 and (50,250] um separately at grip and CAD",
        physical="five 144, L 87, history 31, separate; 8 subsets on five; current all variants hold/D on L 22185 pre-action states",
        cost="current A/B, separate processes, first L archive frame, 1 cold + 5 warm + 50 steady, FP64 CUDA readout",
        bootstrap=[prev.SEED, 20000],
        units="independent context or base seed after averaging offsets; percentile 95%",
    )
    OUT.mkdir()
    (OUT / "manifest.json").write_text(json.dumps(cfg, indent=2))
    for d in ["frames", "motion", "grid"]:
        (OUT / d).mkdir()


def restore():
    with np.load(prev.OUT / "design.npz") as a:
        np.testing.assert_array_equal(a["episodes"], prev.EP)
        np.testing.assert_array_equal(a["slot"], prev.SLOT)
        y = base.check_identity(P, a["states"][1])["G"]
        np.testing.assert_allclose(y, a["design"][1] * base.UNITS, atol=1e-8)
    assert len(y) == 3888 and len(set(zip(prev.EP, prev.SLOT))) == 432
    banks = [np.load(base.OUT / "banks" / (e + ".npy"), mmap_mode="r") for e in ENC]
    x = np.empty((4, 3888, 50688), np.float32)
    for ep in np.unique(prev.EP):
        ii = np.flatnonzero(prev.EP == ep)
        np.testing.assert_array_equal(prev.SLOT[ii], np.repeat(np.arange(9), 9))
        with np.load(prev.OUT / "train" / f"{ep}.npz") as a:
            idx = a["index"][1]
            assert not json.loads(str(a["bad"])) and (idx >= 0).all()
            pool = np.concatenate([np.stack([b[4400 + ii] for b in banks], axis=1), a["extra"]])
            x[:, ii] = pool[idx].transpose(1, 0, 2)
    assert np.isfinite(x).all() and not x[:, ::81].any()
    for e, t in zip(ENC, x):
        np.save(OUT / (e + ".npy"), t)
    np.save(OUT / "target.npy", y)
    print("restored", x.shape, y.shape, np.unique(abs(y[:, 4]).round(6)))


def validation(e):
    a = np.load(base.h.OUT / (e + ".npy"), mmap_mode="r")
    b = np.load(base.OUT / "banks" / (e + ".npy"), mmap_mode="r")
    return np.vstack([a[OLD["order"][VAL]], b[VAL]])


def spectrum(gram):
    eig = torch.linalg.eigvalsh(gram).cpu().numpy()
    assert eig.min() > -1e-9
    return eig.clip(0)


def df(eig, lam):
    return float((eig / (eig + lam)).sum())


def fit_one(e, table, scores, spec, check):
    from scipy.optimize import brentq

    x = base.tensor(np.load(OUT / (e + ".npy")))
    y = base.tensor(np.load(OUT / "target.npy"))
    v = base.tensor(validation(e))
    gt = np.vstack([OLD[c][VAL] for c in "OG"])
    groups = {
        (o, c): np.tile(OLD["category"][VAL] == c, 2) & (np.repeat(["O", "G"], 512) == o)
        for o in "OG"
        for c in base.h.CATEGORIES
    }
    wt = base.tensor(np.full(len(y), 1 / len(y)))
    scale = (wt @ x.square().sum(1)).sqrt()
    sw = (wt * 240).sqrt()
    z = x.div_(scale)
    g = z @ z.T
    gv = (v / scale) @ z.T
    old_lambda = json.loads((prev.OUT / "selection.json").read_text())[e + "_B"]
    bank = {"scale": scale.item()}
    best = {}
    with np.load(prev.OUT / "locked.npz") as old:
        ref = {k: base.tensor(old[e + "_B_" + k]) for k in prev.REGIMES}
    for kind in ["L", "Q"]:
        K = g if kind == "L" else g + g.square()
        cross = gv if kind == "L" else gv + gv.square()
        diag = float(wt @ K.diagonal())
        if kind == "L":
            np.testing.assert_allclose(diag, 1, atol=1e-12, rtol=0)
            diag = 1.0
        gram = sw[:, None] * K * sw[None, :]
        eig = spectrum(gram)
        bank[kind + "_spectrum"] = eig
        np.testing.assert_allclose(eig.sum(), gram.trace().item(), rtol=1e-10)
        if kind == "L":
            target = df(eig, FIX)
        else:
            match = brentq(lambda lam: df(eig / diag, lam) - target, 1e-12, 1e6, xtol=1e-15)
            np.testing.assert_allclose(df(eig / diag, match), target, rtol=1e-9)
        for mode, div in ([("L", 1.0)] if kind == "L" else [("Q", diag), ("raw", 1.0)]):
            u = eig / div
            spec.append(
                dict(
                    encoder=e,
                    kernel=mode,
                    divisor=div,
                    trace=K.trace().item() / div,
                    weighted_trace=u.sum(),
                    **dict(
                        zip(
                            ["min", "p25", "median", "p75", "p95", "p99", "max"],
                            np.percentile(u, [0, 25, 50, 75, 95, 99, 100]),
                        )
                    ),
                )
            )
            results = []
            for j, lam in enumerate(list(LAMS) + ([match] if mode == "Q" else [])):
                reg = gram / div
                reg.diagonal().add_(lam)
                coef = sw[:, None] * torch.linalg.solve(reg, sw[:, None] * y) / div
                pred = cross @ coef
                meta = dict(encoder=e, kernel=mode, lam=lam, df=df(u, lam), matched=int(j == len(LAMS)))
                values = base.select_scores(
                    meta, base.reconstruct(P, pred.cpu().numpy(), "G"), gt, groups, table
                )
                row = dict(meta, **values)
                scores.append(row)
                if kind == "L":
                    # Compare dual predictions before substituting the historical primal for inference.
                    if lam == FIX or lam == old_lambda:
                        tag = "fixed" if lam == FIX else "selected"
                        delta = (pred - v @ ref[tag]).abs().amax(0).cpu().numpy()
                        assert delta[:3].max() < 1e-4 and delta[3:].max() < 1e-7, delta
                        check.append(dict(encoder=e, lam=lam, **dict(zip(xr.AXES, delta))))
                results.append((row, coef))
            chosen, coef = min(results[: len(LAMS)], key=lambda t: (t[0]["add"], -t[0]["lam"]))
            chosen["selected"] = 1
            best[mode] = chosen["lam"]
            fixed = results[LAMS.index(FIX)][1]
            if kind == "L":
                assert best[mode] == old_lambda
                for tag, key, c in [("fixed", "A", fixed), ("selected", "Lsel", coef)]:
                    np.testing.assert_allclose(
                        (cross @ c).cpu().numpy(), (v @ ref[tag]).cpu().numpy(), rtol=0, atol=1e-4
                    )
                    bank[key] = ref[tag].cpu().numpy()
            else:
                key, sel = ("B", "Qsel") if mode == "Q" else ("Qraw", "Qrawsel")
                bank[key] = fixed.cpu().numpy()
                bank[sel] = coef.cpu().numpy()
                if mode == "Q":
                    bank["Qdf"] = results[-1][1].cpu().numpy()
                    best["df_lambda"] = match
                    best["Q_divisor"] = div
            print(e, mode, "selected", best[mode], "fixed df", df(u, FIX), flush=True)
    np.savez(OUT / (e + ".npz"), **bank)
    return best


@torch.no_grad()
def fit():
    assert not (OUT / "locked.json").exists()
    table, scores, spec, check = [], [], [], []
    best = {e: fit_one(e, table, scores, spec, check) for e in ENC}
    for key, data in zip(["validation", "scores", "spectrum", "reproduction"], [table, scores, spec, check]):
        save(key, data)
    (OUT / "locked.json").write_text(json.dumps(best, indent=2))
    print("LOCKED", best)


class Head:
    def __init__(self, e):
        assert (OUT / "locked.json").exists()
        self.enc = e
        with np.load(OUT / (e + ".npz")) as w:
            self.scale = float(w["scale"])
            self.support = base.tensor(np.load(OUT / (e + ".npy"))).div_(self.scale)
            self.linear = base.tensor(np.hstack([w["A"], w["Lsel"]]))
            self.alpha = base.tensor(np.hstack([w[k] for k in QKEYS]))
        self.keys = ["A", "Lsel", *QKEYS] + (list(MIX) if e == "current" else [])

    def outputs(self, x):
        x = base.tensor(x)
        g = (x / self.scale) @ self.support.T
        y = (
            torch.cat([x @ self.linear, (g + g.square()) @ self.alpha], 1)
            .cpu()
            .numpy()
            .reshape(len(x), -1, 6)
        )
        out = dict(zip(self.keys[:7], y.transpose(1, 0, 2)))
        if self.enc == "current":
            for name, axes in MIX.items():
                out[name] = out["A"].copy()
                out[name][:, axes] = out["B"][:, axes]
        return np.stack(list(out.values()), 1)


@torch.no_grad()
def grid():
    for j, e in enumerate(ENC):
        h = Head(e)
        assert not h.outputs(np.zeros((1, 50688))).any()
        val = h.outputs(validation(e))
        np.savez(OUT / "grid" / (e + "_val.npz"), keys=h.keys, y=val)
        for ep in np.unique(EP):
            with np.load(prev.OUT / "grid" / f"{ep}.npz") as z:
                assert not json.loads(str(z["bad"]))
                x = z["features"][:, j].copy()
            assert x.shape == (355, 50688) and np.isfinite(x).all() and not x[0].any()
            y = h.outputs(x)
            assert not y[0].any()
            np.savez(OUT / "grid" / f"{e}_{ep}.npz", keys=h.keys, y=y)
        del h
        print(e, "grid and validation saved")


@torch.no_grad()
def frames():
    probes, renderer = base.s.frozen()
    heads = [Head(e) for e in ENC]
    labels = [(h.enc, key) for h in heads for key in h.keys]
    for shard in range(4):
        for i, (arm, group, seed, name, a) in enumerate(prev.iter_frames(shard)):
            path = OUT / "frames" / name
            if path.exists():
                continue
            assert a["available"][0].all()
            d = xr.LOCAL.prev.inputs(a)
            actual = d["images"]
            f = prev.Features(probes, renderer, d)
            features = [f.obs(actual)]
            if arm == "five":
                with np.load(xr.OUT / "samples" / f"{group}_{seed}.npz") as z:
                    truth = z["poses"]
                features.extend(f.render(p, k) for k, p in enumerate(truth))
            assert not f.bad and np.isfinite(features).all(), (name, f.bad)
            x = np.stack(features)
            y = np.concatenate([h.outputs(x[:, j].copy()) for j, h in enumerate(heads)], 1)
            p = base.reconstruct(P, y, "G")
            with np.load(prev.OUT / "frames" / name) as ref:
                for j, e in enumerate(ENC):
                    for ri, method in enumerate(["A", "Lsel"]):
                        idx = labels.index((e, method))
                        np.testing.assert_allclose(p[0, idx], ref["pred"][ri, j, 1], atol=1e-10, rtol=0)
                        if arm == "five":
                            np.testing.assert_allclose(
                                p[1:, idx], ref["counter"][:, ri, j, 1], atol=1e-10, rtol=0
                            )
            common = dict(arm=arm, group=group, seed=int(seed))
            tags = [dict(common, encoder=e, method=m) for e, m in labels]
            with np.load(base.OUT / "frames" / name) as z:
                old = np.stack([z[k] for k in ["A", "H5", xr.MAIN]])
            archive = [dict(common, encoder="current", method=k) for k in ["prior", "H5", "GG"]]
            rows = list(
                prev.pose_rows(
                    tags + archive,
                    a["label_pose"][0],
                    np.vstack([p[0], old]),
                    d,
                    renderer,
                    base.rot(a["tcp_in_fixture"][0]),
                )
            )
            terms = list(prev.decompose(tags, p[1:], truth, p[0])) if arm == "five" else []
            np.savez(
                path,
                pred=p,
                labels=labels,
                rows=json.dumps(rows),
                terms=json.dumps(terms),
                bad=json.dumps(f.bad),
                issues=[r["issue"] for r in rows],
            )
            if i % 10 == 0:
                print("frames", shard, i, name, flush=True)
    rows, terms = [], []
    for path in sorted((OUT / "frames").glob("*.npz")):
        with np.load(path) as z:
            rows.extend(json.loads(str(z["rows"])))
            terms.extend(json.loads(str(z["terms"])))
    assert len(rows) == 262 * (len(labels) + 3) and len(terms) == 144 * len(labels) * 3
    save("physical", rows)
    save("factorial", terms)
    print("frames complete", len(rows), "illegal", sum(bool(r["issue"]) for r in rows))


def run(stage):
    if stage == "fit":
        plan()
        restore()
        fit()
    elif stage in ["frames", "motion", "costL", "costQ"]:
        if stage.startswith("cost"):
            base.old.kit(cost, stage[-1], perf_counter())
        else:
            base.old.kit(globals()[stage])
    else:
        globals()[stage]()


@torch.no_grad()
def motion():
    import grasp_dynamic_attribution as dyn

    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    with base.old.loop.gx.once.frozen_source() as (_, models, _, _):
        for j, i in enumerate(dyn.LIDS):
            k = dyn.ROWS[i]
            src, name = base.old.replay.paths(k)
            dst = OUT / "motion" / name
            if dst.exists():
                with np.load(dst) as z:
                    rows.extend(json.loads(str(z["rows"])))
                continue
            with np.load(OUT / "frames" / name) as z:
                ix = np.flatnonzero(z["labels"][:, 0] == "current")
                assert not any(z["issues"][ix])
                methods = z["labels"][ix, 1].tolist()
                unique, inv = np.unique(z["pred"][0, ix], axis=0, return_inverse=True)
            v, _, _, d = dyn.archived(i)
            truth = v["gt"]
            n = len(truth)
            assert n == 255 and not d[0].any()
            r = base.rot(truth)
            xyz = truth[:, :3] * 1e6
            rot, pos = [], []
            for p in unique:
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
            curves = {
                key: terms[key] for key in ("add", "dynamic_add", "init_sq", "motion_sq", "cross", "sq")
            }
            curves.update(
                tip=base.norm(pos - xyz + (rot - r) @ base.edge().mean(0)),
                angle=base.old.angle(rot @ r.transpose(0, 2, 1)),
            )
            ctrl, detail = dyn.commands(models["actor"], src, np.concatenate([est, truth[None]]))
            for key in ("input18", "tcp", "tcp_deg", "jitter", "jitter_deg"):
                curves[key] = ctrl[key][:-1]
            with np.load(prev.OUT / "motion" / name) as ref:
                start = 2 * ref["index"][1]
                idx = 2 * inv[methods.index("A")]
                for key in ("add", "dynamic_add", "tip", "input18", "tcp"):
                    np.testing.assert_allclose(
                        curves[key][idx : idx + 2], ref[key][start : start + 2], atol=1e-5
                    )
            result = []
            for method, t in zip(methods, inv):
                for shift, mode in enumerate(["hold", "D"]):
                    vals = {
                        key: float(a[2 * t + shift, int("jitter" in key) :].mean())
                        for key, a in curves.items()
                    }
                    result.append(
                        dict(
                            arm="L",
                            group=k["group"],
                            seed=int(k["seed"]),
                            encoder="current",
                            method=method + "_" + mode,
                            n=n,
                            **vals,
                        )
                    )
            np.savez(dst, rows=json.dumps(result), methods=methods, index=inv, poses=est, **curves, **detail)
            rows.extend(result)
            if j % 5 == 0:
                print("motion", j, name, flush=True)
    assert len(rows) == 87 * 24 and sum(r["n"] for r in rows) == 22185 * 24
    save("motion", rows)


@torch.no_grad()
def cost(kind, kit_start):
    import psutil
    import resource
    from pose_while_inserting.candidate_00015 import CandidateRenderer
    from pose_while_inserting.first_frame_pose import Config, Encoder

    # The archive read, checkpoint packaging and evaluation reference are outside the timed path.
    ready = perf_counter()
    _, _, _, name, a = next(prev.iter_frames(0))
    with np.load(OUT / "frames" / name) as z:
        expected = z["pred"][0, 0 if kind == "L" else 2]
    path = OUT / ("current_" + kind + ".npz")
    q = kind == "Q"
    with np.load(OUT / "current.npz") as w:
        if q:
            np.savez(path, weight=w["B"], scale=w["scale"])
        else:
            np.savez(path, weight=w["A"])
    src = OUT / "current.npy"
    proc = psutil.Process()

    def snapshot():
        return [
            proc.memory_info().rss,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            torch.cuda.memory_allocated(),
            torch.cuda.memory_reserved(),
        ]

    before = snapshot()
    t = perf_counter()
    old = json.loads((base.s.prev.OUT / "manifest.json").read_text())
    cfg = Config(**old["config"])
    enc = Encoder(cfg).eval().requires_grad_(False)
    enc.load_state_dict(base.s.prev.qual.read(base.s.SOURCE)["encoder"])
    renderer = CandidateRenderer("cpu")
    enc_ms = (perf_counter() - t) * 1e3
    loaded = snapshot()
    t = perf_counter()
    with np.load(path) as w:
        weight = base.tensor(w["weight"])
        if q:
            scale = float(w["scale"])
            support = base.tensor(np.load(src)).div_(scale)
    torch.cuda.synchronize()
    load_ms = (perf_counter() - t) * 1e3
    after = snapshot()
    peak_load = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for i in range(56):
        t = perf_counter()
        d = xr.LOCAL.prev.inputs(a)
        actual = d["images"]
        ref = xr.LOCAL.render(renderer, P, d, "prior", {})
        assert ref is not None
        d["images"] = torch.from_numpy(ref)
        f = base.s.Frame((cfg, enc, None, renderer), d)
        x = xr.LOCAL.spatial(f.encode(actual)) - xr.LOCAL.spatial(f.m)
        start = perf_counter()
        v = base.tensor(x)
        if q:
            g = support @ (v / scale)
            v = g + g.square()
        update = (v @ weight).cpu().numpy()
        mid = perf_counter()
        pose = base.reconstruct(P, update, "G")
        issue = base.s.valid(renderer, pose, d)
        end = perf_counter()
        assert not issue
        np.testing.assert_allclose(pose, expected, atol=1e-10, rtol=0)
        rows.append(
            dict(
                kind=kind,
                stage="first" if i == 0 else "warm" if i < 6 else "steady",
                i=i,
                read_ms=1000 * (mid - start),
                full_ms=1000 * (end - t),
            )
        )
    save("timing_" + kind, rows)
    memo = dict(
        kind=kind,
        kit_ms=(ready - kit_start) * 1000,
        encoder_renderer_ms=enc_ms,
        readout_load_ms=load_ms,
        coefficients=weight.numel(),
        scale_values=int(q),
        support_rows=3888 if q else 0,
        model_bytes=path.stat().st_size + (src.stat().st_size if q else 0),
        gpu_peak_load=peak_load,
        gpu_peak_infer=torch.cuda.max_memory_allocated(),
        snapshots="rss,peak_rss,cuda_allocated,cuda_reserved in bytes",
        before=before,
        encoder=loaded,
        readout=after,
        final=snapshot(),
    )
    (OUT / ("cost_" + kind + ".json")).write_text(json.dumps(memo, indent=2))
    print(memo)


def means(rows, keys, metrics):
    result = []
    for group, part in xr.blocks(rows, *keys).items():
        avg = prev.finite_mean([[float(r[k]) for k in metrics] for r in part])
        result.append(dict(zip(keys, group), n=len(part), **dict(zip(metrics, avg))))
    return result


def stats(key, rows, groups, metrics, tests=(), controls=False):
    fields = [*groups, "encoder", "method"]
    units = means(rows, [*fields, "seed"], metrics)
    save(key + "_units", units)
    save(key + "_means", means(units, fields, metrics))
    if not tests:
        return
    pairs, ci = [], []
    for group, part in xr.blocks(units, *groups).items():
        val = {
            k: {r["seed"]: np.array([r[m] for m in tests]) for r in subset}
            for k, subset in xr.blocks(part, "encoder", "method").items()
        }

        def compare(enc, tag, items):
            if not all(k in val for k in items):
                return
            a = [val[k] for k in items]
            seeds = sorted(set.intersection(*(set(u) for u in a)))
            meta = dict(zip(groups, group), encoder=enc, contrast=tag)
            if not seeds:
                return
            diff = np.array([sum(s * u[k] for s, u in zip([1, -1, -1, 1], a)) for k in seeds])
            pairs.extend(dict(meta, seed=k, **dict(zip(tests, v))) for k, v in zip(seeds, diff))
            for metric, col in zip(tests, diff.T):
                x = col[np.isfinite(col)]
                if not len(x):
                    continue
                lo, hi = np.percentile(prev.bootstrap(len(x)) @ x, [2.5, 97.5])
                ci.append(
                    dict(
                        meta,
                        metric=metric,
                        n=len(x),
                        lower=sum(x < 0),
                        equal=sum(x == 0),
                        higher=sum(x > 0),
                        mean=x.mean(),
                        median=np.median(x),
                        lo=lo,
                        hi=hi,
                    )
                )

        for enc in ENC:
            for suffix in (["_D", "_hold"] if key == "motion" else [""]):
                for a, b in [
                    ("B", "A"),
                    ("Qsel", "Lsel"),
                    ("Qdf", "A"),
                    ("Qraw", "A"),
                    ("Qrawsel", "Lsel"),
                ] + ([(m, "A") for m in MIX] if controls else []):
                    compare(enc, a + "-" + b + suffix, [(enc, m + suffix) for m in (a, b)])
                if enc != "current":
                    for m in ["A", "B", "Lsel", "Qsel"]:
                        compare(enc, "current-" + enc + "_" + m, [("current", m), (enc, m)])
                    compare(enc, "interaction", [("current", "B"), ("current", "A"), (enc, "B"), (enc, "A")])
            if key == "motion":
                for m in ["A", *QKEYS, "Lsel", *MIX]:
                    compare(enc, m + "_D-hold", [(enc, m + "_D"), (enc, m + "_hold")])
    save(key + "_pairs", pairs)
    save(key + "_ci", ci)


def near_rows(tag, targets, values, identical=None, nuisance=None):
    for axis, j in [("gx", 0), ("ox", 2)]:
        t, u = targets[:, j], values[:, j]
        pre, post = abs(t), abs(u - t)
        same = pre <= 1e-8
        masks = {"near": pre <= 50 + 1e-8, "small": (pre > 50 + 1e-8) & (pre <= 250 + 1e-8)}
        if identical is not None:
            masks["identical"] = identical
        if nuisance is not None:
            masks["zero_other"] = same & nuisance
        for k, mask in masks.items():
            for i in np.flatnonzero(mask):
                diff = post[i] - pre[i]
                yield dict(
                    tag,
                    axis=axis,
                    band=k,
                    index=i,
                    before=pre[i],
                    after=post[i],
                    update=abs(u[i]),
                    target=t[i],
                    pred=u[i],
                    improved=int(diff < -1e-8),
                    worse=int(diff > 1e-8),
                    tie=int(abs(diff) <= 1e-8),
                )


def near_stats(key, rows):
    save(key, rows)
    keys = ["arm", "axis", "band", "encoder", "method"]
    stats(key, rows, keys[:3], ["before", "after", "update", "improved", "worse", "tie"], ["after", "update"])
    save(
        key + "_counts",
        [
            dict(
                zip(keys, tag),
                count=len(part),
                **{k: sum(r[k] for r in part) for k in ["improved", "worse", "tie"]},
            )
            for tag, part in xr.blocks(rows, *keys).items()
        ],
    )


def response(tag, ids, truth, v):
    lookup = {t: i for i, t in enumerate(ids)}
    error = v - truth
    for i, (x, r, c) in enumerate(ids):
        if not r:
            continue
        ix = lookup[x, 0, "G"]
        iy = lookup[0, r, c]
        pair = lookup[x, -r, c]
        change = v[i] - v[ix]
        delta = change - (truth[i] - truth[ix])
        joint = error[i] - error[ix] - error[iy] + error[0]
        slope = (v[i, 1] - v[pair, 1]) / (2 * r)
        yield dict(
            tag,
            x=x,
            ry=r,
            center=c,
            amplitude=abs(r),
            response=change[1],
            pred=v[i, 1],
            bias=v[ix, 1],
            abs_bias=abs(v[ix, 1]),
            err=delta[1],
            mae=abs(delta[1]),
            raw_err=error[i, 1],
            raw_mae=abs(error[i, 1]),
            gain=change[1] / r,
            correct=int(change[1] * r > 0),
            slope=slope,
            gx_false=abs(delta[0]),
            gx_change=change[0],
            ox_change=change[2],
            ox_error=error[i, 2],
            ox_mae=abs(error[i, 2]),
            gx_mae=abs(error[i, 0]),
            ox_delta_error=abs(delta[2]),
            gx_joint=abs(joint[0]),
            ry_joint=abs(joint[1]),
            ox_joint=abs(joint[2]),
        )


def summarize_response(tag, rows):
    for center, subset in [
        ("pure", [r for r in rows if r["x"] == 0 and r["center"] == "G"]),
        ("G", [r for r in rows if r["center"] == "G"]),
        ("O", [r for r in rows if r["center"] == "O"]),
    ]:
        for amp in ["all", 0.075, 0.15, 0.3, 0.45, "in", "out"]:
            block = [
                r
                for r in subset
                if amp == "all"
                or r["amplitude"] == amp
                or amp == "in"
                and r["amplitude"] <= 0.15
                or amp == "out"
                and r["amplitude"] > 0.15
            ]
            m = {k: np.mean([r[k] for r in block]) for k in RY_METRICS}
            for side, sign in [("pos", 1), ("neg", -1)]:
                for field in ["correct", "gain", "err"]:
                    m[side + "_" + field] = np.mean([r[field] for r in block if r["ry"] * sign > 0])
            gains = [np.mean([r["gain"] for r in part]) for part in xr.blocks(block, "x").values()]
            yield dict(tag, center=center, amplitude=amp, spread=np.std(gains), **m)


RY_METRICS = "bias abs_bias err mae raw_err raw_mae gain correct slope gx_false ox_mae gx_mae ox_delta_error gx_joint ry_joint ox_joint".split()


def synthetic():
    poses, ids = prev.grid_poses()
    truth = xr.split_pose(poses)
    off = np.r_[np.arange(255, 305), 0, np.arange(305, 355)]
    x = prev.DENSE
    np.testing.assert_allclose(truth[off, 2], x, atol=1e-8)
    curves, dense, cross, ry, near, parity = [], [], [], [], [], []
    for e in ENC:
        with np.load(OUT / "grid" / (e + "_val.npz")) as a:
            methods = a["keys"].tolist()
            val = a["y"]
        for ep in np.unique(EP):
            with np.load(OUT / "grid" / f"{e}_{ep}.npz") as a:
                assert a["keys"].tolist() == methods
                y = a["y"]
            for j, m in enumerate(methods):
                tag = dict(seed=int(ep), encoder=e, method=m)
                v = xr.split_pose(base.reconstruct(P, y[:, j], "G"))
                u = v[off]
                r = prev.signal_stats(tag, x, u)
                for name, h in [("gx", 0), ("ox", 2)]:
                    r[name + "_pos_gain"] = (u[51:, h] / x[51:]).mean()
                    r[name + "_neg_gain"] = (u[:50, h] / x[:50]).mean()
                    r[name + "_even_abs"] = abs((u[51:, h] + u[49::-1, h]) / 2 - u[50, h]).mean()
                    r[name + "_both"] = np.mean((u[51:, h] > 1) & (u[49::-1, h] < -1))
                dense.append(r)
                slopes = np.diff(u, axis=0) / np.diff(x)[:, None]
                for k, t in enumerate(x):
                    row = dict(tag, x=t)
                    for col, key in enumerate(xr.KEYS):
                        row[key] = u[k, col]
                        row[key + "_slope"] = slopes[k - 1, col] if k else np.nan
                        row[key + "_error"] = u[k, col] - truth[off[k], col]
                    curves.append(row)
                    if t > 0:
                        parity.append(
                            dict(
                                tag,
                                x=t,
                                **{key + "_gain": g for key, g in zip(xr.KEYS, (u[k] - u[-1 - k]) / (2 * t))},
                                **{
                                    key + "_even": g
                                    for key, g in zip(xr.KEYS, (u[k] + u[-1 - k]) / 2 - u[50])
                                },
                            )
                        )
                part = list(response(tag, ids, truth, v))
                cross.extend(part)
                ry.extend(summarize_response(tag, part))
                near.extend(near_rows(dict(tag, arm="dense"), truth[off], u, x == 0))
                iv = EP == ep
                for c, offset in [("O", 0), ("G", 512)]:
                    gt = xr.split_pose(OLD[c][VAL[iv]])
                    pred = xr.split_pose(base.reconstruct(P, val[np.flatnonzero(iv) + offset, j], "G"))
                    near.extend(
                        near_rows(
                            dict(tag, arm="validation_" + c),
                            gt,
                            pred,
                            nuisance=OLD["nominal"][VAL[iv], 1:].any(1),
                        )
                    )
    save("curve", curves)
    save("parity", parity)
    save("cross", cross)
    save("dense", dense)
    save("ry", ry)
    stats("dense", dense, [], list(dense[0])[4:], ["gx_mae", "ox_mae", "ry_mae"], True)
    stats(
        "ry",
        ry,
        ["center", "amplitude"],
        list(ry[0])[5:],
        ["gain", "mae", "correct", "spread", "gx_false", "ox_mae"],
    )
    near_stats("synthetic_near", near)
    for e in ENC:
        for m, old in [("A", "fixed"), ("Lsel", "selected")]:
            rows = [r for r in dense if r["method"] == m and r["encoder"] == e]
            ref = next(
                r
                for r in prev.read("dense_means")
                if r["encoder"] == e and r["regime"] == old and r["method"] == "B" and r["group"] == "dense"
            )
            for k in ["ox_mae", "ry_mae", "gx_mae"]:
                np.testing.assert_allclose(np.mean([r[k] for r in rows]), float(ref[k]), atol=1e-8)
    print("synthetic complete")


def expanded(rows):
    return rows + [dict(r, group="all") for r in rows]


def physical_stats():
    rows = read("physical")
    fields = list(rows[0])[6:]
    tests = "add tip z ry angle gx_mae ox_mae abs_lever lateral axial".split()
    stats("frames", expanded(rows), ["arm", "group"], fields, tests, True)
    counts = []
    for k, part in xr.blocks(expanded(rows), "arm", "group", "encoder", "method").items():
        row = dict(
            zip(["arm", "group", "encoder", "method"], k),
            n=len(part),
            illegal=sum(bool(r["issue"]) for r in part),
        )
        for axis in ("gx", "ox"):
            over = [float(r[axis + "_excess"]) for r in part if int(r[axis + "_over"])]
            row[axis + "_n"] = len(over)
            row[axis + "_amount"] = np.mean(over) if over else np.nan
        row["aligned_n"] = sum(int(r["aligned"]) for r in part)
        row["opposed_n"] = sum(float(r["lever"]) * float(r["gx_error"]) < 0 for r in part)
        counts.append(row)
    save("counts", counts)
    near = []
    for r in rows:
        t, u = [np.array([[float(r["gx_" + k]), 0.0, float(r["ox_" + k])]]) for k in ["required", "pred"]]
        near.extend(near_rows({k: r[k] for k in ("arm", "group", "encoder", "method", "seed")}, t, u))
    near_stats("physical_near", near)
    parts = read("factorial")
    cols = [k for k in list(parts[0])[6:] if k not in ["pure_grip", "pure_lever"]]
    # Aggregate within seed before averaging across incomplete offset sets.
    stats("factorial", expanded(parts), ["group", "axis"], cols)
    stats(
        "pure_lever",
        expanded([r for r in parts if r["axis"] == "ox"]),
        ["group"],
        ["pure_grip", "pure_lever"],
    )
    previous = {
        (r["arm"], r["group"]): r
        for r in prev.read("frames_means")
        if r["encoder"] == "current" and r["method"] == "B" and r["regime"] == "fixed"
    }
    for r in read("frames_means"):
        if r["encoder"] == "current" and r["method"] == "A":
            ref = previous[r["arm"], r["group"]]
            for k in tests:
                np.testing.assert_allclose(float(r[k]), float(ref[k]), atol=1e-7, rtol=0)
    print("physical tables", len(rows), "illegal", sum(bool(r["issue"]) for r in rows))


def motion_stats():
    rows = read("motion")
    fields = list(rows[0])[6:]
    stats("motion", expanded(rows), ["group"], fields, fields, True)
    print("motion tables", len(rows))


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#155576", "#d46926", "#36855d"]
    names = {"A": "L", "B": "Q", "Qsel": "Q selected"}

    def finish(fig, key):
        fig.tight_layout()
        fig.savefig(OUT / (key + ".png"), dpi=165)
        plt.close(fig)

    def values(key):
        return [r for r in read(key) if r["encoder"] == "current" and r["method"] in names]

    dense = values("curve")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for (m, label), color in zip(names.items(), colors):
        part = [r for r in dense if r["method"] == m]
        vals = means(part, ["x"], ["gx_error", "ox_error", "ry", "ox_slope"])
        for ax, key, title in zip(
            axes.flat,
            ["gx_error", "ox_error", "ry", "ox_slope"],
            ["Grip X error (µm)", "CAD X error (µm)", "False Ry (°)", "CAD X local slope"],
        ):
            ax.plot([float(v["x"]) for v in vals], [v[key] for v in vals], color=color, label=label)
            ax.set(title=title, xlabel="Grip X (µm)")
    axes[0, 0].legend()
    finish(fig, "dense")
    data = values("cross")
    rs = sorted(xr.RY)
    xs = sorted(xr.X)
    for center in ["G", "O"]:
        subset = [r for r in data if r["center"] == center]
        avg = means(subset, ["method", "x", "ry"], ["response", "pred", "gain", "mae", "bias"])
        lookup = {(r["method"], float(r["x"]), float(r["ry"])): r for r in avg}
        fig, axes = plt.subplots(3, 5, figsize=(15, 9), sharex=True, sharey=True)
        heat, boxes = plt.subplots(3, 2, figsize=(14, 10))
        for ax, x in zip(axes.flat, xs):
            ax.plot(rs, rs, "--", color="0.7", lw=1)
            for (m, label), color in zip(names.items(), colors):
                vals = [lookup[m, x, r]["pred"] if r else lookup[m, x, 0.15]["bias"] for r in rs]
                ax.plot(rs, vals, ".-", color=color, label=label)
            ax.set_title(f"X = {x} µm")
        axes[0, 0].legend(fontsize=8)
        fig.supxlabel("True Ry (°)")
        fig.supylabel("Predicted Ry (°)")
        finish(fig, "rotation_" + center)
        for row, (m, label) in enumerate(names.items()):
            for ax, key, limits in zip(boxes[row], ["response", "mae"], [(-0.45, 0.45), (0, 0.45)]):
                matrix = np.array([[lookup[m, x, r][key] if r else 0 for x in xs] for r in rs])
                im = ax.imshow(
                    matrix,
                    origin="lower",
                    aspect="auto",
                    cmap="RdBu_r" if key == "response" else "magma",
                    vmin=limits[0],
                    vmax=limits[1],
                )
                ax.set_xticks(range(len(xs)), xs, rotation=45, fontsize=8)
                ax.set_yticks(range(len(rs)), rs, fontsize=8)
                ax.set_title(label + "   " + key + " (°)")
                heat.colorbar(im, ax=ax)
        heat.supxlabel(center + " X (µm)")
        heat.supylabel("True Ry (°)")
        finish(heat, "heat_" + center)
    ctrl = [r for r in read("cross") if r["encoder"] == "current"]
    metrics = [
        "gain",
        "mae",
        "correct",
        "bias",
        "err",
        "gx_false",
        "ox_mae",
        "ry_joint",
        "gx_joint",
        "ox_joint",
    ]
    at_x = means(ctrl, ["method", "center", "x", "seed"], metrics)
    save("positions", means(at_x, ["method", "center", "x"], metrics))
    save("joint", means([r for r in at_x if float(r["x"]) != 0], ["method", "center"], metrics))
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
            "physical_stats",
            "motion_stats",
            "costL",
            "costQ",
            "plot",
        ],
    )
    run(parser.parse_args().stage)
