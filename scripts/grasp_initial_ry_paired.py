"""Paired supervision on the frozen spatial residual, changing TCP Ry only."""

import argparse
import csv
import json
from itertools import product
import numpy as np
import torch
import grasp_initial_ry_regularization as reg

old, base, cont, xr, P, ENC = reg.old, reg.base, reg.cont, reg.xr, reg.P, reg.ENC
OUT = reg.OUT.parent / "grasp-initial-ry-paired-supervision-v1"
REF = list("ABCDE")
ALL_REF = REF + ["L3"]
LAM = {2: 0.01, 3: 0.001, 4: 0.0001}
NEW = [f"S{s}_{k}" for k in LAM for s in range(4)]
KEYS = ALL_REF + NEW
CONTROL = REF + NEW
INDEX = [reg.KEYS.index(m) for m in ALL_REF]
SEED = 20261220
PAIRS = [("B", "A"), ("D", "B")]
for k, ref in zip(LAM, ["B", "L3", "D"]):
    a, b, c, d = [f"S{i}_{k}" for i in range(4)]
    PAIRS.extend([(d, a), (b, a), (c, a), (d, b), (d, c), (a, ref), (d, ref), (a, "A"), (d, "A")])
    if k != 2:
        PAIRS.extend([(d, "B"), (a, "B")])
    if k == 4:
        PAIRS.extend([(d, "E"), (a, "E")])


def save(name, rows):
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def read(name):
    return base.nl.read(OUT / (name + ".csv"))


@torch.no_grad()
def reproduce():
    # Preflight from archived coefficients, validation features and reconstructed poses.
    scores = {(r["encoder"], r["method"]): r for r in reg.read("scores")}
    for e in ENC:
        head = reg.Ry(e)
        y = head.predict(old.validation(e))[:, INDEX]
        with np.load(reg.OUT / f"{e}.npz") as a:
            np.testing.assert_allclose(y[:, :, 4], a["valry"][:, INDEX], atol=1e-8, rtol=0)
        for j, m in enumerate(ALL_REF):
            v = reg.select_metrics(e, m, y[:, j], [])
            for t in ["ry", "add"]:
                np.testing.assert_allclose(v[t], float(scores[e, m][t]), atol=1e-7, rtol=0)
        ep = np.unique(old.EP)[0]
        with np.load(cont.OUT / "grid" / f"{ep}.npz") as a:
            v = head.predict(a["features"][:, ENC.index(e)].copy())
        np.testing.assert_allclose(
            v[:, INDEX], np.load(reg.OUT / "grid" / f"{e}_{ep}.npy")[:, INDEX], atol=1e-8, rtol=0
        )
        del head
    rows = []
    for path in sorted((reg.OUT / "frames").glob("*.npz")):
        with np.load(path) as a:
            y = a["y"][:, INDEX]
            p = base.reconstruct(P, y, "G")
            np.testing.assert_allclose(p, a["pred"][:, INDEX], atol=1e-10, rtol=0)
            meta = json.loads(str(a["rows"]))[0]
            gt = base.reconstruct(P, a["target"][None], "G")
            vals = base.metrics(p[0], gt)
            for j, m in enumerate(ALL_REF):
                rows.append(
                    dict(
                        arm=meta["arm"],
                        seed=meta["seed"],
                        method=m,
                        mae=abs(y[0, j, 4] - a["target"][4]),
                        add=vals["add"][j],
                        tip=vals["tip"][j],
                    )
                )
    assert len(rows) == 262 * len(ALL_REF)
    fields = ["mae", "add", "tip"]
    observed = old.means(old.means(rows, ["arm", "method", "seed"], fields), ["arm", "method"], fields)
    prior = {
        (r["arm"], r["method"]): r
        for r in reg.read("frames_means")
        if r["encoder"] == "current" and r["group"] == "all"
    }
    for r in observed:
        for key in fields:
            np.testing.assert_allclose(r[key], float(prior[r["arm"], r["method"]][key]), atol=1e-7, rtol=0)
    print("A-E and L3 reproduced", len(observed))
    return observed


def contrasts():
    # Flatten a cell in background-major, rotation-minor order.
    pair = np.kron(np.eye(3), np.array([[-1.0, 0, 1]]) / np.sqrt(2))
    helmert = np.array([[-1.0, 1, 0], [-1.0, -1.0, 2]]) / np.sqrt([[2], [6]])
    return [np.eye(9), pair, np.kron(helmert, np.eye(3))]


def objective(s):
    ops = contrasts()
    enabled = [0] + [i for i in (1, 2) if s & i]
    # Each loss has unit trace per cell, independent of its contrast rank.
    return np.vstack([ops[i] / np.sqrt(len(ops[i]) * len(enabled)) for i in enabled])


def design():
    rng = np.random.default_rng(SEED)
    with np.load(cont.OUT / "design.npz") as a:
        np.testing.assert_array_equal(a["episodes"], cont.EP)
        np.testing.assert_array_equal(a["slot"], cont.SLOT)
        original = a["design"][1].reshape(48, 9, 9, 6)
    sd = abs(original).max(axis=(0, 1, 2)) * base.UNITS
    y = np.zeros((48, 9, 3, 3, 6))
    y[..., 0] = original[:, :, 0, None, None, 0] * 1e6
    ranks = rng.permutation(48)
    for j in range(9):
        for level in (0, 1):
            idx = np.flatnonzero((ranks + j) % 2 == level)
            y[idx, j, :, :, 4] = np.array([-1, 0, 1]) * (level + 1) * sd[4] / 2
            signs = np.array(list(product([-1.0, 1.0], repeat=4)))
            signs = np.vstack([signs, signs[signs.prod(1) == (-1) ** level]])
            # Full factorial plus a balanced half fraction, independently varying magnitudes.
            mag = np.roll(signs, 1, axis=1) * np.roll(signs, 2, axis=1) * rng.choice([-1, 1], 4)
            full = signs * np.where(mag > 0, 1.0, 0.5)
            single = [np.eye(4)[i] * a for i in range(4) for a in (-1, -0.5, 0.5, 1)]
            for u, v in [(2, 3), (0, 2)]:
                for a, b in product([-1, 1], repeat=2):
                    single.append(
                        (a * np.eye(4)[u] + b * np.eye(4)[v]) * (1 if a * b == (-1) ** level else 0.5)
                    )
            for b, values in enumerate([full, np.stack(single)], 1):
                for q, t in enumerate([1, 2, 3, 5]):
                    y[idx, j, b, :, t] = values[:, q, None] * sd[t]
    bg = y[:, :, 1:, 1, :].reshape(-1, 6)
    for k in [1, 2, 3, 5]:
        counts = np.unique(bg[bg[:, k] != 0, k], return_counts=True)[1]
        assert len(counts) == 4 and counts.min() == counts.max(), counts
    for u, v in [(3, 5), (1, 3)]:
        x = bg[:, u] * bg[:, v]
        assert (x < 0).sum() == (x > 0).sum() > 0
        print("product", u, v, np.unique(np.sign(x), return_counts=True))
    assert not np.diff(y[..., reg.KEEP], axis=3).any() and not np.diff(y[..., 4], axis=2).any()
    assert np.all(np.sum(y[:, :, 0, 2, 4] == sd[4], axis=0) == 24)
    assert set((y[:, :, 0, 2, 4] == sd[4]).sum(1)) == {4, 5}
    flat = y.reshape(3888, 6)
    p = base.reconstruct(P, flat, "G")
    np.testing.assert_allclose(base.check_identity(P, p)["G"], flat, rtol=0, atol=1e-9)
    assert len(set(cont.EP)) == 48 and len(set(old.EP)) == 8 and not set(old.EP) & set(cont.EP)
    for i in range(48):
        assert len(np.unique(flat[81 * i : 81 * i + 81], axis=0)) == 81
    return flat, p, sd


def plan():
    y, p, sd = design()
    cfg = dict(
        parent=str(reg.OUT),
        prior=P.tolist(),
        seed=SEED,
        train="continuous B X x zero/full/sparse backgrounds x (-a,0,a)",
        contexts=48,
        validation="8 contexts O/G x 4 classes equal; separately O/G x 3 signs and context equal. No selection.",
        sd=sd[1:].tolist(),
        encoders=ENC,
        budget="3888 shared rows; 48 Ry only linear heads; no tuning",
        fixed="continuous B linear .01 gx gy gz rx rz",
        methods=KEYS,
        lam=LAM,
        weight=240,
        unit="432 equal cells, trace one loss matrix per cell",
        objectives=[objective(i).tolist() for i in range(4)],
        primary="current S3-S0 at each lambda",
        pairs=PAIRS,
        grid="2840 old features, pure/G/O, paired and raw errors, in/out and by amplitude; 101 dense X",
        frames="five 144 / L 87 / history 31 separate, all prior measures + edge; absolute Ry <=.075, (.075,.15], >.15",
        effects="same eight + conditional 32 signed and absolute Shapley, pair and total bias vs response",
        motion="current hold and locked fivefold D for 87x255; all new and A-E, frozen commands and jitter",
        bootstrap=[cont.SEED, 20000],
        order="verify A-E, plan, train features, fit, validation/grid, archive and motion",
    )
    OUT.mkdir()
    for k in ("train", "grid", "frames", "motion"):
        (OUT / k).mkdir()
    np.savez(OUT / "design.npz", y=y, poses=p, episode=cont.EP, slot=cont.SLOT)
    (OUT / "manifest.json").write_text(json.dumps(cfg, indent=2))
    print("locked", sd[1:])


@torch.no_grad()
def train_inputs():
    _, data = base.h.raw_pool()
    probes, renderer = base.s.frozen()
    poses = np.load(OUT / "design.npz")["poses"]
    banks = [np.load(old.OUT / f"{e}.npy", mmap_mode="r") for e in ENC]
    for ep in np.unique(cont.EP):
        dst = OUT / "train" / f"{ep}.npy"
        if dst.exists():
            continue
        ii = np.flatnonzero(cont.EP == ep)
        feat = cont.Features(probes, renderer, cont.synthetic(data, ep))
        x = np.stack([feat.render(poses[i], i) for i in ii])
        assert not feat.bad and np.isfinite(x).all(), feat.bad
        # Nine central zero-background/zero-Ry rows coincide with continuous B.
        np.testing.assert_array_equal(x[1::9], np.stack([b[ii[::9]] for b in banks], axis=1))
        np.save(dst, x)
        print("train", ep, len(ii), flush=True)


def aggregate(*args):
    reg.aggregate(*args, save=save, contrasts=PAIRS, methods=KEYS)


@torch.no_grad()
def fit():
    cfg = json.loads((OUT / "manifest.json").read_text())
    assert len(NEW) * len(ENC) == 48 and not (OUT / "locked.json").exists()
    with np.load(OUT / "design.npz") as a:
        target = base.tensor(a["y"][:, 4])
    measures, quantiles = [], []
    blocks = [np.load(OUT / "train" / f"{ep}.npy", mmap_mode="r") for ep in cont.EP[::81]]
    assert len(blocks) == 48 and all(a.shape == (81, 4, 50688) for a in blocks)
    for j, e in enumerate(ENC):
        raw = base.tensor(np.concatenate([a[:, j] for a in blocks]))
        scale = raw.square().sum(1).mean().sqrt()
        z = raw.div_(scale)
        assert z.shape == (3888, 50688) and not z[1::81].any()
        for s in range(4):
            dst = OUT / f"{e}_S{s}.npz"
            if dst.exists():
                with np.load(dst) as a:
                    measures.extend(json.loads(str(a["rows"])))
                    quantiles.extend(json.loads(str(a["spec"])))
                continue
            op = objective(s)
            np.testing.assert_array_equal(op, cfg["objectives"][s])
            cov = op.T @ op
            np.testing.assert_allclose(np.trace(cov), 1)
            # Compress stacked difference rows to a square block preserving the exact quadratic form.
            factor = base.tensor(np.linalg.cholesky(cov).T * np.sqrt(cfg["weight"] / 432))
            data = (factor @ z.reshape(432, 9, -1)).reshape(3888, -1)
            label = (factor @ target.reshape(432, 9, 1)).flatten()
            gram = data @ data.T
            eig = old.spectrum(gram)
            offdiag = np.linalg.norm(cov - np.diag(cov.diagonal()))
            assert (offdiag == 0) == (s == 0)
            spec = dict(
                encoder=e,
                loss=f"S{s}",
                trace=eig.sum(),
                offdiag=offdiag,
                rank=int((eig > 1e-10).sum()),
                **dict(
                    zip(
                        ["min", "p10", "p25", "p50", "p75", "p90", "p99", "max"],
                        np.quantile(eig, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1]),
                    )
                ),
            )
            rows = []
            weights = {}
            for k, lam in LAM.items():
                m = f"S{s}_{k}"
                K = gram.clone()
                K.diagonal().add_(lam)
                alpha = torch.linalg.solve(K, label)
                theta = data.T @ alpha
                residual = (z @ theta - target).reshape(-1, 9)
                loss = np.array([np.mean((residual.cpu().numpy() @ a.T) ** 2) for a in contrasts()])
                enabled = [0] + [i for i in (1, 2) if s & i]
                np.testing.assert_allclose(
                    (data @ theta - label).square().sum().item(), 240 * loss[enabled].mean(), atol=1e-10
                )
                np.testing.assert_allclose(
                    (data.T @ (data @ theta - label) + lam * theta).norm().item(), 0, atol=1e-8
                )
                weights[m] = (theta / scale).cpu().numpy()
                rows.append(
                    dict(
                        encoder=e,
                        method=m,
                        lam=lam,
                        scale=scale.item(),
                        trace=eig.sum(),
                        df=old.df(eig, lam),
                        mae=residual.abs().mean().item(),
                        abs_mse=loss[0],
                        pair_mse=loss[1],
                        bg_mse=loss[2],
                        norm=theta.norm().item(),
                    )
                )
            np.savez(dst, **weights, eig=eig, cov=cov, rows=json.dumps(rows), spec=json.dumps([spec]))
            measures.extend(rows)
            quantiles.append(spec)
            del data, gram, K
            print(e, s, round(eig.sum(), 4), flush=True)
        del raw, z
    assert len(measures) == 48
    save("fit", measures)
    save("spectra", quantiles)
    (OUT / "locked.json").write_text(
        json.dumps(dict(keys=KEYS, selected=None, encoders=ENC, trained=NEW), indent=2)
    )


class Head:
    def __init__(self, e):
        self.e = e
        self.ref = reg.Ry(e)
        weights = {}
        for s in range(4):
            with np.load(OUT / f"{e}_S{s}.npz") as a:
                weights.update({m: a[m] for m in NEW if m in a})
        self.w = base.tensor(np.column_stack([weights[m] for m in NEW]))

    def predict(self, x):
        ref = self.ref.predict(x)[:, INDEX]
        new = (base.tensor(x) @ self.w).cpu().numpy()
        return np.concatenate((ref, reg.combine(ref[:, 1], new)), axis=1)

    def reuse(self, y, previous, names):
        # Old nonlinear-6d labels A and B are L and Q respectively.
        for i, m in [(1, "A"), (2, "B")]:
            v = previous[:, names.index(m), 4]
            np.testing.assert_allclose(y[:, i, 4], v, rtol=0, atol=1e-8)
            y[:, i, 4] = v


def frames(shard):
    reg.frames(shard, root=OUT, keys=KEYS, head_cls=Head)


def motion():
    reg.motion(
        root=OUT,
        keys=KEYS,
        methods=CONTROL,
        save=save,
        extra=("plug", "plug_deg", "plug_jitter", "plug_jitter_deg"),
    )


@torch.no_grad()
def grid():
    assert json.loads((OUT / "locked.json").read_text())["keys"] == KEYS
    target = base.labels(P, reg.TRUTH)["G"][:, 4]
    ep = np.tile(old.EP, 2)
    sign = np.where(abs(target) < 1e-8, 0, np.sign(target))
    classes = {(c, t): (np.repeat(["O", "G"], 512) == c) & (sign == t) for c in "OG" for t in (-1, 0, 1)}
    sample_weights = sum(mask / mask.sum() / 8 for mask in reg.CATEGORIES.values())
    counts = []
    for (c, t), mask in classes.items():
        sizes = [int((mask & (ep == i)).sum()) for i in np.unique(ep)]
        assert min(sizes) > 0
        counts.append(
            dict(
                center=c,
                sign=t,
                n=mask.sum(),
                contexts=len(sizes),
                n_by_context=sizes,
                historic=sample_weights[mask].sum(),
                balanced=1 / 6,
            )
        )
    save("strata", counts)
    rows = []
    details = []
    strata = []
    for j, e in enumerate(ENC):
        model = Head(e)
        val = model.predict(old.validation(e))
        np.save(OUT / "grid" / f"{e}_val.npy", val)
        for q, m in enumerate(KEYS):
            pred = val[:, q]
            err = pred[:, 4] - target
            add = base.metrics(base.reconstruct(P, pred, "G"), reg.TRUTH)["add"]
            for i in np.unique(ep):
                tag = dict(encoder=e, method=m, seed=int(i))
                for protocol, masks in [("historic", reg.CATEGORIES), ("balanced", classes)]:
                    group = []
                    for (center, t), mask in masks.items():
                        idx = mask & (ep == i)
                        stats = dict(
                            ry=np.mean(abs(err[idx])), signed=np.mean(err[idx]), add=np.mean(add[idx])
                        )
                        details.append(
                            dict(tag, protocol=protocol, center=center, category=t, n=idx.sum(), **stats)
                        )
                        group.append(list(stats.values()))
                        if protocol == "balanced":
                            strata.append(dict(tag, sign=t, **stats))
                    rows.append(dict(tag, protocol=protocol, **dict(zip(stats, np.mean(group, axis=0)))))
        for i in np.unique(ep):
            with np.load(cont.OUT / "grid" / f"{i}.npz") as a:
                assert not json.loads(str(a["bad"]))
                y = model.predict(a["features"][:, j].copy())
            np.testing.assert_allclose(
                y[:, : len(INDEX)], np.load(reg.OUT / "grid" / f"{e}_{i}.npy")[:, INDEX], atol=1e-8, rtol=0
            )
            assert not y[0].any() and np.isfinite(y).all()
            np.save(OUT / "grid" / f"{e}_{i}.npy", y)
        del model
        print("grid", e, flush=True)
    save("validation", details)
    for key, part, field in [("validation", rows, "protocol"), ("by_sign", strata, "sign")]:
        aggregate(key, part, [field], ["ry", "add", "signed"], ["ry", "add"], True)
    prior = {(r["encoder"], r["method"]): r for r in reg.read("scores")}
    for r in read("validation_means"):
        if r["method"] in ALL_REF and r["protocol"] == "historic":
            for key in ("ry", "add"):
                np.testing.assert_allclose(
                    float(r[key]), float(prior[r["encoder"], r["method"]][key]), atol=1e-7, rtol=0
                )


def synthetic():
    reg.synthetic(root=OUT, keys=KEYS, save=save, aggregate=aggregate)


def motion_stats():
    reg.motion_stats(read=read, aggregate=aggregate)


def physical_stats():
    reg.physical_stats(
        root=OUT,
        keys=KEYS,
        save=save,
        aggregate=aggregate,
        extra_metrics=("err", "edge", "y", "z", "gx", "gy", "gz", "ox_over", "ox_excess"),
        extra_effects=(
            "nonry_bias",
            "response_err",
            "response",
            "response_abs",
            "rest_bias",
            "rest_bias_abs",
            "phi_Z",
            "phi_Rx",
            "phi_Rz",
            "pair_Rx_Rz",
            "pair_Rx_Rz_abs",
            "interaction_Rx_Rz_abs",
        ),
    )
    rows = read("physical")
    for r in rows:
        t = abs(float(r["true_ry"]))
        diff = float(r["mae"]) - t
        r.update(
            band="near" if t <= 0.075 else "in" if t <= 0.15 else "out",
            before=t,
            update=abs(float(r["pred_ry"])),
            improved=int(diff < -1e-10),
            worse=int(diff > 1e-10),
            tie=int(abs(diff) <= 1e-10),
        )
    assert sum(r["arm"] == "five" and r["band"] == "near" for r in rows) == 48 * 4 * len(KEYS)
    fields = "before update err mae improved tie worse angle add tip edge abs_lever cancel".split()
    save("amplitude", rows)
    aggregate("amplitude", rows, ["arm", "band"], fields, ["mae", "add", "tip", "update", "worse"])
    previous = {(r["arm"], r["encoder"], r["group"], r["method"]): r for r in reg.read("frames_means")}
    for r in read("frames_means"):
        if r["method"] in ALL_REF:
            ref = previous[r["arm"], r["encoder"], r["group"], r["method"]]
            for field in ("mae", "add", "tip", "edge"):
                np.testing.assert_allclose(float(r[field]), float(ref[field]), atol=1e-7, rtol=0)
    print("archive baselines verified")


def report():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def lookup(name, *cols):
        return {tuple(r[k] for k in ("encoder", "method", *cols)): r for r in read(name)}

    grid = lookup("overall_means", "center")
    validation = lookup("validation_means", "protocol")
    dense = lookup("dense_means")
    phys = lookup("frames_means", "arm", "group")
    attr = lookup("effects_means", "group")
    amp = lookup("amplitude_means", "arm", "band")
    fit = lookup("fit")
    summary = []
    for e, m in product(ENC, KEYS):
        key = e, m
        g = grid[e, m, "G"]
        a = attr[e, m, "all"]
        row = dict(
            encoder=e,
            method=m,
            df=fit[key]["df"] if key in fit else "",
            historic=validation[e, m, "historic"]["ry"],
            balanced=validation[e, m, "balanced"]["ry"],
            pure=grid[e, m, "pure"]["gain"],
            gain=g["gain"],
            spread=g["spread"],
            response_mae=g["mae"],
            raw=g["raw_mae"],
            joint=g["joint_nonzero"],
            origin=grid[e, m, "O"]["gain"],
            false=dense[key]["false"],
            near=amp[e, m, "five", "near"]["mae"],
        )
        for k in (
            "pure_x_abs",
            "nonry_bias_abs",
            "rest_bias_abs",
            "response_abs",
            "response_err_abs",
            "phi_Z_abs",
            "phi_Rx_abs",
            "phi_Rz_abs",
            "pair_Rx_Rz_abs",
            "gap_abs",
        ):
            row[k] = a[k]
        for arm in ("five", "L", "history"):
            p = phys[e, m, arm, "all"]
            for k in ("mae", "add", "tip", "edge"):
                row[f"{arm}_{k}"] = p[k]
        summary.append(row)
    save("summary", summary)
    ref = {(r["encoder"], r["method"], r["group"]): r for r in reg.read("effects_means")}
    for (e, m, t), v in attr.items():
        if m in ALL_REF:
            for k in ("nonry_bias_abs", "response_err_abs", "phi_Z_abs", "pair_Rx_Rz_abs", "obs_error_abs"):
                np.testing.assert_allclose(float(v[k]), float(ref[e, m, t][k]), atol=1e-8, rtol=0)
    ref = {(r["method"], r["mode"], r["group"]): r for r in reg.read("motion_means")}
    for r in read("motion_means"):
        if r["method"] in REF:
            previous = ref[r["method"], r["mode"], r["group"]]
            for k in ("add", "tip", "tcp", "input18", "jitter"):
                np.testing.assert_allclose(float(r[k]), float(previous[k]), atol=1e-5, rtol=0)
    print("baseline attribution and motion verified")
    colors = ["#2a6795", "#ce4b23", "#198561", "#8353ab"]

    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(OUT / f"{name}.png", dpi=165)
        plt.close(fig)

    curves = {(r["encoder"], r["method"]): r for r in summary}

    def series(ax, e, x, y):
        for j, c in enumerate(colors):
            points = [curves[e, f"S{j}_{k}"] for k in LAM]
            xx = [float(r[x]) for r in points]
            yy = [float(r[y]) for r in points]
            ax.plot(xx, yy, color=c, label=f"S{j}")
            for u, v, marker in zip(xx, yy, ["o", "s", "^"]):
                ax.scatter(u, v, marker=marker, s=45, color=c)
        ax.grid(alpha=0.2)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, e in zip(axes.flat, ENC):
        series(ax, e, "nonry_bias_abs", "gain")
        ax.set_title(e)
    axes[0, 0].legend()
    fig.supxlabel("Non-Ry bias on archived subsets (°)")
    fig.supylabel("Paired gain across grip X")
    fig.suptitle("Fixed λ: circle 0.01, square 0.001, triangle 0.0001")
    finish(fig, "tradeoff")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (x, y, xl, yl) in zip(
        axes.flat,
        [
            ("false", "gain", "False Ry on dense X (°)", "Gain across grip X"),
            ("nonry_bias_abs", "response_err_abs", "Non-Ry bias (°)", "Paired response MAE (°)"),
            ("near", "five_mae", "Near-zero Ry MAE (°)", "Overall Ry MAE (°)"),
            ("five_add", "five_tip", "CAD ADD (µm)", "Insertion tip (µm)"),
        ],
    ):
        series(ax, "current", x, y)
        ax.set(xlabel=xl, ylabel=yl)
    axes[0, 0].legend()
    fig.suptitle("current   |   circle 0.01, square 0.001, triangle 0.0001")
    finish(fig, "current")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for j, c in enumerate(colors):
        with np.load(OUT / f"current_S{j}.npz") as a:
            eig = a["eig"][::-1]
        axes[0].semilogy(
            np.arange(1, len(eig) + 1), np.where(eig > 1e-10, eig, np.nan), label=f"S{j}", color=c
        )
        axes[1].semilogx(
            list(LAM.values()), [float(curves["current", f"S{j}_{k}"]["df"]) for k in LAM], "o-", color=c
        )
    axes[0].set(xlabel="Rank", ylabel="Weighted Gram eigenvalue")
    axes[0].legend()
    axes[1].set(xlabel="λ", ylabel="Effective degrees of freedom")
    finish(fig, "spectrum")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=[
            "reproduce",
            "plan",
            "train_inputs",
            "fit",
            "grid",
            "synthetic",
            "frames",
            "motion",
            "physical_stats",
            "motion_stats",
            "report",
        ],
    )
    parser.add_argument("--shard", type=int, choices=range(4))
    args = parser.parse_args()
    if args.stage == "frames":
        base.old.kit(frames, args.shard)
    elif args.stage in ("train_inputs", "motion"):
        base.old.kit(globals()[args.stage])
    else:
        globals()[args.stage]()


if __name__ == "__main__":
    main()
