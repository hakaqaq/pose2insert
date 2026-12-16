"""Single-coordinate residual experiment on the frozen paired feature bank."""

import argparse
import csv
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn
import grasp_initial_ry_paired as paired

reg, old, base, cont, xr, P, ENC = (
    paired.reg,
    paired.old,
    paired.base,
    paired.cont,
    paired.xr,
    paired.P,
    paired.ENC,
)
OUT = paired.OUT.parent / "grasp-initial-ry-neural-decoder-v1"
SEEDS = (71, 72, 73)
METHODS = ("N0", "N1", "N2", "N3")
RIDGE = [f"S{s}_{k}" for k in (2, 3, 4) for s in (0, 2)]
REF = paired.ALL_REF + RIDGE
INDEX = [paired.KEYS.index(m) for m in REF]
FROZEN = ["B", "C", *RIDGE]
FINAL = [f"{m}_{i}" for m in METHODS for i in SEEDS]
KEYS = REF + FINAL + ["best_" + m for m in FINAL]
PAIRS = [("N1", "N0"), ("N3", "N2"), ("N2", "N0"), ("N3", "N1")]
EPOCHS = 120
N_PARAMS = 128 * 8 + 396 * 8 * 32 + 32


def save(name, rows):
    with (OUT / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def read(name):
    return base.nl.read(OUT / (name + ".csv"))


def fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


class Residual(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.token = nn.Linear(128, 8, bias=False)
        self.spatial = nn.Linear(3168, 32, bias=False)
        self.out = nn.Linear(32, 1, bias=False)
        nn.init.zeros_(self.out.weight)
        self.act = nn.SiLU() if m in ("N1", "N3") else nn.Identity()

    def forward(self, x, stats=None):
        h = self.token(x.reshape(-1, 396, 128))
        a = self.act(h)
        b = self.spatial(a.flatten(1))
        v = self.act(b)
        if stats is not None:
            for k, t in zip(("pre1", "post1", "pre2", "post2"), (h, a, b, v)):
                stats[k + "_mean"] = t.mean()
                stats[k + "_sd"] = t.std(unbiased=False)
                stats[k + "_abs1"] = (t.abs() > 1).float().mean()
        return self.out(v).flatten()


def terms(err, helmert):
    cell = err.reshape(-1, 3, 3)
    return cell.square().mean(), (helmert @ cell).square().mean()


def weights():
    target = base.labels(P, reg.TRUTH)["G"][:, 4]
    ep = np.tile(old.EP, 2)
    center = np.repeat(["O", "G"], 512)
    sign = np.where(abs(target) < 1e-8, 0, np.sign(target))

    def equal(masks):
        assert all(x.any() for x in masks)
        return sum(x / x.sum() for x in masks) / len(masks)

    result = {"historic": equal(list(reg.CATEGORIES.values()))}
    for i, t in enumerate(["neg", "zero", "pos"]):
        result[t] = equal([(ep == j) & (center == c) & (sign == i - 1) for c in "OG" for j in np.unique(ep)])
    result["balanced"] = (result["neg"] + result["zero"] + result["pos"]) / 3
    return target, result


def val_metrics(y):
    target, w = weights()
    err = y[:, 4] - target
    add = base.metrics(base.reconstruct(P, y, "G"), reg.TRUTH)["add"]
    return {
        f"{k}_{q}": float(v @ u)
        for k, v in w.items()
        for q, u in [("mae", abs(err)), ("add", add), ("signed", err)]
    }


@torch.no_grad()
def plan():
    fp32()
    source = json.loads((paired.OUT / "manifest.json").read_text())
    assert source["prior"] == P.tolist() and source["encoders"] == list(ENC)
    with np.load(paired.OUT / "design.npz") as a:
        np.testing.assert_array_equal(a["episode"], cont.EP)
        np.testing.assert_array_equal(a["slot"], cont.SLOT)
        y = a["y"]
        np.testing.assert_allclose(base.labels(P, a["poses"])["G"], y, atol=1e-9, rtol=0)
    assert len(set(cont.EP)) == 48 and len(set(old.EP)) == 8 and not set(cont.EP) & set(old.EP)
    assert len(y) == 3888 and not np.diff(y.reshape(432, 3, 3, 6)[:, :, :, reg.KEEP], axis=2).any()
    assert not np.diff(y[:, 4].reshape(432, 3, 3), axis=1).any()
    val = {(r["encoder"], r["method"], r["protocol"]): r for r in paired.read("validation_means")}
    rows = []
    for e in ENC:
        head = paired.Head(e)
        with np.load(cont.OUT / "locked.npz") as src:
            np.testing.assert_array_equal(head.ref.fixed.cpu().numpy(), src[e + "_B_fixed"])
        v = head.predict(old.validation(e))
        ref = np.load(paired.OUT / "grid" / f"{e}_val.npy")
        np.testing.assert_allclose(v[:, INDEX], ref[:, INDEX], rtol=0, atol=1e-8)
        for m, j in zip(REF, INDEX):
            metrics = val_metrics(v[:, j])
            for k in ("historic", "balanced"):
                for t, q in [("mae", "ry"), ("add", "add")]:
                    np.testing.assert_allclose(
                        metrics[k + "_" + t], float(val[e, m, k][q]), atol=1e-7, rtol=0
                    )
            rows.append(dict(encoder=e, method=m, **metrics))
        del head
    cfg = dict(
        parent=str(paired.OUT),
        prior=P.tolist(),
        train="paired 48 x 9 x 3 x 3, unchanged, no rendering",
        encoders=ENC,
        seeds=SEEDS,
        models=METHODS,
        refs=REF,
        keys=KEYS,
        epochs=120,
        updates=2160,
        cells_per_batch=24,
        optimizer="AdamW .001 wd .0001 default betas/eps, CUDA FP32, no AMP or TF32",
        architecture="bias-free shared 128->8 / 396*8->32 / 32->1, final weight zero, Identity N0,N2 or SiLU N1,N3",
        parameter_count=N_PARAMS,
        scales="training element RMS per encoder, shared target RMS in degrees, FP64 continuous B unchanged",
        objectives="N0,N1: mean S0; N2,N3: mean S2 with orthonormal background contrasts on total prediction",
        primary="current N3-N2 final epoch 120 five-offset ADD",
        comparisons=PAIRS,
        interaction="(N3-N2)-(N1-N0)",
        best="per trained head min balanced validation Ry MAE, first tie, secondary only",
        validation="OG x 512, historic 4 categories, balanced sign x center x context",
        synthetic="2840 cached only after lock; G/O pure, positions, dense, scaling 0.5/2, gradient",
        physical="five 144 / L 87 / history 31, same 32 subsets, <=.075 deg and +1mm",
        control="current all finals + B,C,S0/S2 all lambdas, 87x255 hold and OOF D",
        stats="offsets within seed, then average metrics over 3 inits, then base seed or context",
        bootstrap=[cont.SEED, 20000],
        cost="current 1 cold, 5 warmup, 50 timed; CAD, encoder, B, residual",
    )
    OUT.mkdir()
    for d in ("runs", "grid", "frames", "motion"):
        (OUT / d).mkdir()
    orders = np.stack(
        [np.stack([rng.permutation(432) for _ in range(EPOCHS)]) for rng in map(np.random.default_rng, SEEDS)]
    )
    np.save(OUT / "orders.npy", orders.reshape(3, 120, 18, 24))
    save("reproduction", rows)
    (OUT / "manifest.json").write_text(json.dumps(cfg, indent=2))
    print("locked plan; baseline checks", len(rows))


def dataset(e):
    j = ENC.index(e)
    x = np.concatenate(
        [np.load(paired.OUT / "train" / f"{ep}.npy", mmap_mode="r")[:, j] for ep in cont.EP[::81]]
    )
    np.testing.assert_array_equal(x[1::9], np.load(old.OUT / f"{e}.npy", mmap_mode="r")[::9])
    with np.load(paired.OUT / "design.npz") as a:
        y = base.tensor(a["y"][:, 4])
    with np.load(cont.OUT / "locked.npz") as a:
        linear = base.tensor(a[e + "_B_fixed"])
    raw = torch.as_tensor(x, device="cuda")
    assert raw.dtype == torch.float32 and raw.shape == (3888, 50688)
    tx = raw.double()
    sx = tx.square().mean().sqrt().item()
    sy = y.square().mean().sqrt().item()
    by = (tx @ linear)[:, 4]
    del tx
    val = base.tensor(old.validation(e))
    bval = (val @ linear).cpu().numpy()
    residual = (by - y) / sy
    err32 = residual.float()
    cast = (sy * (err32.double() - residual)).abs().max().item()
    h = (
        torch.tensor([[-1, 1, 0], [-1, -1, 2]], device="cuda", dtype=torch.float32)
        / torch.tensor([[2], [6]], device="cuda").sqrt()
    )
    # Original total mass 240 divided out to get the data mean used by AdamW.
    for s in (0, 2):
        op = base.tensor(paired.objective(s))
        v = (err32.double().view(432, 9) @ op.T).square().sum(1).mean()
        a, b = terms(err32, h)
        loss = a if s == 0 else (a + b) / 2
        torch.testing.assert_close(loss.double(), v, rtol=1e-6, atol=1e-8)
    return raw.div_(sx), err32, h, val.float() / sx, bval, sx, sy, cast


def run(e, m, i, data, order, start):
    x, err, h, v, baseline, sx, sy, cast = data
    dst = OUT / "runs" / f"{e}_{m}_{i}.pt"
    if dst.exists():
        return torch.load(dst, map_location="cpu", weights_only=True)["info"]
    net = Residual(m).cuda()
    net.load_state_dict(start)
    assert sum(t.numel() for t in net.parameters()) == N_PARAMS
    for k, t in net.state_dict().items():
        assert torch.equal(t.cpu(), start[k])
    with torch.no_grad():
        assert not net(x).any() and not net(v).any()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    last = dst.with_suffix(".resume")
    logs = []
    best = None
    best_value = float("inf")
    elapsed = 0.0
    if last.exists():
        c = torch.load(last, weights_only=True)
        net.load_state_dict(c["model"])
        opt.load_state_dict(c["optimizer"])
        logs, best, best_value, elapsed = c["logs"], c["best"], c["best_value"], c["elapsed"]
    params = list(net.parameters())
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    begin = perf_counter()
    for epoch in range(len(logs), EPOCHS):
        net.train()
        prior = [p.detach().clone() for p in params]
        grads = []
        for idx in order[epoch]:
            opt.zero_grad(set_to_none=True)
            f = x.view(432, 9, 50688).index_select(0, idx).reshape(-1, 50688)
            r = err.view(432, 9).index_select(0, idx).flatten() + net(f)
            a, b = terms(r, h)
            loss = a if m in ("N0", "N1") else (a + b) * 0.5
            loss.backward()
            grads.append(torch.stack([p.grad.norm() for p in params]))
            opt.step()
        net.eval()
        with torch.no_grad():
            stats = {}
            z = net(x, stats)
            r = z + err
            a, b = terms(r, h)
            stats.update(
                abs_mse=a, bg_mse=b, train_mae=r.abs().mean() * sy, train_residual=z.abs().mean() * sy
            )
            for j, g in enumerate(torch.stack(grads).mean(0)):
                stats[f"grad{j}"] = g
                stats[f"change{j}"] = (params[j] - prior[j]).norm()
                stats[f"norm{j}"] = params[j].norm()
            vals = torch.stack(list(stats.values())).cpu().tolist()
            assert np.isfinite(vals).all()
            val = baseline.copy()
            residual = net(v).double().cpu().numpy() * sy
            val[:, 4] += residual
            metrics = val_metrics(val)
            item = dict(
                encoder=e,
                method=m,
                init=i,
                epoch=epoch + 1,
                **dict(zip(stats, vals)),
                **metrics,
                val_residual=abs(residual).mean(),
            )
            item["gap"] = item["balanced_mae"] - item["train_mae"]
            logs.append(item)
            if metrics["balanced_mae"] < best_value:
                best_value = metrics["balanced_mae"]
                best = {k: t.cpu().clone() for k, t in net.state_dict().items()}
        tmp = last.with_suffix(".tmp")
        torch.save(
            dict(
                model=net.state_dict(),
                optimizer=opt.state_dict(),
                logs=logs,
                best=best,
                best_value=best_value,
                elapsed=elapsed + perf_counter() - begin,
            ),
            tmp,
        )
        tmp.replace(last)
    assert all(int(opt.state[p]["step"]) == 2160 for p in params)
    assert not net(torch.zeros(1, 50688, device="cuda")).detach().any()
    torch.cuda.synchronize()
    info = dict(
        encoder=e,
        method=m,
        init=i,
        sx=sx,
        sy=sy,
        cast_deg=cast,
        seconds=elapsed + perf_counter() - begin,
        peak_MB=torch.cuda.max_memory_allocated() / 1e6,
        best_epoch=min(logs, key=lambda t: t["balanced_mae"])["epoch"],
        updates=2160,
    )
    state = {k: t.cpu() for k, t in net.state_dict().items()}
    torch.save(dict(weights=state, sx=sx, sy=sy, info=info), tmp)
    tmp.replace(dst)
    torch.save(dict(weights=best, sx=sx, sy=sy, info=info), dst.with_suffix(".best"))
    save("runs/" + dst.stem, logs)
    last.unlink()
    print(e, m, i, round(info["seconds"], 2), flush=True)
    return info


def train():
    fp32()
    assert (
        not (OUT / "locked.json").exists()
        and json.loads((OUT / "manifest.json").read_text())["updates"] == 2160
    )
    order = torch.as_tensor(np.load(OUT / "orders.npy"), device="cuda")
    assert (order.reshape(-1, 432).sort(1).values == torch.arange(432, device="cuda")).all()
    info = []
    logs = []
    for e in ENC:
        data = dataset(e)
        for j, i in enumerate(SEEDS):
            torch.manual_seed(i)
            start = Residual("N0").state_dict()
            for m in METHODS:
                item = run(e, m, i, data, order[j], start)
                path = OUT / "runs" / f"{e}_{m}_{i}.pt"
                item["bytes"] = path.stat().st_size
                info.append(item)
                logs.extend(read("runs/" + path.stem))
        del data
    assert len(info) == 48 and len(logs) == 5760
    save("training", info)
    save("epochs", logs)
    (OUT / "locked.json").write_text(json.dumps(info, indent=2))
    print("48 LOCKED", flush=True)


def ensure_locked():
    cfg = json.loads((OUT / "locked.json").read_text())
    assert len(cfg) == 48 and all(r["updates"] == 2160 for r in cfg)
    fp32()


def load_net(e, m):
    best = m.startswith("best_")
    stem = m.removeprefix("best_")
    path = OUT / "runs" / (e + "_" + stem + (".best" if best else ".pt"))
    data = torch.load(path, map_location="cpu", weights_only=True)
    net = Residual(stem[:2])
    net.load_state_dict(data["weights"])
    return net.eval().requires_grad_(False).cuda(), data["sx"], data["sy"]


class Head:
    def __init__(self, e):
        ensure_locked()
        self.e = e
        self.ref = paired.Head(e)
        self.nets = []
        for m in KEYS[len(REF) :]:
            net, sx, sy = load_net(e, m)
            if self.nets:
                assert (self.sx, self.sy) == (sx, sy)
            self.sx, self.sy = sx, sy
            self.nets.append(net)

    @torch.no_grad()
    def predict(self, x):
        ref = self.ref.predict(x)[:, INDEX]
        t = torch.as_tensor(x, dtype=torch.float32, device="cuda") / self.sx
        delta = torch.stack([net(t) for net in self.nets], 1).double().cpu().numpy() * self.sy
        pred = reg.combine(ref[:, 1], ref[:, 1, 4:5] + delta)
        y = np.concatenate([ref, pred], axis=1)
        assert np.isfinite(y).all() and (y[:, :, reg.KEEP] == y[:, 1:2, reg.KEEP]).all()
        return y

    def reuse(self, y, previous, names):
        self.ref.reuse(y, previous, names)


def frames(shard):
    ensure_locked()
    reg.frames(shard, root=OUT, keys=KEYS, head_cls=Head)


def motion():
    ensure_locked()
    reg.motion(
        root=OUT,
        keys=KEYS,
        methods=["A", *FROZEN, *FINAL],  # Keep the historical Actor batch prefix A,B,C for replay.
        save=save,
        extra=("plug", "plug_deg", "plug_jitter", "plug_jitter_deg"),
    )


def grid():
    ensure_locked()
    logs = {(r["encoder"], r["method"], r["init"], int(r["epoch"])): r for r in read("epochs")}
    info = {(r["encoder"], r["method"], r["init"]): r for r in read("training")}
    target, w = weights()
    rows = []
    scale = []
    local = []
    mp = []
    _, ids = cont.grid_poses()
    lookup = {k: i for i, k in enumerate(ids)}
    for j, e in enumerate(ENC):
        head = Head(e)
        y = head.predict(old.validation(e))
        np.save(OUT / "grid" / f"{e}_val.npy", y)
        for q, m in enumerate(KEYS):
            if m not in REF:
                model, seed = m.removeprefix("best_").split("_")
                epoch = int(info[e, model, seed]["best_epoch"]) if m.startswith("best") else EPOCHS
                actual = val_metrics(y[:, q])
                for k, v in actual.items():
                    np.testing.assert_allclose(v, float(logs[e, model, seed, epoch][k]), atol=1e-7, rtol=0)
            add = base.metrics(base.reconstruct(P, y[:, q], "G"), reg.TRUTH)["add"]
            for ep in np.unique(old.EP):
                mask = np.tile(old.EP, 2) == ep
                stats = {}
                for name, wt in w.items():
                    weights_ep = wt[mask] / wt[mask].sum()
                    stats[name + "_mae"] = weights_ep @ abs(y[mask, q, 4] - target[mask])
                    stats[name + "_add"] = weights_ep @ add[mask]
                rows.append(dict(encoder=e, method=m, seed=int(ep), **stats))
        for ep in np.unique(old.EP):
            with np.load(cont.OUT / "grid" / f"{ep}.npz") as src:
                assert not json.loads(str(src["bad"]))
                x = src["features"][:, j].copy()
            assert x.shape == (355, 50688) and not x[0].any()
            y = head.predict(x)
            assert not y[0].any()
            ref = np.load(paired.OUT / "grid" / f"{e}_{ep}.npy")[:, INDEX]
            np.testing.assert_allclose(y[:, : len(REF)], ref, atol=1e-8, rtol=0)
            np.save(OUT / "grid" / f"{e}_{ep}.npy", y)
            maps = []
            for net, m in zip(head.nets, FINAL):
                t = (torch.as_tensor(x, device="cuda") / head.sx).requires_grad_(True)
                v = net(t) * head.sy
                grad = torch.autograd.grad(v.sum(), t)[0].reshape(-1, 396, 128).norm(dim=2) / head.sx
                maps.append(grad.mean(0).cpu().numpy())
                with torch.no_grad():
                    stats = dict(encoder=e, method=m, seed=int(ep), residual=v.abs().mean().item())
                    for factor, k in [(0.5, "half"), (2.0, "twice")]:
                        diff = (net(t * factor) * head.sy - factor * v).abs()
                        stats[k] = diff.mean().item()
                        stats[k + "_rel"] = float(diff.sum() / (factor * v.abs().sum()))
                    scale.append(stats)
            mp.append(np.stack(maps))
            for (pos, r, c), i in lookup.items():
                if r <= 0:
                    continue
                zero = y[lookup[pos, 0, "G"], :, 4]
                plus = y[i, :, 4] - zero
                minus = y[lookup[pos, -r, c], :, 4] - zero
                for q, m in enumerate(KEYS):
                    local.append(
                        dict(
                            encoder=e,
                            method=m,
                            seed=int(ep),
                            center=c,
                            x=pos,
                            amplitude=r,
                            slope=(plus[q] - minus[q]) / (2 * r),
                            even=(plus[q] + minus[q]) / 2,
                            asymmetry=abs(plus[q] + minus[q]) / 2,
                        )
                    )
        print(e, "grid", flush=True)
        del head
    np.savez(
        OUT / "gradients.npz",
        maps=np.stack(mp).reshape(4, 8, 12, 396),
        methods=FINAL,
        encoders=ENC,
        episodes=np.unique(old.EP),
    )
    save("local", local)
    save("homogeneity", scale)
    save("validation", rows)


def pooled(method):
    return method.rsplit("_", 1)[0] if method.endswith(("_71", "_72", "_73")) else method


def aggregate(name, rows, groups, fields, tests=(), compare_enc=False):
    # Aggregate metrics, never ensemble model outputs. One vote per independent seed/context.
    keys = [*groups, "encoder", "method"]
    units = old.means(rows, [*keys, "seed"], fields)
    collapsed = old.means(
        [dict(r, method=pooled(r["method"])) for r in units if r["method"] not in REF],
        [*keys, "seed"],
        fields,
    )
    assert all(r["n"] == 3 for r in collapsed)
    units.extend(collapsed)
    save(name + "_units", units)
    save(name + "_means", old.means(units, keys, fields))
    if not tests:
        return
    pairs = []
    ci = []
    for tag, block in xr.blocks(units, *groups).items():
        values = {
            k: {r["seed"]: np.array([r[t] for t in tests]) for r in part}
            for k, part in xr.blocks(block, "encoder", "method").items()
        }

        def compare(e, label, items):
            if not all(k in values for k in items):
                return
            series = [values[k] for k in items]
            ids = sorted(series[0])
            assert all(sorted(a) == ids for a in series)
            delta = np.stack([sum(sign * s[i] for sign, s in zip([1, -1, -1, 1], series)) for i in ids])
            meta = dict(zip(groups, tag), encoder=e, contrast=label)
            pairs.extend(dict(meta, seed=i, **dict(zip(tests, v))) for i, v in zip(ids, delta))
            for k, u in zip(tests, delta.T):
                a = u[np.isfinite(u)]
                if not len(a):
                    continue
                lo, hi = np.percentile(cont.bootstrap(len(a)) @ a, [2.5, 97.5])
                ci.append(
                    dict(
                        meta,
                        metric=k,
                        n=len(a),
                        lower=sum(a < 0),
                        tie=sum(a == 0),
                        higher=sum(a > 0),
                        mean=a.mean(),
                        median=np.median(a),
                        lo=lo,
                        hi=hi,
                    )
                )

        for e in sorted({k[0] for k in values}):
            for prefix, suffix in [("", ""), ("best_", "")] + [("", f"_{s}") for s in SEEDS]:
                for a, b in PAIRS:
                    aa, bb = prefix + a + suffix, prefix + b + suffix
                    compare(e, aa + "-" + bb, [(e, aa), (e, bb)])
                compare(
                    e,
                    prefix + "interaction" + suffix,
                    [(e, prefix + m + suffix) for m in ("N3", "N2", "N1", "N0")],
                )
            for m in METHODS:
                if e == "current":
                    for ref in FROZEN:
                        compare(e, m + "-" + ref, [(e, m), (e, ref)])
                    compare(e, "best_" + m + "-" + m, [(e, "best_" + m), (e, m)])
                elif compare_enc:
                    compare(e, "current-" + e + "_" + m, [("current", m), (e, m)])
    if pairs:
        save(name + "_pairs", pairs)
        save(name + "_ci", ci)


def synthetic():
    ensure_locked()
    reg.synthetic(root=OUT, keys=KEYS, save=save, aggregate=aggregate)
    for name, groups, fields, tests in [
        ("local", ["center", "x", "amplitude"], ["slope", "even", "asymmetry"], []),
        ("homogeneity", [], ["residual", "half", "half_rel", "twice", "twice_rel"], []),
        (
            "validation",
            [],
            list(read("validation")[0])[3:],
            ["historic_mae", "balanced_mae", "balanced_add", "zero_mae"],
        ),
    ]:
        aggregate(name, read(name), groups, fields, tests)
    r = read("local")
    aggregate("symmetry", r, ["center", "amplitude"], ["slope", "even", "asymmetry"])
    print("synthetic done")


def motion_stats():
    ensure_locked()
    reg.motion_stats(read=read, aggregate=aggregate)
    historical = {(r["group"], r["mode"], r["method"]): r for r in paired.read("motion_means")}
    for r in read("motion_means"):
        if r["method"] not in FROZEN:
            continue
        prior = historical[r["group"], r["mode"], r["method"]]
        for k in ("add", "tip", "angle", "input18", "plug", "tcp", "tcp_deg", "jitter", "jitter_deg"):
            np.testing.assert_allclose(float(r[k]), float(prior[k]), atol=1e-5, rtol=0)
    print("hold + D references verified")


def physical_stats():
    ensure_locked()
    reg.physical_stats(
        root=OUT,
        keys=KEYS,
        save=save,
        aggregate=aggregate,
        extra_metrics=("err", "edge", "y", "z", "gx", "gy", "gz", "ox_over", "ox_excess"),
        extra_effects=(
            "nonry_bias",
            "response",
            "response_abs",
            "response_err",
            "rest_bias_abs",
            "pair_Rx_Rz_abs",
            "interaction_Rx_Rz_abs",
        ),
    )
    rows = read("physical")
    near = []
    for r in rows:
        t = abs(float(r["true_ry"]))
        if t <= 0.075:
            d = float(r["mae"]) - t
            near.append(
                dict(
                    r,
                    before=t,
                    update=abs(float(r["pred_ry"])),
                    improved=int(d < -1e-10),
                    worse=int(d > 1e-10),
                    tie=int(abs(d) <= 1e-10),
                )
            )
    oldset = {
        (r["group"], r["seed"])
        for r in paired.read("amplitude")
        if r["arm"] == "five" and r["band"] == "near"
    }
    sets = xr.blocks([r for r in near if r["arm"] == "five"], "encoder", "method")
    assert len(sets) == len(KEYS) * 4 and all(
        len(r) == 48 and {(v["group"], v["seed"]) for v in r} == oldset for r in sets.values()
    )
    save("small_ry", near)
    aggregate(
        "small_ry",
        near,
        ["arm"],
        "before update mae err improved tie worse add tip angle".split(),
        ["mae", "worse", "add", "tip"],
        True,
    )
    for name, group, fields in [
        ("frames_means", ["arm", "group"], "mae angle add tip edge abs_lever cancel"),
        (
            "effects_means",
            ["group"],
            "response_err_abs nonry_bias_abs phi_Z_abs phi_Rx_abs phi_Rz_abs pair_Rx_Rz_abs",
        ),
    ]:

        def key(row):
            return tuple(row[k] for k in ["encoder", "method", *group])

        previous = {key(r): r for r in paired.read(name)}
        for r in read(name):
            if r["method"] not in REF:
                continue
            for k in fields.split():
                np.testing.assert_allclose(float(r[k]), float(previous[key(r)][k]), atol=1e-7, rtol=0)
    print("archived pose and attribution references verified")


@torch.no_grad()
def cost():
    ensure_locked()
    probes, renderer = base.s.frozen()
    _, _, _, name, a = next(cont.iter_frames(0))
    with np.load(OUT / "frames" / name) as archive:
        expected = archive["y"][0]
    with np.load(cont.OUT / "locked.npz") as z:
        coef = base.tensor(z["current_B_fixed"])
    nets = {k: load_net("current", k) for k in FINAL}
    rows = []
    # CPU rendering and frozen two-view encoding are shared. Time each synchronous GPU branch separately.
    for i in range(56):
        d = xr.LOCAL.prev.inputs(a)
        rgb = d["images"]
        t0 = perf_counter()
        ref = xr.LOCAL.render(renderer, P, d, "prior", {})
        assert ref is not None
        t1 = perf_counter()
        d["images"] = torch.from_numpy(ref)
        frame = base.s.Frame(probes["current"][0], d)
        prior = xr.LOCAL.spatial(frame.m)
        x = xr.LOCAL.spatial(frame.encode(rgb)) - prior
        t2 = perf_counter()
        tx = torch.as_tensor(x, device="cuda", dtype=torch.float32)
        b = tx.double() @ coef
        torch.cuda.synchronize()
        t3 = perf_counter()
        if i == 0:
            zero = xr.LOCAL.spatial(frame.encode(d["images"])) - prior
            assert not zero.any() and not (base.tensor(zero) @ coef).any()
        for key, (net, sx, sy) in nets.items():
            start = perf_counter()
            delta = net(tx / sx).double() * sy
            y = b.clone()
            y[4] += delta[0]
            pred = y.cpu().numpy()
            end = perf_counter()
            np.testing.assert_allclose(pred, expected[KEYS.index(key)], rtol=0, atol=1e-8)
            if i == 0:
                assert not net(torch.as_tensor(zero, device="cuda") / sx).any()
            rows.append(
                dict(
                    method=key[:2],
                    init=key[-2:],
                    stage="cold" if i == 0 else "warm" if i <= 5 else "steady",
                    index=i,
                    cad_ms=(t1 - t0) * 1000,
                    encoder_ms=(t2 - t1) * 1000,
                    linear_ms=(t3 - t2) * 1000,
                    branch_ms=(end - start) * 1000,
                    read_ms=(end - start + t3 - t2) * 1000,
                )
            )
    save("cost", rows)
    save(
        "cost_means",
        old.means(rows, ["method", "stage"], ["cad_ms", "encoder_ms", "linear_ms", "branch_ms", "read_ms"]),
    )
    print("zero RGB difference and single-frame readouts verified")


def learning():
    """Report optimization, spatial sensitivity and numerical checks without using physical data."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = read("epochs")
    info = read("training")
    groups = xr.blocks(epochs, "encoder", "method", "init")
    assert len(groups) == 48
    for r in info:
        logs = groups[r["encoder"], r["method"], r["init"]]
        assert [int(k["epoch"]) for k in logs] == list(range(1, 121))
        assert min(logs, key=lambda k: float(k["balanced_mae"]))["epoch"] == r["best_epoch"]
    fields = list(epochs[0])[4:]
    means = old.means(epochs, ["encoder", "method", "epoch"], fields)
    save("learning", means)
    save(
        "cost_training",
        old.means(info, ["encoder", "method"], ["seconds", "peak_MB", "cast_deg", "best_epoch", "bytes"]),
    )
    colors = ["#245593", "#ce552f", "#21806e", "#783998"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, field, title in zip(
        axes.flat,
        ["train_mae", "balanced_mae", "balanced_add", "bg_mse", "zero_mae", "pre2_sd"],
        [
            "Training MAE (°)",
            "Balanced validation MAE (°)",
            "Validation ADD (µm)",
            "Background MSE (normalized)",
            "Zero Ry MAE (°)",
            "Pre-activation SD, layer 2",
        ],
    ):
        for m, color in zip(METHODS, colors):
            a = np.array([[float(t[field]) for t in groups["current", m, str(s)]] for s in SEEDS])
            ax.plot(range(1, 121), a.mean(0), label=m, color=color)
            ax.fill_between(range(1, 121), a.min(0), a.max(0), color=color, alpha=0.1)
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.suptitle("current   /   mean and range across three initializations")
    fig.tight_layout()
    fig.savefig(OUT / "learning.png", dpi=165)
    plt.close(fig)
    with np.load(OUT / "gradients.npz") as a:
        per = a["maps"].reshape(4, 8, 4, 3, 2, 11, 18)
    heat = per.mean(axis=(1, 3))
    summary = []
    for i, e in enumerate(ENC):
        for j, m in enumerate(METHODS):
            v = heat[i, j].flatten()
            summary.append(
                dict(
                    encoder=e,
                    method=m,
                    mean=v.mean(),
                    side0=v[:198].sum() / v.sum(),
                    top40=np.sort(v)[-40:].sum() / v.sum(),
                    peak=int(v.argmax()),
                )
            )
    save("sensitivity", summary)
    fig, axes = plt.subplots(4, 2, figsize=(9, 10), layout="constrained")
    for j, m in enumerate(METHODS):
        for side, ax in enumerate(axes[j]):
            im = ax.imshow(heat[0, j, side], cmap="viridis", vmin=0, vmax=heat[0].max())
            ax.set_title(f"{m}   /   side {side}")
    fig.colorbar(im, ax=axes, label="Mean gradient norm, residual Ry (°) vs raw token")
    fig.savefig(OUT / "sensitivity.png", dpi=155)
    plt.close(fig)
    print("learning and gradients verified")


def report():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def lookup(name, *fields):
        return {tuple(r[k] for k in ("encoder", "method", *fields)): r for r in read(name)}

    v = lookup("validation_means")
    g = lookup("overall_means", "center")
    d = lookup("dense_means")
    p = lookup("frames_means", "arm", "group")
    a = lookup("effects_means", "group")
    near = lookup("small_ry_means", "arm")
    dist = read("distribution")
    dist += old.means(
        [dict(r, method=pooled(r["method"])) for r in dist if r["method"] not in REF],
        ["encoder", "method", "arm", "group"],
        ["rmse", "p95", "ox_n", "ox_amount", "illegal"],
    )
    save("distribution_all", dist)
    rows = []
    for e, m in v:
        tag = e, m
        stat = dict(
            encoder=e,
            method=m,
            validation=v[tag]["balanced_mae"],
            pure=g[e, m, "pure"]["gain"],
            gain=g[e, m, "G"]["gain"],
            origin_gain=g[e, m, "O"]["gain"],
            false=d[tag]["false"],
            near=near[e, m, "five"]["mae"],
        )
        for k in (
            "response_abs",
            "response_err_abs",
            "nonry_bias_abs",
            "phi_Z_abs",
            "phi_Rx_abs",
            "phi_Rz_abs",
            "pair_Rx_Rz_abs",
            "gap_abs",
        ):
            stat[k] = a[e, m, "all"][k]
        for arm in ("five", "L", "history"):
            for k in ("mae", "add", "tip", "edge"):
                stat[arm + "_" + k] = p[e, m, arm, "all"][k]
        rows.append(stat)
    save("summary", rows)
    data = {(r["encoder"], r["method"]): r for r in rows}
    stability = []
    for e in ENC:
        for m in METHODS:
            for k in list(rows[0])[2:]:
                values = np.array([float(data[e, f"{m}_{i}"][k]) for i in SEEDS])
                mu = values.mean()
                np.testing.assert_allclose(mu, float(data[e, m][k]), atol=1e-9)
                stability.append(
                    dict(
                        encoder=e,
                        method=m,
                        metric=k,
                        mean=mu,
                        sd=values.std(ddof=1),
                        low=values.min(),
                        high=values.max(),
                    )
                )
    save("stability", stability)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, e in zip(axes.flat, ENC):
        for m, c in zip(METHODS, ["#245593", "#ce552f", "#21806e", "#783998"]):
            sub = [data[e, f"{m}_{s}"] for s in SEEDS]
            ax.scatter(
                [float(t["nonry_bias_abs"]) for t in sub], [float(t["gain"]) for t in sub], color=c, alpha=0.4
            )
            r = data[e, m]
            ax.scatter(float(r["nonry_bias_abs"]), float(r["gain"]), marker="D", s=60, color=c, label=m)
        for prefix, ls in [("S0", "-"), ("S2", "--")]:
            vals = [data[e, f"{prefix}_{k}"] for k in range(2, 5)]
            ax.plot(
                [float(r["nonry_bias_abs"]) for r in vals],
                [float(r["gain"]) for r in vals],
                ls,
                color=".35",
                label=prefix,
            )
        ax.grid(alpha=0.2)
        ax.set_title(e)
    axes[0, 0].legend(ncol=2, fontsize=8)
    fig.supxlabel("Archived non-Ry bias MAE (°)")
    fig.supylabel("Synthetic paired gain across grip X")
    fig.suptitle("Final epoch   /   dots: individual runs, diamonds: mean")
    fig.tight_layout()
    fig.savefig(OUT / "tradeoff.png", dpi=160)
    plt.close(fig)
    print("summary and initialization checks complete")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=[
            "plan",
            "train",
            "grid",
            "synthetic",
            "learning",
            "frames",
            "physical_stats",
            "motion",
            "motion_stats",
            "cost",
            "report",
        ],
    )
    parser.add_argument("--shard", type=int, choices=range(4))
    args = parser.parse_args()
    if args.stage == "frames":
        base.old.kit(frames, args.shard)
    elif args.stage in ("motion", "cost"):
        base.old.kit(globals()[args.stage])
    else:
        globals()[args.stage]()


if __name__ == "__main__":
    main()
