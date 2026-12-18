"""Frozen Encoder feature probes. The CPU audit and plan read existing archives only."""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import tactile_temporal as temporal
from joint_memory_controlled_results import u

d = temporal.d
OUT = temporal.X.parent / "tactile-encoder-representation-probe-v1"
LR = OUT.parent / "joint-memory-ppo-actor-lr-v1"
ROWS = d.ROWS
FOLDS = d.FOLDS
ENC = d.SPEC["encoders"]
T = np.arange(1, 242, 10)
N = sum(k["steps"] for k in ROWS)
START = np.cumsum([0] + [k["steps"] for k in ROWS])
TRAIN = np.concatenate([START[i] + T for i in d.LIDS])
GRID = d.SPEC["grid"]
TASK = dict(
    absolute=slice(0, 6),
    dynamic=slice(6, 12),
    change=slice(12, 18),
    next1=slice(18, 24),
    next5=slice(24, 30),
    next10=slice(30, 36),
    contact=slice(36, 37),
    load=slice(37, 38),
)
SCALE = np.array([1.0] * 3 + [39500 * np.pi / 180] * 3)
HORIZONS = (1, 5, 10)
FIT = [("state", [k for k in TASK if k != "dynamic"]), ("delta", ["dynamic"])]
BASE = ("G", "H", "I18", "I18G")
LAYERS = ("B", "C", "D", "E", "F", "D1", "E1", "F1")
ZEXTRA = ("I18E", "I18GE")


def span(i):
    return slice(START[i], START[i + 1])


def source(i):
    return d.replay.paths(ROWS[i])[0]


def context(i):
    return temporal.r.old.OUT / "context" / d.NAMES[i]


def space(i):
    return temporal.X / "space" / (temporal.name(i) + ".npy")


def design():
    assert N == 66007 and len(ROWS) == 261 and len(d.LIDS) == 87
    assert np.all(
        [
            len(d.ids(f, "train")) > 0
            and [len(f[k]) for k in ("train", "val", "test")] == [18, 6, 6]
            and len(set(sum(f.values(), []))) == 30
            for f in FOLDS
        ]
    )
    meta = json.loads((temporal.X / "manifest.json").read_text())
    assert meta["rows"] == ROWS and meta["folds"] == FOLDS and meta["sha256"] == d.SPEC["sha256"]
    assert all(sum(v["seed"] in f["test"] for f in FOLDS) == 1 for v in ROWS)
    assert all(ROWS[i]["steps"] == 255 and ROWS[i]["reason"] == "success" for i in d.LIDS)
    assert {int(x["seed"]): x["arm"] for x in ROWS if x["reason"] == "grasp_slip"} == d.replay.SLIPS
    return dict(
        source=meta["source"],
        history=30,
        prior=meta["prior"],
        rows=ROWS,
        folds=FOLDS,
        encoders=ENC,
        layers="A dual RGB, B CNN, C spatial 396, D historical 396, E historical robot token, F historical spatial mean, suffix 1 same Encoder with one frame. G low, H t/255, I18 archived actor input.",
        support=T.tolist(),
        grid=GRID,
        weight=240,
        fit="L only. Equal seed, offset and sampled time. Train-only weighted centering, block RMS and PCA top 128. Lower dimensions native. Double Ridge. Intercept except dynamics through origin. Independent L validation per target by weighted equivalent-distance MAE, load MAE or contact Brier. Ties larger lambda.",
        time="pre-action t zero based. Contact and force proxy use net_N[t-1], unavailable at t=0. Future t+h<n. No terminal observation. Motion/absolute targets at 39.5mm TCP grip and left log, um and deg. Dynamic features subtract episode start.",
        intervention="rgb0: observed RGB held at first frame. repeat: past RGB replaced by current with true time-indexed low. CAD branch unchanged. No refit. Compare native vs matched 128. I18 augment z, with and without raw low control.",
        baselines="Zero motion and constant velocity extrapolation h times the most recent OOF current D difference-probe step. No GT as velocity. First frame zero.",
        primary="L OOF. A/B transfer separate. No slip rows in primary. Stage follows completed actions. 20k paired evaluation seed bootstrap, no iid frames.",
        bootstrap=[20261218, 20000],
    )


def audit():
    design()
    for i, item in enumerate(ROWS):
        assert source(i).is_file() and context(i).is_file()
        a = np.load(space(i), mmap_mode="r")
        assert a.shape == (item["steps"], 2, 397, 128) and a.dtype == np.float32
        for k in ENC:
            assert (temporal.r.old.OUT / "features" / temporal.name(i) / (k + "_D.npy")).exists()
    print(
        "AUDIT",
        N,
        len(ROWS),
        len(d.LIDS),
        ENC,
        GRID,
        [(k["seed"], k["arm"], k["steps"]) for k in ROWS if k["reason"] != "success"],
    )


def lock():
    assert (LR / "scope.json").is_file() and "FINISHED" in (LR / "analysis.log").read_text()
    assert not OUT.exists()
    audit()
    OUT.mkdir()
    u.write(OUT / "manifest.json", design())


def relative(x, y):
    r, s = [Rotation.from_quat(a[:, [4, 5, 6, 3]]) for a in (x, y)]
    p = (x[:, :3] - y[:, :3]) * 1e6 + r.apply([0, 0, 39500]) - s.apply([0, 0, 39500])
    return np.c_[p, (r * s.inv()).as_rotvec(degrees=True)]


def labels():
    y = np.full((N, 38), np.nan)
    bodies = []
    actors = []
    stages = []
    elapsed = []
    for i, row in enumerate(ROWS):
        n = row["steps"]
        with np.load(source(i)) as f, np.load(context(i)) as ctx, np.load(
            d.replay.OUT / "motion" / d.NAMES[i]
        ) as motion:
            assert len(f["action"]) == n and np.flatnonzero(f["reset"]).tolist() == [0]
            np.testing.assert_array_equal(f["executed_tcp_action"], f["previous_action"][1:])
            a = f["actor_input"]
            assert a.shape == (n, 18)
            np.testing.assert_array_equal(a[:, 12:], f["previous_action"][:n])
            low = ctx["low"]
            native = np.column_stack(
                [f[k][:n] for k in ("arm_q", "tcp_in_fixture", "opening_m", "previous_action")]
            )
            np.testing.assert_array_equal(low, native.astype(np.float32))
            actors.append(a)
            bodies.append(low / np.r_[[np.pi] * 7, [0.1] * 3, [1.0] * 4, 0.01, [1.0] * 6])
            elapsed.append(np.arange(n)[:, None] / 255)
            gt = f["label_pose"][:n].astype(float)
            np.testing.assert_array_equal(gt, motion["gt"])
            net = f["net_N"]
            inserted = f["inserted"]

            def after(x):
                return np.arange(n) >= (np.argmax(x) + 1 if x.any() else n)

            stages.append(
                np.where(np.arange(n) == 0, 0, np.where(after(inserted), 3, np.where(after(net > 0), 2, 1)))
            )
            v = y[span(i)]
            v[:, :6] = relative(gt, np.broadcast_to(d.SPEC["prior"], gt.shape))
            v[:, 6:12] = relative(gt, np.repeat(gt[:1], n, 0))
            np.testing.assert_allclose(v[:, 6:12], d.truth(i)[:, :6], atol=1e-8)
            v[1:, 12:18] = relative(gt[1:], gt[:-1])
            for h in HORIZONS:
                v[:-h, TASK["next" + str(h)]] = relative(gt[h:], gt[:-h])
            v[1:, 36] = net[:-1] > 0
            v[1:, 37] = net[:-1]
    assert np.isfinite(y[TRAIN]).all()
    return y, dict(G=np.vstack(bodies), H=np.vstack(elapsed), I18=np.vstack(actors)), np.concatenate(stages)


def models():
    from pose_while_inserting.first_frame_pose import Config, Encoder

    old = temporal.r.old
    c = Config(**json.loads((old.sel.s.prev.OUT / "manifest.json").read_text())["config"])
    assert temporal.r.loop.digest(temporal.r.loop.SOURCE) == d.SPEC["sha256"]
    for name in ENC:
        if name != "current":
            torch.manual_seed(int(name[-2:]))
        net = Encoder(c)
        if name == "current":
            net.load_state_dict(u.load(temporal.r.loop.SOURCE)["encoder"])
        net.eval().requires_grad_(False)
        yield name, net.cuda()


def history(net, tokens, images=None):
    n = len(tokens)
    for t in [*range(min(29, n)), *range(29, n, 16)]:
        w = min(30, t + 1)
        b = min(16, n - t) if t >= 29 else 1
        lag = torch.arange(w - 1, -1, -1, device="cuda")
        now = torch.arange(t, t + b, device="cuda")
        idx = now[:, None] - lag
        data = tokens[idx]
        if images is not None and w > 1:
            # Shift only RGB. Preserve each original robot input before spatial mixing.
            points = images[now, :396, None, :].transpose(1, 2).expand(-1, w - 1, -1, -1)
            mix = torch.cat((points, images[idx[:, :-1], -1:]), 2).flatten(0, 1)
            data[:, :-1] = torch.cat([net.spatial(v) for v in mix.split(64)]).view(b, w - 1, 397, 128)
        yield net.history_memory(data, lag)[0]


def capture(net, i, name):
    obs, ref, low = temporal.context(i)
    cnn = []
    vis = []

    def collect(module, args, out):
        cnn.append(torch.stack(out.chunk(2, dim=-1), 1).permute(0, 1, 3, 4, 2).reshape(len(out), 396, 128))

    a = net.image.cnn.register_forward_hook(collect)
    b = net.spatial.register_forward_pre_hook(lambda m, args: vis.append(args[0]))
    try:
        if name == "current" and i:
            # Cached post-spatial tokens. Only compute the pre-spatial components for RGB swaps.
            for rgb in (obs, ref):
                for part, bodies in zip(rgb.split(64), low.split(64)):
                    left, right = (part.permute(0, 1, 4, 2, 3).float() / 255).unbind(1)
                    maps = net.image.cnn(torch.cat((left, right), -1))
                    im = net.image.tokens(torch.stack(maps.chunk(2, dim=-1), 1))
                    norm = torch.cat(
                        (
                            bodies[:, :7] / np.pi,
                            bodies[:, 7:10] / net.cfg.tcp_scale_m,
                            bodies[:, 10:14],
                            bodies[:, 14:15] / net.cfg.opening_scale_m,
                            bodies[:, 15:],
                        ),
                        1,
                    )
                    vis.append(torch.cat((im, (net.body(norm) + net.modality)[:, None]), 1))
        else:
            real, cad = [temporal.tokens(net, rgb, low) for rgb in (obs, ref)]
    finally:
        a.remove()
        b.remove()
    x, y = torch.cat(vis).chunk(2)
    assert torch.equal(x[:, -1], y[:, -1])
    if name == "current":
        cached = torch.from_numpy(np.load(space(i))).cuda()
        if not i:
            assert torch.equal(cached[:, 0], real) and torch.equal(cached[:, 1], cad)
        real, cad = cached.unbind(1)
    fixed = torch.cat((x[:1, :396].expand(len(real), -1, -1), x[:, -1:]), 1)
    fixed = torch.cat([net.spatial(v) for v in fixed.split(64)])
    views = (real, cad, fixed)
    levels = {"B": torch.cat(cnn).chunk(2), "C": [z[:, :396] for z in views]}
    one = [
        torch.cat(
            [
                net.history_memory(v[:, None], torch.zeros(1, dtype=torch.long, device="cuda"))[0]
                for v in z.split(32)
            ]
        )
        for z in views
    ]
    full = [torch.cat(list(history(net, z))) for z in views]
    full.append(torch.cat(list(history(net, real, x))))
    for suffix, features in [("", full), ("1", one)]:
        levels["D" + suffix] = [v[:, :396] for v in features]
        levels["E" + suffix] = [v[:, -1] for v in features]
        levels["F" + suffix] = [v[:, :396].mean(1) for v in features]
    for code, arr in [("D", full[0]), ("C", one[0]), ("E", full[3])]:
        diff = (arr - (one if code == "C" else full)[1])[:, :396].flatten(1)
        old = torch.from_numpy(d.feature(i, name + "_" + code)).cuda()
        torch.testing.assert_close(diff - diff[:1], old, rtol=1e-4, atol=1e-4)
    return levels


def tensor(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float64)


def ridge(x, y, w, v, truth, q, cuts, keys, preprocessing=None):
    """Ridge on weighted training SVD. Select per target without looking at test observations."""
    delta = keys == ["dynamic"]
    center = 0 if delta else w @ x
    intercept = 0 if delta else w @ y
    x = x - center
    v = v - center
    widths = [b - a for a, b in zip([0] + cuts, cuts + [x.shape[1]])]
    s = torch.cat(
        [
            (w @ block.square().sum(1) * len(widths)).sqrt().expand(block.shape[1])
            for block in x.split(widths, dim=1)
        ]
    )
    assert (s > 0).all()
    root = (w * 240).sqrt()[:, None]
    z = x / s * root
    target = (y - intercept) * root
    dual = z.shape[0] < z.shape[1]
    gram = z @ z.T if dual else z.T @ z
    eigen, vec = torch.linalg.eigh(gram)
    eig = eigen.flip(0).clamp_min(0)
    vec = vec.flip(1)
    if preprocessing is not None:
        preprocessing.update(scale=s, center=torch.zeros_like(s) if delta else center)
        if x.shape[1] > 128:
            axes = vec[:, :128]
            if dual:
                axes = (z.T @ axes) / eig[:128].sqrt()
            preprocessing.update(axes=axes, eigenvalues=eig[:128])
    coefs = vec.T @ (target if dual else z.T @ target)
    val = (v / s @ z.T if dual else v / s) @ vec
    grid = tensor(sorted(GRID, reverse=True))
    # A full-rank native 128-vector is already the matched-width control.
    results = {}
    for kind, limit in ([("full", len(eig)), ("p128", 128)] if x.shape[1] > 128 else [("full", len(eig))]):
        factor = 1 / (eig[:limit] + grid[:, None])
        yh = (val[:, :limit] @ (factor[:, :, None] * coefs[None, :limit])) + intercept
        loss = yh - truth
        chosen = [0] * y.shape[1]
        stats = []
        for key in keys:
            col = TASK[key]
            err = loss[:, :, col]
            if key == "contact":
                err = err[:, :, 0].square()
            elif key == "load":
                err = err[:, :, 0].abs()
            else:
                err = torch.linalg.vector_norm(err * tensor(SCALE), dim=2)
            scores = err @ q
            assert scores.isfinite().all()
            j = int(scores.argmin())
            chosen[col] = [j] * (col.stop - col.start)
            stats.append(
                dict(
                    task=key,
                    selected=grid[j].item(),
                    score=scores[j].item(),
                    variance=float(eig[:limit].sum() / eig.sum()),
                    rank=min(limit, int((eig > eig[0] * 1e-12).sum())),
                    **{str(lam): score for lam, score in zip(grid.tolist(), scores.tolist())},
                )
            )
        beta = vec[:, :limit] @ (coefs[:limit] * factor[chosen].T)
        coef = (z.T @ beta if dual else beta) / s[:, None]
        bias = (
            torch.zeros(y.shape[1], device="cuda", dtype=torch.double) if delta else intercept - center @ coef
        )
        results[kind] = (coef, bias, stats)
    return results


def lookup(train, part):
    ids = d.ids(train, part)
    rows = [ROWS[i] for i in ids]
    mass = temporal.r.old.balanced(rows)
    return np.concatenate([d.LIDS.index(i) * len(T) + np.arange(len(T)) for i in ids]), tensor(
        np.repeat(mass / len(T), len(T))
    )


def folds_for(y, table, cuts, preprocessing=None):
    # Each support row has two allowed feature views: absolute and relative to its own first frame.
    x, anchor = table
    truth = tensor(y[TRAIN])
    yy = truth.clone()
    yy[:, 6:12] = 0
    for fold, f in enumerate(FOLDS):
        tr, w = lookup(f, "train")
        va, q = lookup(f, "val")
        results = {}
        for task, keys in FIT:
            if task == "delta":
                a, b, target = x[tr] - anchor[tr], x[va] - anchor[va], truth[:, 6:12]
                # Align the task key with the global target slices in the selector.
                vv = torch.zeros_like(truth)
                vv[:, 6:12] = target
                target = vv
            else:
                a, b, target = x[tr], x[va], yy
            fit = ridge(
                a,
                target[tr],
                w,
                b,
                target[va],
                q,
                cuts,
                keys,
                None if preprocessing is None else preprocessing.setdefault(task, {}),
            )
            for kind, (coef, bias, stats) in fit.items():
                results.setdefault(kind, {})[task] = (coef, bias, stats)
        yield fold, results


def file(tag):
    return OUT / (tag + ".npz")


def join(blocks):
    return {key: np.column_stack([b[key] if key in b else b["real"] for b in blocks]) for key in blocks[-1]}


def fit(tag, y, blocks, cuts=None):
    if file(tag).exists():
        return
    cuts = cuts or []
    real = blocks["real"]
    anchor_idx = np.repeat(START[d.LIDS], len(T))
    x = tensor(real[TRAIN])
    first = tensor(real[anchor_idx])
    val = []
    pred = {}
    seen = np.zeros(N, int)
    for fold, models0 in folds_for(y, (x, first), cuts):
        models = {}
        for kind, pieces in models0.items():
            c, bias, stats = pieces["state"]
            other, _, dyn = pieces["delta"]
            c[:, 6:12] = other[:, 6:12]
            bias[6:12] = 0
            models[kind] = c, bias
            val.extend(
                dict(name=tag, width=real.shape[1], version=kind, fold=fold, **item) for item in stats + dyn
            )
            for key in blocks:
                pred.setdefault(kind + "_" + key, np.empty(y.shape, np.float32))
        for i, row in enumerate(ROWS):
            if row["seed"] not in FOLDS[fold]["test"]:
                continue
            sl = span(i)
            seen[sl] += 1
            for key, z in blocks.items():
                inputs = tensor(z[sl])
                for kind, (c, bias) in models.items():
                    est = inputs @ c + bias
                    est[:, 6:12] = (inputs - inputs[:1]) @ c[:, 6:12]
                    pred[kind + "_" + key][sl] = est.cpu().numpy()
    assert (seen == 1).all()
    assert all(np.isfinite(z).all() and not z[START[:-1], 6:12].any() for z in pred.values())
    u.table(tag, val, OUT / "validation")
    np.savez(OUT / "temporary.npz", **pred)
    (OUT / "temporary.npz").replace(file(tag))
    print("FITTED", tag, len(val), round(time.monotonic() - CLOCK, 1), flush=True)


def allocate(root, key, dim, items):
    return {k: np.memmap(root / f"{key}.{k}", dtype="float32", shape=(N, dim), mode="w+") for k in items}


def save_views(root, bank, layer, views, i):
    real, cad, *rest = views
    extras = dict(zip(("rgb0", "repeat"), rest))
    if not rest:
        extras["rgb0"] = real[:1].expand_as(real)
    vals = dict(real=real, ref=cad, **extras)
    if layer not in bank:
        bank[layer] = allocate(root, layer, real[0].numel(), vals)
    for k, v in vals.items():
        bank[layer][k][span(i)] = v.flatten(1).cpu().numpy()


def measure(name, layer, bank, y, simple):
    root = OUT / "shifts"
    meta = []
    for kind in ("obs", "diff"):
        tag = f"{name}_{layer}_{kind}"
        if file(tag).exists() and (
            layer != "E" or all(file(f"{name}_{extra}_{kind}").exists() for extra in ZEXTRA)
        ):
            continue
        data = {k: v for k, v in bank.items() if k != "ref"}
        if kind == "diff":
            # Subtract the original time-indexed reference, never an intervened reference.
            for i in range(len(ROWS)):
                sl = span(i)
                for v in data.values():
                    v[sl] -= bank["ref"][sl]
        for i, row in enumerate(ROWS):
            sl = span(i)
            src = torch.as_tensor(data["real"][sl], device="cuda")
            energy = src.square().sum()
            for test, v in data.items():
                if test == "real":
                    continue
                change = torch.as_tensor(v[sl], device="cuda") - src
                meta.append(
                    dict(
                        name=tag,
                        i=i,
                        test=test,
                        delta=float(change.square().mean().sqrt()),
                        relative=float((change.square().sum() / energy.clamp_min(1e-30)).sqrt()),
                    )
                )
        fit(tag, y, data)
        if layer == "E":
            for prefix, fields, cuts in [("I18E", ["I18"], [18]), ("I18GE", ["I18", "G"], [18, 39])]:
                fit(f"{name}_{prefix}_{kind}", y, join([*({"real": simple[k]} for k in fields), data]), cuts)
    if meta:
        u.table(name + "_" + layer, meta, root)


@torch.no_grad()
def run():
    global CLOCK
    CLOCK = time.monotonic()
    assert json.loads((OUT / "manifest.json").read_text()) == design()
    assert shutil.disk_usage(OUT).free > 190e9
    for sub in ["validation", "shifts"]:
        (OUT / sub).mkdir(exist_ok=True)
    y, simple, phase = labels()
    np.savez(OUT / "targets.npz", truth=y, phase=phase)
    for key, v in simple.items():
        fit("base_" + key + "_obs", y, dict(real=v))
    fit("base_I18G_obs", y, dict(real=np.column_stack([simple["I18"], simple["G"]])), [18])
    if not file("base_A_diff").exists():
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            bank = {}
            for i in range(len(ROWS)):
                with np.load(context(i)) as a:
                    save_views(
                        Path(tmp),
                        bank,
                        "A",
                        [torch.from_numpy(a[k]).float() / 255 for k in ("real", "prior")],
                        i,
                    )
            measure("base", "A", bank.pop("A"), y, simple)
    for name, net in models():
        if all(file(f"{name}_{k}_diff").exists() for k in LAYERS + ZEXTRA):
            continue
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            bank = {}
            for i in range(len(ROWS)):
                layers = capture(net, i, name)
                for key, views in layers.items():
                    if not file(f"{name}_{key}_diff").exists() or key == "E":
                        save_views(Path(tmp), bank, key, views, i)
                if i % 10 == 0 or i == 260:
                    print("EXTRACT", name, i, round(time.monotonic() - CLOCK, 1), flush=True)
            for key in LAYERS:
                if key in bank:
                    measure(name, key, bank.pop(key), y, simple)
        assert not net.training and all(not p.requires_grad and p.grad is None for p in net.parameters())
    print("PROBES_OK", round(time.monotonic() - CLOCK, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "lock", "run"))
    cmd = parser.parse_args().command
    if cmd == "run":
        temporal.r.old.kit(run)
    elif cmd == "lock":
        lock()
    else:
        audit()
