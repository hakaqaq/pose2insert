"""Offline, grouped OOF dynamic readouts on archived pre-action observations."""

import argparse
import csv
import json
import time
from collections import Counter, defaultdict

import numpy as np
import torch

import grasp_x_h5_temporal as replay

loop = replay.loop
sel = loop.nl.h
OUT = loop.ROOT / "grasp-dynamic-pose-readout-v1"
R = 39500.0
ENC = sel.ENC
TRAIN = np.arange(10, 251, 10)
SCALE = np.array([1.0] * 3 + [R * np.pi / 180] * 3)
N = 5


def save(name, rows):
    with (OUT / (name + ".csv")).open("w") as f:
        c = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        c.writeheader()
        c.writerows(rows)


def lock():
    m = replay.config()
    rows = m["trajectories"]
    seeds = sorted({k["seed"] for k in rows})
    assert len(rows) == 261 and len(seeds) == 30 and sum(k["steps"] for k in rows) == 66007
    assert all(k["arm"] != "L" or k["steps"] == 255 for k in rows)
    assert loop.locked()["prior"] == m["prior"] and loop.digest(loop.SOURCE) == m["sha256"]
    ids = np.array_split(np.random.default_rng(20261216).permutation(seeds), N)
    folds = []
    for i in range(N):
        test = ids[i].tolist()
        val = ids[(i + 1) % N].tolist()
        train = sorted(set(seeds) - set(test + val))
        assert len(train) == 18 and len(set(val + test)) == 12
        folds.append({"train": train, "val": val, "test": test})
    assert sorted(s for fold in folds for s in fold["test"]) == seeds
    OUT.mkdir()
    for sub in ["context", "features", "weights", "oof", "curves"]:
        (OUT / sub).mkdir()
    spec = {
        "source": str(replay.OUT),
        "sha256": m["sha256"],
        "H5": m["H5"],
        "prior": m["prior"],
        "folds": folds,
        "rows": rows,
        "grid": sel.GRID,
        "total_weight": 240,
        "indices": TRAIN.tolist(),
        "encoders": ENC,
        "primary": "L OOF TCP CAD X motion MAE um, episode then offsets within seed then seeds",
        "protocol": "L train and validation only, all arms tested once. Six axis MAE in equivalent um at 39.5 mm, direct X in um. Equal seed/episode/time, ties prefer larger lambda.",
        "scale": SCALE.tolist(),
        "history": 30,
        "bootstrap": m["bootstrap"],
        "features": "float32 Zt - Z0, no robot token. F uses separate fold scales for C and D-E. Zero intercept.",
    }
    (OUT / "manifest.json").write_text(json.dumps(spec, indent=2))


def config():
    return json.loads((OUT / "manifest.json").read_text())


def render(shard):
    from pose_while_inserting.candidate_00015 import CandidateRenderer

    renderer = CandidateRenderer("cpu")
    spec = config()
    p = np.array(spec["prior"])
    start = time.perf_counter()
    for i, k in enumerate(spec["rows"]):
        if i % N != shard:
            continue
        src, name = replay.paths(k)
        dst = OUT / "context" / name
        if dst.exists():
            continue
        with np.load(src) as a:
            d = replay.observations(a, k["steps"])
            assert len(a["action"]) == len(d["low"]) and d["available"].all()
            assert np.flatnonzero(a["reset"]).tolist() == [0]
        ref = np.empty_like(d["images"].numpy())
        for t in range(len(ref)):
            args = (p, d["joint_position_m"][t], d["reference_m"][t], d["valid"][t])
            legal = renderer.render_contact(*args)
            if not legal["candidate_valid"]:
                raise ValueError((name, t, legal["reason"]))
            ref[t] = renderer.render(*args)["rgb"]
        tmp = dst.with_suffix(".part.npz")
        np.savez(tmp, prior=ref, real=d["images"].numpy(), low=d["low"].numpy())
        tmp.replace(dst)
        print("render", i, name, round(time.perf_counter() - start, 1), flush=True)


def kit(fn, *args):
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        device="cpu",
        kit_args="--/persistent/isaac/asset_root/cloud=" + str(loop.ROOT.parent.parent / "official"),
    ).app
    try:
        fn(*args)
        print("COMPLETE", flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


def attention(block, args, row):
    """Only reconstruct attention diagnostics from the actual forward's normalized Q and K."""
    import torch.nn.functional as fn

    weights = block.in_proj_weight.chunk(3)
    bias = block.in_proj_bias.chunk(3)

    def parts(i):
        return fn.linear(args[i][row], weights[i], bias[i]).view(-1, 4, 32).transpose(0, 1)

    q, k = parts(0), parts(1)
    a = ((q[:, :396] @ k.transpose(1, 2)) / 32**0.5).softmax(-1).view(4, 396, -1, 397)
    pos = torch.arange(396, device=a.device)
    side = pos // 198
    r, c = pos % 198 // 18, pos % 18
    same = side[:, None] == side
    near = same & ((r[:, None] - r).abs() <= 1) & ((c[:, None] - c).abs() <= 1)

    def mass(table, mask):
        return (table * mask).sum(-1).mean(1)

    all_rgb = a[:, :, :, :396].sum(2)
    past = a[:, :, :-1, :396].sum(2)
    return (
        torch.stack(
            [
                a[:, :, -1].sum(-1).mean(1),
                a[:, :, :-1].sum((2, 3)).mean(1),
                mass(all_rgb, same),
                mass(all_rgb, near),
                mass(past, near),
                a[:, :, :, 396].sum(2).mean(1),
            ],
            1,
        )
        .cpu()
        .numpy()
    )


def layer_capture(net, representative):
    # Passive hooks only. Branch 0 real, 1 reference, 2 repeated current.
    cnn = []
    data = defaultdict(list)
    maps = {}
    weights = []
    step = [None]

    def image(module, args, out):
        left, right = out.chunk(2, dim=-1)
        cnn.append(torch.stack([left, right], 1).permute(0, 1, 3, 4, 2).reshape(len(out), 396, 128))

    handle = net.image.cnn.register_forward_hook(image)

    def hook(name):
        def collect(module, args, out):
            if step[0] is None:
                return
            t, branch = step[0]
            v = out[0] if isinstance(out, tuple) else out
            data[name, branch].append(v[:, :396])
            if name.startswith("cross") and representative and branch != 1:
                for at in (29, 125, 250):
                    if t <= at < t + len(v):
                        for head, mass in enumerate(attention(module, args, at - t)):
                            weights.append(
                                dict(
                                    t=at,
                                    layer=name,
                                    branch=branch,
                                    head=head,
                                    **dict(
                                        zip(
                                            ["now", "past", "side", "near", "past_near", "body"],
                                            map(float, mass),
                                        )
                                    ),
                                )
                            )

        return collect

    hooks = []
    for i, block in enumerate(net.temporal, 1):
        hooks.extend(
            [block.cross.register_forward_hook(hook(f"cross{i}")), block.register_forward_hook(hook(f"T{i}"))]
        )

    def finish(seq, hist, z, dst):
        for h in hooks:
            h.remove()
        images = torch.cat(cnn).chunk(2)
        z["CNN"] = (images[0] - images[1]).flatten(1)
        z["J"] = (seq[0][:, :396] - seq[1][:, :396]).flatten(1)
        stats = []
        for tag in ("CNN", "J", "T1", "T2", "D", "cross1", "cross2"):
            if tag == "CNN":
                a, b = images
                rep = a
            elif tag == "J":
                a, b = [tok[:, :396] for tok in seq[:2]]
                rep = a
            elif tag == "D":
                a, b, rep = [hist[j].view(-1, 396, 128) for j in (0, 1, -1)]
            else:
                a, b, rep = [torch.cat(data[tag, j]) for j in range(3)]
                if tag.startswith("T"):
                    z[tag] = (a - b).flatten(1)
                    z[tag + "_repeat"] = (rep - b).flatten(1)
            change = (a - rep)[1:]
            maps[tag] = (
                torch.stack([a[1:].norm(dim=2), rep[1:].norm(dim=2), change.norm(dim=2)], 2)
                .mean(0)
                .cpu()
                .numpy()
            )
            for mode, x, y in [("actual", a, rep), ("Z", a - b, rep - b)]:
                x, y = x[1:].flatten(1).double(), y[1:].flatten(1).double()
                norm = x.norm(dim=1)
                d = (x - y).norm(dim=1)
                valid = (norm > 0) & (y.norm(dim=1) > 0)
                stats.append(
                    {
                        "layer": tag,
                        "mode": mode,
                        "norm": norm.mean().item(),
                        "repeat": y.norm(dim=1).mean().item(),
                        "increment": d.mean().item(),
                        "relative": (d[valid] / norm[valid]).mean().item(),
                        "cosine": torch.nn.functional.cosine_similarity(x[valid], y[valid], eps=1e-30)
                        .mean()
                        .item(),
                    }
                )
        np.savez(dst / "positions.npz", **maps)
        (dst / "layers.json").write_text(json.dumps({"stats": stats, "attention": weights}))

    return handle, step, finish


def frame_features(enc, real, ref, low, controls, verify, dst, representative):
    """Separate episode-local token sequences, chronological lags, no predicted pose input."""
    from pose_while_inserting.sequence_pose import memory_at

    n, h = len(low), enc.cfg.history
    assert h == 30

    def tokens(im, u):
        return torch.cat([enc.frame_tokens(x, b) for x, b in zip(im.split(64), u.split(64))])

    def memory(z, lags):
        return enc.history_memory(z, lags)[0][:, :396].flatten(1)

    if controls:
        handle, step, finish = layer_capture(enc, representative)
    seq = [tokens(real, low), tokens(ref, low)]
    if controls:
        handle.remove()
        fixed = low[:1].expand_as(low)
        seq.extend([tokens(real[:1].expand_as(real), low), tokens(real, fixed), tokens(ref, fixed)])
    lag0 = torch.zeros(1, dtype=torch.long, device="cuda")
    one = [torch.cat([memory(part[:, None], lag0) for part in z.split(32)]) for z in seq]
    hist = [[] for _ in range(len(seq) + 1)]
    noise = []
    for t in [*range(h - 1), *range(h - 1, n, 16)]:
        b = 1 if t < h - 1 else min(16, n - t)
        w = min(t + 1, h)
        lag = torch.arange(w - 1, -1, -1, device="cuda")
        ix = torch.arange(t, t + b, device="cuda")[:, None] - lag
        for j, tok in enumerate(seq):
            if controls:
                step[0] = (t, j) if j < 2 else None
            hist[j].append(memory(tok[ix], lag))
        repeated = seq[0][t : t + b, None].expand(-1, w, -1, -1).clone()
        if w > 1:
            im = real[t : t + b].repeat_interleave(w - 1, 0)
            repeated[:, :-1] = tokens(im, low[ix[:, :-1]].flatten(0, 1)).view(b, w - 1, 397, 128)
        if controls:
            step[0] = (t, 2)
        hist[-1].append(memory(repeated, lag))
        if controls:
            step[0] = None
        if verify and t in (29, 45):
            native = []
            for im in (real, ref, real[t : t + 1].expand_as(real)):
                data = {"available": np.ones((n, 2), bool), "low": low, "images": im}
                native.append(memory_at(enc, data, t, h, {})[0, :396].flatten())
            for m, j in zip(native, [0, 1, -1]):
                torch.testing.assert_close(m, hist[j][-1][0], rtol=1e-4, atol=1e-4)
            inc = hist[0][-1][0] - hist[-1][-1][0]
            noise.append([t, float(inc.norm()), float((inc - (native[0] - native[2])).norm())])
    hist = [torch.cat(z) for z in hist]
    z = {"C": one[0] - one[1], "D": hist[0] - hist[1], "E": hist[-1] - hist[1]}
    if controls:
        for key, table in [("C", one), ("D", hist)]:
            z[key + "_rgb0"] = table[2] - table[1]
            z[key + "_low0"] = table[3] - table[4]
    if controls:
        finish(seq, hist, z, dst)
    features = {k: v - v[:1] for k, v in z.items()}
    inc = features["D"] - features["E"]
    torch.testing.assert_close(z["D"][0], z["E"][0], rtol=0, atol=0)
    norms = torch.stack([features["C"].norm(dim=1), features["D"].norm(dim=1), inc.norm(dim=1)], 1)
    assert norms.isfinite().all()
    return features, norms.cpu().numpy(), noise, z


@torch.no_grad()
def extract():
    from pose_while_inserting.first_frame_pose import Config, Encoder

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = config()
    extra = {
        "methods": ["CNN", "J", "T1", "T2", "D", "K", "L", "M", "N", "Jx2", "Jx5"],
        "lag": [0, 1, 5, 15, 29],
        "representative": "1975000 L each offset at 29,125,250",
        "neighborhood": "same sensor Chebyshev radius 1",
        "dtype": "FP32 hooks, double Ridge",
    }
    addendum = OUT / "layers.json"
    if not addendum.exists():
        addendum.write_text(json.dumps(extra, indent=2))
    assert json.loads(addendum.read_text()) == extra
    cfg = Config(**json.loads((sel.s.prev.OUT / "manifest.json").read_text())["config"])
    assert spec["sha256"] == loop.digest(loop.SOURCE)
    current = torch.load(loop.SOURCE, map_location="cpu", weights_only=False)["encoder"]
    models = {}
    w = torch.tensor(loop.coefficients(), device="cuda")
    for name in ENC:
        if name != "current":
            torch.manual_seed(int(name[-2:]))
        enc = Encoder(cfg).eval().requires_grad_(False)
        if name == "current":
            enc.load_state_dict(current)
        models[name] = (enc.cuda(), {k: x.clone() for k, x in enc.state_dict().items()})
    start = time.perf_counter()
    for i, k in enumerate(spec["rows"]):
        _, name = replay.paths(k)
        dst = OUT / "features" / name.removesuffix(".npz")
        cached = (dst / "stats.json").exists() and (dst / "current_D.npy").is_file()
        if cached and (dst / "captured").exists():
            continue
        source = OUT / "context" / name
        until = time.monotonic() + 300
        while not source.exists():
            if time.monotonic() > until:
                raise FileNotFoundError(source)
            time.sleep(1)
        dst.mkdir(exist_ok=True)
        with np.load(source) as a:
            real, ref, low = [torch.from_numpy(a[key]).cuda() for key in ("real", "prior", "low")]
        stats = []
        for key, (model, _) in models.items():
            main = key == "current"
            if cached and not main:
                continue
            features, norms, noise, z = frame_features(
                model, real, ref, low, main, i == 0, dst, k["arm"] == "L" and k["seed"] == "1975000"
            )
            for tag, v in features.items():
                assert v.shape == (k["steps"], 50688) and not v[0].any() and v.isfinite().all()
                file = dst / (key + "_" + tag + ".npy")
                if cached and tag in ("C", "D", "E", "C_rgb0", "D_rgb0", "C_low0", "D_low0"):
                    np.testing.assert_array_equal(np.load(file), v.cpu().numpy())
                else:
                    np.save(file, v.cpu().numpy())
            np.save(dst / (key + "_norms"), norms)
            record = dict(
                replay.meta(k),
                encoder=key,
                n=k["steps"],
                C_norm=float(norms[:, 0].mean()),
                D_norm=float(norms[:, 1].mean()),
                increment=float(norms[:, 2].mean()),
                increment_max=float(norms[:, 2].max()),
                dtype=str(low.dtype),
                native_noise=noise,
            )
            if main:
                with np.load(replay.OUT / "pred" / name) as old:
                    assert not old["issues"].size
                    now = torch.stack([z[tag].double() @ w for tag in "CDE"]).cpu().numpy()
                    err = np.abs(now - old["u"][1:4])
                    record.update(h5_first=float(err[:, 0].max()), h5_rest=float(err[:, 1:].max()))
                    assert record["h5_rest"] < 0.1, record
            stats.append(record)
            del features, z
        if not cached:
            (dst / "stats.json").write_text(json.dumps(stats))
        (dst / "captured").touch()
        print("encoded", i, name, round(time.perf_counter() - start, 2), stats[0]["h5_rest"], flush=True)
    for model, state in models.values():
        assert not model.training and all(not x.requires_grad and x.grad is None for x in model.parameters())
        for key, v in model.state_dict().items():
            assert torch.equal(v, state[key])
    save(
        "features",
        [
            r
            for k in spec["rows"]
            for r in json.loads((OUT / "features" / replay.paths(k)[1][:-4] / "stats.json").read_text())
        ],
    )


def input_blocks(name, enc, control=False):
    if enc == "robot":
        # Same low order as frame_tokens. Zero pre-episode lags relative to low[0].
        with np.load(OUT / "context" / name) as a:
            low = a["low"].astype(float) / np.r_[[np.pi] * 7, [0.1] * 3, [1.0] * 4, 0.01, [1.0] * 6]
        idx = np.arange(len(low))[:, None] - np.arange(29, -1, -1)
        z = low[idx.clip(min=0)] - low[0]
        return {"G": (z,), "G_body": (z[:, :, :15],), "G_command": (z[:, :, 15:],)}
    root = OUT / "features" / name[:-4]

    def x(s):
        return np.load(root / (enc + "_" + s + ".npy"), mmap_mode="c")

    if control == "layers":
        return {s: (x(s),) for s in ("CNN", "T1", "T2", "T1_repeat", "T2_repeat")}
    if control == "cat":
        j = x("J")
        # Sequence-local blocks. No [time,396,640] feature materialization.
        lag = (1, 5, 15, 29)
        return {
            "J": (j,),
            "K": (j, *[(j, i, False) for i in lag]),
            "L": (j, *[(j, i, True) for i in lag]),
            "M": (j, x("D")),
            "N": (j, x("C")),
            "Jx2": (j,) * 2,
            "Jx5": (j,) * 5,
        }
    if control:
        return {s: (x(s),) for s in ("C_rgb0", "D_rgb0", "C_low0", "D_low0")}
    c, d, e = [x(s) for s in "CDE"]
    return {"C": (c,), "D": (d,), "E": (e,), "F": (c, d - e)}


def target(v):
    return np.column_stack([v[k] for k in ("gx", "gy", "gz", "rx", "ry", "rz", "x")])


def balanced(keys):
    counts = Counter(k["seed"] for k in keys)
    return np.array([1 / len(counts) / counts[k["seed"]] for k in keys])


def label(enc, method):
    return method if enc in ("current", "robot") else enc + "_" + method


def block_at(block, ts=slice(None)):
    if isinstance(block, tuple):
        a, lag, diff = block
        t = np.arange(len(a))[ts]
        hist = a[np.maximum(0, t - lag)]
        return a[ts] - hist if diff else hist
    return block[ts]


def multiply(features, weights):
    # Concatenating along channels at every position is equivalent to this sum.
    assert len(features) == len(weights)
    return sum(
        torch.as_tensor(block_at(x), device="cuda", dtype=torch.double).flatten(1) @ w
        for x, w in zip(features, weights)
    )


def solve(train, valid, xs, ys, keys, tag, fold, options, spec):
    """H5 dual Ridge with a scalar scale for each feature block. No offset."""

    def tensor(a):
        return torch.as_tensor(a, device="cuda", dtype=torch.float64)

    wt = balanced([keys[i] for i in train])
    weight = tensor(np.repeat(wt / len(TRAIN), len(TRAIN)))
    mult = (weight * spec["total_weight"]).sqrt()
    norms = []
    blocks = []
    for j in range(len(xs[train[0]])):
        a = tensor(np.concatenate([block_at(xs[i][j], TRAIN) for i in train])).flatten(1)
        scale = (weight @ a.square().sum(1)).sqrt()
        assert scale > 0
        norms.append(scale.item())
        blocks.append(a.mul_((mult / scale)[:, None]))
    gram = sum(a @ a.T for a in blocks)
    y = tensor(np.concatenate([ys[i][TRAIN] for i in train]))
    direct = tag.split("_")[-1] in ("C", "D")
    if not direct:
        y = y[:, :6]
    duals = []
    for lam in spec["grid"]:
        reg = gram.clone()
        reg.diagonal().add_(lam)
        duals.append(torch.linalg.solve(reg, y * mult[:, None]))
    dual = torch.cat(duals, 1)
    matrix = [a.T @ dual / scale for a, scale in zip(blocks, norms)]
    scores = np.zeros((len(duals), y.shape[1]))
    for i, p in zip(valid, balanced([keys[i] for i in valid])):
        pred = multiply(xs[i], matrix).reshape(len(ys[i]), len(duals), -1)
        scores += p * (pred - tensor(ys[i][:, : y.shape[1]])[:, None]).abs().mean(0).cpu().numpy()
    assert np.isfinite(scores).all()
    models = {}
    for name, sl, score in [(tag, slice(0, 6), (scores[:, :6] * SCALE).mean(1))] + (
        [(tag[:-1] + ("I" if tag.endswith("C") else "I_history"), slice(6, 7), scores[:, 6])]
        if direct
        else []
    ):
        idx = min(range(len(duals)), key=lambda j: (score[j], -spec["grid"][j]))
        for j, lam in enumerate(spec["grid"]):
            options.append(
                dict(
                    fold=fold,
                    method=name,
                    lam=lam,
                    selected=int(j == idx),
                    score=score[j],
                    train_rows=len(y),
                    val_rows=sum(len(ys[i]) for i in valid),
                    train_scale=norms,
                    **dict(zip(["gx", "gy", "gz", "rx", "ry", "rz", "x"][sl], scores[j, sl])),
                )
            )
        models[name] = [a.view(len(a), len(duals), -1)[:, idx, sl].contiguous().clone() for a in matrix]
        np.savez(
            OUT / "weights" / f"{fold}_{name}.npz",
            coef_blocks=torch.stack(models[name]).cpu().numpy(),
            scales=norms,
            lam=spec["grid"][idx],
        )
    return models


@torch.no_grad()
def fit():
    spec = config()
    assert (OUT / "features.csv").exists()
    rows = spec["rows"]
    indices = [i for i, k in enumerate(rows) if k["arm"] == "L"]
    assert len(indices) == 87
    names = [replay.paths(k)[1] for k in rows]
    ys = {}
    for i in indices:
        with np.load(replay.OUT / "motion" / names[i]) as v:
            ys[i] = target(v)
    out = [{} for _ in rows]
    options = []
    fold_for = {s: j for j, fold in enumerate(spec["folds"]) for s in fold["test"]}
    for j, fold in enumerate(spec["folds"]):
        ids = [i for i in indices if rows[i]["seed"] in fold["train"]]
        avg = np.average([ys[i][TRAIN, :6] for i in ids], axis=0, weights=balanced([rows[i] for i in ids]))
        # Only the 25 permitted training instants. Known zero at handoff, hold after index 250.
        profile = np.stack([np.interp(np.arange(255), np.r_[0, TRAIN], np.r_[0, y]) for y in avg.T], 1)
        np.save(OUT / "weights" / f"{j}_H", profile)
        for i, k in enumerate(rows):
            if fold_for[k["seed"]] == j:
                out[i]["H"] = profile[: k["steps"]]
    for enc, control in [
        *((e, False) for e in ENC),
        ("current", True),
        ("robot", False),
        ("current", "layers"),
        ("current", "cat"),
    ]:
        print("fit", enc, control, flush=True)
        data = {i: input_blocks(names[i], enc, control) for i in indices}
        heads = {}
        for j, fold in enumerate(spec["folds"]):
            ids, va = ([i for i in indices if rows[i]["seed"] in fold[s]] for s in ["train", "val"])
            assert len({rows[i]["seed"] for i in ids}) == 18 and len({rows[i]["seed"] for i in va}) == 6
            heads[j] = {}
            for method in data[indices[0]]:
                blocks = {i: row[method] for i, row in data.items()}
                heads[j][method] = solve(ids, va, blocks, ys, rows, label(enc, method), j, options, spec)
            print("locked", enc, control, j, flush=True)
        for i, k in enumerate(rows):
            f = fold_for[k["seed"]]
            obs = data[i] if i in data else input_blocks(names[i], enc, control)
            for tag, models in heads[f].items():
                for method, w in models.items():
                    pred = multiply(obs[tag], w).cpu().numpy()
                    if method in ("D", "T1", "T2"):
                        repeat = "E" if method == "D" else method + "_repeat"
                        out[i][method + "_swap"] = multiply(obs[repeat], w).cpu().numpy()
                    assert np.isfinite(pred).all() and (pred[0] == 0).all()
                    out[i][method] = pred
        del data, heads, obs, blocks
    save("validation", options)
    for i, result in enumerate(out):
        np.savez(OUT / "oof" / names[i], fold=fold_for[rows[i]["seed"]], **result)
    print("OOF", len(out), list(out[0]), flush=True)


def cad_error(rot, shift):
    """Mean norm of affine pointwise error (µm) on the unchanged 16,384 points."""
    if not hasattr(cad_error, "outer"):
        pts = np.column_stack([loop.gx.base.surface() * 1000, np.ones(16384)])
        # ||A p||² = sum_ij (A.T A)_ij p_i p_j
        cad_error.outer = torch.tensor(
            (pts[:, :, None] * pts[:, None]).reshape(-1, 16).T.copy(), device="cuda", dtype=torch.double
        )
    a = np.concatenate([rot, shift[..., None]], -1)
    tensor = torch.as_tensor(a, device="cuda", dtype=torch.double).reshape(-1, 3, 4)
    return (
        torch.cat(
            [
                ((m.transpose(1, 2) @ m).reshape(-1, 16) @ cad_error.outer).clamp_min_(0).sqrt_().mean(1)
                for m in tensor.split(1024)
            ]
        )
        .cpu()
        .numpy()
        .reshape(a.shape[:-2])
    )


def compose(y, m0):
    from scipy.spatial.transform import Rotation

    dR = Rotation.from_rotvec(np.deg2rad(y[..., 3:]).reshape(-1, 3)).as_matrix().reshape(*y.shape[:-1], 3, 3)
    rot = dR @ m0
    dp = y[..., :3] - (rot[..., 2] - m0[:, 2]) * R
    return rot, dp


def angle(mat):
    from scipy.spatial.transform import Rotation

    return np.rad2deg(Rotation.from_matrix(mat.reshape(-1, 3, 3)).magnitude()).reshape(mat.shape[:-2])


def evaluate(k, spec):
    _, name = replay.paths(k)
    with (
        np.load(replay.OUT / "motion" / name) as a,
        np.load(OUT / "oof" / name) as b,
        np.load(replay.OUT / "pred" / name) as base,
    ):
        v = dict(a)
        assert k["seed"] in spec["folds"][int(b["fold"])]["test"]
        heads = {m: b[m] for m in b if m != "fold"}
        h5 = base["u"]
    n = len(v["x"])
    start = np.array(spec["prior"])
    start[0] += h5[0, 0] * 1e-6
    r0 = replay.rotation(start).as_matrix()
    pred = {"A": np.zeros((n, 6)), "B": h5[1] - h5[1, 0], **heads}
    full = {}
    for tag, y in pred.items():
        if y.ndim == 1 or y.shape[1] == 1:
            y = np.column_stack([y, np.zeros((n, 5))])
        full[tag] = y
    # Finalize estimators before joining evaluation-only labels.
    gt = v["gt"]
    truth = target(v)[:, :6]
    gt_rot = replay.rotation(gt).as_matrix()
    gt_dp = (gt[:, :3] - gt[0, :3]) * 1e6
    check_r, check_p = compose(truth, gt_rot[0])
    np.testing.assert_allclose(gt_rot, check_r, atol=1e-12)
    np.testing.assert_allclose(gt_dp, check_p, atol=1e-7)
    for tag, y in list(full.items()) + [("oracle", truth)]:
        if tag in ("A", "B") or (tag in heads and heads[tag].shape[1] == 1):
            continue
        if tag == "oracle":
            full[tag] = y
        full[tag + "_trans"] = np.column_stack([y[:, :3], np.zeros((n, 3))])
        full[tag + "_rot"] = np.column_stack([np.zeros((n, 3)), y[:, 3:]])
    methods = list(full)
    Y = np.stack(list(full.values()))
    orient, dp = compose(Y, r0)
    assert np.max(abs(dp[:, 0])) < 1e-7
    shift = dp + start[:3] * 1e6 - gt[:, :3] * 1e6
    abs_add = cad_error(orient - gt_rot, shift)
    dyn_add = cad_error((orient - r0) - (gt_rot - gt_rot[0]), dp - gt_dp)
    np.testing.assert_allclose(dyn_add[0], v["motion_add"], atol=1e-5)
    if k["arm"] == "L":
        with np.load(replay.OUT / "errors" / name) as prev:
            np.testing.assert_allclose(abs_add[:2], prev["add"][:2], atol=1e-5)
    geo = angle((orient @ r0.T) @ (gt_rot[0] @ gt_rot.transpose(0, 2, 1)))
    abs_angle = angle(orient @ gt_rot.transpose(0, 2, 1))
    np.savez(
        OUT / "curves" / name,
        methods=methods,
        dp=dp,
        Y=Y,
        add=abs_add,
        dynamic_add=dyn_add,
        abs_shift=shift,
        angle=geo,
        abs_angle=abs_angle,
    )
    return v, truth, methods, Y, dp, abs_add, dyn_add, shift, geo, abs_angle


def scores(k, spec, tables):
    v, truth, methods, Y, dp, add, dyn, shift, geo, abs_angle = evaluate(k, spec)
    meta = replay.meta(k)
    n = len(v["x"])
    dx = dp[:, :, 0]
    axes = ["gx", "gy", "gz", "rx", "ry", "rz", "x", "y", "z"]
    gt = np.column_stack([truth, v["x"], v["y"], v["z"]])
    y = np.concatenate([Y, dp], 2)
    errors = np.abs(y - gt)
    scales = np.r_[SCALE, [1.0] * 3]
    static = v["adj_add"] <= 1
    strata = np.digitize(abs(v["x"]), [50, 250, 750], right=True)
    for j, m in enumerate(methods):
        oracle = m.startswith("oracle")
        key = dict(meta, method=m)
        z = replay.metrics(v, dx[j], shift[j, :, 0], add[j])
        row = dict(
            key,
            n=n,
            **{
                s: z[s]
                for s in (
                    "motion_mae",
                    "abs_mae",
                    "direction",
                    "slope",
                    "correlation",
                    "jitter",
                    "static_update",
                    "last_mag",
                    "step_error",
                    "rmse",
                    "worst",
                    "add",
                )
            },
            dynamic_add=dyn[j].mean(),
            last_add=add[j, -1],
            last_dynamic_add=dyn[j, -1],
            rotation=geo[j].mean(),
            abs_rotation=abs_angle[j].mean(),
            last_rotation=geo[j, -1],
            abs_translation=np.linalg.norm(shift[j], axis=1).mean(),
            translation=np.linalg.norm(dp[j] - gt[:, 6:], axis=1).mean(),
        )
        for i, axis in enumerate(axes):
            x = gt[:, i]
            p = y[j, :, i]
            step = abs(np.diff(p))
            sig = abs(x) * scales[i] > (50 if axis == "x" else 1)
            xc = x - x.mean()
            row[axis] = errors[j, :, i].mean()
            row[axis + "_last"] = errors[j, -1, i]
            row[axis + "_jitter"] = step.mean()
            row[axis + "_static"] = replay.mean(step[static])
            row[axis + "_gain"] = xc @ p / (xc @ xc) if sig.any() and xc @ xc > 0 else np.nan
            row[axis + "_corr"] = replay.corr(x, p) if sig.any() else np.nan
            row[axis + "_direction"] = replay.mean((np.sign(x[sig]) * p[sig] * scales[i]) > 1)
        tables["oracles" if oracle else "episodes"].append(row)
        if not oracle:
            for b in np.unique(strata):
                mask = strata == b
                tables["bins"].append(
                    dict(
                        key,
                        bin=b,
                        n=sum(mask),
                        x=errors[j, mask, 6].mean(),
                        angle=geo[j, mask].mean(),
                        dynamic_add=dyn[j, mask].mean(),
                    )
                )
        s = int(k["seed"])
        if not oracle and k["group"] == "plus" and s in replay.SLIPS and k["arm"] in ("L", replay.SLIPS[s]):
            for left in [30, 15, 5, 1]:
                t = n - left
                tables["windows"].append(
                    dict(
                        key,
                        before=left,
                        t=t,
                        tick=v["ticks"][t],
                        load_N=v["net"][t],
                        grip=v["grip"][t],
                        angle=v["angle"][t],
                        rotation_error=geo[j, t],
                        **{
                            a + "_" + field: value[i]
                            for field, value in [("true", gt[t]), ("pred", y[j, t]), ("error", errors[j, t])]
                            for i, a in enumerate(axes)
                        },
                    )
                )
    for a, b in [
        ("D", "E"),
        ("T1", "T1_repeat"),
        ("T2", "T2_repeat"),
        ("D", "D_swap"),
        ("T1", "T1_swap"),
        ("T2", "T2_swap"),
    ]:
        diff = abs(y[methods.index(a)] - y[methods.index(b)])
        tables["interventions"].append(dict(meta, method=a + "-" + b, **dict(zip(axes, diff.mean(0)))))


def contrasts(rows, spec):
    contrasts = [
        "C:A",
        "C:B",
        "D:C",
        "D:E",
        "F:C",
        "C:G",
        "D:G",
        "C:H",
        "D:H",
        "C:I",
        "D:I_history",
        "G:G_body",
        "G:G_command",
        "C:C_low0",
        "D:D_low0",
        "C:C_rgb0",
        "D:D_rgb0",
        "J:CNN",
        "T1:J",
        "T2:T1",
        "D:T2",
        "D:J",
        "D:D_swap",
        "T1:T1_swap",
        "T2:T2_swap",
        "K:D",
        "L:D",
        "L:K",
        "K:Jx5",
        "L:Jx5",
        "M:N",
        "M:D",
        "N:C",
        "M:Jx2",
        "N:Jx2",
        "Jx5:J",
        "Jx2:J",
    ]
    contrasts.extend(f"{tag}:{enc}_{tag}" for tag in ("C", "D", "F", "I", "I_history") for enc in ENC[1:])
    seed, reps = spec["bootstrap"]
    pairs = []
    stats = []
    for (arm,), block in replay.groups(rows, "arm").items():
        for group, subset in [("all", block)] + [(g, b) for (g,), b in replay.groups(block, "group").items()]:
            keys = ["x", "dynamic_add", "add", "rotation", "ry"]
            by_seed = replay.reduce_rows(subset, ["seed", "method"], keys)
            values = {s: {v["method"]: v for v in aa} for (s,), aa in replay.groups(by_seed, "seed").items()}
            boot = np.random.default_rng(seed).integers(len(values), size=(reps, len(values)))
            for tag in contrasts:
                a, b = tag.split(":")
                meta = {"arm": arm, "group": group, "contrast": tag}
                delta = np.array([[v[a][m] - v[b][m] for v in values.values()] for m in keys])
                for s, ds in zip(values, delta.T):
                    pairs.append(
                        dict(
                            meta,
                            seed=s,
                            left=values[s][a]["x"],
                            right=values[s][b]["x"],
                            **dict(zip(keys, ds)),
                        )
                    )
                for metric, d in zip(keys, delta):
                    lo, hi = np.percentile(d[boot].mean(1), [2.5, 97.5])
                    stats.append(
                        dict(
                            meta,
                            metric=metric,
                            seeds=len(d),
                            better=sum(d < 0),
                            same=sum(d == 0),
                            worse=sum(d > 0),
                            mean=d.mean(),
                            median=np.median(d),
                            lo=lo,
                            hi=hi,
                        )
                    )
    save("pairs", pairs)
    save("contrasts", stats)


def report():
    spec = config()
    tables = defaultdict(list)
    for i, k in enumerate(spec["rows"]):
        scores(k, spec, tables)
        dst = OUT / "features" / replay.paths(k)[1][:-4]
        taps = json.loads((dst / "layers.json").read_text())
        for field in ("stats", "attention"):
            tables[field].extend(dict(replay.meta(k), **r) for r in taps[field])
        if i % 20 == 0:
            print("report", i, flush=True)
    for key, items in tables.items():
        save(key, items)
        if key in ("windows", "attention"):
            continue
        tags = {"stats": ["layer", "mode"], "bins": ["method", "bin"]}.get(key, ["method"])
        values = [k for k in items[0] if k not in tags + ["seed", "arm", "group", "n"]]
        save(key + "_summary", replay.summary(items, ["arm", *tags], values))
    contrasts(tables["episodes"], spec)
    plot(spec)


def plot(spec):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

    def export(f, name):
        f.savefig(OUT / (name + ".png"), dpi=155, bbox_inches="tight")
        plt.close(f)

    rows = loop.nl.read(OUT / "episodes_summary.csv")
    selected = {r["method"]: r for r in rows if r["group"] == "all" and r["arm"] == "L"}
    methods = [
        "A",
        "B",
        "CNN",
        "J",
        "T1",
        "T2",
        "C",
        "D",
        "E",
        "F",
        "G",
        "H",
        "K",
        "L",
        "M",
        "N",
        "Jx2",
        "Jx5",
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 9), layout="constrained")
    for ax, key in zip(axes.flat, ["gx", "gy", "gz", "x", "rx", "ry", "rz", "dynamic_add"]):
        ax.barh(
            methods,
            [float(selected[m][key]) for m in methods],
            color=["#155988" if m not in ("J", "D", "K", "L") else "#bc521a" for m in methods],
        )
        ax.invert_yaxis()
        ax.set_title(key + " (" + ("°" if key.startswith("r") else "µm") + ")")
    fig.suptitle("L trajectories · out-of-fold motion errors · 30 base seeds")
    export(fig, "axes")
    pairs = loop.nl.read(OUT / "pairs.csv")
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), layout="constrained")
    for m, ax in zip(["C", "D", "F"], axes):
        for j, e in enumerate(ENC[1:]):
            data = [
                r
                for r in pairs
                if r["contrast"] == f"{m}:{e}_{m}" and r["group"] == "all" and r["arm"] == "L"
            ]
            ax.bar(
                [int(r["seed"]) - 1975000 + (j - 1) * 0.25 for r in data],
                [float(r["x"]) for r in data],
                width=0.25,
                label=e,
            )
        ax.axhline(0, color="black", lw=0.7)
        ax.set_ylabel(f"{m}  Δ MAE (µm)")
    axes[0].legend(ncol=3)
    axes[-1].set_xlabel("Base seed − 1975000")
    fig.suptitle("L · current minus random · negative favors current")
    export(fig, "paired")
    maps = defaultdict(list)
    for k in spec["rows"]:
        if k["arm"] != "L":
            continue
        with np.load(OUT / "features" / replay.paths(k)[1][:-4] / "positions.npz") as f:
            for tag in f:
                maps[k["seed"], tag].append(f[tag])
    fig, axes = plt.subplots(5, 2, figsize=(9, 12), layout="constrained")
    for ax, tag in zip(axes, ("cross1", "T1", "cross2", "T2", "D")):
        mean = np.mean([np.mean(z, 0) for (_, a), z in maps.items() if a == tag], 0)
        im = mean[:, 2].reshape(2, 11, 18)
        for a, side, matrix in zip(ax, ["Left", "Right"], im):
            h = a.imshow(matrix, vmin=0, vmax=im.max(), cmap="viridis")
            a.set_title(tag + " · " + side)
        fig.colorbar(h, ax=ax.tolist())
    fig.suptitle("L · per-token L2 response to past RGB replacement · shared scales within each row")
    export(fig, "positions")
    for k in spec["rows"]:
        s = int(k["seed"])
        normal = s == 1975000 and k["arm"] == "L" and k["group"] == "zero"
        if not normal and not (
            s in replay.SLIPS and k["group"] == "plus" and k["arm"] in ("L", replay.SLIPS[s])
        ):
            continue
        name = replay.paths(k)[1]
        with np.load(replay.OUT / "motion" / name) as f, np.load(OUT / "curves" / name) as c:
            v = dict(f)
            idx = list(c["methods"])
            dp = c["dp"]
            pred = c["Y"]
        fig, axes = plt.subplots(6, 1, figsize=(11, 13), sharex=True, layout="constrained")
        axes[0].plot(v["x"], label="CAD X")
        axes[0].plot(v["gx"], label="Grip X")
        axes[0].plot(-v["lever"], ls="--", label="Rotation contribution")
        axes[0].set_ylabel("Motion (µm)")
        for ax, truth, values, unit in [
            (axes[1], "x", dp[:, :, 0], "µm"),
            (axes[2], "ry", pred[:, :, 4], "°"),
            (axes[3], "gz", pred[:, :, 2], "µm"),
        ]:
            ax.plot(v[truth], color="black", lw=2, label="GT")
            for tag in ["C", "D", "F", "J", "K", "L"]:
                ax.plot(values[idx.index(tag)], lw=1.2, label=tag)
            ax.set_ylabel(f"{truth} ({unit})")
        axes[4].plot(v["grip"] / 600, label="Grip shift / 600 µm")
        axes[4].plot(v["angle"] / 2, label="Angle / 2°")
        axes[4].axhline(1, ls=":", color="black")
        axes[4].set_ylabel("Protection ratio")
        axes[5].plot(v["net"], label="Action peak", color="#8d327b")
        axes[5].set(ylabel="Load (N)", xlabel="Pre-action index")
        for ax in axes:
            if k["reason"] == "grasp_slip":
                ax.axvline(k["steps"], ls="--", color="red")
            ax.legend(ncol=7, fontsize=8)
            ax.grid(alpha=0.18)
        fig.suptitle(f"Source {k['arm']} · {s} · {k['group']} · {k['reason']} · OOF")
        export(fig, name[:-4])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["lock", "render", "features", "fit", "report"])
    parser.add_argument("--shard", type=int, choices=range(N))
    args = parser.parse_args()
    if args.stage == "lock":
        lock()
    elif args.stage == "render":
        if args.shard is None:
            parser.error("--shard required")
        kit(render, args.shard)
    elif args.stage == "features":
        kit(extract)
    elif args.stage == "fit":
        fit()
    else:
        report()
