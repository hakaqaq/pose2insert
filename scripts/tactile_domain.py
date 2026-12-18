"""Frozen nominal probes under paired image-domain shifts. No simulator or policy."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
import tactile_probe as p

OUT = p.OUT.parent / "tactile-encoder-domain-robustness-v1"
BG = p.OUT.parent.parent / "ws-rgb/no_contact.npz"
ORDER = p.d.LIDS + [i for i in range(len(p.ROWS)) if i not in p.d.LIDS]
COL = list(range(12)) + [36, 37]
FOLD = [next(j for j, f in enumerate(p.FOLDS) if row["seed"] in f["test"]) for row in p.ROWS]
LEVELS = {
    "registration": [0.25, 0.5],
    "gain": [0.05, 0.1],
    "brightness": [3, 8],
    "noise": [1, 2],
    "blur": [0.3, 0.6],
    "delay": [1, 2],
}
COND = ["clean"] + [f"{k}{j}" for k in LEVELS for j in [1, 2]]
LAYERS = {"A": "A", "B": "B", "C": "C", "D": "D1", "E": "D", "F": "E", "I": "I18", "IF": "I18E"}
SEED = 20261218


def tags():
    for enc in p.ENC:
        for layer in (LAYERS if enc == "current" else ("D", "E")):
            for view in (["obs"] if layer == "I" else ["obs", "diff"]):
                name = "base" if layer in ("A", "I") else enc
                key = (layer if enc == "current" else enc[-2:] + layer) + "_" + view
                yield key, f"{name}_{LAYERS[layer]}_{view}"


TAGS = dict(tags())
MODELS = [k + "_" + w for k in TAGS for w in (["full"] if k.startswith(("I_", "F_")) else ["full", "p128"])]


def import_math():
    # Load the installed math module alone. Its package __init__ imports USD/Kit.
    name = "isaaclab.utils.math"
    if name not in sys.modules:
        path = Path(importlib.util.find_spec("isaaclab").origin).parent / "utils/math.py"
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)


def randoms(i):
    rng = np.random.default_rng([SEED, i])
    theta = rng.uniform(0, 2 * np.pi, 2)
    return dict(
        direction=np.stack([np.cos(theta), np.sin(theta)], 1).tolist(),
        gain=rng.choice([-1, 1], (2, 3)).tolist(),
        brightness=rng.choice([-1, 1], 2).tolist(),
        noise=int(rng.integers(1, 2**60)),
    )


def plan():
    return dict(
        source=p.design(),
        base="512006d",
        tags=TAGS,
        models=MODELS,
        fold=FOLD,
        order=ORDER,
        levels=LEVELS,
        conditions=COND,
        instances=[randoms(i) for i in range(len(p.ROWS))],
        seed=SEED,
        protocol="L only fit/validation. Original t=1,11,...,241. Fold-specific double precision Ridge. Compare held-out L, A and B separately. Slip cases separate. Stages first, short (<30), warm, precontact excluding first, contact to first inserted, after, all.",
        pixels="FP32 DN [0,255], retain sub-DN. Registration fixed radius, independent angles, bilinear border replicate. Gain signed per channel about ws-rgb/no_contact. Brightness per side signed. Gaussian iid CUDA float32 per trajectory seed. Isotropic Gaussian 5x5 normalized, replicate. Lag 1/2 frames clamped at episode start. No shift to CAD or robot.",
        primary="L, all 30 seeds, native full, obs E vs A and E vs 71/72/73E for absolute equivalent error and dynamic equivalent error. E vs D dynamic noise and delay. E diff vs E obs. Each strength separately. Positive DiD = comparator degradation minus focal degradation for errors. 20000 seed bootstrap. Other diagnostics exploratory.",
        anchor="Same fitted delta coefficient applied to difference in perturbed and clean first feature, added to dynamic prediction only as diagnostic counterfactual for isolating cancellation. No GT in features.",
        geometry="Independent absolute probe relative to fixed prior; dynamic metrics relative to first frame. 39500 um lever. CAD ADD and tip on absolute probe. Jitter adjacent absolute predicted CAD ADD. Static adjacent true CAD ADD <=1 um. Contact and peak force proxy previous action.",
        timing="255 frames one network 0.301s steady, 16384 ADD states 0.023s. Estimated 95-125 minutes, ~20-30 GB retained, no persistent feature tensors.",
    )


def raw(x):
    # Match the correctly rounded CPU FP32 division in tactile_probe for all 256 DN.
    return (x.flatten(1).double() / 255).float()


def extract(net, x, low, enc):
    cnn = []

    def hook(m, args, z):
        cnn.append(torch.stack(z.chunk(2, dim=-1), 1).permute(0, 1, 3, 4, 2).reshape(len(z), -1))

    h = net.image.cnn.register_forward_hook(hook) if enc == "current" else None
    try:
        spatial = p.temporal.tokens(net, x, low)
    finally:
        if h is not None:
            h.remove()
    lag = torch.zeros(1, dtype=torch.long, device="cuda")
    single = torch.cat([net.history_memory(v[:, None], lag)[0] for v in spatial.split(32)])
    hist = torch.cat(list(p.history(net, spatial)))
    out = {"D": single[:, :396].flatten(1), "E": hist[:, :396].flatten(1)}
    if enc == "current":
        out.update(A=raw(x), B=torch.cat(cnn), C=spatial[:, :396].flatten(1), F=hist[:, -1])
    return out


def features(net, x, low, enc, ref, actor):
    obs = extract(net, x, low, enc)
    prefix = "" if enc == "current" else enc[-2:]
    for layer, v in obs.items():
        for view, z in (("obs", v), ("diff", v - ref[layer])):
            yield prefix + layer + "_" + view, z
            if layer == "F":
                yield "IF_" + view, torch.cat((actor, z), 1)
    if enc == "current":
        yield "I_obs", actor


def atomic(path, **data):
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, **data)
    tmp.replace(path)


def fit_tag(tag, raw, y):
    hist = p.OUT / "validation" / (TAGS[tag] + ".csv")
    with hist.open() as f:
        old = {(int(v["fold"]), v["version"], v["task"]): float(v["selected"]) for v in csv.DictReader(f)}
    z = p.tensor(raw)
    x = z[:, 1:].flatten(0, 1)
    anchor = z[:, :1].expand(-1, len(p.T), -1).flatten(0, 1)
    prep = {}
    for j, pieces in p.folds_for(y, (x, anchor), [18] if tag.startswith("IF_") else [], prep):
        save = {k + "_" + n: v.cpu().numpy() for k, vs in prep.items() for n, v in vs.items()}
        for kind, parts in pieces.items():
            c, b, st = parts["state"]
            d, _, st2 = parts["delta"]
            c[:, 6:12] = d[:, 6:12]
            b[6:12] = 0
            for v in st + st2:
                assert old[j, kind, v["task"]] == v["selected"], (tag, j, kind, v)
                save[kind + "_lambda_" + v["task"]] = v["selected"]
            save[kind + "_coef"] = c[:, COL].cpu().numpy()
            save[kind + "_bias"] = b[COL].cpu().numpy()
        atomic(OUT / "readouts" / f"{tag}_{j}.npz", fold=j, **save)
    print("FIT", tag, round(time.monotonic() - START, 1), flush=True)


def fit():
    # Only the context, trajectories and original OOF predictions are needed here.
    p.design()
    assert all(p.source(i).exists() and p.context(i).exists() for i in ORDER)
    assert not OUT.exists()
    OUT.mkdir()
    for k in ("readouts", "clean", "shift"):
        (OUT / k).mkdir()
    p.u.write(OUT / "manifest.json", plan())
    y, simple, phase = p.labels()
    with np.load(p.OUT / "targets.npz") as old:
        np.testing.assert_array_equal(y, old["truth"])
        np.testing.assert_array_equal(phase, old["phase"])
    atomic(OUT / "targets.npz", y=y[:, COL], phase=phase, actor=simple["I18"])
    idx = torch.tensor([0, *p.T], device="cuda")
    for enc, net in p.models():
        bank = {}
        for index, i in enumerate(p.d.LIDS):
            x, cad, low = p.temporal.context(i)
            actor = torch.tensor(simple["I18"][p.span(i)], device="cuda")
            ref = extract(net, cad, low, enc)
            for key, v in features(net, x, low, enc, ref, actor):
                bank.setdefault(key, []).append(v[idx].cpu().numpy())
            if index % 20 == 0:
                print("SUPPORT", enc, index, round(time.monotonic() - START, 1), flush=True)
        for key in list(bank):
            fit_tag(key, np.stack(bank.pop(key)), y)
        assert not net.training and all(not param.requires_grad for param in net.parameters())
    assert len(list((OUT / "readouts").glob("*.npz"))) == 5 * len(TAGS)
    p.u.write(
        OUT / "locked.json", dict(models=MODELS, readouts=len(TAGS) * 5, elapsed=time.monotonic() - START)
    )
    print("LOCKED", len(MODELS), flush=True)


def domains(i, x):
    """Shift real camera frames only. All networks index a single generated bank."""
    n, s, h, w, c = x.shape
    x = x.float()
    cfg = randoms(i)
    bg = torch.as_tensor(np.load(BG)["rgb"], device="cuda", dtype=x.dtype)

    def arr(k):
        return torch.tensor(cfg[k], device="cuda", dtype=x.dtype)

    image = x.permute(0, 1, 4, 2, 3).reshape(n * s, c, h, w)
    yy, xx = torch.meshgrid(torch.arange(h, device="cuda"), torch.arange(w, device="cuda"), indexing="ij")
    base = torch.stack([xx, yy], -1)
    bounds = x.new_tensor([w - 1, h - 1])
    noise = torch.randn(
        x.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(cfg["noise"])
    )
    for key in COND[1:]:
        kind = key[:-1]
        a = LEVELS[kind][int(key[-1]) - 1]
        border = 0.0
        if kind == "registration":
            coords = base - arr("direction")[:, None, None, :] * a
            border = float(((coords < 0) | (coords > bounds)).any(-1).float().mean())
            grid = (coords * 2 / bounds - 1).repeat(n, 1, 1, 1)
            out = F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=True)
            v = out.view(n, s, c, h, w).permute(0, 1, 3, 4, 2)
        elif kind == "blur":
            k = torch.exp(-0.5 * (torch.arange(-2, 3, device=x.device) / a) ** 2)
            kernel = torch.outer(k, k)
            kernel /= kernel.sum()
            out = F.conv2d(F.pad(image, (2,) * 4, mode="replicate"), kernel.expand(3, 1, 5, 5), groups=3)
            v = out.view(n, s, c, h, w).permute(0, 1, 3, 4, 2)
            border = 1 - (h - 4) * (w - 4) / (h * w)
        elif kind == "gain":
            v = x + (x - bg) * arr(kind)[:, None, None, :] * a
        elif kind == "brightness":
            v = x + arr(kind)[:, None, None, None] * a
        elif kind == "noise":
            v = x + noise * a
        else:
            assert kind == "delay"
            v = x[(torch.arange(n, device=x.device) - a).clamp_min(0)]
            assert torch.equal(v[a:], x[:-a]) and torch.equal(v[:a], x[:1].expand_as(v[:a]))
        lo = (v < 0).float().mean()
        hi = (v > 255).float().mean()
        v = v.clamp(0, 255).contiguous()
        yield key, v, torch.stack([lo, hi, v.new_tensor(border), (v - x).square().mean().sqrt()])


def load_heads():
    assert json.loads((OUT / "locked.json").read_text())["models"] == MODELS
    out = {}
    for j in range(5):
        for tag in TAGS:
            with np.load(OUT / "readouts" / f"{tag}_{j}.npz") as f:
                assert int(f["fold"]) == j
                out[j, tag] = [
                    (MODELS.index(tag + "_" + k), p.tensor(f[k + "_coef"]), p.tensor(f[k + "_bias"]))
                    for k in ("full", "p128")
                    if k + "_coef" in f
                ]
    return out


def previous():
    refs = []
    for m in MODELS:
        key, width = m.rsplit("_", 1)
        with np.load(p.file(TAGS[key])) as f:
            refs.append(f[width + "_real"][:, COL])
    return np.stack(refs)


def evaluate(shift):
    assert json.loads((OUT / "manifest.json").read_text()) == plan()
    heads = load_heads()
    actors = np.load(OUT / "targets.npz")["actor"]
    nets = list(p.models())
    if shift:
        assert json.loads((OUT / "nominal.json").read_text())["observations"] == p.N
    else:
        old = previous()
    errors = []
    for count, i in enumerate(ORDER):
        folder = "shift" if shift else "clean"
        dest = OUT / folder / f"{i}.npz"
        if not dest.exists():
            x, cad, low = p.temporal.context(i)
            n = len(x)
            actor = torch.tensor(actors[p.span(i)], device=x.device)
            with np.load(p.source(i)) as a:
                assert np.array_equal(a["rgb"][:n], x.cpu().numpy())
                invalid = (~a["valid"][:n]).sum(axis=(0, 2, 3))
                available = a["available"][:n]
                assert available.all() and not invalid.any(), (i, invalid)
            dom = list(domains(i, x)) if shift else []
            views = [("clean", x, None)] + dom
            pred = torch.empty((len(views), len(MODELS), n, 14), device=x.device)
            first = torch.empty((len(views), len(MODELS), 6), dtype=torch.double, device=x.device)
            energy = torch.empty((len(views), len(TAGS), 2), dtype=torch.double, device=x.device)
            for enc, net in nets:
                ref = extract(net, cad, low, enc)
                observed = {}
                for a, (_, rgb, _) in enumerate(views):
                    for tag, v in features(net, rgb, low, enc, ref, actor):
                        if a == 0:
                            observed[tag] = v
                        orig = observed[tag]
                        energy[a, list(TAGS).index(tag)] = torch.stack(
                            [(v - orig).square().sum(), orig.square().sum()]
                        )
                        inp = v.double()
                        for b, c, bias in heads[FOLD[i], tag]:
                            est = inp @ c + bias
                            first[a, b] = est[0, 6:12]
                            est[:, 6:12] = (inp - inp[:1]) @ c[:, 6:12]
                            pred[a, b] = est
            vals = pred.cpu().numpy()
            assert np.isfinite(vals).all() and not vals[:, :, 0, 6:12].any()
            if not shift:
                atomic(dest, pred=vals[0], invalid=invalid)
            else:
                np.testing.assert_array_equal(vals[0], np.load(OUT / "clean" / f"{i}.npz")["pred"])
                assert [k for k, _, _ in dom] == COND[1:]
                atomic(
                    dest,
                    pred=vals[1:],
                    anchor=(first[1:] - first[:1]).cpu().numpy(),
                    energy=energy[1:].cpu().numpy(),
                    pixels=torch.stack([v for _, _, v in dom]).cpu().numpy(),
                    invalid=invalid,
                )
        if not shift:
            result = np.load(dest)["pred"]
            expected = old[:, p.span(i)]
            np.testing.assert_allclose(result, expected, atol=1e-6, rtol=1e-6)
            errors.append(np.max(abs(result - expected), axis=(1, 2)))
        if count % 5 == 0 or count in (86, 260):
            print(
                folder,
                count + 1,
                i,
                round(time.monotonic() - START, 1),
                torch.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )
    assert all(
        not net.training and all(not q.requires_grad and q.grad is None for q in net.parameters())
        for _, net in nets
    )
    if not shift:
        p.u.write(
            OUT / "nominal.json",
            dict(
                observations=p.N,
                max_error=np.max(errors, axis=0),
                models=MODELS,
                elapsed=time.monotonic() - START,
            ),
        )
    print(folder.upper() + "_OK", len(ORDER), round(time.monotonic() - START, 1), flush=True)


if __name__ == "__main__":
    START = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["fit", "clean", "shift"])
    cmd = parser.parse_args().cmd
    with torch.no_grad():
        import_math()
        if cmd == "fit":
            fit()
        else:
            evaluate(cmd == "shift")
