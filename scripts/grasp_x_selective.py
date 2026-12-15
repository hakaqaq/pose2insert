"""Offline, zero-intercept spatial X readouts. Lock all heads before physical archive access."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import grasp_x_local_decoupling as local
import grasp_x_single_frame as s
import numpy as np
import torch
from bridge_exploration import write
from decoder_supervised import raw_pool

OUT = s.ROOT / "grasp-x-selective-supervision-v1"
GRID = (1e-6, 1e-4, 1e-2, 1.0, 100.0)
LEVELS = (0, -50, 50, -300, 300, -750, 750, -1250, 1250)
HEADS = ("H0", "H1", "H2", "H3", "H4", "H5")
ENC = s.prev.ENCODERS
CATEGORIES = ("pure", "near", "mixed", "large")


def nuisance(i):
    """Mirror each pair. Cycle signs/scales independently of X and split."""
    a, b, c, d = [(-1 if i & (1 << j) else 1) for j in range(4)]
    h = 1 if (i // 4) % 2 == 0 else 0.5
    # Y,Z,Rx,Ry,Rz. Marginalize inactive coordinates (preserve multiplicities).
    block = np.array(
        [
            [0, 0, h, 0, 0],
            [h, 0, 0, 0, 0],
            [1, b if c < 0 else 0, a, a * b if i // 16 == 1 else 0, d if c < 0 else 0],
            [
                0,
                h if i % 4 in (0, 3) else 0,
                0,
                h * d if i % 4 in (2, 3) else 0,
                h * c * d if i % 4 in (1, 3) else 0,
            ],
        ],
        float,
    )
    return np.vstack([np.zeros(5), block, -block])


def design(data):
    # One shared image per distinct (context, physical displacement).
    poses = {}
    rows = []

    def add(i, arm, x, v):
        tag = (i, x, *v)
        idx = poses.setdefault(tag, len(poses))
        rows.append(
            {"index": idx, "episode": int(data["episode"][i]), "split": data["split"][i], "arm": arm, "x": x}
        )

    for split, n in (("train", 48), ("validation", 8)):
        ids = np.flatnonzero(data["split"] == split)
        assert len(ids) == n
        for seq, i in enumerate(ids):
            if split == "train":
                for arm, active in zip(HEADS, ([], [], [2], [0, 2], [0, 1, 2, 4], range(5)), strict=True):
                    mask = np.isin(range(5), active)
                    for x in LEVELS[:5] if arm == "H0" else LEVELS:
                        for v in nuisance(seq) * mask:
                            add(i, arm, x, v)
            else:
                # Shared validation includes a held amplitude and held combinations.
                v = nuisance(seq)
                joint = np.array([0.5, (-1) ** seq, 1, 0.5 * (-1) ** (seq // 2), (-1) ** (seq // 4)])
                for x in (-50, 50, -300, 300, -750, 750, -1250, 1250):
                    add(i, "pure", x, v[0])
                for x in (0, -25, 25):
                    for r in (v[1], v[2], v[3], joint, np.eye(5)[3]):
                        for sign in (-1, 1):
                            add(i, "near", x, r * sign)
                for x in (-150, 150, -350, 350):
                    for r in (v[3], joint):
                        for sign in (-1, 1):
                            add(i, "mixed", x, r * sign)
                for x in (-1000, 1000):
                    for r in (v[0], joint, -joint, v[3], -v[3]):
                        add(i, "large", x, r)
    return list(poses), rows


def constants():
    p = np.asarray(s.base.locked_pose(), np.float32).astype(float)
    cal = json.loads(s.base.CAL.read_text())
    assert cal["count"] == 217 and cal["cad_sha256"] == s.digest(s.base.POINTS)
    std = np.array([cal["std_mm_deg"]["std_" + a] for a in local.AXES])
    return p, np.r_[std[:3] / 1000, np.deg2rad(std[3:])]


@torch.no_grad()
def prepare(out):
    cache, data = raw_pool()
    p, h = constants()
    probes, renderer = s.frozen()
    tags, rows = design(data)
    cfg = {
        "source": str(cache),
        "prior": p.tolist(),
        "sigma_m_rad": h.tolist(),
        "grid": GRID,
        "calibration": str(s.base.CAL),
        "encoders": str(s.prev.OUT / "manifest.json"),
        "levels": LEVELS,
        "validation": CATEGORIES,
        "training_total_weight": 48 * 5,
        "feature": "CPU singleton 396x128 spatial obs-ref float32; float64 ridge",
        "units": "x um, nuisance in training sigma, left TCP rotations",
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    write(out / "design.csv", rows)
    plan = [
        dict(
            index=j,
            episode=int(data["episode"][i]),
            split=data["split"][i],
            x=x,
            **dict(zip(local.N, v, strict=True)),
        )
        for j, (i, x, *v) in enumerate(tags)
    ]
    write(out / "poses.csv", plan)
    banks = {
        k: np.lib.format.open_memmap(
            out / (k + ".npy"), mode="w+", dtype=np.float32, shape=(len(tags), 396 * 128)
        )
        for k in ENC
    }
    print("LOCKED", len(tags), len(rows), flush=True)
    invalid = {}
    for i in sorted({t[0] for t in tags}):
        frame = {
            k: data[k][i : i + 1]
            for k in (
                "valid",
                "joint_position_m",
                "reference_m",
                "arm_q",
                "tcp_in_fixture",
                "opening_m",
                "previous_action",
                "reference_error",
            )
            if k in data
        }
        frame["reference_error"] = np.zeros((1, 6))
        frame["low"] = s.poses(frame)[0]
        ref = local.render(renderer, p, frame, "ref", invalid)
        if ref is None:
            raise ValueError((i, invalid))
        frame["images"] = torch.from_numpy(ref)
        fs = {k: s.Frame(ctx, frame) for k, (ctx, _) in probes.items()}
        for j, (idx, x, *v) in enumerate(tags):
            if i != idx:
                continue
            delta = np.r_[x * 1e-6, h[1:] * v]
            rgb = local.render(renderer, local.move(p, delta), frame, j, invalid) if delta.any() else ref
            if rgb is None:
                continue
            for k, f in fs.items():
                banks[k][j] = local.spatial(f.encode(rgb)) - local.spatial(f.m)
        print("CONTEXT", data["split"][i], data["episode"][i], len(invalid), flush=True)
    for bank in banks.values():
        bank.flush()
    (out / "invalid.json").write_text(json.dumps(invalid) + "\n")


def fit(out):
    """Weighted form of memory_delta_probe.run. Compress repeated rows exactly."""
    cfg = json.loads((out / "config.json").read_text())
    invalid = json.loads((out / "invalid.json").read_text())
    tags = s.prev.read_csv(out / "poses.csv")
    rows = s.prev.read_csv(out / "design.csv")
    # A missing design point would invalidate the predeclared balance.
    if invalid:
        raise ValueError(f"Unbalanced rendering design: {invalid}")
    assert tuple(cfg["grid"]) == GRID and not (out / "locked.npz").exists()
    dev = "cuda"
    val = {c: [int(r["index"]) for r in rows if r["arm"] == c] for c in CATEGORIES}
    y = torch.tensor([float(r["x"]) for r in tags], dtype=torch.float64, device=dev)
    options = []
    held = []
    locked = {}
    for enc in ENC:
        x = torch.as_tensor(np.load(out / (enc + ".npy")), device=dev, dtype=torch.float64)
        assert x.isfinite().all()
        for head in HEADS:
            block = [r for r in rows if r["arm"] == head]
            assert len(s.groups(block, "episode")) == 48 and all(
                r["split"] == "train" and abs(int(r["x"])) != 1000 for r in block
            )
            ids, counts = np.unique([int(r["index"]) for r in block], return_counts=True)
            train = x[ids]
            weight = torch.tensor(counts, device=dev, dtype=x.dtype) / len(block)
            norm = (weight @ train.square().sum(1)).sqrt()
            multiplier = (weight * cfg["training_total_weight"]).sqrt()
            design = train * (multiplier / norm)[:, None]
            gram = design @ design.T
            target = y[ids] * multiplier
            best = (np.inf, 0)
            for lam in GRID:
                reg = gram.clone()
                reg.diagonal().add_(lam)
                dual = torch.linalg.solve(reg, target)
                w = (design.T @ dual) / norm
                errors = (x @ w - y).abs()
                scores = {c: errors[ind].mean().item() for c, ind in val.items()}
                score = float(np.mean(list(scores.values())))
                row = dict(
                    encoder=enc,
                    head=head,
                    lam=lam,
                    scale=norm.item(),
                    unique=len(ids),
                    exposures=len(block),
                    train=(weight @ errors[ids]).item(),
                    **scores,
                    balanced=score,
                )
                options.append(row)
                if (score, -lam) < best:
                    best = (score, -lam)
                    winner = row
                    coef = w
            assert np.isfinite(best[0])
            key = enc + "_" + head
            locked[key] = coef.cpu().numpy()
            locked[key + "_lambda"] = winner["lam"]
            locked[key + "_scale"] = winner["scale"]
            winner["selected"] = 1
            preds = (x @ coef).cpu().numpy()
            for c, indices in val.items():
                for j in indices:
                    held.append(
                        dict(
                            encoder=enc,
                            head=head,
                            category=c,
                            **tags[j],
                            pred=preds[j],
                            error=preds[j] - float(tags[j]["x"]),
                        )
                    )
            print("FIT", key, winner["lam"], best[0], flush=True)
    write(out / "selection.csv", options)
    write(out / "validation.csv", held)
    np.savez(out / "locked.npz", **locked)
    print("COMPLETE fit", len(options), len(held), flush=True)


def estimate(d, p, renderer, probes, weights):
    """One real RGB and one shared prior render. No labels or candidate selection."""
    t0 = perf_counter()
    img = local.prev.render(renderer, p, d)
    render_ms = (perf_counter() - t0) * 1000
    contexts = {}
    for enc, (ctx, _) in probes.items():
        t0 = perf_counter()
        f = s.Frame(ctx, d)
        obs = local.spatial(f.m)
        diff = (obs - local.spatial(f.encode(img))).astype(float)
        encode_ms = (perf_counter() - t0) * 1000
        t0 = perf_counter()
        u = weights[enc] @ diff
        read_ms = (perf_counter() - t0) * 1000
        contexts[enc] = (f, u, {"render_ms": render_ms, "encode_ms": encode_ms, "six_heads_ms": read_ms})
    return contexts


def attribute(meta, d, renderer, probes, weights, contexts, grid, need, tables):
    """Archived GT combinations are diagnostic only. Re-render because old scalar q cannot recover d."""
    assert len(grid) == 64
    curves = {enc: np.full((2, 32, len(HEADS)), np.nan) for enc in ENC}
    for row in grid:
        x, idx = "TP".index(row["x"]), int(row["mask"])
        pp = x == 1 and idx == 0
        if not pp:
            pose = np.array([float(row["candidate_" + k]) for k in s.base.POSE])
            rgb = local.prev.render(renderer, pose, d)
        for enc, (f, u, _) in contexts.items():
            if pp:
                curves[enc][x, idx] = u
            else:
                diff = (local.spatial(f.m) - local.spatial(f.encode(rgb))).astype(float)
                np.testing.assert_allclose(probes[enc][1] @ diff, float(row[enc]), rtol=0, atol=1e-6)
                curves[enc][x, idx] = weights[enc] @ diff
    for enc, values in curves.items():
        assert np.isfinite(values).all()
        for method, (t, p) in zip(HEADS, values.transpose(2, 0, 1), strict=True):
            ident = dict(meta, encoder=enc, method=method)
            for x, q in zip("TP", (t, p)):
                tables["shapley"].append(dict(ident, x=x, **local.shapley(-q)))
            pp, pt, tp, tt = p[0], p[-1], t[0], t[-1]
            terms = dict(zip(local.prev.TERMS, (tt, pt - tt - need, tp - tt, pp - pt - tp + tt), strict=True))
            np.testing.assert_allclose(sum(terms.values()), pp - need, rtol=0, atol=1e-8)
            tables["components"].append(
                dict(
                    ident,
                    PP=pp,
                    PT=pt,
                    TP=tp,
                    TT=tt,
                    **terms,
                    pure_gain=(pt - tt) / need if abs(need) > s.NEAR_UM else None,
                    other_at_prior=pp - pt,
                    error=pp - need,
                )
            )
    return np.stack(list(curves.values()))


def comparisons(results):
    pairs = []
    for (group, seed), block in s.groups(results, "group", "seed"):
        by = {(r["encoder"], r["method"]): r for r in block}
        assert len(by) == len(block) == 2 + len(ENC) * (4 + len(HEADS))
        for (enc, m), r in by.items():
            if m not in HEADS:
                continue
            refs = [("base", "A"), ("base", "B"), (enc, "C")]
            if m != "H0":
                refs.append((enc, HEADS[HEADS.index(m) - 1]))
            if enc == "current":
                refs.extend((e, m) for e in ENC[1:])
            for key in refs:
                b = by[key]
                pairs.append(
                    dict(
                        group=group,
                        seed=seed,
                        encoder=enc,
                        method=m,
                        ref_encoder=key[0],
                        ref=key[1],
                        **{
                            k: float(r[k]) - float(b[k])
                            for k in ("abs_um", "ADD_mm", "mm", "deg", "abs_update_um")
                        },
                    )
                )
    return pairs


def summarize(out):
    # Load both historical and new seed keys from the same persisted representation.
    tables = {k: s.prev.read_csv(out / (k + ".csv")) for k in ("results", "components", "shapley")}
    # The previous experiment attributed C alone and stored no method column.
    for row in tables["shapley"]:
        if not row["method"]:
            row["method"] = "C"
    write(out / "shapley.csv", tables["shapley"])
    rows = tables["results"]
    write(out / "paired.csv", comparisons(rows))
    summary = []
    for (group, enc, method), block in s.groups(rows, "group", "encoder", "method"):
        for section, b in (("all", block), ("near", [r for r in block if int(r["near"])])):
            if not b:
                continue
            counts = ("correct", "dead", "improve", "tie", "worse", "add_improve", "invalid_pose")
            metrics = (
                "abs_um",
                "x_mm",
                "mm",
                "deg",
                "ADD_mm",
                "abs_update_um",
                "gain",
                "render_ms",
                "encode_ms",
                "six_heads_ms",
                "init_ms",
            )
            summary.append(
                dict(
                    group=group,
                    encoder=enc,
                    method=method,
                    subset=section,
                    n=len(b),
                    n_gain=sum(r["gain"] not in (None, "") for r in b),
                    **{k: sum(int(r[k]) for r in b) for k in counts},
                    **{k: s.avg(b, k) for k in metrics if k in b[0]},
                )
            )
    write(out / "summary.csv", summary)
    for name, cols, keys in [
        ("shapley", ("group", "encoder", "method", "x"), [*local.N, "y_rx"]),
        (
            "components",
            ("group", "encoder", "method"),
            [*local.prev.TERMS, "other_at_prior", "error", "pure_gain"],
        ),
    ]:
        totals = []
        for ids, block in s.groups(tables[name], *cols):
            r = dict(zip(cols, ids, strict=True), n=len(block))
            for k in keys:
                v = np.array([a[k] for a in block if a[k] not in ("", None)], float)
                r[k] = v.mean()
                r["abs_" + k] = abs(v).mean()
            totals.append(r)
        write(out / (name + "_summary.csv"), totals)


@torch.no_grad()
def evaluate(out):
    dest = out / "diagnostic"
    with np.load(out / "locked.npz") as z:
        weights = {e: np.stack([z[e + "_" + m] for m in HEADS]) for e in ENC}
    p, _ = constants()
    np.testing.assert_array_equal(p, json.loads((out / "config.json").read_text())["prior"])
    probes, renderer = s.frozen()
    cad = s.base.surface()
    dest.mkdir(exist_ok=False)
    frames = s.load_frames()
    tables = {k: s.prev.read_csv(local.OUT / (k + ".csv")) for k in ("results", "components", "shapley")}
    grids = dict(s.groups(s.prev.read_csv(local.OUT / "coalitions.csv"), "group", "seed"))
    attrib = {}
    for (group, seed), (_, a) in frames.items():
        d = local.prev.inputs(a)
        meta = {"group": group, "seed": seed}
        contexts = estimate(d, p, renderer, probes, weights)
        outcomes = []
        for enc, (_, u, _) in contexts.items():
            for val in u:
                pose = p.copy()
                pose[0] += val * 1e-6
                outcomes.append((enc, "native", "D", 0, p, pose, "", val))
        # The single-frame evaluator calls a prior-only X update D.
        rows = s.evaluate(meta, a, outcomes, renderer, cad)
        for method, r in zip(HEADS * len(ENC), rows, strict=True):
            r.pop("arm")
            r.update(method=method, **contexts[r["encoder"]][2])
            tables["results"].append(r)
        attrib[f"{group}_{seed}"] = attribute(
            meta, d, renderer, probes, weights, contexts, grids[group, str(seed)], rows[0]["need_um"], tables
        )
        print("REAL", group, seed, flush=True)
    np.savez(dest / "responses.npz", encoders=ENC, methods=HEADS, x=("T", "P"), **attrib)
    for k, rows in tables.items():
        write(dest / (k + ".csv"), rows)
    summarize(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "fit", "evaluate", "report"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.stage == "fit":
        fit(args.output)
    elif args.stage == "report":
        summarize(args.output / "diagnostic")
        print("COMPLETE report")
    else:
        if args.stage == "prepare":
            args.output.mkdir(exist_ok=False)
        from isaaclab.app import AppLauncher

        app = AppLauncher(
            headless=True,
            device="cpu",
            kit_args="--/persistent/isaac/asset_root/cloud=" + str(s.ROOT.parent.parent / "official"),
        ).app
        try:
            if args.stage == "prepare":
                prepare(args.output)
            else:
                evaluate(args.output)
            print("COMPLETE", args.stage, flush=True)
        except Exception:
            import traceback

            traceback.print_exc()
            raise
        finally:
            app.close()
