"""Frozen H5 inputs, zero-intercept linear and linear-plus-quadratic dual Ridge."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import grasp_x_selective as h
import numpy as np
import torch
from bridge_exploration import write
from frozen_adaptation import SOURCE, digest, load_manifest

OUT = h.s.ROOT / "grasp-x-nonlinear-readout-v1"
ENC = h.ENC
read = h.s.prev.read_csv
OFFSETS = {"zero": 0, "minus_half": -0.5, "plus_half": 0.5, "minus": -1, "plus": 1}


def fit(out):
    if out.exists():
        raise FileExistsError(out)
    src = h.OUT
    config = json.loads((src / "config.json").read_text())
    assert not json.loads((src / "invalid.json").read_text()) and tuple(config["grid"]) == h.GRID
    rows = read(src / "design.csv")
    idx, ct = np.unique([int(r["index"]) for r in rows if r["arm"] == "H5"], return_counts=True)
    val = [r for r in rows if r["split"] == "validation"]
    vi = np.array([int(r["index"]) for r in val])
    cats = np.array([r["arm"] for r in val])
    assert len(idx) == 3888 and (ct == 1).all() and len(vi) == 512 and not set(vi) & set(idx)
    target = np.array([float(r["x"]) for r in read(src / "poses.csv")])
    t = torch.tensor(target[idx], device="cuda")
    sw = torch.tensor(ct * config["training_total_weight"] / ct.sum(), device="cuda").sqrt()
    scores = []
    held = []
    bank = {"idx": idx}

    def report(enc, kind, lam, err):
        mae = {k: np.mean(np.abs(err[cats == k])) for k in h.CATEGORIES}
        r = dict(encoder=enc, kind=kind, lam=lam, **mae, balanced=np.mean(list(mae.values())))
        scores.append(r)
        return r

    report("base", "zero", None, -target[vi])
    old = np.load(src / "locked.npz")
    for e in ENC:
        a = np.load(src / (e + ".npy"), mmap_mode="r")
        train = torch.tensor(a[idx], device="cuda", dtype=torch.float64)
        valid = torch.tensor(a[vi], device="cuda", dtype=torch.float64)
        key = e + "_H5"
        scale = old[key + "_scale"].item()
        np.testing.assert_allclose((train.square().sum(1).mean()).sqrt().item(), scale, rtol=1e-12)
        bank[e + "_scale"] = scale
        linear = torch.tensor(old[key], device="cuda")
        ref = (valid @ linear).cpu().numpy()
        z = train / scale
        g = z @ z.T
        gv = (valid / scale) @ z.T
        for k in ("L", "Q"):
            gram = g if k == "L" else g + g.square()
            cross = gv if k == "L" else gv + gv.square()
            gram = sw[:, None] * gram * sw[None, :]
            best = (np.inf, 0)
            for lam in h.GRID:
                reg = gram.clone()
                reg.diagonal().add_(lam)
                coeff = sw * torch.linalg.solve(reg, sw * t)
                pred = (cross @ coeff).cpu().numpy()
                r = report(e, k, lam, pred - target[vi])
                if (r["balanced"], -lam) < best:
                    best = (r["balanced"], -lam)
                    winner = r
                    selected = coeff
                    values = pred
            winner["selected"] = 1
            if k == "L":
                assert -best[1] == old[key + "_lambda"]
                winner["max_replay_um"] = np.max(abs(values - ref))
                np.testing.assert_allclose(values, ref, rtol=0, atol=1e-4)
                bank[e + "_L"] = old[key]
            else:
                bank[e + "_Q"] = selected.cpu().numpy()
            bank[e + "_" + k + "_lambda"] = -best[1]
            held.extend(dict(encoder=e, kind=k, **r, pred=u) for r, u in zip(val, values, strict=True))
            print("LOCK", winner, flush=True)
    out.mkdir(exist_ok=False)
    write(out / "grid.csv", scores)
    write(out / "validation.csv", held)
    np.savez(out / "locked.npz", **bank)


SCENE = {
    "joint_ppo": "near-hole-parallel-evaluate",
    "observe": True,
    "rgb": True,
    "action_profile": "plug-centric",
    "success_terminal": True,
    "progress_reward": True,
    "reward_profile": "inserted-at-horizon",
    "execution_mode": "bounded-reference",
    "reset_distribution": "original",
}


def plan(out):
    from tracking_necessity import unused

    seeds, lists, excluded = unused(1974000, 32)
    m = load_manifest()
    spec = {
        "seeds": seeds,
        "lists": lists,
        "excluded": excluded,
        "offsets": OFFSETS,
        "order": [[g, i] for g in OFFSETS for i in seeds],
        "source": str(SOURCE),
        "source_sha256": m["source_sha256"],
        "scene": SCENE,
        "initial_only": True,
        "prior": h.s.base.locked_pose(),
        "weights": digest(out / "locked.npz"),
        "features": str(h.OUT),
        "grid": digest(out / "grid.csv"),
        "support": {e: digest(h.OUT / (e + ".npy")) for e in ENC},
    }
    with (out / "manifest.json").open("x") as file:
        json.dump(spec, file, indent=2)
    print(seeds, excluded, flush=True)


def locked(out):
    m = json.loads((out / "manifest.json").read_text())
    assert m["weights"] == digest(out / "locked.npz") and m["scene"] == SCENE and m["offsets"] == OFFSETS
    assert len(set(m["seeds"])) == 32 and m["order"] == [[g, i] for g in OFFSETS for i in m["seeds"]]
    assert m["grid"] == digest(out / "grid.csv")
    assert m["source_sha256"] == load_manifest()["source_sha256"] and m["prior"] == h.s.base.locked_pose()
    return m


def first_frames(env, out, order):
    from tracking_relocalize_once import frozen_source

    env.fast_reset = True
    env.oracle_control = None
    with frozen_source() as (j, models, renderer, _):
        with np.load(Path(j.__file__).with_name("data") / "inhand_00015.npz") as f:
            library = f["poses"]
        with np.load(j.DIRECTORY.parent / "ws-rgb/no_contact.npz") as f:
            bg = f["rgb"]
        extractor = j.RGBSupport()
        clock = {}

        def stage(k):
            torch.cuda.synchronize()
            clock[k] = perf_counter()

        assert len(library) == 2528 and env.near_hole and env.reference_policy and env.inserted_at_horizon
        for group, seed in order:
            folder = out / group / str(seed)
            if folder.exists():
                continue
            env.grasp_x_offset_mm = OFFSETS[group]
            folder.mkdir(parents=True)
            print("EVAL_ATTEMPT", group, seed, flush=True)
            ep = j.collect(
                env,
                tuple(models.values()),
                renderer,
                library,
                extractor,
                bg,
                seed,
                1,
                True,
                initial_only=True,
                stage=stage,
                pose_ablation="privileged_actor",
                control_pose_source="predicted",
                pose_update_mode="tactile_initial_hold",
            )
            stage("end")
            assert not ep.transitions
            data = {"seed": seed, "group": group, "grasp": env.grasp_record, "actions": 0}
            if ep.n:
                assert ep.n == 1
                data.update(
                    outcome="handoff",
                    boundary=ep.reset_boundary,
                    status=ep.status[0],
                    b_ms=1e3 * (clock["end"] - clock["init"]),
                    init_id=int(ep.init_id),
                    calls=ep.decoder_calls,
                )
                a = {}
                for k, v in ep.d.items():
                    if torch.is_tensor(v):
                        v = v.detach().cpu().numpy()
                    a["rgb" if k == "images" else k] = v if k.startswith("initial_") else v[:1]
                np.savez_compressed(
                    folder / "frame.npz",
                    **a,
                    online_pose=ep.online_pose,
                    init_id=ep.init_id,
                    sense_ms=ep.sense_ms,
                    seed=seed,
                    pose_status=ep.status,
                )
            else:
                reason = ep.reset_error
                data.update(
                    outcome="stable_window"
                    if "short grasp window" in reason
                    else ("grasp_failed" if "stable_hand" not in env.grasp_record else "handoff_failed"),
                    reason=reason,
                )
            (folder / "record.json").write_text(json.dumps(data, default=lambda x: x.tolist(), indent=2))
            print("EVAL_RESULT", group, seed, data["outcome"], data.get("status", ""), flush=True)


def capture(out):
    m = locked(out)
    if all((out / g / str(i)).exists() for g, i in m["order"]):
        return
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        device="cuda:0",
        enable_cameras=True,
        fast_shutdown=False,
        kit_args="--/persistent/isaac/asset_root/cloud=" + str(h.s.ROOT.parent.parent / "official"),
    ).app
    try:
        from pose_while_inserting.fr3 import run_scene

        run_scene(app, 0, "cuda:0", **SCENE, initial_frames=lambda env: first_frames(env, out, m["order"]))
        print("COMPLETE capture", flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        import gc

        from isaaclab.sim import SimulationContext

        sim = SimulationContext.instance()
        view = sim.physics_sim_view if sim is not None else None
        SimulationContext.clear_instance()
        if sim is not None:
            sim.stop()
            sim.clear_all_callbacks()
        del sim
        app.context.close_stage()
        app.update()
        gc.collect()
        if view is not None:
            view._backend = None
        app.close()


def load_heads(out, m, probes):
    heads = {}
    costs = []
    with np.load(out / "locked.npz") as z:
        for e in ENC:
            path = h.OUT / (e + ".npy")
            assert digest(path) == m["support"][e]
            train = np.load(path, mmap_mode="r")[z["idx"]]
            scale = z[e + "_scale"].item()
            support = torch.tensor(train, device="cuda", dtype=torch.float64).div_(scale)
            heads[e] = (z[e + "_L"], support, torch.tensor(z[e + "_Q"], device="cuda"), scale)
            assert predictions(heads[e], np.zeros(train.shape[1]))[0] == {"L": 0, "Q": 0}
            enc = probes[e][0][1]
            costs.append(
                {
                    "encoder": e,
                    "encoder_bytes": sum(v.nbytes for v in enc.state_dict().values()),
                    "L_bytes": heads[e][0].nbytes,
                    "Q_coeff_scale_bytes": heads[e][2].nbytes + 8,
                    "Q_feature_bytes": train.nbytes,
                    "Q_runtime_feature_bytes": support.nbytes,
                }
            )
    import pose_while_inserting

    with np.load(Path(pose_while_inserting.__file__).with_name("data") / "inhand_00015.npz") as z:
        cad_bytes = z["poses"].nbytes
    weights = h.s.prev.qual.read(SOURCE)
    costs.append(
        {
            "encoder": "B",
            "encoder_bytes": costs[0]["encoder_bytes"],
            "decoder_bytes": sum(v.nbytes for v in weights["decoder"].values()),
            "library_bytes": cad_bytes,
        }
    )
    write(out / "storage.csv", costs)
    return heads


def predictions(head, d):
    w, support, alpha, scale = head
    start = perf_counter()
    linear = w @ d
    mid = perf_counter()
    g = support @ torch.as_tensor(d / scale, device="cuda")
    quad = ((g + g.square()) @ alpha).item()
    return {"L": linear, "Q": quad}, {"L": 1e3 * (mid - start), "Q": 1e3 * (perf_counter() - mid)}


def records(out, m):
    attempts = []
    for group, seed in m["order"]:
        folder = out / group / str(seed)
        r = json.loads((folder / "record.json").read_text())
        assert r["seed"] == seed and r["group"] == group and r["actions"] == 0
        attempts.append(
            dict(
                group=group,
                seed=seed,
                offset=OFFSETS[group],
                **{
                    k: r.get(k)
                    for k in ("outcome", "reason", "status", "b_ms", "init_id", "calls", "actions")
                },
            )
        )
        if r["outcome"] == "handoff":
            with np.load(folder / "frame.npz") as z:
                assert int(z["seed"]) == seed
                if r["status"] == "ok":
                    assert r["calls"] == [2] and r["init_id"] in z["initial_ids"]
                yield ("new", group, seed, dict(z), r["b_ms"])
    write(out / "attempts.csv", attempts)


def read_frame(a, b_ms, p, renderer, probes, heads):
    """One shared prior render for all heads. GT labels are never read here."""
    d = h.local.prev.inputs(a)
    b = a["online_pose"][0].astype(float)
    bx = p.copy()
    bx[0] = b[0]
    poses = {("base", "A"): (p, 0, 0, 0), ("base", "B"): (b, b_ms, 0, 0), ("base", "B_X"): (bx, b_ms, 0, 0)}
    start = perf_counter()
    problem = h.s.valid(renderer, p, d)
    if problem:
        for enc in ENC:
            for k in ("L", "Q"):
                poses[enc, k] = (np.full(7, np.nan), None, None, None)
        return d, poses, {}
    img = renderer.render(p, d["joint_position_m"][0], d["reference_m"][0], d["valid"][0])["rgb"][None]
    render_ms = 1e3 * (perf_counter() - start)
    frames = {}
    for e, (ctx, _) in probes.items():
        start = perf_counter()
        f = h.s.Frame(ctx, d)
        diff = (h.local.spatial(f.m) - h.local.spatial(f.encode(img))).astype(float)
        encode_ms = 1e3 * (perf_counter() - start)
        frames[e] = f
        values, cost = predictions(heads[e], diff)
        for k, u in values.items():
            pose = p.copy()
            pose[0] += u * 1e-6
            poses[e, k] = (pose, render_ms, encode_ms, cost[k])
    return d, poses, frames


def decompose(meta, d, poses, frames, heads, p, gt, renderer, old):
    """Only three extra diagnostic renders; keep all readout parameters fixed."""
    need = (gt[0] - p[0]) * 1e6
    rgb = {
        k: h.local.prev.render(renderer, c, d)
        for k, c in {"PT": np.r_[p[0], gt[1:]], "TP": np.r_[gt[0], p[1:]], "TT": gt}.items()
    }
    for e, f in frames.items():
        vals = {
            k: predictions(heads[e], (h.local.spatial(f.m) - h.local.spatial(f.encode(img))).astype(float))[0]
            for k, img in rgb.items()
        }
        for k in ("L", "Q"):
            pp = (poses[e, k][0][0] - p[0]) * 1e6
            pt, tp, tt = (vals[i][k] for i in ("PT", "TP", "TT"))
            terms = dict(
                zip(h.local.prev.TERMS, (tt, pt - tt - need, tp - tt, pp - pt - tp + tt), strict=True)
            )
            np.testing.assert_allclose(sum(terms.values()), pp - need, atol=1e-8, rtol=0)
            if k == "L":
                ref = old[meta["group"], meta["seed"], e]
                np.testing.assert_allclose(
                    [pp, pt, tp, tt], [float(ref[i]) for i in ("PP", "PT", "TP", "TT")], atol=1e-6, rtol=0
                )
            yield dict(
                meta,
                encoder=e,
                method=k,
                PP=pp,
                PT=pt,
                TP=tp,
                TT=tt,
                need=need,
                **terms,
                pure_gain=(pt - tt) / need if abs(need) > 50 else None,
            )


@torch.no_grad()
def evaluate(out):
    m = locked(out)
    p, _ = h.constants()
    probes, renderer = h.s.frozen()
    heads = load_heads(out, m, probes)
    cad = h.s.base.surface()
    old = {
        (r["group"], int(r["seed"]), r["encoder"]): r
        for r in read(h.OUT / "diagnostic/components.csv")
        if r["method"] == "H5"
    }
    from itertools import chain

    history = (("history", g, i, a, None) for (g, i), (_, a) in h.s.load_frames().items())
    rows = []
    parts = []
    for source, group, seed, a, b_ms in chain(history, records(out, m)):
        meta = {"source": source, "group": group, "seed": seed}
        d, poses, frames = read_frame(a, b_ms, p, renderer, probes, heads)
        gt = a["label_pose"][0].astype(float)
        need = (gt[0] - p[0]) * 1e6
        if source == "history":
            parts.extend(decompose(meta, d, poses, frames, heads, p, gt, renderer, old))
        for (e, k), (pos, base_ms, encode, head) in poses.items():
            u = (pos[0] - p[0]) * 1e6
            ms = base_ms + encode + head if base_ms is not None else None
            invalid = h.s.valid(renderer, pos, d) if np.isfinite(pos).all() else "unavailable"
            row = dict(
                meta,
                encoder=e,
                method=k,
                need=need,
                bin=int(np.searchsorted([50, 250, 750], abs(need))),
                invalid=invalid or "",
                ms=ms,
                base_ms=base_ms,
                encode_ms=encode,
                head_ms=head,
            )
            if np.isfinite(pos).all():
                err = h.s.gx.signed(pos, gt, cad)
                row.update(
                    u=u,
                    signed=u - need,
                    mae=abs(u - need),
                    amplitude=abs(u),
                    correct=int(h.s.sign(u) * need > 0),
                    gain=u / need if abs(need) > 50 else None,
                    overshoot=max(0, np.sign(need) * (u - need)),
                    **err,
                )
            rows.append(row)
        print("FRAME", source, group, seed, flush=True)
    assert len(parts) == 31 * 8
    write(out / "components.csv", parts)
    write(out / "results.csv", rows)
    report(out)


def averages(block, fields):
    return {k: h.s.avg(block, k) for k in fields}


def report(out):
    rows = read(out / "results.csv")
    attempts = read(out / "attempts.csv")
    assert len(attempts) == 160 and len(rows) == 11 * (31 + sum(r["outcome"] == "handoff" for r in attempts))
    by = {(r["source"], r["group"], r["seed"], r["encoder"], r["method"]): r for r in rows}
    pairs = []
    for (src, g, i, e, k), r in by.items():
        refs = [("base", "A"), ("base", "B")]
        if k == "Q":
            refs.append((e, "L"))
        if e == "current":
            refs.extend((x, k) for x in ENC[1:])
        for enc, method in refs:
            b = by[src, g, i, enc, method]
            if r["mae"] and b["mae"]:
                diffs = {x: float(r[x]) - float(b[x]) for x in ("mae", "ADD_mm", "mm")}
                pairs.append(
                    dict(source=src, group=g, seed=i, encoder=e, method=k, ref=enc + "_" + method, **diffs)
                )
    write(out / "pairs.csv", pairs)
    paired = []
    for ident, block in h.s.groups(pairs, "source", "group", "encoder", "method", "ref"):
        delta = np.array([r["mae"] for r in block])
        paired.append(
            dict(
                zip(("source", "group", "encoder", "method", "ref"), ident),
                n=len(block),
                improved=sum(delta < 0),
                tie=sum(delta == 0),
                worse=sum(delta > 0),
                delta=delta.mean(),
                add_delta=h.s.avg(block, "ADD_mm"),
                add_wins=sum(r["ADD_mm"] < 0 for r in block),
            )
        )
    write(out / "paired.csv", paired)
    by_seed = []
    for (i, e, k, ref), block in h.s.groups(
        [r for r in pairs if r["source"] == "new"], "seed", "encoder", "method", "ref"
    ):
        by_seed.append(
            dict(
                seed=i,
                encoder=e,
                method=k,
                ref=ref,
                offsets=len(block),
                **averages(block, ("mae", "ADD_mm", "mm")),
            )
        )
    write(out / "seed_delta.csv", by_seed)
    fields = (
        "signed",
        "mae",
        "amplitude",
        "correct",
        "overshoot",
        "mm",
        "deg",
        "ADD_mm",
        "gain",
        "ms",
        "base_ms",
        "encode_ms",
        "head_ms",
    )
    summary = []
    for part, field in [("offset", "group"), ("bin", "bin"), ("seed_mean", "source")]:
        for (source, g, e, k), block in h.s.groups(rows, "source", field, "encoder", "method"):
            if part == "seed_mean" and source == "history":
                continue
            valid = [r for r in block if r["mae"]]
            means = [averages(b, fields) for _, b in h.s.groups(valid, "seed")]
            errors = np.array([b["mae"] for b in means])
            quantiles = np.percentile(errors, [50, 90, 100]) if len(errors) else [None] * 3
            summary.append(
                dict(
                    source=source,
                    part=part,
                    group=g,
                    encoder=e,
                    method=k,
                    frames=len(block),
                    seeds=len(means),
                    invalid=sum(bool(r["invalid"]) for r in block),
                    n_gain=sum(m["gain"] is not None for m in means),
                    median=quantiles[0],
                    p90=quantiles[1],
                    maximum=quantiles[2],
                    **averages(means, fields),
                )
            )
    write(out / "summary.csv", summary)
    stats = []
    for (g,), items in h.s.groups(attempts, "group"):
        needs = [
            float(r["need"]) for r in rows if r["source"] == "new" and r["group"] == g and r["method"] == "A"
        ]
        counts = {
            k: sum(a["outcome"] == k for a in items)
            for k in ("grasp_failed", "stable_window", "handoff_failed", "handoff")
        }
        stats.append(
            dict(
                group=g,
                n=len(items),
                **counts,
                invalid=sum(a["status"] not in ("", "ok") for a in items),
                mean=np.mean(needs),
                std=np.std(needs),
                minimum=min(needs),
                maximum=max(needs),
            )
        )
    write(out / "handoffs.csv", stats)
    decomp = []
    for (g, e, k), block in h.s.groups(read(out / "components.csv"), "group", "encoder", "method"):
        terms = h.local.prev.TERMS
        decomp.append(
            dict(
                group=g,
                encoder=e,
                method=k,
                **averages(block, [*terms, "pure_gain"]),
                **{"abs_" + x: np.mean([abs(float(r[x])) for r in block]) for x in terms},
            )
        )
    write(out / "component_means.csv", decomp)
    curves(out, [r for r in rows if r["source"] == "new" and r["method"] in ("L", "Q")])


def curves(out, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharex=True, sharey=True)
    lines = []
    for (e, k, i), block in h.s.groups(rows, "encoder", "method", "seed"):
        if len(block) != 5 or any(not r["u"] for r in block):
            continue
        a = sorted(block, key=lambda r: OFFSETS[r["group"]])
        x, u = [np.array([float(r[field]) for r in a]) for field in ("need", "u")]
        ix = np.argsort(x)
        ax = axes[int(k == "Q"), ENC.index(e)]
        ax.plot(x[ix], u[ix], ".-", alpha=0.35, lw=1)
        lines.append(
            {
                "encoder": e,
                "method": k,
                "seed": i,
                "monotone": int((np.diff(u[ix]) > 0).all()),
                "slope": np.polyfit(x, u, 1)[0],
                "mid_both": int(all(float(a[j]["correct"]) for j in (1, 3))),
                "large_both": int(all(float(a[j]["correct"]) for j in (0, 4))),
                "mid_mae": np.abs(u - x)[[1, 3]].mean(),
                "zero_abs": abs(u[2]),
                "zero_mae": abs(u[2] - x[2]),
                "large_overshoot": np.mean([float(a[j]["overshoot"]) for j in (0, 4)]),
            }
        )
    for j, axis in enumerate(axes.flat):
        axis.axline((0, 0), slope=1, c="black", ls="--", lw=1)
        axis.set_title(ENC[j % 4] + " " + ("L" if j < 4 else "Q"))
        axis.grid(alpha=0.22)
    fig.supxlabel("Required CAD origin X correction (µm)")
    fig.supylabel("Predicted correction (µm)")
    fig.tight_layout()
    fig.savefig(out / "continuous.png", dpi=160)
    plt.close(fig)
    write(out / "curves.csv", lines)
    write(
        out / "curve_means.csv",
        [
            dict(
                encoder=e,
                method=k,
                n=len(b),
                **averages(b, tuple(b[0])[3:]),
                slope_sd=np.std([r["slope"] for r in b]),
            )
            for (e, k), b in h.s.groups(lines, "encoder", "method")
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit", "plan", "capture", "evaluate", "report"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.stage == "evaluate":
        from isaaclab.app import AppLauncher

        app = AppLauncher(
            headless=True,
            device="cpu",
            kit_args="--/persistent/isaac/asset_root/cloud=" + str(h.s.ROOT.parent.parent / "official"),
        ).app
        try:
            evaluate(args.output)
            print("COMPLETE evaluate", flush=True)
        except Exception:
            import traceback

            traceback.print_exc()
            raise
        finally:
            app.close()
    else:
        globals()[args.stage](args.output)
