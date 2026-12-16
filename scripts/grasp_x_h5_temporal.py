"""Offline H5 replay. One observation per action. No control or environment creation."""

import argparse
import csv
import json
import time
from collections import defaultdict

import grasp_x_h5_closed_loop as loop
import numpy as np
import torch

OUT = loop.ROOT / "grasp-x-h5-temporal-replay-v1"
METHODS = "ABCDE"
SLIPS = {1975023: "A", 1975024: "A", 1975019: "B"}
AXES = ["x", "y", "z", "rx", "ry", "rz", "gx", "gy", "gz", "lever", "grip", "angle", "origin", "motion_add"]
LIM = 50  # µm. Only used for diagnostic strata and dynamic signal support.


def save(name, rows):
    with (OUT / (name + ".csv")).open("w") as f:
        c = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        c.writeheader()
        c.writerows(rows)


def paths(k):
    g, a, i = k["group"], k["arm"], int(k["seed"])
    return loop.folder(g, a, i) / f"eval_{i}.npz", f"{g}_{a}_{i}.npz"


def rotation(t):
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(t[..., [4, 5, 6, 3]])


def add(gt, p):
    # mm CAD, return µm. Avoid cancellation from subtracting two sets of transformed points.
    if not hasattr(add, "cad"):
        add.cad = torch.as_tensor(loop.gx.base.surface().T, device="cuda", dtype=torch.double)
    mat = torch.as_tensor(rotation(p).as_matrix() - rotation(gt).as_matrix(), device="cuda")
    shift = torch.as_tensor((p[..., :3] - gt[:, :3]) * 1000, device="cuda")
    return ((mat @ add.cad + shift[:, :, None]).norm(dim=1).mean(1) * 1000).cpu().numpy()


def meta(k):
    return {f: k[f] for f in ("arm", "group", "seed")}


def motion():
    m = loop.locked()
    assert loop.digest(loop.SOURCE) == m["source_sha256"]
    rows = [
        dict(meta(r), steps=int(r["steps"]), reason=r["reason"], h5=r["h5_um"])
        for r in loop.nl.read(loop.OUT / "evaluation.csv")
        if r["legal"] == "True"
    ]
    assert len({paths(k)[1] for k in rows}) == 261 and sum(k["steps"] for k in rows) == 66007
    assert [sum(k["arm"] == a for k in rows) for a in "ABL"] == [87] * 3
    OUT.mkdir()
    for folder in ["motion", "pred", "errors"]:
        (OUT / folder).mkdir()
    spec = {
        "archive": str(loop.OUT),
        "archive_manifest": loop.digest(loop.OUT / "manifest.json"),
        "prior": m["prior"],
        "source": m["source"],
        "sha256": m["source_sha256"],
        "H5": m["H5"],
        "trajectories": rows,
        "history": 30,
        "primary": "L C-B motion X MAE um, episodes then offsets within seed, percentile 95% paired bootstrap",
        "bootstrap": [20261216, 20000],
        "direction": "1 um deadzone, abs true motion >50 um",
        "static": "adjacent GT ADD <=1 um",
        "bins_upper_um": [50, 250, 750],
        "progress": "pre-action index / 255",
        "device": "CPU CAD, CUDA fp32 Encoder, double dot",
        "units": "um deg N, TCP left Log, grip at 39500 um, no terminal predictions",
    }
    (OUT / "manifest.json").write_text(json.dumps(spec, indent=2))
    events = []
    summ = []
    stops = []
    for k in rows:
        path, name = paths(k)
        n = k["steps"]
        with np.load(path) as a:
            pose = a["label_pose"].astype(float)
            assert len(pose) == n + 1 == len(a["action"]) + 1 and int(a["seed"]) == int(k["seed"])
            net = a["net_N"]
            ins = a["inserted"]
            ticks = a["physics_step"]
            np.testing.assert_array_equal(np.diff(ticks), a["substeps"])
            point = json.loads(str(a["reset_boundary"]))["handoff_point_mm"]
        r = rotation(pose)
        tcp = pose[:, :3] * 1e6
        tip = tcp + r.apply([0, 0, 39500])
        np.testing.assert_allclose(tip[0], np.array(point) * 1000, atol=0.05)
        rot = (r * r[0].inv()).as_rotvec(degrees=True)
        ang = np.linalg.norm(rot, axis=1)
        gp = tip - tip[0]
        dx = tcp - tcp[0]
        grip = np.linalg.norm(gp, axis=1)
        if k["reason"] == "grasp_slip":
            stops.append(
                dict(
                    meta(k),
                    n=n,
                    physics=ticks[n],
                    last_grip=grip[n - 1],
                    last_deg=ang[n - 1],
                    stop_grip=grip[n],
                    stop_deg=ang[n],
                    translation=grip[n] > 600,
                    rotation=ang[n] > 2,
                    **dict(zip(AXES, np.r_[dx[n], rot[n], gp[n]])),
                )
            )
        gt = pose[:n]
        values = np.column_stack([dx, rot, gp, gp[:, 0] - dx[:, 0], grip, ang, np.linalg.norm(dx, axis=1)])[
            :n
        ]
        vals = dict(zip(AXES, np.column_stack([values, add(gt, gt[0])]).T))
        j = int(np.argmax(ins)) if ins.any() else -1
        peak = int(np.argmax(net))
        np.savez(
            OUT / "motion" / name,
            **vals,
            gt=gt,
            adj_add=add(gt[1:], gt[:-1]),
            ticks=ticks[:n],
            net=net,
            inserted=ins,
        )
        sm = dict(meta(k), n=n, inserted=j + 1 if j >= 0 else None, peak=peak + 1)
        for label, v in vals.items():
            sm.update(
                {
                    label + "_mean": np.mean(abs(v)),
                    label + "_signed": v.mean(),
                    label + "_max": max(abs(v)),
                    label + "_last": v[-1],
                }
            )
        summ.append(sm)
        for event, t in [("first_inserted", j), ("peak", peak)]:
            if t < 0:
                continue
            for dt in range(-5, 6):
                i = t + dt
                if 0 <= i < n:
                    events.append(
                        dict(
                            meta(k), event=event, dt=dt, t=i, net=net[i], **{a: v[i] for a, v in vals.items()}
                        )
                    )
    save("motion", summ)
    save("events", events)
    save("protection", stops)
    print("motion complete", len(rows), flush=True)


def config():
    return json.loads((OUT / "manifest.json").read_text())


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def project(m, p, w):
    return (m[:, :396] - p[:, :396]).flatten(1).double() @ w


def observations(a, n):
    # Explicit allow list. No episode labels or control source in estimate().
    data = loop.nl.h.local.prev.inputs(
        {
            f: a[f][:n]
            for f in (
                "rgb",
                "tcp_in_fixture",
                "arm_q",
                "opening_m",
                "previous_action",
                "reference_error",
                "joint_position_m",
                "reference_m",
                "valid",
            )
        }
    )
    data["available"] = a["available"][:n]
    np.testing.assert_array_equal(a["previous_action"][1:n], a["executed_tcp_action"][: n - 1])
    return data


def estimate(enc, renderer, readout, d, p, w, verify):
    from pose_while_inserting.sequence_pose import memory_at

    n = len(d["low"])
    h = enc.cfg.history
    assert h == 30
    rgb = d["images"]
    low = d["low"].cuda()
    prior = torch.tensor(p[None], dtype=torch.float32)
    start = clock()
    ref = torch.zeros_like(rgb)
    issues = []
    ok = np.ones(n, bool)
    for t in range(n):
        args = (p, d["joint_position_m"][t], d["reference_m"][t], d["valid"][t])
        result = renderer.render_contact(*args)
        if not d["available"][t].all() or not result["candidate_valid"]:
            ok[t] = False
            issues.append((t, result["reason"] if d["available"][t].all() else "missing_image"))
        else:
            ref[t] = torch.from_numpy(renderer.render(*args)["rgb"])
    rendered = clock()
    first = np.nan
    if ok[0]:
        _, first, issue = readout(d, prior)
        assert issue is None
    checked = clock()
    real = rgb.cuda()
    cad = ref.cuda()

    def tokens(images, body):
        return torch.cat([enc.frame_tokens(im, u) for im, u in zip(images.split(64), body.split(64))])

    # Invalid placeholders never enter a valid prediction. Invalidate any affected window.
    obs = tokens(real, low)
    ref_tokens = tokens(cad, low)
    assert obs.shape == ref_tokens.shape == (n, 397, 128)
    spatial = clock()

    def memory(x, lag):
        return enc.history_memory(x, lag)[0]

    lag0 = torch.zeros(1, dtype=torch.long, device="cuda")
    single = (
        torch.cat(
            [
                project(memory(x[:, None], lag0), memory(y[:, None], lag0), w)
                for x, y in zip(obs.split(32), ref_tokens.split(32))
            ]
        )
        .cpu()
        .numpy()
    )
    done = clock()
    hist = np.full((2, n), np.nan)
    reference_time = real_time = repeat_time = 0.0
    checks = []
    for t in range(n):
        if t >= h and (t - (h - 1)) % 16:
            continue
        b = min(16, n - t) if t >= h - 1 else 1
        l = min(t + 1, h)
        lag = torch.arange(l - 1, -1, -1, device="cuda")
        ids = torch.arange(t, t + b, device="cuda")[:, None] - lag
        t0 = clock()
        mr = memory(ref_tokens[ids], lag)
        t1 = clock()
        ma = memory(obs[ids], lag)
        hist[0, t : t + b] = project(ma, mr, w).cpu().numpy()
        t2 = clock()
        # D must re-encode current RGB paired with every *historical* body token.
        repeated = obs[t : t + b, None].expand(-1, l, -1, -1).clone()
        if l > 1:
            images = real[t : t + b].repeat_interleave(l - 1, dim=0)
            repeated[:, :-1] = tokens(images, low[ids[:, :-1]].flatten(0, 1)).view(b, l - 1, 397, 128)
        md = memory(repeated, lag)
        hist[1, t : t + b] = project(md, mr, w).cpu().numpy()
        reference_time += t1 - t0
        real_time += t2 - t1
        repeat_time += clock() - t2
        if verify and t in (0, 1, h - 1, h + 15) and ok[t - l + 1 : t + 1].all():
            for image, m in [(real, ma), (cad, mr), (real[t : t + 1].expand_as(real), md)]:
                native = memory_at(enc, {"images": image, "low": low, "available": d["available"]}, t, h, {})
                checks.append(float((native - m[:1]).abs().max()))
                torch.testing.assert_close(native, m[:1], rtol=1e-4, atol=1e-4)
    assert np.isfinite(hist).all() and np.isfinite(single).all()
    deviations = np.abs(np.r_[single[0], hist[:, 0]] - first)
    if ok[0]:
        assert max(deviations) < 0.1, deviations
        # Identical one-frame CPU computation for all initial estimates, as in physical L.
        single[0] = hist[:, 0] = first
    single[~ok] = np.nan
    t0 = clock()
    windows = [slice(max(i - h + 1, 0), i + 1) for i in range(n)]
    avg = np.array([np.mean(single[s]) for s in windows])
    elapsed = clock() - t0
    hist[:, ~np.isfinite(avg)] = np.nan
    pred = np.vstack([np.full(n, first), single, hist, avg])
    assert np.allclose(pred[:, 0], first, rtol=0, atol=0, equal_nan=True)
    shared = rendered - start + spatial - checked
    ms = (
        np.array(
            [
                checked - rendered,
                shared + done - spatial,
                shared + reference_time + real_time,
                shared + reference_time + repeat_time,
                shared + done - spatial + elapsed,
            ]
        )
        * 1000
        / n
    )
    return {
        "u": pred,
        "issues": np.asarray(issues, dtype=str),
        "ms": ms,
        "render_ms": (rendered - start) * 1000 / n,
        "init_ms": (checked - rendered) * 1000,
        "initial_diff": deviations,
        "native_check": np.array(checks),
    }


@torch.no_grad()
def infer(shard):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from pose_while_inserting import candidate_00015 as cad
    from pose_while_inserting.first_frame_pose import Config, Encoder

    m = loop.locked()
    spec = config()
    assert m["H5"] == spec["H5"] and loop.digest(loop.SOURCE) == spec["sha256"]
    cfg = Config(**json.loads((loop.nl.h.s.prev.OUT / "manifest.json").read_text())["config"])
    state = torch.load(loop.SOURCE, map_location="cpu", weights_only=False)["encoder"]
    enc = Encoder(cfg).eval().requires_grad_(False)
    enc.load_state_dict(state)
    readout, cpu = loop.make_readout(cad, enc)
    renderer = cad.CandidateRenderer("cpu")
    enc.cuda()
    w = torch.tensor(loop.coefficients(), device="cuda")
    p = np.array(spec["prior"])
    np.testing.assert_array_equal(p, p.astype(np.float32))
    start = clock()
    for i, k in enumerate(sorted(spec["trajectories"], key=lambda k: k["arm"] != "L")):
        if i % 5 != shard:
            continue
        path, name = paths(k)
        dst = OUT / "pred" / name
        if dst.exists():
            continue
        with np.load(path) as a:
            data = observations(a, k["steps"])
            result = estimate(enc, renderer, readout, data, p, w, i == 0)
            if k["arm"] == "L":
                u = result["u"][0, 0]
                if np.isfinite(u):
                    out = p.copy()
                    out[0] += u * 1e-6
                    np.testing.assert_array_equal(out.astype(np.float32), a["online_pose"][0])
                    np.testing.assert_allclose(u, float(k["h5"]), atol=1e-6, rtol=0)
        tmp = dst.with_suffix(".part.npz")
        np.savez(tmp, **result)
        tmp.replace(dst)
        print(
            "REPLAY",
            i + 1,
            name,
            round(clock() - start, 2),
            result["ms"].round(2),
            len(result["issues"]),
            flush=True,
        )
    for net in (enc, cpu):
        assert not net.training and all(not x.requires_grad and x.grad is None for x in net.parameters())
        for key, tensor in net.state_dict().items():
            assert torch.equal(tensor.cpu(), state[key])
    (OUT / f"verified{shard}.json").write_text(
        json.dumps(
            {
                "torch": str(torch.__version__),
                "gpu": torch.cuda.get_device_name(),
                "frozen": len(state),
                "threads": torch.get_num_threads(),
                "tf32": torch.backends.cuda.matmul.allow_tf32,
            }
        )
    )


def launch(shard):
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        device="cpu",
        kit_args="--/persistent/isaac/asset_root/cloud=" + str(loop.ROOT.parent.parent / "official"),
    ).app
    try:
        infer(shard)
        print("COMPLETE", flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


def groups(rows, *fields):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[f] for f in fields)].append(r)
    return g


def mean(x):
    v = np.asarray(x, float)
    return v[np.isfinite(v)].mean() if np.isfinite(v).any() else np.nan


def reduce_rows(rows, fields, metrics):
    return [
        dict(zip(fields, key), **{k: mean([r[k] for r in block]) for k in metrics})
        for key, block in groups(rows, *fields).items()
    ]


def summary(rows, fields, metrics):
    """All rows are episode summaries. Use a single vote per base seed."""
    out = []
    for level in [fields + ["group"], fields]:
        seeds = reduce_rows(rows, level + ["seed"], metrics)
        for key, block in groups(seeds, *level).items():
            out.append(
                dict(
                    {"group": "all"},
                    **dict(zip(level, key)),
                    seeds=len(block),
                    **{k: mean([r[k] for r in block]) for k in metrics},
                )
            )
    return out


def compare(episodes, spec):
    pairs = []
    summ = []
    seed, reps = spec["bootstrap"]
    for (source,), rows in groups(episodes, "arm").items():
        for left, right in ("BA", "CB", "CA", "CD", "CE"):
            diff = []
            for (s, g), block in groups(rows, "seed", "group").items():
                v = {r["method"]: r for r in block}
                a, b = v[left], v[right]
                if a["valid"] == b["valid"] == a["n"]:
                    diff.append({"seed": s, "group": g, "left": a["motion_mae"], "right": b["motion_mae"]})
            for group, block in [("all", diff)] + [(g, rs) for (g,), rs in groups(diff, "group").items()]:
                label = {"arm": source, "contrast": left + "-" + right, "group": group}
                seed_rows = reduce_rows(block, ["seed"], ["left", "right"])
                delta = np.array([r["left"] - r["right"] for r in seed_rows])
                pairs.extend(dict(label, **r, diff=d) for r, d in zip(seed_rows, delta))
                draw = np.random.default_rng(seed).choice(delta, (reps, len(delta)))
                lo, hi = np.percentile(draw.mean(1), [2.5, 97.5])
                summ.append(
                    dict(
                        label,
                        seeds=len(delta),
                        episodes=len(block),
                        improved=sum(delta < 0),
                        same=sum(delta == 0),
                        worse=sum(delta > 0),
                        mean=delta.mean(),
                        median=np.median(delta),
                        lo=lo,
                        hi=hi,
                    )
                )
    save("pairs", pairs)
    save("contrasts", summ)


def corr(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return np.nan
    return np.corrcoef(x, y)[0, 1]


def metrics(v, delta, abs_err, dist):
    x = v["x"]
    motion_err = delta - x
    valid = np.isfinite(motion_err)
    signal = (abs(x) > LIM) & valid
    step = np.diff(delta)
    static = v["adj_add"] <= 1
    row = {
        "valid": valid.sum(),
        "response_mag": mean(abs(delta)),
        "true_mag": mean(abs(x)),
        "abs_mae": mean(abs(abs_err)),
        "abs_last": abs_err[-1],
        "abs_last_mag": abs(abs_err[-1]),
        "motion_mae": mean(abs(motion_err)),
        "rmse": np.sqrt(mean(motion_err**2)),
        "worst": np.nanmax(abs(motion_err)) if valid.any() else np.nan,
        "last": motion_err[-1],
        "last_mag": abs(motion_err[-1]),
        "add": mean(dist),
        "jitter": mean(abs(step)),
        "step_error": mean(abs(step - np.diff(x))),
        "true_step": mean(abs(np.diff(x))),
        "static_update": mean(abs(step[static])),
        "static_n": sum(static),
        "grip_x_mae": mean(abs(delta - v["gx"])),
        "signed_n": signal.sum(),
        "direction": mean((delta[signal] * np.sign(x[signal])) > 1),
        "slope": np.nan,
        "correlation": np.nan,
    }
    if signal.any() and x[valid].std() > 0:
        xc = x[valid] - x[valid].mean()
        row.update(slope=xc @ delta[valid] / (xc @ xc), correlation=corr(x, delta))
        for a in AXES[:10]:
            row["err_corr_" + a] = corr(v[a], motion_err)
            row["pred_corr_" + a] = corr(v[a], delta)
        # Descriptive delay check, identical target subwindow at fixed nonnegative lags.
        for lag in (0, 5, 15, 29):
            row["delay_" + str(lag)] = corr(x[29 - lag : len(x) - lag], delta[29:])
    return row


def report():
    spec = config()
    assert all((OUT / f"verified{i}.json").exists() for i in range(5))
    p = np.array(spec["prior"])
    episodes = []
    bins = []
    checks = []
    cases = []
    progress = []
    events = []
    for k in spec["trajectories"]:
        _, name = paths(k)
        info = meta(k)
        n = k["steps"]
        with np.load(OUT / "motion" / name) as f, np.load(OUT / "pred" / name) as pred:
            v = dict(f)
            u = pred["u"]
            assert u.shape == (5, n)
            np.testing.assert_allclose(u[:, 0], u[0, 0], rtol=0, atol=0)
            checks.append(
                dict(
                    info,
                    frames=n,
                    issues=len(pred["issues"]),
                    initial_cpu_gpu_um=max(pred["initial_diff"]),
                    native_error=np.max(pred["native_check"], initial=0.0),
                    render_ms=float(pred["render_ms"]),
                    init_ms=float(pred["init_ms"]),
                    first_L_diff=u[0, 0] - float(k["h5"]) if k["arm"] == "L" else None,
                )
            )
            x = v["x"]
            delta = u - u[:, :1]
            est = np.tile(p, (5, n, 1))
            est[:, :, 0] += u * 1e-6
            abs_err = (est[:, :, 0] - v["gt"][:, 0]) * 1e6
            dist = np.stack([add(v["gt"], z) for z in est])
            err = delta - x
            np.testing.assert_allclose(abs_err - abs_err[:, :1], err, atol=1e-8)
            np.savez(
                OUT / "errors" / name,
                delta=delta,
                abs_err=abs_err,
                err=err,
                add=dist,
                step_error=np.diff(err),
            )
            for j, method in enumerate(METHODS):
                item = dict(info, method=method)
                episodes.append(
                    dict(
                        item,
                        n=n,
                        ms=pred["ms"][j],
                        vs_single=mean(abs(delta[j] - delta[1])),
                        vs_repeat=mean(abs(delta[j] - delta[3])),
                        **metrics(v, delta[j], abs_err[j], dist[j]),
                    )
                )
                for i in range(4):
                    mask = np.digitize(abs(x), [50, 250, 750], right=True) == i
                    if mask.any():
                        bins.append(
                            dict(
                                item,
                                bin=i,
                                count=mask.sum(),
                                valid=np.isfinite(err[j, mask]).sum(),
                                motion_mae=mean(abs(err[j, mask])),
                                truth=mean(abs(x[mask])),
                                predicted=mean(abs(delta[j, mask])),
                                jitter=mean(abs(np.diff(delta[j])[mask[1:]])),
                            )
                        )
                for i in range(0, n, 15):
                    progress.append(
                        dict(item, t=i, count=min(n - i, 15), motion_mae=mean(abs(err[j, i : i + 15])))
                    )
                for event, t in [
                    ("inserted", np.argmax(v["inserted"]) if v["inserted"].any() else -1),
                    ("peak", np.argmax(v["net"])),
                ]:
                    if t < 0:
                        continue
                    for dt in range(-5, 6):
                        i = t + dt
                        if 0 <= i < n:
                            events.append(
                                dict(
                                    item,
                                    event=event,
                                    dt=dt,
                                    mae=abs(err[j, i]),
                                    step=abs(delta[j, i] - delta[j, i - 1]) if i else np.nan,
                                )
                            )
            s = int(k["seed"])
            if info["group"] == "plus" and s in SLIPS and info["arm"] in (SLIPS[s], "L"):
                path, _ = paths(k)
                with np.load(path) as source:
                    rgb = source["rgb"][:n]
                    valid = source["valid"][:n]
                    area = source["observed"][:n].sum(axis=(-2, -1))
                stop = next(
                    r["steps"]
                    for r in spec["trajectories"]
                    if int(r["seed"]) == s and r["reason"] == "grasp_slip"
                )
                for i in range(n):
                    common = valid[i] & valid[0]
                    mad = np.abs(rgb[i].astype(float) - rgb[0]).mean(-1)
                    cases.append(
                        dict(
                            info,
                            t=i,
                            ticks=v["ticks"][i],
                            rgb_mad_dn=mad[common].mean(),
                            left_px=area[i, 0],
                            right_px=area[i, 1],
                            history_vs_repeat=delta[2, i] - delta[3, i],
                            to_stop=stop - i if k["reason"] == "grasp_slip" else None,
                            net=v["net"][i],
                            **{a: v[a][i] for a in AXES},
                            **{m: delta[j, i] for j, m in enumerate(METHODS)},
                            **{m + "_err": err[j, i] for j, m in enumerate(METHODS)},
                        )
                    )
    save("cases", cases)
    save("checks", checks)
    save("episodes", episodes)
    save("bins", bins)
    save("case_windows", [r for r in cases if r["to_stop"] in (30, 15, 5, 1)])
    names = [s for s in episodes[0] if s not in ("arm", "group", "seed", "method")]
    results = summary(episodes, ["arm", "method"], names)
    save("summary", results)
    for file, items, cols, keys in [
        ("strata", bins, ["bin"], ["truth", "predicted", "motion_mae", "jitter"]),
        ("progress", progress, ["t"], ["motion_mae"]),
        ("event_errors", events, ["event", "dt"], ["mae", "step"]),
    ]:
        table = summary(items, ["arm", "method"] + cols, keys)
        save(file, table)
    ms = loop.nl.read(OUT / "motion.csv")
    save(
        "motion_summary",
        summary(ms, ["arm"], [k for k in ms[0] if k not in ("arm", "group", "seed", "inserted", "peak")]),
    )
    motion_events = loop.nl.read(OUT / "events.csv")
    for r in motion_events:
        for key in AXES[:10]:
            r["abs_" + key] = abs(float(r[key]))
    save(
        "event_summary",
        summary(motion_events, ["arm", "event", "dt"], ["net"] + AXES + ["abs_" + key for key in AXES[:10]]),
    )
    compare(episodes, spec)
    plot(spec)


def plot(spec):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["A hold", "B single", "C history", "D repeat", "E mean"]
    colors = ["#61667a", "#006cc8", "#b13428", "#a26700", "#08806a"]
    styles = ["-", ":", "-", "--", "-."]
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.18,
        }
    )

    def finish(f, name):
        f.savefig(OUT / (name + ".png"), dpi=160, bbox_inches="tight")
        plt.close(f)

    def traces(ax, t, y):
        for j in [0, 2, 1, 3, 4]:
            ax.plot(t, y[j], styles[j], color=colors[j], label=labels[j], lw=2.5 if j == 2 else 1.5)

    fig, axes = plt.subplots(3, 3, figsize=(15, 10), layout="constrained")
    for row, arm in enumerate("LAB"):

        def table(file, arm=arm):
            return [r for r in loop.nl.read(OUT / (file + ".csv")) if r["arm"] == arm and r["group"] == "all"]

        prog = table("progress")
        y = [[float(r["motion_mae"]) for r in prog if r["method"] == m] for m in METHODS]
        ax, bx, cx = axes[row]
        traces(ax, (np.arange(17) + 0.5) / 17 * 100, y)
        ax.set(xlabel="Horizon (%)", ylabel=f"Source {arm}   MAE (µm)", ylim=(0, None))
        strata = table("strata")
        for j, m in enumerate(METHODS):
            sub = [r for r in strata if r["method"] == m]
            bx.bar(
                [int(r["bin"]) + (j - 2) * 0.16 for r in sub],
                [float(r["motion_mae"]) for r in sub],
                0.16,
                color=colors[j],
                label=labels[j],
            )
        bx.set_xticks(range(4), ["≤50", "50–250", "250–750", ">750"])
        bx.set(xlabel="Absolute motion (µm)", ylabel="MAE (µm)")
        pairs = [r for r in table("pairs") if r["contrast"] == "C-D"]
        d = np.array([float(r["diff"]) for r in pairs])
        cx.bar([int(r["seed"]) - 1975000 for r in pairs], d, color=np.where(d < 0, colors[4], colors[2]))
        cx.axhline(0, color="black", lw=0.8)
        cx.set(xlabel="Base seed − 1975000", ylabel="C − D (µm)")
    for ax, title in zip(
        axes[0],
        [
            "Motion error by 15-action block",
            "Motion error by GT displacement",
            "History vs repeat · lower favors C",
        ],
    ):
        ax.set_title(title)
    axes[0, 1].legend(ncol=3, fontsize=8)
    fig.suptitle("X tracking · pre-action observations only · seed-weighted means")
    finish(fig, "tracking")

    def panel(ax, k):
        _, name = paths(k)
        with np.load(OUT / "motion" / name) as v, np.load(OUT / "errors" / name) as e:
            t = np.arange(k["steps"])
            ax[0].plot(t, v["x"], color="black", lw=2, label="CAD X")
            ax[0].plot(t, v["gx"], color="#b72975", label="Grip X")
            traces(ax[0], t, e["delta"])
            traces(ax[1], t, e["err"])
            for axis in ["rx", "ry", "rz", "angle"]:
                ax[2].plot(t, v[axis], label=axis)
            ax[2].axhline(2, ls=":", color="black")
            ax[3].plot(t, v["grip"], label="Grip norm")
            for axis in ["gx", "gy", "gz"]:
                ax[3].plot(t, v[axis], label=axis)
            ax[3].axhline(600, ls=":", color="black")
            ax[4].plot(t, v["net"], color="#7b4393", label="Action peak")
            for a, y in zip(
                ax, ["X motion (µm)", "Motion error (µm)", "Rotation (°)", "Grip shift (µm)", "Contact (N)"]
            ):
                a.set_ylabel(y)
                if a != ax[1]:
                    a.legend(fontsize=8, ncol=4)
                if k["reason"] == "grasp_slip":
                    a.axvline(len(t), ls="--", color="#b13428")
            ax[-1].set_xlabel("Pre-action observation index")
            ax[0].set_title(f"Source {k['arm']} · {k['seed']} · {k['group']} · {k['reason']}")

    for s, source in SLIPS.items():
        fig, axes = plt.subplots(5, 2, figsize=(15, 12), layout="constrained")
        for ax, arm in zip(axes.T, [source, "L"]):
            panel(
                ax,
                next(
                    k
                    for k in spec["trajectories"]
                    if int(k["seed"]) == s and k["arm"] == arm and k["group"] == "plus"
                ),
            )
        fig.suptitle(
            "Separate control trajectories · red vertical = stop after last action · dotted = protection limit"
        )
        finish(fig, f"slip_{s}")
    fig, ax = plt.subplots(5, 1, figsize=(10, 11), layout="constrained")
    panel(ax, next(k for k in spec["trajectories"] if k["arm"] == "L" and k["group"] == "zero"))
    finish(fig, "normal")


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    cmd.add_argument("phase", choices=["motion", "infer", "report"])
    cmd.add_argument("--shard", type=int, choices=range(5))
    args = cmd.parse_args()
    phase = args.phase
    if phase == "motion":
        motion()
    elif phase == "infer":
        if args.shard is None:
            cmd.error("--shard required")
        launch(args.shard)
    else:
        report()
