"""Frozen first-step, signed X ridge probes on held-out grasps and held-out amplitude."""

import csv
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from decoder_signed_response import DEVICE, ROOT, SOURCE, shifted
from decoder_supervised import context, raw_pool
from signed_grasp_model import load_frame

OUT = ROOT / "decoder-x-readout-probe-v1"
FEATURES = ("difference", "comparison", "cnn_spatial", "query_pre_ln", "query_post_ln", "candidate_only")
GRID = (1e-6, 1e-4, 1e-2, 1.0, 100.0)
FIT_OFFSETS = (0, -50, 50, -300, 300)
METHODS = (*FEATURES, "frozen_B", "zero")


def write(name, rows):
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def groups(rows, keys):
    result = defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in keys)].append(r)
    return result


def values(rows, key):
    return np.array([r[key] for r in rows], dtype=float)


def forward(dec, memory, channels, poses, opening, scale):
    n = len(poses)
    args = (memory.expand(n, -1, -1), channels, poses, opening)
    plain = dec(*args)
    captured = {}

    def hook(name, before=False):
        def capture(mod, params, out):
            captured[name] = params[0] if before else out

        return capture

    with ExitStack() as stack:
        for layer, key, before in (
            (dec.image.cnn, "cnn_spatial", False),
            (dec.condition, "condition_input", True),
            (dec.condition, "condition", False),
            (dec.head[0], "query_pre_ln", True),
            (dec.head[0], "query_post_ln", False),
            (dec.head, "raw", False),
        ):
            stack.enter_context(layer.register_forward_hook(hook(key, before)))
        hooked = dec(*args)
    torch.testing.assert_close(plain, hooked, rtol=0, atol=0)
    raw = captured.pop("raw")[:, 0]
    torch.testing.assert_close(plain[:, 0], poses[:, 0] + scale * raw, rtol=0, atol=1e-9)
    captured["candidate_only"] = torch.cat(
        (captured.pop("condition_input"), captured.pop("condition")), dim=-1
    )
    captured["difference"] = channels[:, :, 2]
    captured["comparison"] = channels
    return {k: captured[k].reshape(n, -1).cpu().numpy() for k in FEATURES}, raw.cpu().numpy()


def extract(ctx, data, i, memory, opening, poses, identity, rows):
    from pose_while_inserting.first_frame_training import comparison

    cfg, _, dec, renderer, *_ = ctx
    masks = []
    legal = []
    for pose, meta in zip(poses, identity, strict=True):
        result = renderer.render_contact(
            pose, data["joint_position_m"][i], data["reference_m"][i], data["valid"][i]
        )
        gt = data["label_pose"][i]
        row = dict(
            meta,
            legal=bool(result["candidate_valid"]),
            reason=result.get("reason", ""),
            target=(float(gt[0]) - pose[0]) / cfg.s_p,
            opening_condition_m=opening,
            opening_measured_m=float(data["opening_m"][i]),
            **{f"candidate_{j}": v for j, v in enumerate(pose)},
        )
        row.update(cache="", index=-1, raw=np.nan)
        rows.append(row)
        if row["legal"]:
            legal.append((row, pose))
            masks.append(result["contact"])
    if not legal:
        return
    cmp = comparison(data, i, np.stack(masks), np.ones(len(masks), bool))["channels"]
    as_tensor = lambda a: torch.as_tensor(a, device=DEVICE, dtype=torch.float32)
    features, raw = forward(
        dec,
        memory,
        as_tensor(cmp),
        as_tensor(np.stack([p for _, p in legal])),
        as_tensor(np.full(len(legal), opening)),
        cfg.s_p,
    )
    name = f"{identity[0]['phase']}_{identity[0]['episode']}.npz"
    np.savez_compressed(OUT / "features" / name, **features)
    for j, (row, _) in enumerate(legal):
        row.update(cache=name, index=j, raw=float(raw[j]))


def capture_pool(ctx, data, phase, offsets, rows):
    from pose_while_inserting.first_frame_training import encode

    _, enc, _, _, ext, bg, _ = ctx
    if "observed" not in data:
        data["observed"] = np.stack(
            [
                ext.extract(rgb, bg, v, v.any(axis=(1, 2)))
                for rgb, v in zip(data["rgb"], data["valid"], strict=True)
            ]
        )
    for i, ep in enumerate(data["episode"]):
        split = str(data["split"][i])
        gt = data["label_pose"][i]
        mem, _ = encode(enc, data, i, DEVICE)
        ident = [
            {"phase": phase, "split": split, "episode": int(ep), "offset": d, "group": -1, "cmd": 0.0}
            for d in offsets
        ]
        extract(
            ctx,
            data,
            i,
            mem,
            float(data["opening_m"][i]),
            [shifted(gt, d * 0.001) for d in offsets],
            ident,
            rows,
        )


def capture_fixed(ctx, rows, *, hold_memory=False):
    from pose_while_inserting.sequence_pose import memory_at

    cfg, enc, *_ = ctx
    frames = {}
    for path in sorted(SOURCE.glob("grasp_??.npz")):
        with np.load(path) as f:
            frames[int(f["group"]), str(f["axis"]), float(f["cmd"])] = path
    for (g, axis, cmd), path in frames.items():
        if axis != "x":
            continue
        data, _ = load_frame(path, DEVICE)
        dc, _ = load_frame(frames[g, "center", 0.0], DEVICE)
        other, _ = load_frame(frames[g, "x", -cmd], DEVICE)
        opening = (float(data["opening_m"][0]) + float(other["opening_m"][0])) / 2
        mem = memory_at(enc, dc if hold_memory else dict(data, low=dc["low"]), 0, cfg.history, {})
        ep = int(path.stem[-2:])
        ident = [
            {"phase": "fixed", "split": "fixed", "episode": ep, "offset": 0, "group": g, "cmd": cmd}
        ]
        if hold_memory:
            ident[0]["phase"] = "control_center_memory"
        extract(ctx, data, 0, mem, opening, [dc["label_pose"][0].astype(float)], ident, rows)


def matrix(rows, name):
    locations = defaultdict(list)
    for position, row in enumerate(rows):
        locations[row["cache"]].append((position, row["index"]))
    result = None
    for file, batch in locations.items():
        positions, indices = zip(*batch, strict=True)
        with np.load(OUT / "features" / file) as f:
            block = f[name][list(indices)]
        if result is None:
            result = np.empty((len(rows), block.shape[1]), dtype=block.dtype)
        result[list(positions)] = block
    return result


def fit_rows(rows, split):
    valid = [r for r in rows if r["legal"] and r["split"] == split and r["phase"] == "fit"]
    out = []
    weights = []
    for b in groups(valid, ("episode",)).values():
        bands = groups([dict(r, amp=abs(r["offset"])) for r in b], ("amp",))
        eligible = [v for (a,), v in bands.items() if len(v) == (2 if a else 1)]
        for band in eligible:
            out.extend(band)
            weights.extend([1 / len(eligible) / len(band)] * len(band))
    w = np.array(weights)
    return out, w / w.sum()


def fit(rows, scale):
    """Weighted mean squared error plus lambda * ||coef||²; intercept is unpenalized."""
    from scipy.linalg import solve

    tr, w = fit_rows(rows, "train")
    va, vw = fit_rows(rows, "validation")
    y = values(tr, "target")
    v = values(va, "target")
    intercept = w @ y
    scores = []
    selected = {}
    for name in FEATURES:
        x = matrix(tr, name).astype(float)
        xv = matrix(va, name).astype(float)
        mu = w @ x
        x -= mu
        rms = np.sqrt(w @ np.mean(x * x, axis=1))
        assert rms > 0
        x /= rms
        xv = (xv - mu) / rms
        z = x * np.sqrt(w[:, None])
        gram = z @ z.T
        beta = []
        rank = []
        for lam in GRID:
            coef = z.T @ solve(
                gram + lam * np.eye(len(tr)), np.sqrt(w) * (y - intercept), assume_a="pos"
            )
            beta.append(coef)
            mae_train = w @ abs(x @ coef + intercept - y) * scale
            mae_val = vw @ abs(xv @ coef + intercept - v) * scale
            scores.append(
                {
                    "feature": name,
                    "dim": len(mu),
                    "lambda_value": lam,
                    "train_mae_um": mae_train,
                    "val_mae_um": mae_val,
                    "train_n": len(tr),
                    "val_n": len(va),
                }
            )
            rank.append((mae_val, -lam))
        j = min(range(len(GRID)), key=rank.__getitem__)
        selected[name] = GRID[j]
        np.savez_compressed(
            OUT / (name + "_ridge.npz"),
            mean=mu,
            rms=rms,
            intercept=intercept,
            coef=np.stack(beta),
            lambdas=GRID,
            selected=j,
            metres_per_unit=scale / 1e6,
        )
    write("regularization", scores)
    write("selected", [{"feature": k, "lambda_value": v} for k, v in selected.items()])
    print("Ridge fits locked", selected, flush=True)


def predictions(rows, scale, prefix=""):
    legal = [r for r in rows if r["legal"]]
    u = {}
    for name in FEATURES:
        with np.load(OUT / (name + "_ridge.npz")) as f:
            x = matrix(legal, name).astype(float)
            u[name] = (
                (x - f["mean"]) / f["rms"] @ f["coef"][int(f["selected"])] + f["intercept"]
            ) * scale
    u.update(frozen_B=values(legal, "raw") * scale, zero=np.zeros(len(legal)))
    out = []
    for idx, r in enumerate(legal):
        target = r["target"] * scale
        for method in METHODS:
            pred = float(u[method][idx])
            out.append(
                {
                    "split": r["split"],
                    "episode": r["episode"],
                    "group": r["group"],
                    "cmd": r["cmd"],
                    "offset": r["offset"],
                    "amp": abs(r["offset"]),
                    "method": method,
                    "target_um": target,
                    "pred_um": pred,
                    "bias_um": pred - target,
                    "remaining_abs_um": abs(pred - target),
                    "abs_ratio": abs(pred / target) if abs(target) > 1e-6 else np.nan,
                    "shrunk": int(abs(pred - target) < abs(target)),
                }
            )
    write(prefix + "predictions", out)
    return out


def slope(b):
    x = values(b, "target_um")
    y = values(b, "pred_um")
    if np.ptp(x) < 1e-8:
        return np.nan, np.nan
    return np.polyfit(x, y, 1)


def fixed_results(fixed, filename):
    pairs = []
    for (g, amp, method), b in groups(
        [dict(r, amplitude=abs(r["cmd"])) for r in fixed], ("group", "amplitude", "method")
    ).items():
        if len(b) != 2:
            continue
        neg, pos = sorted(b, key=lambda r: r["target_um"])
        dy = pos["pred_um"] - neg["pred_um"]
        dt = pos["target_um"] - neg["target_um"]
        pairs.append(
            {
                "group": g,
                "amp": amp,
                "method": method,
                "negative_episode": neg["episode"],
                "positive_episode": pos["episode"],
                "negative_um": neg["pred_um"],
                "positive_um": pos["pred_um"],
                "target_delta_um": dt,
                "pred_delta_um": dy,
                "gain": dy / dt,
                "bias_um": np.mean(values(b, "bias_um")),
                "ordered": int(dy > 0),
                "both": int(neg["pred_um"] < -1 and pos["pred_um"] > 1),
            }
        )
    write(filename, pairs)


def report(pred):
    fixed_results([r for r in pred if r["split"] == "fixed"], "fixed_pairs")
    data = [r for r in pred if r["split"] != "fixed"]
    per = []
    for (s, e, a, m), b in groups(data, ("split", "episode", "amp", "method")).items():
        p = values(b, "pred_um")
        t = values(b, "target_um")
        gain, bias = slope(b)
        per.append(
            {
                "split": s,
                "episode": e,
                "amp": a,
                "method": m,
                "n": len(b),
                "mae_um": np.mean(abs(p - t)),
                "remaining_abs_um": np.mean(abs(p - t)),
                "signed_bias_um": np.mean(p - t),
                "abs_ratio": np.mean(abs(p / t)) if a else np.nan,
                "signed_ratio": np.mean(p / t) if a else np.nan,
                "pairs": int(bool(a and len(b) == 2)),
                "both": int(bool(a and len(b) == 2 and np.all((p * t > 0) & (abs(p) > 1)))),
                "shrink_fraction": np.mean(abs(p - t) < abs(t)) if a else np.nan,
                "gain": gain,
                "bias_um": bias,
            }
        )
    write("episode_metrics", per)
    totals = []
    for (s, a, m), b in groups(per, ("split", "amp", "method")).items():
        row = {
            "split": s,
            "amp": a,
            "method": m,
            "episodes": len(b),
            "candidates": int(sum(values(b, "n"))),
            "pairs": int(sum(values(b, "pairs"))),
            "both": int(sum(values(b, "both"))),
        }
        for k in (
            "mae_um",
            "remaining_abs_um",
            "signed_bias_um",
            "abs_ratio",
            "signed_ratio",
            "shrink_fraction",
            "gain",
            "bias_um",
        ):
            v = values(b, k)
            row[k] = np.nanmean(v) if np.isfinite(v).any() else np.nan
        totals.append(row)
    write("split_metrics", totals)
    exact = []
    lines = []
    for (s, m), b in groups(data, ("split", "method")).items():
        v = np.abs(values([r for r in b if not r["amp"]], "pred_um"))
        exact.append(
            {
                "split": s,
                "method": m,
                "n": len(v),
                "mean": np.mean(v),
                "median": np.median(v),
                "p90": np.percentile(v, 90),
                "maximum": max(v),
            }
        )
        for (ep,), eb in groups(b, ("episode",)).items():
            g, i = slope(eb)
            lines.append({"split": s, "episode": ep, "method": m, "slope": g, "intercept_um": i})
    write("exact_gt", exact)
    write("episode_slopes", lines)
    plot(data, per)


def plot(data, per):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, METHODS, strict=True):
        b = [r for r in data if r["split"] == "test" and r["method"] == m]
        ax.scatter(values(b, "target_um"), values(b, "pred_um"), s=10, alpha=0.55)
        ax.plot([-300, 300], [-300, 300], "k--", lw=0.8)
        ax.set_title(m)
    fig.supxlabel("Required X correction (µm)")
    fig.supylabel("Predicted correction (µm)")
    fig.tight_layout()
    fig.savefig(OUT / "test_regression.png", dpi=155)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    for m in METHODS:
        b = [r for r in per if r["split"] == "test" and r["method"] == m]
        ax.plot(
            [50, 150, 300],
            [np.nanmean(values([r for r in b if r["amp"] == a], "gain")) for a in (50, 150, 300)],
            marker=".",
            label=m,
        )
    ax.axhline(1, color="gray", ls="--")
    ax.set(xlabel="Candidate offset magnitude (µm)", ylabel="Mean within-grasp gain")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "test_gain.png", dpi=155)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, m in enumerate(METHODS):
        b = [r for r in data if r["split"] == "test" and r["method"] == m and not r["amp"]]
        v = abs(values(b, "pred_um"))
        ax.scatter(np.full(len(v), i), v, s=13)
        ax.scatter(i, np.mean(v), marker="_", s=95, color="black")
    ax.set_xticks(range(len(METHODS)), METHODS, rotation=25, ha="right")
    ax.set_ylabel("Exact GT |X update| (µm)")
    fig.tight_layout()
    fig.savefig(OUT / "test_exact.png", dpi=155)
    plt.close(fig)


def memory_control(ctx):
    # Only the real comparison varies within each pair; the center memory is mismatched.
    rows = []
    with torch.inference_mode():
        capture_fixed(ctx, rows, hold_memory=True)
    write("control_center_memory_candidates", rows)
    fixed_results(
        predictions(rows, ctx[0].s_p * 1e6, "control_center_memory_"), "control_center_memory_pairs"
    )


def feature_notes(rows):
    sites = (
        "channels[:, :, 2] (observed - rendered), left then right, full raster",
        "production comparison channels [side, channel, height, width]",
        "dec.image.cnn output [side, channel, height, width], before positions and conditioning",
        "input of dec.head[0] = final block query x[:,0], before head LayerNorm",
        "output of dec.head[0], before first head Linear",
        "concatenated dec.condition forward input (normalized position, rotation6, opening) and output",
    )
    first = next(r for r in rows if r["legal"])
    with np.load(OUT / "features" / first["cache"]) as cache:
        write(
            "feature_sites",
            [
                {"feature": k, "dim": cache[k].shape[1], "source": v, "device": DEVICE}
                for k, v in zip(FEATURES, sites, strict=True)
            ],
        )


def run():
    OUT.mkdir(exist_ok=True)
    (OUT / "features").mkdir(exist_ok=True)
    ctx = context(DEVICE)
    for module in ctx[1:3]:
        module.requires_grad_(False).eval()
    scale = ctx[0].s_p * 1e6
    rows = []
    with torch.inference_mode():
        _, data = raw_pool()
        assert np.unique(data["episode"]).size == 56 and list(
            np.unique(data["split"], return_counts=True)[1]
        ) == [48, 8]
        capture_pool(ctx, data, "fit", FIT_OFFSETS, rows)
    fit(rows, scale)
    with torch.inference_mode():
        capture_pool(ctx, data, "interp", (-150, 150), rows)
        _, test = raw_pool(True)
        assert len(test["episode"]) == 8 and set(test["episode"]).isdisjoint(data["episode"])
        capture_pool(ctx, test, "test", (*FIT_OFFSETS, -150, 150), rows)
        capture_fixed(ctx, rows)
    write("candidates", rows)
    feature_notes(rows)
    report(predictions(rows, scale))
    memory_control(ctx)


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        device=DEVICE,
        kit_args="--/persistent/isaac/asset_root/cloud="
        + str(Path.home() / ".cache/pose_while_inserting/official"),
    ).app
    run()
    app.close()
