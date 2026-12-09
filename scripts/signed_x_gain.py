"""Train-only scalar calibration of the frozen two-pass X memory readout."""

import ast
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from decoder_memory_delta import Frame, fixed_pairs
from decoder_matched_two_pass import inputs, OUT as REPLAY
from signed_x_replacement import (
    DEVICE,
    OUT as SOURCE_DIR,
    SOURCE,
    XUpdate,
    context,
    data_frame,
    evaluate,
    raw_pool,
    setup_train,
    write,
)

OUT = SOURCE_DIR.parent / "signed-x-amplitude-v1"


@torch.no_grad()
def training_predictions(ctx, d, model, exposure):
    rows = []
    for pair in setup_train(ctx, d):
        for i, frame, starts, masks, ok in pair:
            episode = int(d["episode"][i])
            assert d["split"][i] == "train"
            ids = np.flatnonzero(ok)
            path, legal, raw = model.predict(frame, starts[ids], masks[ids], ok[ids])
            for k, j in enumerate(ids):
                n = exposure[episode, j]
                if not n:
                    continue
                required = (frame["label_pose"][0, 0] - starts[j, 0]) * 1e6
                rows.append(
                    dict(
                        episode=episode,
                        index=j,
                        family=(
                            "midpoint"
                            if j == 0
                            else "exact"
                            if j == 1
                            else "local"
                            if j < 6
                            else "library"
                        ),
                        count=n,
                        target_um=required,
                        first_um=raw[0][k].item() * ctx[0].s_p * 1e6,
                        total_um=(path[-1][k, 0].item() - starts[j, 0]) * 1e6,
                        legal=int(legal[-1][k]),
                    )
                )
    assert sum(r["count"] for r in rows) == sum(exposure.values()) == 1536
    return rows


def fit_gain(rows):
    from scipy.optimize import brentq

    # Same X Huber transition (150 µm), using only the first step, no intercept.
    target, pred, count = np.array(
        [[r["target_um"], r["first_um"], r["count"]] for r in rows]
    ).T

    def derivative(scale):
        return np.dot(count * pred, np.clip((scale * pred - target) / 150, -1, 1))

    if derivative(0) >= 0:
        return 0.0
    nonzero = pred != 0
    hi = 1 + np.max((np.abs(target[nonzero]) + 150) / np.abs(pred[nonzero]))
    return brentq(derivative, 0, hi)


@torch.no_grad()
def paired_contrasts(ctx, model):
    # In a shared jaw geometry, T0 is exactly w · (M_observed - M_rendered).
    # Compare measured and rendered changes for the same two physical poses.
    by_group = {}
    for g, cmd, frame, _, _ in fixed_pairs(ctx):
        by_group.setdefault(g, {})[cmd] = frame
    rows = []
    w = model.head.weight.flatten().double()
    for g, frames in by_group.items():
        a, b = sorted(frames.values(), key=lambda f: f.d["label_pose"][0, 0])
        for key in ("joint_position_m", "reference_m", "valid", "low"):
            np.testing.assert_array_equal(
                torch.as_tensor(a.d[key]).cpu(), torch.as_tensor(b.d[key]).cpu()
            )
        poses = np.vstack([f.d["label_pose"][0] for f in (a, b)])
        dx_um = 1e6 * (poses[1, 0] - poses[0, 0])
        obs = (b.m[:, :-1].double() - a.m[:, :-1].double()).flatten()
        delta = a.delta(poses, a.m).double()
        rendered = delta[0] - delta[1]
        for name, diff in (("observed", obs), ("rendered", rendered)):
            norm = diff.norm()
            proj = torch.dot(diff, w)
            rows.append(
                dict(
                    group=g,
                    source=name,
                    dx_um=dx_um,
                    memory_norm=norm.item(),
                    head_norm=w.norm().item(),
                    cosine=(proj / (norm * w.norm())).item(),
                    first_gain=(proj * ctx[0].s_p * 1e6 / dx_um).item(),
                    observed_rendered_cosine=torch.nn.functional.cosine_similarity(
                        obs, rendered, dim=0
                    ).item(),
                )
            )
    assert len(rows) == 6
    write(OUT / "paired_contrasts.csv", rows)


@torch.no_grad()
def coarse_counterfactual(ctx, d, model, folder=OUT):
    """Cross X with the other five pose components without changing the image."""
    from pose_while_inserting.first_frame_training import render_masks

    frames = [
        ("validation", int(d["episode"][i]), data_frame(d, i), d["library_index"][i])
        for i in np.flatnonzero(d["split"] == "validation")
    ]
    for split, ep, f in inputs(*ctx[4:6]):
        if split != "test":
            continue
        with np.load(REPLAY / f"{split}_{ep}_legacy.npz") as cache:
            frames.append((split, ep, f, cache["library_ids"].copy()))
    rows = []
    for split, ep, f, indices in frames:
        gt = f["label_pose"][0]
        fr = Frame(ctx, f)
        poses = ctx[6][indices].copy()
        for name in ("coarse", "x_only", "others_only", "exact"):
            ps = poses.copy()
            if name in ("x_only", "exact"):
                ps[:, 1:] = gt[1:]
            if name in ("others_only", "exact"):
                ps[:, 0] = gt[0]
            _, valid = render_masks(ctx[3], ps, f, 0)
            output = np.full(len(ps), np.nan)
            if valid.any():
                output[valid] = (
                    model.head(fr.delta(ps[valid], fr.m)).flatten().cpu().numpy()
                    * ctx[0].s_p
                    * 1e6
                )
            for k, p, u, ok in zip(indices, ps, output, valid):
                rows.append(
                    dict(
                        split=split,
                        episode=ep,
                        candidate=k,
                        condition=name,
                        legal=int(ok),
                        target_um=1e6 * (gt[0] - p[0]),
                        first_um=u,
                    )
                )
    write(folder / "coarse_counterfactual.csv", rows)


@torch.no_grad()
def fixed_first(ctx, model):
    rows = []
    for group, cmd, fr, center, swapped in fixed_pairs(ctx):
        p = center["label_pose"].astype(np.float32).astype(float)
        for cond, mem in (("native", fr.m), ("swapped", swapped)):
            raw = model.head(fr.delta(p, mem)).item()
            rows.append(
                dict(
                    group=group,
                    cmd=cmd,
                    condition=cond,
                    target_um=1e6 * (fr.d["label_pose"][0, 0] - p[0, 0]),
                    unscaled_first_um=raw * ctx[0].s_p * 1e6,
                )
            )
    write(OUT / "fixed_first.csv", rows)


@torch.no_grad()
def seen_zero_x(ctx, d, folder, dest):
    """Replay the actual zero-X, nuisance-bearing starts provided to the paired arm."""
    from pose_while_inserting.first_frame_training import render_masks

    by_ep = {}
    with (folder / "pairing.csv").open() as f:
        for row in csv.DictReader(f):
            if row["condition"] == "crossed":
                by_ep.setdefault(int(row["episode"]), []).append(
                    ast.literal_eval(row["indices"])[3] - 6
                )
    rows = []
    for name, src in (("control", SOURCE_DIR / "delta_signed"), ("paired", folder)):
        ck = torch.load(src / "step_0192.pt", map_location=DEVICE, weights_only=True)
        ctx[1].load_state_dict(ck["encoder"])
        model = XUpdate(ctx, "delta_signed", data_frame(d, 0))
        model.head.load_state_dict(ck["x_head"])
        for i in np.flatnonzero(d["split"] == "train"):
            e = int(d["episode"][i])
            inds = by_ep[e]
            f = data_frame(d, i)
            poses = d["initial_pose"][i, inds].copy()
            poses[:, 0] = f["label_pose"][0, 0]
            masks, ok = render_masks(ctx[3], poses, f, 0)
            assert ok.all()
            path, legal, raw = model.predict(f, poses, masks, ok)
            for k, j in enumerate(inds):
                rows.append(
                    dict(
                        arm=name,
                        episode=e,
                        library_slot=j,
                        legal=int(legal[-1][k]),
                        first_um=ctx[0].s_p * 1e6 * raw[0][k].item(),
                        total_um=1e6 * (path[2][k, 0].item() - poses[k, 0]),
                    )
                )
    write(dest / "seen_zero_x.csv", rows)


def read_exposures(src):
    exposure = Counter()
    with (src / "training.csv").open() as f:
        for row in csv.DictReader(f):
            for ep, ids in ast.literal_eval(row["exposures"]):
                exposure.update((ep, j) for j in ids)
    return exposure


@torch.no_grad()
def run():
    src = SOURCE_DIR / "delta_signed"
    ctx = context(DEVICE)
    _, d = raw_pool()
    ck = torch.load(src / "step_0192.pt", weights_only=True, map_location=DEVICE)
    assert (
        ck["step"] == 192
        and ck["arm"] == "delta_signed"
        and ck["source"] == str(SOURCE)
    )
    ctx[1].load_state_dict(ck["encoder"])
    model = XUpdate(ctx, "delta_signed", data_frame(d, 0))
    model.head.load_state_dict(ck["x_head"])
    for mod in (ctx[1], ctx[2], model.head):
        mod.eval().requires_grad_(False)
    exposure = read_exposures(src)
    OUT.mkdir(exist_ok=False)
    fixed_first(ctx, model)
    paired_contrasts(ctx, model)
    original = training_predictions(ctx, d, model, exposure)
    scale = fit_gain(original)
    assert np.isfinite(scale) and scale >= 0
    (OUT / "scale.json").write_text(
        json.dumps(
            dict(
                scale=scale,
                source=str(src / "step_0192.pt"),
                loss="first-step SmoothL1, 150 um",
                train_grasps=48,
                exposures=sum(exposure.values()),
            ),
            indent=2,
        )
    )
    print("train-only scale", scale, flush=True)
    for name, factor in (("original", 1.0), ("calibrated", scale)):
        folder = OUT / name
        folder.mkdir()
        # Scale the raw X output at each pass. Pass 2 receives the actual new candidate.
        with model.head.register_forward_hook(lambda mod, inputs, out: out * factor):
            rows = (
                original
                if name == "original"
                else training_predictions(ctx, d, model, exposure)
            )
            write(folder / "train_candidates.csv", rows)
            evaluate(model, ctx, d, 192, folder, True, record_x=True)
    coarse_counterfactual(ctx, d, model)
    assert torch.equal(model.head.weight, ck["x_head"]["weight"])


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        device=DEVICE,
        kit_args="--/persistent/isaac/asset_root/cloud="
        + str(Path.home() / ".cache/pose_while_inserting/official"),
    ).app
    torch.backends.mha.set_fastpath_enabled(False)
    run()
    app.close()
