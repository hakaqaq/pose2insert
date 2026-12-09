"""Train-only linear X probe on the exact signed spatial tokens used by the paired Decoder."""

import numpy as np
import torch
from bridge_exploration import write
from decoder_matched_two_pass import inputs
from decoder_memory_delta import OUT, Frame, data_frame, fixed_pairs
from decoder_signed_response import shifted
from decoder_supervised import raw_pool


@torch.no_grad()
def run(ctx, output=OUT):
    from pose_while_inserting.first_frame_training import render_masks

    _, d = raw_pool()
    sets = {
        s: [
            (int(d["episode"][i]), data_frame(d, i))
            for i in np.flatnonzero(d["split"] == s)
        ]
        for s in ("train", "validation")
    }

    def design(frames, offsets):
        x = []
        tags = []
        for ep, data in frames:
            f = Frame(ctx, data)
            gt = data["label_pose"][0]
            ps = np.array([shifted(gt, u / 1000) for u in offsets])
            _, ok = render_masks(ctx[3], ps, data, 0)
            assert ok.all(), (ep, offsets, ok)
            x.append(f.delta(ps, f.m).cpu().numpy())
            tags.extend((ep, u) for u in offsets)
        return np.concatenate(x).astype(float), tags

    fit = (0, -50, 50, -300, 300)
    x, tags = design(sets["train"], fit)
    y = np.array([-u for _, u in tags])
    v, vtags = design(sets["validation"], fit)
    truth = np.array([-u for _, u in vtags])
    # Normalize by one train-only scalar. Enforce zero output for identical feature tensors.
    scale = np.sqrt((x * x).sum(1).mean())
    x /= scale
    v /= scale
    gram = x @ x.T
    valid_gram = v @ x.T
    options = []
    best = (np.inf, 0)
    for lam in (1e-6, 1e-4, 1e-2, 1.0, 100.0):
        dual = np.linalg.solve(gram + lam * np.eye(len(gram)), y)
        residual = np.abs(valid_gram @ dual - truth).reshape(-1, len(fit))
        mae = np.stack(
            (residual[:, 0], residual[:, 1:3].mean(1), residual[:, 3:5].mean(1))
        ).mean()
        options.append(dict(lam=lam, validation_balanced_mae_um=mae))
        if (mae, -lam) < best:
            best = (mae, -lam)
            w = (x.T @ dual) / scale
    np.savez_compressed(
        output / "x_probe.npz", coef_um=w, lambda_selected=-best[1], train_norm=scale
    )
    write(output / "probe_selection.csv", options)
    cases = []
    for split in ("test", "bridge_predicted"):
        cases.append(
            (split, [(ep, rec) for s, ep, rec in inputs(ctx[4], ctx[5]) if s == split])
        )
    rows = []
    for s, frames in list(sets.items()) + cases:
        features, tags = design(frames, (-150, 0, 150))
        for (ep, u), pred in zip(tags, features @ w):
            rows.append(
                dict(split=s, episode=ep, offset=u, target_um=-u, update_um=pred)
            )
    write(output / "probe_x.csv", rows)
    pairs = []
    for group, s, f, center, donor in fixed_pairs(ctx):
        p = center["label_pose"]
        _, ok = render_masks(ctx[3], p, f.d, 0)
        assert ok.all()
        for name, mem in (("native", f.m), ("donor", donor)):
            pred = (f.delta(p, mem).cpu().double().numpy() @ w).item()
            pairs.append(
                dict(
                    group=group,
                    cmd=s,
                    condition=name,
                    target_um=1e6 * (float(f.d["label_pose"][0, 0]) - float(p[0, 0])),
                    update_um=pred,
                )
            )
    write(output / "probe_signed.csv", pairs)
