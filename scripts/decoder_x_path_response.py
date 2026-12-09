"""Paired comparison-image and candidate-condition interventions on frozen test grasps."""

import csv
from pathlib import Path

import numpy as np
import torch
from bridge_exploration import write
from decoder_signed_response import DEVICE, ROOT
from decoder_supervised import context, raw_pool
from decoder_x_readout import OUT as PROBES
from decoder_x_readout import forward

OUT = ROOT / "decoder-x-path-response-v1"
READOUTS = ("cnn_spatial", "query_post_ln", "frozen_B")
OFFSETS = (-150, 0, 150)


def rows(name):
    with (PROBES / name).open() as f:
        return list(csv.DictReader(f))


@torch.inference_mode()
def run():
    from pose_while_inserting.first_frame_training import encode

    cfg, enc, dec, *_ = context(DEVICE)
    for model in (enc, dec):
        model.eval().requires_grad_(False)
    scale = cfg.s_p * 1e6
    ridge = {}
    for k in READOUTS[:2]:
        with np.load(PROBES / (k + "_ridge.npz")) as f:
            assert f["metres_per_unit"] == cfg.s_p
            ridge[k] = (f["mean"], float(f["rms"]), f["coef"][int(f["selected"])], float(f["intercept"]))
    prior = {
        (int(r["episode"]), int(r["offset"]), r["method"]): float(r["pred_um"])
        for r in rows("predictions.csv")
        if r["split"] == "test" and r["method"] in READOUTS
    }
    archived = {
        (int(r["episode"]), int(r["offset"])): r
        for r in rows("candidates.csv")
        if r["split"] == "test" and int(r["offset"]) in OFFSETS
    }
    _, data = raw_pool(True)
    cells, summaries = [], []
    # Matched diagonal endpoints plus their two crossed controls; exact GT is the native zero point.
    grid = ((-150, -150), (-150, 150), (150, -150), (150, 150), (0, 0))
    for i, ep in enumerate(data["episode"]):
        ep = int(ep)
        records = [archived[ep, off] for off in OFFSETS]
        if not all(r["legal"] == "True" for r in records):
            raise ValueError(f"Incomplete archived pair: {ep}")
        assert len({r["cache"] for r in records}) == 1
        h, w = data["valid"][i].shape[-2:]
        with np.load(PROBES / "features" / records[0]["cache"]) as f:
            ch = {
                off: f["comparison"][int(r["index"])].reshape(2, 3, h, w)
                for off, r in zip(OFFSETS, records, strict=True)
            }
        p = {
            off: [float(r[f"candidate_{j}"]) for j in range(7)]
            for off, r in zip(OFFSETS, records, strict=True)
        }
        np.testing.assert_allclose(np.array(p[150])[1:], np.array(p[-150])[1:], atol=0, rtol=0)
        np.testing.assert_allclose((p[150][0] - p[-150][0]) * 1e6, 300, atol=1e-6)
        mem, _ = encode(enc, data, i, DEVICE)
        a = torch.as_tensor(np.stack([ch[s] for s, t in grid]), device=DEVICE)
        q = torch.tensor([p[t] for s, t in grid], device=DEVICE, dtype=torch.float32)
        features, raw = forward(
            dec, mem, a, q, q.new_full((len(q),), float(data["opening_m"][i])), cfg.s_p
        )
        pred = {"frozen_B": raw.astype(float) * scale}
        for k, (mu, rms, coef, b) in ridge.items():
            pred[k] = (((features[k].astype(float) - mu) / rms) @ coef + b) * scale
        for k, u in pred.items():
            for (s, t), v in zip(grid, u, strict=True):
                if s == t:
                    np.testing.assert_allclose(v, prior[ep, s, k], atol=0.025, rtol=0)
                cells.append(
                    dict(
                        episode=ep,
                        method=k,
                        comparison_offset_um=s,
                        pose_offset_um=t,
                        matched=int(s == t),
                        output_um=v,
                    )
                )
            ll, lr, rl, rr, zero = u
            # Average each finite difference over both settings of the other input.
            g_img = ((ll - rl) + (lr - rr)) / 600
            g_pose = ((ll - lr) + (rl - rr)) / 600
            total = (ll - rr) / 300
            np.testing.assert_allclose(g_img + g_pose, total, atol=1e-12)
            if k == "cnn_spatial":
                np.testing.assert_allclose(ll, lr, atol=1e-6)
                np.testing.assert_allclose(rl, rr, atol=1e-6)
            summaries.append(
                dict(
                    episode=ep,
                    method=k,
                    image_gain=g_img,
                    pose_gain=g_pose,
                    native_gain=total,
                    interaction_um=ll - lr - rl + rr,
                    exact_um=zero,
                    exact_abs_um=abs(zero),
                    # Offline only: remove the measured exact-GT output of this same grasp.
                    gt_centered_both=int(ll - zero > 1 and rr - zero < -1),
                    gt_centered_remaining_um=(abs(150 - ll + zero) + abs(-150 - rr + zero)) / 2,
                    both=int(ll > 1 and rr < -1),
                    remaining_um=(abs(150 - ll) + abs(-150 - rr)) / 2,
                )
            )
    assert len(cells) == 8 * 5 * 3
    OUT.mkdir(exist_ok=True)
    write(OUT / "cells.csv", cells)
    write(OUT / "episodes.csv", summaries)
    # Reuse the previous fixed-candidate physical observation pair; keep its denominator separate.
    fixed = [r for r in rows("fixed_pairs.csv") if float(r["amp"]) == 0.15 and r["method"] in READOUTS]
    assert len(fixed) == 9
    write(OUT / "fixed_observation_pairs.csv", fixed)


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
