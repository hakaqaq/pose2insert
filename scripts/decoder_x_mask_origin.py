"""Isolate native comparison mismatch at exact GT and symmetric X candidates."""

import csv
from pathlib import Path

import numpy as np
import torch
from bridge_exploration import write
from decoder_signed_response import DEVICE, ROOT, shifted
from decoder_supervised import context
from decoder_x_crossed import source_frames
from decoder_x_readout import OUT as PROBES
from decoder_x_readout import forward
from rgb_cad_retrieval import FrameScore
from signed_grasp_model import load_frame

OUT = ROOT / "decoder-x-mask-origin-v1"
OFFSETS = np.array([-150, 0, 150])


@torch.inference_mode()
def run():
    from pose_while_inserting.contact_masks import compare_masks
    from pose_while_inserting.sequence_pose import memory_at

    cfg, enc, dec, renderer, extract, *_ = context(DEVICE)
    for model in (enc, dec):
        model.eval().requires_grad_(False)
    probes = {}
    for k in ("cnn_spatial", "query_post_ln"):
        with np.load(PROBES / (k + "_ridge.npz")) as p:
            assert p["metres_per_unit"] == cfg.s_p
            probes[k] = (
                p["mean"],
                float(p["rms"]),
                p["coef"][int(p["selected"])],
                float(p["intercept"]),
            )
    with (ROOT / "decoder-x-crossed-response-v1/states.csv").open() as f:
        native = {r["gt_frame"]: r for r in csv.DictReader(f) if r["mode"] == "native"}
    cells, pairs = [], []
    for group, paths in source_frames().items():
        for cmd, path in sorted(paths.items()):
            d, bg = load_frame(path, DEVICE)
            sc = FrameScore(renderer, extract, bg, d)
            m = memory_at(enc, d, 0, cfg.history, {})
            gt = d["label_pose"][0].astype(float)
            poses = np.stack([shifted(gt, s / 1000) for s in OFFSETS])
            np.testing.assert_allclose((poses[:, 0] - gt[0]) * 1e6, OFFSETS, atol=1e-8)
            geom, optical = [], []
            for pose in poses:
                rend = renderer.render_contact(pose, sc.joints, sc.ref, sc.valid)
                assert rend["candidate_valid"], (path, pose, rend["reason"])
                geom.append(rend["contact"])
                optical.append(sc.extract(renderer.render(pose, sc.joints, sc.ref, sc.valid)["rgb"]))
            pose_t = torch.as_tensor(poses, device=DEVICE, dtype=torch.float32)
            opening = pose_t.new_full((3,), float(d["opening_m"][0]))
            for mode, obs, masks in [
                ("native", sc.mask, geom),
                ("matched_rgb", sc.mask, optical),
                ("matched_geom", geom[1], geom),
            ]:
                res = compare_masks(obs, np.stack(masks), sc.valid, sc.available, np.ones(3, bool))
                if mode == "matched_geom":
                    assert not res["channels"][1, :, 2].any()
                x, raw = forward(
                    dec, m, torch.as_tensor(res["channels"], device=DEVICE), pose_t, opening, cfg.s_p
                )
                pred = {"frozen_B": raw.astype(float) * cfg.s_p * 1e6}
                for k, (mu, rms, w, intercept) in probes.items():
                    pred[k] = (((x[k].astype(float) - mu) / rms) @ w + intercept) * cfg.s_p * 1e6
                if mode == "native":
                    for k, u in pred.items():
                        np.testing.assert_allclose(u[1], float(native[path.name][k]), atol=0.02, rtol=0)
                meta = dict(group=group, cmd_mm=cmd, source=path.name, mode=mode)
                for i, off in enumerate(OFFSETS):
                    row = dict(**meta, offset_um=off, target_um=-off, cost=res["cost"][i])
                    for j, side in enumerate(("left", "right")):
                        a, b = res["channels"][i, j, :2].astype(bool)
                        row.update(
                            {
                                "boundary_px_" + side: res["boundary_px"][i, j],
                                "dice_" + side: res["dice"][i, j],
                                "obs_pixels_" + side: int(a.sum()),
                                "render_pixels_" + side: int(b.sum()),
                                "xor_pixels_" + side: int((a ^ b).sum()),
                            }
                        )
                    cells.append(dict(**row, **{k: v[i] for k, v in pred.items()}))
                for k, u in pred.items():
                    pairs.append(
                        dict(
                            **meta,
                            model=k,
                            exact_um=u[1],
                            exact_abs_um=abs(u[1]),
                            gain=(u[0] - u[2]) / 300,
                            both=int(u[0] > 1 and u[2] < -1),
                            remaining_um=np.abs(-OFFSETS[[0, 2]] - u[[0, 2]]).mean(),
                            gt_cost_lower_both=int(res["cost"][1] < min(res["cost"][[0, 2]])),
                        )
                    )
    assert len(cells) == 81 and len(pairs) == 81
    OUT.mkdir(exist_ok=True)
    write(OUT / "cells.csv", cells)
    write(OUT / "pairs.csv", pairs)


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
