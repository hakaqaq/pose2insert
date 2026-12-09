"""Paired nonzero-X evaluation of the frozen zero-origin readout under RGB-consistent comparison."""

import csv
from pathlib import Path

import numpy as np
import torch
from bridge_exploration import write
from decoder_signed_response import DEVICE, ROOT, shifted
from decoder_supervised import context, raw_pool
from decoder_x_spatial_origin import OUT as EXACT
from decoder_x_zero_origin import OUT as PRIOR

OUT = ROOT / "decoder-x-matched-response-v1"
OFFSETS = (-300, -150, -50, 0, 50, 150, 300)


@torch.inference_mode()
def run():
    cfg, enc, dec, renderer, extractor, bg, _ = context(DEVICE)
    for m in (enc, dec):
        m.eval().requires_grad_(False)
    with np.load(PRIOR / "ridge.npz") as f:
        assert f["intercept"] == 0 and f["um_per_unit"] == cfg.s_p * 1e6
        weights = f["coef"] * (float(f["um_per_unit"]) / float(f["rms"]))
    with (EXACT / "episodes.csv").open() as f:
        exact = {int(r["episode"]): float(r["rgb_matched_output_um"]) for r in csv.DictReader(f)}
    with (PRIOR / "predictions.csv").open() as f:
        previous = {
            (int(r["episode"]), int(r["offset"])): float(r["pred_um"])
            for r in csv.DictReader(f)
            if r["split"] == "test" and r["model"] == "zero_origin"
        }
    _, data = raw_pool(True)
    rows = []
    pairs = []
    for i, episode in enumerate(data["episode"]):
        ep = int(episode)
        valid = data["valid"][i]
        available = valid.any(axis=(1, 2))

        def support(rgb):
            return extractor.extract(rgb, bg, valid, available) & valid

        obs = support(data["rgb"][i])
        gt = data["label_pose"][i].astype(float)
        for offset in OFFSETS:
            p = shifted(gt, offset / 1000)
            target = (gt[0] - p[0]) * 1e6
            np.testing.assert_allclose(target, -offset, atol=1e-8)
            args = (p, data["joint_position_m"][i], data["reference_m"][i], valid)
            geom = renderer.render_contact(*args)
            assert geom["candidate_valid"], (ep, offset, geom["reason"])
            for mode, cand in (
                ("legacy", geom["contact"] & valid),
                ("rgb_matched", support(renderer.render(*args)["rgb"])),
            ):
                lights = torch.as_tensor(np.stack([cand, obs]), dtype=torch.float32, device=DEVICE)
                base = lights[:1].expand_as(lights)
                channels = torch.stack((lights, base, lights - base), dim=2)
                a, b = dec.image.cnn(channels.flatten(0, 1)).reshape(2, -1).cpu().double().numpy()
                u = float((b - a) @ weights)
                if mode == "legacy":
                    np.testing.assert_allclose(u, previous[ep, offset], atol=0.003, rtol=0)
                elif not offset:
                    np.testing.assert_allclose(u, exact[ep], atol=0.003, rtol=0)
                rows.append(
                    dict(
                        episode=ep,
                        mode=mode,
                        offset_um=offset,
                        target_um=target,
                        pred_um=u,
                        remaining_um=abs(target - u),
                        xor_pixels=np.count_nonzero(cand != obs),
                    )
                )
        for mode in ("legacy", "rgb_matched"):
            ends = {
                r["offset_um"]: r["pred_um"] for r in rows if r["episode"] == ep and r["mode"] == mode
            }
            for amp in (50, 150, 300):
                l, r = ends[-amp], ends[amp]
                pairs.append(
                    dict(
                        episode=ep,
                        mode=mode,
                        amp_um=amp,
                        both=int(l > 1 and r < -1),
                        both_shrink=int(abs(amp - l) < amp and abs(-amp - r) < amp),
                        gain=(l - r) / (2 * amp),
                        bias_um=(l + r) / 2,
                        remaining_um=(abs(amp - l) + abs(-amp - r)) / 2,
                    )
                )
    assert len(rows) == 112 and len(pairs) == 48
    OUT.mkdir(exist_ok=True)
    write(OUT / "candidates.csv", rows)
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
