"""Attribute frozen zero-origin X errors on the eight archived native GT observations."""

import csv
from math import comb
from pathlib import Path

import numpy as np
import torch
from bridge_exploration import write
from decoder_signed_response import DEVICE, ROOT
from decoder_supervised import context, raw_pool
from decoder_x_self_reference import CACHE, read
from decoder_x_zero_origin import OUT as PRIOR

OUT = ROOT / "decoder-x-spatial-origin-v1"
SIDES = ("left", "right")
REGIONS = ("top_left", "top_right", "bottom_left", "bottom_right")


@torch.inference_mode()
def run():
    from pose_while_inserting.contact_masks import compare_masks
    from scipy.ndimage import binary_erosion, distance_transform_edt

    cfg, enc, dec, renderer, extract, bg, _ = context(DEVICE)
    for m in (enc, dec):
        m.eval().requires_grad_(False)
    _, data = raw_pool(True)
    with np.load(PRIOR / "ridge.npz") as f:
        assert f["intercept"] == 0 and f["lam"] == 100 and f["um_per_unit"] == cfg.s_p * 1e6
        weights = f["coef"] * float(f["um_per_unit"]) / float(f["rms"])
    with (PRIOR / "predictions.csv").open() as f:
        archived = {
            int(r["episode"]): float(r["pred_um"])
            for r in csv.DictReader(f)
            if r["split"] == "test" and r["offset"] == "0" and r["model"] == "zero_origin"
        }
    rows = {
        int(r["episode"]): r
        for r in read("candidates.csv")
        if r["split"] == "test" and r["offset"] == "0"
    }
    OUT.mkdir(exist_ok=True)
    totals, sides, regions, plots = [], [], [], []
    for i, e in enumerate(data["episode"]):
        ep = int(e)
        row = rows[ep]
        assert row["legal"] == "True"
        valid = data["valid"][i]
        present = valid.any(axis=(1, 2))
        obs = extract.extract(data["rgb"][i], bg, valid, present) & valid
        gt = data["label_pose"][i].astype(float)
        args = (gt, data["joint_position_m"][i], data["reference_m"][i], valid)
        native = renderer.render_contact(*args)
        assert native["candidate_valid"]
        geom = native["contact"] & valid
        rgb_gt = extract.extract(renderer.render(*args)["rgb"], bg, valid, present) & valid
        h, w = valid.shape[-2:]
        with np.load(CACHE / "features" / row["cache"]) as f:
            ch = f["comparison"][int(row["index"])].reshape(2, 3, h, w)
        np.testing.assert_array_equal(ch[:, 0], obs)
        np.testing.assert_array_equal(ch[:, 1], geom)

        def maps(images, candidate):
            # Candidate and reference stay fixed when repairing the observed mask.
            obs_t = torch.as_tensor(np.stack(images), dtype=torch.float32, device=DEVICE)
            cand = torch.as_tensor(candidate, dtype=torch.float32, device=DEVICE).expand_as(obs_t)
            inputs = torch.stack((obs_t, cand, obs_t - cand), dim=2)
            return dec.image.cnn(inputs.flatten(0, 1)).unflatten(0, (len(images), 2)).cpu().numpy()

        output = maps([geom, obs, rgb_gt], geom)
        terms = (output.astype(float) - output[:1].astype(float)) * weights.reshape(output.shape[1:])
        spatial = terms.sum(axis=2)
        native_map = spatial[1]
        per_side = native_map.sum(axis=(1, 2))
        total = per_side.sum()
        np.testing.assert_allclose(total, archived[ep], atol=0.002, rtol=0)
        expected = spatial[2].sum()
        rgb_pair = maps([rgb_gt, obs], rgb_gt).astype(float)
        rgb_pred = float(((rgb_pair[1] - rgb_pair[0]) * weights.reshape(rgb_pair.shape[1:])).sum())
        totals.append(
            dict(
                episode=ep,
                output_um=total,
                left_um=per_side[0],
                right_um=per_side[1],
                synthetic_rgb_vs_geom_um=expected,
                real_minus_synthetic_um=total - expected,
                rgb_matched_output_um=rgb_pred,
            )
        )
        yy, xx = np.indices((h, w))
        quadrant = (yy >= h // 2) * 2 + (xx >= w // 2)
        # Each image contains only the enabled quadrants' actual mismatches.
        subsets = [np.where(((s >> quadrant) & 1).astype(bool), obs, geom) for s in range(16)]
        extras = obs & ~geom
        missing = geom & ~obs
        layers = maps([*subsets, geom | extras, geom & ~missing], geom).astype(float)
        contributions = ((layers - output[0]) * weights.reshape(output.shape[1:])).sum(axis=(2, 3, 4))
        np.testing.assert_allclose(
            contributions[[0, 15]], np.stack([per_side * 0, per_side]), atol=0.002, rtol=0
        )
        metric = compare_masks(obs, geom, valid, present, True, return_channels=False)
        shap = np.zeros((4, 2))
        for j in range(4):
            for mask in range(16):
                if not mask & (1 << j):
                    shap[j] += (contributions[mask | (1 << j)] - contributions[mask]) / (
                        4 * comb(3, mask.bit_count())
                    )
        np.testing.assert_allclose(shap.sum(axis=0), per_side, atol=0.003, rtol=0)
        for k, name in enumerate(SIDES):
            dist = distance_transform_edt(~(geom[k] ^ binary_erosion(geom[k])))
            xor = extras[k] | missing[k]
            extra_u, missing_u = contributions[-2:, k]
            sides.append(
                dict(
                    episode=ep,
                    side=name,
                    output_um=per_side[k],
                    extra_pixels=extras[k].sum(),
                    missing_pixels=missing[k].sum(),
                    xor_pixels=xor.sum(),
                    near_2px=int((xor & (dist <= 2)).sum()),
                    boundary_px=metric["boundary_px"][k],
                    optical_xor=int(np.count_nonzero(obs[k] != rgb_gt[k])),
                    extra_only_um=extra_u,
                    missing_only_um=missing_u,
                    interaction_um=per_side[k] - extra_u - missing_u,
                )
            )
            for j, reg in enumerate(REGIONS):
                regmask = quadrant == j
                regions.append(
                    dict(
                        episode=ep,
                        side=name,
                        region=reg,
                        shapley_um=shap[j, k],
                        repair_delta_um=per_side[k] - contributions[15 ^ (1 << j), k],
                        xor_pixels=int((xor & regmask).sum()),
                        extra_pixels=int((extras[k] & regmask).sum()),
                        missing_pixels=int((missing[k] & regmask).sum()),
                    )
                )
        plots.append((ep, obs.astype(int) - geom.astype(int), native_map, shap))
        np.savez_compressed(
            OUT / f"episode_{ep}.npz",
            observed=obs,
            geom=geom,
            rgb_gt=rgb_gt,
            valid=valid,
            spatial_um=native_map,
            subset_side_um=contributions[:16],
            input_region_um=shap,
        )
    assert set(archived) == set(data["episode"]) and len(totals) == 8
    write(OUT / "episodes.csv", totals)
    write(OUT / "sides.csv", sides)
    write(OUT / "regions.csv", regions)
    plot(plots)


def plot(plots):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lim = max(float(np.abs(p[2]).max()) for p in plots)
    fig, axes = plt.subplots(len(plots), 4, figsize=(10, 16), layout="constrained")
    for i, (ep, diff, spatial, _) in enumerate(plots):
        for side in range(2):
            axes[i, side].imshow(diff[side], vmin=-1, vmax=1, cmap="bwr", interpolation="nearest")
            im = axes[i, side + 2].imshow(
                spatial[side], vmin=-lim, vmax=lim, cmap="RdBu_r", interpolation="nearest"
            )
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
        axes[i, 0].set_ylabel(str(ep))
    for ax, title in zip(
        axes[0], ["Mask diff L", "Mask diff R", "CNN contribution L", "CNN contribution R"], strict=True
    ):
        ax.set_title(title)
    fig.colorbar(
        im, ax=axes[:, 2:].ravel().tolist(), label="X contribution per feature cell (µm)", shrink=0.45
    )
    fig.savefig(OUT / "spatial.png", dpi=145)
    plt.close(fig)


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
