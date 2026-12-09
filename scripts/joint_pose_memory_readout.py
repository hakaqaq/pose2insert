"""Frozen first-frame Decoder and optional endpoint selection using its own Encoder memory."""

from pathlib import Path

import numpy as np
import torch
from bridge_exploration import write
from decoder_matched_two_pass import OUT as REPLAY, inputs
from decoder_signed_response import DEVICE, ROOT
from decoder_supervised import context, passes
from frozen_pose_source import rot
from pose_stage_diagnostic import errors
from rgb_cad_retrieval import FrameScore

OUT = ROOT / "joint-pose-memory-readout-v1"


@torch.inference_mode()
def run():
    from pose_while_inserting.sequence_pose import memory_at

    cfg, enc, dec, renderer, ext, bg, library = context(DEVICE)
    for m in (enc, dec):
        m.requires_grad_(False).eval()
    with np.load(ROOT / "grasp-prior-hybrid-ablation-v1/cad_points.npz") as f:
        points = f["xyz_mm"]
    frames = list(inputs(ext, bg))
    OUT.mkdir(exist_ok=False)
    choices, responses, scores = [], [], []
    for split in dict.fromkeys(s for s, _, _ in frames):
        group = [(ep, d) for s, ep, d in frames if s == split]
        for i, (ep, d) in enumerate(group):
            donor, other = group[(i + 1) % len(group)]
            assert ep != donor
            sc = FrameScore(renderer, ext, bg, d)

            def encode(img):
                return memory_at(enc, dict(d, images=img), 0, cfg.history, {})

            native, swapped = encode(d["images"]), encode(other["images"])
            with np.load(REPLAY / f"{split}_{ep}_legacy.npz") as f:
                ids = f["library_ids"]
                historic = f["path"][:, :8]
                archived_win = int(np.argmin(f["endpoint_rgb_cost"][:8]))
            start = library[ids]
            if "initial_mask" in d:
                mask = d["initial_mask"]
            else:
                mask, ok = renderer.contact_batch(
                    start,
                    sc.joints,
                    torch.as_tensor(sc.ref, device=DEVICE),
                    torch.as_tensor(sc.valid, device=DEVICE),
                )
                assert ok.all()
                mask = mask.cpu().numpy()

            def refine(mem):
                path, valid = passes(renderer, dec, mem, d, 0, start, mask)
                return torch.stack(path).cpu().double().numpy(), valid[-1]

            path, valid = refine(native)
            swap_path, swap_valid = refine(swapped)
            np.testing.assert_allclose(path, historic, rtol=0, atol=4e-6)
            assert np.all(valid) and np.all(swap_valid)
            gt, tcp = d["label_pose"][0], d["tcp_in_fixture"][0]
            meta = dict(dataset=split, episode=ep, donor=donor)
            for j, idx in enumerate(ids):
                for turn in (1, 2):
                    a, b = path[turn, j], swap_path[turn, j]
                    responses.append(
                        dict(
                            **meta,
                            candidate=int(idx),
                            turn=turn,
                            native_mm=errors(a, gt, tcp)["mm"],
                            swap_mm=errors(b, gt, tcp)["mm"],
                            native_deg=errors(a, gt, tcp)["deg"],
                            swap_deg=errors(b, gt, tcp)["deg"],
                            shift_um=np.linalg.norm(a[:3] - b[:3]) * 1e6,
                            shift_deg=(rot(a) * rot(b).inv()).magnitude() * 180 / np.pi,
                        )
                    )

            costs = []
            for j, p in enumerate(path[-1]):
                rgb = renderer.render(p, sc.joints, sc.ref, sc.valid)["rgb"]
                cm = encode(torch.from_numpy(rgb[None]))
                # All tokens of the final memory, including its robot-state token.
                mses = [
                    float((mem.double() - cm.double()).square().mean())
                    for mem in (native, swapped)
                ]
                costs.append((sc.cost(sc.mask, sc.extract(rgb)), *mses))
                scores.append(
                    dict(
                        **meta,
                        candidate=int(ids[j]),
                        mask_cost=costs[-1][0],
                        native_mse=mses[0],
                        donor_mse=mses[1],
                    )
                )
            winners = np.argmin(costs, axis=0)
            assert winners[0] == archived_win
            for method, j in zip(("B_mask", "B_memory", "B_donor_memory"), winners):
                p = path[-1, j]
                e = errors(p, gt, tcp)
                add = np.linalg.norm(
                    rot(p).apply(points)
                    - rot(gt).apply(points)
                    + 1000 * (p[:3] - gt[:3]),
                    axis=1,
                ).mean()
                choices.append(
                    dict(
                        **meta,
                        method=method,
                        candidate=int(ids[j]),
                        mm=e["mm"],
                        deg=e["deg"],
                        add_mm=add,
                        strict=int(e["within"]),
                    )
                )
    assert len(choices) == 45 and len(responses) == 240 and len(scores) == 120
    for name, rows in (
        ("choices", choices),
        ("responses", responses),
        ("scores", scores),
    ):
        write(OUT / f"{name}.csv", rows)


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
