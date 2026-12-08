"""Frozen CAD and decoder replay on signed physical grasps. No simulation scene."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from decoder_root_cause import target, traced
from decoder_supervised import context
from rgb_cad_retrieval import FrameScore


def load_frame(path, device="cuda"):
    with np.load(path) as f:
        d = {
            k: f[k][None]
            for k in (
                "joint_position_m",
                "reference_m",
                "opening_m",
                "valid",
                "available",
                "observed",
                "label_pose",
                "tcp_in_fixture",
            )
        }
        d["images"] = torch.from_numpy(f["rgb"][None])
        d["low"] = torch.as_tensor(
            np.r_[f["arm_q"], f["tcp_in_fixture"], f["opening_m"], f["previous_action"]][None],
            device=device,
            dtype=torch.float32,
        )
        return d, f["background"]


def full_rgb(sc, lib, geo):
    costs = np.full(len(lib), np.inf)
    legal = np.flatnonzero(np.isfinite(geo))

    def cost(rgb):
        return sc.cost(sc.mask, sc.extract(rgb))

    # CUDA rendering stays on the calling thread; each CPU FFT uses the frozen extractor.
    with ThreadPoolExecutor(max_workers=6) as pool:
        for chunk in np.array_split(legal, max(1, int(np.ceil(len(legal) / 24)))):
            imgs = [sc.renderer.render(lib[i], sc.joints, sc.ref, sc.valid)["rgb"] for i in chunk]
            costs[chunk] = list(pool.map(cost, imgs))
    np.testing.assert_allclose(costs[legal[0]], sc.score(lib[legal[0]])["mask_cost"], atol=1e-8)
    return costs


@torch.inference_mode()
def run(stage):
    from pose_while_inserting.first_frame_training import comparison, render_masks
    from pose_while_inserting.inhand_library import retrieve_top8, select_distinct
    from pose_while_inserting.sequence_pose import memory_at
    from pose_while_inserting.signed_grasp import OUT

    cfg, enc, dec, renderer, extract, _, lib = context()
    dec.requires_grad_(False)
    pkg = Path(__import__("pose_while_inserting").__file__).parent
    with np.load(pkg / "data/inhand_00015.npz") as f:
        common = f["nominal"]

    def memory(d):
        return memory_at(enc, d, 0, enc.cfg.history, {})

    paths = sorted(OUT.glob("grasp_[0-9][0-9].npz"))
    idx = {}
    for p in paths:
        with np.load(p) as f:
            idx[int(f["group"]), str(f["axis"]), float(f["cmd"])] = p
    for key, p in idx.items():
        dest = OUT / (p.stem.replace("grasp_", stage + "_") + ".npz")
        if dest.exists():
            with np.load(dest) as saved:
                assert saved["separate_batches"].item()
            continue
        d, bg = load_frame(p)
        sc = FrameScore(renderer, extract, bg, d)
        m = memory(d)
        if stage == "cad":
            geo = retrieve_top8(renderer, lib, sc.mask, sc.joints, sc.ref, sc.valid, sc.available)
            ids = geo["index"]
            cg = geo["library_cost"]
            cr = full_rgb(sc, lib, cg)
            ri = select_distinct(lib, cr)
            starts = np.vstack([common, lib[ids]])
            masks, valid = render_masks(renderer, starts, d, 0)
            assert valid.all(), "Preregistered common candidate or geometric Top-8 is illegal"
            # Keep the single common probe separate from the deployed Top-8 GPU batch.
            batches = [
                traced(renderer, dec, m, d, 0, common[None], masks[:1]),
                traced(renderer, dec, m, d, 0, lib[ids], geo["candidate_mask"]),
            ]
            seq = np.concatenate([torch.stack(path).cpu().numpy() for path, _, _ in batches], axis=1)
            flags = np.concatenate([flags for _, flags, _ in batches], axis=1)
            raw = np.concatenate([torch.stack(outputs).cpu().numpy() for _, _, outputs in batches], axis=1)
            # Rank before loading diagnostic labels.
            end_cost = np.array(
                [sc.score(h)["mask_cost"] if ok else np.inf for h, ok in zip(seq[-1], flags[-1])]
            )
            win = 1 + int(np.argmin(end_cost[1:]))
            assert np.isfinite(end_cost[win])
            gt = d["label_pose"][0]
            need = np.stack(
                [target(torch.tensor(h, device="cuda"), gt, cfg).cpu().numpy() for h in seq[:-1]]
            )
            result = {
                "lib_geo": cg,
                "lib_rgb": cr,
                "geo_ids": ids,
                "rgb_ids": ri,
                "common": common,
                "path": seq,
                "legal": flags,
                "raw": raw,
                "need": need,
                "endpoint_cost": end_cost,
                "winner": win,
                "common_geo_cost": sc.cost(sc.mask, masks[0]),
                "common_rgb_cost": sc.score(common)["mask_cost"],
                "memory": m.cpu().numpy(),
            }
        else:
            group, axis, cmd = key
            center = idx.get((group, "center", 0.0))
            donor = idx.get((group, axis, -cmd))
            if center is None or donor is None:
                continue
            dc, _ = load_frame(center)
            ds, _ = load_frame(donor)
            ms = memory(ds)
            masks, valid = render_masks(renderer, common[None], d, 0)
            ch = torch.as_tensor(comparison(d, 0, masks, valid)["channels"], device="cuda")
            z = ch.clone()
            z[:, :, 2] = 0
            cp = torch.tensor(common[None], device="cuda", dtype=torch.float32)
            opening = cp.new_tensor(d["opening_m"])
            donor_masks, donor_legal = render_masks(renderer, common[None], ds, 0)
            swapped = ch.clone()
            swapped[:, :, 2] = torch.as_tensor(
                comparison(ds, 0, donor_masks, donor_legal)["channels"][:, :, 2], device="cuda"
            )
            cases = [
                ("swap_diff", m, swapped),
                ("center_opening", m, ch),
                ("normal", m, ch),
                ("zero_diff", m, z),
                ("rgb_only", memory(dict(d, low=dc["low"])), ch),
                ("low_only", memory(dict(d, images=dc["images"])), ch),
                ("swap_memory", ms, ch),
                ("center_memory", memory(dc), ch),
            ]
            # Compare to the same single-candidate common forward.
            with np.load(OUT / p.name.replace("grasp_", "cad_")) as archive:
                reference_raw = archive["raw"][0, 0]
            result = {}
            for name, mem, chan in cases:
                vals = []
                with dec.head.register_forward_hook(lambda mod, inp, x, vals=vals: vals.append(x)):
                    dec(
                        mem,
                        chan,
                        cp,
                        cp.new_tensor(dc["opening_m"]) if name == "center_opening" else opening,
                    )
                result[name] = vals[0][0].cpu().numpy()
                result["mem_" + name] = mem.cpu().numpy()
            np.testing.assert_allclose(result["normal"], reference_raw, atol=3e-6)
            result.update(donor=donor.name, center=center.name)
        result["separate_batches"] = True
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **result)
        tmp.replace(dest)
        print("SIGNED", stage, p.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("cad", "intervene"))
    args = parser.parse_args()
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    run(args.stage)
    app.close()
