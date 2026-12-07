"""Frozen first-frame ablation. Retrieval and endpoint selection use observations only."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from bridge_exploration import write
from frozen_pose_source import ROOT, SEEDS, poses, table
from pose_stage_diagnostic import ARCHIVE, errors, perturb

OUT = ROOT / "rgb-consistent-retrieval-v1"
OLD = ROOT / "pose-stage-diagnostic-v1"
AXES = ("X", "Y", "Z", "Rx", "Ry", "Rz")


class FrameScore:
    def __init__(self, renderer, extractor, bg, data):
        self.renderer = renderer
        self.extractor = extractor
        self.bg = bg
        self.joints, self.ref, self.valid, self.available = (
            data[key][0] for key in ("joint_position_m", "reference_m", "valid", "available")
        )
        self.rgb = data["images"][0].numpy()
        self.mask = self.extract(self.rgb)
        np.testing.assert_array_equal(self.mask, data["observed"][0])
        # Diagnostic only: fixed subpixel image registration shift, same cameras/weights.
        import cv2

        transform = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.0]])
        self.shift_rgb = np.stack(
            [
                cv2.warpAffine(im, transform, (im.shape[1], im.shape[0]), borderMode=cv2.BORDER_REPLICATE)
                for im in self.rgb
            ]
        )
        self.shift_mask = self.extract(self.shift_rgb)
        # Independent photometric probe: change contact contrast, preserve unloaded reference.
        contrast = (self.rgb.astype(float) - self.bg) * np.array([0.8, 1.15, 0.9])
        self.contrast_rgb = np.clip(np.rint(self.bg + contrast), 0, 255).astype(np.uint8)
        self.contrast_mask = self.extract(self.contrast_rgb)

    def extract(self, rgb):
        return self.extractor.extract(rgb, self.bg, self.valid, self.available)

    def cost(self, obs, candidate):
        from pose_while_inserting.contact_masks import compare_masks

        return float(
            compare_masks(obs, candidate, self.valid, self.available, True, return_channels=False)["cost"]
        )

    def score(self, pose, *, local=False):
        rgb = self.renderer.render(pose, self.joints, self.ref, self.valid)["rgb"]
        mask = self.extract(rgb)
        out = {"mask_cost": self.cost(self.mask, mask)}
        if local:
            domain = self.valid & self.available[:, None, None]
            out.update(
                rgb_mae=np.abs(rgb.astype(float) - self.rgb)[domain].mean(),
                shifted_rgb_mae=np.abs(rgb.astype(float) - self.shift_rgb)[domain].mean(),
                shifted_mask_cost=self.cost(self.shift_mask, mask),
                contrast_rgb_mae=np.abs(rgb.astype(float) - self.contrast_rgb)[domain].mean(),
                contrast_mask_cost=self.cost(self.contrast_mask, mask),
            )
        return out


def refine(memory, dec, data, scorer, library, ids, geometric_masks):
    from pose_while_inserting.first_frame_training import as_tensor, two_passes

    t = perf_counter()
    paths, scores, _ = two_passes(
        scorer.renderer, dec, memory, data, 0, as_tensor(library[ids], memory.device), geometric_masks
    )
    paths = np.stack([x.cpu().numpy() for x in paths])
    seconds = perf_counter() - t
    t = perf_counter()
    rgb_cost = np.full(len(ids), np.inf)
    for i in np.flatnonzero(np.isfinite(scores["cost"])):
        rgb_cost[i] = scorer.score(paths[-1, i])["mask_cost"]
    assert np.isfinite(rgb_cost).any()
    return paths, scores["cost"], rgb_cost, seconds, perf_counter() - t


def local_probes(scorer, centres, gt, tcp):
    rows = []
    for name, centre in centres.items():
        for axis, label in enumerate(AXES):
            magnitudes = (10, 50, 100, 200) if axis < 3 else (0.01, 0.05, 0.10, 0.25, 0.50)
            for delta in (0, *magnitudes, *(-v for v in magnitudes)):
                change = np.zeros(6)
                change[axis] = delta / 1000 if axis < 3 else delta
                h = perturb(centre, change[:3], change[3:])
                legal = scorer.renderer.render_contact(h, scorer.joints, scorer.ref, scorer.valid)[
                    "candidate_valid"
                ]
                row = dict(centre=name, axis=label, delta=delta, legal=legal, **errors(h, gt, tcp))
                if legal:
                    row.update(scorer.score(h, local=True))
                rows.append(row)
    return rows


def run(out):
    from pose_while_inserting import joint_ppo as p
    from pose_while_inserting.contact_masks import RGBSupport
    from pose_while_inserting.first_frame_training import render_masks
    from pose_while_inserting.inhand_library import pose_errors, select_distinct
    from pose_while_inserting.sequence_pose import memory_at

    out.mkdir(exist_ok=True, parents=True)
    weights = torch.load(ROOT / "round_10.pt", map_location="cpu", weights_only=True)
    _, enc, dec = p.load_model(p.DIRECTORY, "stability_temporal_best.pt", "cuda")
    for model, k in ((enc, "encoder"), (dec, "decoder")):
        model.load_state_dict(weights[k])
        model.eval().requires_grad_(False)
    with np.load(Path(p.__file__).with_name("data") / "inhand_00015.npz") as f:
        library = f["poses"]
    with np.load(p.DIRECTORY.parent / "ws-rgb/no_contact.npz") as f:
        bg = f["rgb"]
    renderer = p.CandidateRenderer("cuda")
    extractor = RGBSupport()
    old_rank = table(OLD / "rerank.csv")
    for seed in SEEDS:
        with np.load(ARCHIVE / "predicted" / f"eval_{seed}.npz") as f:
            if "label_pose" not in f:
                continue
            d = {
                k: f[k][:1]
                for k in ("observed", "reference_m", "available", "valid", "joint_position_m", "opening_m")
            }
            d.update(images=torch.from_numpy(f["rgb"][:1]), low=poses(f)[0][:1].cuda())
            gt, tcp, archived_pose, archived_id = (
                f["label_pose"][0],
                f["tcp_in_fixture"][0],
                f["online_pose"][0],
                int(f["init_id"]),
            )
        scorer = FrameScore(renderer, extractor, bg, d)
        memory = memory_at(enc, d, 0, enc.cfg.history, {})
        t = perf_counter()
        geom = p.retrieve_top8(
            renderer, library, scorer.mask, scorer.joints, scorer.ref, scorer.valid, scorer.available
        )
        geom_time = perf_counter() - t
        geo_cost = geom["library_cost"]
        feasible = np.flatnonzero(np.isfinite(geo_cost))
        reference = [r for r in old_rank if r["source"] == "predicted" and int(r["seed"]) == seed]
        # Pilot on existing endpoints with independently archived RGB costs, before full retrieval.
        old_path = np.load(OLD / f"predicted_{seed}.npz")
        np.testing.assert_array_equal(geom["index"], old_path["top_ids"])
        np.testing.assert_allclose(geo_cost, old_path["library_mask_cost"], atol=1e-6, rtol=0)
        t = perf_counter()
        for r in reference:
            slot = np.where(geom["index"] == int(r["candidate"]))[0].item()
            score = scorer.score(old_path["top_paths"][-1, slot])["mask_cost"]
            np.testing.assert_allclose(score, float(r["rgb_cost"]), atol=1e-8, rtol=0)
        old_path.close()
        print(
            "PILOT", seed, len(reference), perf_counter() - t, "s;", len(feasible), "rankable", flush=True
        )

        t = perf_counter()
        rgb_cost = np.full(len(library), np.inf)
        for i in feasible:
            rgb_cost[i] = scorer.score(library[i])["mask_cost"]
        rgb_ids = select_distinct(library, rgb_cost)
        rgb_time = perf_counter() - t
        tables = {k: [] for k in ("library", "ranking", "branches", "endpoints", "probes", "cost")}
        packed = {"library_pose": library, "geometry_cost": geo_cost, "rgb_cost": rgb_cost}
        dm, rad = pose_errors(library, gt)
        dist = np.hypot(dm / 0.00015, np.rad2deg(rad) / 0.25)
        nearest = int(np.argmin(dist))
        for i, h in enumerate(library):
            tables["library"].append(
                dict(
                    id=i,
                    legal=np.isfinite(geo_cost[i]),
                    geometry_cost=geo_cost[i],
                    rgb_cost=rgb_cost[i],
                    oracle_distance=dist[i],
                    **errors(h, gt, tcp),
                )
            )
        for name, cost, ids, secs in (
            ("geometry", geo_cost, geom["index"], geom_time),
            ("rgb", rgb_cost, rgb_ids, rgb_time),
        ):
            ordered = np.argsort(cost, kind="stable")
            for dedup, idx in ((False, ordered[:8]), (True, ids)):
                k = idx[np.argmin(dist[idx])]
                tables["ranking"].append(
                    dict(
                        retrieval=name,
                        dedup=dedup,
                        top1=idx[0],
                        ids=" ".join(map(str, idx)),
                        nearest=nearest,
                        nearest_rank=int(np.flatnonzero(ordered == nearest)[0] + 1),
                        nearest_present=nearest in idx,
                        top5_neighbours=int(np.isin(np.argsort(dist)[:5], idx).sum()),
                        best_id=k,
                        best_mm=dm[k] * 1000,
                        best_deg=np.rad2deg(rad[k]),
                        **errors(library[idx[0]], gt, tcp),
                    )
                )
            t = perf_counter()
            if name == "geometry":
                masks = geom["candidate_mask"]
            else:
                masks, ok = render_masks(renderer, library[ids], d, 0)
                assert ok.all()
            prepare = perf_counter() - t
            path, gcost, rcost, dt, rt = refine(memory, dec, d, scorer, library, ids, masks)
            packed.update(
                {
                    name + "_ids": ids,
                    name + "_path": path,
                    name + "_end_geo": gcost,
                    name + "_end_rgb": rcost,
                }
            )
            for j, i in enumerate(ids):
                for turn in range(3):
                    tables["endpoints"].append(
                        dict(
                            retrieval=name,
                            id=i,
                            turn=turn,
                            geo_end_cost=gcost[j],
                            rgb_end_cost=rcost[j],
                            **errors(path[turn, j], gt, tcp),
                        )
                    )
            for branch, end in zip(("A", "B") if name == "geometry" else ("C", "D"), (gcost, rcost)):
                j = int(np.argmin(end))
                if branch == "A":
                    assert ids[j] == archived_id
                    np.testing.assert_allclose(path[-1, j], archived_pose, atol=2e-6, rtol=0)
                if branch == "B":
                    assert ids[j] == int(min(reference, key=lambda r: float(r["rgb_cost"]))["candidate"])
                for turn in range(3):
                    tables["branches"].append(
                        dict(branch=branch, id=ids[j], turn=turn, **errors(path[turn, j], gt, tcp))
                    )
            tables["cost"].append(
                {
                    "retrieval": name,
                    "library_rows": len(library),
                    "rankable": len(feasible),
                    "retrieval_s": secs,
                    "geometry_prepare_s": prepare,
                    "decoder_and_geo_ranking_s": dt,
                    "rgb_end_ranking_s": rt,
                    "legal_endpoints": np.isfinite(gcost).sum(),
                }
            )
        # GT is used only for post-selection labels and these explicitly offline probes.
        local_t = perf_counter()
        tables["probes"] = local_probes(
            scorer, {"gt": gt, "library_oracle": library[nearest], "rgb_top1": library[rgb_ids[0]]}, gt, tcp
        )
        for k, rows in tables.items():
            write(out / f"{seed}_{k}.csv", [dict(seed=seed, **r) for r in rows])
        np.savez_compressed(out / f"{seed}.npz", **packed)
        print("DONE", seed, geom_time, rgb_time, "local_s", perf_counter() - local_t, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    with torch.inference_mode():
        run(args.output)
    app.close()
