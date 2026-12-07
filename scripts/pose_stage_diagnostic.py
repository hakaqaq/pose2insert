"""Offline error attribution on frozen Bridge observations; no scene or physics steps."""

import argparse
from pathlib import Path

import numpy as np
import torch
from bridge_exploration import write
from frozen_pose_source import ROOT, SEEDS, columns, poses, rot

ARCHIVE = ROOT / "perception-ablation"


def errors(h, gt, tcp):
    p = (h[:3] - gt[:3]) * 1000
    r = (rot(h) * rot(gt).inv()).as_rotvec(degrees=True)
    pf, rf = rot(tcp).apply([p, r])
    return dict(
        mm=np.linalg.norm(p),
        deg=np.linalg.norm(r),
        **columns("tcp", np.r_[p, r]),
        **columns("fixture", np.r_[pf, rf]),
        **columns(
            "assembly_component",
            np.r_[
                pf,
                (rot(tcp) * rot(h)).as_rotvec(degrees=True) - (rot(tcp) * rot(gt)).as_rotvec(degrees=True),
            ],
        ),
        within=bool(np.linalg.norm(pf[:2]) < 0.15 and abs(pf[2]) < 0.20 and np.linalg.norm(r) < 0.25),
    )


def perturb(gt, translation_mm, rotation_deg):
    from scipy.spatial.transform import Rotation

    q = (Rotation.from_rotvec(rotation_deg, degrees=True) * rot(gt)).as_quat()
    return np.r_[gt[:3] + np.asarray(translation_mm) / 1000, np.roll(q, 1)]


def first_frame(renderer, dec, memory, d, library, gt, tcp, tag, output, arrays, tables, extractor, bg):
    from pose_while_inserting.contact_masks import compare_masks
    from pose_while_inserting.first_frame_training import as_tensor, render_masks, two_passes
    from pose_while_inserting.inhand_library import pose_errors

    ids, observed, valid = d["initial_ids"], d["observed"][0], d["valid"][0]
    dm, rad = pose_errors(library, gt)
    distance = np.hypot(dm / 0.00015, np.rad2deg(rad) / 0.25)
    full, top = np.argmin(distance), ids[distance[ids].argmin()]
    tensor = lambda x: as_tensor(x, memory.device)
    paths, scores, _ = two_passes(renderer, dec, memory, d, 0, tensor(library[ids]), d["initial_mask"])
    slot = np.argmin(scores["cost"])
    assert np.isfinite(scores["cost"][slot])
    actual = int(ids[slot])
    starts = {"full": library[full], "top": library[top], "selected": library[actual], "gt": gt}
    zero = np.zeros(3)
    for axis, e in enumerate(np.eye(3)):
        for sign in (-1, 1):
            for mm, deg in ((0.05, 0.10), (0.15, 0.25), (0.50, 1.0)):
                starts[f"t{axis}_{sign * mm:+.2f}"] = perturb(gt, sign * mm * e, zero)
                starts[f"r{axis}_{sign * deg:+.2f}"] = perturb(gt, zero, sign * deg * e)
    starts["near"] = perturb(gt, [0.05, 0, 0], [0, 0.1, 0])
    names = list(starts)
    seeds = np.stack(list(starts.values()))
    masks, legal = render_masks(renderer, seeds, d, 0)
    path, s, ok1 = two_passes(renderer, dec, memory, d, 0, tensor(seeds), masks)
    h = np.stack([v.cpu().numpy() for v in path])
    # The actual selection uses the production eight-candidate batch and final mask ranking.
    h[:, names.index("selected")] = np.stack([v[slot].cpu().numpy() for v in paths])
    flags = np.stack([legal, legal & ok1, legal & np.isfinite(s["cost"])])
    for j, name in enumerate(names):
        for turn in range(3):
            tables["initial"].append(
                dict(**tag, start=name, turn=turn, legal=flags[turn, j], **errors(h[turn, j], gt, tcp))
            )
    fp = rot(tcp).apply(library[:, :3] - gt[:3])
    within = (
        (np.linalg.norm(fp[:, :2], axis=1) < 0.00015)
        & (np.abs(fp[:, 2]) < 0.00020)
        & (np.rad2deg(rad) < 0.25)
    )
    tables["library"].append(
        dict(
            **tag,
            size=len(library),
            full_within=int(within.sum()),
            top_within=int(within[ids].sum()),
            full_id=full,
            top_id=top,
            selected_id=actual,
            selected_retrieval_rank=slot + 1,
            full_in_top=full in ids,
            selected_is_top=actual == top,
            full_rankable=np.isfinite(output["library_cost"][full]),
            full_mask_rank=1 + int(np.sum(output["library_cost"] < output["library_cost"][full])),
            full_min_mm=dm.min() * 1000,
            full_min_deg=np.rad2deg(rad.min()),
            top_min_mm=dm[ids].min() * 1000,
            top_min_deg=np.rad2deg(rad[ids].min()),
        )
    )
    record = {
        "gt": gt,
        "tcp": tcp,
        "top_ids": ids,
        "top_paths": np.stack([x.cpu().numpy() for x in paths]),
        "top_final_cost": scores["cost"],
        "oracle_distance": distance,
        "library_mask_cost": output["library_cost"],
        "starts": names,
        "paths": h,
        "legal": flags,
        "observed": observed,
        "valid": valid,
        "sensor_zero": renderer.zero,
        "joint_axes": renderer.axes,
        "reference_m": d["reference_m"][0],
    }
    # Compare like with like: the geometric CAD support and the output of the
    # same RGB extractor on the very same rendered GT geometry.
    joints, ref, available = d["joint_position_m"][0], d["reference_m"][0], d["available"][0]
    np.testing.assert_array_equal(extractor.extract(d["images"][0].numpy(), bg, valid, available), observed)
    synthetic = renderer.render(gt, joints, ref, valid)
    synth_mask = extractor.extract(synthetic["rgb"], bg, valid, available)
    record.update(
        synthetic_gt_rgb=synthetic["rgb"],
        actual_rgb=d["images"][0].numpy(),
        sensor_centres_TCP=renderer.zero[:, :3, 3] + renderer.axes * joints[:, None],
    )
    chosen_path = h[:, names.index("selected")]
    # Rescore the same eight *refined* hypotheses; no change to online retrieval.
    for j, final_pose in enumerate(paths[2].cpu().numpy()):
        if not np.isfinite(scores["cost"][j]):
            continue
        rgb = renderer.render(final_pose, joints, ref, valid)["rgb"]
        optical = extractor.extract(rgb, bg, valid, available)
        cost = compare_masks(observed, optical, valid, available, True, return_channels=False)["cost"]
        tables["rerank"].append(
            dict(
                **tag,
                candidate=int(ids[j]),
                actual=(j == slot),
                geometry_cost=scores["cost"][j],
                rgb_cost=cost,
                **errors(final_pose, gt, tcp),
            )
        )
    for label, pose in (
        ("rgb_extracted_refined", chosen_path[-1]),
        ("rgb_extracted_gt", gt),
        ("gt", gt),
        ("selected", library[actual]),
        ("full", library[full]),
        ("refined", chosen_path[-1]),
    ):
        mask, ok = render_masks(renderer, [pose], d, 0)
        mask = mask[0]
        if label == "rgb_extracted_gt":
            np.testing.assert_array_equal(mask, synthetic["contact"])
            mask = synth_mask
        elif label == "rgb_extracted_refined":
            rgb = renderer.render(pose, joints, ref, valid)["rgb"]
            mask = extractor.extract(rgb, bg, valid, available)
        record["mask_" + label] = mask
        sc = compare_masks(observed, mask, valid, d["available"][0], ok[0], return_channels=False)
        for side, hand in enumerate(("left", "right")):
            a, b = observed[side] & valid[side], mask[side] & valid[side]
            center = lambda m: np.argwhere(m).mean(0)[::-1] if m.any() else np.full(2, np.nan)
            ca, cb = center(a), center(b)
            tables["mask"].append(
                dict(
                    **tag,
                    pose=label,
                    side=hand,
                    legal=ok[0],
                    cost=sc["cost"],
                    dice=sc["dice"][side],
                    boundary_px=sc["boundary_px"][side],
                    iou=(a & b).sum() / max((a | b).sum(), 1),
                    observed_px=a.sum(),
                    rendered_px=b.sum(),
                    observed_u=ca[0],
                    observed_v=ca[1],
                    rendered_u=cb[0],
                    rendered_v=cb[1],
                    du=cb[0] - ca[0],
                    dv=cb[1] - ca[1],
                    valid_px=valid[side].sum(),
                    opening_mm=d["opening_m"][0] * 1000,
                    joint_mm=d["joint_position_m"][0, side] * 1000,
                    reference_mm=np.median(d["reference_m"][0, side][valid[side]]) * 1000,
                )
            )
    np.savez_compressed(arrays, **record)
    return (
        chosen_path[-1],
        h[-1, names.index("near")],
        h[1, names.index("gt")],
        actual,
        flags[-1, names.index("near")],
    )


def run(out):
    from pose_while_inserting import joint_ppo as p
    from pose_while_inserting.contact_masks import RGBSupport
    from pose_while_inserting.sequence_pose import advance, memory_at

    out.mkdir(exist_ok=True, parents=True)
    tables = {k: [] for k in ("initial", "mask", "library", "tracking", "rerank")}
    weights = torch.load(ROOT / "round_10.pt", map_location="cpu", weights_only=True)
    _, enc, dec = p.load_model(p.DIRECTORY, "stability_temporal_best.pt", "cuda")
    for model, key in ((enc, "encoder"), (dec, "decoder")):
        model.load_state_dict(weights[key])
        model.eval().requires_grad_(False)
    renderer = p.CandidateRenderer("cuda")
    extractor = RGBSupport()
    with np.load(p.DIRECTORY.parent / "ws-rgb/no_contact.npz") as f:
        bg = f["rgb"]
    with np.load(Path(p.__file__).with_name("data") / "inhand_00015.npz") as f:
        library = f["poses"]
    for source in ("predicted", "gt"):
        for seed in SEEDS:
            with np.load(ARCHIVE / source / f"eval_{seed}.npz") as f:
                if "label_pose" not in f:
                    continue
                n = len(f["action"]) if source == "gt" else 1
                d = {
                    k: f[k][:n]
                    for k in (
                        "observed",
                        "reference_m",
                        "available",
                        "valid",
                        "joint_position_m",
                        "opening_m",
                    )
                }
                d.update(images=torch.from_numpy(f["rgb"][:n]), low=poses(f)[0][:n].cuda())
                truth, tcp = f["label_pose"][:n], f["tcp_in_fixture"][:n]
                archived = (
                    (int(f["init_id"]), f["online_pose"][0], f["initial_ids"])
                    if source == "predicted"
                    else None
                )
            np.testing.assert_allclose(d["opening_m"], d["joint_position_m"].sum(1), atol=1e-8, rtol=0)
            results = p.retrieve_top8(
                renderer,
                library,
                *(d[k][0] for k in ("observed", "joint_position_m", "reference_m", "valid", "available")),
            )
            d.update(
                initial_ids=results["index"],
                initial_pose=results["pose"],
                initial_mask=results["candidate_mask"],
            )
            tag = {"source": source, "seed": seed}
            features = {}
            memory = memory_at(enc, d, 0, enc.cfg.history, features)
            a, b, c, chosen, ok = first_frame(
                renderer,
                dec,
                memory,
                d,
                library,
                truth[0],
                tcp[0],
                tag,
                results,
                out / f"{source}_{seed}.npz",
                tables,
                extractor,
                bg,
            )
            if archived:
                assert chosen == archived[0]
                np.testing.assert_array_equal(results["index"], archived[2])
                np.testing.assert_allclose(a, archived[1], atol=2e-6, rtol=0)
            else:
                for branch, start in (("retrieved", a), ("near", b), ("gt_each", c)):
                    prior = torch.as_tensor(start, device="cuda")[None]
                    prev_residual = None
                    features = {}
                    for t in range(n):
                        status = "ok"
                        if t:
                            if branch == "gt_each":
                                prior = torch.as_tensor(
                                    truth[t : t + 1], device="cuda", dtype=torch.float32
                                )
                            prior, status = advance(
                                renderer, enc, dec, d, t, prior, features, enc.cfg.history
                            )
                        elif branch == "near" and not ok:
                            status = "illegal_update"
                        elif t == 0:
                            # Check the single update at GT just like subsequent C frames.
                            from pose_while_inserting.first_frame_training import render_masks

                            _, legal = render_masks(renderer, [start], d, 0)
                            if not legal[0]:
                                status = "illegal_update"
                        row = dict(**tag, branch=branch, frame=t + 1, status=status)
                        tables["tracking"].append(row)
                        if status != "ok":
                            break
                        h = prior[0].cpu().numpy()
                        res = rot(h) * rot(truth[t]).inv()
                        dp = (h[:3] - truth[t, :3]) * 1000
                        row.update(**errors(h, truth[t], tcp[t]))
                        if prev_residual is not None:
                            row.update(
                                jitter_mm=np.linalg.norm(dp - prev_residual[0]),
                                jitter_deg=(res * prev_residual[1].inv()).magnitude() * 180 / np.pi,
                            )
                        prev_residual = dp, res
            print("verified", source, seed, flush=True)
    for key, rows in tables.items():
        write(out / (key + ".csv"), rows)
    print("COMPLETE", {k: len(v) for k, v in tables.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "pose-stage-diagnostic-v1")
    args = parser.parse_args()
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    with torch.inference_mode():
        run(args.output)
    app.close()
