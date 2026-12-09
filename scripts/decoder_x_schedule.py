"""Audit X supervision in the archived batches with the Decoder parameters held fixed."""

import ast
import copy
import csv
from pathlib import Path

import numpy as np
import torch
from bridge_exploration import write
from decoder_matched_training import OUT as PARENT
from decoder_matched_training import RGBComparison
from decoder_signed_response import DEVICE
from decoder_supervised import OUT as SCHEDULE_DIR
from decoder_supervised import context, passes, raw_pool

OUT = PARENT / "frozen-x-schedule"


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def sensitivity(dec, memory, renderer, data, i, starts, masks, weights, sdf, cfg):
    """Per-example loss gradients wrt X outputs, and inputs to the shared final linear layer."""
    from pose_while_inserting.first_frame_training import terms

    raw, features = [], []

    def capture(_, inputs, output):
        # The first pass needs a gradient leaf. Preserve the second pass dependence on the first.
        output.requires_grad_(True)
        raw.append(output)
        features.append(inputs[0].detach().cpu().double().numpy())
        return output

    with dec.head[-1].register_forward_hook(capture):
        path, valid = passes(renderer, dec, memory, data, i, starts, masks)
    keep = valid[1]
    assert keep.all(), (
        "Frozen snapshot has invalid intermediate candidates; stratify masks before comparing"
    )
    loss = terms(sdf, data, i, path[-1], cfg)
    g = torch.autograd.grad((loss @ weights) * len(starts), raw, retain_graph=True)
    gp = torch.autograd.grad(loss[0] * weights[0] * len(starts), raw)
    poses = [p.detach().cpu().double().numpy() for p in path]
    gt_x = data["label_pose"][i, 0]
    expected = np.clip((poses[2][:, 0] - gt_x) / cfg.s_p, -1, 1) * weights[0].item() / 3
    np.testing.assert_allclose(gp[1][:, 0].cpu().numpy(), expected, atol=2e-6)
    return poses, features, [t[:, 0].detach().cpu().double().numpy() for t in g], valid


def write_summary(responses, batches):
    report, local_pairs = [], []

    def key(row):
        return row["profile"], row["snapshot"], row["turn"]

    for group in sorted({key(r) for r in responses}):
        profile, snapshot, turn = group
        samples = [r for r in responses if key(r) == group]
        groups = [r for r in batches if key(r) == group]
        totals = np.array([r["common_norm"] for r in groups])
        varying = np.array([r["varying_norm"] for r in groups])
        target = np.array([r["target_final_um"] for r in samples])
        grad = np.array([r["descent_raw_x"] for r in samples])
        selected = np.abs(target) > 1
        report.append(
            {
                "profile": profile,
                "snapshot": snapshot,
                "turn": turn,
                "exposures": len(samples),
                "outside_deadzone": int(selected.sum()),
                "descent_towards_terminal_gt": int(
                    np.sum(selected & (target * grad > 0))
                ),
                "batches": len(groups),
                "common_larger": int(np.sum(totals > varying)),
                "median_varying_over_common": np.median(
                    varying[totals > 0] / totals[totals > 0]
                ),
            }
        )
        # Collapse repeated exposures of an identical start within a physical grasp.
        by_id = {
            (r["episode"], r["candidate"]): r for r in samples if r["candidate"] >= 8
        }
        for (ep, j), a in sorted(by_id.items()):
            if j % 2 or (ep, j + 1) not in by_id:
                continue
            b = by_id[ep, j + 1]

            # Reconstruct T0 target even for the second update.
            def x0(r):
                return r["target_before_um"] + r["cumulative_um"] - r["update_um"]

            x, y = x0(a), x0(b)
            np.testing.assert_allclose(x, -y, atol=0.01)
            u, v = a["cumulative_um"], b["cumulative_um"]
            local_pairs.append(
                {
                    "profile": profile,
                    "snapshot": snapshot,
                    "turn": turn,
                    "episode": ep,
                    "candidate_a": j,
                    "target_a_um": x,
                    "target_b_um": y,
                    "u_a_um": u,
                    "u_b_um": v,
                    "gain": (u - v) / (x - y),
                    "bias_um": (u + v) / 2,
                    "both_correct": int(
                        abs(x) > 1
                        and abs(y) > 1
                        and abs(u) > 1
                        and abs(v) > 1
                        and x * u > 0
                        and y * v > 0
                    ),
                }
            )
    write(OUT / "gradient_summary.csv", report)
    write(OUT / "local_pairs.csv", local_pairs)


def run():
    from pose_while_inserting.first_frame_training import (
        FixtureSDF,
        encode,
        render_masks,
    )
    from scipy.spatial.transform import Rotation

    cfg, enc, dec, renderer, extractor, bg, _ = context(DEVICE)
    enc.eval().requires_grad_(False)
    dec.eval().requires_grad_(False)
    initial = copy.deepcopy(dec.state_dict())
    _, data = raw_pool()
    sched = rows(SCHEDULE_DIR / "schedule.csv")
    assert len(sched) == 480
    per_episode = {}
    for row in sched:
        i, step, ep = (int(row[k]) for k in ("index", "step", "episode"))
        assert data["split"][i] == "train" and data["episode"][i] == ep
        per_episode.setdefault(i, []).append((step, ast.literal_eval(row["E"])))
    assert len(per_episode) == 48
    with torch.no_grad():
        memories = {i: encode(enc, data, i, DEVICE)[0] for i in per_episode}
    sdf = FixtureSDF().to(DEVICE)
    weights = torch.tensor(
        [cfg.translation_weight, cfg.rotation_weight, cfg.sdf_weight], device=DEVICE
    )
    OUT.mkdir(exist_ok=True)
    exposures, responses, batches = [], [], []
    for profile, r in (
        ("legacy", renderer),
        ("rgb_matched", RGBComparison(renderer, extractor, bg)),
    ):
        history = rows(PARENT / f"{profile}_train.csv")
        ck = torch.load(
            PARENT / f"{profile}_best.pt", weights_only=True, map_location="cpu"
        )
        assert len(history) == 480 and ck["step"] == 480 and ck["profile"] == profile
        for snapshot, state in (("initial", initial), ("best", ck["decoder"])):
            dec.load_state_dict(state)
            for i, plan in per_episode.items():
                ep = int(data["episode"][i])
                picks = np.unique([j for _, js in plan for j in js])
                starts = np.concatenate(
                    [data["initial_pose"][i], data["local_pose"][i]]
                )[picks]
                gt = data["label_pose"][i]
                if profile == "legacy":
                    masks = np.concatenate(
                        [data["initial_mask"][i], data["local_mask"][i]]
                    )[picks]
                else:
                    masks, valid = render_masks(r, starts, data, i)
                    assert valid.all()
                poses, h, grad, flags = sensitivity(
                    dec, memories[i], r, data, i, starts, masks, weights, sdf, cfg
                )
                delta = (gt[:3] - starts[:, :3]) * 1e6
                rr = (
                    Rotation.from_quat(np.roll(gt[3:], -1))
                    * Rotation.from_quat(np.roll(starts[:, 3:], -1, axis=1)).inv()
                )
                for step, js in plan:
                    log = history[step - 1]
                    assert (
                        int(log["episode"]),
                        ast.literal_eval(log["picks"]),
                        int(log["used"]),
                    ) == (ep, js, len(js))
                    take = np.searchsorted(picks, js)
                    for n, k in enumerate(take):
                        key = {
                            "step": step,
                            "episode": ep,
                            "slot": n,
                            "candidate": js[n],
                        }
                        if profile == "legacy" and snapshot == "initial":
                            exposures.append(
                                dict(
                                    **key,
                                    kind="coarse" if js[n] < 8 else "local",
                                    x_um=delta[k, 0],
                                    y_um=delta[k, 1],
                                    z_um=delta[k, 2],
                                    rotation_deg=rr[k].magnitude() * 180 / np.pi,
                                )
                            )
                        for t in range(2):
                            responses.append(
                                dict(
                                    **key,
                                    profile=profile,
                                    snapshot=snapshot,
                                    turn=t + 1,
                                    target_before_um=(gt[0] - poses[t][k, 0]) * 1e6,
                                    target_final_um=(gt[0] - poses[2][k, 0]) * 1e6,
                                    update_um=(poses[t + 1][k, 0] - poses[t][k, 0])
                                    * 1e6,
                                    cumulative_um=(poses[t + 1][k, 0] - poses[0][k, 0])
                                    * 1e6,
                                    descent_raw_x=-grad[t][k],
                                    final_valid=int(flags[2, k]),
                                )
                            )
                    for t in range(2):
                        # Shared linear X row: mean(g h) = mean(g) mean(h) + covariance(g,h).
                        features = np.column_stack([h[t][take], np.ones(len(js))])
                        g = grad[t][take]
                        common = g.mean() * features.mean(0)
                        conditional = (
                            (g - g.mean())[:, None] * (features - features.mean(0))
                        ).mean(0)
                        np.testing.assert_allclose(
                            common + conditional,
                            (g[:, None] * features).mean(0),
                            atol=1e-10,
                        )
                        s = np.sign(delta[take, 0])
                        batches.append(
                            {
                                "profile": profile,
                                "snapshot": snapshot,
                                "step": step,
                                "episode": ep,
                                "turn": t + 1,
                                "mixed": int(s.min() < 0 < s.max()),
                                "common_norm": np.linalg.norm(common),
                                "varying_norm": np.linalg.norm(conditional),
                                "shared_output_descent": -g.mean(),
                                "signed_output_descent": -(s * g).mean(),
                            }
                        )
            print(profile, snapshot, flush=True)
    assert len(exposures) == 1870 and len(responses) == 1870 * 8
    assert all(p.grad is None for net in (enc, dec) for p in net.parameters())
    for name, records in (
        ("exposures", exposures),
        ("responses", responses),
        ("batches", batches),
    ):
        write(OUT / f"{name}.csv", records)
    write_summary(responses, batches)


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
