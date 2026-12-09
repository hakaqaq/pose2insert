"""Frozen-Decoder, paired Encoder update trial on archived first grasps."""

import ast
import copy
import csv
from pathlib import Path

import numpy as np
import torch
from bridge_exploration import write
from decoder_matched_training import LR, SCHEDULE_DIR
from decoder_memory_delta import data_frame, fixed_pairs
from decoder_signed_response import DEVICE, ROOT
from decoder_supervised import SEED, SOURCE, context, passes, raw_pool
from frozen_pose_source import rot
from pose_stage_diagnostic import errors
from rgb_cad_retrieval import FrameScore

OUT = ROOT / "encoder-fixed-decoder-pair-v1"
CHECKS = (0, 120, 240, 360, 480)


@torch.no_grad()
def assess(ctx, d, va, step, name, points, probe, poses, pairs):
    from pose_while_inserting.first_frame_training import encode, render_masks
    from pose_while_inserting.grasp_00015 import GRIP_Z

    c, enc, dec, r, ext, bg, _ = ctx
    for i in va:
        e = data_frame(d, i)
        sc = FrameScore(r, ext, bg, e)
        ids = d["library_index"][i] >= 0
        assert ids.sum() == 8
        starts = d["initial_pose"][i, ids]
        mem = encode(enc, d, i, DEVICE)[0]
        path, flags = passes(r, dec, mem, d, i, starts, d["initial_mask"][i, ids])
        pp = path[-1].cpu().double().numpy()
        costs = np.array(
            [sc.score(p)["mask_cost"] if ok else np.inf for p, ok in zip(pp, flags[-1])]
        )
        best = int(np.argmin(costs)) if np.isfinite(costs).any() else -1
        g = d["label_pose"][i]
        for j, p in enumerate(pp):
            err = errors(p, g, d["tcp_in_fixture"][i])
            add = np.linalg.norm(
                rot(p).apply(points) - rot(g).apply(points) + 1000 * (p[:3] - g[:3]),
                axis=1,
            ).mean()
            poses.append(
                dict(
                    branch=name,
                    step=step,
                    episode=int(d["episode"][i]),
                    id=int(d["library_index"][i, ids][j]),
                    legal=int(flags[-1, j]),
                    selected=int(j == best),
                    mask_cost=costs[j],
                    mm=err["mm"],
                    deg=err["deg"],
                    D_mm=np.hypot(err["mm"], 1000 * GRIP_Z * np.deg2rad(err["deg"])),
                    add_mm=add,
                    strict=int(flags[-1, j] and err["within"]),
                )
            )
    for group, cmd, f, center, donor in fixed_pairs(ctx):
        p = center["label_pose"]
        masks, legal = render_masks(r, p, f.d, 0)
        assert legal.all()
        for cond, memory in (("native", f.m), ("swapped", donor)):
            path, v = passes(r, dec, memory, f.d, 0, p, masks)
            pred = f.delta(p, memory).cpu().double().numpy() @ probe
            pairs.append(
                dict(
                    branch=name,
                    step=step,
                    group=group,
                    cmd=cmd,
                    condition=cond,
                    target_um=(float(f.d["label_pose"][0, 0]) - float(p[0, 0])) * 1e6,
                    turn1_um=(float(path[1][0, 0]) - float(p[0, 0])) * 1e6,
                    turn2_um=(float(path[2][0, 0]) - float(p[0, 0])) * 1e6,
                    legal=int(v[-1, 0]),
                    fixed_readout_um=pred.item(),
                )
            )


def run():
    from pose_while_inserting.first_frame_training import FixtureSDF, encode, terms

    torch.backends.mha.set_fastpath_enabled(False)
    ctx = context(DEVICE)
    c, enc, dec, r, *_ = ctx
    frozen = copy.deepcopy(enc).eval().requires_grad_(False)
    dec.eval().requires_grad_(False)
    initial_dec = copy.deepcopy(dec.state_dict())
    control = (c, frozen, dec, *ctx[3:])
    enc.eval().requires_grad_(
        True
    )  # no dropout, running stats or training-mode confound
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(enc.parameters(), lr=LR, weight_decay=c.weight_decay)
    _, d = raw_pool()
    tr, va = [np.flatnonzero(d["split"] == s) for s in ("train", "validation")]
    with (SCHEDULE_DIR / "schedule.csv").open() as fp:
        plan = [
            (int(row["index"]), ast.literal_eval(row["E"]))
            for row in csv.DictReader(fp)
        ]
    assert (
        len(plan) == 480
        and set(i for i, _ in plan) == set(tr)
        and (len(tr), len(va)) == (48, 8)
    )
    with np.load(ROOT / "joint-pose-memory-delta-v1/x_probe.npz") as f:
        probe = f["coef_um"]
    with np.load(ROOT / "grasp-prior-hybrid-ablation-v1/cad_points.npz") as f:
        points = f["xyz_mm"]
    starts = np.concatenate((d["initial_pose"][tr], d["local_pose"]), axis=1)
    masks = np.concatenate((d["initial_mask"][tr], d["local_mask"]), axis=1)
    sdf = FixtureSDF().to(DEVICE)
    weights = torch.tensor(
        [c.translation_weight, c.rotation_weight, c.sdf_weight], device=DEVICE
    )
    OUT.mkdir(exist_ok=False)
    poses, pairs, history = [], [], []

    def check(step):
        for branch, models in (("frozen", control), ("update", ctx)):
            assess(models, d, va, step, branch, points, probe, poses, pairs)
        for file, rows in (
            ("candidates", poses),
            ("pairs", pairs),
            ("training", history),
        ):
            if rows:
                write(OUT / f"{file}.csv", rows)
        assert all(torch.equal(v, initial_dec[k]) for k, v in dec.state_dict().items())
        if step:
            ck = dict(
                encoder=enc.state_dict(),
                optimizer=opt.state_dict(),
                source=str(SOURCE),
                step=step,
                lr=LR,
                seed=SEED,
                rng=torch.get_rng_state(),
                decoder_frozen=True,
            )
            tmp = OUT / "save.tmp"
            torch.save(ck, tmp)
            assert (
                torch.load(tmp, map_location="cpu", weights_only=True)["step"] == step
            )
            tmp.replace(OUT / f"step_{step:04d}.pt")
        print("check", step, flush=True)

    check(0)
    for step, (i, idx) in enumerate(plan, 1):
        for branch, model in (("frozen", frozen), ("update", enc)):
            with torch.set_grad_enabled(branch == "update"):
                m, _ = encode(model, d, i, DEVICE)
                path, flags = passes(r, dec, m, d, i, starts[i, idx], masks[i, idx])
                keep = flags[1]
                assert keep.any()
                loss = terms(sdf, d, i, path[-1][keep], c) @ weights
                grad = 0.0
                if branch == "update":
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    grad = float(
                        torch.nn.utils.clip_grad_norm_(
                            enc.parameters(), c.clip_grad, error_if_nonfinite=True
                        )
                    )
                    assert grad > 0 and all(p.grad is None for p in dec.parameters())
                    opt.step()
                history.append(
                    dict(
                        step=step,
                        episode=int(d["episode"][i]),
                        picks=str(idx),
                        branch=branch,
                        loss=loss.item(),
                        grad=grad,
                        used=int(keep.sum()),
                    )
                )
        if step == 1:
            print("initial_loss", history[0]["loss"], history[1]["loss"], flush=True)
            np.testing.assert_allclose(
                history[0]["loss"], history[1]["loss"], rtol=1e-5, atol=1e-6
            )
        if step in CHECKS:
            check(step)
    assert all(
        torch.equal(v, read)
        for v, read in zip(
            frozen.state_dict().values(),
            torch.load(SOURCE, map_location=DEVICE, weights_only=True)[
                "encoder"
            ].values(),
        )
    )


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
