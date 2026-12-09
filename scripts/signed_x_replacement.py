"""Factorial first-frame X readout and per-update supervision ablation."""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from bridge_exploration import write
from decoder_memory_delta import data_frame, fixed_pairs
from decoder_matched_two_pass import inputs, OUT as REPLAY
from decoder_signed_response import DEVICE, ROOT, shifted
from decoder_supervised import context, raw_pool, SOURCE, SEED
from frozen_pose_source import rot
from pose_stage_diagnostic import errors
from rgb_cad_retrieval import FrameScore

OUT = ROOT / "joint-signed-x-replacement-v1"
ARMS = ("query_pose", "query_signed", "delta_pose", "delta_signed")
EPOCHS = 8


def encode(enc, rgb, low):
    dev = low.device
    rgb = torch.as_tensor(rgb, device=dev)
    tokens = enc.frame_tokens(rgb, low.expand(len(rgb), -1))
    return enc.history_memory(
        tokens[:, None], torch.zeros(1, dtype=torch.long, device=dev)
    )[0]


def spatial_delta(observed, candidate):
    return (observed[:, :-1] - candidate[:, :-1]).flatten(1)


class XUpdate:
    def __init__(self, ctx, arm, frame):
        self.enc, self.dec, self.renderer = ctx[1:4]
        self.arm = arm
        self.dec.eval().requires_grad_(False)
        with torch.no_grad():
            n = encode(self.enc, frame["images"], frame["low"])[:, :-1].numel()
        query = arm.startswith("query")
        self.head = nn.Linear(
            self.dec.head[-1].in_features if query else n, 1, bias=query, device=DEVICE
        )
        nn.init.zeros_(self.head.weight)
        if query:
            nn.init.zeros_(self.head.bias)

    def predict(self, d, starts, masks, valid, *, memory=None):
        from pose_while_inserting.first_frame_training import comparison, render_masks

        obs = encode(self.enc, d["images"], d["low"]) if memory is None else memory
        pose = torch.as_tensor(starts, device=DEVICE, dtype=torch.float32)
        flags = np.asarray(valid, bool).copy()
        stages = [pose]
        legal = [flags.copy()]
        raws = []
        for turn in range(2):
            ch = comparison(d, 0, masks, flags)["channels"]
            term = None
            if self.arm.startswith("delta") and flags.any():
                ps = pose.detach().cpu().double().numpy()
                rgb = np.stack(
                    [
                        self.renderer.render(
                            p,
                            d["joint_position_m"][0],
                            d["reference_m"][0],
                            d["valid"][0],
                        )["rgb"]
                        for p in ps[flags]
                    ]
                )
                cm = encode(self.enc, rgb, d["low"])
                term = pose.new_zeros((len(pose), 1))
                term[torch.as_tensor(flags, device=DEVICE)] = self.head(
                    spatial_delta(obs, cm)
                )

            def replace(_mod, inps, out):
                x = (
                    self.head(inps[0])
                    if self.arm.startswith("query")
                    else (term if term is not None else torch.zeros_like(out[:, :1]))
                )
                raws.append(x[:, 0])
                return torch.cat((x, out[:, 1:]), dim=1)

            with self.dec.head[-1].register_forward_hook(replace):
                pose = self.dec(
                    obs.expand(len(pose), -1, -1),
                    torch.as_tensor(ch, device=DEVICE),
                    pose,
                    pose.new_full((len(pose),), float(d["opening_m"][0])),
                )
            masks, ok = render_masks(
                self.renderer, pose.detach().cpu().double().numpy(), d, 0
            )
            flags = flags & ok
            stages.append(pose)
            legal.append(flags.copy())
        return stages, legal, raws


def make_pairs(d, tr):
    # Greedy disjoint train-only pairing, target 0.30 mm X separation with similar Z and orientation.
    g = d["label_pose"].astype(float)
    remaining = set(map(int, tr))
    pairs = []
    while remaining:
        options = []
        for i in sorted(remaining):
            for j in sorted(k for k in remaining if k > i):
                dp = 1000 * (g[i, :3] - g[j, :3])
                angle = (rot(g[i]) * rot(g[j]).inv()).magnitude()
                cost = (
                    ((abs(dp[0]) - 0.30) / 0.15) ** 2
                    + (dp[1] / 0.15) ** 2
                    + (dp[2] / 0.20) ** 2
                    + (angle / np.deg2rad(0.25)) ** 2
                )
                options.append((cost, i, j))
        _, i, j = min(options)
        remaining.difference_update((i, j))
        q = rot(g[i]) * ((rot(g[i]).inv() * rot(g[j])) ** 0.5)
        mid = np.r_[(g[i, :3] + g[j, :3]) / 2, np.roll(q.as_quat(), 1)]
        pairs.append((i, j, mid))
    return pairs


def setup_train(ctx, d):
    from pose_while_inserting.first_frame_training import render_masks

    tr = np.flatnonzero(d["split"] == "train")
    assert len(tr) == 48
    records = []
    for i, j, mid in make_pairs(d, tr):
        pair = []
        for k in (i, j):
            f = data_frame(d, k)
            gt = f["label_pose"][0]
            ids = np.flatnonzero(d["library_index"][k] >= 0)
            starts = np.vstack(
                (
                    mid,
                    gt,
                    *[shifted(gt, u / 1000) for u in (-300, -50, 50, 300)],
                    d["initial_pose"][k, ids],
                )
            )
            masks, ok = render_masks(ctx[3], starts, f, 0)
            pair.append((k, f, starts, masks, ok))
        records.append(pair)
    return records


@torch.no_grad()
def evaluate(model, ctx, d, stage, folder, final, *, record_x=False):
    from pose_while_inserting.first_frame_training import render_masks

    r, ext, bg = ctx[3:6]
    val = np.flatnonzero(d["split"] == "validation")
    frames = [
        (
            "validation",
            int(d["episode"][i]),
            data_frame(d, i),
            d["initial_pose"][i],
            d["initial_mask"][i],
            d["library_index"][i],
        )
        for i in val
    ]
    if final:
        for split, ep, f in inputs(ext, bg):
            with np.load(REPLAY / f"{split}_{ep}_legacy.npz") as a:
                ids = a["library_ids"]
            ps = ctx[6][ids]
            if "initial_mask" in f:
                ms = f["initial_mask"]
            else:
                ms, ok = r.contact_batch(
                    ps,
                    f["joint_position_m"][0],
                    torch.as_tensor(f["reference_m"][0], device=DEVICE),
                    torch.as_tensor(f["valid"][0], device=DEVICE),
                )
                assert ok.all()
                ms = ms.cpu().numpy()
            frames.append((split, ep, f, ps, ms, ids))
    rows = []
    probes = []
    pairs = []
    for split, ep, f, ps, ms, ids in frames:
        assert len(ids) == 8 and (ids >= 0).all()
        sc = FrameScore(r, ext, bg, f)
        gt = f["label_pose"][0]
        tcp = f["tcp_in_fixture"][0]
        near = np.stack([shifted(gt, u / 1000) for u in (-150, 0, 150)])
        nm, no = render_masks(r, near, f, 0)
        if model is None:
            from decoder_supervised import passes

            mem = encode(ctx[1], f["images"], f["low"])
            path, valid = passes(
                r, ctx[2], mem, f, 0, np.vstack((ps, near)), np.concatenate((ms, nm))
            )
        else:
            path, valid, _ = model.predict(
                f,
                np.vstack((ps, near)),
                np.concatenate((ms, nm)),
                np.r_[np.ones(8, bool), no],
            )
        poses = path[-1].cpu().double().numpy()
        costs = [
            sc.score(p)["mask_cost"] if ok else np.inf
            for p, ok in zip(poses[:8], valid[-1][:8])
        ]
        winner = int(np.argmin(costs)) if np.isfinite(costs).any() else -1
        for i, (p, ok) in enumerate(zip(poses, valid[-1])):
            e = errors(p, gt, tcp)
            row = dict(
                split=split,
                episode=ep,
                legal=int(ok),
                mm=e["mm"],
                deg=e["deg"],
                D_mm=np.hypot(e["mm"], 39.5 * np.deg2rad(e["deg"])),
                strict=int(ok and e["within"]),
            )
            if record_x:
                row.update(
                    target_um=1e6 * (gt[0] - path[0][i, 0].item()),
                    first_um=1e6 * (path[1][i, 0].item() - path[0][i, 0].item()),
                    total_um=1e6 * (p[0] - path[0][i, 0].item()),
                )
            if i < 8:
                rows.append(
                    dict(
                        **row,
                        candidate=int(ids[i]),
                        winner=int(i == winner),
                        cost=costs[i],
                    )
                )
            else:
                probes.append(
                    dict(
                        **row,
                        offset=(-150, 0, 150)[i - 8],
                        x1_um=1e6 * (float(path[1][i, 0]) - near[i - 8, 0]),
                        x2_um=1e6 * (p[0] - near[i - 8, 0]),
                    )
                )
    for group, cmd, fr, center, swapped in fixed_pairs(ctx):
        p = center["label_pose"]
        ms, ok = render_masks(r, p, fr.d, 0)
        assert ok.all()
        for cond, mem in (("native", fr.m), ("swapped", swapped)):
            if model is None:
                from decoder_supervised import passes

                path, flags = passes(r, ctx[2], mem, fr.d, 0, p, ms)
            else:
                path, flags, _ = model.predict(fr.d, p, ms, ok, memory=mem)
            pairs.append(
                dict(
                    group=group,
                    cmd=cmd,
                    condition=cond,
                    legal=int(flags[-1][0]),
                    **(
                        {"first_um": 1e6 * (path[1][0, 0].item() - float(p[0, 0]))}
                        if record_x
                        else {}
                    ),
                    target_um=1e6 * (float(fr.d["label_pose"][0, 0]) - float(p[0, 0])),
                    u_um=1e6 * (float(path[-1][0, 0]) - float(p[0, 0])),
                )
            )
    for name, data in (("top8", rows), ("local_x", probes), ("pairs", pairs)):
        write(folder / f"{name}_{stage}.csv", data)


def crossed_quartet(ctx, f, ps, masks, epoch):
    from pose_while_inserting.first_frame_training import render_masks

    # Each local X offset occurs once in each condition over the eight epochs.
    planned = (epoch + epoch // 4) % 2 == 1
    if not planned:
        return ps, masks, "original"
    assert len(ps) == 4
    swapped = ps.copy()
    swapped[:, 1:] = ps[[1, 3, 0, 2], 1:]
    new_masks, ok = render_masks(ctx[3], swapped, f, 0)
    if not ok.all():
        return ps, masks, "fallback_illegal"
    return swapped, new_masks, "crossed"


def run(arm, replay, cross_x=False, *, trace_folder=None, observe_step=None):
    from pose_while_inserting.first_frame_training import FixtureSDF, terms

    ctx = context(DEVICE)
    c, enc, dec = ctx[:3]
    _, d = raw_pool()
    folder = OUT.parent / "signed-x-paired-nuisance-v1" if cross_x else OUT / arm
    if trace_folder is not None:
        folder = trace_folder
    if replay:
        ck = torch.load(
            folder / f"step_{replay:04d}.pt", map_location=DEVICE, weights_only=True
        )
        if (
            ck["arm"] != arm
            or ck["step"] != replay
            or ck["source"] != str(SOURCE)
            or ck.get("cross_x", False) != cross_x
        ):
            raise ValueError("Incompatible X readout checkpoint")
        enc.load_state_dict(ck["encoder"])
        model = XUpdate(ctx, arm, data_frame(d, 0))
        model.head.load_state_dict(ck["x_head"])
        dest = folder / f"replay_{replay:04d}"
        dest.mkdir(exist_ok=False)
        evaluate(model, ctx, d, replay, dest, replay == 192, record_x=cross_x)
        if cross_x and replay == 192:
            from signed_x_gain import read_exposures, training_predictions, seen_zero_x

            exposure = read_exposures(OUT / arm)
            write(
                dest / "original_train_candidates.csv",
                training_predictions(ctx, d, model, exposure),
            )
            seen_zero_x(ctx, d, folder, dest)
        return
    folder.mkdir(parents=True, exist_ok=False)
    if arm == "original":
        evaluate(None, ctx, d, 0, folder, True)
        return
    enc.eval().requires_grad_(True)
    model = XUpdate(ctx, arm, data_frame(d, 0))
    source_dec = {k: v.clone() for k, v in dec.state_dict().items()}
    records = setup_train(ctx, d)
    rng = np.random.default_rng(SEED)
    opt = torch.optim.AdamW(
        [*enc.parameters(), *model.head.parameters()],
        lr=2e-5,
        weight_decay=c.weight_decay,
    )
    sdf = FixtureSDF().to(DEVICE)
    weights = torch.tensor(
        [c.translation_weight, c.rotation_weight, c.sdf_weight], device=DEVICE
    )
    train = []
    pair_log = []
    step = 0
    for epoch in range(EPOCHS):
        for pair_idx in rng.permutation(len(records)):
            step += 1
            opt.zero_grad(set_to_none=True)
            losses = []
            auxes = []
            starts_used = []
            for i, f, starts, masks, ok in records[pair_idx]:
                which = np.array([0, 1, 2 + epoch % 4, 6 + epoch % (len(starts) - 6)])
                which = which[ok[which]]
                assert len(which)
                ps = starts[which]
                batch_masks = masks[which]
                if cross_x:
                    ps, batch_masks, condition = crossed_quartet(
                        ctx, f, ps, batch_masks, epoch
                    )
                path, legal, raw = model.predict(
                    f, ps, batch_masks, np.ones(len(ps), bool)
                )
                if cross_x:
                    pair_log.append(
                        dict(
                            step=step,
                            epoch=epoch + 1,
                            episode=int(d["episode"][i]),
                            indices=str(which.tolist()),
                            condition=condition,
                            legal_t1=int(legal[1].sum()),
                            legal_t2=int(legal[2].sum()),
                        )
                    )
                assert legal[1].any()
                base = terms(sdf, d, i, path[-1][legal[1]], c) @ weights
                per = []
                for t in (0, 1):
                    flag = legal[t]
                    # Correct normalized signed translation residual; ignore CAD derivatives.
                    target = (
                        float(f["label_pose"][0, 0]) - path[t][:, 0].detach()
                    ) / c.s_p
                    per.append(
                        torch.nn.functional.smooth_l1_loss(
                            raw[t][flag] / 0.15, target[flag] / 0.15
                        )
                    )
                aux = torch.stack(per).mean()
                losses.append(base)
                auxes.append(aux)
                starts_used.append((int(d["episode"][i]), which.tolist()))
            pose_loss = torch.stack(losses).mean()
            signed_loss = torch.stack(auxes).mean()
            loss = pose_loss + signed_loss if arm.endswith("signed") else pose_loss
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                [*enc.parameters(), *model.head.parameters()],
                c.clip_grad,
                error_if_nonfinite=True,
            )
            opt.step()
            if observe_step is not None:
                observe_step(step, model, opt, grad)
            train.append(
                dict(
                    step=step,
                    exposures=str(starts_used),
                    pose=pose_loss.item(),
                    signed=signed_loss.item(),
                    grad=grad.item(),
                )
            )
        write(folder / "training.csv", train)
        print(arm, step, flush=True)
        if epoch in (3, 7):
            evaluate(model, ctx, d, step, folder, epoch == 7, record_x=cross_x)
            if cross_x:
                write(folder / "pairing.csv", pair_log)
                if epoch == 7:
                    from signed_x_gain import coarse_counterfactual

                    coarse_counterfactual(ctx, d, model, folder)
            ck = dict(
                source=str(SOURCE),
                arm=arm,
                encoder=enc.state_dict(),
                x_head=model.head.state_dict(),
                step=step,
                optimizer=opt.state_dict(),
                torch_rng=torch.get_rng_state(),
                seed=SEED,
            )
            if cross_x:
                ck["cross_x"] = True
            tmp = folder / "checkpoint.tmp"
            torch.save(ck, tmp)
            assert (
                torch.load(tmp, weights_only=True, map_location="cpu")["step"] == step
            )
            tmp.replace(folder / f"step_{step:04d}.pt")
    assert step == 192 and all(
        torch.equal(v, source_dec[k]) for k, v in dec.state_dict().items()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("original", *ARMS))
    p.add_argument("--replay", type=int, choices=(96, 192))
    p.add_argument("--cross-x-nuisance", action="store_true")
    args = p.parse_args()
    if args.cross_x_nuisance and args.arm != "delta_signed":
        p.error("Crossed training requires the signed spatial memory X head")
    if args.replay and args.arm == "original":
        p.error("Original baseline has no trained X checkpoint")
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        device=DEVICE,
        kit_args="--/persistent/isaac/asset_root/cloud="
        + str(Path.home() / ".cache/pose_while_inserting/official"),
    ).app
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(SEED)
    run(args.arm, args.replay, args.cross_x_nuisance)
    app.close()
