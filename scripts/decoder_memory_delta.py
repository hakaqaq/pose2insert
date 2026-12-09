"""Offline signed spatial memory readout inside both original pose updates."""

import argparse
import ast
import csv
from pathlib import Path

import numpy as np
import torch
from bridge_exploration import write
from decoder_matched_training import LR, OUT as CONTROL, SCHEDULE_DIR, save
from decoder_matched_two_pass import inputs, OUT as REPLAY
from decoder_signed_response import DEVICE, ROOT, SOURCE as GRASPS, shifted
from decoder_supervised import SEED, context, raw_pool
from frozen_pose_source import rot
from pose_stage_diagnostic import errors
from rgb_cad_retrieval import FrameScore
from signed_grasp_model import load_frame

OUT = ROOT / "joint-pose-memory-delta-v1"


def data_frame(d, i):
    low = np.r_[
        d["arm_q"][i],
        d["tcp_in_fixture"][i],
        d["opening_m"][i],
        d["previous_action"][i],
    ]
    return dict(
        **{
            k: d[k][i : i + 1]
            for k in (
                "opening_m",
                "joint_position_m",
                "reference_m",
                "valid",
                "label_pose",
                "tcp_in_fixture",
                "observed",
            )
        },
        available=d["valid"][i : i + 1].any(axis=(2, 3)),
        images=torch.from_numpy(d["rgb"][i : i + 1]),
        low=torch.as_tensor(low[None], device=DEVICE, dtype=torch.float32),
    )


class Frame:
    def __init__(self, ctx, d):
        self.cfg, self.enc, self.dec, self.renderer = ctx[:4]
        self.d = d
        self.m = self.encode(d["images"])

    @torch.no_grad()
    def encode(self, rgb):
        x = self.enc.frame_tokens(
            torch.as_tensor(rgb, device=DEVICE), self.d["low"].expand(len(rgb), -1)
        )
        return self.enc.history_memory(
            x[:, None], torch.zeros(1, dtype=torch.long, device=DEVICE)
        )[0]

    def delta(self, poses, memory):
        imgs = np.stack(
            [
                self.renderer.render(
                    p,
                    self.d["joint_position_m"][0],
                    self.d["reference_m"][0],
                    self.d["valid"][0],
                )["rgb"]
                for p in poses
            ]
        )
        # Exclude the final robot token. Both sides use the same measured robot state.
        return (memory[:, :-1] - self.encode(imgs)[:, :-1]).flatten(1)

    def refine(self, start, mask, head, memory=None):
        from pose_while_inserting.first_frame_training import comparison, render_masks

        memory = self.m if memory is None else memory
        pose = torch.as_tensor(start, device=DEVICE, dtype=torch.float32)
        flags = np.ones(len(start), bool)
        path = [pose]
        valid = [flags.copy()]
        for _ in range(2):
            ps = pose.detach().cpu().double().numpy()
            ch = comparison(self.d, 0, mask, flags)["channels"]
            delta = pose.new_zeros((len(start), 6))
            if head is not None and flags.any():
                delta[torch.as_tensor(flags, device=DEVICE)] = head(
                    self.delta(ps[flags], memory)
                )
            # Add in raw normalized coordinates, before the production SO(3) update.
            with self.dec.head.register_forward_hook(
                lambda mod, args, out: out + delta
            ):
                pose = self.dec(
                    memory.expand(len(start), -1, -1),
                    torch.as_tensor(ch, device=DEVICE),
                    pose,
                    pose.new_full((len(start),), float(self.d["opening_m"][0])),
                )
            mask, ok = render_masks(
                self.renderer, pose.detach().cpu().double().numpy(), self.d, 0
            )
            flags = flags & ok
            path.append(pose)
            valid.append(flags)
        return path, valid


def new_head(frame):
    layer = torch.nn.Linear(frame.m[:, :-1].numel(), 6, bias=False, device=DEVICE)
    torch.nn.init.zeros_(layer.weight)
    return layer


def train(ctx):
    from pose_while_inserting.first_frame_training import FixtureSDF, terms
    from pose_while_inserting.grasp_00015 import GRIP_Z
    from pose_while_inserting.inhand_library import pose_errors

    c, enc, dec = ctx[:3]
    _, d = raw_pool()
    frames = [Frame(ctx, data_frame(d, i)) for i in range(len(d["episode"]))]
    tr, va = [np.flatnonzero(d["split"] == s) for s in ("train", "validation")]
    plan = [
        (int(v["index"]), ast.literal_eval(v["E"]))
        for v in csv.DictReader((SCHEDULE_DIR / "schedule.csv").open())
    ]
    assert (
        len(plan) == 480
        and len(tr) == 48
        and len(va) == 8
        and set(i for i, _ in plan) == set(tr)
    )
    ps = np.concatenate((d["initial_pose"][tr], d["local_pose"]), axis=1)
    masks = np.concatenate((d["initial_mask"][tr], d["local_mask"]), axis=1)
    head = new_head(frames[0])
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(
        [*dec.parameters(), *head.parameters()], lr=LR, weight_decay=c.weight_decay
    )
    sdf = FixtureSDF().to(DEVICE)
    wp = torch.tensor(
        [c.translation_weight, c.rotation_weight, c.sdf_weight], device=DEVICE
    )
    best = np.inf
    log = []
    curve = []
    for step, (i, picks) in enumerate(plan, 1):
        dec.train()
        opt.zero_grad(set_to_none=True)
        path, v = frames[i].refine(ps[i, picks], masks[i, picks], head)
        loss = terms(sdf, d, i, path[-1][v[1]], c) @ wp
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            [*dec.parameters(), *head.parameters()],
            c.clip_grad,
            error_if_nonfinite=True,
        )
        opt.step()
        log.append(
            dict(
                step=step,
                episode=int(d["episode"][i]),
                loss=loss.item(),
                grad=norm.item(),
                used=v[1].sum(),
            )
        )
        if step % 48:
            continue
        dec.eval()
        with torch.no_grad():
            vals = []
            for j in va:
                ids = d["library_index"][j] >= 0
                path, _ = frames[j].refine(
                    d["initial_pose"][j, ids], d["initial_mask"][j, ids], head
                )
                dt, dr = pose_errors(
                    path[-1].cpu().double().numpy(), d["label_pose"][j].astype(float)
                )
                vals.append(1000 * np.hypot(dt, GRIP_Z * dr).mean())
        value = float(np.mean(vals))
        curve.append(dict(step=step, D_mm=value))
        write(OUT / "training.csv", log)
        write(OUT / "validation.csv", curve)
        if value < best or step == len(plan):
            ck = dict(
                profile="memory-delta",
                step=step,
                decoder=dec.state_dict(),
                delta_head=head.state_dict(),
                optimizer=opt.state_dict(),
                torch_rng=torch.get_rng_state(),
                seed=SEED,
                D_mm=value,
            )
            if value < best:
                save(OUT / "best.pt", ck)
                best = value
            if step == len(plan):
                save(OUT / "last.pt", ck)
        print("step", step, value, flush=True)
    assert all(p.grad is None for p in enc.parameters())


@torch.no_grad()
def evaluate(ctx):
    from pose_while_inserting.first_frame_training import render_masks

    cfg, enc, dec, r, ext, bg, lib = ctx
    ends = []
    local = []
    signed = []
    src = list(inputs(ext, bg))
    with np.load(ROOT / "grasp-prior-hybrid-ablation-v1/cad_points.npz") as fd:
        points = fd["xyz_mm"]
    for mode, file in (
        ("control", CONTROL / "legacy_best.pt"),
        ("memory_delta", OUT / "best.pt"),
    ):
        ck = torch.load(file, weights_only=True, map_location=DEVICE)
        dec.load_state_dict(ck["decoder"])
        dec.eval()
        head = None
        for i, (ds, ep, d) in enumerate(src):
            f = Frame(ctx, d)
            gt = d["label_pose"][0]
            tcp = d["tcp_in_fixture"][0]
            if mode == "memory_delta" and head is None:
                head = new_head(f)
                head.load_state_dict(ck["delta_head"])
            group = [item for item in src if item[0] == ds]
            k = [item[1] for item in group].index(ep)
            donor = group[(k + 1) % len(group)][2]
            swap = f.encode(donor["images"])
            sc = FrameScore(r, ext, bg, d)
            with np.load(REPLAY / f"{ds}_{ep}_legacy.npz") as archive:
                ids = archive["library_ids"]
            starts = lib[ids]
            if "initial_mask" in d:
                masks = d["initial_mask"]
            else:
                masks, ok = r.contact_batch(
                    starts,
                    sc.joints,
                    torch.as_tensor(sc.ref, device=DEVICE),
                    torch.as_tensor(sc.valid, device=DEVICE),
                )
                assert ok.all()
                masks = masks.cpu().numpy()
            probes = np.stack([shifted(gt, u / 1000) for u in (-150, 0, 150)])
            pm, ok = render_masks(r, probes, d, 0)
            assert ok.all()
            for condition, mem in (("native", f.m), ("donor", swap)):
                path, v = f.refine(
                    np.vstack((starts, probes)), np.concatenate((masks, pm)), head, mem
                )
                pred = path[-1].cpu().double().numpy()
                costs = [
                    sc.score(p)["mask_cost"] if legal else np.inf
                    for p, legal in zip(pred[:8], v[-1][:8])
                ]
                j = int(np.argmin(costs))
                assert np.isfinite(costs[j])
                p = pred[j]
                e = errors(p, gt, tcp)
                add = np.linalg.norm(
                    rot(p).apply(points)
                    - rot(gt).apply(points)
                    + 1000 * (p[:3] - gt[:3]),
                    axis=1,
                ).mean()
                ends.append(
                    dict(
                        mode=mode,
                        condition=condition,
                        split=ds,
                        episode=ep,
                        step=ck["step"],
                        candidate=int(ids[j]),
                        add_mm=add,
                        mm=e["mm"],
                        deg=e["deg"],
                        strict=int(e["within"]),
                        any_strict=int(
                            any(
                                ok and errors(h, gt, tcp)["within"]
                                for ok, h in zip(v[-1][:8], pred[:8])
                            )
                        ),
                    )
                )
                for turn in (1, 2):
                    for n, u in enumerate((-150, 0, 150)):
                        local.append(
                            dict(
                                mode=mode,
                                condition=condition,
                                split=ds,
                                episode=ep,
                                offset=u,
                                turn=turn,
                                legal=int(v[turn][8 + n]),
                                update_um=1e6
                                * (float(path[turn][8 + n, 0]) - probes[n, 0]),
                            )
                        )
        # Same physical center candidate, same low and same geometry; replace only observed RGB in M for the intervention.
        for g, cmd, frame, center, donor in fixed_pairs(ctx):
            p = center["label_pose"]
            masks, legal = render_masks(r, p, frame.d, 0)
            assert legal.all()
            for condition, mem in (("native", frame.m), ("donor", donor)):
                path, v = frame.refine(p, masks, head, mem)
                signed.append(
                    dict(
                        mode=mode,
                        condition=condition,
                        group=g,
                        cmd=cmd,
                        target_um=1e6
                        * (float(frame.d["label_pose"][0, 0]) - float(p[0, 0])),
                        update_um=1e6 * (float(path[-1][0, 0]) - float(p[0, 0])),
                        legal=int(v[-1][0]),
                    )
                )
    for name, rows in (("endpoints", ends), ("local_x", local), ("signed", signed)):
        write(OUT / f"{name}.csv", rows)


def fixed_pairs(ctx):
    idx = {}
    for path in GRASPS.glob("grasp_??.npz"):
        with np.load(path) as f:
            idx[int(f["group"]), str(f["axis"]), round(float(f["cmd"]), 3)] = path
    for g in sorted({k[0] for k in idx}):
        center, _ = load_frame(idx[g, "center", 0], DEVICE)
        pair = {s: load_frame(idx[g, "x", s], DEVICE)[0] for s in (-0.15, 0.15)}
        for s, d in pair.items():
            # Use the real RGB/mask/GT with center low and measured center jaw geometry.
            trial = dict(
                center,
                images=d["images"],
                observed=d["observed"],
                label_pose=d["label_pose"],
            )
            f = Frame(ctx, trial)
            yield g, s, f, center, f.encode(pair[-s]["images"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "eval", "probe"))
    args = parser.parse_args()
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        device=DEVICE,
        kit_args="--/persistent/isaac/asset_root/cloud="
        + str(Path.home() / ".cache/pose_while_inserting/official"),
    ).app
    ctx = context(DEVICE)
    if args.stage == "train":
        OUT.mkdir(exist_ok=False)
        train(ctx)
    elif args.stage == "eval":
        evaluate(ctx)
    else:
        from memory_delta_probe import run

        run(ctx)
    app.close()
