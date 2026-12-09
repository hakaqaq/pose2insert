"""Paired decoder-only supervision using the same mask profile in training and inference."""

import ast
import copy
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from bridge_exploration import write
from decoder_matched_two_pass import run as evaluate
from decoder_signed_response import DEVICE, ROOT
from decoder_supervised import OUT as SCHEDULE_DIR
from decoder_supervised import SEED, SOURCE, context, passes, raw_pool

OUT = ROOT / "decoder-matched-supervision-v1"
LR = 2e-5


class RGBComparison:
    """Keep original legality and raster, but provide the optical candidate support."""

    def __init__(self, renderer, extract, bg):
        self.renderer, self.extract, self.bg = renderer, extract, bg

    def render_contact(self, pose, joints, ref, valid):
        args = (pose, joints, ref, valid)
        result = self.renderer.render_contact(*args)
        if result["candidate_valid"]:
            rgb = self.renderer.render(*args)["rgb"]
            result["contact"] = self.extract.extract(rgb, self.bg, valid, valid.any(axis=(1, 2)))
        return result


def save(dest, ck):
    temp = dest.with_suffix(".tmp")
    torch.save(ck, temp)
    replay = torch.load(temp, weights_only=True, map_location="cpu")
    assert replay["step"] == ck["step"] and replay["optimizer"]["state"]
    temp.replace(dest)


def run():
    from pose_while_inserting.first_frame_training import FixtureSDF, encode, terms
    from pose_while_inserting.grasp_00015 import GRIP_Z
    from pose_while_inserting.inhand_library import pose_errors

    c, enc, dec, renderer, extract, bg, _ = context(DEVICE)
    enc.eval().requires_grad_(False)
    source = copy.deepcopy(dec.state_dict())
    _, d = raw_pool()
    tr = np.flatnonzero(d["split"] == "train")
    va = np.flatnonzero(d["split"] == "validation")
    assert (len(tr), len(va)) == (48, 8)
    with (SCHEDULE_DIR / "schedule.csv").open() as f:
        plan = [(int(r["index"]), ast.literal_eval(r["E"])) for r in csv.DictReader(f)]
    assert len(plan) == 480 and set(i for i, _ in plan) == set(tr)
    wp = torch.tensor([c.translation_weight, c.rotation_weight, c.sdf_weight], device=DEVICE)
    sdf = FixtureSDF().to(DEVICE)
    with torch.no_grad():
        memories = {i: encode(enc, d, i, DEVICE)[0] for i in [*tr, *va]}
    starts = np.concatenate((d["initial_pose"][tr], d["local_pose"]), axis=1)
    geom = np.concatenate((d["initial_mask"][tr], d["local_mask"]), axis=1)
    assert np.array_equal(tr, np.arange(len(tr)))
    profiles = {"legacy": renderer, "rgb_matched": RGBComparison(renderer, extract, bg)}
    OUT.mkdir(exist_ok=True)
    if any((OUT / f"{name}_last.pt").exists() for name in profiles):
        raise FileExistsError("Completed training checkpoints already present")
    for name, r in profiles.items():
        dec.load_state_dict(source)
        dec.requires_grad_(True)
        torch.manual_seed(SEED)
        opt = torch.optim.AdamW(dec.parameters(), lr=LR, weight_decay=c.weight_decay)
        initial_cache = {}

        def initial(i, j, p, mask):
            if name == "legacy":
                return mask
            key = (i, j)
            if key not in initial_cache:
                out = r.render_contact(p, d["joint_position_m"][i], d["reference_m"][i], d["valid"][i])
                assert out["candidate_valid"], (key, out["reason"])
                initial_cache[key] = out["contact"]
            return initial_cache[key]

        best = np.inf
        curve = []
        log = []
        tick = perf_counter()
        for step, (i, picks) in enumerate(plan, 1):
            dec.train()
            opt.zero_grad(set_to_none=True)
            ps = starts[i, picks]
            masks = np.stack([initial(i, j, starts[i, j], geom[i, j]) for j in picks])
            path, legal = passes(r, dec, memories[i], d, i, ps, masks)
            keep = torch.as_tensor(legal[1], device=DEVICE)
            assert keep.any()
            components = terms(sdf, d, i, path[-1][keep], c)
            loss = components @ wp
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(dec.parameters(), c.clip_grad, error_if_nonfinite=True)
            opt.step()
            log.append(
                dict(
                    step=step,
                    episode=int(d["episode"][i]),
                    picks=str(picks),
                    used=int(keep.sum()),
                    final_valid=int(legal[2].sum()),
                    loss=loss.item(),
                    grad=grad.item(),
                )
            )
            if step % 48:
                continue
            dec.eval()
            metrics = []
            with torch.no_grad():
                for vi in va:
                    ids = np.flatnonzero(d["library_index"][vi] >= 0)
                    ps = d["initial_pose"][vi, ids]
                    masks = np.stack(
                        [initial(vi, j, d["initial_pose"][vi, j], d["initial_mask"][vi, j]) for j in ids]
                    )
                    path, _ = passes(r, dec, memories[vi], d, vi, ps, masks)
                    dt, dr = pose_errors(
                        path[-1].cpu().double().numpy(), d["label_pose"][vi].astype(float)
                    )
                    metrics.append(1000 * np.hypot(dt, GRIP_Z * dr).mean())
            value = float(np.mean(metrics))
            curve.append(dict(step=step, D_mm=value, seconds=perf_counter() - tick))
            print(name, step, value, curve[-1]["seconds"], flush=True)
            write(OUT / f"{name}_validation.csv", curve)
            write(OUT / f"{name}_train.csv", log)
            if value < best or step == len(plan):
                ck = dict(
                    profile=name,
                    step=step,
                    source=str(SOURCE),
                    decoder=dec.state_dict(),
                    optimizer=opt.state_dict(),
                    torch_rng=torch.get_rng_state(),
                    lr=LR,
                    seed=SEED,
                    schedule=str(SCHEDULE_DIR / "schedule.csv"),
                    D_mm=value,
                )
                if value < best:
                    save(OUT / f"{name}_best.pt", ck)
                    best = value
                if step == len(plan):
                    save(OUT / f"{name}_last.pt", ck)
    assert all(p.grad is None for p in enc.parameters())
    evaluate({name: OUT / f"{name}_best.pt" for name in profiles}, OUT)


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
