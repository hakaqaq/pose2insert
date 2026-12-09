"""Replay the archived crossed batches and attribute the realized AdamW X-head step."""

import argparse
import ast
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from signed_x_replacement import (
    DEVICE,
    OUT,
    SOURCE,
    SEED,
    XUpdate,
    context,
    crossed_quartet,
    data_frame,
    raw_pool,
    setup_train,
    write,
)

SRC = OUT.parent / "signed-x-paired-nuisance-v1"
DEST = OUT.parent / "signed-x-update-audit-v1"
NAMES = ("zero", "nonzero", "translation", "rotation", "sdf")


def read(name):
    with (SRC / name).open() as stream:
        return list(csv.DictReader(stream))


def checkpoint(n):
    ck = torch.load(SRC / f"step_{n:04d}.pt", weights_only=True, map_location=DEVICE)
    assert ck["step"] == n and ck["cross_x"] and ck["source"] == str(SOURCE)
    return ck


def forward(model, f, ps, masks):
    features = []
    with model.head.register_forward_pre_hook(
        lambda m, args: features.append(args[0][1].detach().clone())
    ):
        path, legal, raw = model.predict(f, ps, masks, np.ones(len(ps), bool))
    assert len(features) == 2 and all(a.all() for a in legal)
    return path, raw, features[0]


def compare_state(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return max((compare_state(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        return max((compare_state(x, y) for x, y in zip(a, b)), default=0.0)
    if torch.is_tensor(a):
        return (a - b).abs().max().item()
    assert a == b
    return 0.0


def capture():
    from signed_x_replacement import run as original_run

    trace = DEST / "trace"

    def observe(step, model, opt, grad):
        # Audit uses the actual weight and Adam moments on each side of this step.
        # Keep the per-step cache temporary; the two original archived checkpoints are immutable.
        if step <= 96:
            return
        state = dict(
            encoder=model.enc.state_dict(),
            x_head=model.head.state_dict(),
            optimizer=opt.state_dict(),
            head_grad=model.head.weight.grad,
            global_norm=grad.item(),
        )
        torch.save(state, trace / f"state_{step:03d}.tmp")
        (trace / f"state_{step:03d}.tmp").rename(trace / f"state_{step:03d}.pt")

    original_run("delta_signed", None, True, trace_folder=trace, observe_step=observe)


def run(half):
    from pose_while_inserting.first_frame_training import FixtureSDF, terms

    ctx = context(DEVICE)
    c, enc, dec = ctx[:3]
    _, d = raw_pool()
    enc.eval().requires_grad_(True)
    model = XUpdate(ctx, "delta_signed", data_frame(d, 0))
    opt = torch.optim.AdamW(
        [*enc.parameters(), *model.head.parameters()],
        lr=2e-5,
        weight_decay=c.weight_decay,
    )
    if half == 2:
        ck = checkpoint(96)
        enc.load_state_dict(ck["encoder"])
        model.head.load_state_dict(ck["x_head"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["torch_rng"].cpu())
    records = {int(d["episode"][r[0]]): r for pair in setup_train(ctx, d) for r in pair}
    log = read("training.csv")
    pairing = read("pairing.csv")
    dest = DEST / "verified" / f"half_{half}"
    dest.mkdir(parents=True, exist_ok=False)
    sdf = FixtureSDF().to(DEVICE)
    weights = torch.tensor(
        [c.translation_weight, c.rotation_weight, c.sdf_weight], device=DEVICE
    )
    params = [*enc.parameters(), *model.head.parameters()]
    w = model.head.weight
    factor = c.s_p * 1e6
    batches = []
    samples = []
    for index in range(96 * (half - 1), 96 * half):
        row = log[index]
        step = index + 1
        epoch = index // 24
        assert int(row["step"]) == step
        opt.zero_grad(set_to_none=True)
        losses = []
        auxes = []
        inputs = []
        components = {n: [] for n in NAMES}
        for j, (ep, ids) in enumerate(ast.literal_eval(row["exposures"])):
            i, f, starts, masks, ok = records[ep]
            which = np.asarray(ids)
            assert len(ids) == 4 and ok[which].all()
            ps, ms, cond = crossed_quartet(ctx, f, starts[which], masks[which], epoch)
            archived = pairing[2 * index + j]
            assert int(archived["episode"]) == ep and archived["condition"] == cond
            path, raw, h = forward(model, f, ps, ms)
            t0 = path[0][:, 0]
            gt = float(f["label_pose"][0, 0])
            zero = t0 == gt
            assert zero.tolist() == [False, True, False, False]
            flag = np.ones(len(ps), dtype=bool)
            geom = terms(sdf, d, i, path[-1][flag], c)
            losses.append(geom @ weights)
            for key, val in zip(NAMES[2:], geom * weights):
                components[key].append(val / 2)
            per = []
            for t in (0, 1):
                target = (gt - path[t][:, 0].detach()) / c.s_p
                per.append(F.smooth_l1_loss(raw[t][flag] / 0.15, target[flag] / 0.15))
                point = F.smooth_l1_loss(raw[t] / 0.15, target / 0.15, reduction="none")
                for key, mask in (("zero", zero), ("nonzero", ~zero)):
                    # Two observations, two passes; preserve the original full-batch denominator.
                    components[key].append(point[mask].sum() / (4 * len(point)))
            auxes.append(torch.stack(per).mean())
            inputs.append(
                (
                    ep,
                    f,
                    ps,
                    ms,
                    h,
                    raw[0][1].item() * factor,
                    (path[2][1, 0].item() - gt) * 1e6,
                    ids[3] - 6,
                )
            )
        pose = torch.stack(losses).mean()
        signed = torch.stack(auxes).mean()
        gs = {
            name: torch.autograd.grad(sum(v), w, retain_graph=True)[0].detach()
            for name, v in components.items()
        }
        (pose + signed).backward()
        total = w.grad.detach().clone()
        err = (sum(gs.values()) - total).abs().max().item()
        torch.testing.assert_close(sum(gs.values()), total, rtol=2e-4, atol=4e-6)
        norm = torch.nn.utils.clip_grad_norm_(
            params, c.clip_grad, error_if_nonfinite=True
        )
        recorded_norm = float(row["grad"])
        reference = None
        if half == 2:
            reference = torch.load(
                DEST / "trace" / f"state_{step:03d}.pt",
                weights_only=True,
                map_location=DEVICE,
            )
            assert reference["global_norm"] == recorded_norm
        np.testing.assert_allclose(
            [pose.item(), signed.item()],
            [float(row[k]) for k in ("pose", "signed")],
            rtol=1e-5,
            atol=2e-6,
        )
        clip = min(1.0, c.clip_grad / (recorded_norm + 1e-6))
        g = opt.param_groups[0]
        lr = g["lr"]
        b1, b2 = g["betas"]
        old = w.detach().clone()
        m = opt.state[w]["exp_avg"].clone() if opt.state[w] else torch.zeros_like(w)
        if reference is None:
            np.testing.assert_allclose(norm.item(), recorded_norm, rtol=1e-5, atol=2e-6)
            actual_grad = w.grad.detach().clone()
            opt.step()
        else:
            actual_grad = reference["head_grad"]
            enc.load_state_dict(reference["encoder"])
            model.head.load_state_dict(reference["x_head"])
            opt.load_state_dict(reference["optimizer"])
        v = opt.state[w]["exp_avg_sq"].double()
        assert int(opt.state[w]["step"]) == step
        # Conditional on the full gradient's realized second moment and global clip.
        coeff = -lr / ((1 - b1**step) * ((v / (1 - b2**step)).sqrt() + g["eps"]))
        dw = {name: coeff * (1 - b1) * clip * gv.double() for name, gv in gs.items()}
        # Any replay residual remains explicit, outside the five attributed losses.
        residual = actual_grad.double() - clip * sum(gv.double() for gv in gs.values())
        dw["unattributed"] = coeff * (1 - b1) * residual
        dw["momentum"] = coeff * b1 * m.double()
        dw["decay"] = -lr * g["weight_decay"] * old.double()
        change = w.detach().double() - old.double()
        adam_err = (sum(dw.values()) - change).abs().max().item()
        assert adam_err < 5e-8
        info = dict(
            step=step,
            epoch=epoch + 1,
            condition=cond,
            clip=clip,
            global_norm=norm.item(),
            recorded_norm=recorded_norm,
            replay_grad_rel=(
                residual.norm() / actual_grad.double().norm().clamp_min(1e-20)
            ).item(),
            grad_max_diff=err,
            adam_max_diff=adam_err,
        )
        for name, gv in {**gs, "total": total}.items():
            a, b = gs["zero"].flatten().double(), gv.flatten().double()
            denom = (a.norm() * b.norm()).item()
            info[name + "_norm"] = b.norm().item()
            info["cos_zero_" + name] = torch.dot(a, b).item() / denom if denom else ""
        batches.append(info)
        with torch.no_grad():
            for ep, f, ps, ms, h, before, end_before, slot in inputs:
                path, raw, hh = forward(model, f, ps, ms)
                hr = h.double().flatten()
                effects = {
                    k: factor * torch.dot(hr, vec.flatten()).item()
                    for k, vec in dw.items()
                }
                head = factor * torch.dot(hr, change.flatten()).item()
                dh = hh.double().flatten() - hr
                encoder = factor * torch.dot(dh, old.double().flatten()).item()
                interaction = factor * torch.dot(dh, change.flatten()).item()
                after = raw[0][1].item() * factor
                assert abs(head + encoder + interaction - (after - before)) < 0.003
                samples.append(
                    dict(
                        step=step,
                        epoch=epoch + 1,
                        episode=ep,
                        condition=cond,
                        slot=slot,
                        before_um=before,
                        after_um=after,
                        total_before_um=end_before,
                        total_after_um=(path[2][1, 0].item() - float(ps[1, 0])) * 1e6,
                        head_um=head,
                        encoder_um=encoder,
                        interaction_um=interaction,
                        **effects,
                    )
                )
        if step % 24 == 0:
            write(dest / "batches.csv", batches)
            write(dest / "samples.csv", samples)
            print("replayed", step, flush=True)
    ck = checkpoint(step)
    diffs = {
        k: compare_state(obj.state_dict(), ck[k])
        for k, obj in (("encoder", enc), ("x_head", model.head), ("optimizer", opt))
    }
    write(dest / "checkpoint_check.csv", [dict(step=step, **diffs)])
    assert max(diffs.values()) < 1e-7, diffs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("half", choices=("1", "2", "trace"))
    args = ap.parse_args()
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        device=DEVICE,
        kit_args="--/persistent/isaac/asset_root/cloud="
        + str(Path.home() / ".cache/pose_while_inserting/official"),
    ).app
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(SEED)
    if args.half == "trace":
        capture()
    else:
        run(int(args.half))
    app.close()
