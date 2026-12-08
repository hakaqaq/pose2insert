"""Offline X response of frozen B at signed physical grasps. No environment is created."""

import csv
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from decoder_root_cause import target, traced
from decoder_supervised import context
from rgb_cad_retrieval import FrameScore
from signed_grasp_model import load_frame

ROOT = (
    Path.home()
    / ".cache/pose_while_inserting/joint-ppo/oracle-bridge-task-relative18-v1"
)
SOURCE = ROOT / "signed-grasp-observability-v1"
OUT = ROOT / "decoder-signed-response-v1"
AXES = ("x", "y", "z", "rx", "ry", "rz")
OFFSETS = (-0.30, -0.15, -0.05, 0.0, 0.05, 0.15, 0.30)
DEVICE = os.getenv("POSE_DIAGNOSTIC_DEVICE", "cuda")
DEAD = 0.001  # normalized raw X, i.e. one micrometre


def write(name, rows):
    if not rows:
        return
    with (OUT / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def vector(name, values):
    return {name + "_" + k: float(v) for k, v in zip(AXES, values, strict=True)}


def tensor(x):
    return torch.as_tensor(x, device=DEVICE, dtype=torch.float32)


def array(x):
    return x.detach().cpu().numpy()


def shifted(p, mm):
    q = p.astype(float).copy()
    q[0] += mm * 0.001
    return q


def raw_call(dec, mem, channels, pose, opening, detail=False):
    # Capture the production head output before its conversion to a rigid transform.
    captured = {}

    def hook(key, pick=lambda v: v):
        def save(mod, args, value):
            captured[key] = pick(value)

        return save

    def pre(key):
        def save(mod, args):
            captured[key] = args[0]

        return save

    with ExitStack() as stack:
        stack.enter_context(dec.head.register_forward_hook(hook("raw")))
        if detail:
            captured["memory"] = mem
            stack.enter_context(dec.condition.register_forward_hook(hook("condition")))
            stack.enter_context(
                dec.blocks[0].register_forward_pre_hook(pre("tokens_with_condition"))
            )
            for j, b in enumerate(dec.blocks):
                stack.enter_context(b.kv_norm.register_forward_hook(hook(f"kv{j}")))
                stack.enter_context(
                    b.cross.register_forward_hook(hook(f"cross{j}", lambda v: v[0]))
                )
                stack.enter_context(
                    b.register_forward_hook(hook(f"query{j}", lambda v: v[:, 0]))
                )
            stack.enter_context(dec.head.register_forward_pre_hook(pre("head_input")))
        dec(mem, channels, pose, opening)
    if detail:
        captured["comparison_tokens"] = (
            captured.pop("tokens_with_condition")[:, 1:]
            - captured["condition"][:, None]
        )
        return {k: array(v) for k, v in captured.items()}
    return captured["raw"]


def paired(dec, double_dec, pair, stats, stages, derivatives):
    (mn, cn, p, on), (mp, cp, p2, op) = pair
    assert torch.equal(p, p2)
    opening = (on + op) / 2
    tab = {}
    for im, m in enumerate((mn, mp)):
        for ic, c in enumerate((cn, cp)):
            with torch.no_grad():
                tab[im, ic] = raw_call(dec, m, c, p, opening, True)
    base = tab[0, 0]
    rows = []
    for im, ic in tab:
        rows.append(
            dict(
                **stats,
                case=f"mem{im}_cmp{ic}",
                opening_m=opening.item(),
                **vector("raw", tab[im, ic]["raw"][0]),
            )
        )
    for sign, m, c, o in (("neg", mn, cn, on), ("pos", mp, cp, op)):
        with torch.no_grad():
            rows.append(
                dict(
                    **stats,
                    case=sign + "_actual_opening",
                    opening_m=o.item(),
                    **vector("raw", array(raw_call(dec, m, c, p, o))[0]),
                )
            )
    for name, a, b in (
        ("memory", base, tab[1, 0]),
        ("comparison", base, tab[0, 1]),
        ("both", base, tab[1, 1]),
        ("memory_pos_cmp", tab[0, 1], tab[1, 1]),
    ):
        for k, x in a.items():
            v = x.astype(float)
            dx = b[k].astype(float) - v
            stages.append(
                dict(
                    **stats,
                    effect=name,
                    stage=k,
                    norm=np.linalg.norm(v),
                    delta=np.linalg.norm(dx),
                    rms=np.sqrt(np.mean(dx**2)),
                    relative=np.linalg.norm(dx) / max(np.linalg.norm(v), 1e-30),
                )
            )
        rows.append(
            dict(
                **stats,
                case=name + "_effect",
                opening_m=opening.item(),
                **vector("raw", (b["raw"] - a["raw"])[0]),
            )
        )
    rows.append(
        dict(
            **stats,
            case="interaction",
            opening_m=opening.item(),
            **vector(
                "raw",
                (tab[1, 1]["raw"] - tab[1, 0]["raw"] - tab[0, 1]["raw"] + base["raw"])[
                    0
                ],
            ),
        )
    )
    # Actual paired input directions. Pose-only is a 0.30 mm full span at fixed comparison.
    dp = torch.zeros_like(p)
    dp[:, 0] = 0.00030
    for model, dtype in ((dec, torch.float32), (double_dec, torch.float64)):
        mid = [
            v.to(dtype).detach().requires_grad_()
            for v in ((mn + mp) / 2, (cn + cp) / 2, p)
        ]
        dirs = [v.to(dtype) for v in (mp - mn, cp - cn, dp)]
        o = opening.to(dtype)
        r = raw_call(model, *mid, o)[0, 0]
        grad = torch.autograd.grad(r, mid)
        with torch.no_grad():
            baseline = raw_call(model, *mid, o)[0, 0].item()
            repeat = raw_call(model, *mid, o)[0, 0].item() - baseline
            for i, k in enumerate(("memory", "comparison", "candidate_x_m")):
                length = dirs[i].norm().item()
                deriv = (grad[i] * dirs[i]).sum().item()
                for frac in (0.05, 0.25, 1.0):
                    vals = []
                    for s in (-1, 1):
                        q = list(mid)
                        q[i] = q[i] + s * 0.5 * frac * dirs[i]
                        vals.append(raw_call(model, *q, o)[0, 0].item())
                    fd = (vals[1] - vals[0]) / frac
                    derivatives.append(
                        dict(
                            **stats,
                            input=k,
                            dtype=str(dtype),
                            fraction=frac,
                            base=r.item(),
                            repeat=repeat,
                            grad_mode_shift=baseline - r.item(),
                            ulp=abs(
                                np.spacing(
                                    np.array(
                                        r.item(),
                                        dtype=np.float32
                                        if dtype == torch.float32
                                        else np.float64,
                                    )
                                )
                            ),
                            direction_norm=length,
                            gradient_dot=deriv,
                            fd=fd,
                            per_unit=deriv / max(length, 1e-30),
                        )
                    )
    return rows


def run():
    import copy

    from pose_while_inserting.first_frame_training import comparison
    from pose_while_inserting.sequence_pose import memory_at

    cfg, enc, dec, renderer, extract, _, lib = context(DEVICE)
    dec.requires_grad_(False)
    double_dec = copy.deepcopy(dec).double()
    OUT.mkdir(exist_ok=True)
    frames = {}
    for p in sorted(SOURCE.glob("grasp_??.npz")):
        with np.load(p) as f:
            frames[int(f["group"]), str(f["axis"]), float(f["cmd"])] = (
                p,
                f["label_pose"],
            )
    assert len(frames) == 27
    steps = []
    costs = []
    legal = []
    replay = []
    features = {}
    pairs = {}
    for (group, axis, cmd), (path, gt) in frames.items():
        i = int(path.stem[-2:])
        meta = {"frame": i, "group": group, "cmd": cmd}
        d, bg = load_frame(path, DEVICE)
        sc = FrameScore(renderer, extract, bg, d)
        with np.load(SOURCE / f"cad_{i:02}.npz") as f, torch.no_grad():
            m = memory_at(enc, d, 0, enc.cfg.history, {})
            starts = lib[f["geo_ids"]]
            masks, ok = renderer.contact_batch(
                starts,
                sc.joints,
                torch.as_tensor(sc.ref, device=DEVICE),
                torch.as_tensor(sc.valid, device=DEVICE),
            )
            assert ok.all()
            track, flags, raw = traced(renderer, dec, m, d, 0, starts, array(masks))
            seq = array(torch.stack(track))
            rr = array(torch.stack(raw))
            scores = np.array(
                [
                    sc.score(h)["mask_cost"] if valid else np.inf
                    for h, valid in zip(seq[-1], flags[-1])
                ]
            )
            win = int(np.argmin(scores)) + 1
            discrepancy = {
                "memory_max": np.abs(array(m) - f["memory"]).max(),
                "raw_max": np.abs(rr - f["raw"][:, 1:]).max(),
                "xyz_max_um": np.linalg.norm(
                    (seq - f["path"][:, 1:])[..., :3], axis=-1
                ).max()
                * 1e6,
                "pose_max": np.abs(seq - f["path"][:, 1:]).max(),
                "cost_max": np.abs(
                    scores[np.isfinite(scores)]
                    - f["endpoint_cost"][1:][np.isfinite(scores)]
                ).max(),
            }
            assert np.array_equal(flags, f["legal"][:, 1:]) and win == int(
                f["winner"]
            ), (i, win)
            discrepancy["original_winner"] = int(f["winner"])
            assert discrepancy["raw_max"] < DEAD and discrepancy["pose_max"] < 2e-5, (
                i,
                discrepancy,
            )
            replay.append(dict(**meta, axis=axis, winner_slot=win, **discrepancy))
        if axis != "x":
            continue
        center = frames[group, "center", 0][1]
        for origin, base in (
            ("gt", gt),
            ("center", center),
            ("coarse_top1", starts[0]),
        ):
            # Use the actual measured aperture for all CAD renders.
            for delta in OFFSETS:
                h = shifted(base, delta)
                rendered = renderer.render_contact(h, sc.joints, sc.ref, sc.valid)
                good = bool(rendered["candidate_valid"])
                row = dict(
                    **meta,
                    origin=origin,
                    offset_mm=delta,
                    base_need_x_mm=(gt[0] - base[0]) * 1000,
                    legal=int(good),
                    reason=rendered.get("reason", ""),
                )
                costs.append(
                    dict(
                        **row,
                        geom=sc.cost(sc.mask, rendered["contact"]) if good else np.nan,
                        rgb=sc.score(h)["mask_cost"] if good else np.nan,
                    )
                )
                if origin == "coarse_top1" or (origin == "center" and delta != 0):
                    continue
                legal.append(dict(**row, **{f"t0_{j}": v for j, v in enumerate(h)}))
                if not good:
                    continue
                masks = rendered["contact"][None]
                ch = tensor(comparison(d, 0, masks, np.ones(1, bool))["channels"])
                if origin == "center":
                    pairs[group, abs(cmd), int(np.sign(cmd))] = (
                        m,
                        ch,
                        tensor(h[None]),
                        tensor(d["opening_m"]),
                    )
                elif delta:
                    features[i, group, delta] = array(ch)[0].astype(np.int8)
                with torch.no_grad():
                    poses, flags, raw = traced(renderer, dec, m, d, 0, h[None], masks)
                    needs = np.stack([array(target(t, gt, cfg))[0] for t in poses])
                for turn, r in enumerate(raw):
                    steps.append(
                        dict(
                            **row,
                            turn=turn + 1,
                            valid_before=int(flags[turn, 0]),
                            valid_after=int(flags[turn + 1, 0]),
                            **vector("raw", array(r)[0]),
                            **vector("need", needs[turn]),
                            **vector("remaining", needs[turn + 1]),
                            **{
                                f"t_in_{j}": v
                                for j, v in enumerate(array(poses[turn])[0])
                            },
                            **{
                                f"t_out_{j}": v
                                for j, v in enumerate(array(poses[turn + 1])[0])
                            },
                        )
                    )
        print("signed field", i, flush=True)
    write("replay", replay)
    write("legality", legal)
    write("field", steps)
    write("costs", costs)
    keys = list(features)
    np.savez_compressed(
        OUT / "comparisons.npz",
        keys=np.array(keys),
        channels=np.stack(list(features.values())),
    )
    effects = []
    stages = []
    derivatives = []
    for group, amplitude in sorted({k[:2] for k in pairs}):
        if all((group, amplitude, s) in pairs for s in (-1, 1)):
            effects += paired(
                dec,
                double_dec,
                [pairs[group, amplitude, s] for s in (-1, 1)],
                {"group": group, "amplitude": amplitude},
                stages,
                derivatives,
            )
    write("input_swaps", effects)
    write("attention", stages)
    write("sensitivity", derivatives)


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
