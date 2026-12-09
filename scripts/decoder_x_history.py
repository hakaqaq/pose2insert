"""Paired single-step X corrections with causal vs current-only frozen encoder memory."""

import numpy as np
import torch
from bridge_exploration import write
from decoder_signed_response import DEVICE, ROOT, shifted
from decoder_supervised import context
from frozen_pose_source import SEEDS, poses

OUT = ROOT / "decoder-x-history-memory-v1"
ARCHIVE = ROOT / "perception-ablation" / "gt"
OFFSETS = (-150, 0, 150)  # µm, candidate minus ground truth
BRANCHES = ("single", "history")


@torch.inference_mode()
def replay(ctx, seed, candidates, frames):
    from pose_while_inserting.first_frame_training import comparison
    from pose_while_inserting.sequence_pose import memory_at

    cfg, enc, dec, renderer, *_ = ctx
    with np.load(ARCHIVE / f"eval_{seed}.npz") as f:
        if "action" not in f:
            assert str(f["reason"]) == "reset_failed"
            return 0
        n = len(f["action"])
        assert str(f["control_pose_source"]) == "gt" and len(f["label_pose"]) == n + 1
        np.testing.assert_array_equal(np.flatnonzero(f["reset"]), [0])
        d = {
            k: f[k][:n]
            for k in (
                "label_pose",
                "physics_step",
                "opening_m",
                "observed",
                "available",
                "valid",
                "joint_position_m",
                "reference_m",
            )
        }
        d.update(low=poses(f)[0][:n].to(DEVICE), images=torch.from_numpy(f["rgb"][:n]))
    assert np.all(np.diff(d["physics_step"]) == 5) and d["available"].all()
    cache = {}
    for t in range(n):
        mh = memory_at(enc, d, t, cfg.history, cache)
        # Exactly the same current RGB/low tokens, with only lag zero valid.
        ms = memory_at(enc, d, t, 1, {t: cache[t]})
        count = len(cache)
        assert count == min(cfg.history, t + 1) and max(cache) == t
        if t == 0:
            torch.testing.assert_close(ms, mh, rtol=0, atol=0)
        gt = d["label_pose"][t]
        starts = np.stack([shifted(gt, v / 1000) for v in OFFSETS])
        target = (float(gt[0]) - starts[:, 0]) * 1e6
        np.testing.assert_allclose(target, -np.array(OFFSETS), atol=1e-8, rtol=0)
        renders = [
            renderer.render_contact(p, d["joint_position_m"][t], d["reference_m"][t], d["valid"][t])
            for p in starts
        ]
        legal = np.array([r["candidate_valid"] for r in renders], dtype=bool)
        u = np.full((2, len(starts)), np.nan)
        if legal.any():
            masks = np.stack([r["contact"] for r, ok in zip(renders, legal, strict=True) if ok])
            ch = torch.as_tensor(
                comparison(d, t, masks, np.ones(len(masks), bool))["channels"], device=DEVICE
            )
            p = torch.as_tensor(starts[legal], dtype=torch.float32, device=DEVICE)
            o = p.new_full((len(p),), float(d["opening_m"][t]))
            for b, m in enumerate((ms, mh)):
                raw = []
                with dec.head.register_forward_hook(lambda mod, args, v, raw=raw: raw.append(v)):
                    result = dec(m.expand(len(p), -1, -1), ch, p, o)
                torch.testing.assert_close(
                    result[:, 0], p[:, 0] + cfg.s_p * raw[0][:, 0], rtol=0, atol=1e-9
                )
                u[b, legal] = raw[0][:, 0].cpu().double().numpy() * cfg.s_p * 1e6
        if not t:
            np.testing.assert_array_equal(u[0], u[1])
        base = {
            "seed": seed,
            "frame": t,
            "physics_step": int(d["physics_step"][t]),
            "history_frames": count,
        }
        for j, offset in enumerate(OFFSETS):
            candidates.append(
                dict(
                    **base,
                    offset_um=offset,
                    legal=int(legal[j]),
                    reason=renders[j].get("reason", ""),
                    target_um=target[j],
                    single_um=u[0, j],
                    history_um=u[1, j],
                    history_minus_single_um=u[1, j] - u[0, j],
                )
            )
        for name, y in zip(BRANCHES, u, strict=True):
            side = y[[0, 2]]
            pair = bool(legal[0] and legal[2])
            frames.append(
                dict(
                    **base,
                    branch=name,
                    mem_relative_change=float((mh - ms).norm() / ms.norm()),
                    pair=int(pair),
                    both=int(pair and side[0] > 1 and side[1] < -1),
                    gain=(side[0] - side[1]) / 300 if pair else np.nan,
                    bias_um=side.mean() if pair else np.nan,
                    side_n=int(np.isfinite(side).sum()),
                    shrunk=int(np.count_nonzero(abs(target[[0, 2]] - side) < abs(target[[0, 2]]))),
                    remaining_um=np.mean(abs(target[[0, 2]] - side)) if pair else np.nan,
                    exact_abs_um=abs(y[1]),
                )
            )
    return n


def summarize(frames):
    rows = []
    for seed in sorted({r["seed"] for r in frames}):
        for branch in BRANCHES:
            subset = [
                r for r in frames if r["seed"] == seed and r["branch"] == branch and r["frame"] > 0
            ]

            def avg(k):
                v = [r[k] for r in subset if np.isfinite(r[k])]
                return float(np.mean(v)) if v else np.nan

            pairs = sum(r["pair"] for r in subset)
            both = sum(r["both"] for r in subset)
            sides = sum(r["side_n"] for r in subset)
            shrunk = sum(r["shrunk"] for r in subset)
            rows.append(
                {
                    "seed": seed,
                    "branch": branch,
                    "frames": len(subset),
                    "pairs": pairs,
                    "both": both,
                    "both_fraction": both / pairs if pairs else np.nan,
                    "sides": sides,
                    "shrunk": shrunk,
                    "shrunk_fraction": shrunk / sides if sides else np.nan,
                    "gain": avg("gain"),
                    "remaining_um": avg("remaining_um"),
                    "exact_abs_um": avg("exact_abs_um"),
                    "mem_relative_change": avg("mem_relative_change"),
                }
            )
    write(OUT / "per_seed.csv", rows)
    keys = (
        "both_fraction",
        "shrunk_fraction",
        "gain",
        "remaining_um",
        "exact_abs_um",
        "mem_relative_change",
    )
    macro = [
        dict(
            branch=b,
            seeds=sum(r["branch"] == b for r in rows),
            **{k: np.mean([r[k] for r in rows if r["branch"] == b]) for k in keys},
        )
        for b in BRANCHES
    ]
    write(OUT / "seed_equal.csv", macro)


def run():
    OUT.mkdir(exist_ok=True)
    ctx = context(DEVICE)
    for module in ctx[1:3]:
        module.eval().requires_grad_(False)
    assert ctx[0].history == 30
    candidates = []
    frames = []
    coverage = []
    for seed in SEEDS:
        n = replay(ctx, seed, candidates, frames)
        coverage.append(
            {
                "seed": seed,
                "frames": n,
                "handoff": int(n > 0),
                "reason": "ok" if n else "archived reset_failed",
            }
        )
        print(seed, n, flush=True)
    assert sum(r["frames"] for r in coverage) == 186 and sum(r["handoff"] for r in coverage) == 7
    write(OUT / "coverage.csv", coverage)
    write(OUT / "candidates.csv", candidates)
    write(OUT / "frames.csv", frames)
    summarize(frames)


if __name__ == "__main__":
    from pathlib import Path

    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        device=DEVICE,
        kit_args="--/persistent/isaac/asset_root/cloud="
        + str(Path.home() / ".cache/pose_while_inserting/official"),
    ).app
    run()
    app.close()
