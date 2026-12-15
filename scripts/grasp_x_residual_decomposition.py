"""Offline, GT-assisted four-corner decomposition of the frozen D-arm X residual."""

import argparse
import json
from pathlib import Path

import grasp_x_single_frame as single
import numpy as np
import torch
from bridge_exploration import write
from feedback_00015 import rot

OUT = single.ROOT / "grasp-x-residual-decomposition-v1"
TERMS = ("e_render", "e_x", "e_other", "e_interaction")
LEVELS = ("minus", "zero", "plus")


def inputs(a):
    return dict(
        images=torch.from_numpy(a["rgb"]),
        low=single.poses(a)[0],
        **{k: a[k] for k in ("joint_position_m", "reference_m", "valid")},
    )


def render(renderer, pose, d):
    reason = single.valid(renderer, pose, d)
    if reason:
        raise ValueError(f"Invalid counterfactual: {reason} for {pose}")
    return renderer.render(pose, d["joint_position_m"][0], d["reference_m"][0], d["valid"][0])["rgb"][None]


def project(frame, w, pose, memory):
    return (frame.delta(pose[None], memory).double().numpy() @ w).item()


def decompose(meta, prior, truth, q, old, grip):
    pp, pt, tp, tt = (q[k] for k in ("PP", "PT", "TP", "TT"))
    r = (truth[0] - prior[0]) * 1e6
    lever = (rot(truth).apply(grip) - rot(prior).apply(grip))[0] * 1e6
    error = pp - r
    terms = dict(zip(TERMS, (tt, pt - tt - r, tp - tt, pp - pt - tp + tt), strict=True))
    np.testing.assert_allclose(
        [pp, r, error],
        [float(old[k]) for k in ("probe_um", "need_um")] + [float(old["x_mm"]) * 1000],
        rtol=0,
        atol=1e-6,
    )
    closure = error - sum(terms.values())
    assert abs(closure) < 1e-9
    return dict(
        meta,
        r=r,
        lever=lever,
        grip=r + lever,
        near=abs(r) <= single.NEAR_UM,
        pp_delta=pp - float(old["probe_um"]),
        error=error,
        closure=closure,
        **q,
        **terms,
        **{"without_" + k: error - v for k, v in terms.items()},
        other_at_prior=pp - pt,
        pure_x=pt - tt,
        cancellation=sum(abs(v) for v in terms.values()) - abs(error),
    )


def curves(frames, prior, probes, renderer):
    """Use one measured zero-offset context per seed for all nine readings."""
    rows = []
    for seed in single.prev.SEEDS:
        obs = [frames[g, seed][1] for g in LEVELS]
        d = inputs(obs[1])
        truth = [a["label_pose"][0].astype(float) for a in obs]
        xs = np.array([p[0] for p in truth]) * 1e6
        xm, x0, xp = xs
        assert xm < x0 < xp
        t = (x0 - xm) / (xp - xm)
        images = {
            "real": [a["rgb"] for a in obs],
            "full": [render(renderer, p, d) for p in truth],
            "x_only": [render(renderer, np.r_[p[0], prior[1:]], d) for p in truth],
        }
        for name, (ctx, w) in probes.items():
            f = single.Frame(ctx, d)
            for source, rgb in images.items():
                ym, y0, yp = [project(f, w, prior, f.encode(x)) for x in rgb]
                interp = ym + t * (yp - ym)
                rows.append(
                    {
                        "seed": seed,
                        "encoder": name,
                        "source": source,
                        "x_minus": xm,
                        "x_zero": x0,
                        "x_plus": xp,
                        "weight": t,
                        "y_minus": ym,
                        "y_zero": y0,
                        "y_plus": yp,
                        "interpolated": interp,
                        "bend": y0 - interp,
                        "gain_minus": (y0 - ym) / (x0 - xm),
                        "gain_plus": (yp - y0) / (xp - x0),
                        "gain_span": (yp - ym) / (xp - xm),
                    }
                )
    return rows


def col(rows, k):
    return np.array([r[k] for r in rows])


def summarize(rows, curves_data, out):
    terms, response, geometric = [], [], []
    for (group, enc), all_rows in single.groups(rows, "group", "encoder"):
        for section, batch in (("all", all_rows), ("near", [r for r in all_rows if r["near"]])):
            if not batch:
                continue
            info = {"group": group, "encoder": enc, "subset": section, "n": len(batch)}
            err = col(batch, "error")
            for k in TERMS:
                v = col(batch, k)
                without = abs(err - v)
                terms.append(
                    dict(
                        info,
                        term=k,
                        signed=v.mean(),
                        mean_abs=abs(v).mean(),
                        median_abs=np.median(abs(v)),
                        mae=abs(err).mean(),
                        without_mae=without.mean(),
                        removal_gain=abs(err).mean() - without.mean(),
                        removal_better=sum(without < abs(err)),
                        removal_worse=sum(without > abs(err)),
                    )
                )
            r = col(batch, "r")
            for key in ("PP", "PT", "pure_x", "TP", "TT", "other_at_prior"):
                u = col(batch, key)
                goal = np.zeros_like(r) if key in ("TP", "TT", "other_at_prior") else r
                large = abs(goal) > single.NEAR_UM
                response.append(
                    dict(
                        info,
                        quantity=key,
                        mean=u.mean(),
                        mean_abs=abs(u).mean(),
                        median_abs=np.median(abs(u)),
                        max_abs=abs(u).max(),
                        mae=abs(u - goal).mean(),
                        correct=sum(u * np.sign(goal) > 1),
                        neutral=sum(abs(u) <= 1),
                        improved=sum(abs(u - goal) < abs(goal)),
                        n_gain=large.sum(),
                        gain=(u[large] / goal[large]).mean() if large.any() else None,
                    )
                )
            pp = col(batch, "PP")
            local = col(batch, "grip")
            lever = col(batch, "lever")
            geometric.append(
                dict(
                    info,
                    origin_signed=r.mean(),
                    grip_signed=local.mean(),
                    origin_abs=abs(r).mean(),
                    grip_abs=abs(local).mean(),
                    pp_abs=abs(pp).mean(),
                    lever_signed=lever.mean(),
                    lever_abs=abs(lever).mean(),
                    lever_max=abs(lever).max(),
                    flips=sum(r * local < 0),
                    correct_origin=sum(pp * np.sign(r) > 1),
                    correct_grip=sum(pp * np.sign(local) > 1),
                    origin_mae=abs(pp - r).mean(),
                    grip_mae=abs(pp - local).mean(),
                    closer_to_grip=sum(abs(pp - local) < abs(pp - r)),
                    cancellation=col(batch, "cancellation").mean(),
                    reinforce=sum(col(batch, "e_other") * col(batch, "e_x") > 0),
                    interaction_opposes_other=sum(col(batch, "e_other") * col(batch, "e_interaction") < 0),
                )
            )
    write(out / "components.csv", terms)
    write(out / "responses.csv", response)
    write(out / "geometry.csv", geometric)
    curve_summary = []
    for (name,), block in single.groups(curves_data, "encoder"):
        by_source = {s: sorted(b, key=lambda r: r["seed"]) for (s,), b in single.groups(block, "source")}
        for source, batch in by_source.items():
            assert [x["seed"] for x in batch] == list(single.prev.SEEDS)
            b = col(batch, "bend")
            curve_summary.append(
                dict(
                    encoder=name,
                    source=source,
                    n=len(b),
                    bend=b.mean(),
                    abs_bend=abs(b).mean(),
                    median_abs=np.median(abs(b)),
                    **{key: col(batch, key).mean() for key in ("gain_minus", "gain_plus", "gain_span")},
                )
            )
        for a, b in (("real", "full"), ("full", "x_only")):
            diff = col(by_source[a], "bend") - col(by_source[b], "bend")
            curve_summary.append(
                {
                    "encoder": name,
                    "source": a + "-minus-" + b,
                    "n": len(diff),
                    "bend": diff.mean(),
                    "abs_bend": abs(diff).mean(),
                    "median_abs": np.median(abs(diff)),
                }
            )
    write(out / "curve_summary.csv", curve_summary)


@torch.no_grad()
def run(out):
    from pose_while_inserting.grasp_00015 import GRIP_Z

    frames = single.load_frames()
    probes, renderer = single.frozen()
    prev = single.OUT
    cfg = json.loads((prev / "config.json").read_text())
    prior = np.asarray(single.base.locked_pose(), np.float32).astype(float)
    np.testing.assert_array_equal(prior, cfg["prior"])
    grip = np.array([0.0, 0.0, GRIP_Z])
    old = {
        (r["group"], int(r["seed"]), r["encoder"]): r
        for r in single.prev.read_csv(prev / "records.csv")
        if r["arm"] == "D" and r["rgb"] == "native"
    }
    assert len(old) == len(frames) * len(probes) == 124
    cfg.update(previous=str(prev), units="um", grip_m=grip.tolist(), curve_context="zero", levels=LEVELS)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    rows = []
    for (group, seed), (_, a) in frames.items():
        d = inputs(a)
        gt = a["label_pose"][0].astype(float)
        poses = {"PP": prior, "PT": np.r_[prior[0], gt[1:]], "TP": np.r_[gt[0], prior[1:]], "TT": gt}
        gt_image = render(renderer, gt, d)
        delta = abs(gt_image.astype(float) - a["rgb"])[a["valid"]]
        for key in ("PP", "PT", "TP"):
            reason = single.valid(renderer, poses[key], d)
            if reason:
                raise ValueError((group, seed, key, reason))
        for enc, (ctx, w) in probes.items():
            f = single.Frame(ctx, d)
            q = {k: project(f, w, p, f.m) for k, p in poses.items()}
            meta = {
                "group": group,
                "seed": seed,
                "encoder": enc,
                "rgb_mae": delta.mean(),
                "changed_pixel_fraction": np.any(delta != 0, axis=-1).mean(),
            }
            rows.append(decompose(meta, prior, gt, q, old.pop((group, seed, enc)), grip))
        print("FRAME", group, seed, flush=True)
    assert not old
    write(out / "by_seed.csv", rows)
    curves_data = curves(frames, prior, probes, renderer)
    write(out / "curves.csv", curves_data)
    summarize(rows, curves_data, out)
    print(
        "COMPLETE",
        len(rows),
        len(curves_data),
        max(abs(col(rows, "pp_delta"))),
        max(abs(col(rows, "closure"))),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    dest = parser.parse_args().output
    dest.mkdir(exist_ok=False)
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        device="cpu",
        kit_args="--/persistent/isaac/asset_root/cloud=" + str(single.ROOT.parent.parent / "official"),
    ).app
    try:
        run(dest)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()
