"""Paired original-hole evaluation with a locked training prior or one tactile localization."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from frozen_adaptation import ROOT, SOURCE, digest, load_manifest
from tracking_near_plane_audit import vector, write
from tracking_relocalization import POINTS, POSE
from tracking_reject_once import load
import tracking_relocalize_once as once

OUT = ROOT / "fixed-grasp-prior-ablation-v1"
CAL = OUT / "calibration.json"
TRAIN = ROOT / "2400001/gt"
SEEDS = list(range(1972000, 1972016))
MODES = {
    "fixed_prior": ["--privileged-actor", "--pose-update-mode", "fixed_prior"],
    "tactile_initial_hold": ["--privileged-actor", "--pose-update-mode", "tactile_initial_hold"],
}


def surface():
    x = np.load(POINTS)["xyz_mm"]
    assert x.shape == (16384, 3)
    return x


def errors(h, g, cad):
    from grasp_prior_hybrid import error
    from feedback_00015 import rot

    d = error(h, g)
    add = np.linalg.norm(rot(h).apply(cad) - rot(g).apply(cad) + d[:3], axis=1).mean()
    return dict(mm=np.linalg.norm(d[:3]), deg=np.linalg.norm(d[3:]), ADD_mm=add)


def calibrate():
    from grasp_prior_hybrid import mean_pose, error

    data = {}
    files = {}
    cad = surface()
    resets = TRAIN / "resets.json"
    legal = {r["seed"] for r in json.loads(resets.read_text()) if r["status"] == "handoff"}
    for number in range(31, 41):
        path = TRAIN / f"action_round_{number:02d}.npz"
        with np.load(path) as d:
            idx = d["slot_seed_action_physics"]
            assert idx.shape[1] == 4 and (d["control_pose_source"] == "gt").all()
            first = np.flatnonzero(idx[:, 2] == 0)
            assert (d["pose_status"][first] == "ok").all()
            poses = d["label_pose"].astype(float)
            files[str(path)] = dict(sha256=digest(path), first=len(first))
            for i in first:
                slot, seed, _, tick = map(int, idx[i])
                assert seed in legal and seed not in SEEDS and np.isfinite(poses[i]).all()
                if seed in data:
                    np.testing.assert_array_equal(data[seed][1], poses[i])
                    continue
                data[seed] = (dict(seed=seed, round=number, row=i, slot=slot, tick=tick), poses[i])
    hs = np.stack([h for _, h in data.values()])
    cal = mean_pose(hs)
    signed = np.array([error(h, cal) for h in hs])
    rows = [
        dict(info, **vector("hand", h, POSE), **vector("delta", d), **errors(cal, h, cad))
        for (info, h), d in zip(data.values(), signed)
    ]
    stats = {}
    for k in ("mm", "deg", "ADD_mm"):
        x = [r[k] for r in rows]
        stats[k] = dict(
            mean=np.mean(x), median=np.median(x), p90=np.percentile(x, 90), p95=np.percentile(x, 95), max=np.max(x)
        )
    meta = dict(
        source=str(TRAIN),
        files=files,
        resets_sha256=digest(resets),
        cad_sha256=digest(POINTS),
        count=len(rows),
        order="TCP xyz (m), wxyz",
        pose=cal.tolist(),
        rule="one action index 0 per handoff seed, translation mean and intrinsic rotation mean",
        std_mm_deg=vector("std", signed.std(0)),
        error=stats,
    )
    OUT.mkdir(exist_ok=False)
    write(OUT / "training.csv", rows)
    CAL.write_text(json.dumps(meta, indent=2) + "\n")
    (OUT / "calibration.sha256").write_text(digest(CAL) + "\n")
    print(meta["count"], meta["pose"], meta["std_mm_deg"], stats, flush=True)


def locked_pose():
    assert digest(CAL) == (OUT / "calibration.sha256").read_text().strip()
    return json.loads(CAL.read_text())["pose"]


CONTROLS = {"fixed_prior": "fixed_prior", "tactile_initial_hold": "predicted"}


def check():
    from unittest.mock import patch
    import torch
    from frozen_pose_source import poses

    prior = locked_pose()
    a = load(once.BASE, 1971436)
    with once.frozen_source() as (j, models, renderer, m):
        enc, dec = models["encoder"], models["decoder"]
        calls = []
        hook = dec.register_forward_hook(lambda *_: calls.append(1))
        checks = {}
        try:
            for mode in MODES:
                fixed = mode == "fixed_prior"
                d = {
                    k: a[k]
                    for k in ("observed", "joint_position_m", "reference_m", "valid", "available", "opening_m")
                }
                if not fixed:
                    d.update({k: a[k] for k in ("initial_ids", "initial_pose", "initial_mask")})
                d.update(images=torch.from_numpy(a["rgb"]), low=poses(a)[0].cuda())
                pose = j.as_tensor([prior], "cuda") if fixed else None
                cache = {}
                counts = []
                for t in range(2):
                    detail = {}
                    calls.clear()
                    with patch.object(renderer, "render_contact", wraps=renderer.render_contact) as render:
                        result, status = j.advance(
                            renderer,
                            enc,
                            dec,
                            d,
                            t,
                            pose,
                            cache,
                            enc.cfg.history,
                            details=detail,
                            hold=not fixed,
                            fixed=fixed,
                        )
                    assert status == "ok" and t in cache and "memory" in detail
                    assert len(calls) == detail.get("decoder_calls", 0) == (0 if fixed or t else 2)
                    counts.append(len(calls))
                    if fixed or t:
                        assert result is pose
                        render.assert_called_once()
                        for x, key in zip(
                            render.call_args.args[1:], ("joint_position_m", "reference_m", "valid"), strict=True
                        ):
                            np.testing.assert_array_equal(x, d[key][t])
                    else:
                        normal = {}
                        original, ok = j.advance(
                            renderer, enc, dec, d, t, None, {}, enc.cfg.history, details=normal
                        )
                        assert ok == "ok" and normal["id"] == detail["id"] == int(a["init_id"])
                        checks["init_repeat_max_abs"] = float((original - result).abs().max())
                        torch.testing.assert_close(original, result, atol=1e-8, rtol=0)
                        np.testing.assert_allclose(result[0].cpu(), a["online_pose"][0], atol=1e-8, rtol=0)
                    pose = result
                checks[mode] = counts
        finally:
            hook.remove()
    manifest = dict(
        source=str(SOURCE),
        source_sha256=m["source_sha256"],
        setup=m["source_setup"],
        common=m["common"],
        modes=MODES,
        controls=CONTROLS,
        seeds=SEEDS,
        order=[[k, s] for k in MODES for s in SEEDS],
        max_actions=255,
        max_attempts_per_entry=1,
        calibration_sha256=digest(CAL),
        fixed_pose=prior,
        decoder_calls_check=checks,
        frozen_state_verified=True,
    )
    with (OUT / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)
    print(checks, flush=True)


METRICS = ("mm", "deg", "ADD_mm")
FINAL = (
    "lateral_mm",
    "abs_axial_mm",
    "axial_mm",
    "angle_deg",
    "depth_mm",
    "first_inserted",
    "retention",
    "net_N",
    "lip_N",
)
MEANS = (
    *FINAL,
    "init_inference_ms",
    "post_init_ms",
    "inference_ms",
    "gt_peak_mm",
    "gt_peak_deg",
    "gt_mean_mm",
    "gt_mean_deg",
    "gt_terminal_mm",
    "gt_terminal_deg",
    *(f"{stage}_{k}" for stage in ("first", "mean", "last") for k in METRICS),
)


def read_rows(root=OUT, seeds=SEEDS, controls=CONTROLS):
    result = {}
    for mode, source in controls.items():
        seen = once.started(mode, root, seeds)
        assert set(seen) == set(seeds), "All attempts must be accounted for"
        for folder in set(seen.values()):
            table = folder / "evaluation.csv"
            if not table.exists():
                continue
            with table.open() as f:
                for r in csv.DictReader(f):
                    seed = int(r["seed"])
                    assert folder == seen[seed] and (mode, seed) not in result
                    assert Path(r["checkpoint"]) == SOURCE and r["control_pose_source"] == source
                    assert r["pose_update_mode"] == mode and r["frozen_state_verified"] == "True"
                    assert (
                        r["actor_observation_profile"] == "task-relative-18"
                        and r["action_profile"] == "plug-centric"
                    )
                    assert r["reward_profile"] == "inserted-at-horizon" and r["success_terminal"] == "True"
                    assert r.get("relocalize_near_once") != "True" and r.get("reject_near_once") != "True"
                    result[mode, seed] = dict(r, directory=str(folder))
    return result


def trajectory(actor, row, a, cad, prior):
    from tracking_necessity import motion

    n, mode = row["steps"], row["mode"]
    fixed = mode in ("fixed_prior", "gt_initial_hold")
    assert n == len(a["action"]) <= 255 and len(a["pose_status"]) == n + 1
    assert str(a["reason"]) == row["reason"] and not json.loads(str(a["reset_boundary"]))["initial_inserted"]
    assert "rejected" not in a and "relocalization" not in a
    calls = a["decoder_calls"]
    assert not calls[1:].any() and sum(calls) == int(row["decoder_calls"])
    assert np.isnan(a["pose_candidate"][1:]).all()
    if fixed:
        assert not calls.any() and int(a["init_id"]) == -1 and "initial_ids" not in a
        assert np.isnan(a["pose_candidate"]).all()
    row.update(
        last_status=a["pose_status"][-1],
        opening_m=a["opening_m"][0],
        **vector("hand_m", a["label_pose"][0], POSE),
        **vector("plug_F_mm", once.initial(a), POSE),
    )
    if not n:
        return []
    h = a["online_pose"][0]
    if fixed:
        np.testing.assert_array_equal(h, prior if mode == "fixed_prior" else a["label_pose"][0])
        assert (a["pose_source"][:n] == mode).all()
    else:
        assert calls[0] == 2 and a["pose_source"][0] == "initialization"
        assert (a["pose_source"][1:n] == "hold").all()
        np.testing.assert_array_equal(h, a["pose_candidate"][0])
    assert (a["online_pose"][:n] == h).all() and np.isnan(a["online_pose"][n]).all()
    assert a["terminated"][-1] and not a["terminated"][:-1].any() and a["next_value"][-1] == 0
    assert not a["truncated"].any()
    np.testing.assert_allclose(np.tanh(a["pre"]), a["policy_action"], atol=2e-7, rtol=0)
    hit = np.flatnonzero(a["inserted"])
    assert row["success"] == bool(n == 255 and a["natural_last"][-1] and a["inserted"][-1])
    for k in ("lip_N", "net_N"):
        np.testing.assert_allclose(float(row[k]), a[k].max())
    row.update(
        **motion(a["label_pose"][n], a["label_pose"][0], "gt_terminal"),
        input_max_diff=once.check_control(actor, a, row["control_pose_source"]),
        init_id=int(a["init_id"]),
        **vector("estimate_m", h, POSE),
        abs_axial_mm=abs(float(row["axial_mm"])),
        depth_mm=1000 * a["edge_min_depth_m"][-1],
        first_inserted=int(hit[0]) + 1 if hit.size else None,
        inserted_count=len(hit),
        retention=len(hit) / (n - hit[0]) if hit.size else None,
        losses=int(np.count_nonzero(a["inserted"][:-1] & ~a["inserted"][1:])),
        inserted_through_end=bool(hit.size and a["inserted"][hit[0] :].all()),
    )
    frames = []
    for i in range(n):
        g = a["label_pose"][i]
        frames.append(
            dict(
                seed=row["seed"],
                mode=mode,
                action=i + 1,
                source=a["pose_source"][i],
                tick=a["physics_step"][i],
                **errors(h, g, cad),
                **motion(g, a["label_pose"][0], "gt"),
                inference_ms=a["forward_ms"][i] - a["sense_ms"][i],
                inserted_after=a["inserted"][i],
                depth_after_mm=a["edge_min_depth_m"][i] * 1000,
                net_N=a["net_N"][i],
                lip_N=a["lip_N"][i],
            )
        )
    for k in METRICS:
        row["first_" + k] = frames[0][k]
        row["last_" + k] = frames[-1][k]
        row["mean_" + k] = np.mean([r[k] for r in frames])
    for k in ("mm", "deg"):
        x = [r["gt_" + k] for r in frames]
        row["gt_peak_" + k] = max(x)
        row["gt_mean_" + k] = np.mean(x)
    ms = [r["inference_ms"] for r in frames]
    row.update(init_inference_ms=ms[0], inference_ms=np.mean(ms), post_init_ms=np.mean(ms[1:]) if n > 1 else None)
    return frames


def pair(seed, rows, a, b):
    from tracking_necessity import first_change, motion
    from tracking_near_plane_audit import change

    x, y = rows
    r = dict(
        seed=seed, fixed=x["reason"], tactile=y["reason"], success_delta=int(y["success"]) - int(x["success"])
    )
    if a is None or b is None:
        return r
    r.update(
        **motion(b["label_pose"][0], a["label_pose"][0], "hand"),
        hand_equal=np.array_equal(a["label_pose"][0], b["label_pose"][0]),
        fixture_equal=np.array_equal(once.initial(a), once.initial(b)),
        opening_delta_um=1e6 * (b["opening_m"][0] - a["opening_m"][0]),
    )
    delta = change(once.initial(b), once.initial(a))  # reset_boundary translations already in mm
    r.update(fixture_mm=np.linalg.norm(delta[:3]), fixture_deg=np.rad2deg(np.linalg.norm(delta[3:])))
    for k in ("policy_action", "executed_tcp_action"):
        if min(x["steps"], y["steps"]):
            t = first_change(a[k], b[k])
            r[k + "_first_diff"] = None if t is None else t + 1
    for k in MEANS:
        if x.get(k) is not None and y.get(k) is not None:
            r["delta_" + k] = float(y[k]) - float(x[k])
    return r


def report(actor):
    from collections import Counter

    records = read_rows()
    prior = np.asarray(locked_pose(), np.float32).astype(float)
    assert digest(POINTS) == json.loads(CAL.read_text())["cad_sha256"]
    cad = surface()
    rows, frames, matched, pairs = [], [], [], []
    for seed in SEEDS:
        archives = {}
        for mode in MODES:
            row = records.get((mode, seed), dict(steps=0, reason="interrupted"))
            why = row["reason"]
            row.update(
                mode=mode,
                seed=seed,
                steps=int(row["steps"]),
                success=why == "success",
                legal=row.get("physical_handoff") == "True",
                estimator_failure=why.startswith(("illegal_", "initial_", "missing_image", "invalid_")),
            )
            if row["legal"]:
                a = archives[mode] = load(Path(row["directory"]), seed)
                frames.extend(trajectory(actor, row, a, cad, prior))
                # The recorded B handoff supplies BOTH estimates' evaluation target, even if A reset differed.
                if mode == "tactile_initial_hold" and row["steps"]:
                    result = dict(seed=seed, source=row["directory"])
                    baseline = errors(prior, a["label_pose"][0], cad)
                    for k in METRICS:
                        result["fixed_" + k] = baseline[k]
                        result["tactile_" + k] = row["first_" + k]
                        result["delta_" + k] = row["first_" + k] - baseline[k]
                    matched.append(result)
            rows.append(row)
        pairs.append(pair(seed, rows[-2:], *(archives.get(k) for k in MODES)))
    summary = []
    for mode in MODES:
        v = [r for r in rows if r["mode"] == mode]
        counts = Counter(r["reason"] for r in v)
        s = dict(
            mode=mode,
            attempts=len(v),
            legal=sum(r["legal"] for r in v),
            success=counts["success"],
            reasons=json.dumps(counts),
            estimator_failure=sum(r["estimator_failure"] for r in v),
            actions=sum(r["steps"] for r in v),
            held_to_end=sum(r.get("inserted_through_end", False) for r in v),
        )
        for k in MEANS:
            values = [float(r[k]) for r in v if r["legal"] and r.get(k) is not None]
            s[k] = np.mean(values) if values else None
            s[k + "_n"] = len(values)
        summary.append(s)
    for name, table in (
        ("evaluation", rows),
        ("frames", frames),
        ("paired", pairs),
        ("same_frame", matched),
        ("summary", summary),
    ):
        write(OUT / (name + ".csv"), table)
    contrasts = []
    for name, table, keys in (("B_first_frame", matched, METRICS), ("paired", pairs, MEANS)):
        for k in keys:
            key = "delta_" + k
            z = np.array([r[key] for r in table if key in r])
            if len(z):
                contrasts.append(
                    dict(
                        sample=name,
                        metric=k,
                        n=len(z),
                        mean_tactile_minus_fixed=z.mean(),
                        median_tactile_minus_fixed=np.median(z),
                        tactile_lower=sum(z < 0),
                        tie=sum(z == 0),
                        tactile_higher=sum(z > 0),
                    )
                )
    write(OUT / "contrasts.csv", contrasts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("calibrate", "check", "evaluate", "report"))
    stage = parser.parse_args().stage
    if stage == "calibrate":
        return calibrate()
    if stage != "check":
        m = json.loads((OUT / "manifest.json").read_text())
        assert m["calibration_sha256"] == digest(CAL) and m["fixed_pose"] == locked_pose()
        assert m["controls"] == CONTROLS and m["source_sha256"] == load_manifest()["source_sha256"]
        if stage == "evaluate":
            return once.run_serial(OUT, MODES, SEEDS, CONTROLS)
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        enable_cameras=True,
        device="cuda",
        kit_args="--/persistent/isaac/asset_root/cloud=" + str(ROOT.parent.parent / "official"),
    ).app
    try:
        if stage == "check":
            check()
        else:
            with once.frozen_source() as (_, models, _, _):
                report(models["actor"])
        print("VERIFIED", stage, flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
