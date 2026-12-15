"""Frozen original-hole grasp X evaluation. Only 'evaluate' can invoke physical resets."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

import fixed_grasp_prior as base
from frozen_adaptation import ROOT, SOURCE, digest, load_manifest
from tracking_near_plane_audit import vector, write
from tracking_reject_once import load
import tracking_relocalize_once as once

OUT = ROOT / "grasp-x-generalization-v1"
PIN = "c6ca76903292189d16eec433e0c668ad552949d341a005dbafaf58dedb9f2eec"
OFFSETS = {"zero": 0, "minus": -1, "plus": 1}
GT = "gt_initial_hold"
METHODS = {**base.CONTROLS, GT: GT}
MODES = {
    f"{group}/{mode}": ["--privileged-actor", "--pose-update-mode", mode, "--grasp-x-offset-mm", str(dx)]
    for group, dx in OFFSETS.items()
    for mode in METHODS
}
CONTROLS = {key: METHODS[key.split("/")[1]] for key in MODES}


def plan():
    import torch
    from pose_while_inserting.ppo_env import AssemblyEnv, Task, GRIP_Z
    from tracking_necessity import unused
    from frozen_pose_source import poses

    seeds, files, excluded = unused(1973000, 8)
    cfg = Task()
    samples = {}
    for seed in seeds:
        # Independent check against the original placement and near-hole sampling order.
        rng = np.random.default_rng(seed)
        x, z, angle = (
            rng.uniform(-0.09, 0.09) * 0.001,
            0.007 + rng.uniform(-0.18, 0.18) * 0.001,
            math.radians(rng.uniform(-0.08, 0.08)),
        )
        xy = rng.uniform(-cfg.near_xy_m, cfg.near_xy_m, 2)
        rv = rng.uniform(-cfg.near_rot_rad, cfg.near_rot_rad, 3)
        for dx in OFFSETS.values():
            test = np.random.default_rng(seed)
            assert AssemblyEnv.grasp_placement(test, dx) == ((x + dx * 0.001, 0.0, z), angle)
            np.testing.assert_array_equal(test.uniform(-cfg.near_xy_m, cfg.near_xy_m, 2), xy)
            np.testing.assert_array_equal(test.uniform(-cfg.near_rot_rad, cfg.near_rot_rad, 3), rv)
        samples[seed] = dict(x_m=x, z_m=z, ry_rad=angle, xy_mm=(xy * 1000).tolist(), rotvec_rad=rv.tolist())
    with once.frozen_source() as (j, models, renderer, m):
        a = load(once.BASE, 1971436)
        enc, dec = models["encoder"], models["decoder"]
        d = {k: a[k] for k in ("joint_position_m", "reference_m", "valid", "available", "opening_m")}
        d.update(images=torch.from_numpy(a["rgb"]), low=poses(a)[0].cuda())
        h = j.as_tensor(a["label_pose"][:1], "cuda").clone()
        calls = []
        hook = dec.register_forward_hook(lambda *_: calls.append(1))
        cache = {}
        try:
            for i in (0, 1):
                value, status = j.advance(renderer, enc, dec, d, i, h, cache, enc.cfg.history, fixed=True)
                assert status == "ok" and value is h and not calls and i in cache
                np.testing.assert_array_equal(value[0].cpu(), a["label_pose"][0])
        finally:
            hook.remove()
    meta = dict(
        source=str(SOURCE),
        source_sha256=m["source_sha256"],
        setup=m["source_setup"],
        common=m["common"],
        modes=MODES,
        controls=CONTROLS,
        seeds=seeds,
        order=[[k, s] for k in MODES for s in seeds],
        offsets_mm=OFFSETS,
        samples=samples,
        grip_z_m=GRIP_Z,
        gap_m=cfg.near_gap_m,
        seed_records=files,
        excluded=excluded,
        max_attempts_per_entry=1,
        max_actions=255,
        calibration=str(base.CAL),
        calibration_sha256=PIN,
        fixed_pose=base.locked_pose(),
        frozen_state_verified=True,
    )
    OUT.mkdir(exist_ok=False)
    path = OUT / "manifest.json"
    path.write_text(json.dumps(meta, indent=2) + "\n")
    (OUT / "manifest.sha256").write_text(digest(path) + "\n")
    print("LOCKED", seeds, len(meta["order"]), flush=True)


A, B, C = METHODS


def signed(h, g, cad):
    x = (h[0] - g[0]) * 1000
    return dict(x_mm=x, abs_x_mm=abs(x), **base.errors(h, g, cad))


def same_frame(row, a, prior, cad):
    """Match the executed tactile localization, not a new retrieval on the other arm's trajectory."""
    g = a["label_pose"][0].astype(float)
    ids = a.get("initial_ids", np.empty(0, int))
    rough = final = None
    if len(ids):
        costs = a["initial_cost"]
        assert np.isfinite(costs).all() and np.all(np.diff(costs) >= 0)
        rough = a["initial_pose"][0].astype(float)
        row.update(top8_ids=ids.tolist(), top8_costs=costs.tolist(), coarse_id=int(ids[0]))
    if row["steps"]:
        final = a["online_pose"][0]
        assert row["init_id"] in ids
        row["refined_id"] = row["init_id"]
        row["refined_start_rank"] = 1 + int(np.flatnonzero(ids == row["init_id"])[0])
    out = []
    for label, pose in (("prior", prior), ("coarse", rough), ("refined", final), ("gt", g)):
        r = dict(
            seed=row["seed"],
            dx=row["dx"],
            stage=label,
            available=pose is not None,
            coarse_id=row.get("coarse_id"),
            refined_id=row.get("refined_id"),
            top8=row.get("top8_ids"),
        )
        if pose is not None:
            r.update(**vector("pose", pose, base.POSE), cad_x_mm=1000 * pose[0], **signed(pose, g, cad))
        if label == "refined" and pose is not None:
            # Separate refining the eventual winner from switching IDs during ranking.
            start = a["initial_pose"][row["refined_start_rank"] - 1].astype(float)
            for k, v in signed(start, g, cad).items():
                r["winner_start_" + k] = v
                r["winner_change_" + k] = r[k] - v
        out.append(r)
    return out


def handoff(row, a, meta):
    import torch
    from isaaclab.utils.math import quat_apply

    b = json.loads(str(a["reset_boundary"]))
    plan = meta["samples"][str(row["seed"])]
    np.testing.assert_array_equal(b["sample_xy_mm"], plan["xy_mm"])
    np.testing.assert_array_equal(b["sample_rotvec_rad"], plan["rotvec_rad"])
    # Reconstruct the protected reference point with the simulator's float32 quaternion convention.
    hand = torch.as_tensor(a["label_pose"], dtype=torch.float32, device="cuda")
    v = hand.new_tensor([[0, 0, meta["grip_z_m"]]]).expand(len(hand), -1)
    points = ((hand[:, :3] + quat_apply(hand[:, 3:], v)) * 1000).cpu().numpy()
    grip = points[0]
    np.testing.assert_allclose(grip, b["handoff_point_mm"], atol=3e-5, rtol=0)
    row.update(
        grip_peak_mm=np.linalg.norm(points - grip, axis=1).max(), grip_end_mm=np.linalg.norm(points[-1] - grip)
    )
    axes = "xyz"
    row.update(
        **vector("point_mm", b["handoff_point_mm"], axes),
        **vector("cad_mm", a["label_pose"][0, :3].astype(float) * 1000, axes),
        **vector("rim_mm", b["xy_mm"], "xy"),
        **vector("rim_rot_deg", b["rotvec_deg"], axes),
        gap_mm=b["clearance_to_rim_mm"],
        **vector("finger_N", b["finger_pair_normal_N"], "LR"),
    )


def avg(rows, keys):
    out = {}
    for k in keys:
        x = [float(r[k]) for r in rows if r.get(k) not in (None, "")]
        out[k] = np.mean(x) if x else None
        out[k + "_n"] = len(x)
    return out


def summaries(rows, same):
    from collections import Counter

    systems = []
    stages = []
    for dx in OFFSETS.values():
        for mode in METHODS:
            trials = [r for r in rows if r["mode"] == mode and r["dx"] == dx]
            reasons = Counter(r["reason"] for r in trials)
            valid = [r for r in trials if r["legal"]]
            acted = [r for r in valid if r["steps"]]
            systems.append(
                dict(
                    dx=dx,
                    mode=mode,
                    attempts=len(trials),
                    legal=len(valid),
                    acted=len(acted),
                    success=reasons["success"],
                    reset_failed=reasons["reset_failed"],
                    estimator_failure=sum(r["estimator_failure"] for r in trials),
                    slip=reasons["grasp_slip"],
                    collision=reasons["hand_socket"],
                    overload=reasons["overload"],
                    horizon=reasons["horizon"],
                    reasons=json.dumps(reasons),
                    steps=sum(r["steps"] for r in trials),
                    held=sum(r["inserted_through_end"] for r in acted),
                    **avg(acted, (*base.MEANS, "first_x_mm", "first_abs_x_mm", "losses", "grip_peak_mm")),
                    **avg(
                        valid,
                        (
                            "stable_mm_x",
                            "point_mm_x",
                            "cad_mm_x",
                            "opening_m",
                            "finger_N_L",
                            "finger_N_R",
                            "gap_mm",
                            "delta_point_mm_x",
                            "delta_cad_mm_x",
                            "delta_stable_mm_x",
                        ),
                    ),
                )
            )
        for stage in ("prior", "coarse", "refined", "gt"):
            group = [r for r in same if r["dx"] == dx and r["stage"] == stage and r["available"]]
            stages.append(
                dict(
                    dx=dx,
                    stage=stage,
                    n=len(group),
                    **avg(group, ("x_mm", "abs_x_mm", *base.METRICS)),
                    correct_vs_zero=sum(r.get("correct_vs_zero", False) for r in group),
                    **avg(group, ("cad_x_mm", "shift_vs_zero_mm")),
                )
            )
    write(OUT / "summary.csv", systems)
    write(OUT / "localization_summary.csv", stages)
    for r in systems:
        print(r["dx"], r["mode"], r["reasons"], flush=True)


def report(actor, meta):
    from itertools import combinations
    from grasp_prior_hybrid import error
    from tracking_necessity import first_change
    from tracking_near_plane_audit import change

    prior = np.array(meta["fixed_pose"], np.float32).astype(float)
    assert digest(base.POINTS) == json.loads(base.CAL.read_text())["cad_sha256"]
    cad = base.surface()
    rows, frames, same, pairs = [], [], [], []
    for group, dx in OFFSETS.items():
        records = base.read_rows(OUT / group, meta["seeds"], METHODS)
        for seed in meta["seeds"]:
            plan = meta["samples"][str(seed)]
            states = {}
            for mode in METHODS:
                r = records.get((mode, seed), dict(steps=0, reason="interrupted"))
                why = r["reason"]
                r.update(
                    seed=seed,
                    mode=mode,
                    dx=dx,
                    steps=int(r["steps"]),
                    success=why == "success",
                    legal=r.get("physical_handoff") == "True",
                    set_x_mm=1000 * plan["x_m"] + dx,
                    estimator_failure=why.startswith(("illegal_", "initial_", "missing_image", "invalid_")),
                )
                rows.append(r)
                if why == "interrupted":
                    continue
                info = json.loads(r["grasp_record"])
                assert info["offset_mm"] == dx
                np.testing.assert_array_equal(info["placement"][0], [plan["x_m"] + 0.001 * dx, 0.0, plan["z_m"]])
                assert info["placement"][1] == plan["ry_rad"]
                if "stable_hand" in info:
                    r.update(
                        **vector("stable_mm", info["stable_point_mm"], "xyz"),
                        **vector("stable_hand", info["stable_hand"], base.POSE),
                    )
                if not r["legal"]:
                    continue
                a = load(Path(r["directory"]), seed)
                handoff(r, a, meta)
                fr = base.trajectory(actor, r, a, cad, prior)
                for t in fr:
                    t["dx"] = dx
                frames.extend(fr)
                if r["steps"]:
                    x = (a["online_pose"][0, 0] - a["label_pose"][0, 0]) * 1000
                    r.update(first_x_mm=x, first_abs_x_mm=abs(x))
                if mode == B:
                    same.extend(same_frame(r, a, prior, cad))
                states[mode] = (r, a)
            for left, right in combinations(METHODS, 2):
                u, v = [next(r for r in rows[-3:] if r["mode"] == k) for k in (left, right)]
                pair = dict(
                    dx=dx,
                    seed=seed,
                    left=left,
                    right=right,
                    reason_left=u["reason"],
                    reason_right=v["reason"],
                    success_delta=int(v["success"]) - int(u["success"]),
                    both_legal=u["legal"] and v["legal"],
                )
                if pair["both_legal"]:
                    a, b = states[left][1], states[right][1]
                    delta = change(once.initial(b), once.initial(a))
                    diff = error(b["label_pose"][0].astype(float), a["label_pose"][0].astype(float))
                    pair.update(
                        hand_mm=np.linalg.norm(diff[:3]),
                        hand_deg=np.linalg.norm(diff[3:]),
                        fixture_mm=np.linalg.norm(delta[:3]),
                        fixture_deg=np.rad2deg(np.linalg.norm(delta[3:])),
                        opening_um=1e6 * (v["opening_m"] - u["opening_m"]),
                        exact=bool(
                            np.array_equal(a["label_pose"][0], b["label_pose"][0])
                            and np.array_equal(once.initial(a), once.initial(b))
                            and u["opening_m"] == v["opening_m"]
                        ),
                    )
                    if min(u["steps"], v["steps"]):
                        pair["first_action_diff_index"] = first_change(a["policy_action"], b["policy_action"])
                pairs.append(pair)
    zero = {(r["mode"], r["seed"]): r for r in rows if r["dx"] == 0}
    for r in rows:
        z = zero[r["mode"], r["seed"]]
        for key in ("point_mm", "cad_mm", "stable_mm"):
            for axis in "xyz":
                k = key + "_" + axis
                if k in r and k in z:
                    r["delta_" + k] = r[k] - z[k]
        if r["legal"] and z["legal"]:

            def pose(row):
                return np.array([row["hand_m_" + k] for k in base.POSE])

            r.update(**vector("delta_tcp_mm_deg", error(pose(r), pose(z))))
    index = {(r["seed"], r["dx"], r["stage"]): r for r in same if r["available"]}
    for (seed, dx, stage), r in index.items():
        zero_stage = index.get((seed, 0, stage))
        if dx and zero_stage:
            r["shift_vs_zero_mm"] = r["cad_x_mm"] - zero_stage["cad_x_mm"]
            gt_shift = index[seed, dx, "gt"]["cad_x_mm"] - index[seed, 0, "gt"]["cad_x_mm"]
            r["correct_vs_zero"] = bool(gt_shift * r["shift_vs_zero_mm"] > 0)
        for ref in ("prior", "coarse"):
            if (seed, dx, ref) in index:
                for k in ("abs_x_mm", *base.METRICS):
                    r[f"delta_vs_{ref}_{k}"] = r[k] - index[seed, dx, ref][k]
    for name, table in (("evaluation", rows), ("frames", frames), ("same_frame", same), ("paired", pairs)):
        write(OUT / (name + ".csv"), table)
    summaries(rows, same)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("check", "evaluate", "report"))
    stage = parser.parse_args().stage
    assert digest(base.CAL) == PIN
    if stage != "check":
        path = OUT / "manifest.json"
        assert digest(path) == (OUT / "manifest.sha256").read_text().strip()
        m = json.loads(path.read_text())
        assert m["controls"] == CONTROLS and m["modes"] == MODES and m["fixed_pose"] == base.locked_pose()
        assert m["source_sha256"] == load_manifest()["source_sha256"] and len(set(m["seeds"])) == 8
        if stage == "evaluate":
            return once.run_serial(OUT, MODES, m["seeds"], CONTROLS)
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        enable_cameras=True,
        device="cuda",
        kit_args="--/persistent/isaac/asset_root/cloud=" + str(ROOT.parent.parent / "official"),
    ).app
    try:
        if stage == "check":
            plan()
        else:
            with once.frozen_source() as (_, models, _, _):
                report(models["actor"], m)
        print("VERIFIED", stage, flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
