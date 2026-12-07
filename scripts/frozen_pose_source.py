"""Paired physical outcomes and same-frame pose-source counterfactuals for the frozen 18D Actor."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from bridge_exploration import write
from feedback_00015 import rot

ROOT = Path.home() / ".cache/pose_while_inserting/joint-ppo/oracle-bridge-task-relative18-v1"
SEEDS = (36081, 36086, 36082, 36083, 36085, 36087, 36084, 36090)
AXES = ("x", "y", "z", "rx", "ry", "rz")


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def xyz_rot(tcp, hand):
    r = rot(tcp)
    return (tcp[..., :3] + r.apply(hand[..., :3])) * 1000, r * rot(hand)


def columns(key, values):
    return {f"{key}_{axis}": float(v) for axis, v in zip(AXES, values)}


def poses(f):
    n = len(f["tcp_in_fixture"])
    low = np.column_stack([f[k] for k in ("arm_q", "tcp_in_fixture", "opening_m", "previous_action")])
    return torch.tensor(low[:n], dtype=torch.float32), torch.tensor(f["reference_error"], dtype=torch.float32)


def policy(actor, low, ref, h):
    # This profile uses only the assembled pose error, reference error and previous TCP action.
    device = actor.log_std.device
    hand = torch.as_tensor(h, dtype=torch.float32, device=device)
    low, ref = low.to(device), ref.to(device)
    # Match single-slot quaternion normalization and dense layers used online.
    inputs = torch.cat(
        [actor.policy_input(None, l, p, r) for l, p, r in zip(low.split(1), hand.split(1), ref.split(1))]
    )
    return inputs.cpu().numpy(), torch.cat([actor.head(x) for x in inputs.split(1)]).cpu().numpy()


def mapping(action, arm, pbase, rbase):
    from scipy.spatial.transform import Rotation
    from pose_while_inserting.plug_action import ACTION_M, ACTION_RAD, plug_to_tcp

    tcp, alpha = plug_to_tcp(action, arm)
    return tcp, alpha, pbase + ACTION_M * tcp[:3], Rotation.from_rotvec(ACTION_RAD * tcp[3:]) * rbase


def replay(actor, f, source, seed):
    from scipy.spatial.transform import Rotation
    from pose_while_inserting.ppo_env import Task, ACTION_M, ACTION_RAD

    low, ref = poses(f)
    a = f["policy_action"]
    n = len(a)
    h = f["online_pose"][:n]
    gt = f["label_pose"][:n]
    enc, mu = policy(actor, low[:n], ref[:n], h)
    genc, gmu = policy(actor, low[:n], ref[:n], gt)
    np.testing.assert_allclose(mu, f["pre"], atol=3e-5, rtol=1e-6)
    np.testing.assert_allclose(np.tanh(f["pre"]), a, atol=2e-7)
    np.testing.assert_array_equal(f["previous_action"][1:], f["executed_tcp_action"])
    np.testing.assert_allclose(
        actor.logprob(
            torch.tensor(mu, device=actor.log_std.device), torch.tensor(f["pre"], device=actor.log_std.device)
        )
        .cpu()
        .numpy(),
        f["logp"],
        atol=5e-5,
    )
    if "actor_input" in f:
        np.testing.assert_allclose(enc, f["actor_input"], atol=5e-5)
        np.testing.assert_array_equal(f["frame_control_pose_source"][:n], np.repeat(source, n))
        np.testing.assert_array_equal(f["frame_control_pose_source"][n:], ["unused"])
    if source == "gt":
        np.testing.assert_array_equal(h, gt)
    else:
        assert int(f["init_id"]) in f["initial_ids"] and 0 < len(f["initial_ids"]) <= 8
        assert np.any(np.abs(enc[:, :6] - genc[:, :6]) > 1e-5)
    tcp = f["tcp_in_fixture"].astype(float)
    true_xyz, true_r = xyz_rot(tcp, f["label_pose"].astype(float))
    rows = []
    cmd_gt = np.tanh(gmu)
    for i in range(n):
        hr = h[i].astype(float)
        tr = gt[i].astype(float)
        pr, orient = xyz_rot(tcp[i], hr)
        dp = (hr[:3] - tr[:3]) * 1000
        dr = (rot(hr) * rot(tr).inv()).as_rotvec(degrees=True)
        base_p = tcp[i, :3] + ref[i, :3].numpy() * Task.carry_m
        base_r = Rotation.from_rotvec(ref[i, 3:].numpy() * Task.carry_rad) * rot(tcp[i])
        arm, gt_arm = base_r.apply(hr[:3]), base_r.apply(tr[:3])
        ex, alpha, target, target_r = mapping(a[i], arm, base_p, base_r)
        _, _, gold, gold_r = mapping(cmd_gt[i], gt_arm, base_p, base_r)
        _, _, mixed, mixed_r = mapping(a[i], gt_arm, base_p, base_r)
        np.testing.assert_allclose(arm, f["command_lever_F"][i], atol=8e-8)
        np.testing.assert_allclose(ex, f["executed_tcp_action"][i], atol=4e-6)
        np.testing.assert_allclose(alpha, f["action_alpha"][i], atol=4e-6)
        np.testing.assert_allclose(target, f["tcp_target_F"][i, :3], atol=1e-7)
        assert (target_r * rot(f["tcp_target_F"][i]).inv()).magnitude() < 1e-6

        def decreases(cmd):
            xy = np.linalg.norm(true_xyz[i, :2]) - np.linalg.norm(true_xyz[i, :2] + 1000 * ACTION_M * cmd[:2])
            ang = true_r[i].magnitude() - (Rotation.from_rotvec(ACTION_RAD * cmd[3:]) * true_r[i]).magnitude()
            return xy * 1000, np.rad2deg(ang)

        xy, angle = decreases(a[i])
        gx, ga = decreases(cmd_gt[i])
        mx = 1000 * (np.linalg.norm(true_xyz[i, :2]) - np.linalg.norm(true_xyz[i + 1, :2]))
        ma = np.rad2deg(true_r[i].magnitude() - true_r[i + 1].magnitude())
        assembly_bias = pr - true_xyz[i]
        row = dict(
            source=source,
            seed=seed,
            frame=i,
            pose_valid=True,
            trans_mm=np.linalg.norm(dp),
            rot_deg=np.linalg.norm(dr),
            **columns("pose_error_TCP_mm_deg", np.r_[dp, dr]),
            **columns("assembly_input_bias", enc[i, :6] - genc[i, :6]),
            **columns(
                "assembly_bias_F_mm_deg",
                np.r_[assembly_bias, (orient * true_r[i].inv()).as_rotvec(degrees=True)],
            ),
            **columns("gaussian_mean_difference", mu[i] - gmu[i]),
            **columns(
                "tcp_target_delta_mm_deg",
                np.r_[1000 * (target - gold), (target_r * gold_r.inv()).as_rotvec(degrees=True)],
            ),
            mean_delta_l2=np.linalg.norm(mu[i] - gmu[i]),
            target_delta_um=1e6 * np.linalg.norm(target - gold),
            target_delta_deg=np.rad2deg((target_r * gold_r.inv()).magnitude()),
            lever_only_um=1e6 * np.linalg.norm(target - mixed),
            lever_only_deg=np.rad2deg((target_r * mixed_r.inv()).magnitude()),
            xy_bias_mm=np.linalg.norm(assembly_bias[:2]),
            z_bias_mm=assembly_bias[2],
            command_xy_in_um=xy,
            command_rot_in_deg=angle,
            gt_cf_xy_in_um=gx,
            gt_cf_rot_in_deg=ga,
            actual_xy_in_um=mx,
            actual_rot_in_deg=ma,
            actual_both=bool(mx > 1 and ma > 0.001),
            command_both=bool(xy > 1 and angle > 0.001),
            gt_cf_both=bool(gx > 1 and ga > 0.001),
            actual_z_mm=true_xyz[i + 1, 2] - true_xyz[i, 2],
        )
        if i:

            def flips(c):
                tol = np.array([1 / 800] * 3 + [0.001 / 0.5] * 3)
                return int(np.sum((c[i] * c[i - 1] < 0) & (np.minimum(abs(c[i]), abs(c[i - 1])) > tol)))

            row.update(
                estimate_step_mm=1000 * np.linalg.norm(h[i, :3] - h[i - 1, :3]),
                estimate_step_deg=np.rad2deg((rot(h[i]) * rot(h[i - 1]).inv()).magnitude()),
                translation_error_step_mm=np.linalg.norm(dp - (h[i - 1, :3] - gt[i - 1, :3]) * 1000),
                rotation_error_step_deg=np.rad2deg(
                    (
                        (rot(h[i]) * rot(gt[i]).inv()) * (rot(h[i - 1]) * rot(gt[i - 1]).inv()).inv()
                    ).magnitude()
                ),
                command_flips=flips(a),
                gt_cf_flips=flips(cmd_gt),
            )
        rows.append(row)
    return rows


def on_gt_trajectories(folder, weights):
    """Run the same causal estimator on the archived observations of the short GT episodes."""
    from pose_while_inserting import joint_ppo as p
    from pose_while_inserting.sequence_pose import advance

    device = "cuda"
    _, enc, dec = p.load_model(p.DIRECTORY, "stability_temporal_best.pt", device)
    for module, key in ((enc, "encoder"), (dec, "decoder")):
        module.load_state_dict(weights[key])
        module.eval().requires_grad_(False)
    renderer = p.CandidateRenderer(device)
    with np.load(Path(p.__file__).with_name("data") / "inhand_00015.npz") as f:
        library = f["poses"]
    rows = []
    for seed in SEEDS:
        with np.load(folder / "gt" / f"eval_{seed}.npz") as g:
            if "label_pose" not in g:
                continue
            n = len(g["action"])
            data = {
                k: g[k]
                for k in ("observed", "reference_m", "available", "valid", "joint_position_m", "opening_m")
            }
            data.update(images=torch.from_numpy(g["rgb"]), low=poses(g)[0].to(device))
            results = p.retrieve_top8(
                renderer,
                library,
                data["observed"][0],
                data["joint_position_m"][0],
                data["reference_m"][0],
                data["valid"][0],
                data["available"][0],
            )
            data.update(
                initial_ids=results["index"],
                initial_pose=library[results["index"]],
                initial_mask=results["candidate_mask"],
            )
            truth, features, prior = g["label_pose"], {}, None
            for t in range(n):
                prior, status = advance(renderer, enc, dec, data, t, prior, features, enc.cfg.history)
                row = dict(seed=seed, frame=t, status=status)
                rows.append(row)
                if status != "ok":
                    break
                h = prior[0].cpu().numpy()
                dp = (h[:3] - truth[t, :3]) * 1000
                dr = (rot(h) * rot(truth[t]).inv()).as_rotvec(degrees=True)
                row.update(
                    trans_mm=np.linalg.norm(dp),
                    rot_deg=np.linalg.norm(dr),
                    **columns("pose_error_TCP_mm_deg", np.r_[dp, dr]),
                )
    write(folder / "estimator_on_gt_observations.csv", rows)


def run(pilot):
    from pose_while_inserting import joint_ppo as p

    folder = ROOT / "perception-ablation"
    seeds = SEEDS
    if pilot:
        folder /= "pilot"
        seeds = (36086, 36084)
    ckpt = ROOT / "round_10.pt"
    weights = torch.load(ckpt, map_location="cpu", weights_only=True)
    actor = (
        p.Actor(p.Config(**weights["config"]), True, p.Actor.TASK_PROFILE).cuda().eval().requires_grad_(False)
    )
    actor.load_state_dict(weights["actor"])
    frames, episodes, paired = [], [], []
    for source in ("gt", "predicted"):
        directory = folder / source
        records = table(directory / "evaluation.csv")
        assert [int(x["seed"]) for x in records] == list(seeds)
        for record in records:
            seed = int(record["seed"])
            assert Path(record["checkpoint"]) == ckpt and record["control_pose_source"] == source
            with np.load(directory / f"eval_{seed}.npz") as f:
                assert str(f["control_pose_source"]) == source
                summary = dict(
                    source=source,
                    seed=seed,
                    physical_handoff=record["physical_handoff"],
                    handoff=record["handoff"],
                    actions=int(record["steps"]),
                    reason=record["reason"],
                    success=record["reason"] == "success",
                    reset_error=record["reset_error"],
                )
                episodes.append(summary)
                if "tcp_in_fixture" not in f:
                    continue
                n = int(record["steps"])
                xyz, r = xyz_rot(f["tcp_in_fixture"].astype(float), f["label_pose"].astype(float))
                failures = [j for j, x in enumerate(f["pose_status"]) if x not in ("ok", "terminal")]
                first = np.flatnonzero(abs(xyz[:, 2]) < 0.20)
                summary.update(
                    init_id=int(f["init_id"]),
                    loss_frame=failures[0] if failures else None,
                    first_axial_frame=int(first[0]) if len(first) else None,
                    init_z_mm=xyz[0, 2],
                    init_xy_mm=np.linalg.norm(xyz[0, :2]),
                    init_deg=np.rad2deg(r[0].magnitude()),
                    end_z_mm=xyz[-1, 2],
                    end_xy_mm=np.linalg.norm(xyz[-1, :2]),
                    end_deg=np.rad2deg(r[-1].magnitude()),
                )
                if source == "predicted" and int(f["init_id"]) >= 0:
                    selected = np.flatnonzero(f["initial_ids"] == f["init_id"])[0]
                    coarse = f["initial_pose"][selected]
                    truth = f["label_pose"][0]
                    # Test all retrieved poses at the actual first TCP, before either refinement.
                    candidate_xyz, candidate_r = xyz_rot(f["tcp_in_fixture"][0], f["initial_pose"])
                    bias = candidate_xyz - xyz[0]
                    angles = np.rad2deg((candidate_r * r[0].inv()).magnitude())
                    inside = (
                        (np.linalg.norm(bias[:, :2], axis=1) < 0.15)
                        & (abs(bias[:, 2]) < 0.20)
                        & (angles < 0.25)
                    )
                    summary.update(
                        top8_count=len(inside),
                        top8_within_pose_tolerances=int(inside.sum()),
                        coarse_mm=1000 * np.linalg.norm(coarse[:3] - truth[:3]),
                        coarse_deg=np.rad2deg((rot(coarse) * rot(truth).inv()).magnitude()),
                    )
                if n:
                    rows = replay(actor, f, source, seed)
                    frames.extend(rows)
                    summary.update(
                        initial_aligned=bool(f["initial_aligned"][0]),
                        alignment_reward=int(f["first_joint_alignment_reward"].sum()),
                        alignment_step=int(f["alignment_step"][-1]),
                        left_alignment=bool(f["left_alignment"].any()),
                        first_success=int(f["first_success_step"][-1]),
                        net_peak_N=max(f["net_N"]),
                        normal_peak_N=max(f["lip_N"]),
                    )
                for j in failures:
                    frames.append(
                        dict(
                            source=source,
                            seed=seed,
                            frame=j,
                            pose_valid=False,
                            status=str(f["pose_status"][j]),
                        )
                    )
                if source == "gt":
                    with np.load(ROOT / "eval10" / f"eval_{seed}.npz") as old:
                        replay(actor, old, "gt", seed)
                elif source == "predicted":
                    with np.load(folder / "gt" / f"eval_{seed}.npz") as g:
                        if "tcp_in_fixture" not in g:
                            continue
                        gp, gr = xyz_rot(g["tcp_in_fixture"].astype(float), g["label_pose"].astype(float))
                        gt_ticks = g["physics_step"] - g["physics_step"][0]
                    predicted_ticks = f["physics_step"] - f["physics_step"][0]
                    for j in range(min(len(gp), len(xyz))):
                        comparison = dict(
                            seed=seed,
                            frame=j,
                            gt_ticks=gt_ticks[j],
                            predicted_ticks=predicted_ticks[j],
                            **columns(
                                "closed_loop_delta_mm_deg",
                                np.r_[xyz[j] - gp[j], (r[j] * gr[j].inv()).as_rotvec(degrees=True)],
                            ),
                        )
                        if j:
                            pred_motion = r[j] * r[j - 1].inv()
                            gt_motion = gr[j] * gr[j - 1].inv()
                            comparison.update(
                                columns(
                                    "executed_motion_delta_mm_deg",
                                    np.r_[
                                        (xyz[j] - xyz[j - 1]) - (gp[j] - gp[j - 1]),
                                        (pred_motion * gt_motion.inv()).as_rotvec(degrees=True),
                                    ],
                                )
                            )
                        paired.append(comparison)
    if pilot:
        assert all(e["handoff"] == "True" and e["actions"] > 1 for e in episodes)
    write(folder / "pose_frames.csv", frames)
    write(folder / "physical_outcomes.csv", episodes)
    write(folder / "paired_physical_states.csv", paired)
    if not pilot:
        on_gt_trajectories(folder, weights)
    print("VERIFIED", [(e["source"], e["seed"], e["actions"], e["reason"]) for e in episodes], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    with torch.no_grad():
        run(args.pilot)
    app.close()
