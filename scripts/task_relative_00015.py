"""Initialize and check the task-relative bridge Actor on archived pre-action states."""

from pathlib import Path
import numpy as np
import torch
from bridge_exploration import write

ROOT = Path.home() / ".cache/pose_while_inserting/joint-ppo"
BASE = ROOT / "oracle-bridge-plug-action-alignment-v1"
OUT = ROOT / "oracle-bridge-task-relative18-v1"
INIT_SEED = 180051
AXES = ("x", "y", "z", "rx", "ry", "rz")


def initialize():
    from scipy.spatial.transform import Rotation
    from oracle_00015 import assembly
    from pose_while_inserting import joint_ppo as p
    from pose_while_inserting.bridge_00015 import assembly_cost, pose_progress
    from pose_while_inserting.blind_00015 import AlignmentReward
    from pose_while_inserting.candidate_00015 import cad_triangles
    from pose_while_inserting.ppo_env import Task

    path = OUT / "round_00.pt"
    if path.exists() or (OUT / "joint.pt").exists():
        raise FileExistsError(path)
    source = BASE / path.name
    state = torch.load(source, map_location="cpu", weights_only=True)
    assert (
        state["round"] == 0
        and state["action_profile"] == "plug-centric"
        and state["reward_config"]["profile"] == "joint-alignment"
    )
    assert not any(state[k]["state"] for k in ("joint_optimizer", "value_optimizer"))
    cfg = p.Config(**state["config"])
    old = p.Actor(cfg, True, state["actor_observation_profile"]).eval()
    old.load_state_dict(state["actor"])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(INIT_SEED)
        model = p.Actor(cfg, True, p.Actor.TASK_PROFILE).eval()
        torch.nn.init.orthogonal_(model.head[-1].weight, gain=0.01)
        torch.nn.init.zeros_(model.head[-1].bias)
    torch.testing.assert_close(model.log_std, state["actor"]["log_std"])
    assert abs(model.log_std.exp()[0].item() - 0.15) < 1.0e-7
    reward = AlignmentReward(cad_triangles("plug"), cad_triangles("socket"), "cuda:0", Task())
    np.testing.assert_array_equal(reward.goal, np.eye(4))
    rows = []
    geom_max = 0.0
    for file in sorted((BASE / "eval10").glob("eval_*.npz")):
        with np.load(file) as ar:
            if "action" not in ar:
                continue
            n = len(ar["action"])
            np.testing.assert_array_equal(ar["previous_action"][1:], ar["executed_tcp_action"])
            np.testing.assert_allclose(np.tanh(ar["pre"]), ar["policy_action"], atol=1.0e-7)
            low = torch.from_numpy(
                np.column_stack(
                    [ar[k][:-1] for k in ("arm_q", "tcp_in_fixture", "opening_m", "previous_action")]
                )
            ).float()
            ref = torch.from_numpy(ar["reference_error"][:-1]).float()
            h = torch.from_numpy(ar["label_pose"][:-1]).float()
            x = model.policy_input(None, low, h, ref)
            true = assembly(ar["label_T_F_TCP"].astype(float), ar["label_pose"].astype(float))
            rotvec = Rotation.from_matrix(true[:, :3, :3]).as_rotvec()
            scale = model.plug_scale.numpy()
            encoded = np.c_[true[:n, :3, 3], rotvec[:n]] / scale
            geom_max = max(geom_max, np.max(abs(encoded - x[:, :6].numpy())))
            np.testing.assert_allclose(x[:, :6], encoded, atol=0.002, rtol=0)
            assert x.shape == (n, 18)
            torch.testing.assert_close(x[:, 6:12], ref)
            torch.testing.assert_close(x[:, 12:], low[:, 15:21])
            neg = h.clone()
            neg[:, 3:] *= -1
            torch.testing.assert_close(model.policy_input(torch.randn(n, 128), low, neg, ref), x)
            for axis in range(6):
                for sign in (-1, 1):
                    tcp = torch.zeros(1, 7)
                    tcp[:, 3] = 1.0
                    hand = tcp.clone()
                    if axis < 3:
                        hand[:, axis] = sign * float(scale[axis])
                    else:
                        v = np.eye(3)[axis - 3] * sign * scale[axis]
                        hand[0, 3:] = torch.tensor(np.roll(Rotation.from_rotvec(v).as_quat(), 1))
                    np.testing.assert_allclose(
                        model.plug_error(tcp, hand), np.eye(6)[axis : axis + 1] * sign, atol=2e-5
                    )
            for t in np.linspace(0, n - 1, 8, dtype=int):
                g = reward.geometry(true[t])
                high = g["penetration_m"] > reward.cfg.interpen_thresh_m
                prev = float(ar["previous_score"][t])
                if not high:
                    np.testing.assert_allclose(prev, 0.01 * reward.apply_sapu(g)["dense_reward"], atol=0.0003)
                for axis, name in enumerate(AXES):
                    value = true[t, axis, 3] if axis < 3 else rotvec[t, axis - 3]
                    delta = min(abs(value) / 2, 1e-5 if axis < 3 else np.deg2rad(0.02))
                    if delta < 1e-12:
                        continue
                    for direction in (-1, 1):
                        increment = -direction * np.sign(value) * delta
                        moved = true[t].copy()
                        if axis < 3:
                            moved[axis, 3] += increment
                        else:
                            rv = rotvec[t].copy()
                            rv[axis - 3] += increment
                            moved[:3, :3] = Rotation.from_rotvec(rv).as_matrix()
                        reward.prev_sapu_dense_reward = prev / 0.01
                        obj = reward.apply_sapu(reward.geometry(moved))
                        sdf = 0.01 * obj["dense_reward"] - prev
                        valid = not high and obj["sapu_branch"] == "weight"
                        pose = pose_progress(assembly_cost(true[t]), assembly_cost(moved), not valid)
                        assert not valid or direction * pose.sum() > -1.0e-12
                        rows.append(
                            dict(
                                seed=int(ar["seed"]),
                                action=t + 1,
                                axis=name,
                                toward=direction == 1,
                                delta=delta,
                                valid=valid,
                                sdf=sdf,
                                axial=pose[0],
                                lateral=pose[1],
                                rotation=pose[2],
                                total=sdf + pose.sum(),
                            )
                        )
    OUT.mkdir(exist_ok=True)
    write(OUT / "reward_geometry_pairs.csv", rows)
    print("INPUT_CHECK", geom_max, "CAD_PAIR_ROWS", len(rows), flush=True)
    state.update(
        actor=model.state_dict(),
        actor_observation_profile=model.TASK_PROFILE,
        actor_init_seed=INIT_SEED,
        experiment=OUT.name,
        source=str(source),
    )
    torch.save(state, path)
    (OUT / "joint.pt").symlink_to(path.name)


def initialize_no_tactile():
    """Project the precision Actor onto the last 47 inputs; preserve the saved training RNGs."""
    from pose_while_inserting import joint_ppo as p

    source = BASE / "round_00.pt"
    state = torch.load(source, map_location="cpu", weights_only=True)
    assert state["round"] == state["cumulative_actions"] == 0
    assert state["actor_observation_profile"] == "precision"
    assert not any(state[k]["state"] for k in ("joint_optimizer", "value_optimizer"))
    cfg = p.Config(**state["config"])
    original = p.Actor(cfg, True, "precision").eval()
    original.load_state_dict(state["actor"])
    actor = p.Actor(cfg, True, p.Actor.NO_TACTILE_PROFILE).eval()
    weights = dict(state["actor"])
    weights["head.0.weight"] = weights["head.0.weight"][:, 128:175].clone()
    actor.load_state_dict(weights, strict=True)
    with np.load(BASE / "feedback-response-v1/actor_response.npz") as f:
        z, low, pose, ref = [torch.as_tensor(f[k], dtype=torch.float32) for k in ("z", "low", "pose", "ref")]
    with np.load(BASE / "action_round_01.npz") as f:
        pre = torch.as_tensor(f["pre"][:len(z)], dtype=torch.float32)
    encoded = actor.policy_input(z, low, pose, ref)
    assert encoded.shape == (len(z), 47)
    torch.testing.assert_close(encoded, original.policy_input(z, low, pose, ref)[:, 128:], atol=0, rtol=0)
    zero = torch.zeros_like(z)
    mean, expected = actor(z, low, pose, ref), original(zero, low, pose, ref)
    torch.testing.assert_close(mean, actor(zero, low, pose, ref), atol=0, rtol=0)
    diffs = {}
    for label, actual, target in (
        ("mean", mean, expected), ("action", mean.tanh(), expected.tanh()),
        ("logprob", actor.logprob(mean, pre), original.logprob(expected, pre)),
        ("log_std", actor.log_std, original.log_std),
    ):
        torch.testing.assert_close(actual, target, rtol=0, atol=2e-6)
        diffs[label] = (actual - target).abs().max().item()
    state.update(actor_observation_profile=actor.observation_profile, actor=actor.state_dict(),
                 source=str(source), experiment=OUT.name)
    path = OUT / "round_00.pt"
    if path.exists() or (OUT / "joint.pt").exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    restored = torch.load(tmp, weights_only=True, map_location="cpu")
    actor.load_state_dict(restored["actor"])
    tmp.replace(path)
    (OUT / "joint.pt").symlink_to(path.name)
    print("ZERO_Z_EQUIVALENCE", len(z), diffs, flush=True)


def feedback(initial_only=False):
    from pose_while_inserting import joint_ppo as p
    from feedback_00015 import SCALE, hand_for_assembly_error

    records = []
    pairs = []
    with np.load(BASE / "feedback-response-v1/actor_response.npz") as f:
        data = {
            k: f[k]
            for k in (
                "low",
                "z",
                "pose",
                "ref",
                "seed",
                "t",
                "error_mm_deg",
                "gaussian_mean",
                "jac_action",
                "deterministic_command",
            )
        }
        low, z, pose, ref = [torch.tensor(data[k], dtype=torch.float32) for k in ("low", "z", "pose", "ref")]
        for profile, root, iteration in (
            ("baseline0", BASE, 0), ("baseline5", BASE, 5), ("baseline10", BASE, 10),
            ("initial", OUT, 0), ("round05", OUT, 5), ("final", OUT, 10),
        ):
            if initial_only and root == OUT and iteration:
                continue
            s = torch.load(root / f"round_{iteration:02}.pt", map_location="cpu", weights_only=True)
            model = (
                p.Actor(p.Config(**s["config"]), True, s["actor_observation_profile"])
                .eval()
                .requires_grad_(False)
            )
            model.load_state_dict(s["actor"])
            with torch.no_grad():
                encoded = model.policy_input(z, low, pose, ref)
                true_command = model(z, low, pose, ref).tanh().numpy() * SCALE
            if profile == "baseline10":
                np.testing.assert_allclose(true_command, data["deterministic_command"], rtol=0, atol=0.0001)
                jac = data["jac_action"]
                archive = f
            else:
                error = torch.tensor(data["error_mm_deg"], dtype=torch.float32, requires_grad=True)
                units = error.new_tensor([0.15, 0.15, 0.2, 0.25, 0.25, 0.25])
                if model.observation_profile == model.TASK_PROFILE:
                    assert encoded.shape == (1785, 18)
                    base_error = encoded[:, :6] * units
                    np.testing.assert_allclose(base_error.numpy(), data["error_mm_deg"], atol=5e-5)
                    error = base_error.clone().requires_grad_(True)

                def command(err):
                    if model.observation_profile == model.TASK_PROFILE:
                        normalized = encoded[:, :6] + (err - base_error) / units
                        mu = model.head(torch.cat((normalized, encoded[:, 6:]), dim=1))
                    else:
                        mu = model(z, low, hand_for_assembly_error(low[:, 7:14], err), ref)
                    return mu.tanh() * torch.from_numpy(SCALE)

                out = command(error)
                np.testing.assert_allclose(out.detach().numpy(), true_command, atol=.004, rtol=1e-5)
                jac = np.stack(
                    [
                        torch.autograd.grad(out[:, i].sum(), error, retain_graph=i < 5)[0].numpy()
                        for i in range(6)
                    ],
                    axis=1,
                )
                archive = dict(
                    seed=data["seed"],
                    action=data["t"] + 1,
                    jac_action=jac,
                    deterministic_command=true_command,
                )
            for axis in (0, 1, 3, 4, 5):
                for size in (0.05, 0.15, 0.30) if axis < 3 else (0.10, 0.25, 0.50):
                    key = f"commands_{AXES[axis]}_{size:g}"
                    if profile != "baseline10":
                        cmd = []
                        for sign in (-1, 1):
                            modified = error.detach().clone()
                            modified[:, axis] = sign * size
                            cmd.append(command(modified).detach().numpy())
                        archive[key] = np.stack(cmd)
                    neg, pos = archive[key][:, :, axis]
                    eps = 1 if axis < 3 else 0.001
                    pairs.append(
                        dict(
                            profile=profile,
                            axis=AXES[axis],
                            offset=size,
                            n=len(neg),
                            neg_mean=neg.mean(),
                            pos_mean=pos.mean(),
                            bias=((pos + neg) / 2).mean(),
                            half_swing=((neg - pos) / 2).mean(),
                            switched=(neg * pos < 0).sum(),
                            correcting=((neg > 0) & (pos < 0)).sum(),
                            resolved=((neg > eps) & (pos < -eps)).sum(),
                        )
                    )
            if profile != "baseline10":
                np.savez_compressed(OUT / f"feedback_{profile}.npz", **archive)
            sigma = model.log_std.clamp(-5, 1).exp().detach().numpy()
            mean = model(z, low, pose, ref).detach().numpy()
            for i, axis in enumerate(AXES):
                for j, key in enumerate(AXES):
                    records.append(
                        dict(
                            profile=profile,
                            output=axis,
                            input=key,
                            mean=jac[:, i, j].mean(),
                            p05=np.percentile(jac[:, i, j], 5),
                            p95=np.percentile(jac[:, i, j], 95),
                            abs_mean=abs(jac[:, i, j]).mean(),
                            command_mean=true_command[:, i].mean(),
                            abs_command_mean=abs(true_command[:, i]).mean(),
                            mean_rms_to_sigma=np.sqrt(np.mean(mean[:, i] ** 2)) / sigma[i],
                            xy_magnitude_um=np.linalg.norm(true_command[:, :2], axis=1).mean(),
                            rotation_magnitude_deg=np.linalg.norm(true_command[:, 3:], axis=1).mean(),
                        )
                    )
    write(OUT / "feedback_pairs.csv", pairs)
    write(OUT / "feedback_jacobian.csv", records)


def physical_results(baseline_eval05=None):
    import csv
    from scipy.spatial.transform import Rotation
    from bridge_exploration import alignment_outcomes
    from oracle_00015 import assembly
    from feedback_00015 import rot, SCALE

    rows = []
    group_rows = []
    alignment_outcomes(OUT)
    evaluations = [("baseline10", BASE / "eval10"), ("round05", OUT / "eval05"), ("final", OUT / "eval10")]
    if baseline_eval05 is not None:
        evaluations.append(("baseline5", baseline_eval05))
    for profile, directory in evaluations:
        for row in csv.DictReader((directory / "evaluation.csv").open()):
            seed = int(row["seed"])
            summary = dict(profile=profile, seed=seed, handoff=row["handoff"], reason=row["reason"])
            group_rows.append(summary)
            if row["handoff"] != "True":
                continue
            with np.load(directory / f"eval_{seed}.npz") as f:
                ground = assembly(f["label_T_F_TCP"].astype(float), f["label_pose"].astype(float))
                xyz = ground[:, :3, 3] * 1e6
                rotations = Rotation.from_matrix(ground[:, :3, :3])
                raw = f["policy_action"] * SCALE
                np.testing.assert_allclose(np.tanh(f["pre"]), f["policy_action"], atol=2e-7)
                np.testing.assert_array_equal(f["previous_action"][1:], f["executed_tcp_action"])
                goal = f["tcp_target_F"].astype(float)
                h = f["label_pose"][:-1].astype(float)
                xyz_goal = (goal[:, :3] + rot(goal).apply(h[:, :3])) * 1e6
                rg = rot(goal) * rot(h)
                xy0 = np.linalg.norm(xyz[:-1, :2], axis=1)
                r0 = rotations[:-1].magnitude() * 180 / np.pi

                def metrics(pos, orient):
                    return np.c_[
                        xy0 - np.linalg.norm(pos[:, :2], axis=1),
                        r0 - orient.magnitude() * 180 / np.pi,
                        pos[:, 2] - xyz[:-1, 2],
                    ]

                first = np.flatnonzero(abs(xyz[:-1, 2]) < 200)
                first = int(first[0]) if len(first) else len(raw)
                stages = dict(
                    raw=metrics(
                        xyz[:-1] + raw[:, :3], Rotation.from_rotvec(raw[:, 3:], degrees=True) * rotations[:-1]
                    ),
                    target=metrics(xyz_goal, rg),
                    actual=metrics(xyz[1:], rotations[1:]),
                )
                strict = (
                    (np.abs(xyz[1:, 2]) < 200)
                    & (np.linalg.norm(xyz[1:, :2], axis=1) < 150)
                    & (rotations[1:].magnitude() < np.deg2rad(0.25))
                )
                loose = (
                    (xyz[:, 2] > -200)
                    & (xyz[:, 2] < 800)
                    & (np.linalg.norm(xyz[:, :2], axis=1) < 180)
                    & (rotations.magnitude() < np.deg2rad(0.3))
                )
                inside = np.flatnonzero(loose)
                substep_ok = np.array(
                    [
                        bool(mask & (1 << bit))
                        for mask, count in zip(f["alignment_tick_mask"], f["substeps"])
                        for bit in reversed(range(int(count)))
                    ]
                )
                entered = np.flatnonzero(substep_ok)
                summary.update(
                    first_safe_region_tick=int(entered[0] + 1) if len(entered) else None,
                    exit_after_award=bool(f["left_alignment"].any()),
                    award_action=int(f["alignment_step"][-1]),
                    first_success_action=int(f["first_success_step"][-1]),
                    n=len(raw),
                    initial_aligned=int(f["initial_aligned"][0]),
                    first_region_frame=int(inside[0]) if len(inside) else None,
                    later_out=int(len(inside) > 0 and (~loose[inside[0] :]).any()),
                    award=int(f["first_joint_alignment_reward"].sum()),
                    success=int(f["success_event"].sum()),
                    strict_frames=int(strict.sum()),
                    end_xy_um=np.linalg.norm(xyz[-1, :2]),
                    end_z_um=xyz[-1, 2],
                    end_rot_deg=rotations[-1].magnitude() * 180 / np.pi,
                    first_band_action=first + 1 if first < len(raw) else None,
                    net_peak_N=f["net_N"].max(),
                )
                for i in range(len(raw)):
                    rec = dict(
                        profile=profile,
                        seed=seed,
                        action=i + 1,
                        before_first_axial=i < first,
                        z_um=xyz[i, 2],
                        xy_um=xy0[i],
                        rot_deg=r0[i],
                        alpha=f["action_alpha"][i],
                    )
                    for stage, vals in stages.items():
                        xy, angle, dz = vals[i]
                        rec.update(
                            {
                                stage + "_xy_um": xy,
                                stage + "_rot_deg": angle,
                                stage + "_z_um": dz,
                                stage + "_xy_in": int(xy > 1),
                                stage + "_rot_in": int(angle > 0.001),
                                stage + "_both": int(xy > 1 and angle > 0.001),
                            }
                        )
                    rows.append(rec)
    write(OUT / "eval_motion.csv", rows)
    write(OUT / "eval_outcomes.csv", group_rows)


def optimization(partial=False):
    import ast, csv

    rows = []
    groups = []
    for profile, root in (("baseline10", BASE), ("final", OUT)):
        file = "completed_updates_from_log.csv" if partial and root == OUT else "updates.csv"
        if partial and root == OUT:
            profile = "partial18"
        for r in csv.DictReader((root / file).open()):
            j = int(r["round"])
            mb = ast.literal_eval(r["minibatch_policy"])
            applied = [v for v in mb if "actor_grad_norm" in v]
            g = ast.literal_eval(r["advantage_credit"])
            with np.load(root / f"action_round_{j:02}.npz") as a:
                mean = a["old_mean"]
                noise = a["pre"] - mean
                np.testing.assert_allclose(np.tanh(a["pre"]), a["policy_action"], atol=2e-7)
                rms = lambda x: float(np.sqrt(np.mean(x * x)))
                assert len(mean) == int(r["actions"])
                mean_rms, noise_rms = rms(mean), rms(noise)
                xy = np.linalg.norm(800 * np.tanh(mean[:, :2]), axis=1).mean()
                rotation = np.linalg.norm(0.5 * np.tanh(mean[:, 3:]), axis=1).mean()
            row = {
                k: r[k]
                for k in (
                    "actions",
                    "joint_samples",
                    "joint_steps",
                    "critic_updates",
                    "effective_actor_epochs",
                    "critic_ev_before",
                    "critic_ev_after",
                    "critic_mse_after",
                    "kl_stop",
                    "precise_success",
                    "alignment_events",
                    "full_max_logp_error",
                    "d_encoder",
                    "d_decoder",
                    "total_reward",
                    "collect_s",
                    "update_s",
                    "successful_segment_actor_samples",
                    "sample_reuse_counts",
                )
            }
            rows.append(
                dict(
                    profile=profile,
                    round=j,
                    **row,
                    mean_rms=mean_rms,
                    noise_rms=noise_rms,
                    mean_xy_um=xy,
                    mean_rot_deg=rotation,
                    sigma=mb[0]["std"],
                    log_std=np.log(mb[0]["std"]).tolist(),
                    kl_mean=np.average([v["kl"] for v in applied], weights=[v["n"] for v in applied]),
                    clip_fraction=np.average(
                        [v["clip_fraction"] for v in applied], weights=[v["n"] for v in applied]
                    ),
                    clipped_steps=sum(v["actor_grad_norm"] > 1 for v in applied),
                    success_adv_rms=g["success_direct"]["rms"],
                    raw_adv_rms=g["raw"]["rms"],
                    grad_success_other=r["actor_gradient_norm_sums_success_other"],
                )
            )
            for k, v in ast.literal_eval(r["bridge_groups"]).items():
                groups.append(
                    dict(
                        profile=profile,
                        round=j,
                        group=k,
                        **{
                            s: v.get(s, 0) for s in ("actions", "handoffs", "ended", "success", "safety_ends")
                        },
                    )
                )
    write(OUT / "optimization_compare.csv", rows)
    write(OUT / "group_compare.csv", groups)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["init", "partial", "results"], default="init", nargs="?")
    parser.add_argument("--no-tactile47", action="store_true")
    args = parser.parse_args()
    stage = args.stage
    if args.no_tactile47:
        OUT = ROOT / "oracle-bridge-no-tactile47-v1"
        OUT.mkdir(exist_ok=True)
        if stage == "partial":
            parser.error("partial applies only to the interrupted 18D run")
    interrupted = ROOT / "oracle-bridge-task-relative18-interrupted5-v1"
    if stage == "partial" and interrupted.exists():
        print("Archived interrupted run:", interrupted)
        print((interrupted / "group_compare.csv").read_text(), end="")
        raise SystemExit(0)
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True, kit_args=f"--/persistent/isaac/asset_root/cloud={ROOT.parent / 'official'}"
    ).app
    if stage == "init":
        with torch.no_grad():
            if args.no_tactile47:
                initialize_no_tactile()
            else:
                initialize()
    else:
        if stage == "partial":
            import ast

            with (OUT / "train.log").open() as stream:
                completed = [
                    ast.literal_eval(line.removeprefix("FAST_UPDATE "))
                    for line in stream
                    if line.startswith("FAST_UPDATE ")
                ]
            write(OUT / "completed_updates_from_log.csv", completed)
            feedback(initial_only=True)
            optimization(partial=True)
        else:
            feedback()
            physical_results(OUT / "baseline175_eval05" if args.no_tactile47 else None)
            optimization()
    app.close()
