"""Oracle-policy diagnostics and initialization for the local PPO benchmark."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path.home() / ".cache/pose_while_inserting/joint-ppo"
OUT = ROOT / "oracle-learning-diagnostic-v1"
SEEDS = range(33081, 33089)


def csvout(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def assembly(tcp, pose):
    from scipy.spatial.transform import Rotation

    local = np.broadcast_to(np.eye(4), (*pose.shape[:-1], 4, 4)).copy()
    local[..., :3, :3] = Rotation.from_quat(pose[..., [4, 5, 6, 3]]).as_matrix()
    local[..., :3, 3] = pose[..., :3]
    return tcp @ local


def reward_check():
    from scipy.spatial.transform import Rotation
    from pose_while_inserting.candidate_00015 import cad_triangles
    from pose_while_inserting.blind_00015 import ProgressReward
    from pose_while_inserting.ppo_env import Task

    reward = ProgressReward(cad_triangles("plug"), cad_triangles("socket"), "cuda:0", Task())
    paths = [ROOT / "privileged-actor-v1", ROOT / "near-goal-curriculum-v1/pose-ablation-v1"]
    results, details = [], []
    for base in paths:
        for meta in sorted(base.glob("*/evaluation.csv")):
            for row in csv.DictReader(meta.open()):
                seed = int(row["seed"])
                mode = row["pose_ablation"]
                if seed not in SEEDS or mode not in ("privileged_actor", "servo_gt"):
                    continue
                if mode == "privileged_actor":
                    mode = {"nominal-progress-v1": "before", "privileged-actor-v1": "after"}[
                        Path(row["checkpoint"]).parent.name
                    ]
                entry = dict(
                    seed=seed, mode=mode, archive=str(meta), reason=row["reason"], handoff=row["handoff"]
                )
                results.append(entry)
                if row["handoff"] != "True":
                    entry["reset_error"] = row["reset_error"]
                    continue
                with np.load(meta.parent / f"eval_{seed}.npz") as a:
                    tf = assembly(a["label_T_F_TCP"], a["label_pose"])
                    xyz = tf[:, :3, 3] * 1000
                    angle = np.degrees(Rotation.from_matrix(tf[:, :3, :3]).magnitude())
                    boundary = json.loads(str(a["reset_boundary"]))
                    # This transform was recorded directly at handoff, before the first policy action.
                    t0 = np.eye(4)
                    t0[:3, 3] = np.array(boundary["plug_pos_F_mm"]) / 1000
                    t0[:3, :3] = Rotation.from_quat(np.roll(boundary["plug_quat_F_wxyz"], -1)).as_matrix()
                    raw = reward.geometry(t0)
                    reward.reset()
                    old_weight = reward.apply_sapu(raw)["sapu_weight"]
                    old_g = reward.dense_weight * raw["sdf_reward"]
                    score0 = boundary["initial_score"]
                    np.testing.assert_allclose(old_g * old_weight, score0, atol=3e-5, rtol=0)
                    # Keep the exact stored initial score for bit-level verification of A0.
                    prev0, prev1, prev_normal = score0, old_g, True
                    gains = {
                        k: 0.0
                        for k in (
                            "A0",
                            "A1",
                            "dense0",
                            "dense1",
                            "capture",
                            "success",
                            "pre0",
                            "event0",
                            "post0",
                            "pre1",
                            "event1",
                            "post1",
                            "geom",
                            "weight",
                            "freeze_delta",
                            "recover_delta",
                            "retreat_pos0",
                            "retreat_pos1",
                            "retreat_neg0",
                            "retreat_neg1",
                            "retreat_weight",
                            "retreat_positive_total0",
                            "retreat_positive_total1",
                        )
                    }
                    capture, success = a["first_capture_reward"], a["success_reward"]
                    hit = np.flatnonzero(success)
                    first = int(hit[0]) if len(hit) else len(success)
                    step_rows = zip(
                        a["sdf_reward"],
                        a["penetration_m"],
                        a["sapu_branch"],
                        a["previous_score"],
                        a["reward"],
                        capture,
                        success,
                        strict=True,
                    )
                    for i, (sdf, pen, branch, archive_prev, actual, cap, suc) in enumerate(step_rows):
                        parts = reward.apply_sapu(dict(sdf_reward=sdf, penetration_m=pen))
                        assert parts["sapu_branch"] == branch
                        normal = branch == "weight"
                        weight = parts["sapu_weight"]
                        g = reward.dense_weight * sdf
                        s0 = reward.dense_weight * parts["dense_reward"]
                        s1 = g if normal else prev1
                        d0, d1 = s0 - prev0, s1 - prev1
                        np.testing.assert_allclose(
                            [prev0, d0 + cap + suc], [archive_prev, actual], rtol=0, atol=1e-10
                        )
                        geom = old_weight * (g - old_g) if normal and prev_normal else 0.0
                        dw = g * (weight - old_weight) if normal and prev_normal else 0.0
                        freeze = d0 if not normal else 0.0
                        recovery = d0 if normal and not prev_normal else 0.0
                        np.testing.assert_allclose(
                            geom + dw + freeze + recovery, d0, atol=3e-5 if i == 0 else 1e-10
                        )
                        discount = 0.99**i
                        retreat = xyz[i + 1, 2] > xyz[i, 2]
                        phase = "pre" if i < first else "event" if i == first else "post"
                        terms = dict(
                            A0=d0 + cap + suc,
                            A1=d1 + cap + suc,
                            dense0=d0,
                            dense1=d1,
                            capture=cap,
                            success=suc,
                            geom=geom,
                            weight=dw,
                            freeze_delta=freeze,
                            recover_delta=recovery,
                            retreat_positive_total0=max(d0 + cap + suc, 0) * retreat,
                            retreat_positive_total1=max(d1 + cap + suc, 0) * retreat,
                            retreat_pos0=max(d0, 0) * retreat,
                            retreat_pos1=max(d1, 0) * retreat,
                            retreat_neg0=min(d0, 0) * retreat,
                            retreat_neg1=min(d1, 0) * retreat,
                            retreat_weight=dw * retreat,
                        )
                        terms.update({phase + "0": d0 + cap + suc, phase + "1": d1 + cap + suc})
                        for key, v in terms.items():
                            gains[key] += discount * v
                        details.append(
                            dict(
                                mode=mode,
                                seed=seed,
                                t=i,
                                phase=phase,
                                retreat=int(retreat),
                                raw_g=g,
                                penetration_m=pen,
                                branch=branch,
                                previous_normal=prev_normal,
                                w=weight,
                                delta0=d0,
                                delta1=d1,
                                geometric_term=geom,
                                weight_term=dw,
                                freeze_delta=freeze,
                                recovery_delta=recovery,
                                first_capture=cap,
                                first_success=suc,
                                reward=actual,
                            )
                        )
                        old_g, old_weight, prev0, prev1, prev_normal = g, weight, s0, s1, normal
                    entry.update(
                        steps=len(success),
                        t_success=int(hit[0]) if len(hit) else None,
                        first_success_physics=int(a["first_success_physics"][-1]),
                        initial_score_A0=score0,
                        initial_score_A1=reward.dense_weight * raw["sdf_reward"],
                        initial_z=xyz[0, 2],
                        initial_xy=np.linalg.norm(xyz[0, :2]),
                        initial_angle=angle[0],
                        end_z=xyz[-1, 2],
                        frozen_steps=int(np.sum(a["sapu_branch"] == "hold_previous")),
                        **gains,
                    )
    assert len(results) == 3 * len(SEEDS) and len({(r["mode"], r["seed"]) for r in results}) == len(results)
    csvout("rewards.csv", results)
    csvout("reward_steps.csv", details)


def replay():
    import copy
    from types import SimpleNamespace
    import torch
    from pose_while_inserting import joint_ppo as p

    with np.load(OUT / "batch.npz") as archive:
        a = dict(archive)
    meta = json.loads(str(a.pop("meta")))
    source = Path(meta["source"])
    assert source.resolve() == (ROOT / "nominal-progress-v1/round_05.pt").resolve()
    cfg = p.Config(**meta["config"])
    device = "cuda:0"
    weights = torch.load(source, map_location=device, weights_only=True)
    _, enc, dec = p.load_model(p.DIRECTORY, "stability_temporal_best.pt", device)
    splits = np.r_[0, 1 + np.flatnonzero(a["segment_end"])]
    assert splits[-1] == len(a["action"])
    np.testing.assert_allclose(np.tanh(a["pre"]), a["action"], atol=2e-7)
    T = lambda x: p.as_tensor(x, device)
    old = torch.distributions.Normal(T(a["old_mean"]), T(a["old_log_std"]).exp())
    z, low, pose = map(T, (a["frozen_z"], a["low"], a["label_pose"]))

    def episodes():
        result = []
        for s, e in zip(splits[:-1], splits[1:]):
            assert np.all(a["seed"][s:e] == a["seed"][s]) and np.all(np.diff(a["index"][s:e]) == 1)
            tr = [
                {
                    k: a[k][i]
                    for k in (
                        "pre",
                        "logp",
                        "value",
                        "next_value",
                        "reward",
                        "first_capture_reward",
                        "success_reward",
                        "dense_reward_weighted",
                        "terminated",
                        "truncated",
                        "old_mean",
                        "old_log_std",
                    )
                }
                for i in range(s, e)
            ]
            for i, r in enumerate(tr, s):
                r["frozen_z"] = z[i]
            d = {k: a[k][s:e] for k in ("arm_dq", "label_pose", "label_sdf_m")}
            d["low"] = low[s:e]
            result.append(SimpleNamespace(update_start=0, d=d, transitions=tr))
        return result

    def rng():
        g = np.random.default_rng()
        g.bit_generator.state = meta["rng"]
        return g

    # Same reset-bounded fragment order used by joint_ppo.update, also saved as a row per sample.
    chunks = [(t, min(t + p.BPTT, e)) for s, e in zip(splits[:-1], splits[1:]) for t in range(s, e, p.BPTT)]
    rng().shuffle(chunks)
    mb = np.zeros(len(z), dtype=int)
    seq = np.concatenate([np.arange(s, e) for s, e in chunks])
    assert np.array_equal(np.sort(seq), np.arange(len(z)))
    for j, (s, e) in enumerate(chunks):
        mb[s:e] = 1 + j // (cfg.minibatch // p.BPTT)
    fields = dict(minibatch=mb, order=np.argsort(seq))
    fit = []
    logs = []
    saved_targets = None
    for label, rate in [("B0", cfg.actor_lr), ("B1", 3e-5)]:
        actor, critic = p.Actor(cfg).to(device), p.Critic(cfg).to(device)
        models = enc, dec, actor, critic
        for key, m in zip(("encoder", "decoder", "actor", "critic"), models):
            m.load_state_dict(weights[key])
            m.eval()
        enc.requires_grad_(False)
        dec.requires_grad_(False)
        opt = torch.optim.Adam(
            [
                dict(params=[*enc.parameters(), *dec.parameters()], lr=cfg.perception_lr),
                dict(params=actor.parameters(), lr=cfg.actor_lr),
            ]
        )
        val = torch.optim.Adam(critic.parameters(), lr=cfg.value_lr)
        opt.load_state_dict(copy.deepcopy(weights["joint_optimizer"]))
        val.load_state_dict(copy.deepcopy(weights["value_optimizer"]))
        assert opt.param_groups[1]["lr"] == cfg.actor_lr == 3e-4 and val.param_groups[0]["lr"] == cfg.value_lr
        opt.param_groups[1]["lr"] = rate

        def means():
            with torch.no_grad():
                return torch.cat(
                    [
                        actor(z[s : s + 256], low[s : s + 256], pose[s : s + 256])
                        for s in range(0, len(z), 256)
                    ]
                )

        base = means()
        torch.testing.assert_close(base, old.loc, atol=1e-5, rtol=1e-5)
        eps = episodes()
        res = p.update(
            eps,
            models,
            (opt, val),
            None,
            None,
            1,
            cfg,
            rng(),
            parallel_training=True,
            gradient_probe=False,
            privileged=True,
            target_kl=0.01,
        )
        tr = [r for e in eps for r in e.transitions]
        target = np.array([[r["ret"], r["adv"]] for r in tr])
        if saved_targets is not None:
            np.testing.assert_array_equal(target, saved_targets)
        saved_targets = target
        fields.update(
            raw_gae=target[:, 0] - a["value"],
            advantage=target[:, 1],
            returns=target[:, 0],
            value_difference=cfg.gamma * ~a["terminated"] * a["next_value"] - a["value"],
        )
        fields["td"] = fields["value_difference"] + a["reward"]
        new = means()
        with torch.no_grad():
            kl = torch.distributions.kl_divergence(old, actor.dist(new)).sum(-1)
        fields[label + "_mean"] = new.cpu().numpy()
        for m in res["minibatch_policy"]:
            logs.append(
                dict(branch=label, **m, applied=not res["kl_stop"] or m["minibatch"] < res["kl_stop"])
            )
        # Remaining minibatches only fit the critic and have no pre-step actor KL.
        for j in range(len(res["minibatch_policy"]) + 1, res["minibatches"] + 1):
            logs.append(dict(branch=label, minibatch=j, n=int((mb == j).sum()), applied=False))
        fit.append(
            dict(
                branch=label,
                lr=rate,
                N=len(z),
                used=res["joint_samples"],
                skipped=res["kl_skipped"],
                updates=res["joint_steps"],
                minibatches=res["minibatches"],
                stop=res["kl_stop"],
                full_kl=kl.mean().item(),
                critic_mse=res["critic_mse_after"],
                critic_ev=res["critic_ev_after"],
            )
        )
        checkpoint = {k: weights[k] for k in ("config", "execution_mode", "reward_config")}
        checkpoint.update(
            log_force_only=weights.get("log_force_only", False),
            encoder=enc.state_dict(),
            decoder=dec.state_dict(),
            actor=actor.state_dict(),
            critic=critic.state_dict(),
            joint_optimizer=opt.state_dict(),
            value_optimizer=val.state_dict(),
            source=str(source),
            round=1,
            experiment=OUT.name,
            privileged_actor=True,
            actor_lr=rate,
        )
        torch.save(checkpoint, OUT / (label + ".pt"))
        if label == "B0":
            critic_end = {k: x.detach().cpu().clone() for k, x in critic.state_dict().items()}
        else:
            for k, x in critic.state_dict().items():
                torch.testing.assert_close(x.cpu(), critic_end[k], atol=0, rtol=0)
    csvout("optimization.csv", fit)
    csvout("minibatches.csv", logs)
    summarize_signal(a, fields)
    np.savez_compressed(OUT / "learning_signal.npz", **fields)


def summarize_signal(a, f):
    from scipy.spatial.transform import Rotation
    from pose_while_inserting.sequence_capture import ACTION_M, ACTION_RAD

    plug = assembly(a["label_T_F_TCP"], a["label_pose"])
    nex = assembly(a["next_label_T_F_TCP"], a["next_label_pose"])
    pos = plug[:, :3, 3]
    rot = Rotation.from_matrix(plug[:, :3, :3])
    lever = pos - a["label_T_F_TCP"][:, :3, 3]

    def measure(next_pos, next_rot):
        return np.column_stack(
            (
                1000 * (np.linalg.norm(pos[:, :2], axis=1) - np.linalg.norm(next_pos[:, :2], axis=1)),
                1000 * (pos[:, 2] - next_pos[:, 2]),
                np.degrees(rot.magnitude() - next_rot.magnitude()),
                1000 * (np.abs(pos[:, 0]) - np.abs(next_pos[:, 0])),
                1000 * (np.abs(pos[:, 1]) - np.abs(next_pos[:, 1])),
                1000 * (np.abs(pos[:, 2]) - np.abs(next_pos[:, 2])),
            )
        )

    def command(action):
        dq = Rotation.from_rotvec(ACTION_RAD * action[:, 3:])
        return measure(pos + ACTION_M * action[:, :3] + dq.apply(lever) - lever, dq * rot)

    executed = command(a["action"])
    observed = measure(nex[:, :3, 3], Rotation.from_matrix(nex[:, :3, :3]))
    C = [
        "xy_reduction_mm",
        "insertion_dz_mm",
        "angle_reduction_deg",
        "x_reduction_mm",
        "y_reduction_mm",
        "abs_z_reduction_mm",
    ]
    signal = []
    policies = []
    motions = []
    runs = []
    # Linear decomposition of the existing (unstandardized) GAE on the same masks/bootstraps.
    with np.load(OUT / "batch.npz") as archive:
        cfg = json.loads(str(archive["meta"]))["config"]
    parts = np.column_stack((a["reward"], f["value_difference"]))
    for i in range(len(parts) - 2, -1, -1):
        if not (a["terminated"][i] or a["truncated"][i]):
            assert not a["segment_end"][i]
            parts[i] += cfg["gamma"] * cfg["gae"] * parts[i + 1]
    np.testing.assert_allclose(parts.sum(axis=1), f["raw_gae"], atol=1e-9)
    f["gae_reward_part"], f["gae_value_part"] = parts.T
    keys = ("reward", "value_difference", "td", "raw_gae", "advantage", "gae_reward_part", "gae_value_part")
    values = {**a, **f}
    for kind in ("near_goal", "original_near_hole"):
        source = a["source_type"] == kind
        for axis in (0, 1, 2, 5):
            name = C[axis]
            for direction in (1, -1):
                # Separate what the command requested from the next measured physical motion.
                for tag, mask in [
                    ("actual", direction * observed[:, axis] > 0),
                    (
                        "command_and_actual",
                        (direction * observed[:, axis] > 0) & (direction * executed[:, axis] > 0),
                    ),
                ]:
                    m = source & mask
                    if m.any():
                        signal.append(
                            dict(
                                source=kind,
                                axis=name,
                                sign=direction,
                                criterion=tag,
                                n=int(m.sum()),
                                positive_adv_fraction=np.mean(f["advantage"][m] > 0),
                                **{k: values[k][m].mean() for k in keys},
                            )
                        )
        for label, mean in [("behavior", a["old_mean"]), ("B0", f["B0_mean"]), ("B1", f["B1_mean"])]:
            action = np.tanh(mean)
            pred = command(action)
            for side, choose in [
                ("all", source),
                ("x_pos", source & (pos[:, 0] > 0)),
                ("x_neg", source & (pos[:, 0] < 0)),
                ("y_pos", source & (pos[:, 1] > 0)),
                ("y_neg", source & (pos[:, 1] < 0)),
            ]:
                if not choose.any():
                    continue
                row = dict(source=kind, branch=label, side=side, n=int(choose.sum()))
                for j, k in enumerate(C):
                    row[k] = pred[choose, j].mean()
                    row[k + "_positive"] = np.mean(pred[choose, j] > 0)
                for j in range(6):
                    row[f"mean_{j}"] = mean[choose, j].mean()
                    row[f"action_{j}"] = action[choose, j].mean()
                policies.append(row)
        # Consecutive physical motion within one reset. Three actions suppress isolated sign reversals.
        for behavior, active in [
            ("advance", observed[:, 1] > 0),
            ("withdraw", observed[:, 1] < 0),
            ("correct_xy_and_angle", (observed[:, 0] > 0) & (observed[:, 2] > 0)),
        ]:
            start = None
            for i, ok in enumerate(active & source):
                if ok and start is None:
                    start = i
                if start is not None and (not ok or a["segment_end"][i]):
                    stop = i + int(ok)
                    if stop - start >= 3:
                        span = slice(start, stop)
                        runs.append(
                            dict(
                                source=kind,
                                seed=a["seed"][start],
                                start=a["index"][start],
                                length=stop - start,
                                behavior=behavior,
                                advance_mm=observed[span, 1].sum(),
                                xy_improvement_mm=observed[span, 0].sum(),
                                angular_improvement_deg=observed[span, 2].sum(),
                                **{k: values[k][span].mean() for k in keys},
                            )
                        )
                    start = None
        for t in np.flatnonzero(source):
            motions.append(
                dict(
                    seed=a["seed"][t],
                    t=a["index"][t],
                    **{"actual_" + k: observed[t, j] for j, k in enumerate(C[:3])},
                    **{"command_" + k: executed[t, j] for j, k in enumerate(C[:3])},
                )
            )
    csvout("motion_runs.csv", runs)
    csvout("signal_groups.csv", signal)
    csvout("policy_probe.csv", policies)
    csvout("motions.csv", motions)


def compare_evaluations():
    from scipy.spatial.transform import Rotation

    with (OUT / "rewards.csv").open() as stream:
        (baseline,) = {Path(r["archive"]).parent for r in csv.DictReader(stream) if r["mode"] == "before"}
    summary = []
    seeds = set(range(33081, 33085))
    for group, path in [("behavior", baseline), ("B0", OUT / "eval_B0"), ("B1", OUT / "eval_B1")]:
        with (path / "evaluation.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if int(r["seed"]) in seeds]
        assert len(rows) == len(seeds) == len({r["seed"] for r in rows})
        for r in rows:
            assert r["pose_ablation"] == "privileged_actor"
            record = {
                k: r[k]
                for k in (
                    "seed",
                    "checkpoint",
                    "handoff",
                    "reason",
                    "reset_error",
                    "steps",
                    "success_reward",
                    "first_success_step",
                    "min_axial_abs_mm",
                    "xy_at_min_axial_mm",
                    "angle_at_min_axial_deg",
                    "axial_mm",
                    "lateral_mm",
                    "angle_deg",
                    "net_N",
                    "lip_N",
                )
            }
            summary.append(dict(record, branch=group))
            if r["handoff"] != "True":
                continue
            with np.load(path / ("eval_" + r["seed"] + ".npz")) as archive:
                tf = assembly(archive["label_T_F_TCP"], archive["label_pose"])
                xyz = tf[:, :3, 3] * 1000
                angle = np.degrees(Rotation.from_matrix(tf[:, :3, :3]).magnitude())
                xy = np.linalg.norm(xyz[:, :2], axis=1)
                k = min(20, len(xyz) - 1)
                summary[-1].update(
                    initial_z=xyz[0, 2],
                    initial_xy=xy[0],
                    initial_angle=angle[0],
                    n_probe=k,
                    advance_20_mm=xyz[0, 2] - xyz[k, 2],
                    xy_reduction_20_mm=xy[0] - xy[k],
                    angle_reduction_20_deg=angle[0] - angle[k],
                    signed_net_advance_mm=xyz[0, 2] - xyz[-1, 2],
                )
    csvout("physical.csv", summary)


def bridge_geometry():
    """CAD-only symmetric score probes and clearance check for the proposed bridge envelope."""
    from scipy.spatial.transform import Rotation
    from pose_while_inserting.candidate_00015 import cad_triangles
    from pose_while_inserting.blind_00015 import ProgressReward
    from pose_while_inserting.ppo_env import Task
    from pose_while_inserting.bridge_00015 import bridge_target, BRIDGE_GROUPS

    out = ROOT / "oracle-bridge-pgs-v1"
    out.mkdir(exist_ok=True)
    plug = cad_triangles("plug")
    reward = ProgressReward(plug, cad_triangles("socket"), "cuda:0", Task())
    rng = np.random.default_rng(36000)
    with (out / "cad_clearance.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group","sample","clearance_mm"])
        for group in BRIDGE_GROUPS:
            for index in range(128):
                target, _, _, _ = bridge_target(rng, reward.goal, group)
                pts = plug[0] @ target[:3,:3].T + target[:3,3]
                writer.writerow([group,index,1000*reward.fixture_nodes(pts).min()])
    rows = []
    for group in ("align", "before", "after"):
        base = ROOT / "oracle-near-goal-pgs-v1" / group
        for meta in csv.DictReader((base / "evaluation.csv").open()):
            if meta["handoff"] != "True":
                continue
            with np.load(base / f"eval_{meta['seed']}.npz") as a:
                poses = assembly(a["label_T_F_TCP"], a["label_pose"])
                # At frame t the archive contains S_t in the next action's previous_score.
                scores = np.r_[a["previous_score"], a["dense_reward_weighted"][-1]]
                for t in np.unique(np.linspace(0, len(poses)-1, 11).round().astype(int)):
                    pose = poses[t]
                    pos = pose[:3,3] - reward.goal[:3,3]
                    rv = Rotation.from_matrix(pose[:3,:3] @ reward.goal[:3,:3].T).as_rotvec()
                    for axis, error, step in (("axial",pos[2:],.00002), ("xy",pos[:2],.00002),
                                              ("rotation",rv,np.deg2rad(.03))):
                        if np.linalg.norm(error) < step:
                            continue
                        direction = error / np.linalg.norm(error)
                        record = dict(group=group,seed=meta["seed"],frame=t,axis=axis,initial_score=scores[t],
                                      z_mm=1000*pos[2],xy_mm=1000*np.linalg.norm(pos[:2]),deg=np.rad2deg(np.linalg.norm(rv)))
                        for sign,label in ((-1,"toward"),(1,"away")):
                            target = pose.copy()
                            delta = sign*step*direction
                            if axis == "rotation":
                                target[:3,:3] = Rotation.from_rotvec(delta).as_matrix() @ pose[:3,:3]
                            elif axis == "xy":
                                target[:2,3] += delta
                            else:
                                target[2,3] += delta[0]
                            reward.prev_sapu_dense_reward = scores[t] / reward.dense_weight
                            parts = reward.apply_sapu(reward.geometry(target))
                            record.update({label+"_delta":reward.dense_weight*parts["dense_reward"]-scores[t],
                                           label+"_raw":reward.dense_weight*parts["sdf_reward"],
                                           label+"_pen_mm":1000*parts["penetration_m"],label+"_branch":parts["sapu_branch"]})
                        rows.append(record)
    with (out / "local_scores.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def terminal_results(bridge=False):
    """Recount archived physical episodes without inferring events from sampled frames."""
    from scipy.spatial.transform import Rotation
    out = ROOT / ("oracle-bridge-pgs-v1" if bridge else "oracle-near-goal-pgs-v1")
    episodes = []
    tags = ("align","axial","before","after","transfer") if bridge else ("easy_hold","align","zero","axial","retreat","before","after")
    directories = [(tag, out/tag) for tag in tags]
    if not bridge:
        directories.insert(0, ("old_continuing", ROOT / "oracle-easy-pgs-v1/after"))
    for tag, directory in directories:
        source = directory / "evaluation.csv"
        if not source.exists():
            continue
        with source.open() as stream:
            for row in csv.DictReader(stream):
                seed = int(row["seed"])
                entry = dict(group=tag, seed=seed, handoff=row["handoff"], reason=row["reason"],
                             reset_error=row["reset_error"], actions=int(row["steps"]))
                if bridge:
                    from pose_while_inserting.bridge_00015 import bridge_group
                    entry["category"] = ("near_goal" if tag=="transfer" else bridge_group(seed)) if row["handoff"] != "True" else row["difficulty"]
                episodes.append(entry)
                if row["handoff"] != "True":
                    continue
                with np.load(directory / f"eval_{seed}.npz") as a:
                    reward = a["reward"]
                    discounted = .99**np.arange(len(reward)) * reward
                    hit = np.flatnonzero(a["success_reward"])
                    split = hit[0]+1 if len(hit) else len(reward)
                    tf = assembly(a["label_T_F_TCP"], a["label_pose"])
                    p = tf[:, :3, 3]*1000
                    rv = Rotation.from_matrix(tf[:, :3, :3]).as_rotvec(degrees=True)
                    n = min(10,len(reward))
                    acts = a["action"][:n]
                    # Actor-command contribution about TCP, excluding history carry.
                    lever = p[:n] - a["label_T_F_TCP"][:n,:3,3]*1000
                    da = .5*acts[:,3:]
                    dp = .8*acts[:,:3] + Rotation.from_rotvec(da,degrees=True).apply(lever)-lever
                    def inward(delta, error):
                        return float(np.mean(-np.sum(delta*error, axis=1) / np.maximum(np.linalg.norm(error,axis=1),1e-12)))
                    entry.update(discounted_return=discounted.sum(), through_success=discounted[:split].sum(),
                                 tail_after_success=discounted[split:].sum() if len(hit) else None,
                                 success_events=len(hit), success_action=int(split) if len(hit) else None,
                                 first_precise_s=row["first_precise_s"], terminated=bool(a["terminated"][-1]),
                                 truncated=bool(a["truncated"][-1]), terminal_next_value=a["next_value"][-1],
                                 initial_xyz_mm=p[0].tolist(), initial_rotvec_deg=rv[0].tolist(),
                                 initial_xy_mm=np.linalg.norm(p[0,:2]), initial_angle_deg=np.linalg.norm(rv[0]),
                                 end_xyz_mm=p[-1].tolist(), end_xy_mm=np.linalg.norm(p[-1,:2]),
                                 end_angle_deg=np.linalg.norm(rv[-1]), advance_mm=p[0,2]-p[-1,2],
                                 mean_action_first10=acts.mean(0).tolist(),
                                 first10_xy_inward_mm=inward(dp[:,:2],p[:n,:2]), first10_rot_inward_deg=inward(da,rv[:n]),
                                 peak_net_N=row["net_N"], peak_normal_N=row["lip_N"])
                    entry.update({k: v for k,v in row.items() if k.startswith("hold_")})
    with (out / "terminal_results.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in episodes for k in row)))
        w.writeheader()
        w.writerows(episodes)


def initialize_easy(reference_policy=False, specialist=False, bridge=False):
    from dataclasses import asdict, replace
    import torch
    from pose_while_inserting import joint_ppo as p

    dest = ROOT / ("oracle-easy-pgs-v1" if reference_policy else "oracle-easy-v1")
    if specialist:
        dest = ROOT / ("oracle-bridge-pgs-v1" if bridge else "oracle-near-goal-pgs-v1")
    dest.mkdir(exist_ok=True)
    initial, latest = dest / "round_00.pt", dest / "joint.pt"
    if initial.exists() or latest.exists():
        raise FileExistsError(f"Initial checkpoint already exists in {dest}")
    source = ROOT / ("oracle-easy-v1/round_00.pt" if reference_policy else "nominal-progress-v1/round_05.pt")
    if specialist:
        source = ROOT / "oracle-easy-pgs-v1/round_05.pt"
    cfg = p.easy_config(replace(p.Config(), seed=80001, rounds=5, batch=4096))
    torch.manual_seed(cfg.seed)
    dev = "cuda:0"
    src = torch.load(source, map_location="cpu", weights_only=True)
    _, enc, dec = p.load_model(p.DIRECTORY, "stability_temporal_best.pt", dev)
    for key, module in (("encoder", enc), ("decoder", dec)):
        module.load_state_dict(src[key])
        module.requires_grad_(False).eval()
    actor, critic = p.Actor(cfg, reference_policy).to(dev), p.Critic(cfg, reference_policy).to(dev)
    if specialist:
        assert src["controller_profile"] == p.reference_profile()
        actor.load_state_dict(src["actor"])
    elif reference_policy:
        for key, module, first in (("actor", actor, "head.0.weight"), ("critic", critic, "state.0.weight")):
            weights = dict(src[key])
            weights[first] = torch.nn.functional.pad(weights[first], (0, 6))
            module.load_state_dict(weights)
    else:
        torch.nn.init.orthogonal_(actor.head[-1].weight, gain=.01)
        torch.nn.init.zeros_(actor.head[-1].bias)
    joint, value = p.optimizers((enc, dec, actor, critic), cfg)
    ckpt = dict(source=str(source), experiment=dest.name, round=0, added_round=0, cumulative_actions=0,
                success_terminal=specialist, reset_distribution="bridge" if bridge else "near_goal" if specialist else "success_neighborhood", execution_mode="bounded-reference" if reference_policy else "nominal",
                controller_profile=p.reference_profile() if reference_policy else None, log_force_only=False,
                privileged_actor=True, num_envs=64, target_kl=.01, config=asdict(cfg),
                reward_config=src["reward_config"], next_seeds={},
                action_rng=[torch.Generator(device=dev).manual_seed(cfg.seed+i).get_state() for i in range(64)],
                numpy_rng=np.random.default_rng(cfg.seed).bit_generator.state,
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(dev),
                encoder=enc.state_dict(), decoder=dec.state_dict(), actor=actor.state_dict(), critic=critic.state_dict(),
                joint_optimizer=joint.state_dict(), value_optimizer=value.state_dict())
    tmp = initial.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(initial)
    latest.symlink_to(initial.name)
    print("ORACLE_EASY_INIT", initial, source, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("bridge-geometry", "init-bridge", "bridge-results", "reward", "update", "compare", "init-easy", "init-easy-pgs", "init-near-goal-pgs", "terminal-results"))
    args = parser.parse_args()
    if args.stage in ("terminal-results","bridge-results"):
        terminal_results(args.stage == "bridge-results")
        raise SystemExit
    if args.stage == "compare":
        compare_evaluations()
        raise SystemExit
    from isaaclab.app import AppLauncher

    assets = ROOT.parent / "official"
    app = AppLauncher(headless=True, kit_args=f"--/persistent/isaac/asset_root/cloud={assets}").app
    try:
        OUT.mkdir(exist_ok=True)
        if args.stage == "bridge-geometry":
            bridge_geometry()
        elif args.stage in ("init-bridge", "init-easy", "init-easy-pgs", "init-near-goal-pgs"):
            initialize_easy(args.stage != "init-easy", args.stage in ("init-bridge","init-near-goal-pgs"), args.stage == "init-bridge")
        elif args.stage == "reward":
            reward_check()
        else:
            replay()
    except Exception:
        import traceback, sys

        traceback.print_exc()
        sys.exit(1)
    app.close()
