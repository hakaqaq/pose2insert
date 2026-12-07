"""Initialize the paired bridge PPO runs and check their rewards on physical archives."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

ROOT = Path.home() / ".cache/pose_while_inserting/joint-ppo"
A = ROOT / "oracle-bridge-explore-v1"
B = ROOT / "oracle-bridge-pose-progress-v1"
SOURCE = ROOT / "oracle-bridge-scaled-v1/round_00.pt"


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def initialize():
    import torch

    for dest, profile in ((A, "sdf-progress"), (B, "pose-progress")):
        state = torch.load(SOURCE, map_location="cpu", weights_only=True)
        assert state["round"] == 0 and state["actor_observation_profile"] == "precision"
        assert not any(state[k]["state"] for k in ("joint_optimizer", "value_optimizer"))
        dest.mkdir(exist_ok=True)
        path = dest / "round_00.pt"
        link = dest / "joint.pt"
        if path.exists() or link.exists():
            raise FileExistsError(dest)
        state["actor"]["log_std"].fill_(math.log(0.15))
        state["config"].update(rounds=10, initial_log_std=math.log(0.15))
        state["reward_config"]["profile"] = profile
        state.update(bridge_exploration=True, source=str(SOURCE), experiment=dest.name)
        torch.save(state, path)
        link.symlink_to(path.name)


def initialize_critic_study():
    import torch
    from oracle_00015 import assembly
    from pose_while_inserting.critic_study import critic_context
    from pose_while_inserting.joint_ppo import Config, Critic
    from pose_while_inserting.automate_00015 import SceneConfig
    from scipy.spatial.transform import Rotation

    src = B / "round_00.pt"
    dest = ROOT / "oracle-bridge-critic-success10-v1"
    state = torch.load(src, map_location="cpu", weights_only=True)
    if state["round"] != 0 or any(state[key]["state"] for key in ("joint_optimizer", "value_optimizer")):
        raise ValueError("Expected original B initialization with empty Adam states")
    if (dest / "joint.pt").exists() or (dest / "round_00.pt").exists():
        raise FileExistsError(dest)
    cfg = Config(**state["config"])
    old, new = Critic(cfg, True).eval(), Critic(cfg, True, enhanced=True).eval()
    old.load_state_dict(state["critic"])
    state["critic"]["state.0.weight"] = torch.nn.functional.pad(state["critic"]["state.0.weight"], (0, 8))
    new.load_state_dict(state["critic"])
    scene = SceneConfig()
    goal = np.eye(4)
    goal[:3,:3] = Rotation.from_quat(np.roll(scene.target_quat, -1)).as_matrix()
    goal[:3,3] = scene.target_pos
    max_err, n = 0., 0
    with torch.no_grad():
        for path in sorted((B / "eval10").glob("eval_*.npz")):
            with np.load(path) as ar:
                if "label_pose" not in ar:
                    continue
                low = np.column_stack([ar[k] for k in ("arm_q", "tcp_in_fixture", "opening_m", "previous_action")])
                inp = [torch.as_tensor(x, dtype=torch.float32) for x in (
                    low, ar["arm_dq"], ar["label_pose"], ar["label_sdf_m"], ar["reference_error"])]
                error = np.linalg.inv(goal) @ assembly(ar["label_T_F_TCP"], ar["label_pose"])
                context = torch.from_numpy(critic_context(error, ar["settled_ticks"], np.arange(len(low))))
                a, b = old(*inp), new(*inp, context)
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
                max_err, n = max(max_err, (a-b).abs().max().item()), n + len(low)
    assert n > 0
    state.update(source=str(src), experiment=dest.name, critic_epochs=4, critic_state_dim=49,
                 success_reward_weight=10., initial_value_check=dict(n=n, max_abs=max_err))
    state["reward_config"].update(profile="pose-progress-success10", success=10.)
    dest.mkdir(exist_ok=True)
    torch.save(state, dest / "round_00.pt")
    (dest / "joint.pt").symlink_to("round_00.pt")
    print("CRITIC_INITIAL_VALUE", n, max_err, flush=True)


ACTOR_EPOCHS = ROOT / "oracle-bridge-actor-epoch4-v1"
ACTOR_MB256 = ROOT / "oracle-bridge-actor-minibatch256-v1"
CRITIC_SUCCESS10 = ROOT / "oracle-bridge-critic-success10-v1"


PLUG_ACTION = ROOT / "oracle-bridge-plug-action-v1"
ALIGNMENT = ROOT / "oracle-bridge-plug-action-alignment-v1"
ACTOR_PLUG = ROOT / "oracle-bridge-actor-plug-error-v1"


def plug_frames(state, folder):
    from actor_scale_00015 import load_frames
    from pose_while_inserting import joint_ppo as p
    _, enc, _ = p.load_model(p.DIRECTORY, "stability_temporal_best.pt", "cuda")
    enc.load_state_dict(state["encoder"])
    return load_frames(folder, enc.eval().requires_grad_(False))


def archive_actor(state):
    from pose_while_inserting import joint_ppo as p
    actor = p.Actor(p.Config(**state["config"]), True, state["actor_observation_profile"]).cuda().eval()
    actor.load_state_dict(state["actor"])
    return actor


def archive_inputs(data):
    import torch
    return [torch.as_tensor(data[k], device="cuda", dtype=torch.float32) for k in ("z", "low", "pose", "ref")]


def initialize_plug_action():
    import itertools
    import torch
    from scipy.spatial.transform import Rotation
    from pose_while_inserting import joint_ppo as p
    from pose_while_inserting.plug_action import plug_to_tcp, ACTION_M, ACTION_RAD
    from pose_while_inserting.ppo_env import Task

    src = ACTOR_MB256 / "round_00.pt"
    dest = PLUG_ACTION
    path = dest / "round_00.pt"
    if path.exists() or (dest / "joint.pt").exists():
        raise FileExistsError(dest)
    state = torch.load(src, weights_only=True, map_location="cpu")
    assert p.UpdateSchedule.from_checkpoint(p.Config(**state["config"]), state) == p.UpdateSchedule(256, 4, 3e-5, 64, 4, 3e-4)
    assert state["round"] == 0 and state["actor_observation_profile"] == "precision"
    assert state["actor"]["head.0.weight"].shape[1] == 175 and state["critic_state_dim"] == 49
    assert state["success_reward_weight"] == 10 and state.get("action_profile", "tcp-centric") == "tcp-centric"
    assert not any(state[k]["state"] for k in ("joint_optimizer", "value_optimizer"))
    commands = [np.zeros(6), *np.eye(6), *-np.eye(6), np.array([.8,-.3,.4,.7,-.6,.45]),
                np.array([0.,0.,0.,1.e-9,-2.e-9,0.]), *map(np.asarray,itertools.product((-1.,1.), repeat=6))]
    rows = []
    for file in sorted((ACTOR_MB256 / "eval10").glob("eval_*.npz")):
        with np.load(file) as ar:
            if "label_pose" not in ar:
                continue
            for j in (0, len(ar["action"])//2, len(ar["action"])-1):
                ref, tcp, pose = (ar[k][j].astype(float) for k in ("reference_error", "tcp_in_fixture", "label_pose"))
                pbase = tcp[:3] + Task.carry_m * ref[:3]
                base = Rotation.from_rotvec(Task.carry_rad * ref[3:]) * Rotation.from_quat(np.roll(tcp[3:],-1))
                hand = Rotation.from_quat(np.roll(pose[3:],-1))
                lever = base.apply(pose[:3])
                for i,a in enumerate(commands):
                    cmd, alpha = plug_to_tcp(a, lever)
                    desired = Rotation.from_rotvec(cmd[3:].astype(float)*ACTION_RAD) * base
                    plug = pbase + ACTION_M*cmd[:3].astype(float) + desired.apply(pose[:3])
                    turn = Rotation.from_rotvec(alpha*ACTION_RAD*a[3:])
                    ep = np.linalg.norm(plug - (pbase + lever + alpha*ACTION_M*a[:3]))
                    er = ((turn*base*hand).inv() * desired * hand).magnitude()
                    assert ep < 2e-10 and er < 1e-9 and np.max(np.abs(cmd)) <= 1
                    if not a[3:].any():
                        assert alpha == 1 and np.array_equal(a, cmd)
                    if alpha < 1:
                        larger = np.linspace(alpha, 1., 65)[1:,None]
                        rotated = Rotation.from_rotvec(larger * ACTION_RAD*a[3:]).apply(lever)
                        assert (np.abs(larger*a[:3]+(lever-rotated)/ACTION_M).max(axis=1) > 1).all()
                    rows.append(dict(seed=int(ar["seed"]), action_index=j, case=i, alpha=alpha,
                                     plug_position_error_m=ep, rotation_error_rad=er))
    assert rows and any(r["alpha"] < 1 for r in rows)
    dest.mkdir(exist_ok=True)
    write(dest / "action-check.csv", rows)
    state.update(action_profile="plug-centric", experiment=dest.name, source=str(src))
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)
    (dest / "joint.pt").symlink_to(path.name)
    print("ACTION_INITIAL", src, len(rows), "cases, max position/rotation residual",
          max(r["plug_position_error_m"] for r in rows), max(r["rotation_error_rad"] for r in rows), flush=True)


def action_results(dest=PLUG_ACTION):
    """Compare target motion with actual, next-frame Plug motion on the paired regression."""
    from oracle_00015 import assembly
    from pose_while_inserting.ppo_env import Task
    from pose_while_inserting.plug_action import ACTION_M, ACTION_RAD
    from scipy.spatial.transform import Rotation

    steps, alpha_rows = [], []
    paired = (("control", PLUG_ACTION), ("alignment", dest)) if dest == ALIGNMENT else (
        ("tcp-centric", ACTOR_MB256), ("plug-centric", PLUG_ACTION))
    for profile, root in paired:
        for file in sorted((root / "eval10").glob("eval_*.npz")):
            with np.load(file) as ar:
                if "action" not in ar:
                    continue
                seed = int(ar["seed"])
                tcp, hand, ref = (ar[k][:-1].astype(float) for k in ("tcp_in_fixture","label_pose","reference_error"))
                tcp_command = ar["action"].astype(float)
                ref_rotation = Rotation.from_rotvec(Task.carry_rad*ref[:,3:])
                base = ref_rotation * Rotation.from_quat(np.roll(tcp[:,3:], -1, axis=1))
                base_p = tcp[:,:3] + Task.carry_m*ref[:,:3]
                lever = base.apply(hand[:,:3])
                raw = ar["policy_action"] if "policy_action" in ar else tcp_command
                alpha = ar["action_alpha"] if "action_alpha" in ar else np.ones(len(raw))
                effective = raw * alpha[:,None]
                target_r = Rotation.from_rotvec(tcp_command[:,3:]*ACTION_RAD) * base
                target_p = base_p + tcp_command[:,:3]*ACTION_M
                if root != ACTOR_MB256:
                    assert str(ar["action_profile"]) == "plug-centric"
                    np.testing.assert_array_equal(tcp_command, ar["executed_tcp_action"])
                    np.testing.assert_array_equal(ar["previous_action"][1:], tcp_command)
                    np.testing.assert_allclose(np.tanh(ar["pre"]), raw, atol=2e-7)
                    np.testing.assert_allclose(ar["effective_plug_action"], effective, atol=1e-7)
                    actual_tcp_target = ar["tcp_target_F"].astype(float)
                    controller_r = Rotation.from_quat(np.roll(actual_tcp_target[:,3:], -1, axis=1))
                    controller_translation_error = np.linalg.norm(actual_tcp_target[:,:3]-target_p,axis=1)
                    controller_angle_error = (controller_r*target_r.inv()).magnitude()
                    assert controller_translation_error.max() < 1e-6 and controller_angle_error.max() < 2e-5
                    target_r, target_p = controller_r, actual_tcp_target[:,:3]
                target_plug = target_p + target_r.apply(hand[:,:3])
                actual = assembly(ar["label_T_F_TCP"], ar["label_pose"])
                actual_rot = Rotation.from_matrix(actual[:,:3,:3])
                command_delta = (target_plug-base_p-lever)*1000
                target_delta = (target_plug-actual[:-1,:3,3])*1000
                actual_delta = np.diff(actual[:,:3,3],axis=0)*1000
                target_rot = target_r*Rotation.from_quat(np.roll(hand[:,3:], -1,axis=1))
                target_dr = (target_rot*actual_rot[:-1].inv()).as_rotvec(degrees=True)
                actual_dr = (actual_rot[1:]*actual_rot[:-1].inv()).as_rotvec(degrees=True)
                rot_extra = command_delta - effective[:,:3]*ACTION_M*1000
                errors = np.column_stack((actual[:-1,:3,3]*1000, actual_rot[:-1].as_rotvec(degrees=True)))
                in_band = np.flatnonzero(abs(errors[:,2]) < .2)
                first = int(in_band[0]) if in_band.size else len(raw)
                for j, err in enumerate(errors):
                    row = dict(profile=profile, seed=seed, action=j+1, first_band=first+1 if in_band.size else None,
                               alpha=alpha[j], rotation_extra_xy_mm=np.linalg.norm(rot_extra[j,:2]),
                               target_tracking_error_mm=np.linalg.norm(target_delta[j]-actual_delta[j]),
                               target_tracking_error_deg=np.linalg.norm(target_dr[j]-actual_dr[j]),
                               requested_plug_z_mm=command_delta[j,2], desired_plug_z_mm=target_delta[j,2],
                               observed_plug_z_mm=actual_delta[j,2], axial_error_mm=err[2],
                               controller_position_residual_m=controller_translation_error[j] if root != ACTOR_MB256 else None,
                               controller_rotation_residual_rad=controller_angle_error[j] if root != ACTOR_MB256 else None)
                    for label, move in (("target", np.r_[target_delta[j], target_dr[j]]),
                                        ("actual", np.r_[actual_delta[j], actual_dr[j]])):
                        for k, sl in (("xy", slice(0,2)), ("rotation", slice(3,6))):
                            row[f"{label}_{k}_inward"] = int(err[sl]@move[sl] < 0)
                        row[f"{label}_joint_inward"] = row[f"{label}_xy_inward"] * row[f"{label}_rotation_inward"]
                        for i,axis in enumerate(("x","y","z","rx","ry","rz")):
                            row[f"error_{axis}"] = err[i]
                            row[f"{label}_{axis}"] = move[i]
                    steps.append(row)
    write(dest/"action_eval_steps.csv", steps)
    for file in sorted(dest.glob("action_round_*.npz")):
        with np.load(file) as ar:
            alpha = ar["action_alpha"]
            assert len(np.unique(ar["slot_seed_action_physics"],axis=0)) == len(alpha)
            np.testing.assert_allclose(np.tanh(ar["pre"]), ar["policy_action"], atol=2e-7)
            np.testing.assert_allclose(alpha[:,None]*ar["policy_action"], ar["effective_plug_action"], atol=1e-7)
            scaled = alpha[alpha < 1]
            alpha_rows.append(dict(round=int(file.stem[-2:]), actions=len(alpha), scaled=len(scaled),
                               minimum=alpha.min(), p05=np.quantile(alpha,.05), median=np.median(alpha),
                               mean=alpha.mean(), scaled_median=np.median(scaled) if len(scaled) else None))
    write(dest/"action_scaling.csv", alpha_rows)


def initialize_alignment():
    import torch
    from oracle_00015 import assembly
    from pose_while_inserting.blind_00015 import joint_alignment_errors, in_joint_alignment
    from pose_while_inserting.bridge_00015 import bridge_group

    path = ALIGNMENT / "round_00.pt"
    if path.exists() or (ALIGNMENT / "joint.pt").exists():
        raise FileExistsError(path)
    state = torch.load(PLUG_ACTION / path.name, map_location="cpu", weights_only=True)
    assert state["round"] == 0 and state["action_profile"] == "plug-centric"
    assert state["reward_config"]["profile"] == "pose-progress-success10"
    assert not any(state[k]["state"] for k in ("joint_optimizer", "value_optimizer"))
    rows = []
    for tag, folder in (("control", PLUG_ACTION/"eval10"), ("align", ROOT/"oracle-bridge-pgs-v1/align"),
                        ("axial", ROOT/"oracle-bridge-pgs-v1/axial"), ("retreat_sidewall", ROOT/"oracle-near-goal-pgs-v1/retreat")):
        for row in csv.DictReader((folder/"evaluation.csv").open()):
            seed = int(row["seed"])
            item = dict(policy=tag, seed=seed, group=bridge_group(seed) if tag!="retreat_sidewall" else "sidewall",
                        reason=row["reason"], handoff=row["handoff"])
            rows.append(item)
            if row["handoff"] != "True":
                continue
            with np.load(folder/f"eval_{seed}.npz") as ar:
                # CAD goal is the identity in 00015 Fixture coordinates.
                z, xy, angle = joint_alignment_errors(assembly(ar["label_T_F_TCP"], ar["label_pose"]))
                inside = in_joint_alignment(z, xy, angle)
                enter = np.flatnonzero(inside)
                item.update(initial_inside=int(inside[0]), first_observed=int(enter[0]) if enter.size else -1,
                            first_success=int(ar["first_success_step"][-1]))
                if enter.size:
                    j = int(enter[0])
                    item.update(z_mm=z[j]*1000, xy_mm=xy[j]*1000, angle_deg=np.rad2deg(angle[j]))
    ALIGNMENT.mkdir(exist_ok=True)
    write(ALIGNMENT/"archived_alignment.csv", rows)
    state.update(experiment=ALIGNMENT.name, source=str(PLUG_ACTION/path.name))
    state["reward_config"]["profile"] = "joint-alignment"
    torch.save(state, path)
    (ALIGNMENT/"joint.pt").symlink_to(path.name)
    print("ALIGNMENT_INITIAL",state["source"],len(rows),"archived attempts",flush=True)


def alignment_check():
    """Replay independent consecutive-bit counts from two actual control episodes."""
    from copy import copy
    from pose_while_inserting.blind_00015 import AlignmentReward
    paid = consumed = 0
    for path in (ALIGNMENT/"physical_check").glob("eval_*.npz"):
        with np.load(path) as ar:
            assert "alignment_tick_mask" in ar
            initial = bool(ar["initial_aligned"][0])
            consumed += initial
            ticks, spent = 0, initial
            for i,(mask,n) in enumerate(zip(ar["alignment_tick_mask"], ar["substeps"])):
                event_physics = None
                for j in range(int(n)):
                    ticks = min(5,ticks+1) if int(mask) & (1 << (int(n)-1-j)) else 0
                    if ticks==5 and not spent and event_physics is None:
                        event_physics = ar["physics_step"][i]+j+1
                failed = ar["terminated"][i] and not ar["success_event"][i]
                earned = event_physics is not None and not failed
                assert ticks==ar["alignment_ticks"][i] and earned==ar["first_joint_alignment_reward"][i]
                if earned:
                    assert ar["alignment_physics"][i]==event_physics
                    spent = True
                    paid += 1
                    # Replay the recorded qualification with a same-action failure at settlement.
                    probe = object.__new__(AlignmentReward)
                    probe.alignment_step = probe.alignment_physics = -1
                    probe.pending = (int(event_physics), (0.,0.,0.))
                    assert not copy(probe).commit_alignment(i+1, failed=True)
                    assert probe.commit_alignment(i+1, failed=False)
                    assert not probe.commit_alignment(i+2, failed=False)
            assert ar["first_joint_alignment_reward"].sum() <= 1
    assert paid and consumed
    print("ALIGNMENT_PHYSICAL_CHECK",dict(awarded=paid,initially_consumed=consumed),flush=True)


def alignment_outcomes(folder=ALIGNMENT):
    from pose_while_inserting.bridge_00015 import bridge_group

    episodes = {int(r["seed"]):r for r in csv.DictReader((folder/"episodes.csv").open())}
    traces = {}
    credits = []
    ticks_by_seed = {}
    for file in sorted(folder.glob("action_round_*.npz")):
        with np.load(file) as archive:
            fields = ("alignment_credit", "slot_seed_action_physics", "initial_aligned", "substeps",
                      "alignment_tick_mask", "alignment_ticks", "first_joint_alignment_reward",
                      "alignment_physics", "alignment_z_m", "alignment_xy_m", "alignment_angle_rad",
                      "success_event", "left_alignment")
            ar = {k: archive[k] for k in fields}
            delta = ar["alignment_credit"]
            credits.append(dict(round=int(file.stem[-2:]), actions=len(delta), events=ar["first_joint_alignment_reward"].sum(),
                                raw_adv_delta_rms=np.sqrt(np.mean(delta**2)), raw_adv_delta_max=delta.max(),
                                positive_credit_actions=(delta>0).sum()))
            for i,(_,seed,t,physics) in enumerate(ar["slot_seed_action_physics"]):
                seed, t = int(seed), int(t)
                row = traces.setdefault(seed, dict(seed=seed, group=bridge_group(seed), initial=int(ar["initial_aligned"][i]),
                                                   actions=0, award_step=-1, success_step=-1, left=False))
                assert row["actions"] == t
                # Reconstruct the streak across action files, including rollout cuts.
                ticks = ticks_by_seed.get(seed, 0)
                qualified_tick = None
                for sub in range(int(ar["substeps"][i])):
                    bit = 1 << (int(ar["substeps"][i])-1-sub)
                    ticks = min(5, ticks+1) if int(ar["alignment_tick_mask"][i]) & bit else 0
                    if ticks == 5 and qualified_tick is None:
                        qualified_tick = int(physics)+sub+1
                ticks_by_seed[seed] = ticks
                assert ticks == ar["alignment_ticks"][i]
                end = episodes.get(seed)
                failed = end and int(end["steps"]) == t+1 and end["reason"] not in ("success", "horizon")
                expect = qualified_tick is not None and not row["initial"] and row["award_step"] < 0 and not failed
                assert bool(expect) == bool(ar["first_joint_alignment_reward"][i])
                row["actions"] += 1
                if ar["first_joint_alignment_reward"][i]:
                    assert qualified_tick == ar["alignment_physics"][i]
                    assert not row["initial"] and row["award_step"] == -1
                    row.update(award_step=t+1, award_physics=int(ar["alignment_physics"][i]),
                               award_z_mm=ar["alignment_z_m"][i]*1000, award_xy_mm=ar["alignment_xy_m"][i]*1000,
                               award_angle_deg=np.rad2deg(ar["alignment_angle_rad"][i]))
                if ar["success_event"][i]:
                    row["success_step"] = t+1
                row["left"] |= bool(ar["left_alignment"][i])
    for seed,row in traces.items():
        ended = episodes.get(seed)
        row["reason"] = ended["reason"] if ended else "ongoing"
        if row["award_step"] > 0:
            if row["success_step"] > 0:
                row["steps_to_success"] = row["success_step"] - row["award_step"]
            if ended:
                row["net_retreat_mm"] = float(ended["axial_mm"]) - row["award_z_mm"]
    write(folder/"alignment_episodes.csv", list(traces.values()))
    write(folder/"alignment_credit.csv",credits)


def initialize_plug_actor():
    import torch
    from oracle_00015 import assembly
    from pose_while_inserting import joint_ppo as p
    from pose_while_inserting.critic_study import critic_context

    src = ACTOR_MB256 / "round_00.pt"
    dest = ACTOR_PLUG
    path = dest / "round_00.pt"
    if path.exists() or (dest / "joint.pt").exists():
        raise FileExistsError(dest)
    state = torch.load(src, weights_only=True, map_location="cpu")
    cfg = p.Config(**state["config"])
    assert p.UpdateSchedule.from_checkpoint(cfg, state) == p.UpdateSchedule(256, 4, 3e-5, 64, 4, 3e-4)
    assert state["round"] == 0 and state["actor_observation_profile"] == "precision"
    assert state["success_reward_weight"] == 10 and state["critic_state_dim"] == 49
    assert not any(state[k]["state"] for k in ("joint_optimizer", "value_optimizer"))
    old = archive_actor(state)
    state["actor"]["head.0.weight"] = torch.nn.functional.pad(state["actor"]["head.0.weight"], (0, 6))
    state.update(actor_observation_profile=p.Actor.PLUG_PROFILE, experiment=dest.name, source=str(src))
    new = archive_actor(state)
    data = plug_frames(state, ACTOR_MB256 / "eval10")
    z, low, pose, ref = archive_inputs(data)
    pre = torch.as_tensor(data["pre"], device=z.device)
    with torch.no_grad():
        a, b = old(z, low, pose, ref), new(z, low, pose, ref)
        errors = dict(n=len(z), mean=(a-b).abs().max().item(), action=(a.tanh()-b.tanh()).abs().max().item(),
                      logp=(old.logprob(a, pre)-new.logprob(b, pre)).abs().max().item())
        assert max(errors[k] for k in ("mean", "action", "logp")) < 1e-4
        error = new.plug_error(low[:, 7:14], pose).cpu().numpy()
        # 00015 CAD goal is identity in F. Independent matrix/SciPy check on these frames.
        oracle = critic_context(assembly(data["tf"], data["pose"]), np.zeros(len(z)), data["t"])[:, :6]
        errors["geometry_max_abs"] = float(np.abs(error-oracle).max())
        np.testing.assert_allclose(error, oracle, atol=.002, rtol=0)
    # The identity rotation is common near success. Check the log map there as well.
    tcp = torch.tensor([[0., 0., 0., 1., 0., 0., 0.]], dtype=torch.double, device=z.device)
    actor64 = new.double()
    probe = tcp.clone().requires_grad_()
    assert torch.autograd.gradcheck(lambda x: actor64.plug_error(tcp, x), (probe,))
    state["plug_initial_check"] = errors
    dest.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)
    (dest / "joint.pt").symlink_to(path.name)
    print("PLUG_INITIAL", src, errors, flush=True)


def plug_diagnostics():
    import torch
    from actor_scale_00015 import AXES, direction_rows

    weights = torch.load(ACTOR_PLUG / "round_10.pt", map_location="cpu", weights_only=True)
    baseline = torch.load(ACTOR_MB256 / "round_10.pt", map_location="cpu", weights_only=True)
    actors = [("actor175", archive_actor(baseline)), ("actor181", archive_actor(weights))]
    directions, features = [], []
    for origin, folder in (("actor175", ACTOR_MB256), ("actor181", ACTOR_PLUG)):
        data = plug_frames(weights, folder / "eval10")
        for name, actor in actors:
            x = actor.policy_input(*archive_inputs(data)).detach().requires_grad_()
            action = actor.head(x).tanh()
            commands = action.detach().cpu().numpy()
            if name == origin:
                np.testing.assert_allclose(commands, data["act"], atol=2e-5, rtol=0)
            for window, take in (("all", slice(None)), ("first10", data["t"] < 10)):
                sample = {k: v[take] for k, v in data.items()}
                directions.extend(direction_rows(origin + "_" + window, name, sample, commands[take]))
            if name != "actor181":
                continue
            jac = torch.stack([torch.autograd.grad(action[:, i].sum(), x, retain_graph=i < 5)[0][:, -6:]
                               for i in range(6)], dim=1)
            with torch.no_grad():
                w = actor.head[0].weight[:, -6:]
                err = x[:, -6:]
                centered = err - err.mean(0)
                hidden = centered @ w.T
                masked = x.clone()
                masked[:, -6:] = err.mean(0)
                diff = action - actor.head(masked).tanh()
                features.append(dict(dataset=origin, feature="all", n=len(err), weight_norm=w.norm().item(),
                    centered_hidden_rms=hidden.norm(dim=1).square().mean().sqrt().item(),
                    all_inputs_centered_hidden_rms=((x-x.mean(0)) @ actor.head[0].weight.T).norm(dim=1).square().mean().sqrt().item(),
                    **{f"center_to_mean_action_rms_{a}": v for a, v in zip(AXES, diff.square().mean(0).sqrt().tolist())}))
                for j, axis in enumerate(AXES):
                    derivative = jac[:, :, j]
                    features.append(dict(dataset=origin, feature=axis, n=len(err), weight_norm=w[:,j].norm().item(),
                        centered_hidden_rms=(centered[:,j].square().mean().sqrt()*w[:,j].norm()).item(),
                        **{f"slope_{a}": v for a, v in zip(AXES, derivative.mean(0).tolist())},
                        **{f"slope_rms_{a}": v for a, v in zip(AXES, derivative.square().mean(0).sqrt().tolist())}))
    write(ACTOR_PLUG / "plug_response.csv", directions)
    write(ACTOR_PLUG / "plug_features.csv", features)


def initialize_actor_study(minibatch_study=False):
    from dataclasses import asdict, replace
    import torch
    from pose_while_inserting.joint_ppo import Config, UpdateSchedule

    src = (ACTOR_EPOCHS if minibatch_study else CRITIC_SUCCESS10) / "round_00.pt"
    dest = ACTOR_MB256 if minibatch_study else ACTOR_EPOCHS
    state = torch.load(src, map_location="cpu", weights_only=True)
    control = UpdateSchedule.from_checkpoint(Config(**state["config"]), state)
    if (control != UpdateSchedule(64, 4 if minibatch_study else 1, 3e-5, 64, 4, 3e-4) or state["round"] != 0
            or state["success_reward_weight"] != 10 or state["critic_state_dim"] != 49
            or any(state[k]["state"] for k in ("joint_optimizer", "value_optimizer"))):
        raise ValueError(f"Unexpected control initialization at {src}")
    schedule = replace(control, actor_minibatch=256) if minibatch_study else replace(control, actor_epochs=4)
    dest.mkdir(exist_ok=True)
    if (dest / "round_00.pt").exists() or (dest / "joint.pt").exists():
        raise FileExistsError(dest)
    state.update(experiment=dest.name, source=str(src), update_schedule=asdict(schedule))
    path = dest / "round_00.pt"
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)
    (dest / "joint.pt").symlink_to(path.name)
    print("ACTOR_EPOCH_INITIAL", src, asdict(schedule), flush=True)


def offline():
    from oracle_00015 import assembly
    from pose_while_inserting.bridge_00015 import (
        POSE_FIELDS,
        assembly_cost,
        huber_cost,
        pose_progress,
    )

    # Enter, stay in and leave high penetration, then take a legal edge.
    costs = np.arange(15).reshape(5, 3)
    high = np.array([False, True, True, False, False])
    probe = pose_progress(costs[:-1], costs[1:], high[:-1] | high[1:])
    np.testing.assert_allclose(probe[:3], 0)
    np.testing.assert_allclose(probe[-1], [-0.3] * 3)
    # 00015's confirmed CAD assembly target is identity in F.
    B.mkdir(exist_ok=True)
    rows, high_states = [], {}
    for task, tags in (
        ("bridge", ("align", "axial", "before", "after")),
        ("near-goal", ("align", "zero", "axial", "retreat", "before", "after")),
    ):
        base = ROOT / f"oracle-{task}-pgs-v1"
        for tag in tags:
            for row in csv.DictReader((base / tag / "evaluation.csv").open()):
                seed = int(row["seed"])
                record = {"task": task, "policy": tag, "seed": seed, "reason": row["reason"]}
                rows.append(record)
                if row["handoff"] != "True":
                    continue
                with np.load(base / tag / f"eval_{seed}.npz") as ar:
                    costs = assembly_cost(assembly(ar["label_T_F_TCP"], ar["label_pose"]))
                    # ProgressReward rejects high-penetration handoffs; subsequent samples are measured after action.
                    high = np.r_[False, ar["penetration_m"] > 0.001]
                    high_states[task, tag, seed] = high
                    blocked = high[:-1] | high[1:]
                    parts = pose_progress(costs[:-1], costs[1:], blocked)
                    old = ar["reward"]
                    np.testing.assert_allclose(
                        ar["progress_reward"] + ar["success_reward"] + ar["first_capture_reward"], old
                    )
                    new = old + parts.sum(axis=1)
                    gamma = 0.99 ** np.arange(len(old))
                    record.update(
                        actions=len(old), old_G=gamma @ old, new_G=gamma @ new, high_edges=int(blocked.sum())
                    )
                    for k, v in zip(POSE_FIELDS, parts.T):
                        record.update(
                            {
                                k + "_G": gamma @ v,
                                k + "_mean": v.mean(),
                                k + "_sd": v.std(),
                                k + "_positive": int((v > 0).sum()),
                                k + "_negative": int((v < 0).sum()),
                                k + "_p05": np.percentile(v, 5),
                                k + "_p95": np.percentile(v, 95),
                            }
                        )
    write(B / "offline_returns.csv", rows)
    probes = []
    for row in csv.DictReader((ROOT / "oracle-bridge-pgs-v1/local_scores.csv").open()):
        axis = ("axial", "xy", "rotation").index(row["axis"])
        errors = np.array(
            [abs(float(row["z_mm"])) / 1000, float(row["xy_mm"]) / 1000, math.radians(float(row["deg"]))]
        )
        step = math.radians(0.03) if axis == 2 else 0.00002
        for direction, sign in (("toward", -1), ("away", 1)):
            moved = errors.copy()
            moved[axis] += sign * step
            high = high_states["near-goal", row["group"], int(row["seed"])][int(row["frame"])]
            blocked = high or float(row[direction + "_pen_mm"]) > 1
            bonus = pose_progress(huber_cost(errors), huber_cost(moved), blocked).sum()
            row[direction + "_total_delta"] = float(row[direction + "_delta"]) + bonus
        probes.append(row)
    write(B / "offline_directions.csv", probes)
    for axis in ("axial", "xy", "rotation"):
        subset = [r for r in probes if r["axis"] == axis]
        print(
            axis,
            len(subset),
            *[
                sum(float(r["toward" + key]) > float(r["away" + key]) for r in subset)
                for key in ("_delta", "_total_delta")
            ],
        )
    # A loss of return ordering against a paired failure needs review before branch B can run.
    conflicts = []
    for r in rows:
        if r["policy"] != "align" or r["reason"] != "success":
            continue
        for c in rows:
            if (
                (c["task"], c["seed"]) == (r["task"], r["seed"])
                and c["reason"] not in ("reset_failed", "success")
                and c["new_G"] >= r["new_G"]
            ):
                conflicts.append((r["task"], r["seed"], c["policy"], r["new_G"], c["new_G"]))
    print("paired ordering conflicts", conflicts)
    if conflicts:
        raise SystemExit(2)


def evaluation_rows(folder, task, *, compare_pose_progress=False, success10_comparison=False):
    from oracle_00015 import assembly
    from pose_while_inserting.bridge_00015 import (
        POSE_FIELDS,
        assembly_cost,
        bridge_group,
        command_motion,
        pose_progress,
    )

    rows = []
    for r in csv.DictReader((folder / "evaluation.csv").open()):
        seed = int(r["seed"])
        row = {
            "seed": seed,
            "group": bridge_group(seed) if task == "bridge" else task,
            "reason": r["reason"],
            "handoff": r["handoff"],
            "success": r["reason"] == "success",
            "actions": int(r["steps"]),
            "start_success_action": r["first_success_step"],
            "net_N": r["net_N"],
            "normal_N": r["lip_N"],
        }
        rows.append(row)
        if r["handoff"] != "True":
            continue
        with np.load(folder / f"eval_{seed}.npz") as ar:
            actions = ar["action"]
            tf = ar["label_T_F_TCP"]
            pose = ar["label_pose"]
            errors, effect = command_motion(
                {"tf": tf[:-1], "pose": pose[:-1], "ref": ar["reference_error"][:-1]}, actions
            )
            row.update(
                start_axial_mm=errors[0, 2],
                start_xy_mm=np.linalg.norm(errors[0, :2]),
                start_rotation_deg=np.linalg.norm(errors[0, 3:]),
            )
            row.update(end_axial_mm=r["axial_mm"], end_xy_mm=r["lateral_mm"], end_rotation_deg=r["angle_deg"])
            for axis, sl in (("xy", slice(0, 2)), ("rotation", slice(3, 6))):
                dots = (errors[:, sl] * effect[:, sl]).sum(1)
                row[axis + "_first10_inward"] = np.mean(dots[:10] < 0)
                row[axis + "_all_inward"] = np.mean(dots < 0)
            for j, axis in enumerate(("x", "y", "z", "rx", "ry", "rz")):
                row["start_" + axis] = float(errors[0, j])
                row["mean_action_first10_" + axis] = float(actions[:10, j].mean())
                row["mean_target_delta_first10_" + axis] = float(effect[:10, j].mean())
            high = np.r_[False, ar["penetration_m"] > 0.001]
            costs = assembly_cost(assembly(tf, pose))
            expected = pose_progress(costs[:-1], costs[1:], high[:-1] | high[1:])
            total = ar["progress_reward"] + ar["success_reward"] + ar["first_capture_reward"]
            if "first_joint_alignment_reward" in ar:
                total = total + ar["first_joint_alignment_reward"]
            if r.get("reward_profile") in ("pose-progress", "pose-progress-success10","joint-alignment"):
                actual = np.stack([ar[k] for k in POSE_FIELDS], axis=1)
                np.testing.assert_array_equal(ar["pose_progress_blocked"], high[:-1] | high[1:])
                row["max_pose_part_replay_error"] = np.abs(actual - expected).max()
                np.testing.assert_allclose(actual, expected, rtol=0, atol=0.001)
                total = total + actual.sum(axis=1)
            np.testing.assert_allclose(total, ar["reward"], rtol=0, atol=1e-8)
            if compare_pose_progress:
                if r.get("reward_profile") not in ("pose-progress", "pose-progress-success10","joint-alignment"):
                    total = total + expected.sum(axis=1)
                unit_success = total - ar["success_reward"] + (ar["success_reward"] > 0)
                row["discounted_return_B"] = float((0.99 ** np.arange(len(actions))) @ unit_success)
            if success10_comparison:
                event = ar["success_reward"] > 0
                assert int(event.sum()) == int(row["success"])
                if "success_event" in ar:
                    np.testing.assert_array_equal(event, ar["success_event"])
                    np.testing.assert_array_equal(ar["success_reward"], 10. * event)
                gamma = .99 ** np.arange(len(actions))
                row["return_at_success10"] = float(gamma @ (total - ar["success_reward"] + 10.*event))
                z = assembly(tf, pose)[:, 2, 3]
                inside = (costs[1:] < .5).all(1)
                row.update(inside_frames=int(inside.sum()), max_hold_ticks=int(ar["settled_ticks"].max()))
                reached = np.flatnonzero(abs(z[:-1]) < .00020)
                for label, mask in (("in_band", abs(z[:-1]) < .00020), ("past_goal", z[:-1] < 0),
                                    ("past_band", z[:-1] < -.00020)):
                    row[label+"_n"] = int(mask.sum())
                    if mask.any():
                        row[label+"_mean_z"] = float(actions[mask, 2].mean())
                        row[label+"_positive_z"] = int((actions[mask, 2] > 0).sum())
                if reached.size:
                    first = int(reached[0])
                    row["first_axial_frame"] = first
                    for name, sample in (("approach", actions[max(0,first-10):first,2]),
                                         ("at_depth", actions[first:first+10,2])):
                        if sample.size:
                            row[name+"_z_command"] = float(sample.mean())
                            row[name+"_up_fraction"] = float((sample > 0).mean())
                if "critic_context" in ar:
                    from pose_while_inserting.critic_study import critic_context
                    context = critic_context(assembly(tf, pose), ar["settled_ticks"], np.arange(len(tf)))
                    np.testing.assert_allclose(ar["critic_context"], context, atol=.001)
                    if event.any():
                        assert ar["terminated"][-1] and not ar["truncated"][-1] and ar["next_value"][-1] == 0
    if len(rows) != 8 or len({r["seed"] for r in rows}) != 8:
        raise ValueError(f"Incomplete evaluation in {folder}")
    return rows


def critic_results(actor_study=None):
    import ast
    dest = ROOT / "oracle-bridge-critic-success10-v1"
    episodes = []
    folders = [("initial", SOURCE.parent / "before"), ("B10", B / "eval10"), ("new10", dest / "eval10")]
    if actor_study:
        if actor_study == "alignment-results":
            paired = (("control", PLUG_ACTION), ("alignment", ALIGNMENT))
        elif actor_study == "plug-action-results":
            paired = (("tcp", ACTOR_MB256), ("plug", PLUG_ACTION))
        elif actor_study == "actor-plug-results":
            paired = (("actor175", ACTOR_MB256), ("actor181", ACTOR_PLUG))
        elif actor_study == "actor-minibatch-results":
            paired = (("mb64", ACTOR_EPOCHS), ("mb256", ACTOR_MB256))
        else:
            paired = (("actor1", CRITIC_SUCCESS10), ("actor4", ACTOR_EPOCHS))
        dest = paired[1][1]
        folders = [(tag, root / "eval10") for tag, root in paired]
    if (dest / "eval10_new/evaluation.csv").exists():
        folders.append(("new10_independent", dest / "eval10_new"))
    for tag, folder in folders:
        for row in evaluation_rows(folder, "bridge", compare_pose_progress=True, success10_comparison=True):
            episodes.append(dict(tag=tag, **row))
    write(dest / "fixed_results.csv", episodes)
    fits, groups = [], []
    for row in csv.DictReader((dest / "updates.csv").open()):
        epochs = ast.literal_eval(row["critic_fit_epochs"])
        assert len(epochs) == 1 + ast.literal_eval(row.get("update_schedule") or "{'critic_epochs': 4}")['critic_epochs']
        for epoch, table in enumerate(epochs):
            assert sum(table[k]["n"] for k in ("A", "B", "C", "aligned_waiting_for_grip") if k in table) == int(row["actions"])
            for name, values in table.items():
                if name != "gradient":
                    entry = dict(round=row["round"], epoch=epoch, group=name, **values)
                    if name == "all" and epoch:
                        entry.update({"gradient_"+k:v for k,v in table["gradient"].items()})
                    fits.append(entry)
        stats = ast.literal_eval(row["bridge_groups"])
        assert sum(s.get("success", 0) for s in stats.values()) == int(row["precise_success"])
        for group, v in stats.items():
            groups.append(dict(round=row["round"], group=group, actions=v["actions"], ended=v["ended"],
                success=v.get("success",0), handoffs=v["handoffs"], safety_ends=v["safety_ends"]))
    write(dest / "critic_fit.csv", fits)
    write(dest / "group_results.csv", groups)
    if actor_study:
        comparison = []
        import torch
        for tag, root in paired:
            initial = torch.load(root / "round_00.pt", map_location="cpu", weights_only=True)
            grad_limit = initial["config"]["grad_limit"]
            for row in csv.DictReader((root / "updates.csv").open()):
                actions, uses = int(row["actions"]), int(row["joint_samples"])
                policy = ast.literal_eval(row["minibatch_policy"])
                accepted = policy[:int(row["joint_steps"])]
                assert sum(m["n"] for m in accepted) == uses
                masses = ast.literal_eval(row["actor_gradient_norm_sums_success_other"])
                hist = (ast.literal_eval(row["sample_reuse_counts"]) if "sample_reuse_counts" in row
                        else [actions - uses, uses])
                assert sum(hist) == actions and sum(i*n for i, n in enumerate(hist)) == uses
                norms = [m["actor_grad_norm"] for m in accepted if "actor_grad_norm" in m]
                comparison.append(dict(
                    tag=tag, round=row["round"], actions=actions, actor_uses=uses,
                    actor_steps=len(accepted), critic_steps=row["critic_updates"],
                    effective_actor_epochs=uses/actions, sample_reuse_counts=hist,
                    kl_stop=row["kl_stop"], max_checked_kl=max(m["kl"] for m in policy),
                    accepted_kl=np.average([m["kl"] for m in accepted], weights=[m["n"] for m in accepted]) if uses else None,
                    accepted_clip_fraction=np.average([m["clip_fraction"] for m in accepted], weights=[m["n"] for m in accepted]) if uses else None,
                    unused_action_fraction=hist[0]/actions,
                    kl_stop_epoch=policy[-1].get("epoch", 1) if row["kl_stop"] else None,
                    kl_stop_epoch_minibatch=policy[-1].get("epoch_minibatch", row["kl_stop"]) if row["kl_stop"] else None,
                    mean_accepted_minibatch=uses/len(accepted) if accepted else None,
                    mean_grad_norm=np.mean(norms) if norms else None,
                    grad_clipped_steps=sum(g > grad_limit for g in norms) if norms else None,
                    success_segment_uses=row["successful_segment_actor_samples"],
                    success_grad_norm_sum=masses[0], other_grad_norm_sum=masses[1],
                    successes=row["precise_success"], ended=row["ended"]))
        write(dest / "round_results.csv", comparison)


def results(*, budget50=False):
    import ast

    from pose_while_inserting.bridge_00015 import BRIDGE_GROUPS

    for dest in ((B,) if budget50 else (A, B)):
        episodes = []
        if budget50:
            folders = [("eval00", SOURCE.parent / "before")]
            folders.extend((f"eval{k:02d}", dest / f"eval{k:02d}") for k in (5, 10, 20, 50))
            if (dest / "eval50_new/evaluation.csv").exists():
                folders.append(("eval50_new", dest / "eval50_new"))
            for tag, folder in folders:
                episodes.extend(dict(tag=tag, **r) for r in evaluation_rows(folder, "bridge", compare_pose_progress=True))
        else:
            for tag in ("eval05", "eval10", "transfer"):
                if (dest / tag / "evaluation.csv").exists():
                    episodes.extend(
                        dict(tag=tag, **r)
                        for r in evaluation_rows(dest / tag, "near-goal" if tag == "transfer" else "bridge")
                    )
        prefix = "budget50_" if budget50 else ""
        if episodes:
            write(dest / (prefix + "fixed_results.csv"), episodes)
        grouped = []
        rounds = []
        for r in csv.DictReader((dest / "updates.csv").open()):
            stats = ast.literal_eval(r["bridge_groups"])
            policy = ast.literal_eval(r["minibatch_policy"])
            active = [v for v in stats.values() if v["actions"]]
            actions = sum(v["actions"] for v in active)
            assert actions == int(r["actions"]) == int(r["full_replay_n"])
            summary = {
                k: r[k]
                for k in (
                    "round",
                    "actions",
                    "joint_samples",
                    "joint_steps",
                    "critic_updates",
                    "kl_skipped",
                    "full_max_logp_error",
                    "critic_ev_after",
                    "critic_mse_after",
                    "value_variance_after",
                    "target_variance",
                    "reference_at_cap",
                    "ended",
                    "endings",
                    "collect_s",
                    "update_s",
                )
            }
            summary.update(
                success=sum(v["success"] for v in active),
                max_minibatch_kl=max(t["kl"] for t in policy),
                clip_fraction=np.average(
                    [t["clip_fraction"] for t in policy], weights=[t["n"] for t in policy]
                ),
                behavior_std=policy[0]["std"],
                safety_fraction=(
                    sum(v["safety_ends"] for v in active) / int(r["ended"]) if int(r["ended"]) else None
                ),
            )
            for key in active[0]["reward_moments"]:
                mean = sum(v["actions"] * v["reward_moments"][key][0] for v in active) / actions
                var = (
                    sum(
                        v["actions"]
                        * (v["reward_moments"][key][1] + (v["reward_moments"][key][0] - mean) ** 2)
                        for v in active
                    )
                    / actions
                )
                summary[key + "_mean"], summary[key + "_variance"] = mean, var
            rounds.append(summary)
            for group in BRIDGE_GROUPS:
                vals = stats[group]
                grouped.append(
                    dict(
                        round=r["round"],
                        group=group,
                        actions=vals["actions"],
                        handoffs=vals["handoffs"],
                        ended=vals["ended"],
                        success=vals.get("success", 0),
                        successes_per_1000=vals.get("success_per_1000_actions"),
                        safety_ends=vals.get("safety_ends", 0),
                        safety_fraction=(
                            vals.get("safety_ends", 0) / vals["ended"] if vals["ended"] else None
                        ),
                        **{
                            f"{kind}_{axis}": vals[kind][axis + "_inward_fraction"]
                            for kind in ("mean", "sample")
                            for axis in ("xy", "rotation")
                            if kind in vals
                        },
                    )
                )
        write(dest / (prefix + "group_results.csv"), grouped)
        write(dest / (prefix + "round_results.csv"), rounds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sim_stages = ("results", "budget50-results", "critic-init", "critic-results", "actor-epochs-init",
                  "actor-epochs-results", "actor-minibatch-init", "actor-minibatch-results", "actor-plug-init", "actor-plug-results", "plug-action-init", "plug-action-results", "alignment-init", "alignment-check", "alignment-results")
    parser.add_argument("stage", choices=("init", "offline", *sim_stages))
    args = parser.parse_args()
    if args.stage in sim_stages:
        from isaaclab.app import AppLauncher

        app = AppLauncher(
            headless=True, kit_args=f"--/persistent/isaac/asset_root/cloud={ROOT.parent / 'official'}"
        ).app
        if args.stage == "critic-init":
            initialize_critic_study()
        elif args.stage == "alignment-init":
            initialize_alignment()
        elif args.stage == "alignment-check":
            alignment_check()
        elif args.stage == "alignment-results":
            critic_results(actor_study=args.stage)
            action_results(ALIGNMENT)
            alignment_outcomes()
        elif args.stage == "plug-action-init":
            initialize_plug_action()
        elif args.stage == "plug-action-results":
            critic_results(actor_study=args.stage)
            action_results()
        elif args.stage == "actor-plug-init":
            initialize_plug_actor()
        elif args.stage in ("actor-epochs-init", "actor-minibatch-init"):
            initialize_actor_study(minibatch_study=args.stage == "actor-minibatch-init")
        elif args.stage in ("critic-results", "actor-epochs-results", "actor-minibatch-results", "actor-plug-results"):
            critic_results(actor_study=args.stage if args.stage.startswith("actor-") else None)
            if args.stage == "actor-plug-results":
                plug_diagnostics()
        else:
            results(budget50=args.stage == "budget50-results")
        app.close()
    else:
        {"init": initialize, "offline": offline}[args.stage]()
