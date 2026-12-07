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
            if r.get("reward_profile") in ("pose-progress", "pose-progress-success10"):
                actual = np.stack([ar[k] for k in POSE_FIELDS], axis=1)
                np.testing.assert_array_equal(ar["pose_progress_blocked"], high[:-1] | high[1:])
                row["max_pose_part_replay_error"] = np.abs(actual - expected).max()
                np.testing.assert_allclose(actual, expected, rtol=0, atol=0.001)
                total = total + actual.sum(axis=1)
            np.testing.assert_allclose(total, ar["reward"], rtol=0, atol=1e-8)
            if compare_pose_progress:
                if r.get("reward_profile") not in ("pose-progress", "pose-progress-success10"):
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
        if actor_study == "actor-minibatch-results":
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
                  "actor-epochs-results", "actor-minibatch-init", "actor-minibatch-results")
    parser.add_argument("stage", choices=("init", "offline", *sim_stages))
    args = parser.parse_args()
    if args.stage in sim_stages:
        from isaaclab.app import AppLauncher

        app = AppLauncher(
            headless=True, kit_args=f"--/persistent/isaac/asset_root/cloud={ROOT.parent / 'official'}"
        ).app
        if args.stage == "critic-init":
            initialize_critic_study()
        elif args.stage in ("actor-epochs-init", "actor-minibatch-init"):
            initialize_actor_study(minibatch_study=args.stage == "actor-minibatch-init")
        elif args.stage in ("critic-results", "actor-epochs-results", "actor-minibatch-results"):
            critic_results(actor_study=args.stage if args.stage.startswith("actor-") else None)
        else:
            results(budget50=args.stage == "budget50-results")
        app.close()
    else:
        {"init": initialize, "offline": offline}[args.stage]()
