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


def evaluation_rows(folder, task, *, compare_pose_progress=False):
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
            if r.get("reward_profile") == "pose-progress":
                actual = np.stack([ar[k] for k in POSE_FIELDS], axis=1)
                np.testing.assert_array_equal(ar["pose_progress_blocked"], high[:-1] | high[1:])
                row["max_pose_part_replay_error"] = np.abs(actual - expected).max()
                np.testing.assert_allclose(actual, expected, rtol=0, atol=0.001)
                total = total + actual.sum(axis=1)
            np.testing.assert_allclose(total, ar["reward"], rtol=0, atol=1e-8)
            if compare_pose_progress:
                if r.get("reward_profile") != "pose-progress":
                    total = total + expected.sum(axis=1)
                row["discounted_return_B"] = float((0.99 ** np.arange(len(actions))) @ total)
    if len(rows) != 8 or len({r["seed"] for r in rows}) != 8:
        raise ValueError(f"Incomplete evaluation in {folder}")
    return rows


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
    parser.add_argument("stage", choices=("init", "offline", "results", "budget50-results"))
    args = parser.parse_args()
    if args.stage in ("results", "budget50-results"):
        from isaaclab.app import AppLauncher

        app = AppLauncher(
            headless=True, kit_args=f"--/persistent/isaac/asset_root/cloud={ROOT.parent / 'official'}"
        ).app
        results(budget50=args.stage == "budget50-results")
        app.close()
    else:
        {"init": initialize, "offline": offline}[args.stage]()
