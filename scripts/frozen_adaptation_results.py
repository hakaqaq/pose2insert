"""Verify same-frame control and summarize only the frozen continuation and locked evaluations."""
import csv
from collections import Counter
import json

import numpy as np
from scipy.spatial.transform import Rotation

from frozen_adaptation import ROOT, MODES, branch, load_manifest, digest


def write(name, rows):
    with (ROOT/name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def rotation(pose):
    return Rotation.from_quat(pose[:, [4,5,6,3]])


def control_checks(a, control, training):
    """Reconstruct the Plug-to-TCP transform independently from the commanded pose."""
    policy = a["policy_action"]
    n = len(policy)
    actual = a["executed_tcp_action"]
    ref = a["reference_error"][:n]
    pose = a["behavior_pose"] if training else a["online_pose"][:n]
    tcp = a["low"][:,7:14] if training else a["tcp_in_fixture"][:n]
    sources = a["control_pose_source"] if training else a["frame_control_pose_source"][:n]
    assert (sources == control).all() and (a["pose_status"][:n] == "ok").all()
    if control == "gt":
        np.testing.assert_array_equal(pose, a["label_pose"][:n])
    np.testing.assert_array_equal(a["actor_input"][:,6:12],ref)
    np.testing.assert_array_equal(a["actor_input"][:,12:],a["previous_action"][:n])
    np.testing.assert_array_equal(actual, a["next_previous_action"] if training else a["previous_action"][1:])
    ticks = (a["next_physics_step"] - a["slot_seed_action_physics"][:,3] if training
             else np.diff(a["physics_step"]))
    np.testing.assert_array_equal(ticks, a["substeps"])
    np.testing.assert_allclose(np.tanh(a["pre"]),policy,atol=2e-7)
    base = Rotation.from_rotvec(ref[:,3:]*np.deg2rad(.1))*rotation(tcp)
    lever = base.apply(pose[:,:3])
    np.testing.assert_allclose(lever,a["command_lever_F"],atol=1e-7)
    effective = policy * a["action_alpha"][:,None]
    np.testing.assert_allclose(effective, a["effective_plug_action"], atol=2e-7)
    delta = Rotation.from_rotvec(effective[:,3:]*np.deg2rad(.5))
    mapped = effective.copy()
    mapped[:,:3] += (lever-delta.apply(lever))/.0008
    np.testing.assert_allclose(mapped,actual,atol=2e-6)
    return pose, ref


def diagnostics(a, row, control, saturation):
    n = int(row["steps"])
    if not n:
        return {}
    pose, ref = control_checks(a,control,False)
    gt = a["label_pose"][:n]
    delta = np.einsum("nij,nj->ni",a["label_T_F_TCP"][:n,:3,:3],pose[:,:3]-gt[:,:3])*1000
    xy = np.linalg.norm(delta[:,:2],axis=1)
    z = abs(delta[:,2])
    angle = np.rad2deg((rotation(pose)*rotation(gt).inv()).magnitude())
    miss = (xy>=.15)|(z>=.20)|(angle>=.25)
    cap = np.linalg.norm(ref.reshape(-1,2,3),axis=2)
    boundary = json.loads(str(a["reset_boundary"]))
    assert not boundary["initial_inserted"]
    if row["reason"] == "success":
        assert n==255 and a["natural_last"][-1] and a["inserted"][-1] and a["success_reward"].sum()==10
    result = dict(depth_mm=1000*a["edge_min_depth_m"][-1],height_mm=1000*a["height_dist_m"][-1],
                  start_axial_mm=boundary["plug_pos_F_mm"][2], final_axial_mm=float(row["axial_mm"]),
                  old_miss_first=int(miss[0]),old_miss_last_action=int(miss[-1]),old_miss_share=miss.mean(),
                  policy_saturated=(abs(a["policy_action"])>=saturation).any(1).mean(),
                  tcp_saturated=(abs(a["executed_tcp_action"])>=saturation).any(1).mean(),
                  alpha_scaled=(a["action_alpha"]<1).mean(),ref_mm=cap[:,0].mean()*.1,ref_deg=cap[:,1].mean()*.1,
                  ref_p_cap=(cap[:,0]>=1-1e-6).mean(),ref_R_cap=(cap[:,1]>=1-1e-6).mean())
    for key,values in (("xy_mm",xy),("abs_z_mm",z),("translation_mm",np.linalg.norm(delta,axis=1)),
                       ("angle_deg",angle)):
        result["first_"+key]=values[0]
        result["tracking_"+key]=values[1:].mean() if n>1 else None
    return result


def outcome(reason, physical):
    if not physical:
        return "reset"
    if reason.startswith(("initial_", "illegal_", "missing_image","invalid_sim_pose")):
        return "estimator"
    return reason if reason in ("success","horizon","grasp_slip","hand_socket","overload") else "other"


def evaluation(m, stage, jobs):
    records, results = [], []
    for tag in jobs:
        folder = ROOT/stage/tag
        assert (folder/"complete").is_file()
        with (folder/"evaluation.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert [int(r["seed"]) for r in rows] == m[stage]
        current = []
        for row in rows:
            seed, source = int(row["seed"]),row["control_pose_source"]
            legal = row["physical_handoff"] == "True"
            category = outcome(row["reason"],legal)
            entry = dict(policy=tag,source=source,seed=seed,handoff=int(legal),
                         ready=int(row["handoff"]=="True"),steps=int(row["steps"]),
                         success=int(category=="success"),category=category,reason=row["reason"])
            with np.load(folder/f"eval_{seed}.npz") as data:
                entry.update(diagnostics(data,row,source,m["action_saturation"]))
            current.append(entry)
        records.extend(current)
        counts = Counter(r["category"] for r in current)
        handoffs = sum(r["handoff"] for r in current)
        aggregate = dict(policy=tag,attempts=len(current),handoffs=handoffs,ready=sum(r["ready"] for r in current),
                         success=counts["success"],success_seeds=" ".join(str(r["seed"]) for r in current if r["success"]),
                         **{k:counts[k] for k in ("reset","estimator","grasp_slip","hand_socket","overload","horizon","other")},
                         success_outside_first=sum(r["success"] and r["old_miss_first"] for r in current),
                         success_outside_last_action=sum(r["success"] and r["old_miss_last_action"] for r in current))
        for key in dict.fromkeys(k for r in current for k in r):
            if key not in ("policy","source","seed","handoff","ready","success","category","reason"):
                values = [r[key] for r in current if r.get(key) is not None]
                aggregate["mean_"+key] = np.mean(values) if values else None
        results.append(aggregate)
        print(stage,tag,dict(counts),handoffs)
    write(stage+"_episodes.csv", records)
    write(stage+"_summary.csv", results)


def training(m):
    import torch
    from pose_while_inserting.task_checkpoint import validate_round
    all_rounds, totals = [], []
    for seed in m["seeds"]:
        for mode in MODES:
            out = branch(seed,mode)
            state = torch.load(out/"round_40.pt",map_location="cpu",weights_only=True)
            validate_round(state,40)
            assert state["adaptation"]["manifest_sha256"] == digest(ROOT/"manifest.json")
            assert state["control_pose_source"] == mode and state["adaptation"]["seed"] == seed
            current = []
            for row in state["summaries"][30:]:
                k = row["round"]
                assert row["perception_verified"] and row["full_replay_n"] == row["actions"]
                assert not row["d_encoder"] and not row["d_decoder"] and not row["perception_adam_steps"]
                first_error = row["minibatch_policy"][0]["max_abs_logp_delta"]
                assert max(row["full_max_logp_error"], first_error) < .001
                with np.load(out/f"action_round_{k:02d}.npz") as a:
                    control_checks(a, mode, True)
                    assert len(a["pre"]) == row["actions"]
                    assert not set(a["slot_seed_action_physics"][:,1]).intersection(m["test"]+m["regression"])
                    assert (a["next_value"][a["terminated"]]==0).all()
                    assert a["success_event"].sum()==row["inserted_success"]
                current.append(dict(seed=seed,control=mode,**{key:row[key] for key in (
                    "round","actions","joint_samples","joint_updates","critic_updates","full_max_logp_error",
                    "perception_verified","d_actor","d_critic","d_encoder","d_decoder","continued",
                    "terminals_checked","truncations_checked","kl_stop","reset_started","ended","inserted_success",
                    "critic_ev_before","critic_ev_after","collect_s","update_s","peak_torch_MiB")},
                    unique_actor=row["actions"]-row["sample_reuse_counts"][0], first_logp_error=first_error,
                    handoffs=row["reset_outcomes"].get("handoff",0), endings=json.dumps(row["endings"])))
            all_rounds.extend(current)
            summed = {key:sum(r[key] for r in current) for key in ("actions","unique_actor","joint_samples",
                      "joint_updates","critic_updates","reset_started","handoffs","ended","inserted_success",
                      "collect_s","update_s")}
            assert summed["actions"]==state["adaptation"]["actions"]
            endings = Counter(r["reason"] for r in state["finished"] if r["round"]>30)
            assert endings["success"]==summed["inserted_success"] and sum(endings.values())==summed["ended"]
            totals.append(dict(seed=seed,control=mode,**summed,kl_stops=sum(r["kl_stop"] is not None for r in current),
                               max_replay=max(r["full_max_logp_error"] for r in current),
                               max_first=max(r["first_logp_error"] for r in current),endings=json.dumps(endings)))
            print(totals[-1])
    write("training_rounds.csv",all_rounds)
    write("training_summary.csv",totals)


if __name__ == "__main__":
    manifest = load_manifest()
    evaluation(manifest,"regression",MODES)
    training(manifest)
    evaluation(manifest,"test",["source_gt","source_predicted",
                                *(f"{s}_{c}" for s in manifest["seeds"] for c in MODES)])
