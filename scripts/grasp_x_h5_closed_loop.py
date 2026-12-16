"""Frozen near-hole H5 evaluation. Only evaluate and its batch worker can start resets."""

import argparse
import copy
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

os.environ["POSE_DIAGNOSTIC_DEVICE"] = "cpu"
import grasp_x_generalization as gx
import grasp_x_nonlinear as nl
import numpy as np
import torch
from bridge_exploration import write
from frozen_adaptation import ROOT, SOURCE, digest, load_manifest
from tracking_necessity import unused

OUT = ROOT / "grasp-x-h5-closed-loop-v1"
MODES = {"A": "fixed_prior", "B": "tactile_initial_hold", "L": "h5_initial_hold"}
H5 = nl.h.OUT / "locked.npz"
LINEAR = nl.OUT / "locked.npz"


def coefficients():
    with np.load(H5) as old, np.load(LINEAR) as ref:
        w = old["current_H5"]
        assert w.shape == (396 * 128,) and w.dtype == np.float64
        np.testing.assert_array_equal(w, ref["current_L"])
        assert old["current_H5_lambda"] == ref["current_L_lambda"]
    return w


def make_readout(j, encoder):
    # Same CPU float32 encoder and uint8 CAD as read_frame. The online GPU history remains independent.
    w = coefficients()
    enc = copy.deepcopy(encoder).cpu().eval().requires_grad_(False)
    renderer = j.CandidateRenderer("cpu")

    def readout(data, prior):
        d = {k: data[k][:1] for k in ("images", "joint_position_m", "reference_m", "valid")}
        d["low"] = data["low"][:1].cpu()
        p = prior[0].cpu().double().numpy()
        issue = nl.h.s.valid(renderer, p, d)
        if issue:
            return None, None, "initial_reference_invalid: " + issue
        rgb = renderer.render(p, d["joint_position_m"][0], d["reference_m"][0], d["valid"][0])["rgb"][None]
        f = nl.h.s.Frame((enc.cfg, enc, None, renderer), d)
        diff = (nl.h.local.spatial(f.m) - nl.h.local.spatial(f.encode(rgb))).astype(float)
        u = float(w @ diff)
        if not np.isfinite(u):
            return None, None, "nonfinite_h5"
        p[0] += u * 1e-6
        return torch.as_tensor(p[None], device=prior.device, dtype=prior.dtype), u, None

    return readout, enc


def check():
    from pose_while_inserting.task_checkpoint import verify_equal

    prior, _ = nl.h.constants()
    assert digest(gx.base.CAL) == gx.PIN
    rows = [
        r
        for r in nl.read(nl.OUT / "results.csv")
        if r["source"] == "new" and r["method"] == "L" and r["encoder"] == "current"
    ]
    tests = []
    with gx.once.frozen_source() as (j, models, renderer, m):
        readout, enc = make_readout(j, models["encoder"])
        for group in nl.OFFSETS:
            r = next(r for r in rows if r["group"] == group)
            with np.load(nl.OUT / group / r["seed"] / "frame.npz") as a:
                d = nl.h.local.prev.inputs(a)
                d.update(available=a["available"], observed=a["observed"], opening_m=a["opening_m"])
                d["low"] = d["low"].cuda()
                pose, u, issue = readout(d, j.as_tensor([prior.tolist()], "cuda"))
                assert not issue
                want = prior.copy()
                want[0] += float(r["u"]) * 1e-6
                np.testing.assert_array_equal(pose[0].cpu().numpy(), want.astype(np.float32))
                np.testing.assert_allclose(u, float(r["u"]), atol=1e-6, rtol=0)
                detail = {}
                accepted, status = j.advance(
                    renderer,
                    models["encoder"],
                    None,
                    d,
                    0,
                    pose,
                    {},
                    models["encoder"].cfg.history,
                    fixed=True,
                    details=detail,
                )
                assert status == "ok" and accepted is pose and not detail.get("decoder_calls")
                tests.append({"group": group, "seed": r["seed"], "u": u, "diff_um": u - float(r["u"])})
        verify_equal(models["encoder"].state_dict(), enc.state_dict())
    seeds, lists, excluded = unused(1975000, 32)
    order = [[g, k, i] for g in gx.OFFSETS for k in MODES for i in seeds]
    assert len(set(map(tuple, order))) == 288
    spec = {
        "source": str(SOURCE),
        "source_sha256": m["source_sha256"],
        "prior": prior.tolist(),
        "calibration": gx.PIN,
        "H5": digest(H5),
        "current_L": digest(LINEAR),
        "verification": tests,
        "order": order,
        "seeds": seeds,
        "lists": lists,
        "excluded": excluded,
        "scene": nl.SCENE,
        "offsets": gx.OFFSETS,
        "modes": MODES,
        "limit": 255,
        "initial_only": False,
        "primary": "L-A on joint legal +/-1; secondary L-B; average available signs within seed; 95% bootstrap seed means",
        "bootstrap_seed": 1975000,
        "bootstrap_reps": 20000,
    }
    OUT.mkdir(exist_ok=False)
    (OUT / "manifest.json").write_text(json.dumps(spec, indent=2))
    print("LOCKED", seeds, tests, flush=True)


def locked():
    m = json.loads((OUT / "manifest.json").read_text())
    assert m["source_sha256"] == load_manifest()["source_sha256"]
    assert m["H5"] == digest(H5) and m["current_L"] == digest(LINEAR)
    assert m["scene"] == nl.SCENE and m["modes"] == MODES and m["offsets"] == gx.OFFSETS
    np.testing.assert_array_equal(m["prior"], nl.h.constants()[0])
    assert len(set(m["seeds"])) == 32 and m["order"] == [
        [g, k, i] for g in gx.OFFSETS for k in MODES for i in m["seeds"]
    ]
    return m


def folder(g, k, i):
    return OUT / g / k / str(i)


def run_batch(env, m, g, k):
    from pose_while_inserting.task_checkpoint import verify_equal

    env.fast_reset = True
    env.oracle_control = None
    env.grasp_x_offset_mm = gx.OFFSETS[g]
    assert env.cfg.horizon - 1 == 255 and env.inserted_at_horizon and env.near_hole and env.reference_policy
    mode = MODES[k]
    source = "fixed_prior" if k == "A" else "predicted"
    with gx.once.frozen_source() as (j, models, renderer, _):
        initial = {name: copy.deepcopy(model.state_dict()) for name, model in models.items()}
        enc = models["encoder"]
        readout, cpu = make_readout(j, enc) if k == "L" else (None, None)
        library = None
        if k == "B":
            with np.load(Path(j.__file__).with_name("data") / "inhand_00015.npz") as z:
                library = z["poses"]
        with np.load(j.DIRECTORY.parent / "ws-rgb/no_contact.npz") as z:
            bg = z["rgb"]
        extractor = j.RGBSupport()
        count = Counter()

        def counter(key):
            def hook(module, args, result):
                count[key] += 1

            return hook

        enc.out.register_forward_hook(counter("history"))
        models["decoder"].register_forward_hook(counter("decoder"))
        if cpu is not None:
            cpu.out.register_forward_hook(counter("localizer"))
        for seed in m["seeds"]:
            dest = folder(g, k, seed)
            if dest.exists():
                continue
            dest.mkdir(parents=True)
            j.CACHE = dest
            print("EVAL_ATTEMPT", g, k, seed, flush=True)
            count.clear()
            ep = j.collect(
                env,
                tuple(models.values()),
                renderer,
                library,
                extractor,
                bg,
                seed,
                255,
                True,
                pose_ablation="privileged_actor",
                control_pose_source=source,
                pose_update_mode=mode,
                fixed_prior=m["prior"] if k != "B" else None,
                h5_readout=readout,
            )
            ep.save("eval")
            row = j.episode_stats(ep, 30)
            row.update(
                group=g,
                arm=k,
                mode=mode,
                control_pose_source=source,
                legal=hasattr(ep, "reset_boundary"),
                success=ep.reason == "success",
                reset_error=getattr(ep, "reset_error", None),
                grasp=env.grasp_record,
                history=count["history"],
                localizer=count["localizer"],
                decoder_calls=count["decoder"],
                h5_um=getattr(ep, "h5_um", None),
                localization_ms=getattr(ep, "localization_ms", None),
            )
            (dest / "record.json").write_text(json.dumps(row, default=lambda a: a.tolist(), indent=2))
            assert row["decoder_calls"] == sum(ep.decoder_calls)
            if ep.transitions:
                assert count["decoder"] == (2 if k == "B" else 0) and count["localizer"] == (
                    2 if k == "L" else 0
                )
                assert count["history"] == len(ep.transitions)
                assert row["success"] == bool(
                    len(ep.transitions) == 255
                    and ep.final_info.get("natural_last")
                    and ep.final_info.get("inserted")
                )
            for name, model in models.items():
                verify_equal(initial[name], model.state_dict())
            if cpu is not None:
                verify_equal(initial["encoder"], cpu.state_dict())
            print("EVAL_RESULT", g, k, seed, row["steps"], row["reason"], flush=True)
    print("BATCH_COMPLETE", g, k, flush=True)


def evaluate():
    m = locked()
    for g in gx.OFFSETS:
        for k in MODES:
            if any(not folder(g, k, i).exists() for i in m["seeds"]):
                log = OUT / f"{g}_{k}.log"
                with log.open("a") as f:
                    subprocess.run(
                        [sys.executable, "-u", __file__, "batch", g, k],
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                if f"BATCH_COMPLETE {g} {k}" not in log.read_text():
                    raise RuntimeError(log)


PHYS = (
    "first_inserted",
    "lateral_mm",
    "axial_mm",
    "abs_axial_mm",
    "angle_deg",
    "depth_mm",
    "net_N",
    "lip_N",
    "motion_mm",
    "motion_deg",
    "steps",
)
POSE = ("x_um", "abs_um", "mm", "deg", "ADD_mm", "localization_ms", "history", "localizer", "decoder_calls")
OUTCOMES = (
    "grasp_failed",
    "stable_window",
    "handoff_failed",
    "localization",
    "grasp_slip",
    "hand_socket",
    "overload",
    "horizon",
    "other",
    "success",
)


def outcome(row):
    if not row["legal"]:
        if "short grasp window" in row["reset_error"]:
            return "stable_window"
        return "handoff_failed" if "stable_hand" in row["grasp"] else "grasp_failed"
    reason = row["reason"]
    if reason.startswith(("initial_", "illegal_", "missing_image", "nonfinite_h5")):
        return "localization"
    return reason if reason in OUTCOMES else "other"


def one(actor, row, a, p, cad):
    from frozen_adaptation_results import rotation

    n = row["steps"]
    k = row["arm"]
    b = json.loads(str(a["reset_boundary"]))
    assert not b["initial_inserted"] and len(a["action"]) == n <= 255 and len(a["pose_status"]) == n + 1
    assert str(a["pose_update_mode"]) == MODES[k] and str(a["reason"]) == row["reason"]
    assert not a["decoder_calls"][1:].any() and "relocalization" not in a and "rejected" not in a
    gt = a["label_pose"].astype(float)
    need = (gt[0, 0] - p[0]) * 1e6
    row.update(
        need_um=need,
        opening_m=float(a["opening_m"][0]),
        terminal_status=a["pose_status"][-1],
        bin=int(np.searchsorted([50, 250, 750], abs(need))),
        **gx.vector("hand_m", gt[0], gx.base.POSE),
        **gx.vector("plug_F_mm", gx.once.initial(a), gx.base.POSE),
    )
    if k != "B":
        assert "initial_ids" not in a and not row["decoder_calls"]
    if not n:
        return
    pose = a["online_pose"][0].astype(float)
    assert (a["online_pose"][:n] == pose).all() and not a["truncated"].any()
    assert a["terminated"][-1] and not a["terminated"][:-1].any() and a["next_value"][-1] == 0
    assert row["success"] == bool(n == 255 and a["natural_last"][-1] and a["inserted"][-1])
    if k == "B":
        assert a["pose_source"][0] == "initialization" and (a["pose_source"][1:n] == "hold").all()
        assert row["init_id"] in a["initial_ids"]
    else:
        expected = p.copy()
        if k == "L":
            expected[0] += row["h5_um"] * 1e-6
        np.testing.assert_array_equal(pose, expected.astype(np.float32))
        assert (a["pose_source"][:n] == MODES[k]).all()
    check = gx.once.check_control(actor, a, row["control_pose_source"])
    hit = np.flatnonzero(a["inserted"])
    rot = rotation(gt)
    u = (pose[0] - p[0]) * 1e6
    x = u - need
    row.update(
        **gx.base.errors(pose, gt[0], cad),
        **gx.vector("control", pose, gx.base.POSE),
        actor_max_diff=check,
        x_um=x,
        abs_um=abs(x),
        u_um=u,
        correct=int(nl.h.s.sign(u) * need > 0),
        gain=u / need if abs(need) > 50 else None,
        overshoot_um=max(0, np.sign(need) * x),
        improve=int(abs(x) < abs(need)),
        worse=int(abs(x) > abs(need)),
        motion_mm=np.linalg.norm(gt[:, :3] - gt[0, :3], axis=1).max() * 1000,
        motion_deg=np.rad2deg((rot * rot[0].inv()).magnitude()).max(),
        first_inserted=int(hit[0]) + 1 if hit.size else None,
        abs_axial_mm=abs(row["axial_mm"]),
        depth_mm=float(a["edge_min_depth_m"][-1]) * 1000,
        net_peak_step=int(a["net_N"].argmax()) + 1,
        normal_peak_step=int(a["lip_N"].argmax()) + 1,
    )
    for name in ("policy_action", "executed_tcp_action", "actor_input"):
        row.update(gx.vector(name, a[name][0], map(str, range(a[name].shape[1]))))


def compare(r, s, a, b):
    from tracking_necessity import motion

    result = {
        "seed": r["seed"],
        "group": r["group"],
        "ref": r["arm"],
        "other": s["arm"],
        "legal_ref": r["legal"],
        "legal_other": s["legal"],
        "success_ref": r["success"],
        "success_other": s["success"],
        "reason_ref": r["reason"],
        "reason_other": s["reason"],
    }
    if all("stable_hand" in x["grasp"] for x in (r, s)):
        result.update(
            motion(np.array(s["grasp"]["stable_hand"]), np.array(r["grasp"]["stable_hand"]), "stable")
        )
    if not (r["legal"] and s["legal"]):
        return result
    result.update(gx.base.pair(r["seed"], [r, s], a, b))
    result.pop("fixed")
    result.pop("tactile")
    delta = b["rgb"][0].astype(int) - a["rgb"][0].astype(int)
    result.update(
        rgb_changed=int(np.count_nonzero(delta)),
        rgb_mae=np.mean(abs(delta)),
        rgb_max=abs(delta).max(),
        hand_x_diff_um=s["need_um"] - r["need_um"],
    )
    for key in (*PHYS, *POSE):
        if r.get(key) is not None and s.get(key) is not None:
            result["delta_" + key] = s[key] - r[key]
    if min(r["steps"], s["steps"]):
        for key in ("policy_action", "executed_tcp_action", "actor_input"):
            result[key + "_first_l2"] = np.linalg.norm(b[key][0] - a[key][0])
    return result


def means(block, keys):
    return {k: nl.h.s.avg([r for r in block if r.get(k) is not None], k) for k in keys}


def contrast(g, ref, pairs):
    sub = [p for p in pairs if p["group"] == g and p["ref"] == ref and p["other"] == "L"]
    common = [p for p in sub if p["legal_ref"] and p["legal_other"]]
    counts = Counter((p["success_ref"], p["success_other"]) for p in common)
    wins = counts[False, True]
    losses = counts[True, False]
    return {
        "group": g,
        "ref": ref,
        "n": len(common),
        "both": counts[True, True],
        "only_L": wins,
        "only_ref": losses,
        "neither": counts[False, False],
        "only_L_legal": sum(p["legal_other"] and not p["legal_ref"] for p in sub),
        "only_ref_legal": sum(p["legal_ref"] and not p["legal_other"] for p in sub),
        "neither_legal": sum(not (p["legal_ref"] or p["legal_other"]) for p in sub),
        "delta": (wins - losses) / len(common) if common else None,
    }


def intervals(pairs, m):
    # Cluster by base seed first. Also give a conservative bounded-mean interval at the ceiling.
    result = []
    raw = []
    for ref in ("A", "B"):
        for kind in ("both_legal", "all_three_legal", "attempt"):
            values = []
            for i in m["seeds"]:
                sub = [
                    p
                    for p in pairs
                    if p["group"] != "zero" and p["seed"] == i and p["ref"] == ref and p["other"] == "L"
                ]
                sub = [
                    p
                    for p in sub
                    if kind == "attempt"
                    or (p["legal_other"] and p["legal_ref"] and (kind == "both_legal" or p["all_legal"]))
                ]
                if sub:
                    val = np.mean([int(p["success_other"]) - int(p["success_ref"]) for p in sub])
                    values.append(val)
                    raw.append({"seed": i, "ref": ref, "kind": kind, "n": len(sub), "difference": val})
            if not values:
                continue
            n = len(values)
            mean = np.mean(values)
            draws = (
                np.random.default_rng(m["bootstrap_seed"])
                .choice(values, size=(m["bootstrap_reps"], n))
                .mean(1)
            )
            lo, hi = np.percentile(draws, [2.5, 97.5])
            width = np.sqrt(2 * np.log(40) / n)
            result.append(
                {
                    "ref": ref,
                    "kind": kind,
                    "n": n,
                    "mean": mean,
                    "lo": lo,
                    "hi": hi,
                    "conservative_lo": max(-1, mean - width),
                    "conservative_hi": min(1, mean + width),
                }
            )
    write(OUT / "cluster.csv", raw)
    write(OUT / "intervals.csv", result)


def summarize(rows, pairs, m):
    groups = []
    paired = []
    near = []
    for g in gx.OFFSETS:
        for k in MODES:
            block = [r for r in rows if r["group"] == g and r["arm"] == k]
            legal = [r for r in block if r["legal"]]
            valid = [r for r in legal if r["steps"]]
            counts = Counter(r["outcome"] for r in block)
            groups.append(
                dict(
                    group=g,
                    arm=k,
                    n=len(block),
                    legal=len(legal),
                    localized=len(valid),
                    **{x: counts[x] for x in OUTCOMES},
                    actions=sum(r["steps"] for r in block),
                    first_n=sum(r["first_inserted"] is not None for r in valid),
                    **means(valid, POSE + PHYS + ("need_um", "u_um", "correct", "gain", "overshoot_um")),
                    **{x + "_n": sum(r[x] > 0 for r in valid) for x in ("improve", "worse", "overshoot_um")},
                    n_gain=sum(r["gain"] is not None for r in valid),
                )
            )
            for subset, tag in (("all_legal", "all_legal"), ("all_success", "all_success")):
                selected = [r for r in block if r[tag]]
                paired.append(
                    dict(
                        group=g,
                        arm=k,
                        subset=subset,
                        n=len(selected),
                        wins=sum(r["success"] for r in selected),
                        **means(selected, PHYS + POSE),
                    )
                )
            if k == "L":
                for b in range(4):
                    ids = [r for r in valid if r["bin"] == b]
                    if ids:
                        near.append(
                            dict(
                                group=g,
                                bin=b,
                                n=len(ids),
                                wins=sum(r["success"] for r in ids),
                                abs_need=np.mean([abs(r["need_um"]) for r in ids]),
                                abs_update=np.mean([abs(r["u_um"]) for r in ids]),
                                **means(
                                    ids, ("abs_um", "gain", "correct", "overshoot_um", "improve", "worse")
                                ),
                            )
                        )
    write(OUT / "summary.csv", groups)
    write(OUT / "strata.csv", near)
    write(OUT / "matched.csv", paired)
    write(OUT / "contrasts.csv", [contrast(g, ref, pairs) for g in gx.OFFSETS for ref in ("A", "B")])
    intervals(pairs, m)
    jointly = [p for p in pairs if p["success_ref"] and p["success_other"]]
    write(OUT / "success_pairs.csv", jointly)
    keys = ["delta_" + k for k in PHYS]
    write(
        OUT / "success_deltas.csv",
        [
            dict(
                group=g,
                ref=a,
                other=b,
                n=len(block),
                **means(block, keys),
                **{k + "_lower": sum(p[k] < 0 for p in block) for k in keys},
            )
            for (g, a, b), block in nl.h.s.groups(jointly, "group", "ref", "other")
        ],
    )
    for x in groups:
        print(x["group"], x["arm"], x["success"], x["legal"], x["n"], x["actions"], flush=True)


def report():
    from pose_while_inserting.ppo_env import AssemblyEnv

    m = locked()
    p = np.array(m["prior"])
    cad = gx.base.surface()
    rows = []
    pairs = []
    cases = []
    with gx.once.frozen_source() as (_, models, _, _):
        for g, dx in gx.OFFSETS.items():
            for i in m["seeds"]:
                block = {}
                arrays = {}
                for k in MODES:
                    path = folder(g, k, i)
                    r = json.loads((path / "record.json").read_text())
                    assert (r["group"], r["arm"], r["seed"]) == (g, k, i)
                    x, ry = AssemblyEnv.grasp_placement(np.random.default_rng(i), dx)
                    assert r["grasp"]["placement"] == [list(x), ry]
                    r["outcome"] = outcome(r)
                    if "stable_hand" in r["grasp"]:
                        r.update(gx.vector("stable", r["grasp"]["stable_hand"], gx.base.POSE))
                    if r["legal"]:
                        with np.load(path / f"eval_{i}.npz") as data:
                            a = {
                                name: data[name]
                                for name in data
                                if name not in ("rgb", "observed", "initial_mask", "valid", "reference_m")
                            }
                            a["rgb"] = data["rgb"][:1]
                        arrays[k] = a
                        one(models["actor"], r, a, p, cad)
                    rows.append(r)
                    block[k] = r
                flags = {key: all(r[key] for r in block.values()) for key in ("legal", "success")}
                for r in block.values():
                    r.update(all_legal=flags["legal"], all_success=flags["success"])
                for ref, other in (("A", "B"), ("A", "L"), ("B", "L")):
                    r, s = block[ref], block[other]
                    pair = compare(r, s, arrays.get(ref), arrays.get(other))
                    pair.update(all_legal=flags["legal"], all_success=flags["success"])
                    pairs.append(pair)
                    if other != "L" or not (r["legal"] and s["legal"]):
                        continue
                    tags = []
                    if s["success"] != r["success"]:
                        tags.append("win" if s["success"] else "loss")
                    if (
                        "delta_abs_um" in pair
                        and pair["delta_abs_um"] < 0
                        and (pair["delta_net_N"] > 0 or pair["delta_lip_N"] > 0)
                    ):
                        tags.append("better_X_higher_peak")
                    if s.get("overshoot_um", 0) > 0:
                        tags.append("overshoot")
                    if s["bin"] == 0 and s.get("worse"):
                        tags.append("near_worse")
                    if tags:
                        case = dict(pair, tags=" ".join(tags))
                        for row in (r, s):
                            case.update(
                                {
                                    row["arm"] + "_" + name: value
                                    for name, value in row.items()
                                    if name
                                    in PHYS
                                    + POSE
                                    + ("need_um", "u_um", "overshoot_um", "net_peak_step", "normal_peak_step")
                                    or name.startswith(
                                        ("actor_input_", "policy_action_", "executed_tcp_action_")
                                    )
                                }
                            )
                        cases.append(case)
    assert len(rows) == 288 and sum(r["steps"] for r in rows) <= 73440
    write(OUT / "evaluation.csv", rows)
    write(OUT / "pairs.csv", pairs)
    write(OUT / "cases.csv", cases)
    summarize(rows, pairs, m)
    print("COMPLETE report", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("check", "evaluate", "batch", "report"))
    parser.add_argument("group", nargs="?", choices=gx.OFFSETS)
    parser.add_argument("arm", nargs="?", choices=MODES)
    args = parser.parse_args()
    if args.stage == "evaluate":
        evaluate()
        return
    physical = args.stage == "batch"
    if physical:
        m = locked()
        g, k = args.group, args.arm
        assert (g, k) == next((a, b) for a, b, s in m["order"] if not folder(a, b, s).exists())
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        device="cuda:0",
        enable_cameras=physical,
        fast_shutdown=False,
        kit_args="--/persistent/isaac/asset_root/cloud=" + str(ROOT.parent.parent / "official"),
    ).app
    try:
        if physical:
            from pose_while_inserting.fr3 import run_scene

            run_scene(app, 0, "cuda:0", **nl.SCENE, initial_frames=lambda env: run_batch(env, m, g, k))
        elif args.stage == "check":
            check()
        else:
            report()
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        if physical:
            import gc

            from isaaclab.sim import SimulationContext

            sim = SimulationContext.instance()
            view = sim.physics_sim_view if sim is not None else None
            SimulationContext.clear_instance()
            if sim is not None:
                sim.stop()
                sim.clear_all_callbacks()
            del sim
            app.context.close_stage()
            app.update()
            gc.collect()
            if view is not None:
                view._backend = None
        app.close()


if __name__ == "__main__":
    main()
