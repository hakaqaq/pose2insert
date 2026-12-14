"""One direct CAD rescue per episode. Fixed, serial, four-seed development regression."""

import argparse
from contextlib import contextmanager
import csv
import fcntl
import json
from pathlib import Path

import numpy as np

from frozen_adaptation import ROOT, SOURCE, evaluate, load_manifest
from tracking_near_plane_audit import change, render, vector, write
from tracking_reject_once import BASE, OUT as REJECT, check_control, load, verify_history
from tracking_relocalization import POINTS, POSE, OUT as OFFLINE, commands, measure, name

OUT = ROOT / "tracking-relocalization-once-v1"
SEEDS = (1971434, 1971437, 1971436, 1971444)
MODES = {"off": ["--privileged-actor"], "on": ["--privileged-actor", "--relocalize-near-once"]}
ORDER = [[mode, s] for mode in MODES for s in SEEDS]


def check(j, models, renderer, library, directory, seed):
    import torch
    from unittest.mock import patch
    from frozen_pose_source import poses

    a = load(directory, seed)
    t = len(a["action"])
    status = str(a["pose_status"][t])
    assert status == ("illegal_prior: indentation beyond near plane" if directory == REJECT else j.NEAR_FAILURE)
    assert np.isnan(a["online_pose"][t]).all() and a["terminated"][-1] and not a["next_value"][-1]
    prior = j.as_tensor(a["online_pose"][t - 1 : t], "cuda")
    new = None if directory == REJECT else j.as_tensor(a["pose_candidate"][t : t + 1], "cuda")
    assert np.isnan(a["pose_candidate"][t]).all() == (new is None)
    frame = {
        k: a[k][t]
        for k in (
            "valid",
            "available",
            "reference_m",
            "observed",
            "joint_position_m",
            "opening_m",
            "physics_step",
            "rgb",
        )
    }
    frame["low"] = poses(a)[0][t]
    original = new if new is not None else prior
    assert status.endswith(render(renderer, a, t, original[0].cpu().numpy())["reason"])

    def gate(event, state=status, obs=frame, proposal=new, ended=False, time=t):
        return j.relocalize_once(
            renderer,
            library,
            obs,
            prior,
            proposal,
            state,
            event,
            lambda: int(frame["physics_step"]),
            t=time,
            ended=ended,
        )

    event = {}
    accepted, result = gate(event)
    assert result == "ok" and event["accepted"] and event["status"] == status
    assert (event["proposal"] is None) == (new is None)
    with np.load(OFFLINE / f"{name(directory,seed)}_{t}.npz") as old:
        assert event["cad_id"] == int(old["ids"][int(old["direct"])])
    np.testing.assert_array_equal(accepted[0].cpu().numpy(), library[event["cad_id"]].astype("f"))
    # A legal frame cannot replenish the allowance. No lookup for terminal states or other failures.
    with patch.object(j, "retrieve_top8", side_effect=AssertionError):
        for kwargs in (
            dict(ended=True),
            dict(time=0),
            dict(obs=dict(frame, available=np.array([False, True]))),
            dict(obs=dict(frame, opening_m=np.nan)),
            dict(obs=dict(frame, observed=np.zeros_like(frame["observed"]))),
            dict(proposal=prior * float("nan")),
            dict(state="missing_image"),
            dict(state="illegal_update: indentation beyond calibrated range"),
        ):
            e = {}
            assert gate(e, **kwargs)[1] == kwargs.get("state", status) and not e
        for e in ({}, event):
            p, s = gate(e, state="ok", proposal=prior)
            assert p is prior and s == "ok"
        assert gate(event)[1] == status
    mock = dict(
        index=np.array([], int),
        candidate_valid=np.array([], bool),
        cost=np.array([]),
        geometry_valid_count=0,
        rankable_count=0,
    )
    with patch.object(j, "retrieve_top8", return_value=mock) as lookup:
        failed = {}
        for _ in range(2):
            assert gate(failed)[1] == status and not failed["accepted"]
        lookup.assert_called_once()
        mock.update(
            index=np.array([0]),
            candidate_valid=np.array([True]),
            cost=np.array([1.0]),
            pose=original.cpu().numpy(),
            available=frame["available"],
            contact_evidence=np.array([True, True]),
        )
        failed = {}
        assert gate(failed)[1] == status and failed["failure"] == "indentation beyond near plane"
    # Verify the raw failure and archived controls, then compute a command without stepping physics.
    delta = check_control(models["actor"], a)
    a["proposal_status"] = a.get("proposal_status", a["pose_status"])
    assert verify_history(j, models, renderer, a, t) < 1e-6
    cmd = commands(models["actor"], a, t, {"direct": accepted[0].cpu().numpy()}, {})
    assert cmd[0]["available"]
    return dict(seed=seed, input_max_diff=delta, event=event)


@contextmanager
def frozen_source():
    import torch
    from pose_while_inserting import joint_ppo as j
    from pose_while_inserting.task_checkpoint import validate_round, verify_equal

    m = load_manifest()
    w = torch.load(SOURCE, weights_only=True, map_location="cpu")
    validate_round(w, 30)
    c = j.Config(**w["config"])
    _, enc, dec = j.load_model(j.DIRECTORY, "stability_temporal_best.pt", "cuda")
    models = dict(
        encoder=enc,
        decoder=dec,
        actor=j.Actor(c, True, w["actor_observation_profile"]).cuda(),
        critic=j.Critic(c, True, True).cuda(),
    )
    for k, model in models.items():
        model.load_state_dict(w[k])
        model.eval().requires_grad_(False)
    renderer = j.CandidateRenderer("cuda")
    with torch.no_grad():
        yield j, models, renderer, m
    for k, model in models.items():
        assert not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters())
        verify_equal(w[k], model.state_dict())


def offline(stage):
    with frozen_source() as (j, models, renderer, m):
        if stage == "check":
            library = np.load(Path(j.__file__).with_name("data") / "inhand_00015.npz")["poses"]
            assert len(library) == 2528
            checks = [check(j, models, renderer, library, d, s) for d, s in ((REJECT, 1971434), (BASE, 1971437))]
        else:
            summarize(j, models, renderer)
    if stage == "check":
        manifest = dict(
            source=str(SOURCE),
            source_sha256=m["source_sha256"],
            setup=m["source_setup"],
            common=m["common"],
            modes=MODES,
            order=ORDER,
            control="predicted",
            max_attempts_per_episode=1,
            max_actions=255,
            checks=checks,
            frozen_state_verified=True,
        )
        OUT.mkdir(exist_ok=False)
        (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("VERIFIED", stage, flush=True)


def started(mode, root=OUT, seeds=SEEDS):
    records = {}
    for log in sorted((root / mode).glob("*/evaluation.log")):
        for line in log.read_text(errors="replace").splitlines():
            if line.startswith("EVAL_ATTEMPT "):
                seed = int(line.split()[1])
                assert seed in seeds and seed not in records
                records[seed] = log.parent
    return records


def run_serial(root=OUT, modes=MODES, seeds=SEEDS, controls=None):
    # The flushed pre-reset marker reserves a seed even if the process dies before writing its NPZ.
    with (root / "manifest.json").open() as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        m = json.load(stream)
        assert m["order"] == [[k, s] for k in modes for s in seeds] and m["modes"] == modes and m["frozen_state_verified"]
        assert m["source_sha256"] == load_manifest()["source_sha256"]
        for mode, args in modes.items():
            seen = started(mode, root, seeds)
            todo = [s for s in seeds if s not in seen]
            if todo:
                out = root / mode / str(todo[0])
                print("RUN", mode, todo, flush=True)
                evaluate(SOURCE, out, args, todo, controls[mode] if controls else "predicted")
                assert set(started(mode, root, seeds)) == set(seeds)
        print("FINISHED", flush=True)


def initial(a):
    b = json.loads(str(a["reset_boundary"]))
    return np.r_[b["plug_pos_F_mm"], b["plug_quat_F_wxyz"]]


def compare(seed, off, on, event):
    from tracking_near_plane_audit import error

    n, m = len(off["action"]), len(on["action"])
    t = event.get("index", m)
    stop = min(t, n, m)
    pair = dict(
        seed=seed,
        off_actions=n,
        on_actions=m,
        off_reason=str(off["reason"]),
        on_reason=str(on["reason"]),
        attempted=bool(event),
        action_difference=m - n,
        prefix_actions=stop,
        opening_delta_um=1e6 * (on["opening_m"][0] - off["opening_m"][0]),
        **{"initial_hand_" + k: v for k, v in error(on["label_pose"][0], off["label_pose"][0]).items()},
    )
    d = change(initial(on), initial(off))
    pair.update(plug_delta_mm=np.linalg.norm(d[:3]), plug_delta_deg=np.rad2deg(np.linalg.norm(d[3:])))
    # Previous episodes can differ in length, so compare ticks relative to handoff.
    ticks = [a["physics_step"][: stop + 1] - a["physics_step"][0] for a in (off, on)]
    pair.update(
        elapsed_ticks_equal=np.array_equal(*ticks),
        off_initial_tick=off["physics_step"][0],
        on_initial_tick=on["physics_step"][0],
        init_id_equal=off["init_id"] == on["init_id"],
    )
    # Compare the common action prefix. At the cut the original proposal may be absent on BOTH sides.
    first = []
    for key in (
        "rgb",
        "online_pose",
        "reference_error",
        "policy_action",
        "executed_tcp_action",
        "pose_candidate",
        "label_pose",
    ):
        k = stop + int(key in ("rgb", "reference_error", "pose_candidate", "label_pose"))
        x, y = off[key][:k], on[key][:k]
        match = (x == y) | (np.isnan(x) & np.isnan(y))
        diff = np.flatnonzero(~match.reshape(k, -1).all(axis=1)) if k else []
        if len(diff):
            first.append(int(diff[0]))
        pair[key + "_first_diff"] = int(diff[0]) if len(diff) else None
        pair[key + "_equal"] = not len(diff)
        if k and key != "rgb" and np.isfinite(x - y).any():
            pair[key + "_max_abs_diff"] = np.nanmax(abs(x - y))
    pair.update(
        first_diff=min(first, default=None),
        prefix_equal=not first and pair["elapsed_ticks_equal"] and pair["init_id_equal"],
        same_failure_at_trigger=bool(event and n == t and off["pose_status"][t] == event["status"]),
    )
    return pair


def event_details(j, models, renderer, surface, seed, a, event):
    t = event["index"]
    n = len(a["action"])
    raw = a["proposal_status"]
    assert 0 < t < 255 and raw[t] == event["status"]
    assert event["physics_before"] == event["physics_after"] == a["physics_step"][t]
    assert a["forward_ms"][t] >= event["total_ms"] >= event["retrieve_ms"]
    np.testing.assert_array_equal(event["prior"], a["online_pose"][t - 1])
    if event["proposal"] is None:
        assert raw[t].startswith("illegal_prior:") and np.isnan(a["pose_candidate"][t]).all()
    else:
        np.testing.assert_array_equal(event["proposal"], a["pose_candidate"][t])
    if event["accepted"]:
        assert t < n and a["pose_status"][t] == "ok" and not a["terminated"][t - 1]
        np.testing.assert_array_equal(a["online_pose"][t], event["selected"])
    else:
        assert t == n and a["pose_status"][t] == event["status"]
    replay = None if str(a.get("pose_update_mode")) == "hold" else verify_history(j, models, renderer, a, t)
    assert replay is None or replay < 1e-6
    info = dict(
        event,
        seed=seed,
        forward_ms=a["forward_ms"][t],
        history_max_diff=replay,
        actions_after=n - t,
        success=str(a["reason"]) == "success",
        reason=str(a["reason"]),
    )
    if t < n:
        info.update(
            next_status=raw[t + 1],
            **vector("actual_plug", a["policy_action"][t]),
            **vector("actual_tcp", a["executed_tcp_action"][t]),
            **vector("actual_target", a["tcp_target_F"][t], POSE),
        )
        # Reuse the archived control target check. All deltas are against the preceding real action.
        commands(models["actor"], a, t, {"accepted": a["online_pose"][t]}, {})
        delta = change(a["tcp_target_F"][t], a["tcp_target_F"][t - 1])
        info.update(
            target_delta_um=1e6 * np.linalg.norm(delta[:3]), target_delta_deg=np.rad2deg(np.linalg.norm(delta[3:]))
        )
        for key in ("policy_action", "executed_tcp_action"):
            info.update(vector("delta_" + key, a[key][t] - a[key][t - 1]))
    frames = []
    for i in range(t, n + 1):
        for role, p in (
            ("prior", a["online_pose"][i - 1]),
            ("proposal", a["pose_candidate"][i]),
            ("accepted", a["online_pose"][i]),
            ("gt", a["label_pose"][i]),
        ):
            if i != t and role != "accepted" and i != n:
                continue
            frames.append(
                dict(
                    seed=seed,
                    index=i,
                    role=role,
                    tick=a["physics_step"][i],
                    raw_status=raw[i],
                    status=a["pose_status"][i],
                    **measure(renderer, a, i, p, surface if i in (t, n - 1, n) else None),
                )
            )
    return info, frames


def plot(seed, a, frames, event):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    n = len(a["action"])
    fig, axes = plt.subplots(3, 2, figsize=(10, 7), layout="constrained", sharex=True)
    fig.suptitle(f"{seed}   •   action / observation index   •   {str(a['reason'])}")
    axes[0, 0].plot(np.arange(1, n + 1), 1000 * a["edge_min_depth_m"])
    axes[0, 0].set_title("Minimum edge depth (mm)")
    axes[0, 1].plot(np.arange(1, n + 1), a["lip_N"], label="lip")
    axes[0, 1].plot(np.arange(1, n + 1), a["net_N"], label="net")
    axes[0, 1].set_title("Contact (N)")
    axes[0, 1].legend()
    from tracking_near_plane_audit import error

    errors = [error(p, g) for p, g in zip(a["online_pose"][:n], a["label_pose"][:n])]
    for ax, key in zip(axes[1], ("err_mm", "err_deg")):
        ax.plot([v[key] for v in errors])
        ax.set_title("In-hand error (" + key[4:] + ")")
    for ax, key, title in zip(axes[2], ("margin_um_", "dice_"), ("Near margin (µm)", "Contact Dice")):
        for side in "LR":
            r = [x for x in frames if x["role"] == "accepted" and x["exists"]]
            ax.plot([x["index"] for x in r], [x.get(key + side, np.nan) for x in r], label=side)
            for x in frames:
                if x["index"] == event["index"] and x["role"] == "prior" and key + side in x:
                    ax.scatter(x["index"], x[key + side], marker="x", color="black")
        ax.legend()
        ax.set_title(title + " after lookup (× prior)")
    for ax in axes.flat:
        ax.axvline(event["index"], ls="--", color="gray")
    fig.savefig(OUT / f"{seed}.png", dpi=150)
    plt.close(fig)


def summarize(j, models, renderer):
    from scipy.spatial import cKDTree

    points = np.load(POINTS)["xyz_mm"]
    surface = points, cKDTree(points)
    rows, events, frames, pairs = [], [], [], []
    runs = {mode: started(mode) for mode in MODES}
    for seed in SEEDS:
        archives = {}
        event = {}
        for mode in MODES:
            directory = runs[mode].get(seed)
            row = dict(mode=mode, seed=seed, directory=str(directory), success=False)
            rows.append(row)
            if directory is None:
                row.update(reason="not_started")
                continue
            records = directory / "evaluation.csv"
            record = None
            if records.exists():
                with records.open() as f:
                    record = next((r for r in csv.DictReader(f) if int(r["seed"]) == seed), None)
            if not record:
                row.update(reason="interrupted")
                continue
            row.update(record, seed=seed, success=record["reason"] == "success")
            assert row["frozen_state_verified"] == "True" and row["control_pose_source"] == "predicted"
            assert Path(row["checkpoint"]) == SOURCE and row["reward_profile"] == "inserted-at-horizon"
            assert (
                row["actor_observation_profile"] == "task-relative-18" and row["action_profile"] == "plug-centric"
            )
            assert (row.get("relocalize_near_once") == "True") == (mode == "on")
            row.update(protection=row["reason"] in ("grasp_slip", "overload", "hand_socket"))
            if row["physical_handoff"] != "True":
                continue
            a = load(directory, seed)
            archives[mode] = a
            n = int(row["steps"])
            assert n <= 255 and len(a["pose_status"]) == n + 1 and str(a["reason"]) == row["reason"]
            assert not json.loads(str(a["reset_boundary"]))["initial_inserted"]
            event = json.loads(str(a["relocalization"])) if mode == "on" else {}
            row.update(
                attempted=bool(event),
                recovered=event.get("accepted", False),
                **vector("initial_hand_m", a["label_pose"][0], POSE),
                **vector("initial_plug_F_mm", initial(a), POSE),
            )
            if n:
                assert n == len(a["policy_action"]) and a["terminated"][-1] and not a["truncated"][-1]
                assert a["next_value"][-1] == 0 and not a["terminated"][:-1].any()
                assert row["success"] == bool(
                    n == 255 and a["natural_last"][-1] and a["inserted"][-1] and not row["protection"]
                )
                row.update(
                    input_diff=check_control(models["actor"], a),
                    natural_last=a["natural_last"][-1],
                    depth_mm=1000 * a["edge_min_depth_m"][-1],
                    any_inserted=a["inserted"].any(),
                )
                keep = np.ones(n, dtype=bool)
                if row["recovered"]:
                    keep[event["index"]] = False
                np.testing.assert_array_equal(a["pose_candidate"][:n][keep], a["online_pose"][:n][keep])
            if event:
                detail, measured = event_details(j, models, renderer, surface, seed, a, event)
                events.append(detail)
                frames.extend(measured)
                row.update(
                    trigger=event["index"],
                    original=event["status"],
                    after=n - event["index"],
                    lost_again_at=n if row["recovered"] and a["pose_status"][n] != "terminal" else None,
                )
                plot(seed, a, measured, event)
        if len(archives) == 2:
            pairs.append(compare(seed, archives["off"], archives["on"], event))
        else:
            pairs.append(dict(seed=seed, prefix_equal=None))
    rows.sort(key=lambda r: ORDER.index([r["mode"], r["seed"]]))
    write(OUT / "evaluation.csv", rows)
    write(OUT / "events.csv", events)
    write(OUT / "paired_summary.csv", pairs)
    write(OUT / "relocalization_metrics.csv", frames)
    for mode in MODES:
        group = [r for r in rows if r["mode"] == mode]
        stats = dict(
            attempts=len(runs[mode]),
            handoffs=sum(r.get("physical_handoff") == "True" for r in group),
            successes=[r["seed"] for r in group if r["success"]],
            triggers=sum(bool(r.get("attempted")) for r in group),
            accepted=sum(bool(r.get("recovered")) for r in group),
            success_after=sum(bool(r.get("recovered") and r["success"]) for r in group),
            lost_again=sum(r.get("lost_again_at") is not None for r in group),
            protections=sum(bool(r.get("protection")) for r in group),
        )
        print("DEVELOPMENT", mode, stats, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "evaluate", "report"))
    stage = parser.parse_args().stage
    if stage == "evaluate":
        run_serial()
        return
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        enable_cameras=True,
        device="cuda",
        kit_args="--/persistent/isaac/asset_root/cloud=" + str(ROOT.parent.parent / "official"),
    ).app
    try:
        offline(stage)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
