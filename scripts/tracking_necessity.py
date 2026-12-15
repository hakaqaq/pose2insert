"""Original-hole tracking necessity: three serial frozen evaluations on a locked seed list."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from frozen_adaptation import ROOT, SOURCE, load_manifest
from tracking_near_plane_audit import error, vector, write
from tracking_reject_once import BASE, OUT as REJECT, check_control, load
from tracking_relocalization import POINTS, POSE, measure
import tracking_relocalize_once as once

OUT = ROOT / "tracking-necessity-ablation-v1"
TRACK = ["--privileged-actor", "--pose-update-mode", "tracking"]
MODES = {
    "tracking": TRACK,
    "tracking_relocalize": [*TRACK, "--relocalize-near-once"],
    "hold_relocalize": ["--privileged-actor", "--pose-update-mode", "hold", "--relocalize-near-once"],
}


def unused(start=1972000, count=16):
    """Use only reset/episode lists, evaluation tables and manifests. Never read candidate sensor data."""
    used = set()
    files = []

    def scan(obj, field=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                scan(v, k)
        elif isinstance(obj, list):
            for v in obj:
                scan(v, field)
        elif ("seed" in field or field in ("regression", "test", "order", "eval")) and str(obj).isdigit():
            used.add(int(obj))

    for depth in range(1, 6):
        for filename in ("manifest.json", "resets.json", "evaluation.csv", "episodes.csv"):
            for p in sorted(ROOT.parent.glob("*/" * depth + filename)):
                files.append(str(p.relative_to(ROOT.parent)))
                with p.open() as f:
                    if p.suffix == ".csv":
                        for row in csv.DictReader(f):
                            scan({k: v for k, v in row.items() if "seed" in k})
                    else:
                        scan(json.load(f))
    seeds = []
    i = start
    while len(seeds) < count:
        if i not in used:
            seeds.append(i)
        i += 1
    return seeds, files, sorted(set(range(start, i)) & used)


def check(j, models, renderer):
    import torch
    from frozen_pose_source import poses
    from unittest.mock import patch

    enc, dec = models["encoder"], models["decoder"]
    library = np.load(Path(j.__file__).with_name("data") / "inhand_00015.npz")["poses"]
    assert len(library) == 2528
    gates = [once.check(j, models, renderer, library, d, s) for d, s in ((REJECT, 1971434), (BASE, 1971437))]
    # This archive has a real next observation after the illegal prior. No physical stepping here.
    a = load(once.OUT / "on" / "1971434", 1971434)
    d = {
        k: a[k]
        for k in (
            "observed",
            "joint_position_m",
            "reference_m",
            "valid",
            "available",
            "initial_pose",
            "initial_mask",
            "initial_ids",
            "opening_m",
        )
    }
    d.update(images=torch.from_numpy(a["rgb"]), low=poses(a)[0].cuda())
    before = d["initial_pose"].copy()
    cache = {}
    calls = []
    hook = dec.register_forward_hook(lambda *args: calls.append(1))

    def step(t, prior, hold):
        detail = {}
        calls.clear()
        with patch.object(renderer, "render_contact", wraps=renderer.render_contact) as render:
            pose, status = j.advance(
                renderer, enc, dec, d, t, prior, cache, enc.cfg.history, details=detail, hold=hold
            )
        assert detail.get("decoder_calls", 0) == len(calls)
        if t and hold:
            assert not calls
            render.assert_called_once()
            for x, key in zip(
                render.call_args.args[1:], ("joint_position_m", "reference_m", "valid"), strict=True
            ):
                np.testing.assert_array_equal(x, d[key][t])
        assert t in cache and "memory" in detail
        return pose, status

    try:
        for hold in (False, True):
            cache.clear()
            pose, status = step(0, None, hold)
            assert status == "ok" and len(calls) == 2
            np.testing.assert_array_equal(pose[0].cpu(), a["online_pose"][0])
            result, status = step(1, pose, hold)
            assert status == "ok" and (result is pose) == hold
            np.testing.assert_array_equal(result[0].cpu(), a["online_pose"][0 if hold else 1])
        event = gates[0]["event"]
        t = event["index"]
        cache.clear()
        assert step(t, j.as_tensor([event["prior"]], "cuda"), True) == (None, "illegal_prior")
        new = j.as_tensor([event["selected"]], "cuda")
        kept, status = step(t + 1, new, True)
        assert kept is new and status == "ok" and t in cache
        np.testing.assert_array_equal(before, d["initial_pose"])
        np.testing.assert_array_equal(kept[0].cpu(), a["online_pose"][t])
        check_control(models["actor"], a)
    finally:
        hook.remove()
    return gates


def plan():
    with once.frozen_source() as (j, models, renderer, m):
        checks = check(j, models, renderer)
    seeds, files, excluded = unused()
    manifest = dict(
        source=str(SOURCE),
        source_sha256=m["source_sha256"],
        setup=m["source_setup"],
        common=m["common"],
        modes=MODES,
        seeds=seeds,
        order=[[k, s] for k in MODES for s in seeds],
        control="predicted",
        max_actions=255,
        max_attempts_per_entry=1,
        checks=checks,
        frozen_state_verified=True,
        seed_records=files,
        excluded=excluded,
    )
    OUT.mkdir(exist_ok=False)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("LOCKED", seeds, len(files), excluded, flush=True)


METRICS = (
    "mm",
    "deg",
    "D_mm",
    "ADD_mm",
    "margin_um_L",
    "margin_um_R",
    "observed_px_L",
    "observed_px_R",
    "area_px_L",
    "area_px_R",
    "dice_L",
    "dice_R",
    "cost",
    "gt_mm",
    "gt_deg",
    "estimate_mm",
    "estimate_deg",
    "inference_ms",
)
CONTRASTS = (("tracking", "tracking_relocalize"), ("hold_relocalize", "tracking_relocalize"))


def motion(p, q, prefix):
    return {prefix + "_" + k.removeprefix("err_"): v for k, v in error(p, q).items()}


def assess(j, models, renderer, surface, a, row):
    seed, mode, n = row["seed"], row["mode"], row["steps"]
    hold = mode == "hold_relocalize"
    assert row["pose_update_mode"] == ("hold" if hold else "tracking")
    assert len(a["pose_status"]) == n + 1 and n <= 255 and row["reason"] == str(a["reason"])
    assert not json.loads(str(a["reset_boundary"]))["initial_inserted"]
    row.update(
        opening_m=a["opening_m"][0],
        initial_ids=a["initial_ids"].tolist(),
        **vector("hand_m", a["label_pose"][0], POSE),
        **vector("plug_F_mm", once.initial(a), POSE),
        **vector("initial_estimate_m", a["online_pose"][0], POSE)
    )
    raw = a["proposal_status"]
    calls = a["decoder_calls"]
    event = json.loads(str(a["relocalization"])) if "relocalization" in a else {}
    t = event.get("index")
    recovered = event.get("accepted", False)
    assert mode != "tracking" or not event
    assert int(row["decoder_calls"]) == sum(calls)
    assert a["pose_source"][n] == "unused" and not np.isfinite(a["online_pose"][n]).any()
    if n:
        assert calls[0] == 2 and a["pose_source"][0] == "initialization"
        assert n == len(a["action"]) and a["terminated"][-1] and not a["truncated"][-1]
        assert not a["terminated"][:-1].any() and a["next_value"][-1] == 0
        assert row["success"] == bool(n == 255 and a["natural_last"][-1] and a["inserted"][-1])
        row.update(
            input_max_diff=check_control(models["actor"], a),
            any_inserted=a["inserted"].any(),
            natural_last=a["natural_last"][-1],
            depth_mm=1000 * a["edge_min_depth_m"][-1],
        )
    if hold:
        assert not calls[1:].any() and np.isnan(a["pose_candidate"][1:]).all()
        assert not any(s.startswith("illegal_update") for s in raw)
    if raw[n] == "terminal":
        assert not calls[n] and t != n
    row.update(
        attempted=bool(event),
        accepted=recovered,
        trigger=t,
        post_success=bool(recovered and row["success"]),
        lost_again=bool(recovered and row["estimator_failure"]),
        last_status=a["pose_status"][n],
    )
    events = []
    details = []
    if event:
        info, window = once.event_details(j, models, renderer, surface, seed, a, event)
        events.append(dict(info, mode=mode))
        details.extend(dict(r, mode=mode) for r in window if r["index"] == t)
        row.update(original=event["status"], post_actions=n - t, retrieve_ms=event["retrieve_ms"])
    frames = []
    base = 0
    for i in range(n + 1):
        r = dict(
            seed=seed,
            mode=mode,
            index=i,
            physics_step=a["physics_step"][i],
            source=a["pose_source"][i],
            decoder_calls=calls[i],
            proposal_status=raw[i],
            status=a["pose_status"][i],
            used=i < n,
            forward_ms=a["forward_ms"][i],
            sense_ms=a["sense_ms"][i],
            recovery_ms=event.get("total_ms") if i == t else None,
            **motion(a["label_pose"][i], a["label_pose"][0], "gt")
        )
        if raw[i] != "terminal":
            r["inference_ms"] = r["forward_ms"] - r["sense_ms"]
        frames.append(r)
        if i == n:
            if raw[i].startswith("illegal_") and i != t:
                for role, p in (("prior", a["online_pose"][i - 1]), ("proposal", a["pose_candidate"][i])):
                    details.append(
                        dict(
                            seed=seed,
                            mode=mode,
                            index=i,
                            role=role,
                            raw_status=raw[i],
                            **measure(renderer, a, i, p, surface)
                        )
                    )
            break
        p = a["online_pose"][i]
        if recovered and i == t:
            base = i
            assert r["source"] == "relocalization"
        elif i and hold:
            assert r["source"] == "hold"
            np.testing.assert_array_equal(p, a["online_pose"][base])
        elif i:
            assert r["source"] == "decoder_update" and calls[i] == 1
            np.testing.assert_array_equal(p, a["pose_candidate"][i])
        r.update(
            localized_at=base,
            **motion(p, a["online_pose"][base], "estimate"),
            **measure(renderer, a, i, p, surface)
        )
        assert r["legal"]
    row["valid_frames"] = n
    if n:
        for k in METRICS:
            values = [r[k] for r in frames[:n]]
            row["first_" + k] = values[0]
            row["last_" + k] = values[-1]
            row["mean_" + k] = np.mean(values)
        row["post_init_calls"] = sum(calls[1:])
    return frames, events, details


def first_change(x, y):
    k = min(len(x), len(y))
    if k:
        idx = np.flatnonzero(np.any((x[:k] != y[:k]).reshape(k, -1), axis=1))
        if len(idx):
            return int(idx[0])
    return None


def paired(seed, results, archives):
    r = dict(seed=seed)
    for mode, row in results.items():
        for key in ("reason", "steps", "success", "handoff", "attempted", "accepted", "trigger", "depth_mm"):
            r[mode + "_" + key] = row.get(key)
    for ref, other in CONTRASTS:
        prefix = "vs_" + ref + "_"
        r[prefix + "win"] = int(results[other]["success"]) - int(results[ref]["success"])
        if ref not in archives or other not in archives:
            continue
        a, b = archives[ref], archives[other]
        if not len(a.get("action", [])) or not len(b.get("action", [])):
            continue
        event = json.loads(str(b["relocalization"]))
        pair = once.compare(seed, a, b, event if ref == "tracking" else {})
        # Cut-prefix checks include the failing proposal. First action differences compare only issued pairs.
        pair.update(
            first_plug_change=first_change(a["policy_action"], b["policy_action"]),
            first_tcp_change=first_change(a["executed_tcp_action"], b["executed_tcp_action"]),
            init_candidates_equal=np.array_equal(a["initial_ids"], b["initial_ids"]),
            **motion(b["online_pose"][0], a["online_pose"][0], "init")
        )
        r.update({prefix + k: v for k, v in pair.items()})
    return r


def summary(mode, rows):
    from collections import Counter

    group = [r for r in rows if r["mode"] == mode]
    valid = [r for r in group if r["steps"]]
    result = dict(
        mode=mode,
        attempts=len(group),
        scored_episodes=len(valid),
        actions=sum(r["steps"] for r in group),
        reasons=dict(Counter(r["reason"] for r in group)),
    )
    for key in (
        "success",
        "handoff",
        "reset_failed",
        "estimator_failure",
        "attempted",
        "accepted",
        "post_success",
        "lost_again",
    ):
        result[key] = sum(bool(r.get(key)) for r in group)
    for key in ("grasp_slip", "hand_socket", "overload", "horizon", "interrupted"):
        result[key] = result["reasons"].get(key, 0)
    if valid:
        for name in METRICS:
            for pos in ("first_", "last_", "mean_"):
                key = pos + name
                result[key] = np.mean([r[key] for r in valid])
    return result


def plot(frames, seeds):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    for key, title in (("ADD_mm", "ADD (mm)"), ("margin", "Minimum near-plane margin (µm)")):
        fig, axes = plt.subplots(4, 4, figsize=(14, 10), sharex=True, sharey=True, layout="constrained")
        for ax, seed in zip(axes.flat, seeds):
            ax.set_title(str(seed))
            for mode, style in zip(MODES, ("-", "--", ":")):
                curve = [r for r in frames if r["mode"] == mode and r["seed"] == seed and r["used"]]
                series = [min(r["margin_um_L"], r["margin_um_R"]) if key == "margin" else r[key] for r in curve]
                (line,) = ax.plot(range(len(curve)), series, style, label=mode)
                for r, v in zip(curve, series):
                    if r["source"] == "relocalization":
                        ax.scatter(r["index"], v, marker="D", c=line.get_color(), s=18)
            ax.grid(alpha=0.25)
        fig.supylabel(title)
        fig.supxlabel("Pre-action index within each episode (diamond = relocalization)")
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
        fig.savefig(OUT / (key + ".png"), dpi=140)
        plt.close(fig)


def summarize(j, models, renderer, seeds):
    from scipy.spatial import cKDTree

    points = np.load(POINTS)["xyz_mm"]
    assert points.shape == (16384, 3)
    surface = points, cKDTree(points)
    records = {}
    for mode in MODES:
        seen = once.started(mode, OUT, seeds)
        assert set(seen) == set(seeds), "Report requires the locked 48 attempts"
        for folder in set(seen.values()):
            if (folder / "evaluation.csv").exists():
                with (folder / "evaluation.csv").open() as f:
                    for r in csv.DictReader(f):
                        seed = int(r["seed"])
                        assert folder == seen[seed] and (mode, seed) not in records
                        assert Path(r["checkpoint"]) == SOURCE and r["control_pose_source"] == "predicted"
                        assert (
                            r["frozen_state_verified"] == "True" and r["reward_profile"] == "inserted-at-horizon"
                        )
                        assert (
                            r["actor_observation_profile"] == "task-relative-18"
                            and r["action_profile"] == "plug-centric"
                        )
                        assert (r.get("relocalize_near_once") == "True") == (mode != "tracking")
                        records[mode, seed] = dict(r, directory=str(folder))
    rows, frames, events, details, pairs = [], [], [], [], []
    for seed in seeds:
        results = {}
        archives = {}
        for mode in MODES:
            row = records.get((mode, seed), dict(reason="interrupted", steps=0))
            reason = row["reason"]
            row.update(
                mode=mode,
                seed=seed,
                steps=int(row["steps"]),
                success=reason == "success",
                handoff=row.get("physical_handoff") == "True",
                reset_failed=reason == "reset_failed",
                estimator_failure=reason.startswith(("illegal_", "initial_", "missing_image", "invalid_")),
                attempted=False,
                accepted=False,
                post_success=False,
                lost_again=False,
                valid_frames=0,
            )
            if row["handoff"]:
                a = load(Path(row["directory"]), seed)
                archives[mode] = a
                values, ev, extra = assess(j, models, renderer, surface, a, row)
                frames.extend(values)
                events.extend(ev)
                details.extend(extra)
            results[mode] = row
            rows.append(row)
        pairs.append(paired(seed, results, archives))
        print("SCORED", seed, [r["reason"] for r in results.values()], flush=True)
    rows.sort(key=lambda r: (list(MODES).index(r["mode"]), r["seed"]))
    totals = [summary(mode, rows) for mode in MODES]
    for file, data in (
        ("evaluation", rows),
        ("frames", frames),
        ("events", events),
        ("failure_and_recovery", details),
        ("paired", pairs),
        ("summary", totals),
    ):
        path = OUT / (file + ".csv")
        if data:
            write(path, data)
        else:
            path.write_text("mode,seed,index,status\n")
    for ref, other in CONTRASTS:
        outcomes = [p["vs_" + ref + "_win"] for p in pairs]
        print(other, "vs", ref, "win loss tie", [outcomes.count(v) for v in (1, -1, 0)], flush=True)
    plot(frames, seeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "evaluate", "report"))
    stage = parser.parse_args().stage
    if stage != "check":
        m = json.loads((OUT / "manifest.json").read_text())
        seeds = m["seeds"]
        assert len(seeds) == len(set(seeds)) == 16 and m["source_sha256"] == load_manifest()["source_sha256"]
        if stage == "evaluate":
            once.run_serial(OUT, MODES, seeds)
            return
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
            with once.frozen_source() as (j, models, renderer, _):
                summarize(j, models, renderer, seeds)
        print("VERIFIED", stage, flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
