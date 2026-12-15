"""Read-only, first-frame attribution on the frozen physical grasp X archive."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import fixed_grasp_prior as base
import grasp_x_generalization as gx
from frozen_adaptation import ROOT, SOURCE, digest
from grasp_prior_hybrid import error
from tracking_near_plane_audit import vector, write
from tracking_relocalization import commands, winner, POINTS, POSE
from tracking_relocalize_once import frozen_source

OUT = ROOT / "grasp-x-perception-attribution-v1"
METRICS = ("x_mm", "abs_x_mm", "mm", "deg", "ADD_mm")
OFFSETS = (0, -1, 1)


def frames():
    src = gx.OUT
    assert digest(src / "manifest.json") == (src / "manifest.sha256").read_text().strip()
    cfg = json.loads((src / "manifest.json").read_text())
    assert digest(SOURCE) == cfg["source_sha256"] and digest(base.CAL) == gx.PIN == cfg["calibration_sha256"]
    assert digest(POINTS) == json.loads(base.CAL.read_text())["cad_sha256"]
    out = {}
    files = {}
    with (src / "evaluation.csv").open() as f:
        for row in csv.DictReader(f):
            if row["mode"] != gx.B or row["legal"] != "True":
                continue
            dx, seed = int(row["dx"]), int(row["seed"])
            folder = Path(row["directory"])
            assert folder.parent == src / next(name for name, x in gx.OFFSETS.items() if x == dx) / gx.B
            file = folder / f"eval_{seed}.npz"
            assert (dx, seed) not in out
            with np.load(file) as z:
                assert int(z["seed"]) == seed and str(z["pose_update_mode"]) == gx.B
                assert z["decoder_calls"][0] == 2 and z["pose_source"][0] == "initialization"
                a = {
                    k: z[k][:1].copy()
                    for k in (
                        "rgb",
                        "observed",
                        "joint_position_m",
                        "reference_m",
                        "valid",
                        "available",
                        "opening_m",
                        "tcp_in_fixture",
                        "arm_q",
                        "previous_action",
                        "reference_error",
                        "label_pose",
                        "online_pose",
                        "pre",
                        "executed_tcp_action",
                        "tcp_target_F",
                    )
                }
                a.update(
                    {k: z[k] for k in ("initial_ids", "initial_pose", "initial_mask", "initial_cost", "init_id")}
                )
            assert a["available"].all() and a["observed"].any() and len(a["initial_ids"]) == 8
            files[str(file)] = digest(file)
            out[dx, seed] = a
    groups = [{s for x, s in out if x == dx} for dx in OFFSETS]
    paired = sorted(set.intersection(*groups))
    assert list(map(len, groups)) == [6, 5, 6] and len(paired) == 5
    return out, paired, files


def sensors(a):
    import torch
    from frozen_pose_source import poses

    d = {
        k: a[k]
        for k in (
            "observed",
            "joint_position_m",
            "reference_m",
            "valid",
            "available",
            "opening_m",
            "initial_mask",
            "initial_ids",
            "initial_pose",
        )
    }
    d.update(low=poses(a)[0].cuda(), images=torch.from_numpy(a["rgb"]))
    return d


def order(cost):
    ranks = np.zeros(len(cost), int)
    ok = np.flatnonzero(np.isfinite(cost))
    ranks[ok[np.argsort(cost[ok], kind="stable")]] = np.arange(1, len(ok) + 1)
    return ranks


def passes(renderer, dec, d, mem, *, other=None, identity=False):
    """Keep target aperture/rendering. Only Decoder channels see the donor mask."""
    from pose_while_inserting.first_frame_training import as_tensor, two_passes, render_masks, comparison

    decoder_data = d if other is None else dict(d, observed=other["observed"])
    raw = []
    hook = dec.head.register_forward_hook(lambda m, i, y: raw.append(y.cpu().double().numpy()))
    try:
        fn = (lambda memory, channels, pose, opening: pose) if identity else dec
        path, score, first = two_passes(
            renderer, fn, mem, decoder_data, 0, as_tensor(d["initial_pose"], mem.device), d["initial_mask"]
        )
    finally:
        hook.remove()
    assert len(raw) == (0 if identity else 2)
    path = np.stack([p.cpu().double().numpy() for p in path])
    # Original library precision at T0. T1/T2 use the actual float32 decoder poses.
    path[0] = d["initial_pose"]
    costs = []
    flags = []
    valid = np.ones(len(first), bool)
    for t in (1, 2):
        masks, legal = render_masks(renderer, path[t], d, 0)
        flags.append(legal)
        valid &= legal
        costs.append(comparison(d, 0, masks, valid)["cost"])
        if t == 1:
            np.testing.assert_array_equal(first, valid)
    if other is None:
        np.testing.assert_array_equal(costs[-1], score["cost"])
    np.testing.assert_array_equal(np.isfinite(costs[-1]), valid)
    return dict(
        path=path,
        raw=np.array(raw),
        legal=np.vstack([np.ones_like(first), *flags]),
        cost=np.vstack([d["cost"], *costs]),
        idx=winner(costs[-1]),
    )


def original(j, models, renderer, lib, extract, bg, a):
    from pose_while_inserting.inhand_library import retrieve_top8

    obs = extract.extract(a["rgb"][0], bg, a["valid"][0], a["available"][0])
    np.testing.assert_array_equal(obs, a["observed"][0])
    r = retrieve_top8(
        renderer, lib, obs, a["joint_position_m"][0], a["reference_m"][0], a["valid"][0], a["available"][0]
    )
    for key, archive in (("index", "ids"), ("pose", "pose"), ("candidate_mask", "mask")):
        np.testing.assert_array_equal(r[key], a["initial_" + archive])
    np.testing.assert_allclose(r["cost"], a["initial_cost"], rtol=0, atol=1e-6)
    d = sensors(a)
    enc, dec = models["encoder"], models["decoder"]
    detail = {}
    trace = []
    hook = dec.register_forward_hook(lambda m, i, y: trace.append(y.cpu().double().numpy()))
    try:
        pose, status = j.advance(renderer, enc, dec, d, 0, None, {}, enc.cfg.history, details=detail)
    finally:
        hook.remove()
    assert status == "ok" and detail["id"] == int(a["init_id"]) and len(trace) == 2
    d["cost"] = a["initial_cost"]
    mem = detail["memory"]
    native = passes(renderer, dec, d, mem)
    k = native["idx"]
    assert k >= 0 and a["initial_ids"][k] == detail["id"]
    np.testing.assert_allclose(trace, native["path"][1:], rtol=0, atol=1e-7)
    got = native["path"][2, k]
    online = a["online_pose"][0]
    np.testing.assert_allclose(got, online, rtol=0, atol=1e-7)
    np.testing.assert_allclose(pose[0].cpu().numpy(), online, rtol=0, atol=1e-7)
    err = error(got, online)
    checks = dict(
        id=detail["id"],
        max_cost_delta=np.max(abs(r["cost"] - a["initial_cost"])),
        max_pose_delta=np.max(abs(got - online)),
        um=np.linalg.norm(err[:3]) * 1000,
        deg=np.linalg.norm(err[3:]),
        repeat_T1=np.max(abs(trace[0] - native["path"][1])),
        repeat_T2=np.max(abs(trace[1] - native["path"][2])),
    )
    return d, mem, native, checks


def stage_rows(a, meta, branch, path, cad):
    gt = a["label_pose"][0].astype(float)
    out = []
    for t in range(3):
        ranks = order(path["cost"][t])
        for i, (idx, p) in enumerate(zip(a["initial_ids"], path["path"][t], strict=True)):
            out.append(
                dict(
                    meta,
                    branch=branch,
                    slot=i,
                    id=int(idx),
                    stage=t,
                    rank=int(ranks[i]),
                    cost=path["cost"][t, i],
                    legal=path["legal"][t, i],
                    eligible=bool(ranks[i]),
                    **vector("pose", p, POSE),
                    **gx.signed(p, gt, cad),
                )
            )
    return out


def arm_choices(a, raw, zero, prior, cad):
    # All score choices locked before oracle labels.
    c, e = zero["idx"], raw["idx"]
    assert c >= 0 and e >= 0
    start, end = raw["path"][[0, 2]]
    choices = dict(
        A=(None, prior),
        B=(0, start[0]),
        C=(c, start[c]),
        D=(0, end[0] if np.isfinite(raw["cost"][2, 0]) else None),
        E=(e, end[e]),
        F=(e, start[e]),
    )
    gt = a["label_pose"][0].astype(float)
    for key, t in (("G", 0), ("H", 2)):
        candidates = raw["path"][t]
        eligible = np.flatnonzero(np.isfinite(raw["cost"][t]))
        oracle = min(eligible, key=lambda i: base.errors(candidates[i], gt, cad)["ADD_mm"])
        choices[key] = (oracle, candidates[oracle])
    return choices


def sensitivity(meta, branch, a, native, alt, mem, changed, cad):
    gt = a["label_pose"][0].astype(float)
    v, w = [x.cpu().double().numpy().ravel() for x in (mem, changed)]
    den = np.linalg.norm(v)
    diff = np.linalg.norm(w - v) / den
    cosine = (v @ w) / (den * np.linalg.norm(w)) if np.any(w) else np.nan
    ids = a["initial_ids"]
    x, y = native["idx"], alt["idx"]
    assert x >= 0 and y >= 0
    ranks = order(native["cost"][2]), order(alt["cost"][2])
    rows = []
    for i, idx in enumerate(ids):
        orig = native["path"][:, i]
        new = alt["path"][:, i]
        shift = error(new[2], orig[2])
        row = dict(
            meta,
            branch=branch,
            id=idx,
            mem_rel_l2=diff,
            cosine=cosine,
            winner=ids[y],
            normal_winner=ids[x],
            switch=x != y,
            rank0=ranks[0][i],
            rank=ranks[1][i],
            changed_rank=ranks[0][i] != ranks[1][i],
            shift_um=1000 * np.linalg.norm(shift[:3]),
            shift_deg=np.linalg.norm(shift[3:]),
            delta_ADD=base.errors(new[2], gt, cad)["ADD_mm"] - base.errors(orig[2], gt, cad)["ADD_mm"],
        )
        for t in (1, 2):
            raw = alt["raw"][t - 1, i]
            dr = raw - native["raw"][t - 1, i]
            physical = error(new[t], new[t - 1])
            goal = error(gt, new[t - 1])
            change = physical - error(orig[t], orig[t - 1])
            u = physical[0] * 1000
            needed = goal[0] * 1000
            row.update(
                **vector(f"raw{t}", raw),
                **vector(f"draw{t}", dr),
                **vector(f"step{t}", physical),
                **vector(f"dstep{t}", change),
                **vector(f"needed{t}", goal),
                **{
                    f"norm{t}": np.linalg.norm(dr),
                    f"abs_du{t}_um": abs(change[0]) * 1000,
                    f"u{t}_um": u,
                    f"need{t}_um": needed,
                    f"correct{t}": int(np.sign(u) == np.sign(needed) and abs(u) > 1),
                    f"smaller{t}": int(abs(needed - u) < abs(needed)),
                },
            )
        required = gt[0] - new[0, 0]
        applied = new[2, 0] - new[0, 0]
        row.update(
            net_um=applied * 1e6,
            correct=int(abs(applied) > 1e-6 and applied * required > 0),
            shrank=int(abs(required - applied) < abs(required)),
            ratio=applied / required if required else np.nan,
            abs_ratio=abs(applied / required) if required else np.nan,
        )
        rows.append(row)
    return rows


def analyze(j, models, renderer, out):
    import torch
    from pose_while_inserting.sequence_pose import memory_at

    data, paired, files = frames()
    prior = np.array(base.locked_pose(), np.float32).astype(float)
    cad = base.surface()
    libpath = Path(j.__file__).with_name("data") / "inhand_00015.npz"
    bgpath = j.DIRECTORY.parent / "ws-rgb/no_contact.npz"
    lib = np.load(libpath)["poses"]
    assert lib.shape == (2528, 7)
    bg = np.load(bgpath)["rgb"]
    manifest = dict(
        source=str(SOURCE),
        sha256=digest(SOURCE),
        library=digest(libpath),
        background=digest(bgpath),
        calibration=gx.PIN,
        surface=digest(POINTS),
        paired=paired,
        inputs=files,
        device=torch.cuda.get_device_name(),
        versions=dict(torch=torch.__version__, numpy=np.__version__),
        dtype="float32",
        frames_per_episode=1,
        convention="X estimate-GT mm; translation and left rotation log in TCP mm,deg; 1 um output dead zone",
        arms=dict(
            A="locked prior",
            B="raw #1",
            C="identity rescore",
            D="refine #1",
            E="native",
            F="native winner before refinement",
            G="oracle ADD start",
            H="oracle ADD endpoint",
            M1="native",
            M2="opposite RGB",
            M3="zero-offset RGB",
            M4="zero memory",
            X="opposite comparison",
        ),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    extract = j.RGBSupport()
    enc, dec = models["encoder"], models["decoder"]
    verified = []
    runs = {}
    for key, a in data.items():
        d, m, native, check = original(j, models, renderer, lib, extract, bg, a)
        runs[key] = (d, m, native)
        verified.append(dict(dx=key[0], seed=key[1], **check))
    write(out / "reproduction.csv", verified)
    print("REPRODUCED", len(verified), {k: max(r[k] for r in verified) for k in check}, flush=True)
    stages, results, interventions, actions, profiles = [], [], [], [], []
    for (dx, seed), (d, m, native) in runs.items():
        a = data[dx, seed]
        meta = dict(dx=dx, seed=seed)
        zero = passes(renderer, dec, d, m, identity=True)
        np.testing.assert_array_equal(zero["path"][2], zero["path"][0].astype(np.float32))
        scenarios = {"M1": (m, native)}
        if dx and seed in paired:
            other = data[-dx, seed]
            for key, donor in (("M2", other), ("M3", data[0, seed])):
                img = torch.from_numpy(donor["rgb"])
                changed = memory_at(enc, dict(d, images=img), 0, enc.cfg.history, {})
                scenarios[key] = (changed, passes(renderer, dec, d, changed))
            null = torch.zeros_like(m)
            scenarios["M4"] = (null, passes(renderer, dec, d, null))
            scenarios["X"] = (m, passes(renderer, dec, d, m, other=other))
        # No GT until retrieval, updates and deployment ranking have all finished.
        choices = arm_choices(a, native, zero, prior, cad)
        actual = native["idx"]
        gt = a["label_pose"][0].astype(float)
        stages.extend(stage_rows(a, meta, "C", zero, cad))
        arrays = dict(ids=a["initial_ids"], gt=gt, zero_cost=zero["cost"])
        for key, (changed, path) in scenarios.items():
            arrays.update({key + "_" + k: v for k, v in path.items()})
            arrays[key + "_memory"] = changed.cpu().numpy()
            stages.extend(stage_rows(a, meta, key, path, cad))
            k = path["idx"]
            choices[key] = (k, path["path"][2, k])
            rows = sensitivity(meta, key, a, native, path, m, changed, cad)
            interventions.extend(rows)
            fields = (
                "norm1",
                "norm2",
                "abs_du1_um",
                "abs_du2_um",
                "shift_um",
                "shift_deg",
                "delta_ADD",
                "correct1",
                "correct2",
                "correct",
                "shrank",
                "changed_rank",
            )
            profiles.append(
                dict(
                    meta,
                    branch=key,
                    mem_rel_l2=rows[0]["mem_rel_l2"],
                    cosine=rows[0]["cosine"],
                    switch=k != actual,
                    rank_count=sum(r["changed_rank"] for r in rows),
                    need_um=np.median([abs(r["need1_um"]) for r in rows]),
                    update_um=np.median([abs(r["net_um"]) for r in rows]),
                    med_ratio=np.median([r["abs_ratio"] for r in rows]),
                    delta_winner_ADD=base.errors(path["path"][2, k], gt, cad)["ADD_mm"]
                    - base.errors(native["path"][2, actual], gt, cad)["ADD_mm"],
                    **{f: np.mean([r[f] for r in rows]) for f in fields},
                )
            )
        np.savez_compressed(out / f"{seed}_{dx:+d}.npz", **arrays)
        for t in (0, 1, 2):
            for i, idx in enumerate(a["initial_ids"]):
                if idx in (411, 2290) and dx == 1 and seed in (1973000, 1973001, 1973005):
                    choices[f"id{idx}_T{t}"] = (i, native["path"][t, i])
        poses = {"GT": gt, "accepted": a["online_pose"][0]}
        for key, (i, p) in choices.items():
            result = dict(
                meta, method=key, available=p is not None, id=int(a["initial_ids"][i]) if i is not None else None
            )
            if p is not None:
                result.update(**vector("pose", p, POSE), **gx.signed(p, gt, cad))
                poses[key] = p
            results.append(result)
        for row in commands(models["actor"], a, 0, poses, meta):
            keys = ("seed", "dx", "method", "available", "alpha")
            actions.append(
                {
                    k: v
                    for k, v in row.items()
                    if k in keys or k.startswith(("plug_", "tcp_", "target_", "GT_", "vs_GT_"))
                }
            )
    for filename, rows in (
        ("candidates", stages),
        ("results", results),
        ("changes", interventions),
        ("per_frame", profiles),
        ("actor", actions),
    ):
        write(out / (filename + ".csv"), rows)
    summaries(out, results, profiles, actions, paired)


def summaries(out, results, profiles, actions, paired):
    means, contrasts, stats = [], [], []
    for dx in OFFSETS:
        sets = {
            k: {r["seed"]: r for r in results if r["method"] == k and r["dx"] == dx and r["available"]}
            for k in (*"ABCDEFGH", "M1", "M2", "M3", "M4", "X")
        }
        # E is the full native cohort. M1 matches exactly the M2/M3/M4/X intervention seeds.
        sets["M1"] = {s: r for s, r in sets["M1"].items() if dx and s in paired}
        for k, values in sets.items():
            if not values:
                continue
            cmd = [r for r in actions if r["method"] == k and r["dx"] == dx and r["seed"] in values]
            scores = ("GT_plug_l2", "GT_tcp_l2", "GT_um", "GT_deg")
            assert len(cmd) == len(values)
            means.append(
                dict(
                    dx=dx,
                    method=k,
                    n=len(values),
                    **{metric: np.mean([r[metric] for r in values.values()]) for metric in METRICS},
                    **{metric: np.mean([r[metric] for r in cmd]) for metric in scores},
                )
            )
        for before, after in ("AB", "BC", "BD", "DE", "BF", "FE", "BE", "GB", "GH", "HE", "AE"):
            common = sorted(sets[before].keys() & sets[after].keys())
            for metric in METRICS[1:]:
                diff = np.array([sets[after][s][metric] - sets[before][s][metric] for s in common])
                contrasts.append(
                    dict(
                        dx=dx,
                        contrast=before + after,
                        metric=metric,
                        n=len(common),
                        switches=(
                            sum(sets[after][s]["id"] != sets[before][s]["id"] for s in common)
                            if before != "A"
                            else None
                        ),
                        mean=np.mean(diff),
                        improve=sum(diff < 0),
                        tie=sum(diff == 0),
                        worse=sum(diff > 0),
                    )
                )
        for key in ("E", "M1", "M2", "M3", "M4", "X"):
            branch = "M1" if key == "E" else key
            v = [r for r in profiles if r["dx"] == dx and r["branch"] == branch and r["seed"] in sets[key]]
            if v:
                stats.append(
                    dict(
                        dx=dx,
                        branch=key,
                        n=len(v),
                        switches=sum(r["switch"] for r in v),
                        **{
                            k: np.mean([r[k] for r in v])
                            for k in v[0]
                            if k not in ("dx", "seed", "branch", "switch")
                        },
                    )
                )
    write(out / "summary.csv", means)
    write(out / "contrasts.csv", contrasts)
    write(out / "conditioning.csv", stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    out = parser.parse_args().output
    out.mkdir(exist_ok=False)
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        enable_cameras=True,
        device="cuda",
        kit_args="--/persistent/isaac/asset_root/cloud=" + str(ROOT.parent.parent / "official"),
    ).app
    try:
        with frozen_source() as (j, models, renderer, _):
            analyze(j, models, renderer, out)
        print("VERIFIED", out, flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
