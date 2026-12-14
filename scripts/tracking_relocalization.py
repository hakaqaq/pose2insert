"""Fixed-observation relocalization on the six original-hole development archives."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from frozen_adaptation import ROOT, SOURCE, load_manifest
from tracking_near_plane_audit import change, probe, render, rot, vector, write
from tracking_reject_once import BASE, OUT as REJECT, load

OUT = ROOT / "tracking-relocalization-offline-v1"
RUNS = [(BASE, 1971434), (BASE, 1971437), (REJECT, 1971434), (REJECT, 1971437), (BASE, 1971436), (BASE, 1971444)]
POINTS = ROOT.parent / "oracle-bridge-task-relative18-v1/grasp-prior-hybrid-ablation-v1/cad_points.npz"
BRANCHES = ("original", "direct", "refined")
POSE = "xyzWXYZ"


def name(folder, seed):
    return f'{"source" if folder==BASE else "reject"}_{seed}'


def plan():
    source = load_manifest()
    assert json.loads((REJECT / "manifest.json").read_text())["source_sha256"] == source["source_sha256"]
    rows, logs = [], {}
    for folder, seed in RUNS:
        log = json.loads((folder / "evaluation.log").open().readline())
        assert (
            log[log.index("--checkpoint") + 1] == str(SOURCE)
            and log[log.index("--control-pose-source") + 1] == "predicted"
        )
        assert ("--reject-near-once" in log) == (folder == REJECT)
        logs[str(folder)] = log
        with (folder / "evaluation.csv").open() as f:
            r = next(r for r in csv.DictReader(f) if int(r["seed"]) == seed)
        a = load(folder, seed)
        n = len(a["rgb"]) - 1
        assert int(a["seed"]) == seed and int(r["steps"]) == n == len(a["action"])
        assert (
            r["reason"] == a["reason"]
            and r["checkpoint"] == str(SOURCE)
            and r["control_pose_source"] == "predicted"
        )
        np.testing.assert_array_equal(a["previous_action"][1:], a["executed_tcp_action"])
        np.testing.assert_array_equal(np.diff(a["physics_step"]), a["substeps"])
        assert np.isfinite(a["online_pose"][:n]).all()
        duplicate = folder == REJECT and seed == 1971437
        if duplicate:
            other = load(BASE, seed)
            for k in (
                "rgb",
                "observed",
                "reference_m",
                "valid",
                "available",
                "joint_position_m",
                "opening_m",
                "tcp_in_fixture",
                "arm_q",
                "previous_action",
                "reference_error",
                "pose_candidate",
                "label_pose",
            ):
                np.testing.assert_array_equal(a[k][:187], other[k])
            for k in ("policy_action", "executed_tcp_action", "online_pose"):
                np.testing.assert_array_equal(a[k][:186], other[k][:186])
        for t in sorted({0, n - 20, n - 5, n - 1, n}):
            rows.append(
                dict(
                    run=name(folder, seed),
                    seed=seed,
                    path=str(folder / f"eval_{seed}.npz"),
                    n=n,
                    t=t,
                    tick=int(a["physics_step"][t]),
                    replay_start=t in (n - 20, n - 5),
                    archived_rejection=int(a.get("reject_at", -1)),
                    duplicate_source_1971437=bool(duplicate and t <= 186),
                    status=str(a.get("proposal_status", a["pose_status"])[t]),
                    accepted=str(a["pose_status"][t]),
                    reason=r["reason"],
                    last_inserted=r["inserted_final"],
                    task_success=r["reason"] == "success",
                )
            )
    assert len(rows) == 30 and sum(r["replay_start"] for r in rows) == 12
    OUT.mkdir(exist_ok=False)
    write(OUT / "frames.csv", rows)
    manifest = dict(
        source=str(SOURCE),
        sha256=source["source_sha256"],
        config=source["source_setup"],
        logs=logs,
        frames=rows,
        points=str(POINTS),
        branches=BRANCHES,
        scoring="original geometric masks",
        replay="recorded observations and actions through n inclusive, no rejection or fallback",
        units="TCP xyz m wxyz; signed estimate-GT mm and left SO(3) Log in degrees; near margin um",
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for r in rows:
        if not r["t"]:
            print(r["run"], r["n"], r["reason"], r["archived_rejection"])


def winner(cost):
    ok = np.flatnonzero(np.isfinite(cost))
    return int(ok[cost[ok].argmin()]) if len(ok) else -1


def retrieve(renderer, library, dec, memory, d, t):
    from pose_while_inserting.first_frame_training import as_tensor, two_passes, comparison, render_masks
    from pose_while_inserting.inhand_library import retrieve_top8

    assert d["available"][t].all() and d["observed"][t].any()
    r = retrieve_top8(
        renderer,
        library,
        d["observed"][t],
        d["joint_position_m"][t],
        d["reference_m"][t],
        d["valid"][t],
        d["available"][t],
    )
    full = r["library_cost"]
    assert np.isfinite(full).sum() == r["geometry_valid_count"]
    ids = r["index"]
    if len(ids):
        traj, s, ok1 = two_passes(
            renderer, dec, memory, d, t, as_tensor(r["pose"], memory.device), r["candidate_mask"]
        )
        path = np.stack([p.cpu().double().numpy() for p in traj])
        masks, legal1 = render_masks(renderer, path[1], d, t)
        np.testing.assert_array_equal(ok1, legal1)
        cost1 = comparison(d, t, masks, ok1)["cost"]
        costs = np.stack((r["cost"], cost1, s["cost"]))
        assert np.all(~np.isfinite(costs[2, ~ok1]))
        assert np.array_equal(s["candidate_valid"], np.isfinite(costs[2]))
    else:
        path, costs = np.empty((3, 0, 7)), np.empty((3, 0))
    return dict(
        library_cost=full,
        ids=ids,
        path=path,
        cost=costs,
        eligible=np.isfinite(costs),
        direct=winner(costs[0]),
        refined=winner(costs[2]),
    )


def replay(j, models, renderer, d, t, n, initial, cache):
    """Only the accepted pose changes. No fallback, re-retrieval or accepted action feedback."""
    from pose_while_inserting.first_frame_training import as_tensor

    poses = np.full((n - t + 1, 7), np.nan)
    status = ["not_reached"] * len(poses)
    if initial is None:
        status[0] = "no_legal_start"
        return poses, status
    poses[0], status[0] = initial, "ok"
    p = as_tensor(initial[None], "cuda")
    for i in range(t + 1, n + 1):
        prev = p
        p, flag = j.advance(
            renderer, models["encoder"], models["decoder"], d, i, p, cache, models["encoder"].cfg.history
        )
        if p is not None:
            poses[i - t] = p[0].cpu().numpy()
        if flag.startswith("illegal_"):
            h = prev if flag == "illegal_prior" else p
            flag += ": " + render(renderer, d, i, h[0].cpu().numpy())["reason"]
        status[i - t] = flag
        if flag != "ok":
            break
    return poses, status


def estimate(j, models, renderer, library, run, a, frames):
    import torch
    from frozen_pose_source import poses

    d = {k: a[k] for k in ("available", "observed", "opening_m", "joint_position_m", "reference_m", "valid")}
    d.update(low=poses(a)[0].cuda(), images=torch.from_numpy(a["rgb"]))
    enc = models["encoder"]
    n = frames[0]["n"]
    cache = {}
    for row in frames:
        t = row["t"]
        file = OUT / f"{run}_{t}.npz"
        # Match online single-frame tokenization even when the chosen times have a gap.
        for k in range(max(0, t - enc.cfg.history + 1), t):
            if k not in cache:
                cache[k] = enc.frame_tokens(d["images"][k : k + 1].cuda(), d["low"][k : k + 1])[0]
        memory = j.memory_at(enc, d, t, enc.cfg.history, cache)
        if file.exists():
            continue
        r = retrieve(renderer, library, models["decoder"], memory, d, t)
        print("RETRIEVED", run, t, flush=True)
        if row["replay_start"]:
            for branch, stage in zip(BRANCHES, (None, 0, 2)):
                if stage is None:
                    start = a["online_pose"][t]
                else:
                    slot = r[branch]
                    start = r["path"][stage, slot] if slot >= 0 else None
                # The same original start and causal inputs imply the same suffix.
                if t == n - 5 and branch == "original":
                    with np.load(OUT / f"{run}_{n-20}.npz") as earlier:
                        if earlier["original_status"][-6] == "ok" and np.array_equal(
                            earlier["original_poses"][-6], start
                        ):
                            r["original_poses"] = earlier["original_poses"][-6:]
                            r["original_status"] = earlier["original_status"][-6:]
                            r["shared_suffix"] = True
                            continue
                print("REPLAY", run, t, branch, flush=True)
                r[branch + "_poses"], r[branch + "_status"] = replay(
                    j, models, renderer, d, t, n, start, cache.copy()
                )
        np.savez_compressed(file, **r)
        print("LOCKED", run, t, len(r["ids"]), r["direct"], r["refined"], flush=True)


def run(stage):
    import torch
    from pose_while_inserting import joint_ppo as j
    from pose_while_inserting.task_checkpoint import validate_round, verify_equal

    manifest = json.loads((OUT / "manifest.json").read_text())
    assert load_manifest()["source_sha256"] == manifest["sha256"]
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
    library = np.load(Path(j.__file__).with_name("data") / "inhand_00015.npz")["poses"]
    assert len(library) == 2528
    with torch.no_grad():
        if stage == "estimate":
            for folder, seed in RUNS:
                tag = name(folder, seed)
                frames = [r for r in manifest["frames"] if r["run"] == tag]
                with np.load(folder / f"eval_{seed}.npz") as f:
                    a = {
                        k: f[k]
                        for k in (
                            "available",
                            "observed",
                            "opening_m",
                            "joint_position_m",
                            "reference_m",
                            "valid",
                            "arm_q",
                            "tcp_in_fixture",
                            "previous_action",
                            "reference_error",
                            "rgb",
                            "online_pose",
                        )
                    }
                estimate(j, models, renderer, library, tag, a, frames)
        else:
            assert (OUT / "estimate.complete").exists()
            report(manifest, renderer, library, models["actor"])
    for k, model in models.items():
        assert not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters())
        verify_equal(w[k], model.state_dict())
    (OUT / (stage + ".complete")).touch()


def distance(poses, gt):
    from pose_while_inserting.grasp_00015 import GRIP_Z
    from pose_while_inserting.inhand_library import pose_errors

    dt, dr = pose_errors(poses.astype(float), gt.astype(float))
    return 1000 * np.hypot(dt, GRIP_Z * dr)


def delta(p, q):
    d = change(p, q)
    return np.r_[d[:3] * 1000, np.rad2deg(d[3:])]


def measure(renderer, a, t, p, surface=None):
    from pose_while_inserting.contact_masks import compare_masks
    from grasp_prior_hybrid import measure as cad_measure

    obs = a["observed"][t]
    row = dict(exists=bool(np.isfinite(p).all()), **vector("observed_px", obs.sum((1, 2)), "LR"))
    if not row["exists"]:
        return row
    gt = a["label_pose"][t].astype(float)
    err = delta(p, gt)
    v = probe(renderer, a, t, p)
    row.update(
        **vector("pose", p, POSE),
        **vector("error", err),
        D_mm=distance(p[None], gt)[0],
        mm=np.linalg.norm(err[:3]),
        deg=np.linalg.norm(err[3:]),
        legal=v["candidate_valid"],
        reason=v["reason"],
        **vector("margin_um", v["minimum"], "LR"),
    )
    if v["candidate_valid"]:
        score = compare_masks(obs, v["contact"], a["valid"][t], a["available"][t], True, return_channels=False)
        row.update(
            cost=score["cost"],
            **vector("area_px", v["contact"].sum((1, 2)), "LR"),
            **vector("dice", score["dice"], "LR"),
            **vector("boundary_px", score["boundary_px"], "LR"),
        )
    if surface is not None:
        row["ADD_mm"] = cad_measure(p, gt, a["tcp_in_fixture"][t], surface)["ADD"]
    return row


def commands(actor, a, t, choices, meta):
    from frozen_pose_source import mapping, poses, policy
    from pose_while_inserting.ppo_env import Task
    from scipy.spatial.transform import Rotation

    low, ref = poses(a)
    tcp = a["tcp_in_fixture"][t].astype(float)
    err = a["reference_error"][t].astype(float)
    bp = tcp[:3] + err[:3] * Task.carry_m
    br = Rotation.from_rotvec(err[3:] * Task.carry_rad) * rot(tcp)
    cmds = {}
    out = []
    for method, h in choices.items():
        if not np.isfinite(h).all() or not np.isfinite(np.r_[tcp, err, a["previous_action"][t]]).all():
            out.append(dict(meta, method=method, available=False))
            continue
        _, mu = policy(actor, low[t : t + 1], ref[t : t + 1], h[None])
        action = np.tanh(mu[0])
        tcp_a, alpha, p, r = mapping(action, br.apply(h[:3]), bp, br)
        cmds[method] = (action, tcp_a, p, r)
        if method == "accepted":
            np.testing.assert_allclose(mu[0], a["pre"][t], atol=3e-5)
            np.testing.assert_allclose(tcp_a, a["executed_tcp_action"][t], atol=4e-5)
            np.testing.assert_allclose(p, a["tcp_target_F"][t, :3], atol=1e-7)
            assert (r * rot(a["tcp_target_F"][t]).inv()).magnitude() < 1e-6
        out.append(
            dict(
                meta,
                method=method,
                available=True,
                alpha=alpha,
                **vector("plug", action),
                **vector("tcp", tcp_a),
                **vector("target", np.r_[p, np.roll(r.as_quat(), 1)], POSE),
            )
        )
    if t:
        prev = a["tcp_target_F"][t - 1]
        cmds["last_issued"] = (a["policy_action"][t - 1], a["executed_tcp_action"][t - 1], prev[:3], rot(prev))
    for row in out:
        if not row["available"]:
            continue
        u, v, p, r = cmds[row["method"]]
        for key, (x, y, q, s) in cmds.items():
            dr = (r * s.inv()).as_rotvec(degrees=True)
            dp = 1e6 * (p - q)
            row.update(
                {
                    key + "_plug_l2": np.linalg.norm(u - x),
                    key + "_tcp_l2": np.linalg.norm(v - y),
                    key + "_um": np.linalg.norm(dp),
                    key + "_deg": np.linalg.norm(dr),
                },
                **vector("vs_" + key, np.r_[dp, dr]),
            )
    return out


def frame_metrics(renderer, a, t, r, lib, surface, meta, tables, actor):
    gt = a["label_pose"][t].astype(float)
    ids, path, eligible = r["ids"], r["path"], r["eligible"]
    score = r["library_cost"]
    full_D = distance(lib, gt)
    full = winner(np.where(np.isfinite(score), full_D, np.inf))
    oracle = [winner(np.where(mask, distance(h, gt), np.inf)) for mask, h in zip(eligible, path)]
    if t == 0:
        np.testing.assert_array_equal(ids, a["initial_ids"])
        assert ids[int(r["refined"])] == int(a["init_id"])
    slots = {
        "direct": (0, int(r["direct"])),
        "refined": (2, int(r["refined"])),
        "oracle_top": (0, oracle[0]),
        "oracle_end": (2, oracle[2]),
    }
    blank = np.full(7, np.nan)
    references = {
        "first": a["online_pose"][0],
        "prior": a["online_pose"][t - 1] if t else blank,
        "proposal": a["pose_candidate"][t],
        "accepted": a["online_pose"][t],
        "gt": gt,
        "oracle_full": lib[full] if full >= 0 else blank,
    }
    picks = {"oracle_full": full}
    for name, (stage, slot) in slots.items():
        picks[name] = int(ids[slot]) if slot >= 0 else -1
        references[name] = path[stage, slot] if slot >= 0 else blank
    for name, p in references.items():
        tables["same_frame"].append(
            dict(meta, method=name, id=picks.get(name), **measure(renderer, a, t, p, surface))
        )
    tables["commands"].extend(
        commands(actor, a, t, {k: references[k] for k in ("accepted", "direct", "refined", "gt")}, meta)
    )
    coverage = dict(
        meta,
        library=len(lib),
        legal=np.isfinite(score).sum(),
        top=len(ids),
        full_in_top=full in ids,
        full_rank=1 + int((score < score[full]).sum()) if full >= 0 else None,
        **picks,
    )
    for turn in range(3):
        coverage[f"excluded_T{turn}"] = len(ids) - int(eligible[turn].sum())
        invalid = 0
        for slot, idx in enumerate(ids):
            h = path[turn, slot]
            m = measure(renderer, a, t, h)
            invalid += int(not m["legal"])
            entry = dict(
                meta,
                stage=turn,
                slot=slot,
                id=idx,
                eligible=eligible[turn, slot],
                selection_cost=r["cost"][turn, slot],
                oracle=slot == oracle[turn],
                direct_start=slot == r["direct"],
                refined_start=slot == r["refined"],
                **m,
            )
            if turn:
                prev = path[turn - 1, slot]
                entry.update(
                    **vector("update", delta(h, prev)),
                    delta_D_mm=m["D_mm"] - distance(prev[None], gt)[0],
                    from_start_D_mm=m["D_mm"] - distance(path[0, slot][None], gt)[0],
                )
            tables["candidates"].append(entry)
        coverage[f"invalid_T{turn}"] = invalid
    tables["coverage"].append(coverage)


def window(renderer, a, r, meta, tables):
    t, n = meta["t"], meta["n"]
    original = {}
    for method in BRANCHES:
        poses, status = r[method + "_poses"], r[method + "_status"]
        rows = []
        failed = None
        for k, (p, flag) in enumerate(zip(poses, status)):
            if flag == "not_reached":
                break
            i = t + k
            item = dict(meta, branch=method, index=i, offset=k, status=flag, **measure(renderer, a, i, p))
            if k and item["exists"]:
                step = delta(p, poses[k - 1])
                item.update(**vector("update", step), **vector("needed", delta(a["label_pose"][i], poses[k - 1])))
            if flag != "ok":
                failed = item
                if flag.startswith("illegal_prior"):
                    prior = probe(renderer, a, i, poses[k - 1])
                    item.update(**vector("failed_prior_um", prior["minimum"], "LR"))
            else:
                assert item["legal"]
                rows.append(item)
                if method == "original":
                    original[i] = item
                if i in original:
                    item["vs_original_D_mm"] = item["D_mm"] - original[i]["D_mm"]
            tables["sequence"].append(item)
        rec = dict(
            meta,
            branch=method,
            planned=n - t,
            valid_following=max(0, len(rows) - 1),
            valid_including_start=len(rows),
            complete=len(rows) == n - t + 1,
            failure=failed["status"] if failed else "",
            failure_index=failed["index"] if failed else None,
        )
        if rows:
            last = rows[-1]
            for key in (
                "D_mm",
                "mm",
                "deg",
                "margin_um_L",
                "margin_um_R",
                "cost",
                "dice_L",
                "dice_R",
                "area_px_L",
                "area_px_R",
            ):
                rec["start_" + key] = rows[0][key]
                rec["last_" + key] = last[key]
                rec["change_" + key] = last[key] - rows[0][key]
            rec.update(
                last_index=last["index"],
                sum_rx_deg=sum(x["update_rx"] for x in rows[1:]),
                negative_rx=sum(x["update_rx"] < 0 for x in rows[1:]),
                end_D_mm=last["D_mm"] if rec["complete"] else None,
            )
            common = [x for x in rows if x["index"] in original]
            if common:
                rec.update(
                    common_index=common[-1]["index"],
                    common_delta_D_mm=common[-1]["vs_original_D_mm"],
                    start_delta_D_mm=common[0]["vs_original_D_mm"],
                )
        tables["windows"].append(rec)


def report(manifest, renderer, lib, actor):
    from collections import defaultdict
    from scipy.spatial import cKDTree
    from frozen_adaptation_results import control_checks

    points = np.load(POINTS)["xyz_mm"]
    assert points.shape == (16384, 3)
    surface = (points, cKDTree(points))
    tables = defaultdict(list)
    for folder, seed in RUNS:
        tag = name(folder, seed)
        a = load(folder, seed)
        control_checks(a, "predicted", False)
        for row in manifest["frames"]:
            if row["run"] != tag:
                continue
            meta = {k: row[k] for k in ("run", "seed", "t", "n", "duplicate_source_1971437", "archived_rejection")}
            t = row["t"]
            with np.load(OUT / f"{tag}_{t}.npz") as data:
                r = {k: data[k] for k in data.files}
            frame_metrics(renderer, a, t, r, lib, surface, meta, tables, actor)
            if row["replay_start"]:
                window(renderer, a, r, meta, tables)
        print("SCORED", tag, flush=True)
    assert len(tables["windows"]) == 36 and len(tables["coverage"]) == 30
    for key, records in tables.items():
        write(OUT / (key + ".csv"), records)
    plots(tables)
    overview(tables)


def overview(tables):
    """Descriptive results only. Never impute a terminal error for a stopped branch."""
    lines = [
        "# 固定观测上的原孔口重定位",
        "",
        "六条开发轨迹，30 个指定位置。两条 1971437 的观测至 186 相同，拒绝归档在 186 实际保留旧估计执行过一次。"
        "回放都关闭拒绝，未改写动作历史。成功归档在 255 的原始状态为 terminal，离线按要求继续检查到最后一张观测。",
        "",
        "## 同帧估计",
        "",
        "单位 mm，D 为原 CAD 抓持力臂折算的距离。Oracle 按单一候选 D 最小选取。先前列为上一接受估计，非法时也报告几何误差。"
        "未生成提案处留空。第一帧指本回合自己的首次估计。",
        "",
        "|轨迹|t|全库 Oracle|粗 Oracle|末 Oracle|直接|精化|第一帧|先前|原提案|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    same = {(r["run"], r["t"], r["method"]): r for r in tables["same_frame"]}
    for f in tables["coverage"]:
        keys = ("oracle_full", "oracle_top", "oracle_end", "direct", "refined", "first", "prior", "proposal")
        items = [same[f["run"], f["t"], key] for key in keys]
        entries = [f'{r["D_mm"]:.3f}' if r["exists"] else "" for r in items]
        lines.append(f'|{f["run"]}|{f["t"]}|' + "|".join(entries) + "|")
    lines += [
        "",
        "## 重定位后的单次递推",
        "",
        "合法数仅统计起点之后。D 为起点到最后合法点，ΔD 为与原跟踪最后共同合法帧的差值，负值表示更小。"
        "余量为右侧最小轴向余量，单位 µm。Rx 为接受更新的累计左乘增量（°）。",
        "",
        "|轨迹|起点|方法|合法数|停止下标|起止 D|共同帧|ΔD|起止余量|累计 Rx|",
        "|---|---:|---|---:|---:|---|---:|---:|---|---:|",
    ]
    for r in tables["windows"]:
        if not r["valid_including_start"]:
            lines.append(f'|{r["run"]}|{r["t"]}|{r["branch"]}|无合法起点|||||||')
            continue
        lines.append(
            f'|{r["run"]}|{r["t"]}|{r["branch"]}|{r["valid_following"]}/{r["planned"]}|{r["failure_index"] or ""}|'
            f'{r["start_D_mm"]:.3f}→{r["last_D_mm"]:.3f}|{r["common_index"]}|{r["common_delta_D_mm"]:+.3f}|'
            f'{r["start_margin_um_R"]:.1f}→{r["last_margin_um_R"]:.1f}|{r["sum_rx_deg"]:+.4f}|'
        )
    lines += [
        "",
        "每个 NPZ 按轨迹和观测下标命名。library_cost 的非有限值表示不可选，ids 为原库行号，direct/refined 是 Top-8 内下标。"
        "cost、eligible、path 的首维为 T0/T1/T2，逐轮几何合法性见 candidates.csv。控制量是同帧反事实，accepted 缺失表示没有该帧实发动作，"
        "last_issued 是上一次真实命令，仅供跨时刻比较。未测试物理恢复、任务成功率或新抓持泛化。",
    ]
    for folder, seed in RUNS:
        tag = name(folder, seed)
        lines += ["", f"![{tag}]({tag}.png)"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


def plots(tables):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    for folder, seed in RUNS:
        tag = name(folder, seed)
        rows = [r for r in tables["sequence"] if r["run"] == tag]
        fig, axes = plt.subplots(4, 2, figsize=(12, 10), layout="constrained")
        for col, start in enumerate(sorted({r["t"] for r in rows})):
            for ax, (key, label) in zip(
                axes[:, col],
                [
                    ("D_mm", "D (mm)"),
                    ("margin_um_R", "Right margin (µm)"),
                    ("dice_L", "Left Dice"),
                    ("error_rx", "Signed Rx error (deg)"),
                ],
            ):
                for method in BRANCHES:
                    segment = [
                        r for r in rows if r["t"] == start and r["branch"] == method and r["status"] == "ok"
                    ]
                    ax.plot([r["index"] for r in segment], [r[key] for r in segment], ".-", label=method)
                ax.set_ylabel(label)
                ax.grid(alpha=0.25)
            axes[0, col].legend()
            axes[0, col].set_title(f"Start at observation {start}")
            axes[-1, col].set_xlabel("Original observation index")
        fig.suptitle(tag + "   |   fixed observations, accepted poses only")
        fig.savefig(OUT / (tag + ".png"), dpi=130)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "estimate", "report"))
    stage = parser.parse_args().stage
    if stage == "plan":
        plan()
        return
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        enable_cameras=True,
        device="cuda",
        kit_args="--/persistent/isaac/asset_root/cloud=" + str(ROOT.parent.parent / "official"),
    ).app
    try:
        run(stage)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
