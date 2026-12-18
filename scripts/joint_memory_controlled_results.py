"""Read-only inputs for analysis. Never resets physics or performs an optimizer step."""

import argparse
import csv
from collections import defaultdict
from itertools import combinations

import numpy as np
import torch

import joint_memory_controlled as job
from joint_memory_controlled import OUT, mb, prior, r, u


def table(name, rows):
    u.table(name, rows, OUT)


def parse(x):
    if x in ("True", "False"):
        return int(x == "True")
    if x == "":
        return None
    try:
        return float(x)
    except ValueError:
        return x


def read(name, folder=OUT):
    with (folder / f"{name}.csv").open() as f:
        return [{k: parse(v) for k, v in row.items()} for row in csv.DictReader(f)]


def labels(name):
    return dict(name=name, mode=name[0], rep=int(name[1:]) if name != "I" else 0)


def by(rows, keys):
    groups = defaultdict(list)
    for v in rows:
        groups[tuple(v[k] for k in keys)].append(v)
    return groups


def mean(rows, k):
    values = [v[k] for v in rows if v.get(k) is not None and np.isfinite(v[k])]
    return float(np.mean(values)) if values else None


def reduce(rows, keys, cols):
    return [
        dict(zip(keys, idx), n=len(v), **{k: mean(v, k) for k in cols}) for idx, v in by(rows, keys).items()
    ]


def frozen(j, w, name, batch, study=job):
    state = u.load(study.checkpoint(name, batch))
    assert state["round"] == batch + 30
    if name != "I":
        assert state["budget"]["run"] == name
    x = mb.restore(j, state, w, job.MODES[name[0]])
    for model in x.models.values():
        model.eval().requires_grad_(False)
    return x


def stages(a):
    masks = prior.masks(a)
    i = np.arange(1, len(a["action"]) + 1)
    return {k: masks[k] for k in ("all", "pre", "contact", "inserted")} | dict(early=(i >= 30) & (i <= 70))


def summarize(data, mask):
    row = {"frames": int(mask.sum())}
    for k, values in data.items():
        v = values[mask]
        valid = np.isfinite(v)
        if valid.any():
            row[k] = float(v[valid].mean())
        if k == "static":
            row["static_count"] = int(valid.sum())
    return row


def altered(e, x, original, index, seed):
    """One-frame spatial kernels. Only past observed RGB moves; body and rendered tokens stay at their own time."""
    from pose_while_inserting.memory_pose import spatial

    rng = np.random.default_rng([seed, index])
    enc = x.enc
    n = len(original)
    low = e.d["low"][:n]
    assert e.d["available"][:n].all()
    # Cache image and body tokens separately before the spatial transformer.
    tokens = []
    hook = enc.spatial.register_forward_pre_hook(lambda module, args: tokens.append(args[0]))
    try:
        real = [enc.frame_tokens(e.d["images"][i : i + 1].cuda(), low[i : i + 1])[0] for i in range(n)]
    finally:
        hook.remove()
    ref = [enc.frame_tokens(e.ref["images"][i : i + 1].cuda(), low[i : i + 1])[0] for i in range(n)]

    def memory(values):
        lag = torch.arange(len(values) - 1, -1, -1, device=low.device)
        return spatial(enc.history_memory(torch.stack(values)[None], lag)[0])

    first, _ = x.head.initialize(enc, e.d["images"][:1], e.ref["images"][:1], low[:1])
    variants = {k: [] for k in ("real", "repeat", "shuffle")}
    change = defaultdict(list)
    for t in range(n):
        begin = max(0, t - 29)
        past = list(range(begin, t))
        shuffled = rng.permutation(past).tolist()
        refmem = memory(ref[begin : t + 1])
        assert sorted(shuffled) == past
        for key, images in (("real", past), ("repeat", [t] * len(past)), ("shuffle", shuffled)):
            frames = []
            for i, j in zip(past, images):
                if i == j:
                    frames.append(real[i])
                else:
                    mixed = torch.cat((tokens[j][:, :396], tokens[i][:, 396:]), 1)
                    frames.append(enc.spatial(mixed)[0])
            obs = memory(frames + [real[t]])
            z = obs - refmem
            if key == "real":
                baseline = obs
                baseline_z = z
                if t == 0:
                    anchor = z
            pred, _ = x.head(first, z, anchor)
            variants[key].append(pred.float())
            change[key].append(torch.stack([(obs - baseline).norm(), (z - baseline_z).norm()]))
    ys = {key: torch.cat(v) for key, v in variants.items()}
    assert torch.equal(ys["real"], original)
    for key in ("shuffle", "repeat"):
        assert torch.equal(ys[key][0], original[0])
    return {k: (v, torch.stack(change[k]).cpu().numpy()) for k, v in ys.items()}


def motion(p):
    return r.base.labels(p[0], p)["G"]


@torch.no_grad()
def replay():
    from frozen_adaptation_results import control_checks, rotation
    from pose_while_inserting import joint_ppo as j
    from pose_while_inserting.ppo_env import Task
    from scipy.spatial.transform import Rotation

    m, w = job.config()
    folder = OUT / "fixed"
    folder.mkdir(exist_ok=True)
    refnet = frozen(j, w, "I", 0)
    validator = j.CandidateRenderer("cuda")
    archive = {}
    for i, (case, path) in enumerate(job.FIXED.items()):
        rec = mb.read(path / "record.json")
        a = mb.arrays(path, rec["seed"])
        control_checks(a, "predicted", False)
        e = mb.fixed_episode(a, case)
        base = Rotation.from_rotvec(a["reference_error"][:-1, 3:] * Task.carry_rad) * rotation(
            a["tcp_in_fixture"][:-1]
        )
        archive[case] = (i, a, e, base)
    checks = [("I", 0)] + [
        (k, b)
        for k in m["order"]
        for b in range(1, 5)
        if job.checkpoint(k, b).exists() and (OUT / k / f"batch{b}/schedule.json").exists()
    ]
    baseline = {}
    rows, commands = [], []
    for name, batch in checks:
        x = refnet if name == "I" else frozen(j, w, name, batch)
        for case, (i, a, e, base) in archive.items():
            n = len(e.transitions)
            u.distribution(x, e, 0, x.head.prior.float().expand(5, -1))
            pred = u.infer_segment(x, e, 0, n)
            variants = (
                altered(e, x, pred, i, m["shuffle_seed"])
                if batch in (0, 4)
                else {"real": (pred, np.zeros((n, 2)))}
            )
            gt = a["label_pose"][:n].astype(float)
            true = motion(gt)
            for key, (p, mem) in variants.items():
                meta = dict(**labels(name), batch=batch, case=case, history=key)
                inputs, _ = u.distribution(x, e, 0, p)
                hand = p.cpu().numpy().astype(float)
                lever = base.apply(hand[:, :3])
                cmd = prior.command(x.actor, inputs, lever)
                if key == "real":
                    real = cmd
                if name == "I" and key == "real":
                    baseline[case] = (hand, inputs, lever, cmd)
                    if case == "normal":
                        np.testing.assert_array_equal(hand, a["online_pose"][:n])
                        np.testing.assert_array_equal(cmd["inputs"], a["actor_input"])
                        np.testing.assert_array_equal(cmd["mu"], a["pre"])
                        np.testing.assert_allclose(cmd["tcp"], a["executed_tcp_action"], atol=2e-6)
                h0, i0, l0, base_cmd = baseline[case]
                if name[0] == "F" and key == "real":
                    np.testing.assert_array_equal(hand, h0)
                assert np.isfinite(hand).all()
                valid = []
                for t, q in enumerate(hand):
                    v = validator.render_contact(
                        q, a["joint_position_m"][t], a["reference_m"][t], a["valid"][t]
                    )
                    valid.append("ok" if v["candidate_valid"] else v["reason"])
                valid = np.asarray(valid)
                geo = prior.geometry(a, hand)
                predicted = motion(hand)
                geo.update(
                    memory_change=mem[:, 0],
                    difference_change=mem[:, 1],
                    grip_motion_error=prior.NORM(predicted[:, :3] - true[:, :3]),
                    rotation_motion_error=prior.NORM(predicted[:, 3:] - true[:, 3:]),
                    grip_response=prior.NORM(predicted[:, :3]),
                    rotation_response=prior.NORM(predicted[:, 3:]),
                    grip_truth=prior.NORM(true[:, :3]),
                    rotation_truth=prior.NORM(true[:, 3:]),
                )
                # Never execute these counterfactuals or feed them into later observations.
                comparisons = {"both": (cmd, base_cmd)}
                if key == "real":
                    comparisons.update(
                        pose_only=(prior.command(refnet.actor, inputs, lever), base_cmd),
                        actor_only=(prior.command(x.actor, i0, l0), base_cmd),
                    )
                else:
                    comparisons.update(vs_real=(cmd, real))
                data = dict(pose=hand, gt=gt, motion=predicted, true=true, valid=valid, **geo, **cmd)
                for stage, mask in stages(a).items():
                    rows.append(
                        dict(
                            **meta,
                            stage=stage,
                            first=geo["add"][0],
                            invalid=int((valid[mask] != "ok").sum()),
                            last_grip=geo["grip_response"][-1],
                            last_rotation=geo["rotation_response"][-1],
                            **summarize(geo, mask),
                        )
                    )
                for swap, (action, target) in comparisons.items():
                    series = prior.controls(action, target)
                    if swap.endswith("_only"):
                        data.update({swap + "_" + k: v for k, v in action.items()})
                    for stage, mask in stages(a).items():
                        commands.append(dict(**meta, stage=stage, swap=swap, **summarize(series, mask)))
                np.savez(folder / f"{name}_{batch}_{case}_{key}.npz", **data)
        table("fixed", rows)
        table("commands", commands)
        print("FIXED", name, batch, len(rows), flush=True)


def contact(path, a, row):
    with np.load(path / "substeps.npz") as f:
        z = dict(f)
    assert len(z["tick"]) == a["substeps"].sum()
    starts = np.flatnonzero(z["substep"] == 1)
    np.testing.assert_array_equal(z["tick"][starts], a["physics_step"][:-1] + 1)
    for key in ("net_N", "lip_N"):
        np.testing.assert_allclose(np.maximum.reduceat(z[key], starts), a[key], rtol=1e-6, atol=1e-9)
    mm, deg = z["grip_m"] * 1000, np.rad2deg(z["rotation_rad"])
    data = prior.physical_data(a)
    row.update(prior.contact_row(data, {}))
    row.update(grip_max=float(mm.max()), rot_max=float(deg.max()), substep_n=len(mm))
    if row["reason"] == "grasp_slip":
        assert mm[-1] > 0.60 or deg[-1] > 2
        row["slip_type"] = (
            "both" if mm[-1] > 0.60 and deg[-1] > 2 else "translation" if mm[-1] > 0.60 else "rotation"
        )
    early = (z["action"] >= 30) & (z["action"] <= 70)
    if early.any():
        row.update(early_net=z["net_N"][early].max(), early_mm=mm[early].max(), early_deg=deg[early].max())
    return data


def add_flags(row):
    why = row["reason"]
    kind = row.get("slip_type")
    row.update(
        reject=int(not row["legal"]),
        trans_failure=int(kind in ("translation", "both")),
        rot_failure=int(kind in ("rotation", "both")),
        slip_failure=int(why == "grasp_slip"),
        overload_failure=int(why == "overload"),
        collision_failure=int(why == "hand_socket"),
        timeout=int(
            row["steps"] == 255 and why != "success" and not kind and why not in ("hand_socket", "overload")
        ),
        attempt_success=int(row["success"]),
        legal_success=int(row["success"]) if row["legal"] else None,
    )


def model_names(m, output=OUT):
    return [k for k in m["evaluators"] if (output / "evaluation" / k / "done.json").exists()]


@torch.no_grad()
def closed(study=job, label=labels, config=job.config):
    from pose_while_inserting import joint_ppo as j

    m, w = config()
    names = model_names(m, study.OUT)
    assert names and names[0] == "I"
    actors = {name: frozen(j, w, name, 0 if name == "I" else 4, study).actor for name in names}
    folder = study.OUT / "closed"
    folder.mkdir(exist_ok=True)
    episodes, phase_rows, prefixes = [], [], []
    runs = {name: mb.read(study.OUT / "evaluation" / name / "run.json") for name in names}
    for index, (seed, g) in enumerate(m["evaluation"]):
        raw, records, metrics = {}, {}, {}
        for name in names:
            run = runs[name]
            assert run["batches"] == 0 and len(run["records"]) == m["eval_attempts"]
            row = run["records"][index]
            assert row["seed"] == seed and row["attempt"] == index and row["group"] == g
            assert row["model"] == job.MODES[name[0]] and row["version"] == (30 if name == "I" else 34)
            path = folder.parent / "evaluation" / name / f"{index}_{g}_{seed}"
            assert (path / "attempt.json").exists()
            a = mb.arrays(path, seed)
            info = r.monitor(row, a, actors[name])
            row.pop("grasp")
            row.update(label(name))
            records[name] = row
            if info is not None:
                raw[name] = a
                data = contact(path, a, row)
                mb.extra_metrics(row, a)
                n = row["steps"]
                geo = prior.geometry(a, a["online_pose"][:n].astype(float))
                np.testing.assert_allclose(geo["add"], info["add"], rtol=1e-8)
                metrics[name] = geo
                for stage, mask in stages(a).items():
                    v = summarize(geo, mask)
                    phase_rows.append(dict(**label(name), seed=seed, group=g, stage=stage, **v))
                    if stage in ("early", "contact"):
                        row.update(
                            {stage + "_" + k: v[k] for k in ("add", "dynamic", "angle", "frames") if k in v}
                        )
                np.savez(
                    folder / f"{name}_{seed}_{g}.npz",
                    **geo,
                    **{"physical_" + k: v for k, v in data.items()},
                    pose=a["online_pose"][:n],
                )
            add_flags(row)
        same = all(v["legal"] for v in records.values())
        length = min(v["steps"] for v in records.values()) if same else 0
        for name, row in records.items():
            row.update(common_legal=int(same), common_n=length)
            if length:
                row.update(
                    {
                        "common_" + k: v
                        for k, v in summarize(metrics[name], np.arange(row["steps"]) < length).items()
                    }
                )
            episodes.append(row)
        for left, right in combinations(names, 2):
            p = dict(seed=seed, group=g, left=left, right=right, available=left in raw and right in raw)
            if p["available"]:
                a, b = raw[left], raw[right]
                p.update(
                    mb.compare(a, b),
                    n=min(len(a["action"]), len(b["action"])),
                    handoff_add=r.base.metrics(
                        a["label_pose"][:1].astype(float), b["label_pose"][:1].astype(float)
                    )["add"][0],
                )
                for k in (
                    "arm_q",
                    "opening_m",
                    "joint_position_m",
                    "reference_m",
                    "previous_action",
                    "valid",
                ):
                    p["same_" + k] = np.array_equal(a[k][0], b[k][0])
            prefixes.append(p)
        print("CLOSED", index, seed, g, length, flush=True)
    u.table("episodes", episodes, study.OUT)
    u.table("prefixes", prefixes, study.OUT)
    u.table("phases", phase_rows, study.OUT)
    print("EVALUATED", len(episodes), sum(v["steps"] for v in episodes), flush=True)


POSE = "first_add add dynamic_add tip edge gx gy gz x y z rx ry rz angle contact_add contact_dynamic early_add early_dynamic static_um pred_jitter_add error_jitter common_add common_dynamic common_tip common_angle".split()
TASK = "legal attempt_success legal_success reject trans_failure rot_failure slip_failure collision_failure overload_failure timeout first_inserted depth_mm axial_mm lateral_mm final_mm angle_deg net_N lip_N grip_max rot_max early_net early_mm early_deg reward steps plug_z_mean plug_z_negative_limit tcp_um".split() + list(
    prior.REWARDS
)
FIX = "first add dynamic angle tip jitter static grip_motion_error rotation_motion_error grip_truth rotation_truth grip_response rotation_response memory_change difference_change".split()
CMD = "kl inputs mu tcp_translation tcp_rotation tcp_axial plug_translation plug_rotation plug_axial tcp_jitter".split()
CONTRASTS = ("JS", "JF", "SF", "FI", "SI", "JI")


def training(m, study=job, label=labels):
    from pose_while_inserting.task_checkpoint import validate_round, verify_equal

    train, batches, grad, adam, bounds = [], [], [], [], []
    for name in m["order"]:
        path = study.OUT / name
        init = u.load(study.checkpoint(name, 0) if study is not job else mb.SOURCE)
        seen = set()
        previous = None
        if not path.exists():
            continue
        for attempt in sorted(path.glob("*/attempt.json")):
            record = attempt.parent / "record.json"
            row = mb.read(record if record.exists() else attempt)
            assert m["training"][name[1]][row["attempt"]] == [row["seed"], row["group"]]
            row.update(label(name))
            row.pop("grasp", None)
            if row.get("steps"):
                a = mb.arrays(attempt.parent, row["seed"])
                contact(attempt.parent, a, row)
                add_flags(row)
            train.append(row)
        for b in range(1, 5):
            root = path / f"batch{b}"
            if not study.checkpoint(name, b).exists():
                continue
            state = u.load(study.checkpoint(name, b))
            validate_round(state, 30 + b)
            verify_equal(init["update_schedule"], state["update_schedule"])
            if name[0] == "F":
                for k in ["encoder", "decoder"]:
                    verify_equal(init[k], state[k])
            order = mb.read(root / "order.json")
            summary = mb.read(root / "schedule.json")
            full = mb.read(root / "full.json")
            first = mb.read(root / "first.json")
            policy = read("policy", root)
            critic = read("critic", root)
            samples = read("gae", root)
            assert full["full_replay_n"] == len(samples) == 480 and full["version"] == 29 + b
            assert (
                max(first["logp"], full["full_max_logp_error"], full["logp"], policy[0]["max_abs_logp_delta"])
                < 0.001
            )
            ids = [(v["episode"], int(v["t"])) for v in samples]
            assert sorted(ids) == sorted((ep, i) for ep, s, t in order for i in range(s, t))
            assert not seen.intersection(ids)
            seen.update(ids)
            assert len(seen) == b * 480
            meta = dict(**label(name), batch=b)
            if previous:
                same = previous["episode"] == samples[0]["episode"]
                record = dict(**meta, continued=same)
                if same:
                    ep = path / previous["episode"]
                    assert samples[0]["t"] == previous["t"] + 1 and previous["truncated"]
                    v = mb.read(ep / "cut/boundary.json")
                    assert v["before"] == v["after"] and v["old_bootstrap"] == previous["next_value"]
                    record.update(
                        t=samples[0]["t"],
                        tick=v["before"]["tick"],
                        old=v["old_bootstrap"],
                        new=samples[0]["value"],
                    )
                    if name[0] != "F":
                        z = mb.read(ep / "rebuild.json")
                        assert z["max_pose_error"] == 0
                        record.update(
                            {
                                k: z[k]
                                for k in (
                                    "max_pose_error",
                                    "anchor_change",
                                    "first_change",
                                    "seconds",
                                    "verify_seconds",
                                )
                            }
                        )
                bounds.append(record)
            previous = samples[-1]
            used = [v for v in policy if v["applied"]]
            assert len(used) == summary["joint_updates"] and len(critic) == summary["critic_updates"]
            assert sum(v["n"] for v in used) == summary["actor_samples"]
            assert sum(v["n"] for v in critic) == summary["critic_samples"] == 1920
            assert all((v["kl"] <= 0.015) == bool(v["applied"]) for v in policy)

            def avg(rows, k):
                return float(np.average([v[k] for v in rows], weights=[v["n"] for v in rows]))

            batches.append(
                dict(
                    **meta,
                    **summary,
                    full=full["full_max_logp_error"],
                    live=full["logp"],
                    first=first["logp"],
                    kl_peak=max(v["kl"] for v in policy),
                    clip_scale=mean(used, "clip_scale"),
                    actor_share=mean(used, "actor_share"),
                    critic=avg(critic, "critic"),
                    critic_scale=mean(critic, "clip_scale"),
                    pose_replay_s=full["seconds"],
                    **{
                        k: avg(used, k)
                        for k in ("policy", "pose", "translation", "rotation", "sdf", "kl", "clip", "ratio")
                    },
                )
            )
            if b in m.get("diagnostic_batches", (1, 4)):
                for v in read("gradients", root):
                    grad.append(dict(**meta, **v))
            net = mb.read(root / "parameter_delta.json")
            for (module,), values in by(read("updates", root), ["module"]).items():
                adam.append(
                    dict(
                        **meta,
                        module=module,
                        delta=net[module],
                        steps=len(values),
                        first=values[0]["update"],
                        pre=mean(values, "pre"),
                        post=mean(values, "post"),
                        relative=mean(values, "relative"),
                    )
                )
    u.table("training", train, study.OUT)
    u.table("batches", batches, study.OUT)
    u.table("gradients", grad, study.OUT)
    u.table("changes", adam, study.OUT)
    u.table("boundaries", bounds, study.OUT)
    print("TRAINING", len(train), len(batches), sum(v["steps"] for v in train if "steps" in v))


def summarize_closed(m):
    rows = read("episodes")
    cols = POSE + TASK
    assert len(rows) == 18 * len(model_names(m))
    runs = reduce(rows, ["mode", "name", "rep", "seed"], cols)
    table("by_seed_run", runs)
    table("by_run", reduce(runs, ["mode", "name", "rep"], cols))
    table("by_offset_run", reduce(rows, ["mode", "name", "rep", "group"], cols))
    table("by_offset", reduce(reduce(rows, ["mode", "seed", "group"], cols), ["mode", "group"], cols))
    table("by_seed", reduce(runs, ["mode", "seed"], cols))
    table("overall", reduce(reduce(runs, ["mode", "seed"], cols), ["mode"], cols))
    counts = []
    for (mode,), v in by(rows, ["mode"]).items():
        counts.append(
            dict(
                mode=mode,
                attempts=len(v),
                actions=sum(t["steps"] for t in v),
                **{
                    k: sum(t[k] for t in v)
                    for k in (
                        "legal",
                        "success",
                        "reject",
                        "slip_failure",
                        "rot_failure",
                        "trans_failure",
                        "overload_failure",
                        "collision_failure",
                        "timeout",
                        "common_legal",
                    )
                },
            )
        )
    table("counts", counts)
    lookup = {(v["name"], v["seed"], v["group"]): v for v in rows}
    pairs = []
    for contrast in CONTRASTS:
        for rep in range(1, 4):
            for seed, g in m["evaluation"]:
                left, right = [lookup.get((k + str(rep) if k != "I" else k, seed, g)) for k in contrast]
                if not left or not right:
                    continue
                legal = left["legal"] and right["legal"]
                v = dict(contrast=contrast, rep=rep, seed=seed, group=g, paired=legal)
                for k in cols:
                    if (
                        (legal or k in ("attempt_success", "legal", "reject"))
                        and left.get(k) is not None
                        and right.get(k) is not None
                    ):
                        v[k] = left[k] - right[k]
                pairs.append(v)
    table("pairs", pairs)
    repseed = reduce(pairs, ["contrast", "rep", "seed"], cols)
    table("paired_rep_seed", repseed)
    table("paired_rep", reduce(repseed, ["contrast", "rep"], cols))
    seed_rows = reduce(repseed, ["contrast", "seed"], cols)
    table("paired_seed", seed_rows)
    table(
        "paired_offset",
        reduce(reduce(pairs, ["contrast", "group", "seed"], cols), ["contrast", "group"], cols),
    )
    details = []
    for (contrast,), v in by(seed_rows, ["contrast"]).items():
        for k in cols:
            vals = np.array([x[k] for x in v if x[k] is not None])
            if vals.size:
                details.append(
                    dict(
                        contrast=contrast,
                        metric=k,
                        n=len(vals),
                        mean=vals.mean(),
                        median=np.median(vals),
                        min=vals.min(),
                        max=vals.max(),
                        lower=(vals < 0).sum(),
                        equal=(vals == 0).sum(),
                        higher=(vals > 0).sum(),
                    )
                )
    table("contrasts", details)


def summarize_fixed():
    fixed = read("fixed")
    cmd = read("commands")
    for inputs, name, extra, cols in [(fixed, "fixed", [], FIX), (cmd, "commands", ["swap"], CMD)]:
        groups = ["mode", "batch", "history", "stage", *extra]
        # Average cases within their original physical seed before averaging seeds.
        for v in inputs:
            v["seed"] = int(job.FIXED[v["case"]].name.split("_")[-1])
        cases = reduce(inputs, [*groups, "case"], cols)
        case_seeds = reduce(inputs, [*groups, "name", "seed"], cols)
        runs = reduce(case_seeds, [*groups, "name"], cols)
        table(name + "_case", cases)
        table(name + "_run", runs)
        table(name + "_means", reduce(runs, groups, cols))
    changes = []
    for item, vals in by(fixed, ["name", "batch", "stage", "case"]).items():
        if len(vals) < 3:
            continue
        original = next(v for v in vals if v["history"] == "real")
        for v in vals:
            if v is original:
                continue
            changes.append(
                {k: v[k] for k in ("mode", "name", "batch", "stage", "case", "history", "seed")}
                | {k: v[k] - original[k] for k in FIX if v.get(k) is not None and original.get(k) is not None}
            )
    table("interventions", changes)
    table("interventions_case", reduce(changes, ["mode", "stage", "case", "history"], FIX))


def figures():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    out = OUT / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#fcfcfa",
            "axes.facecolor": "#fcfcfa",
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.edgecolor": "#9ba7ad",
            "text.color": "#152c3b",
            "axes.labelcolor": "#152c3b",
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.22,
        }
    )
    colors = dict(I="#637184", F="#3477ab", S="#bd6218", J="#078273")
    names = dict(I="Initial", F="Frozen", S="Stop", J="Joint")
    modes = [v["mode"] for v in read("overall")]
    modes = [k for k in colors if k in modes]

    def select(rows, **params):
        return [v for v in rows if all(v[k] == z for k, z in params.items())]

    def save(fig, file, title, caption):
        fig.suptitle(title, x=0.06, ha="left", fontsize=16, fontweight="bold")
        fig.text(0.06, 0.024, caption, fontsize=9, color="#456070")
        fig.tight_layout(rect=(0.025, 0.055, 0.985, 0.93), h_pad=2, w_pad=2)
        fig.savefig(out / (file + ".png"), dpi=180)
        plt.close(fig)

    batches = read("batches")
    fixed = read("fixed_run")
    runs = read("by_run")
    matched = set.intersection(*[{q["rep"] for q in runs if q["mode"] == k} for k in "FSJ"])

    def paired(rows):
        return [q for q in rows if q["mode"] == "I" or labels(q["name"])["rep"] in matched]

    def trend(ax, rows, key, title, initial=None):
        for mode in modes[1:]:
            v = select(rows, mode=mode)

            def coords(values):
                xx = sorted({q["batch"] for q in values if q.get(key) is not None})
                yy = [mean(select(values, batch=b), key) for b in xx]
                if initial is not None:
                    xx.insert(0, 0)
                    yy.insert(0, initial)
                return xx, yy

            for (n,), run in by(v, ["name"]).items():
                ax.plot(*coords(run), color=colors[mode], lw=1, alpha=0.25)
            ax.plot(*coords(paired(v)), color=colors[mode], label=names[mode], lw=2, marker="o", ms=4)
        ax.set_xticks(range(0 if initial is not None else 1, 5))
        ax.set_title(title)

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7))
    for ax, k, title in zip(
        axes.flat,
        ["policy", "pose", "sdf", "critic", "kl_peak", "clip"],
        [
            "PPO policy loss",
            "Pose loss",
            "Weighted SDF loss",
            "Critic MSE",
            "Peak replay KL",
            "PPO clip fraction",
        ],
    ):
        trend(ax, batches, k, title)
        if k == "kl_peak":
            ax.axhline(0.015, ls="--", color="#9b343b", lw=1)
    axes[0, 0].legend(frameon=False)
    save(
        fig,
        "01_training",
        "Full PPO schedule   /   losses and policy change",
        "Thin lines show all runs. Bold lines average repeats 2 and 3. Peak KL includes stopped visits. The dashed line marks 0.015.",
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 7))
    for ax, (stage, k, title) in zip(
        axes.flat,
        [
            ("all", "first", "Initial frame"),
            ("all", "add", "Full ADD"),
            ("contact", "add", "Contact ADD"),
            ("all", "tip", "Insertion tip"),
        ],
    ):
        v = select(fixed, history="real", stage=stage)
        trend(ax, v, k, title + " (µm)", mean(select(v, mode="I"), k))
    axes[0, 0].legend(frameon=False)
    save(
        fig,
        "02_fixed",
        "Identical observations   /   pose drift by batch",
        "Four cases from three old seeds. Thin lines show all runs. Bold lines average repeats 2 and 3 from the shared checkpoint.",
    )
    ep = read("episodes")
    pos = np.arange(len(modes))
    fig, (ax, other) = plt.subplots(1, 2, figsize=(11, 5.6))
    for i, mode in enumerate(modes):
        v = select(ep, mode=mode)
        ax.bar(i, 100 * mean(v, "attempt_success"), color=colors[mode], width=0.62)
        ax.text(
            i,
            100 * mean(v, "attempt_success") + 2,
            f"{sum(int(q['success']) for q in v)}/{len(v)}",
            ha="center",
        )
    ax.set_ylim(0, 114)
    ax.set_title("Frozen evaluation   /   success (%)")
    ax.set_xticks(pos, [names[k] for k in modes])
    train = read("training")
    rows = []
    for mode in modes:
        ev = select(ep, mode=mode)
        tr = select(train, mode=mode)
        for source, v in (("Eval", ev), ("Train", tr)):
            if not v:
                continue
            rows.append(
                [
                    source + " " + mode,
                    len(v),
                    sum(not q["legal"] for q in v),
                    sum(q.get("slip_type") == "translation" for q in v),
                    sum(q.get("slip_type") == "rotation" for q in v),
                    sum(q["cut"] for q in v),
                    sum(q["success"] for q in v),
                ]
            )
    other.axis("off")
    other.set_title("Attempts by outcome   /   separate protocols")
    tab = other.table(
        cellText=rows,
        colLabels=["Group", "Total", "Reset", "Shift", "Turn", "Cut", "Success"],
        cellLoc="center",
        bbox=(0, 0.06, 1, 0.88),
        colWidths=[0.19, 0.12, 0.13, 0.12, 0.12, 0.11, 0.17],
    )
    tab.auto_set_font_size(False)
    tab.set_fontsize(10)
    for (row, col), cell in tab.get_celld().items():
        cell.set_edgecolor("#fcfcfa")
        cell.set_facecolor(
            "#213c51" if row == 0 else "#e4ecf2" if rows[row - 1][0].startswith("Eval") else "#faf0df"
        )
        if row == 0:
            cell.get_text().set_color("white")
    save(
        fig,
        "03_outcomes",
        "Frozen deterministic evaluation   /   insertion and failure",
        "Reset = rejected handoff. Shift / Turn = slip protection. Cut = budget end. Training uses stochastic actions.",
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.4))
    for ax, (k, title, limit) in zip(
        axes,
        [
            ("net_N", "Peak net force (N)", None),
            ("grip_max", "Peak grip shift (mm)", 0.6),
            ("rot_max", "Peak rotation (°)", 2),
        ],
    ):
        for i, mode in enumerate(modes):
            vs = [q[k] for q in select(ep, mode=mode) if q.get(k) is not None]
            ax.boxplot([vs], positions=[i], widths=0.45, showfliers=False, medianprops=dict(color="#162d3d"))
            ax.scatter(i + np.linspace(-0.19, 0.19, len(vs)), vs, color=colors[mode], alpha=0.6, s=12)
        if limit:
            ax.axhline(limit, color="#9b343b", ls="--", lw=1)
        ax.set_title(title)
        ax.set_xticks(pos, [names[k] for k in modes], fontsize=9)
    save(
        fig,
        "04_contact",
        "Contact quality   /   substep extrema",
        "Points are episodes with actions, not independent samples. Boxes show quartiles. Dashed lines mark the grip and rotation limits.",
    )
    gd = read("gradients")
    ch = read("changes")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 6))
    tags = ["first", "before", "contact", "inserted"]
    rows = sorted(
        select(gd, mode="J", module="perception", phase="all"), key=lambda v: (v["rep"], v["batch"])
    )
    heat = np.full((len(rows), 4), np.nan)
    for i, q in enumerate(rows):
        for t, tag in enumerate(tags):
            v = select(gd, name=q["name"], batch=q["batch"], module="perception", phase=tag)
            if v and v[0]["policy_pose"] is not None:
                heat[i, t] = v[0]["policy_pose"]
                ax.text(
                    t,
                    i,
                    f"{heat[i,t]:+.2f}",
                    ha="center",
                    va="center",
                    color="white" if abs(heat[i, t]) > 0.55 else "#203045",
                )
    if rows:
        ax.imshow(heat, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(4), ["First", "Before", "Contact", "Inserted"])
    ax.set_yticks(range(len(rows)), [f"{q['name']} B{int(q['batch'])}" for q in rows])
    ax.grid(False)
    ax.set_title("Joint perception   /   policy vs pose cosine")
    mods = ["cnn", "spatial", "cross1", "cross2", "norm", "initial", "dynamic", "actor", "critic"]
    for k in modes[1:]:
        y = [mean(select(ch, module=v, mode=k), "delta") for v in mods]
        bx.plot(
            [v if v else np.nan for v in y], np.arange(len(mods)), marker="o", color=colors[k], label=names[k]
        )
    bx.set_xscale("log")
    bx.set_yticks(range(len(mods)), mods)
    bx.legend(frameon=False)
    bx.set_title("Mean batch parameter change (L2)")
    save(
        fig,
        "05_gradients",
        "Gradient alignment and observed Adam updates",
        "Left: first minibatch of batches 1 and 4. Blank means absent or undefined. Right: exact zeros omitted on log scale.",
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.2))
    summary = paired(fixed)
    for a, (stage, key, title) in zip(
        axes,
        [
            ("contact", "dynamic", "Contact dynamic ADD (µm)"),
            ("all", "grip_motion_error", "Grip motion error (µm)"),
            ("all", "rotation_motion_error", "Rotation error (°)"),
        ],
    ):

        def final(mode, history):
            return mean(
                select(summary, stage=stage, mode=mode, batch=0 if mode == "I" else 4, history=history), key
            )

        for i, (variant, color) in enumerate([("repeat", "#3e719d"), ("shuffle", "#d98e43")]):
            a.bar(
                pos + (i - 0.5) * 0.35,
                [final(k, variant) - final(k, "real") for k in modes],
                0.33,
                label=variant,
                color=color,
            )
        a.axhline(0, color="#536674", lw=0.9)
        a.set_xticks(pos, [names[k] for k in modes], fontsize=9)
        a.set_title(title)
    axes[0].legend(frameon=False)
    save(
        fig,
        "06_history",
        "Past RGB interventions   /   changed minus real history",
        "Positive values favor real history. Repeats 2 and 3. Current RGB, robot state, reference and executed actions stay fixed.",
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    for a, (k, y, label) in zip(
        axes,
        [
            ("add", "attempt_success", "Insertion success (%)"),
            ("tip", "angle_deg", "Final assembly rotation (°)"),
        ],
    ):
        rate = y == "attempt_success"
        for mode in modes:
            points = select(runs, mode=mode)
            for i, q in enumerate(points):
                x, yval = q[k], q[y] * (100 if rate else 1)
                a.scatter(x, yval, color=colors[mode], label=names[mode] if not i else None, s=60)
                a.annotate(
                    q["name"],
                    (x, yval),
                    xytext=(0, -16 if int(q["rep"]) % 2 else 9),
                    ha="center",
                    textcoords="offset points",
                    fontsize=9,
                )
        a.margins(x=0.1, y=0.18)
        a.set_title(label)
        a.set_xlabel("Full ADD (µm)" if rate else "Insertion tip error (µm)")
        if rate:
            a.set_ylim(90, 104)
    axes[0].legend(frameon=False, fontsize=8)
    save(
        fig,
        "07_pose_insert",
        "Pose accuracy and insertion   /   each frozen checkpoint",
        "All 144 attempts reached step 255 and succeeded. Full and common-duration ADD coincide. Smaller errors are better.",
    )


def verify():
    """Audit the locked lists, denominators, and paired differences without opening a scene."""
    m, _ = job.config()
    models = model_names(m)
    runs = read("by_run")
    attempts = read("episodes")
    batches = read("batches")
    assert len(attempts) == 18 * len(models) <= 180
    assert len(read("prefixes")) == 18 * len(models) * (len(models) - 1) // 2
    train = read("training")
    assert sum(v["steps"] for v in train) <= m["max_train_actions"]
    for name in m["order"]:
        root = OUT / name
        done = mb.read(root / "done.json")
        tr = [v for v in train if v["name"] == name]
        assert done["attempts"] == len(tr) == len(list(root.glob("*/attempt.json"))) <= 12
        assert done["actions"] == sum(v["steps"] for v in tr) <= 1920
        assert done["batches"] == sum(v["name"] == name for v in batches) == done["actions"] // 480
        assert (name in models) == (done["batches"] == 4)
        assert len(list(root.glob("round_*.pt"))) == done["batches"]
    for name in models:
        root = OUT / "evaluation" / name
        ev = [v for v in attempts if v["name"] == name]
        assert [[v["seed"], v["group"]] for v in ev] == m["evaluation"]
        assert len(list(root.glob("*/attempt.json"))) == len(ev)
        for v in ev:
            assert 0 <= v["common_n"] <= v["steps"] <= m["horizon"]
            if v["success"]:
                assert v["legal"] and v["steps"] == m["horizon"] and v["inserted_final"]
            if v["steps"] and v["common_n"] == v["steps"]:
                np.testing.assert_allclose(v["common_add"], v["add"], atol=1e-8)
    fixed = read("fixed")
    assert len(fixed) == (1 + len(batches) + 2 * len(models)) * 4 * 5
    assert not any(v["invalid"] for v in fixed)
    for v in read("paired_rep"):
        for k in ["add", "tip", "net_N", "grip_max", "rot_max", "legal_success"]:
            a, b = [
                next(q[k] for q in runs if q["mode"] == mode and (mode == "I" or v["rep"] == q["rep"]))
                for mode in v["contrast"]
            ]
            np.testing.assert_allclose(a - b, v[k], atol=1e-9)
    print("VERIFIED", len(train), len(batches), len(models), len(attempts), len(fixed))


def report():
    m, _ = job.config()
    training(m)
    summarize_closed(m)
    summarize_fixed()
    figures()
    print("REPORT_OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("replay", "closed", "report", "figures", "verify"))
    stage = parser.parse_args().stage
    if stage in ("closed", "replay", "report"):
        r.old.kit(globals()[stage])
    else:
        globals()[stage]()
