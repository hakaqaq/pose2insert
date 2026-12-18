"""Read physical data and frozen checkpoints. Never collect, train or select a model."""

import argparse
from itertools import product
from time import monotonic
import numpy as np
import torch
import joint_memory_actor_lr as study
import joint_memory_controlled_attribution as old
import joint_memory_controlled_analysis as analysis
from joint_memory_controlled_attribution import prev, mb, u, r, prior
from joint_memory_actor_lr import OUT, checkpoint

DT = 1 / 240
CELLS = ["SH", "JH", "SL", "JL"]


def label(name):
    return dict(
        name=name,
        mode=name[0],
        cell=name if name == "I" else name[0] + name[2],
        rep=0 if name == "I" else int(name[1]),
    )


def save(name, rows):
    u.table(name, rows, OUT)


def read(name):
    return prev.read(name, OUT)


def path(name, i, seed, g, train=False):
    return (OUT if train else OUT / "evaluation") / name / f"{i}_{g}_{seed}"


def completed(m):
    return prev.model_names(m, OUT)


def parameters(m):
    original = u.load(mb.SOURCE)
    initial = mb.adam(original, "initial")
    rows = []
    for name in m["order"]:
        previous = original
        for b in range(1, 5):
            if not checkpoint(name, b).exists():
                break
            s = u.load(checkpoint(name, b))
            study.rates(s, study.LR[name[-1]])
            assert s["budget"]["run"] == name and s["cumulative_actions"] == initial["actions"] + 480 * b
            count = mb.adam(s, name)
            for key, opt, group in [
                ("actor", "joint_optimizer", 1),
                ("pose", "joint_optimizer", 0),
                ("critic", "value_optimizer", 0),
            ]:
                old.adam(s, opt, group, count[key])
            assert count["pose"] == count["actor"] - initial["actor"]
            diff = s["actor"]["log_std"] - original["actor"]["log_std"]
            item = dict(
                **label(name),
                batch=b,
                lr=s["config"]["actor_lr"],
                actor_step=count["actor"],
                critic_step=count["critic"],
                pose_step=count["pose"],
                log_std_delta=u.norm(diff),
                **{f"log_std_{i}": v for i, v in enumerate(count["log_std"])},
            )
            for part, model in [
                ("actor", "actor"),
                ("encoder", "encoder"),
                ("initial", "decoder"),
                ("dynamic", "decoder"),
                ("critic", "critic"),
            ]:
                keys = [k for k in original[model] if model != "decoder" or k == part + ".weight"]

                def vector(x):
                    return torch.cat([x[model][k].flatten().double() for k in keys])

                cur = vector(s)
                for key, ref in [("batch", previous), ("total", original)]:
                    p = vector(ref)
                    item[f"{part}_{key}"] = u.norm(cur - p)
                    item[f"{part}_{key}_relative"] = u.norm(cur - p) / u.norm(p)
            rows.append(item)
            previous = s
    save("parameters", rows)


def location(src, i):
    return OUT / "frames" / f"{src}_{i:02}"


def keys_for(m, names, src):
    if src == "I":
        return [("I", 0)] + [(k, b) for k in m["order"] for b in range(1, 5) if checkpoint(k, b).exists()]
    other = ("J" if src[0] == "S" else "S") + src[1:]
    return [(src, 4)] + ([(other, 4)] if other in names else [])


@torch.no_grad()
def replay():
    from pose_while_inserting import joint_ppo as j
    from pose_while_inserting.ppo_env import Task
    from frozen_adaptation_results import control_checks, rotation
    from scipy.spatial.transform import Rotation
    from pose_while_inserting.task_checkpoint import verify_equal

    m, w = study.active_config()
    names = completed(m)
    assert names and names[0] == "I"
    nets = {key: prev.frozen(j, w, *key, study) for key in keys_for(m, names, "I")}
    inference = {key: old.SingleSlot(x) for key, x in nets.items()}
    validator = j.CandidateRenderer("cuda")
    tested = set()
    start = monotonic()
    for src in names:
        keys = keys_for(m, names, src)
        for i, (seed, g) in enumerate(m["evaluation"]):
            dst = location(src, i)
            if (dst / "ok.json").exists():
                continue
            p = path(src, i, seed, g)
            row = mb.read(p / "record.json")
            n = row["steps"]
            if not n:
                continue
            dst.mkdir(exist_ok=True, parents=True)
            a = mb.arrays(p, seed)
            control_checks(a, "predicted", False)
            e = mb.fixed_episode(a, g)
            assert n == len(e.transitions)
            base = Rotation.from_rotvec(a["reference_error"][:n, 3:] * Task.carry_rad) * rotation(
                a["tcp_in_fixture"][:n]
            )
            refs, mask = [torch.from_numpy(a[k][:n]).cuda() for k in ("reference_m", "valid")]
            preds = {}
            for key in keys:
                x = nets[key]
                pred = inference[key](e)
                if key not in tested:
                    torch.testing.assert_close(pred, u.infer_segment(x, e, 0, n), atol=0, rtol=0)
                    tested.add(key)
                hand = pred.cpu().numpy().astype(float)
                if key[0] == src:
                    np.testing.assert_array_equal(hand, a["online_pose"][:n])
                preds[key] = hand
            hands = np.stack(list(preds.values()))
            valid = (
                torch.stack(
                    [
                        validator.contact_batch(hands[:, t], a["joint_position_m"][t], refs[t], mask[t])[1]
                        for t in range(n)
                    ]
                )
                .cpu()
                .numpy()
            )
            np.savez(dst / "valid.npz", valid=valid, keys=keys)
            if not valid.all():
                np.savez(dst / "invalid.npz", hands=hands)
                raise ValueError(dst)
            for key, hand in preds.items():
                name, b = key
                x = nets[key]
                geo = prior.geometry(a, hand)
                if name == src:
                    online = analysis.load(OUT / "closed" / f"{src}_{seed}_{g}.npz")
                    for k in ("add", "tip", "dynamic", "angle"):
                        np.testing.assert_array_equal(geo[k], online[k])
                prefix = dst / f"{name}_{b}.npz"
                if src != "I":
                    np.savez(prefix, pose=hand, **geo)
                    continue
                u.distribution(x, e, 0, x.head.prior.float().expand(min(n, 5), -1))
                inputs, _ = u.distribution(x, e, 0, torch.as_tensor(hand, device="cuda", dtype=torch.float32))
                lever = base.apply(hand[:, :3])
                cmd = prior.command(x.actor, inputs, lever)
                if name == "I":
                    for field, k in [
                        ("inputs", "actor_input"),
                        ("mu", "old_mean"),
                        ("plug", "policy_action"),
                    ]:
                        np.testing.assert_array_equal(cmd[field], a[k])
                    np.testing.assert_allclose(cmd["tcp"], a["executed_tcp_action"], atol=2e-6)
                    np.testing.assert_allclose(cmd["std"], np.exp(a["old_log_std"]), atol=1e-7)
                    initial = cmd
                    fixed = inputs
                    F = a["label_T_F_TCP"][:n].astype(float)
                    xy = (F[:, :3, 3] + (F[:, :3, :3] @ a["label_pose"][:n, :3, None])[..., 0])[:, :2]
                swaps = dict(both=cmd)
                if name != "I":
                    swaps.update(
                        actor=prior.command(x.actor, fixed, initial["lever"]),
                        perception=prior.command(nets["I", 0].actor, inputs, lever),
                    )
                vals = {}
                for role, act in swaps.items():
                    v = analysis.signals(act, initial, initial, xy)
                    vals.update({role + "_" + k: z for k, z in v.items()})
                    vals.update({role + "_" + k + "_action": act[k] for k in ("plug", "tcp")})
                np.savez(prefix, pose=hand, **geo, **vals)
            u.write(
                dst / "ok.json",
                dict(source=src, n=n, seed=seed, group=g, keys=keys, invalid=0, diagonal=True),
            )
            print("REPLAY", src, i, n, len(keys), round(monotonic() - start, 1), flush=True)
    for key, x in nets.items():
        s = u.load(checkpoint(*key))
        for k, v in x.models.items():
            verify_equal(v.state_dict(), s[k])
        for opt, k in zip(x.opts, ("joint_optimizer", "value_optimizer")):
            verify_equal(opt.state_dict(), s[k])
    print("FROZEN_OK", len(nets), flush=True)


def collect():
    m, _ = study.active_config()
    assert "PHYSICAL_DONE" in (OUT / "queue.log").read_text()
    prev.training(m, study, label)
    parameters(m)
    prev.closed(study, label, study.active_config)
    print("CLOSED_OK", flush=True)


def windows(a):
    p = prev.stages(a)
    p["until"] = ~p["inserted"]
    return p


def phys(row, folder):
    z = analysis.load(folder / "substeps.npz")
    f = z["net_N"]
    assert len(f) == row["substep_n"] and (np.diff(z["tick"]) == 1).all()
    row.update(
        integral=f.sum() * DT,
        p95=np.percentile(f, 95),
        active=(f > 0).sum() * DT,
        horizon=int(len(f) == 1275),
        early_exit=int(len(f) < 1275),
    )
    if row["horizon"]:
        row["full_load"] = row["integral"]
    return f


LIFE = [
    "attempt_success",
    "legal",
    "legal_success",
    "reject",
    "trans_failure",
    "rot_failure",
    "slip_failure",
    "overload_failure",
    "collision_failure",
    "timeout",
    "early_exit",
]
METRICS = list(
    dict.fromkeys(
        LIFE
        + prev.POSE[:19]
        + [
            "first_inserted",
            "depth_mm",
            "axial_mm",
            "lateral_mm",
            "final_mm",
            "angle_deg",
            "net_N",
            "grip_max",
            "rot_max",
            "reward",
            "steps",
            "tcp_um",
            "tcp_deg",
            "integral",
            "full_load",
            "p95",
            "active",
            "actual_ry",
            "max_ry",
            "early_net",
            "early_add",
            "contact_add",
            "contact_dynamic",
            "pre_add",
            "until_tip",
            "until_add",
            "inserted_add",
            "pred_jitter_add",
            *prior.REWARDS,
        ]
    )
)
GEO = ["add", "dynamic", "tip", "angle", "jitter"]
CTRL = ["kl", "inputs", "mu"] + [
    f"{a}_{b}"
    for a, b in product(
        ["tcp", "plug"],
        ["translation", "rotation", "axial", "lateral", "correction_change", "jitter", "turn_change"],
    )
]
COMMON = [
    "prefix_tip",
    "prefix_add",
    "prefix_dynamic",
    "shared_load",
    "shared_add",
    "shared_tip",
    "window_contact_add",
    "window_early_add",
    "window_after_add",
]


def summaries(tag, rows, keys, cols):
    # One value per trajectory. Report offsets separately and aggregate over offsets first.
    def aggregate(items, what):
        return prev.reduce(items, what, cols)

    runs = aggregate(rows, keys + ["rep", "seed"])
    save(tag + "_offset", aggregate(rows, keys + ["rep", "group"]))
    save(tag + "_rep", aggregate(runs, keys + ["rep"]))
    pooled = aggregate(runs, keys + ["seed"])
    save(tag + "_seed", runs + [dict(x, rep="avg") for x in pooled])
    save(tag + "_mean", aggregate(pooled, keys))
    return runs, pooled


def paired(tag, rows, keys, cols, m):
    save(tag, rows)
    runs, pooled = summaries(tag, rows, keys, cols)
    rng = np.random.default_rng(m["bootstrap_seed"])
    weights = {}
    stats = []
    for group, items in prev.by(runs + [dict(x, rep="avg") for x in pooled], keys + ["rep"]).items():
        ordered = sorted(items, key=lambda v: v["seed"])
        for k in cols:
            x = np.array([v[k] for v in ordered if v[k] is not None], float)
            n = len(x)
            if not n:
                continue
            assert n <= 4 and np.isfinite(x).all()
            if n not in weights:
                idx = rng.integers(n, size=(m["bootstrap"], n))
                weights[n] = np.column_stack([(idx == i).mean(1) for i in range(n)])
            lo, hi = np.percentile(weights[n] @ x, [2.5, 97.5])
            stats.append(
                dict(
                    zip(keys + ["rep"], group),
                    metric=k,
                    n=n,
                    mean=x.mean(),
                    median=np.median(x),
                    negative=sum(x < 0),
                    tie=sum(x == 0),
                    positive=sum(x > 0),
                    lo=lo,
                    hi=hi,
                )
            )
    save(tag + "_stats", stats)


def comparisons(conditions, m):
    pairs = []
    for rep in sorted({int(k[1]) for k in m["order"]}):
        for contrast in m["contrasts"]:
            cells = contrast.replace("+", "-").split("-")
            names = [s[0] + str(rep) + s[1] if s != "I" else "I" for s in cells]
            signs = np.array([1, -1, -1, 1][: len(names)])
            if not set(names) <= conditions.keys():
                continue
            for i, (seed, g) in enumerate(m["evaluation"]):
                rr = [conditions[k][i] for k in names]
                rows = [dict(x[0]) for x in rr]
                pair = dict(rep=rep, contrast=contrast, seed=seed, group=g)
                if all(x[1] is not None for x in rr):
                    n = min(len(x[1]["add"]) for x in rr)
                    prefix = min(n, *(int(x[0]["first_inserted"] or n) for x in rr))
                    ticks = min(len(x[2]) for x in rr)
                    pair.update(frames=n, prefix=prefix, ticks=ticks)
                    assert 0 < prefix <= n
                    phase = {
                        stage: np.logical_and.reduce([x[3][stage][:n] for x in rr])
                        for stage in ("contact", "inserted", "early", "pre", "until")
                    }
                    for v, (_, geo, f, _) in zip(rows, rr):
                        v.update(
                            prefix_tip=geo["tip"][:prefix].mean(),
                            prefix_add=geo["add"][:prefix].mean(),
                            prefix_dynamic=geo["dynamic"][:prefix].mean(),
                            shared_load=f[:ticks].sum() * DT,
                            shared_add=geo["add"][:n].mean(),
                            shared_tip=geo["tip"][:n].mean(),
                        )
                        for stage, mask in phase.items():
                            for field in ["add", "dynamic", "tip"]:
                                key = stage + "_" + field
                                if key in METRICS:
                                    v[key] = geo[field][:n][mask].mean() if mask.any() else None
                            if mask.any():
                                k = "after" if stage == "inserted" else stage
                                v[f"window_{k}_add"] = geo["add"][:n][mask].mean()
                    for key in ("prefix_tip", "full_load"):
                        for cell, v in zip(cells, rows):
                            pair[f"{cell}_{key}"] = v.get(key)
                for key in METRICS + COMMON:
                    if all(v.get(key) is not None for v in rows) and (key in LIFE or "frames" in pair):
                        pair[key] = signs @ np.array([float(v[key]) for v in rows])
                pairs.append(pair)
    paired("paired", pairs, ["contrast"], METRICS + COMMON, m)


def fixed_contrasts(m, names, fixed, drift):
    lookup = {}
    cols = ["add", "tip", "dynamic", "angle", "first"]
    for v in fixed:
        if v["batch"] in (0, 4) and v["name"] in names:
            lookup[v["name"], v["seed"], v["group"], v["stage"]] = {k: v[k] for k in cols}
    metrics = ["kl", "tcp_translation", "tcp_rotation", "plug_axial", "plug_correction_change"]
    for v in drift:
        if v["batch"] in (0, 4) and v["name"] in names:
            item = lookup[v["name"], v["seed"], v["group"], v["stage"]]
            for swap in (["actor", "perception", "both"] if v["name"] == "I" else [v["swap"]]):
                for k in metrics:
                    item[swap + "_" + k] = v[k]
    paired_rows = []
    for rep, contrast in product(sorted({int(k[1]) for k in m["order"]}), m["contrasts"]):
        cells = contrast.replace("+", "-").split("-")
        runs = [s[0] + str(rep) + s[1] if s != "I" else "I" for s in cells]
        if not set(runs) <= set(names):
            continue
        for (seed, g), stage in product(m["evaluation"], ("all", "early", "until", "contact", "inserted")):
            data = [lookup.get((k, seed, g, stage)) for k in runs]
            if not all(data):
                continue
            signs = np.array([1, -1, -1, 1][: len(runs)])
            vals = {k: signs @ np.array([v[k] for v in data]) for k in data[0]}
            paired_rows.append(dict(rep=rep, contrast=contrast, seed=seed, group=g, stage=stage, **vals))
    paired("fixed_pairs", paired_rows, ["contrast", "stage"], list(next(iter(lookup.values()))), m)


def outcomes(m, names):
    episodes = read("episodes")
    train = read("training")
    for v in train:
        if v.get("steps"):
            phys(v, path(v["name"], int(v["attempt"]), int(v["seed"]), v["group"], True))
    save("train_contact", train)
    conditions = {k: {} for k in names}
    stages = []
    fixed = []
    drift = []
    cross = []
    for v in episodes:
        name, i = v["name"], int(v["attempt"])
        seed, g = m["evaluation"][i]
        assert seed == v["seed"] and g == v["group"]
        n = int(v["steps"])
        if not n:
            # No policy action. Keep reset diagnostics in episodes.csv, not in control outcomes.
            for field in METRICS:
                if field not in ("steps", "attempt_success", "legal", "legal_success", "reject"):
                    v[field] = None
            conditions[name][i] = (v, None, None, None)
            continue
        dst = location(name, i)
        keys = keys_for(m, names, name)
        ok = mb.read(dst / "ok.json")
        assert ok["keys"] == [list(k) for k in keys] and ok["n"] == n and ok["diagonal"]
        geo = analysis.load(OUT / "closed" / f"{name}_{seed}_{g}.npz")
        a = {k[9:]: d for k, d in geo.items() if k.startswith("physical_")}
        a["action"] = a["tcp"]
        phases = windows(a)
        folder = path(name, i, seed, g)
        f = phys(v, folder)
        sub = analysis.load(folder / "substeps.npz")
        motion = abs(a["motion"][:, 4])
        v.update(actual_ry=motion[:-1].mean(), max_ry=motion.max())
        values = dict(**{k: geo[k] for k in GEO}, actual_ry=motion[:-1])
        for stage, mask in phases.items():
            if mask.any():
                s = mask[sub["action"].astype(int) - 1]
                data = prev.summarize(values, mask)
                stages.append(
                    dict(
                        **label(name),
                        seed=seed,
                        group=g,
                        stage=stage,
                        integral=f[s].sum() * DT,
                        peak=f[s].max(),
                        **data,
                    )
                )
                if stage in ("until", "inserted"):
                    v[stage + "_add"] = data["add"]
                    v[stage + "_tip"] = data["tip"]
        conditions[name][i] = (v, geo, f, phases)
        for model, b in keys:
            obs = analysis.load(dst / f"{model}_{b}.npz")
            if name == model:
                for k in GEO:
                    np.testing.assert_array_equal(geo[k], obs[k])
            if name != "I":
                continue
            for stage, mask in phases.items():
                if not mask.any():
                    continue
                meta = dict(**label(model), batch=b, seed=seed, group=g, stage=stage)
                fixed.append(
                    dict(**meta, first=obs["add"][0], **prev.summarize({k: obs[k] for k in GEO}, mask))
                )
                for swap in (["both"] if model == "I" else ["actor", "perception", "both"]):
                    series = {k: obs[swap + "_" + k] for k in CTRL}
                    drift.append(dict(**meta, swap=swap, **prev.summarize(series, mask)))
    for name in names:
        other = "J" + name[1:]
        if not name.startswith("S") or other not in names:
            continue
        for i, (seed, g) in enumerate(m["evaluation"]):
            a, b = [conditions[k][i] for k in (name, other)]
            if a[1] is None or b[1] is None:
                continue
            aa, ab, ba, bb = [
                analysis.load(location(k, i) / f"{model}_4.npz")
                for k, model in product((name, other), repeat=2)
            ]
            n = min(len(aa["add"]), len(bb["add"]))
            common = min(n, *(int(r0[0]["first_inserted"] or n) for r0 in (a, b)))
            for stage in ["all", "prefix"]:
                ma, mbb = a[3]["all"], b[3]["all"]
                if stage == "prefix":
                    ma, mbb = np.arange(len(ma)) < common, np.arange(len(mbb)) < common
                if not ma.any() or not mbb.any():
                    continue
                for key in GEO[:4]:
                    vals = [
                        z[key][: len(ix)][ix].mean() for z, ix in [(aa, ma), (ab, ma), (ba, mbb), (bb, mbb)]
                    ]
                    cross.append(
                        dict(
                            lr=name[2],
                            rep=int(name[1]),
                            seed=seed,
                            group=g,
                            outcome=key,
                            stage=stage,
                            SS=vals[0],
                            SJ=vals[1],
                            JS=vals[2],
                            JJ=vals[3],
                            **analysis.terms(*vals),
                        )
                    )
    # Common prefix across all five for the overview. Pairwise estimates keep their own prefix.
    for i in range(len(m["evaluation"])):
        rr = [conditions[k][i] for k in names]
        if any(x[1] is None for x in rr):
            continue
        n = min(int(x[0]["first_inserted"] or x[0]["steps"]) for x in rr)
        for item, geo, _, _ in rr:
            item.update(
                all_prefix=n,
                all_tip=geo["tip"][:n].mean(),
                all_add=geo["add"][:n].mean(),
                all_dynamic=geo["dynamic"][:n].mean(),
            )
    save("outcomes", episodes)
    save("stages", stages)
    save("drift", drift)
    save("fixed", fixed)
    summaries("outcomes", episodes, ["cell"], METRICS + ["all_prefix", "all_tip", "all_add", "all_dynamic"])
    summaries("stages", stages, ["cell", "stage"], [*GEO, "actual_ry", "integral", "peak", "frames"])
    summaries("fixed", fixed, ["cell", "batch", "stage"], [*GEO, "first"])
    summaries("drift", drift, ["cell", "batch", "stage", "swap"], CTRL)
    comparisons(conditions, m)
    fixed_contrasts(m, names, fixed, drift)
    paired(
        "effects",
        cross,
        ["lr", "outcome", "stage"],
        ["SS", "SJ", "JS", "JJ", *analysis.terms(0.0, 0.0, 0.0, 0.0)],
        m,
    )


def verify():
    m, _ = study.active_config()
    names = completed(m)
    assert names == ["I"] + [
        k
        for k in m["order"]
        if (OUT / k / "done.json").exists() and mb.read(OUT / k / "done.json")["batches"] == 4
    ]
    train = read("training")
    assert len(train) <= 72 and sum(v["steps"] for v in train) <= m["max_train_actions"]
    batches = read("batches")
    params = read("parameters")
    for k in m["order"]:
        done = mb.read(OUT / k / "done.json")
        assert done["actions"] <= 1920 and done["attempts"] <= 18
        assert sum(v["name"] == k for v in batches) == done["batches"] == sum(v["name"] == k for v in params)
        assert sum(v["steps"] for v in train if v["name"] == k) == done["actions"]
    assert max(max(v[k] for k in ("full", "first", "live")) for v in batches) < 0.001
    assert len(read("boundaries")) == sum(v["batch"] > 1 for v in batches)
    episodes = read("outcomes")
    assert len(episodes) == m["eval_attempts"] * len(names) == m["eval_max"] == 60
    assert not any((OUT / k).exists() for k in m["deferred"])
    assert all(v["angle_deg"] is None and v["net_N"] is None for v in episodes if not v["steps"])
    total = 0
    for v in episodes:
        name, i = v["name"], int(v["attempt"])
        seed, g = m["evaluation"][i]
        assert seed == v["seed"] and g == v["group"]
        if not v["steps"]:
            continue
        n = int(v["steps"])
        folder = path(name, i, seed, g)
        f = analysis.load(folder / "substeps.npz")["net_N"]
        total += len(f)
        np.testing.assert_allclose(f.sum() / 240, v["integral"], rtol=1e-12)
        assert len(f) <= 5 * n
        assert v["success"] == (v["reason"] == "success") and (not v["success"] or n == 255)
        if name == "I":
            assert len(mb.read(location(name, i) / "ok.json")["keys"]) == len(batches) + 1
    for pair in read("paired"):
        if pair["prefix"] is None:
            continue
        for key in ("prefix_tip", "full_load"):
            if pair[key] is None:
                continue
            a = pair["contrast"].replace("+", "-").split("-")
            val = [pair[f"{c}_{key}"] for c in a]
            np.testing.assert_allclose(
                pair[key], val[0] - val[1] + (val[3] - val[2] if len(val) == 4 else 0), atol=1e-10
            )
    for v in read("effects"):
        np.testing.assert_allclose(
            v["JJ"] - v["SS"], v["perception"] + v["trajectory"] + v["interaction"], atol=1e-10
        )
    print(
        "VERIFIED",
        len(batches),
        sum(v["steps"] for v in train),
        len(episodes),
        sum(v["steps"] for v in episodes),
        total,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "replay", "report", "verify"))
    stage = parser.parse_args().stage
    if stage in ("collect", "replay"):
        r.old.kit(collect if stage == "collect" else replay)
    else:
        if stage == "report":
            m, _ = study.active_config()
            outcomes(m, completed(m))
        verify()
