"""Analysis only. Aggregate episodes within seed before comparing across seeds."""

import argparse
import csv
from itertools import combinations
import numpy as np
import torch

import joint_memory_attribution as exp
from joint_memory_attribution import OUT, ARMS, CONTRASTS, MODES, table, mb, u, r

GROUPS = tuple(r.GROUPS)
METRICS = (
    "add",
    "dynamic_add",
    "tip",
    "net_N",
    "lip_N",
    "grip_slip_mm",
    "slip_deg",
    "final_mm",
    "angle_deg",
    "success",
    "legal",
    "reward",
    "first_inserted",
    "depth_mm",
    "pred_jitter_add",
    "tcp_um",
    "tcp_deg",
)
POSITIVE = {"success", "legal", "reward", "depth_mm"}


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def avg(rows, key):
    v = [float(row[key]) for row in rows if row.get(key) not in ("", None)]
    return float(np.mean(v)) if v else None


def effects():
    """Baseline-cell decomposition, plus full equal-weight 3 by 3 marginals."""
    rows = read("replay")
    cmds = read("commands")
    assert len(read("checks")) == 9 and len(read("historical")) == 9
    assert len([v for v in rows if v["stage"] == "all"]) == 27
    assert len([v for v in cmds if v["stage"] == "all"]) == 81
    terms = []
    for g in (*GROUPS, "avg"):
        for stage in dict.fromkeys(v["stage"] for v in rows):
            sub = [v for v in rows if (v["group"] == g or g == "avg") and v["stage"] == stage]
            for k in ("first", "add", "dynamic", "tip", "angle", "jitter", "error_jitter", "static"):
                cells = {
                    (s, p): avg([v for v in sub if (v["source"], v["P"]) == (s, p)], k)
                    for s in MODES
                    for p in MODES
                }
                if None in cells.values():
                    continue
                grand = np.mean(list(cells.values()))
                for (s, p), value in cells.items():
                    origin = cells["0", "0"]
                    traj = cells[s, "0"] - origin
                    model = cells["0", p] - origin
                    sm = np.mean([cells[s, i] for i in MODES]) - grand
                    pm = np.mean([cells[i, p] for i in MODES]) - grand
                    terms.append(
                        dict(
                            group=g,
                            stage=stage,
                            metric=k,
                            source=s,
                            P=p,
                            value=value,
                            diagonal_delta=value - origin,
                            model=model,
                            trajectory=traj,
                            cross=value - origin - traj - model,
                            grand=grand,
                            source_centered=sm,
                            model_centered=pm,
                            interaction=value - grand - sm - pm,
                        )
                    )
    table("effects", terms)
    fields = list(cmds[0])[6:]
    out = []
    for s in (*MODES, "avg"):
        for p in MODES:
            for a in MODES:
                v = [
                    z
                    for z in cmds
                    if z["P"] == p
                    and z["A"] == a
                    and z["stage"] == "all"
                    and (s == "avg" or z["source"] == s)
                ]
                out.append(dict(source=s, P=p, A=a, **{k: avg(v, k) for k in fields}))
    table("command_means", out)
    # Signed physical command changes and their interaction before taking magnitudes.
    contrasts = []
    for s in MODES:
        for g in GROUPS:
            path = OUT / "history" / (s + "_" + g)
            pred = {}
            for p in MODES:
                for a in MODES:
                    with np.load(path / f"P{p}A{a}.npz") as z:
                        pred[p, a] = {k: z[k].astype(float) for k in ("plug", "tcp", "mu", "inputs")}
            for p in ("S", "J"):
                for a in ("S", "J"):
                    for k in ("plug", "tcp", "mu", "inputs"):
                        v = pred[p, a][k]
                        for label, delta in (
                            ("pose", pred[p, "0"][k] - pred["0", "0"][k]),
                            ("actor", pred["0", a][k] - pred["0", "0"][k]),
                            ("joint", v - pred["0", "0"][k]),
                            ("cross", v - pred[p, "0"][k] - pred["0", a][k] + pred["0", "0"][k]),
                        ):
                            z = dict(
                                source=s, group=g, P=p, A=a, field=k, term=label, l2=exp.NORM(delta).mean()
                            )
                            if k in ("plug", "tcp"):
                                z.update(
                                    um=exp.NORM(delta[:, :3]).mean() * 800,
                                    deg=exp.NORM(delta[:, 3:]).mean() * 0.5,
                                    z_um=delta[:, 2].mean() * 800,
                                    xy_um=exp.NORM(delta[:, :2]).mean() * 800,
                                )
                            contrasts.append(z)
    table("command_effects", contrasts)


def offline():
    exp.locked()
    assert "COMPLETE" in (OUT / "replay.log").read_text().splitlines()
    effects()
    for v in read("effects"):
        if v["metric"] == "add" and v["stage"] == "all" and v["group"] in ("avg", "minus"):
            print(v["group"], v["source"], v["P"], v["value"], v["model"], v["trajectory"], v["cross"])
    u.write(OUT / "offline_ok.json", dict(trajectories=9, poses=27, commands=81, frames=2295))
    print("OFFLINE_OK", flush=True)


def episode_rows(run, arm, actor, images):
    records = run["records"]
    assert len(records) == 12 and run["batches"] == 0
    for rec in records:
        s, g = rec["seed"], rec["group"]
        path = OUT / arm / f"{rec['attempt']}_{g}_{s}"
        a = mb.arrays(path, s)
        assert rec["model"] == arm
        # monitor's 'arm' is the inherited history estimator ID D, separate from swap ID.
        metrics = r.monitor(rec, a, actor)
        rec.pop("grasp")
        rec.update(arm=arm, P=ARMS[arm][0], A=ARMS[arm][1])
        if metrics:
            mb.extra_metrics(rec, a)
            v = exp.physical_data(a)
            rec.update(exp.contact_row(v, {}))
            np.savez(images / f"{arm}_{s}_{g}.npz", **metrics, **v)
        yield rec


def prefixes(rows):
    pairs = []
    lookup = {(v["seed"], v["group"], v["arm"]): v for v in rows}
    for idx, (s, g) in enumerate(mb.read(OUT / "manifest.json")["evaluation"]):
        data = {}
        for arm in ARMS:
            v = lookup[s, g, arm]
            assert idx == v["attempt"]
            if v["steps"]:
                data[arm] = mb.arrays(OUT / arm / f"{idx}_{g}_{s}", s)
        for left, right in combinations(ARMS, 2):
            v = dict(seed=s, group=g, left=left, right=right, available=left in data and right in data)
            if v["available"]:
                a, b = data[left], data[right]
                diff = mb.compare(a, b)
                v.update(
                    diff,
                    n=min(len(a["action"]), len(b["action"])),
                    handoff_add=r.base.metrics(
                        a["label_pose"][:1].astype(float), b["label_pose"][:1].astype(float)
                    )["add"][0],
                    start_tcp_max=abs(a["tcp_in_fixture"][0] - b["tcp_in_fixture"][0]).max(),
                )
                for key in (
                    "arm_q",
                    "opening_m",
                    "joint_position_m",
                    "reference_m",
                    "previous_action",
                    "valid",
                ):
                    v["same_" + key] = np.array_equal(a[key][0], b[key][0])
            pairs.append(v)
    table("prefixes", pairs)


def aggregate(rows):
    seeds = mb.read(OUT / "manifest.json")["seeds"]
    arms = []
    for group in (*GROUPS, "all"):
        for arm in ARMS:
            selected = [v for v in rows if v["arm"] == arm and (group == "all" or group == v["group"])]
            for seed in [*seeds, "mean"]:
                sample = [v for v in selected if v["seed"] == seed or seed == "mean"]
                legal = [v for v in sample if v["legal"]]
                record = dict(
                    arm=arm,
                    group=group,
                    seed=seed,
                    attempts=len(sample),
                    valid=len(legal),
                    successes=sum(v["success"] for v in sample),
                    legal_rate=avg(legal, "success"),
                )
                for k in (
                    *METRICS,
                    "first_add",
                    "angle",
                    "pre_add",
                    "post_add",
                    "static_um",
                    "lead_z",
                    *exp.REWARDS,
                ):
                    record[k] = avg(
                        [dict(x=avg([v for v in sample if v["seed"] == s], k)) for s in seeds], "x"
                    )
                arms.append(record)
    table("arms", arms)
    ix = {(v["seed"], v["group"], v["arm"]): v for v in rows}
    results = []
    byseed = []
    details = []
    for name, keys in CONTRASTS.items():
        weights = [1, -1] if len(keys) == 2 else [1, -1, -1, 1]
        for k in METRICS:
            for group in (*GROUPS, "all"):
                deltas = []
                for s in seeds:
                    offsets = []
                    for g in GROUPS if group == "all" else [group]:
                        v = [ix[s, g, i].get(k) for i in keys]
                        if None in v:
                            continue
                        d = sum(float(x) * w for x, w in zip(v, weights))
                        offsets.append(d)
                        if group == "all":
                            details.append(dict(contrast=name, metric=k, seed=s, group=g, delta=d))
                    if offsets:
                        value = float(np.mean(offsets))
                        byseed.append(
                            dict(contrast=name, metric=k, group=group, seed=s, n=len(offsets), delta=value)
                        )
                        deltas.append(value)
                if deltas:
                    improvement = np.array(deltas) * (1 if k in POSITIVE else -1)
                    results.append(
                        dict(
                            contrast=name,
                            metric=k,
                            group=group,
                            seeds=len(deltas),
                            mean=np.mean(deltas),
                            median=np.median(deltas),
                            better=int((improvement > 0).sum()),
                            same=int((improvement == 0).sum()),
                            worse=int((improvement < 0).sum()),
                            worst=deltas[improvement.argmin()],
                        )
                    )
    table("pairs", details)
    table("seeds", byseed)
    table("contrasts", results)
    table(
        "worst",
        [
            dict(metric=k, **{field: row[field] for field in ("arm", "group", "seed")}, value=row[k])
            for k in METRICS
            for arm in ARMS
            if (items := [v for v in rows if v["arm"] == arm and v.get(k) is not None])
            for row in [(min if k in POSITIVE else max)(items, key=lambda x: x[k])]
        ],
    )


@torch.no_grad()
def closed():
    from pose_while_inserting import joint_ppo as j

    m, w = exp.locked()
    images = OUT / "closed"
    images.mkdir(exist_ok=True)
    nets = exp.frozen(j, w)
    rows = []
    for arm, (_, actor) in ARMS.items():
        assert "FROZEN_OK" in (OUT / (arm + ".log")).read_text()
        run = mb.read(OUT / arm / "run.json")
        rows.extend(episode_rows(run, arm, nets[actor].actor, images))
    assert [[v["arm"], v["seed"], v["group"]] for v in rows] == m["order"]
    exp.verify(nets)
    table("episodes", rows)
    prefixes(rows)
    aggregate(rows)
    print("CLOSED_OK", len(rows), sum(v["steps"] for v in rows), flush=True)


def figures():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#303745",
            "figure.dpi": 120,
        }
    )
    colors = ["#405469", "#ce5926", "#007d79", "#647aba", "#916490"]
    tags = list(MODES)

    def save(fig, name):
        fig.savefig(OUT / (name + ".png"), dpi=190, bbox_inches="tight")
        plt.close(fig)

    def heat(ax, m, title, labels, cols, fmt):
        im = ax.imshow(m, cmap="Blues", aspect="equal", vmin=0 if m.min() >= 0 else m.min())
        ax.set(xticks=range(3), xticklabels=cols, yticks=range(3), yticklabels=labels)
        ax.set_title(title, pad=10)
        for i, j in np.ndindex(m.shape):
            ax.text(
                j,
                i,
                format(m[i, j], fmt),
                ha="center",
                va="center",
                color="white" if im.norm(m[i, j]) > 0.63 else "#10223b",
            )

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), layout="constrained")
    lookup = {
        (v["group"], v["source"], v["P"]): float(v["value"])
        for v in read("effects")
        if v["stage"] == "all" and v["metric"] == "add"
    }
    for ax, g, title in zip(axes, ("avg", "minus"), ("All offsets", "−1 mm")):
        heat(
            ax,
            np.array([[lookup[g, s, p] for p in tags] for s in tags]),
            title,
            ["Initial", "Stop", "Joint"],
            ["P0", "PS", "PJ"],
            ".3f",
        )
    fig.suptitle("Fixed observations   /   CAD ADD (µm) by trajectory source and perception", fontsize=13)
    save(fig, "01_add")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    rows = {(v["P"], v["A"]): v for v in read("command_means") if v["source"] == "avg"}
    for ax, k, title, f in zip(
        axes,
        ("plug_translation", "tcp_translation", "tcp_rotation"),
        ("Plug translation (µm)", "TCP translation (µm)", "TCP rotation (°)"),
        (".4f", ".4f", ".2g"),
    ):
        heat(
            ax,
            np.array([[float(rows[p, a][k]) for a in tags] for p in tags]),
            title,
            ["P0", "PS", "PJ"],
            ["A0", "AS", "AJ"],
            f,
        )
    fig.suptitle("Fixed observations   /   Mean command deviation from P0 + A0", fontsize=14)
    save(fig, "02_control")
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), layout="constrained")
    for idx, (s, name) in enumerate(zip(tags, ("Initial", "Stop", "Joint"))):
        folder = OUT / "history" / (s + "_minus")
        with np.load(folder / "physical.npz") as v, np.load(folder / ("P" + s + ".npz")) as p:
            t = v["frame"]
            for ax, data in zip(
                axes.flat,
                (v["net_N"], -v["plug"][:, 2], v["slip"][1:], v["rotation"][1:], p["add"], p["dynamic"]),
            ):
                ax.plot(t, data, lw=1.2, color=colors[idx], label=name)
                ax.axvline(v["net_N"].argmax() + 1, color=colors[idx], lw=0.6, alpha=0.6, ls=":")
                ax.axvline(np.argmax(v["inserted"]) + 1, color=colors[idx], lw=0.6, alpha=0.5, ls="--")
    for i, (ax, label) in enumerate(
        zip(
            axes.flat,
            (
                "Action peak net force (N)",
                "Plug advance (µm)",
                "Grip displacement (mm)",
                "In-hand rotation (°)",
                "Pre-action CAD ADD (µm)",
                "Dynamic ADD (µm)",
            ),
        )
    ):
        ax.set_title(label, loc="left")
        ax.set_xlim((25, 60) if i < 2 else (1, 255))
        ax.grid(alpha=0.2)
        if i >= 4:
            ax.set_xlabel("Action number")
    axes[0, 0].legend(frameon=False, loc="upper right")
    fig.suptitle(
        "1978002   /   −1 mm   ·   Dotted marks peak force, dashed marks first inserted", fontsize=14
    )
    save(fig, "03_minus")
    metrics = [
        ("add", "ADD (µm)"),
        ("tip", "Insertion tip (µm)"),
        ("net_N", "Peak force (N)"),
        ("grip_slip_mm", "Grip shift (mm)"),
        ("final_mm", "Final error (mm)"),
        ("success", "Success fraction"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    rows = read("arms")
    for ax, (k, name) in zip(axes.flat, metrics):
        for i, arm in enumerate(ARMS):
            vals = [
                float(v[k])
                for v in rows
                if v["arm"] == arm and v["group"] == "all" and v["seed"] != "mean" and v[k]
            ]
            if vals:
                ax.scatter(i + np.linspace(-0.12, 0.12, len(vals)), vals, color=colors[i], s=23, alpha=0.75)
                ax.hlines(np.mean(vals), i - 0.26, i + 0.26, color="#263748", lw=2)
        ax.set(xticks=range(5), xticklabels=list(ARMS))
        ax.set_title(name, loc="left")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Frozen closed loop   /   Seed means and equal-seed average     ·     A 00    B SS    C JJ    D J0    E 0J",
        fontsize=13,
    )
    save(fig, "04_closed")
    rows = read("seeds")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for ax, (k, name) in zip(axes.flat, metrics):
        ax.axvline(0, c="#758296", ls=":", lw=1)
        for i, term in enumerate(CONTRASTS):
            vals = [
                float(v["delta"])
                for v in rows
                if v["group"] == "all" and v["metric"] == k and v["contrast"] == term
            ]
            if vals:
                ax.scatter(
                    vals, i + np.linspace(-0.13, 0.13, len(vals)), s=18, color=colors[i % 5], alpha=0.7
                )
                ax.scatter(np.mean(vals), i, s=27, color="#142951", marker="D")
        ax.set(yticks=range(6), yticklabels=list(CONTRASTS))
        ax.invert_yaxis()
        ax.set_title(name, loc="left")
        ax.grid(axis="x", alpha=0.15)
    fig.suptitle(
        "Paired closed-loop differences   /   Matched offsets within seed    ·    Diamond = mean", fontsize=13
    )
    save(fig, "05_contrasts")
    print("FIGURES_OK", flush=True)


def verify_archive():
    """Read-only audit. Common duration is a sensitivity check, never a state match."""
    m = mb.read(OUT / "manifest.json")
    rows = read("episodes")
    assert len(rows) == len(m["order"]) == len(set(map(tuple, m["order"]))) == 60
    assert len(read("prefixes")) == 120
    assert len(read("checks")) == 9 and sum(int(x["n"]) for x in read("checks")) == 2295
    for name, n in (("replay", 27), ("commands", 81)):
        states = [v for v in read(name) if v["stage"] == "all"]
        assert len(states) == n and all(int(x["n"]) == 255 for x in states)
    records = {}
    for row, (arm, seed, g) in zip(rows, m["order"]):
        assert [row["arm"], int(row["seed"]), row["group"]] == [arm, seed, g]
        assert row["P"] + row["A"] == ARMS[arm]
        path = OUT / arm / f"{row['attempt']}_{g}_{seed}"
        assert (path / "attempt.json").exists()
        n = int(row["steps"])
        with np.load(path / f"rollout_{seed}.npz") as a:
            assert len(a["action"]) == n and n <= 255
            assert (a["frame_control_pose_source"][:n] == "predicted").all() and not a["decoder_calls"].any()
            if n:
                assert (row["success"] == "True") == bool(
                    n == 255 and a["natural_last"][-1] and a["inserted"][-1] and a["success_event"][-1]
                )
                np.testing.assert_allclose(a["reward"], sum(a[k] for k in exp.REWARDS), atol=1e-9, rtol=0)
                np.testing.assert_array_equal(a["previous_action"][1:], a["executed_tcp_action"])
                np.testing.assert_array_equal(np.diff(a["physics_step"]), a["substeps"])
        if n:
            with np.load(OUT / "closed" / f"{arm}_{seed}_{g}.npz") as a:
                np.testing.assert_allclose(
                    [a["add"].mean(), a["tip"].mean(), a["net_N"].max(), a["slip"].max()],
                    [float(row[k]) for k in ("add", "tip", "net_N", "grip_slip_mm")],
                    rtol=1e-10,
                )
                records[arm, seed, g] = np.stack([a[k] for k in ("add", "tip", "dynamic_add")])
    for v in read("effects"):
        if v["stage"] == "all" and v["metric"] == "add":
            np.testing.assert_allclose(
                float(v["value"]),
                sum(float(v[k]) for k in ("grand", "model_centered", "source_centered", "interaction")),
                rtol=1e-12,
            )
    equal = []
    for seed, g in m["evaluation"]:
        if all((arm, seed, g) in records for arm in ARMS):
            n = min(records[arm, seed, g].shape[1] for arm in ARMS)
            for arm in ARMS:
                add, tip, dyn = records[arm, seed, g][:, :n].mean(1)
                equal.append(dict(arm=arm, seed=seed, n=n, add=add, tip=tip, dynamic=dyn))
    for arm in ARMS:
        selected = [v for v in equal if v["arm"] == arm]
        print(
            arm,
            "common actions, ADD, tip, dynamic",
            sum(v["n"] for v in selected),
            *[
                avg([dict(x=avg([v for v in selected if v["seed"] == s], key)) for s in m["seeds"]], "x")
                for key in ("add", "tip", "dynamic")
            ],
        )
    print("VERIFIED", len(rows), sum(int(v["steps"]) for v in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["offline", "closed", "figures", "verify"])
    args = parser.parse_args()
    if args.stage == "offline":
        offline()
    elif args.stage == "closed":
        r.old.kit(closed)
    elif args.stage == "verify":
        verify_archive()
    else:
        figures()
