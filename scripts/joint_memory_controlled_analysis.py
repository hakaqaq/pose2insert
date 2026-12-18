"""CPU analysis of frozen replay. No renderer, no online control."""

import argparse
from collections import defaultdict

import numpy as np

from joint_memory_controlled_attribution import (
    H,
    OUT,
    RUNS,
    PAIRS,
    N,
    cases,
    folder,
    mb,
    networks,
    path,
    prev,
    prior,
    r,
    u,
)

norm = prior.NORM
EVENT = ("pre", "contact", "inserted")
WINDOW = ("start", "early", "mid", "late")
PHASES = ("all", "first", *EVENT, "last", *WINDOW, "until")
SCALE = np.repeat([800.0, 0.5], 3)


def save(name, rows):
    u.table(name, rows, OUT)


def read(name):
    return prev.read(name, OUT)


def load(p):
    with np.load(p) as z:
        return dict(z)


def masks(a):
    t = np.arange(1, N + 1)
    p = prev.stages(a)
    p.update(
        first=t == 1,
        last=t == N,
        start=t < 30,
        mid=(t >= 71) & (t <= 150),
        late=t > 150,
        until=~p["inserted"],
    )
    for partition in (EVENT, WINDOW):
        assert (sum(p[k].astype(int) for k in partition) == 1).all()
    return p


def means(x, idx):
    return {k: float(np.mean(v[idx])) for k, v in x.items()}


def avg(rows, keys, metrics):
    return [
        dict(zip(keys, idx), **{k: float(np.mean([v[k] for v in group])) for k in metrics})
        for idx, group in prev.by(rows, keys).items()
    ]


def paired_stats(name, rows, keys, metrics):
    """Input has exactly one pair per offset, seed and repetition. Resample evaluation seeds."""
    m = mb.read(OUT / "manifest.json")
    seeds = avg(rows, [*keys, "rep", "seed"], metrics)
    combined = avg([v for v in seeds if v["rep"] in (2, 3)], [*keys, "seed"], metrics)
    seeds.extend(dict(v, rep=0) for v in combined)
    save(name + "_seed", seeds)
    rng = np.random.default_rng(m["seed"])
    index = rng.integers(6, size=(m["bootstrap"], 6))
    weights = np.array([(index == s).mean(1) for s in range(6)]).T
    summary = []
    for group, rr in prev.by(seeds, [*keys, "rep"]).items():
        assert len(rr) == 6 and len(set(v["seed"] for v in rr)) == 6
        vals = np.array([[v[k] for k in metrics] for v in sorted(rr, key=lambda t: t["seed"])])
        assert np.isfinite(vals).all()
        ci = np.percentile(weights @ vals, [2.5, 97.5], axis=0)
        for j, k in enumerate(metrics):
            y = vals[:, j]
            summary.append(
                dict(
                    zip([*keys, "rep"], group),
                    metric=k,
                    mean=y.mean(),
                    median=np.median(y),
                    low=ci[0, j],
                    high=ci[1, j],
                    negative=sum(y < -1e-10),
                    zero=sum(abs(y) <= 1e-10),
                    positive=sum(y > 1e-10),
                )
            )
    save(name + "_stats", summary)


def model(rep, group):
    return group if group == "I" else group + str(rep)


def design():
    for rep in (2, 3, 1):
        for pair in PAIRS if rep != 1 else ["JI"]:
            yield rep, pair, *[model(rep, g) for g in pair]


def meta(src, i, seed, g):
    return dict(src=src, i=i, seed=seed, offset=g)


def physical():
    """Recalculate trajectories and rewards directly from samples, independently of cross-perception."""
    m = mb.read(OUT / "manifest.json")
    from scipy.stats import spearmanr

    rows, bins, signals = [], [], []
    root = OUT / "physical"
    root.mkdir(exist_ok=True)
    for src, i, seed, g in cases(m):
        p = path(src, i, seed, g)
        with np.load(p / f"rollout_{seed}.npz") as f:
            a = {
                k: f[k]
                for k in [
                    "action",
                    "label_pose",
                    "label_T_F_TCP",
                    "net_N",
                    "lip_N",
                    "reward",
                    "inserted",
                    "policy_action",
                    "executed_tcp_action",
                    "pose_progress_blocked",
                    *prior.REWARDS,
                ]
            }
        z = load(p / "substeps.npz")
        geo = load(H / "closed" / f"{src}_{seed}_{g}.npz")
        np.testing.assert_allclose(sum(a[k] for k in prior.REWARDS), a["reward"], rtol=0, atol=1e-9)
        force = z["net_N"].reshape(N, 5)
        np.testing.assert_allclose(force.max(1), a["net_N"], rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(
            norm(np.stack([z[k] for k in ["dx_m", "dy_m", "dz_m"]], 1)), z["grip_m"], rtol=1e-6, atol=1e-10
        )
        gt = a["label_pose"].astype(float)
        motion = prev.motion(gt)
        np.testing.assert_allclose(geo["physical_motion"], motion)
        grip = norm(motion[:-1, :3])
        turn = norm(motion[:-1, 3:])
        arm = 39500 * np.deg2rad(turn)
        magnitude = np.hypot(grip, arm)
        actual = prev.motion(geo["pose"])
        F = a["label_T_F_TCP"].astype(float)
        xyz = (F[:, :3, 3] + (F[:, :3, :3] @ gt[:, :3, None])[..., 0]) * 1e6
        travel = -np.diff(xyz[:, 2])
        np.testing.assert_allclose(travel, -np.diff(geo["physical_fixture_z"]) * 1000, atol=1e-8)
        plug = a["policy_action"] * SCALE
        tcp = a["executed_tcp_action"] * SCALE
        np.testing.assert_allclose(plug, geo["physical_plug"])
        np.testing.assert_allclose(tcp, geo["physical_tcp"])
        lateral = xyz[:-1, :2]
        correcting = -(lateral * plug[:, :2]).sum(1) / norm(lateral)
        rate = force.sum(1) * m["dt"]
        vals = dict(
            add=geo["add"],
            dynamic=geo["dynamic"],
            tip=geo["tip"],
            angle=geo["angle"],
            grip=grip,
            rotation=turn,
            arm=arm,
            motion=magnitude,
            grip_error=norm(actual[:, :3] - motion[:-1, :3]),
            turn_error=norm(actual[:, 3:] - motion[:-1, 3:]),
            rx=abs(motion[:-1, 3]),
            ry=abs(motion[:-1, 4]),
            rz=abs(motion[:-1, 5]),
            axial=z["axial_m"][4::5] * 1e3,
            lateral=z["lateral_m"][4::5] * 1e3,
            tilt=np.rad2deg(z["angle_rad"][4::5]),
            advance=travel,
            cmd=-plug[:, 2],
            gap=-plug[:, 2] - travel,
            gap_abs=abs(-plug[:, 2] - travel),
            tcp=-tcp[:, 2],
            xy=norm(plug[:, :2]),
            correcting=correcting,
            rotate=norm(plug[:, 3:]),
            active=(force > 0).sum(1) * m["dt"],
            load=rate,
            peak=force.max(1),
            slip_peak=z["grip_m"].reshape(N, 5).max(1) * 1000,
            turn_peak=np.rad2deg(z["rotation_rad"].reshape(N, 5).max(1)),
        )
        phases = masks(a)
        info = meta(src, i, seed, g)
        np.savez(
            root / f"{src}_{i:02}.npz",
            **vals,
            **phases,
            movement6=motion,
            estimate6=actual,
            xyz=xyz,
            force=force,
            **{k: a[k] for k in prior.REWARDS},
        )
        for stage, idx in phases.items():
            assert idx.any(), (src, i, stage)
            v = means(vals, idx)
            loads = force[idx].ravel()
            v.update(
                frames=idx.sum(),
                duration=idx.sum() / 48,
                active=vals["active"][idx].sum(),
                load=rate[idx].sum(),
                peak=loads.max(),
                p50=np.median(loads),
                p95=np.percentile(loads, 95),
                p99=np.percentile(loads, 99),
                slip_peak=vals["slip_peak"][idx].max(),
                turn_peak=vals["turn_peak"][idx].max(),
                weight=v["add"] * idx.mean(),
                end_axial=vals["axial"][idx][-1],
                end_xy=vals["lateral"][idx][-1],
                end_angle=vals["tilt"][idx][-1],
                blocked=int(a["pose_progress_blocked"][idx].sum()),
                contact_at=int(np.argmax(a["net_N"] > 0)) + 1,
                inserted_at=int(np.argmax(a["inserted"])) + 1,
                **{k: a[k][idx].sum() for k in (*prior.REWARDS, "reward")},
            )
            if stage == "all":
                v["unit"] = v["dynamic"] / v["motion"]
                v["rot_share"] = np.mean(arm > grip)
            rows.append(dict(**info, stage=stage, **v))
        for lo, hi in ((0, 50), (50, 250), (250, 750), (750, np.inf)):
            idx = (magnitude >= lo) & (magnitude < hi)
            bins.append(
                dict(
                    **info,
                    band=lo,
                    n=idx.sum(),
                    weight=np.sum(vals["dynamic"][idx]) / N,
                    frac=idx.mean(),
                    **(means(vals, idx) if idx.any() else {}),
                )
            )
    save("physical", rows)
    save("bands", bins)
    core = [v for v in rows if v["stage"] == "all"]
    cols = [k for k in core[0] if k not in ("src", "seed", "i", "offset", "stage")]
    for stage in PHASES:
        part = [v for v in rows if v["stage"] == stage]
        pairs = []
        z = {(v["src"], v["i"]): v for v in part}
        keys = [k for k in cols if k in part[0]]
        for rep, pair, left, right in design():
            for i, (seed, g) in enumerate(m["conditions"]):
                pairs.append(
                    dict(
                        rep=rep,
                        pair=pair,
                        seed=seed,
                        offset=g,
                        stage=stage,
                        **{k: z[left, i][k] - z[right, i][k] for k in keys},
                    )
                )
        signals.extend(pairs)
    save("physical_pairs", signals)
    paired_stats(
        "physical",
        signals,
        ["pair", "stage"],
        [
            "add",
            "weight",
            "dynamic",
            "tip",
            "peak",
            "load",
            "active",
            "slip_peak",
            "turn_peak",
            "end_xy",
            "end_angle",
            "reward",
            "cmd",
            "advance",
        ],
    )
    links = []
    for src in RUNS:
        agg = avg([v for v in core if v["src"] == src], ["seed"], cols)
        for x in ("peak", "load", "slip_peak", "turn_peak", "grip", "rotation", "motion"):
            for y in ("add", "dynamic", "reward"):
                links.append(
                    dict(src=src, x=x, y=y, rho=spearmanr([v[x] for v in agg], [v[y] for v in agg]).statistic)
                )
    save("association", links)
    print("PHYSICAL", len(core), len(rows))


def terms(base, on_base, on_target, target):
    """Arguments M(B,B), M(B,A), M(A,B), M(A,A). Reverse terms describe B minus A."""
    total = target - base
    p = on_base - base
    t = on_target - base
    cross = target - on_target - on_base + base
    rev_p = on_target - target
    rev_t = on_base - target
    rev_cross = base - on_base - on_target + target
    sp = (p - rev_p) * 0.5
    st = (t - rev_t) * 0.5
    np.testing.assert_allclose(
        [p + t + cross, -(rev_p + rev_t + rev_cross), sp + st], np.stack([total] * 3), rtol=0, atol=1e-9
    )
    return dict(
        total=total,
        perception=p,
        trajectory=t,
        interaction=cross,
        reverse=-total,
        reverse_p=rev_p,
        reverse_t=rev_t,
        reverse_interaction=rev_cross,
        shapley_p=sp,
        shapley_t=st,
    )


def signals(cmd, base, initial, xy):
    """Per-frame control contrasts. Positive advance means Fixture -Z."""

    def kl(ref):
        a, b = ref["std"].astype(float), cmd["std"].astype(float)
        d = ref["mu"].astype(float) - cmd["mu"]
        return (np.log(b / a) + 0.5 * ((a * a + d * d) / (b * b) - 1)).sum(1)

    v = dict(
        kl_i=kl(initial),
        kl=kl(base),
        inputs=norm(cmd["inputs"] - base["inputs"]),
        mu=norm(cmd["mu"] - base["mu"]),
    )
    for k in ("plug", "tcp"):
        c = cmd[k].astype(float) * SCALE
        b = base[k].astype(float) * SCALE
        d = c - b
        # Lateral correction projection points toward the Fixture axis in this observed state.
        fields = dict(
            translation=norm(d[:, :3]),
            rotation=norm(d[:, 3:]),
            axial=-d[:, 2],
            lateral=norm(d[:, :2]),
            advance=-c[:, 2],
            xy=norm(c[:, :2]),
            xy_change=norm(c[:, :2]) - norm(b[:, :2]),
            correction=-(c[:, :2] * xy).sum(1) / norm(xy),
            correction_change=-(d[:, :2] * xy).sum(1) / norm(xy),
            turn=norm(c[:, 3:]),
            turn_change=norm(c[:, 3:]) - norm(b[:, 3:]),
            jitter=np.r_[np.nan, norm(np.diff(c[:, :3], axis=0))],
            rot_jitter=np.r_[np.nan, norm(np.diff(c[:, 3:], axis=0))],
        )
        v.update({k + "_" + key: value for key, value in fields.items()})
    return v


def here(src, i):
    return load(OUT / "physical" / f"{src}_{i:02}.npz")


def summarize(d, idx):
    v = {}
    for k, a in d.items():
        part = a[idx]
        usable = part[np.isfinite(part)]
        if len(usable):
            v[k] = float(usable.mean())
    return v


def per_case(src, i, seed, g):
    dst = folder(src, i)
    info = meta(src, i, seed, g)
    ok = mb.read(dst / "ok.json")
    assert ok["keys"] == networks(src) and ok["i"] == i and ok["diagonal_exact"] and ok["invalid"] == 0
    q = here(src, i)
    phases = {k: q[k] for k in PHASES}
    # Every control is a function of the accepted estimate and recorded reference only.
    cmds = {}

    def cmd(p, a):
        if (p, a) not in cmds:
            cmds[p, a] = load(dst / f"P{p}A{a}.npz")
        return cmds[p, a]

    initial = cmd("I", "I")
    drifts, control, poses = [], [], []
    gdata = {}
    for key in networks(src):
        v = load(dst / f"P{key}.npz")
        v.pop("pose")
        if key == src:
            for k in ("add", "dynamic", "tip", "angle"):
                np.testing.assert_allclose(v[k], q[k], atol=1e-9, rtol=0)
        if key.startswith("F"):
            for k in v:
                np.testing.assert_array_equal(v[k], gdata["I"][k])
        gdata[key] = v
        v["cancel"] = v["add"][0] + v["dynamic"] - v["add"]
        assert v["cancel"].min() > -1e-8
        v["unit_error"] = v["dynamic"] / q["motion"].mean()
        for stage, idx in phases.items():
            vals = summarize(v, idx)
            poses.append(
                dict(
                    **info, perception=key, stage=stage, n=idx.sum(), weight=vals["add"] * idx.mean(), **vals
                )
            )
        for partition in (EVENT, WINDOW):
            np.testing.assert_allclose(
                sum(np.sum(v["add"][phases[t]]) / N for t in partition), v["add"].mean(), atol=1e-10
            )
        if src == "I":
            c = signals(cmd(key, key), initial, initial, q["xyz"][:-1, :2])
            c["actor_tcp"] = norm(cmd("I", key)["tcp"][:, :3] - initial["tcp"][:, :3]) * 800
            c["pose_tcp"] = norm(cmd(key, "I")["tcp"][:, :3] - initial["tcp"][:, :3]) * 800
            c["actor_advance"] = -(cmd("I", key)["plug"][:, 2] - initial["plug"][:, 2]) * 800
            for stage, idx in phases.items():
                drifts.append(
                    dict(
                        **info,
                        run=key[:2],
                        batch=0 if key == "I" else 4 if len(key) == 2 else int(key[2]),
                        stage=stage,
                        add=v["add"][idx].mean(),
                        dynamic=v["dynamic"][idx].mean(),
                        **summarize(c, idx),
                    )
                )
    for rep, pair, L, B in design():
        if src not in ("I", L, B) and (rep == 1 or src[1] != str(rep)):
            continue
        if src == "J1" and rep != 1:
            continue
        base = cmd(B, B)
        for role, p, a in [("base", B, B), ("perception", L, B), ("actor", B, L), ("both", L, L)]:
            vals = signals(cmd(p, a), base, initial, q["xyz"][:-1, :2])
            if role == "both":
                # Difference of command vectors before taking the norm, not a difference of norms.
                for kind in ("tcp", "plug"):
                    d = terms(
                        *[
                            cmd(pp, aa)[kind].astype(float) * SCALE
                            for pp, aa in ((B, B), (L, B), (B, L), (L, L))
                        ]
                    )
                    for k in ("interaction", "shapley_p", "shapley_t"):
                        vals[k + "_" + kind] = norm(d[k][:, :3])
                        vals[k + "_" + kind + "_rot"] = norm(d[k][:, 3:])
            for stage, idx in phases.items():
                control.append(
                    dict(**info, pair=pair, rep=rep, role=role, stage=stage, **summarize(vals, idx))
                )
    for tag, records in (("geometry", poses), ("controls", control), ("drift", drifts)):
        if records:
            u.table(tag, records, dst)
    u.write(dst / "metrics_v2.json", dict(n_pose=len(poses), n_control=len(control), n_drift=len(drifts)))


def decompose(geo, m):
    lookup = {(v["src"], v["i"], v["perception"], v["stage"]): v for v in geo}
    out = []
    met = "add dynamic tip angle weight cancel rx ry rz gx gy gz x y z".split()
    for rep, pair, L, B in design():
        for i, (seed, g) in enumerate(m["conditions"]):
            for batch in ([4, 3] if pair == "JS" else [4]):
                p, q = (L, B) if batch == 4 else (L + "3", B + "3")
                grid = [(B, q), (B, p), (L, q), (L, p)]
                for phase in PHASES:
                    values = np.array([[lookup[t, i, h, phase][k] for k in met] for t, h in grid])
                    d = terms(*values)
                    for f, k in enumerate(met):
                        out.append(
                            dict(
                                rep=rep,
                                pair=pair,
                                seed=seed,
                                offset=g,
                                batch=batch,
                                stage=phase,
                                quantity=k,
                                **{name: v[f] for name, v in d.items()},
                            )
                        )
                matrices = [load(folder(t, i) / f"P{h}.npz") for t, h in grid]
                # Frame index is only an accounting index across trajectories. Masks follow the source.
                frames = {}
                for metric in ("add", "dynamic", "tip", "angle"):
                    for name, series in terms(*(v[metric] for v in matrices)).items():
                        frames[metric + "_" + name] = series
                np.savez(OUT / "effects" / f"{pair}_{rep}_{i}_{batch}.npz", **frames)
    save("effects", out)
    mkeys = list(terms(0.0, 0.0, 0.0, 0.0))
    paired_stats(
        "effects",
        [v for v in out if v["quantity"] in ("add", "dynamic", "tip", "weight", "angle")],
        ["pair", "batch", "stage", "quantity"],
        mkeys,
    )
    # The same per-trajectory masks are used for all four terms.
    for _, rr in prev.by(
        [v for v in out if v["quantity"] == "weight"], ["rep", "pair", "seed", "offset", "batch"]
    ).items():
        by = {v["stage"]: np.array([v[k] for k in mkeys]) for v in rr}
        for keys in (EVENT, WINDOW):
            np.testing.assert_allclose(sum(by[k] for k in keys), by["all"], atol=1e-9, rtol=0)
    save("effects_offset", avg(out, ["pair", "rep", "batch", "stage", "quantity", "offset"], mkeys))


def summary():
    m = mb.read(OUT / "manifest.json")
    checks = []
    data = defaultdict(list)
    for src, i, seed, g in cases(m):
        dst = folder(src, i)
        if not (dst / "metrics_v2.json").exists():
            per_case(src, i, seed, g)
        for tag in ("geometry", "controls", "drift"):
            if tag != "drift" or src == "I":
                data[tag].extend(prev.read(tag, dst))
        checks.append(mb.read(dst / "ok.json"))
    save("checks", checks)
    assert len(checks) == 144 and max(v["tcp_max"] for v in checks) < 2e-6
    for k, v in data.items():
        save(k, v)
    (OUT / "effects").mkdir(exist_ok=True)
    decompose(data["geometry"], m)
    cols = (
        "add dynamic tip angle rx ry rz gx gy gz x y z jitter error_jitter weight cancel unit_error".split()
    )
    matrix = []
    for rep in [2, 3, 1]:
        modes = "IFSJ" if rep != 1 else "IJ"
        for source in modes:
            for p in modes:
                rr = [
                    v
                    for v in data["geometry"]
                    if v["src"] == model(rep, source)
                    and v["perception"] == model(rep, p)
                    and v["stage"] == "all"
                ]
                assert len(rr) == 18
                matrix.extend(dict(rep=rep, source=source, p=p, **q) for q in avg(rr, ["seed"], cols))
    save("matrix_seed", matrix)
    save(
        "matrix",
        avg(matrix, ["rep", "source", "p"], cols)
        + [dict(rep=0, **q) for q in avg([v for v in matrix if v["rep"] != 1], ["source", "p"], cols)],
    )
    ckeys = [
        k
        for k in data["controls"][0]
        if not k.startswith(("interaction", "shapley"))
        and k not in ("src", "i", "seed", "offset", "pair", "rep", "role", "stage")
    ]
    pooled = avg(
        [v for v in data["controls"] if v["stage"] not in ("first", "last")],
        ["rep", "pair", "seed", "role", "stage"],
        ckeys,
    )
    save("control_seed", pooled)
    save(
        "control_mean",
        avg(pooled, ["rep", "pair", "role", "stage"], ckeys)
        + [
            dict(rep=0, **q)
            for q in avg([v for v in pooled if v["rep"] != 1], ["pair", "role", "stage"], ckeys)
        ],
    )
    save(
        "drift_mean",
        avg(
            [v for v in data["drift"] if v["stage"] not in ("first", "last")],
            ["run", "batch", "stage"],
            ["add", "dynamic", "actor_tcp", "pose_tcp", "actor_advance", *ckeys],
        ),
    )
    contrasts = [v for v in data["controls"] if v["role"] == "both" and v["stage"] not in ("first", "last")]
    fields = [k for k in contrasts[0] if k.startswith(("interaction", "shapley"))]
    paired_stats(
        "command_effects",
        contrasts,
        ["pair", "stage"],
        [
            "kl",
            "tcp_translation",
            "plug_axial",
            "plug_xy_change",
            "plug_correction_change",
            "plug_turn_change",
            *fields,
        ],
    )
    paired_stats(
        "fixed_drift",
        [
            dict(v, rep=int(v["run"][1]), mode=v["run"][0])
            for v in data["drift"]
            if v["stage"] == "all" and v["run"] != "I"
        ],
        ["mode", "batch"],
        [
            "tcp_translation",
            "plug_axial",
            "plug_xy_change",
            "plug_turn_change",
            "kl_i",
            "actor_tcp",
            "pose_tcp",
            "add",
        ],
    )
    print("SUMMARY", len(checks), len(data["geometry"]), len(data["controls"]), len(data["drift"]))


def process():
    import time

    m = mb.read(OUT / "manifest.json")
    for src, i, seed, g in cases(m):
        dst = folder(src, i)
        if not (dst / "ok.json").exists():
            break
        if (dst / "metrics_v2.json").exists():
            continue
        start = time.monotonic()
        per_case(src, i, seed, g)
        print("DERIVED", src, i, round(time.monotonic() - start, 2), flush=True)


def mechanics():
    """Independent CPU quadrature, force/pose alignment and exact stage accounting."""
    m = mb.read(OUT / "manifest.json")
    pts = r.old.loop.gx.base.surface().astype(float) * 1000
    sums = np.column_stack([pts, np.ones(len(pts))])
    outer = (sums[:, :, None] * sums[:, None, :]).reshape(len(pts), 16).T.copy()

    def cad(transform):
        gram = (transform.swapaxes(1, 2) @ transform).reshape(-1, 16)
        return np.concatenate(
            [np.sqrt(np.maximum(block @ outer, 0)).mean(1) for block in np.array_split(gram, 8)]
        )

    def affine(h):
        return np.concatenate([r.base.rot(h), h[:, :3, None] * 1e6], axis=-1)

    rec = []
    cache = {}
    matched = []
    for src, i, seed, g in cases(m):
        q = here(src, i)
        p = path(src, i, seed, g)
        with np.load(p / f"rollout_{seed}.npz") as a:
            gt = affine(a["label_pose"][:N].astype(float))
            est = affine(a["online_pose"][:N].astype(float))
        err = est - gt
        np.testing.assert_allclose(cad(err), q["add"], atol=1e-7, rtol=0)
        np.testing.assert_allclose(cad(err - err[:1]), q["dynamic"], atol=1e-7, rtol=0)
        true = cad(gt - gt[:1])
        cache[src, i] = q
        init = q["add"][0]
        cancel = init + q["dynamic"] - q["add"]
        motion = q["movement6"][:-1]
        pred = q["estimate6"]
        first = np.argmax(q["peak"] > 0)
        tilt = motion[:, 4]
        shift = motion[:, :3]
        idx = np.arange(N)
        periods = {stage: q[stage] for stage in PHASES}
        periods.update(approach=(idx >= first - 5) & (idx < first), impact=(idx >= first) & (idx < first + 5))
        for k, active in periods.items():
            post = np.flatnonzero(active)[-1]
            rec.append(
                dict(
                    **meta(src, i, seed, g),
                    stage=k,
                    first=init,
                    add=q["add"][active].mean(),
                    dynamic=q["dynamic"][active].mean(),
                    cancel=cancel[active].mean(),
                    true=true[active].mean(),
                    unit=q["dynamic"][active].sum() / true[active].sum() if true[active].sum() > 0 else None,
                    ry=abs(tilt[active]).mean(),
                    pred_ry=abs(pred[active, 4]).mean(),
                    signed_ry=tilt[active].mean(),
                    ry_mae=abs(tilt[active] - pred[active, 4]).mean(),
                    displacement=norm(shift[active]).mean(),
                    z=abs(shift[active, 2]).mean(),
                    load=q["load"][active].sum(),
                    peak=q["peak"][active].max(),
                    force_time=q["active"][active].sum(),
                    end_xy=q["lateral"][post],
                    end_z=q["axial"][post],
                    end_tilt=q["tilt"][post],
                    cmd=q["cmd"][active].mean(),
                    lateral=q["xy"][active].mean(),
                    corrective=q["correcting"][active].mean(),
                    turn=q["rotate"][active].mean(),
                    travel=q["advance"][active].mean(),
                )
            )
    save("mechanics", rec)
    for rep, pair, left, right in design():
        for i, (seed, g) in enumerate(m["conditions"]):
            v, w = cache[left, i], cache[right, i]
            before = v["until"] & w["until"]
            middle = v["until"] ^ w["until"]
            after = v["inserted"] & w["inserted"]
            diff = v["add"] - w["add"]
            result = dict(rep=rep, pair=pair, seed=seed, offset=g, total=diff.mean())
            for tag, idx in [("before", before), ("middle", middle), ("after", after)]:
                result[tag + "_n"] = idx.sum()
                result[tag + "_weight"] = diff[idx].sum() / N
                result[tag + "_mean"] = diff[idx].mean() if idx.any() else None
            np.testing.assert_allclose(
                sum(result[k + "_weight"] for k in ("before", "middle", "after")), diff.mean(), atol=1e-10
            )
            matched.append(result)
    save("matched", matched)
    paired_stats(
        "matched",
        matched,
        ["pair"],
        ["before_mean", "before_weight", "middle_weight", "after_weight", "after_mean"],
    )
    print("CPU_RECALCULATED", len(cache) * N)


def verify():
    """Read-only recomputation from the archived frame arrays and independent previous summaries."""
    records = read("checks")
    assert len(records) == 144 and sum(v["n"] for v in records) == 36720
    assert sum(v["substeps"] for v in read("archive")) == 183600
    assert len(read("optimization")) == 34
    prefix = prev.read("prefixes")
    assert len(prefix) == 504 and all(v["rgb"] == v["label_pose"] == 1 and v["pre"] == 0 for v in prefix)
    assert all(
        v["same_" + k]
        for v in prefix
        for k in "arm_q opening_m joint_position_m reference_m previous_action valid".split()
    )
    episodes = {(v["name"], v["seed"], v["group"]): v for v in prev.read("episodes")}
    for q in read("physical"):
        if q["stage"] != "all":
            continue
        v = episodes[q["src"], q["seed"], q["offset"]]
        for a, b in zip(
            "add dynamic tip peak slip_peak turn_peak end_angle end_axial end_xy reward".split(),
            "add dynamic_add tip net_N grip_max rot_max angle_deg axial_mm lateral_mm reward".split(),
        ):
            np.testing.assert_allclose(q[a], v[b], rtol=1e-6, atol=1e-8)
    stats = {
        (v["pair"], v["rep"], v["seed"]): v
        for v in read("effects_seed")
        if v["quantity"] == "add" and v["stage"] == "all" and v["batch"] == 4
    }
    for v in prev.read("paired_rep_seed"):
        key = v["contrast"], v["rep"], v["seed"]
        if key in stats:
            np.testing.assert_allclose(stats[key]["total"], v["add"], atol=1e-9, rtol=0)
    matrix = read("matrix")
    assert len(matrix) == 52
    for v in matrix:
        if v["p"] == "F":
            ref = next(
                w for w in matrix if w["source"] == v["source"] and v["rep"] == w["rep"] and w["p"] == "I"
            )
            assert v["add"] == ref["add"]
    for v in read("effects"):
        if v["quantity"] != "add" or v["stage"] != "all":
            continue
        i = 3 * (int(v["seed"]) - 1980012) + ["zero", "minus", "plus"].index(v["offset"])
        f = OUT / "effects" / f'{v["pair"]}_{int(v["rep"])}_{i}_{int(v["batch"])}.npz'
        with np.load(f) as frames:
            for k in terms(0.0, 0.0, 0.0, 0.0):
                np.testing.assert_allclose(frames["add_" + k].mean(), v[k], rtol=0, atol=1e-9)
    print("VERIFIED", len(episodes), len(records), len(stats), len(matrix))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("physical", "mechanics", "process", "summary", "verify"))
    globals()[parser.parse_args().stage]()
