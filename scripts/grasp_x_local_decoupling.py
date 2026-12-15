"""Single-frame X readouts at the training prior, plus offline factorial attribution."""

import argparse
import json
from itertools import combinations
from math import comb
from pathlib import Path
from time import perf_counter

import grasp_x_residual_decomposition as prev
import grasp_x_single_frame as single
import numpy as np
import torch
from bridge_exploration import write
from feedback_00015 import rot

OUT = single.ROOT / "grasp-x-local-decoupling-v1"
AXES = ("x", "y", "z", "rx", "ry", "rz")
N = AXES[1:]


def move(p, delta):
    from scipy.spatial.transform import Rotation

    r = Rotation.from_rotvec(delta[3:]) * rot(p)
    return np.r_[p[:3] + delta[:3], np.roll(r.as_quat(), 1)]


def render(renderer, p, d, tag, failures):
    reason = single.valid(renderer, p, d)
    if reason:
        failures[tag] = reason
        return None
    return renderer.render(p, d["joint_position_m"][0], d["reference_m"][0], d["valid"][0])["rgb"][None]


def spatial(m):
    assert m.shape == (1, 397, 128) and m.dtype == torch.float32
    return m[0, :-1].flatten().numpy()


def local_features(probes, renderer, p, h, d):
    """No truth or frame identities. Share 13 renders, keep historical singleton inference."""
    start = perf_counter()
    failures = {}
    rgb = [render(renderer, p, d, "P", failures)]
    for axis, step in zip(AXES, np.diag(h)):
        for sign in (1, -1):
            rgb.append(render(renderer, move(p, sign * step), d, axis + str(sign), failures))
    render_ms = 1e3 * (perf_counter() - start)
    if failures:
        return {}, failures
    models = {}
    for enc, (ctx, w) in probes.items():
        start = perf_counter()
        f = single.Frame(ctx, d)
        m = np.stack([spatial(f.encode(x)) for x in rgb])
        encode_ms = 1e3 * (perf_counter() - start)
        start = perf_counter()
        # Subtract in historical float32 for C, solve all linear algebra in float64.
        diff = (spatial(f.m) - m[0]).astype(float)
        j = (m[1::2].astype(float) - m[2::2].astype(float)).T / 2
        weights, diag = readouts(j, w, h[0] * 1e6)
        pred = {k: float(u @ diff) for k, u in weights.items()}
        diag.update(render_ms=render_ms, encode_ms=encode_ms, solve_ms=1e3 * (perf_counter() - start))
        models[enc] = (f, weights, pred, diag)
    return models, failures


def readouts(j, w, hx):
    norm = np.linalg.norm(j, axis=0)
    unit = np.divide(j, norm, out=np.full_like(j, np.nan), where=norm > 0)
    cosine = unit.T @ unit
    s = np.linalg.svd(j, compute_uv=False)
    u, sn, _ = np.linalg.svd(j[:, 1:], full_matrices=False)
    scale = max(j.shape) * np.finfo(float).eps
    rank = int(sum(s > s[0] * scale))
    q = u[:, sn > sn[0] * scale]
    x = j[:, 0]
    v = x - q @ (q.T @ x)
    nv = np.linalg.norm(v)
    # D uses the transpose of the same symmetric projector, applied once to w.
    weights = {"C": w, "D": w - q @ (q.T @ w)}
    if norm[0] > s[0] * scale:
        weights["E"] = hx * x / (x @ x)
    if nv > s[0] * scale and rank > q.shape[1]:
        weights["F"] = hx * v / (v @ v)
        np.testing.assert_allclose(weights["F"] @ j, [hx, 0, 0, 0, 0, 0], rtol=0, atol=1e-6)
    diag = dict(
        rank=rank,
        rank_n=q.shape[1],
        condition=s[0] / s[-1] if rank == 6 else np.inf,
        rho=nv / norm[0] if norm[0] else np.nan,
        **{"norm_" + a: norm[i] for i, a in enumerate(AXES)},
        **{f"s{i}": z for i, z in enumerate(s)},
        **{f"cos_{a}_{b}": cosine[i, k] for i, a in enumerate(AXES) for k, b in enumerate(AXES)},
    )
    return weights, diag


def factorial(p, t, x):
    """Bit on = set this coordinate to truth in the left log chart based at P."""
    diff = np.r_[t[:3] - p[:3], (rot(t) * rot(p).inv()).as_rotvec()]
    for mask in range(32):
        bits = np.array([x == "T"] + [bool(mask & (1 << i)) for i in range(5)])
        pose = move(p, bits * diff)
        # Keep identical endpoint bytes, including quaternion sign and normalization.
        if mask >> 2 in (0, 7):
            pose[3:] = (t if mask >> 2 else p)[3:]
        pose[:3] = np.where(bits[:3], t[:3], p[:3])
        yield mask, pose


def shapley(values):
    """First-order Shapley values and pairwise Shapley interaction indices."""
    result = {}
    for size in (1, 2):
        for ids in combinations(range(5), size):
            bits = sum(1 << i for i in ids)
            total = 0.0
            for m in range(32):
                if m & bits:
                    continue
                delta = values[m | bits] - values[m]
                if size == 2:
                    delta -= sum(values[m | (1 << i)] - values[m] for i in ids)
                total += delta / ((6 - size) * comb(5 - size, m.bit_count()))
            result["_".join(N[i] for i in ids)] = total
    np.testing.assert_allclose(sum(result[k] for k in N), values[-1] - values[0], atol=1e-8, rtol=0)
    return result


def attribution(meta, models, renderer, d, p, t, grip, old, tables):
    # GT first appears in this diagnostic. The readout weights and PP are locked.
    corners = {e: {method: {"PP": u} for method, u in pred.items()} for e, (_, _, pred, _) in models.items()}
    for x in ("T", "P"):
        lever = np.zeros(32)
        responses = {e: np.full(32, np.nan) for e in models}
        for mask, pose in factorial(p, t, x):
            lever[mask] = (rot(pose).apply(grip) - rot(p).apply(grip))[0] * 1e6
            reason = {}
            shared = x == "P" and mask == 0
            if not shared:
                rgb = render(renderer, pose, d, "failure", reason)
            row = dict(
                meta,
                x=x,
                mask=mask,
                local_x_change=lever[mask],
                **single.base.vector("candidate", pose, single.base.POSE),
                **reason,
            )
            tables["coalitions"].append(row)
            if reason:
                continue
            for enc, (f, weights, pred, _) in models.items():
                if shared:
                    u = pred["C"]
                else:
                    diff = (spatial(f.m) - spatial(f.encode(rgb))).astype(float)
                    u = weights["C"] @ diff
                    if mask in (0, 31):
                        for method, w in weights.items():
                            corners[enc][method][x + ("T" if mask else "P")] = w @ diff
                responses[enc][mask] = row[enc] = u
        arm = shapley(lever)
        for enc, y in responses.items():
            if not np.isfinite(y).all():
                continue
            # Adding true coordinates removes the nuisance; allocate q_prior - q_true.
            effect = shapley(-y)
            tables["shapley"].append(
                dict(
                    meta,
                    encoder=enc,
                    x=x,
                    total=y[0] - y[-1],
                    **effect,
                    **{"lever_" + a: arm[a] for a in N[2:]},
                    ry_minus_lever=effect["ry"] - arm["ry"],
                )
            )
    for enc, methods in corners.items():
        ref = old[meta["group"], meta["seed"], enc]
        for method, q in methods.items():
            if len(q) != 4:
                continue
            if method == "C":
                np.testing.assert_allclose(list(q.values()), [float(ref[k]) for k in q], atol=1e-6, rtol=0)
            # Reuse the previous exact four-corner identity without comparing new methods to D.
            r = (t[0] - p[0]) * 1e6
            pp, pt, tp, tt = (q[k] for k in ("PP", "PT", "TP", "TT"))
            terms = dict(zip(prev.TERMS, (tt, pt - tt - r, tp - tt, pp - pt - tp + tt), strict=True))
            np.testing.assert_allclose(sum(terms.values()), pp - r, rtol=0, atol=1e-8)
            tables["components"].append(
                dict(
                    meta,
                    encoder=enc,
                    method=method,
                    r=r,
                    **q,
                    **terms,
                    pure_gain=(pt - tt) / r if abs(r) > single.NEAR_UM else None,
                    other_at_prior=pp - pt,
                    error=pp - r,
                )
            )


def report(tables, out):
    for k, rows in tables.items():
        write(out / (k + ".csv"), rows)
    totals = []
    for (group, enc, method), rows in single.groups(tables["results"], "group", "encoder", "method"):
        for name, b in (("all", rows), ("near", [r for r in rows if r["near"]])):
            if not b:
                continue
            sums = (
                "correct",
                "dead",
                "improve",
                "tie",
                "worse",
                "add_improve",
                "invalid_render",
                "invalid_pose",
            )
            means = ("abs_um", "x_mm", "mm", "deg", "ADD_mm", "abs_update_um", "gain", "init_ms")
            totals.append(
                dict(
                    group=group,
                    encoder=enc,
                    method=method,
                    subset=name,
                    n=len(b),
                    n_gain=sum(r.get("gain") is not None for r in b),
                    **{k: sum(r.get(k, 0) for r in b) for k in sums},
                    **{k: single.avg(b, k) for k in means},
                )
            )
    write(out / "summary.csv", totals)
    for table, dimensions, metrics in [
        ("components", ("group", "encoder", "method"), [*prev.TERMS, "other_at_prior", "error", "pure_gain"]),
        ("shapley", ("group", "encoder", "x"), list(tables["shapley"][0])[4:]),
        ("geometry", ("group", "encoder"), list(tables["geometry"][0])[3:]),
    ]:
        rows = []
        for labels, b in single.groups(tables[table], *dimensions):
            row = dict(zip(dimensions, labels, strict=True), n=len(b))
            for k in metrics:
                v = np.array([r[k] for r in b if r[k] is not None])
                if v.size:
                    row[k] = v.mean()
                    if table != "geometry":
                        row["abs_" + k] = abs(v).mean()
            rows.append(row)
        write(out / (table + "_summary.csv"), rows)


@torch.no_grad()
def run(out):
    frames = single.load_frames()
    probes, renderer = single.frozen()
    cfg = json.loads((prev.OUT / "config.json").read_text())
    prior = np.asarray(single.base.locked_pose(), np.float32).astype(float)
    np.testing.assert_array_equal(prior, cfg["prior"])
    cal = json.loads(single.base.CAL.read_text())
    assert cal["count"] == 217 and cal["cad_sha256"] == single.digest(single.base.POINTS)
    cad = single.base.surface()
    std = np.array([cal["std_mm_deg"]["std_" + a] for a in AXES])
    h = np.r_[std[:3] / 1000, np.deg2rad(std[3:])]
    assert (h > 0).all()
    cfg.pop("curve_context")
    cfg.update(
        previous=str(prev.OUT),
        std_mm_deg=cal["std_mm_deg"],
        rank_rule="max(shape)*eps64*smax",
        mask_bits=N,
        mask_one="GT from prior via TCP left Exp",
        units="um unless marked",
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    old = {
        (r["group"], int(r["seed"]), r["encoder"]): r for r in single.prev.read_csv(prev.OUT / "by_seed.csv")
    }
    init = {}
    for root in (single.base.OUT, single.gx.OUT):
        for row in single.prev.read_csv(root / "evaluation.csv"):
            if row["mode"] == single.gx.B and row["legal"] == "True":
                g = "normal" if root == single.base.OUT else Path(row["directory"]).parent.parent.name
                init[g, int(row["seed"])] = float(row["init_ms"])
    tables = {k: [] for k in ("geometry", "results", "components", "shapley", "coalitions", "missing")}
    for (group, seed), (_, a) in frames.items():
        meta = {"group": group, "seed": seed}
        d = prev.inputs(a)
        models, failures = local_features(probes, renderer, prior, h, d)
        for tag, reason in failures.items():
            tables["missing"].append(dict(meta, candidate=tag, reason=reason))
        # Evaluate every output relative to the same prior. B is the archived full pose.
        outcomes = [
            ("base", "native", "A", 0, prior, prior, "", None),
            ("base", "native", "C", 0, prior, a["online_pose"][0].astype(float), "", None),
        ]
        methods = ["A", "B"]
        for enc, (_, _, pred, diag) in models.items():
            tables["geometry"].append(dict(meta, encoder=enc, **diag))
            for method in "CDEF":
                if method not in pred:
                    tables["missing"].append(dict(meta, encoder=enc, method=method, reason="unidentifiable"))
                    continue
                u = pred[method]
                pose = prior.copy()
                pose[0] += u * 1e-6
                methods.append(method)
                outcomes.append((enc, "native", "D", 0, prior, pose, "", u))
        for method, r in zip(methods, single.evaluate(meta, a, outcomes, renderer, cad), strict=True):
            r.pop("arm")
            r["method"] = method
            if method == "B":
                r["start_id"] = None
                r["init_ms"] = init[group, seed]
            else:
                r["init_ms"] = None
            tables["results"].append(r)
        attribution(
            meta,
            models,
            renderer,
            d,
            prior,
            a["label_pose"][0].astype(float),
            np.asarray(cfg["grip_m"]),
            old,
            tables,
        )
        print("FRAME", group, seed, len(models), len(tables["missing"]), flush=True)
    report(tables, out)
    print("COMPLETE", {k: len(v) for k, v in tables.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    dest = parser.parse_args().output
    dest.mkdir(exist_ok=False)
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        device="cpu",
        kit_args="--/persistent/isaac/asset_root/cloud=" + str(single.ROOT.parent.parent / "official"),
    ).app
    try:
        run(dest)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()
