"""Held-out temporal interventions, geometry, and frozen same-state control."""

import time
import json
import argparse
import numpy as np
import torch
import tactile_temporal as t

X, d, r = t.X, t.d, t.r
norm = r.base.norm
OUT = X / "oof"


def models(f):
    result = {}
    for key in t.ARCH:
        pair = []
        for mode in ("best", "final"):
            z = torch.load(X / f"{f}{key}" / (mode + ".pt"), map_location="cpu", weights_only=True)
            assert z["key"] == key and z["fold"] == f
            if mode == "final" and pair[0][-1] == z["epoch"]:
                pair.append(pair[0])
                continue
            net = t.Temporal(key)
            net.load_state_dict(z["state"])
            pair.append((net.cuda().eval().requires_grad_(False), z["scale"], z["unit"], z["epoch"]))
        result[key] = pair
    return result


def spatial_inputs(i, enc):
    """Recombine vision and body BEFORE Spatial Transformer, never move whole spatial frames."""
    obs, ref, low = t.context(i)
    raw = []
    hook = enc.spatial.register_forward_pre_hook(lambda m, args: raw.append(args[0]))
    try:
        for rgb in (obs, ref):
            t.tokens(enc, rgb, low)
    finally:
        hook.remove()
    x, y = torch.cat(raw).chunk(2)
    assert torch.equal(x[:, -1], y[:, -1])
    n = len(x)
    rows = torch.arange(n, device=x.device)
    ix, valid = t.window("B", rows)
    past = valid.clone()
    past[:, -1] = False
    shuffle = ix.cpu().numpy().copy()
    rng = np.random.default_rng([t.SEED, i])
    for a, j in enumerate(shuffle):
        rng.shuffle(j[max(0, 29 - a) : -1])
    shuffle = torch.from_numpy(shuffle).cuda()
    assert torch.equal(shuffle.sort(1).values, ix)
    assert (shuffle[past] < rows[:, None].expand_as(ix)[past]).all()

    def fuse(vis, frames, bodies):
        groups = []
        for f, g in zip(frames.split(64), bodies.split(64)):
            groups.append(enc.spatial(torch.cat((vis[f, :396], x[g, -1:]), 1)))
        return torch.cat(groups)

    space = torch.from_numpy(np.load(X / "space" / (t.name(i) + ".npy"))).cuda()
    for j, v in enumerate((x, y)):
        torch.testing.assert_close(fuse(v, rows, rows), space[:, j], atol=0, rtol=0)
    real, render = space.unbind(1)
    zero = torch.zeros_like(rows)
    data = dict(
        real=real,
        render=render,
        low0=fuse(x, rows, zero),
        render0=fuse(y, rows, zero),
        rgb0=fuse(x, zero, rows),
    )
    # A (vision frame, body frame) pair may recur in several overlapping windows.
    images = torch.stack([rows[:, None].expand_as(ix), shuffle])
    changed = past & (images != ix)
    pairs = images * n + ix
    unique = torch.unique(pairs[changed])
    cache = fuse(x, unique // n, unique % n)
    for key, mask, index in zip(("repeat", "shuffle"), changed, pairs):
        table = real[ix]
        table[mask] = cache[torch.searchsorted(unique, index[mask])]
        assert torch.equal(table[:, -1], real)
        data[key] = table
    return data, ix, valid


def stream(net, v, ix, valid):
    if net.key == "A":
        if v.ndim == 4:
            v = v[:, -1]
        ix, valid = ix[:, -1:], valid[:, -1:]
    z = [net(v[:1, None] if v.ndim == 3 else v[:1, -1:], valid[:1, -1:])]
    for a in range(1, len(ix), 32):
        k = slice(a, a + 32)
        u = v[ix[k]] if v.ndim == 3 else v[k]
        z.append(net(u, valid[k]))
    return torch.cat(z)


def relative(x, ref):
    return ((x - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1).clamp_min(1e-12)).cpu().numpy()


def infer(nets, data, ix, valid):
    pred = {}
    changes = {}
    for key, (best, final) in nets.items():
        net, scale, unit, _ = best
        true = anchor = None
        render = stream(net, data["render"], ix, valid)
        for label in t.TESTS:
            if key == "A" and label in ("repeat", "shuffle"):
                assert torch.equal(data[label][:, -1], data["real"])
                obs = true
            else:
                obs = stream(net, data[label], ix, valid)
            ref = stream(net, data["render0"], ix, valid) if label == "low0" else render
            z = obs - ref
            if label == "real":
                true, anchor = obs, z
            assert torch.equal(z[0], anchor[0])
            value = net.read(z, z[:1], scale)
            assert not value[0].any() and torch.isfinite(value).all()
            if label == "real":
                assert not net.read(obs - obs, (obs - obs)[:1], scale).any()
            tag = key + "_" + label
            pred[tag] = value.cpu().numpy().astype(float) * unit / r.old.SCALE
            changes[tag] = [relative(obs, true), relative(z, anchor)]
        tag = key + "_final"
        if best is final:
            pred[tag] = pred[key + "_real"]
        else:
            net, scale, unit, _ = final
            z = stream(net, data["real"], ix, valid) - stream(net, data["render"], ix, valid)
            pred[tag] = net.read(z, z[:1], scale).cpu().numpy().astype(float) * unit / r.old.SCALE
        changes[tag] = [np.full(len(ix), np.nan)] * 2
    return pred, changes


def mapped(cmd, arms):
    from scipy.spatial.transform import Rotation
    from pose_while_inserting.plug_action import ACTION_M, ACTION_RAD, plug_to_tcp

    # Vectorized unscaled branch, keep native root finder for all saturated commands.
    a = cmd.reshape(-1, 6).astype(float)
    arm = np.broadcast_to(arms, cmd.shape[:-1] + (3,)).reshape(-1, 3)
    xyz = a[:, :3] + (arm - Rotation.from_rotvec(a[:, 3:] * ACTION_RAD).apply(arm)) / ACTION_M
    result = np.column_stack((xyz, a[:, 3:])).astype(np.float32)
    for j in np.flatnonzero((abs(xyz) > 1).any(1)):
        result[j] = plug_to_tcp(a[j], arm[j])[0]
    return result.reshape(cmd.shape).astype(float)


def control(actor, raw, hand, gt, base):
    from scipy.spatial.transform import Rotation
    from frozen_pose_source import poses, policy
    from pose_while_inserting.ppo_env import Task
    from pose_while_inserting.plug_action import ACTION_M, ACTION_RAD

    n = len(gt)
    low, ref = poses(raw)
    low, ref = low[:n], ref[:n]
    poses_all = np.concatenate((hand, gt[None], raw["online_pose"][None, :n])).astype(np.float32)
    m = len(poses_all)
    h = t.tensor(poses_all.reshape(-1, 7))
    u = actor.policy_input(None, low.cuda().repeat(m, 1), h, ref.cuda().repeat(m, 1))
    mean = actor.head(u).cpu().numpy().reshape(m, n, 6)
    features = u.cpu().numpy().reshape(m, n, 18)
    # Match online single-slot execution for the historical behavior check.
    # All counterfactual and GT rows keep the same batched numerical path.
    features[-1], mean[-1] = policy(actor, low, ref, poses_all[-1])
    np.testing.assert_allclose(features[-1], raw["actor_input"], atol=1e-4, rtol=1e-6)
    np.testing.assert_allclose(mean[-1], raw["pre"], atol=3e-5, rtol=1e-6)
    assert not (features[:, :, 6:] - features[-2, :, 6:]).any()
    plug = np.tanh(mean)
    tcp = raw["tcp_in_fixture"][:n].astype(float)
    rot = Rotation.from_rotvec(ref[:, 3:].numpy() * Task.carry_rad) * d.replay.rotation(tcp)
    arms = (rot.as_matrix() @ poses_all[:, :, :3, None])[..., 0]
    cmd = mapped(plug, arms)
    origin = tcp[:, :3] + ref[:, :3].numpy() * Task.carry_m
    targets = raw["tcp_target_F"]
    np.testing.assert_allclose(origin + cmd[-1, :, :3] * ACTION_M, targets[:, :3], atol=1e-7, rtol=0)
    assert (
        np.max(
            np.rad2deg(
                (
                    (Rotation.from_rotvec(cmd[-1, :, 3:] * ACTION_RAD) * rot)
                    * d.replay.rotation(targets).inv()
                ).magnitude()
            )
        )
        < 1e-4
    )
    mix = mapped(plug[:-2], arms[-2])
    result = dict(input18=norm(features[:-2] - features[-2]), lever=norm(arms[:-2] - arms[-2]) * 1e6)
    for label, x in (("plug", plug.astype(float)), ("tcp", cmd)):
        mat = Rotation.from_rotvec(x[:, :, 3:].reshape(-1, 3) * ACTION_RAD).as_matrix().reshape(m, n, 3, 3)
        for suffix, other, y in (
            ("", x[-2], mat[-2]),
            ("_change", x[base], mat[base]),
            ("_jitter", np.roll(x[:-2], 1, 1), np.roll(mat[:-2], 1, 1)),
        ):
            result[label + suffix] = norm(x[:-2, :, :3] - other[..., :3]) * ACTION_M * 1e6
            result[label + suffix + "_deg"] = r.old.angle(mat[:-2] @ y.swapaxes(-1, -2))
            if suffix == "_jitter":
                result[label + suffix][:, 0] = result[label + suffix + "_deg"][:, 0] = np.nan
    result["lever_tcp"] = norm(cmd[:-2, :, :3] - mix[:, :, :3]) * ACTION_M * 1e6
    return result, dict(actor_input=features, plug_cmd=plug, tcp_cmd=cmd)


def geometry(first, y, gt):
    from scipy.spatial.transform import Rotation

    rot, dp = r.old.compose(y, r.base.rot(first))
    p = dp + first[:3] * 1e6
    hand = r.base.pack(rot, p * 1e-6)
    # Keep the original first quaternion sign and avoid a round trip through a matrix.
    np.testing.assert_allclose(
        hand[:, 0, :3], np.broadcast_to(first[:3], hand[:, 0, :3].shape), atol=1e-15, rtol=0
    )
    np.testing.assert_allclose(abs(hand[:, 0, 3:] @ first[3:]), 1, atol=1e-12, rtol=0)
    hand[:, 0] = first
    dr = rot - r.base.rot(gt)
    shift = p - gt[:, :3] * 1e6
    angle = (
        Rotation.from_matrix((rot @ r.base.rot(gt).swapaxes(-1, -2)).reshape(-1, 3, 3))
        .as_rotvec(degrees=True)
        .reshape(y.shape[:2] + (3,))
    )
    grip = shift + dr[..., 2] * 39500
    data = dict(
        add=r.old.cad_error(dr, shift),
        dynamic=r.old.cad_error(dr - dr[:, :1], shift - shift[:, :1]),
        tip=norm(shift + dr @ r.base.edge().mean(0)),
        angle=norm(angle),
    )
    for keys, array in (("xyz", shift), (("gx", "gy", "gz"), grip), (("rx", "ry", "rz"), angle)):
        data.update({key: abs(array[..., j]) for j, key in enumerate(keys)})
    for tag, u, v in (("step", rot, p), ("error_step", dr, shift)):
        data[tag] = np.pad(
            r.old.cad_error(np.diff(u, axis=1), np.diff(v, axis=1)), ((0, 0), (1, 0)), constant_values=np.nan
        )
    return hand, dp, data


def stages(v):
    t0 = np.arange(len(v["x"]))

    def onset(flag):
        return np.flatnonzero(flag)[0] + 1 if flag.any() else len(t0)

    phase = np.where(
        t0 == 0,
        "first",
        np.where(
            t0 >= onset(v["inserted"]), "inserted", np.where(t0 >= onset(v["net"] > 0), "contact", "before")
        ),
    )
    return phase, np.digitize(abs(v["x"]), [50, 250, 750], right=True)


def evaluate(i, f, nets, enc, actor, renderer):
    data, ix, valid = spatial_inputs(i, enc)
    pred, changes = infer(nets, data, ix, valid)
    del data
    v, _, _, history = d.archived(i)
    n = len(ix)
    pred["H_real"] = history
    changes["H_real"] = [np.full(n, np.nan)] * 2
    tags = list(pred)
    y = np.stack(list(pred.values()))
    assert y.shape == (31, n, 6) and not y[:, 0].any()
    base = [tags.index(key[0] + "_real") for key in tags]
    gt = v["gt"]
    with np.load(X / "space" / d.NAMES[i]) as c:
        first = c["first"]
    hand, dp, stats = geometry(first, y, gt)
    np.testing.assert_array_equal(hand[:, 0], np.broadcast_to(first, (len(y), 7)))
    # Six-axis movement, CAD motion, effective stage, episode-local jitter.
    truth = r.old.target(v)[:, :6]
    u = truth * r.old.SCALE
    response = y * r.old.SCALE
    stats["static"] = np.where(np.r_[False, v["adj_add"] <= 1], stats["step"], np.nan)
    stats["gain"] = np.where(norm(u) > 50, (response * u).sum(-1) / np.maximum(norm(u) ** 2, 1), np.nan)
    stats["direction"] = np.where(norm(u) > 50, ((response * u).sum(-1) > norm(u)).astype(float), np.nan)
    stats["x_direction"] = np.where(
        abs(v["x"]) > 50, (dp[..., 0] * np.sign(v["x"]) > 1).astype(float), np.nan
    )
    stats["motion_change"] = norm(response - response[base])
    stats["motion_error"] = norm(response - u)
    stats["response"] = norm(response)
    stats["dynamic_change"] = stats["dynamic"] - stats["dynamic"][base]
    stats["tip_change"] = stats["tip"] - stats["tip"][base]
    stats["memory"], stats["difference"] = np.stack(list(changes.values())).transpose(1, 0, 2)
    phase, bins = stages(v)
    with np.load(d.replay.paths(t.ROWS[i])[0]) as a:
        raw = {
            k: a[k]
            for k in (
                "arm_q",
                "tcp_in_fixture",
                "opening_m",
                "previous_action",
                "reference_error",
                "online_pose",
                "actor_input",
                "pre",
                "tcp_target_F",
                "executed_tcp_action",
                "label_pose",
            )
        }
        np.testing.assert_array_equal(raw["previous_action"][1:], raw["executed_tcp_action"])
        np.testing.assert_array_equal(raw["label_pose"][:n], gt)
        ref, mask = [torch.from_numpy(a[k][:n]).cuda() for k in ("reference_m", "valid")]
        joints = a["joint_position_m"][:n]
    valid = torch.stack([renderer.contact_batch(hand[:, j], joints[j], ref[j], mask[j])[1] for j in range(n)])
    stats["illegal"] = (~valid.T).cpu().numpy()
    ctrl, cmd = control(actor, raw, hand, gt, base)
    stats.update(ctrl)
    # Preserve all raw proposals, including invalid predictions. No execution or fallback.
    np.savez(
        OUT / "part",
        fold=f,
        tags=tags,
        delta6=y,
        dp=dp,
        gt=gt,
        truth=truth,
        terminal=raw["label_pose"][-1],
        hand=hand,
        first=first,
        phase=phase,
        bins=bins,
        net=v["net"],
        inserted=v["inserted"],
        x_true=v["x"],
        metrics=list(stats),
        **stats,
        **cmd,
    )
    (OUT / "part.npz").replace(OUT / d.NAMES[i])


def flops(key):
    # Multiply-add = 2 FLOPs. Dense projections, convolutions and attention products.
    c, s, h = 128, 397, 30

    def cross(t):
        return 4 * c * c * s * (1 + t) + 4 * c * s * s * t + 4 * s * c * 256

    temporal = 8 * c * c * s * h + 4 * c * s * h * h + 4 * s * h * c * 256
    branch = {
        "A": 2 * cross(1),
        "B": 2 * cross(h),
        "C": 4 * c * c * 31 * s + 4 * s * c * 384,
        "D": temporal + 2 * c * c * s * (3 * h + 1) + 4 * c * s * h + 4 * s * c * 256,
        "E": temporal + cross(1),
    }
    return 2 * branch[key] + 2 * 50688 * 6


def profile(nets):
    i = d.ids(d.FOLDS[0], "val")[0]
    space = torch.from_numpy(np.load(X / "space" / (t.name(i) + ".npy"))).cuda()
    report = {}
    for k, (best, _) in nets.items():
        net, scale, unit, _ = best
        ix, mask = t.window(k, torch.tensor([29], device="cuda"))
        x = space[ix]
        anchor = t.delta(net.pair(space[None, :1], mask[:, -1:]))
        # Short history padding equivalence and two different valid lengths.
        for a in (1, 8):
            early, v = t.window(k, torch.tensor([a], device="cuda"))
            short = space[early]
            other = short.clone()
            other[~v] = space[-1]
            out = net.pair(short, v)
            torch.testing.assert_close(out, net.pair(other, v), atol=0, rtol=0)
            torch.testing.assert_close(
                out, net.pair(short[:, -a - 1 :], v[:, -a - 1 :]), atol=2e-5, rtol=1e-5
            )

        def run():
            return net.read(t.delta(net.pair(x, mask)), anchor, scale) * unit

        for _ in range(10):
            run()
        torch.cuda.synchronize()
        start = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(50):
            t0 = time.perf_counter()
            run()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        report[k] = dict(
            params=sum(p.numel() for p in net.parameters()),
            flops=flops(k),
            ms=float(np.median(ts)),
            p95=float(np.percentile(ts, 95)),
            bytes_peak=torch.cuda.max_memory_allocated() - start,
        )
    (X / "cost.json").write_text(json.dumps(report, indent=2))


def main():
    t.lock()
    assert all((X / f"{f}{k}" / "done.json").exists() for f in range(5) for k in t.ARCH)
    OUT.mkdir(exist_ok=True)
    with r.loop.gx.once.frozen_source() as (_, models0, renderer, _):
        for f, fold in enumerate(d.FOLDS):
            nets = models(f)
            if not f and not (X / "cost.json").exists():
                profile(nets)
            for i in sorted(range(len(t.ROWS)), key=lambda i: i not in d.LIDS):
                if t.ROWS[i]["seed"] not in fold["test"] or (OUT / d.NAMES[i]).exists():
                    continue
                start = time.perf_counter()
                evaluate(i, f, nets, models0["encoder"], models0["actor"], renderer)
                print("OOF", f, i, t.name(i), round(time.perf_counter() - start, 3), flush=True)


AXES = ["gx", "gy", "gz", "rx", "ry", "rz", "x", "y", "z"]
STAGES = ["first", "before", "contact", "inserted"]
SOURCES = "LAB"


def average(x, axis=0):
    count = np.isfinite(x).sum(axis)
    return np.divide(np.nansum(x, axis), count, out=np.full(count.shape, np.nan), where=count > 0)


def aggregate(i):
    meta = t.ROWS[i]
    with np.load(OUT / d.NAMES[i]) as archive:
        a = dict(archive)
    fold = int(a["fold"])
    assert meta["seed"] in d.FOLDS[fold]["test"]
    n = meta["steps"]
    tags = list(a["tags"])
    assert len(a["gt"]) == n
    np.testing.assert_array_equal(a["hand"][:, 0], np.broadcast_to(a["first"], (len(tags), 7)))
    if meta["arm"] == "L":
        with np.load(r.cont.OUT / "frames" / d.NAMES[i]) as z:
            np.testing.assert_allclose(a["first"], z["pred"][0, 0, 1], atol=1e-10, rtol=0)
        with np.load(r.cont.OUT / "motion" / d.NAMES[i]) as z:
            j = 2 * int(z["index"][1]) + 1
            h = tags.index("H_real")
            np.testing.assert_allclose(a["hand"][h], z["poses"][j], atol=1e-10, rtol=0)
            for k, old in (("add", "add"), ("tip", "tip"), ("dynamic", "dynamic_add")):
                np.testing.assert_allclose(a[k][h], z[old][j], atol=1e-5, rtol=0)
    assert not a["delta6"][:, 0].any() and not a["dynamic"][:, 0].any()
    for k in ("repeat", "shuffle"):
        for var in ("delta6", "tcp_cmd", "memory", "difference"):
            np.testing.assert_array_equal(a[var][tags.index("A_real")], a[var][tags.index("A_" + k)])
    signal = np.column_stack((a["truth"], (a["gt"][:, :3] - a["gt"][0, :3]) * 1e6))
    pred = np.concatenate((a["delta6"], a["dp"]), -1)
    scales = np.r_[r.old.SCALE, np.ones(3)]
    metrics = list(a["metrics"])
    values = np.stack([a[k] for k in metrics], -1)
    rows = []
    cases = []
    masks = {"all": np.ones(n, bool)}
    masks.update({s: a["phase"] == s for s in STAGES})
    masks.update({f"bin{j}": a["bins"] == j for j in range(4)})
    ident = dict(source=meta["arm"], fold=fold, seed=meta["seed"], offset=meta["group"])
    for stage, mask in masks.items():
        if not mask.any():
            continue
        block = average(values[:, mask], 1)
        u, w = signal[mask], pred[:, mask]
        sel = abs(u) * scales > np.r_[np.ones(6), 50, 1, 1]
        xc = u - u.mean(0)
        denom = (xc**2).sum(0)
        gains = np.divide(
            (w * xc).sum(1), denom, out=np.full((len(tags), 9), np.nan), where=sel.any(0) & (denom > 0)
        )
        dirs = average(np.where(sel, (w * np.sign(u) * scales > 1).astype(float), np.nan), 1)
        for j, tag in enumerate(tags):
            row = dict(
                ident, stage=stage, method=tag, n=int(mask.sum()), invalid=int(a["illegal"][j, mask].sum())
            )
            row.update(zip(metrics, block[j]))
            for suffix, array in (("gain", gains), ("direction", dirs), ("mae", abs(w - u).mean(1))):
                row.update(zip(["delta_" + k + "_" + suffix for k in AXES], array[j]))
            rows.append(row)
    if meta["reason"] == "grasp_slip":
        post = a["terminal"]
        g0 = a["gt"][0]
        angle = (d.replay.rotation(post) * d.replay.rotation(g0).inv()).as_rotvec(degrees=True)
        stop = (post[:3] - g0[:3]) * 1e6
        grip = stop + (r.base.rot(post) - r.base.rot(g0))[:, 2] * 39500
        for left in (30, 15, 5, 1):
            u = n - left
            for j, tag in enumerate(tags):
                row = dict(
                    ident,
                    method=tag,
                    left=left,
                    t=u,
                    stage=a["phase"][u],
                    net_after=a["net"][u],
                    last_net=a["net"][-1],
                    peak_net=a["net"].max(),
                    terminal_grip=norm(grip),
                    terminal_angle=norm(angle),
                )
                row.update(zip(metrics, values[j, u]))
                for prefix, b in (
                    ("true", signal[u]),
                    ("pred", pred[j, u]),
                    ("terminal", np.r_[grip, angle, stop]),
                ):
                    row.update(zip([prefix + "_" + ax for ax in AXES], b))
                    for key, z in (("grip", b[:3]), ("rotation", b[3:6]), ("origin", b[6:])):
                        row[prefix + "_" + key] = norm(z)
                for label, s in (("grip", slice(0, 3)), ("rot", slice(3, 6)), ("cad", slice(6, 9))):
                    vec = pred[j, u, s]
                    truth = signal[u, s]
                    row[label + "_cos"] = (
                        vec @ truth / (norm(vec) * norm(truth)) if norm(vec) * norm(truth) > 0 else np.nan
                    )
                cases.append(row)
    return rows, cases


def write(name, rows):
    import csv

    with (X / (name + ".csv")).open("w") as out:
        w = csv.DictWriter(out, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def group(rows, keys):
    from collections import defaultdict

    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for values, block in groups.items():
        yield dict(zip(keys, values)), block


def reduce_rows(rows, keys, metrics):
    result = []
    for k, block in group(rows, keys):
        data = average(np.array([[r[s] for s in metrics] for r in block]))
        record = dict(
            k,
            n=sum(v["n"] for v in block),
            invalid=sum(v["invalid"] for v in block),
            units=len(block),
            **dict(zip(metrics, data)),
        )
        result.append(record)
    return result


def contrasts(seeds):
    pairs = [(a + "_real", b + "_real") for a, b in t.PAIRS] + [(a + "_real", a + "_repeat") for a in t.ARCH]
    stats = []
    differences = []
    for key, block in group(seeds, ["source", "stage"]):
        if key["stage"] not in ("all", "contact"):
            continue
        by = {(v["method"], v["seed"]): v for v in block}
        ids = sorted({v["seed"] for v in block})
        n = len(ids)
        boots = np.random.default_rng(20261216).integers(n, size=(20000, n))
        for a, b in pairs:
            for metric in ("dynamic", "add", "tip", "input18", "tcp", "tcp_deg", "step", "angle"):
                diff = np.array([by[a, s][metric] - by[b, s][metric] for s in ids])
                assert np.isfinite(diff).all()
                tag = dict(key, left=a, right=b, metric=metric)
                differences.extend(dict(tag, seed=s, delta=v) for s, v in zip(ids, diff))
                lo, hi = np.percentile(diff[boots].mean(1), [2.5, 97.5])
                stats.append(
                    dict(
                        tag,
                        n=n,
                        mean=diff.mean(),
                        median=np.median(diff),
                        lo=lo,
                        hi=hi,
                        lower=(diff < 0).sum(),
                        tied=(diff == 0).sum(),
                        higher=(diff > 0).sum(),
                    )
                )
    write("paired", stats)
    write("differences", differences)
    return stats


def numerical_check(i):
    """Quantify counterfactual batch vs historical single-slot execution on shared poses."""
    result = []
    with np.load(OUT / d.NAMES[i]) as a:
        refs = [("GT", -2, d.OUT / "commands")]
        if i in d.LIDS:
            refs.append(("H", list(a["tags"]).index("H_real"), r.cont.OUT / "motion"))
        for tag, ix, path in refs:
            with np.load(path / d.NAMES[i]) as prior:
                j = list(prior["methods"]).index("44") if tag == "GT" else 2 * int(prior["index"][1]) + 1
                row = dict(trajectory=t.name(i), reference=tag, n=len(a["gt"]))
                for new, old in (
                    ("actor_input", "inputs"),
                    ("plug_cmd", "plug_action"),
                    ("tcp_cmd", "tcp_action"),
                ):
                    change = a[new][ix] - prior[old][j]
                    assert np.isfinite(change).all()
                    row[new] = np.max(abs(change))
                    if new == "tcp_cmd":
                        um = norm(change[:, :3]) * 800
                        row.update(mean_um=um.mean(), max_um=um.max())
                result.append(row)
    return result


def report():
    rows = []
    slips = []
    for i in range(len(t.ROWS)):
        block, cases = aggregate(i)
        rows.extend(block)
        slips.extend(cases)
    assert len(slips) == 3 * 4 * 31
    keys = ["source", "stage", "method"]
    metrics = list(rows[0])[list(rows[0]).index("invalid") + 1 :]
    seeds = reduce_rows(rows, keys + ["fold", "seed"], metrics)
    folds = reduce_rows(seeds, keys + ["fold"], metrics)
    means = reduce_rows(seeds, keys, metrics)
    assert sum(v["n"] for v in means if v["stage"] == "all" and v["method"] == "A_real") == 66007
    for file, records in zip(
        ("trajectories", "slips", "seeds", "folds", "summary"), (rows, slips, seeds, folds, means)
    ):
        write(file, records)
    write("numeric", [row for i in range(len(t.ROWS)) for row in numerical_check(i)])
    paired = contrasts(seeds)
    curves = []
    for f in range(5):
        for k in t.ARCH:
            data = json.loads((X / f"{f}{k}/done.json").read_text())
            best = min((j["validation"], j["epoch"]) for j in data if j["validation"] is not None)[1]
            curves.extend(dict(key=k, fold=f, best=best, **v) for v in data)
    write("training", curves)
    plot(means, paired, curves, slips)
    print("SUMMARY", len(rows), len(seeds), len(slips), len(paired), flush=True)


def plot(means, paired, curves, slips):
    from pathlib import Path
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest = Path(__file__).resolve().parents[1] / "assets" / X.name
    dest.mkdir(parents=True, exist_ok=True)
    label = ["A  Single", "B  Global", "C  Conv", "D  Causal", "E  Factorized", "H  Archived"]
    colors = ["#687586", "#245798", "#078369", "#b56215", "#803e89", "#354248"]
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

    def save(fig, stem, title):
        fig.suptitle(title, fontsize=15, fontweight="bold")
        fig.tight_layout(pad=1.35)
        fig.savefig(dest / (stem + ".png"), dpi=170, bbox_inches="tight")
        plt.close(fig)

    def line(ax, x, y, j):
        ax.plot(x, y, "o-", color=colors[j], label=label[j], lw=1.6, ms=4)

    info = {(v["source"], v["stage"], v["method"]): v for v in means}
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8))
    for j, k in enumerate(t.ARCH):
        for ax, metric, title in zip(
            axes[0], ("mse", "validation"), ("Training MSE (normalized)", "Validation MAE (equivalent µm)")
        ):
            values = {
                a: [v[metric] for v in curves if v["epoch"] == a and v["key"] == k and v[metric] is not None]
                for a in range(1, t.EPOCHS + 1)
            }
            x = [e for e in values if values[e]]
            line(ax, x, [np.mean(values[e]) for e in x], j)
            ax.set(xticks=x, title=title, xlabel="Epoch")
    axes[0, 0].legend(fontsize=8)
    for ax, stage, title in zip(
        axes[1], ("all", "contact"), ("All pre-action states", "Contact to first insertion")
    ):
        for j, k in enumerate(t.ARCH + "H"):
            x = np.arange(3) + (j - 2.5) * 0.14

            def val(mode):
                return [info[s, stage, k + "_" + mode]["dynamic"] for s in SOURCES]

            ax.bar(x, val("real"), 0.135, color=colors[j], label=label[j])
            if k != "H":
                ax.scatter(x, val("final"), marker="_", s=90, color="black", zorder=3)
        ax.set(
            xticks=range(3),
            xticklabels=list(SOURCES),
            ylabel="Dynamic ADD (µm)",
            title=title,
            xlabel="Control source",
        )
    axes[1, 1].legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(-0.05, -0.28))
    save(fig, "screen", "Temporal screening   /   bars show validation selection, ticks show final epoch")
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
    for ax, stage in zip(axes, ("all", "contact")):
        data = [v for v in paired if v["source"] == "L" and v["stage"] == stage and v["metric"] == "dynamic"]
        ax.axvline(0, color="#737980", lw=1, ls="--")
        for j, v in enumerate(data):
            color = colors[t.ARCH.index(v["left"][0])]
            ax.hlines(-j, v["lo"], v["hi"], color=color, lw=2)
            ax.scatter(v["mean"], -j, color=color, s=28)
        names = [
            v["left"][0]
            + " − "
            + (v["right"][0] if "repeat" not in v["right"] else "repeat " + v["right"][0])
            for v in data
        ]
        ax.set(
            yticks=-np.arange(len(data)),
            yticklabels=names,
            xlabel="Δ dynamic ADD (µm)    ← lower",
            title="All" if stage == "all" else "Contact to first inserted",
        )
        ax.axhline(-7.5, color="#b7bec4", lw=1)
    save(fig, "pairs", "L source   /   seed-paired means and 95% bootstrap intervals")
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    for ax, metric, title in zip(
        axes.flat,
        ("memory", "difference", "dynamic_change", "tcp_change"),
        (
            "Relative observation Memory",
            "Relative difference Memory",
            "Δ dynamic ADD (µm)",
            "TCP translation change (µm)",
        ),
    ):
        for j, k in enumerate(t.ARCH):
            y = [info["L", "contact", k + "_" + s][metric] for s in t.TESTS[1:]]
            ax.bar(np.arange(4) + (j - 2) * 0.16, y, 0.155, color=colors[j], label=label[j])
        ax.set(xticks=range(4), xticklabels=["Repeat", "Shuffle", "First RGB", "First state"], title=title)
        ax.axhline(0, color="#394858", lw=0.8)
    axes[-1, -1].legend(ncol=5, bbox_to_anchor=(-0.12, -0.18), loc="upper center", fontsize=9)
    save(fig, "inputs", "L source   /   fixed-weight interventions during contact relative to true history")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    for col, seed in enumerate(sorted(d.replay.SLIPS)):
        for row, metric in enumerate(("grip", "rotation")):
            ax = axes[row, col]
            for j, k in enumerate(t.ARCH):
                v = [s for s in slips if int(s["seed"]) == seed and s["method"] == k + "_real"]
                if j == 0:
                    ax.plot(range(4), [a["true_" + metric] for a in v], "k--", label="GT")
                line(ax, range(4), [a["pred_" + metric] for a in v], j)
            ax.set(
                xticks=range(4),
                xticklabels=["30", "15", "5", "1"],
                title=f"{seed}   /   {d.replay.SLIPS[seed]}" if row == 0 else None,
            )
            if col == 0:
                ax.set_ylabel("Grip shift (µm)" if row == 0 else "Rotation (°)")
            if row:
                ax.set_xlabel("Actions to stop")
    axes[-1, 1].legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.23), fontsize=9)
    save(fig, "slips", "Three held-out failures   /   pre-action estimates only, non-uniform time axis")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("evaluate", "report"))
    stage = parser.parse_args().stage
    if stage == "evaluate":
        r.old.kit(main)
    else:
        report()
