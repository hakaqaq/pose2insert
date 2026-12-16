"""Offline attribution of frozen hand pose estimates; no environment or rollout."""

import argparse
import csv
import json
import time

import numpy as np
import torch

import grasp_dynamic_pose as old

loop, replay = old.loop, old.replay
OUT = loop.ROOT / "grasp-dynamic-pose-attribution-v1"
TRAIN = old.TRAIN
SPEC = old.config()
ROWS = SPEC["rows"]
NAMES = [replay.paths(k)[1] for k in ROWS]
LIDS = [i for i, k in enumerate(ROWS) if k["arm"] == "L"]
FOLDS = SPEC["folds"]


def save(tag, rows):
    with (OUT / (tag + ".csv")).open("w") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def tensor(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.double)


def ids(fold, part):
    return [i for i in LIDS if ROWS[i]["seed"] in fold[part]]


def feature(i, tag):
    rel = "features/" + NAMES[i][:-4] + "/" + tag + ".npy"
    src = old.OUT / rel
    return np.load(src if src.exists() else OUT / rel, mmap_mode="c")


def weights(train):
    p = old.balanced([ROWS[i] for i in train])
    wt = tensor(np.repeat(p / len(TRAIN), len(TRAIN)))
    return wt, (wt * SPEC["total_weight"]).sqrt()


def train_matrix(xs, wt, mult):
    a = tensor(np.concatenate(xs))
    scale = (wt @ a.square().sum(1)).sqrt()
    assert scale > 0
    return a.mul_((mult / scale)[:, None]), scale


def ridge(gram, y):
    return torch.cat(
        [
            torch.linalg.solve(gram + torch.eye(len(y), device="cuda", dtype=torch.double) * lam, y)
            for lam in SPEC["grid"]
        ],
        1,
    )


def truth(i):
    with np.load(replay.OUT / "motion" / NAMES[i]) as v:
        return np.column_stack([old.target(v), v["y"], v["z"]])


def lock():
    assert loop.digest(loop.SOURCE) == SPEC["sha256"]
    assert len(ROWS) == 261 and sum(k["steps"] for k in ROWS) == 66007
    OUT.mkdir(exist_ok=True)
    for sub in ("features", "weights", "oof", "geometry", "commands"):
        (OUT / sub).mkdir(exist_ok=True)
    spec = dict(
        SPEC,
        cache=str(old.OUT),
        baseline=loop.digest(old.OUT / "manifest.json"),
        primary="source L absolute ADD and insertion keypoint, seed balanced",
        Q="lags 29 15 5 1 0 clipped to t including lag code; repeated frame 0",
        P="default_rng([20261217,manifest row]).random((n,4)).argsort(1)",
        normalized="sum independent training-normalized kernels / number of blocks",
    )
    (OUT / "manifest.json").write_text(json.dumps(spec, indent=2))
    checks = []
    for f, fold in enumerate(FOLDS):
        tr = ids(fold, "train")
        wt, mult = weights(tr)
        a, s = train_matrix([feature(i, "current_J")[TRAIN] for i in tr], wt, mult)
        gram = a @ a.T
        y = tensor(np.concatenate([truth(i)[TRAIN, :6] for i in tr])) * mult[:, None]
        # Identical blocks collapse to the sum of their raw-feature coefficients.
        coefs = []
        for k in (1, 2, 5):
            dual = ridge(sum([gram] * k) / k, y)
            coefs.append(sum([a.T @ dual / s / k] * k))
        with np.load(old.OUT / "weights" / f"{f}_J.npz") as w:
            idx = SPEC["grid"].index(float(w["lam"]))
        dif = np.zeros(3)
        for i in ids(fold, "test"):
            x = tensor(feature(i, "current_J"))
            pred = [x @ c for c in coefs]
            ref = np.load(old.OUT / "oof" / NAMES[i])["J"]
            dif = np.maximum(
                dif,
                [float((pred[0] - p).abs().max()) for p in pred[1:]]
                + [np.abs(pred[0].cpu().numpy()[:, idx * 6 : idx * 6 + 6] - ref).max()],
            )
        print("equivalence", f, dif, flush=True)
        assert dif.max() < 1e-5
        checks.append({"fold": f, "Jx2": dif[0], "Jx5": dif[1], "archived": dif[2]})
    save("equivalence", checks)


@torch.no_grad()
def extract():
    from pose_while_inserting.first_frame_pose import Config, Encoder

    assert (OUT / "equivalence.csv").exists()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = Config(**json.loads((old.sel.s.prev.OUT / "manifest.json").read_text())["config"])
    assert cfg.history == 30
    state = torch.load(loop.SOURCE, map_location="cpu", weights_only=False)["encoder"]
    models = {}
    for key in old.ENC:
        if key != "current":
            torch.manual_seed(int(key[-2:]))
        enc = Encoder(cfg).eval().requires_grad_(False)
        if key == "current":
            enc.load_state_dict(state)
        models[key] = (enc.cuda(), {k: v.clone() for k, v in enc.state_dict().items()})
    start = time.monotonic()
    for i, k in enumerate(ROWS):
        name = NAMES[i]
        dst = OUT / "features" / name[:-4]
        if (dst / "done").exists():
            continue
        dst.mkdir(exist_ok=True)
        with np.load(old.OUT / "context" / name) as a:
            real, ref, low = [torch.from_numpy(a[key]).cuda() for key in ("real", "prior", "low")]
        n = len(low)
        assert n == k["steps"]
        for key, (net, _) in models.items():

            def tok(im, u, net=net):
                return torch.cat([net.frame_tokens(x, b) for x, b in zip(im.split(64), u.split(64))])

            def cache(tag, u, v, n=n, key=key, i=i, dst=dst):
                diff = (u[:, :396] - v[:, :396]).flatten(1)
                a = (diff - diff[:1]).cpu().numpy()
                assert a.shape == (n, 50688) and np.isfinite(a).all()
                if tag in ("J", "D") and key == "current":
                    np.testing.assert_array_equal(a, feature(i, key + "_" + tag))
                else:
                    np.save(dst / (key + "_" + tag), a)

            obs, prior = tok(real, low), tok(ref, low)
            cache("J", obs, prior)
            if key != "current":
                continue
            cache("J_rgb0", tok(real[:1].expand_as(real), low), prior)
            fixed = low[:1].expand_as(low)
            cache("J_low0", tok(real, fixed), tok(ref, fixed))

            def sequence(tokens, short, net=net, n=n):
                parts = [[], [], []]
                hooks = []
                if not short:
                    for j, layer in enumerate(net.temporal):
                        assert layer.self_attn is None
                        hooks.append(
                            layer.ff.register_forward_pre_hook(
                                lambda m, args, j=j: parts[j].append(args[0][:, :396])
                            )
                        )
                for t in [*range(29), *range(29, n, 16)]:
                    b = 1 if t < 29 else min(16, n - t)
                    lag = (
                        torch.tensor([29, 15, 5, 1, 0], device="cuda").clamp(max=t)
                        if short
                        else torch.arange(min(t, 29), -1, -1, device="cuda")
                    )
                    ix = torch.arange(t, t + b, device="cuda")[:, None] - lag
                    parts[-1].append(net.history_memory(tokens[ix], lag)[0][:, :396])
                for h in hooks:
                    h.remove()
                return [torch.cat(v) for v in parts if v]

            for short, tags in [(False, ["S2", "S4", "D"]), (True, ["Q"])]:
                for tag, u, v in zip(tags, sequence(obs, short), sequence(prior, short), strict=True):
                    cache(tag, u, v)
        (dst / "done").touch()
        print(i, name, round(time.monotonic() - start, 2), flush=True)
    for net, snap in models.values():
        assert not net.training and all(not x.requires_grad and x.grad is None for x in net.parameters())
        for key, v in net.state_dict().items():
            assert torch.equal(v, snap[key])
    (OUT / "encoded").touch()


def inputs(i, source):
    if source == "layers":
        return {tag: [feature(i, "current_" + tag)] for tag in ("S2", "S4", "Q")}
    if source == "direct":
        return {"XYZ_" + tag: [feature(i, "current_" + tag)] for tag in "CD"}
    suffix = "_" + source if source in ("low0", "rgb0") else ""
    enc = "current" if suffix else source
    j = feature(i, enc + "_J" + suffix)
    d = feature(i, enc + "_D" + suffix)
    table = {"K": [j], "L": [j], "M": [j, d]}
    if source != "current":
        table["J"] = [j]
    else:
        table.update(N=[j, feature(i, "current_C")], P=[j])
    for lag in (1, 5, 15, 29):
        table["K"].append((j, lag, False))
        table["L"].append((j, lag, True))
    if "P" in table:
        loc = np.random.default_rng([20261217, i]).random((len(j), 4)).argsort(1)
        shuffled = np.array([1, 5, 15, 29])[loc]
        for lag in shuffled.T:
            table["P"].append((j, lag, False))
    return {old.label(enc, t) + suffix: v for t, v in table.items()}


def block(x, ts=slice(None)):
    if isinstance(x, tuple) and isinstance(x[1], np.ndarray):
        a, lag, _ = x
        return a[(np.arange(len(a))[ts] - lag[ts]).clip(min=0)]
    return old.block_at(x, ts)


def fit_head(f, source, tag, inputs_by_id, labels, log):
    tr, va = [ids(FOLDS[f], part) for part in ("train", "val")]
    wt, mult = weights(tr)
    k = len(inputs_by_id[tr[0]][tag])
    blocks = []
    scales = []
    for j in range(k):
        a, s = train_matrix([block(inputs_by_id[i][tag][j], TRAIN) for i in tr], wt, mult)
        blocks.append(a)
        scales.append(s.item())
    gram = sum(a @ a.T for a in blocks)
    direct = source == "direct"
    sl = slice(6, 9) if direct else slice(0, 6)
    y = tensor(np.concatenate([labels[i][TRAIN, sl] for i in tr]))
    models = {}
    for count in [1, k] if tag == "P" else [k]:
        key = "raw_P" if count == 1 and tag == "P" else tag
        dual = ridge(gram / count, y * mult[:, None])
        matrix = [a.T @ dual / (s * count) for a, s in zip(blocks, scales)]
        scores = np.zeros((len(SPEC["grid"]), y.shape[1]))
        for i, p in zip(va, old.balanced([ROWS[i] for i in va])):
            pred = sum(tensor(block(x)) @ w for x, w in zip(inputs_by_id[i][tag], matrix)).view(
                len(labels[i]), len(scores), -1
            )
            scores += p * (pred - tensor(labels[i][:, sl])[:, None]).abs().mean(0).cpu().numpy()
        assert np.isfinite(scores).all()
        metric = (scores * (1 if direct else old.SCALE)).mean(1)
        idx = min(range(len(scores)), key=lambda j: (metric[j], -SPEC["grid"][j]))
        for j, lam in enumerate(SPEC["grid"]):
            log.append(
                {
                    "method": key,
                    "fold": f,
                    "divisor": count,
                    "lam": lam,
                    "score": metric[j],
                    "per_axis": scores[j].tolist(),
                    "selected": j == idx,
                    "scales": scales,
                }
            )
        models[key] = [a.view(len(a), len(scores), -1)[:, idx].clone().contiguous() for a in matrix]
        np.savez(
            OUT / "weights" / f"{f}_{key}",
            coef_blocks=torch.stack(models[key]).cpu().numpy(),
            scales=scales,
            divisor=count,
            lam=SPEC["grid"][idx],
        )
    return models


@torch.no_grad()
def fit():
    assert (OUT / "encoded").exists()
    labels = {i: truth(i) for i in LIDS}
    start = time.monotonic()
    for source in ["layers", "current", "direct", "rgb0", "low0", *old.ENC[1:]]:
        dest = OUT / "oof" / source
        if (dest / "done").exists():
            continue
        dest.mkdir(exist_ok=True)
        data = {i: inputs(i, source) for i in LIDS}
        heads = {}
        log = []
        for f in range(5):
            heads[f] = {tag: fit_head(f, source, tag, data, labels, log) for tag in data[LIDS[0]]}
            print(source, f, round(time.monotonic() - start, 1), flush=True)
        save("validation_" + source, log)
        for i, k in enumerate(ROWS):
            (f,) = [j for j, fold in enumerate(FOLDS) if k["seed"] in fold["test"]]
            obs = data[i] if i in data else inputs(i, source)
            out = {}
            for tag, models in heads[f].items():
                for key, w in models.items():
                    a = sum(tensor(block(x)) @ m for x, m in zip(obs[tag], w)).cpu().numpy()
                    assert (a[0] == 0).all() and np.isfinite(a).all()
                    out[key] = a
            np.savez(dest / NAMES[i], **out)
        (dest / "done").touch()
        del heads, data
        print("OOF", source, round(time.monotonic() - start, 1), flush=True)


def archived(i):
    name = NAMES[i]
    with (
        np.load(replay.OUT / "motion" / name) as a,
        np.load(old.OUT / "oof" / name) as b,
        np.load(replay.OUT / "pred" / name) as pred,
    ):
        assert ROWS[i]["seed"] in FOLDS[int(b["fold"])]["test"]
        p = np.array(SPEC["prior"])
        p[0] += pred["u"][0, 0] * 1e-6
        return dict(a), p, b["C"], b["D"]


def stages(v):
    t = np.arange(len(v["x"]))
    masks = {
        "all": t >= 0,
        "first": t == 0,
        "early": t < 30,
        "last": t == t[-1],
        "peak": abs(t - np.argmax(v["net"])) <= 5,
    }
    inserted = np.flatnonzero(v["inserted"])
    if len(inserted):
        masks["before"] = t <= inserted[0]
        masks["after"] = t > inserted[0]
    bins = np.digitize(abs(v["x"]), [50, 250, 750], right=True)
    masks.update({f"bin{j}": bins == j for j in range(4)})
    return {s: m for s, m in masks.items() if m.any()}


def summarize(k, v, tags, stats, limited=False):
    for stage, mask in stages(v).items():
        z = {field: a[:, mask].mean(1) for field, a in stats.items()}
        for j, tag in enumerate(tags):
            if limited and stage != "all" and len(tag) > 2:
                continue
            yield dict(
                replay.meta(k),
                method=tag,
                stage=stage,
                frames=int(mask.sum()),
                **{key: vals[j] for key, vals in z.items()},
            )


def norm(x):
    return np.linalg.norm(x, axis=-1)


def starts(p, gt):
    from scipy.spatial.transform import Rotation

    a, b = replay.rotation(p).as_matrix(), replay.rotation(gt).as_matrix()
    x = p[:3] * 1e6
    y = gt[:3] * 1e6
    result = {"1": (x, a), "2": (np.r_[y[0], x[1:]], a), "3": (np.r_[x[0], y[1:]], b), "4": (y, b)}
    rv = Rotation.from_matrix(b @ a.T).as_rotvec()
    for j, axis in enumerate(("Y", "Z", "Rx", "Ry", "Rz")):
        for mode, mask in [("only", np.eye(5)[j]), ("except", 1 - np.eye(5)[j])]:
            t = x + np.r_[0, mask[:2]] * (y - x)
            result[mode + axis] = (t, Rotation.from_rotvec(rv * mask[2:]).as_matrix() @ a)
    return result


def point_terms(a, b, cad):
    # Affine errors for identical material points. Compute the two changes independently.
    init = a[:, :1] - b[:1]
    motion = (a - a[:, :1]) - (b - b[:1])
    absolute = a - b
    np.testing.assert_allclose(init + motion, absolute, atol=1e-9)
    n, t = a.shape[:2]

    def values(d):
        z = tensor(d.reshape(-1, 3, 4))
        return torch.cat([((u.transpose(1, 2) @ u).reshape(-1, 16) @ cad) for u in z.split(512)])

    # Dot products at every point via homogeneous products, double precision.
    results = []
    init_sq = values(init)
    for j in range(n):
        m = values(motion[j]).clamp_min_(0)
        x = values(absolute[j]).clamp_min_(0)
        y = init_sq[j].clamp_min(0)
        cross = 2 * ((tensor(init[j]).mT @ tensor(motion[j])).reshape(-1, 16) @ cad)
        err = (x - y - m - cross).abs().amax(1)
        dot = cross.mean(1)
        scale = 2 * (y.mean() * m.mean(1)).sqrt()
        results.append(
            torch.stack(
                [
                    x.sqrt().mean(1),
                    m.sqrt().mean(1),
                    x.mean(1),
                    y.mean().expand(t),
                    m.mean(1),
                    dot,
                    torch.where(scale > 1e-8, dot / scale, 0),
                    (cross < -1e-7).sum(1),
                    (cross > 1e-7).sum(1),
                    (dot < -1e-7).double(),
                    (dot > 1e-7).double(),
                    err,
                ],
                1,
            )
        )
    fields = [
        "add",
        "dynamic_add",
        "sq",
        "init_sq",
        "motion_sq",
        "cross",
        "cosine",
        "opposing_points",
        "aligned_points",
        "opposing",
        "aligned",
        "closure",
    ]
    out = dict(zip(fields, torch.stack(results).cpu().numpy().transpose(2, 0, 1)))
    assert out["closure"].max() < 1e-5, out["closure"].max()
    return out


def geometry():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "source/pose_while_inserting/pose_while_inserting/data"
    edge = np.load(root / "00015_capture.npz")["edge_points_P"] * 1e6
    dz = np.linspace(-0.5, 0.5, 4) * 0.5e6
    pts = np.column_stack([loop.gx.base.surface() * 1000, np.ones(16384)])
    cad = tensor((pts[:, :, None] * pts[:, None]).reshape(-1, 16).T.copy())
    rows = []
    for i, k in enumerate(ROWS):
        src, name = replay.paths(k)
        dest = OUT / "geometry" / name
        v, h, c, d = archived(i)
        if dest.exists():
            with np.load(dest) as data:
                tags = list(data["methods"])
                stats = {key: data[key] for key in data if key not in ("methods", "hand")}
        else:
            from scipy.spatial.transform import Rotation

            gt = v["gt"]
            n = len(gt)
            R = replay.rotation(gt).as_matrix()
            xyz = gt[:, :3] * 1e6
            with np.load(src) as f:
                fixture = replay.rotation(f["tcp_in_fixture"][:n]).as_matrix()
            motions = np.stack([np.zeros_like(c), c, d, old.target(v)[:, :6]])
            tags = []
            rot = []
            pos = []
            lever = []
            exact = old.compose(motions, R[0])[1]
            for tag, (p, r) in starts(h, gt[0]).items():
                rr, dp = old.compose(motions, r)
                for j in range(4) if len(tag) == 1 else [2]:
                    tags.append(tag + str(j + 1))
                    rot.append(rr[j])
                    pos.append(p + dp[j])
                    lever.append(norm(dp[j] - exact[j]))
            rot, pos = np.stack(rot), np.stack(pos)
            np.testing.assert_allclose(rot[15], R, atol=1e-12)
            np.testing.assert_allclose(pos[15], xyz, atol=1e-7)
            stats = point_terms(
                np.concatenate([rot, pos[..., None]], -1), np.concatenate([R, xyz[..., None]], -1), cad
            )
            dr = rot - R
            shift = pos - xyz
            delta = (fixture @ shift[..., None])[..., 0]
            keys = norm(shift[:, :, None, :] + dz[:, None] * dr[:, :, None, :, 2])
            tip = norm(shift + dr @ edge.mean(0))
            grip = shift + dr[..., 2] * old.R
            stats.update(
                keypoints=keys.mean(-1),
                lower_key=keys[..., 0],
                tip=tip,
                edge=norm((dr @ edge.T).swapaxes(-2, -1) + shift[:, :, None, :]).mean(-1),
                lateral=norm(delta[..., :2]),
                axial=abs(delta[..., 2]),
                rotation=old.angle(rot @ R.transpose(0, 2, 1)),
                dynamic_x=abs(shift[:, :, 0] - shift[:, :1, 0]),
                lever=np.stack(lever),
            )
            for j, axis in enumerate("xyz"):
                stats[axis] = abs(shift[..., j])
                stats["g" + axis] = abs(grip[..., j])
            with np.load(old.OUT / "curves" / name) as prev:
                for j, tag in enumerate("ACD"):
                    ix = list(prev["methods"]).index(tag)
                    for key in ("add", "dynamic_add"):
                        np.testing.assert_allclose(stats[key][j], prev[key][ix], atol=1e-5)
            q = Rotation.from_matrix(rot[:16].reshape(-1, 3, 3)).as_quat().reshape(16, n, 4)
            hand = np.concatenate([pos[:16] * 1e-6, q[..., [3, 0, 1, 2]]], -1)
            hand[15] = gt
            np.savez(dest, methods=tags, hand=hand, **stats)
        rows.extend(summarize(k, v, tags, stats, True))
        if i % 10 == 0:
            print("geometry", i, flush=True)
    save("geometry", rows)


CONTROL = ["11", "12", "13", "14", "41", "43", "44"]


def commands(actor, src, hand):
    from frozen_pose_source import policy, poses
    from pose_while_inserting.plug_action import ACTION_M, ACTION_RAD, plug_to_tcp
    from pose_while_inserting.ppo_env import Task
    from scipy.spatial.transform import Rotation

    assert (Task.num_keypoints, Task.keypoint_scale) == (4, 0.5)
    m, n = hand.shape[:2]
    with np.load(src) as a:
        low, ref = poses(a)
        tcp = a["tcp_in_fixture"][:n].astype(float)
        np.testing.assert_array_equal(a["previous_action"][1:], a["executed_tcp_action"])
        archived = a["online_pose"][:n]
        labels = a["actor_input"]
        pre = a["pre"]
        targets = a["tcp_target_F"]
    all_hands = np.concatenate([hand, archived[None]]).astype(np.float32)
    features, means = policy(
        actor, low[:n].repeat(m + 1, 1), ref[:n].repeat(m + 1, 1), all_hands.reshape(-1, 7)
    )
    features = features.reshape(m + 1, n, 18)
    means = means.reshape(m + 1, n, 6)
    errors = [np.max(abs(means[-1] - pre)), np.max(abs(features[-1] - labels))]
    np.testing.assert_allclose(means[-1], pre, atol=3e-5, rtol=1e-6)
    np.testing.assert_allclose(features[-1], labels, atol=1e-4, rtol=1e-6)
    acts = np.tanh(means)
    base = Rotation.from_rotvec(ref[:n, 3:].numpy() * Task.carry_rad) * replay.rotation(tcp)
    origin = tcp[:, :3] + ref[:n, :3].numpy() * Task.carry_m
    arms = (base.as_matrix() @ all_hands[:, :, :3, None])[..., 0]

    def mapped(a, r):
        return (
            np.array([plug_to_tcp(x, y)[0] for x, y in zip(a.reshape(-1, 6), r.reshape(-1, 3))])
            .reshape(a.shape)
            .astype(float)
        )

    tcp_cmd = mapped(acts, arms)
    xyz = origin + tcp_cmd[:, :, :3] * ACTION_M
    errors.append(np.max(abs(xyz[-1] - targets[:, :3])) * 1e6)
    np.testing.assert_allclose(xyz[-1], targets[:, :3], atol=1e-7, rtol=0)

    def matrices(cmd):
        return (
            Rotation.from_rotvec(ACTION_RAD * cmd[:, :, 3:].reshape(-1, 3))
            .as_matrix()
            .reshape(*cmd.shape[:2], 3, 3)
        )

    target_R = matrices(tcp_cmd) @ base.as_matrix()
    errors.append(old.angle(target_R[-1] @ replay.rotation(targets).as_matrix().transpose(0, 2, 1)).max())
    assert errors[-1] < 1e-4
    cmd = tcp_cmd[:m]
    # Vary the policy input with a GT lever, then vary the lever for the same command.
    mixed = mapped(acts[:m], np.broadcast_to(arms[m - 1], arms[:m].shape))
    x = features[:m] - features[m - 1]
    prev = np.maximum(0, np.arange(n) - 1)

    def rot_dist(a, b):
        return old.angle(matrices(a) @ matrices(b).swapaxes(-1, -2))

    def dist(a, b):
        return norm(a[:, :, :3] - b[..., :3]) * ACTION_M * 1e6

    plug = acts[:m].astype(float)
    stats = {
        "input6": norm(x[:, :, :6]),
        "input18": norm(x),
        "plug": dist(plug, plug[-1:]),
        "plug_deg": rot_dist(plug, plug[-1:]),
        "tcp": dist(cmd, cmd[-1:]),
        "tcp_deg": rot_dist(cmd, cmd[-1:]),
        "policy_tcp": dist(mixed, cmd[-1:]),
        "lever_tcp": dist(cmd, mixed),
        "policy_deg": rot_dist(mixed, cmd[-1:]),
        "lever_deg": rot_dist(cmd, mixed),
        "jitter": dist(cmd, cmd[:, prev]),
        "jitter_deg": rot_dist(cmd, cmd[:, prev]),
        "plug_jitter": dist(plug, plug[:, prev]),
        "plug_jitter_deg": rot_dist(plug, plug[:, prev]),
    }
    assert not x[:, :, 6:].any()
    np.testing.assert_allclose(stats["input6"], stats["input18"], rtol=3e-7)
    return stats, {
        "inputs": features[:m],
        "plug_action": plug,
        "tcp_action": cmd,
        "mixed": mixed,
        "xyz": xyz[:m],
        "rotation": target_R[:m],
        "check": errors,
    }


@torch.no_grad()
def actor():
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    checks = []
    with loop.gx.once.frozen_source() as (_, models, _, _):
        for i, k in enumerate(ROWS):
            src, name = replay.paths(k)
            path = OUT / "commands" / name
            if path.exists():
                with np.load(path) as a:
                    stats = {key: a[key] for key in a["metrics"]}
                    check = a["check"]
            else:
                with np.load(OUT / "geometry" / name) as geo:
                    hand = geo["hand"][[list(geo["methods"]).index(tag) for tag in CONTROL]]
                stats, data = commands(models["actor"], src, hand)
                check = data["check"]
                np.savez(path, methods=CONTROL, metrics=list(stats), **stats, **data)
            checks.append(dict(replay.meta(k), **dict(zip(["mean", "input", "tcp_um", "tcp_deg"], check))))
            with np.load(replay.OUT / "motion" / name) as v:
                for r in summarize(k, v, CONTROL, stats):
                    mask = stages(v)[r["stage"]]
                    if mask[0]:
                        for field in stats:
                            if "jitter" in field:
                                r[field] = (
                                    r[field] * mask.sum() / (mask.sum() - 1) if mask.sum() > 1 else np.nan
                                )
                    rows.append(r)
            if i % 10 == 0:
                print("actor", i, check, flush=True)
    save("commands", rows)
    save("replay_check", checks)


def coverage():
    samples = []
    bounds = []
    axes = ["gx", "gy", "gz", "rx", "ry", "rz"]
    fields = axes + ["step_" + s for s in axes] + ["load"]
    for i, k in enumerate(ROWS):
        if k["reason"] != "grasp_slip":
            continue
        (f,) = [j for j, fold in enumerate(FOLDS) if k["seed"] in fold["test"]]
        train = ids(FOLDS[f], "train")

        def labels(j, ix):
            v = truth(j)[:, :6]
            load = np.load(replay.OUT / "motion" / NAMES[j])["net"]
            return np.column_stack([v[ix], v[ix] - v[ix - 1], load[ix]])

        target = k["steps"] - np.array([30, 15, 5, 1])
        q = labels(i, target)
        lab = np.concatenate([labels(j, TRAIN) for j in train])
        seeds = np.repeat([ROWS[j]["seed"] for j in train], len(TRAIN))
        records = [dict(replay.meta(k), fold=f, t=t, before=k["steps"] - t) for t in target]
        for col, field in enumerate(fields):
            lo, hi = lab[:, col].min(), lab[:, col].max()
            bounds.append(
                {
                    "seed": k["seed"],
                    "fold": f,
                    "space": field,
                    "lo": lo,
                    "hi": hi,
                    "p95": np.percentile(lab[:, col], 95),
                }
            )
            for r, y in zip(records, q[:, col]):
                r[field] = y
                r[field + "_outside"] = int(not lo <= y <= hi)
        with np.load(old.OUT / "oof" / NAMES[i]) as out:
            for r, t in zip(records, target):
                for head in "CD":
                    r.update({head + "_" + axis: v for axis, v in zip(axes, out[head][t])})
        for space in ("motion", "step", "C", "D"):
            if space in ("motion", "step"):
                s = 0 if space == "motion" else 6
                z = np.concatenate([lab, q])[:, s : s + 6] * old.SCALE
            else:
                z = np.concatenate(
                    [feature(j, "current_" + space)[TRAIN] for j in train]
                    + [feature(i, "current_" + space)[target]]
                )
            a = tensor(z)
            distance = torch.cdist(a, a[:-4]).cpu().numpy()
            distance[:-4][seeds[:, None] == seeds[None, :]] = np.inf
            near = distance.min(1)
            ref = near[:-4]
            bounds.append(
                {
                    "seed": k["seed"],
                    "fold": f,
                    "space": space + "_NN",
                    "lo": ref.min(),
                    "hi": ref.max(),
                    "p95": np.percentile(ref, 95),
                }
            )
            for r, x in zip(records, near[-4:]):
                r[space + "_NN"] = x
                r[space + "_pct"] = 100 * np.mean(ref <= x)
        samples.extend(records)
    assert len(samples) == 12
    save("slip", samples)
    save("ranges", bounds)


def fusion():
    rows = []
    for i, k in enumerate(ROWS):
        name = NAMES[i]
        v, h, _, _ = archived(i)
        mat = replay.rotation(h).as_matrix()
        y = old.target(v)[:, :6]
        true = np.column_stack([v[s] for s in "xyz"])
        rot = replay.rotation(v["gt"]).as_matrix()
        full = rot @ rot[0].T
        with np.load(old.OUT / "oof" / name) as a:
            preds = {tag: a[tag] for tag in ("CNN", "J", "T1", "T2", "C", "D", "I", "I_history")}
            for tag in ("K", "L", "M", "N", "Jx2", "Jx5"):
                preds["raw_" + tag] = a[tag]
            for tag in ("Jx2", "Jx5"):
                preds[tag] = preds["J"]
        for sub in ("layers", "direct", "current", "low0", "rgb0", *old.ENC[1:]):
            with np.load(OUT / "oof" / sub / name) as a:
                preds.update(dict(a))
        for method, pred in preds.items():
            direct = pred.shape[1] != 6
            if direct:
                dp = pred
            else:
                r, dp = old.compose(pred, mat)
                dr = old.angle((r @ mat.T) @ full.transpose(0, 2, 1))
                da = old.cad_error((r - mat) - (rot - rot[0]), dp - true)
                add = old.cad_error(r - rot, dp + h[:3] * 1e6 - v["gt"][:, :3] * 1e6)
            for stage, t in [("all", slice(None)), ("full", slice(29, None))]:
                e = abs(dp[t] - true[t, : dp.shape[1]]).mean(0)
                row = dict(
                    replay.meta(k), method=method, stage=stage, frames=len(dp[t]), **dict(zip("xyz", e))
                )
                if not direct:
                    row.update(
                        angle=dr[t].mean(),
                        dynamic_add=da[t].mean(),
                        add=add[t].mean(),
                        **dict(zip(["gx", "gy", "gz", "rx", "ry", "rz"], abs(pred[t] - y[t]).mean(0))),
                    )
                rows.append(row)
    save("fusion", rows)


def contrasts(domain):
    if domain == "fusion":
        pairs = [("K", "Q"), ("K", "P"), ("K", "D"), ("L", "K"), ("M", "N"), ("M", "D"), ("M", "Jx2")]
        raw = [tuple(("raw_" + m if m in ("K", "P", "L", "M", "N", "Jx2") else m) for m in p) for p in pairs]
        layers = ["CNN", "J", "S2", "T1", "S4", "T2", "D"]
        return (
            pairs
            + raw
            + list(zip(layers[1:], layers))
            + [
                ("D", "C"),
                ("Q", "D"),
                ("D", "J"),
                ("M", "J"),
                ("N", "J"),
                ("XYZ_C", "C"),
                ("XYZ_D", "D"),
                ("I", "C"),
                ("I_history", "D"),
            ]
            + [(t, enc + "_" + t) for enc in old.ENC[1:] for t in "JKLM"]
            + [(t + "_" + key, t) for t in "JKLM" for key in ("rgb0", "low0")]
        )
    pairs = [("13", "11"), ("12", "11"), ("13", "12"), ("14", "13"), ("43", "41"), ("43", "13")]
    if domain == "geometry":
        pairs.extend([("23", "13"), ("33", "13"), ("43", "23"), ("43", "33")])
        for a in ("Y", "Z", "Rx", "Ry", "Rz"):
            pairs.extend([("only" + a + "3", "13"), ("33", "except" + a + "3")])
    return pairs


def tables(domain):
    from collections import defaultdict

    rows = loop.nl.read(OUT / (domain + ".csv"))
    fields = list(rows[0])[6:]
    averages = []
    tests = []
    deltas = []
    lookup = {}
    seed, reps = SPEC["bootstrap"]
    metrics = {
        "fusion": "x y z dynamic_add add angle",
        "geometry": "add tip edge keypoints lower_key dynamic_x dynamic_add rotation lateral axial",
        "commands": "input6 input18 plug plug_deg tcp tcp_deg jitter jitter_deg",
    }[domain].split()
    for (arm, stage), group in replay.groups(rows, "arm", "stage").items():
        for offset, part in [("all", group)] + [(g[0], v) for g, v in replay.groups(group, "group").items()]:
            by = defaultdict(lambda: defaultdict(list))
            for r in part:
                by[r["method"]][r["seed"]].append([float(r[k] or "nan") for k in fields])
            data = {}
            common = {"arm": arm, "stage": stage, "group": offset}
            for m, b in by.items():
                data[m] = {s: np.mean(vals, axis=0) for s, vals in b.items()}
                vals = np.mean(list(data[m].values()), axis=0)
                averages.append(dict(common, method=m, seeds=len(b), **dict(zip(fields, vals))))
            for a, b in contrasts(domain):
                if a not in data or b not in data:
                    continue
                seeds = sorted(data[a].keys() & data[b].keys())
                if not seeds:
                    continue
                d = np.stack([data[a][s] - data[b][s] for s in seeds])
                line = dict(common, contrast=a + ":" + b, seeds=len(seeds))
                for s, delta in zip(seeds, d):
                    deltas.append(dict(line, seed=s, **dict(zip(fields, delta))))
                n = len(seeds)
                if n not in lookup:
                    draw = np.random.default_rng(seed).integers(n, size=(reps, n))
                    hist = np.zeros((reps, n))
                    np.add.at(hist, (np.arange(reps)[:, None], draw), 1 / n)
                    lookup[n] = hist
                idx = [fields.index(k) for k in metrics if np.isfinite(d[:, fields.index(k)]).all()]
                if not idx:
                    continue
                lo, hi = np.percentile(lookup[n] @ d[:, idx], [2.5, 97.5], axis=0)
                for j, l, h in zip(idx, lo, hi):
                    x = d[:, j]
                    tests.append(
                        dict(
                            line,
                            metric=fields[j],
                            better=int(sum(x < 0)),
                            worse=int(sum(x > 0)),
                            same=int(sum(x == 0)),
                            mean=x.mean(),
                            median=np.median(x),
                            lo=l,
                            hi=h,
                        )
                    )
    save(domain + "_summary", averages)
    save(domain + "_pairs", deltas)
    save(domain + "_ci", tests)
    return averages


def report():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def read(domain):
        a = loop.nl.read(OUT / (domain + "_summary.csv"))
        return {
            r["method"]: {k: float(v) for k, v in list(r.items())[5:]}
            for r in a
            if r["arm"] == "L" and r["group"] == r["stage"] == "all"
        }

    geo, act, heads = [read(d) for d in ("geometry", "commands", "fusion")]
    colors = ["#3d6282", "#108675", "#cc6538", "#846892"]
    plt.rcParams.update(
        {"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 140, "font.size": 10}
    )

    def finish(s):
        plt.tight_layout()
        plt.savefig(OUT / (s + ".png"), bbox_inches="tight")
        plt.close()

    fig, ax = plt.subplots(figsize=(9, 4))
    tags = ["J", "Jx2", "Jx5", "K", "P", "L", "Q", "D", "M", "N"]
    for j, prefix in enumerate(["raw_", ""]):
        vals = [heads.get(prefix + t, heads[t])["x"] for t in tags]
        bars = ax.bar(
            np.arange(len(tags)) + 0.38 * (j - 0.5),
            vals,
            0.37,
            color=colors[j],
            label=["Block sum", "Block mean"][j],
        )
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(np.arange(len(tags)), tags)
    ax.set(ylabel="Dynamic X MAE (µm)", ylim=(0, 115), title="L source · 30 paired seeds")
    ax.legend(ncol=2)
    finish("scale")
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    tags = ["CNN", "J", "S2", "T1", "S4", "T2", "D"]
    for ax, key, lab in zip(axes, ["x", "angle"], ["X MAE (µm)", "Rotation (deg)"]):
        ax.plot(tags, [heads[t][key] for t in tags], "o-", color=colors[1])
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylabel(lab)
    axes[0].set_title("L · S2 / S4 after attention residual, T1 / T2 after FF")
    finish("layers")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ["add", "tip"]):
        matrix = np.array([[geo[f"{i}{j}"][key] for j in range(1, 5)] for i in range(1, 5)])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=250)
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="white" if v > 150 else "black")
        ax.set_yticks(range(4), ["H5", "GT X", "GT other 5", "GT"])
        ax.set_xticks(range(4), ["Hold", "C", "D", "True"])
        ax.set(title=key.upper() + " (µm)", xlabel="Motion", ylabel="Initial pose")
    finish("initialization")
    fig, ax = plt.subplots(figsize=(8, 4))
    for j, key in enumerate(["init_sq", "motion_sq", "cross", "sq"]):
        ax.bar(
            np.arange(4) + 0.19 * (j - 1.5),
            [geo["1" + s][key] for s in "1234"],
            0.18,
            color=colors[j],
            label=key,
        )
    ax.axhline(0, c="black", lw=0.6)
    ax.set_xticks(range(4), ["Hold", "C", "D", "True motion"])
    ax.legend(ncol=4)
    ax.set(ylabel="Mean square (µm²)", ylim=(-14500, 57000), title="L · common H5 initialization")
    finish("terms")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
    progress = []
    for ax, group in zip(axes.flat, ["all", "zero", "minus", "plus"]):
        keys = [ROWS[i] for i in LIDS if group == "all" or ROWS[i]["group"] == group]
        values = []
        for k in keys:
            with np.load(OUT / "geometry" / replay.paths(k)[1]) as v:
                values.append(v["tip"][[0, 1, 2, 14]])
        curves = np.average(values, axis=0, weights=old.balanced(keys))
        for j, lab in enumerate(["Hold", "C", "D", "GT init + D"]):
            ax.plot(curves[j], color=colors[j], label=lab)
        ax.set(title=group, xlabel="Pre-action index", ylabel="Tip centre error (µm)")
        progress.extend(
            [
                {"group": group, "t": t, "hold": a, "C": b, "D": c, "gt_init_D": d}
                for t, (a, b, c, d) in enumerate(curves.T)
            ]
        )
    axes[0, 0].legend(ncol=2)
    save("progress", progress)
    finish("tip")
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, key, lab in zip(axes, ["input6", "tcp", "tcp_deg"], ["Input L2", "TCP (µm)", "TCP (deg)"]):
        bars = ax.bar(CONTROL, [act[m][key] for m in CONTROL], color=colors[0])
        ax.bar_label(bars, fmt="%.3g", fontsize=8)
        ax.set(ylabel=lab, xlabel="Init / motion index")
        ax.margins(y=0.15)
    fig.suptitle("L · same-state difference from GT command")
    finish("commands")
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True)
    for ax, (key, block) in zip(axes, replay.groups(loop.nl.read(OUT / "slip.csv"), "seed").items()):
        for j, field in enumerate(["motion", "step", "C", "D"]):
            ax.plot(
                [r["before"] for r in block],
                [float(r[field + "_pct"]) for r in block],
                "o-",
                label=field,
                color=colors[j],
            )
        ax.set(title=key[0], xlabel="Actions left", ylim=(-2, 105))
    axes[0].set_ylabel("Nearest training distance percentile")
    axes[0].legend()
    finish("slip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    stage = parser.parse_args().stage
    if stage == "lock":
        lock()
    elif stage == "extract":
        old.kit(extract)
    elif stage == "fit":
        fit()
    elif stage == "geometry":
        geometry()
    elif stage == "actor":
        old.kit(actor)
    elif stage == "coverage":
        coverage()
    elif stage == "fusion":
        fusion()
    elif stage in ("geometry_tables", "commands_tables", "fusion_tables"):
        tables(stage.split("_")[0])
    elif stage == "report":
        report()
    else:
        parser.error("unknown stage")
