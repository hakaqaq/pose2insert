"""Offline paired tests of the two supervised pose updates. Run in the pose2insert environment."""

import ast
import copy
import json
from dataclasses import asdict
from pathlib import Path

import decoder_supervised as ds
import numpy as np
import torch
import torch.nn.functional as F
from bridge_exploration import write
from frozen_pose_source import rot, table
from pose_stage_diagnostic import perturb

OUT = ds.ROOT / "decoder-root-cause-v2"
SEEDS = (1483, 1484)
AXES = ("x", "y", "z", "rx", "ry", "rz")


def target(p, gt, c):
    """Detached left rotation increment about the moving CAD origin, expressed in TCP axes."""
    from scipy.spatial.transform import Rotation

    q = p.detach().double().cpu().numpy()
    rr = rot(gt) * Rotation.from_quat(np.roll(q[:, 3:], -1, axis=1)).inv()
    return p.new_tensor(np.column_stack(((gt[:3] - q[:, :3]) / c.s_p, rr.as_rotvec() / c.s_R)))


def traced(r, net, mem, data, i, starts, masks):
    raw = []
    with net.head.register_forward_hook(lambda _, __, x: raw.append(x)):
        path, valid = ds.passes(r, net, mem, data, i, starts, masks)
    assert len(raw) == 2
    return path, valid, raw


def plans():
    batches = [(int(x["index"]), ast.literal_eval(x["E"])) for x in table(ds.OUT / "schedule.csv")]
    assert len(batches) == 480
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        order = np.arange(len(batches)).reshape(-1, 48)
        if seed != ds.SEED:
            order = np.stack([rng.permutation(row) for row in order])
        yield seed, [batches[j] for j in order.ravel()], rng.bit_generator.state


def specials(gt):
    poses = [gt]
    kinds = ["exact"]
    for kind, mm, deg in (("small", 0.05, 0.1), ("boundary", 0.15, 0.25), ("moderate", 0.5, 1)):
        for axis in range(6):
            for sign in (-1, 1):
                v = np.zeros(6)
                v[axis] = sign * (deg if axis >= 3 else (0.20 if kind == "boundary" and axis == 2 else mm))
                poses.append(perturb(gt, v[:3], v[3:]))
                kinds.append(kind)
    return np.array(poses), np.array(kinds)


def probes(r, d, indices):
    from pose_while_inserting.first_frame_training import render_masks

    result = {}
    for i in indices:
        poses, kinds = specials(d["label_pose"][i].astype(float))
        masks, valid = render_masks(r, poses, d, i)
        result[i] = poses, masks, valid, kinds
    return result


def load_frozen(ctx):
    _, enc, dec, *_ = ctx
    models = {"B": copy.deepcopy(dec).eval()}
    for name in "EF":
        ck = torch.load(ds.OUT / f"{name}_best.pt", map_location="cpu", weights_only=True)
        assert all(torch.equal(v.cpu(), ck["encoder"][k]) for k, v in enc.state_dict().items())
        m = copy.deepcopy(dec)
        m.load_state_dict(ck["decoder"])
        models[name] = m.eval()
    return models


def cos(x, y):
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.dot(x, y) / scale) if scale > 1e-12 else np.nan


def grad_flat(loss, params):
    return torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss, params, retain_graph=True)])


def objectives(ctx, data, i, sdf, path, flags, raw):
    from pose_while_inserting.first_frame_training import terms

    c = ctx[0]
    keep = torch.as_tensor(flags[1], device="cuda")
    if not keep.any():
        raise ValueError(f"empty intermediate episode {i}")
    stages = torch.stack([terms(sdf, data, i, h[keep], c) for h in path[1:]])
    residual = torch.stack(
        [F.smooth_l1_loss(v[keep], target(h[keep], data["label_pose"][i], c)) for h, v in zip(path, raw)]
    ).mean()
    return stages, residual


def setup(ctx):
    from pose_while_inserting.first_frame_training import FixtureSDF, encode

    c, enc, _, r, *_ = ctx
    _, d = ds.raw_pool()
    tr = np.flatnonzero(d["split"] == "train")
    va = np.flatnonzero(d["split"] == "validation")
    assert len(tr) == 48 and len(va) == 8
    with torch.no_grad():
        memories = {i: encode(enc, d, i, "cuda")[0] for i in [*tr, *va]}
    starts = np.concatenate((d["initial_pose"][tr], d["local_pose"]), axis=1)
    masks = np.concatenate((d["initial_mask"][tr], d["local_mask"]), axis=1)
    wt = torch.tensor([c.translation_weight, c.rotation_weight, c.sdf_weight], device="cuda")
    return d, memories, starts, masks, va, probes(r, d, va), FixtureSDF().cuda(), wt


def validation(ctx, d, mem, net, va, pr):
    from pose_stage_diagnostic import errors
    from pose_while_inserting.expanded_pose import evaluate_split

    _c, enc, _, r, *_ = ctx
    _, stage = evaluate_split(r, d, va, enc, net, "cuda")
    groups = {"small": [], "boundary": [], "exact": []}
    with torch.no_grad():
        for i in va:
            poses, masks, initial, kinds = pr[i]
            ix = np.flatnonzero(kinds != "moderate")
            path, ok = ds.passes(r, net, mem[i], d, i, poses[ix], masks[ix])
            gt, tcp = d["label_pose"][i], d["tcp_in_fixture"][i]
            for j, h in enumerate(path[-1].cpu().numpy()):
                if initial[ix[j]]:
                    a = errors(poses[ix[j]], gt, tcp)
                    b = errors(h, gt, tcp)
                    groups[kinds[ix[j]]].append([a["within"], b["within"] and ok[-1, j], b["mm"], b["deg"]])
    row = {"D_mm": float(stage[-1, 2]), "mm": float(stage[-1, 0]), "deg": float(stage[-1, 1])}
    for k, ls in groups.items():
        x = np.asarray(ls)
        row.update(
            {
                k + "_inside": int(sum(x[:, 0])),
                k + "_kept": int(sum(x[:, 0] * x[:, 1])),
                k + "_mm": float(np.median(x[:, 2])),
                k + "_deg": float(np.median(x[:, 3])),
            }
        )
    return row


def calibrate(ctx, data):
    d, mem, starts, masks, _, _, sdf, wt = data
    _c, _, net, r, *_ = ctx
    net.train()
    plan = next(plans())[1]
    rows = []
    for i, p in plan[:16]:
        path, ok, raw = traced(r, net, mem[i], d, i, starts[i, p], masks[i, p])
        stages, aux = objectives(ctx, d, i, sdf, path, ok, raw)
        rows.append(
            {
                "i": i,
                "pose": float(grad_flat(stages.mean(0) @ wt, net.parameters()).norm()),
                "residual": float(grad_flat(aux, net.parameters()).norm()),
            }
        )
    weight = sum(x["pose"] for x in rows) / sum(x["residual"] for x in rows)
    write(OUT / "calibration.csv", rows)
    (OUT / "calibration.json").write_text(json.dumps({"weight": weight, "batches": 16, "seed": ds.SEED}))
    return weight


def train(ctx, data, alpha):
    d, mem, starts, masks, va, pr, sdf, wt = data
    c, enc, net, r, *_ = ctx
    if any((OUT / f"{branch}{seed}").exists() for branch in "GHIJ" for seed in SEEDS):
        raise FileExistsError(
            f"Training outputs already exist in {OUT}. Use a fresh --output for a replay."
        )
    source = copy.deepcopy(net.state_dict())
    for seed, plan, rng_state in plans():
        for name in "GHIJ":
            dest = OUT / f"{name}{seed}"
            dest.mkdir(exist_ok=True)
            net.load_state_dict(source)
            torch.manual_seed(seed)
            opt = torch.optim.AdamW(net.parameters(), lr=2e-5, weight_decay=c.weight_decay)
            log = []
            curve = []
            weights = wt.clone()
            if name == "J":
                weights[2] = 0
            for step, (i, p) in enumerate(plan, 1):
                net.train()
                opt.zero_grad(set_to_none=True)
                path, ok, raw = traced(r, net, mem[i], d, i, starts[i, p], masks[i, p])
                stage, aux = objectives(ctx, d, i, sdf, path, ok, raw)
                loss = (stage[-1] if name == "G" else stage.mean(0)) @ weights
                if name in "IJ":
                    loss = loss + alpha * aux
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    net.parameters(), c.clip_grad, error_if_nonfinite=True
                )
                opt.step()
                log.append(
                    dict(
                        step=step,
                        index=i,
                        picks=p,
                        legal=int(ok[1].sum()),
                        loss=loss.item(),
                        grad=norm.item(),
                        aux=aux.item(),
                        **{
                            f"T{t + 1}_{key}": float(stage[t, j].detach())
                            for t in range(2)
                            for j, key in enumerate(("p", "R", "sdf"))
                        },
                    )
                )
                if step % 48:
                    continue
                curve.append(dict(step=step, **validation(ctx, d, mem, net, va, pr)))
                ck = {
                    "branch": name,
                    "step": step,
                    "seed": seed,
                    "decoder": net.state_dict(),
                    "encoder": enc.state_dict(),
                    "optimizer": opt.state_dict(),
                    "source": str(ds.SOURCE),
                    "config": asdict(c),
                    "lr": 2e-5,
                    "weights": weights.tolist(),
                    "residual_weight": alpha if name in "IJ" else 0.0,
                    "stage_supervision": name != "G",
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(),
                    "numpy_schedule_end": rng_state,
                    "schedule": plan,
                    "validation": curve,
                }
                file = dest / f"step_{step:03}.pt"
                tmp = file.with_suffix(".tmp")
                torch.save(ck, tmp)
                check = torch.load(tmp, map_location="cpu", weights_only=True)
                assert check["step"] == step and check["optimizer"]["state"]
                tmp.replace(file)
                write(dest / "train.csv", log)
                write(dest / "validation.csv", curve)
            best = min(curve, key=lambda v: v["D_mm"])
            (dest / "best.pt").symlink_to(f"step_{best['step']:03}.pt")
            print("finished", dest.name, best, flush=True)


def diagnostics(ctx, data):
    from pose_while_inserting.first_frame_pose import update_pose
    from pose_while_inserting.first_frame_training import comparison, terms

    d, mem, _starts, _masks, val, pr, sdf, wt = data
    c, _, _, r, *_ = ctx
    grads = []
    interventions = []
    frozen = load_frozen(ctx)
    for b, net in frozen.items():
        for ii, i in enumerate(val):
            gt = d["label_pose"][i]
            allp, allm, legal, kinds = pr[i]
            j = val[(ii + 1) % len(val)]
            for kind in ("exact", "small", "boundary", "moderate", "coarse"):
                if kind == "coarse":
                    pick = np.flatnonzero(d["library_index"][i] >= 0)[ii % sum(d["library_index"][i] >= 0)]
                    pose, mask = (
                        d["initial_pose"][i, pick : pick + 1],
                        d["initial_mask"][i, pick : pick + 1],
                    )
                else:
                    picks = np.flatnonzero((kinds == kind) & legal)
                    if not len(picks):
                        continue
                    pick = picks[ii % len(picks)]
                    pose, mask = allp[pick : pick + 1], allm[pick : pick + 1]
                path, ok, raw = traced(r, net, mem[i], d, i, pose, mask)
                labels = [target(h, gt, c) for h in path[:2]]
                for t in range(2):
                    torch.testing.assert_close(update_pose(path[t], raw[t], c), path[t + 1])
                    rebuilt = update_pose(path[t], labels[t], c).detach().cpu().numpy()[0]
                    np.testing.assert_allclose(rebuilt[:3], gt[:3], atol=1e-8)
                    assert (rot(rebuilt) * rot(gt).inv()).magnitude() < 2e-6
                L = terms(sdf, d, i, path[-1], c)
                params = list(net.parameters())
                gr = [torch.autograd.grad(l, [*raw, *params], retain_graph=True) for l in L.unbind()]
                pm = torch.stack([torch.cat([v.flatten() for v in block[2:]]) for block in gr])
                norms = pm.norm(dim=1).cpu().numpy()
                total = (wt @ pm).norm().item()
                clip = min(1.0, c.clip_grad / (total + 1e-6))
                for t in range(2):
                    g = np.stack([x[t].detach().cpu().numpy()[0] for x in gr])
                    w = wt.cpu().numpy()
                    label = labels[t].cpu().numpy()[0]
                    pred = raw[t].detach().cpu().numpy()[0]
                    meta = {
                        "model": b,
                        "episode": int(d["episode"][i]),
                        "kind": kind,
                        "turn": t + 1,
                        "legal": bool(ok[1, 0]),
                        "param_total": total,
                        "clip": clip,
                    }
                    for k, kname in enumerate(("translation", "rotation", "sdf")):
                        grads.append(
                            dict(
                                **meta,
                                term=kname,
                                param_raw=norms[k],
                                param_weighted=w[k] * norms[k],
                                param_clipped=w[k] * norms[k] * clip,
                                raw_norm=np.linalg.norm(g[k]),
                                weighted_norm=np.linalg.norm(w[k] * g[k]),
                                descent_vs_target=cos(-g[k], label),
                                descent_vs_remaining=cos(-g[k], label - pred),
                                **{f"cos_{n}": cos(g[k], g[m]) for m, n in enumerate(("p", "r", "sdf"))},
                                **{
                                    f"param_cos_{n}": F.cosine_similarity(pm[k], pm[m], dim=0).item()
                                    for m, n in enumerate(("p", "r", "sdf"))
                                },
                                **{f"grad_{a}": v for a, v in zip(AXES, g[k])},
                                **{f"weighted_{a}": v * w[k] for a, v in zip(AXES, g[k])},
                                **{f"need_{a}": v for a, v in zip(AXES, label)},
                                **{f"raw_{a}": v for a, v in zip(AXES, pred)},
                            )
                        )
                with torch.no_grad():
                    channels = torch.tensor(
                        comparison(d, i, mask, np.ones(1, bool))["channels"], device="cuda"
                    )
                    zero = channels.clone()
                    zero[:, :, 2] = 0
                    other = channels.clone()
                    other[:, :, 2] = torch.tensor(
                        comparison(d, j, mask, np.ones(1, bool))["channels"][:, :, 2], device="cuda"
                    )
                    base = raw[0][0].detach().cpu().numpy()
                    for name, inp, m in (
                        ("repeat", channels, mem[i]),
                        ("zero_diff", zero, mem[i]),
                        ("swap_diff", other, mem[i]),
                        ("swap_memory", channels, mem[j]),
                    ):
                        out = []
                        with net.head.register_forward_hook(lambda _, __, x, out=out: out.append(x)):
                            net(m, inp, path[0], path[0].new_full((1,), float(d["opening_m"][i])))
                        v = out[0][0].cpu().numpy()
                        if name == "repeat":
                            np.testing.assert_allclose(v, base, atol=1e-6)
                        interventions.append(
                            dict(
                                model=b,
                                episode=int(d["episode"][i]),
                                donor=int(d["episode"][j]),
                                kind=kind,
                                mode=name,
                                base_norm=np.linalg.norm(base),
                                change=np.linalg.norm(v - base),
                                fraction=np.linalg.norm(v - base) / max(np.linalg.norm(base), 1e-9),
                                cos_base=cos(v, base),
                                cos_need=cos(v, labels[0].cpu().numpy()[0]),
                                **{a: y for a, y in zip(AXES, v)},
                            )
                        )
    write(OUT / "gradients.csv", grads)
    write(OUT / "interventions.csv", interventions)


class ResidualArchive:
    def __init__(self, c):
        self.c = c
        self.rows = []

    def trace(self, base, gt, full, ok, kinds, ids, updates):
        from scipy.spatial.transform import Rotation

        raw_targets = []
        for batch in full:
            rotvec = (rot(gt) * Rotation.from_quat(np.roll(batch[:, 3:], -1, axis=1)).inv()).as_rotvec()
            raw_targets.append(np.column_stack(((gt[:3] - batch[:, :3]) / self.c.s_p, rotvec / self.c.s_R)))
        for t, raw in enumerate(updates):
            for j, q in enumerate(raw):
                need = raw_targets[t][j]
                remain = raw_targets[t + 1][j]
                row = dict(
                    **base,
                    kind=kinds[j],
                    candidate=ids[j],
                    turn=t + 1,
                    legal_before=ok[t, j],
                    legal_after=ok[t + 1, j],
                    improved=np.linalg.norm(remain) < np.linalg.norm(need) - 1e-6,
                    cos6=cos(q, need),
                    cos_p=cos(q[:3], need[:3]),
                    cos_R=cos(q[3:], need[3:]),
                )
                for field, vec in (("raw", q), ("target", need), ("remaining", remain)):
                    row.update({field + "_" + a: v for a, v in zip(AXES, vec)})
                self.rows.append(row)

    def save(self, name):
        write(OUT / (name + ".csv"), self.rows)
        np.savez_compressed(
            OUT / (name + ".npz"), **{key: np.asarray([r[key] for r in self.rows]) for key in self.rows[0]}
        )


@torch.no_grad()
def fit_evidence(ctx, data, models, archive):
    d, mem, starts, masks, val, pr, _, _ = data
    _, _, _, r, *_ = ctx
    for i in [*range(len(starts)), *val]:
        split = d["split"][i]
        if split == "train":
            ix = np.flatnonzero(np.r_[d["eligible"][i], np.ones(8, bool)])
            poses, m, kinds, ids = starts[i, ix], masks[i, ix], np.where(ix < 8, "coarse", "local"), ix
            init = np.ones(len(ix), bool)
        else:
            ix = np.flatnonzero(d["library_index"][i] >= 0)
            pp, mm, init, kk = pr[i]
            poses = np.concatenate((d["initial_pose"][i, ix], pp))
            m = np.concatenate((d["initial_mask"][i, ix], mm))
            kinds = np.r_[np.full(len(ix), "coarse"), kk]
            ids = np.r_[ix, -1 - np.arange(len(pp))]
            init = np.r_[np.ones(len(ix), bool), init]
        for b, model in models.items():
            path, ok, raw = traced(r, model, mem[i], d, i, poses, m)
            archive.trace(
                {"dataset": split, "episode": int(d["episode"][i]), "model": b},
                d["label_pose"][i],
                np.stack([x.cpu().numpy() for x in path]),
                ok & init[None, :],
                kinds,
                ids,
                np.stack([x.cpu().numpy() for x in raw]),
            )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("diagnose", "train", "evaluate"))
    p.add_argument("--output", type=Path, default=OUT, help="Common directory for all three phases")
    args = p.parse_args()
    OUT = args.output
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    OUT.mkdir(exist_ok=True, parents=True)
    ctx = ds.context()
    data = setup(ctx)
    if args.phase == "diagnose":
        diagnostics(ctx, data)
        arch = ResidualArchive(ctx[0])
        fit_evidence(ctx, data, load_frozen(ctx), arch)
        arch.save("frozen_fit_residuals")
        print("training calibration", calibrate(ctx, data), flush=True)
    elif args.phase == "train":
        train(ctx, data, json.loads((OUT / "calibration.json").read_text())["weight"])
    else:
        from decoder_supervised_summary import summarize

        d, mem, _, _, val, _, _, _ = data
        memory_rows = []
        for i, j in zip(val, np.roll(val, -1)):
            delta = mem[i] - mem[j]
            memory_rows.append(
                {
                    "episode": int(d["episode"][i]),
                    "donor": int(d["episode"][j]),
                    "norm": mem[i].norm().item(),
                    "delta": delta.norm().item(),
                    "relative": (delta.norm() / mem[i].norm()).item(),
                    "rgb_absdiff": np.abs(d["rgb"][i].astype(float) - d["rgb"][j]).mean(),
                }
            )
        write(OUT / "memory_pairs.csv", memory_rows)
        models = load_frozen(ctx)
        new = {}
        for seed in SEEDS:
            for name in "GHIJ":
                k = f"{name}{seed}"
                ck = torch.load(OUT / k / "best.pt", map_location="cpu", weights_only=True)
                m = copy.deepcopy(ctx[2])
                m.load_state_dict(ck["decoder"])
                new[k] = m.eval()
        archive = ResidualArchive(ctx[0])
        fit_evidence(ctx, data, new, archive)
        archive.save("trained_fit_residuals")
        archive = ResidualArchive(ctx[0])
        ds.evaluate(ctx, models={**models, **new}, output=OUT, trace=archive.trace)
        archive.save("final_residuals")
        summarize(OUT)
    app.close()
