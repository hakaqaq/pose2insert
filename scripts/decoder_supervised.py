"""Paired Decoder-only fine-tuning from the frozen 18D checkpoint."""

import argparse
from pathlib import Path

import numpy as np
import torch
from bridge_exploration import write
from frozen_pose_source import ROOT, SEEDS, poses, rot, table
from pose_stage_diagnostic import ARCHIVE, errors, perturb
from rgb_cad_retrieval import FrameScore

OUT = ROOT / "decoder-supervised-v1"
SOURCE = ROOT / "round_10.pt"
STEPS = 480
SEED = 1483


def context(device="cuda"):
    from pose_while_inserting import joint_ppo as p
    from pose_while_inserting.contact_masks import RGBSupport

    model = torch.load(SOURCE, map_location="cpu", weights_only=True)
    cfg, enc, dec = p.load_model(p.DIRECTORY, "stability_temporal_best.pt", device)
    for module, key in ((enc, "encoder"), (dec, "decoder")):
        module.load_state_dict(model[key])
        module.eval()
    enc.requires_grad_(False)
    with np.load(p.DIRECTORY.parent / "ws-rgb/no_contact.npz") as f:
        bg = f["rgb"]
    with np.load(Path(p.__file__).with_name("data") / "inhand_00015.npz") as f:
        library = f["poses"]
    return cfg, enc, dec, p.CandidateRenderer(device), RGBSupport(), bg, library


def bridge(seed, source, r, lib):
    from pose_while_inserting.inhand_library import retrieve_top8

    with np.load(ARCHIVE / source / f"eval_{seed}.npz") as f:
        if "label_pose" not in f:
            return None
        n = len(f["action"]) if source == "gt" else 1
        d = {
            k: f[k][:n]
            for k in (
                "opening_m",
                "observed",
                "joint_position_m",
                "reference_m",
                "valid",
                "available",
                "label_pose",
                "tcp_in_fixture",
            )
        }
        d.update(images=torch.from_numpy(f["rgb"][:n]), low=poses(f)[0][:n].cuda())
        if source == "predicted":
            d.update(
                initial_pose=f["initial_pose"], initial_mask=f["initial_mask"], initial_ids=f["initial_ids"]
            )
        else:
            q = retrieve_top8(
                r,
                lib,
                *(d[k][0] for k in ("observed", "joint_position_m", "reference_m", "valid", "available")),
            )
            d.update(initial_pose=q["pose"], initial_mask=q["candidate_mask"], initial_ids=q["index"])
    return d


def records(path, gt, tcp, ids, legal):
    rows = []
    for j, idx in enumerate(ids):
        for turn, arr in enumerate(path):
            h = arr[j].astype(float)
            row = dict(candidate=int(idx), turn=turn, legal=bool(legal[turn, j]), **errors(h, gt, tcp))
            if turn:
                previous = path[turn - 1, j].astype(float)
                delta = (rot(h) * rot(previous).inv()).as_rotvec(degrees=True)
                target = (rot(gt) * rot(previous).inv()).as_rotvec(degrees=True)
                step = np.r_[(h[:3] - previous[:3]) * 1000, delta]
                need = np.r_[(gt[:3] - previous[:3]) * 1000, target]
                scale = np.array([0.15, 0.15, 0.15, 0.25, 0.25, 0.25])

                def angle(v, w):
                    norm = np.linalg.norm(v) * np.linalg.norm(w)
                    return np.degrees(np.arccos(np.clip(v @ w / norm, -1, 1))) if norm > 1e-12 else np.nan

                row.update(
                    angle6=angle(step / scale, need / scale),
                    angle_translation=angle(step[:3], need[:3]),
                    angle_rotation=angle(step[3:], need[3:]),
                )
                for k, v in zip(("x", "y", "z", "rx", "ry", "rz"), step):
                    row["delta_" + k] = v
            row["distance"] = np.hypot(row["mm"] / 0.15, row["deg"] / 0.25)
            rows.append(row)
    return rows


def passes(r, dec, m, d, i, start, mask):
    from pose_while_inserting.first_frame_training import as_tensor, two_passes

    path, score, ok = two_passes(r, dec, m, d, i, as_tensor(start, m.device), mask)
    flags = np.stack((np.ones(len(start), bool), ok, np.isfinite(score["cost"])))
    return path, flags


def select(path, legal, scorer, gt, tcp):
    costs = [scorer.score(h)["mask_cost"] if ok else np.inf for h, ok in zip(path[-1], legal[-1])]
    if not np.isfinite(costs).any():
        return -1, -1, costs
    winner = int(np.argmin(costs))
    # Oracle is a post-selection label; strict success anywhere is also counted separately.
    err = [errors(h, gt, tcp) for h in path[-1]]
    oracle = int(
        np.argmin(
            [np.hypot(v["mm"] / 0.15, v["deg"] / 0.25) if ok else np.inf for v, ok in zip(err, legal[-1])]
        )
    )
    return winner, oracle, costs


def raw_pool(test=False):
    from pose_while_inserting import joint_ppo as p
    from pose_while_inserting.expanded_pose import raw_data

    cache = p.DIRECTORY.parent / "first-pose"
    with np.load(cache / "frames.npz") as f:
        data = raw_data(cache, f, test)
    if not test:
        with np.load(cache / "expanded_pool.npz") as f:
            np.testing.assert_array_equal(data["episode"], f["episode"])
            data.update(dict(f))
    return cache, data


@torch.no_grad()
def audit(ctx):
    from pose_while_inserting.first_frame_training import encode
    from pose_while_inserting.sequence_pose import memory_at

    c, enc, dec, r, ext, bg, lib = ctx
    results = []
    for seed in SEEDS:
        d = bridge(seed, "predicted", r, lib)
        if d is None:
            continue
        m = memory_at(enc, d, 0, c.history, {})
        path, legal = passes(r, dec, m, d, 0, d["initial_pose"], d["initial_mask"])
        path = np.stack([x.cpu().numpy() for x in path])
        gt, tcp = d["label_pose"][0], d["tcp_in_fixture"][0]
        w, _, _ = select(path, legal, FrameScore(r, ext, bg, d), gt, tcp)
        v = errors(path[-1, w], gt, tcp)
        old = next(
            row
            for row in table(ROOT / "rgb-consistent-retrieval-v1" / f"{seed}_branches.csv")
            if row["branch"] == "B" and row["turn"] == "2"
        )
        assert d["initial_ids"][w] == int(old["id"])
        np.testing.assert_allclose(
            [v["mm"], v["deg"]], [float(old["mm"]), float(old["deg"])], atol=1e-5, rtol=0
        )
        results.append(dict(seed=seed, **v))
    write(OUT / "baseline_replay.csv", results)
    cache, data = raw_pool()
    rows = []
    with np.load(cache / "expanded_usage.npz") as u:
        for i in np.flatnonzero(data["split"] == "train"):
            assert u["episode"][i] == data["episode"][i]
            picks = np.flatnonzero(u["eligible"][i])
            starts = np.concatenate((data["initial_pose"][i], data["local_pose"][i]))[picks]
            masks = np.concatenate((data["initial_mask"][i], data["local_mask"][i]))[picks]
            m, _ = encode(enc, data, i, "cuda")
            path, ok = passes(r, dec, m, data, i, starts, masks)
            for row in records(
                np.stack([x.cpu().numpy() for x in path]),
                data["label_pose"][i],
                data["tcp_in_fixture"][i],
                picks,
                ok,
            ):
                j = row["candidate"]
                rows.append(
                    dict(
                        episode=data["episode"][i],
                        kind="coarse" if j < 8 else "local",
                        presented=u["presented"][i, j],
                        supervised=u["supervised"][i, j],
                        **row,
                    )
                )
    write(OUT / "pool_audit.csv", rows)
    print("AUDIT", len(results), np.median([[v["mm"], v["deg"]] for v in results], axis=0), flush=True)
    for kind in ("coarse", "local"):
        q = [v for v in rows if v["kind"] == kind]
        for turn in range(3):
            subset = [v for v in q if v["turn"] == turn]
            matrix = np.repeat(
                [[v["tcp_" + k] for k in ("x", "y", "z", "rx", "ry", "rz")] for v in subset],
                [v["presented"] for v in subset],
                axis=0,
            )
            print(
                kind,
                turn,
                len(matrix),
                np.round(np.percentile(matrix, [10, 50, 90], axis=0), 3),
                flush=True,
            )
            if turn:
                print(
                    "delta",
                    np.round(
                        np.median(
                            [
                                [abs(v["delta_" + k]) for k in ("x", "y", "z", "rx", "ry", "rz")]
                                for v in subset
                            ],
                            axis=0,
                        ),
                        4,
                    ),
                    flush=True,
                )


def train(ctx):
    import copy
    from dataclasses import asdict
    from time import perf_counter

    from pose_while_inserting.expanded_pose import evaluate_split
    from pose_while_inserting.first_frame_training import FixtureSDF, as_tensor, encode, terms

    c, enc, dec, r, _, _, _ = ctx
    _cache, data = raw_pool()
    audit_rows = table(OUT / "pool_audit.csv")
    assert (
        sum(int(x["supervised"]) for x in audit_rows if x["kind"] == "coarse" and x["turn"] == "0") == 1877
    )
    indices = np.flatnonzero(data["split"] == "train")
    val = np.flatnonzero(data["split"] == "validation")
    assert (len(indices), len(val)) == (48, 8)
    starts = np.concatenate((data["initial_pose"][indices], data["local_pose"]), axis=1)
    masks = np.concatenate((data["initial_mask"][indices], data["local_mask"]), axis=1)
    eligible = np.concatenate((data["eligible"], np.ones_like(data["eligible"])), axis=1)
    # Original episode order and mixed queues; F uses exactly the same per-step batch sizes.
    rng = np.random.default_rng(SEED)
    f_rng = np.random.default_rng(SEED)
    queues = [[] for _ in indices]
    counters = np.zeros(len(indices), int)
    plan = []
    for step in range(STEPS):
        if step % len(indices) == 0:
            order = rng.permutation(indices)
        i = order[step % len(indices)]
        if not len(queues[i]):
            queues[i] = rng.permutation(np.flatnonzero(eligible[i]))
        e, queues[i] = queues[i][:4], queues[i][4:]
        nlocal = sum((counters[i] + j) % 4 == 3 for j in range(len(e)))
        counters[i] += len(e)
        f = np.r_[
            f_rng.choice(np.flatnonzero(data["library_index"][i] >= 0), len(e) - nlocal, replace=False),
            f_rng.choice(np.arange(8, 16), nlocal, replace=False),
        ]
        plan.append((i, e, f))
    plan_rows = [
        {"step": s, "episode": int(data["episode"][i]), "index": int(i), "E": e.tolist(), "F": f.tolist()}
        for s, (i, e, f) in enumerate(plan, 1)
    ]
    write(OUT / "schedule.csv", plan_rows)
    with torch.no_grad():
        memories = {i: encode(enc, data, i, "cuda")[0] for i in indices}
    source = copy.deepcopy(dec.state_dict())
    sdf = FixtureSDF().cuda()
    weight = as_tensor([c.translation_weight, c.rotation_weight, c.sdf_weight], "cuda")
    for b in ("E", "F"):
        dec.load_state_dict(source)
        torch.manual_seed(SEED)
        opt = torch.optim.AdamW(dec.parameters(), lr=c.lr, weight_decay=c.weight_decay)
        assert not opt.state
        curve = []
        log = []
        best = np.inf
        tick = perf_counter()
        for step, (i, e, f) in enumerate(plan, 1):
            picks = e if b == "E" else f
            dec.train()
            opt.zero_grad(set_to_none=True)
            path, flags = passes(r, dec, memories[i], data, i, starts[i, picks], masks[i, picks])
            keep = torch.as_tensor(flags[1], device="cuda")
            if not keep.any():
                raise RuntimeError(f"no legal intermediate at {b} step {step}")
            loss = terms(sdf, data, i, path[-1][keep], c)
            (loss @ weight).backward()
            norm = torch.nn.utils.clip_grad_norm_(dec.parameters(), c.clip_grad, error_if_nonfinite=True)
            opt.step()
            coarse = picks < 8
            log.append(
                {
                    "step": step,
                    "episode": data["episode"][i],
                    "coarse": coarse.sum(),
                    "local": (~coarse).sum(),
                    "coarse_used": (coarse & flags[1]).sum(),
                    "local_used": ((~coarse) & flags[1]).sum(),
                    "final_invalid": (~flags[2]).sum(),
                    "norm": norm.item(),
                    "Lp": loss[0].item(),
                    "LR": loss[1].item(),
                    "Lsdf": loss[2].item(),
                }
            )
            if step % len(indices):
                continue
            rec, stage = evaluate_split(r, data, val, enc, dec, "cuda")
            metric = stage[-1, 2]
            curve.append(
                {
                    "step": step,
                    "mm": stage[-1, 0],
                    "deg": stage[-1, 1],
                    "D_mm": metric,
                    "illegal": sum((~row["ok2"]).sum() for row in rec if row["count"]),
                    "seconds": perf_counter() - tick,
                }
            )
            print(b, step, "validation mean D_mm", metric, flush=True)
            if metric < best or step == STEPS:
                ck = {
                    "branch": b,
                    "source": str(SOURCE),
                    "config": asdict(c),
                    "decoder": dec.state_dict(),
                    "encoder": enc.state_dict(),
                    "optimizer": opt.state_dict(),
                    "step": step,
                    "seed": SEED,
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(),
                    "schedule": plan_rows,
                    "numpy_schedule_end": rng.bit_generator.state,
                    "f_schedule_end": f_rng.bit_generator.state,
                    "validation": [{k: float(v) for k, v in row.items()} for row in curve],
                    "history": [{k: float(v) for k, v in row.items()} for row in log],
                }
                for dest in (["best"] if metric < best else []) + (["last"] if step == STEPS else []):
                    fname = OUT / f"{b}_{dest}.pt"
                    tmp = fname.with_suffix(".tmp.pt")
                    torch.save(ck, tmp)
                    check = torch.load(tmp, map_location="cpu", weights_only=True)
                    assert check["step"] == step and check["optimizer"]["state"]
                    tmp.replace(fname)
                best = min(best, metric)
        write(OUT / f"{b}_train.csv", log)
        write(OUT / f"{b}_validation.csv", curve)


@torch.no_grad()
def evaluate(ctx, models=None, output=OUT, trace=None):
    import copy

    from pose_while_inserting.expanded_pose import prepare_retrieval
    from pose_while_inserting.first_frame_training import render_masks
    from pose_while_inserting.sequence_pose import advance, memory_at

    c, enc, dec, r, ext, bg, lib = ctx
    cache, test = raw_pool(True)
    with np.load(cache / "frames.npz") as original:
        test.update(prepare_retrieval(r, test, lib, original, cache))
    if models is None:
        models = {"B": dec.eval()}
        for b in ("E", "F"):
            ck = torch.load(OUT / f"{b}_best.pt", map_location="cpu", weights_only=True)
            assert all(torch.equal(v.cpu(), ck["encoder"][k]) for k, v in enc.state_dict().items())
            model = copy.deepcopy(dec)
            model.load_state_dict(ck["decoder"])
            models[b] = model.eval()
    episodes = []
    for i, ep in enumerate(test["episode"]):
        d = {
            k: test[k][i : i + 1]
            for k in (
                "opening_m",
                "observed",
                "joint_position_m",
                "reference_m",
                "valid",
                "label_pose",
                "tcp_in_fixture",
            )
        }
        keep = test["library_index"][i] >= 0
        d.update(
            initial_pose=test["initial_pose"][i, keep],
            initial_mask=test["initial_mask"][i, keep],
            initial_ids=test["library_index"][i, keep],
            images=torch.from_numpy(test["rgb"][i : i + 1]),
            available=d["valid"].any(axis=(2, 3)),
        )
        d["low"] = torch.tensor(
            np.r_[
                test["arm_q"][i],
                test["tcp_in_fixture"][i],
                test["opening_m"][i],
                test["previous_action"][i],
            ],
            device="cuda",
            dtype=torch.float32,
        )[None]
        episodes.append(("test", int(ep), d))
    for source in ("predicted", "gt"):
        for seed in SEEDS:
            d = bridge(seed, source, r, lib)
            if d is not None:
                episodes.append(("bridge_" + source, seed, d))
    candidates = []
    outcomes = []
    tracks = []
    for dataset, seed, d in episodes:
        feats = {}
        mem = memory_at(enc, d, 0, c.history, feats)
        gt, tcp = d["label_pose"][0].astype(float), d["tcp_in_fixture"][0].astype(float)
        starts = list(d["initial_pose"])
        masks = list(d["initial_mask"])
        ids = list(d["initial_ids"])
        kinds = ["coarse"] * len(ids)
        labels = ["library"] * len(ids)
        k = len(ids)
        if dataset != "bridge_gt":
            for kind, mm, deg in (("small", 0.05, 0.10), ("boundary", 0.15, 0.25), ("moderate", 0.50, 1.0)):
                for axis in range(6):
                    for sign in (-1, 1):
                        delta = np.zeros(6)
                        delta[axis] = sign * (
                            deg if axis >= 3 else (0.20 if kind == "boundary" and axis == 2 else mm)
                        )
                        starts.append(perturb(gt, delta[:3], delta[3:]))
                        labels.append(f"{axis}:{delta[axis]:+.3f}")
                        ids.append(-len(ids) - 1)
                        kinds.append(kind)
            starts.append(gt)
            kinds.append("exact")
            labels.append("GT")
            ids.append(-len(ids) - 1)
            mask, leg = render_masks(r, starts[k:], d, 0)
            masks.extend(mask)
            initial = np.r_[np.ones(k, bool), leg]
        else:
            initial = np.ones(k, bool)
        starts = np.array(starts)
        masks = np.array(masks)
        ids = np.array(ids)
        scorer = FrameScore(r, ext, bg, d)
        for b, model in models.items():
            base = {"model": b, "dataset": dataset, "episode": seed}
            # Preserve the exact eight-way inference shape, independently batch diagnostic starts.
            raw = []
            hook = (
                model.head.register_forward_hook(lambda _, __, x, raw=raw: raw.append(x.cpu().numpy()))
                if trace
                else None
            )
            coarse, ok = passes(r, model, mem, d, 0, starts[:k], masks[:k])
            coarse = np.stack([v.cpu().numpy() for v in coarse])
            w, o, cost = select(coarse, ok, scorer, gt, tcp)
            any_strict = any(errors(h, gt, tcp)["within"] and valid for h, valid in zip(coarse[-1], ok[-1]))
            if k != len(ids):
                aux, valid_aux = passes(r, model, mem, d, 0, starts[k:], masks[k:])
                full = np.concatenate((coarse, np.stack([v.cpu().numpy() for v in aux])), axis=1)
                valid = np.concatenate((ok, valid_aux), axis=1) & initial[None, :]
            else:
                full, valid = coarse, ok
            if hook is not None:
                hook.remove()
                updates = (
                    np.stack(raw[:2])
                    if len(raw) == 2
                    else np.concatenate((np.stack(raw[:2]), np.stack(raw[2:])), axis=1)
                )
                trace(base, gt, full, valid, kinds, ids, updates)
            for j, idx in enumerate(ids):
                for row in records(full[:, j : j + 1], gt, tcp, [idx], valid[:, j : j + 1]):
                    candidates.append(
                        dict(
                            **base,
                            kind=kinds[j],
                            label=labels[j],
                            rgb_cost=cost[j] if j < k else "",
                            rgb_selected=j == w,
                            oracle_selected=j == o,
                            **row,
                        )
                    )
            for name, j in (("rgb", w), ("oracle", o)):
                out = dict(
                    **base,
                    selection=name,
                    legal_final=int(ok[-1].sum()),
                    any_strict=any_strict,
                    valid=j >= 0,
                )
                if j >= 0:
                    err = errors(coarse[-1, j], gt, tcp)
                    out.update(
                        id=int(ids[j]),
                        xy_mm=np.hypot(err["fixture_x"], err["fixture_y"]),
                        abs_z_mm=abs(err["fixture_z"]),
                        **err,
                    )
                outcomes.append(out)
            if dataset == "bridge_gt":
                features = dict(feats)
                prior = None if w < 0 else torch.tensor(coarse[2, w : w + 1], device="cuda")
                prev = None
                status = "ok" if w >= 0 else "initial_illegal"
                previous_update = None
                for t, g in enumerate(d["label_pose"]):
                    update = []
                    if t and status == "ok":
                        if trace:
                            with model.head.register_forward_hook(
                                lambda _, __, x, dest=update: dest.append(x[0].cpu().numpy())
                            ):
                                prior, status = advance(r, enc, model, d, t, prior, features, c.history)
                        else:
                            prior, status = advance(r, enc, model, d, t, prior, features, c.history)
                    row = dict(**base, frame=t + 1, status=status)
                    if update:
                        row.update(
                            {
                                f"raw_{axis}": v
                                for axis, v in zip(("x", "y", "z", "rx", "ry", "rz"), update[0])
                            }
                        )
                        if previous_update is not None:
                            row["raw_change_norm"] = np.linalg.norm(update[0] - previous_update)
                        previous_update = update[0]
                    tracks.append(row)
                    if status != "ok":
                        status = "after_loss"
                        continue
                    h = prior[0].cpu().numpy()
                    err = errors(h, g, d["tcp_in_fixture"][t])
                    dp = (h[:3] - g[:3]) * 1000
                    dr = rot(h) * rot(g).inv()
                    row.update(**err)
                    if prev:
                        row.update(
                            jitter_mm=np.linalg.norm(dp - prev[0]),
                            jitter_deg=np.rad2deg((dr * prev[1].inv()).magnitude()),
                        )
                    prev = dp, dr
        print("evaluated", dataset, seed, flush=True)
    for name, rows in (("candidates", candidates), ("selected", outcomes), ("tracking", tracks)):
        write(output / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "train", "evaluate"))
    mode = parser.parse_args().mode
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    OUT.mkdir(exist_ok=True, parents=True)
    ctx = context()
    if mode == "audit":
        audit(ctx)
    elif mode == "train":
        train(ctx)
    else:
        evaluate(ctx)
    app.close()
