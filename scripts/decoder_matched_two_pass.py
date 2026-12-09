"""Frozen six-axis Decoder, with matched RGB masks or archived geometric comparison."""

import csv
from pathlib import Path

import numpy as np
import torch
from bridge_exploration import write
from decoder_signed_response import DEVICE, ROOT
from decoder_supervised import OUT as BASELINE
from decoder_supervised import context, raw_pool
from frozen_pose_source import SEEDS, poses
from pose_stage_diagnostic import ARCHIVE, errors, perturb
from rgb_cad_retrieval import FrameScore

OUT = ROOT / "decoder-matched-two-pass-v1"
AXES = ("x", "y", "z", "rx", "ry", "rz")
LEVELS = ((0.05, 0.15, 0.30), (0.15,), (0.20,), (0.25,), (0.25,), (0.25,))


def load_rows(name):
    with (BASELINE / name).open() as f:
        return list(csv.DictReader(f))


def inputs(ext, bg):
    _, test = raw_pool(True)
    for i, ep in enumerate(test["episode"]):
        d = {
            k: test[k][i : i + 1]
            for k in (
                "opening_m",
                "joint_position_m",
                "reference_m",
                "valid",
                "label_pose",
                "tcp_in_fixture",
            )
        }
        d["available"] = d["valid"].any(axis=(2, 3))
        d["observed"] = ext.extract(test["rgb"][i], bg, d["valid"][0], d["available"][0])[None]
        d["images"] = torch.from_numpy(test["rgb"][i : i + 1])
        d["low"] = torch.as_tensor(
            np.r_[
                test["arm_q"][i],
                test["tcp_in_fixture"][i],
                test["opening_m"][i],
                test["previous_action"][i],
            ][None],
            device=DEVICE,
            dtype=torch.float32,
        )
        yield "test", int(ep), d
    for ep in SEEDS:
        with np.load(ARCHIVE / "predicted" / f"eval_{ep}.npz") as f:
            if "label_pose" not in f:
                assert str(f["reason"]) == "reset_failed"
                continue
            d = {
                k: f[k][:1]
                for k in (
                    "opening_m",
                    "joint_position_m",
                    "reference_m",
                    "valid",
                    "label_pose",
                    "tcp_in_fixture",
                    "observed",
                    "available",
                )
            }
            d.update(
                images=torch.from_numpy(f["rgb"][:1]),
                low=poses(f)[0][:1].to(DEVICE),
                initial_ids=f["initial_ids"],
                initial_mask=f["initial_mask"],
            )
        yield "bridge_predicted", ep, d


def starts(gt, lib, ids):
    ps = list(lib[ids])
    tags = [("library", 0, int(idx)) for idx in ids]
    ps.append(gt)
    tags.append(("exact", 0, -1))
    for axis, name in enumerate(AXES):
        for amp in LEVELS[axis]:
            for sign in (-1, 1):
                v = np.zeros(6)
                v[axis] = sign * amp
                ps.append(perturb(gt, v[:3], v[3:]))
                tags.append((name, v[axis], -1))
    return np.stack(ps), tags


def directions(states):
    """Paired cumulative correction from T0, along the perturbed TCP axis."""
    pairs = {}
    for row in states:
        name = row["kind"]
        if name not in AXES or row["turn"] == 0:
            continue
        delta = row["offset"]
        key = (row["dataset"], row["episode"], row["mode"], row["turn"], name, abs(delta))
        pairs.setdefault(key, {})[int(np.sign(delta))] = row
    rows = []
    for (dataset, ep, mode, turn, name, amp), sides in pairs.items():
        left, right = sides[-1], sides[1]
        ok = bool(left["legal"] and right["legal"])
        l = left["tcp_" + name] + amp
        r = right["tcp_" + name] - amp
        rows.append(
            dict(
                dataset=dataset,
                episode=ep,
                mode=mode,
                turn=turn,
                axis=name,
                amplitude=amp,
                legal=int(ok),
                both=int(ok and l > 0.001 and r < -0.001),
                gain=(l - r) / (2 * amp) if ok else np.nan,
                both_shrink=int(
                    ok and abs(left["tcp_" + name]) < amp and abs(right["tcp_" + name]) < amp
                ),
            )
        )
    return rows


@torch.inference_mode()
def run(checkpoints=None, output=OUT):
    from pose_while_inserting.first_frame_training import comparison
    from pose_while_inserting.sequence_pose import memory_at

    c, enc, dec, r, ext, bg, lib = context(DEVICE)
    for m in (enc, dec):
        m.eval().requires_grad_(False)
    old = load_rows("candidates.csv")
    selected = {
        (v["dataset"], int(v["episode"])): v
        for v in load_rows("selected.csv")
        if v["model"] == "B" and v["selection"] == "rgb"
    }
    output.mkdir(exist_ok=True)
    models = {}
    if checkpoints is not None:
        for profile, path in checkpoints.items():
            ck = torch.load(path, map_location="cpu", weights_only=True)
            assert ck["profile"] == profile
            models[profile] = ck["decoder"]

    states = []
    ranking = []
    replay = []
    for split, ep, d in inputs(ext, bg):
        gt = d["label_pose"][0].astype(float)
        tcp = d["tcp_in_fixture"][0].astype(float)
        scorer = FrameScore(r, ext, bg, d)
        mem = memory_at(enc, d, 0, c.history, {})
        ids = [
            int(v["candidate"])
            for v in old
            if v["model"] == "B"
            and v["dataset"] == split
            and int(v["episode"]) == ep
            and v["kind"] == "coarse"
            and v["turn"] == "0"
        ]
        assert len(ids) == len(set(ids)) == 8
        if "initial_ids" in d:
            np.testing.assert_array_equal(ids, d["initial_ids"])
        initial, tags = starts(gt, lib, ids)
        for mode in ("legacy", "rgb_matched"):
            if models:
                dec.load_state_dict(models[mode])
            ps = initial.copy()
            alive = np.ones(len(ps), bool)
            paths = []
            flags = []
            for turn in range(3):
                masks = []
                costs = np.full(len(ps), np.inf)
                for j, p in enumerate(ps):
                    args = (p, scorer.joints, scorer.ref, scorer.valid)
                    geom = r.render_contact(*args)
                    alive[j] &= geom["candidate_valid"]
                    mask = geom["contact"]
                    if alive[j] and (mode == "rgb_matched" or turn == 2):
                        optical = scorer.extract(r.render(*args)["rgb"])
                        if mode == "rgb_matched":
                            mask = optical
                        if turn == 2:
                            costs[j] = scorer.cost(scorer.mask, optical)
                    if turn == 0 and mode == "legacy" and j < 8 and alive[j]:
                        if "initial_mask" in d:
                            mask = d["initial_mask"][j]
                        else:
                            # Historical test Top-8 used batch raycasts on the library candidates.
                            if j == 0:
                                cached, ok = r.contact_batch(
                                    initial[:8],
                                    scorer.joints,
                                    torch.as_tensor(scorer.ref, device=DEVICE),
                                    torch.as_tensor(scorer.valid, device=DEVICE),
                                )
                                assert ok.all()
                            mask = cached[j].cpu().numpy()
                    masks.append(mask)
                    kind, off, idx = tags[j]
                    states.append(
                        dict(
                            dataset=split,
                            episode=ep,
                            mode=mode,
                            kind=kind,
                            offset=off,
                            id=idx,
                            turn=turn,
                            legal=int(alive[j]),
                            rgb_cost=costs[j] if turn == 2 else np.nan,
                            **errors(p, gt, tcp),
                        )
                    )
                paths.append(ps.copy())
                flags.append(alive.copy())
                if turn < 2:
                    channels = comparison(d, 0, np.stack(masks), alive)["channels"]
                    idx = np.flatnonzero(alive)
                    pose = torch.as_tensor(ps[idx], device=DEVICE, dtype=torch.float32)
                    ps[idx] = (
                        dec(
                            mem.expand(len(idx), -1, -1),
                            torch.as_tensor(channels[idx], device=DEVICE),
                            pose,
                            pose.new_full((len(idx),), float(d["opening_m"][0])),
                        )
                        .cpu()
                        .numpy()
                    )
            assert np.isfinite(costs[:8]).any()
            win = int(np.argmin(costs[:8]))
            e = errors(ps[win], gt, tcp)
            valid_ids = np.flatnonzero(alive[:8])
            ranking.append(
                dict(
                    dataset=split,
                    episode=ep,
                    mode=mode,
                    winner=ids[win],
                    valid_final=len(valid_ids),
                    any_strict=int(any(errors(ps[j], gt, tcp)["within"] for j in valid_ids)),
                    **e,
                )
            )
            if mode == "legacy" and not models:
                ref = selected[split, ep]
                replay.append(
                    dict(
                        dataset=split,
                        episode=ep,
                        same_id=int(ids[win] == int(ref["id"])),
                        delta_mm=e["mm"] - float(ref["mm"]),
                        delta_deg=e["deg"] - float(ref["deg"]),
                    )
                )
            np.savez_compressed(
                output / f"{split}_{ep}_{mode}.npz",
                path=paths,
                legal=flags,
                library_ids=ids,
                endpoint_rgb_cost=costs,
            )
        print(split, ep, flush=True)
    if not models:
        assert len(replay) == 15 and all(r["same_id"] for r in replay)
        assert all(abs(r["delta_mm"]) < 0.0001 and abs(r["delta_deg"]) < 0.0001 for r in replay)
        write(output / "replay.csv", replay)
    write(output / "ranking.csv", ranking)
    write(output / "states.csv", states)
    write(output / "direction_pairs.csv", directions(states))


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        device=DEVICE,
        kit_args="--/persistent/isaac/asset_root/cloud="
        + str(Path.home() / ".cache/pose_while_inserting/official"),
    ).app
    run()
    app.close()
