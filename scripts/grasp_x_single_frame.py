"""One frozen X readout per candidate on archived tactile handoffs. No control loop."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import fixed_grasp_prior as base
import grasp_x_generalization as gx
import grasp_x_memory_readability as prev
import numpy as np
import torch
from bridge_exploration import write
from decoder_memory_delta import Frame
from frozen_adaptation import ROOT, SOURCE, digest
from frozen_pose_source import poses

OUT = ROOT / "grasp-x-single-frame-correction-v1"
NEAR_UM = 50  # smallest nonzero training amplitude, reporting only
SETS = ("normal", "zero", "minus", "plus")


def load_frames():
    from pose_while_inserting.contact_masks import compare_masks

    frames = {}
    for root in (base.OUT, gx.OUT):
        cfg = json.loads((root / "manifest.json").read_text())
        assert cfg["source_sha256"] == digest(SOURCE) and cfg["calibration_sha256"] == gx.PIN
        for row in prev.read_csv(root / "evaluation.csv"):
            if row["mode"] != gx.B or row["legal"] != "True":
                continue
            folder, seed = Path(row["directory"]), int(row["seed"])
            group = "normal" if root == base.OUT else folder.parent.parent.name
            if root == gx.OUT:
                assert gx.OFFSETS[group] == int(row["dx"])
            path = folder / f"eval_{seed}.npz"
            with np.load(path) as z:
                assert int(z["seed"]) == seed and str(z["pose_update_mode"]) == gx.B
                assert z["decoder_calls"][0] == 2 and z["pose_source"][0] == "initialization"
                a = {
                    k: z[k][:1]
                    for k in (
                        "rgb",
                        "joint_position_m",
                        "reference_m",
                        "valid",
                        "available",
                        "opening_m",
                        "arm_q",
                        "tcp_in_fixture",
                        "previous_action",
                        "reference_error",
                        "label_pose",
                        "online_pose",
                    )
                }
                a.update({k: z[k] for k in ("initial_ids", "initial_pose", "init_id")})
                if root == base.OUT:
                    # Older archives preserve the ranked masks but not initial_cost.
                    a["initial_cost"] = compare_masks(
                        z["observed"][0],
                        z["initial_mask"],
                        a["valid"][0],
                        a["available"][0],
                        np.ones(8, bool),
                        return_channels=False,
                    )["cost"]
                else:
                    a["initial_cost"] = z["initial_cost"]
            assert a["available"].all() and a["rgb"].dtype == np.uint8
            assert a["initial_pose"].shape == (8, 7) and a["init_id"] in a["initial_ids"]
            assert np.isfinite(a["initial_cost"]).all() and (np.diff(a["initial_cost"]) >= 0).all()
            assert (group, seed) not in frames
            frames[group, seed] = (path, a)
    groups = [{s for g, s in frames if g == key} for key in SETS]
    assert list(map(len, groups)) == [14, 6, 5, 6] and set.intersection(*groups[1:]) == set(prev.SEEDS)
    return frames


def frozen():
    from pose_while_inserting.candidate_00015 import CandidateRenderer
    from pose_while_inserting.first_frame_pose import Config, Encoder

    old = json.loads((prev.OUT / "manifest.json").read_text())
    assert old["sha256"] == digest(SOURCE) and prev.qual.DEVICE == "cpu"
    cfg = Config(**old["config"])
    weights = prev.qual.read(SOURCE)["encoder"]
    renderer = CandidateRenderer("cpu")
    probes = {}
    for name, info in old["probes"].items():
        if name != "current":
            torch.manual_seed(int(info["source"]))
        enc = Encoder(cfg).eval().requires_grad_(False)
        if name == "current":
            enc.load_state_dict(weights)
        fingerprint = sha256(b"".join(v.numpy().tobytes() for v in enc.state_dict().values())).hexdigest()
        assert fingerprint == info["encoder_sha256"] and digest(Path(info["file"])) == info["sha256"]
        with np.load(info["file"]) as z:
            w = z["coef_um"]
        assert w.shape == (396 * 128,) and np.isfinite(w).all()
        probes[name] = ((cfg, enc, None, renderer), w)
    assert tuple(probes) == prev.ENCODERS
    return probes, renderer


def valid(renderer, pose, d):
    res = renderer.render_contact(pose, d["joint_position_m"][0], d["reference_m"][0], d["valid"][0])
    return "" if res["candidate_valid"] else res["reason"]


def sign(u):
    return int(u > 1) - int(u < -1)


def run_frame(a, prior, renderer, probes, donors):
    # The original top-8 order, winner and held pose come from this observation only.
    d = {k: a[k] for k in ("joint_position_m", "reference_m", "valid")}
    d.update(images=torch.from_numpy(a["rgb"]), low=poses(a)[0])
    coarse = a["initial_pose"].astype(float)
    mixed = np.tile(prior, (8, 1))
    mixed[:, 0] = coarse[:, 0]
    starts = {"D": prior[None], "E": coarse, "F": mixed}
    invalid = {(arm, i): valid(renderer, p, d) for arm, ps in starts.items() for i, p in enumerate(ps)}
    selected = a["online_pose"][0].astype(float)
    outcome = [
        ("base", "native", "A", 0, prior, prior, "", None),
        ("base", "native", "B", 0, coarse[0], coarse[0], "", None),
        ("base", "native", "C", 0, coarse[0], selected, "", None),
        ("base", "native", "F0", 0, mixed[0], mixed[0], "", None),
    ]
    zeros = {}
    for name, (ctx, w) in probes.items():
        f = Frame(ctx, d)
        assert f.m.dtype == torch.float32 and f.m.shape == (1, 397, 128)
        same = f.encode(d["images"])
        zeros[name] = float((same[:, :-1] - f.m[:, :-1]).flatten().double().numpy() @ w)
        assert torch.equal(same, f.m) and zeros[name] == 0
        memories = {"native": f.m, **{k: f.encode(torch.from_numpy(rgb)) for k, rgb in donors.items()}}
        for arm, ps in starts.items():
            for slot, p in enumerate(ps):
                problem = invalid[arm, slot]
                for condition, m in memories.items():
                    if condition != "native" and slot != 0:
                        continue
                    result = None
                    u = None
                    if not problem:
                        # Singleton batches on both sides. coef_um already includes train scaling.
                        u = float((f.delta(p[None], m).double().numpy() @ w).item())
                        assert np.isfinite(u)
                        result = p.copy()
                        result[0] += u * 1e-6
                    outcome.append((name, condition, arm, slot, p, result, problem, u))
                    if arm == "D" and condition == "native":
                        g = None if result is None else np.r_[result[0], coarse[0, 1:]]
                        outcome.append((name, condition, "G", 0, coarse[0], g, problem, None))
    return outcome, zeros


def evaluate(meta, a, outcome, renderer, cad):
    gt = a["label_pose"][0].astype(float)
    rows = []
    for encoder, rgb, arm, i, start, p, problem, probe in outcome:
        idx = int(a["initial_ids"][i]) if arm not in ("A", "D") else None
        end_id = int(a["init_id"]) if arm == "C" else idx
        pre = gx.signed(start, gt, cad)
        need = -pre["x_mm"] * 1000
        row = dict(
            meta,
            encoder=encoder,
            rgb=rgb,
            arm=arm,
            slot=i,
            start_id=idx,
            end_id=end_id,
            gt_x_mm=gt[0] * 1000,
            pre_abs_um=abs(need),
            need_um=need,
            pre_ADD_mm=pre["ADD_mm"],
            render_failure=problem,
            invalid_render=int(bool(problem)),
            probe_um=probe,
            near=int(abs(need) <= NEAR_UM),
            **base.vector("before", start, base.POSE),
        )
        if p is not None:
            if arm != "C":
                np.testing.assert_array_equal(p[1:], start[1:])
            reason = valid(renderer, p, a)
            u = (p[0] - start[0]) * 1e6
            err = gx.signed(p, gt, cad)
            after = err["abs_x_mm"] * 1000
            row.update(
                **base.vector("after", p, base.POSE),
                **err,
                pose_failure=reason,
                invalid_pose=int(bool(reason)),
                abs_um=after,
                applied_um=u,
                abs_update_um=abs(u),
                direction=sign(u),
                correct=int(sign(u) * need > 0),
                wrong=int(sign(u) * need < 0),
                dead=int(sign(u) == 0),
                gain=u / need if abs(need) > NEAR_UM else None,
                improve=int(after < abs(need)),
                tie=int(after == abs(need)),
                worse=int(after > abs(need)),
                add_improve=int(err["ADD_mm"] < pre["ADD_mm"]),
            )
        rows.append(row)
    return rows


@torch.no_grad()
def measure(out):
    probes, renderer = frozen()
    frames = load_frames()
    prior = np.asarray(base.locked_pose(), np.float32).astype(float)
    cal = json.loads(base.CAL.read_text())
    assert cal["count"] == 217 and cal["cad_sha256"] == digest(base.POINTS)
    cad = base.surface()
    settings = {
        "source": str(SOURCE),
        "prior": prior.tolist(),
        "calibration": str(base.CAL),
        "probes": str(prev.OUT / "manifest.json"),
        "device": "cpu",
        "rgb": "uint8",
        "encoder": "float32",
        "projection": "float64",
        "near_um": NEAR_UM,
        "direction_dead_um": 1,
        "batch": 1,
        "inputs": [str(p) for p, _ in frames.values()],
    }
    (out / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    rows, zeros = [], []
    for (group, seed), (_, a) in frames.items():
        meta = {"group": group, "seed": seed}
        donors = {}
        if seed in prev.SEEDS and group in ("minus", "plus"):
            opposite = "minus" if group == "plus" else "plus"
            donors = {k: frames[key, seed][1]["rgb"] for k, key in (("opposite", opposite), ("zero", "zero"))}
        predictions, zero = run_frame(a, prior, renderer, probes, donors)
        rows.extend(evaluate(meta, a, predictions, renderer, cad))
        zeros.append(dict(meta, **zero))
        print("FRAME", group, seed, len(predictions), flush=True)
    write(out / "records.csv", rows)
    write(out / "zero.csv", zeros)


def groups(rows, *keys):
    bins = {}
    for row in rows:
        bins.setdefault(tuple(row[k] for k in keys), []).append(row)
    return bins.items()


def avg(rows, key):
    values = [float(r[key]) for r in rows if r[key] not in ("", None)]
    return float(np.mean(values)) if values else None


def summarize(rows, out):
    fields = (
        "need_um",
        "pre_abs_um",
        "applied_um",
        "abs_update_um",
        "correct",
        "wrong",
        "dead",
        "x_mm",
        "abs_um",
        "mm",
        "deg",
        "ADD_mm",
        "pre_ADD_mm",
        "improve",
        "tie",
        "worse",
        "gain",
        "near",
    )
    frames = []
    for (group, seed, arm, encoder, rgb), batch in groups(rows, "group", "seed", "arm", "encoder", "rgb"):
        for pool in ["first", "top8"] if len(batch) == 8 else ["first"]:
            block = batch if pool == "top8" else batch[:1]
            assert block[0]["slot"] == "0"
            usable = [r for r in block if r["invalid_render"] == "0"]
            small = [r for r in usable if r["near"] == "1"]
            frames.append(
                dict(
                    group=group,
                    seed=seed,
                    arm=arm,
                    encoder=encoder,
                    rgb=rgb,
                    pool=pool,
                    slots=len(block),
                    renders_failed=len(block) - len(usable),
                    invalid=sum(int(r["invalid_pose"]) for r in usable),
                    near_count=len(small),
                    near_update=avg(small, "abs_update_um"),
                    near_pre=avg(small, "pre_abs_um"),
                    near_post=avg(small, "abs_um"),
                    near_worse=avg(small, "worse"),
                    **{k: avg(usable, k) for k in fields},
                )
            )
    # Matched denominators for RGB interventions, including the positive arm.
    frames.extend(
        [
            dict(r, rgb="paired_native")
            for r in frames
            if r["group"] in ("minus", "plus")
            and int(r["seed"]) in prev.SEEDS
            and r["arm"] in ("D", "E", "F")
            and r["pool"] == "first"
            and r["rgb"] == "native"
        ]
    )
    write(out / "by_frame.csv", frames)
    summary = []
    for (group, arm, encoder, rgb, pool), batch in groups(frames, "group", "arm", "encoder", "rgb", "pool"):
        summary.append(
            dict(
                group=group,
                arm=arm,
                encoder=encoder,
                rgb=rgb,
                pool=pool,
                n=len(batch),
                valid_frames=sum(r["abs_um"] is not None for r in batch),
                gain_frames=sum(r["gain"] is not None for r in batch),
                near_frames=sum(r["near_count"] > 0 for r in batch),
                **{k: sum(r[k] for r in batch) for k in ("slots", "renders_failed", "invalid", "near_count")},
                **{k: avg(batch, k) for k in (*fields, "near_update", "near_pre", "near_post", "near_worse")},
            )
        )
    write(out / "summary.csv", summary)


def compare(paired, idx, model, name, a, b, *, slot=0, other=None, donor="native"):
    r = idx[("base" if a in ("A", "B", "C", "F0") else model, a, "native", slot)]
    s = idx[(other or model, b, donor, slot)]
    if r["invalid_render"] == "1" or s["invalid_render"] == "1":
        return
    if name == "EF":
        assert r["need_um"] == s["need_um"] and r["start_id"] == s["start_id"]
    du = float(s["applied_um"]) - float(r["applied_um"])
    paired.append(
        {
            "group": r["group"],
            "seed": r["seed"],
            "encoder": model,
            "contrast": name,
            "slot": slot,
            "delta_u_um": du,
            "abs_delta_u_um": abs(du),
            "flip": int(float(r["direction"]) * float(s["direction"]) < 0),
            "direction_delta": float(s["correct"]) - float(r["correct"]),
            "delta_abs_um": float(s["abs_um"]) - float(r["abs_um"]),
            "delta_ADD_mm": float(s["ADD_mm"]) - float(r["ADD_mm"]),
        }
    )


def contrasts(rows, out):
    paired = []
    for _, batch in groups(rows, "group", "seed"):
        idx = {(r["encoder"], r["arm"], r["rgb"], int(r["slot"])): r for r in batch}
        assert len(idx) == len(batch)
        for model in prev.ENCODERS:
            for a, b in ("AD", "CD", "CE", "CF", "EG", "BG", "BE", "DF"):
                compare(paired, idx, model, a + b, a, b)
            for slot in range(8):
                compare(paired, idx, model, "EF", "E", "F", slot=slot)
            for arm in ("D", "E", "F", "G"):
                if model == "current":
                    for other in prev.ENCODERS[1:]:
                        compare(paired, idx, model, arm + "_" + other, arm, arm, other=other)
                if (model, arm, "opposite", 0) in idx:
                    for donor in ("opposite", "zero"):
                        compare(paired, idx, model, arm + "_" + donor, arm, arm, donor=donor)
    # Common target low and fixed render cancel in the difference between two RGB conditions.
    swapped = [r for r in paired if r["contrast"][2:] in ("opposite", "zero")]
    spreads = []
    for _, batch in groups(swapped, "group", "seed", "encoder"):
        for donor in ("zero", "opposite"):
            diff = [r["delta_u_um"] for r in batch if r["contrast"].endswith(donor)]
            if len(diff) == 3:
                spreads.append(np.ptp(diff))
    if spreads:
        print("Max D/E/F discrepancy in donor response (um)", max(spreads))
        assert max(spreads) < 0.01
    write(out / "paired.csv", paired)
    summary = []
    for (group, model, name), batch in groups(paired, "group", "encoder", "contrast"):
        for pool in ["first", "top8"] if name == "EF" else ["first"]:
            block = batch if pool == "top8" else [r for r in batch if r["slot"] == 0]
            stats = []
            for _, items in groups(block, "seed"):
                stats.append(
                    {
                        k: avg(items, k)
                        for k in (
                            "delta_u_um",
                            "abs_delta_u_um",
                            "flip",
                            "direction_delta",
                            "delta_abs_um",
                            "delta_ADD_mm",
                        )
                    }
                )
            if stats:
                summary.append(
                    dict(
                        group=group,
                        encoder=model,
                        contrast=name,
                        pool=pool,
                        n=len(stats),
                        slots=len(block),
                        flips=sum(r["flip"] for r in block),
                        **{k: avg(stats, k) for k in stats[0]},
                        **{
                            k + suffix: sum(np.sign(r[k]) == val for r in stats)
                            for k in ("delta_abs_um", "delta_ADD_mm")
                            for val, suffix in ((-1, "_better"), (0, "_same"), (1, "_worse"))
                        },
                    )
                )
    write(out / "contrasts.csv", summary)


def report(out):
    rows = prev.read_csv(out / "records.csv")
    assert len(rows) == 31 * 76 + 10 * 24
    normal = {r["seed"]: r for r in prev.read_csv(base.OUT / "same_frame.csv")}
    extended = {(r["seed"], int(r["dx"]), r["stage"]): r for r in prev.read_csv(gx.OUT / "same_frame.csv")}
    verified = 0
    for row in rows:
        arm = row["arm"]
        if arm not in ("A", "B", "C"):
            continue
        if row["group"] == "normal":
            if arm == "B":
                continue
            key = "fixed_ADD_mm" if arm == "A" else "tactile_ADD_mm"
            old = normal[row["seed"]][key]
        else:
            stage = {"A": "prior", "B": "coarse", "C": "refined"}[arm]
            old = extended[row["seed"], gx.OFFSETS[row["group"]], stage]["ADD_mm"]
        np.testing.assert_allclose(float(row["ADD_mm"]), float(old), atol=1e-7, rtol=0)
        verified += 1
    assert verified == 79
    summarize(rows, out)
    contrasts(rows, out)
    print("Verified archived ADD", verified, "rows", len(rows), "output", out, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report(args.output)
    else:
        args.output.mkdir(exist_ok=False)
        from isaaclab.app import AppLauncher

        app = AppLauncher(
            headless=True,
            device="cpu",
            kit_args="--/persistent/isaac/asset_root/cloud=" + str(ROOT.parent.parent / "official"),
        ).app
        try:
            measure(args.output)
            report(args.output)
        except Exception:
            import traceback

            traceback.print_exc()
            raise
        finally:
            app.close()


if __name__ == "__main__":
    main()
