"""Frozen X probes and matched-ID Decoder responses on existing first frames only."""

import argparse
import csv
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import grasp_x_attribution as attr
import memory_qualification as qual
import numpy as np
import torch
from bridge_exploration import write
from decoder_memory_delta import OUT as DELTA
from decoder_memory_delta import Frame, fixed_pairs
from decoder_supervised import context
from frozen_adaptation import ROOT, SOURCE, digest

OUT = ROOT / "grasp-x-memory-readability-v1"
SEEDS = (1973000, 1973001, 1973004, 1973005, 1973007)
PAIRS = {"plus_zero": (1, 0), "minus_zero": (-1, 0), "plus_minus": (1, -1)}
ENCODERS = ("current", "random71", "random72", "random73")


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify_probes(ctx, models, out, manifest):
    """Reconstruct historical CPU initialization and replay the original signed-pair test."""
    from pose_while_inserting.first_frame_pose import Encoder

    cfg, enc, dec = ctx[:3]
    dec.requires_grad_(False)
    assert cfg == models["encoder"].cfg and qual.DEVICE == "cpu"
    current = enc.state_dict()
    deployed = models["encoder"].state_dict()
    assert current.keys() == deployed.keys()
    checks = []
    for key, value in current.items():
        other = deployed[key].cpu()
        assert value.dtype == other.dtype and torch.equal(value, other), key
        checks.append(
            {
                "key": key,
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "identical": True,
                "sha256": sha256(value.numpy().tobytes()).hexdigest(),
            }
        )
    write(out / "encoder_tensors.csv", checks)
    stages = {v["stage"]: v for v in read_csv(qual.OUT / "stages.csv")}
    source = Path(stages["current"]["source"])
    assert source == qual.ROOT / "round_10.pt"
    manifest.update(
        config=asdict(cfg),
        history=str(source),
        history_sha256=digest(source),
        buffers=[name for name, _ in enc.named_buffers()],
        probes={},
    )
    states = {"current": current}
    for name in ENCODERS[1:]:
        seed = int(stages[name]["source"])
        assert name == f"random{seed}" and int(stages[name]["stage_updates"]) == 0
        torch.manual_seed(seed)
        states[name] = Encoder(cfg).state_dict()
    replay, probes = [], {}
    for name, state in states.items():
        # Avoid aliasing the historical state_dict when reusing the CPU module.
        model = Encoder(cfg).eval().requires_grad_(False)
        model.load_state_dict(state)
        local = (cfg, model, *ctx[2:])
        delta = np.sqrt(
            sum(float((v.double() - states["random71"][k].double()).square().sum()) for k, v in state.items())
        )
        np.testing.assert_allclose(delta, float(stages[name]["weight_delta_from_seed71"]), rtol=1e-12)
        folder = qual.OUT / name
        path = folder / "x_probe.npz"
        if name == "current":
            assert digest(path) == digest(DELTA / path.name)
        with np.load(path) as f:
            w = f["coef_um"]
            assert w.shape == (50688,) and np.isfinite(w).all()
            manifest["probes"][name] = {
                "file": str(path),
                "sha256": digest(path),
                "selected_lambda": float(f["lambda_selected"]),
                "train_norm_already_in_coef": float(f["train_norm"]),
                "delta_from_71": delta,
                "source": stages[name]["source"],
                "signed_sha256": digest(folder / "probe_signed.csv"),
                "encoder_sha256": sha256(b"".join(v.numpy().tobytes() for v in state.values())).hexdigest(),
            }
        expected = {
            (int(v["group"]), float(v["cmd"]), v["condition"]): v
            for v in read_csv(folder / "probe_signed.csv")
        }
        assert len(expected) == 12
        gains = {}
        for g, sign, frame, center, donor in fixed_pairs(local):
            p = center["label_pose"]
            for cond, memory in (("native", frame.m), ("donor", donor)):
                pred = (frame.delta(p, memory).double().numpy() @ w).item()
                target = (float(frame.d["label_pose"][0, 0]) - float(p[0, 0])) * 1e6
                old = expected.pop((g, sign, cond))
                diff = pred - float(old["update_um"])
                assert (abs(diff) < 0.1 if name == "current" else abs(diff) < 1e-9) and abs(
                    target - float(old["target_um"])
                ) < 1e-6, (name, g, sign, old, diff, target)
                assert (pred > 1) == (float(old["update_um"]) > 1) and (pred < -1) == (
                    float(old["update_um"]) < -1
                )
                replay.append(
                    {
                        "encoder": name,
                        "group": g,
                        "cmd": sign,
                        "condition": cond,
                        "true_um": target,
                        "prediction_um": pred,
                        "archived_um": old["update_um"],
                        "delta_um": diff,
                    }
                )
                if cond == "native":
                    gains.setdefault(g, {})[sign] = (pred, target)
        assert not expected
        slopes = [np.subtract(v[0.15], v[-0.15]) for v in gains.values()]
        gain = np.median([x / y for x, y in slopes])
        assert (
            round(gain, 3)
            == {"current": 0.406, "random71": 0.407, "random72": 0.505, "random73": 0.336}[name]
        )
        print("HISTORY", name, "gain", gain, flush=True)
        probes[name] = (model, w)
    write(out / "history_replay.csv", replay)
    return probes


def load_frames(seed, src, manifest):
    frames = {}
    for folder, x in attr.gx.OFFSETS.items():
        root = attr.gx.OUT / folder / attr.gx.B
        (path,) = root.glob(f"*/eval_{seed}.npz")
        manifest["inputs"][str(path)] = digest(path)
        assert manifest["inputs"][str(path)] == src["inputs"][str(path)]
        with np.load(path) as z:
            assert int(z["seed"]) == seed and str(z["pose_update_mode"]) == attr.gx.B
            d = {
                k: z[k][:1]
                for k in (
                    "rgb",
                    "observed",
                    "joint_position_m",
                    "reference_m",
                    "valid",
                    "available",
                    "opening_m",
                    "tcp_in_fixture",
                    "arm_q",
                    "previous_action",
                    "reference_error",
                    "label_pose",
                )
            }
            d.update({k: z[k] for k in ("initial_mask", "initial_ids", "initial_pose", "initial_cost")})
            frames[x] = d
    return frames


def decoder_outputs(models, renderer, d, archive, codes, meta, records):
    """Replay at fixed candidate slots. No terminal rank or selected ID enters the response."""
    result = {}
    dec = models["decoder"]
    for x, code in codes.items():
        memory = torch.from_numpy(archive[code + "_memory"]).cuda()
        path = attr.passes(renderer, dec, d, memory)
        assert path["legal"].all()
        np.testing.assert_allclose(path["path"], archive[code + "_path"], rtol=0, atol=1e-7)
        np.testing.assert_allclose(path["raw"], archive[code + "_raw"], rtol=0, atol=1e-7)
        # Use archived values. Save both the pre-addition increment and actual float32 pose change.
        t0, t1, t2 = archive[code + "_path"][:, :, 0]
        start = t0.astype(np.float32).astype(float)
        raw = archive[code + "_raw"][0, :, 0] * dec.cfg.s_p * 1e6
        result[x] = {"raw": raw, "T1": (t1 - start) * 1e6, "T2": (t2 - start) * 1e6}
        for i, idx in enumerate(archive["ids"]):
            records.append(
                dict(
                    meta,
                    rgb=x,
                    code=code,
                    slot=i,
                    id=idx,
                    start_um=start[i] * 1e6,
                    **{k + "_um": v[i] for k, v in result[x].items()},
                )
            )
    return result


def probe_outputs(ctx, probes, gpu, d, frames, archive, codes, meta, records):
    from pose_while_inserting.sequence_pose import memory_at

    result = {}
    # Use a common legal coarse candidate for each triplet, with target sensor geometry.
    pose = d["initial_pose"][:1]
    for name, (model, w) in probes.items():
        gpu.load_state_dict(model.state_dict())
        fixed = Frame((ctx[0], model, *ctx[2:]), dict(d, low=d["low"].cpu()))
        memories, full = {}, {}
        for x, code in codes.items():
            rgb = torch.from_numpy(frames[x]["rgb"])
            m = memory_at(gpu, dict(d, images=rgb), 0, gpu.cfg.history, {}).cpu()
            assert m.shape == (1, 397, 128)
            if name == "current":
                saved = torch.from_numpy(archive[code + "_memory"])
                torch.testing.assert_close(m, saved, atol=1e-5, rtol=0)
                m = saved
            memories[x] = m[:, :-1].double().numpy().ravel()
            full[x] = (fixed.delta(pose, m).double().numpy() @ w).item()
        result[name] = {}
        for pair, (a, b) in PAIRS.items():
            pred = (memories[a] - memories[b]) @ w
            delta = full[a] - full[b]
            np.testing.assert_allclose(pred, delta, atol=0.01, rtol=0)
            records.append(
                dict(
                    meta,
                    encoder=name,
                    pair=pair,
                    id=d["initial_ids"][0],
                    left_um=full[a],
                    right_um=full[b],
                    full_diff_um=delta,
                    direct_um=pred,
                    delta_um=pred - delta,
                )
            )
            result[name][pair] = np.array([pred])
    return result


def summarize(rows, out):
    per_seed, summary = [], []
    for method in (*ENCODERS, "raw", "T1", "T2"):
        for pair in PAIRS:
            batch = []
            for seed in SEEDS:
                contexts = [r for r in rows if (r["method"], r["pair"], r["seed"]) == (method, pair, seed)]
                assert len(contexts) == 2
                truth = contexts[0]["true_um"]
                assert contexts[1]["true_um"] == truth
                pred = np.mean([v["pred_um"] for v in contexts])
                mae = np.mean([v["mae_um"] for v in contexts])
                batch.append(
                    {
                        "method": method,
                        "pair": pair,
                        "seed": seed,
                        "true_um": truth,
                        "pred_um": pred,
                        "neg_context_um": contexts[0]["pred_um"],
                        "pos_context_um": contexts[1]["pred_um"],
                        "gain": pred / truth,
                        "correct": int(pred * truth > 0),
                        "abs_error_um": abs(pred - truth),
                        "mae_um": mae,
                        "zero_gain_um": abs(truth) - mae,
                        "mean_abs_response_um": np.mean([v["mean_abs_response_um"] for v in contexts]),
                        "both_contexts_ordered": int(all(v["ordered"] for v in contexts)),
                    }
                )
            per_seed.extend(batch)
            fields = ("true_um", "pred_um", "gain", "mae_um", "zero_gain_um", "mean_abs_response_um")
            summary.append(
                dict(
                    method=method,
                    pair=pair,
                    n=len(batch),
                    direction=sum(v["correct"] for v in batch),
                    order=sum(v["both_contexts_ordered"] for v in batch),
                    **{k: np.mean([v[k] for v in batch]) for k in fields},
                )
            )
    write(out / "by_seed.csv", per_seed)
    write(out / "summary.csv", summary)


@torch.no_grad()
def run(out):
    from pose_while_inserting.first_frame_pose import Encoder

    src = json.loads((attr.OUT / "manifest.json").read_text())
    assert src["paired"] == list(SEEDS) and src["sha256"] == digest(SOURCE)
    config = {
        "source": str(SOURCE),
        "sha256": src["sha256"],
        "seeds": SEEDS,
        "pairs": PAIRS,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "inputs": {},
        "reference_manifest": digest(attr.OUT / "manifest.json"),
        "initialization": "CPU torch.manual_seed then Encoder(cfg)",
        "protocol": "lag0 GPU float32, CPU historical replay and common CAD term; spatial 396x128, coef_um once",
        "aggregation": "slot then target low then seed, equal weights. Order requires both context means ordered.",
    }
    print("HISTORY threads", torch.get_num_threads(), flush=True)
    ctx = context("cpu")
    decoder, checks, rows, differences = [], [], [], []
    with attr.frozen_source() as (_, models, renderer, _):
        probes = verify_probes(ctx, models, out, config)
        gpu = Encoder(ctx[0]).cuda().eval().requires_grad_(False)
        for seed in SEEDS:
            frames = load_frames(seed, src, config)
            gt = {x: float(a["label_pose"][0, 0]) * 1e6 for x, a in frames.items()}
            assert gt[-1] < gt[0] < gt[1]
            for target in (-1, 1):
                meta = {"seed": seed, "target": target}
                codes = {target: "M1", -target: "M2", 0: "M3"}
                d = attr.sensors(frames[target])
                d["cost"] = frames[target]["initial_cost"]
                path = attr.OUT / f"{seed}_{target:+d}.npz"
                config["inputs"][str(path)] = digest(path)
                with np.load(path) as a:
                    np.testing.assert_array_equal(a["ids"], d["initial_ids"])
                    np.testing.assert_array_equal(a["gt"], frames[target]["label_pose"][0])
                    values = probe_outputs(ctx, probes, gpu, d, frames, a, codes, meta, checks)
                    u = decoder_outputs(models, renderer, d, a, codes, meta, decoder)
                for key in ("raw", "T1", "T2"):
                    values[key] = {}
                    for pair, (left, right) in PAIRS.items():
                        diff = u[left][key] - u[right][key]
                        values[key][pair] = diff
                        for i, idx in enumerate(d["initial_ids"]):
                            differences.append(
                                dict(
                                    meta,
                                    pair=pair,
                                    stage=key,
                                    slot=i,
                                    id=idx,
                                    delta_um=diff[i],
                                    gain=diff[i] / (gt[left] - gt[right]),
                                )
                            )
                for method, contrasts in values.items():
                    ordered = contrasts["plus_zero"].mean() > 0 > contrasts["minus_zero"].mean()
                    for pair, response in contrasts.items():
                        left, right = PAIRS[pair]
                        truth = gt[left] - gt[right]
                        rows.append(
                            dict(
                                meta,
                                pair=pair,
                                method=method,
                                ordered=int(ordered),
                                left_gt_um=gt[left],
                                right_gt_um=gt[right],
                                true_um=truth,
                                pred_um=response.mean(),
                                gain=response.mean() / truth,
                                mean_abs_response_um=np.abs(response).mean(),
                                mae_um=np.abs(response - truth).mean(),
                            )
                        )
            print("VERIFIED", seed, flush=True)
    write(out / "decoder.csv", decoder)
    write(out / "decoder_pairs.csv", differences)
    write(out / "projection.csv", checks)
    write(out / "contexts.csv", rows)
    summarize(rows, out)
    (out / "manifest.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    dest = parser.parse_args().output
    dest.mkdir(exist_ok=False)
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        device="cpu",
        kit_args="--/persistent/isaac/asset_root/cloud=" + str(ROOT.parent.parent / "official"),
    ).app
    try:
        run(dest)
        print("COMPLETE", dest, flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()
