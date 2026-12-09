"""Paired readouts across archived encoder stages, without encoder or policy updates."""

from pathlib import Path
import shutil

import numpy as np
import torch
from bridge_exploration import write
from decoder_memory_delta import data_frame, Frame
from decoder_matched_two_pass import inputs
from decoder_signed_response import DEVICE, ROOT
from decoder_supervised import context, raw_pool
from pose_stage_diagnostic import errors
from memory_delta_probe import run as relative_probe

OUT = ROOT / "memory-qualification-v1"
CACHE = ROOT.parent.parent
GRID = (1e-6, 1e-4, 1e-2, 1.0, 100.0)


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.no_grad()
def absolute(ctx, folder):
    from scipy.spatial.transform import Rotation
    _, d = raw_pool()
    frames = [
        (s, int(d["episode"][i]), data_frame(d, i))
        for s in ("train", "validation")
        for i in np.flatnonzero(d["split"] == s)
    ]
    frames.extend(inputs(ctx[4], ctx[5]))
    train = np.array([s == "train" for s, _, _ in frames])
    val = np.array([s == "validation" for s, _, _ in frames])
    assert train.sum() == 48 and val.sum() == 8
    gt = np.stack([f["label_pose"][0] for _, _, f in frames]).astype(float)
    rots = Rotation.from_quat(np.roll(gt[:, 3:], -1, axis=1))
    origin = rots[train].mean()
    mean = gt[train, :3].mean(0)
    labels = np.column_stack(
        ((gt[:, :3] - mean) * 1000, (rots * origin.inv()).as_rotvec(degrees=True))
    )
    # Use the nearest training low to the mean, preserving a valid quaternion.
    low = torch.cat([f["low"] for s, _, f in frames if s == "train"])
    fixed_low = low[(low - low.mean(0)).square().sum(-1).argmin()].reshape(1, -1)
    rows = []
    for mode in ("train_prior", "native", "rgb_only", "low_only"):
        if mode == "train_prior":
            pred = np.broadcast_to(labels[train].mean(0), labels.shape)
            lam = None
        else:
            features = []
            for _, _, f in frames:
                record = dict(f)
                if mode == "rgb_only":
                    record["low"] = fixed_low
                if mode == "low_only":
                    record["images"] = torch.as_tensor(ctx[5][None])
                features.append(Frame(ctx, record).m.cpu().numpy().ravel())
            x = np.stack(features).astype(float)
            x -= x[train].mean(0)
            x /= np.sqrt((x[train] ** 2).sum(1).mean())
            kernel = x @ x[train].T
            best = (np.inf, 0)
            for lam_try in GRID:
                reg = np.linalg.solve(
                    kernel[train] + lam_try * np.eye(train.sum()),
                    labels[train] - labels[train].mean(0),
                )
                prediction = kernel @ reg + labels[train].mean(0)
                # Select using only validation, with displacement and geodesic directions in comparable units.
                residual = prediction[val] - labels[val]
                metric = np.linalg.norm(
                    residual / np.array([0.15, 0.15, 0.20, 0.25, 0.25, 0.25]), axis=1
                ).mean()
                if (metric, -lam_try) < best:
                    pred = prediction
                    lam = lam_try
                    best = (metric, -lam_try)
        pq = np.roll(
            (Rotation.from_rotvec(pred[:, 3:], degrees=True) * origin).as_quat(),
            1,
            axis=1,
        )
        poses = np.column_stack((mean + pred[:, :3] / 1000, pq))
        for (s, ep, f), p, g in zip(frames, poses, gt):
            err = errors(p, g, f["tcp_in_fixture"][0])
            rows.append(
                dict(
                    split=s,
                    episode=ep,
                    mode=mode,
                    lam=lam,
                    mm=err["mm"],
                    deg=err["deg"],
                    xy_mm=np.hypot(err["fixture_x"], err["fixture_y"]),
                    z_mm=abs(err["fixture_z"]),
                    strict=int(err["within"]),
                    **{k: err["tcp_" + k] for k in ("x", "y", "z", "rx", "ry", "rz")},
                )
            )
    write(folder / "absolute.csv", rows)


def run():
    from pose_while_inserting.first_frame_pose import Encoder

    ctx = context(DEVICE)
    checkpoints = [
        ("random71", 71),
        ("first192", CACHE / "first-pose/model.pt"),
        ("expanded500", CACHE / "first-pose/expanded_best.pt"),
        ("current", ROOT / "round_10.pt"),
        ("random72", 72),
        ("random73", 73),
    ]
    OUT.mkdir(exist_ok=False)
    metadata = []
    random_weights = None
    for name, source in checkpoints:
        dest = OUT / name
        dest.mkdir()
        if isinstance(source, int):
            torch.manual_seed(source)
            state = Encoder(ctx[0]).state_dict()
            if source == 71:
                random_weights = state
            steps = 0
        else:
            ck = read(source)
            state = ck["encoder"]
            steps = ck.get("steps", ck.get("step"))
        ctx[1].load_state_dict(state)
        ctx[1].eval().requires_grad_(False)
        delta = np.sqrt(
            sum(
                float((v.double() - random_weights[k].double()).square().sum())
                for k, v in state.items()
            )
        )
        if name == "first192":
            assert abs(delta - 1.2605) < 0.001 and steps == 192
        if name == "current":
            initial = read(ROOT / "round_00.pt")["encoder"]
            assert all(torch.equal(v, initial[k]) for k, v in state.items())
            for basename in (
                "probe_selection.csv",
                "probe_x.csv",
                "probe_signed.csv",
                "x_probe.npz",
            ):
                shutil.copyfile(
                    ROOT / "joint-pose-memory-delta-v1" / basename, dest / basename
                )
        else:
            relative_probe(ctx, dest)
        absolute(ctx, dest)
        metadata.append(
            dict(
                stage=name,
                source=str(source),
                stage_updates=steps,
                weight_delta_from_seed71=delta,
            )
        )
        write(OUT / "stages.csv", metadata)
        print(name, delta, flush=True)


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
