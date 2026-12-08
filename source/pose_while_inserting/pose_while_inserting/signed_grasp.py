"""Fixed signed grasp schedule on the original single-grasp first-frame path."""

import json
from pathlib import Path

import numpy as np
import torch

OUT = (
    Path.home()
    / ".cache/pose_while_inserting/joint-ppo/oracle-bridge-task-relative18-v1/signed-grasp-observability-v1"
)
SEEDS = (74091, 74092, 74093)
CONDITIONS = (
    ("center", 0.0),
    ("x", -0.30),
    ("x", -0.15),
    ("x", 0.15),
    ("x", 0.30),
    ("ry", -0.50),
    ("ry", -0.25),
    ("ry", 0.25),
    ("ry", 0.50),
)


def schedule():
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        z = 7 + rng.uniform(-0.15, 0.15)
        for order in rng.permutation(len(CONDITIONS)):
            axis, cmd = CONDITIONS[order]
            rows.append({"group": seed, "axis": axis, "cmd": cmd, "base_z_mm": z})
    return rows


def collect(app, ctx, robot, socket, plug, steps, faces, observation):
    from .contact_masks import RGBSupport
    from .grasp_00015 import demonstrate, reset_robot
    from .ws_observation import FirstFrames

    rows = schedule()

    class Records(FirstFrames):
        background = None
        hold_state = None

    records = Records()
    records.count = len(rows)
    records.splits = ["signed-diagnostic"] * len(rows)
    records.placements = [
        (
            (r["cmd"] * 0.001 if r["axis"] == "x" else 0.0, 0.0, r["base_z_mm"] * 0.001),
            np.deg2rad(r["cmd"] if r["axis"] == "ry" else 0.0),
        )
        for r in rows
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    parked = plug.data.default_root_state.clone()
    extract = RGBSupport()
    journal = OUT / "attempts.jsonl"
    prior = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    attempts = sum(r["status"] == "start" for r in prior)
    for retry in (False, True):
        for i, r in enumerate(rows):
            path = OUT / f"grasp_{i:02}.npz"
            if path.exists() or attempts >= 36:
                continue
            previous = sum(a["index"] == i and a["status"] == "start" for a in prior)
            if previous != int(retry):
                continue
            attempts += 1

            def log(status, row=r, index=i, attempt=attempts, **extra):
                event = dict(**row, index=index, attempt=attempt, status=status, **extra)
                with journal.open("a") as f:
                    f.write(json.dumps(event) + "\n")
                prior.append(event)

            log("start")
            torch.manual_seed(r["group"])
            plug.data.default_root_state.copy_(parked)
            reset_robot(robot, plug, robot.data.default_joint_pos, robot.data.default_joint_vel)
            ctx.forward()
            try:
                demonstrate(
                    app,
                    ctx,
                    robot,
                    socket,
                    plug,
                    steps,
                    faces,
                    observation=observation,
                    first_frames=records,
                    episode=i,
                )
            except RuntimeError as exc:
                if not any(
                    k in str(exc)
                    for k in (
                        "grasp lost",
                        "Loaded contact outside",
                        "missing loaded contact",
                        "Invalid or unloaded first frame",
                    )
                ):
                    log("error", reason=str(exc))
                    raise
                log("failure", reason=str(exc))
                continue
            f = records.frames.pop()
            f["available"] = f["valid"].any(axis=(1, 2))
            f["background"] = records.background
            f["observed"] = extract.extract(f["rgb"], f["background"], f["valid"], f["available"])
            state = {
                k: (v.detach().cpu().numpy().copy() if torch.is_tensor(v) else v)
                for k, v in records.hold_state.items()
            }
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **f, **r, **state)
            tmp.replace(path)
            log("ok", physics_step=int(f["physics_step"]))
