"""Paired Actor input-scale diagnostic on physical 00015 bridge trajectories."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

ROOT = Path.home() / ".cache/pose_while_inserting/joint-ppo"
BASE = ROOT / "oracle-bridge-pgs-v1"
OUT = ROOT / "actor-scale-diagnostic-v1"
GROUPS = {
    "z": (0, 128),
    "q": (128, 135),
    "tcp": (135, 142),
    "goal": (142, 149),
    "error_p": (149, 152),
    "error_q": (152, 156),
    "previous_action": (156, 162),
    "inhand": (162, 169),
    "reference": (169, 175),
}
AXES = ("x", "y", "z", "rx", "ry", "rz")


def split():
    from pose_while_inserting.bridge_00015 import BRIDGE_GROUPS, bridge_group

    groups = {g: [] for g in BRIDGE_GROUPS}
    seed = 110001
    while min(map(len, groups.values())) < 8:
        entries = groups[bridge_group(seed)]
        if len(entries) < 8:
            entries.append(seed)
        seed += 1
    return [
        (s, g, "train" if i < 6 else "holdout") for g, seeds in groups.items() for i, s in enumerate(seeds)
    ]


def write(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def checkpoint(round_num=0):
    return torch.load(BASE / f"round_{round_num:02}.pt", map_location="cpu", weights_only=True)


def actor_for(weights, scaled=False):
    from pose_while_inserting import joint_ppo as p

    actor = p.Actor(p.Config(**weights["config"]), reference_policy=True).cuda().eval()
    actor.load_state_dict(weights["actor"])
    if scaled:
        actor.convert_to_precision()
    return actor


@torch.no_grad()
def load_frames(directory, enc=None):
    from pose_while_inserting.sequence_pose import memory_at

    rows = []
    for path in sorted(directory.glob("eval_*.npz")):
        with np.load(path) as f:
            if "action" not in f or not len(f["action"]):
                continue
            n = len(f["action"])
            assert f["previous_action"].shape[0] == n + 1
            np.testing.assert_array_equal(f["previous_action"][1:], f["action"])
            low = np.column_stack([f[k] for k in ("arm_q", "tcp_in_fixture", "opening_m", "previous_action")])
            if "frozen_z" in f:
                z = f["frozen_z"]
            else:
                d = {
                    "images": torch.from_numpy(f["rgb"]),
                    "low": torch.tensor(low, device="cuda", dtype=torch.float32),
                    "available": f["available"],
                }
                cache = {}
                z = (
                    torch.cat([memory_at(enc, d, t, enc.cfg.history, cache)[:, -1] for t in range(n)])
                    .cpu()
                    .numpy()
                )
            assert z.shape == (n, 128)
            rows.append(
                {
                    "z": z,
                    "low": low[:n],
                    "pose": f["label_pose"][:n],
                    "ref": f["reference_error"][:n],
                    "act": f["action"],
                    "pre": f["pre"],
                    "tf": f["label_T_F_TCP"][:n],
                    "seed": np.full(n, int(f["seed"])),
                    "t": np.arange(n),
                }
            )
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def inputs(actor, d):
    z, low, pose, ref = [
        torch.as_tensor(d[k], device="cuda", dtype=torch.float32) for k in ("z", "low", "pose", "ref")
    ]
    u, _ = actor.geometry_input(low, pose)
    return torch.cat([z, u, ref], 1)


def numbers(x):
    x = np.asarray(x)
    return dict(
        mean=float(x.mean()),
        std=float(x.std()),
        **dict(zip(("p05", "p50", "p95"), np.percentile(x, [5, 50, 95]))),
    )


def audits():
    from pose_while_inserting import joint_ppo as p

    weights = checkpoint()
    _, enc, _ = p.load_model(p.DIRECTORY, "stability_temporal_best.pt", "cuda")
    enc.load_state_dict(weights["encoder"])
    enc.eval().requires_grad_(False)
    legacy, precise = actor_for(weights), actor_for(weights, True)
    groups, columns, checks, responses = [], [], [], []
    for tag in ("align", "before", "after"):
        d = load_frames(BASE / tag, enc)
        x, xp = inputs(legacy, d), inputs(precise, d)
        with torch.no_grad():
            m, mp = legacy.head(x), precise.head(xp)
            # The servo has no behavior likelihood. Use the same nonzero Gaussian probe for both profiles there.
            pre = torch.tensor(d["pre"], device="cuda", dtype=m.dtype)
            pre = torch.where(torch.isfinite(pre), pre, m + 0.05)
            delta = lambda a, b: float((a - b).abs().max())
            row = {
                "tag": tag,
                "n": len(x),
                "mean": delta(m, mp),
                "std": delta(legacy.dist(m).scale, precise.dist(mp).scale),
                "tanh": delta(m.tanh(), mp.tanh()),
                "logp": delta(legacy.logprob(m, pre), precise.logprob(mp, pre)),
            }
            assert max(row[k] for k in ("mean", "std", "tanh", "logp")) < 1e-4
            checks.append(row)
        for rnd in (0, 5):
            actor = actor_for(checkpoint(rnd))
            xx = x.detach().requires_grad_()
            cmd = actor.head(xx).tanh()
            grad = torch.stack(
                [torch.autograd.grad(cmd[:, i].sum(), xx, retain_graph=i < 5)[0] for i in range(6)], 1
            )
            with torch.no_grad():
                if (tag, rnd) in (("before", 0), ("after", 5)):
                    torch.testing.assert_close(
                        cmd, torch.as_tensor(d["act"], device="cuda"), atol=2e-5, rtol=0
                    )
                for group, (a, b) in GROUPS.items():
                    g = xx[:, a:b].detach()
                    first = g @ actor.head[0].weight[:, a:b].T
                    # Replace one group by its real-state sample mean; other groups stay fixed.
                    centered = xx.detach().clone()
                    centered[:, a:b] = g.mean(0)
                    change = (cmd - actor.head(centered).tanh()).square().mean(0).sqrt()
                    groups.append(
                        dict(
                            tag=tag,
                            round=rnd,
                            group=group,
                            n=len(xx),
                            **numbers(g.cpu()),
                            norm=g.norm(dim=1).mean().item(),
                            linear_norm=first.norm(dim=1).mean().item(),
                            linear_centered_norm=(first - first.mean(0)).norm(dim=1).mean().item(),
                            gradient_norm=grad[:, :, a:b].flatten(1).norm(dim=1).mean().item(),
                            **{f"action_rms_{k}": float(v) for k, v in zip(AXES, change)},
                        )
                    )
                    if rnd == 0:
                        columns.extend(
                            dict(tag=tag, group=group, col=a + j, **numbers(col.cpu()))
                            for j, col in enumerate(g.T)
                        )
                responses.extend(direction_rows(tag, str(rnd), d, cmd.cpu().numpy()))
    write("input_groups.csv", groups)
    write("input_columns.csv", columns)
    write("initial_equivalence.csv", checks)
    write("archived_response.csv", responses)


def motion(d, action):
    from pose_while_inserting.ppo_env import Task
    from pose_while_inserting.sequence_capture import ACTION_M, ACTION_RAD
    from scipy.spatial.transform import Rotation

    c = Task()
    tcp = d["tf"]
    lever = (tcp[:, :3, :3] @ d["pose"][:, :3, None]).squeeze(-1)
    plug_rot = Rotation.from_matrix(tcp[:, :3, :3]) * Rotation.from_quat(d["pose"][:, [4, 5, 6, 3]])
    rv = plug_rot.as_rotvec()
    err = np.column_stack(((tcp[:, :3, 3] + lever) * 1000, np.rad2deg(rv)))
    dr = Rotation.from_rotvec(action[:, 3:] * ACTION_RAD) * Rotation.from_rotvec(
        d["ref"][:, 3:] * c.carry_rad
    )
    dp = action[:, :3] * ACTION_M + d["ref"][:, :3] * c.carry_m + dr.apply(lever) - lever
    return err, np.column_stack((dp * 1000, dr.as_rotvec(degrees=True)))


def direction_rows(tag, profile, d, action):
    err, change = motion(d, action)
    rows = []
    for j, axis in enumerate(AXES):
        for sign in (-1, 1):
            sel = err[:, j] * sign > 1e-6
            if np.any(sel):
                rows.append(
                    {
                        "dataset": tag,
                        "profile": profile,
                        "axis": axis,
                        "sign": sign,
                        "n": int(sel.sum()),
                        "mean_command": float(action[sel, j].mean()),
                        "mean_effect": float(change[sel, j].mean()),
                        "inward": float(np.mean(change[sel, j] * sign < 0)),
                    }
                )
    return rows


def fit():
    weights = checkpoint()
    assert not weights["joint_optimizer"]["state"] and not weights["value_optimizer"]["state"]
    plan = split()
    files = sorted((OUT / "teacher").glob("eval_*.npz"))
    assert {int(f.stem.split("_")[1]) for f in files} == {s for s, _, _ in plan}
    d = load_frames(OUT / "teacher")
    write(
        "split.csv",
        [{"seed": s, "group": g, "split": k, "actions": int((d["seed"] == s).sum())} for s, g, k in plan],
    )
    train = np.flatnonzero(np.isin(d["seed"], [s for s, _, k in plan if k == "train"]))
    held = np.flatnonzero(~np.isin(np.arange(len(d["act"])), train))
    # Fixed number of steps and same with-replacement draw for both profiles.
    schedule = np.random.default_rng(110000).choice(train, size=(500, 64))
    target = torch.tensor(d["act"], device="cuda")
    stats, responses, preds = [], [], []
    for scaled in (False, True):
        actor = actor_for(weights, scaled)
        name = actor.observation_profile
        x = inputs(actor, d).detach()
        opt = torch.optim.Adam(actor.head.parameters(), lr=3e-4)
        for indices in schedule:
            pred = actor.head(x[indices]).tanh()
            loss = (pred - target[indices]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            prediction = actor.head(x).tanh().cpu().numpy()
        for subset, index in (("train", train), ("holdout", held)):
            sd = {k: v[index] for k, v in d.items()}
            guess = prediction[index]
            err, effect = motion(sd, guess)
            rmse = np.sqrt(np.mean((guess - sd["act"]) ** 2, axis=0))
            row = dict(
                profile=name,
                subset=subset,
                n=len(index),
                episodes=len(set(sd["seed"])),
                **dict(zip(AXES, rmse)),
            )
            for label, sl, threshold in (("lateral", slice(0, 2), 0.15), ("rotation", slice(3, 6), 0.25)):
                dot = np.sum(err[:, sl] * effect[:, sl], axis=1)
                outside = np.linalg.norm(err[:, sl], axis=1) > threshold
                row[label + "_outside_n"] = int(outside.sum())
                row[label + "_outside_inward"] = float(np.mean(dot[outside] < 0)) if outside.any() else None
                row[label + "_inward"] = float(np.mean(dot < 0))
            stats.append(row)
            responses.extend(direction_rows(subset, name, sd, guess))
            responses.extend(direction_rows(subset, "teacher", sd, sd["act"]) if not scaled else [])
            for j, idx in enumerate(index):
                preds.append(
                    dict(
                        profile=name,
                        subset=subset,
                        seed=int(d["seed"][idx]),
                        step=int(d["t"][idx]),
                        **{
                            f"{k}_{axis}": float(a)
                            for k, v in (("teacher", sd["act"][j]), ("actor", guess[j]))
                            for axis, a in zip(AXES, v)
                        },
                    )
                )
        dest = OUT / (name + "_fit")
        dest.mkdir(exist_ok=True)
        torch.save(
            dict(
                weights,
                actor=actor.state_dict(),
                actor_observation_profile=name,
                purpose="supervised diagnostic",
                supervised_steps=len(schedule),
            ),
            dest / "actor.pt",
        )
    write("fit.csv", stats)
    write("signs.csv", responses)
    write("predictions.csv", preds)


def summarize_physics():
    from isaaclab.utils.math import quat_box_plus
    from pose_while_inserting.bridge_00015 import bridge_group
    from pose_while_inserting.joint_ppo import alignment_command
    from pose_while_inserting.ppo_env import Task

    closed_loop = []
    series = [(k, BASE / k) for k in ("align", "before", "after")]
    series += [(k, OUT / (k + "_eval")) for k in ("legacy", "precision")]
    scaled = ROOT / "oracle-bridge-scaled-v1"
    series += [
        (f"ppo_{k}", scaled / k) for k in ("before", "after") if (scaled / k / "evaluation.csv").exists()
    ]
    rows = []
    for method, folder in series:
        with (folder / "evaluation.csv").open() as stream:
            data = list(csv.DictReader(stream))
        if len(data) != 8 or len({r["seed"] for r in data}) != 8:
            raise ValueError(f"Incomplete fixed-seed evaluation in {folder}")
        for r in data:
            seed = int(r["seed"])
            entry = {
                "method": method,
                "seed": seed,
                "group": bridge_group(seed),
                "handoff": r["handoff"],
                "reason": r["reason"],
                "actions": r["steps"],
                "success_action": r["first_success_step"],
                "end_axial_mm": r["axial_mm"],
                "end_xy_mm": r["lateral_mm"],
                "end_angle_deg": r["angle_deg"],
            }
            if r["handoff"] == "True":
                with np.load(folder / f"eval_{seed}.npz") as f:
                    n = min(10, len(f["action"]))
                    if n:
                        d = {
                            "tf": f["label_T_F_TCP"][:n],
                            "pose": f["label_pose"][:n],
                            "ref": f["reference_error"][:n],
                        }
                        count = len(f["action"])
                        tcp, ref, pose = (
                            torch.as_tensor(f[key][:count], dtype=torch.float32, device="cuda")
                            for key in ("tcp_in_fixture", "reference_error", "label_pose")
                        )
                        base_p = tcp[:, :3] + ref[:, :3] * Task.carry_m
                        base_q = quat_box_plus(tcp[:, 3:], ref[:, 3:] * Task.carry_rad)
                        teacher = alignment_command(tcp, pose, base_p, base_q).cpu().numpy()
                        if method == "align":
                            entry["teacher_reconstruction_max_abs"] = float(
                                np.abs(teacher - f["action"]).max()
                            )
                        for start, stop in ((0, 10), (10, 50), (50, count)):
                            if start < count:
                                diff = f["action"][start:stop] - teacher[start:stop]
                                closed_loop.append(
                                    dict(
                                        method=method,
                                        seed=seed,
                                        reason=r["reason"],
                                        start=start,
                                        count=len(diff),
                                        rmse=float(np.sqrt(np.mean(diff**2))),
                                        **dict(zip(AXES, np.sqrt(np.mean(diff**2, axis=0)))),
                                    )
                                )
                        err, change = motion(d, f["action"][:n])
                        entry.update(
                            start_axial_mm=err[0, 2],
                            start_xy_mm=np.linalg.norm(err[0, :2]),
                            start_angle_deg=np.linalg.norm(err[0, 3:]),
                        )
                        for key, cols in (("xy", slice(0, 2)), ("rot", slice(3, 6))):
                            dot = (err[:, cols] * change[:, cols]).sum(1)
                            entry[key + "_inward_first10"] = float(np.mean(dot < 0))
            rows.append(entry)
    write("physics.csv", rows)
    write("executed_vs_servo.csv", closed_loop)
    with (OUT / "predictions.csv").open() as stream:
        examples = list(csv.DictReader(stream))
    paired = []
    for seed, group, subset in split():
        for profile in ("legacy", "precision"):
            ep = [r for r in examples if int(r["seed"]) == seed and r["profile"] == profile]
            if ep:
                error = np.array(
                    [[float(r["actor_" + a]) - float(r["teacher_" + a]) for a in AXES] for r in ep]
                )
                paired.append(
                    dict(
                        seed=seed,
                        group=group,
                        subset=subset,
                        profile=profile,
                        n=len(ep),
                        rmse=float(np.sqrt(np.mean(error**2))),
                        **dict(zip(AXES, np.sqrt(np.mean(error**2, axis=0)))),
                    )
                )
    write("episode_rmse.csv", paired)


def init_ppo():
    weights = checkpoint()
    assert (
        weights["round"] == 0
        and not weights["joint_optimizer"]["state"]
        and not weights["value_optimizer"]["state"]
    )
    dest = ROOT / "oracle-bridge-scaled-v1"
    dest.mkdir(exist_ok=True)
    if (dest / "round_00.pt").exists() or (dest / "joint.pt").exists():
        raise FileExistsError(dest)
    actor = actor_for(weights, True)
    torch.save(
        dict(
            weights,
            actor=actor.state_dict(),
            actor_observation_profile="precision",
            experiment=dest.name,
            source=str(BASE / "round_00.pt"),
        ),
        dest / "round_00.pt",
    )
    (dest / "joint.pt").symlink_to("round_00.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seeds", "inputs", "fit", "init-ppo", "results"))
    stage = parser.parse_args().stage
    if stage == "seeds":
        print(*[s for s, _, _ in split()])
    else:
        from isaaclab.app import AppLauncher

        app = AppLauncher(
            headless=True, kit_args=f"--/persistent/isaac/asset_root/cloud={ROOT.parent / 'official'}"
        ).app
        OUT.mkdir(exist_ok=True)
        {"inputs": audits, "fit": fit, "init-ppo": init_ppo, "results": summarize_physics}[stage]()
        app.close()
