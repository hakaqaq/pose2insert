"""Fixed-budget four-slot continuation of the near-hole task."""

import os
from collections import Counter
from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from . import joint_ppo as p
from .parallel_scene import collect_slots

NEW_SEEDS = (69001, 69002, 69003, 69004)
SOURCE = "near-hole-reset-v1/joint.pt"


def eval_geometry(episode, env):
    keys = (
        "capture_axial_mm",
        "post_capture_max_advance_mm",
        "post_capture_end_advance_mm",
        "min_axial_abs_mm",
        "mean_xy_mm",
        "max_xy_mm",
        "mean_angle_deg",
        "max_angle_deg",
    )
    if env.progress_reward:
        keys += ("min_axial_step","xy_at_min_axial_mm","angle_at_min_axial_deg")
    if not episode.transitions:
        return dict.fromkeys(keys)
    d = episode.d
    pose = d["label_pose"][: episode.n]
    tcp_plug = np.tile(np.eye(4), (episode.n, 1, 1))
    tcp_plug[:, :3, :3] = Rotation.from_quat(pose[:, [4, 5, 6, 3]]).as_matrix()
    tcp_plug[:, :3, 3] = pose[:, :3]
    error = env.reward.inv_goal @ d["label_T_F_TCP"][: episode.n] @ tcp_plug
    z = error[:, 2, 3] * 1000
    xy = np.linalg.norm(error[:, :2, 3], axis=1) * 1000
    angle = np.rad2deg(Rotation.from_matrix(error[:, :3, :3]).magnitude())
    t = episode.transitions[-1]["first_capture_step"]
    capture = (float(z[t]), float(z[t] - z[t:].min()), float(z[t] - z[-1])) if t >= 1 else (None,) * 3
    nearest = int(np.abs(z).argmin())
    metrics = (*capture, abs(z).min(), xy.mean(), xy.max(), angle.mean(), angle.max())
    if env.progress_reward:
        metrics += (nearest, xy[nearest], angle[nearest])
    return dict(zip(keys, metrics, strict=True))


def plain(row):
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in row.items()}


def optimizer_step(opt):
    return int(next(iter(opt.state.values()))["step"].item()) if opt.state else 0


def train(slots, models, opts, renderer, library, extractor, bg, cfg, rng):
    directory = p.CACHE
    dev = slots[0].robot.device
    latest = directory / "joint.pt"
    resume = latest.is_file()
    saved = torch.load(latest if resume else p.JOINT_CACHE / SOURCE, map_location=dev, weights_only=True)
    joint, value = opts
    for key, module in zip(("encoder", "decoder", "actor", "critic"), models):
        module.load_state_dict(saved[key])
    for key, opt in zip(("joint_optimizer", "value_optimizer"), opts):
        opt.load_state_dict(saved[key])
    rng.bit_generator.state = saved["numpy_rng"]
    torch.set_rng_state(saved["torch_rng"].cpu())
    torch.cuda.set_rng_state(saved["cuda_rng"].cpu(), dev)
    history = saved["historical_rounds"] if resume else saved["round"]
    added = saved["added_round"] if resume else 0
    slot_rng = saved.get("slot_rng")
    stats, updates = (saved["stats"], saved["updates"]) if resume else ([], [])
    if history != 5 or (resume and (saved["config"] != asdict(cfg) or len(slot_rng) != len(slots))):
        raise ValueError("Incompatible parallel continuation state")
    if not resume and (
        saved["experiment"] != "near-hole-reset-v1"
        or saved["config"] | dict(seed=cfg.seed, batch=cfg.batch, rounds=cfg.rounds) != asdict(cfg)
    ):
        raise ValueError("Source checkpoint configuration differs from the near-hole policy")
    print(
        "RESTORED",
        SOURCE if not resume else latest,
        "history",
        history,
        "added",
        added,
        "optimizer_steps",
        [optimizer_step(opt) for opt in opts],
        "new_eval_seeds",
        NEW_SEEDS,
        flush=True,
    )
    del saved
    for r in range(added + 1, cfg.rounds + 1):
        start = perf_counter()
        before = [optimizer_step(opt) for opt in opts]
        rows, batch, trace, slot_rng = collect_slots(
            slots, models, renderer, library, extractor, bg, cfg, rng_states=slot_rng, round_id=r
        )
        torch.cuda.synchronize()
        collected = perf_counter()
        m = p.update(
            batch,
            models,
            opts,
            renderer,
            slots[0].sdf.to(dev),
            history + r,
            cfg,
            rng,
            parallel_training=True,
            gradient_probe=False,
        )
        slots[0].sdf.cpu()
        torch.cuda.synchronize()
        updated = perf_counter()
        steps = [optimizer_step(opt) - n for opt, n in zip(opts, before)]
        if (
            m["actions"] != cfg.batch
            or steps != [m["joint_steps"], m["minibatches"]]
            or any(row["seed"] in (*slots[0].cfg.evaluation_seeds, *NEW_SEEDS) for row in rows)
        ):
            raise RuntimeError("Invalid action budget, optimizer step count, or evaluation seed in rollout")
        counts = Counter(row["reason"] for row in rows)
        stats.extend(plain(row) for row in rows)
        precuts = trace["interrupted_preludes"]
        updates.append(
            plain(
                dict(
                    m,
                    added_round=r,
                    capture_s=collected - start,
                    update_s=updated - collected,
                    attempts=len(rows) + len(precuts),
                    prelude_cuts=len(precuts),
                    reset_failed=counts["reset_failed"],
                    batch_cut=counts["batch_cut"],
                    horizon=counts["horizon"],
                    terminated=sum(bool(e.transitions[-1]["terminated"]) for e in batch),
                    overload=counts["overload"],
                    hand_socket=counts["hand_socket"],
                    grasp_slip=counts["grasp_slip"],
                    pose_fail=sum(
                        n
                        for k, n in counts.items()
                        if k
                        not in ("reset_failed", "batch_cut", "horizon", "overload", "hand_socket", "grasp_slip")
                    ),
                    capture=sum(x["first_capture_step"] >= 0 for x in rows),
                    success=sum(x["first_success_step"] >= 0 for x in rows),
                )
            )
        )
        # The atomic latest link selects only complete on-policy rounds. Partial NPZs are never replayed.
        checkpoint = directory / f"round_{r:02d}.pt"
        tmp = directory / "joint.tmp"
        torch.save(
            dict(
                round=history + r,
                historical_rounds=history,
                added_round=r,
                experiment=directory.name,
                source=SOURCE,
                config=asdict(cfg),
                evaluation_seeds=NEW_SEEDS,
                slot_rng=slot_rng,
                stats=stats,
                updates=updates,
                interrupted_preludes=precuts,
                joint_optimizer=joint.state_dict(),
                value_optimizer=value.state_dict(),
                numpy_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(dev),
                **{k: m.state_dict() for k, m in zip(("encoder", "decoder", "actor", "critic"), models)},
            ),
            tmp,
        )
        tmp.replace(checkpoint)
        link = directory / "latest.tmp"
        link.unlink(missing_ok=True)
        os.symlink(checkpoint.name, link)
        link.replace(latest)
        p.csvout("training.csv", stats)
        p.csvout("updates.csv", updates)
        print("ROUND_COMPLETE", r, "of", cfg.rounds, updates[-1], flush=True)
        del batch
