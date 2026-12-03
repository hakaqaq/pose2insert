"""Bounded near-hole rollout and update. All artifacts go under parallel-infra-v1."""

import json
from dataclasses import asdict
from time import perf_counter, time

import numpy as np
import torch

from . import infra_timing as timer, joint_ppo as p


def run_benchmark(env, mode, *, slots=None):
    directory = p.JOINT_CACHE / "parallel-infra-v1" / mode.removeprefix("infra-")
    directory.mkdir(parents=True, exist_ok=True)
    p.CACHE = directory
    c = p.Config()
    torch.manual_seed(c.seed)
    rng = np.random.default_rng(c.seed)
    dev = env.robot.device
    _, enc, dec = p.load_model(p.DIRECTORY, "stability_temporal_best.pt", dev)
    actor, critic = p.Actor(c).to(dev), p.Critic(c).to(dev)
    models = enc, dec, actor, critic
    trained = mode == "infra-trained"
    checkpoint = "near-hole-reset-v1/joint.pt" if trained else "continuation/joint.pt"
    weights = torch.load(p.JOINT_CACHE / checkpoint, map_location=dev, weights_only=True)
    if trained:
        critic.load_state_dict(weights["critic"])
    for key, m in zip(("encoder", "decoder", "actor"), models[:3]):
        m.load_state_dict(weights[key])
    joint = torch.optim.Adam(
        [
            dict(params=[*enc.parameters(), *dec.parameters()], lr=c.perception_lr),
            dict(params=actor.parameters(), lr=c.actor_lr),
        ]
    )
    value = torch.optim.Adam(critic.parameters(), lr=c.value_lr)
    renderer = p.CandidateRenderer(dev)
    with np.load(p.Path(__file__).with_name("data") / "inhand_00015.npz") as f:
        library = f["poses"]
    with np.load(p.DIRECTORY.parent / "ws-rgb/no_contact.npz") as f:
        bg = f["rgb"]
    extractor = p.RGBSupport()
    if mode == "infra-regression":
        from .infra_regression import regression

        return regression(directory.parent, models, renderer, library, env, c, dev)
    env.combine_contact_reads = mode not in ("infra-original", "infra-initial", "infra-trained", "infra-activity")
    evaluation = mode in ("infra-initial", "infra-trained")
    activity = mode == "infra-activity"
    timer.start(directory.parent / "cuda_intervals.so" if activity else None)
    budget = 40 if activity else c.batch
    start_wall_time = time()
    tick = perf_counter()
    n = 0
    rows, batch = [], []
    slot_rng = {}
    start_phys = env.ctx.current_time_step_index
    if slots:
        from .parallel_scene import collect_slots

        rows, batch, concurrency, slot_rng = collect_slots(slots, models, renderer, library, extractor, bg, c)
        n = sum(len(e.transitions) for e in batch)
        (directory / "concurrency.json").write_text(json.dumps(concurrency, indent=2))
    while not slots and (len(rows) < 4 if evaluation else n < budget):
        seed = env.cfg.evaluation_seeds[len(rows)] if evaluation else c.seed + int(activity) + len(rows)
        cap = env.cfg.horizon - 1 if evaluation else min(env.cfg.horizon - 1, budget - n)
        e = p.collect(
            env,
            models,
            renderer,
            library,
            extractor,
            bg,
            seed,
            cap,
            evaluation,
            batched_retrieval=mode not in ("infra-original", "infra-initial", "infra-trained", "infra-activity"),
        )
        row = p.episode_stats(e, 0)
        rows.append(row)
        e.save("eval" if evaluation else "bench")
        p.csvout("episodes.csv", rows)
        if e.transitions:
            batch.append(e)
            n += len(e.transitions)
        if len(rows) >= 8 and all(not r["steps"] for r in rows[-8:]):
            raise RuntimeError("Eight consecutive resets without a policy action")
    torch.cuda.synchronize()
    capture_s = perf_counter() - tick
    result = dict(actions=n, capture_s=capture_s, physics_ticks=env.ctx.current_time_step_index - start_phys)
    if not evaluation:
        with timer.region("update"):
            metrics = p.update(
                batch,
                models,
                (joint, value),
                renderer,
                env.sdf.to(dev),
                1,
                c,
                rng,
                shared_prefix=mode not in ("infra-original", "infra-activity"),
                parallel_training=bool(slots),
            )
        p.csvout("updates.csv", [metrics])
        with timer.region("checkpoint"):
            torch.save(
                dict(
                    config=asdict(c),
                    slot_rng=slot_rng,
                    shuffle_rng=rng.bit_generator.state,
                    joint_optimizer=joint.state_dict(),
                    value_optimizer=value.state_dict(),
                    **{k: m.state_dict() for k, m in zip(("encoder", "decoder", "actor", "critic"), models)},
                ),
                directory / "benchmark.pt",
            )
    result.update(timer.report())
    result["wall_s"] = perf_counter() - tick
    result["start_unix_s"] = start_wall_time
    (directory / "profile.json").write_text(json.dumps(result, indent=2))
    print("BENCH_COMPLETE", mode, n, result["wall_s"], flush=True)
