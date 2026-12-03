"""Bounded reset/rollout benchmark with physical episodes spanning PPO updates."""

from collections import Counter
from copy import copy
from dataclasses import asdict, replace
from functools import partial
import json
from time import perf_counter

import numpy as np
import torch

from . import joint_ppo as p
from .parallel_scene import ModelRequests, dispatch_models, greenlets
from .parallel_train import SOURCE, optimizer_step, plain


def run_batches(
    slots, models, opts, renderer, library, extractor, bg, cfg, rng, rollout_budget=None
):
    n = len(slots)
    dev = slots[0].robot.device
    saved = torch.load(p.JOINT_CACHE / SOURCE, map_location=dev, weights_only=True)
    if saved["round"] != 5 or saved["experiment"] != "near-hole-reset-v1":
        raise ValueError("Expected original near-hole round 5")
    regression = rollout_budget is None and n == 4
    rounds, batch = rollout_budget or ((2, 8 * n) if regression else (1, 16 * n))
    cfg = replace(cfg, batch=batch, rounds=rounds, seed=80001)
    destination = p.CACHE / "joint.pt"
    if rollout_budget and destination.exists():
        raise FileExistsError(f"Bounded run already saved at {destination}")
    if saved["config"] | dict(batch=batch, rounds=cfg.rounds, seed=cfg.seed) != asdict(
        cfg
    ):
        raise ValueError("Incompatible source hyperparameters")
    for k, m in zip(("encoder", "decoder", "actor", "critic"), models):
        m.load_state_dict(saved[k])
    for k, opt in zip(("joint_optimizer", "value_optimizer"), opts):
        opt.load_state_dict(saved[k])
    rng.bit_generator.state = saved["numpy_rng"]
    print("FAST_SOURCE", SOURCE, [optimizer_step(o) for o in opts], flush=True)
    torch.set_rng_state(saved["torch_rng"].cpu())
    torch.cuda.set_rng_state(saved["cuda_rng"].cpu(), dev)
    del saved

    names = ("encoder", "decoder", "actor", "critic")
    shared = dict(zip(names, models))
    proxies = tuple(ModelRequests(m, k) for k, m in shared.items())
    gr = greenlets()
    segments, resets, summaries = [], [], []
    pending, starts, next_seeds = {}, {}, {}
    issued = version = carried = render_serial = 0

    def record(i, ep, status):
        env = slots[i]
        data = dict(
            slot=i,
            seed=ep.seed,
            status=status,
            physics_steps=env.ctx.current_time_step_index - env.reset_tick,
            wall_s=perf_counter() - env.reset_clock,
            init_id=ep.init_id,
        )
        data.update(env.near_sample, **env.boundary)
        if status == "handoff":
            assert env.reward.capture_step < 0 and env.reward.success_step < 0
            assert env.count == 0 and not env.previous.any() and ep.status[0] == "ok"
        resets.append(data)
        print("FAST_RESET", json.dumps(data), flush=True)

    def segment(ep, i, cut):
        start = starts.get(i, 0)
        if len(ep.transitions) > start:
            piece = copy(ep)
            piece.slot = i
            piece.update_start = start
            piece.transitions = ep.transitions.copy()
            if cut:
                assert not piece.transitions[-1]["terminated"]
                piece.transitions[-1] = dict(piece.transitions[-1], truncated=True)
            segments.append(piece)
        starts[i] = len(ep.transitions) if cut else 0

    def task(i):
        env = slots[i]
        # Fixed regression seeds are used only for the dedicated four-slot check.
        # Subsequent reset IDs and training-scale probes use the disjoint 80001+ stream.
        seq = i
        seed = 66201 + i if regression else cfg.seed + seq
        env.action_rng = torch.Generator(device=dev).manual_seed(cfg.seed + i)

        def reserve(t):
            nonlocal issued
            issued += 1
            return True

        def boundary(ep, t):
            nonlocal carried
            if t == 0:
                record(i, ep, "handoff")
            old = version
            gr.getcurrent().parent.switch(("boundary", ep))
            if old != version and t:
                assert env.ctx.current_time_step_index == ep.d["physics_step"][t]
                assert not ep.d["reset"][t] and len(ep.transitions) == t
                np.testing.assert_array_equal(
                    ep.d["previous_action"][t], ep.transitions[t - 1]["action"]
                )
                carried += 1
            return old != version

        attempts = 0
        while True:
            next_seeds[i] = cfg.seed + seq + n
            ep = p.collect(
                env,
                proxies,
                renderer,
                library,
                extractor,
                bg,
                seed,
                env.cfg.horizon - 1,
                False,
                policy_boundary=boundary,
                reserve_action=reserve,
            )
            if not ep.transitions and ep.init_id < 0:
                record(i, ep, getattr(ep, "reset_error", ep.reason))
                attempts += 1
                if attempts >= 3:
                    return
            else:
                attempts = 0
            segment(ep, i, False)
            if regression:
                # Each of the four fixed reset attempts occurs exactly once in this check.
                return
            seq += n
            seed = cfg.seed + seq

    workers = [gr.greenlet(partial(task, i)) for i in range(n)]

    def resume(i, *args):
        req = workers[i].switch(*args)
        if workers[i].dead:
            pending.pop(i, None)
        else:
            pending[i] = req

    try:
        for iteration in range(cfg.rounds):
            tic = perf_counter()
            issued = 0
            torch.cuda.reset_peak_memory_stats(dev)
            for model in models:
                model.eval()
            with torch.no_grad():
                if iteration == 0:
                    for i in range(n):
                        resume(i)
                while pending:
                    if dispatch_models(pending, resume, shared, Counter(), max_batch=2):
                        continue
                    render = [i for i, (kind, _) in pending.items() if kind == "render"]
                    if render:
                        slots[0].ctx.sim.render()
                        render_serial += 1
                        for i in render:
                            slots[i].ctx.tile_serial = render_serial
                            resume(i)
                        continue
                    ready = [
                        i for i, (kind, _) in pending.items() if kind == "boundary"
                    ]
                    if issued >= batch and all(
                        kind == "boundary" or slots[i].in_prelude
                        for i, (kind, _) in pending.items()
                    ):
                        for i in ready:
                            segment(pending[i][1], i, True)
                        break
                    if ready:
                        assert slots[0].ctx.current_time_step_index % 5 == 0
                        for i in ready:
                            resume(i)
                        continue
                    if not all(kind == "physics" for kind, _ in pending.values()):
                        raise RuntimeError("Unknown cooperative request")
                    slots[0].ctx.sim.step(
                        render=any(flag for _, flag in pending.values())
                    )
                    for i in list(pending):
                        resume(i)
            if not segments or not pending:
                raise RuntimeError("No viable rollout; inspect FAST_RESET records")
            torch.cuda.synchronize()
            collected = perf_counter()
            actual = sum(len(e.transitions) - e.update_start for e in segments)
            if not (batch <= actual == issued):
                raise RuntimeError(f"Invalid action accounting: {actual=} {issued=}")
            with torch.enable_grad():
                result = p.update(
                    segments,
                    models,
                    opts,
                    renderer,
                    slots[0].sdf.to(dev),
                    iteration + 6,
                    cfg,
                    rng,
                    parallel_training=True,
                    gradient_probe=False,
                )
            slots[0].sdf.cpu()
            torch.cuda.synchronize()
            duration = perf_counter() - collected
            assert result["actions"] == actual
            summary = plain(
                dict(
                    result,
                    envs=n,
                    global_target=batch,
                    collect_s=collected - tic,
                    update_s=duration,
                    peak_torch_MiB=torch.cuda.max_memory_reserved(dev) / 2**20,
                    continued=carried,
                    crossed_segments=sum(e.update_start > 0 for e in segments),
                )
            )
            summaries.append(summary)
            p.csvout("updates.csv", summaries)
            print("FAST_UPDATE", summary, flush=True)
            if rollout_budget:
                tmp = destination.with_suffix(".tmp")
                torch.save(
                    dict(
                        source=SOURCE,
                        round=6 + iteration,
                        added_round=iteration + 1,
                        config=asdict(cfg),
                        next_seeds=next_seeds,
                        action_rng=[env.action_rng.get_state() for env in slots],
                        numpy_rng=rng.bit_generator.state,
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(dev),
                        joint_optimizer=opts[0].state_dict(),
                        value_optimizer=opts[1].state_dict(),
                        **{k: m.state_dict() for k, m in shared.items()},
                    ),
                    tmp,
                )
                tmp.replace(destination)
            segments.clear()
            version += 1
        if regression and not (carried and summaries[-1]["crossed_segments"]):
            raise RuntimeError("No physical episode continued into the second update")
    finally:
        for worker in workers:
            if not worker.dead:
                worker.throw(gr.GreenletExit)
        (p.CACHE / "resets.json").write_text(json.dumps(resets))
