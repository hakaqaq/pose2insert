"""Bounded reset/rollout benchmark with physical episodes spanning PPO updates."""

from collections import Counter
from copy import copy
from dataclasses import asdict, replace
from functools import partial
import csv
import json
import os
import signal
from pathlib import Path
from .infra_timing import ExclusiveWall
from time import perf_counter

import numpy as np
import torch

from . import joint_ppo as p
from .bridge_00015 import bridge_group, bridge_update_stats, exploration_stats
from .parallel_scene import ModelRequests, dispatch_models, greenlets
from .parallel_train import SOURCE, optimizer_step, plain, eval_geometry


def run_batches(
    slots, models, opts, renderer, library, extractor, bg, cfg, rng, rollout_budget=None, *, training_paths=None, saved=None
):
    n = len(slots)
    dev = slots[0].robot.device
    rounds, batch, online, fragments, resume_saved = rollout_budget or (
        None,
        None,
        8,
        4,
        False,
    )
    training = rounds is not None
    regression = not training and n == 4
    if not training:
        rounds, batch = (2, 8 * n) if regression else (1, 16 * n)
    frozen_control = training_paths[7] if training_paths and len(training_paths)>7 else None
    seed = saved["config"]["seed"] if frozen_control else 80001
    cfg = replace(cfg, batch=batch, rounds=rounds, seed=seed)
    mixed = slots[0].reset_distribution == "mixed"
    easy = slots[0].reset_distribution == "success_neighborhood"
    target_kl = .01 if mixed or easy or slots[0].success_terminal else None
    progress = slots[0].progress_reward
    source = slots[0].reward.source if progress else SOURCE
    privileged = bool(training_paths and len(training_paths)>3 and training_paths[3])
    fork = bool(training_paths and training_paths[2])
    previous_rounds = 0 if progress else 5
    bridge_budget_50 = bool(training_paths and len(training_paths) > 5 and training_paths[5])
    joint_tactile = bool(training_paths and len(training_paths) > 6 and training_paths[6])
    if progress:
        round_limit = 40 if frozen_control else 60 if joint_tactile else 30 if privileged and slots[0].inserted_at_horizon else 50 if bridge_budget_50 else 20
        if n != 64 or not training or rounds > round_limit:
            raise ValueError(f"Progress experiment requires 64 slots and at most {round_limit} rounds")
        if not json.loads((p.JOINT_CACHE / slots[0].reward.experiment / "reward-check.json").read_text())["passed"]:
            raise ValueError("Progress reward has not passed the physical ranking check")
    archive_only = bool(training_paths and len(training_paths)>4 and training_paths[4])
    if archive_only and (p.CACHE / 'batch.npz').exists():
        raise FileExistsError('Diagnostic batch already exists; replay the archive')
    if slots[0].success_terminal:
        assert len({id(env.reward) for env in slots}) == n
        assert len({id(env) for env in slots}) == n
    destination = p.CACHE / "joint.pt"
    if training_paths and not resume_saved:
        source = str(Path(training_paths[1]).expanduser().resolve(strict=True))
        if Path(source).parent == p.CACHE or any((p.CACHE / f).exists() for f in ("updates.csv", "episodes.csv")):
            raise ValueError("Warm-start training needs a separate unused result directory")
    if training and destination.exists() and not resume_saved:
        raise FileExistsError(f"Use --resume to continue {destination}")
    if saved is None:
        saved = torch.load(destination if resume_saved else p.JOINT_CACHE / source, map_location=dev, weights_only=True)
    if bool(frozen_control) != ("adaptation" in saved):
        raise ValueError("Expected matching frozen control mode")
    if frozen_control:
        from .task_checkpoint import validate_round, perception_digest, verify_equal
        import hashlib
        validate_round(saved, saved["round"])
        adaptation = saved["adaptation"]
        origin = Path(saved["source"])
        if (not resume_saved or rounds != 40 or saved["control_pose_source"] != frozen_control
                or saved["execution"] != dict(online=online, fragments=fragments)
                or hashlib.sha256(origin.read_bytes()).hexdigest() != adaptation["source_sha256"]):
            raise ValueError("Incompatible frozen adaptation checkpoint")
        baseline = torch.load(origin, map_location="cpu", weights_only=True)
        assert perception_digest(baseline) == adaptation["perception_sha256"]
        assert baseline["update_schedule"] == saved["update_schedule"]
        assert baseline["config"] | dict(seed=seed, rounds=40) == saved["config"]
        if saved["round"] == 30:
            for key in ("actor", "critic", "joint_optimizer", "value_optimizer"):
                verify_equal(baseline[key], saved[key])
    if any(env.action_profile != saved.get("action_profile", "tcp-centric") for env in slots):
        raise ValueError("Training action profile differs from checkpoint")
    models[2].set_observation_profile(saved.get("actor_observation_profile", "legacy"))
    if saved.get("reward_config", {}).get("profile", "sdf-progress") != slots[0].reward_profile:
        raise ValueError("Training reward profile differs from checkpoint")
    from .critic_study import check_profile
    check_profile(saved, slots[0])
    bridge_exploration = saved.get("bridge_exploration", False)
    if bridge_exploration:
        cfg = replace(cfg, initial_log_std=saved["config"]["initial_log_std"])
    profile = p.reference_profile() if slots[0].reference_policy else None
    if saved.get("controller_profile") != profile:
        raise ValueError("Training controller/input profile differs from checkpoint")
    if saved.get("success_terminal", False) != slots[0].success_terminal:
        raise ValueError("Training and checkpoint success termination differ")
    schedule = p.UpdateSchedule.from_checkpoint(cfg, saved)
    completed = saved["added_round"] if resume_saved else 0
    old_actions = saved.get("cumulative_actions", 0) if resume_saved else 0
    starting_18d_continuation = (
        bridge_budget_50 and completed == 10 and saved["experiment"] == "oracle-bridge-task-relative18-v1"
        and p.CACHE.name == "oracle-bridge-task-relative18-budget50-v1"
    )
    if bridge_budget_50:
        original_b = saved["experiment"] == "oracle-bridge-pose-progress-v1" and models[2].observation_profile == "precision"
        task18 = (starting_18d_continuation or saved["experiment"] == "oracle-bridge-task-relative18-budget50-v1") and models[2].observation_profile == p.Actor.TASK_PROFILE
        if not (resume_saved and bridge_exploration and (original_b or task18)
                and 10 <= completed <= rounds == 50
                and saved["execution"] == dict(online=online, fragments=fragments)):
            raise ValueError("Expected a supported Bridge round 10 or later continuation checkpoint")
        last = saved["summaries"][-1]
        print("PHYSICS_RESTART", dict(after_round=completed, continuing=last["continuing_episodes"],
              prelude=last["in_prelude"], new_world=True, seed_slots=len(saved["next_seeds"])), flush=True)
    starting_tactile = (joint_tactile and completed == 30 and saved["experiment"] == "oracle-bridge-task-relative18-budget50-v1"
                        and saved.get("privileged_actor") is True and p.CACHE.name == "tactile-bridge-task-relative18-joint30-v1")
    if joint_tactile != bool(saved.get("joint_tactile")) and not starting_tactile:
        raise ValueError("Checkpoint and requested perception training modes differ")
    if joint_tactile and not (resume_saved and not privileged and models[2].observation_profile == p.Actor.TASK_PROFILE
                              and 30 <= completed <= rounds == 60 and saved["execution"] == dict(online=online, fragments=fragments)):
        raise ValueError("Expected the 18D round-30 source or its joint tactile continuation")
    if resume_saved:
        if training_paths:
            source = saved["source"]
        if (
            saved.get("reset_distribution", "original") != slots[0].reset_distribution
            or (saved.get("privileged_actor", False) != privileged and not starting_tactile)
            or (saved["experiment"] != p.CACHE.name and not (starting_18d_continuation or starting_tactile))
            or saved.get("log_force_only", False) != slots[0].log_force_only
            or saved.get("execution_mode", "leaky") != slots[0].execution_mode
            or saved["source"] != source
            or saved["num_envs"] != n
            or completed > rounds
            or saved["config"]["batch"] != batch
        ):
            raise ValueError("Incompatible continuation checkpoint")
    elif training_paths:
        if saved.get("reward_config", {}).get("version") != slots[0].reward.experiment:
            raise ValueError("Warm-start checkpoint uses a different reward")
    elif progress:
        if saved["round"] != 7 or saved["experiment"] != "batched64-v1":
            raise ValueError("Expected fixed round_07.pt")
    elif saved["round"] != 5 or saved["experiment"] != "near-hole-reset-v1":
        raise ValueError("Expected original round 5")
    if saved["config"] | dict(batch=batch, rounds=rounds, seed=cfg.seed) != asdict(cfg):
        raise ValueError("Incompatible source hyperparameters")
    if fork and (saved["num_envs"] != n or saved.get("execution_mode", "leaky") != slots[0].execution_mode):
        raise ValueError("Fork requires a matching physical slot count and execution mode")
    warm_start = progress and not resume_saved and not fork
    for k, m in zip(("encoder", "decoder", "actor", "critic"), models[:3] if warm_start and not training_paths else models):
        m.load_state_dict(saved[k])
    if privileged or frozen_control:
        for module in models[:2]:
            module.requires_grad_(False).eval()
    if joint_tactile:
        for module in models:
            module.requires_grad_(True)
        print("JOINT_TACTILE", dict(pose="predicted", source_round=completed, perception_lr=saved["joint_optimizer"]["param_groups"][0]["lr"],
                                    trainable=[sum(p.numel() for p in m.parameters() if p.requires_grad) for m in models]), flush=True)
    if not warm_start:
        for k, opt in zip(("joint_optimizer", "value_optimizer"), opts):
            opt.load_state_dict(saved[k])
        rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"].cpu())
        torch.cuda.set_rng_state(saved["cuda_rng"].cpu(), dev)
    if frozen_control:
        for name, model in zip(("encoder", "decoder", "actor", "critic"), models):
            verify_equal(model.state_dict(), saved[name])
        for key, opt in zip(("joint_optimizer", "value_optimizer"), opts):
            verify_equal(opt.state_dict(), saved[key])
        verify_equal(rng.bit_generator.state, saved["numpy_rng"])
        verify_equal(torch.get_rng_state(), saved["torch_rng"])
        verify_equal(torch.cuda.get_rng_state(dev), saved["cuda_rng"])
        print("FROZEN_RESUME_VERIFIED", completed, frozen_control, adaptation, flush=True)
    print(
        "FAST_SOURCE",
        str(destination.resolve()) if resume_saved else str(p.JOINT_CACHE / source),
        dict(source_round=saved["round"], execution_mode=slots[0].execution_mode, loaded_critic=bool(training_paths or not warm_start), goal_round=previous_rounds+rounds, completed_actions=old_actions, log_force_only=slots[0].log_force_only, fork=fork),
        [optimizer_step(o) for o in opts],
        flush=True,
    )
    resume_rng = saved["action_rng"] if resume_saved or fork else None
    seed_cursor = saved["next_seeds"] if resume_saved or fork else {}
    summaries = saved.get("summaries", []) if resume_saved else []
    # The final duration of the atomic checkpoint write is available in the CSV
    # immediately after saving. Retain that measurement on process restart.
    if resume_saved and (p.CACHE / "updates.csv").exists():
        with (p.CACHE / "updates.csv").open() as stream:
            durations = {
                int(row["round"]): row.get("save_s") for row in csv.DictReader(stream)
            }
        for row in summaries:
            if durations.get(row["round"]):
                row["save_s"] = float(durations[row["round"]])
    resets = saved.get("resets", []) if resume_saved else []
    finished = saved.get("finished", []) if resume_saved else []
    actor_init_seed = saved.get("actor_init_seed")
    del saved
    if mixed and not privileged:
        from .execution_check import policy_probe
        for module in models:
            module.eval()
        if not completed:
            initial_probe = policy_probe(models, renderer, p.CACHE, "initial",
                                         p.JOINT_CACHE / "nominal-force-log-v1/round_05.pt")
            print("INITIAL_PROBE", initial_probe, flush=True)
    if training and not completed and not progress:
        from .infra_regression import execution_batches

        check = execution_batches(
            models, renderer, slots[0].sdf.to(dev), cfg, (p.JOINT_CACHE / SOURCE).parent
        )
        slots[0].sdf.cpu()
        (p.CACHE / "batch_check.json").write_text(json.dumps(check))
        print("BATCH_CHECK", check, flush=True)

    names = ("encoder", "decoder", "actor", "critic")
    shared = dict(zip(names, models))
    proxies = tuple(ModelRequests(m, k) for k, m in shared.items())
    gr = greenlets()
    segments = []
    labels = ["reset"] * n

    def stage(i, label):
        labels[i] = label
        clock.use(label)

    def shared_time(ids):
        clock.use(tuple(labels[i] for i in ids))

    pending, starts, next_seeds = {}, {}, {}
    issued = version = carried = render_serial = 0

    def record(i, ep, status):
        env = slots[i]
        data = dict(
            slot=i, reset_source=env.reset_source,
            seed=ep.seed,
            status=status,
            physics_steps=env.ctx.current_time_step_index - env.reset_tick,
            wall_s=perf_counter() - env.reset_clock,
            init_id=ep.init_id,
        )
        data.update(env.near_sample, **env.boundary)
        if status == "handoff":
            assert env.reward.capture_step == (0 if env.goal_reset else -1) and env.reward.success_step < 0
            assert env.count == 0 and not env.previous.any() and ep.status[0] == "ok"
        # The same JSON values go to telemetry and the weights-only checkpoint.
        text = json.dumps(data)
        resets.append(json.loads(text))
        print("FAST_RESET", text, flush=True)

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
        seq = seed_cursor.get(i, cfg.seed + i) - cfg.seed
        seed = 66201 + i if regression else cfg.seed + seq
        env.action_rng = torch.Generator(device=dev).manual_seed(cfg.seed + i)

        if resume_rng is not None:
            env.action_rng.set_state(resume_rng[i].cpu())
            if frozen_control:
                verify_equal(env.action_rng.get_state(), resume_rng[i])

        def reserve(t):
            nonlocal issued
            issued += 1
            history_counts["full" if t + 1 >= models[0].cfg.history else "short"] += 1
            return True

        def boundary(ep, t):
            nonlocal carried
            if t == 0:
                record(i, ep, "handoff")
            if env.reference_policy:
                desired = tuple(x.clone() for x in env.desired)
                if not t:
                    np.testing.assert_allclose(ep.d["reference_error"][0], 0., atol=2e-4)
            old = version
            gr.getcurrent().parent.switch(("boundary", ep))
            if old != version and t:
                assert env.ctx.current_time_step_index == ep.d["physics_step"][t]
                assert not ep.d["reset"][t] and len(ep.transitions) == t
                np.testing.assert_array_equal(
                    ep.d["previous_action"][t], ep.transitions[t - 1]["action"]
                )
                if env.reference_policy:
                    assert all(torch.equal(a, b) for a, b in zip(desired, env.desired))
                    if env.reward_profile in ("joint-alignment", "inserted-at-horizon"):
                        last = ep.transitions[-1]
                        assert (env.reward.ticks, env.reward.alignment_step, env.reward.alignment_physics) == (
                            last["alignment_ticks"], last["alignment_step"], last["alignment_physics"])
                    np.testing.assert_array_equal(ep.d["reference_error"][t], env.reference_observation(*env.measured()))
                carried += 1
            return old != version

        attempts = 0
        while True:
            attempts_started[iteration] += 1
            if env.reset_distribution == "bridge":
                attempts_started[iteration,bridge_group(seed)] += 1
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
                pose_ablation='privileged_actor' if privileged else None,
                policy_boundary=boundary, frozen_control=frozen_control,
                reserve_action=reserve,
                stage=partial(stage, i),
            )
            if not ep.transitions and (ep.init_id < 0 or frozen_control):
                record(i, ep, getattr(ep, "reset_error", ep.reason))
                attempts += 1
                if attempts >= 3:
                    return
            else:
                attempts = 0
            if ep.transitions:
                finished.append(
                    plain(dict(p.episode_stats(ep, previous_rounds + iteration + 1), slot=i, **eval_geometry(ep, env)))
                )
            segment(ep, i, False)
            if regression:
                # Each of the four fixed reset attempts occurs exactly once in this check.
                return
            seq += n
            seed = cfg.seed + seq

    workers = [gr.greenlet(partial(task, i)) for i in range(n)]

    def resume(i, *args):
        clock.use(labels[i])
        req = workers[i].switch(*args)
        clock.use("scheduler")
        if workers[i].dead:
            pending.pop(i, None)
        else:
            pending[i] = req

    def actor_steps():
        param = next(models[2].parameters())
        return int(opts[0].state.get(param, {}).get('step', 0))

    attempts_started = Counter()
    stop_requested = False
    def stop_after_update(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print("STOP_REQUESTED", signum, "saving at update boundary", flush=True)

    handlers = {sig: signal.signal(sig, stop_after_update) for sig in (signal.SIGTERM, signal.SIGINT)} if training else {}
    try:
        for iteration in range(completed, cfg.rounds):
            local_round = previous_rounds + iteration + 1
            reset_start, finished_start = len(resets), len(finished)
            counts, history_counts, wave_s, wave_actions = (
                Counter(),
                Counter(),
                Counter(),
                Counter(),
            )
            prior_wave = None
            clock = ExclusiveWall()
            before_updates = [actor_steps(), optimizer_step(opts[1])]
            carried = 0
            first_tic = perf_counter()
            first_handoff = None
            tic = perf_counter()
            issued = 0
            torch.cuda.reset_peak_memory_stats(dev)
            for model in models:
                model.eval()
            with torch.no_grad():
                if iteration == completed:
                    for i in range(n):
                        resume(i)
                while pending:
                    if dispatch_models(
                        pending,
                        resume,
                        shared,
                        counts,
                        max_batch=online,
                        on_call=shared_time,
                    ):
                        continue
                    render = [i for i, (kind, _) in pending.items() if kind == "render"]
                    if render:
                        shared_time(render)
                        slots[0].ctx.sim.render()
                        render_serial += 1
                        for i in render:
                            slots[i].ctx.tile_serial = render_serial
                            resume(i)
                        continue
                    ready = [
                        i for i, (kind, _) in pending.items() if kind == "boundary"
                    ]
                    boundary_done = issued >= batch and all(
                        kind == "boundary" or slots[i].in_prelude
                        for i, (kind, _) in pending.items()
                    )
                    if ready or boundary_done:
                        now = perf_counter()
                        if prior_wave is not None:
                            when, label, num = prior_wave
                            wave_s[label] += now - when
                            wave_actions[label] += issued - num
                        lens = [pending[i][1].n for i in ready]
                        label = (
                            "full"
                            if min(lens, default=0) >= 30
                            else "short"
                            if max(lens, default=0) < 30
                            else "mixed"
                        )
                        prior_wave = (now, label, issued)
                        if first_handoff is None and ready:
                            first_handoff = now - first_tic
                    if boundary_done:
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
                    shared_time(list(pending))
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
            if archive_only:
                from .oracle_batch import save_batch
                save_batch(p.CACHE, segments, source, rng, cfg)
                print("ORACLE_BATCH_COMPLETE", actual, flush=True)
                return
            clock.use("optimizer")
            with torch.enable_grad():
                result = p.update(
                    segments,
                    models,
                    opts,
                    renderer,
                    slots[0].sdf.to(dev),
                    local_round,
                    cfg,
                    rng,
                    parallel_training=True,
                    gradient_probe=False,
                    prefix_width=online,
                    fragment_width=fragments, target_kl=target_kl,
                    timing=clock, privileged=privileged, schedule=schedule, frozen_control=frozen_control,
                )
            slots[0].sdf.cpu()
            torch.cuda.synchronize()
            duration = perf_counter() - collected
            assert result["actions"] == actual
            if frozen_control:
                for name, module in zip(("encoder","decoder"), models[:2]):
                    assert not any(m.training for m in module.modules())
                    assert all(not v.requires_grad and v.grad is None and v not in opts[0].state
                               for v in module.parameters())
                    verify_equal(module.state_dict(), baseline[name])
                assert result["d_actor"] > 0 and result["d_critic"] > 0
                result.update(perception_verified=True, perception_trainable=False,
                              control_pose_source=frozen_control, perception_adam_steps=0)
            clock.use("save")
            old_actions += actual
            assert sum(history_counts.values()) == actual
            summary = plain(
                dict(
                    result,
                    log_force_only=slots[0].log_force_only, execution_mode=slots[0].execution_mode,
                    save_s=None,
                    envs=n,
                    online=online,
                    fragment_width=fragments,
                    cumulative_actions=old_actions,
                    first_ready_s=first_handoff,
                    phase_s=dict(clock.totals),
                    history_actions=dict(history_counts),
                    wave_s=dict(wave_s),
                    wave_actions=dict(wave_actions),
                    model_batches=dict(counts),
                    joint_updates=actor_steps() - before_updates[0],
                    critic_updates=optimizer_step(opts[1]) - before_updates[1],
                    peak_allocated_MiB=torch.cuda.max_memory_allocated(dev) / 2**20,
                    global_target=batch,
                    collect_s=collected - tic,
                    update_s=duration,
                    peak_torch_MiB=torch.cuda.max_memory_reserved(dev) / 2**20,
                    continued=carried,
                    crossed_segments=sum(e.update_start > 0 for e in segments),
                )
            )
            outcomes = Counter(r["status"] for r in resets[reset_start:])
            ends = finished[finished_start:]
            transitions = [t for e in segments for t in e.transitions[e.update_start:]]
            if slots[0].action_profile == "plug-centric":
                fields = ("policy_action", "executed_tcp_action", "effective_plug_action", "pre", "logp",
                          "action_alpha", "command_lever_F", "tcp_target_F", "old_mean")
                if joint_tactile or frozen_control:
                    fields += ("behavior_pose",)
                if frozen_control:
                    fields += ("actor_input", "old_log_std", "terminated", "truncated", "next_value",
                               "reward", "value", "ret", "adv", "inserted", "natural_last",
                               "success_event", "substeps", "first_capture_reward", "lip_N", "hand_N")
                if slots[0].reward_profile in ("joint-alignment", "inserted-at-horizon"):
                    fields += ("initial_aligned", "first_joint_alignment_reward", "alignment_step", "alignment_physics",
                               "alignment_z_m","alignment_xy_m","alignment_angle_rad","left_alignment",
                               "alignment_ticks","alignment_tick_mask","substeps","success_event","alignment_credit")
                trace = {k: np.asarray([t[k] for t in transitions]) for k in fields}
                index = [(e.slot, e.seed, j, e.d["physics_step"][j]) for e in segments
                         for j in range(e.update_start, len(e.transitions))]
                if frozen_control:
                    trace.update(adaptation_trace(segments, frozen_control))
                np.savez_compressed(p.CACHE / f"action_round_{local_round:02d}.npz",
                                    slot_seed_action_physics=np.asarray(index), **trace)
                alpha = trace["action_alpha"]
                summary.update(action_profile="plug-centric", alpha_scaled=int((alpha < 1).sum()),
                               alpha_min=float(alpha.min()), alpha_mean=float(alpha.mean()))
            err_sum = valid_pose = 0
            for e in segments:
                for t in range(e.update_start, len(e.transitions)):
                    if not privileged and frozen_control != "gt" and e.status[t] == "ok":
                        mm, rad = p.pose_errors(np.asarray(e.online_pose[t], dtype=float)[None], e.d["label_pose"][t])
                        err_sum += float(1000 * np.hypot(mm[0], p.GRIP_Z * rad[0]))
                        valid_pose += 1
            summary.update(
                reset_outcomes=dict(outcomes), reset_resolved=sum(outcomes.values()),
                reset_started=attempts_started[iteration],
                ended=len(ends), endings=dict(Counter(e["reason"] for e in ends)),
                continuing_episodes=len(ready), in_prelude=sum(slots[i].in_prelude for i in pending),
                capture=sum(t["first_capture_reward"] for t in transitions),
                precise_success=sum(t.get("success_event", bool(t["success_reward"])) for t in transitions),
                dense_weighted=sum(t["dense_reward_weighted"] for t in transitions),
                total_reward=sum(t["reward"] for t in transitions),
                success_terminal=slots[0].success_terminal, privileged_actor=privileged, online_pose_valid=None if privileged or frozen_control == "gt" else valid_pose, online_pose_D_mm=err_sum / valid_pose if valid_pose else None,
            )
            if slots[0].inserted_at_horizon:
                summary["inserted_success"] = summary.pop("precise_success")
            if slots[0].reset_distribution == "bridge":
                groups = bridge_update_stats(segments, models[3])
                for group, stats in groups.items():
                    rr = [r for r in resets[reset_start:] if r["reset_source"] == group]
                    ended = [r for r in ends if r["difficulty"] == group]
                    subset = [e for e in segments if e.difficulty == group and len(e.transitions) > e.update_start]
                    if bridge_exploration and subset:
                        stats.update(exploration_stats(subset))
                        stats["success_per_1000_actions"] = 1000 * stats["success"] / stats["actions"]
                        stats["safety_ends"] = sum(r["reason"] not in ("success", "horizon") for r in ended)
                    stats.update(reset_started=attempts_started[iteration,group], resolved=len(rr),
                                 handoffs=sum(r["status"]=="handoff" for r in rr), ended=len(ended),
                                 ongoing=sum(pending[i][1].difficulty==group for i in ready))
                summary["bridge_groups"] = groups
            if profile:
                active = [slots[i] for i in ready]
                for component in range(2):
                    assert len({env.desired[component].data_ptr() for env in active}) == len(active)
                assert len({id(env.previous) for env in active}) == len(active)
                ref = np.concatenate([e.d["reference_error"][e.update_start:len(e.transitions)] for e in segments])
                norms = np.linalg.norm(ref.reshape(-1, 2, 3), axis=2)
                summary.update(reference_mean=ref.mean(0).tolist(), reference_std=ref.std(0).tolist(),
                               reference_p05_p50_p95=np.percentile(ref, [5, 50, 95], axis=0).tolist(),
                               reference_at_cap=(norms >= 1.-1e-6).mean(0).tolist())
            if easy:
                summary["behavior_mean"] = np.mean([t["old_mean"] for t in transitions], axis=0).tolist()
                summary["behavior_std"] = np.exp(transitions[0]["old_log_std"]).tolist()
            if slots[0].log_force_only:
                summary["unfinished_force_crossed"] = sum(slots[i].force_stats["first_force_tick"] is not None for i in ready)
                summary["replay_excluded"] = actual - result["replayed"]
            if progress:
                delta = np.array([t["progress_reward"] for t in transitions])
                summary.update(progress_sum=float(delta.sum()), progress_positive=int((delta>0).sum()),
                               progress_negative=int((delta<0).sum()), progress_zero=int((delta==0).sum()))
            # Keep telemetry safe for weights_only checkpoint restore.
            if mixed:
                for module in models:
                    module.eval()
                axis = [] if privileged else policy_probe(models, renderer, p.CACHE, local_round)
                summary['probe_axis'] = axis
                for source_name in ('near_goal', 'original_near_hole'):
                    rr = [r for r in resets[reset_start:] if r.get('reset_source') == source_name]
                    subset = [e for e in segments if e.difficulty == source_name]
                    tt = [t for e in subset for t in e.transitions[e.update_start:]]
                    ee = [r for r in ends if r['difficulty'] == source_name]
                    depth = []
                    for e in subset:
                        ids = slice(e.update_start, len(e.transitions)+1)
                        tcp = e.d["label_T_F_TCP"][ids]
                        z = 1000*(tcp[:,2,3] + (tcp[:,2,:3]*e.d["label_pose"][ids,:3]).sum(1))
                        depth.append((float(np.abs(z).min()), float(z[0]-z.min()), float(z[0]-z[-1])))
                    summary[source_name] = dict(reset_resolved=len(rr),
                        segment_min_abs_axial_mm=min((x[0] for x in depth),default=None),
                        segment_max_advance_mm=max((x[1] for x in depth),default=None),
                        segment_mean_net_advance_mm=float(np.mean([x[2] for x in depth])) if depth else None, handoffs=sum(r['status']=='handoff' for r in rr),
                        initial_captured=sum(r.get('initial_captured',False) and r['status']=='handoff' for r in rr),
                        actions=len(tt), capture=sum(t['first_capture_reward'] for t in tt),
                        success=sum(t.get("success_event", bool(t["success_reward"])) for t in tt), reward=sum(t['reward'] for t in tt),
                        endings=dict(Counter(r['reason'] for r in ee)),
                        axial_min_mm=min((r['min_axial_abs_mm'] for r in ee), default=None))
                probe_check = bool(axis) and all(x > 0 for x in axis)
            else:
                probe_check = False
            summary = plain(summary)
            summaries.append(summary)
            print("FAST_UPDATE", summary, flush=True)
            if progress and local_round % 5 == 0:
                window = summaries[-5:]
                done = [row for row in finished if local_round-5 < row["round"] <= local_round]
                captured = [row for row in done if row["first_capture_step"] >= 1]
                closest = min(done, key=lambda row: row["min_axial_abs_mm"], default=None)
                print("PROGRESS_WINDOW", dict(
                    first=local_round-4, last=local_round, finished=len(done), captured_finished=len(captured),
                    capture=sum(row["capture"] for row in window), success=sum(row["inserted_success"] if "inserted_success" in row else row["precise_success"] for row in window),
                    endings=dict(Counter(row["reason"] for row in done)),
                    post_capture_median_mm={k: float(np.median([row[k] for row in captured])) if captured else None
                                            for k in ("post_capture_max_advance_mm", "post_capture_end_advance_mm")},
                    closest=None if closest is None else {k:closest[k] for k in ("seed","min_axial_step",
                        "min_axial_abs_mm","xy_at_min_axial_mm","angle_at_min_axial_deg")},
                ), flush=True)
            scheduled = not progress and local_round > 7 and (local_round - 7) % 20 == 0
            if (bridge_exploration and local_round == 5) or (bridge_budget_50 and local_round in (20, 30, 40, 50)):
                scheduled = True
            task_round = models[2].observation_profile in (p.Actor.TASK_PROFILE, p.Actor.NO_TACTILE_PROFILE)
            if training and (task_round or scheduled or iteration + 1 == rounds or stop_requested or probe_check):
                tmp = destination.with_suffix(".tmp")
                state = dict(
                    log_force_only=slots[0].log_force_only, source=source, execution_mode=slots[0].execution_mode,
                    **({"actor_init_seed": actor_init_seed} if actor_init_seed is not None else {}),
                    **({"joint_tactile": True} if joint_tactile else {}),
                    bridge_exploration=bridge_exploration,
                    action_profile=slots[0].action_profile, actor_observation_profile=models[2].observation_profile,
                    controller_profile=profile, success_terminal=slots[0].success_terminal, privileged_actor=privileged, reset_distribution=slots[0].reset_distribution, target_kl=target_kl,
                    success_reward_weight=getattr(slots[0].reward, "success_reward_weight", 1.),
                    update_schedule=asdict(schedule), critic_epochs=schedule.critic_epochs,
                    critic_state_dim=models[3].state[0].in_features,
                    reward_config=dict(profile=slots[0].reward_profile, version=slots[0].reward.experiment, dense_weight=slots[0].reward.dense_weight,
                                       capture=1., success=getattr(slots[0].reward, "success_reward_weight", 1.), progress_difference=progress),
                    experiment=p.CACHE.name,
                    num_envs=n,
                    cumulative_actions=old_actions,
                    summaries=summaries,
                    resets=resets,
                    finished=finished,
                    execution=dict(online=online, fragments=fragments),
                    round=local_round,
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
                )
                if frozen_control:
                    state.update(control_pose_source=frozen_control, perception_trainable=False,
                                 adaptation=dict(adaptation, rounds=local_round-30,
                                                 actions=old_actions-baseline["cumulative_actions"]))
                ckpt = p.CACHE / f"round_{local_round:02d}.pt"
                if task_round:
                    from .task_checkpoint import save_round
                    save_round(ckpt, state)
                else:
                    torch.save(state, tmp)
                    tmp.replace(ckpt)
                del state
                if probe_check:
                    from .execution_check import confirm_capture
                    counts = confirm_capture(ckpt, p.CACHE / f"regression_{local_round:02d}")
                    summary["probe_regression"] = counts
                    if counts["handoffs"] == 4 and counts["captures"] == 0:
                        stop_requested = True
                    elif iteration + 1 < rounds and not stop_requested:
                        ckpt.unlink()
                        ckpt = None
                if ckpt is not None and not task_round:
                    link = destination.with_suffix(".link")
                    link.unlink(missing_ok=True)
                    os.symlink(ckpt.name, link)
                    link.replace(destination)
            clock.use("other")
            summary["save_s"] = clock.totals["save"]
            p.csvout("updates.csv", summaries)
            p.csvout("episodes.csv", finished)
            segments.clear()
            version += 1
            if stop_requested:
                break
        if regression and not (carried and summaries[-1]["crossed_segments"]):
            raise RuntimeError("No physical episode continued into the second update")
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        for worker in workers:
            if not worker.dead:
                worker.throw(gr.GreenletExit)
        (p.CACHE / "resets.json").write_text(json.dumps(resets))

def adaptation_trace(segments, control):
    """Flatten matching pre-action observations in transition order, including resumed segments."""
    rows = [(e,t) for e in segments for t in range(e.update_start, len(e.transitions))]
    low = torch.cat([e.d["low"][e.update_start:len(e.transitions)] for e in segments]).cpu().numpy()
    trace = {k: np.stack([e.d[k][t] for e,t in rows])
             for k in ("reference_error", "previous_action", "label_pose", "label_T_F_TCP")}
    trace.update(low=low, control_pose_source=np.asarray([control]*len(rows)),
                 pose_status=np.asarray([e.status[t] for e,t in rows]),
                 next_pose_status=np.asarray([e.status[t+1] for e,t in rows]),
                 next_previous_action=np.stack([e.d["previous_action"][t+1] for e,t in rows]),
                 next_physics_step=np.asarray([e.d["physics_step"][t+1] for e,t in rows]))
    np.testing.assert_array_equal(low[:,15:21], trace["previous_action"])
    return trace
