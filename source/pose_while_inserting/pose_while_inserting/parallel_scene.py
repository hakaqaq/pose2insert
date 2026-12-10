"""Cooperative stepping of independent reset/rollout stacks on one Kit main thread."""

from collections import Counter
from functools import partial

import numpy as np
import torch
from isaaclab.assets import Articulation, RigidObject

from . import joint_ppo as p
from .infra_timing import region
from .ppo_env import AssemblyEnv
from .ws_observation import PairedObservation, sensor_for_root


def greenlets():
    # Kit 5.1 bundles greenlet in the services Python archive.
    try:
        import greenlet
    except ImportError:
        from isaacsim.core.utils.extensions import enable_extension

        enable_extension("omni.services.pip_archive")
        import greenlet
    return greenlet


class SlotClock:
    align_policy_ticks = True

    def __init__(self, sim):
        self.sim = sim

    def __getattr__(self, name):
        return getattr(self.sim, name)

    def step(self, render=True):
        return greenlets().getcurrent().parent.switch(("physics", render))

    def render(self):
        return greenlets().getcurrent().parent.switch(("render", None))


class ModelRequests:
    """Delegate tensor calls to a common main-thread batch; parameters live on the original model."""

    external_checkpoint = True

    def __init__(self, model, name):
        self.model, self.name = model, name

    def __getattr__(self, name):
        return getattr(self.model, name)

    def _request(self, method, args):
        return greenlets().getcurrent().parent.switch(("model", (self.name, method, args)))

    def __call__(self, *args):
        return self._request("forward", args)

    def frame_tokens(self, *args):
        return self._request("frame_tokens", args)

    def history_memory(self, *args):
        return self._request("history_memory", args)


def batch_call(model, method, items):
    from torch.utils.checkpoint import checkpoint

    def call(*args):
        fn = getattr(model, method)
        if method in ("frame_tokens", "history_memory") and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    if getattr(model, "single_state_replay", False):
        # A subpixel change can flip a CAD mask or the winning first-frame candidate.
        # Use identical per-frame kernel shapes online, in prefix rebuilds and in TBPTT.
        if method == "frame_tokens":
            return [torch.cat([call(rgb[j:j+1], low[j:j+1]) for j in range(len(rgb))])
                    for rgb, low in items]
        return [call(*args) for args in items]
    if len(items) == 1:
        return [call(*items[0])]
    if method == "history_memory":
        # Exactly the same relative lags. Padding removes other slots' missing history.
        width = max(int(lag.max()) for _, lag in items) + 1
        sample = items[0][0]
        b, n, d = len(items), sample.size(2), sample.size(3)
        packed = sample.new_zeros(b, width, n, d)
        missing = torch.ones((b, width), device=sample.device, dtype=torch.bool)
        for i, (tokens, lags) in enumerate(items):
            columns = width - 1 - lags
            packed[i, columns] = tokens[0]
            missing[i, columns] = False
        lag = torch.arange(width - 1, -1, -1, device=sample.device)
        memory, z = call(packed, lag, missing[:, :, None].expand(b, width, n).reshape(b, -1))
        return [(memory[i : i + 1], z[i : i + 1]) for i in range(b)]
    sizes = [args[0].size(0) for args in items]
    args = [torch.cat(ts) for ts in zip(*items)]
    return call(*args).split(sizes, dim=0)


def run_clones(app, sim, scene, robot, socket, plug, faces, mode, rollout_budget=None, *, action_profile="tcp-centric", success_terminal=False, progress_reward=False, reward_profile='sdf-progress', execution_mode='nominal', training_paths=None, log_force_only=False, reset_distribution='original'):
    greenlets()
    scene.clone_environments(copy_from_source=True)
    scene.filter_collisions([])
    sensor = sensor_for_root(scene.env_regex_ns + "/FR3")

    from .ws_observation import GelSightProxy
    optics = GelSightProxy(sim.device)
    def pair(arm):
        obs = PairedObservation(sensor, robot_path=arm.cfg.prim_path)
        obs.optics = optics
        return obs

    groups = [(robot, socket, plug, pair(robot))]

    def bind(original, root, cls):
        cfg = original.cfg.replace(prim_path=root + "/" + original.cfg.prim_path.rsplit("/", 1)[-1], spawn=None)
        obj = cls(cfg)
        obj.cfg.spawn = original.cfg.spawn
        return obj

    for root in scene.env_prim_paths[1:]:
        arm = bind(robot, root, Articulation)
        fixed = bind(socket, root, Articulation)
        held = bind(plug, root, RigidObject)
        obs = pair(arm)
        groups.append((arm, fixed, held, obs))
    sim.reset()
    slots = []
    try:
        for i, (arm, fixed, held, obs) in enumerate(groups):
            # Isaac Lab defaults are local; reset_plug takes a world-frame pose.
            held.data.default_root_state[:, :3] += scene.env_origins[i]
            env = AssemblyEnv(
                app,
                SlotClock(sim),
                arm,
                fixed,
                held,
                faces,
                obs,
                hybrid=True,
                scaled_hybrid=True,
                near_hole=True,
                reset_distribution=reset_distribution, log_force_only=log_force_only, progress_reward=progress_reward, reward_profile=reward_profile, execution_mode=execution_mode,
            )
            env.success_terminal = success_terminal
            if execution_mode == "bounded-reference":
                env.enable_reference_policy()
            root = scene.env_prim_paths[i] + "/"
            paths = (
                arm.root_physx_view.prim_paths[0],
                fixed.root_physx_view.prim_paths[0],
                held.root_physx_view.prim_paths[0],
            )
            cameras = [
                str(c.GetPath())
                for c in obs.sensor._camera_sensor._sensor_prims
                if str(c.GetPath()).startswith(root)
            ]
            if len(cameras) != 2 or not all(path.startswith(root) for path in (*paths, *cameras)):
                raise RuntimeError(f"Slot {i} asset or camera mismatch: {paths}, {cameras}")
            if any(v.sensor_count != 1 or v.filter_count != 1 for v in env.views):
                raise RuntimeError("Expected one body and this slot's socket per contact view")
            print("PHYSICAL_SLOT", i, paths, cameras, scene.env_origins[i].tolist(), flush=True)
            env.action_profile = action_profile
            slots.append(env)
        if mode in ("fast-reset-bench", "near-hole-parallel-train"):
            for env in slots:
                env.fast_reset = True
            p.run(slots[0], "fast-reset", slots=slots, rollout_budget=rollout_budget, training_paths=training_paths)
        else:
            from .infra_bench import run_benchmark
            run_benchmark(slots[0], mode, slots=slots)
    finally:
        for env in slots:
            env.close()


@torch.no_grad()
def collect_slots(slots, models, renderer, library, extractor, bg, cfg, *, rng_states=None, round_id=None):
    gr = greenlets()
    names = ("encoder", "decoder", "actor", "critic")
    shared = dict(zip(names, models))
    proxies = tuple(ModelRequests(m, name) for m, name in zip(models, names))
    episodes, rows = [], []
    phase_counts, model_counts = Counter(), Counter()
    remaining = cfg.batch
    interrupted = []

    class BudgetBeforeFirstAction(Exception):
        pass

    def reserve_action(step):
        nonlocal remaining
        if remaining == 0:
            if step == 0:
                raise BudgetBeforeFirstAction
            return False
        remaining -= 1
        return True

    reset_checks = []
    next_states = {}

    def task(i):
        k = 0
        env = slots[i]
        first_seed = cfg.seed + i
        env.action_rng = torch.Generator(device=env.robot.device).manual_seed(first_seed)
        if rng_states is not None:
            first_seed = rng_states[i]["next_seed"]
            env.action_rng.set_state(rng_states[i]["action_rng"].cpu())
        unavailable = 0
        while remaining > 0:
            seed = first_seed + k * len(slots)
            try:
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
                    reserve_action=reserve_action,
                )
            except BudgetBeforeFirstAction:
                interrupted.append(dict(slot=i, seed=seed, step=env.ctx.current_time_step_index))
                k += 1
                break
            ep.slot = i
            if ep.n:
                d = ep.d
                assert ep.n == len(ep.transitions) + 1 and d["reset"][0] and not d["reset"][1 : ep.n].any()
                assert np.all(np.diff(d["physics_step"][: ep.n]) > 0) and not d["previous_action"][0].any()
                for t, r in enumerate(ep.transitions):
                    np.testing.assert_array_equal(d["previous_action"][t + 1], r["action"])
                    np.testing.assert_allclose(
                        r["reward"],
                        r["dense_reward_weighted"] + r["first_capture_reward"] + r["success_reward"],
                    )
                assert env.reward.capture_step == next(
                    (j + 1 for j, r in enumerate(ep.transitions) if r["first_capture_reward"]), -1
                )
                reset_checks.append(
                    dict(
                        slot=i,
                        seed=seed,
                        start=int(d["physics_step"][0]),
                        end=int(d["physics_step"][ep.n - 1]),
                        initial_id=ep.init_id,
                    )
                )
            row = {k: v.item() if isinstance(v, np.generic) else v
                   for k, v in dict(p.episode_stats(ep, round_id or 1), slot=i).items()}
            rows.append(row)
            ep.save(f"train{round_id}" if round_id else "bench", row if round_id else None)
            k += 1
            if ep.transitions:
                episodes.append(ep)
                unavailable = 0
            else:
                unavailable += 1
            if round_id is None:
                p.csvout("episodes.csv", rows)
            if unavailable >= 8:
                break
        next_states[i] = dict(next_seed=first_seed + k * len(slots), action_rng=env.action_rng.get_state())

    workers = [gr.greenlet(partial(task, i)) for i in range(len(slots))]
    pending = {}

    def resume(i, *value):
        request = workers[i].switch(*value)
        if workers[i].dead:
            pending.pop(i, None)
        else:
            pending[i] = request

    for i in range(len(slots)):
        resume(i)
    while pending:
        # End unfinished reset work at the shared sampling boundary. All already
        # reserved actions finish their substeps and receive their own bootstrap.
        if remaining == 0:
            for i in list(pending):
                if slots[i].in_prelude:
                    workers[i].throw(BudgetBeforeFirstAction)
                    assert workers[i].dead
                    del pending[i]
            if not pending:
                break
        if dispatch_models(pending, resume, shared, model_counts):
            continue
        render = [i for i, (kind, _) in pending.items() if kind == "render"]
        if render:
            with region("shared_rtx_render"):
                slots[0].ctx.sim.render()
            for i in render:
                resume(i)
            continue
        assert all(kind == "physics" for kind, _ in pending.values())
        phase_counts[
            "/".join(
                ("idle" if i not in pending else "prelude" if env.in_prelude else "policy")
                for i, env in enumerate(slots)
            )
        ] += 1
        with region("shared_physics_tick"):
            slots[0].ctx.sim.step(render=any(flag for _, flag in pending.values()))
        for i in list(pending):
            resume(i)
    if remaining or sum(len(e.transitions) for e in episodes) != cfg.batch:
        raise RuntimeError(f"Rollout incomplete: {remaining} uncollected actions; see episodes.csv")
    return (
        rows,
        episodes,
        dict(
            physics_ticks=phase_counts,
            model_batches=model_counts,
            episodes=reset_checks,
            interrupted_preludes=interrupted,
        ),
        next_states,
    )


def dispatch_models(pending, resume, shared, counts, max_batch=None, on_call=None):
    groups = {}
    for i, (kind, data) in pending.items():
        if kind == "model":
            name, method, args = data
            groups.setdefault((name, method), []).append((i, args))
    for (name, method), requests in groups.items():
        limit = max_batch or len(requests)
        for first in range(0,len(requests),limit):
            chunk = requests[first:first+limit]
            counts[f"{name}.{method}/slots={len(chunk)}"] += 1
            if on_call is not None:
                on_call([i for i,_ in chunk])
            out = batch_call(shared[name], method, [args for _, args in chunk])
            for (i, _), value in zip(chunk, out):
                resume(i, value)
    return bool(groups)
