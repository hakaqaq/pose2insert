"""Compare two PPO implementations on the very same archived physical transitions."""

import copy
import csv
import json
from time import perf_counter

import numpy as np
import torch

from . import joint_ppo as p


def recorded_episodes(directory):
    with (directory / "episodes.csv").open() as f:
        return [directory / f"bench_{row['seed']}.npz" for row in csv.DictReader(f)]


def reward_error(archive, env):
    from scipy.spatial.transform import Rotation
    from .reward_00015 import AssemblyReward

    env.reward.reset()
    error = 0.0
    for t, actual in enumerate(archive["reward"], 1):
        pose = archive["label_pose"][t]
        plug = np.eye(4)
        plug[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        plug[:3, 3] = pose[:3]
        fixture_plug = archive["label_T_F_TCP"][t] @ plug
        dense = AssemblyReward.step(env.reward, fixture_plug, env.T_W_F, t, False)["dense_reward"]
        # One-shot events are measured on physical substeps between images.
        reward = (
            env.reward.dense_weight * dense
            + archive["first_capture_reward"][t - 1]
            + archive["success_reward"][t - 1]
        )
        error = max(error, abs(reward - actual))
    return float(error)


@torch.no_grad()
def check_slot_history(archive, models, renderer, dev):
    """Replay this slot alone with its own recorded observations, actions and measured aperture."""
    enc, dec, actor, critic = models
    ep = p.Episode.restore(archive, dev)
    old_pose, old_logp, old_value = archive["online_pose"], archive["logp"], archive["value"]
    pose, features = None, {}
    summary = np.zeros(3)
    for t, transition in enumerate(ep.transitions):
        detail = {}
        pose, status = p.advance(renderer, enc, dec, ep.d, t, pose, features, enc.cfg.history, details=detail)
        assert status == "ok", (ep.seed, t, status)
        if t == 0:
            assert detail["id"] == int(archive["init_id"])
        mean = actor(detail["memory"][:, -1], ep.d["low"][t : t + 1], pose)
        logp = actor.logprob(mean, p.as_tensor(transition["pre"], dev)[None]).item()
        value = p.value_at(critic, ep.d, t).item()
        error = [
            np.abs(pose[0].cpu().numpy() - old_pose[t]).max(),
            abs(logp - old_logp[t]),
            abs(value - old_value[t]),
        ]
        summary = np.maximum(summary, error)
    np.testing.assert_array_less(summary, [5e-5, 2e-4, 2e-5])
    return summary


def compare_physics(root, env, models, renderer, dev):
    """Replay archived rewards and compare paired resets without assuming identical clone trajectories."""
    diffs = {}
    for mode in ("single", "double", "four"):
        if not (root / mode / "profile.json").exists():
            continue
        checks = []
        max_reward = 0.0
        isolation = np.zeros(3)
        replayed = 0
        for archive in recorded_episodes(root / mode):
            with np.load(archive) as sample:
                if "reward" in sample:
                    max_reward = max(max_reward, reward_error(sample, env))
                    if mode != "single" and len(sample["reward"]):
                        isolation = np.maximum(isolation, check_slot_history(sample, models, renderer, dev))
                        replayed += len(sample["reward"])
                old_path = root / "original" / archive.name
                if not old_path.exists():
                    continue
                with np.load(old_path) as old:
                    if mode == "single":
                        assert old["reason"] == sample["reason"]
                        if "action" in old:
                            for key in (
                                "initial_ids",
                                "action",
                                "logp",
                                "value",
                                "reward",
                                "online_pose",
                                "physics_step",
                                "first_capture_reward",
                                "success_reward",
                            ):
                                np.testing.assert_allclose(old[key], sample[key], atol=2e-5, rtol=1e-5)
                    if "reset_boundary" in sample and "reset_boundary" in old:
                        a, b = [json.loads(str(x["reset_boundary"])) for x in (old, sample)]
                        for key in ("sample_xy_mm", "sample_rotvec_rad"):
                            np.testing.assert_array_equal(a[key], b[key])
                        checks.append(
                            dict(
                                seed=int(sample["seed"]),
                                **{
                                    key: np.max(np.abs(np.subtract(a[key], b[key]))).item()
                                    for key in ("xy_mm", "rotvec_deg", "clearance_to_rim_mm")
                                },
                            )
                        )
        assert max_reward < 1e-3, (mode, max_reward)
        diffs[mode] = dict(
            max_reward_error=max_reward,
            paired_handoff_differences=checks,
            isolated_replay_actions=replayed,
            max_pose_logp_value_diff=isolation.tolist(),
        )
    (root / "regression" / "physical_comparison.json").write_text(json.dumps(diffs, indent=2))


def regression(root, models, renderer, library, env, c, dev):
    compare_physics(root, env, models, renderer, dev)
    paths = recorded_episodes(root / "original")
    episodes = []
    max_reward_error = 0.0
    for path in paths:
        with np.load(path) as archive:
            if "action" not in archive or not len(archive["action"]):
                continue
            ep = p.Episode.restore(archive, dev)
            episodes.append(ep)
            max_reward_error = max(max_reward_error, reward_error(archive, env))
        if len(episodes) == 2:
            break
    assert len(episodes) == 2
    assert max_reward_error < 1e-3, max_reward_error
    timings = []
    for ep in episodes:
        d = ep.d
        args = [
            renderer,
            library,
            d["observed"][0],
            d["joint_position_m"][0],
            d["reference_m"][0],
            d["valid"][0],
            d["available"][0],
        ]
        results = []
        for batched in (False, True):
            torch.cuda.synchronize()
            start = perf_counter()
            results.append(p.retrieve_top8(*args, batched=batched))
            timings.append(perf_counter() - start)
        a, b = results
        for k in ("index", "candidate_mask", "geometry_valid_count", "rankable_count"):
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        np.testing.assert_allclose(a["library_cost"], b["library_cost"], atol=1e-10, rtol=1e-10)
        np.testing.assert_array_equal(d["initial_ids"], b["index"])
    base = copy.deepcopy([m.state_dict() for m in models])

    def run(shared):
        for m, s in zip(models, base):
            m.load_state_dict(s)
        enc, dec, actor, critic = models
        joint = torch.optim.Adam(
            [
                dict(params=[*enc.parameters(), *dec.parameters()], lr=c.perception_lr),
                dict(params=actor.parameters(), lr=c.actor_lr),
            ]
        )
        val = torch.optim.Adam(critic.parameters(), lr=c.value_lr)
        results = {k: [] for k in ("grad", "pose", "actor", "logp")}

        def trace(key):
            def hook(module, inputs, out):
                if torch.is_grad_enabled():
                    results[key].append(out.detach().cpu().numpy().copy())

            return hook

        hooks = [dec.register_forward_hook(trace("pose")), actor.register_forward_hook(trace("actor"))]

        def snapshot(opt, args, kwargs):
            results["grad"].append(
                torch.cat(
                    [
                        v.grad.flatten()
                        for group in opt.param_groups
                        for v in group["params"]
                        if v.grad is not None
                    ]
                )
                .cpu()
                .numpy()
            )

        hooks.extend(opt.register_step_pre_hook(snapshot) for opt in (joint, val))
        old = actor.logprob

        def logprob(*args):
            out = old(*args)
            results["logp"].append(out.detach().cpu().numpy().copy())
            return out

        actor.logprob = logprob
        try:
            m = p.update(
                episodes,
                models,
                (joint, val),
                renderer,
                env.sdf.to(dev),
                1,
                c,
                np.random.default_rng(c.seed),
                shared_prefix=shared,
            )
        finally:
            del actor.logprob
            for hook in hooks:
                hook.remove()
        return results, m

    reference, a = run(False)
    optimized, b = run(True)
    diffs = {}
    for k in reference:
        x, y = reference[k], optimized[k]
        assert len(x) == len(y) > 0
        diffs[k] = max(float(np.max(np.abs(i - j))) for i, j in zip(x, y))
        for i, j in zip(x, y):
            np.testing.assert_allclose(i, j, atol=1e-6, rtol=1e-5, err_msg=k)
    np.testing.assert_allclose(a["actor_loss"], b["actor_loss"], atol=1e-7)
    result = dict(
        max_reward_error=max_reward_error,
        retrieval_wall_s=timings,
        max_abs=diffs,
        actor_losses=[a["actor_loss"], b["actor_loss"]],
        actions=a["actions"],
        episodes=[ep.seed for ep in episodes],
    )
    (root / "regression" / "comparison.json").write_text(json.dumps(result, indent=2))
    print("REGRESSION_OK", result, flush=True)


def execution_batches(models, renderer, sdf, cfg, directory):
    """One paired comparison on recorded physical actions; no optimizer steps."""
    from functools import partial
    from .parallel_scene import ModelRequests
    from .parallel_update import backward_group, model_tasks, parallel_prefix

    enc, dec, actor, critic = models
    dev = next(enc.parameters()).device
    eps = []
    for file in sorted(directory.glob("train*.npz")):
        with np.load(file) as d:
            if "action" not in d or len(d["action"]) < 4:
                continue
            ep = p.Episode.restore(d, dev)
        ep.slot = len(eps)
        eps.append(ep)
        if len(eps) == 8:
            break
    assert len(eps) == 8
    p.gae(eps, cfg)
    shared = dict(encoder=enc, decoder=dec, actor=actor)
    eproxy, dproxy, aproxy = [ModelRequests(m, k) for k, m in shared.items()]

    def replay(ep):
        pose, features = None, {}
        rows = []
        for t in range(3):
            detail = {}
            pose, status = p.advance(
                renderer,
                eproxy,
                dproxy,
                ep.d,
                t,
                pose,
                features,
                enc.cfg.history,
                details=detail,
            )
            assert status == "ok", (ep.seed, t, status)
            mean = aproxy(detail["memory"][:, -1], ep.d["low"][t : t + 1], pose)
            lp = actor.logprob(mean, p.as_tensor(ep.transitions[t]["pre"], dev)[None])
            rows.append(
                (
                    ep.seed,
                    t,
                    detail.get("id", -1),
                    torch.cat((pose.flatten(), mean.flatten(), lp.flatten())).cpu(),
                )
            )
        return rows

    with torch.no_grad():
        traces = [
            model_tasks([partial(replay, ep) for ep in eps], shared, width)
            for width in (2, 8)
        ]
    delta = torch.zeros(14)
    for old, new in zip(*traces):
        for a, b in zip(old, new):
            assert a[:3] == b[:3]
            torch.testing.assert_close(a[3], b[3], rtol=2e-5, atol=2e-5)
            delta = torch.maximum(delta, (a[3] - b[3]).abs())
    group = [(ep, i % 2, 2 + i % 2) for i, ep in enumerate(eps)]
    expected = sorted(
        (ep.seed, t) for ep, start, end in group for t in range(start, end)
    )
    results = []
    for width in (2, 4):
        states = (
            p.prefix_states(group, renderer, enc, dec)
            if width == 2
            else parallel_prefix(group, renderer, enc, dec, 8)
        )
        metrics, seen = [], []
        for m in models:
            m.zero_grad(set_to_none=True)
        backward_group(
            group,
            states,
            models,
            renderer,
            sdf,
            cfg,
            len(expected),
            metrics,
            None,
            width=width,
            seen=seen,
        )
        assert sorted(seen) == expected
        grads = [
            torch.cat([v.grad.flatten() for v in m.parameters() if v.grad is not None])
            .detach()
            .cpu()
            for m in models
        ]
        results.append((np.mean(metrics, axis=0), grads))
    (l0, g0), (l1, g1) = results
    np.testing.assert_allclose(l0, l1, rtol=5e-5, atol=1e-5)
    relative = []
    for old, new in zip(g0, g1):
        err = ((old - new).norm() / old.norm().clamp_min(1e-10)).item()
        assert err < 0.0005, err
        relative.append(err)
    for m in models:
        m.zero_grad(set_to_none=True)
    return dict(
        seeds=[ep.seed for ep in eps],
        actions=len(expected),
        online_frames=24,
        max_pose=delta[:7].max().item(),
        max_mean=delta[7:13].max().item(),
        max_logp=delta[-1].item(),
        loss_components_old=l0.tolist(),
        loss_components_new=l1.tolist(),
        relative_gradient=relative,
    )
