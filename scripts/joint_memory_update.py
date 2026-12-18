"""Single locked D rollout and one paired PPO step. Only collect starts physics."""

import argparse
import copy
import csv
import json
from types import SimpleNamespace

import numpy as np
import torch

import joint_reintegration as r

OUT = r.OUT.parent / "joint-memory-ppo-update-v1"
MODES = ("frozen", "stop", "joint")


def write(path, data):
    path.write_text(json.dumps(data, indent=2, default=lambda x: x.tolist()))


def table(name, rows, dest=OUT):
    with (dest / f"{name}.csv").open("w") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def plan():
    previous, _ = r.ready()
    a = load(previous["source"])
    seeds, lists, excluded = r.loop.unused(1977000, 1)
    assert not set(seeds).intersection(previous["seeds"])
    assert a["privileged_actor"] and a["round"] == 30 and a["target_kl"] == 0.01
    assert not set(a["joint_optimizer"]["param_groups"][0]["params"]).intersection(
        a["joint_optimizer"]["state"]
    )
    m = dict(
        source=previous["source"],
        locked=str(r.OUT / "locked.npz"),
        variant="D",
        control="predicted",
        seeds=seeds,
        lists=lists,
        excluded=excluded,
        order=list(r.GROUPS.items()),
        scene=previous["scene"],
        horizon=255,
        modes=MODES,
        actions_max=765,
        retries=0,
        new_steps_per_optimizer=1,
        config=a["config"],
        schedule=a["update_schedule"],
        target_kl=a["target_kl"],
        replay_limit=0.001,
        rng="source slot 0 continuous action stream, source numpy shuffle",
        selection="first shuffled fragment group each optimizer, no extra epochs. Require 256 actions.",
        diagnostics="all pre-action states, equal episode means, raw Plug probabilities; first, pre-contact, post-contact and inserted by past events only",
    )
    OUT.mkdir()
    write(OUT / "manifest.json", m)
    print(seeds, m["order"], m["schedule"], len(lists))


def config():
    m = json.loads((OUT / "manifest.json").read_text())
    previous, w = r.ready()
    assert m["source"] == previous["source"] and m["order"] == [list(x) for x in r.GROUPS.items()]
    assert m["scene"] == previous["scene"] and m["variant"] == "D" and m["modes"] == list(MODES)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return m, w


def collect(env, m, w):
    from pose_while_inserting.task_checkpoint import verify_equal

    env.fast_reset = True
    env.oracle_control = None
    assert env.cfg.horizon - 1 == m["horizon"] == 255 and env.near_hole and env.reference_policy
    assert env.reset_distribution == "original" and env.execution_mode == "bounded-reference"
    state = load(m["source"])
    env.action_rng = torch.Generator(device="cuda")
    env.action_rng.set_state(state["action_rng"][0])
    (seed,) = m["seeds"]
    with r.loop.gx.once.frozen_source() as (j, models, validator, _):
        enc = models["encoder"]
        assert enc.cfg.history == 30
        head = r.make_head(w, "D").requires_grad_(False)
        initial = copy.deepcopy(head.state_dict())
        with np.load(j.DIRECTORY.parent / "ws-rgb/no_contact.npz") as z:
            bg = z["rgb"]
        renderer = j.CandidateRenderer("cpu")
        extractor = j.RGBSupport()
        torch.cuda.reset_peak_memory_stats()
        for group, offset in m["order"]:
            env.grasp_x_offset_mm = offset
            stream = r.Stream("D", enc, head, renderer, validator)
            j.CACHE = dest = OUT / group
            dest.mkdir()
            torch.save(env.action_rng.get_state(), dest / "rng_before.pt")
            print("ATTEMPT", group, seed, flush=True)
            ep = j.collect(
                env,
                tuple(models.values()),
                validator,
                None,
                extractor,
                bg,
                seed,
                255,
                False,
                pose_update_mode=stream.mode,
                memory_readout=stream,
                memory_rollout=True,
            )
            torch.save(env.action_rng.get_state(), dest / "rng_after.pt")
            ep.save("rollout")
            tr = ep.transitions
            if tr:
                np.savez(
                    dest / "behavior.npz",
                    **{k: np.stack([x[k] for x in tr]) for k in ("behavior_pose", "old_mean", "old_log_std")},
                    rendered=stream.images[: len(tr)].numpy(),
                )
            write(dest / "timing.json", stream.trace)
            row = j.episode_stats(ep, 30)
            row.update(
                group=group,
                legal=hasattr(ep, "reset_boundary"),
                reset_error=getattr(ep, "reset_error", None),
                peak_MB=torch.cuda.max_memory_allocated() / 1e6,
                grasp=env.grasp_record,
            )
            write(dest / "record.json", row)
            verify_equal(initial, head.state_dict())
            print("RESULT", group, seed, len(tr), ep.reason, ep.wall_s, flush=True)
    print("BATCH_COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("plan", "collect", "replay", "gradients", "update", "report", "verify")
    )
    stage = parser.parse_args().stage
    if stage == "verify":
        verify()
    elif stage == "plan":
        plan()
    elif stage == "collect":
        m, w = config()
        assert not any((OUT / g).exists() for g, _ in m["order"])
        r.run_physical_scene(lambda env: collect(env, m, w))
    else:
        r.old.kit(globals()[stage])


def episodes(j, m):
    from frozen_adaptation_results import control_checks
    from frozen_pose_source import poses

    assert "BATCH_COMPLETE" in (OUT / "collect.log").read_text().splitlines()
    data = []
    (seed,) = m["seeds"]
    for group, _ in m["order"]:
        path = OUT / group
        row = json.loads((path / "record.json").read_text())
        if not row["steps"]:
            continue
        with np.load(path / f"rollout_{seed}.npz") as file, np.load(path / "behavior.npz") as b:
            a = {**file, **b}
        n = row["steps"]
        assert len(a["action"]) == n and a["reset"][0] and not a["reset"][1:].any()
        assert not json.loads(str(a["reset_boundary"]))["initial_inserted"]
        control_checks(a, "predicted", False)
        np.testing.assert_array_equal(a["behavior_pose"], a["online_pose"][:n])
        assert not np.array_equal(a["pre"], a["old_mean"])
        d = dict(a, low=poses(a)[0].cuda(), images=torch.from_numpy(a["rgb"]))
        ref = dict(images=torch.from_numpy(a["rendered"]), low=d["low"], available=d["available"])
        keys = (
            "previous_score",
            "substeps",
            "logp",
            "pre",
            "old_mean",
            "old_log_std",
            "behavior_pose",
            "value",
            "next_value",
            "action",
            "policy_action",
            "executed_tcp_action",
            "actor_input",
            "terminated",
            "truncated",
            "reward",
            "first_capture_reward",
            "success_reward",
            "first_joint_alignment_reward",
        )
        transitions = [{k: a[k][i] for k in keys} for i in range(n)]

        def onset(x):
            return int(np.flatnonzero(x)[0]) + 1 if x.any() else n

        contact = onset(a["net_N"] > 0)
        inserted = onset(a["inserted"])
        phase = [
            "first" if not t else "inserted" if t >= inserted else "contact" if t >= contact else "before"
            for t in range(n)
        ]
        data.append(
            SimpleNamespace(
                group=group,
                d=d,
                ref=ref,
                transitions=transitions,
                update_start=0,
                online_pose=a["online_pose"],
                phase=phase,
            )
        )
    return data


def build(j, state, w, mode):
    from pose_while_inserting.task_checkpoint import validate_round, verify_equal

    validate_round(state, state["round"])
    assert state["memory_mode"] in ("initial", mode)
    assert not state["privileged_actor"] and state["control_pose_source"] == "predicted"
    c = j.Config(**state["config"])
    _, enc, _ = j.load_model(j.DIRECTORY, "stability_temporal_best.pt", "cuda")
    head = r.make_head(w, "D")
    actor = j.Actor(c, True, state["actor_observation_profile"]).cuda()
    critic = j.Critic(c, True, True).cuda()
    models = dict(encoder=enc, decoder=head, actor=actor, critic=critic)
    for key, model in models.items():
        model.load_state_dict(state[key])
        model.eval().requires_grad_(mode != "frozen" or key in ("actor", "critic"))
    opts = j.optimizers(tuple(models.values()), c)
    for opt, key in zip(opts, ("joint_optimizer", "value_optimizer")):
        opt.load_state_dict(copy.deepcopy(state[key]))
        verify_equal(opt.state_dict(), state[key])
    rng = np.random.default_rng()
    rng.bit_generator.state = state["numpy_rng"]
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    generator = torch.Generator(device="cuda")
    generator.set_state(state["action_rng"][0])
    verify_equal(generator.get_state(), state["action_rng"][0])
    verify_equal(torch.cuda.get_rng_state(), state["cuda_rng"])
    verify_equal(torch.get_rng_state(), state["torch_rng"])
    verify_equal(rng.bit_generator.state, state["numpy_rng"])
    return SimpleNamespace(
        models=models, enc=enc, head=head, actor=actor, critic=critic, mode=mode, c=c, opts=opts, rng=rng
    )


def initial(m, w):
    from pose_while_inserting.task_checkpoint import validate_round

    a = load(m["source"])
    validate_round(a, 30)
    assert a["config"] == m["config"] and a["update_schedule"] == m["schedule"]
    h = r.make_head(w, "D").cpu()
    opt = a["joint_optimizer"]
    perception = opt["param_groups"][0]
    assert not set(perception["params"]).intersection(opt["state"])
    # Remap Actor indices after dropping the old decoder. Preserve Adam histories. No old decoder state.
    count = len(a["encoder"]) + len(list(h.parameters()))
    assert count <= len(perception["params"])
    perception["params"] = perception["params"][:count]
    policy = opt["param_groups"][1]
    indices = list(range(count, count + len(policy["params"])))
    opt["state"] = {new: opt["state"][old] for old, new in zip(policy["params"], indices)}
    policy["params"] = indices
    a.update(
        decoder=h.state_dict(),
        experiment=OUT.name,
        source=m["source"],
        privileged_actor=False,
        control_pose_source="predicted",
        memory_mode="initial",
        num_envs=1,
        action_rng=[a["action_rng"][0]],
        next_seeds={0: m["seeds"][0]},
        execution=dict(online=1, fragments=1),
        budget=m,
    )
    a["config"]["rounds"] = 31
    return a


def infer_segment(x, e, start, end):
    from pose_while_inserting.memory_pose import replay_segment
    from torch.utils.checkpoint import checkpoint

    def forward(low):
        real = dict(images=e.d["images"], low=low, available=e.d["available"])
        ref = dict(e.ref, low=low)
        return torch.cat(list(replay_segment(x.enc, x.head, real, ref, start, end, online_prefix=True)))

    if torch.is_grad_enabled() and x.mode != "frozen":
        # Reentrant forward uses the same eval kernels as collection. Backward
        # rebuilds both histories and the differentiable initial anchor from RGB.
        return checkpoint(forward, e.d["low"].detach().requires_grad_(), use_reentrant=True)
    return forward(e.d["low"])


def distribution(x, e, start, p):
    low = e.d["low"]
    ref = torch.as_tensor(e.d["reference_error"], device="cuda", dtype=torch.float32)

    def rebuild(pose):
        return torch.cat(
            [
                x.actor.policy_input(None, low[t : t + 1], v[None], ref[t : t + 1])
                for t, v in enumerate(pose, start)
            ]
        )

    # Recompute the differentiable single-slot quaternion operation during backward.
    # The forward must use the same TorchScript specialization as rollout.
    if p.requires_grad:
        from torch.utils.checkpoint import checkpoint

        inputs = checkpoint(rebuild, p, use_reentrant=True)
    else:
        inputs = rebuild(p)
    mu = torch.cat([x.actor.head(row[None]) for row in inputs])
    return inputs, mu


def check(j, x, e, start, p):
    a = e.d
    sl = slice(start, start + len(p))

    def get(k):
        return j.as_tensor(a[k][sl], "cuda")

    features, mean = distribution(x, e, start, p)
    logp = x.actor.logprob(mean, get("pre"))
    delta = logp - get("logp")
    errors = dict(
        pose=(p - get("behavior_pose")).abs().max().item(),
        inputs=(features - get("actor_input")).abs().max().item(),
        mean=(mean - get("old_mean")).abs().max().item(),
        logp=delta.abs().max().item(),
        ratio=(delta.exp() - 1).abs().max().item(),
    )
    assert errors["pose"] == errors["inputs"] == 0 and errors["logp"] < 0.001, errors
    torch.testing.assert_close(mean, get("old_mean"), atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(x.actor.dist(mean).scale.log(), get("old_log_std"))
    return errors, features


@torch.no_grad()
def full(j, x, eps):
    # Isaac Lab quaternion TorchScript is already warm after the physical reset.
    distribution(x, eps[0], 0, j.as_tensor(eps[0].online_pose[:4], "cuda"))
    stats = j.check_terminal_rollout(eps, x.actor, x.critic, x.c, True)
    rows = [
        check(j, x, e, e.update_start, infer_segment(x, e, e.update_start, len(e.transitions)))[0]
        for e in eps
    ]
    return {**stats, **{k: max(row[k] for row in rows) for k in rows[0]}}


def groups(j, x, eps, m):
    chunks = [
        (e, i, min(i + j.BPTT, len(e.transitions)))
        for e in eps
        for i in range(e.update_start, len(e.transitions), j.BPTT)
    ]
    x.rng.shuffle(chunks)
    schedule = j.UpdateSchedule.from_checkpoint(x.c, {"update_schedule": m["schedule"]})
    return chunks[: schedule.actor_minibatch // j.BPTT], chunks[: schedule.critic_minibatch // j.BPTT]


def prepare(j, m, w, eps):
    from pose_while_inserting.task_checkpoint import save_round, verify_equal

    path = OUT / "round_30.pt"
    if not path.exists():
        save_round(path, initial(m, w))
    root = load(path)
    verify_equal(root["decoder"], r.make_head(w, "D").cpu().state_dict())
    verify_equal(root["action_rng"][0], load(OUT / "zero/rng_before.pt"))
    advantages = j.gae(eps, j.Config(**m["config"]))
    write(OUT / "advantages.json", advantages)
    for e in eps:
        a = e.d
        np.savez(
            OUT / e.group / "gae.npz",
            raw=[x["ret"] - x["value"] for x in e.transitions],
            normalized=[x["adv"] for x in e.transitions],
            returns=[x["ret"] for x in e.transitions],
            bootstrap=np.where(a["terminated"], 0, a["next_value"]),
            phase=e.phase,
        )
    return root


def replay():
    from pose_while_inserting import joint_ppo as j

    m, w = config()
    eps = episodes(j, m)
    n = sum(len(e.transitions) for e in eps)
    if not n:
        print("EMPTY")
        return
    root = prepare(j, m, w, eps)
    checks = []
    for mode in MODES:
        x = build(j, root, w, mode)
        start = r.tick()
        row = full(j, x, eps)
        checks.append(dict(mode=mode, seconds=r.tick() - start, **row))
        print("FULL", checks[-1], flush=True)
    write(OUT / "full.json", checks)


def parts(x):
    enc = x.enc
    blocks = dict(
        cnn=enc.image.cnn,
        spatial=enc.spatial,
        cross1=enc.temporal[0],
        cross2=enc.temporal[1],
        norm=enc.out,
        initial=x.head.initial,
        dynamic=x.head.dynamic,
        actor=x.actor,
        critic=x.critic,
    )
    out = {k: list(v.parameters()) for k, v in blocks.items()}
    out["context"] = [enc.modality, enc.image.side, *enc.body.parameters(), *enc.lag.parameters()]
    all_params = sum(out.values(), [])
    assert (
        len(set(all_params)) == len(all_params) == sum(len(list(z.parameters())) for z in x.models.values())
    )
    return out


def vector(params, grad=False):
    def value(p):
        if not grad:
            return p.detach()
        return p.grad if p.grad is not None else torch.zeros_like(p)

    return torch.cat([value(p).flatten() for p in params])


def norm(v):
    return v.double().norm().item()


def cos(u, v):
    denominator = norm(u) * norm(v)
    return (u.double() @ v.double()).item() / denominator if denominator else None


def clear(x):
    for opt in x.opts:
        opt.zero_grad(set_to_none=True)


def gradient_rows(modules, sums, counts):
    rows = []
    for phase, losses in sums.items():
        for name, params in modules.items():
            param = vector(params)
            grads = {k: v[name] / counts[phase, k] for k, v in losses.items()}
            for k in ("policy", "translation", "rotation", "sdf", "critic"):
                grads.setdefault(k, torch.zeros_like(param))
            grads["pose"] = grads["translation"] + grads["rotation"]
            row = dict(
                phase=phase,
                module=name,
                policy_n=counts.get((phase, "policy"), 0),
                critic_n=counts.get((phase, "critic"), 0),
                param=norm(param),
            )
            for k, v in grads.items():
                row[k] = norm(v)
                row[k + "_relative"] = row[k] / row["param"]
            for i, (k, v) in enumerate(grads.items()):
                for other, u in list(grads.items())[i + 1 :]:
                    row[k + "_" + other] = cos(v, u)
            rows.append(row)
    return rows


def policy_fragment(j, x, e, start, end, sdf, stats, errors, size):
    """Rebuild a live TBPTT fragment. Check against behavior only at the initial parameters."""
    p = infer_segment(x, e, start, end)
    control = p if x.mode == "joint" else p.detach()
    if errors is not None:
        err, live_inputs = check(j, x, e, start, control)
        errors.append(err)
    else:
        live_inputs, _ = distribution(x, e, start, control)
    pi = []
    aux = []
    for t in range(start, end):
        q = p[t - start : t - start + 1]
        low = e.d["low"][t : t + 1]
        row = e.transitions[t]
        # Never give ppo_loss an archived actor_input. Recompute from the live pose.
        batch = {
            k: j.as_tensor(np.asarray(row[k])[None], "cuda")
            for k in ("logp", "adv", "old_mean", "old_log_std", "pre")
        }
        batch["actor_input"] = live_inputs[t - start : t - start + 1]
        loss, _ = j.ppo_loss(
            x.actor, None, low, control[t - start : t - start + 1], batch["pre"], batch, x.c.clip, stats
        )
        pi.append(loss)
        aux.append(j.terms(sdf, e.d, t, q, x.enc.cfg))
    trans, rot, dist = torch.stack(aux).unbind(1)
    losses = dict(
        policy=torch.stack(pi),
        translation=x.c.pose_weight * trans,
        rotation=x.c.pose_weight * x.c.rot_weight * rot,
        sdf=x.c.sdf_weight * dist,
    )
    total = (losses["policy"] + x.c.pose_weight * (trans + x.c.rot_weight * rot) + losses["sdf"]).sum() / size
    return losses, total


def measure_one(j, x, eps, m, sdf, dest=OUT):
    from pose_while_inserting.parallel_update import critic_backward

    torch.cuda.reset_peak_memory_stats()
    policy, value = groups(j, x, eps, m)
    size = sum(t - s for _, s, t in policy)
    names = parts(x)
    # The outer segment checkpoint handles rematerialization in this experiment.
    x.enc.external_checkpoint = True
    stats, errors, objectives = [], [], []
    sums, counts = {}, {}
    times = dict(forward=0.0, diagnostic_backward=0.0, backward=0.0)
    raw = {k: torch.zeros_like(vector(v)) for k, v in names.items()}

    def diagnose(losses, phases):
        for phase in dict.fromkeys(phases):
            mask = [i for i, p in enumerate(phases) if p == phase]
            for k, loss in losses.items():
                clear(x)
                item = loss[mask].sum()
                if item.requires_grad:
                    item.backward(retain_graph=True)
                grads = {name: vector(ps, True) for name, ps in names.items()}
                for tag in (phase, "all"):
                    counts[tag, k] = counts.get((tag, k), 0) + len(mask)
                    store = sums.setdefault(tag, {})
                    if k not in store:
                        store[k] = {n: g.clone() for n, g in grads.items()}
                    else:
                        for n, g in grads.items():
                            store[k][n].add_(g)

    first = r.tick()
    for index, (e, start, end) in enumerate(policy):
        at = r.tick()
        losses, total = policy_fragment(j, x, e, start, end, sdf, stats, errors, size)
        objectives.append(torch.stack(list(losses.values()), 1).detach().cpu())
        ready = r.tick()
        times["forward"] += ready - at
        # The auxiliary graph is identical for Stop and Joint. Measure both independently.
        diagnose(losses, e.phase[start:end])
        b = r.tick()
        times["diagnostic_backward"] += b - ready
        clear(x)
        total.backward()
        times["backward"] += r.tick() - b
        for name, ps in names.items():
            raw[name].add_(vector(ps, True))
        if index % 8 == 0:
            print("FRAGMENT", x.mode, index + 1, round(r.tick() - first, 2), flush=True)
    kl, ratio = np.array(stats)[:, :2].T
    assert len(kl) == size and np.isfinite(stats).all() and np.abs(np.log(ratio)).max() < 0.001
    assert kl.mean() <= 1.5 * m["target_kl"]
    assert norm(raw["critic"]) == 0
    clear(x)
    start = r.tick()
    args = [
        torch.cat([j.as_tensor(e.d[k][s:t], "cuda") for e, s, t in value])
        for k in ("low", *j.critic_fields(eps[0].d))
    ]
    targets = j.as_tensor([row["ret"] for e, s, t in value for row in e.transitions[s:t]], "cuda")
    mse = (x.critic(*args) - targets).square()
    diagnose({"critic": mse}, [phase for e, s, t in value for phase in e.phase[s:t]])
    clear(x)
    critic_backward(value, x.critic, (x.enc, x.head, x.actor), None, None)
    assert all(p.grad is None for k, v in names.items() if k != "critic" for p in v)
    raw["critic"] = vector(names["critic"], True)
    times["critic_with_diagnostics"] = r.tick() - start
    rows = gradient_rows(names, sums, counts)
    reconstructed = {}
    for name, g in raw.items():
        expected = sum(v[name] / counts["all", key] for key, v in sums["all"].items())
        reconstructed[name] = norm(g - expected) / max(norm(g), 1e-18)
        assert g.isfinite().all() and reconstructed[name] < 0.001, (name, reconstructed)
        if name not in ("actor", "critic"):
            assert (norm(g) == 0) == (x.mode == "frozen")
            assert (norm(sums["all"]["policy"][name]) == 0) == (x.mode != "joint")
    table(x.mode + "_gradients", rows, dest)
    result = dict(
        mode=x.mode,
        n=size,
        critic_n=len(mse),
        critic_loss=mse.mean().item(),
        loss=dict(zip(losses, torch.cat(objectives).mean(0).tolist())),
        kl=kl.mean(),
        ratio_min=ratio.min(),
        ratio_max=ratio.max(),
        clip=float((abs(ratio - 1) > x.c.clip).mean()),
        max_log_ratio=float(abs(np.log(ratio)).max()),
        errors={k: max(v[k] for v in errors) for k in errors[0]},
        reconstruction=reconstructed,
        times=times,
        peak_MB=torch.cuda.max_memory_allocated() / 1e6,
        fragments=[[e.group, s, t] for e, s, t in policy],
    )
    torch.save(
        dict(
            raw={k: v.cpu() for k, v in raw.items()},
            policy={k: v.cpu() / size for k, v in sums["all"]["policy"].items()},
            numpy_rng=x.rng.bit_generator.state,
        ),
        dest / (x.mode + "_grad.pt"),
    )
    write(dest / (x.mode + "_pre.json"), result)
    print("MINIBATCH", x.mode, result["n"], result["errors"], times, flush=True)


def gradients():
    from pose_while_inserting import joint_ppo as j
    from pose_while_inserting.candidate_00015 import cad_triangles
    from pose_while_inserting.ppo_env import Task
    from pose_while_inserting.reward_00015 import AssemblyReward

    m, w = config()
    assert len(json.loads((OUT / "full.json").read_text())) == 3
    eps = episodes(j, m)
    root = load(OUT / "round_30.pt")
    assert sum(len(e.transitions) for e in eps) >= m["schedule"]["actor_minibatch"]
    j.gae(eps, j.Config(**root["config"]))
    field = AssemblyReward(cad_triangles("plug"), cad_triangles("socket"), "cuda", Task())
    sdf = j.FixtureSDF(field.fixture_nodes).cuda()
    for mode in MODES:
        if (OUT / (mode + "_pre.json")).exists():
            continue
        x = build(j, root, w, mode)
        with torch.no_grad():
            distribution(x, eps[0], 0, j.as_tensor(eps[0].online_pose[:4], "cuda"))
        measure_one(j, x, eps, m, sdf)


def preconditions(m):
    from pose_while_inserting.task_checkpoint import verify_equal

    rows = json.loads((OUT / "full.json").read_text())
    assert [v["mode"] for v in rows] == list(MODES)
    for row in rows:
        assert max(row["logp"], row["full_max_logp_error"]) < m["replay_limit"]
    pre = {k: json.loads((OUT / (k + "_pre.json")).read_text()) for k in MODES}
    grads = {k: load(OUT / (k + "_grad.pt")) for k in MODES}
    for mode, row in pre.items():
        assert row["mode"] == mode and row["fragments"] == pre["joint"]["fragments"]
        assert row["max_log_ratio"] < 0.001 and row["kl"] <= 1.5 * m["target_kl"]
        assert row["critic_loss"] == pre["joint"]["critic_loss"]
        assert row["loss"]["policy"] == pre["joint"]["loss"]["policy"]
        if mode != "frozen":
            assert row["loss"] == pre["joint"]["loss"]
        verify_equal(grads[mode]["numpy_rng"], grads["joint"]["numpy_rng"])
        for k in ("actor", "critic"):
            verify_equal(grads[mode]["raw"][k], grads["joint"]["raw"][k])
    delta = {}
    for k, g in grads["joint"]["raw"].items():
        if k not in ("actor", "critic"):
            policy = grads["joint"]["policy"][k]
            # FP32 separate backward sums and one combined backward have different
            # reduction orders. Report residuals against BOTH policy and total.
            diff = g - grads["stop"]["raw"][k]
            residual = norm(diff - policy)
            delta[k] = dict(
                policy_relative=residual / norm(policy),
                total_relative=residual / norm(g),
                cos=cos(diff, policy),
            )
            assert delta[k]["total_relative"] < 0.001 and delta[k]["cos"] > 0.999
    print("GRADIENT_IDENTITY", delta, flush=True)
    write(OUT / "identity.json", delta)
    return pre, grads


def step(x, grad, root=OUT):
    names = parts(x)
    before = {k: vector(ps) for k, ps in names.items()}
    for k, ps in names.items():
        g = grad["raw"][k].cuda()
        for p, chunk in zip(ps, g.split([p.numel() for p in ps])):
            if p.requires_grad:
                p.grad = chunk.view_as(p)
            else:
                assert not chunk.any()
    # Same joint/global and independent Critic clips as joint_ppo.update.
    joint = [p for k, model in x.models.items() if k != "critic" for p in model.parameters()]
    clips = [
        float(torch.nn.utils.clip_grad_norm_(ps, x.c.grad_limit, error_if_nonfinite=True))
        for ps in (joint, x.critic.parameters())
    ]
    clipped = {k: vector(ps, True) for k, ps in names.items()}
    print("READY", x.mode, clips, flush=True)
    dest = root / x.mode
    dest.mkdir()
    begin = r.tick()
    x.opts[0].step()
    mid = r.tick()
    x.opts[1].step()
    end = r.tick()
    rows = []
    for k, ps in names.items():
        change = vector(ps) - before[k]
        rows.append(
            dict(
                mode=x.mode,
                module=k,
                param=norm(before[k]),
                pre=norm(grad["raw"][k]),
                post=norm(clipped[k]),
                update=norm(change),
                relative=norm(change) / norm(before[k]),
            )
        )
    return rows, dict(
        global_norm=clips[0],
        value_norm=clips[1],
        joint_step_ms=1000 * (mid - begin),
        critic_step_ms=1000 * (end - mid),
        peak_MB=torch.cuda.max_memory_allocated() / 1e6,
    )


def update():
    from pose_while_inserting import joint_ppo as j
    from pose_while_inserting.task_checkpoint import save_round, verify_equal

    m, w = config()
    root = load(OUT / "round_30.pt")
    pre, grads = preconditions(m)
    eps = episodes(j, m)
    records = [json.loads((OUT / g / "record.json").read_text()) for g, _ in m["order"]]
    n = sum(v["steps"] for v in records)
    assert m["schedule"]["actor_minibatch"] <= n <= m["actions_max"]
    for mode in MODES:
        dest = OUT / mode
        if dest.exists():
            assert (dest / "joint.pt").exists(), "Attempted step without checkpoint. Never retry."
            continue
        torch.cuda.reset_peak_memory_stats()
        x = build(j, root, w, mode)
        policy, value = groups(j, x, eps, m)
        assert pre[mode]["fragments"] == [[e.group, s, t] for e, s, t in policy]
        assert pre[mode]["critic_n"] == sum(t - s for _, s, t in value)
        verify_equal(x.rng.bit_generator.state, grads[mode]["numpy_rng"])
        state = copy.deepcopy(root)
        count = state["cumulative_actions"] + n
        stats = dict(
            round=31,
            actions=n,
            cumulative_actions=count,
            joint_updates=1,
            critic_updates=1,
            actor_samples=pre[mode]["n"],
            critic_samples=pre[mode]["critic_n"],
        )
        state.update(
            memory_mode=mode,
            round=31,
            added_round=31,
            cumulative_actions=count,
            perception_trainable=mode != "frozen",
            numpy_rng=x.rng.bit_generator.state,
            next_seeds={0: None},
            action_rng=[load(OUT / "plus/rng_after.pt")],
        )
        state["summaries"].append(stats)
        state["resets"].extend(
            dict(group=row["group"], seed=row["seed"], legal=row["legal"]) for row in records
        )
        state["finished"].extend(records)
        rows, timing = step(x, grads[mode])
        state.update({key: v.state_dict() for key, v in x.models.items()})
        state.update(
            joint_optimizer=x.opts[0].state_dict(),
            value_optimizer=x.opts[1].state_dict(),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),
        )
        save_round(dest / "round_31.pt", state)
        table(mode + "_updates", rows)
        write(dest / "cost.json", timing)
        print("SAVED", mode, timing, flush=True)
        for row in rows:
            assert (row["update"] > 0) == (mode != "frozen" or row["module"] in ("actor", "critic"))


def evaluate(e, x, validator, dest=OUT):
    from frozen_adaptation_results import rotation
    from pose_while_inserting.plug_action import ACTION_M, ACTION_RAD, plug_to_tcp
    from pose_while_inserting.ppo_env import Task
    from scipy.spatial.transform import Rotation

    a = e.d
    n = len(e.transitions)
    begin = r.tick()
    pred = infer_segment(x, e, 0, n)
    inputs, mu = distribution(x, e, 0, pred)
    old = torch.distributions.Normal(
        torch.from_numpy(a["old_mean"]).cuda(), torch.from_numpy(a["old_log_std"]).cuda().exp()
    )
    kl = torch.distributions.kl_divergence(old, x.actor.dist(mu)).sum(1).cpu().numpy()
    duration = r.tick() - begin
    hand = pred.cpu().numpy().astype(float)
    gt = a["label_pose"][:n].astype(float)
    dr = r.base.rot(hand) - r.base.rot(gt)
    dx = (hand[:, :3] - gt[:, :3]) * 1e6
    data = r.base.metrics(hand, gt)
    data["dynamic"] = r.old.cad_error(dr - dr[:1], dx - dx[:1])
    base = Rotation.from_rotvec(a["reference_error"][:n, 3:] * Task.carry_rad) * rotation(
        a["tcp_in_fixture"][:n]
    )

    def map_mean(center, pose):
        return np.stack(
            [plug_to_tcp(u, lever)[0] for u, lever in zip(np.tanh(center), base.apply(pose[:, :3]))]
        )

    now = map_mean(mu.cpu().numpy(), hand)
    previous = map_mean(a["old_mean"], a["behavior_pose"].astype(float))
    difference = now - previous
    data.update(
        kl=kl,
        actor=r.base.norm(inputs.cpu().numpy() - a["actor_input"]),
        mean=r.base.norm(mu.cpu().numpy() - a["old_mean"]),
        plug=r.base.norm(mu.tanh().cpu().numpy() - old.loc.tanh().cpu().numpy()),
        tcp_um=r.base.norm(difference[:, :3]) * ACTION_M * 1e6,
        tcp_deg=r.base.norm(difference[:, 3:]) * np.rad2deg(ACTION_RAD),
    )
    status = []
    for t, q in enumerate(hand):
        out = validator.render_contact(q, a["joint_position_m"][t], a["reference_m"][t], a["valid"][t])
        status.append("ok" if out["candidate_valid"] else out["reason"])
    assert np.isfinite(hand).all() and np.isfinite(kl).all()
    if x.mode in ("before", "frozen"):
        np.testing.assert_array_equal(hand, a["behavior_pose"])
    if x.mode == "before":
        np.testing.assert_array_equal(inputs.cpu().numpy(), a["actor_input"])
        np.testing.assert_array_equal(mu.cpu().numpy(), a["old_mean"])
    np.savez(
        dest / f"{x.mode}_{e.group}.npz",
        pose=hand,
        inputs=inputs.cpu().numpy(),
        mu=mu.cpu().numpy(),
        tcp=now,
        status=status,
        **data,
    )
    fields = (
        "add",
        "dynamic",
        "tip",
        "gx",
        "gy",
        "gz",
        "angle",
        "actor",
        "mean",
        "plug",
        "tcp_um",
        "tcp_deg",
        "kl",
    )
    return dict(
        mode=x.mode,
        group=e.group,
        n=n,
        first=data["add"][0],
        **{k: data[k].mean() for k in fields},
        kl_max=kl.max(),
        invalid=sum(v != "ok" for v in status),
        seconds=duration,
    )


@torch.no_grad()
def report():
    from pose_while_inserting import joint_ppo as j
    from pose_while_inserting.task_checkpoint import verify_equal

    m, w = config()
    eps = episodes(j, m)
    validator = j.CandidateRenderer("cuda")
    rows = []
    params = {}
    for mode in ("before", *MODES):
        state = load(OUT / "round_30.pt" if mode == "before" else OUT / mode / "joint.pt")
        assert state["memory_mode"] == ("initial" if mode == "before" else mode)
        x = build(j, state, w, mode)
        for name, model in x.models.items():
            verify_equal(model.state_dict(), state[name])
        distribution(x, eps[0], 0, j.as_tensor(eps[0].online_pose[:4], "cuda"))
        params[mode] = {k: vector(ps).cpu() for k, ps in parts(x).items()}
        for e in eps:
            rows.append(evaluate(e, x, validator))
            print("POST", rows[-1], flush=True)
    table("fixed", rows)
    diff = []
    for k, v in params["before"].items():
        a, b, c = [params[mode][k] for mode in MODES]
        if k not in ("actor", "critic"):
            assert torch.equal(a, v) and not torch.equal(b, v) and not torch.equal(b, c)
        if k == "critic":
            assert torch.equal(a, b) and torch.equal(b, c)
        diff.append(
            dict(
                module=k,
                frozen=norm(a - v),
                stop=norm(b - v),
                joint=norm(c - v),
                joint_minus_stop=norm(c - b),
                cos=cos(c - v, b - v),
            )
        )
    table("changes", diff)


def verify():
    """Read-only verification of behavior noise, optimizer transfer and exact step counts."""
    from pose_while_inserting.task_checkpoint import verify_equal, validate_round

    m = json.loads((OUT / "manifest.json").read_text())
    src = load(m["source"])
    start = load(OUT / "round_30.pt")
    for key in ("encoder", "actor", "critic", "value_optimizer", "numpy_rng", "torch_rng", "cuda_rng"):
        verify_equal(start[key], src[key])

    def actor_states(state):
        opt = state["joint_optimizer"]
        return [opt["state"][i] for i in opt["param_groups"][1]["params"]]

    verify_equal(actor_states(src), actor_states(start))
    generator = torch.Generator(device="cuda")
    generator.set_state(src["action_rng"][0])
    n = 0
    for group, _ in m["order"]:
        path = OUT / group
        verify_equal(generator.get_state(), load(path / "rng_before.pt"))
        with np.load(path / f"rollout_{m['seeds'][0]}.npz") as a:
            if "pre" in a and len(a["pre"]):
                n += len(a["pre"])
                with np.load(path / "behavior.npz") as b:
                    noise = torch.cat(
                        [torch.randn((1, 6), generator=generator, device="cuda") for _ in a["pre"]]
                    )
                    scale = src["actor"]["log_std"].cuda().clamp(-5.0, 1.0).exp()
                    sample = torch.from_numpy(b["old_mean"]).cuda() + noise * scale
                    torch.testing.assert_close(sample.cpu(), torch.from_numpy(a["pre"]), rtol=0, atol=0)
                assert a["terminated"][-1] and not a["truncated"].any()
        verify_equal(generator.get_state(), load(path / "rng_after.pt"))
    for mode in MODES:
        post = load(OUT / mode / "joint.pt")
        validate_round(post, 31)
        verify_equal(generator.get_state(), post["action_rng"][0])
        assert post["cumulative_actions"] - src["cumulative_actions"] == n
        assert post["memory_mode"] == mode
        opt = post["joint_optimizer"]
        for i in opt["param_groups"][0]["params"]:
            if mode == "frozen":
                assert i not in opt["state"]
            else:
                assert int(opt["state"][i]["step"]) == 1
        for key in ("joint_optimizer", "value_optimizer"):
            old, new = [s[key] for s in (start, post)]
            for i in old["param_groups"][-1]["params"]:
                assert int(new["state"][i]["step"]) - int(old["state"][i]["step"]) == 1
        print(mode, n, "verified")


if __name__ == "__main__":
    main()
