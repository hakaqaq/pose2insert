"""One single-slot run per process. Only train/eval enter physics. No resume of a consumed list."""

import argparse
from pathlib import Path
import traceback

import numpy as np
import torch

import joint_memory_attribution as prior

mb, u, r = prior.mb, prior.u, prior.r
OUT = mb.OUT.parent / "joint-memory-ppo-controlled-training-v1"
MODES = {"F": "frozen", "S": "stop", "J": "joint", "I": "initial"}
FIXED = dict(
    normal=mb.OUT / "evaluation/initial/0_zero_1978002",
    blocked=mb.OUT / "evaluation/stop/1_minus_1978002",
    translation=prior.OUT / "C/3_zero_1979001",
    rotation=prior.OUT / "D/7_minus_1979002",
)
BATCH = 480
ROUNDS = 4


def checkpoint(name, batch=ROUNDS):
    return mb.SOURCE if name == "I" else OUT / name / f"round_{30+batch}.pt"


def design(seeds, state):
    assert len(set(seeds)) == len(seeds) == 18
    groups = list(r.GROUPS)
    assert groups == ["zero", "minus", "plus"]
    train = {}
    streams = {}
    for i in range(3):
        rep = str(i + 1)
        train[rep] = [
            [s, groups[(i + k + j) % 3]] for k, s in enumerate(seeds[4 * i : 4 * i + 4]) for j in range(3)
        ]
        streams[rep] = dict(exploration=621001 + i, shuffle=[632001 + i * 10 + b for b in range(ROUNDS)])
    order = [k + str(i + 1) for i, seq in enumerate(("FSJ", "SJF", "JFS")) for k in seq]
    return dict(
        source=str(mb.SOURCE),
        scene=r.loop.nl.SCENE,
        seeds=seeds,
        training=train,
        streams=streams,
        offsets=r.GROUPS,
        evaluation=[[s, g] for s in seeds[12:] for g in groups],
        order=order,
        evaluators=["I", *order],
        modes=MODES,
        batches=ROUNDS,
        batch=BATCH,
        schedule=state["update_schedule"],
        source_config=state["config"],
        target_kl=state["target_kl"],
        horizon=255,
        tbptt=8,
        retries=0,
        train_attempts=12,
        eval_attempts=18,
        max_train_actions=17280,
        eval_max=180,
        control="predicted",
        replay_limit=0.001,
        rng="restore all streams; replace slot exploration once per run and numpy permutation per batch; same streams within repetition",
        fixed={k: str(v) for k, v in FIXED.items()},
        interventions=["real", "repeat", "shuffle"],
        shuffle_seed=642311,
        analysis="Final round 34 only. JS primary, JF SF secondary, FI SI JI vs initial. All attempts and common legal. Episode/offset/seed/rep equal. Actual length and shortest across legal models. Stages per attribution; actions 30-70 inclusive. ADD, tip, rotation, insert, force, slip, reward. Fixed-state swaps vs I.",
        stop="No retries. Failed guard stops run. Insufficient actions retain partial, no final eval. KL skips policy only.",
    )


def config():
    prev, w = u.config()
    state = u.load(mb.SOURCE)
    m = mb.read(OUT / "manifest.json")
    expected = design(m["seeds"], state)
    assert all(m[k] == v for k, v in expected.items())
    assert prev["schedule"] == m["schedule"] and state["target_kl"] == 0.01
    return m, w


def plan():
    from pose_while_inserting.task_checkpoint import validate_round, verify_equal

    prev, w = u.config()
    state = u.load(mb.SOURCE)
    validate_round(state, 30)
    assert state["memory_mode"] == "initial" and state["experiment"] == u.OUT.name
    assert not state["privileged_actor"] and state["control_pose_source"] == "predicted"
    assert state["update_schedule"] == prev["schedule"] and state["source"] == prev["source"]
    original = u.load(Path(prev["source"]))
    for key in (
        "actor",
        "critic",
        "encoder",
        "value_optimizer",
        "summaries",
        "numpy_rng",
        "cuda_rng",
        "torch_rng",
    ):
        verify_equal(state[key], original[key])
    for opt in (state, original):
        adam = opt["joint_optimizer"]
        assert not set(adam["param_groups"][0]["params"]).intersection(adam["state"])

    def actor_moments(x):
        opt = x["joint_optimizer"]
        return [opt["state"][k] for k in opt["param_groups"][1]["params"]]

    verify_equal(actor_moments(original), actor_moments(state))
    for k, v in (
        ("prior", w["prior"][None]),
        ("initial.weight", w["initial"].T),
        ("dynamic.weight", w["D"].T),
    ):
        np.testing.assert_array_equal(state["decoder"][k], v)
    for folder in FIXED.values():
        row = mb.read(folder / "record.json")
        assert row["steps"] and (folder / "behavior.npz").exists()
    assert not OUT.exists()
    seeds, files, excluded = r.loop.unused(1980000, 18)
    m = design(seeds, state)
    m.update(files=files, excluded=excluded)
    OUT.mkdir()
    u.write(OUT / "manifest.json", m)
    config()
    print("LOCKED", seeds, len(files), m["order"], m["schedule"], m["streams"])


class Substeps:
    """Read-only observation of the existing protection checks. Never change the reason."""

    def __init__(self):
        self.rows = []

    def record(self, env, action, substep, loads, net, relative, errors, reason):
        from isaaclab.utils.math import quat_apply, quat_error_magnitude

        delta = (relative[0] + quat_apply(relative[1], env.grip_P) - env.initial_point)[0]
        rotation = quat_error_magnitude(relative[1], env.initial_grasp[1]).item()
        self.rows.append(
            [
                env.count + 1,
                substep + 1,
                int(env.ctx.current_time_step_index),
                net,
                loads[0],
                *delta.tolist(),
                delta.norm().item(),
                rotation,
                *errors,
            ]
        )
        return reason

    def save(self, ep, dest):
        rows = np.asarray(self.rows, dtype=float).reshape(-1, 13)
        keys = "action substep tick net_N lip_N dx_m dy_m dz_m grip_m rotation_rad axial_m lateral_m angle_rad".split()
        np.savez(dest / "substeps.npz", **dict(zip(keys, rows.T)))
        assert len(rows) == sum(v["substeps"] for v in ep.transitions)
        self.rows.clear()


class Live(mb.Stream):
    def __call__(self, d, t):
        self.current = super().__call__(d, t)
        return self.current

    def rebuild(self, d, t):
        if any(p.requires_grad for p in self.enc.parameters()):
            return super().rebuild(d, t)
        assert len(self.trace) == t + 1 and self.current[1] == "ok"
        assert all(sorted(cache) == list(range(max(0, t - 29), t + 1)) for cache in self.cache)
        return self.current


def capture_gradients(x, blocks, losses, phase, sums, counts):
    # Keep the optimizer's gradient accumulation separate from per-loss diagnostics.
    saved = {p: p.grad for ps in blocks.values() for p in ps}
    for tag in dict.fromkeys(phase):
        ix = [i for i, g in enumerate(phase) if g == tag]
        for k, v in losses.items():
            u.clear(x)
            if v.requires_grad:
                v[ix].sum().backward(retain_graph=True)
            grads = {key: u.vector(ps, True) for key, ps in blocks.items()}
            for label in (tag, "all"):
                counts[label, k] = counts.get((label, k), 0) + len(ix)
                store = sums.setdefault(label, {})
                if k not in store:
                    store[k] = {key: g.clone() for key, g in grads.items()}
                else:
                    for key, g in grads.items():
                        store[k][key].add_(g)
    for p, grad in saved.items():
        p.grad = grad


def diagnostics(blocks, sums, counts, mode, root):
    for k, ps in blocks.items():
        g = u.vector(ps, True)
        recon = sum(d[k] / counts["all", key] for key, d in sums["all"].items())
        assert u.norm(g - recon) / max(u.norm(g), 1e-18) < 0.001, k
        if k not in ("actor", "critic"):
            assert (u.norm(sums["all"]["policy"][k]) > 0) == (mode == "joint")
            assert (u.norm(g) > 0) == (mode != "frozen")
    # Cosine for the full perception vector must include relative module magnitudes.
    keys = [k for k in blocks if k not in ("critic", "actor")]
    blocks = dict(blocks, perception=sum([blocks[k] for k in keys], []))
    for terms in sums.values():
        for vectors in terms.values():
            vectors["perception"] = torch.cat([vectors[k] for k in keys])
    rows = u.gradient_rows(blocks, sums, counts)
    for row in rows:
        assert all(np.isfinite(v) for v in row.values() if isinstance(v, float))
    u.table("gradients", rows, root)


def apply_step(x, blocks, which, meta, changes):
    names = {k: v for k, v in blocks.items() if (k == "critic") == bool(which)}
    before = {k: u.vector(ps) for k, ps in names.items()}
    raw = {k: u.norm(u.vector(ps, True)) for k, ps in names.items()}
    params = [p for group in x.opts[which].param_groups for p in group["params"]]
    total = float(torch.nn.utils.clip_grad_norm_(params, x.c.grad_limit, error_if_nonfinite=True))
    post = {k: u.norm(u.vector(ps, True)) for k, ps in names.items()}
    start = r.tick()
    x.opts[which].step()
    meta.update(
        step_ms=1000 * (r.tick() - start),
        grad_norm=total,
        clip_scale=min(1.0, x.c.grad_limit / (total + 1e-6)),
    )
    if not which:
        meta["actor_share"] = raw["actor"] ** 2 / max(1e-30, sum(g**2 for g in raw.values()))
    for k, ps in names.items():
        delta = u.norm(u.vector(ps) - before[k])
        assert np.isfinite(delta)
        changes.append(
            dict(
                kind=meta["kind"],
                visit=meta["visit"],
                module=k,
                pre=raw[k],
                post=post[k],
                update=delta,
                relative=delta / u.norm(before[k]),
            )
        )


class Controlled(mb.Run):
    stream_type = Live

    def save_substeps(self, ep, dest):
        self.env.execution_probe.save(ep, dest)

    def optimize(self, root, eps, num):
        from pose_while_inserting.parallel_update import critic_backward
        from pose_while_inserting.task_checkpoint import verify_equal

        x, j = self.x, self.j
        at = r.tick()
        schedule = j.UpdateSchedule.from_checkpoint(x.c, self.state)
        assert (
            x.opts[0].param_groups[-1]["lr"] == schedule.actor_lr
            and x.opts[1].param_groups[0]["lr"] == schedule.critic_lr
        )
        blocks = u.parts(x)
        before = {k: u.vector(v) for k, v in blocks.items()}
        stream = self.m["streams"][self.m["run"][1]]
        x.rng = np.random.default_rng(stream["shuffle"][num - 1])
        chunks = [
            (e, s, min(s + j.BPTT, len(e.transitions)))
            for e in eps
            for s in range(e.update_start, len(e.transitions), j.BPTT)
        ]
        x.rng.shuffle(chunks)
        u.write(root / "order.json", [[e.group, s, t] for e, s, t in chunks])

        def groups(width):
            w = width // j.BPTT
            return [chunks[i : i + w] for i in range(0, len(chunks), w)]

        policy = groups(schedule.actor_minibatch)
        critic = groups(schedule.critic_minibatch)
        policy_log, value_log, changes = [], [], []
        for visit in range(schedule.actor_epochs * len(policy)):
            epoch, index = divmod(visit, len(policy))
            group = policy[index]
            size = sum(t - s for _, s, t in group)
            u.clear(x)
            stats, objs = [], []
            errs = [] if not visit else None
            diag = not visit and num in self.m.get("diagnostic_batches", (1, 4))
            sums, counts = {}, {}
            for e, s, t in group:
                losses, total = u.policy_fragment(j, x, e, s, t, self.sdf, stats, errs, size)
                vals = torch.stack(list(losses.values()), 1).detach()
                assert vals.isfinite().all() and total.isfinite()
                objs.append(vals)
                if diag:
                    capture_gradients(x, blocks, losses, e.phase[s:t], sums, counts)
                total.backward()
            assert all(p.grad is None for p in blocks["critic"])
            assert len(stats) == size and np.isfinite(stats).all()
            kl, ratio = np.asarray(stats)[:, :2].T
            loss = dict(zip(losses, torch.cat(objs).mean(0).tolist()))
            meta = dict(
                kind="policy",
                epoch=epoch + 1,
                index=index + 1,
                visit=visit + 1,
                n=size,
                kl=float(kl.mean()),
                ratio_min=float(ratio.min()),
                ratio_max=float(ratio.max()),
                ratio=float(ratio.mean()),
                max_abs_logp_delta=float(abs(np.log(ratio)).max()),
                clip=float((abs(ratio - 1) > x.c.clip).mean()),
                pose=loss["translation"] + loss["rotation"],
                **loss,
            )
            if diag:
                diagnostics(blocks, sums, counts, self.mode, root)
            if not visit:
                assert meta["max_abs_logp_delta"] < 0.001
                u.write(root / "first.json", {k: max(v[k] for v in errs) for k in errs[0]})
            meta["applied"] = meta["kl"] <= 1.5 * self.m["target_kl"]
            policy_log.append(meta)
            if meta["applied"]:
                apply_step(x, blocks, 0, meta, changes)
            else:
                assert all(p.grad is None or p.grad.isfinite().all() for ps in blocks.values() for p in ps)
            u.table("policy", policy_log, root)
            print("POLICY", num, visit + 1, meta["kl"], meta["applied"], flush=True)
            if not meta["applied"]:
                break
        # Same fixed value targets and shuffled fragment order, independent of policy KL.
        for visit in range(schedule.critic_epochs * len(critic)):
            epoch, index = divmod(visit, len(critic))
            group = critic[index]
            u.clear(x)
            pred = []
            hook = x.critic.register_forward_hook(lambda model, inputs, y: pred.append(y.detach()))
            try:
                critic_backward(group, x.critic, (x.enc, x.head, x.actor), None, None)
            finally:
                hook.remove()
            assert all(p.grad is None for k, ps in blocks.items() if k != "critic" for p in ps)
            target = j.as_tensor([row["ret"] for e, s, t in group for row in e.transitions[s:t]], "cuda")
            assert len(pred) == 1 and pred[0].shape == target.shape
            mse = (pred[0] - target).square().mean().item()
            assert np.isfinite(mse)
            meta = dict(
                kind="critic", epoch=epoch + 1, index=index + 1, visit=visit + 1, n=len(target), critic=mse
            )
            apply_step(x, blocks, 1, meta, changes)
            value_log.append(meta)
        u.clear(x)
        u.table("critic", value_log, root)
        u.table("updates", changes, root)
        delta = {k: u.norm(u.vector(ps) - before[k]) for k, ps in blocks.items()}
        u.write(root / "parameter_delta.json", delta)
        if self.mode == "frozen":
            for k in ("encoder", "decoder"):
                verify_equal(x.models[k].state_dict(), self.state[k])
                assert not x.models[k].training and all(
                    p not in x.opts[0].state and not p.requires_grad for p in x.models[k].parameters()
                )
        steps = [v for v in policy_log if v["applied"]]
        p = sum(v["n"] for v in steps)
        c = sum(v["n"] for v in value_log)
        assert p <= BATCH * schedule.actor_epochs and c == BATCH * schedule.critic_epochs
        result = dict(
            joint_updates=len(steps),
            critic_updates=len(value_log),
            actor_samples=p,
            critic_samples=c,
            visits=p / BATCH,
            kl_stop=None if policy_log[-1]["applied"] else len(policy_log),
            skipped=schedule.actor_epochs * BATCH - p,
            seconds=r.tick() - at,
            peak_MB=torch.cuda.max_memory_allocated() / 1e6,
        )
        u.write(root / "schedule.json", result)
        return result


def physical(name, training):
    m, w = config()
    physical_run(name, training, m, w, OUT, mb.SOURCE if training else checkpoint(name))


def physical_run(name, training, m, w, output, ck, runner=Controlled):
    assert name in m["order" if training else "evaluators"]
    mode = MODES[name[0]]
    if training:
        m.update(train=m["training"][name[1]], run=name)
    path = output / name if training else output / "evaluation" / name
    assert ck.exists()
    path.mkdir(parents=True)

    def worker(env):
        from pose_while_inserting import joint_ppo as j
        from pose_while_inserting.task_checkpoint import verify_equal

        env.fast_reset = True
        env.oracle_control = None
        assert not torch.is_inference_mode_enabled() and not env.log_force_only
        assert env.cfg.horizon - 1 == 255 and env.near_hole and env.reference_policy and env.success_terminal
        assert env.reset_distribution == "original" and env.execution_mode == "bounded-reference"
        assert env.action_profile == "plug-centric" and env.inserted_at_horizon
        run = runner(env, j, m, w, mode, path, training, checkpoint=ck)
        if training:
            stream = m["streams"][name[1]]
            env.action_rng.manual_seed(stream["exploration"])
            run.state["action_rng"] = [env.action_rng.get_state()]
            torch.save(env.action_rng.get_state(), path / "exploration.pt")
        assert env.execution_probe is None
        env.execution_probe = Substeps()
        try:
            with torch.no_grad():
                run.execute()
        finally:
            env.execution_probe = None
        assert run.actions <= (BATCH * ROUNDS if training else m["eval_attempts"] * 255)
        if training:
            assert len(run.rows) <= m["train_attempts"] and run.batch == run.actions // BATCH
        else:
            assert len(run.rows) == m["eval_attempts"] and run.batch == 0
            for opt, key in zip(run.x.opts, ("joint_optimizer", "value_optimizer")):
                verify_equal(opt.state_dict(), run.state[key])
        print("RUN_OK", name, run.actions, run.batch, flush=True)
        u.write(
            path / "done.json",
            dict(name=name, actions=run.actions, batches=run.batch, attempts=len(run.rows)),
        )

    try:
        r.run_physical_scene(worker)
    except Exception:
        (path / "stopped.log").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "train", "eval"))
    parser.add_argument("name", nargs="?")
    args = parser.parse_args()
    if args.stage == "plan":
        plan()
    else:
        physical(args.name, args.stage == "train")
