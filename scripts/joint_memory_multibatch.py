"""Two single-slot Memory PPO batches. Only train and eval can start a physical reset."""

import argparse
import copy
import json
from types import SimpleNamespace
import numpy as np
import torch
import joint_memory_update as u

r = u.r
OUT = u.OUT.parent / "joint-memory-ppo-multibatch-v1"
SOURCE = u.OUT / "round_30.pt"
MODES = ("stop", "joint")
N = 320


def read(path):
    return json.loads(path.read_text())


def plan():
    prev, w = u.config()
    a = u.load(SOURCE)
    assert a["round"] == 30 and a["memory_mode"] == "initial" and not a["privileged_actor"]
    assert a["control_pose_source"] == "predicted" and a["update_schedule"] == prev["schedule"]
    assert a["target_kl"] == 0.01 and a["actor_observation_profile"] == "task-relative-18"
    for key, mat in (
        ("prior", w["prior"][None]),
        ("initial.weight", w["initial"].T),
        ("dynamic.weight", w["D"].T),
    ):
        np.testing.assert_array_equal(a["decoder"][key], mat)
    seeds, files, excluded = r.loop.unused(1978000, 3)
    groups = list(r.GROUPS)
    m = dict(
        source=str(SOURCE),
        scene=prev["scene"],
        schedule=a["update_schedule"],
        config=a["config"],
        target_kl=a["target_kl"],
        seeds=seeds,
        files=files,
        excluded=excluded,
        train=[[s, g] for s in seeds[:2] for g in groups],
        evaluation=[[seeds[-1], g] for g in groups],
        offsets=r.GROUPS,
        modes=MODES,
        evaluators=["initial", *MODES],
        batch=N,
        batches=2,
        steps_per_batch=1,
        max_attempts=6,
        horizon=255,
        retries=0,
        tbptt=8,
        logp_limit=0.001,
        order="Stop then Joint, separate real stochastic runs; fresh processes initial/stop/joint deterministic",
        continuation="same environment, pre-update critic bootstrap, fresh prefixes and initial anchor",
        losses="inherited PPO geometry, first shuffled actor and critic fragment groups only",
        analysis="per attempt, complete vs budget-cut; paired frozen replay on initial evaluation inputs; no significance claims",
    )
    OUT.mkdir()
    u.write(OUT / "manifest.json", m)
    print(seeds, len(files), m["train"], m["evaluation"], a["cumulative_actions"])


def config():
    prev, w = u.config()
    m = read(OUT / "manifest.json")
    assert m["scene"] == prev["scene"] and m["source"] == str(SOURCE) and m["offsets"] == r.GROUPS
    assert m["batch"] == N and m["schedule"] == prev["schedule"] and m["modes"] == list(MODES)
    assert m["train"] == [[s, g] for s in m["seeds"][:2] for g in r.GROUPS]
    assert m["evaluation"] == [[m["seeds"][2], g] for g in r.GROUPS]
    return m, w


def restore(j, state, w, mode):
    from pose_while_inserting.task_checkpoint import verify_equal

    x = u.build(j, state, w, mode)
    assert x.enc.cfg.history == 30 and j.BPTT == 8 and x.actor.observation_profile == "task-relative-18"
    for k, v in x.models.items():
        verify_equal(v.state_dict(), state[k])
    x.enc.external_checkpoint = True
    return x


def phases(tr):
    def onset(k):
        return next((i + 1 for i, v in enumerate(tr) if v[k] > 0), len(tr))

    c, h = onset("net_N"), onset("inserted")
    return [
        "first" if not i else "inserted" if i >= h else "contact" if i >= c else "before"
        for i in range(len(tr))
    ]


class Stream(r.Stream):
    """Independent live caches. Read no label from the environment."""

    def rebuild(self, d, t):
        from pose_while_inserting.memory_pose import difference, replay_segment

        start = r.tick()
        assert t > 0 and len(self.trace) == t + 1
        old_first = self.first
        old_anchor = self.anchor
        self.cache = ({}, {})
        self.first, self.u = self.head.initialize(self.enc, d["images"][:1], self.images[:1], d["low"][:1])
        ref = dict(images=self.images, low=d["low"], available=d["available"])
        self.anchor = difference(self.enc, d, ref, 0, 30, self.cache)
        # Only currently active past keys, one frame at a time to match rollout.
        for data, cache in zip((d, ref), self.cache):
            for i in range(max(1, t - 29), t):
                cache[i] = self.enc.frame_tokens(data["images"][i : i + 1].cuda(), d["low"][i : i + 1])[0]
        old = self.trace.pop()
        pose, status = self(d, t)
        assert status == "ok", status
        elapsed = r.tick() - start
        # Independent raw replay of the full episode prefix. Re-render at original conditions.
        images = []
        for i in range(t + 1):
            rgb, issue = r.render(self.renderer, d, i)
            assert not issue and torch.equal(rgb, self.images[i])
            images.append(rgb)
        ref = dict(ref, images=torch.stack(images))
        initial, _ = self.head.initialize(self.enc, d["images"][:1], ref["images"][:1], d["low"][:1])
        torch.testing.assert_close(initial, self.first, rtol=0, atol=0)
        anchor = difference(self.enc, d, ref, 0, 30, ({}, {}))
        torch.testing.assert_close(anchor, self.anchor, atol=0, rtol=0)
        full = torch.cat(list(replay_segment(self.enc, self.head, d, ref, 0, t + 1, online_prefix=True)))
        torch.testing.assert_close(pose, full[-1:], atol=0, rtol=0)
        for data, cache in zip((d, ref), self.cache):
            assert sorted(cache) == list(range(max(0, t - 29), t + 1))
            for i, v in cache.items():
                actual = self.enc.frame_tokens(data["images"][i : i + 1].cuda(), d["low"][i : i + 1])[0]
                assert torch.equal(actual, v)
        np.savez(
            self.dest / "rebuild.npz",
            full=full.cpu().numpy(),
            old_first=old_first.cpu().numpy(),
            first=self.first.cpu().numpy(),
            old_anchor=old_anchor.cpu().numpy(),
            anchor=self.anchor.cpu().numpy(),
        )
        u.write(
            self.dest / "rebuild.json",
            dict(
                t=t,
                keys=sorted(self.cache[0]),
                old=old,
                new=self.trace[-1],
                first_change=u.norm(self.first - old_first),
                anchor_change=u.norm(self.anchor - old_anchor),
                max_pose_error=(pose - full[-1:]).abs().max().item(),
                seconds=elapsed,
                verify_seconds=r.tick() - start - elapsed,
            ),
        )
        print("REBUILT", t, elapsed, flush=True)
        return pose, status


def snapshot(env):
    rw = env.reward
    return dict(
        tick=env.ctx.current_time_step_index,
        count=env.count,
        settled=env.settled,
        desired=[a.tolist() for a in env.desired],
        previous=env.previous.tolist(),
        score=float(rw.previous_score),
        cost=np.asarray(rw.previous_cost).tolist(),
        high=bool(rw.previous_high),
        alignment=[int(rw.ticks), int(rw.alignment_step), int(rw.alignment_physics)],
        capture=int(rw.capture_step),
        success=int(rw.success_step),
        distance=float(env.last_distance),
    )


def save_episode(j, ep, stream, path):
    j.CACHE = path
    ep.save("rollout")
    n = len(ep.transitions)
    if n:
        np.savez(
            path / "behavior.npz",
            rendered=stream.images[:n].numpy(),
            **{k: np.stack([v[k] for v in ep.transitions]) for k in ("old_mean", "old_log_std")},
        )
    u.write(path / "timing.json", stream.trace)


def piece(ep, stream, cut):
    # Absolute time indices retain the full prefix, GAE and minibatches start at update_start.
    e = copy.copy(ep)
    e.transitions = ep.transitions.copy()
    if cut:
        e.transitions[-1] = dict(e.transitions[-1], truncated=True)
    e.d = dict(ep.d)
    for k in ("behavior_pose", "actor_input", "pre", "old_mean", "old_log_std", "logp"):
        e.d[k] = np.stack([v[k] for v in e.transitions])
    e.group = stream.dest.name
    e.ref = dict(images=stream.images, low=e.d["low"], available=e.d["available"])
    e.phase = phases(e.transitions)
    return e


def verify_samples(x, episodes, before, after):
    gen = torch.Generator(device="cuda")
    gen.set_state(before)
    for e in episodes:
        a = e.d
        sl = slice(e.update_start, len(e.transitions))
        mu = torch.from_numpy(a["old_mean"][sl]).cuda()
        noise = torch.cat([torch.randn((1, 6), generator=gen, device="cuda") for _ in mu])
        assert torch.equal(mu + x.actor.dist(mu).scale * noise, torch.from_numpy(a["pre"][sl]).cuda())
    assert torch.equal(gen.get_state(), after)


class Run:
    stream_type = Stream

    def __init__(self, env, j, m, w, mode, path, training, *, checkpoint=None):
        self.env, self.j, self.m, self.w, self.mode, self.path = env, j, m, w, mode, path
        self.training = training
        self.state = u.load(
            checkpoint or (SOURCE if training or mode == "initial" else OUT / mode / "round_32.pt")
        )
        assert self.state["round"] == (30 if training or mode == "initial" else 30 + m["batches"])
        self.x = restore(j, self.state, w, mode)
        env.action_rng = torch.Generator(device="cuda")
        env.action_rng.set_state(self.state["action_rng"][0])
        self.pending = []
        self.rows = []
        self.actions = self.batch = self.last_attempt = 0
        self.overhead = 0.0
        self.resets = []
        self.last_finished = 0
        self.validator = j.CandidateRenderer("cuda")
        self.renderer = j.CandidateRenderer("cpu")
        self.extractor = j.RGBSupport()
        self.sdf = j.FixtureSDF(env.reward.fixture_nodes).cuda()
        with np.load(j.DIRECTORY.parent / "ws-rgb/no_contact.npz") as z:
            self.bg = z["rgb"]
        if not training:
            for net in self.x.models.values():
                net.requires_grad_(False)
        # Warm single-state quaternion kernels before behavior sampling.
        with torch.no_grad():
            low = torch.zeros(1, 21, device="cuda")
            low[:, 10] = 1
            for _ in range(5):
                self.x.actor.policy_input(None, low, self.x.head.prior.float(), low[:, :6])
        torch.cuda.reset_peak_memory_stats()

    def boundary(self, ep, t):
        if self.actions + t != self.m["batch"] * (self.batch + 1):
            return False
        assert t and len(ep.transitions) == t and not ep.d["reset"][t]
        if self.batch + 1 == self.m["batches"]:
            return "batch_cut"
        begin = r.tick()
        before = snapshot(self.env)
        assert before["tick"] == ep.d["physics_step"][t] and before["count"] == t
        cut = piece(ep, self.stream, True)
        cut.reason = "batch_cut"
        self.pending.append(cut)
        folder = self.stream.dest / "cut"
        folder.mkdir()
        save_episode(self.j, cut, self.stream, folder)
        self.update()
        ep.update_start = t
        after = snapshot(self.env)
        assert before == after
        np.testing.assert_array_equal(ep.d["previous_action"][t], ep.transitions[-1]["action"])
        np.testing.assert_array_equal(
            ep.d["reference_error"][t], self.env.reference_observation(*self.env.measured())
        )
        u.write(
            folder / "boundary.json",
            dict(before=before, after=after, old_bootstrap=ep.transitions[-1]["next_value"]),
        )
        self.overhead = r.tick() - begin
        return True

    @torch.enable_grad()
    def update(self):
        from pose_while_inserting.task_checkpoint import save_round, verify_equal

        j, x, eps = self.j, self.x, self.pending
        num = self.batch + 1
        root = self.path / f"batch{num}"
        root.mkdir()
        n = sum(len(e.transitions) - e.update_start for e in eps)
        assert n == self.m["batch"] and num <= self.m["batches"] and self.state["round"] == 29 + num
        assert not torch.is_inference_mode_enabled()
        clock = r.tick()
        advantages = j.gae(eps, x.c)
        after = self.env.action_rng.get_state()
        with torch.no_grad():
            verify_samples(x, eps, self.state["action_rng"][0], after)
            full = u.full(j, x, eps)
        assert full["full_replay_n"] == n
        full.update(
            gae=advantages,
            seconds=r.tick() - clock,
            version=self.state["round"],
            collect_peak_MB=torch.cuda.max_memory_allocated() / 1e6,
        )
        u.write(root / "full.json", full)
        print("REPLAY", num, full, flush=True)
        used = []
        for e in eps:
            for i in range(e.update_start, len(e.transitions)):
                v = e.transitions[i]
                used.append(
                    dict(
                        episode=e.group,
                        t=i,
                        phase=e.phase[i],
                        version=self.state["round"],
                        raw=v["ret"] - v["value"],
                        adv=v["adv"],
                        ret=v["ret"],
                        **{
                            k: v[k]
                            for k in ("reward", "value", "next_value", "terminated", "truncated", "logp")
                        },
                    )
                )
        u.table("gae", used, root)
        summary = self.optimize(root, eps, num)
        state = self.state
        total = state["cumulative_actions"] + n
        state["config"].update(rounds=30 + self.m["batches"], batch=n)
        state.update(
            experiment=self.path.parent.name,
            source=str(SOURCE),
            memory_mode=self.mode,
            perception_trainable=self.mode != "frozen",
            round=30 + num,
            added_round=30 + num,
            cumulative_actions=total,
            numpy_rng=x.rng.bit_generator.state,
            next_seeds={
                0: self.m["train"][len(self.resets)][0] if len(self.resets) < len(self.m["train"]) else None
            },
            attempt_cursor=len(self.resets),
            action_rng=[after],
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),
            joint_optimizer=x.opts[0].state_dict(),
            value_optimizer=x.opts[1].state_dict(),
            budget=self.m,
            **{k: v.state_dict() for k, v in x.models.items()},
        )
        state["summaries"].append(
            dict(
                round=30 + num,
                actions=n,
                cumulative_actions=total,
                **summary,
            )
        )
        state["resets"].extend(self.resets[self.last_attempt :])
        state["finished"].extend(
            [row for row in self.rows[self.last_finished :] if row["legal"] and not row["cut"]]
        )
        self.last_attempt = len(self.resets)
        self.last_finished = len(self.rows)
        state["attempts"] = self.resets
        state["completed"] = self.rows
        path = self.path / f"round_{30+num}.pt"
        save_round(path, state)
        restored = u.load(self.path / "joint.pt")
        for k in (
            *x.models,
            "joint_optimizer",
            "value_optimizer",
            "action_rng",
            "numpy_rng",
            "torch_rng",
            "cuda_rng",
            "config",
            "update_schedule",
        ):
            verify_equal(restored[k], state[k])
        q = restore(j, restored, self.w, self.mode)
        verify_equal(q.enc.state_dict(), x.enc.state_dict())
        opt = restored["joint_optimizer"]
        ids = opt["param_groups"][0]["params"]
        if self.mode == "frozen":
            assert not set(ids).intersection(opt["state"])
            assert not any(p.requires_grad for m in (q.enc, q.head) for p in m.parameters())
        else:
            steps = sum(v["joint_updates"] for v in restored["summaries"][30:])
            assert all(int(opt["state"][i]["step"]) == steps for i in ids)
        self.state = restored
        self.batch = num
        self.pending = []
        print("UPDATED", self.mode, num, summary, flush=True)
        torch.cuda.reset_peak_memory_stats()

    def optimize(self, root, eps, num):
        from pose_while_inserting.task_checkpoint import verify_equal

        j, x = self.j, self.x
        u.measure_one(j, x, eps, self.m, self.sdf, root)
        grad = u.load(root / f"{self.mode}_grad.pt")
        pre = read(root / f"{self.mode}_pre.json")
        verify_equal(x.rng.bit_generator.state, grad["numpy_rng"])
        rows, timing = u.step(x, grad, root)
        u.table("updates", rows, root)
        u.write(root / "cost.json", timing)
        u.clear(x)
        assert all(v["update"] > 0 for v in rows)
        return dict(joint_updates=1, critic_updates=1, actor_samples=pre["n"], critic_samples=pre["critic_n"])

    def execute(self):
        from pose_while_inserting.task_checkpoint import verify_equal
        from frozen_adaptation_results import control_checks

        x, j, env = self.x, self.j, self.env
        order = self.m["train" if self.training else "evaluation"]
        for index, (seed, g) in enumerate(order):
            if self.training and self.actions == self.m["batch"] * self.m["batches"]:
                break
            dest = self.path / f"{index}_{g}_{seed}"
            dest.mkdir()
            self.overhead = 0.0
            env.grasp_x_offset_mm = r.GROUPS[g]
            stream = self.stream = self.stream_type("D", x.enc, x.head, self.renderer, self.validator)
            stream.dest = dest
            kw = (
                dict(memory_rollout=True, policy_boundary=self.boundary)
                if self.training
                else dict(pose_ablation="privileged_actor", control_pose_source="predicted")
            )
            record = dict(seed=seed, group=g, attempt=index, version=self.state["round"])
            self.resets.append(record)
            if self.training:
                torch.save(env.action_rng.get_state(), dest / "rng_before.pt")
            print("ATTEMPT", self.mode, record, flush=True)
            u.write(dest / "attempt.json", record)
            ep = j.collect(
                env,
                tuple(x.models.values()),
                self.validator,
                None,
                self.extractor,
                self.bg,
                seed,
                255,
                not self.training,
                pose_update_mode=stream.mode,
                memory_readout=stream,
                **kw,
            )
            save_episode(j, ep, stream, dest)
            if hasattr(self, "save_substeps"):
                self.save_substeps(ep, dest)
            n = len(ep.transitions)
            record["legal"] = hasattr(ep, "reset_boundary")
            row = j.episode_stats(ep, self.state["round"])
            row.update(
                record,
                cut=ep.reason == "batch_cut",
                success=ep.reason == "success",
                grasp=env.grasp_record,
                reset_error=getattr(ep, "reset_error", None),
                arm="D",
                model=self.mode,
                peak_MB=torch.cuda.max_memory_allocated() / 1e6,
            )
            row["collect_s"] = ep.wall_s - self.overhead
            if (dest / "rebuild.json").exists():
                b = read(dest / "rebuild.json")
                row["collect_s"] -= b["seconds"] + b["verify_seconds"]
            u.write(dest / "record.json", row)
            self.rows.append(read(dest / "record.json"))
            self.actions += n
            print("RESULT", self.mode, seed, g, n, ep.reason, self.actions, flush=True)
            assert not any(ep.decoder_calls)
            if n:
                with np.load(dest / f"rollout_{seed}.npz") as a:
                    control_checks(a, "predicted", False)
                assert ep.transitions[-1]["terminated"] or row["cut"]
                if self.training:
                    torch.save(env.action_rng.get_state(), dest / "rng_after.pt")
                    self.pending.append(piece(ep, stream, False))
            if not self.training:
                for k, v in x.models.items():
                    verify_equal(v.state_dict(), self.state[k])
            elif self.actions == self.m["batch"] * (self.batch + 1):
                self.update()
        summary = dict(actions=self.actions, attempts=len(self.rows), batches=self.batch, records=self.rows)
        u.write(self.path / "run.json", summary)
        print("FINISHED", self.mode, self.actions, self.batch, flush=True)


def physical(mode, training):
    from pathlib import Path

    m, w = config()
    assert mode in m["modes" if training else "evaluators"]
    path = OUT / mode if training else OUT / "evaluation" / mode
    if not training:
        for k in MODES:
            assert read(OUT / k / "run.json")["batches"] == 2
            assert (OUT / k / "round_32.pt").is_file()
    assert not path.exists(), path

    def worker(env):
        from pose_while_inserting import joint_ppo as j

        env.fast_reset = True
        env.oracle_control = None
        assert env.cfg.horizon - 1 == 255 and env.near_hole and env.reference_policy and env.success_terminal
        assert env.reset_distribution == "original" and env.execution_mode == "bounded-reference"
        assert env.action_profile == "plug-centric" and env.inserted_at_horizon
        assert not torch.is_inference_mode_enabled()
        run = Run(env, j, m, w, mode, path, training)
        Path(path).mkdir(parents=True)
        run.execute()

    r.run_physical_scene(worker)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "train", "eval", "report"])
    parser.add_argument("mode", nargs="?", choices=["initial", *MODES])
    args = parser.parse_args()
    if args.stage == "plan":
        plan()
    elif args.stage == "report":
        r.old.kit(report)
    else:
        physical(args.mode, args.stage == "train")


def arrays(path, seed):
    with np.load(path / f"rollout_{seed}.npz") as z:
        a = dict(z)
    if (path / "behavior.npz").exists():
        with np.load(path / "behavior.npz") as z:
            a.update(z)
    return a


def fixed_episode(a, group):
    from frozen_pose_source import poses

    n = len(a["action"])
    low, _ = poses(a)
    d = dict(a, low=low.cuda(), images=torch.from_numpy(a["rgb"]), behavior_pose=a["online_pose"][:n])
    ref = dict(images=torch.from_numpy(a["rendered"]), low=d["low"], available=d["available"])
    return SimpleNamespace(d=d, group=group, ref=ref, transitions=range(n))


def extra_metrics(row, a):
    n = row["steps"]
    if not n:
        return
    pose = a["online_pose"][:n]
    gt = a["label_pose"][:n].astype(float)
    if n > 1:
        stationary = r.base.metrics(gt[1:], gt[:-1])["add"] <= 1
        row["static_n"] = int(stationary.sum())
        if stationary.any():
            row["static_um"] = r.base.metrics(pose[1:], pose[:-1])["add"][stationary].mean()
    if "actor_check" not in row:
        from pose_while_inserting.plug_action import ACTION_M, ACTION_RAD

        cmd = np.diff(a["executed_tcp_action"], axis=0)
        if len(cmd):
            row["tcp_um"] = r.base.norm(cmd[:, :3]).mean() * ACTION_M * 1e6
            row["tcp_deg"] = r.base.norm(cmd[:, 3:]).mean() * np.rad2deg(ACTION_RAD)
            row["pred_jitter_add"] = r.base.metrics(pose[1:], pose[:-1])["add"].mean()
        diff = r.base.labels(gt[0], a["label_pose"].astype(float))["G"]
        row.update(
            final_mm=np.hypot(row["axial_mm"], row["lateral_mm"]),
            grip_slip_mm=r.base.norm(diff[:, :3]).max() / 1000,
            slip_deg=r.base.norm(diff[:, 3:]).max(),
        )
    row["plug_z_mean"] = a["policy_action"][:, 2].mean()
    row["plug_z_negative_limit"] = int((a["policy_action"][:, 2] == -1).sum())
    row["positive_contact"] = int((a["net_N"] > 0).sum())


def compare(left, right):
    """Count the physical prefix only while both trajectories still coincide."""
    n = min(len(left["action"]), len(right["action"]))
    record = {}
    for k in (
        "label_pose",
        "rgb",
        "tcp_in_fixture",
        "reference_error",
        "online_pose",
        "actor_input",
        "pre",
        "executed_tcp_action",
    ):
        unequal = (left[k][:n] != right[k][:n]).reshape(n, -1).any(1)
        record[k] = int(np.flatnonzero(unequal)[0]) if unequal.any() else n
    return record


def continuity(path):
    import csv

    batches = []
    for b in (1, 2):
        with (path / f"batch{b}" / "gae.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == N and all(int(v["version"]) == 29 + b for v in rows)
        batches.append(rows)
    left, right = batches
    ids = [(v["episode"], int(v["t"])) for v in left + right]
    assert len(set(ids)) == 2 * N
    row = dict(mode=path.name, continued=ids[N - 1][0] == ids[N][0])
    if not row["continued"]:
        return row
    key, t = ids[N]
    assert ids[N - 1] == (key, t - 1)
    assert left[-1]["terminated"] == "False" and left[-1]["truncated"] == "True"
    folder = path / key
    seed = int(key.split("_")[-1])
    cut = arrays(folder / "cut", seed)
    entire = arrays(folder, seed)
    log = read(folder / "cut" / "boundary.json")
    assert log["before"] == log["after"]
    for k in (
        "rgb",
        "tcp_in_fixture",
        "arm_q",
        "joint_position_m",
        "reference_m",
        "valid",
        "opening_m",
        "previous_action",
        "physics_step",
        "reference_error",
        "reset",
        "critic_context",
        "available",
    ):
        np.testing.assert_array_equal(cut[k], entire[k][: t + 1])
    for k in (
        "rendered",
        "action",
        "pre",
        "actor_input",
        "reward",
        "next_value",
        "policy_action",
        "executed_tcp_action",
    ):
        np.testing.assert_array_equal(cut[k], entire[k][:t])
    assert cut["truncated"][-1] and not entire["truncated"][t - 1] and not entire["reset"][t]
    assert cut["next_value"][-1] == float(left[-1]["next_value"]) == log["old_bootstrap"]
    assert entire["value"][t] == float(right[0]["value"])
    np.testing.assert_allclose(entire["previous_score"][t], log["before"]["score"], rtol=0, atol=0)
    with np.load(folder / "rebuild.npz") as b:
        np.testing.assert_array_equal(b["full"][-1], entire["online_pose"][t])
    record = read(folder / "rebuild.json")
    return dict(
        row,
        t=t,
        episode=key,
        old_value=cut["next_value"][-1],
        new_value=entire["value"][t],
        tick=entire["physics_step"][t],
        boundary_shift_um=r.base.metrics(entire["online_pose"][t : t + 1], cut["online_pose"][t : t + 1])[
            "add"
        ][0],
        first_change=record["first_change"],
        anchor_change=record["anchor_change"],
        rebuild_s=record["seconds"],
        verification_s=record["verify_seconds"],
    )


def first_update(paired):
    # Only isolate the added policy gradient if the two independent first batches coincide.
    if not all(
        min(v[k] for k in ("rgb", "label_pose", "actor_input", "pre", "executed_tcp_action")) >= v["batch1_n"]
        for v in paired
        if v["model"] == "train" and v["batch1_n"]
    ):
        return
    dirs = [OUT / mode / "batch1" for mode in MODES]
    if (dirs[0] / "gae.csv").read_bytes() != (dirs[1] / "gae.csv").read_bytes():
        return
    stop, joint = [u.load(d / f"{mode}_grad.pt") for mode, d in zip(MODES, dirs)]
    pre = [read(d / f"{mode}_pre.json") for mode, d in zip(MODES, dirs)]
    assert pre[0]["fragments"] == pre[1]["fragments"]
    rows = []
    for name, g in joint["raw"].items():
        diff = g - stop["raw"][name]
        policy = joint["policy"][name]
        if name in ("actor", "critic"):
            assert not diff.any()
            continue
        rows.append(
            dict(
                module=name,
                policy=u.norm(policy),
                difference=u.norm(diff),
                cos=u.cos(diff, policy),
                residual_over_total=u.norm(diff - policy) / u.norm(g),
            )
        )
    u.table("first_update", rows, OUT)


def adam(state, mode):
    out = dict(
        mode=mode,
        version=state["round"],
        actions=state["cumulative_actions"],
        log_std=state["actor"]["log_std"].tolist(),
    )
    for key, names in (("joint_optimizer", ("pose", "actor")), ("value_optimizer", ("critic",))):
        opt = state[key]
        for group, name in zip(opt["param_groups"], names, strict=True):
            steps = {int(opt["state"].get(k, {}).get("step", 0)) for k in group["params"]}
            assert len(steps) == 1
            out[name] = steps.pop()
    return out


def gradients():
    import csv

    summary = []
    gradients = []
    costs = []
    for mode in MODES:
        for num in (1, 2):
            base = OUT / mode / f"batch{num}"
            pre = read(base / f"{mode}_pre.json")
            full = read(base / "full.json")
            cost = read(base / "cost.json")
            with (base / "updates.csv").open() as f:
                changes = {v["module"]: v for v in csv.DictReader(f)}
            with (base / f"{mode}_gradients.csv").open() as f:
                grad = list(csv.DictReader(f))
            selected = [v for v in grad if v["phase"] == "all"]
            share = float(changes["actor"]["pre"]) ** 2 / cost["global_norm"] ** 2
            assert len(selected) == 10 and all(float(v["update"]) > 0 for v in changes.values())
            for v in grad:
                gradients.append(dict(batch=num, mode=mode, **v))
            for phase in ("first", "before", "contact", "inserted", "all"):
                block = [v for v in grad if v["phase"] == phase and v["module"] not in ("actor", "critic")]
                row = dict(mode=mode, batch=num, phase=phase, n=int(block[0]["policy_n"]) if block else 0)
                if block:
                    for a, b, field in (
                        ("policy", "pose", "policy_pose"),
                        ("policy", "sdf", "policy_sdf"),
                        ("pose", "sdf", "sdf_pose"),
                    ):
                        # Cosine on concatenated perception parameters, no averaging module angles.
                        ab = sum(float(v[a]) * float(v[b]) * float(v[field] or 0) for v in block)
                        denom = np.prod([np.linalg.norm([float(v[k]) for v in block]) for k in (a, b)])
                        row[field] = ab / denom if denom else None
                summary.append(row)
            costs.append(
                dict(
                    mode=mode,
                    batch=num,
                    n=pre["n"],
                    critic_n=pre["critic_n"],
                    replay_s=full["seconds"],
                    batch_logp=full["full_max_logp_error"],
                    live_logp=full["logp"],
                    mini_logp=pre["errors"]["logp"],
                    kl=pre["kl"],
                    clip=pre["clip"],
                    actor_share=share,
                    **pre["times"],
                    **cost,
                )
            )
    u.table("gradients", gradients, OUT)
    u.table("conflict", summary, OUT)
    u.table("costs", costs, OUT)


@torch.no_grad()
def report():
    from pose_while_inserting import joint_ppo as j
    from pose_while_inserting.task_checkpoint import verify_equal, validate_round

    _, w = config()
    validator = j.CandidateRenderer("cuda")
    results = []
    times = []
    fixed = []
    paired = []
    changes = []
    curves = OUT / "curves"
    curves.mkdir(exist_ok=True)
    root = u.load(SOURCE)
    counters = []
    for mode in MODES:
        path = OUT / mode
        run = read(path / "run.json")
        assert run["actions"] == 640 and run["batches"] == 2 and run["attempts"] <= 6
        remaining = N
        for rec in run["records"]:
            g, s = rec["group"], rec["seed"]
            folder = path / f"{rec['attempt']}_{g}_{s}"
            if rec["steps"]:
                a = arrays(folder, s)
                extra_metrics(rec, a)
                pred = a["online_pose"][: rec["steps"]]
                truth = a["label_pose"][: rec["steps"]].astype(float)
                metrics = r.base.metrics(pred, truth)
                onset = np.flatnonzero(a["net_N"] > 0)
                t = int(onset[0] + 1) if onset.size else len(pred)
                rec["pre_add"] = metrics["add"][:t].mean()
                rec["post_add"] = metrics["add"][t:].mean() if t < len(pred) else None
                diff = r.base.rot(pred) - r.base.rot(truth)
                shift = (pred[:, :3] - truth[:, :3]) * 1e6
                rec["dynamic_add"] = r.old.cad_error(diff - diff[:1], shift - shift[:1]).mean()
                rec.update({k: v.mean() for k, v in metrics.items()}, first_add=metrics["add"][0])
                rec["depth_mm"] = a["edge_min_depth_m"][-1] * 1e3
                rec["first_inserted"] = int(np.argmax(a["inserted"])) + 1 if a["inserted"].any() else None
                if mode == "joint":
                    other = OUT / "stop" / folder.name
                    if (other / "behavior.npz").exists():
                        paired.append(
                            dict(
                                group=folder.name,
                                model="train",
                                batch1_n=min(remaining, rec["steps"]),
                                **compare(arrays(other, s), a),
                            )
                        )
                    remaining = max(0, remaining - rec["steps"])
            results.append(dict(stage="train", **rec))
            times.extend(
                dict(stage="train", model=mode, group=folder.name, **v)
                for v in read(folder / "timing.json")[: rec["steps"]]
            )
    # Same observations for all versions. No further sampling or history writes.
    original = OUT / "evaluation" / "initial"
    paths = [("before", SOURCE)] + [
        (mode + str(b), OUT / mode / f"round_{30+b}.pt") for mode in MODES for b in (1, 2)
    ]
    vectors = {}
    for label, checkpoint in paths:
        mode = "initial" if label == "before" else label[:-1]
        state = u.load(checkpoint)
        validate_round(state, state["round"])
        counter = adam(state, mode)
        steps = state["round"] - 30
        assert state["cumulative_actions"] == root["cumulative_actions"] + steps * N
        for k in ("pose", "actor", "critic"):
            assert counter[k] == (counters[0] if counters else counter)[k] + steps
        counters.append(counter)
        x = restore(j, state, w, mode)
        x.mode = label
        for net in x.models.values():
            net.requires_grad_(False)
        vectors[label] = {k: u.vector(v).cpu() for k, v in u.parts(x).items()}
        if label == "before" or label.endswith("2"):
            base = OUT / "evaluation" / mode
            run = read(base / "run.json")
            assert len(run["records"]) == 3
            for rec in run["records"]:
                s, g = rec["seed"], rec["group"]
                folder = base / f"{rec['attempt']}_{g}_{s}"
                a = arrays(folder, s)
                metrics = r.monitor(rec, a, x.actor)
                extra_metrics(rec, a)
                if metrics:
                    np.savez(curves / f"closed_{mode}_{g}.npz", **metrics)
                    if mode != "initial" and (original / folder.name / "behavior.npz").exists():
                        paired.append(
                            dict(group=g, model=mode, **compare(arrays(original / folder.name, s), a))
                        )
                results.append(dict(stage="eval", **rec))
                times.extend(
                    dict(stage="eval", model=mode, group=g, **v)
                    for v in read(folder / "timing.json")[: rec["steps"]]
                )
        for rec in read(original / "run.json")["records"]:
            if rec["steps"]:
                s, g = rec["seed"], rec["group"]
                e = fixed_episode(arrays(original / f"{rec['attempt']}_{g}_{s}", s), g)
                u.distribution(x, e, 0, j.as_tensor(e.d["online_pose"][:4], "cuda"))
                fixed.append(u.evaluate(e, x, validator, curves))
        for k, net in x.models.items():
            verify_equal(net.state_dict(), state[k])
    for num in (1, 2):
        for name, v in vectors["before"].items():
            s, h = [vectors[mode + str(num)][name] for mode in MODES]
            changes.append(
                dict(
                    module=name,
                    batch=num,
                    stop=u.norm(s - v),
                    joint=u.norm(h - v),
                    difference=u.norm(h - s),
                    cos=u.cos(s - v, h - v),
                )
            )
    u.table("adam", counters, OUT)
    first_update(paired)
    u.table("episodes", [{k: v for k, v in row.items() if k != "grasp"} for row in results], OUT)
    u.table("times", times, OUT)
    u.table("changes", changes, OUT)
    u.table("prefix", paired, OUT)
    if fixed:
        u.table("fixed", fixed, OUT)
    u.table("boundaries", [continuity(OUT / mode) for mode in MODES], OUT)
    gradients()
    print("REPORT", len(results), len(fixed), root["cumulative_actions"])


if __name__ == "__main__":
    main()
