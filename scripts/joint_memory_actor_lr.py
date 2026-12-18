"""Locked 2x2 Memory PPO study. Only explicit train and eval enter physics."""

import argparse
import torch
import numpy as np

import joint_memory_controlled as job
from joint_memory_controlled import mb, r, u
from pose_while_inserting.task_checkpoint import save_round, validate_round, verify_equal

OUT = job.OUT.parent / "joint-memory-ppo-actor-lr-v1"
LOW = OUT / "low" / "round_30.pt"
LR = {"H": 3e-5, "L": 1e-5}
ORDER = ("SH JH JL SL", "JL SL SH JH", "JH SH SL JL")
PAIRS = ["JL-SL", "JL-JH", "SL-SH", "JH-SH", "JL-SL-JH+SH", "SH-I", "JH-I", "SL-I", "JL-I"]


def checkpoint(name, batch=4):
    if name == "I":
        return mb.SOURCE
    if not batch:
        return LOW if name[-1] == "L" else mb.SOURCE
    return OUT / name / f"round_{30+batch}.pt"


def design(seeds, source):
    assert len(set(seeds)) == len(seeds) == 24
    groups = list(r.GROUPS)
    assert groups == ["zero", "minus", "plus"]
    order = [a + str(i + 1) + b for i, seq in enumerate(ORDER) for a, b in seq.split()]
    train, streams = {}, {}
    for i in range(3):
        train[str(i + 1)] = [
            [s, groups[(i + k + j) % 3]] for k, s in enumerate(seeds[6 * i : 6 * i + 6]) for j in range(3)
        ]
        streams[str(i + 1)] = dict(exploration=651001 + i, shuffle=[662001 + i * 10 + b for b in range(4)])
    return dict(
        source=str(mb.SOURCE),
        base="b379e24",
        scene=r.loop.nl.SCENE,
        seeds=seeds,
        training=train,
        streams=streams,
        offsets=r.GROUPS,
        evaluation=[[s, g] for s in seeds[18:] for g in groups],
        order=order,
        evaluators=["I", *order],
        modes={k: job.MODES[k] for k in "SJI"},
        batches=4,
        batch=480,
        source_config=source["config"],
        source_schedule=source["update_schedule"],
        target_kl=source["target_kl"],
        actor_lr=LR,
        horizon=255,
        tbptt=8,
        retries=0,
        train_attempts=18,
        eval_attempts=18,
        max_train_actions=23040,
        eval_max=234,
        control="predicted",
        replay_limit=0.001,
        diagnostic_batches=[1, 2, 3, 4],
        rng="Restore full source first. Set exploration stream once per run, shuffle stream once per batch. Matched by repetition.",
        contrasts=PAIRS,
        bootstrap=20000,
        bootstrap_seed=673001,
        primary="Tip on common pre-action prefix through earliest first inserted action, force magnitude integral at 240 Hz on complete horizons. Separate early exits and matched duration. All attempts and legal success.",
        analysis="Equal offsets and matched repeats within seed. Common windows across all four arms for interaction. Stages before contact, through first inserted, after insertion, 30-70. Fixed I observations all batch ends. Terminal JS crossed by LR and repeat.",
        stop="No retry. Budget exhausted or guard failure: no substitute. Only complete round 34 trained models and I in deterministic evaluation.",
    )


def rates(state, lr):
    validate_round(state, state["round"])
    c = state["config"]
    p, a = state["joint_optimizer"]["param_groups"]
    assert c["actor_lr"] == state["update_schedule"]["actor_lr"] == a["lr"] == lr
    assert c["perception_lr"] == p["lr"] == 1e-6
    assert (
        c["value_lr"]
        == state["value_optimizer"]["param_groups"][0]["lr"]
        == state["update_schedule"]["critic_lr"]
        == 3e-4
    )
    assert (
        state["target_kl"] == 0.01
        and not state["privileged_actor"]
        and state["control_pose_source"] == "predicted"
    )


def config():
    prev, w = u.config()
    source = u.load(mb.SOURCE)
    m = mb.read(OUT / "manifest.json")
    assert all(m[k] == v for k, v in design(m["seeds"], source).items())
    assert prev["schedule"] == m["source_schedule"] and source["source"] == prev["source"]
    rates(source, LR["H"])
    return m, w


def scope(m):
    active = mb.read(OUT / "scope.json")
    assert active["order"] == m["order"][:4] == ["S1H", "J1H", "J1L", "S1L"]
    assert active["deferred"] == m["order"][4:]
    assert active["evaluation"] == m["evaluation"][:12]
    assert active["evaluators"] == ["I", *active["order"]]
    assert active["eval_attempts"] == 12 and active["eval_max"] == 60
    assert active["max_train_actions"] == 7680
    return m | active


def active_config():
    m, w = config()
    return scope(m), w


def plan():
    prev, w = u.config()
    source = u.load(mb.SOURCE)
    rates(source, LR["H"])
    assert source["round"] == 30 and source["experiment"] == u.OUT.name and source["memory_mode"] == "initial"
    assert source["update_schedule"] == prev["schedule"] and source["source"] == prev["source"]
    for key, v in (
        ("prior", w["prior"][None]),
        ("initial.weight", w["initial"].T),
        ("dynamic.weight", w["D"].T),
    ):
        np.testing.assert_array_equal(source["decoder"][key], v)
    assert not OUT.exists()
    seeds, files, excluded = r.loop.unused(1981000, 24)
    m = design(seeds, source)
    m.update(files=files, excluded=excluded)
    OUT.mkdir()
    u.write(OUT / "manifest.json", m)
    LOW.parent.mkdir()
    source["config"]["actor_lr"] = source["update_schedule"]["actor_lr"] = source["joint_optimizer"][
        "param_groups"
    ][1]["lr"] = LR["L"]
    save_round(LOW, source)
    verify_equal(u.load(LOW), source)
    config()
    print("LOCKED", seeds, len(files), m["order"], m["streams"])


@torch.no_grad()
def preflight():
    from pose_while_inserting import joint_ppo as j

    m, w = config()
    source = u.load(mb.SOURCE)
    a = mb.arrays(job.OUT / "evaluation/I/0_zero_1980012", 1980012)
    e = mb.fixed_episode(a, "zero")
    ref = None
    records = {}
    for name in m["order"][:4]:
        state = u.load(checkpoint(name, 0))
        lr = LR[name[-1]]
        rates(state, lr)
        expected = u.load(mb.SOURCE)
        expected["config"]["actor_lr"] = expected["update_schedule"]["actor_lr"] = expected[
            "joint_optimizer"
        ]["param_groups"][1]["lr"] = lr
        verify_equal(state, expected)
        x = mb.restore(j, state, w, job.MODES[name[0]])
        assert j.UpdateSchedule.from_checkpoint(x.c, state).actor_lr == x.opts[0].param_groups[1]["lr"] == lr
        for _ in range(5):
            x.actor.policy_input(None, e.d["low"][:1], x.head.prior.float(), e.d["low"][:1, :6])
        poses = u.infer_segment(x, e, 0, 32)
        inputs, mean = u.distribution(x, e, 0, poses)
        values = [poses, inputs, mean, x.actor.dist(mean).scale]
        if ref is None:
            ref = values
        verify_equal(values, ref)
        records[name] = dict(lr=lr, frames=len(poses), identical=True)
    u.write(OUT / "preflight.json", dict(checks=records, initial=mb.adam(source, "initial")))
    print("PREFLIGHT_OK", records, flush=True)


class Run(job.Controlled):
    def check_rates(self):
        lr = self.m["schedule"]["actor_lr"]
        rates(self.state, lr)
        assert self.x.c.actor_lr == self.x.opts[0].param_groups[1]["lr"] == lr
        assert self.x.opts[0].param_groups[0]["lr"] == 1e-6 and self.x.opts[1].param_groups[0]["lr"] == 3e-4

    def execute(self):
        self.check_rates()
        super().execute()

    def update(self):
        self.check_rates()
        super().update()
        self.check_rates()


def physical(name, training):
    m, w = config()
    active = scope(m)
    assert name in active["order" if training else "evaluators"] and (OUT / "preflight.json").exists()
    if not training:
        m = active
        assert all(mb.read(OUT / k / "done.json")["batches"] == 4 for k in m["order"])
    lr = LR["H" if name == "I" else name[-1]]
    m["schedule"] = dict(m["source_schedule"], actor_lr=lr)
    ck = checkpoint(name, 0 if training else 4)
    state = u.load(ck)
    rates(state, lr)
    if training or name == "I":
        assert state["round"] == 30
    else:
        assert mb.read(OUT / name / "done.json")["batches"] == 4 and state["budget"]["run"] == name
    del state
    job.physical_run(name, training, m, w, OUT, ck, Run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "preflight", "train", "eval"))
    parser.add_argument("name", nargs="?")
    args = parser.parse_args()
    if args.stage == "plan":
        plan()
    elif args.stage == "preflight":
        r.old.kit(preflight)
    else:
        physical(args.name, args.stage == "train")
