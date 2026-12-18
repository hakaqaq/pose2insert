"""Frozen replay of the controlled PPO archive. No scene, action execution or update."""

import argparse
from time import monotonic

import numpy as np
import torch

import joint_memory_controlled_results as prev
from joint_memory_controlled_results import job, mb, prior, r, u

H = job.OUT
OUT = H.parent / "joint-memory-ppo-controlled-attribution-v1"
RUNS = ["I", "F2", "S2", "J2", "F3", "S3", "J3", "J1"]
PAIRS = ["JS", "JF", "JI", "SI", "FI"]
N = 255


def protocol():
    m, _ = job.config()
    assert set(prev.model_names(m)) == set(RUNS)
    assert m["evaluation"] == [[s, g] for s in range(1980012, 1980018) for g in ("zero", "minus", "plus")]
    return dict(
        source=str(H),
        initial=m["source"],
        runs=RUNS,
        conditions=m["evaluation"],
        matched=[2, 3],
        extra="I vs J1 only",
        pairs=PAIRS,
        trajectory="all same-repetition terminal models crossed, diagonal exact, F=I",
        drift="rounds 31-34 on I, all completed runs; additional S/J round 33 on S and J",
        primary="JS ADD, forward and reverse inclusion-exclusion and symmetric Shapley",
        phases="pre/contact/inserted; first and last snapshots; 1-29/30-70/71-150/151-255",
        unit="trajectory -> equal offsets -> equal repeats within evaluation seed",
        bootstrap=20000,
        seed=20261216,
        dt=1 / 240,
        history=30,
    )


def cases(m):
    for i, (seed, group) in enumerate(m["conditions"]):
        for src in RUNS:
            yield src, i, seed, group


def path(src, i, seed, group):
    return H / "evaluation" / src / f"{i}_{group}_{seed}"


def folder(src, i):
    return OUT / "frames" / f"{src}_{i:02}"


def networks(src):
    keys = ["I"]
    for run in RUNS[1:]:
        if src == "I" or src[1] == run[1]:
            keys.append(run)
            if src == "I":
                keys.extend(run + str(b) for b in (1, 2, 3))
            elif src[0] in "JS" and run[0] in "JS" and src[1] != "1":
                keys.append(run + "3")
    return keys


def adam(state, opt, group, expected):
    d = state[opt]
    ids = d["param_groups"][group]["params"]
    for k in ids:
        if not expected:
            assert k not in d["state"]
            continue
        data = d["state"][k]
        assert data["step"].item() == expected
        assert all(torch.isfinite(data[q]).all() for q in ("exp_avg", "exp_avg_sq"))
    return expected


def audit(m):
    from pose_while_inserting.task_checkpoint import validate_round, verify_equal

    init = u.load(mb.SOURCE)
    validate_round(init, 30)
    adam(init, "joint_optimizer", 1, 830)
    adam(init, "value_optimizer", 0, 8372)
    records = []
    for name in mb.read(H / "manifest.json")["order"]:
        old = init
        steps = 0
        count = 3 if name in ("S1", "F1") else 4
        assert len(list((H / name).glob("round_*.pt"))) == count
        for b in range(1, count + 1):
            p = H / name / f"batch{b}"
            state = u.load(job.checkpoint(name, b))
            validate_round(state, 30 + b)
            assert state["budget"]["run"] == name and state["control_pose_source"] == "predicted"
            verify_equal(init["update_schedule"], state["update_schedule"])
            if name[0] == "F":
                for key in ("encoder", "decoder"):
                    verify_equal(init[key], state[key])
            policy = prev.read("policy", p)
            applied = [v for v in policy if v["applied"]]
            assert all(bool(v["applied"]) == (v["kl"] <= 0.015) for v in policy)
            assert len(prev.read("critic", p)) == 32
            info = mb.read(p / "schedule.json")
            assert len(applied) == info["joint_updates"] and len(policy) - len(applied) == int(
                info["kl_stop"] is not None
            )
            steps += len(applied)

            def delta(*keys):
                return (
                    sum(
                        float((v.double() - old[k][t].double()).square().sum())
                        for k in keys
                        for t, v in state[k].items()
                    )
                    ** 0.5
                )

            actor = delta("actor")
            perception = delta("encoder", "decoder")
            measured = mb.read(p / "parameter_delta.json")
            np.testing.assert_allclose(actor, measured["actor"], rtol=1e-5)
            np.testing.assert_allclose(
                perception,
                sum(x * x for k, x in measured.items() if k not in ("actor", "critic")) ** 0.5,
                rtol=1e-5,
            )
            records.append(
                dict(
                    name=name,
                    batch=b,
                    steps=len(applied),
                    total=steps,
                    kl_stop=int(len(applied) < len(policy)),
                    peak_kl=max(v["kl"] for v in policy),
                    kl=np.average([v["kl"] for v in applied], weights=[v["n"] for v in applied]),
                    scale=prev.mean(applied, "clip_scale"),
                    share=prev.mean(applied, "actor_share"),
                    actor=actor,
                    perception=perception,
                    pg=adam(state, "joint_optimizer", 0, 0 if name[0] == "F" else steps),
                    actor_step=adam(state, "joint_optimizer", 1, 830 + steps),
                    value_step=adam(state, "value_optimizer", 0, 8372 + b * 32),
                )
            )
            old = state
    assert len(records) == 34 and sum(v["steps"] for v in records) == 254
    u.table("optimization", records, OUT)
    rows = []
    for src, i, seed, group in cases(m):
        p = path(src, i, seed, group)
        row = mb.read(H / "evaluation" / src / "run.json")["records"][i]
        assert (row["seed"], row["group"], row["attempt"], row["steps"]) == (seed, group, i, N)
        assert row["version"] == (30 if src == "I" else 34) and row["success"]
        with np.load(p / "substeps.npz") as z, np.load(p / f"rollout_{seed}.npz") as a, np.load(
            p / "behavior.npz"
        ) as b:
            np.testing.assert_array_equal(z["action"], np.repeat(np.arange(1, N + 1), 5))
            np.testing.assert_array_equal(z["substep"], np.tile(np.arange(1, 6), N))
            np.testing.assert_array_equal(z["tick"], np.arange(1, 5 * N + 1) + a["physics_step"][0])
            np.testing.assert_array_equal(a["previous_action"][1:], a["executed_tcp_action"])
            assert len(b["rendered"]) >= N and len(a["action"]) == N and a["available"][:N].all()
            for k in ["net_N", "lip_N"]:
                np.testing.assert_allclose(z[k].reshape(N, 5).max(1), a[k], atol=1e-9, rtol=1e-6)
            rows.append(dict(src=src, i=i, seed=seed, group=group, n=N, substeps=len(z["tick"])))
    assert len(rows) == 144
    u.table("archive", rows, OUT)
    print("AUDIT", len(records), len(rows), N * len(rows), 5 * N * len(rows), flush=True)


class SingleSlot:
    """Capture repeated, identical-shape CUDA calls only. No padding, no model or episode cache sharing."""

    def __init__(self, x):
        self.x = x
        self.frame = None

    @staticmethod
    def capture(fn, *args):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(*args)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = fn(*args)

        def run(*values):
            for buf, v in zip(args, values, strict=True):
                buf.copy_(v)
            graph.replay()
            return result.clone()

        return run

    def __call__(self, e):
        from pose_while_inserting.memory_pose import spatial

        x = self.x
        n = len(e.transitions)
        low = e.d["low"][:n]
        obs, ref = [v["images"][:n].cuda() for v in (e.d, e.ref)]
        first, _ = x.head.initialize(x.enc, obs[:1], ref[:1], low[:1])

        def history(window, lag):
            return spatial(x.enc.history_memory(window, lag)[0])

        if self.frame is None:
            self.frame = self.capture(x.enc.frame_tokens, obs[:1].clone(), low[:1].clone())
            self.history = self.capture(
                history, low.new_zeros(1, 30, 397, 128), torch.arange(29, -1, -1, device="cuda")
            )

        def encode(rgb):
            tokens = []
            for t in range(n):
                tokens.append(self.frame(rgb[t : t + 1], low[t : t + 1])[0])
                window = torch.stack(tokens[-30:])[None]
                lag = torch.arange(window.size(1) - 1, -1, -1, device="cuda")
                yield (self.history if t >= 29 else history)(window, lag)

        values = []
        for t, (a, b) in enumerate(zip(encode(obs), encode(ref), strict=True)):
            z = a - b
            if not t:
                anchor = z
            pose, _ = x.head(first, z, anchor)
            values.append(pose.float())
        return torch.cat(values)


def commands(src, key, keys):
    if key == "I":
        return keys
    if len(key) == 3:
        return ["I", key]
    return [k for k in keys if k == "I" or (len(k) == 2 and k[1] == key[1])]


@torch.no_grad()
def replay():
    from frozen_adaptation_results import control_checks, rotation
    from pose_while_inserting import joint_ppo as j
    from pose_while_inserting.ppo_env import Task
    from scipy.spatial.transform import Rotation
    from pose_while_inserting.task_checkpoint import verify_equal

    m = mb.read(OUT / "manifest.json")
    assert m == protocol()
    _, w = job.config()
    audit(m)
    nets = {}
    infer = {}
    for key in networks("I"):
        batch = 0 if key == "I" else 4 if len(key) == 2 else int(key[2])
        nets[key] = prev.frozen(j, w, key[:2], batch)
        infer[key] = SingleSlot(nets[key])
    validator = j.CandidateRenderer("cuda")
    start = monotonic()
    tested = set()
    for num, (src, i, seed, g) in enumerate(cases(m), 1):
        dst = folder(src, i)
        if (dst / "ok.json").exists():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        a = mb.arrays(path(src, i, seed, g), seed)
        control_checks(a, "predicted", False)
        e = mb.fixed_episode(a, g)
        base = Rotation.from_rotvec(a["reference_error"][:-1, 3:] * Task.carry_rad) * rotation(
            a["tcp_in_fixture"][:-1]
        )
        keys = networks(src)
        preds = {}
        for key in keys:
            x = nets[key]
            if key.startswith("F") and len(key) == 3:
                # All Frozen checkpoints were checked tensor by tensor against the same I.
                preds[key] = preds["I"]
                continue
            pred = infer[key](e)
            if key not in tested:
                torch.testing.assert_close(pred, u.infer_segment(x, e, 0, N), atol=0, rtol=0)
                tested.add(key)
            hand = pred.cpu().numpy().astype(float)
            if key == src:
                np.testing.assert_array_equal(hand, a["online_pose"][:N])
            if key.startswith("F"):
                np.testing.assert_array_equal(hand, preds["I"])
            assert np.isfinite(hand).all()
            preds[key] = hand
        hands = np.stack(list(preds.values()))
        ref, mask = [torch.from_numpy(a[k][:N]).cuda() for k in ("reference_m", "valid")]
        valid = (
            torch.stack(
                [
                    validator.contact_batch(hands[:, t], a["joint_position_m"][t], ref[t], mask[t])[1]
                    for t in range(N)
                ]
            )
            .cpu()
            .numpy()
        )
        if not valid.all():
            np.savez(dst / "invalid.npz", hands=hands, valid=valid, keys=keys)
            raise ValueError(dst)
        for key, hand in preds.items():
            x = nets[key]
            u.distribution(x, e, 0, x.head.prior.float().expand(5, -1))
            inputs, _ = u.distribution(x, e, 0, torch.tensor(hand, device="cuda", dtype=torch.float32))
            lever = base.apply(hand[:, :3])
            geo = prior.geometry(a, hand)
            np.savez(dst / f"P{key}.npz", pose=hand, **geo)
            for actor in commands(src, key, keys):
                cmd = prior.command(nets[actor].actor, inputs, lever)
                if key == actor == src:
                    for k, z in (("inputs", "actor_input"), ("mu", "old_mean"), ("plug", "policy_action")):
                        np.testing.assert_array_equal(cmd[k], a[z])
                    np.testing.assert_allclose(cmd["std"], np.exp(a["old_log_std"]), atol=1e-7)
                    np.testing.assert_allclose(lever, a["command_lever_F"], atol=1e-7)
                    tcp_max = float(abs(cmd["tcp"] - a["executed_tcp_action"]).max())
                    np.testing.assert_allclose(cmd["tcp"], a["executed_tcp_action"], atol=2e-6)
                np.savez(dst / f"P{key}A{actor}.npz", **cmd)
        u.write(
            dst / "ok.json",
            dict(
                src=src,
                i=i,
                seed=seed,
                group=g,
                keys=keys,
                n=N,
                invalid=0,
                tcp_max=tcp_max,
                diagonal_exact=True,
            ),
        )
        print("CASE", num, src, i, len(keys), round(monotonic() - start, 1), flush=True)
    for key, x in nets.items():
        state = u.load(job.checkpoint(key[:2], 0 if key == "I" else 4 if len(key) == 2 else int(key[2])))
        for k, v in x.models.items():
            verify_equal(v.state_dict(), state[k])
        for opt, k in zip(x.opts, ["joint_optimizer", "value_optimizer"]):
            verify_equal(opt.state_dict(), state[k])
    print("FROZEN_OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "replay"])
    if parser.parse_args().stage == "plan":
        m = protocol()
        OUT.mkdir()
        u.write(OUT / "manifest.json", m)
    else:
        r.old.kit(replay)
