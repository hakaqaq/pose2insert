"""Frozen factorial swaps. Only physical steps Isaac Sim. See manifest before use."""

import argparse

import numpy as np
import torch

import joint_memory_multibatch as mb

u, r = mb.u, mb.r
OUT = mb.OUT.parent / "joint-memory-pose-policy-attribution-v1"
MODES = {"0": "initial", "S": "stop", "J": "joint"}
FILES = {"0": mb.SOURCE, "S": mb.OUT / "stop/round_32.pt", "J": mb.OUT / "joint/round_32.pt"}
ARMS = {"A": "00", "B": "SS", "C": "JJ", "D": "J0", "E": "0J"}
CONTRASTS = {"D-A": "DA", "E-A": "EA", "C-E": "CE", "C-D": "CD", "C-D-E+A": "CDEA", "C-B": "CB"}
OLD = 1978002
SAT = 0.99
WINDOW = 5
NORM = r.base.norm
REWARDS = (
    "progress_reward",
    "pose_axial_reward",
    "pose_lateral_reward",
    "pose_rotation_reward",
    "first_capture_reward",
    "first_joint_alignment_reward",
    "success_reward",
)


def table(name, rows):
    u.table(name, rows, OUT)


def plan():
    m, _ = mb.config()
    assert m["seeds"][-1] == OLD and not OUT.exists()
    seeds, files, excluded = r.loop.unused(1979000, 4)
    assert not set(seeds).intersection(m["seeds"])
    order = [[s, g] for s in seeds for g in r.GROUPS]
    for key, path in FILES.items():
        a = u.load(path)
        assert a["memory_mode"] == MODES[key] and a["round"] == (30 if key == "0" else 32)
        assert not a["privileged_actor"] and a["control_pose_source"] == "predicted"
        assert a["actor_observation_profile"] == "task-relative-18"
    OUT.mkdir()
    u.write(
        OUT / "manifest.json",
        dict(
            seeds=seeds,
            files=files,
            excluded=excluded,
            old_seed=OLD,
            evaluation=order,
            arms=ARMS,
            order=[[arm, s, g] for arm in ARMS for s, g in order],
            models={k: str(p) for k, p in FILES.items()},
            scene=m["scene"],
            offsets=r.GROUPS,
            training=False,
            horizon=255,
            retries=0,
            attempts=60,
            deterministic=True,
            control="predicted",
            contrast=CONTRASTS,
            saturation=SAT,
            peak_radius_actions=WINDOW,
            primary="pair offsets within each independent seed then equal-weight seeds; all attempts for success",
            replay="own raw dual streams; command deltas vs P0 A0 on identical states; diagonal matches online",
            stages="pre-action before contact / after positive net until first inserted / subsequent; peak +/-5 actions",
        ),
    )
    print("LOCKED", seeds, len(files), flush=True)


def locked():
    m = mb.read(OUT / "manifest.json")
    prev, w = mb.config()
    assert m["models"] == {k: str(v) for k, v in FILES.items()} and m["arms"] == ARMS
    assert m["scene"] == prev["scene"] == r.loop.nl.SCENE and m["offsets"] == r.GROUPS
    assert m["evaluation"] == [[s, g] for s in m["seeds"] for g in r.GROUPS]
    assert m["order"] == [[k, *v] for k in ARMS for v in m["evaluation"]] and len(m["order"]) == 60
    return m, w


def frozen(j, w):
    nets = {}
    for key, path in FILES.items():
        x = mb.restore(j, u.load(path), w, MODES[key])
        for net in x.models.values():
            net.eval().requires_grad_(False)
        nets[key] = x
    return nets


def verify(nets):
    from pose_while_inserting.task_checkpoint import verify_equal

    for k, x in nets.items():
        a = u.load(FILES[k])
        for name, model in x.models.items():
            assert not model.training and not any(p.requires_grad for p in model.parameters())
            verify_equal(model.state_dict(), a[name])
        for opt, name in zip(x.opts, ("joint_optimizer", "value_optimizer")):
            verify_equal(opt.state_dict(), a[name])


def masks(a):
    i = np.arange(len(a["action"]))

    def first(h):
        return int(h.argmax() + 1) if h.any() else len(i)

    c = first(a["net_N"] > 0)
    h = first(a["inserted"])
    k = int(a["net_N"].argmax())
    out = dict(all=i >= 0, pre=i < min(c, h), contact=(i >= c) & (i < h), inserted=i >= h)
    if a["net_N"][k] > 0:
        out.update(peak=abs(i - k) <= WINDOW, lead=(i >= k - WINDOW) & (i < k))
    return out


def summary(a, series, meta):
    for stage, mask in masks(a).items():
        v = dict(**meta, stage=stage, n=int(mask.sum()))
        for k, x in series.items():
            y = x[mask]
            good = np.isfinite(y)
            if good.any():
                v[k] = float(y[good].mean())
            if k == "static":
                v["static_n"] = int(good.sum())
        yield v


def geometry(a, p):
    gt = a["label_pose"][: len(p)].astype(float)
    dr = r.base.rot(p) - r.base.rot(gt)
    dx = (p[:, :3] - gt[:, :3]) * 1e6
    out = r.base.metrics(p, gt)
    out["dynamic"] = r.old.cad_error(dr - dr[:1], dx - dx[:1])
    out["jitter"] = np.r_[np.nan, r.base.metrics(p[1:], p[:-1])["add"]]
    out["error_jitter"] = np.r_[np.nan, r.old.cad_error(np.diff(dr, axis=0), np.diff(dx, axis=0))]
    still = np.r_[False, r.base.metrics(gt[1:], gt[:-1])["add"] <= 1]
    out["static"] = np.where(still, out["jitter"], np.nan)
    delta = (a["label_T_F_TCP"][: len(p), :3, :3] @ dx[..., None])[..., 0]
    out.update(fixture_xy=NORM(delta[:, :2]), fixture_z=abs(delta[:, 2]))
    return out


def physical_data(a):
    """Observations at t precede action t+1. Forces and rewards are action outcomes."""
    from pose_while_inserting.plug_action import ACTION_M, ACTION_RAD

    h = a["label_pose"].astype(float)
    motion = r.base.labels(h[0], h)["G"]
    f = a["label_T_F_TCP"].astype(float)
    xyz = f[:, :3, 3] + (f[:, :3, :3] @ h[:, :3, None])[..., 0]
    n = len(h) - 1
    np.testing.assert_allclose(sum(a[k] for k in REWARDS), a["reward"], rtol=0, atol=1e-9)
    np.testing.assert_array_equal(a["total_reward"], a["reward"])
    scale = np.repeat([ACTION_M * 1e6, np.rad2deg(ACTION_RAD)], 3)
    x = dict(
        motion=motion,
        slip=NORM(motion[:, :3]) / 1000,
        rotation=NORM(motion[:, 3:]),
        fixture_xy=NORM(xyz[:, :2]) * 1000,
        fixture_z=xyz[:, 2] * 1000,
        plug=a["policy_action"] * scale,
        tcp=a["executed_tcp_action"] * scale,
        frame=np.arange(1, n + 1),
        **{k: a[k] for k in (*REWARDS, "net_N", "lip_N", "reward", "inserted", "substeps")},
    )
    return x


def contact_row(v, meta):
    net = v["net_N"]
    hits = np.flatnonzero(net > 0)
    ins = np.flatnonzero(v["inserted"])
    k = int(net.argmax())
    row = dict(
        **meta,
        contact=int(hits[0] + 1) if hits.size else None,
        peak_step=k + 1 if hits.size else None,
        net_N=net.max(),
        lip_N=v["lip_N"].max(),
        lip_peak_step=int(v["lip_N"].argmax() + 1) if v["lip_N"].any() else None,
        active_actions=len(hits),
        span_actions=int(hits[-1] - hits[0] + 1) if hits.size else 0,
        first_inserted=int(ins[0] + 1) if ins.size else None,
        grip_slip_mm=v["slip"].max(),
        slip_deg=v["rotation"].max(),
        reward=v["reward"].sum(),
        **{k: v[k].sum() for k in REWARDS},
    )
    if hits.size:
        sl = slice(max(0, k - WINDOW), k)
        row.update(
            peak_pre_slip=v["slip"][k],
            peak_post_slip=v["slip"][k + 1],
            peak_pre_rotation=v["rotation"][k],
            peak_post_rotation=v["rotation"][k + 1],
            peak_z=v["plug"][k, 2],
            peak_tcp_z=v["tcp"][k, 2],
        )
        if k:
            row.update(
                lead_z=v["plug"][sl, 2].mean(),
                lead_tcp_z=v["tcp"][sl, 2].mean(),
                lead_tcp_xy=NORM(v["tcp"][sl, :2]).mean(),
                lead_slip=v["slip"][sl].mean(),
            )
    return row


def command(actor, inputs, lever):
    from pose_while_inserting.plug_action import plug_to_tcp

    mu = torch.cat([actor.head(v[None]) for v in inputs])
    plug = mu.tanh().cpu().numpy()
    tcp, alpha = zip(*(plug_to_tcp(q, v) for q, v in zip(plug, lever)))
    return dict(
        inputs=inputs.cpu().numpy(),
        mu=mu.cpu().numpy(),
        plug=plug,
        tcp=np.stack(tcp),
        alpha=np.array(alpha),
        lever=lever,
        std=actor.dist(mu).scale.cpu().numpy(),
    )


def controls(x, b):
    from pose_while_inserting.plug_action import ACTION_M, ACTION_RAD

    def dist(z):
        return torch.distributions.Normal(
            torch.from_numpy(z["mu"]).double(), torch.from_numpy(z["std"]).double()
        )

    kl = torch.distributions.kl_divergence(dist(b), dist(x)).sum(1).numpy()
    out = dict(
        kl=kl, inputs=NORM(x["inputs"] - b["inputs"]), mu=NORM(x["mu"] - b["mu"]), scaled=x["alpha"] < 1
    )
    for key in ("plug", "tcp"):
        v = x[key].astype(float)
        d = v - b[key]
        scale = ACTION_M * 1e6
        deg = np.rad2deg(ACTION_RAD)
        for k, z in dict(
            translation=NORM(d[:, :3]) * scale,
            rotation=NORM(d[:, 3:]) * deg,
            lateral=NORM(d[:, :2]) * scale,
            axial=d[:, 2] * scale,
            abs_axial=abs(d[:, 2]) * scale,
            z=v[:, 2] * scale,
            xy=NORM(v[:, :2]) * scale,
            sat=(abs(v) >= SAT).any(1),
            jitter=np.r_[np.nan, NORM(np.diff(v[:, :3], axis=0)) * scale],
            rot_jitter=np.r_[np.nan, NORM(np.diff(v[:, 3:], axis=0)) * deg],
        ).items():
            out[key + "_" + k] = z
    return out


@torch.no_grad()
def replay():
    from pose_while_inserting import joint_ppo as j
    from frozen_adaptation_results import rotation, control_checks
    from pose_while_inserting.ppo_env import Task
    from scipy.spatial.transform import Rotation

    _, w = locked()
    nets = frozen(j, w)
    validator = j.CandidateRenderer("cuda")
    hist = OUT / "history"
    hist.mkdir(exist_ok=True)
    poses, actions, physics, checks = [], [], [], []
    for source, mode in MODES.items():
        path = mb.OUT / "evaluation" / mode
        for row in mb.read(path / "run.json")["records"]:
            g = row["group"]
            assert row["seed"] == OLD and row["steps"] == 255
            a = mb.arrays(path / f"{row['attempt']}_{g}_{OLD}", OLD)
            e = mb.fixed_episode(a, g)
            control_checks(a, "predicted", False)
            meta = dict(source=source, group=g)
            folder = hist / (source + "_" + g)
            folder.mkdir(exist_ok=True)
            v = physical_data(a)
            np.savez(folder / "physical.npz", **v)
            physics.append(
                dict(
                    contact_row(v, meta),
                    axial_mm=row["axial_mm"],
                    lateral_mm=row["lateral_mm"],
                    angle_deg=row["angle_deg"],
                    final_mm=np.hypot(row["axial_mm"], row["lateral_mm"]),
                )
            )
            base = Rotation.from_rotvec(a["reference_error"][:-1, 3:] * Task.carry_rad) * rotation(
                a["tcp_in_fixture"][:-1]
            )
            for p, x in nets.items():
                # Raw recorded reference RGB was rendered at each frame's own calibration.
                # infer_segment starts empty dual caches and recomputes first pose and dynamic anchor.
                n = len(a["action"])
                u.distribution(x, e, 0, x.head.prior.float().expand(5, -1))
                pred = u.infer_segment(x, e, 0, n)
                hand = pred.cpu().numpy().astype(float)
                if p == source:
                    np.testing.assert_array_equal(hand, a["online_pose"][:n])
                inputs, _ = u.distribution(x, e, 0, pred)
                lever = base.apply(hand[:, :3])
                ok = np.array(
                    [
                        validator.render_contact(
                            q, a["joint_position_m"][i], a["reference_m"][i], a["valid"][i]
                        )["candidate_valid"]
                        for i, q in enumerate(hand)
                    ]
                )
                geo = geometry(a, hand)
                np.savez(folder / f"P{p}.npz", pose=hand, valid=ok, **geo)
                poses.extend(
                    summary(a, geo, dict(**meta, P=p, first=geo["add"][0], invalid=int((~ok).sum())))
                )
                assert ok.all() and np.isfinite(hand).all()
                for actor, y in nets.items():
                    cmd = command(y.actor, inputs, lever)
                    if p == actor == "0":
                        baseline = cmd
                    if p == actor == source:
                        for k, z in (
                            ("inputs", "actor_input"),
                            ("mu", "old_mean"),
                            ("plug", "policy_action"),
                        ):
                            np.testing.assert_array_equal(cmd[k], a[z])
                        np.testing.assert_allclose(cmd["std"], np.exp(a["old_log_std"]), atol=1e-7)
                        np.testing.assert_allclose(lever, a["command_lever_F"], atol=1e-7)
                        err = abs(cmd["tcp"] - a["executed_tcp_action"]).max()
                        np.testing.assert_allclose(cmd["tcp"], a["executed_tcp_action"], atol=2e-6)
                        checks.append(dict(**meta, n=n, pose=0, inputs=0, mu=0, plug=0, tcp_max=err))
                    np.savez(folder / f"P{p}A{actor}.npz", **cmd)
                    actions.extend(summary(a, controls(cmd, baseline), dict(**meta, P=p, A=actor)))
            print("REPLAY", source, g, checks[-1], flush=True)
    verify(nets)
    assert len(checks) == 9 and sum(v["n"] for v in checks) == 2295
    for name, rows in (("replay", poses), ("commands", actions), ("historical", physics), ("checks", checks)):
        table(name, rows)
    print("REPLAY_OK", flush=True)


def physical(arm):
    m, w = locked()
    assert arm in ARMS and (OUT / "offline_ok.json").exists()
    path = OUT / arm
    path.mkdir()
    p, a = ARMS[arm]

    def worker(env):
        from pose_while_inserting import joint_ppo as j
        from pose_while_inserting.task_checkpoint import verify_equal

        env.fast_reset = True
        env.oracle_control = None
        assert env.cfg.horizon - 1 == 255 and env.near_hole and env.reference_policy and env.success_terminal
        assert env.reset_distribution == "original" and env.execution_mode == "bounded-reference"
        assert env.action_profile == "plug-centric" and env.inserted_at_horizon and not env.log_force_only
        run = mb.Run(env, j, m, w, MODES[p], path, False)
        actor = u.load(FILES[a])
        assert actor["actor_observation_profile"] == run.state["actor_observation_profile"]
        assert not actor["privileged_actor"] and actor["control_pose_source"] == "predicted"
        run.state["actor"] = actor["actor"]
        run.x.actor.load_state_dict(actor["actor"])
        run.mode = arm
        assert all(
            not v.training and not any(t.requires_grad for t in v.parameters()) for v in run.x.models.values()
        )
        with torch.no_grad():
            run.execute()
        assert run.batch == 0 and len(run.rows) == 12
        for opt, name in zip(run.x.opts, ("joint_optimizer", "value_optimizer")):
            verify_equal(opt.state_dict(), run.state[name])
        print("FROZEN_OK", arm, p, a, flush=True)

    r.run_physical_scene(worker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "replay", "physical"))
    parser.add_argument("arm", nargs="?", choices=list(ARMS))
    args = parser.parse_args()
    if args.stage == "plan":
        plan()
    elif args.stage == "replay":
        r.old.kit(replay)
    else:
        physical(args.arm)
