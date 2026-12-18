"""Frozen system integration only. The only physics entry is the locked batch worker."""

import copy
import csv
import json
from time import perf_counter

import numpy as np
import torch

import grasp_dynamic_attribution as dyn
import grasp_initial_continuous as cont

old, loop, base = dyn.old, dyn.loop, cont.base
OUT = loop.ROOT.parent / "joint-pose-insertion-reintegration-v1"
MODES = dict(A="h5_initial_hold", B="memory_hold", C="memory_single", D="memory_history")
GROUPS = loop.gx.OFFSETS
PAIRS = ("BA", "CB", "DC", "DA")


def save(name, rows):
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def weights():
    with np.load(cont.OUT / "locked.npz") as a:
        result = {"initial": a["current_B_fixed"], "prior": cont.P}
    for k in "CD":
        blocks = []
        for i in range(5):
            with np.load(old.OUT / "weights" / f"{i}_{k}.npz") as z:
                (w,) = z["coef_blocks"]
                blocks.append(w)
        result[k] = np.stack(blocks).mean(0)
        result["fold_" + k] = np.stack(blocks)
    return result


def plan():
    m = loop.locked()
    assert loop.SOURCE == OUT.parent / "oracle-near-hole-inserted-from-zero-v1/round_30.pt"
    assert m["source_sha256"] == dyn.SPEC["sha256"]
    np.testing.assert_array_equal(m["prior"], cont.P)
    np.testing.assert_array_equal(dyn.SPEC["prior"], cont.P)
    assert len(dyn.LIDS) == 87 and sum(dyn.ROWS[i]["steps"] for i in dyn.LIDS) == 22185
    seeds, lists, excluded = loop.unused(1976000, 1)
    ids = []
    for f, fold in enumerate(dyn.FOLDS):
        ids.append(
            next(
                i
                for i in dyn.LIDS
                if dyn.ROWS[i]["group"] == list(GROUPS)[f % 3] and dyn.ROWS[i]["seed"] in fold["test"]
            )
        )
    initial = [
        next(m for m, _, _ in cont.xr.physical() if m["arm"] == "five" and m["group"] == g)
        for g in cont.xr.LEVELS
    ]
    config = dict(
        source=str(loop.SOURCE),
        prior=m["prior"],
        source_sha256=m["source_sha256"],
        H5=m["H5"],
        B=str(cont.OUT / "locked.npz") + ":current_B_fixed",
        dynamic=str(old.OUT / "weights"),
        aggregation="unscaled effective coef_blocks mean of 5 folds",
        diagnostic_ids=ids,
        first=initial,
        check="one first frame per offset, one L per fold, t0/7/29/30/contact/insertion/254, cached full summaries",
        gradients="OOF D, first/short/full/contact/insertion, synthetic Normal samples, unit advantage, no optimizer",
        noise=20261216,
        modes=MODES,
        offsets=GROUPS,
        order=[[g, k, s] for g in GROUPS for k in MODES for s in seeds],
        seeds=seeds,
        lists=lists,
        excluded=excluded,
        scene=loop.nl.SCENE,
        control="predicted",
        horizon=255,
        contrasts=PAIRS,
        scope="one new seed by revised minimum integration request, no retries, no population inference",
        metrics="all attempts and legal handoffs, natural inserted, protections, pre-action CAD/grip/angles/tip/jitter, first net_N>0 separates before/after, trajectory then common offset within seed",
    )
    assert len(config["order"]) == 12
    w = weights()
    OUT.mkdir()
    np.savez(OUT / "locked.npz", **w)
    (OUT / "manifest.json").write_text(json.dumps(config, indent=2))
    print(config["order"], ids, initial)


def locked():
    m = json.loads((OUT / "manifest.json").read_text())
    assert m["scene"] == loop.nl.SCENE and m["modes"] == MODES and m["offsets"] == GROUPS
    assert m["source"] == str(loop.SOURCE) and m["source_sha256"] == loop.load_manifest()["source_sha256"]
    assert m["H5"] == loop.digest(loop.H5)
    assert len(m["seeds"]) == 1 and m["order"] == [
        [g, k, s] for g in GROUPS for k in MODES for s in m["seeds"]
    ]
    with np.load(OUT / "locked.npz") as z:
        w = dict(z)
    for k, b in weights().items():
        np.testing.assert_array_equal(w[k], b)
    return m, w


def make_head(w, k, fold=None):
    from pose_while_inserting.memory_pose import MemoryPose

    motion = None if k == "B" else torch.from_numpy(w[k] if fold is None else w["fold_" + k][fold])
    return MemoryPose(torch.from_numpy(w["prior"]), torch.from_numpy(w["initial"]), motion).cuda().eval()


def load(i):
    src, name = old.replay.paths(dyn.ROWS[i])
    with np.load(src) as f:
        a = dict(f)
    n = len(a["action"])
    assert n == 255 and np.flatnonzero(a["reset"]).tolist() == [0] and not a["previous_action"][0].any()
    real = old.replay.observations(a, n)
    with np.load(old.OUT / "context" / name) as c:
        np.testing.assert_array_equal(c["low"], real["low"])
        np.testing.assert_array_equal(c["real"], real["images"])
        real["low"] = real["low"].cuda()
        ref = dict(real, images=torch.from_numpy(c["prior"]))
    times = dict(
        first=0,
        short=7,
        full=29,
        contact=int(np.flatnonzero(a["net_N"] > 0)[0]) + 1,
        inserted=int(np.flatnonzero(a["inserted"])[0]) + 1,
    )
    return src, name, a, real, ref, times


def render(renderer, d, t):
    args = (cont.P, d["joint_position_m"][t], d["reference_m"][t], d["valid"][t])
    result = renderer.render_contact(*args)
    if not result["candidate_valid"]:
        return None, "illegal_reference: " + result["reason"]
    return torch.from_numpy(renderer.render(*args)["rgb"]), None


def historic_batches(enc, d, times):
    # Exact historical CUDA batching. Only compute the requested temporal windows.
    from pose_while_inserting.memory_pose import spatial

    tok = torch.cat(
        [enc.frame_tokens(x.cuda(), u) for x, u in zip(d["images"].split(64), d["low"].split(64))]
    )
    out = {}
    for k in "CD":
        for t in times:
            start = t // 32 * 32 if k == "C" else t if t < 29 else 29 + (t - 29) // 16 * 16
            count = 32 if k == "C" else (1 if t < 29 else 16)
            lag = torch.arange(0 if k == "C" else min(t, 29), -1, -1, device="cuda")
            ix = torch.arange(start, min(start + count, len(tok)), device="cuda")[:, None] - lag
            b = spatial(enc.history_memory(tok[ix], lag)[0])
            out[k, t] = b[t - start]
    return out


def check():
    from pose_while_inserting.memory_pose import difference

    m, w = locked()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = []
    with loop.gx.once.frozen_source() as (j, models, _, _):
        enc = models["encoder"]
        renderer = j.CandidateRenderer("cpu")
        assert enc.cfg.history == 30 and models["actor"].observation_profile == "task-relative-18"
        head = make_head(w, "B")
        for case in m["first"]:
            g, s = case["group"], case["seed"]
            with np.load(base.nl.OUT / g / s / "frame.npz") as f:
                d = cont.xr.LOCAL.prev.inputs(f)
                gt = f["label_pose"][0]
            rgb, issue = render(renderer, d, 0)
            assert not issue
            first, u = head.initialize(enc, d["images"], rgb[None], d["low"])
            assert not head.initialize(enc, rgb[None], rgb[None], d["low"])[1].any()
            with np.load(cont.OUT / "frames" / f"five_{g}_{s}.npz") as z:
                target = z["pred"][0, 0, 1]
            b = base.labels(cont.P, target[None])["G"]
            np.testing.assert_allclose(u.cpu(), b, atol=1e-8, rtol=0)
            np.testing.assert_allclose(first.cpu()[0], target, atol=1e-10, rtol=0)
            rows.append(
                dict(
                    group=g,
                    seed=s,
                    diff=float(abs(u.cpu().numpy() - b).max()),
                    **{k: x[0] for k, x in base.metrics(first.cpu().numpy(), gt).items()},
                )
            )
        save("initial_check", rows)
        print("B five", max(r["diff"] for r in rows))
        checks = []
        for f, i in enumerate(m["diagnostic_ids"]):
            src, name, a, d, ref, stages = load(i)
            times = sorted(set([*stages.values(), 30, 254]))
            for t in times:
                rgb, issue = render(renderer, d, t)
                assert not issue and torch.equal(rgb, ref["images"][t])
            first, u = head.initialize(enc, d["images"][:1], ref["images"][:1], d["low"][:1])
            with np.load(cont.OUT / "frames" / name) as z:
                np.testing.assert_allclose(first.cpu()[0], z["pred"][0, 0, 1], atol=1e-10, rtol=0)
            o, r = [historic_batches(enc, x, times) for x in (d, ref)]
            v, _, c, h = dyn.archived(i)
            with np.load(cont.OUT / "motion" / name) as z:
                jx = 2 * int(z["index"][1]) + 1
                saved = {
                    key: z[key][jx]
                    for key in ("poses", "inputs", "plug_action", "tcp_action", "add", "tip", "tcp")
                }
            for k, prior in zip("CD", [c, h]):
                assert dyn.ROWS[i]["seed"] in dyn.FOLDS[f]["test"]
                model = make_head(w, k, f)
                x = torch.stack([o[k, t] - r[k, t] for t in times])
                feat = x - x[:1]
                np.testing.assert_array_equal(feat.cpu(), dyn.feature(i, "current_" + k)[times])
                pred, y = model(first, x, x[:1])
                np.testing.assert_allclose(y.cpu(), prior[times], atol=1e-8, rtol=0)
                folds = torch.from_numpy(w["fold_" + k]).cuda()
                avg = (feat.double() @ folds).mean(0)
                avg_diff = (avg - make_head(w, k).dynamic(feat.double())).abs().max().item()
                assert avg_diff < 1e-8 and not y[0].any()
                assert not difference(enc, d, d, 0, 30, ({}, {})).any()
                caches = ({}, {})
                native = []
                for t in times:
                    # A gap rebuilds only this observation's active window. No future tokens.
                    native.append(difference(enc, d, ref, t, 1 if k == "C" else 30, caches))
                    assert (
                        set(caches[0])
                        == set(caches[1])
                        == set(range(t if k == "C" else max(t - 29, 0), t + 1))
                    )
                native = torch.cat(native)
                torch.testing.assert_close(native, x, atol=1e-4, rtol=1e-4)
                live, y2 = model(first, native, native[:1])
                p = pred.cpu().numpy()
                np.testing.assert_allclose(
                    p, base.reconstruct(first.cpu().numpy()[0], prior[times], "G"), atol=1e-10, rtol=0
                )
                if k == "D":
                    np.testing.assert_allclose(p, saved["poses"][times], atol=1e-10, rtol=0)
                    metrics = base.metrics(p, v["gt"][times])
                    for key in ("add", "tip"):
                        np.testing.assert_allclose(metrics[key], saved[key][times], atol=1e-5, rtol=0)
                    check_policy(models["actor"], a, times, p, saved)
                for jx2, t in enumerate(times):
                    checks.append(
                        dict(
                            episode=name,
                            fold=f,
                            method=k,
                            t=t,
                            average_diff=avg_diff,
                            feat_max=(native[jx2] - x[jx2]).abs().max().item(),
                            oof_max=abs(y[jx2].cpu().numpy() - prior[t]).max(),
                            native_um=(y2 - y)[jx2, :3].abs().max().item(),
                            native_deg=(y2 - y)[jx2, 3:].abs().max().item(),
                            native_origin_um=(live - pred)[jx2, :3].abs().max().item() * 1e6,
                        )
                    )
            print("OOF", name, times)
        save("replay", checks)
    verify_archive()
    print("REPLAY_OK")


def check_policy(actor, a, times, p, saved):
    from frozen_pose_source import poses, policy, rot
    from pose_while_inserting.plug_action import plug_to_tcp
    from pose_while_inserting.ppo_env import Task
    from scipy.spatial.transform import Rotation

    low, ref = poses(a)
    inputs, means = policy(actor, low[times], ref[times], p)
    plug = np.tanh(means)
    base_q = Rotation.from_rotvec(ref[times, 3:].numpy() * Task.carry_rad) * rot(
        a["tcp_in_fixture"][times].astype(float)
    )
    arms = (base_q.as_matrix() @ p.astype(np.float32)[:, :3, None])[..., 0]
    tcp = np.stack([plug_to_tcp(x, y)[0] for x, y in zip(plug, arms)])
    for key, result, eps in [
        ("inputs", inputs, 1e-4),
        ("plug_action", plug, 2e-7),
        ("tcp_action", tcp, 2e-6),
    ]:
        np.testing.assert_allclose(result, saved[key][times], atol=eps, rtol=0)


def verify_archive():
    result = {}
    for table, arm, method, values in [
        ("physical", "five", "B", dict(add=59.29, tip=99.25, angle=0.14148)),
        ("motion", "L", "B_D", dict(add=71.73, tip=127.51, tcp=0.972)),
    ]:
        rows = [
            r
            for r in cont.read(table)
            if (r["arm"], r["regime"], r["encoder"], r["method"]) == (arm, "fixed", "current", method)
        ]
        assert len(rows) == (144 if arm == "five" else 87)
        units = sorted(set(r["seed"] for r in rows))
        assert len(units) == 30
        if arm == "L":
            assert sum(int(r["n"]) for r in rows) == 22185
        result[table] = {}
        for k, goal in values.items():
            x = np.mean([np.mean([float(r[k]) for r in rows if r["seed"] == s]) for s in units])
            assert round(x, len(str(goal).split(".")[1])) == goal, (k, x)
            result[table][k] = x
    (OUT / "archive.json").write_text(json.dumps(result, indent=2))
    print(result)


def gradients():
    from pose_while_inserting.candidate_00015 import cad_triangles
    from pose_while_inserting.ppo_env import Task
    from pose_while_inserting.reward_00015 import AssemblyReward
    from pose_while_inserting.memory_pose import replay_segment
    from pose_while_inserting.task_checkpoint import verify_equal

    m, w = locked()
    rows = []
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rng = torch.Generator(device="cuda").manual_seed(m["noise"])
    with loop.gx.once.frozen_source() as (j, models, _, _):
        enc, actor, critic = [
            copy.deepcopy(models[k]).requires_grad_(True) for k in ("encoder", "actor", "critic")
        ]
        field = AssemblyReward(cad_triangles("plug"), cad_triangles("socket"), "cuda", Task())
        sdf = j.FixtureSDF(field.fixture_nodes).cuda()
        cfg = actor.cfg
        for fold, i in enumerate(m["diagnostic_ids"]):
            _, name, a, real, ref, times = load(i)
            head = make_head(w, "D", fold)
            initial = copy.deepcopy(head.state_dict())
            modules = dict(
                encoder=enc, initial=head.initial, dynamic=head.dynamic, actor=actor, critic=critic
            )
            for stage, t in times.items():
                start = max(0, t - j.BPTT + 1)
                with torch.enable_grad():
                    pose = list(replay_segment(enc, head, real, ref, start, t + 1))[-1]
                    low = real["low"][t : t + 1]
                    reference = j.as_tensor(a["reference_error"][t : t + 1], "cuda")
                    with torch.no_grad():
                        mean = actor(None, low, pose, reference)
                        pre = mean + actor.dist(mean).scale * torch.randn(
                            mean.shape, device="cuda", generator=rng
                        )
                        assert not torch.equal(pre, mean)
                        transition = dict(
                            logp=actor.logprob(mean, pre),
                            adv=torch.ones(1, device="cuda"),
                            reference_error=reference,
                        )
                    for mode in ("joint", "stop", "frozen"):
                        frozen = mode == "frozen"
                        if frozen:
                            enc.requires_grad_(False)
                            head.requires_grad_(False)
                        estimate = pose.detach() if frozen else pose
                        control = estimate if mode == "joint" else estimate.detach()
                        pi, ratio = j.ppo_loss(actor, None, low, control, pre, transition, cfg.clip)
                        logdiff = ratio.log().abs().max().item()
                        assert logdiff < 0.001
                        aux = j.terms(sdf, a, t, estimate, enc.cfg)
                        val = j.value_at(critic, dict(a, low=real["low"]), t)
                        losses = dict(
                            policy=pi,
                            translation=aux[0],
                            rotation=aux[1],
                            pose=cfg.pose_weight * (aux[0] + cfg.rot_weight * aux[1]),
                            sdf=cfg.sdf_weight * aux[2],
                            value=(val - a["reward"][t]).square().mean(),
                        )
                        params = [p for mod in modules.values() for p in mod.parameters() if p.requires_grad]
                        vectors = {key: {} for key in modules}
                        for key, loss in losses.items():
                            assert loss.isfinite()
                            grads = {}
                            if loss.requires_grad:
                                grads = dict(
                                    zip(
                                        params,
                                        torch.autograd.grad(
                                            loss, params, retain_graph=True, allow_unused=True
                                        ),
                                    )
                                )
                            for group, mod in modules.items():
                                grad = torch.cat(
                                    [
                                        (
                                            grads[p] if grads.get(p) is not None else torch.zeros_like(p)
                                        ).flatten()
                                        for p in mod.parameters()
                                    ]
                                )
                                vectors[group][key] = grad
                        for group, vec in vectors.items():
                            norms = {k: x.double().norm().item() for k, x in vec.items()}
                            assert np.isfinite(list(norms.values())).all()
                            geometric = group in ("initial", "encoder", "dynamic") and (
                                group != "dynamic" or t > 0
                            )
                            active = geometric and not frozen
                            for k in ("pose", "sdf"):
                                assert (norms[k] > 0) == active, (name, t, group, k, norms)
                            assert (norms["value"] > 0) == (group == "critic")
                            assert (norms["policy"] > 0) == (
                                group == "actor" or (geometric and mode == "joint")
                            ), (t, group, mode, norms)

                            def cosine(k):
                                if norms[k] and norms["policy"]:
                                    return (
                                        torch.dot(vec[k].double(), vec["policy"].double()).item()
                                        / norms[k]
                                        / norms["policy"]
                                    )

                            rows.append(
                                dict(
                                    episode=name,
                                    fold=fold,
                                    t=t,
                                    start=start,
                                    stage=stage,
                                    mode=mode,
                                    module=group,
                                    **norms,
                                    cos_pose=cosine("pose"),
                                    cos_sdf=cosine("sdf"),
                                    log_diff=logdiff,
                                    pre=json.dumps(pre[0].tolist()),
                                    old_logp=transition["logp"].item(),
                                    adv=1,
                                )
                            )
                        if frozen:
                            enc.requires_grad_(True)
                            head.requires_grad_(True)
            verify_equal(initial, head.state_dict())
            print("grad", name, len(rows), flush=True)
        for k, net in zip(("encoder", "actor", "critic"), (enc, actor, critic)):
            verify_equal(models[k].state_dict(), net.state_dict())
        save("gradients", rows)
        print("GRAD_OK", torch.cuda.max_memory_allocated() / 1e6)


def tick():
    torch.cuda.synchronize()
    return perf_counter()


class Stream:
    """One object per reset. Only sensor keys passed by collect are visible here."""

    def __init__(self, arm, enc, head, renderer, validator):
        self.arm, self.mode = arm, MODES[arm]
        self.enc, self.head = enc, head
        self.renderer, self.validator = renderer, validator
        self.cache = ({}, {})
        self.trace = []

    def __call__(self, d, t):
        from pose_while_inserting.memory_pose import difference

        assert not torch.is_grad_enabled() and len(self.trace) == t
        if not d["available"][t].all():
            return None, "missing_image"
        begin = tick()
        rgb, status = render(self.renderer, d, t)
        if status:
            return None, status
        if not t:
            self.images = torch.empty_like(d["images"])
        self.images[t] = rgb
        ref = dict(images=self.images, low=d["low"], available=d["available"])
        rendered = tick()
        if not t:
            self.first, self.u = self.head.initialize(self.enc, d["images"][:1], rgb[None], d["low"][:1])
        initialized = tick()
        history = 1 if self.arm == "C" else 30
        z = difference(self.enc, d, ref, t, history, self.cache)
        if not t:
            self.anchor = z
        encoded = tick()
        pose, v = self.head(self.first, z, self.anchor)
        pose = pose.float()
        if not t:
            assert v is None or not v.any()
            assert torch.equal(pose, self.first.float())
        read = tick()
        check = self.validator.render_contact(
            pose[0].cpu().double().numpy(), d["joint_position_m"][t], d["reference_m"][t], d["valid"][t]
        )
        end = tick()
        self.trace.append(
            dict(
                t=t,
                render_ms=(rendered - begin) * 1000,
                initial_ms=(initialized - rendered) * 1000,
                encoder_ms=(encoded - initialized) * 1000,
                read_ms=(read - encoded) * 1000,
                valid_ms=(end - read) * 1000,
                total_ms=(end - begin) * 1000,
                initial=self.u[0].tolist(),
                dynamic=None if v is None else v[0].tolist(),
            )
        )
        return pose, "ok" if check["candidate_valid"] else "illegal_update: " + check["reason"]


def folder(g, k, s):
    return OUT / g / k / str(s)


def ready():
    m, w = locked()
    for name in ("check", "gradients"):
        assert "COMPLETE" in (OUT / (name + ".log")).read_text().splitlines()
    assert len(read("gradients")) == 375 and len(read("initial_check")) == 5
    assert len(read("replay")) == 70
    return m, w


def batch(env, m, w, *, destination=folder, archive_substeps=None):
    from pose_while_inserting.task_checkpoint import verify_equal

    env.fast_reset = True
    env.oracle_control = None
    assert env.cfg.horizon - 1 == 255 and env.near_hole and env.inserted_at_horizon and env.success_terminal
    assert env.reference_policy and env.action_profile == "plug-centric"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with loop.gx.once.frozen_source() as (j, models, validator, _):
        enc = models["encoder"]
        assert models["actor"].observation_profile == "task-relative-18" and enc.cfg.history == 30
        with np.load(j.DIRECTORY.parent / "ws-rgb/no_contact.npz") as z:
            bg = z["rgb"]
        extractor = j.RGBSupport()
        renderer = j.CandidateRenderer("cpu")
        h5, cpu = loop.make_readout(j, enc)
        heads = {k: make_head(w, k).requires_grad_(False) for k in "BCD"}
        all_models = {**models, **heads}
        frozen = {k: copy.deepcopy(v.state_dict()) for k, v in all_models.items()}
        for g, k, s in m["order"]:
            dest = destination(g, k, s)
            if dest.exists():
                continue
            env.grasp_x_offset_mm = GROUPS[g]
            stream = None if k == "A" else Stream(k, enc, heads[k], renderer, validator)
            j.CACHE = dest
            torch.cuda.reset_peak_memory_stats()
            dest.mkdir(parents=True)
            print("ATTEMPT", g, k, s, flush=True)
            ep = j.collect(
                env,
                tuple(models.values()),
                validator,
                None,
                extractor,
                bg,
                s,
                255,
                True,
                pose_ablation="privileged_actor",
                control_pose_source="predicted",
                pose_update_mode=MODES[k],
                fixed_prior=m["prior"] if k == "A" else None,
                h5_readout=h5 if k == "A" else None,
                memory_readout=stream,
            )
            ep.save("eval")
            if archive_substeps is not None:
                archive_substeps(ep, dest)
            row = j.episode_stats(ep, 30)
            row.update(
                group=g,
                arm=k,
                legal=hasattr(ep, "reset_boundary"),
                success=ep.reason == "success",
                reset_error=getattr(ep, "reset_error", None),
                grasp=env.grasp_record,
                mode=MODES[k],
                peak_MB=torch.cuda.max_memory_allocated() / 1e6,
                reserved_MB=torch.cuda.max_memory_reserved() / 1e6,
                localization_ms=getattr(ep, "localization_ms", None),
                h5_um=getattr(ep, "h5_um", None),
            )
            (dest / "record.json").write_text(json.dumps(row, default=lambda x: x.tolist(), indent=2))
            if stream:
                (dest / "timing.json").write_text(json.dumps(stream.trace))
            assert not any(ep.decoder_calls)
            if ep.transitions:
                assert row["success"] == bool(
                    len(ep.transitions) == 255
                    and ep.final_info.get("natural_last")
                    and ep.final_info.get("inserted")
                )
                assert not ep.reset_boundary["initial_inserted"]
            for key, v in all_models.items():
                verify_equal(frozen[key], v.state_dict())
            verify_equal(cpu.state_dict(), enc.state_dict())
            print("RESULT", g, k, s, row["steps"], row["reason"], round(row["wall_s"], 2), flush=True)
    print("BATCH_COMPLETE", flush=True)


def physical():
    m, w = ready()
    assert any(not folder(*r).exists() for r in m["order"])
    run_physical_scene(lambda env: batch(env, m, w))


def run_physical_scene(worker):
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        device="cuda:0",
        enable_cameras=True,
        fast_shutdown=False,
        kit_args="--/persistent/isaac/asset_root/cloud=" + str(loop.ROOT.parent.parent / "official"),
    ).app
    try:
        from pose_while_inserting.fr3 import run_scene

        run_scene(app, 0, "cuda:0", **loop.nl.SCENE, initial_frames=worker)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        import gc
        from isaaclab.sim import SimulationContext

        sim = SimulationContext.instance()
        view = sim.physics_sim_view if sim is not None else None
        SimulationContext.clear_instance()
        if sim is not None:
            sim.stop()
            sim.clear_all_callbacks()
        del sim
        app.context.close_stage()
        app.update()
        gc.collect()
        if view is not None:
            view._backend = None
        app.close()


def smoke():
    m, w = ready()
    with loop.gx.once.frozen_source() as (j, models, validator, _):
        renderer = j.CandidateRenderer("cpu")
        _, _, _, d, _, _ = load(m["diagnostic_ids"][0])
        init = []
        for k in "BCD":
            stream = Stream(k, models["encoder"], make_head(w, k).requires_grad_(False), renderer, validator)
            for t in range(2):
                p, status = stream(d, t)
                assert status == "ok"
                if t == 0:
                    init.append(p)
            print(k, stream.trace[-1])
        assert torch.equal(init[0], init[1]) and torch.equal(init[0], init[2])


def norm(x):
    return np.linalg.norm(x, axis=-1)


def monitor(r, a, actor):
    """Pose metrics use accepted pre-action observations. Force and terminal data are separate."""
    from pose_while_inserting.plug_action import ACTION_M, ACTION_RAD

    n = r["steps"]
    assert r["reason"] == str(a["reason"]) and str(a["control_pose_source"]) == "predicted"
    if not r["legal"]:
        assert not n and not r["success"]
        r["failure"] = loop.outcome(r)
        return None
    assert not json.loads(str(a["reset_boundary"]))["initial_inserted"]
    assert n == len(a["action"]) <= 255 and len(a["pose_status"]) == n + 1
    assert not a["decoder_calls"].any() and "initial_ids" not in a
    assert str(a["pose_update_mode"]) == MODES[r["arm"]]
    bad = [str(t) for t in a["pose_status"] if t not in ("ok", "terminal")]
    r.update(
        invalid=len(bad),
        render_invalid=sum("illegal" in x or "invalid" in x for x in bad),
        failure="localization" if bad else "" if r["success"] else r["reason"],
    )
    if not n:
        assert bad
        return None
    assert r["success"] == bool(
        n == 255 and a["natural_last"][-1] and a["inserted"][-1] and a["success_event"][-1]
    )
    r["actor_check"] = loop.gx.once.check_control(actor, a)
    assert (a["frame_control_pose_source"][:n] == "predicted").all()
    pred = a["online_pose"][:n]
    if r["arm"] != "A":
        np.testing.assert_array_equal(a["pose_candidate"][:n], pred)
    if r["arm"] in "AB":
        assert (pred == pred[0]).all()
    all_gt = a["label_pose"].astype(float)
    gt = all_gt[:n]
    metrics = base.metrics(pred, gt)
    dr = base.rot(pred) - base.rot(gt)
    dx = (pred[:, :3] - gt[:, :3]) * 1e6
    metrics["dynamic_add"] = old.cad_error(dr - dr[:1], dx - dx[:1])
    assert metrics["dynamic_add"][0] == 0
    diff = base.labels(all_gt[0], all_gt)["G"]
    hit = np.flatnonzero(a["inserted"])
    contact = np.flatnonzero(a["net_N"] > 0)
    first = contact[0] + 1 if contact.size else n
    steps = np.arange(n)
    metrics["post_contact"] = (steps >= first).astype(float)
    for key, mask in [("pre", steps < first), ("post", steps >= first)]:
        r[key + "_count"] = int(mask.sum())
        if mask.any():
            for v in ("add", "dynamic_add", "tip", "angle"):
                r[key + "_" + v] = float(metrics[v][mask].mean())
    r.update(
        first_add=metrics["add"][0],
        first_inserted=int(hit[0]) + 1 if hit.size else None,
        contact=int(first) if contact.size else None,
        depth_mm=a["edge_min_depth_m"][-1] * 1000,
        final_height_mm=a["height_dist_m"][-1] * 1000,
        final_mm=np.hypot(r["axial_mm"], r["lateral_mm"]),
        grip_slip_mm=norm(diff[:, :3]).max() / 1000,
        slip_deg=norm(diff[:, 3:]).max(),
        hand_collision=int(r["reason"] == "hand_socket"),
        overload=int(r["reason"] == "overload"),
        slip=int(r["reason"] == "grasp_slip"),
        sense_ms=a["sense_ms"][:n].mean(),
        forward_ms=a["forward_ms"][:n].mean(),
        forward_p95=np.percentile(a["forward_ms"][:n], 95),
    )
    if n > 1:
        cmd = np.diff(a["executed_tcp_action"], axis=0)
        for key, diff in [("pred", base.metrics(pred[1:], pred[:-1])), ("gt", base.metrics(gt[1:], gt[:-1]))]:
            for label in ("add", "angle"):
                r[key + "_jitter_" + label] = diff[label].mean()
        r.update(
            tcp_um=norm(cmd[:, :3]).mean() * ACTION_M * 1e6,
            tcp_deg=norm(cmd[:, 3:]).mean() * np.rad2deg(ACTION_RAD),
            error_jitter=old.cad_error(np.diff(dr, axis=0), np.diff(dx, axis=0)).mean(),
        )
    r.update({k: float(x.mean()) for k, x in metrics.items() if k != "post_contact"})
    return dict(**metrics, pred=base.labels(cont.P, pred)["G"], gt=base.labels(cont.P, gt)["G"], t=steps)


def paired(rows, archive):
    from tracking_necessity import first_change

    pairs = []
    for g in GROUPS:
        for x, y in PAIRS:
            b, a = rows[g, x], rows[g, y]
            p = dict(
                group=g,
                seed=b["seed"],
                contrast=x + "-" + y,
                legal=int(b["legal"] and a["legal"]),
                success=int(b["success"]) - int(a["success"]),
                ref=a["reason"],
                new=b["reason"],
            )
            if p["legal"]:
                f, t = archive[g, y], archive[g, x]
                p.update(loop.gx.base.pair(b["seed"], [a, b], f, t))
                p.pop("fixed")
                p.pop("tactile")
                for key in (
                    "rgb",
                    "arm_q",
                    "previous_action",
                    "reference_m",
                    "valid",
                    "joint_position_m",
                    "tcp_in_fixture",
                    "reference_error",
                    "label_pose",
                    "online_pose",
                    "actor_input",
                    "policy_action",
                    "executed_tcp_action",
                ):
                    n = min(a["steps"], b["steps"])
                    p["first_" + key] = (
                        first_change(f[key][:n], t[key][:n]) if key in f and key in t else None
                    )
                p["initial_rgb_diff"] = int((f["rgb"][0] != t["rgb"][0]).sum())
                p["initial_ref_diff"] = int((f["reference_m"][0] != t["reference_m"][0]).sum())
            for key in OUTPUT:
                if a.get(key) is not None and b.get(key) is not None:
                    p[key] = b[key] - a[key]
            pairs.append(p)
    save("pairs", pairs)
    units = []
    for tag in dict.fromkeys(p["contrast"] for p in pairs):
        block = [p for p in pairs if p["contrast"] == tag]
        row = dict(
            contrast=tag,
            seed=block[0]["seed"],
            joint_legal=sum(p["legal"] for p in block),
            attempts=len(block),
            success=np.mean([p["success"] for p in block]),
        )
        for key in OUTPUT:
            values = [p[key] for p in block if key in p and p["legal"]]
            if values:
                row[key] = np.mean(values)
                row[key + "_n"] = len(values)
        units.append(row)
    save("seed_pairs", units)


OUTPUT = """first_add add dynamic_add tip angle x y z gx gy gz rx ry rz pre_add post_add pre_dynamic_add post_dynamic_add
pred_jitter_add pred_jitter_angle gt_jitter_add gt_jitter_angle error_jitter first_inserted depth_mm final_height_mm
final_mm lateral_mm axial_mm angle_deg net_N lip_N hand_N grip_slip_mm slip_deg hand_collision overload slip tcp_um tcp_deg
forward_ms forward_p95 sense_ms peak_MB reserved_MB wall_s""".split()


def report():
    m, _ = ready()
    rows = {}
    times = []
    (OUT / "curves").mkdir(exist_ok=True)
    with loop.gx.once.frozen_source() as (_, models, _, _):
        archive = {}
        for g, k, s in m["order"]:
            d = folder(g, k, s)
            r = json.loads((d / "record.json").read_text())
            assert (g, k, s) == (r["group"], r["arm"], r["seed"])
            a = loop.gx.load(d, s)
            metrics = monitor(r, a, models["actor"])
            if metrics:
                np.savez(OUT / "curves" / f"{g}_{k}_{s}.npz", **metrics)
                if k != "A":
                    trace = json.loads((d / "timing.json").read_text())[: r["steps"]]
                    assert len(trace) == r["steps"]
                    for row in trace:
                        times.append(
                            dict(
                                group=g,
                                arm=k,
                                seed=s,
                                **{tag: v for tag, v in row.items() if tag == "t" or tag.endswith("_ms")},
                            )
                        )
            rows[g, k] = r
            archive[g, k] = a
    assert len(rows) == 12
    save("episodes", [dict((key, val) for key, val in r.items() if key != "grasp") for r in rows.values()])
    paired(rows, archive)
    if times:
        save("times", times)
    summary = []
    for k in MODES:
        arm = [rows[g, k] for g in GROUPS]
        n = sum(r["legal"] for r in arm)
        wins = sum(r["success"] for r in arm)
        row = dict(
            arm=k,
            seed=m["seeds"][0],
            attempts=len(arm),
            legal=n,
            wins=wins,
            rate=wins / len(arm),
            conditional=wins / n if n else None,
            steps=sum(r["steps"] for r in arm),
            invalid=sum(r.get("invalid", 0) for r in arm),
            render_invalid=sum(r.get("render_invalid", 0) for r in arm),
        )
        for key in OUTPUT:
            values = [r[key] for r in arm if r["legal"] and r.get(key) is not None]
            row[key] = np.mean(values) if values else None
            row[key + "_n"] = len(values)
        for key in ("render_ms", "initial_ms", "encoder_ms", "read_ms", "valid_ms", "total_ms"):
            vals = [
                np.mean([v[key] for v in times if v["arm"] == k and v["group"] == g and v["t"] > 0])
                for g in GROUPS
                if k != "A" and rows[g, k]["steps"] > 1
            ]
            if vals:
                row[key] = np.mean(vals)
        summary.append(row)
    save("summary", summary)
    print("REPORT_OK", [(r["arm"], r["wins"], r["legal"], r["add"]) for r in summary])


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "check", "gradients", "smoke", "physical", "report"])
    args = parser.parse_args()
    if args.stage == "physical":
        assert "COMPLETE" in (OUT / "smoke.log").read_text().splitlines()
        physical()
    elif args.stage == "plan":
        plan()
    else:
        old.kit(globals()[args.stage])


if __name__ == "__main__":
    main()
