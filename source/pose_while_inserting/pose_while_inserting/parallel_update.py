"""Batch current-parameter TBPTT fragments while keeping their pose chains independent."""

from collections import Counter
from functools import partial

import torch

from . import joint_ppo as p
from .parallel_scene import ModelRequests, dispatch_models, greenlets
from .infra_timing import region


def backward_group(group, states, models, renderer, sdf, c, size, metrics, audit, *, width=2, timing=None, seen=None, excluded=None, distribution_stats=None, include_critic=True, pose_gradient_audit=None):
    enc, dec, actor, critic = models
    names = ("encoder", "decoder", "actor")
    shared = dict(zip(names, models[:3]))
    eproxy, dproxy, aproxy = (ModelRequests(shared[k], k) for k in names)
    gr = greenlets()

    def fragment(ep, start, end):
        pose, status = states[ep, start]
        feat = {}
        d = ep.d
        losses = []
        probe = None
        for t in range(start, end):
            if status != "ok":
                if excluded is not None:
                    excluded[status] += end - t
                break
            detail = {}
            pose, status = p.advance(
                renderer, eproxy, dproxy, d, t, pose, feat, enc.cfg.history, details=detail
            )
            if status != "ok":
                if excluded is not None:
                    excluded[status] += end - t
                break
            z = detail["memory"][:, -1]
            low = d["low"][t : t + 1]
            r = ep.transitions[t]
            pre = p.as_tensor(r["pre"], z.device)[None]
            if "reference_error" in d:
                r = dict(r, reference_error=p.as_tensor(d["reference_error"][t:t+1], z.device))
            pi, ratio = p.ppo_loss(aproxy, z, low, pose, pre, r, c.clip, distribution_stats)
            if pose_gradient_audit is not None and "ppo_grad_encoder" not in pose_gradient_audit:
                for name, model in (("encoder", enc), ("decoder", dec)):
                    norm = p.grad_norm(pi, model)
                    if not 0 < norm < float("inf"):
                        raise RuntimeError(f"No finite PPO gradient to {name}: {norm}")
                    pose_gradient_audit["ppo_grad_" + name] = norm
            aux = p.terms(sdf, d, t, pose, enc.cfg)
            loss = pi + c.pose_weight * (aux[0] + c.rot_weight * aux[1]) + c.sdf_weight * aux[2]
            if seen is not None:
                seen.append((ep.seed,t))
            losses.append(loss)
            metrics.append((pi.item(), *aux.detach().tolist(), ratio.item()))
            if audit is not None and "z_to_encoder" not in audit and probe is None:
                probe = (z, low, pose, pre, r, aux)
        return losses, probe

    # Keep PPO minibatch membership; align similar lags across physical slots.
    remaining = sorted(group, key=lambda x: x[1])
    paired = []
    while remaining:
        chunk = remaining.pop(0)
        paired.append(chunk)
        if remaining:
            index = min(
                range(len(remaining)),
                key=lambda j: (remaining[j][0].slot == chunk[0].slot, abs(remaining[j][1] - chunk[1])),
            )
            paired.append(remaining.pop(index))
    group = paired
    used = 0
    head = actor.head[-1].weight
    checked = {int(s) for s in (audit or {}).get("aggregation_slots", "").split(",") if s}
    check_sum = audit is not None and bool({ep.slot for ep, _, _ in group} - checked)
    by_slot = {}
    if timing:
        timing.use("tbptt")
    with region("tbptt"):
        for first in range(0, len(group), width):
            chunks = group[first : first + width]
            workers = [gr.greenlet(partial(fragment, *chunk)) for chunk in chunks]
            pending, results = {}, {}

            def resume(i, *reply):
                response = workers[i].switch(*reply)
                if workers[i].dead:
                    results[i] = response
                    pending.pop(i, None)
                else:
                    pending[i] = response

            for i in range(len(workers)):
                resume(i)
            while pending:
                if not dispatch_models(pending, resume, shared, Counter()):
                    raise RuntimeError("Unexpected physics call during gradient replay")
            sums = [torch.stack(losses).sum() for losses, _ in results.values() if losses]
            used += sum(len(losses) for losses, _ in results.values())
            if audit is not None and len(sums) == 2 and len({e.slot for e, _, _ in chunks}) == 2 and "z_to_encoder" not in audit:
                z, low, pose, pre, r, aux = next(iter(results.values()))[1]
                direct, _ = p.ppo_loss(actor, z, low, pose.detach(), pre, r, c.clip)
                through, _ = p.ppo_loss(actor, z.detach(), low, pose, pre, r, c.clip)
                audit.update(
                    z_to_encoder=p.grad_norm(direct, enc),
                    pose_to_encoder=p.grad_norm(through, enc),
                    pose_to_decoder=p.grad_norm(through, dec),
                    pose_loss_to_decoder=p.grad_norm(aux[:2].sum(), dec),
                    sdf_to_decoder=p.grad_norm(aux[2], dec),
                )
                assert (
                    min(
                        audit[k]
                        for k in (
                            "z_to_encoder",
                            "pose_to_encoder",
                            "pose_to_decoder",
                            "sdf_to_decoder",
                            "pose_loss_to_decoder",
                        )
                    )
                    > 0
                )
            if check_sum:
                for i, (losses, _) in results.items():
                    if losses:
                        slot = chunks[i][0].slot
                        part = torch.autograd.grad(torch.stack(losses).sum() / size, head, retain_graph=True)[0]
                        by_slot[slot] = part if slot not in by_slot else by_slot[slot] + part
            if sums:
                (sum(sums) / size).backward()
    if by_slot:
        expected = sum(by_slot.values())
        torch.testing.assert_close(head.grad, expected, rtol=2e-4, atol=1e-5)
        audit["aggregation_max_abs"] = max(
            audit.get("aggregation_max_abs", 0.0), (head.grad - expected).abs().max().item()
        )
        audit["aggregation_slots"] = ",".join(map(str, sorted(checked | set(by_slot))))
    if include_critic:
        critic_backward(group, critic, models[:3], audit, timing)
    return used


def critic_backward(group, critic, policy_models, audit, timing):
    if timing:
        timing.use("critic")
    with region("critic_backward"):
        dev = group[0][0].d["low"].device
        inputs = [
            torch.cat([p.as_tensor(e.d[k][s:t], dev) for e, s, t in group])
            for k in ("low", *p.critic_fields(group[0][0].d))
        ]
        targets = p.as_tensor([r["ret"] for e, s, t in group for r in e.transitions[s:t]], dev)
        loss = (critic(*inputs) - targets).square().mean()
        if audit and "critic_only" not in audit:
            params = tuple(v for m in policy_models for v in m.parameters())
            assert all(
                g is None for g in torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            )
            audit["critic_only"] = p.grad_norm(loss, critic)
        loss.backward()


def model_tasks(jobs, models, width):
    """Run independent ordered replays on the same thread, batching ready tensor calls."""
    gr = greenlets()
    workers = [gr.greenlet(job) for job in jobs]
    pending, results = {}, {}

    def resume(i, *value):
        result = workers[i].switch(*value)
        if workers[i].dead:
            pending.pop(i, None)
            results[i] = result
        else:
            pending[i] = result

    for i in range(len(workers)):
        resume(i)
    while pending:
        if not dispatch_models(pending, resume, models, Counter(), max_batch=width):
            raise RuntimeError("Unexpected request in model replay")
    return [results[i] for i in range(len(jobs))]


@torch.no_grad()
def parallel_prefix(group, renderer, enc, dec, width):
    shared = {"encoder": enc, "decoder": dec}
    proxies = [ModelRequests(model, key) for key, model in shared.items()]
    by_episode = {}
    for chunk in group:
        by_episode.setdefault(chunk[0], []).append(chunk)
    jobs = [
        partial(p.prefix_states, chunks, renderer, *proxies)
        for chunks in by_episode.values()
    ]
    return {
        k: v for result in model_tasks(jobs, shared, width) for k, v in result.items()
    }
