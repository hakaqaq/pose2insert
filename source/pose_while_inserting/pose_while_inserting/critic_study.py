"""Diagnostics for the success-terminal Critic on frozen on-policy value targets."""
import math

import numpy as np
import torch
from scipy.spatial.transform import Rotation


def critic_context(error, ticks, count):
    translation = error[..., :3, 3] / np.array([.00015, .00015, .00020])
    rotation = Rotation.from_matrix(error[..., :3, :3]).as_rotvec() / math.radians(.25)
    hold = np.expand_dims(np.minimum(ticks, 24) / 24, -1)
    remaining = np.expand_dims(np.maximum(0, 255 - np.asarray(count)) / 255, -1)
    return np.concatenate((translation, rotation, hold, remaining), axis=-1).astype(np.float32)


def check_profile(saved, env):
    enhanced = env.reward_profile == "pose-progress-success10"
    weight = getattr(env.reward, "success_reward_weight", 1.)
    if (saved.get("success_reward_weight", 1.) != weight
            or saved.get("reward_config", {}).get("success", 1.) != weight
            or saved.get("critic_epochs", 1) != (4 if enhanced else 1)
            or (enhanced and saved.get("critic_state_dim") != 49)):
        raise ValueError("Incompatible success reward or Critic configuration")


def batch_inputs(episodes, critic):
    from .joint_ppo import as_tensor, critic_fields
    dev = next(critic.parameters()).device
    return [torch.cat([as_tensor(e.d[k][e.update_start:len(e.transitions)], dev) for e in episodes])
            for k in ("low", *critic_fields(episodes[0].d))]


def target_groups(context):
    x = context.cpu().numpy()
    axial = np.abs(x[:, 2]) < 1
    aligned = axial & (np.linalg.norm(x[:, :2], axis=1) < 1) & (np.linalg.norm(x[:, 3:6], axis=1) < 1)
    ticks = np.rint(x[:, 6] * 24).astype(int)
    groups = dict(all=np.ones(len(x), dtype=bool), A=~axial, B=axial & ~aligned, C=aligned & (ticks < 24))
    if np.any(aligned & (ticks >= 24)):
        groups["aligned_waiting_for_grip"] = aligned & (ticks >= 24)
    for lo, hi in ((0, 5), (6, 11), (12, 17), (18, 23)):
        groups[f"C_{lo}_{hi}"] = aligned & (ticks >= lo) & (ticks <= hi)
    return groups


def fit_summary(predictions, targets, groups):
    summary = {}
    for name, mask in groups.items():
        row = summary[name] = dict(n=int(mask.sum()))
        if row["n"]:
            pred, target = predictions[mask], targets[mask]
            var = target.var()
            err = target - pred
            row.update(pred_mean=float(pred.mean()), pred_std=float(pred.std()), target_mean=float(target.mean()),
                       target_std=float(target.std()), mse=float(np.mean(err**2)), mean_baseline_mse=float(var),
                       ev=float(1-err.var()/var) if var > 1e-12 else None)
    return summary


def advantage_credit(episodes, cfg):
    contributions, raw, normalized = [], [], []
    winners = set()
    for e in episodes:
        tr = e.transitions[e.update_start:]
        if any(r['success_event'] for r in tr):
            winners.add(e)
        tail = 0.
        for r in reversed(tr):
            tail = r['success_reward'] + cfg.gamma * cfg.gae * (not (r['terminated'] or r['truncated'])) * tail
            contributions.append(tail)
            raw.append(r['ret'] - r['value'])
            normalized.append(r['adv'])
    def stats(a):
        a = np.asarray(a)
        return dict(mean=float(a.mean()), std=float(a.std()), p05_p50_p95=np.percentile(a, [5, 50, 95]).tolist(),
                    rms=float(np.sqrt(np.mean(a*a))), max_abs=float(np.abs(a).max()))
    return winners, dict(success_direct=stats(contributions), raw=stats(raw), normalized=stats(normalized))


def gradient_parts(actor, ratio, batch, mask, clip):
    """Additive gradients of the actual clipped objective, scaled by full minibatch size."""
    if not any(mask):
        return None
    adv = batch['adv']
    loss = -torch.minimum(ratio*adv, ratio.clamp(1-clip, 1+clip)*adv)
    return torch.cat([g.detach().flatten() for g in torch.autograd.grad(
        loss[mask].sum()/len(loss), actor.parameters(), retain_graph=True)])


class CriticBatch:
    def __init__(self, episodes, critic, cfg):
        self.inputs = batch_inputs(episodes, critic)
        records = [r for e in episodes for r in e.transitions[e.update_start:]]
        self.groups = target_groups(self.inputs[-1])
        self.targets = np.array([r['ret'] for r in records])
        self.epochs = [fit_summary(np.array([r['value'] for r in records]), self.targets, self.groups)]
        self.winners, self.credit = advantage_credit(episodes, cfg)
        self.gradient_masses = np.zeros(2)
        self.winner_samples = 0
        self.norms = []

    def actor_step(self, actor, winning_grad, n):
        total = torch.cat([p.grad.detach().flatten() for p in actor.parameters()])
        if winning_grad is None:
            self.gradient_masses[1] += total.norm().item()
        else:
            self.gradient_masses += [winning_grad.norm().item(), (total-winning_grad).norm().item()]
        self.winner_samples += n

    @torch.no_grad()
    def measure(self, critic, limit):
        row = fit_summary(critic(*self.inputs).cpu().numpy().astype(float), self.targets, self.groups)
        row['gradient'] = dict(n=len(self.norms), mean=float(np.mean(self.norms)), maximum=max(self.norms),
                               clipped=sum(x > limit for x in self.norms))
        self.epochs.append(row)
        self.norms.clear()
