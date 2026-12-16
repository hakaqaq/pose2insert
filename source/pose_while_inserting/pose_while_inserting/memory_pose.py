"""Explicit grasp residuals for the reintegration experiment. No online default changes."""

import math

import torch
from isaaclab.utils.math import quat_apply, quat_mul
from torch import nn
from torch.nn.functional import normalize

from .sequence_pose import GRIP_Z, memory_at


def reconstruct(base, update):
    """TCP left rotation, grip translation. Input µm and degrees, output metres/wxyz."""
    base = base.expand(len(update), -1)
    v = torch.deg2rad(update[:, 3:])
    a = v.norm(dim=1, keepdim=True)
    dq = torch.cat(((a / 2).cos(), 0.5 * torch.sinc(a / (2 * math.pi)) * v), 1)
    q0 = normalize(base[:, 3:], dim=1)
    q = normalize(quat_mul(dq, q0), dim=1)
    r = q.new_tensor([0, 0, GRIP_Z]).expand_as(v)
    p = base[:, :3] + update[:, :3] * 1e-6 - (quat_apply(q, r) - quat_apply(q0, r))
    return torch.cat((p, q), 1)


def linear(w):
    assert w.shape == (50688, 6) and w.dtype == torch.float64
    layer = nn.Linear(50688, 6, bias=False, device="meta")
    layer.weight = nn.Parameter(w.T.contiguous())
    return layer


def spatial(memory):
    assert memory.shape[1:] == (397, 128)
    return memory[:, :-1].flatten(1)


class InitialDifference(nn.Module):
    """Same one-frame CPU execution as the archived B, with live shared parameter values."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, observed, reference, low):
        def one(rgb):
            tok = self.encoder.frame_tokens(rgb, low)
            return spatial(self.encoder.history_memory(tok[:, None], torch.zeros(1, dtype=torch.long))[0])

        return one(observed) - one(reference)


class MemoryPose(nn.Module):
    def __init__(self, prior, initial, dynamic=None):
        super().__init__()
        self.register_buffer("prior", prior.reshape(1, 7))
        self.initial = linear(initial)
        self.dynamic = linear(dynamic) if dynamic is not None else None

    def initialize(self, encoder, observed, reference, low):
        # functional_call keeps a single parameter owner. CPU copies retain the autograd link.
        module = InitialDifference(encoder)
        params = {k: v.cpu() for k, v in module.named_parameters()}
        diff = torch.func.functional_call(module, params, (observed.cpu(), reference.cpu(), low.cpu()))
        update = self.initial(diff.to(self.prior))
        return reconstruct(self.prior, update), update

    def forward(self, first, z, z0):
        if self.dynamic is None:
            return first, None
        change = self.dynamic((z - z0).double())
        return reconstruct(first, change), change


def difference(enc, real, ref, t, history, caches):
    observed = memory_at(enc, real, t, history, caches[0])
    rendered = memory_at(enc, ref, t, history, caches[1])
    return spatial(observed) - spatial(rendered)


def replay_segment(enc, head, real, ref, start, end, history=30, *, online_prefix=False):
    """One fresh anchor per TBPTT segment. Do not detach or carry previous-version poses."""
    first, _ = head.initialize(enc, real["images"][:1], ref["images"][:1], real["low"][:1])
    initial_cache = {}, {}
    anchor = difference(enc, real, ref, 0, history, initial_cache)
    caches = initial_cache if online_prefix and not start else ({}, {})
    if online_prefix:
        # Match online single-frame CNN kernels even at a late fragment boundary.
        for t in range(max(0, start - history + 1), start):
            for data, cache in zip((real, ref), caches):
                low = data["low"][t : t + 1]
                cache[t] = enc.frame_tokens(data["images"][t : t + 1].to(low.device), low)[0]
    for t in range(start, end):
        z = difference(enc, real, ref, t, history, caches) if t else anchor
        pose, _ = head(first, z, anchor)
        yield pose.float()
