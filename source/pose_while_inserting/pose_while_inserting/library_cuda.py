"""Exact full-field mask scoring on CUDA, including the two Euclidean boundary distances."""

import numpy as np
import torch
import torch.nn.functional as F
import warp as wp

from .contact_masks import BOUNDARY_WEIGHT, DICE_WEIGHT, _usable


@wp.kernel
def _horizontal(edge: wp.array3d(dtype=wp.uint8), squared: wp.array3d(dtype=int), width: int):
    n, y = wp.tid()
    distance = int(10000)
    for x in range(width):
        distance += 1
        if edge[n, y, x] != wp.uint8(0):
            distance = 0
        squared[n, y, x] = distance * distance
    distance = int(10000)
    for i in range(width):
        x = width - 1 - i
        distance += 1
        if edge[n, y, x] != wp.uint8(0):
            distance = 0
        squared[n, y, x] = wp.min(squared[n, y, x], distance * distance)


@wp.kernel
def _vertical(
    squared: wp.array3d(dtype=int),
    query: wp.array3d(dtype=wp.uint8),
    out: wp.array3d(dtype=wp.float64),
    height: int,
):
    n, y, x = wp.tid()
    if query[n, y, x] != wp.uint8(0):
        best = int(100000000)
        for j in range(height):
            dy = y - j
            best = wp.min(best, squared[n, j, x] + dy * dy)
        out[n, y, x] = wp.sqrt(wp.float64(best))


def _edges(mask):
    ex = F.pad(mask, (1, 1, 1, 1), value=False)
    return mask & ~(ex[..., 1:-1, :-2] & ex[..., 1:-1, 2:] & ex[..., :-2, 1:-1] & ex[..., 2:, 1:-1])


def _distance(edge, query):
    shape = edge.shape
    n, h, w = edge.reshape(-1, *shape[-2:]).shape
    e = edge.reshape(n, h, w).to(torch.uint8).contiguous()
    q = query.expand(shape).reshape(n, h, w).to(torch.uint8).contiguous()
    squared = torch.empty_like(e, dtype=torch.int32)
    out = torch.zeros_like(e, dtype=torch.float64)
    stream = wp.stream_from_torch(torch.cuda.current_stream(e.device))
    wp.launch(
        _horizontal, (n, h), [wp.from_torch(e), wp.from_torch(squared), w], stream=stream, device=stream.device
    )
    wp.launch(
        _vertical,
        (n, h, w),
        [wp.from_torch(squared), wp.from_torch(q), wp.from_torch(out), h],
        stream=stream,
        device=stream.device,
    )
    return out.reshape(shape)


class FrameScore:
    def __init__(self, observed, valid, available, device):
        self.usable = _usable(valid, available)
        self.domain = torch.as_tensor(valid & self.usable[:, None, None], device=device)
        self.obs = torch.as_tensor(observed, device=device) & self.domain
        self.edge = _edges(self.obs)
        self.field = _distance(self.edge, torch.ones_like(self.edge))
        self.diag = float(np.hypot(*valid.shape[1:]))

    def __call__(self, masks, flags):
        b = masks & self.domain
        edge = _edges(b)
        pixels = (-1, -2)
        na, nb = self.obs.sum(pixels), b.sum(pixels)
        dice = (2 * (b & self.obs).sum(pixels)).double() / (na + nb).clamp_min(1)
        dice = torch.where(na + nb == 0, 1.0, dice)
        dist = (self.field * edge).sum(pixels) / edge.sum(pixels).clamp_min(1)
        dist += _distance(edge, self.edge).sum(pixels) / self.edge.sum(pixels).clamp_min(1)
        dist *= 0.5
        dist = torch.where((na == 0) ^ (nb == 0), self.diag, dist)
        dist = torch.where(na + nb == 0, 0.0, dist)
        keep = torch.as_tensor(self.usable, device=b.device) & flags[:, None]
        dice = dice.masked_fill(~keep, torch.nan)
        dist = dist.masked_fill(~keep, torch.nan)
        cost = torch.nansum(DICE_WEIGHT * (1 - dice) + BOUNDARY_WEIGHT * dist / self.diag, 1)
        cost.masked_fill_(~keep.any(1), torch.inf)
        return cost, dice, dist
