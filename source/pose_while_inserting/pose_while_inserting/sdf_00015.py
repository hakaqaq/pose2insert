"""Fixed 00015 CAD supervision. Homogeneous transforms map source to target, in metres."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

RESOURCE = Path(__file__).with_name('data') / '00015_geometry.npz'
S_D_M = 0.001       # Huber changes slope at a 1 mm distance residual
ELL_C_M = 0.010     # 1 cm of true distance is one critic input unit


class FixtureSDF(nn.Module):
    """One fixed point ordering and one grid for both geometry consumers."""

    def __init__(self, exterior_nodes=None):
        super().__init__()
        self.exterior_nodes = exterior_nodes
        with np.load(RESOURCE.parent / 'automate/00015.npz') as points:
            self.register_buffer('query_points_P', torch.from_numpy(points['query_points_P']), persistent=False)
        with np.load(RESOURCE) as a:
            if a['axis_order'].item() != 'zyx' or self.query_points_P.shape != (64, 3):
                raise ValueError('Unexpected 00015 geometry layout')
            for name in ('origin_F_m', 'spacing_xyz_m', 'sdf_m'):
                self.register_buffer(name, torch.from_numpy(a[name]), persistent=False)

    def query(self, xyz_F):
        """(..., 3) -> (...) signed metres. Grid samples are nodes, including endpoints."""
        if xyz_F.shape[-1] != 3:
            raise ValueError('Expected Fixture xyz coordinates')
        z, y, x = self.sdf_m.shape
        last = xyz_F.new_tensor([x-1, y-1, z-1])
        index = (xyz_F - self.origin_F_m) / self.spacing_xyz_m
        # Allow only rounding of a grid endpoint. No extrapolated supervision.
        eps = 4 * torch.finfo(index.dtype).eps * last
        inside = ((index >= -eps) & (index <= last + eps)).all(-1)
        if not inside.all():
            if self.exterior_nodes is None or not torch.isfinite(index).all():
                raise ValueError('Fixture query outside the baked 00015 SDF or non-finite')
            # Continue the same nodal SDF at its original pitch, without clipping positions.
            flat = xyz_F.reshape(-1, 3)
            mask = inside.flatten()
            result = xyz_F.new_empty(len(flat))
            if mask.any():
                result[mask] = self.query(flat[mask])
            xi = index.reshape(-1, 3)[~mask]
            base = xi.detach().floor()
            frac = xi - base
            offsets = xi.new_tensor([[x,y,z] for z in (0,1) for y in (0,1) for x in (0,1)])
            nodes = base[:, None, :] + offsets
            u = self.origin_F_m + self.spacing_xyz_m * nodes
            vals = xi.new_tensor(self.exterior_nodes(u.detach().cpu().numpy().reshape(-1, 3))).reshape(-1, 8)
            weights = torch.where(offsets.bool(), frac[:,None,:], 1-frac[:,None,:]).prod(-1)
            result[~mask] = (weights * vals).sum(-1)
            return result.reshape(xyz_F.shape[:-1])
        grid = (2 * index / last - 1).reshape(1, 1, 1, -1, 3)
        values = F.grid_sample(self.sdf_m[None, None], grid, mode='bilinear',
                               padding_mode='border', align_corners=True)
        return values.reshape(xyz_F.shape[:-1])

    def distances(self, T_F_P):
        """(...,4,4) rigid transform -> (...,64) signed metres, differentiable."""
        if T_F_P.shape[-2:] != (4, 4):
            raise ValueError('Expected homogeneous plug-to-Fixture transforms')
        xyz = self.query_points_P @ T_F_P[..., :3, :3].transpose(-1, -2) + T_F_P[..., None, :3, 3]
        return self.query(xyz)

    @torch.no_grad()
    def true_distances(self, T_gt_F_P):
        """Compute once per timestamp; feed this same tensor to both consumers."""
        return self.distances(T_gt_F_P)

    def pose_loss(self, T_F_TCP, T_hat_TCP_P, d_gt, *, s_d=S_D_M):
        """Return scalar uniform Huber loss and the individual predicted distances in m."""
        d_hat = self.distances(T_F_TCP @ T_hat_TCP_P)
        if d_gt.shape != d_hat.shape or s_d <= 0:
            raise ValueError('Expected matching predicted/target shapes and positive s_d')
        residual = (d_hat - d_gt.detach()) / s_d
        return F.huber_loss(residual, torch.zeros_like(residual), delta=1.0), d_hat

    @staticmethod
    def critic_input(d_gt, *, ell_C=ELL_C_M):
        if d_gt.shape[-1] != 64 or ell_C <= 0:
            raise ValueError('Expected 64 true distances and positive ell_C')
        return d_gt.detach() / ell_C
