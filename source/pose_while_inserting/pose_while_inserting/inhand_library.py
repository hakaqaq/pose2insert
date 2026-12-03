"""Fixed, indexed plug-in-TCP poses and full-library tactile mask retrieval."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .contact_masks import compare_masks
from .refine_00015 import offset_pose


@dataclass(frozen=True)
class SamplingRange:
    # Bounds of the CAD grip point displacement in TCP, relative to the nominal grasp.
    translation_min_m: tuple
    translation_max_m: tuple
    # Component bounds of a plug-local rotation vector about that grip point.
    rotation_deg: tuple
    seed: int = 19
    broad_power: int = 11
    aligned_power: int = 9
    axial_nodes: int = 25


def build_library(renderer, nominal, grip_point_P, limits, probe_joints, reference_m):
    """Generate poses using only the supplied grasp prior, CAD renderer and aperture probes."""
    low = np.asarray(limits.translation_min_m)
    high = np.asarray(limits.translation_max_m)
    angles = np.deg2rad(limits.rotation_deg)
    valid = np.ones(reference_m.shape, dtype=bool)
    old_rotation = Rotation.from_quat(np.roll(nominal[3:], -1))
    old_lever = old_rotation.apply(grip_point_P)
    poses = []
    proposed = 0

    def consider(displacement, rotvec):
        nonlocal proposed
        proposed += 1
        pose = offset_pose(nominal, displacement, rotvec)
        new_lever = Rotation.from_quat(np.roll(pose[3:], -1)).apply(grip_point_P)
        pose[:3] += old_lever - new_lever
        for joints in probe_joints:
            result = renderer.render_contact(pose, joints, reference_m, valid)
            if result['candidate_valid'] and result['contact'].any(axis=(1, 2)).all():
                poses.append(pose)
                return

    # Include the nominal grasp and aligned placements across the length of the pad.
    consider(np.zeros(3), np.zeros(3))
    for z in np.linspace(low[2], high[2], limits.axial_nodes):
        for x in (low[0]/3, 0., high[0]/3):
            if x != 0 or z != 0:
                consider([x, 0., z], np.zeros(3))

    for index, power in enumerate((limits.broad_power, limits.aligned_power)):
        samples = qmc.Sobol(6, scramble=True, seed=limits.seed+index).random_base2(power)
        for u in samples:
            position = low + (high-low)*u[:3]
            rotation = angles*(2*u[3:]-1)
            if index == 1:  # Denser coverage of aligned flats, over the same distal range.
                position[:2] *= 0.2
                rotation *= 0.2
            consider(position, rotation)
    if not poses:
        raise ValueError('No pose produced legal bilateral support at the probe apertures')
    return np.stack(poses), proposed


def pose_errors(poses, reference):
    """Distances between CAD origins (m) and SO(3) geodesics (rad), sign invariant."""
    translation = np.linalg.norm(poses[:, :3] - reference[:3], axis=1)
    q = poses[:, 3:]
    cos_half = np.abs(q @ reference[3:]) / (np.linalg.norm(q, axis=1)*np.linalg.norm(reference[3:]))
    return translation, 2*np.arccos(np.clip(cos_half, 0, 1))


def select_distinct(poses, cost, *, top_k=8, position_m=0.0004, rotation_rad=np.deg2rad(1.0)):
    """Greedy score order; suppress only within BOTH pose radii. Row index breaks ties."""
    keep = []
    for i in np.argsort(cost, kind='stable'):
        if not np.isfinite(cost[i]):
            break
        if keep:
            distance, angle = pose_errors(poses[keep], poses[i])
            if np.any((distance <= position_m) & (angle <= rotation_rad)):
                continue
        keep.append(i)
        if len(keep) == top_k:
            break
    return np.array(keep, dtype=np.intp)


def retrieve_top8(renderer, poses, observed, joints, reference_m, valid, available, *, batched=True):
    """Exact retrieval at this frame's measured aperture. Indices are immutable library rows."""
    if poses.ndim != 2 or poses.shape[1] != 7 or not len(poses):
        raise ValueError('Expected a nonempty fixed Nx7 pose library')
    if np.shape(joints) != (2,) or not np.isfinite(joints).all():
        raise ValueError('Expected two finite measured jaw displacements in metres')
    n = len(poses)
    cost = np.empty(n)
    dice = np.empty((n, 2))
    boundary = np.empty_like(dice)
    normalized = np.empty_like(dice)
    flags = np.empty(n, bool)
    packed = np.empty((n, *observed.shape[:-1], (observed.shape[-1]+7)//8), dtype=np.uint8)
    if batched and str(renderer.device).startswith("cuda"):
        import torch
        from .library_cuda import FrameScore
        scorer = FrameScore(observed, valid, available, renderer.device)
        ref = torch.as_tensor(reference_m, device=renderer.device)
        domain = torch.as_tensor(valid, device=renderer.device)
        for j in range(0,n,32):
            sl = slice(j,min(j+32,n))
            masks, legal = renderer.contact_batch(poses[sl], joints, ref, domain)
            c, d, dist = scorer(masks,legal)
            results = torch.cat((c[:,None],d,dist,legal[:,None]),1).cpu().numpy()
            cost[sl], dice[sl], boundary[sl], flags[sl] = results[:,0],results[:,1:3],results[:,3:5],results[:,5]
            packed[sl] = np.packbits(masks.cpu().numpy(),axis=-1)
        normalized[:] = boundary / scorer.diag
        score = dict(available=scorer.usable, contact_evidence=(observed & valid).any(axis=(1,2)) & scorer.usable)
    else:
        for i, pose in enumerate(poses):
            rendering = renderer.render_contact(pose, joints, reference_m, valid)
            flags[i] = rendering['candidate_valid']
            mask = rendering['contact']
            score = compare_masks(observed, mask, valid, available, flags[i], return_channels=False)
            cost[i], dice[i] = score['cost'], score['dice']
            boundary[i], normalized[i] = score['boundary_px'], score['boundary_norm']
            packed[i] = np.packbits(mask, axis=-1)
    ids = select_distinct(poses, cost)
    masks = np.unpackbits(packed[ids], axis=-1, count=observed.shape[-1]).astype(bool)
    channels = compare_masks(observed, masks, valid, available, flags[ids])['channels']
    return dict(index=ids, pose=poses[ids], cost=cost[ids], dice=dice[ids], boundary_px=boundary[ids],
                boundary_norm=normalized[ids], candidate_valid=flags[ids], count=len(ids),
                geometry_valid_count=int(flags.sum()), rankable_count=int(np.isfinite(cost).sum()),
                library_cost=cost, available=score['available'], contact_evidence=score['contact_evidence'],
                candidate_mask=masks, channels=channels)
