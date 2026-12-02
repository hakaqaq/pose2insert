"""Bounded, RGB-only refinement of a plug-in-TCP pose for AutoMate 00015."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .candidate_00015 import rgb_error
from .grasp_00015 import DISTAL_OFFSET_TCP, GRIP_Z, PLUG_QUAT_TCP

# Component-wise half widths: sub-mm tangential placement, smaller error across
# the opposed pads, and a sub-degree tilt at the 39.5 mm grip lever arm.
TRANSLATION_SCALE_M = np.array([0.00075, 0.00020, 0.00075])
ROTATION_SCALE_RAD = np.deg2rad(0.6)


def nominal_pose(renderer):
    # Equal opening on opposite axes leaves the contact midpoint at its zero-travel value.
    midpoint = renderer.zero[:, :3, 3].mean(axis=0)
    grip = Rotation.from_quat(np.roll(PLUG_QUAT_TCP, -1)).apply([0, 0, GRIP_Z])
    return np.r_[midpoint + DISTAL_OFFSET_TCP - grip, PLUG_QUAT_TCP]


def offset_pose(initial, translation_tcp_m, rotation_plug_rad):
    """Rotate about the initial plug origin in its local axes; translate in TCP."""
    initial = np.asarray(initial, dtype=float)
    rot = Rotation.from_quat(initial[[4, 5, 6, 3]]) * Rotation.from_rotvec(rotation_plug_rad)
    return np.r_[initial[:3] + translation_tcp_m, np.roll(rot.as_quat(), 1)]


@dataclass
class Refinement:
    pose: np.ndarray
    initial_mae: float
    mae: float
    initial_rgb: np.ndarray
    best_rgb: np.ndarray
    calls: int
    seconds: float
    stop: str


def refine_pose(renderer, rgb, joints, reference_m, valid, initial_pose, *, maxfev=600):
    """Return the best rendered pose, including the zero-increment starting point."""
    if (rgb.shape != (*valid.shape, 3) or rgb.dtype != np.uint8 or valid.dtype != bool
            or not valid.any(axis=(1, 2)).all() or not np.isfinite(reference_m[valid]).all()):
        raise ValueError('Expected left/right uint8 RGB and finite references on nonempty boolean masks')
    if maxfev < 1:
        raise ValueError('maxfev must allow at least the starting pose')

    calls = 0
    best_mae = np.inf
    initial_mae = initial_rgb = best_pose = best_rgb = None
    start = perf_counter()

    def objective(x):
        nonlocal calls, best_mae, initial_mae, initial_rgb, best_pose, best_rgb
        pose = offset_pose(initial_pose, x[:3] * TRANSLATION_SCALE_M, x[3:] * ROTATION_SCALE_RAD)
        image = renderer.render(pose, joints, reference_m, valid)['rgb']
        _, mae = rgb_error(image, rgb, valid)
        calls += 1
        if calls == 1:  # Powell evaluates x0 before its first line search.
            initial_mae, initial_rgb = mae, image.copy()
        if mae < best_mae:
            best_mae, best_pose, best_rgb = mae, pose, image.copy()
        return mae

    result = minimize(objective, np.zeros(6), method='Powell', bounds=[(-1, 1)]*6,
                      options=dict(maxfev=maxfev, xtol=1e-3, ftol=1e-4))
    return Refinement(best_pose, initial_mae, best_mae, initial_rgb, best_rgb, calls,
                      perf_counter() - start, str(result.message))
