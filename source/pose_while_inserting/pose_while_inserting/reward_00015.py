"""IndustReal SDF reward and SAPU for one 00015 environment (metres, exterior positive)."""
from pathlib import Path

import numpy as np
import trimesh
import warp as wp
from scipy.spatial.transform import Rotation

from .automate_points import _distances, _mesh

EXPERIMENT = "industreal-reward-sbc-disabled"
RESOURCE = Path(__file__).with_name("data") / "00015_reward.npz"
SEED = 1729
COUNT = 1000
REWARD_FIELDS = ("mean_distance_m", "sdf_reward", "penetration_m", "sapu_branch",
                 "sapu_weight", "dense_reward", "height_dist_m", "close_keypoints", "engaged", "inserted",
                 "engagement_scale", "natural_last", "engagement_reward", "total_reward")


def prepare_points(plug):
    pts, _ = trimesh.sample.sample_surface(_mesh(plug), COUNT, seed=SEED)
    tmp = RESOURCE.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, reward_points_P=pts.astype(np.float32), seed=SEED)
    tmp.replace(RESOURCE)


def _solid(pair, device):
    m = _mesh(pair)
    if not m.is_watertight or not m.is_winding_consistent or m.volume == 0:
        raise ValueError("Reward requires a closed, consistently oriented CAD solid")
    faces = m.faces if m.volume > 0 else m.faces[:, ::-1]
    return wp.Mesh(points=wp.array(m.vertices, dtype=wp.vec3, device=device),
                   indices=wp.array(faces.flatten(), dtype=wp.int32, device=device),
                   support_winding_number=True)


class AssemblyReward:
    experiment = EXPERIMENT
    use_engagement_bonus = True
    extra_fields = ()

    def __init__(self, plug, socket, device, cfg):
        with np.load(RESOURCE) as data:
            self.points = data["reward_points_P"]
        if self.points.shape != (COUNT, 3) or not np.isfinite(self.points).all():
            raise ValueError("Invalid fixed reward point resource")
        self.cfg = cfg
        self.device = str(device)
        self.plug = _solid(plug, self.device)
        self.socket = _solid(socket, self.device)
        from .automate_00015 import SceneConfig
        goal = SceneConfig()
        self.goal = np.eye(4)
        self.goal[:3, :3] = Rotation.from_quat(np.roll(goal.target_quat, -1)).as_matrix()
        self.goal[:3, 3] = goal.target_pos
        self.inv_goal = np.linalg.inv(self.goal)
        self.buf = wp.empty(COUNT, dtype=float, device=self.device)
        self.reset()

    def reset(self):
        self.prev_sapu_dense_reward = 0.0

    def _phi(self, mesh, transform):
        pts = self.points @ transform[:3, :3].T + transform[:3, 3]
        return self._distances_at(mesh, pts)

    def fixture_nodes(self, pts):
        return self._distances_at(self.socket, pts)

    def _distances_at(self, mesh, pts):
        coords = wp.array(pts, dtype=wp.vec3, device=self.device)
        buf = self.buf if len(pts) == COUNT else wp.empty(len(pts), dtype=float, device=self.device)
        wp.launch(_distances, len(pts), [mesh.id, coords, 1, buf], device=self.device)
        d = buf.numpy()
        if not np.isfinite(d).all() or (d == 1e10).any():
            raise FloatingPointError("Incomplete reward CAD distance query")
        return d

    def geometry(self, T_F_P):
        mean = float(self._phi(self.plug, self.inv_goal @ T_F_P).clip(min=0).mean())
        penetration = max(0., -float(self._phi(self.socket, T_F_P).min()))
        raw = -self.cfg.sdf_reward_scale * np.log(max(mean, self.cfg.sdf_log_floor_m))
        return dict(mean_distance_m=mean, penetration_m=penetration, sdf_reward=float(raw))

    def engagement(self, T_F_P, T_W_F):
        cfg = self.cfg
        # Official height inequalities use world Z. The actual tilted rim is a local F point.
        plug = T_W_F @ T_F_P
        socket = T_W_F @ self.goal
        dz = np.linspace(-0.5, 0.5, cfg.num_keypoints) * cfg.keypoint_scale
        delta = plug[:3, 3] - socket[:3, 3]
        offsets = dz[:, None] * (plug[:3, 2] - socket[:3, 2])
        close = bool(np.linalg.norm(offsets + delta, axis=1).sum() < cfg.close_error_thresh)
        height = float(delta[2])
        top_z = T_W_F[2, 3] + T_W_F[2, 2] * cfg.rim_z_m
        engaged = bool(close and plug[2, 3] + cfg.socket_base_height < top_z)
        inserted = bool(close and height < cfg.success_height_thresh)
        scale = 1. / (height - cfg.success_height_thresh + .1) if engaged else 0.
        return dict(height_dist_m=height, close_keypoints=close, engaged=engaged,
                    inserted=inserted, engagement_scale=scale)

    def apply_sapu(self, parts):
        pen = parts["penetration_m"]
        if pen <= self.cfg.interpen_thresh_m:
            branch = "weight"
            weight = float(1 - np.tanh(pen / self.cfg.interpen_thresh_m))
            self.prev_sapu_dense_reward = weight * parts["sdf_reward"]
        else:
            branch = "hold_previous"
            weight = 0.0  # coefficient of THIS step's raw SDF reward
        return dict(**parts, sapu_branch=branch, sapu_weight=weight, dense_reward=self.prev_sapu_dense_reward)

    def step(self, T_F_P, T_W_F, progress, aborted):
        parts = self.apply_sapu(self.geometry(T_F_P))
        state = self.engagement(T_F_P, T_W_F)
        last = progress == self.cfg.horizon - 1 and not aborted
        bonus = self.cfg.engagement_bonus * state["engagement_scale"] if last and self.use_engagement_bonus else 0.
        return dict(**parts, **state, natural_last=last, engagement_reward=bonus,
                    total_reward=parts["dense_reward"] + bonus)
