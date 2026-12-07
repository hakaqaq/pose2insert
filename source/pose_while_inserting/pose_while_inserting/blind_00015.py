"""00015 CAD edge labels and one-shot milestones for the hybrid reward."""
from pathlib import Path

import numpy as np
import trimesh
from matplotlib.path import Path as Polygon

from .bridge_00015 import POSE_FIELDS, assembly_cost, pose_progress
from .reward_00015 import AssemblyReward
from .automate_points import _mesh

HYBRID = "hybrid-sdf-sapu-blind-v1"
RESOURCE = Path(__file__).with_name("data") / "00015_capture.npz"
FIELDS = ("edge_free", "edge_contact", "edge_inside", "edge_min_depth_m", "captured",
          "first_capture_step", "first_capture_physics", "first_success_step", "first_success_physics",
          "first_capture_reward", "success_reward")
SURFACE_BAND = .001       # m, top-face contact annotation (Blind, Appendix A.1)
SURFACE_TOL = .00005      # m, distinguish entry from the mesh/physics boundary


def _loops(mesh, select):
    triangles = mesh.faces[select[mesh.faces].all(axis=1)]
    pairs = triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
    return trimesh.load_path(mesh.vertices[edges[counts == 1]]).discrete


def prepare_capture(plug, socket):
    plug, socket = _mesh(plug), _mesh(socket)
    z = plug.vertices[:, 2]
    # 00015's leading cap varies from -0.049 to +0.001 mm; the next CAD tier is at 0.151 mm.
    edge, = _loops(plug, z <= z.min() + .000051)
    ring = edge[:-1]
    start = np.lexsort((ring[:, 1], ring[:, 0]))[0]
    ring = np.roll(ring, -start, axis=0)
    if not trimesh.path.util.is_ccw(ring[:, :2]):
        ring = np.concatenate((ring[:1], ring[:0:-1]))
    ring = np.vstack((ring, ring[0]))
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    s = np.arange(64) * arc[-1] / 64
    points = np.column_stack([np.interp(s, arc, c) for c in ring.T])
    top = socket.vertices[:, 2].max()
    hole, outline = sorted(_loops(socket, socket.vertices[:, 2] >= top - 1e-6),
                           key=lambda line: np.ptp(line[:, 0]))
    # First full-width insertion segment starts at the 0.752 mm CAD tier.
    depth = z[np.abs(z - .000752) < 1e-6].mean() - ring[:, 2].max()
    if not .00074 < depth < .00076 or len(hole) != 25 or len(outline) != 449:
        raise ValueError("Unexpected 00015 chamfer or socket top boundary")
    temp = RESOURCE.with_suffix(".tmp.npz")
    np.savez_compressed(temp, edge_points_P=points, hole_xy_F=hole[:, :2], outline_xy_F=outline[:, :2],
                        rim_z_F=top, base_z_F=socket.vertices[:, 2].min(), capture_depth_m=depth)
    temp.replace(RESOURCE)


class HybridReward(AssemblyReward):
    success_reward_weight = 1.
    experiment = HYBRID
    use_engagement_bonus = False
    extra_fields = FIELDS
    require_safe_capture = False
    dense_weight = 1.0

    def __init__(self, *args):
        super().__init__(*args)
        with np.load(RESOURCE) as f:
            self.edge = f["edge_points_P"]
            self.hole, self.outline = Polygon(f["hole_xy_F"]), Polygon(f["outline_xy_F"])
            self.top, self.base, self.capture_depth = map(float, (f["rim_z_F"], f["base_z_F"], f["capture_depth_m"]))

    def reset(self):
        super().reset()
        self.capture_step = self.capture_physics = self.success_step = self.success_physics = -1
        self.was_captured = self.pending_capture = self.pending_success = False

    def classify(self, T_F_P):
        pts = self.edge @ T_F_P[:3, :3].T + T_F_P[:3, 3]
        depth = self.top - pts[:, 2]
        hole = self.hole.contains_points(pts[:, :2])
        phi = self.fixture_nodes(pts)
        # At seating the leading edge can cross the through-hole outlet while its chamfer
        # still occupies the bore. Test the actual outlet at the same XY in that interval.
        outlet = (pts[:, 2] < self.base) & (pts[:, 2] >= self.base - self.capture_depth)
        clearance = phi.copy()
        if outlet.any():
            section = pts[outlet].copy()
            section[:, 2] = self.base + SURFACE_TOL
            clearance[outlet] = self.fixture_nodes(section)
        inside = (hole & (depth > SURFACE_TOL) & (pts[:, 2] >= self.base - self.capture_depth)
                  & (clearance > SURFACE_TOL))
        top_material = self.outline.contains_points(pts[:, :2]) & ~hole
        contact = ~inside & ((phi <= SURFACE_TOL) | (top_material & (abs(depth) <= SURFACE_BAND)))
        return dict(edge_free=int((~(contact | inside)).sum()), edge_contact=int(contact.sum()),
                    edge_inside=int(inside.sum()), edge_min_depth_m=float(depth.min()),
                    captured=bool(inside.all() and depth.min() >= self.capture_depth))

    def substep(self, pose, step, physics, precise, *, failed=False):
        self.edge_state = self.classify(pose)
        captured = self.edge_state["captured"]
        legal = not (self.require_safe_capture and failed)
        if captured and legal and not self.was_captured and self.capture_step < 0:
            self.capture_step, self.capture_physics = step, physics
            self.pending_capture = True
        self.was_captured = captured
        if precise and self.success_step < 0:
            self.success_step, self.success_physics = step, physics
            self.pending_success = True

    def step(self, *args):
        parts = super().step(*args)
        capture, success = float(self.pending_capture), self.success_reward_weight * float(self.pending_success)
        self.pending_capture = self.pending_success = False
        weighted = self.dense_weight * parts["dense_reward"]
        if "dense_reward_weighted" in self.extra_fields:
            parts["dense_reward_weighted"] = weighted
        parts.update(self.edge_state, first_capture_step=self.capture_step, first_capture_physics=self.capture_physics,
                     first_success_step=self.success_step, first_success_physics=self.success_physics,
                     first_capture_reward=capture, success_reward=success,
                     total_reward=weighted + capture + success)
        return parts


class ScaledHybridReward(HybridReward):
    experiment = "hybrid-sdf-sapu-blind-v2"
    dense_weight = 0.01
    require_safe_capture = True
    extra_fields = (*FIELDS, "dense_reward_weighted")


class ProgressReward(ScaledHybridReward):
    """Signed change in the weighted SAPU score since the last physical action."""
    experiment = "progress-sdf-sapu-v1"
    source = "fast-reset-parallel-v1/batched64-v1/round_07.pt"
    extra_fields = (*ScaledHybridReward.extra_fields, "previous_score", "progress_reward")

    def reset(self):
        super().reset()
        self.previous_score = None

    def initialize_score(self, pose):
        geometry = self.geometry(pose)
        if geometry["penetration_m"] > self.cfg.interpen_thresh_m:
            raise ValueError("Initial geometry has no valid SAPU baseline")
        self.previous_score = self.dense_weight * self.apply_sapu(geometry)["dense_reward"]
        return self.previous_score

    def step(self, *args):
        if self.previous_score is None:
            raise RuntimeError("Missing pre-action geometric score")
        parts = super().step(*args)
        score = parts["dense_reward_weighted"]
        delta = score - self.previous_score
        parts.update(previous_score=self.previous_score, progress_reward=delta,
                     total_reward=delta + parts["first_capture_reward"] + parts["success_reward"])
        self.previous_score = score
        return parts


class PoseProgressReward(ProgressReward):
    """Add the change of componentwise Huber assembly cost on a valid physical edge."""
    extra_fields = (*ProgressReward.extra_fields, *POSE_FIELDS, "pose_progress_blocked")

    def reset(self):
        super().reset()
        self.previous_cost = None
        self.previous_high = False

    def initialize_score(self, pose):
        score = super().initialize_score(pose)  # also rejects a high-penetration handoff
        self.previous_cost = assembly_cost(self.inv_goal @ pose)
        return score

    def step(self, pose, *args):
        parts = super().step(pose, *args)
        current = assembly_cost(self.inv_goal @ pose)
        high = parts["penetration_m"] > self.cfg.interpen_thresh_m
        bonus = pose_progress(self.previous_cost, current, self.previous_high or high)
        parts.update(zip(POSE_FIELDS, map(float, bonus)))
        parts["pose_progress_blocked"] = self.previous_high or high
        parts["total_reward"] += float(bonus.sum())
        self.previous_cost, self.previous_high = current, high
        return parts


class Success10Reward(PoseProgressReward):
    success_reward_weight = 10.
    extra_fields = (*PoseProgressReward.extra_fields, "success_event")

    def step(self, *args):
        event = bool(self.pending_success)
        parts = super().step(*args)
        assert parts["success_reward"] == self.success_reward_weight * event
        return dict(parts, success_event=event)


def joint_alignment_errors(target_relative):
    from scipy.spatial.transform import Rotation
    pos = target_relative[..., :3, 3]
    return (pos[..., 2], np.linalg.norm(pos[..., :2], axis=-1),
            Rotation.from_matrix(target_relative[..., :3, :3]).magnitude())


def in_joint_alignment(z, xy, angle):
    return (-.00020 < z) & (z < .00080) & (xy < .00018) & (angle < np.deg2rad(.30))


class AlignmentReward(Success10Reward):
    """Five safe ticks qualify; commit the event only after the action clears safety."""
    extra_fields = (*Success10Reward.extra_fields, "first_joint_alignment_reward", "initial_aligned",
                    "alignment_ticks", "alignment_step", "alignment_physics", "alignment_z_m",
                    "alignment_xy_m", "alignment_angle_rad", "left_alignment", "alignment_tick_mask")

    def initialize_score(self, pose):
        score = super().initialize_score(pose)
        self.initial_aligned = bool(in_joint_alignment(*joint_alignment_errors(self.inv_goal @ pose)))
        self.alignment_step = 0 if self.initial_aligned else -1
        self.alignment_physics = -1
        self.ticks = self.tick_mask = 0
        self.pending = None
        self.event_errors = (0., 0., 0.)
        self.left = False
        return score

    def alignment_tick(self, errors, physics, safe):
        inside = bool(in_joint_alignment(*errors))
        self.tick_mask = self.tick_mask * 2 + int(inside and safe)
        self.ticks = min(5, self.ticks + 1) if inside and safe else 0
        if self.ticks == 5 and self.alignment_step < 0 and self.pending is None:
            self.pending = physics, tuple(map(float, errors))
        if (self.alignment_step > 0 or self.pending is not None) and not inside:
            self.left = True

    def commit_alignment(self, step, failed):
        event = self.pending is not None and not failed
        if event:
            self.alignment_step = step
            self.alignment_physics, self.event_errors = self.pending
        self.pending = None
        return event

    def step(self, pose, world_fixture, step, failed):
        parts = super().step(pose, world_fixture, step, failed)
        event = self.commit_alignment(step, failed)
        parts.update(first_joint_alignment_reward=float(event), initial_aligned=self.initial_aligned,
                     alignment_ticks=self.ticks, alignment_tick_mask=self.tick_mask,
                     alignment_step=self.alignment_step, alignment_physics=self.alignment_physics,
                     alignment_z_m=self.event_errors[0], alignment_xy_m=self.event_errors[1],
                     alignment_angle_rad=self.event_errors[2], left_alignment=self.left and self.alignment_step > 0)
        self.tick_mask = 0
        parts["total_reward"] += float(event)
        return parts
