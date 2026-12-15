"""One physical FR3/00015 environment. IK prepares a grasp; policy steps use effort control."""

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

from .infra_timing import region

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from isaaclab.controllers import (
    OperationalSpaceController,
    OperationalSpaceControllerCfg,
)
from isaaclab.utils.math import (
    combine_frame_transforms,
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_box_minus,
    quat_box_plus,
    quat_error_magnitude,
    subtract_frame_transforms,
)

from .bridge_00015 import bridge_group, bridge_target
from .fr3 import ARM, reset_robot, tcp_jacobian_w
from .grasp_00015 import GRIP_Z, PAD_SIZE, demonstrate
from .sdf_00015 import FixtureSDF
from .reward_00015 import AssemblyReward, EXPERIMENT
from .sequence_capture import ACTION_M, ACTION_RAD, STRIDE
from .ws_observation import _matrix
from .xense import LINKS

CACHE = Path.home() / ".cache/pose_while_inserting/joint-ppo"


@dataclass(frozen=True)
class Task:
    stiffness: tuple = (2200.0, 2200.0, 2200.0, 45.0, 45.0, 45.0)
    damping: tuple = (95.0, 95.0, 95.0, 3.0, 3.0, 3.0)
    net_limit_N: float = 4.
    normal_limit_N: float = 6.
    grip_limit_m: float = 0.0006
    grip_limit_rad: float = math.radians(2)
    carry_m: float = 0.00010
    carry_rad: float = math.radians(0.10)
    leak_m: float = 0.0015
    leak_rad: float = math.radians(1.0)
    sdf_reward_scale: float = 10.0
    sdf_log_floor_m: float = 1e-6
    interpen_thresh_m: float = 0.001
    num_keypoints: int = 4
    keypoint_scale: float = 0.5
    close_error_thresh: float = 0.15
    success_height_thresh: float = 0.003
    engagement_bonus: float = 10.
    socket_base_height: float = 0.003
    rim_offset_m: float = 0.00510
    rim_z_m: float = 0.025384
    rim_touch_N: tuple = (0.05, 0.50)
    near_xy_m: float = .0005
    near_rot_rad: float = math.radians(1)
    near_gap_m: float = .001
    fast_grip_limit: int = 48
    fast_settle_limit: int = 38
    fast_window: int = 6
    fast_gap_tol_m: float = .00012
    horizon: int = 256
    evaluation_seeds: tuple = (65201, 65202, 65203, 65204)


def reference_profile():
    return dict(input_version="controller-carry-v1", execution_mode="bounded-reference",
                solver="PGS", arm_iterations=[32, 16], jacobian="hand_com_to_tcp",
                payload="sim_mass_live_world_com_after_handoff",
                carry_m=Task.carry_m, carry_rad=Task.carry_rad)


def vec(pq):
    return torch.cat(pq, dim=1)[0].detach().cpu().numpy().copy()


class RimResetFailure(RuntimeError):
    """The pre-policy motion did not establish an admissible entry contact."""


class AssemblyEnv:
    action_profile = "tcp-centric"

    def __init__(self, app, ctx, robot, socket, plug, faces, obs, *, stabilized=True, entry_reset=True, hybrid=False, scaled_hybrid=False, near_hole=False, progress_reward=False, reward_profile='sdf-progress', execution_mode='nominal', log_force_only=False, reset_distribution='original'):
        self.reset_distribution = reset_distribution
        self.log_force_only = log_force_only
        self.execution_mode = execution_mode
        self.execution_probe = None
        self.effort_trace = None
        self.trace_rim_load = False
        self.kinematic_snapshot = None
        self.zero_hold_factor = None
        self.reward_profile = reward_profile
        self.inserted_at_horizon = reward_profile == "inserted-at-horizon"
        self.progress_reward = progress_reward
        self.fast_reset = False
        self.success_terminal = False
        self.reference_policy = False
        self.unified_com = False
        self.trace = None
        self.combine_contact_reads = True
        self.entry_reset = entry_reset
        from .candidate_00015 import cad_triangles

        plug_cad = cad_triangles("plug")
        if entry_reset:
            self.plug_vertices = robot.data.joint_pos.new_tensor(plug_cad[0])
        self.stabilized = stabilized
        self.probe_rows = None
        self.app, self.ctx, self.robot, self.socket, self.plug = app, ctx, robot, socket, plug
        self.faces, self.obs = faces, obs
        self.cfg = Task()
        self.near_hole = near_hole
        if near_hole:
            self.cfg = replace(self.cfg, evaluation_seeds=(66201, 66202, 66203, 66204))
        self.hybrid = hybrid
        reward_type = AssemblyReward
        if hybrid:
            from .blind_00015 import HybridReward, ScaledHybridReward
            reward_type = ScaledHybridReward if scaled_hybrid else HybridReward
        if progress_reward:
            from .blind_00015 import ProgressReward, PoseProgressReward, Success10Reward, AlignmentReward
            reward_type = {"sdf-progress": ProgressReward, "pose-progress": PoseProgressReward, "pose-progress-success10": Success10Reward, "joint-alignment": AlignmentReward, "inserted-at-horizon": AlignmentReward}[reward_profile]
        self.reward = reward_type(plug_cad, cad_triangles('socket'), robot.device, self.cfg)
        self.experiment = "near-hole-reset-v1" if near_hole else self.reward.experiment
        self.sdf = FixtureSDF(self.reward.fixture_nodes)
        self.arm = robot.find_joints(ARM, preserve_order=True)[0]
        self.hand = robot.find_bodies("fr3_hand")[0][0]
        self.grip_P = robot.data.joint_pos.new_tensor([[0.0, 0.0, GRIP_Z]])
        self.parked = plug.data.default_root_state.clone()
        self.k = robot.data.joint_stiffness[:, self.arm].clone()
        self.b = robot.data.joint_damping[:, self.arm].clone()
        self.fixture = (socket.data.root_link_pos_w.clone(), socket.data.root_link_quat_w.clone())
        self.T_W_F = _matrix(*self.fixture).numpy()
        kp = np.array(self.cfg.stiffness)
        cfg = OperationalSpaceControllerCfg(
            target_types=["pose_abs"],
            motion_stiffness_task=self.cfg.stiffness,
            motion_damping_ratio_task=tuple(self.cfg.damping / (2 * np.sqrt(kp))),
            gravity_compensation=True,
        )
        self.osc = OperationalSpaceController(cfg, 1, robot.device)
        filters = [socket.root_physx_view.link_paths[0][0]]
        paths = [
            plug.root_physx_view.prim_paths[0],
            *[f"{robot.cfg.prim_path}/{n}" for n in (*LINKS, "fr3_hand")],
        ]
        self.views = [
            ctx.physics_sim_view.create_rigid_contact_view(
                p, filter_patterns=filters, max_contact_data_count=128
            )
            for p in paths
        ]
        CACHE.mkdir(parents=True, exist_ok=True)

    def run(self, episode, ctx, robot, socket, plug, obs, tcp_pose, relative, drive, sample, contacts):
        # Handoff from the existing placement, closure and verified hold prelude.
        self.tcp, self.relative, self.sample, self.contacts = tcp_pose, relative, sample, contacts

    def enable_reference_policy(self):
        from pxr import PhysxSchema
        api = PhysxSchema.PhysxArticulationAPI(self.ctx.stage.GetPrimAtPath(self.robot.cfg.prim_path))
        iterations = [api.GetSolverPositionIterationCountAttr().Get(),
                      api.GetSolverVelocityIterationCountAttr().Get()]
        if (self.ctx.get_physics_context().get_solver_type() != "PGS" or iterations != [32, 16]
                or self.execution_mode != "bounded-reference"):
            raise ValueError(f"Unexpected bounded-reference execution settings for {self.robot.cfg.prim_path}")
        self.reference_policy = self.unified_com = True

    def close(self):
        # The grasp callbacks capture this environment and live PhysX views.
        # Release them while the stage and its physics backend are still alive.
        self.tcp = self.relative = self.sample = self.contacts = None
        self.views.clear()

    @staticmethod
    def grasp_placement(rng, x_mm=0):
        # Preserve the original three RNG draws before near-hole sampling.
        x = rng.uniform(-0.09, 0.09) * 0.001
        z = 0.007 + rng.uniform(-0.18, 0.18) * 0.001
        angle = math.radians(rng.uniform(-0.08, 0.08))
        return (x + x_mm * 0.001, 0.0, z), angle

    def reset(self, seed):
        self.force_stats = dict(first_net_tick=None, first_normal_tick=None, first_force_action=None,
                                first_force_tick=None, force_returned=False, force_axial_mm=None,
                                after_force_deepest_mm=None, after_force_net_mm=None,
                                max_grip_mm=0., max_inhand_deg=0.)
        self.easy_reset = self.reset_distribution in ('success_neighborhood', 'bridge')
        self.success_diagnostics = {}
        self.goal_reset = self.easy_reset or self.reset_distribution == 'near_goal' or (
            self.reset_distribution == 'mixed' and np.random.default_rng([seed, 32971]).random() < .8)
        self.reset_source = ('success_neighborhood' if self.easy_reset else 'near_goal') if self.goal_reset else 'original_near_hole'
        if self.reset_distribution == "bridge":
            self.reset_source = bridge_group(seed)
        self.reset_seed = seed
        self.reset_tick = self.ctx.current_time_step_index
        self.reset_clock = perf_counter()
        if self.fast_reset:
            self.boundary = dict(reset_source=self.reset_source)
            self.near_sample = {}
        self.first_precise_step = None
        self.in_prelude = True
        self.reward.reset()
        r = self.robot
        rng = np.random.default_rng(seed)
        x_mm = getattr(self, "grasp_x_offset_mm", None)
        self.placements = [self.grasp_placement(rng, x_mm or 0)]
        if x_mm is not None:
            self.grasp_record = dict(offset_mm=x_mm, placement=self.placements[0])
        r.write_joint_stiffness_to_sim(self.k, joint_ids=self.arm)
        r.write_joint_damping_to_sim(self.b, joint_ids=self.arm)
        self.plug.data.default_root_state.copy_(self.parked)
        reset_robot(r, self.plug, r.data.default_joint_pos, r.data.default_joint_vel)
        self.ctx.forward()
        with region("gravity_grasp"):
            demonstrate(
                self.app,
                self.ctx,
                r,
                self.socket,
                self.plug,
                120,
                self.faces,
                observation=self.obs,
                sequence=self,
                episode=0,
            )
        if self.probe_rows is not None:
            self.probe_rows.append(self.probe_state("ik_end", self.measured()))
        r.write_joint_stiffness_to_sim(torch.zeros_like(self.k), joint_ids=self.arm)
        r.write_joint_damping_to_sim(torch.zeros_like(self.b), joint_ids=self.arm)
        view = r.root_physx_view
        assert (
            not view.get_dof_stiffnesses()[0, self.arm].any()
            and not view.get_dof_dampings()[0, self.arm].any()
        )
        self.osc.reset()
        self.desired = tuple(x.clone() for x in self.measured())
        self.initial_grasp = tuple(x.clone() for x in self.relative())
        self.initial_point = self.initial_grasp[0] + quat_apply(self.initial_grasp[1], self.grip_P)
        if x_mm is not None:
            self.grasp_record.update(stable_hand=torch.cat(self.initial_grasp, 1)[0].tolist(),
                                     stable_point_mm=(1000 * self.initial_point[0]).tolist())
        self.previous = np.zeros(6, np.float32)
        self.settled = 0
        self.count = 0
        self.last_distance = self.distance()[0]
        if self.entry_reset:
            if self.near_hole:
                with region("near_hole"):
                    self.prepare_near_hole(rng)
            else:
                self.prepare_rim_contact()
            self.desired = tuple(x.clone() for x in self.measured())
            self.previous.fill(0)
            self.count = self.settled = 0
            self.last_distance = self.distance()[0]
            self.initial_grasp = tuple(x.clone() for x in self.relative())
            self.initial_point = self.initial_grasp[0] + quat_apply(self.initial_grasp[1], self.grip_P)
        with region("first_rgb"):
            observation = self.observe()
        if self.entry_reset:
            self.boundary = (self.validate_near_boundary(observation) if self.near_hole
                             else self.validate_rim_boundary(observation))
        if self.hybrid:
            pose = subtract_frame_transforms(*self.fixture, self.plug.data.root_link_pos_w, self.plug.data.root_link_quat_w)
            self.reward.edge_state = self.reward.classify(_matrix(*pose).numpy())
            if self.inserted_at_horizon:
                self.boundary["initial_inserted"] = self.reward.engagement(_matrix(*pose).numpy(), self.T_W_F)["inserted"]
                if self.boundary["initial_inserted"]:
                    raise RimResetFailure("Original near-hole handoff already inserted")
            self.reward.was_captured = self.reward.edge_state["captured"]
            if x_mm is not None:
                self.boundary.update(self.grasp_record, handoff_point_mm=(1000 * self.initial_point[0]).tolist())
            self.boundary.update(reset_source=self.reset_source, initial_captured=self.reward.was_captured)
            if self.goal_reset:
                if not self.reward.was_captured:
                    raise RimResetFailure("near-goal handoff outside capture region")
                self.reward.capture_step = 0
                self.reward.capture_physics = self.ctx.current_time_step_index
                assert not self.reward.pending_capture and self.reward.success_step < 0
            elif self.reward.was_captured:
                raise RimResetFailure("Rim reset already satisfies capture")
        if self.progress_reward:
            try:
                self.boundary["initial_score"] = self.reward.initialize_score(_matrix(*pose).numpy())
            except ValueError as exc:
                raise RimResetFailure(str(exc)) from exc
        if self.entry_reset:
            self.boundary['execution_mode'] = self.execution_mode
        self.start_physics_step = self.ctx.current_time_step_index
        if self.reference_policy:
            mass = self.plug.root_physx_view.get_masses().item()
            self.support_force_W = -mass * self.desired[0].new_tensor([self.ctx.cfg.gravity])
        self.in_prelude = False
        if self.fast_reset:
            self.boundary["physical_reset_s"] = perf_counter()-self.reset_clock
        return observation

    def near_geometry(self):
        pos, quat = subtract_frame_transforms(*self.fixture, self.plug.data.root_link_pos_w,
                                              self.plug.data.root_link_quat_w)
        transform = _matrix(pos, quat).numpy().astype(float)
        gap = transform[2, 3] + (self.plug_vertices @ matrix_from_quat(quat)[0, 2]).min().item() - self.reward.top
        rot = Rotation.from_matrix(transform[:3, :3] @ self.reward.goal[:3, :3].T).as_rotvec()
        return transform, gap, rot

    def prepare_near_hole(self, rng):
        cfg = self.cfg
        if self.easy_reset:
            target, h, xy, rv = bridge_target(rng, self.reward.goal, self.reset_source)
            self.near_sample = dict(sample_h_mm=1000*h, sample_xy_mm=(1000*xy).tolist(),
                                    sample_rotvec_rad=rv.tolist())
            if self.fixture_clearance(target) < -.00005:
                raise RimResetFailure("success neighborhood CAD penetration before placement")
            return self.place_fast(target)
        if self.goal_reset:
            return self.prepare_near_goal(rng)
        goal = self.reward.goal
        xy = rng.uniform(-cfg.near_xy_m, cfg.near_xy_m, 2)
        rv = rng.uniform(-cfg.near_rot_rad, cfg.near_rot_rad, 3)
        target = goal.copy()
        target[:2, 3] += xy
        target[:3, :3] = Rotation.from_rotvec(rv).as_matrix() @ goal[:3, :3]
        bottom = (self.plug_vertices @ self.plug_vertices.new_tensor(target[2, :3])).min().item()
        target[2, 3] = self.reward.top + cfg.near_gap_m - bottom
        self.near_sample = dict(sample_xy_mm=(1000 * xy).tolist(), sample_rotvec_rad=rv.tolist())
        if self.fast_reset:
            return self.place_fast(target)
        stable = 0
        bias = np.zeros(6)
        for _ in range(240):
            current, gap, rot = self.near_geometry()
            tcp = _matrix(*self.measured()).numpy()
            delta = target @ np.linalg.inv(current)
            dp = (delta[:3, :3] @ tcp[:3, 3] + delta[:3, 3]) - tcp[:3, 3]
            dr = Rotation.from_matrix(delta[:3, :3]).as_rotvec()
            offset = current[:2, 3] - goal[:2, 3]
            close = (max(abs(offset - xy)) < .000012 and max(abs(offset)) <= cfg.near_xy_m
                     and max(abs(rot - rv)) < math.radians(.02) and max(abs(rot)) <= cfg.near_rot_rad
                     and abs(gap - cfg.near_gap_m) < .00002)
            stable = stable + 1 if close else 0
            if stable >= 5:
                return
            # Prelude only: feedback on the held body, with the same bounded OSC actions as step().
            commanded = _matrix(*self.desired).numpy()
            # Servo the accumulated setpoint to an absolute TCP goal. A slow integral
            # corrects the static offset of the held load without winding up on motion.
            bias += .015 * np.r_[dp, dr]
            bias = np.clip(bias, -np.r_[[.0008]*3, [.008]*3], np.r_[[.0008]*3, [.008]*3])
            target_tcp = delta @ tcp
            linear = target_tcp[:3, 3] - commanded[:3, 3] + bias[:3]
            angular = Rotation.from_matrix(target_tcp[:3, :3] @ commanded[:3, :3].T).as_rotvec() + bias[3:]
            action = np.r_[np.clip(.5 * linear, -.00010, .00010) / ACTION_M,
                           np.clip(.5 * angular, -.0008, .0008) / ACTION_RAD]
            substeps = STRIDE
            # Align only the first approach command; subsequent full five-tick commands
            # share a policy clock while each clone keeps its own settling criterion.
            if getattr(self.ctx, "align_policy_ticks", False):
                substeps = -self.ctx.current_time_step_index % STRIDE or STRIDE
            _, _, term, _, info = self.step(action, image=False, substeps=substeps)
            if term:
                raise RimResetFailure(f"Near-hole preparation stopped: {info}")
        raise RimResetFailure(f"Near-hole handoff did not settle: {offset=}, {gap=}, {rot=}")

    def fixture_clearance(self, transform):
        xyz = self.plug_vertices.cpu().numpy() @ transform[:3, :3].T + transform[:3, 3]
        return float(self.reward.fixture_nodes(xyz).min())

    def prepare_near_goal(self, rng):
        target = self.reward.goal.copy()
        target[2, 3] += rng.uniform(.001, .002)
        phi = rng.uniform(-math.pi, math.pi)
        side = np.array([math.cos(phi), math.sin(phi)])
        rv = rng.uniform(-math.radians(.08), math.radians(.08), 3)
        if self.success_terminal:
            # Specialist only: a symmetric tilt spanning the precise angular tolerance.
            rv *= rng.uniform(math.radians(.35), math.radians(.50)) / np.linalg.norm(rv)
        vertices = self.plug_vertices.detach().cpu().numpy()
        def clearance(xy):
            return self.reward.fixture_nodes(rotated + np.r_[xy, target[2, 3]]).min()
        for factor in (1., .5, .25, 0.):
            target[:3, :3] = Rotation.from_rotvec(factor * rv).as_matrix() @ self.reward.goal[:3, :3]
            rotated = vertices @ target[:3, :3].T
            if clearance(np.zeros(2)) > .00001:
                break
        else:
            raise RimResetFailure("No free near-goal CAD pose at sampled depth")
        lo, hi = 0., .001
        if clearance(side * hi) > 0.:
            raise RimResetFailure("Sidewall outside near-goal search interval")
        for _ in range(12):
            mid = (lo + hi) / 2
            if clearance(side * mid) > .00001:
                lo = mid
            else:
                hi = mid
        target[:2, 3] += lo * side
        self.near_sample = dict(sample_h_mm=1000*target[2,3], sample_xy_mm=(1000*target[:2,3]).tolist(),
                                sample_rotvec_rad=(factor*rv).tolist())
        self.place_fast(target)
        # Move from the free CAD side with the existing prelude OSC. Hold the setpoint
        # once loaded and require actual support for five consecutive physics ticks.
        load = 0.
        good = 0
        for _ in range(150):
            action = np.zeros(6)
            if load < .05 or load > .5:
                action[:2] = side * (.000004 if load < .05 else -.000004) / ACTION_M
            _, _, ended, _, info = self.step(action, image=False, substeps=1)
            load = info['lip_N']
            if ended:
                raise RimResetFailure(f"near-goal seating: {info['reason']} at {load:.3f} N")
            good = good + 1 if .05 <= load <= .5 else 0
            if good >= 5 and self.ctx.current_time_step_index % STRIDE == 0:
                return
        raise RimResetFailure(f"near-goal seating did not hold light contact: {load:.3f} N")

    def place_fast(self, target):
        # Reset-only IK. Retain the measured grasp and reconstruct the plug from actual FK.
        from isaaclab.utils.math import quat_from_matrix

        robot, plug = self.robot, self.plug
        target = robot.data.joint_pos.new_tensor(target)
        grip = tuple(v.clone() for v in self.relative())
        world_goal = combine_frame_transforms(
            *self.fixture, target[None, :3, 3], quat_from_matrix(target[None, :3, :3])
        )
        desired = _matrix(*world_goal) @ torch.linalg.inv(_matrix(*grip))
        desired = desired.to(robot.device, dtype=target.dtype)
        goal, orient = desired[None, :3, 3], quat_from_matrix(desired[None, :3, :3])
        dt = self.ctx.get_physics_dt()
        for _ in range(8):
            p, q = self.tcp()
            err = torch.cat((goal - p, quat_box_minus(orient, q)), 1)
            if err[:, :3].norm() < 1e-5 and err[:, 3:].norm() < 0.0002:
                break
            jac = tcp_jacobian_w(robot, self.hand, self.arm, p, com=self.unified_com)
            dq = jac.mT @ torch.linalg.solve(
                jac @ jac.mT + 0.0001 * torch.eye(6, device=robot.device),
                err[:, :, None],
            )
            joints = robot.data.joint_pos[:, self.arm] + dq.squeeze(-1)
            robot.write_joint_state_to_sim(
                joints, torch.zeros_like(joints), joint_ids=self.arm
            )
            robot.set_joint_position_target(joints, joint_ids=self.arm)
            self.ctx.forward()
            robot.update(dt)
        p, q = self.tcp()
        if (goal - p).norm() > 0.00005 or quat_error_magnitude(
            orient, q
        ).item() > 0.001:
            raise RimResetFailure("reset IK missed target")
        pp, pq = combine_frame_transforms(p, q, *grip)
        plug.write_root_pose_to_sim(torch.cat((pp, pq), 1))
        plug.write_root_velocity_to_sim(torch.zeros_like(plug.data.root_vel_w))
        self.desired = tuple(v.clone() for v in self.measured())
        self.osc.reset()
        good = 0
        prior = (pp.clone(), pq.clone())
        for _ in range(self.cfg.fast_settle_limit):
            self._effort()
            gp, gq = self.relative()
            now = (plug.data.root_link_pos_w, plug.data.root_link_quat_w)
            steady = (
                (gp - grip[0]).norm() < 0.00015
                and quat_error_magnitude(gq, grip[1]).item() < 0.008
                and (now[0] - prior[0]).norm() / dt < 0.006
                and quat_error_magnitude(now[1], prior[1]).item() / dt < 0.12
            )
            prior = tuple(v.clone() for v in now)
            good = good + 1 if steady else 0
            if (
                good >= self.cfg.fast_window
                and self.ctx.current_time_step_index % STRIDE == 0
            ):
                return
        raise RimResetFailure("grasp drift or speed after reset IK")

    def validate_near_boundary(self, obs):
        snap = self.contact_snapshot()
        pose, gap, rot = self.near_geometry()
        offset = pose[:2, 3] - self.reward.goal[:2, 3]
        snap.update(
            self.near_sample,
            xy_mm=(1000 * offset).tolist(),
            rotvec_deg=np.rad2deg(rot).tolist(),
            clearance_to_rim_mm=1000 * gap,
        )
        if self.fast_reset:
            self.boundary = snap
        if not (
            np.isfinite(pose).all()
            and (self.goal_reset or (np.max(abs(offset)) <= self.cfg.near_xy_m
                 and np.max(abs(rot)) <= self.cfg.near_rot_rad and abs(gap - self.cfg.near_gap_m)
                 < (self.cfg.fast_gap_tol_m if self.fast_reset else 0.00002)))
            and min(snap["finger_pair_normal_N"]) > 0.05
            and obs["reset"]
            and snap["step"] == int(obs["physics_step"])
            and self.count == 0
            and not self.previous.any()
            and self.first_precise_step is None
        ):
            raise RimResetFailure(
                f"Invalid near-hole first frame: {snap}, {gap=}, {rot=}"
            )
        if self.easy_reset:
            h = pose[2, 3] - self.reward.goal[2, 3]
            xy, angle = np.linalg.norm(offset), np.linalg.norm(rot)
            if self.reset_distribution == "bridge":
                if xy >= .00015:
                    actual = "combined" if angle >= math.radians(.25) else "lateral"
                else:
                    actual = "rotation" if angle >= math.radians(.25) else "success_neighborhood"
                snap.update(requested_group=self.reset_source, actual_group=actual)
                if actual != self.reset_source:
                    raise RimResetFailure(f"bridge category mismatch: wanted {self.reset_source}, measured {actual}")
            bounds = (.00030 <= h <= .00060 and xy <= .00008 and angle <= math.radians(.10)
                      if self.reset_source == "success_neighborhood" else
                      .00030 <= h <= .00070 and xy <= .00029 and angle <= math.radians(.46))
            if not (bounds
                    and snap["socket_resultant_N"] <= self.cfg.net_limit_N
                    and snap["socket_normal_load_N"] <= self.cfg.normal_limit_N
                    and self.fixture_clearance(pose) >= -.00005):
                raise RimResetFailure(f"success neighborhood handoff outside bounds: {snap}")
        if self.fast_reset:
            if self.reset_source == 'near_goal':
                allowed_contact = (.05 <= snap["socket_normal_load_N"] <= .5 and .001 <= pose[2, 3] <= .002
                                   and self.fixture_clearance(pose) > -.00005)
            else:
                allowed_contact = self.easy_reset or snap["socket_normal_load_N"] <= .0001
            if not allowed_contact or any(
                v.get_contact_force_matrix(self.ctx.get_physics_dt()).norm() > .0001 for v in self.views[1:]
            ):
                raise RimResetFailure(f"invalid fixture contact or pose after placement: z={pose[2,3]:.6f} load={snap['socket_normal_load_N']:.4f}")
            pad_mm = np.array([PAD_SIZE[0] * 500 + 0.1, PAD_SIZE[1] * 500 + 0.1, 0.65])
            if any(
                not pts or not np.all(np.abs(pts) <= pad_mm)
                for pts in snap["finger_points_pad_mm"]
            ):
                raise RimResetFailure("loaded contact outside tactile patch at handoff")
        return snap

    def prepare_rim_contact(self):
        # Preserve the held plug orientation. Translate only while clearing the face,
        # then approach the +X lip along fixture -Z without moving either rigid body by state writes.
        for axis, waypoint in ((2, 0.028), (0, self.cfg.rim_offset_m)):
            for _ in range(100):
                pos, _ = subtract_frame_transforms(
                    *self.fixture, self.plug.data.root_link_pos_w, self.plug.data.root_link_quat_w
                )
                error = waypoint - pos[0, axis].item()
                if abs(error) < 0.00005:
                    break
                action = np.zeros(6, np.float32)
                action[axis] = np.clip(0.2 * error, -0.00016, 0.00016) / ACTION_M
                _, _, term, _, info = self.step(action, image=False)
                if term or info["lip_N"] > 1e-4 or (axis == 0 and info["axial_mm"] < 27.5):
                    raise RimResetFailure(f"Unexpected state moving above the rim: {info}")
            else:
                raise RimResetFailure(f"Reset waypoint axis {axis}, residual {1000 * error:.3f} mm")
        low, high = self.cfg.rim_touch_N
        load = 0.0
        held = 0
        dt = self.ctx.get_physics_dt()
        for _ in range(math.ceil(0.006 / (0.001 * dt))):
            # Stop the descent on contact. Back off a single small increment if overloaded
            # within the light-touch band controller; the existing task protections remain live.
            a = np.zeros(6, np.float32)
            a[2] = (-0.001 if load < low else 0.001 if load > high else 0.0) * dt / ACTION_M
            _, _, term, _, info = self.step(a, image=False, substeps=1)
            load = info["lip_N"]
            if term or info["axial_mm"] < 1000 * self.cfg.rim_z_m - 0.15:
                raise RimResetFailure(f"Failed to establish contact on the top lip: {info}")
            held = held + 1 if low <= load <= high else 0
            if held >= STRIDE:
                return
        raise RimResetFailure(f"Could not sustain light rim contact: {info}")

    def validate_rim_boundary(self, obs):
        snap = self.contact_snapshot()
        p = np.asarray(snap["socket_point_F_mm"])
        zrim = 1000 * self.cfg.rim_z_m
        pp, pq = subtract_frame_transforms(
            *self.fixture, self.plug.data.root_link_pos_w, self.plug.data.root_link_quat_w
        )
        # Project the actual CAD vertices onto fixture Z including the retained tilt.
        tip_mm = 1000 * (pp[0, 2] + (self.plug_vertices @ matrix_from_quat(pq)[0, 2]).min().item()).item()
        snap.update(tip_z_F_mm=tip_mm, clearance_to_rim_mm=tip_mm - zrim)
        if not (
            tip_mm >= zrim - 0.05
            and len(p)
            and np.all(np.asarray(snap["socket_normal_F"])[:, 2] > 0.9)
            and np.all(abs(p[:, 2] - zrim) < 0.50)
            and np.all(p[:, 0] > 6.8)
            and abs(snap["plug_pos_F_mm"][0] - 1000 * self.cfg.rim_offset_m) < 0.25
            and snap["angle_deg"] > 0.25
            and min(snap["finger_pair_normal_N"]) > 0.05
            and self.cfg.rim_touch_N[0] <= snap["socket_normal_load_N"] <= self.cfg.rim_touch_N[1]
            and snap["step"] == int(obs["physics_step"])
            and obs["reset"]
            and not self.previous.any()
        ):
            raise RimResetFailure(f"Invalid first policy frame: {snap}")
        return snap

    def measured(self):
        return subtract_frame_transforms(*self.fixture, *self.tcp())

    def observe(self):
        tic = perf_counter()
        im, q = self.sample()
        sense = (perf_counter() - tic) * 1000
        tcp = self.measured()
        pose = self.relative()
        F, P = _matrix(*tcp), _matrix(*pose)
        extra = {}
        if self.reward_profile in ("pose-progress-success10", "joint-alignment", "inserted-at-horizon"):
            from .critic_study import critic_context
            extra["critic_context"] = critic_context(self.reward.inv_goal @ F.numpy() @ P.numpy(), self.settled, self.count)
        return dict(**extra,
            **({"reference_error": self.reference_observation(*tcp)} if self.reference_policy else {}),
            **({"settled_ticks": self.settled} if self.success_terminal else {}),
            sense_ms=sense,
            rgb=im["rgb"],
            valid=im["valid"],
            available=im["valid"].any(axis=(1, 2)),
            reference_m=im["reference_m"],
            joint_position_m=im["joint_position_m"],
            opening_m=im["joint_opening_m"],
            physics_step=im["physics_step"],
            arm_q=q.cpu().numpy().copy(),
            arm_dq=self.robot.data.joint_vel[0, self.arm].cpu().numpy().copy(),
            tcp_in_fixture=vec(tcp),
            previous_action=self.previous.copy(),
            reset=self.count == 0,
            label_T_F_TCP=F.numpy(),
            label_pose=vec(pose),
            label_sdf_m=self.sdf.true_distances(F @ P).numpy(),
        )

    def distance(self):
        p, q = subtract_frame_transforms(
            *self.fixture, self.plug.data.root_link_pos_w, self.plug.data.root_link_quat_w
        )
        angle = 2 * torch.atan2(q[:, 1:].norm(), q[:, 0].abs()).item()
        return math.hypot(p.norm().item(), GRIP_Z * angle), p[0, 2].item(), p[0, :2].norm().item(), angle

    def _effort(self):
        r = self.robot
        arm = self.arm
        rv = r.root_physx_view
        p, q = self.tcp()
        base = (r.data.root_link_pos_w, r.data.root_link_quat_w)
        tcp_b = torch.cat(subtract_frame_transforms(*base, p, q), 1)
        target_b = torch.cat(
            subtract_frame_transforms(*base, *combine_frame_transforms(*self.fixture, *self.desired)), 1
        )
        self.osc.set_command(target_b)
        J = tcp_jacobian_w(r, self.hand, arm, p, com=self.unified_com or self.zero_hold_factor == 'payload')
        R = matrix_from_quat(base[1]).transpose(1, 2)
        J = torch.cat((R @ J[:, :3], R @ J[:, 3:]), 1)
        joint_velocity = (J @ r.data.joint_vel[:, arm, None]).squeeze(-1)
        velocity = joint_velocity
        if self.zero_hold_factor == 'velocity-fd':
            previous = self.velocity_prior_B
            velocity = torch.cat((tcp_b[:, :3] - previous[:, :3],
                                  quat_box_minus(tcp_b[:, 3:], previous[:, 3:])), 1) / self.ctx.get_physics_dt()
            self.velocity_prior_B = tcp_b.detach().clone()
        gravity = rv.get_gravity_compensation_forces()[:, arm]
        tau = self.osc.compute(
            J,
            current_ee_pose_b=tcp_b,
            current_ee_vel_b=velocity,
            gravity=gravity,
        )
        if self.stabilized:
            # Implicit Euler of the same TCP spring/damper over one physics tick.
            # Evaluate the wrench at v_next and e - dt*v_next, retaining one gravity term.
            dt = self.ctx.get_physics_dt()
            mass = rv.get_generalized_mass_matrices()[:, arm][:, :, arm]
            k = J.new_tensor(self.cfg.stiffness)
            b = J.new_tensor(self.cfg.damping)
            implicit_mass = mass + J.mT @ ((dt * b + dt**2 * k)[:, None] * J)
            rhs = (tau - gravity).unsqueeze(-1) - dt * J.mT @ (k * velocity).unsqueeze(-1)
            tau = gravity + (mass @ torch.linalg.solve(implicit_mass, rhs)).squeeze(-1)
        if self.zero_hold_factor == 'payload' or (self.reference_policy and not self.in_prelude):
            # Independent rigid-body load applied at its measured COM, expressed at TCP in B.
            force_B = (R @ self.support_force_W[:, :, None]).squeeze(-1)
            lever_B = (R @ (self.plug.data.root_com_pos_w - p)[:, :, None]).squeeze(-1)
            wrench_B = torch.cat((force_B, torch.cross(lever_B, force_B, dim=1)), 1)
            tau = tau + (J.mT @ wrench_B[:, :, None]).squeeze(-1)
        if self.probe_rows is not None:
            self.probe_cmd = tau[0].cpu().numpy().copy()
        if self.kinematic_snapshot:
            before = self.kinematic_snapshot(self)
        r.set_joint_effort_target(tau, joint_ids=arm)
        r.write_data_to_sim()
        with region("physx_step"):
            self.ctx.step(render=False)
        for entity in (r, self.socket, self.plug):
            entity.update(self.ctx.get_physics_dt())
        if self.effort_trace is not None:
            # Inputs to this completed physics tick, and the resulting measured state.
            self.effort_trace.append(dict(
                tick=self.ctx.current_time_step_index, action_index=self.count+1,
                desired_F=vec(self.desired), tcp_before_B=tcp_b[0].tolist(),
                tcp_after_F=vec(self.measured()), plug_after_F=vec(subtract_frame_transforms(
                    *self.fixture, self.plug.data.root_link_pos_w, self.plug.data.root_link_quat_w)),
                target_B=target_b[0].tolist(), velocity_B=velocity[0].tolist(),
                jacobian_velocity_B=joint_velocity[0].tolist(),
                J_B=J[0].tolist(), gravity=gravity[0].tolist(), command=tau[0].tolist(),
                actuation=rv.get_dof_actuation_forces()[0, arm].tolist()))
            if self.kinematic_snapshot:
                row = self.effort_trace[-1]
                for side, state in (("before", before), ("after", self.kinematic_snapshot(self))):
                    row.update({f"{key}_{side}": value for key, value in state.items()})


    def carried_error(self, p, q):
        def clip_norm(v, limit):
            return v * (limit / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.)
        dp = clip_norm(self.desired[0] - p, self.cfg.carry_m)
        desired_q = self.desired[1]
        if self.inserted_at_horizon and self.count == 0:
            # At handoff the two orientations coincide. In float32 quat_mul's
            # cancellation error is visible after division by the 0.10 degree cap.
            rotation_error = quat_box_minus(desired_q.double(), q.double()).to(q.dtype)
        else:
            rotation_error = quat_box_minus(desired_q, q)
        dr = clip_norm(rotation_error, self.cfg.carry_rad)
        return dp, dr

    def reference_observation(self, p, q):
        dp, dr = self.carried_error(p, q)
        return vec((dp / self.cfg.carry_m, dr / self.cfg.carry_rad))

    def carried_reference(self, p, q):
        dp, dr = self.carried_error(p, q)
        return p + dp, quat_box_plus(q, dr)

    def target_base(self):
        # Preserve the physical reset prelude. Only policy execution changes.
        if self.execution_mode == 'bounded-reference' and not self.in_prelude:
            return self.carried_reference(*self.measured())
        return self.desired if self.execution_mode == "leaky" or self.in_prelude else self.measured()

    def step(self, action, *, image=True, slip_probe=False, substeps=STRIDE, hold_samples=None):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (6,) or not np.isfinite(action).all() or (np.abs(action) > 1).any():
            raise ValueError("Expected a finite six-axis normalized action")
        p, q = self.measured()
        a = p.new_tensor(action)[None]

        def bound(v, limit):
            return v * (limit / v.norm().clamp_min(1.0e-12)).clamp(max=1.0)

        if hold_samples is not None:
            assert self.success_terminal and self.first_precise_step == self.ctx.current_time_step_index
            self.desired = (p.clone(), q.clone())
        elif self.zero_hold_factor == 'fixed-target':
            self.desired = self.handoff_target
        elif self.execution_mode in ("nominal", "bounded-reference") and not self.in_prelude:
            if self.execution_mode == "bounded-reference":
                p, q = self.carried_reference(p, q)
            self.desired = (p + ACTION_M * a[:, :3], quat_box_plus(q, ACTION_RAD * a[:, 3:]))
        else:
            dp = self.desired[0] + ACTION_M * a[:, :3] - p
            dq = quat_box_minus(quat_box_plus(self.desired[1], ACTION_RAD * a[:, 3:]), q)
            self.desired = (p + bound(dp, self.cfg.leak_m), quat_box_plus(q, bound(dq, self.cfg.leak_rad)))
        dt = self.ctx.get_physics_dt()
        peak = net_peak = other_peak = 0.0
        reason = ""
        with region("physics_policy" if not self.in_prelude else "physics_prelude"):
            for substep in range(substeps):
                self._effort()
                loads = []
                if self.combine_contact_reads:
                    # Every view contains one body/filter pair. Mask the reported slice;
                    # transfer all normal sums once without reading four CUDA counts separately.
                    for view in self.views:
                        f, _, _, _, n, off = view.get_contact_data(dt)
                        ids = torch.arange(f.shape[0], device=f.device)
                        active = (ids >= off.flatten()[0]) & (ids < (off+n).flatten()[0])
                        loads.append(torch.where(active, f.flatten().abs(), 0.).sum())
                    loads = torch.stack(loads).tolist()
                else:
                    for view in self.views:
                        f, _, _, _, n, off = view.get_contact_data(dt)
                        loads.append(f[off.item() : off.item() + n.item()].abs().sum().item())
                v = self.views[0]
                if self.trace is not None and loads[0] > 1.0e-4:
                    f, pts, normals, _, n, off = v.get_contact_data(dt)
                    i = off.item() + int(f[off.item() : off.item() + n.item()].abs().argmax())
                    point = quat_apply_inverse(self.fixture[1], pts[i : i + 1] - self.fixture[0])
                    normal = quat_apply_inverse(self.fixture[1], normals[i : i + 1])
                    self.trace.append(
                        [
                            self.count,
                            substep + 1,
                            self.ctx.current_time_step_index,
                            loads[0],
                            f[i].item(),
                            *point[0].tolist(),
                            *normal[0].tolist(),
                        ]
                    )
                friction, _, n, off = v.get_friction_data(dt)
                net = (
                    (
                        v.get_contact_force_matrix(dt)[0, 0]
                        + friction[off.item() : off.item() + n.item()].sum(0)
                    )
                    .norm()
                    .item()
                )
                if self.trace_rim_load:
                    self.effort_trace[-1]['rim_forces_N'] = [net, loads[0], *self.contacts()[0]]
                peak = max(peak, loads[0])
                net_peak = max(net_peak, net)
                other_peak = max(other_peak, max(loads[1:]))
                dist, ax, lat, ang = self.distance()
                rel = self.relative()
                if not np.isfinite([*loads, net, dist]).all():
                    raise FloatingPointError("Nonfinite physics state")
                above_net = net > self.cfg.net_limit_N
                above_normal = loads[0] > self.cfg.normal_limit_N
                stop_force = self.in_prelude or not self.log_force_only
                displacement = ((rel[0] + quat_apply(rel[1], self.grip_P) - self.initial_point)
                                if self.stabilized else rel[0] - self.initial_grasp[0])
                grip_m = displacement.norm().item()
                rotation = quat_error_magnitude(rel[1], self.initial_grasp[1]).item()
                if not math.isfinite(grip_m + rotation):
                    raise FloatingPointError("Nonfinite in-hand motion")
                if max(loads[1:]) > 0.02:
                    reason = "hand_socket"
                elif stop_force and (above_net or above_normal):
                    reason = "overload"
                elif grip_m > self.cfg.grip_limit_m or rotation > self.cfg.grip_limit_rad:
                    reason = "grasp_slip"
                if hold_samples is not None:
                    left, right = self.contacts()[0]
                    hold_samples.append((self.ctx.current_time_step_index, ax*1000, lat*1000,
                                         math.degrees(ang), left, right, net, loads[0], reason))
                    if reason or min(left, right) <= .05:
                        break
                    continue
                if self.log_force_only and not self.in_prelude:
                    tick = self.ctx.current_time_step_index - self.start_physics_step
                    stats = self.force_stats
                    stats["max_grip_mm"] = max(stats["max_grip_mm"], 1000 * grip_m)
                    stats["max_inhand_deg"] = max(stats["max_inhand_deg"], math.degrees(rotation))
                    for above, key in ((above_net, "first_net_tick"), (above_normal, "first_normal_tick")):
                        if above and stats[key] is None:
                            stats[key] = tick
                    if (above_net or above_normal) and stats["first_force_tick"] is None:
                        stats.update(first_force_tick=tick, first_force_action=self.count + 1,
                                     force_axial_mm=1000 * ax, after_force_deepest_mm=0.)
                        print("FORCE_CROSS", self.reset_seed, self.count + 1, substep + 1, tick,
                              net, loads[0], "substep_failed", bool(reason), flush=True)
                    if stats["first_force_tick"] is not None:
                        advance = stats["force_axial_mm"] - 1000 * ax
                        stats["after_force_net_mm"] = advance
                        stats["after_force_deepest_mm"] = max(stats["after_force_deepest_mm"], advance)
                        if not (above_net or above_normal):
                            stats["force_returned"] = True
                self.settled = (
                    self.settled + 1 if abs(ax) < 0.0002 and lat < 0.00015 and ang < math.radians(0.25) else 0
                )
                if (not self.in_prelude and self.first_precise_step is None and not reason
                        and self.settled * dt >= 0.1 and min(self.contacts()[0]) > 0.05):
                    self.first_precise_step = self.ctx.current_time_step_index
                    if self.easy_reset or self.success_terminal:
                        self.success_diagnostics = dict(first_success_axial_mm=ax*1000,
                            first_success_xy_mm=lat*1000, first_success_deg=math.degrees(ang),
                            first_success_net_N=net, first_success_normal_N=loads[0],
                            post_success_ticks=0, post_success_aligned_ticks=0)
                elif self.easy_reset and self.first_precise_step is not None:
                    self.success_diagnostics['post_success_ticks'] += 1
                    self.success_diagnostics['post_success_aligned_ticks'] += int(bool(self.settled) and not reason)
                if self.hybrid and not self.in_prelude:
                    pose = subtract_frame_transforms(*self.fixture, self.plug.data.root_link_pos_w, self.plug.data.root_link_quat_w)
                    pose_matrix = _matrix(*pose).detach().numpy()
                    if self.reward_profile in ("joint-alignment", "inserted-at-horizon"):
                        from .blind_00015 import joint_alignment_errors, in_joint_alignment
                        errors = joint_alignment_errors(self.reward.inv_goal @ pose_matrix)
                        safe = not reason and (not in_joint_alignment(*errors) or min(self.contacts()[0]) > .05)
                        self.reward.alignment_tick(errors, self.ctx.current_time_step_index, safe)
                    success = self.first_precise_step is not None
                    if self.inserted_at_horizon:
                        success = (not reason and self.count + 1 == self.cfg.horizon - 1 and substep == substeps - 1
                                   and self.reward.engagement(pose_matrix, self.T_W_F)["inserted"])
                    self.reward.substep(pose_matrix, self.count + 1, self.ctx.current_time_step_index,
                                        success, failed=bool(reason))
                success_tick = self.reward.success_physics if self.inserted_at_horizon else self.first_precise_step
                if self.success_terminal and not self.in_prelude and success_tick == self.ctx.current_time_step_index:
                    assert not reason
                    reason = "success"
                if slip_probe:
                    self.probe_rows.append(self.probe_state(reason or "running", self.desired))
                    if reason == "grasp_slip":
                        reason = ""
                if self.execution_probe is not None and not self.in_prelude:
                    reason = self.execution_probe.record(self, action, substep, loads, net, rel,
                                                         (ax, lat, ang), reason)
                if reason:
                    break
        if hold_samples is not None:
            return
        self.count += 1
        self.previous = action.copy()
        self.last_distance = dist
        parts = {}
        if not self.in_prelude:
            with torch.no_grad():
                pose = subtract_frame_transforms(*self.fixture, self.plug.data.root_link_pos_w,
                                                 self.plug.data.root_link_quat_w)
                parts = self.reward.step(_matrix(*pose).numpy(), self.T_W_F, self.count, bool(reason and reason != "success"))
                if self.log_force_only and self.force_stats["first_force_action"] == self.count:
                    print("FORCE_ACTION", self.reset_seed, self.count, "ticks", substep+1,
                          "step_failed", bool(reason), "reward", parts["total_reward"],
                          "natural_last", parts["natural_last"], flush=True)
                if self.inserted_at_horizon:
                    assert parts["success_event"] == (parts["natural_last"] and parts["inserted"])
                    assert (reason == "success") == parts["success_event"]
                if parts["natural_last"] and self.entry_reset and not reason:
                    reason = "horizon"
        info = dict(
            reason=reason,
            lip_N=peak,
            net_N=net_peak,
            hand_N=other_peak,
            axial_mm=1000 * ax,
            lateral_mm=1000 * lat,
            angle_deg=math.degrees(ang),
            substeps=substep + 1,
            **(self.force_stats if self.log_force_only and not self.in_prelude else {}),
            **self.success_diagnostics,
            **parts,
        )
        return (
            self.observe() if image else None,
            parts.get("total_reward", 0.0),
            bool(reason),
            False,  # external rollout cuts are handled by the collector
            info,
        )

    def hold_after_success(self):
        target = vec(self.measured()).tolist()
        rows = []
        ticks = round(1 / self.ctx.get_physics_dt())
        self.step(np.zeros(6), image=False, substeps=ticks, hold_samples=rows)
        data = np.asarray([r[:-1] for r in rows], dtype=float)
        aligned = (abs(data[:,1]) < .2) & (data[:,2] < .15) & (data[:,3] < .25)
        return dict(hold_tcp_F=target, hold_ticks=len(rows), hold_all_aligned=bool(aligned.all()),
                    hold_reason=rows[-1][-1] or ("grip_contact" if min(rows[-1][4:6]) <= .05 else "complete"),
                    hold_max_abs_errors=np.abs(data[:,1:4]).max(0).tolist(),
                    hold_final_errors=data[-1,1:4].tolist(), hold_min_fingers_N=data[:,4:6].min(0).tolist(),
                    hold_peak_socket_N=data[:,6:8].max(0).tolist(), hold_final_loads_N=data[-1,4:8].tolist())

    def contact_snapshot(self):
        """At the current completed physical step; contact points and normals in fixture F."""
        view = self.views[0]
        dt = self.ctx.get_physics_dt()
        f, x, n, separation, counts, offsets = view.get_contact_data(dt)
        idx = slice(offsets.item(), offsets.item() + counts.item())
        loaded = f[idx].flatten().abs() > 1.0e-4
        pts = x[idx][loaded]
        nf = f[idx][loaded].abs().flatten()
        normal = n[idx][loaded]
        fp, fq = self.fixture
        q = fq.expand(len(pts), -1)
        grip, finger_pts, _ = self.contacts()
        pp, pq = subtract_frame_transforms(
            *self.fixture, self.plug.data.root_link_pos_w, self.plug.data.root_link_quat_w
        )
        friction, _, counts, offsets = view.get_friction_data(dt)
        resultant = view.get_contact_force_matrix(dt)[0, 0] + friction[
            offsets.item() : offsets.item() + counts.item()
        ].sum(0)
        return dict(
            step=int(self.ctx.current_time_step_index),
            plug_pos_F_mm=(1000 * pp[0]).tolist(),
            plug_quat_F_wxyz=pq[0].tolist(),
            angle_deg=math.degrees(self.distance()[3]),
            socket_normal_load_N=nf.sum().item(),
            socket_resultant_N=resultant.norm().item(),
            socket_point_F_mm=(1000 * quat_apply_inverse(q, pts - fp)).tolist() if len(pts) else [],
            socket_normal_F=quat_apply_inverse(q, normal).tolist() if len(pts) else [],
            socket_point_load_N=nf.tolist(),
            socket_separation_mm=(1000 * separation[idx][loaded]).flatten().tolist(),
            finger_pair_normal_N=grip,
            finger_points_pad_mm=[(1000 * x).tolist() for x in finger_pts],
        )

    @torch.no_grad()
    def check_reward(self):
        # End-of-episode settlement on a known engaged pose; prelude and actor are unnecessary.
        pose = self.reward.goal
        r = self.reward
        for progress, aborted, pays in ((1, False, False), (254, False, False), (255, True, False),
                                        (255, False, True), (256, False, False)):
            parts = r.step(pose, self.T_W_F, progress, aborted)
            assert parts["engaged"] and parts["inserted"] and parts["natural_last"] == pays
            expected = self.cfg.engagement_bonus / (.1 - self.cfg.success_height_thresh) if pays else 0.
            np.testing.assert_allclose(parts["total_reward"] - parts["dense_reward"], expected)
        r.reset()
        print("OFFICIAL_FINAL_STEP_OK", flush=True)

    def check_reset(self, mode):
        results = []
        for seed in (51010, 43102):
            obs = self.reset(seed)
            data = dict(
                self.boundary,
                seed=seed,
                mode="rim",
                previous_action=obs["previous_action"].tolist(),
                reset=bool(obs["reset"]),
                policy_steps=self.count,
            )
            assert self.count == 0 and data["reset"] and not self.previous.any()
            results.append(data)
            print("RESET_BOUNDARY", json.dumps(data), flush=True)
        (CACHE / (mode + ".json")).write_text(json.dumps(results, indent=2) + "\n")

    def contact_timing(self):
        with np.load(CACHE / "continuation/eval_43102.npz") as src:
            actions = src["action"].copy()
            original_steps = src["physics_step"].copy()
            durations = src["substeps"].copy()
        obs = self.reset(43102)
        first_step = int(obs["physics_step"])
        self.trace = []
        for i, a in enumerate(actions):
            _, _, terminal, _, info = self.step(a, substeps=int(durations[i]))
            if terminal:
                break
        rows = np.array(self.trace).reshape(-1, 11)
        np.savez_compressed(
            CACHE / "continuation/contact_43102.npz",
            contact_rows=rows,
            original_steps=original_steps,
            replay_start=first_step,
            replay_end=self.ctx.current_time_step_index,
            reason=info["reason"],
        )
        print(
            "CONTACT_TIMING",
            first_step,
            self.ctx.current_time_step_index,
            i,
            info,
            "first/last rows",
            rows[:1],
            rows[-1:],
            flush=True,
        )
        self.trace = None

    def aligned_path(self, height, xy=(0.0, 0.0), tilt=0.0):
        # Scripted reset/check only. Same T_F_P_goal @ inverse(T_TCP_P) as insert_held.
        pose = self.initial_grasp
        zero = torch.zeros_like(pose[0])
        identity = torch.zeros_like(pose[1])
        identity[:, 0] = 1
        inv = subtract_frame_transforms(*pose, zero, identity)
        tick = STRIDE * self.ctx.get_physics_dt()
        stand = 0.030
        approach = math.ceil((stand - height) / (0.005 * tick))
        align = round(1.0 / tick)
        settle = round(0.65 / tick)
        peak = np.zeros(3)
        for i in range(align + approach + settle):
            z = stand if i < align else max(height, stand - (i - align + 1) * 0.005 * tick)
            q = quat_box_plus(identity, zero.new_tensor([[tilt, 0.0, 0.0]]))
            pos, ori = combine_frame_transforms(zero.new_tensor([[*xy, z]]), q, *inv)
            base_p, base_q = self.target_base()
            dp = (pos - base_p) / ACTION_M
            dr = quat_box_minus(ori, base_q) / ACTION_RAD
            action = torch.cat((dp / dp.norm().clamp_min(1.0), dr / dr.norm().clamp_min(1.0)), 1)
            _, _, term, _, info = self.step(action[0].cpu().numpy(), image=False)
            peak = np.maximum(peak, [info[k] for k in ("lip_N", "net_N", "hand_N")])
            if term or self.first_precise_step is not None:
                break
        ok = (
            self.first_precise_step is not None
            if height == 0.0
            else (
                not term
                and abs(info["axial_mm"] - height * 1000) < 0.18
                and info["lateral_mm"] < 0.15
                and info["angle_deg"] < 0.25
                and self.settled == 0
            )
        )
        print("ALIGNED_PATH", height, i + 1, info, "peak", peak.tolist(), "ok", ok, flush=True)
        if not ok:
            raise RuntimeError(f"Aligned path stopped at {z:.6f} m: {info}")
        return info

    def probe_state(self, status, desired):
        robot = self.robot
        inhand = vec(self.relative())
        pos, orient = self.relative()
        grip = pos + quat_apply(orient, pos.new_tensor([[0, 0, GRIP_Z]]))
        forces, points, _ = self.contacts()
        # The existing physical patch bounds and contact-depth tolerance, in mm.
        point_bounds = np.full((2, 2, 3), np.nan)
        all_inside = np.zeros(2, bool)
        for j, pts in enumerate(points):
            if len(pts):
                pts = pts.cpu().numpy() * 1000
                point_bounds[j] = [pts.min(0), pts.max(0)]
                all_inside[j] = (
                    np.abs(pts) <= [500 * PAD_SIZE[0] + 0.1, 500 * PAD_SIZE[1] + 0.1, 0.65]
                ).all()
        view = robot.root_physx_view
        return dict(
            status=status,
            step=self.ctx.current_time_step_index,
            pose=inhand,
            grip=grip[0].cpu().numpy(),
            tcp=vec(self.measured()),
            desired=vec(desired),
            jaw=robot.data.joint_pos[0, self.jaws].cpu().numpy().copy(),
            forces=forces,
            points_mm=point_bounds,
            inside=all_inside,
            point_count=[len(x) for x in points],
            velocity=robot.data.joint_vel[0, self.arm].cpu().numpy().copy(),
            actuation=view.get_dof_actuation_forces()[0, self.arm].cpu().numpy().copy(),
            projected=view.get_dof_projected_joint_forces()[0, self.arm].cpu().numpy().copy(),
            osc_command=getattr(self, "probe_cmd", np.full(7, np.nan)),
        )

    def diagnose_slip(self):
        from .fr3 import FINGERS

        self.jaws = self.robot.find_joints(FINGERS, preserve_order=True)[0]
        with np.load(CACHE / "eval_32101.npz") as f:
            policy_actions = f["action"].copy()
            last_substeps = int(f["substeps"][-1])
        zero = np.zeros(6, np.float32)
        for name in ("zero", "actions"):
            self.probe_rows = []
            self.probe_cmd = np.full(7, np.nan)
            self.reset(32101)
            self.probe_rows.append(self.probe_state("handoff", self.desired))
            for t in range(128 if name == "zero" else len(policy_actions) + 24):
                if name == "actions" and t == len(policy_actions):
                    self.desired = tuple(x.clone() for x in self.measured())
                action = policy_actions[t] if name == "actions" and t < len(policy_actions) else zero
                _, _, terminated, _, _ = self.step(
                    action,
                    image=False,
                    slip_probe=True,
                    substeps=last_substeps
                    if name == "actions" and t == len(policy_actions) - 1
                    else STRIDE,
                )
                if terminated:
                    break
            np.savez_compressed(
                CACHE / f"slip_32101_{name}{'_fixed' if self.stabilized else ''}.npz",
                **{k: np.array([r[k] for r in self.probe_rows]) for k in self.probe_rows[0]},
            )
            print("SLIP_PROBE", name, len(self.probe_rows), flush=True)
        self.probe_rows = None

    def check(self):
        self.reset(32000)
        start = self.measured()[0].clone()
        peak = 0.0
        touched = False
        low = 0.0
        for j in range(240):
            a = np.zeros(6, np.float32)
            a[2] = (0.003 if touched else -0.001) * (STRIDE / 240) / ACTION_M
            _, _, term, _, info = self.step(a, image=False)
            dz = (self.measured()[0] - start)[0, 2].item()
            low = min(low, dz)
            peak = max(peak, info["lip_N"])
            if term:
                raise RuntimeError(f"Controller check {j}: {info}")
            if not touched and info["lip_N"] >= 0.5:
                touched = True
                self.desired = tuple(x.clone() for x in self.measured())
            elif touched and dz >= 0.00008 and info["lip_N"] < 1e-4:
                print(
                    "TSI_CHECK",
                    j + 1,
                    "lowest_dz_mm",
                    1000 * low,
                    "final_dz_mm",
                    1000 * dz,
                    "peak_N",
                    peak,
                    "final_N",
                    info["lip_N"],
                    "grip",
                    self.contacts()[0],
                    flush=True,
                )
                return
        raise RuntimeError(f"No completed TSI touch/withdrawal, peak={peak}, dz={dz}")
