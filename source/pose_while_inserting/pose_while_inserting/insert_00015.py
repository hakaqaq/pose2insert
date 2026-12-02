"""Bounded, aligned insertion of the already grasped 00015 plug."""

import math

import torch
from pxr import PhysxSchema, Usd, UsdPhysics

from isaaclab.utils.math import (
    combine_frame_transforms,
    quat_apply,
    quat_apply_inverse,
    quat_box_minus,
    quat_box_plus,
    quat_error_magnitude,
    subtract_frame_transforms,
)
from .fr3 import ARM
from .xense import LINKS


def enable_reports(stage, robot_root, plug_root):
    bodies = [
        p for p in Usd.PrimRange(stage.GetPrimAtPath(plug_root)) if p.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    if len(bodies) != 1:
        raise RuntimeError('Expected exactly one dynamic plug body')
    for p in [*bodies, stage.GetPrimAtPath(robot_root + '/fr3_hand')]:
        PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)


def insert_held(ctx, robot, socket, plug, cfg, tcp_pose, drive, grip_contacts, steps, *, touch=False):
    dt = ctx.get_physics_dt()

    def part():
        return plug.data.root_link_pos_w, plug.data.root_link_quat_w

    tcp_plug = tuple(v.clone() for v in subtract_frame_transforms(*tcp_pose(), *part()))
    socket_frame = tuple(v.clone() for v in (socket.data.root_link_pos_w, socket.data.root_link_quat_w))

    def vec(values):
        return tcp_plug[0].new_tensor([values])

    identity = vec((1, 0, 0, 0))
    inverse_grasp = subtract_frame_transforms(*tcp_plug, vec((0, 0, 0)), identity)
    target = combine_frame_transforms(*socket_frame, vec(cfg.target_pos), vec(cfg.target_quat))
    axis = quat_apply(socket_frame[1], vec((0, 0, 1)))
    stand_off = 0.030  # socket top +25.384 mm, plug tip about -0.049 mm

    lateral_axis = quat_apply(socket_frame[1], vec((1, 0, 0)))

    def tcp_goal(height, offset=0.0):
        return combine_frame_transforms(
            target[0] + height * axis + offset * lateral_axis, target[1], *inverse_grasp
        )

    socket_name = socket.root_physx_view.link_paths[0][0]
    names = [plug.root_physx_view.prim_paths[0]] + [
        f'{robot.cfg.prim_path}/{n}' for n in (*LINKS, 'fr3_hand')
    ]
    # The second filter on the plug provides a loaded reference pair for
    # interpreting a zero reading against the socket in a clearance fit.
    views = []
    for index, name in enumerate(names):
        filters = [socket_name, names[1]] if index == 0 else [socket_name]
        view = ctx.physics_sim_view.create_rigid_contact_view(
            name, filter_patterns=filters, max_contact_data_count=128
        )
        if view.sensor_count != 1 or view.filter_count != len(filters):
            raise RuntimeError(f'Invalid contact filter for {name}: {filters}')
        views.append(view)
    reference_load = views[0].get_contact_force_matrix(dt)[0, 1].norm().item()
    # Newly created views may need a step before their buffers are populated.
    if reference_load < 0.05:
        drive(*tcp_pose())
        reference_load = views[0].get_contact_force_matrix(dt)[0, 1].norm().item()
    print(
        'INSERT_PAIRS',
        names,
        'against',
        socket_name,
        'plug_left_reference_N',
        reference_load,
        flush=True,
    )
    if not reference_load > 0.05:
        return 'unloaded_contact_reference'
    arm_ids = robot.find_joints(ARM, preserve_order=True)[0]
    print('ARM_LIMITS_NM', robot.root_physx_view.get_dof_max_forces()[0, arm_ids].tolist(), flush=True)

    def pair_load(view):
        normal = view.get_contact_force_matrix(dt)[0, 0]
        f, points, _, _, count, offset = view.get_contact_data(dt)
        n, a = count[0, 0].item(), offset[0, 0].item()
        magnitudes = f[a : a + n].abs().flatten()
        load = magnitudes.sum().item()
        point = None
        if touch and view is views[0] and load > 1e-4 and n:
            point = points[a + magnitudes.argmax().item()].clone()
        tangents, _, count, offset = view.get_friction_data(dt)
        n, a = count[0, 0].item(), offset[0, 0].item()
        friction = tangents[a : a + n].sum(0)
        return load, normal, friction, point

    def read_pose():
        p, q = subtract_frame_transforms(*target, *part())
        rel = subtract_frame_transforms(*tcp_pose(), *part())
        return (
            p[0, 2].item(),
            p[0, :2].norm().item(),
            quat_error_magnitude(q, identity).item(),
            (rel[0] - tcp_plug[0]).norm().item(),
            quat_error_magnitude(rel[1], tcp_plug[1]).item(),
        )

    def limit(delta, maximum):
        return delta * torch.clamp(maximum / delta.norm().clamp_min(1e-9), max=1.0)

    def commanded_step(goal):
        p, q = tcp_pose()
        drive(
            p + limit(goal[0] - p, 0.0008),
            quat_box_plus(q, limit(quat_box_minus(goal[1], q), math.radians(0.5))),
        )

    print(
        'INSERT_TARGET world_socket',
        [v.tolist() for v in socket_frame],
        'tcp_plug',
        [v.tolist() for v in tcp_plug],
        'world_tcp_goal',
        [v.tolist() for v in tcp_goal(0)],
        flush=True,
    )
    # Fixed socket, no state writes in any movement or monitoring phase.
    reason = None
    peak_other = peak_slip = peak_rotation = 0.0
    hold_length = round(0.5 / dt)
    drive_steps = max(steps, math.ceil(stand_off / (0.005 * dt)))
    phases = [('ALIGN', round(2.0 / dt))]
    if touch:
        # At socket y=0 the +X lip is at 7.203 mm and the tip reaches +2.328 mm.
        # A +5.10 mm offset gives 0.225 mm nominal overlap with the top land.
        offset = 0.00510
        trigger = 0.50
        overall_peak = 0.0
        first_point = retreat_start = center_start = None
        phases.extend(
            [
                ('OFFSET', round(2.6 / dt)),
                ('PROBE', round(5.6 / dt)),
                ('RETRACT', round(2.5 / dt)),
                ('CENTER', round(2.2 / dt)),
            ]
        )
    else:
        phases.extend([('INSERT', drive_steps), ('ASSEMBLY_HOLD', hold_length)])
    for phase, duration in phases:
        peak_load = peak_normal = peak_friction = peak_resultant = peak_axial = 0.0
        sum_resultant = 0.0
        active_steps = 0
        settled = 0
        progress_age = 0
        progress_z = read_pose()[0]
        for i in range(duration):
            height = stand_off if phase == 'ALIGN' else 0.0
            if phase == 'INSERT':
                height = stand_off * (1 - (i + 1) / duration)
            elapsed = (i + 1) * dt
            if phase == 'OFFSET':
                goal = tcp_goal(stand_off, min(offset, 0.004 * elapsed))
            elif phase == 'PROBE':
                height = stand_off - 0.001 * elapsed
                goal = tcp_goal(height, offset)
            elif phase == 'RETRACT':
                # Overwrite the last descent command. This path starts at the
                # measured trigger pose, preserving its lateral position and rotation.
                goal = retreat_start[0] + axis * min(retreat_distance, 0.003 * elapsed), retreat_start[1]
            elif phase == 'CENTER':
                goal = center_start[0] - center_delta * min(1.0, elapsed / 1.3), center_start[1]
            else:
                goal = tcp_goal(height)
            commanded_step(goal)
            axial, lateral, angle, slip, rotation = read_pose()
            load, normal, friction, point = pair_load(views[0])
            resultant = normal + friction
            net = resultant.norm().item()
            other = max(pair_load(v)[0] for v in views[1:])
            peak_load = max(peak_load, load)
            peak_normal = max(peak_normal, normal.norm().item())
            peak_friction = max(peak_friction, friction.norm().item())
            peak_resultant = max(peak_resultant, net)
            peak_axial = max(peak_axial, abs((resultant * axis[0]).sum().item()))
            peak_other = max(peak_other, other)
            peak_slip = max(peak_slip, slip)
            peak_rotation = max(peak_rotation, rotation)
            sum_resultant += net
            active_steps += load > 1e-4
            if not all(
                math.isfinite(x) for x in (axial, lateral, angle, slip, rotation, load, net, other)
            ):
                reason = 'nonfinite'
            elif other > 0.02:
                reason = 'hand_or_finger_socket_contact'
            elif net > 4.0 or load > 6.0:
                reason = 'plug_socket_force_limit'
            elif slip > 0.0006 or rotation > math.radians(2):
                reason = 'grasp_slip'
            elif phase in ('ALIGN', 'OFFSET') and load > 0.02:
                reason = 'premature_socket_contact'
            if (
                phase == 'ASSEMBLY_HOLD'
                and abs(axial) < 0.0002
                and lateral < 0.00015
                and angle < math.radians(0.25)
            ):
                settled += 1
            else:
                settled = 0
            if phase in ('INSERT', 'PROBE') and not reason:
                if axial < progress_z - 0.0001 or axial - height < 0.0004:
                    progress_z, progress_age = axial, 0
                else:
                    progress_age += 1
                if progress_age * dt > 0.45:
                    reason = 'stalled'
            if touch:
                overall_peak = max(overall_peak, load)
                if phase in ('OFFSET', 'CENTER') and (axial < 0.0295 or load > 1e-4):
                    reason = 'lateral_motion_not_clear'
                if phase == 'PROBE' and first_point is None and point is not None:
                    first_point = quat_apply_inverse(socket_frame[1], point[None, :] - socket_frame[0])
                    first_plug = subtract_frame_transforms(*socket_frame, *part())[0]
                    print(
                        'FIRST_TOUCH socket_xyz_mm',
                        (1000 * first_point).tolist(),
                        'plug_xyz_mm',
                        (1000 * first_plug).tolist(),
                        'load_N',
                        load,
                        flush=True,
                    )
                    if abs(first_point[0, 2].item() - 0.025384) > 0.0005 or first_point[0, 0] < 0.0068:
                        reason = 'contact_outside_expected_lip'
                if phase == 'PROBE' and load >= trigger and not reason:
                    retreat_start = tuple(v.clone() for v in tcp_pose())
                    retreat_distance = stand_off - axial
                    print(
                        'TOUCH_TRIGGER load_N', load, 'retreat_mm', 1000 * retreat_distance, flush=True
                    )
                    break
            if reason:
                break
        print(
            phase,
            'steps',
            i + 1,
            'axial_mm',
            axial * 1000,
            'lateral_mm',
            lateral * 1000,
            'orient_deg',
            math.degrees(angle),
            'peak_sum_abs_normal_N',
            peak_load,
            'peak_net_normal_N',
            peak_normal,
            'peak_friction_N',
            peak_friction,
            'peak_resultant_N',
            peak_resultant,
            'peak_axial_resultant_N',
            peak_axial,
            'mean_resultant_N',
            sum_resultant / (i + 1),
            'loaded_steps',
            active_steps,
            flush=True,
        )
        if (
            phase == 'ALIGN'
            and not reason
            and (abs(axial - stand_off) > 0.0002 or lateral > 0.00015 or angle > math.radians(0.2))
        ):
            reason = 'preinsert_alignment'
        if touch and not reason:
            if phase == 'OFFSET':
                offset_xyz = subtract_frame_transforms(*socket_frame, *part())[0]
                print('TOUCH_OFFSET plug_socket_mm', (offset_xyz * 1000).tolist(), flush=True)
                if (offset_xyz[:, :2] - vec((offset, 0))).norm() > 0.00012:
                    reason = 'offset_not_reached'
            elif phase == 'PROBE' and retreat_start is None:
                reason = 'no_touch_trigger'
            elif phase == 'RETRACT':
                print('TOUCH_CLEAR load_N', load, 'resultant_N', net, 'plug_height_mm', axial * 1000, flush=True)
                if axial < stand_off - 0.0005 or load > 1e-4 or net > 1e-4:
                    reason = 'retraction_not_clear'
                center_start = tuple(v.clone() for v in tcp_pose())
                delta = part()[0] - socket_frame[0]
                center_delta = delta - axis * (delta * axis).sum()
            elif phase == 'CENTER' and (lateral > 0.00015 or load > 1e-4 or net > 1e-4):
                reason = 'not_centered'
        if reason:
            break
    axial, lateral, angle, slip, rotation = read_pose()
    grip_forces, _, _ = grip_contacts()
    # Pose in the actual socket frame through the settled hold, with the grip retained.
    torch.testing.assert_close(socket.data.root_link_pos_w, socket_frame[0], atol=1e-6, rtol=0)
    torch.testing.assert_close(socket.data.root_link_quat_w, socket_frame[1], atol=1e-6, rtol=0)
    if touch:
        if not reason and min(grip_forces) < 0.05:
            reason = 'final_grip'
        print(
            'TOUCH_RESULT',
            reason or 'retracted_centered',
            'peak_load_N',
            overall_peak,
            'final_load_N',
            load,
            'final_lateral_mm',
            lateral * 1000,
            'max_slip_mm_deg',
            peak_slip * 1000,
            math.degrees(peak_rotation),
            flush=True,
        )
        return reason
    if not reason and (
        settled * dt < 0.1
        or abs(axial) > 0.00020
        or lateral > 0.00015
        or angle > math.radians(0.25)
        or min(grip_forces) < 0.05
    ):
        reason = 'final_pose_or_grip'
    print(
        'INSERT_RESULT reason',
        reason or 'assembled',
        'peak_hand_socket_N',
        peak_other,
        'slip_final_peak_mm',
        slip * 1000,
        peak_slip * 1000,
        'rotation_final_peak_deg',
        math.degrees(rotation),
        math.degrees(peak_rotation),
        'grip_N',
        grip_forces,
        'consecutive_settled_s',
        settled * dt,
        flush=True,
    )
    return reason
