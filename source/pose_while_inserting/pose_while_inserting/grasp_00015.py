"""Finite gravity grasp of the wrench flats of 00015 with the nominal WS pair."""

import math
import torch
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

import isaaclab.sim as sim
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.math import (
    combine_frame_transforms,
    quat_apply,
    quat_apply_inverse,
    quat_error_magnitude,
    subtract_frame_transforms,
)

from .fr3 import ARM, FINGERS, TCP, reset_robot, step_robot, tcp_jacobian_w
from .xense import ASSETS, LINKS

# At plug z=39.5 mm the two head flats are at y=±5.123 mm.
FLAT_WIDTH = 0.010246
GRIP_Z = 0.0395
DISTAL_OFFSET_TCP = (0, 0, 0.007)
PLUG_QUAT_TCP = (0, 1, 0, 0)  # wxyz at placement
FORCE_LIMIT = 8.0
CLOSE_SPEED = 0.012
PAD_SIZE = (0.024, 0.014, 0.002)  # inscribed rigid patch, top at NominalContact z=0


def physical_hand(stage, root, *, gel_friction=None):
    gel_path = '/World/WSPadMaterial'
    if gel_friction is not None:
        # Nominal per-contact spring: ~0.15 mm for 0.6 N on one manifold point.
        # Force-based PhysX implicit contact, k in N/m and c in N s/m.
        gel = sim.RigidBodyMaterialCfg(static_friction=gel_friction, dynamic_friction=gel_friction,
                                      compliant_contact_stiffness=4000.0, compliant_contact_damping=5.0)
        gel.func(gel_path, gel)
    # Both fixed helpers returned 1 kg via the PhysX fallback. Keep their
    # joint frames on their physical parents and connect link7 directly to hand.
    link7 = stage.GetPrimAtPath(f'{root}/fr3_link7')
    hand = stage.GetPrimAtPath(f'{root}/fr3_hand')
    flange = UsdPhysics.FixedJoint(link7.GetChild('fr3_joint8'))
    wrist = UsdPhysics.FixedJoint.Get(stage, f'{root}/fr3_link8/fr3_hand_joint')
    tcp_joint = UsdPhysics.FixedJoint(hand.GetChild('fr3_hand_tcp_joint'))
    for parent, name, joint in ((link7, 'fr3_link8', flange), (hand, TCP, tcp_joint)):
        ref = UsdGeom.Xform.Define(stage, parent.GetPath().AppendChild(name))
        ref.AddTranslateOp().Set(joint.GetLocalPos0Attr().Get())
        ref.AddOrientOp().Set(joint.GetLocalRot0Attr().Get())
    wrist_rotation = wrist.GetLocalRot0Attr().Get()
    flange.GetBody1Rel().SetTargets([hand.GetPath()])
    flange.GetLocalRot0Attr().Set(flange.GetLocalRot0Attr().Get() * wrist_rotation)
    tcp_joint.GetPrim().SetActive(False)
    for name in ('fr3_link8', TCP):
        stage.GetPrimAtPath(f'{root}/{name}').SetActive(False)

    cache = UsdGeom.XformCache()
    face_offsets = []
    for name, sign in zip(LINKS, (1, -1)):
        finger = stage.GetPrimAtPath(f'{root}/{name}')
        sensor = finger.GetChild('WS').GetChild('Sensor')
        face = sensor.GetChild('NominalContact')
        face_offsets.append(cache.ComputeRelativeTransform(face, finger)[0])
        housing = UsdGeom.Mesh.Define(stage, sensor.GetPath().AppendChild('HousingCollision'))
        housing.GetPrim().GetReferences().AddReference(str(ASSETS / 'ws-housing-hull.usdc'))
        pad = UsdGeom.Cube.Define(stage, face.GetPath().AppendChild('RigidPad'))
        pad.CreateSizeAttr(1)
        pad.AddTranslateOp().Set((0, 0, -PAD_SIZE[2] / 2))
        pad.AddScaleOp().Set(PAD_SIZE)
        pad.CreatePurposeAttr('guide')
        for prim in (
            housing.GetPrim(),
            sensor.GetChild('Sheet'),
            finger.GetChild('WS').GetChild('Adapter').GetChild('Adapter'),
            finger.GetChild('Slider').GetChild('Jaw'),
            pad.GetPrim(),
        ):
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
            UsdPhysics.CollisionAPI.Apply(prim)
            shape = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            shape.CreateContactOffsetAttr(0.00025)
            shape.CreateRestOffsetAttr(0.0)
            material = gel_path if gel_friction is not None and prim == pad.GetPrim() else '/World/ContactMaterial'
            sim.bind_physics_material(str(prim.GetPath()), material)
        # Whole moving link, once. CAD solid volumes: WS 16.3054 cm³ at an
        # effective 1.2 g/cm³; adapter 4.0079 cm³ at aluminum 2.7 g/cm³.
        # Slider base 21x24x4 and jaw 21x6x15 mm at the same aluminum density.
        # Principal inertia combines CAD volume moments and both box moments.
        mass = UsdPhysics.MassAPI.Apply(finger)
        mass.CreateMassAttr(0.0409339673)
        mass.CreateCenterOfMassAttr((0.0, sign * 0.0109899555, 0.0268817013))
        mass.CreateDiagonalInertiaAttr((2.990378e-6, 1.39305946e-5, 1.4732972e-5))
        axes = Gf.Quatf(-0.462401792, -0.534962242, 0.534962478, -0.462401481)
        mass.CreatePrincipalAxesAttr(axes if sign == 1 else Gf.Quatf(0, 0, 0, 1) * axes)
        PhysxSchema.PhysxContactReportAPI.Apply(finger).CreateThresholdAttr(0.0)
    return face_offsets


def demonstrate(app, ctx, robot, socket, plug, steps, faces, insertion=None, touch=False, observation=None, mask_clip=None, first_frames=None, episode=None, sequence=None):
    fast = getattr(sequence, "fast_reset", False)
    data, dt = robot.data, ctx.get_physics_dt()
    arm = robot.find_joints(ARM, preserve_order=True)[0]
    fingers = robot.find_joints(FINGERS, preserve_order=True)[0]
    links = robot.find_bodies(list(LINKS), preserve_order=True)[0]
    hand = robot.find_bodies('fr3_hand')[0][0]
    q0, v0 = data.default_joint_pos.clone(), data.default_joint_vel.clone()

    def tensor(vals):
        return q0.new_tensor(vals).reshape(1, -1)

    tcp_prim = ctx.stage.GetPrimAtPath(f'{robot.cfg.prim_path}/fr3_hand/{TCP}')
    tcp_local = tensor(UsdGeom.Xformable(tcp_prim).GetLocalTransformation().ExtractTranslation())
    face_pos = [tensor(m.ExtractTranslation()) for m in faces]
    face_quat = []
    for m in faces:
        q = m.ExtractRotationQuat()
        face_quat.append(tensor((q.GetReal(), *q.GetImaginary())))
    g0 = (face_pos[0] - face_pos[1])[0, 1].item()
    # Each jaw starts 0.05 mm clear and commands 0.75 mm beyond its flat.
    touch = (FLAT_WIDTH - g0) / 2
    opened, closed = touch + 0.00005, touch - 0.00075
    q0[:, fingers] = opened
    robot.write_joint_state_to_sim(q0, v0)
    ctx.forward()
    robot.update(dt)

    def tcp_pose():
        hand_q = data.body_link_quat_w[:, hand]
        return data.body_link_pos_w[:, hand] + quat_apply(hand_q, tcp_local), hand_q

    def face_pose(i):
        idx = links[i]
        return combine_frame_transforms(
            data.body_link_pos_w[:, idx], data.body_link_quat_w[:, idx], face_pos[i], face_quat[i]
        )

    start, start_q = [v.clone() for v in tcp_pose()]
    mid = (face_pose(0)[0] + face_pose(1)[0]) / 2
    if insertion is not None or observation is not None:
        # Same 39.5 mm head section, held 7 mm farther out on the existing pad.
        offset = (0, 0, 0.003) if mask_clip == "holdout" else DISTAL_OFFSET_TCP
        placement = sequence or first_frames
        if placement is not None:
            offset, angle = placement.placements[episode]
        mid = mid + quat_apply(start_q, tensor(offset))
    _, plug_q = combine_frame_transforms(start, start_q, tensor([0, 0, 0]), tensor(PLUG_QUAT_TCP))
    if first_frames is not None or sequence is not None:
        # Rotate about the CAD grip point, in the plane of the opposed flats.
        from isaaclab.utils.math import quat_mul
        plug_q = quat_mul(plug_q, tensor([math.cos(angle/2), 0, math.sin(angle/2), 0]))
    if not fast:
        ctx.set_camera_view(
            eye=tuple((mid[0] + tensor([0.22, 0.05, -0.04])[0]).tolist()), target=tuple(mid[0].tolist())
        )

    pv, rv = plug.root_physx_view, robot.root_physx_view
    if not fast:
        actual_mass = pv.get_masses().item()
        inertia = pv.get_inertias()[0].reshape(3, 3)
        actual_limit = rv.get_dof_max_forces()[0, fingers[0]].item()
        gravity = ctx.cfg.gravity
        print(
            'PHYSICS plug_mass_kg',
            actual_mass,
            'inertia_kg_m2',
            inertia.tolist(),
            'gravity_m_s2',
            gravity,
            'disabled',
            pv.get_disable_gravities().item(),
            'finger_kg',
            rv.get_masses()[0, links].tolist(),
            'max_drive_N',
            actual_limit,
            flush=True,
        )
        assert (
            not pv.get_disable_gravities().item()
            and gravity[2] < 0
            and torch.linalg.eigvalsh(inertia).min() > 0
        )
        assert (
            math.isclose(actual_mass, plug.cfg.spawn.mass_props.mass, rel_tol=1e-5)
            and actual_limit == FORCE_LIMIT
        )
        assert TCP not in robot.body_names and 'fr3_link8' not in robot.body_names
    views = [
        ctx.physics_sim_view.create_rigid_contact_view(
            f'{robot.cfg.prim_path}/{name}',
            filter_patterns=[pv.prim_paths[0]],
            max_contact_data_count=64,
        )
        for name in LINKS
    ]
    if any(v.sensor_count != 1 or v.filter_count != 1 for v in views):
        raise RuntimeError('Expected one finger and one plug per filtered contact view')
    ik = DifferentialIKController(
        DifferentialIKControllerCfg(command_type='pose', ik_method='dls'),
        num_envs=1,
        device=robot.device,
    )

    def drive(jaw_target, goal, orient):
        p, q = tcp_pose()
        ik.set_command(torch.cat((goal, orient), dim=-1))
        jac = tcp_jacobian_w(robot, hand, arm, p, com=getattr(sequence, 'unified_com', False),
                             legacy_offset=quat_apply(q, tcp_local))
        robot.set_joint_position_target(ik.compute(p, q, jac, data.joint_pos[:, arm]), joint_ids=arm)
        robot.set_joint_position_target(tensor([jaw_target]), joint_ids=fingers[:1])
        step_robot(app, ctx, robot, socket, plug, arm, render=sequence is None)

    def advance(jaw_target, height):
        goal = start.clone()
        goal[:, 2] += height
        drive(jaw_target, goal, start_q)

    def relative():
        return subtract_frame_transforms(
            *tcp_pose(), plug.data.root_link_pos_w, plug.data.root_link_quat_w
        )

    def contacts():
        forces, local_points, total_world = [], [], []
        for i, view in enumerate(views):
            normal_w = view.get_contact_force_matrix(dt)[0, 0]
            forces.append(normal_w.norm().item())
            f, points, _, _, counts, offsets = view.get_contact_data(dt)
            a, n = offsets.item(), counts.item()
            points = points[a : a + n][f[a : a + n, 0] > 1e-4]
            p, q = face_pose(i)
            local_points.append(
                quat_apply_inverse(q.expand(len(points), -1), points - p) if len(points) else points
            )
            friction, _, counts, offsets = view.get_friction_data(dt)
            a, n = offsets.item(), counts.item()
            total_world.append(normal_w + friction[a : a + n].sum(dim=0))
        return forces, local_points, torch.stack(total_world)

    if mask_clip:
        from .ws_observation import MaskClip
        clip = MaskClip(observation, mask_clip)

    def capture(phase):
        p, q = face_pose(0)
        gap = quat_apply_inverse(q, face_pose(1)[0] - p)[0, 2].item()
        pos, quat = relative()
        joints = data.joint_pos[0, fingers].cpu().numpy()
        if sequence is not None:
            return (observation.sample(ctx, joints, gap, set_reference=(phase=='no_contact')),
                    data.joint_pos[0,arm])
        if first_frames is not None:
            frame = observation.sample(ctx, joints, gap, set_reference=(phase == 'no_contact'))
            if phase == 'no_contact' and hasattr(first_frames, 'background'):
                first_frames.background = frame['rgb'].copy()
            if phase == 'stable':
                fixture_tcp = subtract_frame_transforms(socket.data.root_link_pos_w, socket.data.root_link_quat_w, *tcp_pose())
                first_frames.append(episode, frame, data.joint_pos[0, arm], fixture_tcp, (pos, quat))
            return
        if mask_clip:
            fixture_tcp = subtract_frame_transforms(socket.data.root_link_pos_w, socket.data.root_link_quat_w, *tcp_pose())
            clip.capture(ctx, phase, joints, gap, fixture_tcp, (pos, quat))
            return
        observation.capture(ctx, phase, joints, gap,
                            pair_load=contacts()[0], plug_tcp=torch.cat((pos, quat), dim=1)[0].cpu().numpy())

    if observation is not None and (not fast or observation.reference is None):
        capture('no_contact')  # plug is still at its isolated scene start
    plug_default = plug.data.default_root_state
    plug_default[:, :3] = mid - quat_apply(plug_q, tensor([0, 0, GRIP_Z]))
    plug_default[:, 3:7] = plug_q
    reset_robot(robot, plug, q0, v0)
    ctx.forward()

    if not fast:
        print(
            'PREGRASP head_z_mm',
            GRIP_Z * 1000,
            'head_width_mm',
            FLAT_WIDTH * 1000,
            'open_close_target_mm',
            [opened * 1000, closed * 1000],
            'plug_world_xyz',
            plug_default[0, :3].tolist(),
            flush=True,
        )
    for i in range(1, math.ceil((opened - closed) / (CLOSE_SPEED * dt)) + 1):
        advance(max(closed, opened - i * CLOSE_SPEED * dt), 0)
        if mask_clip and i in (1, 3, 5, 7, 9, 12, 16):
            capture(f'close_{i}')
    # Allow the position drive to build preload before measuring the hold.
    for _ in range(math.ceil(0.07 / dt)):
        advance(closed, 0)
    reference = [v.clone() for v in relative()]
    if fast:
        from .ppo_env import RimResetFailure

        consecutive = 0
        previous = reference
        for _ in range(sequence.cfg.fast_grip_limit):
            advance(closed, 0)
            pos, quat = relative()
            loads = [v.get_contact_force_matrix(dt).norm().item() for v in views]
            loaded = min(loads) > 0.05
            stable = (
                (pos - reference[0]).norm() < 0.0001
                and quat_error_magnitude(quat, reference[1]).item() < math.radians(0.3)
                and (pos - previous[0]).norm() / dt < 0.006
                and quat_error_magnitude(quat, previous[1]).item() / dt < 0.12
            )
            previous = (pos.clone(), quat.clone())
            consecutive = consecutive + 1 if loaded and stable else 0
            if consecutive >= sequence.cfg.fast_window:
                sequence.run(
                    episode,
                    ctx,
                    robot,
                    socket,
                    plug,
                    observation,
                    tcp_pose,
                    relative,
                    lambda p, q: drive(closed, p, q),
                    lambda: capture("sample"),
                    contacts,
                )
                return
        raise RimResetFailure(f"short grasp window: {loads=} rel_m={(pos-reference[0]).norm().item():.6g} rel_rad={quat_error_magnitude(quat,reference[1]).item():.6g} v={plug.data.root_link_lin_vel_w.norm().item():.6g} omega={plug.data.root_link_ang_vel_w.norm().item():.6g}")
    plug_start_z = plug.data.root_link_pos_w[0, 2].item()
    phases = [('HOLD', round(1.5 / dt))]
    if insertion is None:
        phases.extend([('LIFT', steps), ('SETTLE', round(0.4 / dt))])
    for phase, count in phases:
        samples, locations, pair_vectors = [], [[], []], []
        for i in range(count):
            height = 0 if phase == 'HOLD' else 0.010
            if phase == 'LIFT':
                t = (i + 1) / count
                height *= t * t * (3 - 2 * t)
            advance(closed, height)
            p, q = relative()
            forces, points, pair_force = contacts()
            pair_vectors.append(pair_force)
            for j, pts in enumerate(points):
                if len(pts):
                    locations[j].append(pts)
            samples.append(
                [*forces, (p - reference[0]).norm().item(), quat_error_magnitude(q, reference[1]).item()]
            )
        stats = q0.new_tensor(samples)
        if not torch.isfinite(stats).all():
            raise RuntimeError(f"{phase}: non-finite contact or motion reading")
        qread = data.joint_pos[0, fingers]
        fp0, fq0 = face_pose(0)
        gap = quat_apply_inverse(fq0, face_pose(1)[0] - fp0)[0, 2].item()
        print(
            phase,
            'q_mm',
            (qread * 1000).tolist(),
            'gap_mm',
            gap * 1000,
            'pair_normal_N_min_mean',
            stats[:, :2].amin(0).tolist(),
            stats[:, :2].mean(0).tolist(),
            'max_rel_mm_deg',
            stats[:, 2].max().item() * 1000,
            math.degrees(stats[:, 3].max().item()),
            'end_rel_delta_mm',
            ((p - reference[0]) * 1000).tolist(),
            'pair_total_world_N_mean',
            torch.stack(pair_vectors).mean(0).tolist(),
            'plug_dz_mm',
            (plug.data.root_link_pos_w[0, 2].item() - plug_start_z) * 1000,
            'tcp_dz_mm',
            (tcp_pose()[0] - start)[0, 2].item() * 1000,
            flush=True,
        )
        for j, parts in enumerate(locations):
            if not parts:
                raise RuntimeError(f'{phase} missing loaded contact for {LINKS[j]}')
            pts = torch.cat(parts) * 1000
            print(
                'CONTACT',
                phase,
                LINKS[j],
                'face_local_bounds_mm',
                pts.amin(0).tolist(),
                pts.amax(0).tolist(),
                flush=True,
            )
            if not torch.all(
                pts.abs() <= tensor([PAD_SIZE[0] * 500 + 0.1, PAD_SIZE[1] * 500 + 0.1, 0.65])
            ):
                raise RuntimeError('Loaded contact outside rigid tactile patch')
        if stats[:, :2].min() < 0.02 or stats[:, 2].max() > 0.002 or stats[:, 3].max() > math.radians(8):
            raise RuntimeError(f'{phase}: grasp lost or excessive relative motion')

        if observation is not None and phase == 'HOLD':
            if sequence is not None:
                sequence.run(episode,ctx,robot,socket,plug,observation,tcp_pose,relative,
                             lambda p,q: drive(closed,p,q), lambda: capture('sample'), contacts)
                return
            if hasattr(first_frames, 'hold_state'):
                first_frames.hold_state = dict(
                    normal_n=stats[-1,:2], hold_samples=stats, hold_s=count*dt,
                    joint_q=data.joint_pos[0], joint_v=data.joint_vel[0],
                    plug_state=plug.data.root_state_w[0], fixture_state=socket.data.root_state_w[0],
                    robot_root=data.root_state_w[0], total_pair_force_w=pair_vectors[-1],
                    initial_plug_state=plug.data.default_root_state[0], initial_tcp=torch.cat((start,start_q),dim=1)[0])
            capture('stable')
            if first_frames is not None:
                return

    stop_reason = None
    if insertion is not None:
        from .insert_00015 import insert_held
        stop_reason = insert_held(ctx, robot, socket, plug, insertion, tcp_pose,
                                  lambda p, q: drive(closed, p, q), contacts, steps, touch=touch)
    else:
        if abs((tcp_pose()[0] - start)[0, 2].item() - 0.010) > 0.001:
            raise RuntimeError('TCP missed +10 mm')
        release_z = plug.data.root_link_pos_w[0, 2].item()
        for i in range(round((0.09 if mask_clip else 0.18) / dt)):
            advance(min(opened + 0.004, closed + (i + 1) * 0.04 * dt), 0.010)
            if mask_clip and i + 1 in (1, 2, 3, 4, 5, 7, 10, 15):
                capture(f'open_{i+1}')
        drop = release_z - plug.data.root_link_pos_w[0, 2].item()
        forces, _, _ = contacts()
        print(
            'RELEASE drop_mm',
            drop * 1000,
            'vz_m_s',
            plug.data.root_lin_vel_w[0, 2].item(),
            'pair_N',
            forces,
            flush=True,
        )
        if drop < 0.02 or max(forces) > 0.01 or plug.data.root_lin_vel_w[0, 2] >= 0:
            raise RuntimeError('Free release not observed')
        if observation is not None:
            capture('released')
            if mask_clip:
                clip.save()
    ik.reset()
    ik.set_command(torch.cat((start, start_q), dim=-1))
    reset_robot(robot, plug, q0, v0)
    torch.testing.assert_close(plug.data.root_state_w, plug_default)
    torch.testing.assert_close(data.joint_pos, q0)
    torch.testing.assert_close(data.joint_vel, v0)
    torch.testing.assert_close(data.joint_pos_target, q0)
    torch.testing.assert_close(data.joint_vel_target, v0)
    if insertion is not None:
        print('TOUCH_RESET_OK' if touch else 'INSERT_RESET_OK', flush=True)
        if stop_reason is not None:
            return stop_reason
        print('TOUCH_OK' if touch else 'INSERT_OK', flush=True)
    else:
        print('GRASP_OK', flush=True)
