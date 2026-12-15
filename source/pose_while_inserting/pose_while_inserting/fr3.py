"""Unloaded FR3 and Franka Hand in the 00015 scene (import after AppLauncher)."""
import torch

import isaaclab.sim as sim
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import quat_error_magnitude

from .automate_00015 import SceneConfig, create_scene, reset_plug


ARM = [f"fr3_joint{i}" for i in range(1, 8)]
FINGERS = ["fr3_finger_joint1", "fr3_finger_joint2"]
TCP = "fr3_hand_tcp"
ROBOT = ArticulationCfg(
    prim_path="/World/FR3",
    spawn=sim.UsdFileCfg(
        usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/FrankaRobotics/FrankaFR3/fr3.usd",
        rigid_props=sim.RigidBodyPropertiesCfg(disable_gravity=False),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.65, 0.0, 0.0),
        joint_pos=dict(zip(ARM, [0., -0.6, 0., -2., 0., 1.6, 0.7])) |
                  {name: 0.03 for name in FINGERS},
    ),
    actuators={
        "arm": ImplicitActuatorCfg(joint_names_expr=ARM, stiffness=1200., damping=80.),
        "hand": ImplicitActuatorCfg(joint_names_expr=FINGERS[:1], stiffness=6000., damping=80.),
        "mimic": ImplicitActuatorCfg(joint_names_expr=FINGERS[1:], stiffness=0., damping=0.),
    },
)


def tcp_jacobian_w(robot, link, arm, tcp_w, *, com, legacy_offset=None):
    """Fixed-base PhysX link COM Jacobian shifted to the measured TCP in W."""
    J = robot.root_physx_view.get_jacobians()[:, link - 1, :, arm].clone()
    if com:
        offset = tcp_w - robot.data.body_com_pos_w[:, link]
    elif legacy_offset is not None:
        offset = legacy_offset
    else:
        offset = tcp_w - robot.data.body_link_pos_w[:, link]
    J[:, :3] += torch.cross(J[:, 3:].mT, offset[:, None, :], dim=-1).mT
    return J


def reset_robot(robot, plug, q0, v0):
    robot.reset()
    robot.write_joint_state_to_sim(q0, v0)
    robot.set_joint_position_target(q0)
    robot.set_joint_velocity_target(v0)
    robot.set_joint_effort_target(torch.zeros_like(q0))
    reset_plug(plug)


def step_robot(app, sim_ctx, robot, socket, plug, arm, *, render=True):
    if not app.is_running():
        raise RuntimeError("Application stopped during FR3 check")
    compensation = robot.root_physx_view.get_gravity_compensation_forces()
    robot.set_joint_effort_target(compensation[:, arm], joint_ids=arm)
    robot.write_data_to_sim()
    sim_ctx.step(render=render)
    for body in (robot, socket, plug):
        body.update(sim_ctx.get_physics_dt())


def exercise(app, sim_ctx, robot, socket, plug, steps, unified_com=False):
    data = robot.data
    arm = robot.find_joints(ARM, preserve_order=True)[0]
    fingers = robot.find_joints(FINGERS, preserve_order=True)[0]
    tcp = robot.find_bodies(TCP)[0][0]
    if not robot.is_fixed_base:
        raise RuntimeError("FR3 must be fixed to world")
    follower = sim_ctx.stage.GetPrimAtPath(f"{ROBOT.prim_path}/fr3_hand/{FINGERS[1]}")
    mimic = follower.GetRelationship("physxMimicJoint:rotX:referenceJoint").GetTargets()
    if len(mimic) != 1 or mimic[0].name != FINGERS[0]:
        raise RuntimeError(f"Unexpected Franka Hand mimic reference: {mimic}")
    print("FR3", robot.joint_names, "mimic", mimic, flush=True)
    sim_ctx.set_camera_view(eye=(1.8, 1.5, 1.25), target=(0.55, 0., 0.35))
    ik = DifferentialIKController(DifferentialIKControllerCfg(command_type="pose", ik_method="dls"),
                                  num_envs=1, device=robot.device)
    q0, v0 = data.default_joint_pos.clone(), data.default_joint_vel.clone()

    def pose():
        return data.body_link_pose_w[:, tcp]

    def reset():
        reset_robot(robot, plug, q0, v0)
        ik.reset()
        ik.set_command(pose().clone())

    def step():
        step_robot(app, sim_ctx, robot, socket, plug, arm)

    def check_hold(label):
        peak_arm = peak_finger = 0.
        for _ in range(steps):
            step()
            delta = (data.joint_pos - q0).abs()
            torch.testing.assert_close(delta[:, arm], torch.zeros_like(delta[:, arm]), rtol=0, atol=0.01)
            torch.testing.assert_close(delta[:, fingers], torch.zeros_like(delta[:, fingers]), rtol=0, atol=0.001)
            peak_arm = max(peak_arm, delta[:, arm].max().item())
            peak_finger = max(peak_finger, delta[:, fingers].max().item())
        print(label, "peak_arm_rad", peak_arm, "peak_finger_m", peak_finger, flush=True)

    reset()
    check_hold("INITIAL_HOLD")
    # Both parts are near world x=0. Check every rigid link's collision/visual
    # extent at the initialized posture, independent of camera/fabric updates.
    from pxr import UsdGeom, Usd
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "proxy", "render"])
    min_robot_x = float("inf")
    for i, name in enumerate(robot.body_names):
        prim = sim_ctx.stage.GetPrimAtPath(f"{ROBOT.prim_path}/{name}")
        bounds = box.ComputeUntransformedBound(prim).ComputeAlignedRange()
        if not bounds.IsEmpty():
            radius = sum(max(abs(bounds.GetMin()[k]), abs(bounds.GetMax()[k]))**2 for k in range(3))**0.5
            min_robot_x = min(min_robot_x, data.body_link_pos_w[0, i, 0].item() - radius)
    max_part_x = max(box.ComputeWorldBound(sim_ctx.stage.GetPrimAtPath(b.cfg.prim_path))
                     .ComputeAlignedRange().GetMax()[0] for b in (socket, plug))
    if not 0 < min_robot_x - max_part_x < float("inf"):
        raise RuntimeError("Initial robot/part separation not established")
    print("INITIAL_X_GAP_LOWER_BOUND_M", min_robot_x - max_part_x, flush=True)

    for opening in (0.005, 0.035):
        robot.set_joint_position_target(q0.new_tensor([[opening]]), joint_ids=fingers[:1])
        for _ in range(steps):
            step()
        actual = data.joint_pos[:, fingers]
        print("FINGERS_M", actual.tolist(), flush=True)
        torch.testing.assert_close(actual, torch.full_like(actual, opening), atol=0.001, rtol=0)

    start = pose().clone()
    goal = start.clone()
    goal[:, 2] += 0.015  # world +Z, constant world orientation
    ik.set_command(goal)
    for _ in range(steps):
        current = pose()
        jac = tcp_jacobian_w(robot, tcp, arm, current[:, :3], com=unified_com)
        cmd = ik.compute(current[:, :3], current[:, 3:], jac, data.joint_pos[:, arm])
        robot.set_joint_position_target(cmd, joint_ids=arm)
        step()
    end = pose().clone()
    for label, measured in (("before", start), ("after", end)):
        print(label, "pose_w", measured.tolist(), "target_w", goal.tolist(),
              "error_m", torch.linalg.vector_norm(measured[:, :3]-goal[:, :3]).item(),
              "error_rad", quat_error_magnitude(measured[:, 3:], goal[:, 3:]).item(), flush=True)
    if not ((end[:, :3] - goal[:, :3]).norm() < 0.001 and
            quat_error_magnitude(end[:, 3:], goal[:, 3:]).item() < 0.01):
        raise RuntimeError("TCP did not reach the commanded pose")
    reset()
    torch.testing.assert_close(data.joint_pos, q0)
    torch.testing.assert_close(data.joint_vel, v0)
    torch.testing.assert_close(data.joint_pos_target, q0)
    torch.testing.assert_close(data.joint_vel_target, v0)
    torch.testing.assert_close(data.joint_effort_target, torch.zeros_like(q0))
    torch.testing.assert_close(ik.ee_pos_des, start[:, :3], atol=0.001, rtol=0)
    torch.testing.assert_close(ik.ee_quat_des, start[:, 3:], atol=0.002, rtol=0)
    check_hold("RESET_HOLD")
    torch.testing.assert_close(data.joint_vel, v0, atol=0.01, rtol=0)
    torch.testing.assert_close(plug.data.root_state_w, plug.data.default_root_state, atol=1e-5, rtol=0)
    print("FR3_OK", flush=True)


def run_scene(app, steps, device, *, action_profile="tcp-centric", xense=False, grasp=False, insert=False, touch=False, observe=False, rgb=False, mask_clip=None, reset_frames=False, sequences=False, joint_ppo=None, num_envs=None, rollout_budget=None, evaluation=None, reject_near_once=False, relocalize_near_once=False, pose_update_mode=None, fixed_prior=None, grasp_x_offset_mm=None, progress_reward=False, reward_profile='sdf-progress', execution_mode='nominal', execution_comparison=False, training_paths=None, log_force_only=False, reset_distribution='original', zero_hold_factor='baseline', payload_probe=None, probe_external_forces=False, solver_probe=None, unified_com=False, reference_memory_check=False, success_terminal=False, initial_frames=None):
    zero_hold = joint_ppo == "near-hole-zero-hold"
    if zero_hold or payload_probe:
        rim = payload_probe == "rim"
        joint_ppo = "hybrid-parallel-evaluate" if rim else "near-hole-parallel-evaluate"
        progress_reward, reset_distribution = True, "original" if rim else "success_neighborhood"
        allowed_modes = ('nominal', 'bounded-reference') if reference_memory_check else ('nominal',)
        if execution_mode not in allowed_modes or log_force_only:
            raise ValueError("Invalid execution probe mode or disabled physical protection")
    insert = insert or touch or sequences or bool(joint_ppo)
    grasp = grasp or insert or observe
    cfg = (SceneConfig(disable_plug_gravity=False, dt=1/240, contact_offset=0.00025)
           if grasp else SceneConfig())
    if insert:
        from dataclasses import replace
        cfg = replace(cfg, socket_pos=(1.041, -0.003, 0.504),
                      socket_quat=(0.9940972, -0.0042615, -0.0997424, 0.0424731))
    if mask_clip or reset_frames:
        from dataclasses import replace
        # Keep recorded frames inside the existing Fixture SDF and jaws clear of the socket.
        cfg = replace(cfg, socket_pos=(1.043, 0, 0.482), initial_pos=(0, 0, 0.028))
    if sequences or joint_ppo:
        # Touch checks start over the rim; policy episodes start over the opening.
        from scipy.spatial.transform import Rotation
        import numpy as np
        rotation = Rotation.from_quat(np.roll(cfg.socket_quat,-1))
        socket_world = np.array([1.04318035,0.,.54356784])-rotation.apply([.00510 if sequences or joint_ppo=='check' else .00015,0.,.0264])
        cfg = replace(cfg, socket_pos=tuple(socket_world))
    sim_cfg = sim.SimulationCfg(dt=cfg.dt, device=device)
    if probe_external_forces:
        if sim_cfg.physx.solver_type != 1 or payload_probe not in ('pos-z', 'neg-z'):
            raise ValueError("Per-iteration forces comparison requires TGS and a signed Z probe")
        sim_cfg.physx.enable_external_forces_every_iteration = True
    reference_policy = execution_mode == "bounded-reference" and not reference_memory_check
    if solver_probe == "pgs-32-16" or reference_policy:
        sim_cfg.physx.solver_type = 0
    sim_ctx = sim.SimulationContext(sim_cfg)
    nenv = num_envs or {"fast-reset-bench": 4, "infra-double": 2, "infra-four": 4, "near-hole-parallel-train": 4}.get(joint_ppo, 1)
    scene = None
    root = "/World"
    if nenv > 1:
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        # Clone the USDs and parse each into the same GPU PhysX scene. The Sim 5.1
        # native replication binding retains a Python callback past interpreter teardown.
        scene = InteractiveScene(InteractiveSceneCfg(num_envs=nenv, env_spacing=2.0, replicate_physics=False))
        root = scene.env_prim_paths[0]
    socket, plug = create_scene(sim_ctx, cfg, root)
    robot_cfg = ROBOT.replace(prim_path=root + "/FR3")
    if xense or grasp:
        from .xense import INITIAL, install, check_motion
        robot_cfg.init_state.joint_pos.update(dict.fromkeys(FINGERS, INITIAL))
    if grasp:
        from .grasp_00015 import FORCE_LIMIT, physical_hand, demonstrate
        robot_cfg.actuators["hand"] = ImplicitActuatorCfg(
            joint_names_expr=FINGERS[:1], stiffness=8000., damping=45.,
            effort_limit_sim=FORCE_LIMIT, velocity_limit_sim=0.06,
        )
    robot = Articulation(robot_cfg)
    try:
        if xense or grasp:
            install(sim_ctx.stage, robot_cfg.prim_path)
        if grasp:
            faces = physical_hand(sim_ctx.stage, robot_cfg.prim_path, gel_friction=cfg.friction if rgb else None)
        if insert:
            from .insert_00015 import enable_reports
            enable_reports(sim_ctx.stage, robot.cfg.prim_path, plug.cfg.prim_path)
        if solver_probe == 'tgs-32-1':
            from pxr import PhysxSchema
            api = PhysxSchema.PhysxArticulationAPI(sim_ctx.stage.GetPrimAtPath(robot_cfg.prim_path))
            api.CreateSolverVelocityIterationCountAttr().Set(1)
        observation = None
        if observe:
            from .ws_observation import PairedObservation, install as install_observation
            sensor = install_observation(sim_ctx.stage, robot_cfg.prim_path, create_sensor=scene is None)
            if sensor is not None:
                observation = PairedObservation(sensor, rgb_device=device if rgb else None)
        if scene is not None:
            from .parallel_scene import run_clones
            return run_clones(app, sim_ctx, scene, robot, socket, plug, faces, joint_ppo,rollout_budget, action_profile=action_profile, success_terminal=success_terminal,progress_reward=progress_reward, reward_profile=reward_profile, execution_mode=execution_mode, training_paths=training_paths, reset_distribution=reset_distribution, log_force_only=log_force_only)
        sim_ctx.reset()
        if joint_ppo:
            from .ppo_env import AssemblyEnv
            infra = joint_ppo if joint_ppo.startswith('infra-') else None
            if infra:
                joint_ppo = 'near-hole-train'
            near_hole = joint_ppo.startswith('near-hole-')
            if near_hole:
                joint_ppo = joint_ppo.replace('near-hole-', 'hybrid-v2-', 1)
            scaled_hybrid = joint_ppo.startswith('hybrid-v2-')
            if scaled_hybrid:
                joint_ppo = joint_ppo.replace('hybrid-v2-', 'hybrid-', 1)
            env=AssemblyEnv(app,sim_ctx,robot,socket,plug,faces,observation,
                            reset_distribution=reset_distribution, log_force_only=log_force_only, execution_mode=execution_mode, progress_reward=progress_reward, reward_profile=reward_profile, hybrid=joint_ppo.startswith('hybrid-'), scaled_hybrid=scaled_hybrid, near_hole=near_hole,
                            stabilized=joint_ppo not in ('check', 'slip-check'),
                            entry_reset=joint_ppo in ('train', 'evaluate', 'continue', 'continue-eval', 'reset-check', 'reward-check', 'hybrid-check', 'hybrid-train', 'hybrid-continue', 'hybrid-evaluate', 'hybrid-parallel-evaluate', 'hybrid-progress-check'))
            env.action_profile = action_profile
            env.success_terminal = success_terminal
            env.unified_com = unified_com or reference_policy
            if reference_policy:
                env.enable_reference_policy()
            try:
                if initial_frames is not None:
                    initial_frames(env)
                elif zero_hold or payload_probe:
                    from .execution_check import hold_or_motion_probe
                    env.fast_reset = not rim
                    hold_or_motion_probe(env, 'payload' if payload_probe else zero_hold_factor, payload_probe, solver_probe, reference_memory_check)
                elif joint_ppo == "hybrid-progress-check":
                    from .progress_check import check
                    env.fast_reset = True
                    check(env)
                elif infra:
                    from .infra_bench import run_benchmark
                    run_benchmark(env, infra)
                elif near_hole and joint_ppo == 'hybrid-check':
                    from .joint_ppo import run
                    run(env, 'near-hole-check')
                elif joint_ppo == 'hybrid-check':
                    from .blind_check import check
                    check(env)
                elif joint_ppo == 'reward-check':
                    env.check_reward()
                elif joint_ppo == 'reset-check':
                    env.check_reset(joint_ppo)
                elif joint_ppo == 'contact-timing':
                    env.contact_timing()
                elif joint_ppo == 'reach':
                    env.reset(51000)
                    env.aligned_path(0.)
                elif joint_ppo == 'check':
                    env.check()
                elif joint_ppo in ('slip-check','slip-recheck'):
                    env.diagnose_slip()
                else:
                    from .joint_ppo import run
                    env.fast_reset = evaluation is not None
                    if grasp_x_offset_mm is not None:
                        env.grasp_x_offset_mm = grasp_x_offset_mm
                    run(env, joint_ppo, evaluation=evaluation, reject_near_once=reject_near_once, relocalize_near_once=relocalize_near_once, pose_update_mode=pose_update_mode, fixed_prior=fixed_prior, execution_comparison=execution_comparison)
            finally:
                env.close()
            return
        if sequences:
            from .sequence_capture import SequenceCapture, SPLITS, DIRECTORY
            records = SequenceCapture()
            parked = plug.data.default_root_state.clone()
            for episode in range(len(SPLITS)):
                if (DIRECTORY/f'episode_{episode:02d}.npz').is_file():
                    continue
                plug.data.default_root_state.copy_(parked)
                reset_robot(robot, plug, robot.data.default_joint_pos, robot.data.default_joint_vel)
                sim_ctx.forward()
                demonstrate(app,sim_ctx,robot,socket,plug,steps,faces,observation=observation,
                            sequence=records,episode=episode)
            return
        if reset_frames == 'signed-grasp':
            from .signed_grasp import collect
            return collect(app, sim_ctx, robot, socket, plug, steps, faces, observation)
        if reset_frames:
            from .ws_observation import FirstFrames
            records = FirstFrames(expanded=(reset_frames == 'expanded'))
            parked = plug.data.default_root_state.clone()
            for episode in range(records.count):
                plug.data.default_root_state.copy_(parked)
                reset_robot(robot, plug, robot.data.default_joint_pos, robot.data.default_joint_vel)
                sim_ctx.forward()
                demonstrate(app, sim_ctx, robot, socket, plug, steps, faces, observation=observation,
                            first_frames=records, episode=episode)
            records.save()
            return
        if grasp:
            return demonstrate(app, sim_ctx, robot, socket, plug, steps, faces, insertion=cfg if insert else None, touch=touch, observation=observation, mask_clip=mask_clip)
        elif xense:
            check_motion(app, sim_ctx, robot, socket, plug, steps)
        else:
            exercise(app, sim_ctx, robot, socket, plug, steps, unified_com)
    finally:
        del robot, socket, plug
