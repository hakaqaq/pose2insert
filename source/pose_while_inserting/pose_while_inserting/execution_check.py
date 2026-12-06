"""Frozen-policy execution comparison and bounded simulation-only contact continuation."""
import math
import torch

import numpy as np
from isaaclab.utils.math import quat_apply, quat_error_magnitude, subtract_frame_transforms

from .joint_ppo import collect, csvout
from .ppo_env import vec
from .ws_observation import _matrix


class ContactTrace:
    def __init__(self, extend):
        self.extend = extend
        self.rows = []
        self.first = None

    def record(self, env, action, substep, loads, net, relative, errors, reason):
        ax, xy, angle = errors
        delta = relative[0] + quat_apply(relative[1], env.grip_P) - env.initial_point
        motion = delta.norm().item()
        rotation = quat_error_magnitude(relative[1], env.initial_grasp[1]).item()
        limits = env.cfg
        flags = (net > limits.net_limit_N, loads[0] > limits.normal_limit_N,
                 motion > limits.grip_limit_m, rotation > limits.grip_limit_rad)
        step = int(env.ctx.current_time_step_index)
        fingers = np.asarray(env.contacts()[0], dtype=float)
        pose = subtract_frame_transforms(*env.fixture, env.plug.data.root_link_pos_w,
                                         env.plug.data.root_link_quat_w)
        penetration = max(0., -float(env.reward._phi(env.reward.socket, _matrix(*pose).numpy()).min()))
        row = dict(physics=step, action_step=env.count + 1, substep=substep + 1,
                   action=action.copy(), tcp_F=vec(env.measured()), desired_F=vec(env.desired),
                   plug_TCP=vec(relative), grip_displacement_mm=motion*1000, rotation_deg=math.degrees(rotation),
                   axial_mm=ax*1000, lateral_mm=xy*1000, angle_deg=math.degrees(angle),
                   net_N=net, normal_N=loads[0], hand_N=max(loads[1:]), finger_N=fingers,
                   flags=flags, penetration_mm=penetration*1000, capture_step=env.reward.capture_step,
                   success_step=env.reward.success_step)
        if not all(np.isfinite(x).all() for x in row.values()):
            raise FloatingPointError("Nonfinite physical execution trace")
        self.rows.append(row)
        if self.first is None and any(flags):
            self.first = len(self.rows) - 1
        if not self.extend or reason == "hand_socket":
            return reason
        if penetration > limits.interpen_thresh_m:
            return "diagnostic_penetration"
        # Conservative support check: stop on loss of bilateral support, even if a
        # full drop has not been established. Never continue with a detached part.
        if min(fingers) <= 0.05:
            return "diagnostic_bilateral_support_lost"
        if self.first is not None and step - self.rows[self.first]["physics"] >= 60:
            return "diagnostic_window"
        return "" if reason in ("overload", "grasp_slip") else reason

    def summarize(self, env, episode, checkpoint, directory):
        rows = self.rows
        mode = env.execution_mode
        seed = episode.seed
        name = f"{mode}_{seed}" + ("_continued" if self.extend else "")
        output = dict(mode=mode, seed=seed, continuation=self.extend, checkpoint=str(checkpoint),
                      handed_off=episode.init_id >= 0, reset_error=getattr(episode, 'reset_error', None), init_id=episode.init_id,
                      actions=len(episode.transitions), reason=episode.reason,
                      capture=bool(rows and rows[-1]["capture_step"] >= 0),
                      success=bool(rows and rows[-1]["success_step"] >= 0))
        output["log_force_only"] = env.log_force_only
        output.update(getattr(episode, "force_stats", {}))
        if not rows:
            return output
        np.savez_compressed(directory / f"{name}.npz", **{k: np.asarray([r[k] for r in rows]) for k in rows[0]})
        deepest = min(rows, key=lambda r:r["axial_mm"])
        captured = [r for r in rows if r["capture_step"] >= 0]
        output.update(deepest_axial_mm=deepest["axial_mm"], deepest_xy_mm=deepest["lateral_mm"],
                      deepest_angle_deg=deepest["angle_deg"],
                      peak_net_N=max(r["net_N"] for r in rows), peak_normal_N=max(r["normal_N"] for r in rows),
                      max_grip_mm=max(r["grip_displacement_mm"] for r in rows),
                      max_rotation_deg=max(r["rotation_deg"] for r in rows))
        if captured:
            output.update(advance_mm=captured[0]["axial_mm"]-min(r["axial_mm"] for r in captured),
                          end_advance_mm=captured[0]["axial_mm"]-rows[-1]["axial_mm"])
        if self.first is not None:
            first = rows[self.first]
            output.update(would_stop_action=first["action_step"], would_stop_substep=first["substep"],
                          flags=",".join(k for k,v in zip(("net","normal","grip","rotation"),first["flags"]) if v),
                          extra_actions=rows[-1]["action_step"]-first["action_step"],
                          extra_ticks=rows[-1]["physics"]-first["physics"],
                          tail_advance_mm=first["axial_mm"]-rows[-1]["axial_mm"])
        return output


def compare(env, models, renderer, library, extractor, bg, checkpoint, seeds, directory, *, single_mode=False):
    records = []

    def rollout(mode, seed, extend=False):
        env.execution_mode = mode
        trace = env.execution_probe = ContactTrace(extend)
        try:
            episode = collect(env, models, renderer, library, extractor, bg, seed, env.cfg.horizon-1, True)
        finally:
            env.execution_probe = None
        records.append(trace.summarize(env, episode, checkpoint, directory))
        csvout("execution.csv", records)
        print("EXECUTION_RESULT", records[-1], flush=True)

    for mode in ((env.execution_mode,) if single_mode else ("leaky", "nominal")):
        for seed in seeds:
            rollout(mode, seed)
    if single_mode:
        return
    for kind in ("overload", "grasp_slip"):
        example = next((r for r in records if r["mode"] == "nominal" and not r["continuation"]
                        and r["reason"] == kind), None)
        if example is not None:
            rollout("nominal", example["seed"], extend=True)


@torch.no_grad()
def policy_probe(models, renderer, directory, tag, comparison=None):
    """Two internally recurrent perceptions; actor outputs never enter the archived history."""
    from copy import deepcopy
    import torch
    from .joint_ppo import JOINT_CACHE, Episode, advance

    perceptions = [models[:2]]
    actors = [models[2]]
    device = next(models[2].parameters()).device
    if comparison:
        weights = torch.load(comparison, weights_only=True, map_location=device)
        enc, dec, actor = [deepcopy(m) for m in models[:3]]
        for key, m in zip(('encoder', 'decoder', 'actor'), (enc, dec, actor)):
            m.load_state_dict(weights[key])
        perceptions.append((enc, dec))
        actors.append(actor)
    data = {}
    for seed in range(21001, 21005):
        path = JOINT_CACHE / f'fast-reset-parallel-v1/batched64-v1/validation/27/eval_{seed}.npz'
        with np.load(path) as src:
            d = Episode.restore(src, device).d
        for i, (enc, dec) in enumerate(perceptions):
            pose, features = None, {}
            rows = []
            for t in range(20):
                detail = {}
                pose, status = advance(renderer, enc, dec, d, t, pose, features, enc.cfg.history, details=detail)
                if status != 'ok':
                    raise RuntimeError(f"probe {seed} frame {t}: {status}")
                low = d['low'][t:t+1]
                u, goal = actors[0].geometry_input(low, pose)
                means = [actor(detail['memory'][:, -1], low, pose) for actor in actors]
                rows.append(torch.cat([pose, goal, u, *means], dim=1)[0].cpu().numpy())
            data[f's{seed}_p{i}'] = np.stack(rows)
    data['std'] = np.stack([m.log_std.detach().clamp(-5,1).exp().cpu().numpy() for m in actors])
    np.savez_compressed(directory / f'probe_{tag}.npz', **data)
    return [float(np.tanh(data[f's{seed}_p0'][:, 7+7+41+2]).mean()) for seed in range(21001,21005)]


def confirm_capture(checkpoint, directory):
    import subprocess
    import sys
    import csv
    from pathlib import Path

    directory.mkdir(exist_ok=True)
    cmd = [sys.executable, "scripts/run_00015.py", "--joint-ppo", "near-hole-parallel-evaluate",
           "--execution-mode", "nominal", "--headless", "--enable_cameras", "--progress-reward",
           "--checkpoint", str(checkpoint), "--result-dir", str(directory),
           "--kit_args=--/persistent/isaac/asset_root/cloud="+str(Path.home()/'.cache/pose_while_inserting/official'),
           "--eval-seeds", *map(str,range(21001,21005))]
    with (directory/"evaluation.log").open("w") as stream:
        subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)
    with (directory/"evaluation.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["seed"]) for r in rows] == list(range(21001,21005))
    return dict(handoffs=sum(r["handoff"] == 'True' for r in rows),
                captures=sum(int(r["first_capture_step"]) > 0 for r in rows))


def kinematic_snapshot(env):
    """Copy native buffers at one physics tick. Poses use world coordinates and wxyz."""
    robot, hand = env.robot, env.hand
    view = robot.root_physx_view
    data = dict(q=view.get_dof_positions()[0], qd=view.get_dof_velocities()[0],
                J_raw_W=view.get_jacobians()[0], tcp_W=torch.cat(env.tcp(), dim=1)[0],
                hand_W=robot.data.body_link_pose_w[0, hand],
                hand_com_W=robot.data.body_com_pose_w[0, hand],
                hand_com_twist_W=view.get_link_velocities()[0, hand])
    return dict(tick=env.ctx.current_time_step_index,
                **{k: v.detach().cpu().numpy().copy() for k, v in data.items()})


def kinematic_config(env):
    from pxr import PhysxSchema, UsdPhysics
    context = env.ctx.get_physics_context()
    scene = context._physx_scene_api
    cfg = dict(solver=context.get_solver_type(), fixed_base=env.robot.is_fixed_base,
               arm=env.arm, hand=env.hand, jacobian_reference='com', joint_names=env.robot.joint_names,
               body_names=env.robot.body_names, hand_jacobian_row=env.hand - 1,
               scene={name: getattr(scene, 'Get' + name + 'Attr')().Get() for name in
                      ('EnableExternalForcesEveryIteration', 'MinPositionIterationCount',
                       'MaxPositionIterationCount', 'MinVelocityIterationCount', 'MaxVelocityIterationCount')})
    view = env.robot.root_physx_view
    cfg['joint_parameters'] = {name: getattr(view, 'get_dof_' + name)()[0].tolist()
                               for name in ('limits', 'stiffnesses', 'dampings', 'armatures', 'friction_properties',
                                            'friction_coefficients', 'max_forces', 'max_velocities')}
    cfg['joint_parameters']['soft_limits'] = env.robot.data.soft_joint_pos_limits[0].tolist()
    cfg['reset_com_jacobian'] = env.unified_com
    cfg['actor_iterations'] = {}
    for prim in env.ctx.stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            api = PhysxSchema.PhysxArticulationAPI(prim)
        elif prim.HasAPI(UsdPhysics.RigidBodyAPI) and any(
                prim.GetPath().HasPrefix(actor.cfg.prim_path) for actor in (env.plug, env.socket)):
            api = PhysxSchema.PhysxRigidBodyAPI(prim)
        else:
            continue
        cfg['actor_iterations'][str(prim.GetPath())] = [
            api.GetSolverPositionIterationCountAttr().Get(), api.GetSolverVelocityIterationCountAttr().Get()]
    return cfg


@torch.no_grad()
def hold_or_motion_probe(env, factor, motion, solver_probe=None, reference_check=False):
    """Independent physical trials; only the rim test starts from the validated loaded rim."""
    from .ppo_env import CACHE

    from .sequence_capture import STRIDE, ACTION_M

    rim = motion == 'rim'
    # Same physical command magnitudes and trigger as AssemblyEnv.check().
    dt_action = STRIDE * env.ctx.get_physics_dt()
    approach = -.001 * dt_action / ACTION_M
    retreat = .003 * dt_action / ACTION_M
    seed = 51010 if rim else 35082
    if factor == 'velocity-fd':
        env.effort_trace = []  # Retrieve the physical sample immediately preceding handoff.
    if solver_probe:
        print("SOLVER_SETUP", kinematic_config(env), flush=True)
    env.reset(seed)
    if factor == 'velocity-fd':
        last = env.effort_trace[-1]
        assert last['tick'] == env.start_physics_step
        env.velocity_prior_B = env.desired[0].new_tensor([last['tcp_before_B']])
    elif factor == 'payload':
        mass = env.plug.root_physx_view.get_masses().item()
        env.support_force_W = -mass * env.desired[0].new_tensor([env.ctx.cfg.gravity])
    elif factor == 'fixed-target':
        env.handoff_target = tuple(x.clone() for x in env.measured())
    env.zero_hold_factor = factor
    kinematics = motion in ('pos-z', 'neg-z')
    if kinematics or solver_probe:
        config = kinematic_config(env)
        if solver_probe:
            expected = ('PGS', 16) if solver_probe == 'pgs-32-16' else ('TGS', 1)
            assert (config['solver'], config['actor_iterations']['/World/FR3'][1]) == expected
            assert config['actor_iterations']['/World/FR3'][0] == 32
            assert not config['scene']['EnableExternalForcesEveryIteration']
        if kinematics:
            env.kinematic_snapshot = kinematic_snapshot
    start = env.contact_snapshot()
    initial_tcp = vec(env.measured())
    env.effort_trace = []
    actions, forces, reasons, phases, end_loads = [], [], [], [], []
    weak_rim = rim and reference_check
    env.trace_rim_load = weak_rim
    trigger_normal_N, required_ticks = 0.03, 5
    contact_ticks = 0
    trigger_tick = -1
    phase = 'clear' if weak_rim else 'rim_hold'
    phase_steps = 0
    trigger = {}
    trigger_z = None
    action_budget = (env.cfg.horizon - 1) if reference_check else (240 if rim else 64)
    for i in range(action_budget):
        action = np.zeros(6, dtype=np.float32)
        if rim:
            action[2] = {'rim_hold': 0., 'clear': retreat, 'approach': approach,
                         'withdraw': retreat, 'clear_hold': 0.}[phase]
        elif motion and motion != 'zero' and i < 8:
            phase = 'pulse'
            sign, axis = motion.split('-')
            action[{'x': 0, 'y': 1, 'z': 2, 'ry': 4}[axis]] = .10 if sign == 'pos' else -.10
        else:
            phase = 'zero'
        phases.append(phase)
        _, _, term, trunc, info = env.step(action)
        actions.append(action)
        forces.append([info['net_N'], info['lip_N'], info['hand_N'], *env.contacts()[0]])
        reasons.append(info['reason'])
        if rim:
            snap = env.contact_snapshot()
            end_loads.append(snap['socket_normal_load_N'])
        if term or trunc:
            break
        if rim:
            phase_steps += 1
            z = snap['plug_pos_F_mm'][2]
            if weak_rim and phase == 'approach':
                for row in env.effort_trace[-info['substeps']:]:
                    contact_ticks = contact_ticks + 1 if row['rim_forces_N'][1] >= trigger_normal_N else 0
                    if contact_ticks == required_ticks and trigger_tick < 0:
                        trigger_tick = row['tick']
            if phase == 'rim_hold' and phase_steps == 8:
                phase = 'clear'
            elif phase == 'clear' and z >= start['plug_pos_F_mm'][2] + .08 and info['lip_N'] < 1e-4:
                phase = 'approach'
            elif phase == 'approach' and (trigger_tick >= 0 if weak_rim else info['lip_N'] >= .5):
                trigger, trigger_z = snap, z
                phase = 'withdraw'
            elif phase == 'withdraw' and z >= trigger_z + .08 and info['lip_N'] < 1e-4:
                phase = 'clear_hold'
            elif phase == 'clear_hold' and phase_steps == 16:
                break
            if phase != phases[-1]:
                phase_steps = 0
    rows, env.effort_trace = env.effort_trace, None
    env.kinematic_snapshot = None
    env.trace_rim_load = False
    path = CACHE / 'oracle-easy-v1/zero-hold'
    path.mkdir(parents=True, exist_ok=True)
    dest = path / (f'{seed}.npz' if factor == 'baseline' else f'{seed}-{factor}.npz')
    if motion:
        path = CACHE / 'oracle-easy-v1/payload-motion'
        path.mkdir(exist_ok=True)
        dest = path / f'{seed}-{motion}.npz'
    if factor == 'payload' and not kinematics:
        dest = dest.with_stem(dest.stem + '-com')
    import json
    extra = {}
    if kinematics:
        flag = config['scene']['EnableExternalForcesEveryIteration']
        path = path / 'kinematics'
        path.mkdir(exist_ok=True)
        dest = path / f'{seed}-{motion}-com-external-{int(flag)}.npz'
        extra['kinematic_config'] = json.dumps(config)
    if solver_probe:
        path = CACHE / 'oracle-easy-v1/solver-diagnostic-v1'
        path.mkdir(parents=True, exist_ok=True)
        if env.unified_com:
            path = path / 'unified-com'
            path.mkdir(exist_ok=True)
        extra['kinematic_config'] = json.dumps(config)
        dest = path / f'{seed}-{solver_probe}-{motion}.npz'
    if reference_check:
        path = CACHE / 'oracle-easy-v1/reference-memory-v1'
        path.mkdir(parents=True, exist_ok=True)
        dest = path / f'{seed}-{env.execution_mode}-{motion}.npz'
        extra.update(execution_mode=env.execution_mode, carry_m=env.cfg.carry_m, carry_rad=env.cfg.carry_rad,
                     trigger_tick=trigger_tick)
        if weak_rim:
            extra.update(trigger_normal_N=trigger_normal_N, required_contact_ticks=required_ticks)
    np.savez_compressed(dest, **extra, phases=phases, endpoint_normal_N=end_loads,
        initial_contact=json.dumps(start), trigger_contact=json.dumps(trigger), **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
        factor=factor, actions=actions, forces=forces, reasons=reasons, initial_tcp_F=initial_tcp,
        initial_plug_F=np.r_[np.array(start['plug_pos_F_mm']) / 1000, start['plug_quat_F_wxyz']],
        T_W_F=env.T_W_F, T_W_B=_matrix(env.robot.data.root_link_pos_w, env.robot.data.root_link_quat_w).numpy(),
        gravity_W=env.ctx.cfg.gravity, plug_mass_kg=env.plug.root_physx_view.get_masses().item(),
        dt=env.ctx.get_physics_dt(), success_action=env.reward.success_step)
    print("PAYLOAD_MOTION" if motion else "ZERO_HOLD", dest, len(actions), len(rows), reasons[-1], flush=True)
