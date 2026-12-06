"""Summarize a payload-motion-check Z pulse from synchronized native physics samples."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def pose_delta_world(before, after):
    angular = (Rotation.from_quat(after[:, [4, 5, 6, 3]]) *
               Rotation.from_quat(before[:, [4, 5, 6, 3]]).inv()).as_rotvec()
    return np.column_stack((after[:, :3] - before[:, :3], angular))


def shift(twist, offset):
    return np.column_stack((twist[:, :3] + np.cross(twist[:, 3:], offset), twist[:, 3:]))


def motion_summary(data):
    tick_phases = data['phases'][data['action_index'] - 1]
    spans = {}
    for phase in dict.fromkeys(tick_phases):
        indices = np.flatnonzero(tick_phases == phase)
        spans[phase] = (indices[0], indices[-1] + 1)
    if spans.get('zero', (0, 0))[1] == len(tick_phases):
        spans['last16'] = (max(spans['zero'][0], len(tick_phases) - 80), len(tick_phases))
    result = dict(force_peaks_N=data['forces'][:, :3].max(axis=0).tolist(),
                  finger_load_min_N=data['forces'][:, 3:].min(axis=0).tolist(),
                  actions=len(data['actions']), stop_reason=str(data['reasons'][-1]))
    if len(data['endpoint_normal_N']):
        result['rim_loads'] = {}
        for phase in spans:
            mask = data['phases'] == phase
            result['rim_loads'][phase] = dict(actions=int(mask.sum()),
                                              peak_net_normal_N=data['forces'][mask, :2].max(axis=0).tolist(),
                                              first_last_normal_N=data['endpoint_normal_N'][mask][[0, -1]].tolist())
    if 'execution_mode' in data:
        result['execution_mode'] = str(data['execution_mode'])
        result['success_action'] = int(data['success_action'])
        for label, count in (('first64', 64), ('full', len(data['actions']))):
            if count <= len(data['actions']):
                stop = np.searchsorted(data['action_index'], count, side='right')
                tail = np.searchsorted(data['action_index'], max(1, count-15))
                spans[label] = (0, stop)
                spans[label + '_last16'] = (tail, stop)
        if 'rim_forces_N' in data:
            result['trigger_tick'] = int(data['trigger_tick'])
            for phase, stats in result['rim_loads'].items():
                ticks = np.flatnonzero(tick_phases == phase)
                stats['physical_ticks'] = data['tick'][ticks[[0,-1]]].tolist()
                loads = data['rim_forces_N'][ticks]
                stats['finger_min_N'] = loads[:, 2:].min(0).tolist()
                if phase in ('clear', 'withdraw'):
                    # Report both the starting load and sustained clearance after the actual command.
                    stats['pre_command_normal_N'] = (float(data['rim_forces_N'][ticks[0]-1, 1]) if ticks[0]
                        else json.loads(str(data['initial_contact']))['socket_normal_load_N'])
                    clear_windows = np.flatnonzero(np.convolve((loads[:, 1] < 1e-4).astype(int),
                                                               np.ones(5, dtype=int), mode='valid') == 5)
                    stats['steps_to_five_clear_ticks'] = int(clear_windows[0]+5) if clear_windows.size else None
    for name in ('tcp', 'plug'):
        states = np.vstack((data[f'initial_{name}_F'], data[f'{name}_after_F'])).astype(float)
        result[name] = {}
        for phase, (start, stop) in spans.items():
            delta = pose_delta_world(states[start:start+1], states[start+1:stop+1])
            xyz = 1000*delta[:, :3]
            rot = np.rad2deg(delta[:, 3:])
            result[name][phase] = dict(xyz_mm=xyz[-1].tolist(), xy_mm=np.linalg.norm(xyz[-1, :2]),
                                       rotvec_deg=rot[-1].tolist(), angle_deg=np.linalg.norm(rot[-1]),
                                       peak_mm=np.linalg.norm(xyz, axis=1).max(),
                                       peak_deg=np.linalg.norm(rot, axis=1).max())
    return result


def summary(data):
    cfg = json.loads(str(data['kinematic_config']))
    arm, row = cfg['arm'], cfg['hand_jacobian_row']
    dt = float(data['dt'])
    assert cfg['fixed_base'] and cfg['body_names'][row + 1] == 'fr3_hand'
    np.testing.assert_array_equal(data['tick_after'], data['tick_before'] + 1)
    np.testing.assert_array_equal(data['tick_after'], data['tick'])
    np.testing.assert_array_equal(data['tick_after'][:-1], data['tick_before'][1:])
    n = int(np.count_nonzero(data['phases'][data['action_index'] - 1] == 'pulse'))
    assert n == 40
    for field in ('q', 'qd', 'J_raw_W', 'tcp_W', 'hand_W', 'hand_com_W', 'hand_com_twist_W'):
        np.testing.assert_array_equal(data[field + '_after'][:-1], data[field + '_before'][1:])

    def read(field, side):
        return data[field + '_' + side][:n].astype(float)

    dq = (read('q', 'after') - read('q', 'before'))[:, arm]
    tcp_delta = pose_delta_world(read('tcp_W', 'before'), read('tcp_W', 'after'))
    z_world = data['T_W_F'][:3, 2].flatten()
    rms = lambda x: float(np.sqrt(np.mean(np.sum(x * x, axis=1))))
    sum_z_mm = lambda x: float(1000 * (x[:, :3] @ z_world).sum())
    maps, qds = [], []
    result = dict(config=cfg, pulse_steps=n, actual_z_mm=sum_z_mm(tcp_delta))
    for side in ('before', 'after'):
        raw = read('J_raw_W', side)[:, row][:, :, arm]
        tcp, hand, com = (read(k, side)[:, :3] for k in ('tcp_W', 'hand_W', 'hand_com_W'))
        qd = read('qd', side)[:, arm]
        qds.append(qd)
        lever = tcp - (com if cfg.get('jacobian_reference') == 'com' else hand)
        jac = raw.copy()
        jac[:, :3] += np.cross(raw[:, 3:].transpose(0, 2, 1), lever[:, None]).transpose(0, 2, 1)
        maps.append(jac)
        native = shift(read('hand_com_twist_W', side), tcp - com)
        jv = (jac @ qd[:, :, None]).squeeze(-1)
        jdelta = (jac @ dq[:, :, None]).squeeze(-1)
        native_com = read('hand_com_twist_W', side)
        raw_twist = (raw @ qd[:, :, None]).squeeze(-1)
        result[side] = dict(raw_Jqd_minus_native_com_rms_mm_s=1000*rms((raw_twist-native_com)[:, :3]),
                            Jdq_z_mm=sum_z_mm(jdelta), Jqd_dt_z_mm=sum_z_mm(jv * dt),
                            native_dt_z_mm=sum_z_mm(native * dt),
                            native_minus_Jqd_rms_mm_s=1000*rms((native-jv)[:, :3]),
                            native_minus_Jqd_rms_rad_s=rms((native-jv)[:, 3:]),
                            dq_minus_qd_dt_rms_urad=1e6*rms(dq-qd*dt))
        if side == 'before':
            jv_b = jv.reshape(-1, 2, 3) @ data['T_W_B'][:3, :3]
            np.testing.assert_allclose(jv_b.reshape(-1, 6), data['jacobian_velocity_B'][:n], atol=1e-6)
    midpoint_dq = (0.5*(maps[0]+maps[1]) @ dq[:, :, None]).squeeze(-1)
    err = midpoint_dq - tcp_delta
    result.update(Jdq_position_error_rms_um=1e6*rms(err[:, :3]),
                  actual_position_increment_rms_um=1e6*rms(tcp_delta[:, :3]),
                  Jdq_rotation_error_rms_urad=1e6*rms(err[:, 3:]),
                  actual_rotation_increment_rms_urad=1e6*rms(tcp_delta[:, 3:]),
                  joint_delta_mrad=(1000*dq.sum(axis=0)).tolist(),
                  integrated_joint_velocity_mrad=(500*dt*(qds[0]+qds[1]).sum(axis=0)).tolist(),
                  actual_joint_increment_rms_urad=1e6*rms(dq),
                  dq_minus_trapezoid_qd_dt_rms_urad=1e6*rms(dq - .5*(qds[0]+qds[1])*dt))
    result.update(motion_summary(data))
    joint4 = data['q_before'][:n, arm[3]]
    singular = np.linalg.svd(data['J_B'][0], compute_uv=False)
    command = data['command'][:n, 3]
    result.update(Jqd_trapezoid_z_mm=.5*(result['before']['Jqd_dt_z_mm']+result['after']['Jqd_dt_z_mm']),
                  joint4_position_rad=float(joint4[0]), joint4_dtype=str(joint4.dtype),
                  joint4_distinct=int(np.unique(np.r_[joint4, data['q_after'][n-1, arm[3]]]).size),
                  joint4_ulp_rad=float(abs(np.spacing(joint4[0]))),
                  joint4_tau_range_Nm=[float(command.min()), float(command.max())],
                  tau_max_readback_error_Nm=float(np.abs(data['command']-data['actuation']).max()),
                  singular_values=singular.tolist(), condition=float(singular[0]/singular[-1]),
                  pulse_hand_load_min_N=data['forces'][:8, 3:].min(axis=0).tolist(),
                  handoff_q_rad=data['q_before'][0, arm].tolist(),
                  handoff_qd_rad_s=data['qd_before'][0, arm].tolist(),
                  handoff_plug_F=data['initial_plug_F'].tolist(), handoff_tcp_F=data['initial_tcp_F'].tolist(),
                  handoff_finger_N=json.loads(str(data['initial_contact']))['finger_pair_normal_N'],
                  joint4_command_readback_max_error_Nm=float(np.abs(command-data['actuation'][:n, 3]).max()))

    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traces', type=Path, nargs='+')
    for path in parser.parse_args().traces:
        with np.load(path) as data:
            report = summary(data) if 'q_before' in data and 'execution_mode' not in data else motion_summary(data)
            print(path.name, json.dumps(report, ensure_ascii=False, indent=2))
