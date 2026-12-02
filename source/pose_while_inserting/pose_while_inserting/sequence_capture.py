"""Finite, action-synchronous 00015 rim-touch episodes in Fixture coordinates."""
from pathlib import Path
import math
import numpy as np
import torch
from isaaclab.utils.math import (combine_frame_transforms, subtract_frame_transforms,
                                quat_box_minus, quat_box_plus, quat_error_magnitude)
from .sdf_00015 import FixtureSDF
from .ws_observation import _matrix
from .xense import LINKS

DIRECTORY = Path.home()/'.cache/pose_while_inserting/sequence-pose'
SPLITS = ('train',)*12 + ('validation',)*4 + ('test',)*4
SEED = 2801
STRIDE = 5
ACTION_M = 0.0008
ACTION_RAD = math.radians(0.5)


class SequenceCapture:
    def __init__(self):
        self.sdf = FixtureSDF()
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(SEED)
        self.placements = [((rng.uniform(-.09,.09)*.001, 0., .007+rng.uniform(-.18,.18)*.001),
                            math.radians(rng.uniform(-.08,.08))) for _ in SPLITS]

    def run(self, episode, ctx, robot, socket, plug, obs, tcp_pose, relative, drive, sample, contacts):
        dt = ctx.get_physics_dt()
        period = STRIDE*dt
        fixture = socket.data.root_link_pos_w.clone(), socket.data.root_link_quat_w.clone()
        def measured():
            return subtract_frame_transforms(*fixture, *tcp_pose())
        origin, initial_q = measured()
        desired_p, desired_q = origin.clone(), initial_q.clone()
        previous = origin.new_zeros(1,6)
        rows = []
        grip0 = tuple(t.clone() for t in relative())
        filters = [socket.root_physx_view.link_paths[0][0]]
        paths = [plug.root_physx_view.prim_paths[0], *[f'{robot.cfg.prim_path}/{n}' for n in (*LINKS,'fr3_hand')]]
        views = [ctx.physics_sim_view.create_rigid_contact_view(p, filter_patterns=filters,
                                                               max_contact_data_count=128) for p in paths]
        phase = 'hold'
        load = peak = 0.
        phase_t = 0
        clear_z = origin[0,2].clone()
        clearance_retry = False
        while len(rows)<190:
            f, arm = sample()
            fixture_tcp = measured()
            rel = relative()
            F, P = _matrix(*fixture_tcp), _matrix(*rel)
            def pose(pq):
                return torch.cat(pq, dim=1)[0].cpu().numpy().copy()
            rows.append(dict(physics_step=f['physics_step'], time_s=f['physics_step']*dt, phase=phase,
                reset=not rows, rgb=f['rgb'], valid=f['valid'], height_m=f['height_m'], available=f['valid'].any((1,2)),
                arm_q=arm.cpu().numpy().copy(), tcp_in_fixture=pose(fixture_tcp), opening_m=f['joint_opening_m'],
                joint_position_m=f['joint_position_m'], previous_action=previous[0].cpu().numpy().copy(),
                label_pose=pose(rel), label_T_F_TCP=F.numpy(), label_sdf_m=self.sdf.true_distances(F@P).numpy(),
                lip_peak_N=peak, lip_N=load, desired_tcp_F=pose((desired_p,desired_q))))
            if phase=='settle' and peak>.02:
                # Low-force recontact during settling: stop returning to the original TCP
                # and withdraw another 0.6 mm along +Fz before holding the new clearance.
                if clearance_retry:
                    raise RuntimeError(f'{episode}: recontact after extended retreat')
                clear_z = origin[0,2]+.0006
                clearance_retry = True
                phase, phase_t = 'retract', 0
                retreat_p, retreat_q = fixture_tcp
            if phase=='settle' and phase_t>=48:
                break
            if phase=='hold' and phase_t>=48:
                phase, phase_t = 'probe', 0
            if phase=='probe' and peak>=0.5:
                print('RIM_TRIGGER',episode,len(rows),peak,flush=True)
                phase, phase_t = 'retract', 0
                retreat_p, retreat_q = fixture_tcp
            if (phase=='retract' and phase_t*period*.003 >= (clear_z-retreat_p[0,2])
                and fixture_tcp[0][0,2] >= clear_z-.0004 and load<1e-4):
                phase, phase_t = 'settle', 0
            phase_t += 1
            goal_p, goal_q = origin.clone(), initial_q
            if phase=='settle' and clearance_retry:
                goal_p[:,2] = clear_z
            if phase=='probe':
                goal_p[:,2] -= period*phase_t*.001
                if period*phase_t > 1.95:
                    raise RuntimeError(f'{episode}: no rim trigger')
            if phase=='retract':
                goal_p = retreat_p.clone()
                goal_p[:,2] += min(.003*period*phase_t, max(0.,(clear_z-retreat_p[0,2]).item())+.00010)
                goal_q = retreat_q
            # Smooth, small yaw during the unloaded approach. All six action axes use Fixture F.
            if phase in ('hold','probe'):
                yaw = previous.new_zeros(1,3)
                yaw[:,2] = math.radians(.04)*min(phase_t/16,1.) if phase=='hold' else math.radians(.04)
                goal_q = quat_box_plus(initial_q,yaw)
            def limit(delta, bound):
                return delta*(bound/delta.norm().clamp_min(1e-12)).clamp(max=1.)
            p,q = fixture_tcp
            bounded_p = p + limit(goal_p-p,ACTION_M)
            bounded_q = quat_box_plus(q,limit(quat_box_minus(goal_q,q),ACTION_RAD))
            previous = torch.cat((limit(bounded_p-desired_p,ACTION_M)/ACTION_M,
                                  limit(quat_box_minus(bounded_q,desired_q),ACTION_RAD)/ACTION_RAD),dim=1)
            desired_p = desired_p+previous[:,:3]*ACTION_M
            desired_q = quat_box_plus(desired_q,previous[:,3:]*ACTION_RAD)
            goal = combine_frame_transforms(*fixture, desired_p, desired_q)
            peak = 0.
            for _ in range(STRIDE):
                drive(*goal)
                f, _, _, _, n, a = views[0].get_contact_data(dt)
                load = f[a.item():a.item()+n.item()].abs().sum().item()
                peak = max(peak,load)
                tangents, _, n, a = views[0].get_friction_data(dt)
                resultant = views[0].get_contact_force_matrix(dt)[0,0]+tangents[a.item():a.item()+n.item()].sum(0)
                other = 0.
                for view in views[1:]:
                    f, _, _, _, n, a = view.get_contact_data(dt)
                    other = max(other,f[a.item():a.item()+n.item()].abs().sum().item())
                rp,rq=relative()  # Safety monitor only. Never modifies motion targets.
                if (not math.isfinite(load+resultant.norm().item()+other) or load>6 or resultant.norm()>4
                    or other>.02 or (rp-grip0[0]).norm()>.0006 or quat_error_magnitude(rq,grip0[1])>math.radians(2)):
                    raise RuntimeError(f'{episode}: safety stop {phase} load={load} net={resultant.norm()} other={other}')
                if phase=='hold' and load>.02:
                    raise RuntimeError(f'{episode}: unexpected socket load during {phase}')
        if phase!='settle' or phase_t<48 or len(rows)<90 or min(contacts()[0])<.05:
            raise RuntimeError(f'{episode}: incomplete {phase}, frames={len(rows)}, dz={(fixture_tcp[0]-origin).tolist()}, load={load}, grip={contacts()[0]}')
        data={k:np.stack([r[k] for r in rows]) for k in rows[0]}
        assert np.all(np.diff(data['physics_step'])==STRIDE)
        np.testing.assert_allclose(data['opening_m'],data['joint_position_m'].sum(1))
        path = DIRECTORY/f'episode_{episode:02d}.npz'
        tmp = path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,episode=episode, split=SPLITS[episode], seed=SEED, sides=['left','right'],
                            reference_m=obs.reference, dt=dt, **data)
        tmp.replace(path)
        print('SEQUENCE_SAVED',episode,SPLITS[episode],len(rows),data['lip_peak_N'].max(),flush=True)
