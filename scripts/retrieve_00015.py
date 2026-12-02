"""Build the fixed 00015 CAD in-hand library, or evaluate its retrieval on the independent clip."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from isaaclab.app import AppLauncher

CACHE = Path.home() / '.cache/pose_while_inserting'
RESOURCE = Path(__file__).resolve().parents[1] / 'source/pose_while_inserting/pose_while_inserting/data/inhand_00015.npz'


def build(renderer, path):
    from pose_while_inserting.grasp_00015 import DISTAL_OFFSET_TCP, FLAT_WIDTH, GRIP_Z, PAD_SIZE
    from pose_while_inserting.refine_00015 import nominal_pose
    from pose_while_inserting.inhand_library import SamplingRange, build_library
    from pose_while_inserting.ws_observation import HEIGHT, WIDTH, STANDOFF, ENVELOPE

    # Use the central 2/3 of the long pad axis and allow ±3 mm on its 14 mm axis.
    distal = DISTAL_OFFSET_TCP[2]
    travel = PAD_SIZE[0]/3
    limits = SamplingRange((-0.003, -0.0002, -travel-distal), (0.003, 0.0002, travel-distal), (4.,4.,6.))
    ref = np.full((2,HEIGHT,WIDTH), STANDOFF+ENVELOPE, dtype=np.float32)
    normal = renderer.zero[0,:3,2]
    gap_zero = normal @ (renderer.zero[1,:3,3] - renderer.zero[0,:3,3])
    gap_per_joint = normal @ (renderer.axes[1] - renderer.axes[0])
    half_indents = np.array([0.12, 0., -0.20, 0.30])*0.001
    probes = np.repeat(((FLAT_WIDTH - 2*half_indents - gap_zero)/gap_per_joint)[:,None], 2, axis=1)
    nominal = nominal_pose(renderer)
    pivot = np.array([0, 0, GRIP_Z])
    t = perf_counter()
    poses, proposed = build_library(renderer, nominal, pivot, limits, probes, ref)
    assert np.all(np.isfinite(poses)) and np.allclose(np.linalg.norm(poses[:,3:],axis=1), 1)
    assert len(np.unique(poses, axis=0)) == len(poses)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, poses=poses, nominal=nominal, grip_point_P_m=pivot,
                        translation_min_m=limits.translation_min_m, translation_max_m=limits.translation_max_m,
                        rotvec_bound_deg=limits.rotation_deg, seed=limits.seed, sobol_powers=[limits.broad_power,limits.aligned_power],
                        axial_nodes=limits.axial_nodes, probe_joints_m=probes, proposed=proposed)
    print('BUILT', path, 'proposed', proposed, 'N_lib',len(poses),'seconds',round(perf_counter()-t,3),
          'q_probe_mm', probes[:,0]*1000, 'CAD_origin_bounds_mm', poses[:,:3].min(0)*1000, poses[:,:3].max(0)*1000, flush=True)


def evaluate(renderer, path):
    from PIL import Image, ImageDraw, ImageFont
    from scipy.spatial.transform import Rotation
    from pose_while_inserting.contact_masks import RGBSupport
    from pose_while_inserting.grasp_00015 import GRIP_Z
    from pose_while_inserting.inhand_library import pose_errors, retrieve_top8, select_distinct

    with np.load(path) as library:
        poses = library['poses']
    extractor = RGBSupport()
    with np.load(CACHE/'ws-rgb/no_contact.npz') as fixed:
        background = fixed['rgb']
    clip = np.load(CACHE/'ws-mask/holdout.npz')
    assert clip['sides'].tolist() == ['left', 'right']
    phases = clip['phase'].tolist()
    reference = clip['reference_m']
    rows = []

    # A sign flip is the same pose; distinct rotations/translations remain competitors.
    probes = np.repeat(poses[:1], 4, axis=0)
    probes[1, 3:] *= -1
    probes[2, 0] += 0.001
    probes[3, 3:] = np.roll((Rotation.from_quat(np.roll(probes[3, 3:], -1))
                             * Rotation.from_euler('z', 2, degrees=True)).as_quat(), 1)
    np.testing.assert_array_equal(select_distinct(probes, np.zeros(4)), [0, 2, 3])

    for label in ('close_3', 'stable', 'open_4', 'no_contact', 'released', 'left_only', 'both_missing'):
        i = phases.index('stable' if label in ('left_only', 'both_missing') else label)
        valid, available = clip['valid'][i], clip['available'][i].copy()
        if label == 'left_only':
            available[1] = False
        if label == 'both_missing':
            available[:] = False
        observed = extractor.extract(clip['rgb'][i], background, valid, available)
        joints = clip['joint_position_m'][i]
        t0 = perf_counter()
        result = retrieve_top8(renderer, poses, observed, joints, reference, valid, available)
        elapsed = perf_counter()-t0
        ids = result['index']
        print('FRAME', label, 'step', clip['physics_step'][i], 'q_mm', joints*1000,
              'usable', result['available'], 'evidence', result['contact_evidence'],
              'count_geom_rankable_kept', result['geometry_valid_count'], result['rankable_count'], len(ids),
              'best_cost', result['cost'][:1], 'seconds', round(elapsed,3), flush=True)
        np.testing.assert_array_equal(available, result['available'])
        assert result['channels'].shape == (len(ids), 2, 3, 84, 144)
        assert np.all(np.diff(result['cost']) >= 0) and result['candidate_valid'].all()
        for rank, idx in enumerate(ids):
            d, angle = pose_errors(poses[ids[:rank]], poses[idx])
            assert not ((d <= 0.0004) & (angle <= np.deg2rad(1))).any()

        if label in ('close_3', 'stable', 'open_4'):
            # Evaluation only, after retrieval. Both reported errors always use the same row.
            T = clip['label_T_TCP_P'][i]
            truth = np.r_[T[:3,3], np.roll(Rotation.from_matrix(T[:3,:3]).as_quat(), 1)]
            d, angle = pose_errors(poses, truth)
            distance = np.hypot(d, GRIP_Z*angle)
            nearest = int(np.argmin(distance))
            closest_k = ids[np.argmin(distance[ids])]
            pairs = np.column_stack([d*1000, np.rad2deg(angle)])
            for name, idx in [('all_nearest',nearest), ('top8_nearest',closest_k), ('rank_1',ids[0])]:
                print(name, int(idx), 'mm_deg', pairs[idx].round(4), 'joint_mm', round(1000*distance[idx],4))
            all_order = np.argsort(result['library_cost'], kind='stable')
            raw_rank = int(np.flatnonzero(all_order == nearest)[0]+1) if np.isfinite(result['library_cost'][nearest]) else None
            print('ALL_NEAREST_raw_rank', raw_rank, 'cost', result['library_cost'][nearest])
            for rank, idx in enumerate(ids):
                print('RANK', rank+1, int(idx), 'J', round(result['cost'][rank],6),
                      'dice', result['dice'][rank].round(4), 'boundary_px', result['boundary_px'][rank].round(4),
                      'boundary_norm', result['boundary_norm'][rank].round(6), 'mm_deg', pairs[idx].round(4))
            rows.append((label, observed, result, pairs[ids]))
        elif label in ('no_contact','released'):
            assert result['available'].all() and not result['contact_evidence'].any()
        elif label == 'left_only':
            assert len(ids) == 8 and np.isnan(result['dice'][:,1]).all() and not result['contact_evidence'][1]
        else:
            assert len(ids) == result['rankable_count'] == 0 and not result['contact_evidence'].any()
    clip.close()

    _, h, w = rows[0][1].shape
    cell_w, cell_h = w+17, h*2+64
    canvas = Image.new('RGB', (9*cell_w+12, len(rows)*cell_h+45), 'white')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 13)
    except OSError:
        font = ImageFont.load_default()
    draw.text((8,7), '00015 independent clip   |   Left mask above right mask   |   Errors at the original plug CAD origin',
              font=font, fill='black')
    for r, (phase, observed, result, pairs) in enumerate(rows):
        y = 40+r*cell_h
        for c, masks in enumerate([observed, *result['candidate_mask']]):
            x = 7+c*cell_w
            title = phase if c == 0 else f"#{c}    ID {result['index'][c-1]}"
            draw.text((x,y), title, font=font, fill='black')
            if c:
                d,a = pairs[c-1]
                draw.text((x,y+17), f"J {result['cost'][c-1]:.4f}",font=font,fill='black')
                draw.text((x,y+33), f'{d:.3f} mm / {a:.3f} deg',font=font,fill='black')
            else:
                draw.text((x,y+20),'Observed',font=font,fill='black')
            for side, m in enumerate(masks):
                canvas.paste(Image.fromarray(m.astype(np.uint8)*255),(x,y+52+side*(h+2)))
    output = CACHE/'ws-library/top8.png'
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print('PREVIEW', output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true', help='Construct a library using only configured grasp geometry')
    parser.add_argument('--library', type=Path, default=RESOURCE)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args,fast_shutdown=False).app
    try:
        from pose_while_inserting.candidate_00015 import CandidateRenderer
        renderer = CandidateRenderer(args.device)
        if args.build:
            build(renderer, args.library)
        else:
            evaluate(renderer, args.library)
    finally:
        app.close()


if __name__ == '__main__':
    main()
