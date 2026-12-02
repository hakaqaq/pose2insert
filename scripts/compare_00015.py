"""Compare CAD candidates against one synchronized WS frame, without a physics scene."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from isaaclab.app import AppLauncher


def candidates(pose):
    from scipy.spatial.transform import Rotation

    yield 'logged pose', pose
    for label, axis, mm in [('TCP X +0.17 mm', 0, 0.17), ('TCP Y +0.05 mm', 1, 0.05),
                            ('TCP Z +0.03 mm', 2, 0.03)]:
        moved = pose.copy()
        moved[axis] += mm * 0.001
        yield label, moved
    # Rotate about the plug origin, keeping its TCP translation fixed.
    for axis, deg in [('z', 0.5), ('y', 0.05)]:
        moved = pose.copy()
        rot = Rotation.from_quat(pose[[4, 5, 6, 3]]) * Rotation.from_euler(axis, deg, degrees=True)
        moved[[4, 5, 6, 3]] = rot.as_quat()
        yield f'plug {axis.upper()} +{deg} deg', moved


def compare(args):
    from pose_while_inserting.candidate_00015 import CandidateRenderer, CONTACT_M, rgb_error

    renderer = CandidateRenderer(args.device)
    with np.load(args.sample) as obs:
        valid, rgb, height = obs['valid'], obs['rgb'], obs['height_m']
        if obs['sides'].tolist() != ['left', 'right'] or not valid.any(axis=(1, 2)).all():
            raise ValueError('Expected a nonempty fixed mask for each of the left/right images')
        poses = list(candidates(obs['diag_plug_in_tcp_xyz_wxyz'].astype(float)))
        h, w = height.shape[1:]
        cell_w, cell_h = 2*w, 2*h
        out = Image.new('RGB', (6*cell_w, len(poses)*(cell_h+24)+30), 'white')
        draw = ImageDraw.Draw(out)
        for i, (label, pose) in enumerate(poses):
            pred = renderer.render(pose, obs['joint_position_m'], obs['reference_m'], valid)
            err, score = rgb_error(pred['rgb'], rgb, valid)
            dh = np.abs(pred['height_m'] - height) * 1e6
            if not np.isfinite(dh[valid]).all():
                raise ValueError('Invalid height on scored pixels')
            print(label, 'RGB_MAE_L_R', [err[j][valid[j]].mean() for j in range(2)],
                  'RGB_MAE', score, 'height_MAE_um_L_R', [dh[j][valid[j]].mean() for j in range(2)],
                  'peak_height_um_L_R', np.nanmax(pred['height_m'], axis=(1,2))*1e6, flush=True)
            y = i*(cell_h+24)
            for j, side in enumerate(('L','R')):
                difference = np.where(valid[j,:,:,None], err[j], 0)
                for k, (name, a) in enumerate([('observed', rgb[j]), ('predicted', pred['rgb'][j]),
                                              ('abs diff x4', np.uint8(np.clip(difference*4, 0, 255)))]):
                    x = (3*j+k)*cell_w
                    draw.text((x+3,y+4), f'{label}  |  {side} {name}', fill='black')
                    out.paste(Image.fromarray(a).resize((cell_w, cell_h), Image.Resampling.NEAREST), (x,y+24))
            if i == 0:
                for j in range(2):
                    ma, mb = (height[j] > CONTACT_M) & valid[j], pred['contact'][j] & valid[j]
                    if ma.any() and mb.any():
                        print('CONTACT', j, 'obs_pred_px', ma.sum(), mb.sum(), 'IoU', (ma&mb).sum()/(ma|mb).sum(),
                              'centroid_pred_minus_obs_uv', (np.argwhere(mb).mean(0)-np.argwhere(ma).mean(0))[::-1],
                              'max_height_error_um', dh[j][valid[j]].max())
        draw.text((4,out.height-20), 'RGB errors are absolute per channel. Display gain x4 only; scores use original RGB.', fill='black')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out.save(args.output)
        print('SAVED', args.output)


def main():
    cache = Path.home()/'.cache/pose_while_inserting'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', type=Path, default=cache/'ws-rgb/stable.npz')
    parser.add_argument('--output', type=Path, default=cache/'ws-candidates/comparison.png')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args, fast_shutdown=False).app
    try:
        compare(args)
    finally:
        app.close()


if __name__ == '__main__':
    main()
