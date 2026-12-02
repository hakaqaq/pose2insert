"""Run the three fixed local starts on the cached 00015 stable frame."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from isaaclab.app import AppLauncher


def evaluate(sample, runs):
    from scipy.spatial.transform import Rotation

    with np.load(sample) as frame:
        truth = frame['diag_plug_in_tcp_xyz_wxyz']
    truth_rot = Rotation.from_quat(truth[[4, 5, 6, 3]])

    def error(pose):
        relative = truth_rot.inv() * Rotation.from_quat(pose[[4, 5, 6, 3]])
        return 1000*np.linalg.norm(pose[:3]-truth[:3]), np.rad2deg(relative.magnitude())

    for label, initial, result in runs:
        print(f'{label}: initial/final MAE {result.initial_mae:.7f} {result.mae:.7f}; '
              f'initial (mm, deg) {error(initial)}; final (mm, deg) {error(result.pose)}; '
              f'{result.calls} renders, {result.seconds:.3f} s, {result.stop}', flush=True)
        print('best xyz_wxyz', result.pose.tolist())


def run(args):
    from pose_while_inserting.candidate_00015 import CandidateRenderer
    from pose_while_inserting.refine_00015 import nominal_pose, offset_pose, refine_pose

    renderer = CandidateRenderer(args.device)
    nominal = nominal_pose(renderer)
    print('nominal xyz_wxyz', nominal.tolist(), flush=True)
    with np.load(args.sample) as frame:
        if frame['sides'].tolist() != ['left', 'right']:
            raise ValueError('Expected left/right order')
        rgb, joints = frame['rgb'], frame['joint_position_m']
        reference, valid = frame['reference_m'], frame['valid']

    runs = []
    for label, sign in [('nominal', 0), ('offset A', 1), ('offset B', -1)]:
        initial = offset_pose(nominal, sign*np.array([0.25, 0.04, -0.20])*1e-3,
                              sign*np.deg2rad([0.15, -0.20, 0.30]))
        result = refine_pose(renderer, rgb, joints, reference, valid, initial)
        runs.append((label, initial, result))

    evaluate(args.sample, runs)
    h, w = 2 * np.array(rgb.shape[1:3])
    canvas = Image.new('RGB', (6*w, len(runs)*(h+28)), 'white')
    draw = ImageDraw.Draw(canvas)
    for row, (label, _, result) in enumerate(runs):
        y = row*(h+28)
        for j, side in enumerate(('L', 'R')):
            for k, (title, images) in enumerate([('observed', rgb), ('initial', result.initial_rgb),
                                                 ('best', result.best_rgb)]):
                x = (3*j+k)*w
                draw.text((x+5,y+5), f'{label} | {side} {title}', fill='black')
                canvas.paste(Image.fromarray(images[j]).resize((w,h), Image.Resampling.NEAREST), (x,y+28))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    print('SAVED', args.output, flush=True)


def main():
    cache = Path.home()/'.cache/pose_while_inserting'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', type=Path, default=cache/'ws-rgb/stable.npz')
    parser.add_argument('--output', type=Path, default=cache/'ws-refine/comparison.png')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args, fast_shutdown=False).app
    try:
        run(args)
    finally:
        app.close()


if __name__ == '__main__':
    main()
