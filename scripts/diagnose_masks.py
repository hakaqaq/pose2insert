"""Fit on the calibration clip or evaluate frozen masks and CAD candidates on the holdout."""
import argparse
from pathlib import Path

import numpy as np

CACHE = Path.home() / '.cache/pose_while_inserting'


def evaluate(args, reference_rgb):
    from PIL import Image, ImageDraw
    from scipy.spatial.transform import Rotation
    from compare_00015 import candidates
    from pose_while_inserting.contact_masks import RGBSupport, compare_masks, geometric_mask
    from pose_while_inserting.candidate_00015 import CandidateRenderer

    extractor = RGBSupport()
    renderer = CandidateRenderer(args.device)
    data = np.load(CACHE/'ws-mask/holdout.npz')
    rgb, valid, available = (data[key] for key in ('rgb', 'valid', 'available'))
    gt, phases = data['label_mask'], data['phase']
    assert data['sides'].tolist() == ['left', 'right'] and np.all(np.diff(data['physics_step']) > 0)
    assert data['label_sdf_m'].shape == (len(rgb),64) and np.isfinite(data['label_sdf_m']).all()
    masks = np.stack([extractor.extract(im, reference_rgb, ok, use)
                      for im, ok, use in zip(rgb, valid, available)])
    metrics = []
    for i, phase in enumerate(phases):
        out = compare_masks(masks[i], gt[i], valid[i], available[i], True)
        dice = out['dice']
        row = np.stack([dice, dice/(2-dice), out['boundary_px']], axis=-1)
        metrics.append(row)
        print('FRAME', phase, 'area_RGB_LR', masks[i].sum(axis=(1,2)), 'area_label_LR', gt[i].sum(axis=(1,2)),
              'Dice_IoU_boundary_px_LR', row.round(4).tolist())
    metrics = np.stack(metrics)
    loaded = gt.any(axis=(2,3))
    for name, subset in [('all', np.ones_like(loaded)), ('labeled_contact', loaded)]:
        print('MEAN', name, [metrics[subset[:,s],s].mean(axis=0).round(4).tolist() for s in range(2)])
    for phase in ('no_contact', 'stable', 'released'):
        with np.load(CACHE/'ws-rgb'/f'{phase}.npz') as old:
            m = extractor.extract(old['rgb'], reference_rgb, old['valid'], [True, True])
            label = geometric_mask(old['height_m'], old['valid'])
            print('CACHE', phase, 'Dice', compare_masks(m, label, old['valid'], [True,True], True)['dice'])

    i = phases.tolist().index('stable')
    def logged_pose(index):
        T = data['label_T_TCP_P'][index]
        q = Rotation.from_matrix(T[:3,:3]).as_quat()
        return np.r_[T[:3,3], q[3], q[:3]]

    def predict(index, pose):
        return renderer.render_contact(pose, data['joint_position_m'][index], data['reference_m'], valid[index])

    poses = list(candidates(logged_pose(i)))
    deep = logged_pose(i)
    deep[1] += .001
    poses.append(('TCP Y +1 mm', deep))
    predictions = [predict(i, p) for _, p in poses]
    pred = np.stack([p['contact'] for p in predictions])
    flags = np.array([p['candidate_valid'] for p in predictions])
    match = compare_masks(masks[i], pred, valid[i], available[i], flags)
    assert match['channels'].shape == (len(poses),2,3,84,144) and match['channels'].dtype == np.float32
    np.testing.assert_array_equal(match['channels'][:,:,2], match['channels'][:,:,0]-match['channels'][:,:,1])
    for k, (name, _) in enumerate(poses):
        print('CANDIDATE', name, 'dice', match['dice'][k].round(5), 'px', match['boundary_px'][k].round(4),
              'norm', match['boundary_norm'][k].round(6), 'cost', round(match['cost'][k],6), predictions[k]['reason'])
    assert flags[0] and not flags[-1] and np.isinf(match['cost'][-1])
    assert not predict(i, np.full(7,np.nan))['candidate_valid']
    empty = np.zeros_like(masks[i])
    background = compare_masks(empty, empty, valid[i], [True,True], True)
    missing = compare_masks(empty, empty, valid[i], [False,False], True)
    unilateral = compare_masks(empty, pred[0], valid[i], [True,False], True)
    assert background['cost'] == 0 and not background['contact_evidence'].any()
    assert not missing['available'].any() and np.isinf(missing['cost'])
    assert unilateral['dice'][0] == 0 and unilateral['boundary_norm'][0] == 1 and np.isnan(unilateral['dice'][1])
    print('EMPTY_CHECK', background['cost'], missing['cost'], unilateral['cost'])

    # Two separated regions, one with a hole, illuminated by the same proxy.
    y,x = np.indices(valid.shape[2:])
    radius2 = (x-44)**2 + (y-36)**2
    pattern = ((radius2 < 17**2) & (radius2 > 8**2)) | ((x-98)**2 + (y-52)**2 < 11**2)
    synthetic = renderer.optics.render(np.broadcast_to(pattern,valid[i].shape).astype(np.float32)*0.00009)
    topology = extractor.extract(synthetic, reference_rgb, valid[i], available[i])
    from scipy.ndimage import label, binary_fill_holes
    for side in topology:
        assert label(side)[1] == 2 and label(binary_fill_holes(side) & ~side)[1] == 1
    print('TOPOLOGY', 'two components, one hole on both sides')

    rows = []
    for phase in ('no_contact','close_3','open_4','released'):
        j = phases.tolist().index(phase)
        p = predict(j, logged_pose(j))
        rows.append((phase, j, p['contact'], p['reason']))
    for k,(name,_) in enumerate(poses[:-1]):
        rows.append((name,i,pred[k],f"J={match['cost'][k]:.4f}"))
    h,w=gt.shape[2:]
    cellw,cellh=w,h
    left=153
    canvas=Image.new('RGB',(left+10*cellw,40+len(rows)*(cellh+5)+26),'white')
    draw=ImageDraw.Draw(canvas)
    for side in range(2):
        x0=left+side*5*cellw
        draw.text((x0,1),('LEFT','RIGHT')[side],fill='black')
        for c,title in enumerate(('RGB','Geometry label','RGB mask','CAD mask','RGB mask - CAD')):
            draw.text((x0+c*cellw,20),title,fill='black')
    for r,(name,j,cm,caption) in enumerate(rows):
        y=40+r*(cellh+5)
        draw.text((4,y+12),name,fill='black')
        draw.text((4,y+31),caption,fill='black')
        for s in range(2):
            m=masks[j,s]; n=cm[s]
            diff=np.zeros((h,w,3),dtype=np.uint8)
            diff[m & ~n]=(238,93,57)
            diff[n & ~m]=(54,171,236)
            images=(rgb[j,s],gt[j,s]*np.uint8(255),m*np.uint8(255),n*np.uint8(255),diff)
            for c,a in enumerate(images):
                canvas.paste(Image.fromarray(a).resize((cellw,cellh),Image.Resampling.NEAREST),
                             (left+(5*s+c)*cellw,y))
    draw.text((4,canvas.height-22),'Difference: orange = observed only (+1), blue = candidate only (-1), black = equal (0).',fill='black')
    path=CACHE/'ws-mask/comparison.png'
    canvas.save(path)
    print('PREVIEW',path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit',action='store_true',help='Re-fit packaged weights from calibration.npz only')
    with np.load(CACHE/'ws-rgb/no_contact.npz') as fixed:
        reference_rgb=fixed['rgb']
    # Fit needs only NumPy/SciPy, entirely outside Kit.
    mode, _ = parser.parse_known_args()
    if mode.fit:
        parser.parse_args()
        from pose_while_inserting.contact_masks import WEIGHTS, fit_support
        with np.load(CACHE/'ws-mask/calibration.npz') as data:
            weights=fit_support(data,reference_rgb)
        np.save(WEIGHTS,weights)
        print('FROZEN',WEIGHTS,weights.shape)
        return
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args=parser.parse_args()
    app=AppLauncher(args,fast_shutdown=False).app
    try:
        evaluate(args,reference_rgb)
    finally:
        app.close()


if __name__=='__main__':
    main()
