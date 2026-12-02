"""Prepare fixed query points for AutoMate CAD pairs (offline, no Kit or physics)."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
from pose_while_inserting.automate_points import POINT_DIR, sample_plug_points


def plot_mesh(ax, mesh, pts, bins, dims):
    from matplotlib.collections import PolyCollection
    polys = 1000*mesh.triangles[:,:,dims]
    ax.add_collection(PolyCollection(polys, facecolors='#dde3e5', edgecolors='none'))
    colors = np.array(['#862a95','#08799a','#ce781e','#39793b'])
    ax.scatter(*(1000*pts[:,dims]).T, c=colors[bins], s=11, edgecolors='white', linewidths=.25)
    ax.autoscale(); ax.set_aspect('equal')
    ax.set_xlabel('Plug X (mm)')
    ax.set_ylabel('Plug ' + 'XYZ'[dims[1]] + ' (mm)')


def main():
    root = Path.home()/'.cache/pose_while_inserting/official/Isaac/IsaacLab/AutoMate'
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--ids', nargs='+', default=['00015'])
    group.add_argument('--all', action='store_true')
    parser.add_argument('--root', type=Path, default=root)
    parser.add_argument('--output', type=Path, default=POINT_DIR)
    parser.add_argument('--goal', type=float, nargs=7, default=[0,0,0,1,0,0,0], metavar='XYZ_WXYZ')
    parser.add_argument('--axis', type=float, nargs=3, default=[0,0,-1])
    parser.add_argument('--approach-m', type=float, help='Default: pair-specific withdrawal distance plus 10 mm')
    parser.add_argument('--lateral-m', type=float, default=0.0051)
    parser.add_argument('--tilt-deg', type=float, default=2.)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--preview', nargs='+', default=[])
    args = parser.parse_args()
    metadata = (json.loads((args.root/'disassembly_dist.json').read_text())
                if args.all or args.approach_m is None else {})
    ids = sorted(k[6:] for k in metadata if re.fullmatch(r'asset_\d{5}',k)) if args.all else args.ids
    goal = np.eye(4)
    goal[:3,3] = args.goal[:3]
    goal[:3,:3] = Rotation.from_quat(np.roll(args.goal[3:],-1)).as_matrix()
    args.output.mkdir(parents=True,exist_ok=True)
    failures, previews = {}, []
    for asset in ids:
        try:
            plug, fixture = [trimesh.load_mesh(args.root/asset/f'{part}.obj', process=False, skip_materials=True)
                             for part in ('plug','socket')]
            approach = metadata['asset_'+asset]+0.01 if args.approach_m is None else args.approach_m
            pts,bins = sample_plug_points((plug.vertices,plug.faces),(fixture.vertices,fixture.faces),
                                          goal,args.axis,approach,args.lateral_m,args.tilt_deg,device=args.device)
            # Independent nearest surface check in mm to match trimesh tolerances.
            metric = trimesh.Trimesh(plug.vertices*1000,plug.faces,process=False)
            _, err, _ = trimesh.proximity.closest_point(metric,pts*1000)
            axis = np.asarray(args.axis)/np.linalg.norm(args.axis)
            axial = pts @ (-goal[:3,:3].T @ axis)
            order = np.lexsort((pts[:,2], pts[:,1], pts[:,0], axial, bins))
            if (np.unique(pts,axis=0).shape != (64,3) or err.max() > 2e-5
                    or not np.array_equal(order, np.arange(64))):
                raise RuntimeError(f'Surface/ID/order check failed, max error {err.max()} mm')
            out = args.output/(asset+'.npz')
            tmp = out.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,query_points_P=pts,axial_bin=bins)
            tmp.replace(out)
            print(asset,'bins',np.bincount(bins,minlength=4).tolist(),'surface_nm',err.max()*1e6,
                  'fixture_closed',fixture.is_watertight,flush=True)
            if asset in args.preview:
                previews.append((asset,plug,pts,bins))
        except (ValueError, RuntimeError, OSError, KeyError) as e:
            failures[asset] = str(e)
            print('FAILED',asset,e,flush=True)
    if previews:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(previews),2,figsize=(7,3.8*len(previews)),squeeze=False,constrained_layout=True)
        for (asset,mesh,pts,bins), row in zip(previews,axes):
            for ax,dims in zip(row,([0,2],[0,1])):
                plot_mesh(ax,mesh,pts,bins,dims)
                ax.set_title(asset+'   '+('Side' if dims[1]==2 else 'End')+' view')
        fig.suptitle('Axial bands: purple (leading), blue, orange, green (trailing)')
        dest=Path.home()/'.cache/pose_while_inserting/automate-points/preview.png'
        dest.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(dest,dpi=140); plt.close(fig)
    print('SUCCESS',len(ids)-len(failures),'/',len(ids),'FAILURES',failures,flush=True)
    if failures:
        raise SystemExit(1)


if __name__=='__main__':
    main()
