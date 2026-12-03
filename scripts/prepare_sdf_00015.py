"""Bake (--build) and check the single 00015 geometry resource."""
import argparse
from pathlib import Path
import numpy as np
from isaaclab.app import AppLauncher


def bake(fixture, device):
    import warp as wp
    from pose_while_inserting.sdf_00015 import RESOURCE
    v, f = fixture
    mesh = wp.Mesh(points=wp.array(v, dtype=wp.vec3, device=device),
                   indices=wp.array(f.flatten(), dtype=wp.int32, device=device),
                   support_winding_number=True)

    @wp.kernel
    def bake_nodes(mesh_id: wp.uint64, origin: wp.vec3, pitch: float, field: wp.array3d(dtype=float)):
        k, j, i = wp.tid()
        p = origin + pitch * wp.vec3(float(i), float(j), float(k))
        q = wp.mesh_query_point_sign_winding_number(mesh_id, p, 1.0, 2.0, 0.5)
        value = float(1e9)
        if q.result:
            hit = wp.mesh_eval_position(mesh_id, q.face, q.u, q.v)
            value = q.sign * wp.length(p-hit)
        field[k,j,i] = value

    pitch = 0.0002
    origin = np.array([-0.018,-0.018,-0.004], np.float32)
    field = wp.empty((551,181,181), dtype=float, device=device)
    wp.launch(bake_nodes, field.shape, [mesh.id, wp.vec3(*origin), pitch, field], device=device)
    values = field.numpy()
    if not np.isfinite(values).all() or np.abs(values).max() >= 1.0:
        raise RuntimeError('Incomplete CAD distance bake')
    RESOURCE.parent.mkdir(parents=True, exist_ok=True)
    # Commit a complete archive in one rename.
    tmp = RESOURCE.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, origin_F_m=origin,
                        spacing_xyz_m=np.full(3, pitch, np.float32), axis_order='zyx', sdf_m=values)
    tmp.replace(RESOURCE)


def preview(v, f, p, groups, dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sample_automate_points import plot_mesh
    import trimesh

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 6), constrained_layout=True)
    mesh = trimesh.Trimesh(v,f,process=False)
    for ax,dims,title in zip(axes, ([0,2],[0,1]), ('Side view','End view')):
        plot_mesh(ax, mesh, p, groups, dims)
        ax.set_title(title)
    fig.suptitle('00015 | Axial bands: purple (leading), blue, orange, green (trailing)')
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=165); plt.close(fig)


def check(v, f, socket, dest):
    import torch
    import trimesh
    from isaaclab.utils.math import matrix_from_quat
    from pose_while_inserting.sdf_00015 import FixtureSDF, RESOURCE, ELL_C_M

    geom = FixtureSDF().double()
    with np.load(RESOURCE.parent/'automate/00015.npz') as a:
        groups = a['axial_bin']
    pts = geom.query_points_P.numpy()
    if np.unique(pts, axis=0).shape != (64,3):
        raise ValueError('Query point IDs must be distinct')
    # Work in mm in the independent verifier: trimesh uses absolute tolerances.
    plug = trimesh.Trimesh(1000*v, f, process=False)
    _, err, _ = trimesh.proximity.closest_point_naive(plug, pts*1000)
    err /= 1000
    assert err.max() < 2e-8, err.max()
    solid = trimesh.Trimesh(socket[0]*1000, socket[1], process=True)
    assert solid.is_watertight and solid.is_winding_consistent and solid.volume > 0

    # Surface datum: triangle interior on the broad top face, well away from the lip.
    top = np.flatnonzero(solid.triangles[:,:,2].min(axis=1) > 25.38)
    surface = solid.triangles_center[top[solid.area_faces[top].argmax()]] / 1000
    probes = np.array([[0,0,0.012],[0.009,0,0.012],[0.016,0,0.012],surface])
    d = geom.query(torch.tensor(probes)).numpy()
    assert d[0] > 0 and d[1] < 0 and d[2] > 0 and abs(d[3]) < 2e-5, (probes, d)
    _, exact, _ = trimesh.proximity.closest_point_naive(solid, pts*1000)
    exact /= 1000
    # trimesh signed_distance uses the opposite sign; verify near-wall alignment independently.
    truth = -trimesh.proximity.signed_distance(solid, pts*1000)/1000
    aligned = geom.distances(torch.eye(4, dtype=torch.double)).numpy()
    max_interp = np.abs(aligned-truth).max()
    assert max_interp < 0.0002 and np.allclose(abs(truth), exact, atol=1e-8), max_interp
    print('CAD point error m', err.max(), 'sign probes xyz_mm and sdf_mm', np.c_[probes,d]*1000,
          'aligned max interpolation error mm', max_interp*1000, flush=True)

    # Non-identity frames and six independent perturbations (m, radians).
    def transform(x):
        rx = torch.linalg.vector_norm(x[3:])
        q = torch.cat((torch.cos(rx/2).reshape(1), 0.5*torch.sinc(rx/(2*torch.pi))*x[3:]))
        m = torch.eye(4,dtype=x.dtype)
        m[:3,:3] = matrix_from_quat(q)
        m[:3,3] = x[:3]
        return m
    a = transform(torch.tensor([0.011,-0.006,0.035, 0.08,0.20,-0.13],dtype=torch.double))
    target = transform(torch.tensor([0.00037,-0.00016,0.00931, 0.016,-0.022,0.019],dtype=torch.double))
    local = torch.linalg.solve(a, target)
    labels = geom.true_distances(target.requires_grad_())
    assert not labels.requires_grad and geom.critic_input(labels).shape == (64,)
    identity_loss, _ = geom.pose_loss(a,local,labels)
    assert identity_loss.item() < 1e-22
    x = torch.tensor([0.00043,-0.00033,0.00016, 0.009,-0.013,0.016],dtype=torch.double,requires_grad=True)
    def loss(delta):
        return geom.pose_loss(a, local @ transform(delta), labels)[0]
    value = loss(x)
    grad, = torch.autograd.grad(value, x)
    h = torch.tensor([1e-8]*3 + [1e-7]*3,dtype=x.dtype)
    dx = torch.diag(h)
    numerical = torch.stack([(loss(x.detach()+shift)-loss(x.detach()-shift))/(2*step) for shift,step in zip(dx,h)])
    torch.testing.assert_close(grad, numerical, rtol=5e-4, atol=1e-6)
    # Refresh labels at the existing assembled, pre-insertion and original reset poses.
    from pose_while_inserting.automate_00015 import SceneConfig
    cfg = SceneConfig()
    poses = torch.eye(4,dtype=torch.double).repeat(3,1,1)
    poses[:, :3, 3] = torch.tensor([cfg.target_pos, (0,0,0.030), cfg.initial_pos],dtype=torch.double)
    refreshed = geom.true_distances(poses)
    loss_check, _ = geom.pose_loss(torch.eye(4,dtype=torch.double),poses,refreshed)
    torch.testing.assert_close(loss_check, torch.zeros_like(loss_check))
    torch.testing.assert_close(geom.critic_input(refreshed)*ELL_C_M, refreshed)
    print('Requeried labels (assembled, preinsert, reset) mm',
          (refreshed.amin(1)*1000).tolist(), (refreshed.amax(1)*1000).tolist(), flush=True)
    batch = geom.true_distances(torch.stack([target, a @ local]))
    torch.testing.assert_close(batch, labels.expand(2,-1))
    print('matched_loss', identity_loss.item(), 'perturbed_loss',value.item(), 'gradient',grad.tolist(),
          'finite_difference',numerical.tolist(), 'max_abs_error', (grad-numerical).abs().max().item(), flush=True)
    preview(v,f,pts,groups,dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true', help='Regenerate the fixed asset from official CAD')
    parser.add_argument('--reward-points-only', action='store_true', help='Generate only the 1000 task reward points')
    parser.add_argument('--capture-only', action='store_true', help='Extract the 00015 leading edge and socket opening')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args,fast_shutdown=False).app
    try:
        from pose_while_inserting.candidate_00015 import cad_triangles
        v, f = cad_triangles('plug')
        if args.reward_points_only:
            from pose_while_inserting.reward_00015 import prepare_points, RESOURCE
            prepare_points((v, f))
            print('REWARD_POINTS', RESOURCE, flush=True)
            return
        fixture = cad_triangles('socket')
        if args.capture_only:
            from pose_while_inserting.blind_00015 import prepare_capture, RESOURCE
            prepare_capture((v, f), fixture)
            print('CAPTURE_GEOMETRY', RESOURCE, flush=True)
            return
        if args.build:
            bake(fixture, args.device)
        dest = Path.home()/'.cache/pose_while_inserting/sdf-00015/query_points.png'
        check(v,f,fixture,dest)
        print('SDF_OK',dest,flush=True)
    finally:
        app.close()

if __name__ == '__main__':
    main()
