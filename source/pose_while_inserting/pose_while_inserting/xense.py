"""Nominal inner-face WS installation on the two real FR3 finger links."""
from pathlib import Path

import numpy as np
import torch
from pxr import Gf, UsdGeom

from .fr3 import ARM, FINGERS, TCP, reset_robot, step_robot

ASSETS = Path(__file__).resolve().parents[3] / 'assets/xense/g1_ws'
LINKS = ('fr3_leftfinger', 'fr3_rightfinger')
INITIAL, CLOSED = 0.010, 0.005  # per-joint outward travel, metres


def install(stage, root):
    # Register the adapter hole midpoint (-13, y, 0) mm at (0, ±11.4, 12)
    # on the inner slide face. Keep the sensor seat and contact frame from the USD.
    for link, sign in zip(LINKS, (1, -1)):
        finger = stage.GetPrimAtPath(f'{root}/{link}')
        finger.GetChild('visuals').SetActive(False)
        colliders = finger.GetChild('collisions')
        for name in ('mesh_0', 'mesh_2', 'mesh_3'):
            colliders.GetChild(name).SetActive(False)
        slider = UsdGeom.Xform.Define(stage, finger.GetPath().AppendChild('Slider'))
        slider.GetPrim().GetReferences().AddReference(str(ASSETS / 'fr3-slider.usdc'))
        if sign < 0:
            slider.AddRotateZOp().Set(180)
        mount = UsdGeom.Xform.Define(stage, finger.GetPath().AppendChild('WS'))
        mount.GetPrim().GetReferences().AddReference(str(ASSETS / 'candidate-fit.usda'))
        mount.AddTranslateOp().Set((0, sign * (0.0114 + 0.010514701813), 0.025))
        # CAD +X -> finger +Z, +Y inward, +Z -> ±X. Both bases are right handed.
        rot = Gf.Matrix3d(0, 0, 1, 0, -sign, 0, sign, 0, 0)
        mount.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(rot.ExtractRotation().GetQuat())


def check_motion(app, ctx, robot, socket, plug, steps):
    data = robot.data
    fingers = robot.find_joints(FINGERS, preserve_order=True)[0]
    arm = robot.find_joints(ARM, preserve_order=True)[0]
    q0, v0 = data.default_joint_pos.clone(), data.default_joint_vel.clone()
    root = robot.cfg.prim_path
    stage = ctx.stage
    cache = UsdGeom.XformCache()
    contacts, vertices = [], []
    for name in LINKS:
        link = stage.GetPrimAtPath(f'{root}/{name}')
        mount = link.GetChild('WS')
        contact = mount.GetChild('Sensor').GetChild('NominalContact')
        contacts.append(cache.ComputeRelativeTransform(contact, link)[0])
        points = []
        for path in ('Adapter/Adapter', 'Sensor/Base', 'Sensor/Sheet'):
            prim = stage.GetPrimAtPath(mount.GetPath().AppendPath(path))
            mat = np.asarray(cache.ComputeRelativeTransform(prim, link)[0])
            xyz = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            faces = np.asarray(UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            points.append((xyz @ mat[:3, :3] + mat[3, :3])[faces])
        vertices.append(np.concatenate(points))
    # Read the moving links from PhysX; Fabric can leave authored USD poses at rest.
    body_ids = robot.find_bodies([*LINKS, TCP], preserve_order=True)[0]
    palm = UsdGeom.Mesh.Get(stage, f'{root}/fr3_hand/visuals')
    palm_link = stage.GetPrimAtPath(f'{root}/fr3_hand')
    mat = np.asarray(cache.ComputeRelativeTransform(palm.GetPrim(), palm_link)[0])
    xyz = np.asarray(palm.GetPointsAttr().Get()) @ mat[:3,:3] + mat[3,:3]
    palm_tri = xyz[np.asarray(palm.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)]
    palm_min, palm_max = palm_tri.min(axis=1), palm_tri.max(axis=1)
    hand_id = robot.find_bodies('fr3_hand')[0][0]

    def matrix(pose):
        x, y, z, w, i, j, k = pose
        return Gf.Matrix4d(1).SetRotate(Gf.Quatd(w, i, j, k)).SetTranslateOnly((x, y, z))

    # The local link origins coincide in Y at joint zero for this Franka Hand.
    g0 = contacts[0].ExtractTranslation()[1] - contacts[1].ExtractTranslation()[1]
    print('XENSE_G0_M', format(g0,'.15g'), flush=True)

    def measure(label, target):
        q = data.joint_pos[0, fingers].cpu().numpy()
        np.testing.assert_allclose(q, target, rtol=0, atol=2e-5)
        left, right, tcp, hand = [matrix(row) for row in
            data.body_link_pose_w[0, [*body_ids,hand_id]].cpu().tolist()]
        frames, bounds = [], []
        palm_margins = []
        for link, contact, points in zip((left,right), contacts, vertices):
            frame = contact * link * tcp.GetInverse()
            frames.append(frame)
            t = np.asarray(link * hand.GetInverse())
            tri = points @ t[:3, :3] + t[3, :3]
            low, high = tri.min(axis=1), tri.max(axis=1)
            bounds.append((low.min(axis=0), high.max(axis=0)))
            # Exclude triangle pairs already separated in Z by at least 1 mm,
            # then test the remaining triangle boxes on all three hand axes.
            margin = 0.001
            near_ws = low[:, 2] <= palm_max[:, 2].max() + margin
            near_palm = palm_max[:, 2] >= low[:, 2].min() - margin
            if near_ws.any() and near_palm.any():
                sep = np.maximum(palm_min[near_palm] - high[near_ws, None],
                                 low[near_ws, None] - palm_max[near_palm])
                margin = min(margin, sep.max(axis=2).min())
            palm_margins.append(float(margin))
        pos = np.array([list(m.ExtractTranslation()) for m in frames])
        normals = np.array([list(m.TransformDir(Gf.Vec3d(0,0,1))) for m in frames])
        np.testing.assert_allclose(normals, [[0,-1,0],[0,1,0]], rtol=0, atol=2e-5)
        gap = (pos[1]-pos[0]) @ normals[0]
        np.testing.assert_allclose(gap, g0+q.sum(), rtol=0, atol=2e-6)
        np.testing.assert_allclose(pos[0,[0,2]], pos[1,[0,2]], rtol=0, atol=2e-6)
        bilateral = bounds[0][0][1]-bounds[1][1][1]
        print(label,'q_m',q.tolist(),'tcp_pos_m',pos.tolist(),'tcp_normals',normals.tolist(),
              'tcp_quat_wxyz',[[m.ExtractRotationQuat().GetReal(),*m.ExtractRotationQuat().GetImaginary()]
                               for m in frames], 'gap_m',gap,'mesh_clearance_y_m',bilateral,
              'palm_clearance_bound_m',palm_margins,flush=True)
        if not min(bilateral,*palm_margins)>0:
            raise RuntimeError('No separating clearance found for a mounted assembly')
        return pos

    def move(target, count):
        robot.set_joint_position_target(q0.new_tensor([[target]]), joint_ids=fingers[:1])
        for _ in range(count):
            step_robot(app, ctx, robot, socket, plug, arm)
            q = data.joint_pos[0,fingers]
            if not torch.all((q >= CLOSED-2e-5) & (q <= INITIAL+2e-5)):
                raise RuntimeError(f'Finger travel left the verification interval: {q}')

    reset_robot(robot, plug, q0, v0)
    move(INITIAL, steps)
    center = data.body_link_pos_w[0,body_ids[-1]].cpu().numpy()
    ctx.set_camera_view(eye=tuple(center+[0.19,0.04,-0.045]),target=tuple(center))
    home = measure('OPEN', INITIAL)
    move(CLOSED, steps)
    closed = measure('CLOSE', CLOSED)
    np.testing.assert_allclose(home[:,1]-closed[:,1],[INITIAL-CLOSED,CLOSED-INITIAL],atol=2e-5,rtol=0)
    move(INITIAL, steps)
    np.testing.assert_allclose(measure('REOPEN',INITIAL),home,atol=2e-6,rtol=0)
    move(CLOSED,steps)
    reset_robot(robot, plug, q0, v0)
    torch.testing.assert_close(data.joint_pos_target,q0)
    torch.testing.assert_close(data.joint_vel_target,v0)
    torch.testing.assert_close(data.joint_vel,v0)
    for _ in range(steps):
        step_robot(app, ctx, robot, socket, plug, arm)
    np.testing.assert_allclose(measure('RESET_HOLD',INITIAL),home,atol=2e-6,rtol=0)
    print('XENSE_OK',flush=True)
