"""CAD-only rendering of a 00015 plug pose expressed in the existing hand TCP."""
import numpy as np
import torch
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh
from .automate_00015 import SceneConfig
from .fr3 import FINGERS, ROBOT, TCP
from .ws_observation import CLIP, ENVELOPE, HEIGHT, PAD_SIZE, STANDOFF, WIDTH, GelSightProxy
from .xense import LINKS, install

from .contact_masks import CONTACT_M, geometric_mask


def rgb_error(predicted, observed, valid):
    """Absolute channel differences and pooled MAE on the fixed left/right mask, in DN."""
    err = np.abs(predicted.astype(np.int16) - observed)
    return err, float(err[valid].mean())


def cad_triangles(part):
    """Return the named 00015 visual CAD in its rigid-body frame, in metres."""
    stage = Usd.Stage.Open(f'{SceneConfig().asset_dir}/{part}.usd')
    body, = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    visual = body.GetChild('visuals')
    prim, = [p for p in Usd.PrimRange(visual, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
    mesh = UsdGeom.Mesh(prim)
    if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError('Expected triangulated 00015 visual CAD')
    # USD uses row vectors. Preserve the mesh hierarchy relative to the measured link origin.
    m = np.asarray(UsdGeom.XformCache().ComputeRelativeTransform(prim, body)[0])
    pts = np.asarray(mesh.GetPointsAttr().Get()) @ m[:3, :3] + m[3, :3]
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    return pts * UsdGeom.GetStageMetersPerUnit(stage), faces


def _joint_frame(joint, index):
    pos, rot = ((joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr()) if index == 0 else
                (joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr()))
    m = Gf.Matrix4d(1).SetRotate(Gf.Quatd(rot.Get())).SetTranslateOnly(Gf.Vec3d(pos.Get()))
    return np.array(m).T


def _finger_kinematics():
    stage = Usd.Stage.Open(ROBOT.spawn.usd_path)
    stage.SetEditTarget(stage.GetSessionLayer())
    root = stage.GetDefaultPrim()
    install(stage, str(root.GetPath()))
    hand = root.GetChild('fr3_hand')
    tcp_hand = np.linalg.inv(_joint_frame(UsdPhysics.FixedJoint(hand.GetChild(TCP+'_joint')), 0))
    cache = UsdGeom.XformCache()
    zero, axes = [], []
    for link, name in zip(LINKS, FINGERS):
        finger = root.GetChild(link)
        face = finger.GetChild('WS').GetChild('Sensor').GetChild('NominalContact')
        finger_face = np.array(cache.ComputeRelativeTransform(face, finger)[0]).T
        joint = UsdPhysics.PrismaticJoint(hand.GetChild(name))
        tcp_joint = tcp_hand @ _joint_frame(joint, 0)
        zero.append(tcp_joint @ np.linalg.inv(_joint_frame(joint, 1)) @ finger_face)
        axis = 'XYZ'.index(joint.GetAxisAttr().Get())
        axes.append(tcp_joint[:3, axis])
    return np.stack(zero), np.stack(axes)


class CandidateRenderer:
    """Initialize once. render() takes only a candidate, measured jaw travel and reference data."""

    def __init__(self, device):
        self.device = device
        vertices, faces = cad_triangles('plug')
        self.mesh = convert_to_warp_mesh(vertices, faces, device)
        self.triangles = vertices[faces]
        self.bounds = vertices.min(axis=0), vertices.max(axis=0)
        self.zero, self.axes = _finger_kinematics()
        self.optics = GelSightProxy(device)
        v, u = np.indices((HEIGHT, WIDTH))
        x = (u + 0.5 - WIDTH/2) * PAD_SIZE[0]/WIDTH/STANDOFF
        y = (v + 0.5 - HEIGHT/2) * PAD_SIZE[1]/HEIGHT/STANDOFF
        slopes = np.stack((x, y, np.ones_like(x)), axis=-1).reshape(-1, 3)
        # Clip in axial depth. Put each start point on the near plane.
        self.starts = slopes * CLIP[0] - [0, 0, STANDOFF]
        self.dirs = slopes / np.linalg.norm(slopes, axis=-1, keepdims=True)
        self.max_dist = float((CLIP[1] - CLIP[0]) / self.dirs[:, 2].min())

    def _inside_plug(self, point):
        # The first forward hit can be an exit if a proposed pose encloses a pinhole.
        if np.any(point < self.bounds[0]) or np.any(point > self.bounds[1]):
            return False
        a, b, c = (self.triangles - point).transpose(1, 0, 2)
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        numerator = np.sum(a * np.cross(b, c), axis=1)
        denominator = (la*lb*lc + np.sum(a*b, axis=1)*lc
                       + np.sum(a*c, axis=1)*lb + np.sum(b*c, axis=1)*la)
        return abs(np.arctan2(numerator, denominator).sum()) > np.pi

    def contact_batch(self, poses, joints, reference, valid):
        """Paired pinhole rays for one block, same scalar geometry and clipping tests."""
        finite = np.isfinite(poses).all(1) & (np.linalg.norm(poses[:,3:],axis=1) >= 1e-12)
        safe = poses.copy()
        safe[~finite] = [0,0,0,1,0,0,0]
        T = np.broadcast_to(np.eye(4), (len(safe),4,4)).copy()
        T[:,:3,:3] = Rotation.from_quat(safe[:,[4,5,6,3]]).as_matrix()
        T[:,:3,3] = safe[:,:3]
        sensor = self.zero.copy()
        sensor[:,:3,3] += self.axes * joints[:,None]
        inv = np.linalg.inv(np.linalg.inv(sensor) @ T[:,None])
        rot = inv[:,:,:3,:3].swapaxes(-2,-1)
        origin = inv[:,:,:3,3] - STANDOFF * rot[:,:,2]
        for i,side in np.argwhere(((origin >= self.bounds[0]) & (origin <= self.bounds[1])).all(-1)):
            finite[i] &= not self._inside_plug(origin[i,side])
        if not hasattr(self, '_device_rays'):
            self._device_rays = torch.as_tensor(self.dirs,device=self.device)
        direction = (self._device_rays @ torch.as_tensor(rot,device=self.device)).float().contiguous()
        start = torch.as_tensor(origin,device=self.device,dtype=torch.float32)[:,:,None].expand_as(direction).contiguous()
        _,t,_,_ = raycast_mesh(start.flatten(0,1),direction.flatten(0,1),self.mesh,max_dist=CLIP[1]/self.dirs[:,2].min(),return_distance=True)
        axial = (t.view(len(poses),2,-1)*self._device_rays[:,2]).reshape(len(poses),2,HEIGHT,WIDTH)
        ok = torch.as_tensor(finite,device=self.device) & ~((axial < CLIP[0]) | axial.isnan()).flatten(1).any(1)
        h = (reference-torch.minimum(reference,axial).float()-ENVELOPE).clamp_min(0)
        ok &= ~((h > STANDOFF-CLIP[0]) & valid).flatten(1).any(1) & (reference.isfinite() | ~valid).all()
        return (h > CONTACT_M) & valid & ok[:,None,None,None],ok

    def render_contact(self, pose, joints, reference_m, valid):
        """Recast from the pinholes so foreground beyond the allowed gel depth is observable."""
        return self._render(pose, joints, reference_m, valid, mask_only=True)

    def render(self, pose, joints, reference_m, valid):
        return self._render(pose, joints, reference_m, valid, mask_only=False)

    def _render(self, pose, joints, reference_m, valid, *, mask_only):
        """pose=(x,y,z,w,i,j,k), metres; joints=(qL,qR), metres. Arrays are left/right ordered."""
        pose, joints = np.asarray(pose), np.asarray(joints)
        shape = (2, HEIGHT, WIDTH)

        def invalid(reason):
            return dict(contact=np.zeros(shape, dtype=bool), candidate_valid=False, reason=reason)

        if mask_only and (pose.shape != (7,) or not np.isfinite(pose).all()
                          or np.linalg.norm(pose[3:]) < 1e-12):
            return invalid('invalid pose')
        if pose.shape != (7,) or joints.shape != (2,) or not np.isfinite(np.r_[pose, joints]).all():
            raise ValueError('Expected finite TCP plug pose (7,) and jaw positions (2,)')
        if reference_m.shape != shape or valid.shape != shape:
            raise ValueError(f'Expected reference and fixed valid mask {shape}')
        tcp_plug = np.eye(4)
        tcp_plug[:3, 3] = pose[:3]
        tcp_plug[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        tcp_sensor = self.zero.copy()
        tcp_sensor[:, :3, 3] += self.axes * joints[:, None]
        sensor_plug = np.linalg.inv(tcp_sensor) @ tcp_plug
        plug_sensor = np.linalg.inv(sensor_plug)
        rot = plug_sensor[:, :3, :3].transpose(0, 2, 1)
        start_local = np.broadcast_to([0, 0, -STANDOFF], self.starts.shape) if mask_only else self.starts
        starts = start_local @ rot + plug_sensor[:, None, :3, 3]
        if mask_only and any(self._inside_plug(origin) for origin in starts[:, 0]):
            return invalid('pinhole inside plug')
        dirs = self.dirs @ rot
        max_distance = CLIP[1] / self.dirs[:, 2].min() if mask_only else self.max_dist
        _, t, _, _ = raycast_mesh(torch.tensor(starts, device=self.device, dtype=torch.float32),
                                  torch.tensor(dirs, device=self.device, dtype=torch.float32),
                                  self.mesh, max_dist=max_distance, return_distance=True)
        axial = ((0 if mask_only else CLIP[0]) + t.cpu().numpy() * self.dirs[:, 2]).reshape(shape)
        if mask_only:
            if np.isnan(axial).any() or np.isneginf(axial).any() or not np.isfinite(reference_m[valid]).all():
                return invalid('nonfinite geometry or reference')
            # The previous camera near plane is the largest observable indentation (0.5 mm).
            if (axial < CLIP[0]).any():
                return invalid('indentation beyond near plane')
        depth = np.minimum(reference_m, axial).astype(np.float32)
        depth = np.where(valid, depth, np.nan)
        delta = reference_m - depth
        height = np.maximum(delta - ENVELOPE, 0)
        if mask_only and np.any(height[valid] > STANDOFF - CLIP[0]):
            return invalid('indentation beyond calibrated range')
        mask = geometric_mask(height, valid)
        if mask_only:
            return dict(contact=mask, candidate_valid=True, reason='ok')
        return dict(depth_m=depth, depth_delta_m=delta, height_m=height, contact=mask,
                    rgb=self.optics.render(np.where(valid, height, 0)))
