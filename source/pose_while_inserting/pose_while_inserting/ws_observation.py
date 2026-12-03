"""Paired nominal WS depth cameras for the 00015 grasp, in left/right order."""
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from pxr import UsdGeom, Vt

from isaaclab.sensors import TiledCamera, TiledCameraCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab_contrib.sensors.tacsl_sensor import VisuoTactileSensor, VisuoTactileSensorCfg

from .infra_timing import region
from .contact_masks import CONTACT_M, geometric_mask
from .grasp_00015 import PAD_SIZE
from .xense import LINKS

WIDTH, HEIGHT = 144, 84
STANDOFF = 0.015
ENVELOPE = 0.0005  # optical datum in front of the nominal rigid contact surface
CLIP = (STANDOFF - 0.0005, STANDOFF + 0.002)
KEY = 'distance_to_image_plane'
CACHE = Path.home() / '.cache/pose_while_inserting/ws-depth'


class WSDepthSensor(VisuoTactileSensor):
    """TacSL 2.3.2 initializes GelSight RGB unconditionally; use its depth path alone."""

    def _initialize_camera_tactile(self):
        # The native force-field branch owns this PhysX view. A depth-only sensor
        # must release it before Replicator outlives the physics plugin at shutdown.
        self._physics_sim_view = None
        camera = self._camera_sensor = TiledCamera(self.cfg.camera_cfg)
        if not camera.is_initialized:
            camera._initialize_impl()
            camera._is_initialized = True

    def _update_camera_tactile(self, env_ids):
        self._camera_sensor.update(self._sim_physics_dt)
        self._data.tactile_depth_image = self._camera_sensor.data.output[KEY]


def install(stage, root, *, create_sensor=True):
    for link in LINKS:
        base = f'{root}/{link}/WS/Sensor'
        face = base + '/NominalContact'
        # Session-only optical window in the CAD visual mesh. The housing hull,
        # sheet and physical pad remain separate, with their existing collisions.
        mesh = UsdGeom.Mesh.Get(stage, base + '/Base')
        points = np.asarray(mesh.GetPointsAttr().Get())
        triangles = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        plane_y = UsdGeom.Xformable(stage.GetPrimAtPath(face)).GetLocalTransformation().ExtractTranslation()[1]
        cap = np.all(np.abs(points[triangles, 1] - plane_y) < 1e-6, axis=1)
        if not np.any(cap):
            raise RuntimeError('WS CAD contact-face triangles not found')
        kept = triangles[~cap]
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(kept), 3, np.int32)))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(kept.flatten()))
        UsdGeom.Imageable(stage.GetPrimAtPath(base + '/HousingCollision')).MakeInvisible()
        UsdGeom.Imageable(stage.GetPrimAtPath(face + '/RigidPad')).MakeInvisible()

        # Single-sided optical datum facing the camera. It has no physics API.
        datum = UsdGeom.Mesh.Define(stage, face + '/OpticalDatum')
        x, y = (s * 0.55 for s in PAD_SIZE[:2])
        datum.CreatePointsAttr([(-x,-y,ENVELOPE), (-x,y,ENVELOPE), (x,y,ENVELOPE), (x,-y,ENVELOPE)])
        datum.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        datum.CreateFaceVertexCountsAttr([4])
        datum.CreateSubdivisionSchemeAttr('none')
    return sensor_for_root(root) if create_sensor else None


def sensor_for_root(root):
    # A single RTX tiled product captures both moving cameras in the same render.
    pair = f'{root}/fr3_.*finger/WS/Sensor/NominalContact'
    camera = TiledCameraCfg(
        prim_path=pair + '/DepthCamera', width=WIDTH, height=HEIGHT, data_types=[KEY],
        offset=TiledCameraCfg.OffsetCfg(pos=(0, 0, -STANDOFF), rot=(0, 1, 0, 0), convention='opengl'),
        spawn=PinholeCameraCfg(focal_length=STANDOFF*1000, horizontal_aperture=PAD_SIZE[0]*1000,
                               clipping_range=CLIP),
    )
    return WSDepthSensor(VisuoTactileSensorCfg(
        prim_path=pair, camera_cfg=camera, render_cfg=None, enable_camera_tactile=True,
        enable_force_field=False, tactile_array_size=(0, 0), tactile_margin=0.0,
    ))


class GelSightProxy:
    """Render on the complete calibrated R1.5 raster, then sample the WS view."""

    def __init__(self, device):
        from isaaclab_assets.sensors import GELSIGHT_R15_CFG
        from isaaclab_contrib.sensors.tacsl_sensor.visuotactile_render import GelsightRender

        cfg = GELSIGHT_R15_CFG
        self.renderer = GelsightRender(cfg, device)
        h, w = cfg.image_height, cfg.image_width
        if self.renderer.background.shape != (h, w, 3):
            raise ValueError('R1.5 background and polynomial raster dimensions must match')
        # Centred nominal mounting: native +v along WS +X, native +u along WS -Y.
        # Both grids use pixel centres. The WS pitch is at the undeformed plane.
        pitch_x, pitch_y = PAD_SIZE[0]*1000/WIDTH, PAD_SIZE[1]*1000/HEIGHT
        scale = cfg.mm_per_pixel
        v, u = np.indices((h, w), dtype=np.float32)
        self.to_native = ((WIDTH-1)/2 + (v-(h-1)/2)*scale/pitch_x,
                          (HEIGHT-1)/2 - (u-(w-1)/2)*scale/pitch_y)
        y, x = np.indices((HEIGHT, WIDTH), dtype=np.float32)
        self.to_ws = ((w-1)/2 - (y-(HEIGHT-1)/2)*pitch_y/scale,
                      (h-1)/2 + (x-(WIDTH-1)/2)*pitch_x/scale)

    def render(self, height):
        # Beyond the WS crop the nominal gel is unloaded. Height remains in metres.
        native = np.stack([cv2.remap(h, *self.to_native, cv2.INTER_LINEAR) for h in height])
        rgb = self.renderer.render(torch.as_tensor(native, device=self.renderer.device)).cpu().numpy()
        return np.stack([cv2.remap(im, *self.to_ws, cv2.INTER_LINEAR) for im in rgb])


class UnloadedReferenceError(RuntimeError):
    """A specific unloaded camera pair failed its fixed depth calibration."""


class PairedObservation:
    def __init__(self, sensor, *, rgb_device=None, robot_path=None):
        self.robot_path = robot_path
        self.sensor = sensor
        self.reference = None
        self.optics = GelSightProxy(rgb_device) if rgb_device is not None else None
        self.cache = CACHE.with_name('ws-rgb') if self.optics else CACHE

    def sample(self, ctx, joints, gap, *, set_reference=False):
        """Return synchronized CPU arrays. Set the reference only with an empty view."""
        # Render both views at the same completed physics tick, including after teleports.
        step = ctx.current_time_step_index
        with region("rgb_views"):
            for _ in range(4):
                ctx.render()
        sensor = self.sensor
        # Read the actual tiled-camera order and expose a fixed left/right interface.
        paths = [str(camera.GetPath()) for camera in sensor._camera_sensor._sensor_prims]
        if self.robot_path:
            order = [paths.index(f'{self.robot_path}/{link}/WS/Sensor/NominalContact/DepthCamera') for link in LINKS]
        else:
            links = [p.split('/')[-5] for p in paths]
            order = [links.index(link) for link in LINKS]
        # A cloned scene renders the entire camera tile in a single Kit frame.
        # A new render serial also distinguishes different reset writes at the same tick.
        serial = getattr(ctx, 'tile_serial', None)
        if serial is not None and getattr(sensor, '_last_tile_serial', None) != serial:
            sensor.update(ctx.get_physics_dt(), force_recompute=True)
            sensor._last_tile_serial = serial
        if set_reference:
            if self.robot_path:
                camera = sensor._camera_sensor
                if serial is None:
                    camera.update(ctx.get_physics_dt(), force_recompute=True)
                self.reference = camera.data.output[KEY][order, :, :, 0].cpu().numpy()
                if not np.allclose(self.reference, STANDOFF + ENVELOPE, atol=5e-6, rtol=0):
                    extrema = np.percentile(self.reference, [0, 50, 100])
                    self.reference = None
                    raise UnloadedReferenceError(f"{self.robot_path}: unloaded depth min/median/max {extrema}")
            else:
                self.reference = sensor.get_initial_render()[KEY][order, :, :, 0].cpu().numpy()
        if self.reference is None:
            raise RuntimeError('Capture a no-contact reference before sampling the WS pair')
        if serial is None:
            sensor.update(ctx.get_physics_dt(), force_recompute=True)
        raw = sensor.data.tactile_depth_image[order, :, :, 0].cpu().numpy()
        if step != ctx.current_time_step_index:
            raise RuntimeError('Physics advanced while acquiring the paired images')
        ref = self.reference
        valid = np.isfinite(raw) & np.isfinite(ref) & (raw > 0) & (ref > 0)
        diff = np.full_like(raw, np.nan)
        np.subtract(ref, raw, out=diff, where=valid)
        height = np.maximum(diff - ENVELOPE, 0)
        frame = dict(physics_step=step, sides=np.array(['left', 'right']), joint_position_m=joints.copy(),
                    joint_opening_m=joints.sum(), contact_gap_m=gap, depth_m=raw, reference_m=ref,
                    depth_delta_m=diff, height_m=height, valid=valid)

        if self.optics:
            with region('rgb_optics'):
                frame['rgb'] = self.optics.render(np.where(valid, height, 0))
        return frame

    def capture(self, ctx, phase, joints, gap, *, pair_load, plug_tcp):
        frame = self.sample(ctx, joints, gap, set_reference=(phase == 'no_contact'))
        raw, ref = frame['depth_m'], frame['reference_m']
        diff, height, valid = frame['depth_delta_m'], frame['height_m'], frame['valid']
        step = frame['physics_step']
        for i, side in enumerate(('left', 'right')):
            mask = valid[i]
            if not mask.all() or np.max(abs(ref[i] - (STANDOFF + ENVELOPE))) > 5e-6:
                raise RuntimeError(f'{side}: invalid depth or occluded no-contact optical datum')
            changed = mask & (diff[i] > ENVELOPE/2)
            print('WS_DEPTH', phase, side, 'step', step, 'valid', mask.sum(),
                  'raw_range_m', raw[i][mask].min(), raw[i][mask].max(),
                  'delta_range_mm', np.nanmin(diff[i])*1000, np.nanmax(diff[i])*1000,
                  'height_max_mm', np.nanmax(height[i])*1000, 'changed_px', changed.sum(),
                  'centroid_uv', np.argwhere(changed).mean(0)[::-1] if changed.any() else None, flush=True)
            if phase == 'stable' and not changed.any():
                raise RuntimeError(f'{side}: no grasp depth signal')
            if phase == 'released' and np.nanmax(abs(diff[i])) > 5e-6:
                raise RuntimeError(f'{side}: released view differs from its reference')
        if self.optics:
            if phase == 'no_contact':
                self.rgb_reference = frame['rgb'].copy()
            rgb_delta = np.abs(frame['rgb'].astype(int) - self.rgb_reference).max(axis=-1)
            for i, side in enumerate(('left', 'right')):
                peak = height[i].max()
                loaded = geometric_mask(height[i], valid[i])
                edge = cv2.dilate(loaded.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
                print('WS_GEL', phase, side, 'pair_normal_N', pair_load[i], 'peak_um', peak*1e6,
                      'rgb_changed_px', np.count_nonzero(rgb_delta[i]), 'rgb_peak_DN', rgb_delta[i].max(),
                      'plug_in_tcp_xyz_wxyz', plug_tcp.tolist(), flush=True)
                if phase == 'stable':
                    if not (pair_load[i] > 0.02 and CONTACT_M < peak < PAD_SIZE[2]/4
                            and rgb_delta[i][edge].max() > 1 and not rgb_delta[i][~edge].any()):
                        raise RuntimeError(f'{side}: load, indentation or localized RGB response failed')
                elif pair_load[i] > 0.01 or peak > 1e-6 or rgb_delta[i].any():
                    raise RuntimeError(f'{side}: unloaded height, force or RGB did not recover')
            # These fields are recorded for validation only; sample() excludes them.
            frame.update(diag_pair_normal_N=np.asarray(pair_load), diag_plug_in_tcp_xyz_wxyz=plug_tcp)
        self.cache.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.cache / f'{phase}.npz', **frame)
        if phase == 'released':
            self.preview()

    def preview(self):
        columns = 4 if self.optics else 2
        canvas = Image.new('RGB', (WIDTH*2*columns, 3*(HEIGHT*2+22)+22), 'white')
        draw = ImageDraw.Draw(canvas)
        for row, phase in enumerate(('no_contact', 'stable', 'released')):
            with np.load(self.cache / f'{phase}.npz') as frame:
                for i, side in enumerate(('left', 'right')):
                    d = frame['height_m' if self.optics else 'depth_delta_m'][i]
                    v = np.uint8(np.clip(np.nan_to_num(d)/ENVELOPE, 0, 1)*255)
                    img = Image.fromarray(v).resize((WIDTH*2, HEIGHT*2), Image.Resampling.NEAREST)
                    x, y = i*WIDTH*columns, row*(HEIGHT*2+22)
                    draw.text((x+4,y+2), f'{phase} / {side} / ' + ('height' if self.optics else 'depth change'), fill='black')
                    canvas.paste(img,(x,y+22))
                    if self.optics:
                        x += WIDTH*2
                        draw.text((x+4,y+2), f'{phase} / {side} / GelSight RGB', fill='black')
                        canvas.paste(Image.fromarray(frame['rgb'][i]).resize(img.size, Image.Resampling.NEAREST),
                                     (x,y+22))
        draw.text((4, canvas.height-18), ('Indentation' if self.optics else 'Reference - depth') + ': black 0 mm, white >= 0.5 mm', fill='black')
        canvas.save(self.cache / 'preview.png')


class MaskClip:
    """Short paired RGB sequence with separate, same-step simulation labels."""
    def __init__(self, observation, name):
        from .sdf_00015 import FixtureSDF
        self.sdf = FixtureSDF()
        self.observation = observation
        self.path = CACHE.with_name('ws-mask') / (name + '.npz')
        self.frames = []

    def capture(self, ctx, phase, joints, gap, fixture_tcp, tcp_plug):
        f = self.observation.sample(ctx, joints, gap, set_reference=(phase == 'no_contact'))
        T_F_TCP, T_TCP_P = _matrix(*fixture_tcp), _matrix(*tcp_plug)
        self.frames.append(dict(phase=phase, physics_step=f['physics_step'], rgb=f['rgb'],
                                valid=f['valid'], available=f['valid'].any(axis=(1, 2)),
                                joint_position_m=f['joint_position_m'], contact_gap_m=gap,
                                label_mask=geometric_mask(f['height_m'], f['valid']),
                                label_T_F_TCP=T_F_TCP.numpy(), label_T_TCP_P=T_TCP_P.numpy(),
                                label_sdf_m=self.sdf.true_distances(T_F_TCP @ T_TCP_P).numpy()))
        if phase == 'no_contact':
            self.reference_m = f['reference_m'].copy()
        print('MASK_SAMPLE', phase, f['physics_step'], self.frames[-1]['label_mask'].sum(axis=(1,2)), flush=True)

    def save(self):
        arrays = {key: np.stack([frame[key] for frame in self.frames]) for key in self.frames[0]}
        assert (np.diff(arrays['physics_step']) > 0).all()
        self.path.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(self.path, **arrays, reference_m=self.reference_m, sides=['left', 'right'])
        print('MASK_CLIP', self.path, len(self.frames), flush=True)


def _matrix(p, q):
    from isaaclab.utils.math import matrix_from_quat
    T = torch.eye(4)
    T[:3, :3] = matrix_from_quat(q)[0].cpu()
    T[:3, 3] = p[0].cpu()
    return T


class FirstFrames:
    """Each record starts a new perception episode after an independent physical reset and hold."""
    def __init__(self, *, expanded=False):
        from .sdf_00015 import FixtureSDF
        self.sdf = FixtureSDF()
        self.frames = []
        self.expanded = expanded
        self.splits = (['train']*36 + ['validation']*8 + ['test']*8 if expanded else
                       ['train']*12 + ['holdout']*4)
        self.count = len(self.splits)
        self.start_id = 16 if expanded else 0
        self.seed = 1481 if expanded else 41
        rng = np.random.default_rng(self.seed)
        self.placements = [((rng.uniform(-1.3, 1.3)*1e-3, 0., rng.uniform(-3., 6.)*1e-3),
                            np.deg2rad(rng.uniform(-2., 2.))) for _ in range(self.count)]

    def append(self, episode, f, arm, fixture_tcp, tcp_plug):
        if not f['valid'].all() or not geometric_mask(f['height_m'], f['valid']).any(axis=(1,2)).all():
            raise RuntimeError('Invalid or unloaded first frame')
        T_F_TCP, T_TCP_P = _matrix(*fixture_tcp), _matrix(*tcp_plug)
        as_pose = lambda pq: torch.cat(pq, dim=1)[0].detach().cpu().numpy()
        self.frames.append(dict(episode=self.start_id+episode, split=self.splits[episode],
                                reset=True, history_valid=np.arange(30)==29,
                                physics_step=f['physics_step'], rgb=f['rgb'], valid=f['valid'],
                                reference_m=f['reference_m'].copy(), joint_position_m=f['joint_position_m'],
                                opening_m=f['joint_opening_m'], contact_gap_m=f['contact_gap_m'],
                                arm_q=arm.detach().cpu().numpy().copy(), tcp_in_fixture=as_pose(fixture_tcp),
                                previous_action=np.zeros(6, np.float32), label_T_F_TCP=T_F_TCP.numpy(),
                                label_pose=as_pose(tcp_plug), label_sdf_m=self.sdf.true_distances(T_F_TCP @ T_TCP_P).numpy()))
        print('PERCEPTION_RESET', self.start_id+episode, f['physics_step'], self.frames[-1]['label_pose'], flush=True)

    def save(self):
        assert len(self.frames) == self.count
        directory = CACHE.with_name('first-pose')
        directory.mkdir(exist_ok=True, parents=True)
        path = directory/('expanded_raw.npz' if self.expanded else 'frames.npz')
        temporary = path.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, sides=['left','right'],
                            **{k: np.stack([f[k] for f in self.frames]) for k in self.frames[0]})
        temporary.replace(path)
