"""Standalone 00015 asset scene. Import only after AppLauncher has started."""
from dataclasses import dataclass

import torch
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.math import combine_frame_transforms


@dataclass(frozen=True)
class SceneConfig:
    asset_dir: str = f"{ISAACLAB_NUCLEUS_DIR}/AutoMate/00015"
    # World pose; quaternions are (w, x, y, z). All lengths are metres.
    socket_pos: tuple = (0.0, 0.0, 0.1)
    socket_quat: tuple = (1.0, 0.0, 0.0, 0.0)
    # Plug poses relative to the socket frame, independently defined.
    initial_pos: tuple = (0.0, 0.0, 0.08)
    initial_quat: tuple = (1.0, 0.0, 0.0, 0.0)
    target_pos: tuple = (0.0, 0.0, 0.0)
    target_quat: tuple = (1.0, 0.0, 0.0, 0.0)
    insertion_direction_socket: tuple = (0.0, 0.0, -1.0)
    plug_mass: float = 0.019
    socket_mass: float = 0.05
    friction: float = 0.75
    contact_offset: float = 0.005
    rest_offset: float = 0.0
    sdf_resolution: int = 256
    dt: float = 1.0 / 120.0
    # No robot holds the plug in this smoke scene; disable its gravity explicitly.
    disable_plug_gravity: bool = True
    probe_velocity_world: tuple = (0.01, 0.0, 0.0)


def plug_world_pose(cfg, target=False):
    pos = cfg.target_pos if target else cfg.initial_pos
    quat = cfg.target_quat if target else cfg.initial_quat
    p, q = combine_frame_transforms(
        torch.tensor(cfg.socket_pos), torch.tensor(cfg.socket_quat),
        torch.tensor(pos), torch.tensor(quat),
    )
    return tuple(p.tolist()), tuple(q.tolist())


def create_scene(sim, cfg, root="/World"):
    """Spawn two real USDs; override collision meshes in the session stage only."""
    material = sim_utils.RigidBodyMaterialCfg(
        static_friction=cfg.friction, dynamic_friction=cfg.friction, restitution=0.0,
    )
    material.func('/World/ContactMaterial', material)

    def spawn(name, mass, disable_gravity):
        return sim_utils.UsdFileCfg(
            usd_path=f'{cfg.asset_dir}/{name}.usd',
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=disable_gravity, kinematic_enabled=False,
                solver_position_iteration_count=192, solver_velocity_iteration_count=1,
                max_depenetration_velocity=5.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=mass),
        )

    socket_spawn = spawn('socket', cfg.socket_mass, False)
    socket_spawn.articulation_props = sim_utils.ArticulationRootPropertiesCfg(fix_root_link=True)
    socket = Articulation(ArticulationCfg(
        prim_path=f'{root}/Socket', spawn=socket_spawn,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=cfg.socket_pos, rot=cfg.socket_quat, joint_pos={}, joint_vel={},
        ),
        actuators={},
    ))
    initial_pos, initial_quat = plug_world_pose(cfg)
    plug = RigidObject(RigidObjectCfg(
        prim_path=f'{root}/Plug', spawn=spawn('plug', cfg.plug_mass, cfg.disable_plug_gravity),
        init_state=RigidObjectCfg.InitialStateCfg(pos=initial_pos, rot=initial_quat),
    ))
    stage = sim.stage
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    def configure_meshes(prim):
        # AutoMate authors a merged collider on an Xform above the mesh, not on the mesh itself.
        # Referenced geometry is instanced; make only this scene copy editable.
        if prim.IsInstance():
            prim.SetInstanceable(False)
        count = 0
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            sim_utils.modify_mesh_collision_properties(
                str(prim.GetPath()), sim_utils.SDFMeshPropertiesCfg(sdf_resolution=cfg.sdf_resolution),
                stage=stage,
            )
            sim_utils.modify_collision_properties(
                str(prim.GetPath()), sim_utils.CollisionPropertiesCfg(
                    contact_offset=cfg.contact_offset, rest_offset=cfg.rest_offset,
                ), stage=stage,
            )
            sim_utils.bind_physics_material(str(prim.GetPath()), '/World/ContactMaterial')
            assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == 'sdf'
            assert PhysxSchema.PhysxSDFMeshCollisionAPI(prim).GetSdfResolutionAttr().Get() == cfg.sdf_resolution
            meshes = [p for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
            assert meshes and all(len(UsdGeom.Mesh(p).GetPointsAttr().Get()) > 0 for p in meshes)
            count = 1
        return count + sum(configure_meshes(child) for child in prim.GetChildren())

    for name, body in (('socket', socket), ('plug', plug)):
        count = configure_meshes(stage.GetPrimAtPath(body.cfg.prim_path))
        if count == 0:
            raise RuntimeError(f'{name}: no real collision mesh loaded')
        print(f'ASSET_OK {name}: {body.cfg.spawn.usd_path}; SDF={cfg.sdf_resolution}; meshes={count}', flush=True)

    # This is a check of our new initial placement, not a repeat CAD fit audit.
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
    plug_box = bounds.ComputeWorldBound(stage.GetPrimAtPath(plug.cfg.prim_path)).ComputeAlignedRange()
    socket_box = bounds.ComputeWorldBound(stage.GetPrimAtPath(socket.cfg.prim_path)).ComputeAlignedRange()
    separated = any(plug_box.GetMin()[i] > socket_box.GetMax()[i] + 2 * cfg.contact_offset
                    or socket_box.GetMin()[i] > plug_box.GetMax()[i] + 2 * cfg.contact_offset for i in range(3))
    if not separated:
        raise RuntimeError('Initial bounds overlap or lack contact-offset clearance')
    print(f'INITIAL_CLEARANCE_OK plug={plug_box}, socket={socket_box}', flush=True)
    light = sim_utils.DomeLightCfg(intensity=2000.0)
    light.func('/World/Light', light)
    sim.set_camera_view(eye=(0.25, 0.25, 0.25), target=cfg.socket_pos)
    return socket, plug


def reset_plug(plug):
    state = plug.data.default_root_state.clone()
    plug.write_root_pose_to_sim(state[:, :7])
    plug.write_root_velocity_to_sim(state[:, 7:])
    plug.reset()


def run_scene(app, steps, device):
    cfg = SceneConfig()
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=cfg.dt, device=device))
    socket, plug = create_scene(sim, cfg)
    sim.reset()
    reset_plug(plug)
    initial = plug.data.default_root_state.clone()
    socket_initial = socket.data.root_state_w.clone()
    velocity = torch.zeros((1, 6), device=sim.device)
    velocity[:, :3] = torch.tensor(cfg.probe_velocity_world, device=sim.device)
    plug.write_root_velocity_to_sim(velocity)
    print(f'TARGET_WORLD pos,quat={plug_world_pose(cfg, target=True)}; insertion_direction_socket={cfg.insertion_direction_socket}', flush=True)
    for step in range(steps):
        if not app.is_running():
            raise RuntimeError(f'Application stopped early at step {step}')
        if step == steps // 2:
            if torch.linalg.vector_norm(plug.data.root_pos_w - initial[:, :3]).item() < 1e-6:
                raise RuntimeError('Dynamic plug did not move under the probe velocity')
            print(f'MOTION_OK position={plug.data.root_pos_w.tolist()}', flush=True)
            reset_plug(plug)
        sim.step()
        socket.update(cfg.dt)
        plug.update(cfg.dt)
        if not torch.isfinite(plug.data.root_state_w).all() or not torch.isfinite(socket.data.root_state_w).all():
            raise RuntimeError(f'Non-finite rigid-body state at step {step}')
        torch.testing.assert_close(socket.data.root_state_w, socket_initial, rtol=0, atol=1e-5)
        if step >= steps // 2:
            torch.testing.assert_close(plug.data.root_state_w, initial, rtol=0, atol=1e-5)
    print(f'SCENE_OK steps={steps}; states_finite=True; socket_fixed=True; reset_pose_and_velocity=True', flush=True)
    # Sim initialization can retain this frame; release assets before unloading PhysX.
    del socket, plug
