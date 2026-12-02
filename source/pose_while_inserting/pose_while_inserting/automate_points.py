"""Deterministic offline surface sampling in the original metric plug CAD frame."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import warp as wp

POINT_DIR = Path(__file__).with_name('data') / 'automate'
COUNT = 64


@dataclass(frozen=True)
class Sampling:
    seed: int = 1729
    surface_count: int = 8192
    edge_count: int = 2048
    crease_deg: float = 30.
    near_fraction: float = 0.03   # fraction of smaller transverse CAD width
    near_limits_m: tuple = (0.00015, 0.001)
    flat_fraction: float = 1e-5   # relative to plug bounding-box diagonal
    retry_factors: tuple = (1, 4, 16)
    bins: int = 4


@wp.kernel
def _distances(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), solid: int, out: wp.array(dtype=float)):
    i = wp.tid()
    p = pts[i]
    q = wp.mesh_query_point_sign_winding_number(mesh, p, 1e10, 2.0, 0.5)
    d = float(1e10)
    if q.result:
        d = wp.length(wp.mesh_eval_position(mesh, q.face, q.u, q.v) - p)
        if solid == 1:
            d = q.sign * d
    out[i] = d


def _mesh(pair):
    v, f = pair
    # Weld coincident CAD positions for edge adjacency without moving vertices.
    v, index = np.unique(np.asarray(v, dtype=np.float64), axis=0, return_inverse=True)
    m = trimesh.Trimesh(v, index[np.asarray(f)].reshape(-1, 3), process=False)
    if not np.isfinite(v).all() or not m.area > 0:
        raise ValueError('Empty or nonfinite CAD surface')
    return m


def _candidates(m, cfg, density):
    rng = np.random.default_rng(cfg.seed)
    def weighted(weights, n):
        cdf = np.cumsum(weights)
        return np.searchsorted(cdf, (np.arange(n)+rng.random(n))*cdf[-1]/n, side='right')

    face = weighted(m.area_faces, cfg.surface_count*density)
    tri = m.triangles[face]
    s = np.sqrt(rng.random(len(face)))[:, None]
    t = rng.random(len(face))[:, None]
    pts = (1-s)*tri[:,0] + s*((1-t)*tri[:,1] + t*tri[:,2])
    edges = m.face_adjacency_edges[m.face_adjacency_angles >= np.deg2rad(cfg.crease_deg)]
    edge_ids, occurrences = np.unique(m.edges_unique_inverse, return_counts=True)
    edges = np.concatenate((edges, m.edges_unique[edge_ids[occurrences != 2]]))
    if len(edges):
        lines = m.vertices[edges]
        length = np.linalg.norm(lines[:,1]-lines[:,0], axis=1)
        if length.sum() > 0:
            chosen = lines[weighted(length, cfg.edge_count*density)]
            pts = np.vstack((pts, chosen[:,0] + rng.random((len(chosen),1))*(chosen[:,1]-chosen[:,0])))
    feature = np.arange(len(pts)) >= len(face)
    pts, idx = np.unique(pts.astype(np.float32), axis=0, return_index=True)
    return pts, feature[idx]


def _probes(goal, axis, u, v, approach, lateral, tilt):
    for withdrawn in (0., 0.5, 1.):
        t = goal[:3,3] - withdrawn*approach*axis
        yield goal[:3,:3], t
        for direction in (u, -u, v, -v):
            rotated = Rotation.from_rotvec(np.deg2rad(tilt)*np.cross(axis, direction)).as_matrix() @ goal[:3,:3]
            yield goal[:3,:3], t + lateral*direction
            yield rotated, t
            yield rotated, t + lateral*direction


def _select(pts, features, close, axial, width, cfg):
    span = np.ptp(axial)
    bins = (np.zeros(len(pts), int) if span <= cfg.flat_fraction*width else
            np.minimum(cfg.bins-1, ((axial-axial.min())*cfg.bins/span).astype(int)))
    subsets = [np.flatnonzero(bins == b) for b in range(cfg.bins)]
    sizes = np.array([len(ids) for ids in subsets])
    quotas = np.minimum(COUNT//cfg.bins, sizes)
    while quotas.sum() < COUNT:
        # Give each spare slot to the least-filled nonexhausted bin, tie by bin ID.
        available = np.flatnonzero(quotas < sizes)
        quotas[available[np.argmin(quotas[available])]] += 1

    ordered = []
    for ids, quota in zip(subsets, quotas):
        if not quota:
            continue
        p = pts[ids].astype(float)
        nearest = np.full(len(ids), np.inf)
        chosen = []
        def take(k):
            chosen.append(k)
            np.minimum(nearest, np.sum((p-p[k])**2, axis=1), out=nearest)
            nearest[chosen] = -np.inf

        take(np.argmin(close[ids]))  # closest sampled fixture boundary
        edges = np.flatnonzero(features[ids] & np.isfinite(nearest))
        if len(edges) and len(chosen) < quota:
            take(edges[np.argmax(nearest[edges])])
        if len(chosen) < quota and np.ptp(axial[ids]) > 0:
            # Include the leading extremity of this band (including thin shoulders).
            lead = np.argmin(axial[ids])
            if lead not in chosen:
                take(lead)
        while len(chosen) < quota:
            take(np.argmax(nearest))  # Euclidean FPS across all islands in this band
        selected = ids[chosen]
        x,y,z = pts[selected].T
        ordered.extend(selected[np.lexsort((z,y,x,axial[selected]))])
    return pts[ordered], bins[ordered].astype(np.uint8)


def sample_plug_points(plug, fixture, T_F_P_goal, insertion_F, approach_m, lateral_m,
                       tilt_deg, *, config=Sampling(), device='cuda:0'):
    """Return query_points_P (64,3) metres and axial bin IDs, from leading to trailing."""
    goal = np.asarray(T_F_P_goal, dtype=float)
    axis = np.asarray(insertion_F, dtype=float)
    ranges = np.asarray([approach_m,lateral_m,tilt_deg])
    if (goal.shape != (4,4) or not np.isfinite(goal).all() or not np.allclose(goal[3],[0,0,0,1])
            or not np.allclose(goal[:3,:3].T@goal[:3,:3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(goal[:3,:3]),1) or axis.shape != (3,)
            or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0
            or not np.isfinite(ranges).all() or np.any(ranges < 0)):
        raise ValueError('Expected rigid goal, nonzero Fixture insertion axis and finite nonnegative ranges')
    axis = axis/np.linalg.norm(axis)
    u = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    plug, fixture = _mesh(plug), _mesh(fixture)
    transverse = np.column_stack((u,v))
    width = np.ptp(plug.vertices @ goal[:3,:3].T @ transverse, axis=0).min()
    near = np.clip(config.near_fraction*width, *config.near_limits_m)
    solid = fixture.is_watertight and fixture.is_winding_consistent
    faces = fixture.faces[:, ::-1] if solid and fixture.volume < 0 else fixture.faces
    mesh = wp.Mesh(points=wp.array(fixture.vertices, dtype=wp.vec3, device=device),
                   indices=wp.array(faces.flatten(), dtype=wp.int32, device=device), support_winding_number=True)
    poses = list(_probes(goal, axis, u, v, *ranges))
    for density in config.retry_factors:
        pts, features = _candidates(plug, config, density)
        closest = np.full(len(pts), np.inf)
        relevant = np.zeros(len(pts), bool)
        for r,t in poses:
            coords = wp.array(pts @ r.T + t, dtype=wp.vec3, device=device)
            dist = wp.empty(len(pts), dtype=float, device=device)
            wp.launch(_distances,len(pts),[mesh.id,coords,int(solid),dist],device=device)
            d = dist.numpy()
            relevant |= d <= near
            np.minimum(closest, abs(d), out=closest)
        if relevant.sum() >= COUNT:
            axial = pts[relevant] @ (-goal[:3,:3].T @ axis)
            return _select(pts[relevant], features[relevant], closest[relevant], axial,
                           np.linalg.norm(plug.extents), config)
    raise ValueError(f'Only {relevant.sum()} distinct compatible points at maximum candidate density')
