"""Frozen readout vs bounded coordinate search on archived paired tactile RGB."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from bridge_exploration import write
from decoder_matched_two_pass import inputs, load_rows
from decoder_signed_response import DEVICE, ROOT, SOURCE, shifted
from decoder_supervised import context
from decoder_x_zero_origin import OUT as RIDGE
from pose_stage_diagnostic import errors, perturb
from rgb_cad_retrieval import FrameScore
from signed_grasp_model import load_frame

OUT = ROOT / "pose-refinement-routes-v1"
METHODS = ("hold", "spatial_x", "photo_x", "photo_6d")
# Translation in mm and rotation in degrees, about the CAD origin in TCP axes.
LEVELS = [(0.416 / 2**k, 0.64 / 2**k) for k in range(6)]


class Routes:
    def __init__(self, scorer, rgb, dec, weights):
        self.s = scorer
        self.rgb = rgb.astype(np.int16)
        self.domain = scorer.valid & scorer.available[:, None, None]
        self.mask = scorer.extract(rgb) & scorer.valid
        self.dec, self.weights = dec, weights
        self.cost = lru_cache(maxsize=8192)(self._cost)

    def rgb_at(self, pose):
        args = (pose, self.s.joints, self.s.ref, self.s.valid)
        if self.s.renderer.render_contact(*args)["candidate_valid"]:
            return self.s.renderer.render(*args)["rgb"]
        return None

    def _cost(self, key):
        rendered = self.rgb_at(np.asarray(key))
        if rendered is None:
            return np.inf
        return float(np.abs(rendered.astype(np.int16) - self.rgb)[self.domain].mean())

    def update(self, start, mode):
        p = start.astype(float).copy()
        if not np.isfinite(self.cost(tuple(p))) or mode == "hold":
            return p
        if mode == "spatial_x":
            candidate = self.s.extract(self.rgb_at(p)) & self.s.valid
            lights = torch.as_tensor(
                np.stack([candidate, self.mask]), device=DEVICE, dtype=torch.float32
            )
            base = lights[:1].expand_as(lights)
            comparison = torch.stack((lights, base, lights - base), dim=2)
            a, b = (
                self.dec.image.cnn(comparison.flatten(0, 1))
                .reshape(2, -1)
                .cpu()
                .double()
                .numpy()
            )
            return shifted(p, float((b - a) @ self.weights) / 1000)
        axes = range(1 if mode == "photo_x" else 6)
        for mm, deg in LEVELS:
            for axis in axes:
                inc = np.eye(6)[axis] * (mm if axis < 3 else deg)
                # Keep the current pose on ties. Both neighbours use the same pre-update pose.
                neighbors = (
                    p,
                    perturb(p, -inc[:3], -inc[3:]),
                    perturb(p, inc[:3], inc[3:]),
                )
                p = min(neighbors, key=lambda q: self.cost(tuple(q)))
        return p


def measure(routes, start, mode, gt, tcp, points):
    from frozen_pose_source import rot

    p = routes.update(start, mode)
    cost = routes.cost(tuple(p))
    ok = np.isfinite(cost)
    er = errors(p, gt, tcp)
    add = np.linalg.norm(
        rot(p).apply(points) - rot(gt).apply(points) + 1000 * (p[:3] - gt[:3]), axis=1
    ).mean()
    return p, dict(
        mode=mode,
        legal=int(ok),
        photo_DN=cost,
        update_x_um=1e6 * (p[0] - start[0]),
        remaining_x_um=1e6 * (p[0] - gt[0]),
        mm=er["mm"],
        deg=er["deg"],
        add_mm=add,
        xy_mm=np.hypot(er["fixture_x"], er["fixture_y"]),
        z_mm=abs(er["fixture_z"]),
        strict=int(ok and er["within"]),
    )


@torch.inference_mode()
def run():
    c, _, dec, r, ext, bg, library = context(DEVICE)
    dec.eval().requires_grad_(False)
    with np.load(RIDGE / "ridge.npz") as f:
        assert f["intercept"] == 0 and f["um_per_unit"] == c.s_p * 1e6
        weights = f["coef"] * float(f["um_per_unit"]) / float(f["rms"])
    with np.load(ROOT / "grasp-prior-hybrid-ablation-v1/cad_points.npz") as f:
        points = f["xyz_mm"]
    baseline = load_rows("candidates.csv")
    OUT.mkdir(exist_ok=False)
    local, ends, wins, signed = [], [], [], []
    for split, ep, d in inputs(ext, bg):
        s = FrameScore(r, ext, bg, d)
        routes = Routes(s, s.rgb, dec, weights)
        gt, tcp = d["label_pose"][0].astype(float), d["tcp_in_fixture"][0]
        ids = [
            int(v["candidate"])
            for v in baseline
            if v["model"] == "B"
            and v["dataset"] == split
            and int(v["episode"]) == ep
            and v["kind"] == "coarse"
            and v["turn"] == "0"
        ]
        assert len(set(ids)) == 8
        if "initial_ids" in d:
            np.testing.assert_array_equal(ids, d["initial_ids"])
        for mode in METHODS:
            key = dict(dataset=split, episode=ep)
            for um in (-150, 0, 150):
                _, row = measure(routes, shifted(gt, um / 1000), mode, gt, tcp, points)
                local.append(dict(**key, offset_um=um, **row))
            batch = []
            for idx in ids:
                p, row = measure(routes, library[idx], mode, gt, tcp, points)
                cost = s.score(p)["mask_cost"] if row["legal"] else np.inf
                batch.append(dict(**key, candidate=idx, mask_cost=cost, **row))
            ends.extend(batch)
            valid = [v for v in batch if v["legal"]]
            for rank in ("mask_cost", "photo_DN"):
                winner = (
                    min(valid, key=lambda v: v[rank])
                    if valid
                    else dict(**key, mode=mode, candidate=-1, legal=0, strict=0)
                )
                wins.append(
                    dict(
                        rank=rank,
                        any_strict=int(any(v["strict"] for v in valid)),
                        **winner,
                    )
                )
        routes.cost.cache_clear()
        print(split, ep, flush=True)
    for name, rows in (("local", local), ("candidates", ends), ("selection", wins)):
        write(OUT / f"{name}.csv", rows)
    # Same pose, jaws, reference and validity for the + and - real images.
    frames = {}
    for path in sorted(SOURCE.glob("grasp_??.npz")):
        with np.load(path) as f:
            frames[
                int(f["group"]), str(f["axis"]).lower(), round(float(f["cmd"]), 4)
            ] = path
    for group in sorted({k[0] for k in frames}):
        center, background = load_frame(frames[group, "center", 0], DEVICE)
        cs = FrameScore(r, ext, background, center)
        start = center["label_pose"][0].astype(float)
        for cmd in (-0.15, 0.15):
            d, background = load_frame(frames[group, "x", cmd], DEVICE)
            src = FrameScore(r, ext, background, d)
            np.testing.assert_array_equal(cs.valid, src.valid)
            np.testing.assert_array_equal(cs.available, src.available)
            gt, tcp = d["label_pose"][0].astype(float), d["tcp_in_fixture"][0]
            for condition, rgb in (
                ("native_rgb", src.rgb),
                ("shift_half_pixel", src.shift_rgb),
            ):
                routes = Routes(cs, rgb, dec, weights)
                for mode in METHODS:
                    p, row = measure(routes, start, mode, gt, tcp, points)
                    signed.append(
                        dict(
                            group=group,
                            cmd_mm=cmd,
                            condition=condition,
                            target_x_um=(gt[0] - start[0]) * 1e6,
                            **row,
                        )
                    )
                routes.cost.cache_clear()
    assert len(signed) == 48 and len(local) == 180 and len(ends) == 480
    write(OUT / "observation_pairs.csv", signed)


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        device=DEVICE,
        kit_args="--/persistent/isaac/asset_root/cloud="
        + str(Path.home() / ".cache/pose_while_inserting/official"),
    ).app
    run()
    app.close()
