"""Paper-based UniTac2Pose energy model for the paired 00015 first-frame benchmark."""

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from bridge_exploration import write
from decoder_signed_response import ROOT
from decoder_supervised import context, raw_pool
from decoder_matched_two_pass import inputs
from pose_stage_diagnostic import errors, perturb
from rgb_cad_retrieval import FrameScore

OUT = ROOT / "unitac2pose-local-v1"
SEED = 1483
SCALE_P, SCALE_R = 0.001, np.deg2rad(1.0)
ORIGIN = (0.0, 0.0, 0.05)
ROT_ORIGIN = (1.0, 0.0, 0.0, 0.0, -1.0, 0.0)
SIGMAS = np.geomspace(1.0, 0.05, 7)


def pack(pose):
    from scipy.spatial.transform import Rotation

    q = np.asarray(pose, dtype=float)
    rot = (
        Rotation.from_quat(q[:, [4, 5, 6, 3]])
        .as_matrix()[:, :, :2]
        .transpose(0, 2, 1)
        .reshape(-1, 6)
    )
    return torch.from_numpy(
        np.column_stack(((q[:, :3] - ORIGIN) / SCALE_P, (rot - ROT_ORIGIN) / SCALE_R))
    ).float()


def matrices(x):
    p = x[:, :3] * SCALE_P + x.new_tensor(ORIGIN)
    a, b = (x[:, 3:] * SCALE_R + x.new_tensor(ROT_ORIGIN)).chunk(2, dim=-1)
    a = F.normalize(a, dim=-1)
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1)
    return p, torch.stack([a, b, torch.cross(a, b, dim=-1)], dim=-1)


def unpack(x):
    from scipy.spatial.transform import Rotation

    p, r = matrices(x.detach())
    q = Rotation.from_matrix(r.numpy().astype(float)).as_quat()[:, [3, 0, 1, 2]]
    return np.column_stack((p.numpy(), q))


def horizontal(x):
    return torch.cat((x[:, 0], x[:, 1]), dim=-1)


class CADView:
    """Render calibrated depth/normal RGB. Differentiate intersections on the selected CAD faces."""

    def __init__(self, renderer, data, i):
        from pose_while_inserting.ws_observation import STANDOFF, WIDTH, HEIGHT

        sensor = renderer.zero.copy()
        sensor[:, :3, 3] += renderer.axes * data["joint_position_m"][i, :, None]
        mount = torch.tensor(sensor[:, :3, :3], dtype=torch.float32)
        pin = sensor[:, :3, 3] - STANDOFF * sensor[:, :3, 2]
        self.origin = torch.tensor(pin, dtype=torch.float32)
        # Pixel centres on the calibrated camera, sampled at stride four.
        local = torch.from_numpy(
            renderer.dirs.reshape(HEIGHT, WIDTH, 3)[2::4, 2::4].copy()
        ).float()
        self.shape = local.shape[:2]
        self.dirs = torch.einsum("hwj,sij->shwi", local, mount).reshape(2, -1, 3)
        self.cos_z = local[:, :, 2].flatten()
        self.mount = mount
        self.mesh = renderer.mesh
        self.valid = torch.from_numpy(data["valid"][i, :, 2::4, 2::4].copy()).flatten(1)
        self.ref = torch.tensor(
            np.nan_to_num(data["reference_m"][i, :, 2::4, 2::4], nan=STANDOFF),
            dtype=torch.float32,
        ).flatten(1)
        self.tactile = horizontal(
            torch.from_numpy(data["rgb"][i, :, 2::4, 2::4].copy())
            .permute(0, 3, 1, 2)[None]
            .float()
            / 255.0
        )

    def image(self, x):
        from isaaclab.utils.warp import raycast_mesh

        p, rot = matrices(x)
        origin = torch.einsum("bsi,bij->bsj", self.origin[None] - p[:, None], rot)
        ray = torch.einsum("sni,bij->bsnj", self.dirs, rot)
        start = origin[:, :, None, :].expand_as(ray)
        if getattr(self, "fixed_facets", None) is not None:
            hit, normal, good = self.fixed_facets
        else:
            with torch.no_grad():
                hit, _, normal, _ = raycast_mesh(
                    start.contiguous().flatten(0, 1),
                    ray.detach().contiguous().flatten(0, 1),
                    self.mesh,
                    max_dist=0.05,
                    return_normal=True,
                )
                hit = hit.reshape_as(ray)
                normal = normal.reshape_as(ray)
                good = hit.isfinite().all(-1) & self.valid[None]
                hit = torch.where(good[..., None], hit, 0.0)
                normal = torch.where(good[..., None], normal, 0.0)
            if getattr(self, "capture_facets", False):
                self.saved_facets = (hit, normal, good)
        denom = (ray * normal).sum(-1)
        good = good & (denom.detach().abs() > 1e-5)
        distance = ((hit - start) * normal).sum(-1) / torch.where(good, denom, 1.0)
        depth = distance * self.cos_z
        # Calibrated depth contrast plus two camera-frame normal channels. Visibility is piecewise constant.
        camera_normal = torch.einsum("bsnj,bij,sik->bsnk", normal, rot, self.mount)
        shade = torch.stack(
            (
                (self.ref - depth).mul(500).clamp(-1, 1),
                camera_normal[..., 0],
                camera_normal[..., 1],
            ),
            dim=2,
        )
        shade = torch.where(good[:, :, None, :], 0.5 + 0.5 * shade, 0.0)
        return horizontal(shade.reshape(len(x), 2, 3, *self.shape))


class Block(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(n, n, 3, padding=1),
            nn.GroupNorm(4, n),
            nn.SiLU(),
            nn.Conv2d(n, n, 3, padding=1),
            nn.GroupNorm(4, n),
        )

    def forward(self, x):
        return F.silu(self.layers(x) + x)


def stem():
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, stride=2, padding=1),
        nn.GroupNorm(4, 16),
        nn.SiLU(),
        Block(16),
    )


class Energy(nn.Module):
    def __init__(self):
        super().__init__()
        self.observed, self.rendered = stem(), stem()
        self.fusion = nn.Sequential(
            Block(32), nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.SiLU(), Block(48)
        )
        self.cond = nn.Sequential(nn.Linear(10, 48), nn.SiLU(), nn.Linear(48, 48))
        self.pos = nn.Parameter(torch.randn(1, 109, 48) * 0.01)
        self.blocks = nn.Sequential(
            *(
                nn.TransformerEncoderLayer(
                    48,
                    4,
                    96,
                    dropout=0.0,
                    activation=F.gelu,
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(2)
            )
        )
        self.head = nn.Sequential(
            nn.LayerNorm(48), nn.Linear(48, 64), nn.SiLU(), nn.Linear(64, 9)
        )

    def forward(self, x, sigma, view, obs):
        image = view.image(x)
        obs_feat = self.observed(obs).expand(len(x), -1, -1, -1)
        tokens = (
            self.fusion(torch.cat((obs_feat, self.rendered(image)), dim=1))
            .flatten(2)
            .transpose(1, 2)
        )
        token = self.cond(torch.cat((x, sigma.log()[:, None]), dim=-1))
        seq = torch.cat((token[:, None], tokens), dim=1)
        phi = self.head(self.blocks(seq + self.pos[:, : seq.shape[1]])[:, 0])
        return (phi * x).sum(-1)


def score(net, x, sigma, view, obs, training=False):
    x = x.detach().requires_grad_(True)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        energy = net(x, sigma, view, obs)
        return torch.autograd.grad(energy.sum(), x, create_graph=training)[0]


def refine(net, view, starts, obs=None):
    x = pack(starts)
    obs = view.tactile if obs is None else obs
    path = [np.array(starts)]
    for a, b in zip(SIGMAS, SIGMAS[1:]):
        # Euler in variance coordinates of the VE probability-flow ODE.
        g = score(net, x, x.new_full((len(x),), a), view, obs)
        x = (x + 0.5 * (a * a - b * b) * g).detach()
        path.append(unpack(x))
    with torch.no_grad():
        logp = net(x, x.new_full((len(x),), SIGMAS[-1]), view, obs).numpy()
    assert np.isfinite(path).all() and np.isfinite(logp).all()
    return np.stack(path), logp


def validation_x(net, views, data, indices, renderer, step):
    """Frozen probes on the same eight validation grasps; no model selection on these metrics."""
    rows = []
    for n, i in enumerate(indices):
        gt = data["label_pose"][i].astype(float)
        donor = indices[(n + 1) % len(indices)]
        starts = np.stack(
            [
                perturb(gt, [-0.15, 0, 0], [0, 0, 0]),
                gt,
                perturb(gt, [0.15, 0, 0], [0, 0, 0]),
            ]
        )
        ps = data["initial_pose"][i, data["library_index"][i] >= 0]
        path, _ = refine(net, views[i], np.concatenate((starts, ps)))
        swapped, _ = refine(net, views[i], ps, views[donor].tactile)
        legal = np.ones(3, bool)
        for stage in path:
            for j in np.flatnonzero(legal):
                legal[j] = renderer.render_contact(
                    stage[j],
                    data["joint_position_m"][i],
                    data["reference_m"][i],
                    data["valid"][i],
                )["candidate_valid"]
        left, exact, right = (path[-1, :3, 0] - starts[:, 0]) * 1e6
        rows.append(
            dict(
                step=step,
                episode=int(data["episode"][i]),
                left_um=left,
                right_um=right,
                exact_um=exact,
                left_ok=int(legal[0]),
                right_ok=int(legal[2]),
                exact_ok=int(legal[1]),
                both=int(legal[0] and legal[2] and left > 1 and right < -1),
                both_shrink=int(
                    legal[0]
                    and legal[2]
                    and abs(left - 150) < 150
                    and abs(right + 150) < 150
                ),
                gain=(left - right) / 300,
                bias_um=(left + right) / 2,
                donor=int(data["episode"][donor]),
                rgb_change_um=1e6
                * np.linalg.norm(path[-1, 3:, :3] - swapped[-1, :, :3], axis=1).mean(),
            )
        )
    return rows


def train(net, data, renderer, out=OUT, repeats=1):
    from pose_while_inserting.inhand_library import pose_errors
    from pose_while_inserting.grasp_00015 import GRIP_Z

    views = [CADView(renderer, data, i) for i in range(len(data["episode"]))]
    tr, va = (np.flatnonzero(data["split"] == name) for name in ("train", "validation"))
    assert (len(tr), len(va)) == (48, 8)
    schedule = list(
        csv.DictReader(
            (ROOT / "decoder-matched-supervision-v1/rgb_matched_train.csv").open()
        )
    )
    lookup = {int(data["episode"][i]): i for i in tr}
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4)
    rng = torch.Generator().manual_seed(SEED)
    best = float("inf")
    log = []
    probes = []
    assert len(schedule) == 480 and repeats in (1, 4)
    for step, row in enumerate(schedule * repeats, 1):
        i = lookup[int(row["episode"])]
        n = int(row["used"])
        gt = pack(data["label_pose"][i : i + 1])
        sigma = (np.log(0.05) * torch.rand(n, generator=rng)).exp()
        eps = torch.randn(n, 9, generator=rng)
        x = gt + sigma[:, None] * eps
        g = score(net, x, sigma, views[i], views[i].tactile, training=True)
        loss = ((sigma[:, None] * g + eps) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        metric = np.nan
        if step % 48 == 0:
            net.eval()
            scores = []
            for j in va:
                ps = data["initial_pose"][j, data["library_index"][j] >= 0]
                path, _ = refine(net, views[j], ps)
                dt, dr = pose_errors(path[-1], data["label_pose"][j].astype(float))
                scores.append(1000 * np.hypot(dt, GRIP_Z * dr).mean())
            metric = float(np.mean(scores))
            print("validation", step, metric, flush=True)
            if metric < best:
                best = metric
                torch.save(
                    dict(model=net.state_dict(), step=step, D_mm=best, seed=SEED),
                    out / "best.pt",
                )
            if repeats == 4 and step in (480, 960, 1920):
                if step == 480:
                    old = torch.load(
                        OUT / "best.pt", weights_only=True, map_location="cpu"
                    )
                    assert old["step"] == step
                    diffs = [
                        float((v - old["model"][k]).abs().max())
                        for k, v in net.state_dict().items()
                    ]
                    with (OUT / "training.csv").open() as f:
                        historical = list(csv.DictReader(f))
                    losses = [r["loss"] for r in log] + [loss.item()]
                    loss_delta = np.max(
                        np.abs(
                            np.array(losses) - [float(r["loss"]) for r in historical]
                        )
                    )
                    write(
                        out / "replay.csv",
                        [
                            dict(
                                max_parameter_delta=max(diffs),
                                max_loss_delta=loss_delta,
                                validation_delta=metric - old["D_mm"],
                            )
                        ],
                    )
                    np.testing.assert_allclose(
                        [max(diffs), loss_delta, metric - old["D_mm"]], 0, atol=1e-6
                    )
                torch.save(
                    dict(
                        model=net.state_dict(),
                        optimizer=opt.state_dict(),
                        noise_rng=rng.get_state(),
                        torch_rng=torch.get_rng_state(),
                        seed=SEED,
                        step=step,
                        D_mm=metric,
                    ),
                    out / f"step_{step:04d}.pt",
                )
                probes.extend(validation_x(net, views, data, va, renderer, step))
                write(out / "validation_x.csv", probes)
            net.train()
        log.append(
            dict(
                step=step,
                episode=row["episode"],
                n=n,
                loss=loss.item(),
                gradient_norm=grad.item(),
                validation_D_mm=metric,
            )
        )
    assert len(log) == repeats * 480 and sum(r["n"] for r in log) == repeats * 1870
    write(out / "training.csv", log)


def evaluate(net, renderer, extractor, bg, library, out=OUT):
    results, pairs = [], []
    from decoder_matched_two_pass import load_rows

    baseline = load_rows("candidates.csv")
    for split, ep, d in inputs(extractor, bg):
        scorer = FrameScore(renderer, extractor, bg, d)
        gt = d["label_pose"][0].astype(float)
        tcp = d["tcp_in_fixture"][0].astype(float)
        view = CADView(renderer, dict(**d, rgb=d["images"].numpy()), 0)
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
        starts = np.stack(
            [
                *library[ids],
                perturb(gt, [-0.15, 0, 0], [0, 0, 0]),
                gt,
                perturb(gt, [0.15, 0, 0], [0, 0, 0]),
            ]
        )
        path, logp = refine(net, view, starts)
        legal = np.ones(len(starts), bool)
        for stage in path:
            for j in np.flatnonzero(legal):
                legal[j] = renderer.render_contact(
                    stage[j], scorer.joints, scorer.ref, scorer.valid
                )["candidate_valid"]
        ok = np.flatnonzero(legal[:8])
        costs = np.full(8, np.inf)
        for j in ok:
            costs[j] = scorer.score(path[-1, j])["mask_cost"]
        for ranking, winner in (
            ("energy", int(ok[np.argmax(logp[ok])]) if len(ok) else -1),
            ("rgb", int(np.argmin(costs)) if len(ok) else -1),
        ):
            err = (
                errors(path[-1, winner], gt, tcp)
                if winner >= 0
                else {k: np.nan for k in errors(gt, gt, tcp)}
            )
            results.append(
                dict(
                    dataset=split,
                    episode=ep,
                    ranking=ranking,
                    winner=ids[winner] if winner >= 0 else -1,
                    valid=len(ok),
                    any_strict=int(
                        any(errors(path[-1, j], gt, tcp)["within"] for j in ok)
                    ),
                    **{**err, "within": int(winner >= 0 and err["within"])},
                )
            )
        a, z, b = (path[-1, 8:, 0] - starts[8:, 0]) * 1e6
        pairs.append(
            dict(
                dataset=split,
                episode=ep,
                left_um=a,
                exact_um=z,
                right_um=b,
                left_ok=int(legal[8]),
                exact_ok=int(legal[9]),
                right_ok=int(legal[10]),
                both=int(legal[8] and legal[10] and a > 1 and b < -1),
                both_shrink=int(
                    legal[8] and legal[10] and abs(a - 150) < 150 and abs(b + 150) < 150
                ),
                gain=(a - b) / 300,
                bias=(a + b) / 2,
            )
        )
        np.savez_compressed(
            out / f"{split}_{ep}.npz",
            ids=ids,
            path=path,
            logp=logp,
            legal=legal,
            rgb_cost=costs,
        )
    write(out / "ranking.csv", results)
    write(out / "x_pairs.csv", pairs)


def diagnostics(net, renderer, ext, bg, lib, data):
    # Evaluate these frozen checks separately from validation and shared-Top-8 selection.
    retrieval, observation = [], []
    frames = list(inputs(ext, bg))
    for split, ep, d in frames:
        subset = [entry for entry in frames if entry[0] == split]
        other = subset[
            (next(i for i, e in enumerate(subset) if e[1] == ep) + 1) % len(subset)
        ]
        view = CADView(renderer, dict(**d, rgb=d["images"].numpy()), 0)
        swapped = CADView(
            renderer, dict(**other[2], rgb=other[2]["images"].numpy()), 0
        ).tactile
        xlib = pack(lib)
        with torch.no_grad():
            scores = torch.cat(
                [
                    net(x, x.new_full((len(x),), SIGMAS[-1]), view, view.tactile)
                    for x in xlib.split(32)
                ]
            ).numpy()
        scorer = FrameScore(renderer, ext, bg, d)

        def valid(p):
            return renderer.render_contact(p, scorer.joints, scorer.ref, scorer.valid)[
                "candidate_valid"
            ]

        top = []
        for j in np.argsort(-scores, kind="stable"):
            if valid(lib[j]):
                top.append(j)
                if len(top) == 16:
                    break
        assert len(top) == 16
        path, energy = refine(net, view, lib[top])
        keep = np.array([all(valid(p) for p in seq) for seq in path.transpose(1, 0, 2)])
        gt, tcp = d["label_pose"][0].astype(float), d["tcp_in_fixture"][0].astype(float)
        ok = np.flatnonzero(keep)
        winner = int(ok[np.argmax(energy[ok])]) if len(ok) else -1
        error = (
            errors(path[-1, winner], gt, tcp)
            if winner >= 0
            else {k: np.nan for k in errors(gt, gt, tcp)}
        )
        retrieval.append(
            dict(
                dataset=split,
                episode=ep,
                valid=len(ok),
                winner=top[winner] if winner >= 0 else -1,
                any_strict=int(any(errors(path[-1, j], gt, tcp)["within"] for j in ok)),
                **{**error, "within": int(winner >= 0 and error["within"])},
            )
        )
        with np.load(OUT / f"{split}_{ep}.npz") as f:
            starts = f["path"][0]
            native = f["path"][-1]
        # Permuting real RGB preserves the original candidate poses, jaw state and CAD view.
        swap_path, _ = refine(net, view, starts, swapped)
        l, z, r = (swap_path[-1, 8:, 0] - starts[8:, 0]) * 1e6
        observation.append(
            dict(
                dataset=split,
                episode=ep,
                donor=other[1],
                median_library_x_change_um=np.median(
                    abs(native[:8, 0] - swap_path[-1, :8, 0])
                )
                * 1e6,
                mean_library_translation_change_um=np.linalg.norm(
                    native[:8, :3] - swap_path[-1, :8, :3], axis=1
                ).mean()
                * 1e6,
                swapped_left_um=l,
                swapped_exact_um=z,
                swapped_right_um=r,
            )
        )
        np.savez_compressed(
            OUT / f"full_{split}_{ep}.npz",
            library_scores=scores,
            top=top,
            path=path,
            post_energy=energy,
            legal=keep,
        )
    write(OUT / "full_library.csv", retrieval)
    write(OUT / "swapped_rgb.csv", observation)
    view = CADView(renderer, data, 0)
    x = pack(data["label_pose"][:1])
    sigma = x.new_ones(1)
    deriv = score(net, x, sigma, view, view.tactile)[0, 0].item()
    # Retain the active triangle for each ray to check the differentiable branch alone.
    view.capture_facets = True
    view.image(x)
    for_fixed = view.saved_facets
    checks = []
    for fixed in (False, True):
        view.capture_facets = False
        view.fixed_facets = for_fixed if fixed else None
        for um in (0.2, 1.0, 5.0):
            dx = torch.zeros_like(x)
            dx[0, 0] = um * 1e-6 / SCALE_P
            with torch.no_grad():
                dfdx = (
                    (
                        net(x + dx, sigma, view, view.tactile)
                        - net(x - dx, sigma, view, view.tactile)
                    )
                    / (2 * dx[0, 0])
                ).item()
            checks.append(
                dict(
                    fixed_facets=int(fixed),
                    delta_um=um,
                    autograd=deriv,
                    central_diff=dfdx,
                )
            )
    assert np.isclose(checks[-1]["central_diff"], deriv, rtol=0.05, atol=0.015), checks
    write(OUT / "score_check.csv", checks)


def summarize_results(out=OUT):
    from scipy.spatial.transform import Rotation

    base = ROOT / "decoder-matched-supervision-v1"
    points = np.load(ROOT / "grasp-prior-hybrid-ablation-v1/cad_points.npz")["xyz_mm"]
    assert points.shape == (16384, 3)
    rows = []

    def transform(p):
        return Rotation.from_quat(p[[4, 5, 6, 3]]).apply(points) + 1000 * p[:3]

    files = [("ranking", base), ("ranking", OUT)]
    if out == OUT:
        files.append(("full_library", OUT))
    else:
        files.append(("ranking", out))
    for filename, folder in files:
        with (folder / f"{filename}.csv").open() as f:
            records = list(csv.DictReader(f))
        for r in records:
            split, ep = r["dataset"], r["episode"]
            name = f"{split}_{ep}"
            with np.load(OUT / f"{name}.npz") as f:
                gt = f["path"][0, 9]
            if folder == base:
                if r["mode"] != "rgb_matched":
                    continue
                method = "decoder_top8_rgb"
                file, key = base / f"{name}_rgb_matched.npz", "library_ids"
            elif filename == "full_library":
                method = "energy_full"
                file, key = OUT / f"full_{name}.npz", "top"
            else:
                method = "energy_top8_" + r["ranking"]
                file, key = folder / f"{name}.npz", "ids"
                if out != OUT:
                    method += "_480" if folder == OUT else "_1920"
            with np.load(file) as f:
                idx = np.flatnonzero(f[key] == int(r["winner"]))
                add = np.nan
                if int(r["winner"]) >= 0:
                    assert len(idx) == 1
                    p = f["path"][-1, idx[0]]
                    np.testing.assert_allclose(
                        1000 * np.linalg.norm(p[:3] - gt[:3]), float(r["mm"]), atol=1e-5
                    )
                    add = np.linalg.norm(transform(p) - transform(gt), axis=1).mean()
            rows.append(
                dict(
                    dataset=split,
                    episode=ep,
                    method=method,
                    mm=float(r["mm"]),
                    deg=float(r["deg"]),
                    xy_mm=np.hypot(float(r["fixture_x"]), float(r["fixture_y"])),
                    abs_z_mm=abs(float(r["fixture_z"])),
                    add_mm=add,
                    strict=int(r["within"] in ("True", "1")),
                    strict_any=int(r["any_strict"]),
                )
            )
    write(out / "comparison.csv", rows)


def run(extra_only=False, budget=False):
    out = ROOT / "unitac2pose-budget1920-v1" if budget else OUT
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    if not extra_only:
        out.mkdir(exist_ok=False)
    _, _, _, renderer, ext, bg, lib = context("cpu")
    _, data = raw_pool()
    frame = CADView(renderer, data, 0)
    net = Energy()
    x = pack(data["label_pose"][:1])
    np.testing.assert_allclose(unpack(x)[:, :3], data["label_pose"][:1, :3], atol=1e-8)
    q = unpack(x)[0, 3:]
    assert abs(q @ data["label_pose"][0, 3:]) > 0.99999
    dx = x.new_tensor([[0.001, 0, 0, 0, 0, 0, 0, 0, 0]])
    sig = x.new_ones(1)
    g = score(net, x, sig, frame, frame.tactile)
    fd = (
        net(x + dx, sig, frame, frame.tactile) - net(x - dx, sig, frame, frame.tactile)
    ) / 0.002
    print(
        "initial score / finite difference X (piecewise visibility)",
        g[0, 0].item(),
        fd.item(),
        flush=True,
    )
    if not extra_only:
        train(net, data, renderer, out, repeats=4 if budget else 1)
    if budget:
        final = torch.load(out / "step_1920.pt", weights_only=True, map_location="cpu")
        net.load_state_dict(final["model"])
        net.eval().requires_grad_(False)
        evaluate(net, renderer, ext, bg, lib, out)
        summarize_results(out)
        return
    ck = torch.load(OUT / "best.pt", weights_only=True, map_location="cpu")
    net.load_state_dict(ck["model"])
    net.eval().requires_grad_(False)
    if not extra_only:
        evaluate(net, renderer, ext, bg, lib)
    diagnostics(net, renderer, ext, bg, lib, data)
    summarize_results()
    print("done", ck["step"], flush=True)


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        device="cpu",
        kit_args="--/persistent/isaac/asset_root/cloud="
        + str(Path.home() / ".cache/pose_while_inserting/official"),
    ).app
    import argparse

    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--diagnostics-only", action="store_true")
    group.add_argument("--budget-1920", action="store_true")
    args = parser.parse_args()
    run(args.diagnostics_only, args.budget_1920)
    app.close()
