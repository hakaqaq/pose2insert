"""Same-grasp crossed observation/candidate X responses of three saved linear probes."""

import csv
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from decoder_root_cause import target
from decoder_signed_response import DEVICE, ROOT, SOURCE
from decoder_supervised import context
from decoder_x_readout import OUT as PROBES
from decoder_x_readout import forward
from signed_grasp_model import load_frame

OUT = ROOT / "decoder-x-crossed-response-v1"
PROBE_NAMES = ("cnn_spatial", "query_post_ln", "candidate_only")
METHODS = ("frozen_B", *PROBE_NAMES, "zero")
CMDS = (-0.15, 0.0, 0.15)
PAIRS = tuple(combinations(range(3), 2))


def write(name, rows):
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_probes(scale):
    with (PROBES / "selected.csv").open() as f:
        selected = {r["feature"]: float(r["lambda_value"]) for r in csv.DictReader(f)}
    probes = {}
    meta = []
    for k in PROBE_NAMES:
        path = PROBES / (k + "_ridge.npz")
        with np.load(path) as f:
            j = int(f["selected"])
            assert f["lambdas"][j] == selected[k] and f["metres_per_unit"] == scale
            probes[k] = (f["mean"], float(f["rms"]), f["coef"][j], float(f["intercept"]))
            meta.append(
                {
                    "feature": k,
                    "file": str(path),
                    "selected_index": j,
                    "selected_lambda": selected[k],
                    "dim": len(f["mean"]),
                    "rms": float(f["rms"]),
                    "model": str(ROOT / "round_10.pt"),
                    "device": DEVICE,
                }
            )
    write("sources", meta)
    return probes


def infer(ctx, probes, data, memory, opening, candidate):
    from pose_while_inserting.first_frame_training import comparison

    cfg, _, dec, renderer, *_ = ctx
    rendered = renderer.render_contact(
        candidate, data["joint_position_m"][0], data["reference_m"][0], data["valid"][0]
    )
    ok = bool(rendered["candidate_valid"])
    mask = rendered["contact"]
    if not ok:
        return ok, rendered["reason"], mask, {}, np.full(len(METHODS), np.nan)
    channels = torch.as_tensor(
        comparison(data, 0, mask[None], np.ones(1, bool))["channels"], device=DEVICE
    )
    pose = torch.as_tensor(candidate[None], dtype=torch.float32, device=DEVICE)
    features, raw = forward(dec, memory, channels, pose, pose.new_tensor([opening]), cfg.s_p)
    pred = [raw.item()]
    for name in PROBE_NAMES:
        mu, rms, w, b = probes[name]
        x = features[name][0].astype(float)
        pred.append(float(((x - mu) / rms) @ w + b))
    pred.append(0.0)
    keep = {k: features[k][0] for k in (*PROBE_NAMES, "comparison")}
    return ok, "ok", mask, keep, np.array(pred) * cfg.s_p * 1e6


def source_frames():
    groups = {}
    for p in sorted(SOURCE.glob("grasp_??.npz")):
        with np.load(p) as f:
            group, axis, cmd = int(f["group"]), str(f["axis"]), float(f["cmd"])
            if (axis, cmd) not in (("center", 0.0), ("x", -0.15), ("x", 0.15)):
                continue
            frames = groups.setdefault(group, {})
            assert cmd not in frames
            frames[cmd] = p
    if len(groups) != 3 or any(set(v) != set(CMDS) for v in groups.values()):
        raise ValueError(f"Incomplete three-group archive: {groups}")
    return groups


def collect(ctx, probes, group, paths, tables):
    from pose_while_inserting.sequence_pose import memory_at

    cfg, enc, *_ = ctx
    data = [load_frame(paths[c], DEVICE)[0] for c in CMDS]
    gt = np.stack([d["label_pose"][0] for d in data]).astype(float)
    assert np.all(np.diff(gt[:, 0]) > 0)
    opening = np.array([float(d["opening_m"][0]) for d in data])
    main = np.full((5, 3, 3), np.nan)
    native = np.full((5, 3), np.nan)
    labels = np.full((3, 3, 6), np.nan)
    legal = np.zeros((3, 3), bool)
    native_legal = np.zeros(3, bool)
    feat = {}
    masks = {}
    archive = {}
    for i, d in enumerate(data):
        o = opening[i]
        tables["frames"].append(
            dict(
                group=group,
                row=i,
                command_mm=CMDS[i],
                file=str(paths[CMDS[i]]),
                opening_m=o,
                joint_L_m=d["joint_position_m"][0, 0],
                joint_R_m=d["joint_position_m"][0, 1],
                **{
                    f"gt_{a}": v
                    for a, v in zip(("x", "y", "z", "qw", "qx", "qy", "qz"), gt[i], strict=True)
                },
            )
        )
        for mode in ("main", "native"):
            mem = memory_at(
                enc, dict(d, low=data[1]["low"]) if mode == "main" else d, 0, cfg.history, {}
            )
            cond = opening.mean() if mode == "main" else o
            for j in range(3) if mode == "main" else (i,):
                need = target(torch.from_numpy(gt[j : j + 1]), gt[i], cfg)[0].numpy()
                np.testing.assert_allclose(need[0] * cfg.s_p, gt[i, 0] - gt[j, 0], atol=1e-15)
                ok, why, mask, features, u = infer(ctx, probes, d, mem, cond, gt[j])
                key = f"{mode}_{i}_{j}"
                archive[key + "_mask"] = mask
                for name, x in features.items():
                    archive[key + "_" + name] = x
                if mode == "main":
                    main[:, i, j] = u
                    labels[i, j] = need
                    legal[i, j] = ok
                    masks[i, j] = mask
                    feat[i, j] = features
                else:
                    native[:, i] = u
                    native_legal[i] = ok
                    assert ok == legal[i, i] and np.array_equal(masks[i, i], mask)
                    if ok:
                        for k in ("comparison", "cnn_spatial"):
                            np.testing.assert_array_equal(features[k], feat[i, i][k])
                        assert u[1] == main[1, i, i]
                tables["states"].append(
                    dict(
                        group=group,
                        mode=mode,
                        row=i,
                        col=j,
                        gt_frame=paths[CMDS[i]].name,
                        candidate_frame=paths[CMDS[j]].name,
                        low_frame=paths[CMDS[1 if mode == "main" else i]].name,
                        render_frame=paths[CMDS[i]].name,
                        opening_condition_m=cond,
                        legal=int(ok),
                        reason=why,
                        target_x_m=gt[i, 0] - gt[j, 0],
                        **{
                            f"target_{k}_raw": v
                            for k, v in zip(("x", "y", "z", "rx", "ry", "rz"), need, strict=True)
                        },
                        **dict(zip(METHODS, u, strict=True)),
                    )
                )
    t = labels[:, :, 0] * cfg.s_p * 1e6
    np.testing.assert_allclose(t, -t.T, atol=1e-12)
    np.testing.assert_allclose(labels[np.arange(3), np.arange(3)], 0, atol=1e-10)
    for j in range(3):
        for i, k in PAIRS:
            ok = legal[i, j] and legal[k, j]
            if ok:
                np.testing.assert_array_equal(feat[i, j]["candidate_only"], feat[k, j]["candidate_only"])
                assert main[3, i, j] == main[3, k, j]
            a, b = data[i], data[k]
            reference_domain = (
                a["valid"] & b["valid"] & np.isfinite(a["reference_m"]) & np.isfinite(b["reference_m"])
            )
            reference_diff = np.abs(a["reference_m"] - b["reference_m"])[reference_domain]
            table = {
                "group": group,
                "col": j,
                "first_row": i,
                "second_row": k,
                "both_legal": int(ok),
                "opening_delta_um": (opening[k] - opening[i]) * 1e6,
                "reference_max_um": np.max(reference_diff) * 1e6 if reference_diff.size else np.nan,
                "valid_xor": np.count_nonzero(a["valid"] != b["valid"]),
                "available_xor": np.count_nonzero(a["available"] != b["available"]),
            }
            for side, s in enumerate(("L", "R")):
                table["jaw_delta_um_" + s] = (
                    b["joint_position_m"][0, side] - a["joint_position_m"][0, side]
                ) * 1e6
                table["render_mask_xor_px_" + s] = (
                    np.count_nonzero(masks[i, j][side] != masks[k, j][side]) if ok else np.nan
                )
                table["observed_mask_xor_px_" + s] = np.count_nonzero(
                    a["observed"][0, side] != b["observed"][0, side]
                )
            tables["geometry"].append(table)
    np.savez_compressed(
        OUT / f"{group}.npz",
        poses_tcp_wxyz=gt,
        cmd_mm=CMDS,
        opening_m=opening,
        methods=METHODS,
        target_um=t,
        target6_raw=labels,
        pred_um=main,
        error_um=main - t,
        native_pred_um=native,
        legal=legal,
        native_legal=native_legal,
        **archive,
    )
    return t, main, native


def pair_metrics(t, u):
    ok = np.isfinite(u).all()
    assert t[0] * t[1] < 0
    return {
        "complete": int(ok),
        "both_correct": int(ok and np.all(u * np.sign(t) > 1)),
        "both_shrink": int(ok and np.all(abs(t - u) < abs(t))),
        "n_shrink": np.count_nonzero(abs(t - u) < abs(t)),
        "n_valid": np.isfinite(u).sum(),
    }


def summarize(g, t, main, native, tables):
    for method, u, n in zip(METHODS, main, native, strict=True):
        key = {"group": g, "method": method}
        for axis in ("row", "column"):
            a, b = (t, u) if axis == "row" else (t.T, u.T)
            for index, (x, y) in enumerate(zip(a, b, strict=True)):
                valid = np.isfinite(y)
                slope, intercept = np.polyfit(x[valid], y[valid], 1) if valid.all() else (np.nan, np.nan)
                tables["lines"].append(
                    dict(
                        **key,
                        axis=axis,
                        index=index,
                        n_valid=sum(valid),
                        slope=slope,
                        intercept_um=intercept,
                        **{f"target_{j}": x[j] for j in range(3)},
                        **{f"pred_{j}": y[j] for j in range(3)},
                    )
                )
                if index == 1:
                    tables["center_pairs"].append(
                        dict(**key, axis=axis, **pair_metrics(x[[0, 2]], y[[0, 2]]))
                    )
        for i, j in PAIRS:
            x = np.array([t[i, j], t[j, i]])
            y = np.array([u[i, j], u[j, i]])
            bias = y.mean()
            gain = np.diff(y).item() / np.diff(x).item()
            mae = abs(y - x).mean()
            if np.isfinite(y).all():
                np.testing.assert_allclose(mae, max(abs(bias), abs(1 - gain) * abs(x[0])), atol=1e-9)
            tables["swaps"].append(
                dict(
                    **key,
                    i=i,
                    j=j,
                    target_ij_um=x[0],
                    pred_ij_um=y[0],
                    pred_ji_um=y[1],
                    antisym_error_um=y.sum(),
                    gain=gain,
                    bias_um=bias,
                    mae_um=mae,
                    **pair_metrics(x, y),
                )
            )
        for i in range(3):
            tables["diagonal"].append(
                dict(
                    **key, index=i, main_um=u[i, i], native_um=n[i], native_minus_main_um=n[i] - u[i, i]
                )
            )
        off = (~np.eye(3, dtype=bool)) & np.isfinite(u)
        row = dict(
            **key,
            off_n=off.sum(),
            off_mae_um=np.mean(abs(u - t)[off]) if off.any() else np.nan,
            off_shrink=np.count_nonzero(abs(u - t)[off] < abs(t)[off]),
        )
        for name, arr in (("main", u.diagonal()), ("native", n)):
            v = abs(arr[np.isfinite(arr)])
            row.update(
                {
                    f"{name}_n": len(v),
                    f"{name}_abs_mean_um": np.mean(v) if len(v) else np.nan,
                    f"{name}_abs_median_um": np.median(v) if len(v) else np.nan,
                    f"{name}_abs_max_um": max(v) if len(v) else np.nan,
                }
            )
        tables["summary"].append(row)


def plots(results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vmax = max(np.nanmax(abs(a)) for t, p, _ in results.values() for a in (t, p, p - t))
    for g, (t, p, _) in results.items():
        fig, axes = plt.subplots(3, len(METHODS), figsize=(13, 8), layout="constrained")
        for col, m in enumerate(METHODS):
            for row, a in enumerate((t, p[col], p[col] - t)):
                ax = axes[row, col]
                im = ax.imshow(a, vmin=-vmax, vmax=vmax, cmap="RdBu_r")
                if row == 0:
                    ax.set_title(m)
                if col == 0:
                    ax.set_ylabel(("Target", "Prediction", "Prediction − target")[row] + "\nObservation")
                if row == 2:
                    ax.set_xlabel("Candidate")
                for (i, j), v in np.ndenumerate(a):
                    ax.text(
                        j,
                        i,
                        f"{v:.1f}" if np.isfinite(v) else "invalid",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if abs(v) > 0.55 * vmax else "black",
                    )
                for setter in (ax.set_xticks, ax.set_yticks):
                    setter(range(3), ["−", "0", "+"])
        fig.colorbar(im, ax=axes, label="TCP X (µm)", shrink=0.7)
        fig.suptitle(f"Physical base group {g}")
        fig.savefig(OUT / f"{g}_matrices.png", dpi=160)
        plt.close(fig)


@torch.inference_mode()
def run():
    frames = source_frames()
    OUT.mkdir(exist_ok=True)
    ctx = context(DEVICE)
    for module in ctx[1:3]:
        module.eval().requires_grad_(False)
        assert not module.training and not any(p.requires_grad for p in module.parameters())
    probes = load_probes(ctx[0].s_p)
    tables = {
        k: []
        for k in (
            "frames",
            "states",
            "geometry",
            "lines",
            "center_pairs",
            "swaps",
            "diagonal",
            "summary",
        )
    }
    results = {}
    for g, paths in sorted(frames.items()):
        results[g] = collect(ctx, probes, g, paths, tables)
        summarize(g, *results[g], tables)
    assert len(tables["states"]) == 36
    for name, rows in tables.items():
        write(name, rows)
    plots(results)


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
