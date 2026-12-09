"""Single-axis offline ridge readout against each candidate's own geometric rendering."""

import csv
from pathlib import Path

import numpy as np
import torch
from bridge_exploration import write
from decoder_signed_response import DEVICE, ROOT, SOURCE
from decoder_supervised import context
from decoder_x_readout import GRID, fit_rows, matrix
from decoder_x_readout import OUT as CACHE

OUT = ROOT / "decoder-x-self-reference-v1"


def read(name):
    with (CACHE / name).open() as f:
        return list(csv.DictReader(f))


@torch.inference_mode()
def feature_rows(rows, cnn, hw):
    arrays = {}
    for file in sorted({r["cache"] for r in rows}):
        with np.load(CACHE / "features" / file) as f:
            native = torch.as_tensor(f["comparison"].reshape(-1, 2, 3, *hw), device=DEVICE)
            rendered = native[:, :, 1]
            self_cmp = torch.stack((rendered, rendered, torch.zeros_like(rendered)), dim=2)

            def maps(a):
                return cnn(a.flatten(0, 1)).reshape(len(a), -1).cpu().numpy()

            spatial = maps(native)
            np.testing.assert_allclose(spatial, f["cnn_spatial"], atol=3e-5, rtol=3e-5)
            arrays[file] = spatial - maps(self_cmp)
    return np.stack([arrays[r["cache"]][int(r["index"])] for r in rows]).astype(float)


def summarize(pred, out=OUT):
    episodes, fixed = [], []
    for (split, ep, amp, model), g in group_rows(pred):
        p = np.array([v["pred_um"] for v in g])
        t = np.array([v["target_um"] for v in g])
        order = np.argsort(t)
        p = p[order]
        t = t[order]
        pair = len(t) == 2 and t[0] < 0 < t[1]
        row = dict(
            split=split,
            episode_or_group=ep,
            amp_um=amp,
            model=model,
            n=len(t),
            pair=int(pair),
            both=int(pair and p[0] < -1 and p[1] > 1),
            gain=np.diff(p).item() / np.diff(t).item() if pair else np.nan,
            remaining_um=np.abs(p - t).mean(),
            mean_output_um=p.mean(),
        )
        (fixed if split == "fixed" else episodes).append(row)
    write(out / "episodes.csv", episodes)
    write(out / "fixed_pairs.csv", fixed)


def group_rows(pred):
    groups = {}
    for r in pred:
        fixed = r["split"] == "fixed"
        key = (
            r["split"],
            r["group"] if fixed else r["episode"],
            round(abs(r["cmd"]) * 1000) if fixed else abs(r["offset"]),
            r["model"],
        )
        groups.setdefault(key, []).append(r)
    return groups.items()


def run():
    from scipy.linalg import solve

    OUT.mkdir(exist_ok=True)
    cfg, enc, dec, *_ = context(DEVICE)
    enc.eval().requires_grad_(False)
    dec.eval().requires_grad_(False)
    with np.load(next(SOURCE.glob("grasp_??.npz"))) as f:
        hw = f["valid"].shape[-2:]
    rows = read("candidates.csv")
    for r in rows:
        r.update(
            offset=int(r["offset"]),
            episode=int(r["episode"]),
            cmd=float(r["cmd"]),
            legal=r["legal"] == "True",
        )
    tr, w = fit_rows(rows, "train")
    va, vw = fit_rows(rows, "validation")
    assert {abs(r["offset"]) for r in tr + va} == {0, 50, 300}
    assert len({r["episode"] for r in tr}) == 48 and len({r["episode"] for r in va}) == 8
    cnn = dec.image.cnn
    x = feature_rows(tr, cnn, hw)
    xv = feature_rows(va, cnn, hw)
    mu = w @ x
    x -= mu
    rms = np.sqrt(w @ np.mean(x * x, axis=1))
    x /= rms
    xv = (xv - mu) / rms
    scale = cfg.s_p * 1e6
    y = np.array([float(r["target"]) for r in tr])
    v = np.array([float(r["target"]) for r in va])
    b = w @ y
    z = np.sqrt(w[:, None]) * x
    gram = z @ z.T
    scores = []
    weights = []
    for lam in GRID:
        coef = z.T @ solve(gram + lam * np.eye(len(w)), np.sqrt(w) * (y - b), assume_a="pos")
        scores.append(
            dict(
                lam=lam,
                train_mae_um=w @ abs(x @ coef + b - y) * scale,
                val_mae_um=vw @ abs(xv @ coef + b - v) * scale,
            )
        )
        weights.append(coef)
    j = min(range(len(GRID)), key=lambda i: (scores[i]["val_mae_um"], -GRID[i]))
    coef = weights[j]
    write(OUT / "validation.csv", scores)
    np.savez_compressed(
        OUT / "ridge.npz", mu=mu, rms=rms, coef=coef, intercept=b, lam=GRID[j], um_per_unit=scale
    )
    legal = [r for r in rows if r["legal"]]
    features = (feature_rows(legal, cnn, hw) - mu) / rms
    new = (features @ coef + b) * scale
    test = [r for r in legal if r["split"] == "test"]
    test_idx = [i for i, r in enumerate(legal) if r["split"] == "test"]
    controls = []
    for r in test:
        r["index"] = int(r["index"])
    with np.load(CACHE / "cnn_spatial_ridge.npz") as saved:
        native = (matrix(test, "cnn_spatial").astype(float) - saved["mean"]) / saved["rms"]
        np.testing.assert_array_equal(saved["lambdas"], GRID)
        for idx in sorted({j, int(saved["selected"])}):
            matched = {
                "self_reference": (features[test_idx] @ weights[idx] + b) * scale,
                "cnn_spatial": (native @ saved["coef"][idx] + saved["intercept"]) * scale,
            }
            for model, vals in matched.items():
                for r, pred in zip(test, vals, strict=True):
                    controls.append(
                        dict(
                            episode=r["episode"],
                            offset=r["offset"],
                            lam=GRID[idx],
                            model=model,
                            target_um=float(r["target"]) * scale,
                            pred_um=pred,
                        )
                    )
    write(OUT / "common_lambda_test.csv", controls)
    key = lambda r: (r["split"], int(r["episode"]), int(r["offset"]))
    old = {(key(r), r["method"]): float(r["pred_um"]) for r in read("predictions.csv")}
    preds = []
    for r, u in zip(legal, new, strict=True):
        for model in ("self_reference", "cnn_spatial", "query_post_ln", "frozen_B", "zero"):
            preds.append(
                dict(
                    **{k: r[k] for k in ("split", "episode", "group", "cmd", "offset")},
                    model=model,
                    target_um=float(r["target"]) * scale,
                    pred_um=u if model == "self_reference" else old[key(r), model],
                )
            )
    write(OUT / "predictions.csv", preds)
    summarize(preds)
    print(
        "selected lambda", GRID[j], "identical-mask output um", (b - mu @ coef / rms) * scale, flush=True
    )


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
