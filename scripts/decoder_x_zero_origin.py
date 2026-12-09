"""Isolate the physical-zero constraint on the self-referenced frozen CNN ridge."""

import csv
from pathlib import Path

import numpy as np
from bridge_exploration import write
from decoder_signed_response import DEVICE, ROOT, SOURCE
from decoder_supervised import context
from decoder_x_readout import fit_rows
from decoder_x_self_reference import OUT as PRIOR
from decoder_x_self_reference import feature_rows, read, summarize

OUT = ROOT / "decoder-x-zero-origin-v1"


def run():
    from scipy.linalg import solve

    cfg, enc, dec, *_ = context(DEVICE)
    for model in (enc, dec):
        model.eval().requires_grad_(False)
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
    train, w = fit_rows(rows, "train")
    assert len({r["episode"] for r in train}) == 48 and {abs(r["offset"]) for r in train} == {0, 50, 300}
    with np.load(PRIOR / "ridge.npz") as ref:
        mu, rms, old, b = ref["mu"], float(ref["rms"]), ref["coef"], float(ref["intercept"])
        lam, scale = float(ref["lam"]), float(ref["um_per_unit"])
    assert lam == 100 and scale == cfg.s_p * 1e6
    train_x = feature_rows(train, dec.image.cnn, hw)
    np.testing.assert_allclose(w @ train_x, mu, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(np.sqrt(w @ np.mean((train_x - mu) ** 2, axis=1)), rms, rtol=1e-12)
    # In physical feature coordinates f(0)=0 leaves one linear term, without a free intercept.
    x = train_x / rms
    y = np.array([float(r["target"]) for r in train])
    z = np.sqrt(w[:, None]) * x
    coef = z.T @ solve(z @ z.T + lam * np.eye(len(w)), np.sqrt(w) * y, assume_a="pos")
    np.testing.assert_allclose(x.T @ (w * (x @ coef - y)) + lam * coef, 0, atol=1e-9)
    reference_zero = (b - mu @ old / rms) * scale
    assert np.zeros_like(coef) @ coef == 0
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / "ridge.npz", coef=coef, rms=rms, intercept=0.0, lam=lam, um_per_unit=scale)
    legal = [r for r in rows if r["legal"]]
    features = feature_rows(legal, dec.image.cnn, hw) / rms
    original = features @ old * scale + reference_zero
    constrained = features @ coef * scale
    with (PRIOR / "predictions.csv").open() as f:
        archived = {
            (r["split"], int(r["episode"]), int(r["offset"])): float(r["pred_um"])
            for r in csv.DictReader(f)
            if r["model"] == "self_reference"
        }
    preds = []
    for r, base, new in zip(legal, original, constrained, strict=True):
        np.testing.assert_allclose(
            base, archived[r["split"], r["episode"], r["offset"]], atol=1e-7, rtol=0
        )
        for model, u in (
            ("original", base),
            ("subtract_offset_only", base - reference_zero),
            ("zero_origin", new),
        ):
            preds.append(
                dict(
                    **{k: r[k] for k in ("split", "episode", "group", "cmd", "offset")},
                    model=model,
                    target_um=float(r["target"]) * scale,
                    pred_um=u,
                )
            )
    write(OUT / "predictions.csv", preds)
    summarize(preds, OUT)
    print("Physical zero before and after (um):", reference_zero, 0.0, flush=True)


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
