"""Summarize matched grasps; nearest prototypes exclude the held-out physical group."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

OUT = (
    Path.home()
    / ".cache/pose_while_inserting/joint-ppo/oracle-bridge-task-relative18-v1/decoder-signed-response-v1"
)
DEAD = 0.001
SMALL = 0.5


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


def field():
    buckets = defaultdict(list)
    for r in read("field"):
        if int(r["valid_before"]) and int(r["valid_after"]):
            v = float(r["offset_mm"])
            amp = abs(v) if r["origin"] == "gt" else abs(float(r["cmd"]))
            buckets[r["origin"], amp, int(r["turn"])].append(r)
    rows = []
    for (origin, amp, turn), b in sorted(buckets.items()):
        n, y, end = (
            np.array([float(r[k]) for r in b])
            for k in ("need_x", "raw_x", "remaining_x")
        )
        actual = abs(n) > 1e-5
        ok = actual & (abs(y) > DEAD) & (y * n > 0)
        paired = defaultdict(list)
        for r, v in zip(b, ok):
            key = r["frame"] if origin == "gt" else r["group"]
            paired[key].append(v)
        rat = y[actual] / n[actual]
        rows.append(
            {
                "origin": origin,
                "amp": amp,
                "turn": turn,
                "n": len(b),
                "plus": int((n > 1e-5).sum()),
                "minus": int((n < -1e-5).sum()),
                "correct_plus": int((ok & (n > 0)).sum()),
                "correct_minus": int((ok & (n < 0)).sum()),
                "pairs": sum(len(v) == 2 for v in paired.values()),
                "both": sum(len(v) == 2 and all(v) for v in paired.values()),
                "nearzero": sum(abs(y) <= DEAD),
                "wrong": sum(actual & (abs(y) > DEAD) & (y * n < 0)),
                "underhalf": sum(ok & (abs(y) < SMALL * abs(n))),
                "raw_median_um": np.median(y) * 1000,
                "median_ratio": np.median(rat) if len(rat) else np.nan,
                "median_abs_ratio": np.median(abs(rat)) if len(rat) else np.nan,
                "improved": sum(abs(end) < abs(n)),
                "mean_x_gain_um": np.mean(abs(n) - abs(end)) * 1000,
            }
        )
    save("field_summary", rows)


def classifier():
    with np.load(OUT / "comparisons.npz") as f:
        keys = f["keys"]
        a = f["channels"]
    frame, group, offset = keys.T
    rows = []
    for amp in sorted(set(abs(offset))):
        ii = np.flatnonzero(abs(offset) == amp)
        labels = -np.sign(offset[ii])
        for name, sl in (
            ("observed", [0]),
            ("rendered", [1]),
            ("difference", [2]),
            ("full", [0, 1, 2]),
        ):
            x = a[ii][:, :, sl].reshape(len(ii), -1).astype("float64")
            xc = x.copy()
            for fr in np.unique(frame[ii]):
                loc = frame[ii] == fr
                if sum(loc) == 2:
                    xc[loc] -= x[loc].mean(axis=0)
                else:
                    xc[loc] = np.nan
            for mode, features in (("single", x), ("paired_centered", xc)):
                for g in np.unique(group):
                    train = (group[ii] != g) & np.isfinite(features[:, 0])
                    if not all(np.any(train & (labels == s)) for s in (-1, 1)):
                        continue
                    prototypes = [
                        features[train & (labels == s)].mean(0) for s in (-1, 1)
                    ]
                    for j in np.flatnonzero(
                        (group[ii] == g) & np.isfinite(features[:, 0])
                    ):
                        scores = [np.mean((features[j] - p) ** 2) for p in prototypes]
                        pred = (
                            int(np.sign(scores[0] - scores[1]))
                            if abs(scores[0] - scores[1]) > 1e-12
                            else 0
                        )
                        rows.append(
                            {
                                "amp": amp,
                                "feature": name,
                                "mode": mode,
                                "group": int(g),
                                "frame": int(frame[ii[j]]),
                                "sign": int(labels[j]),
                                "pred": pred,
                                "margin": scores[0] - scores[1],
                            }
                        )
    save("prototype_predictions", rows)
    out = []
    for k in sorted({(r["amp"], r["feature"], r["mode"]) for r in rows}):
        b = [r for r in rows if (r["amp"], r["feature"], r["mode"]) == k]
        out.append(
            {
                "amp": k[0],
                "feature": k[1],
                "mode": k[2],
                "n": len(b),
                "correct": sum(r["sign"] == r["pred"] for r in b),
                "ties": sum(r["pred"] == 0 for r in b),
            }
        )
    save("prototype_summary", out)


def slopes():
    b = defaultdict(dict)
    for r in read("costs"):
        b[r["frame"], r["origin"]][float(r["offset_mm"])] = r
    out = []
    for (frame, origin), curve in b.items():
        for k in ("geom", "rgb"):
            c0 = float(curve[0][k])
            for amp in (0.05, 0.15, 0.30):
                cm, cp = (float(curve[s * amp][k]) for s in (-1, 1))
                if not np.isfinite([cm, cp, c0]).all():
                    continue
                need = float(curve[0]["base_need_x_mm"])
                diff = cp - cm
                out.append(
                    {
                        "frame": frame,
                        "origin": origin,
                        "cost": k,
                        "amp": amp,
                        "delta": diff,
                        "need_mm": need,
                        "both_higher": int(min(cm, cp) > c0 + 1e-10),
                        "flat": int(abs(diff) <= 1e-10),
                        "descent_correct": int(abs(diff) > 1e-10 and diff * need < 0),
                        "minus": cm,
                        "base": c0,
                        "plus": cp,
                    }
                )
    save("cost_directions", out)
    rows = read("field")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for turn in (1, 2):
        subset = [
            r
            for r in rows
            if r["origin"] == "gt" and int(r["turn"]) == turn and int(r["valid_after"])
        ]
        axes[0].scatter(
            [float(r["need_x"]) * 1000 for r in subset],
            [float(r["raw_x"]) * 1000 for r in subset],
            s=12,
            alpha=0.6,
            label=f"pass {turn}",
        )
    axes[0].axhline(0, c="k", lw=0.6)
    axes[0].axvline(0, c="k", lw=0.6)
    axes[0].set(xlabel="Required X correction (µm)", ylabel="Decoder X correction (µm)")
    axes[0].legend()
    for k in ("geom", "rgb"):
        curves = [v for (i, ori), v in b.items() if ori == "gt"]
        steps = sorted(curves[0])
        for v in curves:
            axes[1].plot(
                steps,
                [float(v[s][k]) - float(v[0][k]) for s in steps],
                c="tab:orange" if k == "rgb" else "tab:blue",
                alpha=0.17,
            )
        axes[1].plot([], [], label=k, c="tab:orange" if k == "rgb" else "tab:blue")
    axes[1].set(
        xlabel="Candidate X offset from GT (mm)", ylabel="Cost minus cost at GT"
    )
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "x_field_and_cost.png", dpi=180)
    plt.close(fig)


def historical():
    archive = OUT.parent / "signed-grasp-observability-v1"
    with (archive / "corrections.csv").open() as f:
        records = [
            r for r in csv.DictReader(f) if int(r["slot"]) > 0 and int(r["legal"])
        ]
    with (archive / "estimates.csv").open() as f:
        endpoints = list(csv.DictReader(f))
    rows = []
    for subset in ("all", "x"):
        for t in (1, 2):
            for sel in ("top8", "rgb_winner"):
                b = [
                    r
                    for r in records
                    if (subset == "all" or r["axis"] == "x")
                    and int(r["turn"]) == t
                    and (sel == "top8" or int(r["selected"]))
                ]
                n, y = (np.array([float(r[k]) for r in b]) for k in ("need_x", "raw_x"))
                for sign in (-1, 1):
                    use = n * sign > 1e-5
                    ratio = y[use] / n[use]
                    rows.append(
                        {
                            "subset": subset,
                            "turn": t,
                            "selection": sel,
                            "sign": sign,
                            "n": sum(use),
                            "correct": sum((ratio > 0) & (abs(y[use]) > DEAD)),
                            "nearzero": sum(abs(y[use]) <= DEAD),
                            "median_abs_ratio": np.median(abs(ratio)),
                            "median_output_um": np.median(y[use]) * 1000,
                        }
                    )
    save("historical_top8", rows)
    save(
        "historical_endpoints",
        [r for r in endpoints if r["stage"] in ("winner", "oracle")],
    )
    # Both passes refer to the same starting physical observation and candidate.
    b = defaultdict(list)
    for r in read("field"):
        b[r["frame"], r["origin"], r["offset_mm"]].append(r)
    turns = []
    for (frame, origin, offset), two in b.items():
        r, s = two
        a, b1, c = (
            abs(float(obj[k]))
            for obj, k in ((r, "need_x"), (s, "need_x"), (s, "remaining_x"))
        )
        turns.append(
            {
                "frame": frame,
                "origin": origin,
                "offset": offset,
                "legal": int(s["valid_after"]),
                "opposed": int(float(r["raw_x"]) * float(s["raw_x"]) < 0),
                "improve1": int(b1 < a),
                "improve2": int(c < b1),
                "first_good_second_harm": int(b1 < a and c > b1),
                "both_under10pct": int(
                    a > 1e-5
                    and b1 > 1e-5
                    and abs(float(r["raw_x"])) < 0.1 * a
                    and abs(float(s["raw_x"])) < 0.1 * b1
                ),
                "t0_abs_mm": a,
                "t1_abs_mm": b1,
                "t2_abs_mm": c,
            }
        )
    save("two_pass_changes", turns)


if __name__ == "__main__":
    field()
    classifier()
    slopes()
    historical()
