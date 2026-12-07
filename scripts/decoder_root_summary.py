"""Summarize signed residuals in decoder units, with zero-target axes reported separately."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from bridge_exploration import write
from decoder_supervised_summary import read

AXES = ("x", "y", "z", "rx", "ry", "rz")


def med(values):
    a = np.array(values, dtype=float)
    a = a[np.isfinite(a)]
    return np.median(a) if len(a) else np.nan


def groups(rows, fields):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in fields)].append(row)
    return out


def summarize(path):
    rows = []
    for file in ("frozen_fit_residuals", "trained_fit_residuals", "final_residuals"):
        rows.extend(read(path, file))
    fields = ("model", "dataset", "kind", "turn")
    details = []
    combined = []
    for key, q in groups(rows, fields).items():
        base = dict(zip(fields, key))
        v = [x for x in q if x["legal_before"] == "True"]
        if not v:
            continue
        valid = np.array([r["legal_after"] == "True" for r in v])

        def vec(prefix, v=v):
            return np.array([[float(r[prefix + "_" + a]) for a in AXES] for r in v])

        raw = vec("raw")
        need = vec("target")
        remaining = vec("remaining")
        norm = lambda x: np.linalg.norm(x, axis=1)
        smaller = norm(remaining) < norm(need) - 1e-6
        combined.append(
            dict(
                **base,
                attempts=len(q),
                legal_start=len(v),
                legal_end=valid.sum(),
                legal_improved=sum(valid & smaller),
                median_need=med(norm(need)),
                median_remaining=med(norm(remaining)),
                step_translation=med(norm(raw[:, :3])),
                step_rotation=med(norm(raw[:, 3:])),
                **{k: med([r[k] for r in v]) for k in ("cos6", "cos_p", "cos_R")},
            )
        )
        for j, a in enumerate(AXES):
            x, y = need[:, j], raw[:, j]
            active = np.abs(x) > 1e-5
            directed = active & (x * y > 0) & (abs(y) > 1e-5)
            wrong = active & (x * y < 0) & (abs(y) > 1e-5)
            details.append(
                dict(
                    **base,
                    axis=a,
                    n=len(v),
                    positive_target=sum(x > 1e-5),
                    negative_target=sum(x < -1e-5),
                    positive_pred=sum(y > 1e-5),
                    negative_pred=sum(y < -1e-5),
                    active=active.sum(),
                    correct=directed.sum(),
                    wrong=wrong.sum(),
                    correct_below_half=sum(directed & (abs(y) < 0.5 * abs(x))),
                    correct_fraction=directed.sum() / active.sum() if active.any() else np.nan,
                    signed_bias=med(y - x),
                    abs_ratio=med(abs(y[active] / x[active])),
                    remaining=med(remaining[:, j]),
                    abs_remaining=med(abs(remaining[:, j])),
                    pushed_zero=sum(~active & (abs(y) > 1e-5)),
                )
            )
    write(path / "direction_axes.csv", details)
    write(path / "direction_groups.csv", combined)
    # Matched +/- starts at one episode, keeping the frozen memory fixed.
    paired = []
    probe_rows = [
        r
        for r in rows
        if r["kind"] in ("small", "boundary", "moderate")
        and r["turn"] == "1"
        and r["legal_before"] == "True"
    ]
    for key, q in groups(probe_rows, ("model", "dataset", "kind", "episode")).items():
        for a in AXES:
            signs = {}
            for row in q:
                need = np.array([float(row["target_" + k]) for k in AXES])
                if AXES[np.argmax(np.abs(need))] == a:
                    signs[np.sign(float(row["target_" + a]))] = row
            if -1 not in signs or 1 not in signs:
                continue
            pos, neg = (float(signs[k]["raw_" + a]) for k in (1, -1))
            paired.append(
                dict(zip(("model", "dataset", "kind", "episode"), key))
                | {
                    "axis": a,
                    "correct_both": pos > 1e-5 and neg < -1e-5,
                    "positive": pos,
                    "negative": neg,
                    "bias": (pos + neg) / 2,
                    "odd_response": (pos - neg) / 2,
                    "needed": abs(float(signs[1]["target_" + a])),
                }
            )
    write(path / "symmetric_feedback.csv", paired)
    rows = read(path, "gradients")
    fields = ("model", "turn", "term")
    result = []
    for key, q in groups([r for r in rows if r["legal"] == "True"], fields).items():
        result.append(
            dict(
                **dict(zip(fields, key)),
                n=len(q),
                **{
                    k: med([r[k] for r in q])
                    for k in (
                        "raw_norm",
                        "weighted_norm",
                        "param_raw",
                        "param_weighted",
                        "param_clipped",
                        "param_total",
                        "clip",
                        "descent_vs_target",
                        "descent_vs_remaining",
                        "cos_p",
                        "cos_r",
                        "cos_sdf",
                        "param_cos_p",
                        "param_cos_r",
                        "param_cos_sdf",
                    )
                },
                clipped=sum(float(r["clip"]) < 1 for r in q),
                anti_p=sum(float(r["cos_p"]) < -0.05 for r in q),
                anti_r=sum(float(r["cos_r"]) < -0.05 for r in q),
            )
        )
    for row in result:
        q = [r for r in rows if all(r[k] == row[k] for k in fields) and r["legal"] == "True"]
        axes = AXES[:3] if row["term"] == "translation" else AXES[3:] if row["term"] == "rotation" else AXES
        g = -np.array([[float(r["grad_" + a]) for a in axes] for r in q])
        remaining = np.array([[float(r["need_" + a]) - float(r["raw_" + a]) for a in axes] for r in q])
        denom = np.linalg.norm(g, axis=1) * np.linalg.norm(remaining, axis=1)
        ok = denom > 1e-12
        row["descent_vs_remaining_own_axes"] = med((g[ok] * remaining[ok]).sum(1) / denom[ok])
    write(path / "gradient_summary.csv", result)
    fields = ("model", "mode")
    result = []
    for key, q in groups(read(path, "interventions"), fields).items():
        result.append(
            dict(
                **dict(zip(fields, key)),
                n=len(q),
                **{
                    k: med([r[k] for r in q])
                    for k in ("base_norm", "change", "fraction", "cos_base", "cos_need")
                },
            )
        )
    write(path / "intervention_summary.csv", result)
    result = []
    for (model, seed), q in groups(read(path, "tracking"), ("model", "episode")).items():
        good = [r for r in q if r["status"] == "ok"]
        missed = [r for r in q if r["status"] != "ok"]
        row = {
            "model": model,
            "seed": seed,
            "frames": len(q),
            "valid": len(good),
            "first_loss": missed[0]["frame"] if missed else "",
            "strict": sum(r.get("within") == "True" for r in good),
        }
        if good:
            first, last = good[0], good[-1]
            row.update(
                last_valid=last["frame"],
                **{
                    stage + "_" + k: r[k]
                    for stage, r in (("first", first), ("last_valid", last))
                    for k in ("mm", "deg")
                },
                **{k + "_change": float(last[k]) - float(first[k]) for k in ("mm", "deg")},
            )
        result.append(row)
    write(path / "tracking_endpoints.csv", result)
    paired = {}
    for row in read(path, "selected"):
        if row["dataset"] != "bridge_predicted":
            continue
        ep = row["episode"]
        key = row["model"] + "_" + row["selection"] + "_"
        dest = paired.setdefault(ep, {"episode": ep})
        dest.update(
            {
                key + k: row.get(k, "")
                for k in ("id", "valid", "mm", "deg", "xy_mm", "abs_z_mm", "within", "any_strict")
            }
        )
    write(path / "paired_bridge_seeds.csv", list(paired.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    summarize(p.parse_args().directory)
