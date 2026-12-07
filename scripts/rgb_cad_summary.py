"""Aggregate the seven frozen retrieval ablations without Isaac or a model load."""

import argparse
import csv
from pathlib import Path

import numpy as np
from bridge_exploration import write

SCORES = {
    "mask_cost": 1e-6,
    "rgb_mae": 1e-4,
    "shifted_mask_cost": 1e-6,
    "shifted_rgb_mae": 1e-4,
    "contrast_rgb_mae": 1e-4,
    "contrast_mask_cost": 1e-6,
}


def read(folder, name):
    rows = []
    for path in sorted(folder.glob("*_" + name + ".csv")):
        with path.open() as f:
            rows.extend(csv.DictReader(f))
    return rows


def summary(folder):
    rows = read(folder, "probes")
    groups = {}
    for r in rows:
        groups.setdefault((r["seed"], r["centre"], r["axis"]), {})[float(r["delta"])] = r
    pairs = []
    for (seed, centre, axis), g in groups.items():
        for step in sorted(x for x in g if x > 0):
            a, b = g[-step], g[step]
            if any(x["legal"] != "True" for x in (a, b, g[0])):
                continue
            # +/- along one DOF: select the member closer on actual translation norm
            # or on SO(3) geodesic. Exclude numerical symmetry at off-GT centres.
            unit = "deg" if axis.startswith("R") else "mm"
            gap = float(a[unit]) - float(b[unit])
            if centre != "gt" and abs(gap) < 1e-6:
                continue
            closer, farther = (b, a) if gap > 0 else (a, b)
            for key, eps in SCORES.items():
                c = float(g[0][key])
                if centre == "gt":
                    margin = min(float(a[key]), float(b[key])) - c
                else:
                    margin = float(farther[key]) - float(closer[key])
                pairs.append(
                    {
                        "seed": seed,
                        "centre": centre,
                        "axis": axis,
                        "step": step,
                        "score": key,
                        "margin": margin,
                        "correct": margin > eps,
                        "wrong": margin < -eps,
                        "flat": abs(margin) <= eps,
                        "closer_improves": float(closer[key]) < c - eps if centre != "gt" else "",
                        "closer_than_centre": (float(closer[unit]) < float(g[0][unit]) - 1e-6)
                        if centre != "gt"
                        else "",
                    }
                )
    write(folder / "probe_pairs.csv", pairs)
    rays = []
    for (seed, centre, axis), g in groups.items():
        if centre != "gt":
            continue
        for sign in (-1, 1):
            for key, eps in SCORES.items():
                prev = g[0]
                for step in sorted(x for x in g if x > 0):
                    cur = g[sign * step]
                    if prev["legal"] == cur["legal"] == "True":
                        margin = float(cur[key]) - float(prev[key])
                        rays.append(
                            {
                                "seed": seed,
                                "axis": axis,
                                "delta": sign * step,
                                "score": key,
                                "margin": margin,
                                "increasing": margin > eps,
                                "flat": abs(margin) <= eps,
                                "decreasing": margin < -eps,
                            }
                        )
                    prev = cur
    write(folder / "gt_monotonicity.csv", rays)
    rank = read(folder, "ranking")
    branches = read(folder, "branches")
    costs = read(folder, "cost")
    assert len(rank) == 28 and len(branches) == 84 and len(costs) == 14

    def med(q, k):
        return float(np.median([float(r[k]) for r in q]))

    stats = []
    for name in "ABCD":
        for turn in range(3):
            q = [x for x in branches if x["branch"] == name and int(x["turn"]) == turn]
            stats.append(
                dict(
                    branch=name,
                    turn=turn,
                    seeds=len(q),
                    strict=sum(x["within"] == "True" for x in q),
                    **{
                        k: med(q, k)
                        for k in (
                            "mm",
                            "deg",
                            "fixture_x",
                            "fixture_y",
                            "fixture_z",
                            "fixture_rx",
                            "fixture_ry",
                            "fixture_rz",
                        )
                    },
                )
            )
    write(folder / "branch_summary.csv", stats)
    print(
        "Branch medians", [(r["branch"], r["mm"], r["deg"], r["strict"]) for r in stats if r["turn"] == 2]
    )
    print("Local pairs / GT radial intervals (all scores)", len(pairs), len(rays))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    summary(ap.parse_args().folder)
