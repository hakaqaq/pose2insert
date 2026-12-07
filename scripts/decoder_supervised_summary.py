"""Episode-level pairing and all-candidate refinement/coverage summaries."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from bridge_exploration import write


def read(d, name):
    with (d / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def median(rows, key):
    values = [float(r[key]) for r in rows if r.get(key) not in (None, "", "nan")]
    return float(np.median(values)) if values else None


def summarize(d):
    groups = defaultdict(dict)
    for row in read(d, "candidates"):
        groups[tuple(row[k] for k in ("dataset", "model", "kind", "episode", "candidate"))][
            int(row["turn"])
        ] = row
    agg = defaultdict(list)
    for (data, b, kind, _, _), path in groups.items():
        assert set(path) == {0, 1, 2}
        for t, row in path.items():
            agg[data, b, kind, t].append((path[0], row))
    results = []
    for (ds, b, k, t), pairs in agg.items():
        legal = [(a, r) for a, r in pairs if r["legal"] == "True"]
        curr = [r for _, r in legal]
        inside = [(a, r) for a, r in pairs if a["legal"] == "True" and a["within"] == "True"]
        results.append(
            dict(
                dataset=ds,
                model=b,
                kind=k,
                turn=t,
                total=len(pairs),
                legal=len(legal),
                strict=sum(r["within"] == "True" for r in curr),
                initial_inside=len(inside),
                pushed_out=sum(r["legal"] != "True" or r["within"] != "True" for _, r in inside),
                improved=sum(float(r["distance"]) < float(a["distance"]) - 1e-6 for a, r in legal),
                **{
                    key: median(curr, key)
                    for key in (
                        "mm",
                        "deg",
                        "distance",
                        "angle6",
                        "angle_translation",
                        "angle_rotation",
                        "delta_x",
                        "delta_y",
                        "delta_z",
                        "delta_rx",
                        "delta_ry",
                        "delta_rz",
                    )
                },
            )
        )
    write(d / "stage_summary.csv", results)
    rows = read(d, "selected")
    out = []
    for ds in sorted({r["dataset"] for r in rows}):
        for b in sorted({r["model"] for r in rows}):
            for select in ("rgb", "oracle"):
                q = [r for r in rows if (r["dataset"], r["model"], r["selection"]) == (ds, b, select)]
                v = [r for r in q if r["valid"] == "True"]
                out.append(
                    dict(
                        dataset=ds,
                        model=b,
                        selection=select,
                        n=len(q),
                        valid=len(v),
                        strict=sum(r["within"] == "True" for r in v),
                        can_succeed=sum(r["any_strict"] == "True" for r in q),
                        missed=sum(r["any_strict"] == "True" and r.get("within") != "True" for r in q),
                        **{k: median(v, k) for k in ("mm", "deg", "xy_mm", "abs_z_mm")},
                    )
                )
    write(d / "selection_summary.csv", out)
    rows = read(d, "tracking")
    out = []
    for b in sorted({r["model"] for r in rows}):
        model = [r for r in rows if r["model"] == b]
        assert len(model) == 186
        for seed in ["all", *sorted({r["episode"] for r in model})]:
            q = [r for r in model if seed == "all" or r["episode"] == seed]
            seq = defaultdict(list)
            for r in q:
                seq[r["episode"]].append(r)
            v = [r for r in q if r["status"] == "ok"]
            first = [r for r in v if r["frame"] == "1"]
            last = [ep[-1] for ep in seq.values() if ep[-1]["status"] == "ok"]
            long_end = [ep[-1] for ep in seq.values() if len(ep) >= 40 and ep[-1]["status"] == "ok"]
            out.append(
                dict(
                    model=b,
                    episode=seed,
                    n=len(q),
                    valid=len(v),
                    strict=sum(r["within"] == "True" for r in v),
                    first_mm=median(first, "mm"),
                    first_deg=median(first, "deg"),
                    end_mm=median(last, "mm"),
                    end_deg=median(last, "deg"),
                    long_end_deg=median(long_end, "deg"),
                    lost=sum(any(r["status"] != "ok" for r in ep) for ep in seq.values()),
                    **{k: median(v, k) for k in ("mm", "deg", "jitter_mm", "jitter_deg")},
                )
            )
    write(d / "tracking_summary.csv", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    summarize(p.parse_args().directory)
